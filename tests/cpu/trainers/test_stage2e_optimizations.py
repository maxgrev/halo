#!/usr/bin/env python
"""CPU unit tests for Stage 2E host-overhead and step-boundary optimizations:
- ``halo.env.env_flag`` direct ``os.environ._data`` fast path and live coherence
- ``WorldMetrics.stage_to_pinned_cpu`` + ``mark_staged_ready`` CPU Gloo flush parity
- ``NonFiniteStepGuardMixin._maybe_log_save_evaluate`` ``transformers.trainer.nested_gather`` & ``grad_norm`` override
- ``AdamWBF16`` steady-state fast plan bit-exact parity and invalidation/fallback
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import transformers.trainer as hf_trainer

from halo.env import env_flag
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.metrics import world_metrics as wm_mod
from halo.trainers.metrics.world_metrics import WorldMetrics

# ---------------------------------------------------------------------------
# 1. env_flag fast-path live coherence
# ---------------------------------------------------------------------------


def test_env_flag_fast_path_coherence(monkeypatch):
    key = "HALO_STAGE2E_TEST_FLAG"
    monkeypatch.delenv(key, raising=False)
    assert env_flag(key, False) is False
    assert env_flag(key, True) is True

    monkeypatch.setenv(key, "1")
    assert env_flag(key, False) is True
    monkeypatch.setenv(key, "0")
    assert env_flag(key, True) is False
    monkeypatch.setenv(key, "TRUE")
    assert env_flag(key, False) is True
    monkeypatch.setenv(key, "off")
    assert env_flag(key, True) is False
    monkeypatch.setenv(key, "  Yes  ")
    assert env_flag(key, False) is True
    monkeypatch.setenv(key, "not_a_bool")
    assert env_flag(key, True) is True
    monkeypatch.delenv(key, raising=False)
    assert env_flag(key, False) is False


def test_env_flag_plain_dict_environ_fallback(monkeypatch):
    monkeypatch.setattr(os, "environ", {"HALO_STAGE2E_DICT_FLAG": "1", "HALO_STAGE2E_DICT_OFF": "0"})
    assert env_flag("HALO_STAGE2E_DICT_FLAG", False) is True
    assert env_flag("HALO_STAGE2E_DICT_OFF", True) is False
    assert env_flag("HALO_STAGE2E_DICT_MISSING", True) is True


# ---------------------------------------------------------------------------
# 2. WorldMetrics staged pinned CPU flush parity
# ---------------------------------------------------------------------------


def test_world_metrics_staged_flush_matches_eager_and_invalidates_on_record():
    wm_ref = WorldMetrics()
    wm_fast = WorldMetrics()

    for wm in (wm_ref, wm_fast):
        wm.mean("entropy", torch.tensor(1.75, dtype=torch.float32), weight=torch.tensor(4.0))
        wm.fraction("mean_token_accuracy", torch.tensor(3.0), torch.tensor(4.0))
        wm.sum("attended_tokens", 128)
        wm.maximum("max_len", torch.tensor(64.0))

    # Simulate a staged snapshot (CPU-safe substitute for CUDA device path).
    rank_fold = wm_mod._RankFold(wm_fast._records)
    schema = wm_mod._schema(wm_fast._records)
    tensor_addrs = tuple(sorted(addr for addr, val in rank_fold._folded.items() if torch.is_tensor(val)))
    pinned = torch.tensor([float(rank_fold._folded[addr].item()) for addr in tensor_addrs], dtype=torch.float64)
    wm_fast._staged_pinned = pinned
    wm_fast._staged_snapshot = (len(wm_fast._records), schema, rank_fold, tensor_addrs)
    wm_fast.mark_staged_ready()

    got = wm_fast.flush()
    want = wm_ref.flush()
    assert got == pytest.approx(want, rel=0.0, abs=1e-12)
    assert wm_fast._staged_snapshot is None and not wm_fast._staged_ready

    # Recording a new metric after staging must clear the stale snapshot.
    wm_fast.sum("a", 1.0)
    wm_fast._staged_snapshot = (1, (), rank_fold, ())
    wm_fast.mark_staged_ready()
    wm_fast.sum("a", 2.0)
    assert wm_fast._staged_snapshot is None and not wm_fast._staged_ready
    assert wm_fast.flush() == {"a": 3.0}


# ---------------------------------------------------------------------------
# 3. step_guard nested_gather + grad_norm zero-sync override
# ---------------------------------------------------------------------------


def test_step_guard_patches_transformers_nested_gather_and_grad_norm(monkeypatch):
    seen: dict[str, object] = {}

    class _Base:
        def _maybe_log_save_evaluate(self, tr_loss, grad_norm=None, *args, **kwargs):
            gathered = hf_trainer.nested_gather(tr_loss)
            seen["gathered_device"] = gathered.device.type
            seen["gathered_val"] = float(gathered.mean().item())
            seen["grad_norm_type"] = type(grad_norm)
            seen["grad_norm_val"] = grad_norm
            seen["other_gathered"] = hf_trainer.nested_gather("sentinel")

        def _nested_gather(self, tensors, name=None):
            return tensors

    class _Guarded(NonFiniteStepGuardMixin, _Base):
        pass

    orig_ng = hf_trainer.nested_gather
    monkeypatch.setattr(hf_trainer, "nested_gather", lambda x, *a, **kw: ("orig", x))
    try:
        me = _Guarded()
        me.control = SimpleNamespace(should_log=True, should_evaluate=False, should_save=False)
        me.state = SimpleNamespace(global_step=3)
        me._globalstep_last_logged = 2
        me._tr_loss = torch.tensor(99.0)  # intentionally distinct from staged pinned value
        me._verdict_tr_loss = torch.tensor(1.25)
        me._verdict_tr_loss_step = 3
        me._verdict_norm_val = 0.75
        me._verdict_norm_step = 3

        class _NoItemTensor(torch.Tensor):
            def item(self):
                raise AssertionError("grad_norm.item() must not be called")

        gn_tensor = torch.tensor(0.75).as_subclass(_NoItemTensor)
        me._maybe_log_save_evaluate(me._tr_loss, gn_tensor)

        assert seen["gathered_device"] == "cpu"
        assert seen["gathered_val"] == pytest.approx(1.25)
        assert seen["grad_norm_type"] is float
        assert seen["grad_norm_val"] == pytest.approx(0.75)
        assert seen["other_gathered"] == ("orig", "sentinel")
        # Patched nested_gather must be restored after call.
        assert hf_trainer.nested_gather("check") == ("orig", "check")
    finally:
        monkeypatch.setattr(hf_trainer, "nested_gather", orig_ng)


# ---------------------------------------------------------------------------
# 4. AdamWBF16 steady-state fast plan bit-exact parity & fallback
# ---------------------------------------------------------------------------


class _FakeCudaParam(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def _run_mocked_fused_steps(monkeypatch, *, fast_plan: bool, include_fp32: bool):
    monkeypatch.setattr(adamw_bf16, "_FAST_PLAN_ENABLED", fast_plan)
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _dev: 256)
    monkeypatch.setattr(adamw_bf16, "_stage_to_device", lambda t, _dev: t.clone())

    captured: list[tuple[str, tuple, torch.Tensor, torch.Tensor, int, dict]] = []

    def _make_fake_kernel(tag: str):
        class _FakeKernel:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    # args: p, grad, ea, easq, index, hparams, n_u, grad_scale, skip
                    captured.append((tag, grid, args[4].clone(), args[5].clone(), args[6], dict(kwargs)))

                return _call

        return _FakeKernel()

    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _make_fake_kernel("plain"))
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_prescale_kernel", _make_fake_kernel("prescale"))

    gen = torch.Generator().manual_seed(42)
    p0 = _FakeCudaParam(torch.randn(32, generator=gen).bfloat16())
    p1 = _FakeCudaParam(torch.randn(64, generator=gen).bfloat16())
    p2 = _FakeCudaParam(torch.randn(48, generator=gen).bfloat16())
    p1._local_tensor = p1.data  # simulate FSDP2 DTensor marker
    named = [("decay.a", p0), ("decay.b", p1), ("nodecay.c", p2)]
    fp32_p = None
    if include_fp32:
        fp32_p = nn.Parameter(torch.randn(16, generator=gen).float())
        named.append(("mamba.A_log", fp32_p))

    groups = [
        {"params": [p0, p1], "param_names": ["decay.a", "decay.b"], "weight_decay": 0.1},
        {
            "params": [p2] + ([fp32_p] if fp32_p is not None else []),
            "param_names": ["nodecay.c"] + (["mamba.A_log"] if fp32_p is not None else []),
            "weight_decay": 0.0,
        },
    ]
    opt = AdamWBF16(groups, lr=1e-3)
    hook_calls = 0

    def _hook():
        nonlocal hook_calls
        hook_calls += 1

    opt.set_post_fsdp_step_hook(_hook)

    all_params = [p0, p1, p2] + ([fp32_p] if fp32_p is not None else [])
    for step in range(1, 6):
        for p in all_params:
            p.grad = torch.randn(p.shape, generator=gen).to(p.dtype)
        # Step 4 tests missing-grad fallback; step 5 resumes full grads.
        if step == 4:
            p2.grad = None
        if step in (2, 3, 5):
            opt.defer_param_grad_scale({id(p0)}, 0.125)
        if step == 3:
            opt.defer_grad_scale(torch.tensor(0.5))
        opt.step()

    steps = [opt.state[p]["step"] for p in all_params]
    versions = [p._version for p in (p0, p1, p2)]
    fp32_val = fp32_p.detach().clone() if fp32_p is not None else None
    return captured, steps, versions, hook_calls, fp32_val, opt._steady_plan is not None


@pytest.mark.parametrize("include_fp32", [False, True])
def test_adamw_steady_plan_bit_exact_parity_and_fallback(monkeypatch, include_fp32):
    ref_cap, ref_steps, ref_vers, ref_hooks, ref_fp32, ref_has_plan = _run_mocked_fused_steps(
        monkeypatch, fast_plan=False, include_fp32=include_fp32
    )
    fast_cap, fast_steps, fast_vers, fast_hooks, fast_fp32, fast_has_plan = _run_mocked_fused_steps(
        monkeypatch, fast_plan=True, include_fp32=include_fp32
    )

    assert not ref_has_plan
    assert fast_has_plan
    assert fast_steps == ref_steps
    assert fast_vers == ref_vers
    assert fast_hooks == ref_hooks
    if include_fp32:
        assert torch.equal(fast_fp32, ref_fp32)
    assert len(fast_cap) == len(ref_cap)
    for (ft, fg, fi, fh, fn, fk), (rt, rg, ri, rh, rn, rk) in zip(fast_cap, ref_cap, strict=True):
        assert ft == rt and fg == rg and fn == rn and fk == rk
        # Compare heap-independent rows: _ROW_FIRST_PROGRAM (0), _ROW_NUMEL (1), _ROW_SEED (2).
        for row in (0, 1, 2):
            assert torch.equal(fi[row], ri[row]), f"index row {row} mismatch"
        assert torch.equal(fh, rh), "hparams mismatch"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
