"""Wave 5B tests for AdamWBF16 deferred per-parameter pre-scaling and launch tuning knobs."""

import ast
import inspect

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _BLOCKS_PER_PROGRAM,
    _ROW_PRE_SCALE,
    AdamWBF16,
    _fused_update,
    _launch_fused,
    _launch_tables,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def _make_mixed_params(seed: int = 0) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return ``(expert_params, non_expert_params)`` mixing bf16 and fp32 tensors with deterministic grads."""
    gen = torch.Generator().manual_seed(seed)
    expert_params = [
        nn.Parameter(torch.randn(16, 8, generator=gen).bfloat16()),
        nn.Parameter(torch.randn(16, 8, generator=gen).float()),
    ]
    non_expert_params = [
        nn.Parameter(torch.randn(16, 8, generator=gen).bfloat16()),
        nn.Parameter(torch.randn(16, 8, generator=gen).float()),
    ]
    for p in expert_params + non_expert_params:
        p.grad = (torch.randn(p.shape, generator=gen) * 2.5).to(p.dtype)
    return expert_params, non_expert_params


def _named(expert_params: list[nn.Parameter], non_expert_params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"expert_{i}", p) for i, p in enumerate(expert_params)] + [
        (f"dense_{i}", p) for i, p in enumerate(non_expert_params)
    ]


@pytest.mark.parametrize("with_clip_scale", [False, True], ids=["no_clip", "with_clip"])
@pytest.mark.parametrize("divisor", [8, 4], ids=["div8", "div4"])
def test_defer_param_grad_scale_matches_manual_mul_bit_exact(with_clip_scale: bool, divisor: int):
    """Deferred per-param pre-scale (+ optional clip scale) matches manual ``grad.mul_(1/divisor)`` bit for bit on
    both eager bf16 and fp32 parameters."""
    inv_divisor = 1.0 / divisor
    clip_scale = torch.tensor(0.37, dtype=torch.float32) if with_clip_scale else None

    ref_exp, ref_dense = _make_mixed_params(seed=17)
    for p in ref_exp:
        p.grad.mul_(inv_divisor)
    ref_opt = AdamWBF16(_named(ref_exp, ref_dense), lr=1e-2, weight_decay=0.05, use_triton=False)
    if clip_scale is not None:
        ref_opt.defer_grad_scale(clip_scale)
    ref_opt.step()

    def_exp, def_dense = _make_mixed_params(seed=17)
    exp_grads_before = [p.grad.clone() for p in def_exp]
    def_opt = AdamWBF16(_named(def_exp, def_dense), lr=1e-2, weight_decay=0.05, use_triton=False)
    def_opt.defer_param_grad_scale({id(p) for p in def_exp}, inv_divisor)
    if clip_scale is not None:
        def_opt.defer_grad_scale(clip_scale)
    def_opt.step()

    for p, before in zip(def_exp, exp_grads_before, strict=True):
        assert torch.equal(p.grad, before), "deferred pre-scale must not mutate expert grads in place"

    for got, want in zip(def_exp + def_dense, ref_exp + ref_dense, strict=True):
        assert torch.equal(got.detach(), want.detach())
        assert torch.equal(def_opt.state[got]["exp_avg"], ref_opt.state[want]["exp_avg"])
        assert torch.equal(def_opt.state[got]["exp_avg_sq"], ref_opt.state[want]["exp_avg_sq"])


def test_step_and_zero_grad_clear_deferred_param_grad_scale():
    """Deferred per-param scales are one-shot and cleared by both ``step()`` and ``zero_grad()``."""
    exp_a, dense_a = _make_mixed_params(seed=3)
    opt_a = AdamWBF16(_named(exp_a, dense_a), lr=1e-2, use_triton=False)
    opt_a.defer_param_grad_scale({id(p) for p in exp_a}, 0.125)
    opt_a.zero_grad()
    assert opt_a._param_grad_scales is None

    # After zero_grad(), setting fresh grads and stepping must apply NO pre-scale.
    exp_b, dense_b = _make_mixed_params(seed=3)
    opt_b = AdamWBF16(_named(exp_b, dense_b), lr=1e-2, use_triton=False)
    for pa, pb in zip(exp_a + dense_a, exp_b + dense_b, strict=True):
        pa.grad = pb.grad.clone()
    opt_a.step()
    opt_b.step()
    for pa, pb in zip(exp_a + dense_a, exp_b + dense_b, strict=True):
        assert torch.equal(pa.detach(), pb.detach())

    # Step 2 after a step that DID consume a deferred pre-scale must not leak it into step 2.
    opt_a.defer_param_grad_scale({id(p) for p in exp_a}, 0.125)
    for p in exp_b:
        p.grad.mul_(0.125)
    opt_a.step()
    opt_b.step()
    assert opt_a._param_grad_scales is None

    gen = torch.Generator().manual_seed(99)
    for pa, pb in zip(exp_a + dense_a, exp_b + dense_b, strict=True):
        g = torch.randn(pa.shape, generator=gen).to(pa.dtype)
        pa.grad = g.clone()
        pb.grad = g.clone()
    opt_a.step()
    opt_b.step()
    for pa, pb in zip(exp_a + dense_a, exp_b + dense_b, strict=True):
        assert torch.equal(pa.detach(), pb.detach())
        assert torch.equal(opt_a.state[pa]["exp_avg"], opt_b.state[pb]["exp_avg"])
        assert torch.equal(opt_a.state[pa]["exp_avg_sq"], opt_b.state[pb]["exp_avg_sq"])


def test_clear_deferred_param_grad_scale_discards_pending_scale():
    exp, dense = _make_mixed_params(seed=5)
    opt = AdamWBF16(_named(exp, dense), lr=1e-2, use_triton=False)
    opt.defer_param_grad_scale({id(p) for p in exp}, 0.125)
    assert opt._param_grad_scales is not None
    opt.clear_deferred_param_grad_scale()
    assert opt._param_grad_scales is None


def test_launch_tables_builds_9_row_hparams_with_pre_scale():
    """``_launch_tables`` emits 9 rows with ``_ROW_PRE_SCALE`` when updates carry pre-scales, and 8 rows otherwise."""
    group = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
    p_exp = nn.Parameter(torch.zeros(32, dtype=torch.bfloat16))
    p_dense = nn.Parameter(torch.zeros(32, dtype=torch.bfloat16))
    p_exp.grad = torch.ones_like(p_exp)
    p_dense.grad = torch.ones_like(p_dense)
    st_exp = {"step": 1, "exp_avg": torch.zeros_like(p_exp), "exp_avg_sq": torch.zeros_like(p_exp)}
    st_dense = {"step": 1, "exp_avg": torch.zeros_like(p_dense), "exp_avg_sq": torch.zeros_like(p_dense)}

    # Without pre_scale: 8 rows.
    u_plain = [_fused_update(p_exp, "e", st_exp, group), _fused_update(p_dense, "d", st_dense, group)]
    _, hparams_plain, _ = _launch_tables(u_plain)
    assert hparams_plain.shape == (8, 2)

    # With mixed pre_scale (0.125 vs 1.0): 9 rows, row 8 matches per-tensor scale.
    u_mixed = [
        _fused_update(p_exp, "e", st_exp, group, pre_scale=0.125),
        _fused_update(p_dense, "d", st_dense, group, pre_scale=1.0),
    ]
    _, hparams_mixed, _ = _launch_tables(u_mixed)
    assert hparams_mixed.shape == (9, 2)
    assert torch.equal(hparams_mixed[:8], hparams_plain)
    assert torch.equal(hparams_mixed[_ROW_PRE_SCALE.value], torch.tensor([0.125, 1.0], dtype=torch.float32))

    # Uniform pre_scale fast path also emits 9 rows.
    u_uniform = [
        _fused_update(p_exp, "e", st_exp, group, pre_scale=0.125),
        _fused_update(p_dense, "d", st_dense, group, pre_scale=0.125),
    ]
    _, hparams_uniform, _ = _launch_tables(u_uniform)
    assert hparams_uniform.shape == (9, 2)
    assert torch.equal(hparams_uniform[_ROW_PRE_SCALE.value], torch.tensor([0.125, 0.125], dtype=torch.float32))


def test_fused_step_populates_9_row_hparams_and_env_knobs(monkeypatch):
    """Fused launch reads ``HALO_ADAM_MAXNREG`` (0 omits ``maxnreg``), ``HALO_ADAM_BLOCKS_PER_PROGRAM``, and dispatches
    to ``_adam_bf16_sr_prescale_kernel`` when ``defer_param_grad_scale`` is active."""
    recorded: list[tuple[str, tuple, dict]] = []

    class _FakeKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                recorded.append((self.tag, grid, kwargs))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _FakeKernel("plain"))
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_prescale_kernel", _FakeKernel("prescale"))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))

    try:
        p_exp = _CudaParameter(torch.zeros(SR_BLOCK_SIZE * 8, dtype=torch.bfloat16))
        p_dense = _CudaParameter(torch.zeros(SR_BLOCK_SIZE * 8, dtype=torch.bfloat16))
        p_exp.grad = torch.ones_like(p_exp)
        p_dense.grad = torch.ones_like(p_dense)
        opt = AdamWBF16([("expert", p_exp), ("dense", p_dense)], lr=1e-3)

        monkeypatch.setenv("HALO_ADAM_MAXNREG", "48")
        monkeypatch.setenv("HALO_ADAM_BLOCKS_PER_PROGRAM", "4")
        opt.defer_param_grad_scale({id(p_exp)}, 0.125)
        opt.step()

        assert len(recorded) == 1
        tag, grid, kwargs = recorded[0]
        # 8 blocks per tensor / 4 blocks per program = 2 programs per tensor -> 4 total.
        assert tag == "prescale"
        assert grid == (4,)
        assert kwargs["BLOCKS_PER_PROGRAM"] == 4
        assert kwargs["maxnreg"] == 48

        # HALO_ADAM_MAXNREG=0 omits maxnreg (uncapped), and plain step dispatches to _adam_bf16_sr_kernel.
        recorded.clear()
        monkeypatch.setenv("HALO_ADAM_MAXNREG", "0")
        monkeypatch.delenv("HALO_ADAM_BLOCKS_PER_PROGRAM", raising=False)
        opt.step()

        assert len(recorded) == 1
        tag, grid, kwargs = recorded[0]
        assert tag == "plain"
        assert grid == (2,)
        assert kwargs["BLOCKS_PER_PROGRAM"] == _BLOCKS_PER_PROGRAM
        assert "maxnreg" not in kwargs
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()


def test_launch_fused_selects_prescale_kernel_from_hparams_rows(monkeypatch):
    """``_launch_fused`` keeps its 7-arg signature and selects ``_adam_bf16_sr_prescale_kernel`` for 9-row hparams."""
    seen: list[str] = []

    class _FakeKernel:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def __getitem__(self, _grid):
            return lambda *args, **kwargs: seen.append(self._tag)

    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _FakeKernel("plain"))
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_prescale_kernel", _FakeKernel("prescale"))
    p = nn.Parameter(torch.zeros(32, dtype=torch.bfloat16))
    p.grad = torch.ones_like(p)
    st = {"step": 1, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
    group = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}

    u8 = [_fused_update(p, "w", st, group)]
    _launch_fused(u8, *_launch_tables(u8), None, None, 1)
    assert seen[-1] == "plain"

    u9 = [_fused_update(p, "w", st, group, pre_scale=0.125)]
    _launch_fused(u9, *_launch_tables(u9), None, None, 1)
    assert seen[-1] == "prescale"


def test_prescale_kernel_hoists_one_minus_beta_and_leaves_plain_kernel_unchanged():
    """``_adam_bf16_sr_prescale_kernel`` hoists loop-invariant ``one_minus_beta1``/``one_minus_beta2`` loads above
    ``for block in range(first_block, end_block):`` while ``_adam_bf16_sr_kernel`` keeps them in-loop for PTX parity."""

    def _assigned_before_and_in_block_loop(jit_fn) -> tuple[set[str], set[str]]:
        tree = ast.parse(inspect.getsource(jit_fn.fn))
        func = tree.body[0]
        assert isinstance(func, ast.FunctionDef)
        before: set[str] = set()
        in_loop: set[str] = set()
        seen_loop = False
        for stmt in func.body:
            if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name) and stmt.target.id == "block":
                seen_loop = True
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name):
                                in_loop.add(tgt.id)
            elif not seen_loop:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name):
                                before.add(tgt.id)
        assert seen_loop, "expected block loop in kernel"
        return before, in_loop

    prescale_before, prescale_in_loop = _assigned_before_and_in_block_loop(adamw_bf16._adam_bf16_sr_prescale_kernel)
    assert {"one_minus_beta1", "one_minus_beta2"} <= prescale_before
    assert not ({"one_minus_beta1", "one_minus_beta2"} & prescale_in_loop)

    plain_before, plain_in_loop = _assigned_before_and_in_block_loop(adamw_bf16._adam_bf16_sr_kernel)
    assert not ({"one_minus_beta1", "one_minus_beta2"} & plain_before)
    assert {"one_minus_beta1", "one_minus_beta2"} <= plain_in_loop


class _FakeCudaDTensorParam(_CudaParameter):
    """CUDA bf16 Parameter mimicking an FSDP2 DTensor via ``_local_tensor`` for CPU unit tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        obj = super().__new__(cls, data, requires_grad=True)
        obj._local_tensor = data
        return obj


def test_fast_param_meta_cache_hit_invalidation_and_none_grad_step(monkeypatch):
    """``AdamWBF16`` caches static per-param metadata on CUDA fused steps, skips redundant ``to_local``/
    ``sr_param_index`` on cache hits, invalidates on state/pointer replacement, and still advances ``state['step']``
    when ``p.grad is None``."""
    monkeypatch.setattr(adamw_bf16, "_launch_fused", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))

    to_local_calls = 0
    sr_idx_calls = 0
    orig_to_local = adamw_bf16.to_local
    orig_sr_idx = adamw_bf16.sr_param_index

    def _counting_to_local(t):
        nonlocal to_local_calls
        to_local_calls += 1
        return orig_to_local(t)

    def _counting_sr_idx(name):
        nonlocal sr_idx_calls
        sr_idx_calls += 1
        return orig_sr_idx(name)

    monkeypatch.setattr(adamw_bf16, "to_local", _counting_to_local)
    monkeypatch.setattr(adamw_bf16, "sr_param_index", _counting_sr_idx)

    try:
        p_active = _CudaParameter(torch.zeros(64, dtype=torch.bfloat16))
        p_idle = _CudaParameter(torch.zeros(64, dtype=torch.bfloat16))
        opt = AdamWBF16([("active", p_active), ("idle", p_idle)], lr=1e-3)

        # Step 1: cold cache populates _fast_param_meta for active param; idle param still increments step.
        p_active.grad = torch.ones(64, dtype=torch.bfloat16)
        p_idle.grad = None
        opt.step()
        assert opt.state[p_active]["step"] == 1
        assert opt.state[p_idle]["step"] == 1
        assert id(p_active) in opt._fast_param_meta
        assert id(p_idle) not in opt._fast_param_meta
        meta = opt._fast_param_meta[id(p_active)]
        assert len(meta) == 15
        assert meta[0] is p_active
        assert meta[14] is False
        assert sr_idx_calls == 1
        assert to_local_calls == 3  # p, exp_avg, exp_avg_sq (plain torch.Tensor grad bypasses to_local)

        # Step 2: hot cache hits cleanly with zero to_local / sr_param_index calls.
        to_local_calls = 0
        sr_idx_calls = 0
        p_active.grad = torch.ones(64, dtype=torch.bfloat16)
        opt.step()
        assert opt.state[p_active]["step"] == 2
        assert opt.state[p_idle]["step"] == 2
        assert to_local_calls == 0
        assert sr_idx_calls == 0

        # Step 3: replacing state["exp_avg"] invalidates the cache entry and refreshes it.
        opt.state[p_active]["exp_avg"] = torch.zeros_like(p_active)
        p_active.grad = torch.ones(64, dtype=torch.bfloat16)
        opt.step()
        assert to_local_calls == 3
        assert opt._fast_param_meta[id(p_active)][1] is opt.state[p_active]["exp_avg"]
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()


def test_post_fsdp_step_hook_splits_chunks_and_fires_between_fsdp_and_ep(monkeypatch):
    """When ``set_post_fsdp_step_hook`` is registered, FSDP2 DTensor params and plain EP expert params never mix in
    a launch chunk, all FSDP2 chunks launch first, the hook fires immediately before non-FSDP chunks, and pure-FSDP
    or pure-EP steps do not fire the hook early."""
    events: list[tuple[str, list[bool]]] = []

    def _recording_launch(chunk, *_args, **_kwargs):
        events.append(("launch", [hasattr(u.param, "_local_tensor") for u in chunk]))

    monkeypatch.setattr(adamw_bf16, "_launch_fused", _recording_launch)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))

    try:
        # Interleaved EP expert (plain) and FSDP2 (DTensor) params.
        p_ep0 = _CudaParameter(torch.zeros(64, dtype=torch.bfloat16))
        p_fsdp0 = _FakeCudaDTensorParam(torch.zeros(64, dtype=torch.bfloat16))
        p_ep1 = _CudaParameter(torch.zeros(64, dtype=torch.bfloat16))
        p_fsdp1 = _FakeCudaDTensorParam(torch.zeros(64, dtype=torch.bfloat16))
        all_params = [p_ep0, p_fsdp0, p_ep1, p_fsdp1]

        opt = AdamWBF16(
            [("ep0", p_ep0), ("fsdp0", p_fsdp0), ("ep1", p_ep1), ("fsdp1", p_fsdp1)],
            lr=1e-3,
        )
        opt.set_post_fsdp_step_hook(lambda: events.append(("hook", [])))
        for p in all_params:
            p.grad = torch.ones(64, dtype=torch.bfloat16)
        opt.step()

        assert events == [
            ("launch", [True, True]),
            ("hook", []),
            ("launch", [False, False]),
        ]

        # Pure FSDP2 step (no EP grads): hook must NOT fire early.
        events.clear()
        p_ep0.grad = None
        p_ep1.grad = None
        p_fsdp0.grad = torch.ones(64, dtype=torch.bfloat16)
        p_fsdp1.grad = torch.ones(64, dtype=torch.bfloat16)
        opt.step()
        assert events == [("launch", [True, True])]

        # Clearing the hook reverts to mixed single-chunk launch.
        events.clear()
        opt.set_post_fsdp_step_hook(None)
        for p in all_params:
            p.grad = torch.ones(64, dtype=torch.bfloat16)
        opt.step()
        assert events == [("launch", [False, True, False, True])]
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
