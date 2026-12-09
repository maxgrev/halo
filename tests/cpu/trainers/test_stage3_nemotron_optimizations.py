#!/usr/bin/env python
"""CPU unit tests for Stage 3 Nemotron Track B optimizations:
1. Per-layer static-pointer-verified Mamba-2 CUDA graphs (warmup, capture, hit, pointer-mismatch
   invalidation, in-flight guard, capture-failure fallback, and stats/clear helpers).
2. FSDP2 persistent static all-gather buffer reuse + ``HALO_FSDP_MAX_PENDING_ASYNC_RS=2`` and
   ``HALO_FSDP_DEFER_LM_HEAD_RS=True`` defaults.
3. DeepEP V1 Hopper 24-SM default, ``HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH=True`` default, and
   skipping redundant per-forward capacity MAX all-reduce on V1 backends.
4. Fused single ``all_reduce`` in ``GradientClippingMixin._compute_global_grad_norm`` when the FSDP2
   and EP dispatch groups span the same process group / rank set (with and without deferred expert divide).
"""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.capacity import (
    capacity_scope,
    layers_need_capacity_allreduce,
)
from halo.kernels import nemotron_mamba_graph as mamba_graph_mod
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


# ---------------------------------------------------------------------------
# 1. Fused single all_reduce in grad_clipping._compute_global_grad_norm
# ---------------------------------------------------------------------------


class _FakeClipTrainer(GradientClippingMixin):
    def __init__(
        self,
        *,
        fsdp_group: Any,
        ep_cfg: Any,
        buckets: dict[str, list[torch.Tensor]],
        deferred_divisor: float | None = None,
    ) -> None:
        self._device_mesh = None
        self._fsdp_wrapped = True
        self._ep_config = ep_cfg
        self._pp_chain_group = None
        self._pp_stage_group = None
        self._param_id_caches: dict[Any, Any] = {}
        self._fake_fsdp_group = fsdp_group
        self._fake_buckets = buckets
        self.state = SimpleNamespace(global_step=7)
        self._deferred_expert_divide = (
            (self.state, 7, deferred_divisor) if deferred_divisor is not None else None
        )

    def _cached_fsdp_full_group(self):
        return self._fake_fsdp_group

    def _bucket_grad_shards(self, _params):
        return self._fake_buckets


def _empty_buckets(**overrides: list[torch.Tensor]) -> dict[str, list[torch.Tensor]]:
    base: dict[str, list[torch.Tensor]] = {
        "expert": [],
        "fsdp_full": [],
        "tp1d": [],
        "tp2d": [],
        "dp": [],
        "other": [],
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("deferred_divisor", [None, 2.0, 4.0])
def test_grad_clip_fuses_fsdp_and_ep_all_reduce_same_group(monkeypatch, deferred_divisor):
    """When fsdp_group is dispatch_ep_group (expert_tp_size <= 1), only ONE all_reduce runs and matches unfused math."""
    shared_group = object()
    fsdp_grad = torch.tensor([3.0, 4.0], dtype=torch.float32)  # sq = 25
    expert_grad = torch.tensor([6.0, 8.0], dtype=torch.float32)  # sq = 100
    other_grad = torch.tensor([2.0], dtype=torch.float32)  # sq = 4
    buckets = _empty_buckets(fsdp_full=[fsdp_grad], expert=[expert_grad], other=[other_grad])

    all_reduce_calls: list[tuple[Any, float]] = []

    def _fake_all_reduce(tensor, op=None, group=None):
        assert op == dist.ReduceOp.SUM
        all_reduce_calls.append((group, float(tensor.item())))
        # Simulate 8 identical ranks summing their local squared norms.
        tensor.mul_(8.0)

    monkeypatch.setattr("halo.trainers.parallelism.grad_clipping.current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)

    ep_cfg = SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=shared_group)
    trainer = _FakeClipTrainer(
        fsdp_group=shared_group,
        ep_cfg=ep_cfg,
        buckets=buckets,
        deferred_divisor=deferred_divisor,
    )
    got_norm = trainer._compute_global_grad_norm([])

    assert len(all_reduce_calls) == 1, f"Expected 1 fused all_reduce, got {len(all_reduce_calls)}"
    assert all_reduce_calls[0][0] is shared_group

    scale = 1.0 if deferred_divisor is None else (1.0 / deferred_divisor) ** 2
    expected_norm = math.sqrt(4.0 + 8.0 * 25.0 + 8.0 * 100.0 * scale)
    assert got_norm.item() == pytest.approx(expected_norm, rel=1e-6, abs=1e-6)


def test_grad_clip_fuses_distinct_pg_objects_with_identical_ranks_and_skips_different_ranks(monkeypatch):
    """Distinct ProcessGroup objects with identical rank lists fuse to 1 all_reduce; disjoint/subset groups keep 2."""
    fsdp_pg = object()
    ep_pg_same = object()
    ep_pg_sub = object()
    etp_pg = object()

    rank_map = {
        fsdp_pg: [0, 1, 2, 3, 4, 5, 6, 7],
        ep_pg_same: [0, 1, 2, 3, 4, 5, 6, 7],
        ep_pg_sub: [0, 1, 2, 3],
        etp_pg: [0, 4],
    }

    calls: list[Any] = []

    def _fake_all_reduce(tensor, op=None, group=None):
        calls.append(group)
        tensor.mul_(float(len(rank_map.get(group, [0]))))

    monkeypatch.setattr("halo.trainers.parallelism.grad_clipping.current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda g: rank_map[g])
    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)

    buckets = _empty_buckets(
        fsdp_full=[torch.tensor([3.0])],
        expert=[torch.tensor([4.0])],
    )

    # 1. Distinct objects, identical rank list -> fused (1 all_reduce).
    t_same = _FakeClipTrainer(
        fsdp_group=fsdp_pg,
        ep_cfg=SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=ep_pg_same),
        buckets=buckets,
    )
    norm_same = t_same._compute_global_grad_norm([])
    assert len(calls) == 1
    assert calls[0] is ep_pg_same
    assert norm_same.item() == pytest.approx(math.sqrt(8.0 * (9.0 + 16.0)), rel=1e-6)

    # 2. Distinct rank lists -> NOT fused (2 all_reduces).
    calls.clear()
    t_diff = _FakeClipTrainer(
        fsdp_group=fsdp_pg,
        ep_cfg=SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=ep_pg_sub),
        buckets=buckets,
    )
    norm_diff = t_diff._compute_global_grad_norm([])
    assert len(calls) == 2
    assert calls == [fsdp_pg, ep_pg_sub]
    assert norm_diff.item() == pytest.approx(math.sqrt(8.0 * 9.0 + 4.0 * 16.0), rel=1e-6)

    # 3. expert_tp_size > 1 -> NOT fused (3 all_reduces).
    calls.clear()
    t_etp = _FakeClipTrainer(
        fsdp_group=fsdp_pg,
        ep_cfg=SimpleNamespace(expert_tp_size=2, expert_tp_group=etp_pg, dispatch_ep_group=ep_pg_same),
        buckets=buckets,
    )
    t_etp._compute_global_grad_norm([])
    assert len(calls) == 3
    assert calls == [fsdp_pg, etp_pg, ep_pg_same]


# ---------------------------------------------------------------------------
# 2. DeepEP V1 24-SM default, async large dispatch default, skip capacity AR
# ---------------------------------------------------------------------------


def test_deepep_backend_needs_capacity_allreduce_and_prefetch_skip(monkeypatch):
    """_LegacyBackend needs capacity all-reduce only when _enable_async_worst_tokens is active; _ElasticBackend/mocks default True."""
    assert backends_mod.DeepEPBackend.needs_capacity_allreduce is True
    assert backends_mod._ElasticBackend.needs_capacity_allreduce is True

    disp = SimpleNamespace(ep_size=8, num_experts=16, dispatch_group=object(), spans_domains=False, hidden_dim=2688)
    legacy_backend = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    assert legacy_backend.needs_capacity_allreduce is False
    legacy_backend._enable_async_worst_tokens = True
    assert legacy_backend.needs_capacity_allreduce is True
    legacy_backend._enable_async_worst_tokens = False

    legacy_layer = SimpleNamespace(dispatcher=SimpleNamespace(backend=legacy_backend, dispatch_group=disp.dispatch_group), top_k=6)
    elastic_layer = SimpleNamespace(dispatcher=SimpleNamespace(backend=backends_mod._ElasticBackend(disp), dispatch_group=disp.dispatch_group), top_k=6)  # type: ignore[arg-type]
    mock_layer_no_attr = SimpleNamespace(dispatcher=SimpleNamespace(backend=SimpleNamespace(), dispatch_group=disp.dispatch_group), top_k=6)

    assert layers_need_capacity_allreduce([legacy_layer, legacy_layer]) is False
    assert layers_need_capacity_allreduce([legacy_layer, elastic_layer]) is True
    assert layers_need_capacity_allreduce([mock_layer_no_attr]) is True
    assert layers_need_capacity_allreduce([]) is False

    # Verify DistributedTrainerMixin._prefetch_ep_capacity_scope skips prefetch_async for V1-only layers and runs for V2/mock.
    prefetch_calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        capacity_scope,
        "prefetch_async",
        lambda *args, **kwargs: prefetch_calls.append((args, kwargs)) or True,
    )

    prev_open = capacity_scope.open_forwards
    capacity_scope.open_forwards = 0
    try:
        fake_inputs = {"input_ids": torch.zeros((1, 16), dtype=torch.long)}

        def _make_trainer(layers):
            return SimpleNamespace(
                parallelism_config=SimpleNamespace(is_cp_mode=False),
                _ep_layers=lambda: layers,
                _top_level_model=lambda: SimpleNamespace(config=SimpleNamespace()),
            )

        DistributedTrainerMixin._prefetch_ep_capacity_scope(_make_trainer([legacy_layer]), fake_inputs)
        assert prefetch_calls == [], "V1 legacy backend must skip redundant capacity prefetch_async"

        DistributedTrainerMixin._prefetch_ep_capacity_scope(_make_trainer([elastic_layer]), fake_inputs)
        assert len(prefetch_calls) == 1

        DistributedTrainerMixin._prefetch_ep_capacity_scope(_make_trainer([mock_layer_no_attr]), fake_inputs)
        assert len(prefetch_calls) == 2
    finally:
        capacity_scope.open_forwards = prev_open


def test_deepep_legacy_24_sm_and_async_large_dispatch_defaults(monkeypatch):
    """HALO_DEEPEP_HOPPER_LEGACY_SMS defaults to 64 and HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH defaults to False."""
    sms_calls: list[int] = []
    dispatch_kwargs: list[dict[str, Any]] = []

    class _FakeCfg:
        def get_nvl_buffer_size_hint(self, hidden_bytes, ep_size):
            return hidden_bytes * ep_size

    class _FakeBuffer:
        def __init__(self, group, **kwargs):
            self.kwargs = kwargs

        @staticmethod
        def set_num_sms(n):
            sms_calls.append(n)

        @staticmethod
        def get_dispatch_config(ep_size):
            return _FakeCfg()

        @staticmethod
        def get_combine_config(ep_size):
            return _FakeCfg()

        @staticmethod
        def capture():
            return "fake_cap_evt"

        def get_dispatch_layout(self, topk_idx, num_experts):
            return ("npr", "nprd", "npe", "in_rank", None)

        def dispatch(self, x, **kwargs):
            dispatch_kwargs.append(kwargs)
            evt = "fake_async_evt" if kwargs.get("async_finish", False) else None
            return (x, kwargs["topk_idx"], kwargs["topk_weights"], [4, 4], ("h",), evt)

    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(Buffer=_FakeBuffer))
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", 0)
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.delenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH", raising=False)

    disp = SimpleNamespace(ep_size=8, num_experts=16, dispatch_group=object(), spans_domains=False, hidden_dim=2688)
    backend = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    backend.ensure(4096, 6, deterministic=False)
    assert sms_calls == [64]
    assert backend.resolved_num_sms == 64

    # Env override still works (odd rounds down to even).
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", "32")
    backend_override = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    backend_override.ensure(4096, 6, deterministic=False)
    assert sms_calls == [64, 32]
    assert backend_override.resolved_num_sms == 32

    # Large-batch dispatch_forward_async defaults to sync (async_finish omitted).
    x = torch.zeros(4, 16)
    ti = torch.zeros(4, 6, dtype=torch.long)
    tw = torch.ones(4, 6, dtype=torch.float32)
    _, _, _, _, rc_default, evt_default = backend.dispatch_forward_async(x, ti, tw)
    assert rc_default == (4, 4)
    assert evt_default is None
    assert "async_finish" not in dispatch_kwargs[-1]

    # Opt-in HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH=1 enables async path.
    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH", "1")
    _, _, _, _, rc_async, evt_async = backend.dispatch_forward_async(x, ti, tw)
    assert rc_async == (4, 4)
    assert evt_async == "fake_async_evt"
    assert dispatch_kwargs[-1].get("async_finish") is True
    assert dispatch_kwargs[-1].get("previous_event") == "fake_cap_evt"


# ---------------------------------------------------------------------------
# 3. FSDP2 static all-gather buffer reuse + Stage 3 defaults
# ---------------------------------------------------------------------------


def test_fsdp2_stage3_defaults_and_static_all_gather_buffers(monkeypatch):
    """MAX_PENDING_ASYNC_RS defaults to 1, DEFER_LM_HEAD_RS & STATIC_ALLGATHER_BUF default False; opt-in retains/releases cleanly."""
    src_rs = inspect.getsource(fsdp_mod._install_async_reduce_scatter)
    assert 'HALO_FSDP_MAX_PENDING_ASYNC_RS", 1' in src_rs
    src_apply = inspect.getsource(fsdp_mod.apply_fsdp2_per_layer)
    assert 'HALO_FSDP_DEFER_LM_HEAD_RS", False' in src_apply

    monkeypatch.delenv("HALO_FSDP_STATIC_ALLGATHER_BUF", raising=False)
    fsdp_mod.reset_fsdp_static_all_gather_stats()

    class _FakeFSDPParam:
        def __init__(self, *, offload_to_cpu: bool = False, inner_tensors: tuple = ()) -> None:
            self.offload_to_cpu = offload_to_cpu
            self._all_gather_outputs = [torch.empty(16, dtype=torch.float32)]
            self._unsharded_inner_tensors = inner_tensors
            self.free_calls = 0

        def free_unsharded_param(self) -> None:
            self.free_calls += 1
            for t in self._all_gather_outputs:
                t.untyped_storage().resize_(0)

    # Default False disables wrapping.
    off_param = _FakeFSDPParam()
    off_group = SimpleNamespace(post_forward_mesh_info=None, fsdp_params=[off_param], is_unsharded=False)
    assert fsdp_mod._install_static_all_gather_buffers(off_group) == 0  # type: ignore[arg-type]

    # Opt-in =1 enables static AG buffer guards and wrapping.
    monkeypatch.setenv("HALO_FSDP_STATIC_ALLGATHER_BUF", "1")

    # ZeRO-3 (post_forward_mesh_info != None) must NOT be wrapped.
    z3_param = _FakeFSDPParam()
    z3_group = SimpleNamespace(post_forward_mesh_info=object(), fsdp_params=[z3_param], is_unsharded=False)
    assert fsdp_mod._install_static_all_gather_buffers(z3_group) == 0  # type: ignore[arg-type]

    # CPU-offloaded group must NOT be wrapped.
    offload_param = _FakeFSDPParam(offload_to_cpu=True)
    offload_group = SimpleNamespace(post_forward_mesh_info=None, fsdp_params=[offload_param], is_unsharded=False)
    assert fsdp_mod._install_static_all_gather_buffers(offload_group) == 0  # type: ignore[arg-type]

    # SHARD_GRAD_OP group wraps cleanly and preserves storage data_ptr() across free_unsharded_param().
    p_plain = _FakeFSDPParam()
    p_inner = _FakeFSDPParam(inner_tensors=(torch.empty(4),))
    p_incompatible = SimpleNamespace(offload_to_cpu=False)  # missing attributes -> defensively skipped
    z2_group = SimpleNamespace(
        post_forward_mesh_info=None,
        fsdp_params=[p_plain, p_inner, p_incompatible],
        is_unsharded=False,
    )
    assert fsdp_mod._install_static_all_gather_buffers(z2_group) == 2  # type: ignore[arg-type]

    ptr_before = p_plain._all_gather_outputs[0].data_ptr()
    nbytes_before = p_plain._all_gather_outputs[0].untyped_storage().nbytes()
    assert nbytes_before > 0

    p_plain.free_unsharded_param()
    assert p_plain.free_calls == 0
    assert p_plain._all_gather_outputs[0].data_ptr() == ptr_before
    assert p_plain._all_gather_outputs[0].untyped_storage().nbytes() == nbytes_before

    # Tensor-subclass param with _unsharded_inner_tensors delegates to original free.
    p_inner.free_unsharded_param()
    assert p_inner.free_calls == 1

    # release_fsdp2_static_all_gather_buffers frees the retained storage on sharded groups.
    monkeypatch.setattr(fsdp_mod, "fsdp2_param_groups", lambda _m: [z2_group])
    released = fsdp_mod.release_fsdp2_static_all_gather_buffers(nn.Module())
    assert released == 2
    assert p_plain.free_calls == 1
    assert p_plain._all_gather_outputs[0].untyped_storage().nbytes() == 0

    stats = fsdp_mod.get_fsdp_static_all_gather_stats()
    assert stats["wrapped_params"] == 2
    assert stats["reuse_skips"] == 1
    assert stats["releases"] == 2

    # reshard_fsdp2_modules releases retained buffers and re-arms static reuse afterward.
    p_plain._all_gather_outputs[0].untyped_storage().resize_(nbytes_before)
    reshard_called: list[bool] = []
    fake_mod = SimpleNamespace(reshard=lambda: reshard_called.append(True))
    monkeypatch.setattr(fsdp_mod, "fsdp2_modules", lambda _m: [fake_mod])
    fsdp_mod.reshard_fsdp2_modules(nn.Module())
    assert reshard_called == [True]
    assert p_plain._all_gather_outputs[0].untyped_storage().nbytes() == 0
    assert p_plain._halo_static_ag_active is True


# ---------------------------------------------------------------------------
# 4. Per-layer Mamba-2 CUDA graph pointer validation, fallback, and stats
# ---------------------------------------------------------------------------


def _make_fake_mixer() -> nn.Module:
    mixer = nn.Module()
    mixer.num_heads = 4
    mixer.head_dim = 8
    mixer.n_groups = 2
    mixer.ssm_state_size = 4
    mixer.chunk_size = 64
    mixer.time_step_limit = (0.0, float("inf"))
    d_inner = mixer.num_heads * mixer.head_dim
    conv_dim = d_inner + 2 * mixer.n_groups * mixer.ssm_state_size
    proj_dim = d_inner + conv_dim + mixer.num_heads
    hidden = 16
    mixer.in_proj = nn.Linear(hidden, proj_dim, bias=False)
    mixer.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=4, groups=conv_dim, bias=True)
    mixer.A_log = nn.Parameter(torch.zeros(mixer.num_heads))
    mixer.D = nn.Parameter(torch.ones(mixer.num_heads))
    mixer.dt_bias = nn.Parameter(torch.zeros(mixer.num_heads))
    mixer.norm = nn.Module()
    mixer.norm.weight = nn.Parameter(torch.ones(d_inner))
    mixer.norm.group_size = d_inner // mixer.n_groups
    mixer.norm.variance_epsilon = 1e-5
    mixer.out_proj = nn.Linear(d_inner, hidden, bias=False)
    return mixer


def test_mamba_graph_defaults_cpu_ineligible_and_lifecycle(monkeypatch):
    """Verify defaults, CPU ineligible skip, warmup -> capture -> hit -> pointer mismatch -> disable lifecycle."""
    mamba_graph_mod.clear_nemotron_mamba_graphs()
    mamba_graph_mod.reset_nemotron_mamba_graph_stats()
    for var in (
        "HALO_NEMOTRON_MAMBA_CUDA_GRAPH",
        "HALO_NEMOTRON_MAMBA_GRAPH_MAX_TOKENS",
        "HALO_NEMOTRON_MAMBA_GRAPH_WARMUP",
        "HALO_NEMOTRON_MAMBA_GRAPH_MAX_REBUILDS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert mamba_graph_mod.nemotron_mamba_cuda_graph_enabled() is False
    assert mamba_graph_mod.nemotron_mamba_graph_max_tokens() == 8192
    assert mamba_graph_mod.nemotron_mamba_graph_warmup_calls() == 2
    assert mamba_graph_mod.nemotron_mamba_graph_max_rebuilds() == 2

    mixer = _make_fake_mixer()
    block_norm_w = nn.Parameter(torch.ones(16))
    prev_res = torch.randn(1, 8, 16, requires_grad=True)
    hs = torch.randn(1, 8, 16, requires_grad=True)

    # Opt-in =1 exercises the CPU ineligible skip and capture/replay state machine.
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_CUDA_GRAPH", "1")
    # On CPU, maybe_run_graphed_add_rmsnorm_mamba_memopt cleanly returns None and increments ineligible_skips.
    assert mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5) is None
    assert mamba_graph_mod.get_nemotron_mamba_graph_stats()["ineligible_skips"] == 1

    # Mock CUDA eligibility + capture/replay to verify state machine on CPU.
    mamba_graph_mod.clear_nemotron_mamba_graphs()
    mamba_graph_mod.reset_nemotron_mamba_graph_stats()
    monkeypatch.setattr(
        mamba_graph_mod,
        "_is_plain_cuda_tensor",
        lambda t, *, require_contiguous=False: t is None or (isinstance(t, torch.Tensor) and (not require_contiguous or t.is_contiguous())),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    capture_count = 0
    replay_count = 0

    def _fake_capture(mixer_, prev_r, hs_, eps_, weights_, needs_, shape_key, weight_ptrs):
        nonlocal capture_count
        capture_count += 1
        return mamba_graph_mod._MambaGraphEntry(
            shape_key=shape_key,
            weight_ptrs=weight_ptrs,
            has_prev_res=prev_r is not None,
            static_prev_res=torch.zeros_like(prev_r) if prev_r is not None else None,
            static_hs=torch.zeros_like(hs_),
            static_out_res=torch.ones_like(hs_) if prev_r is not None else None,
            static_out_delta=torch.full_like(hs_, 2.0),
            static_saved=(),
            shared_bwd_io=mamba_graph_mod._SharedBwdIO(
                grad_upd=torch.zeros_like(hs_) if prev_r is not None else None,
                grad_delta=torch.zeros_like(hs_),
                out_grads=tuple(None for _ in range(11)),
            ),
            fwd_graph=SimpleNamespace(replay=lambda: None),
            bwd_graph=SimpleNamespace(replay=lambda: None),
        )

    def _fake_apply(prev_r, hs_, *rest):
        nonlocal replay_count
        replay_count += 1
        entry = rest[-1]
        return entry.static_out_res, entry.static_out_delta

    monkeypatch.setattr(mamba_graph_mod, "_capture_mamba_graphs", _fake_capture)
    monkeypatch.setattr(mamba_graph_mod._GraphedAddRMSNormMemOptMamba2, "apply", staticmethod(_fake_apply))

    # Calls 1 & 2: warmup skips (eager fallback).
    assert mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5) is None
    assert mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5) is None
    assert capture_count == 0
    assert mamba_graph_mod.get_nemotron_mamba_graph_stats()["warmup_skips"] == 2

    # Call 3: captures and replays immediately.
    out3 = mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5)
    assert out3 is not None and capture_count == 1 and replay_count == 1

    # Call 4 with identical weight pointers: direct hit.
    out4 = mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5)
    assert out4 is not None and capture_count == 1 and replay_count == 2

    # In-flight guard: active live token skips replay cleanly without clobbering saved tensors.
    token = mamba_graph_mod._InFlightToken()
    mamba_graph_mod._MIXER_STATES[id(mixer)].entry.active_token_ref = mamba_graph_mod.weakref.ref(token)  # type: ignore[union-attr]
    assert mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5) is None
    assert mamba_graph_mod.get_nemotron_mamba_graph_stats()["in_flight_skips"] == 1
    mamba_graph_mod._MIXER_STATES[id(mixer)].entry.active_token_ref = None  # type: ignore[union-attr]

    # Pointer mismatch: swap a weight to a new storage address -> immediate invalidation + eager fallback.
    new_in_proj_w = nn.Parameter(mixer.in_proj.weight.detach().clone())
    assert new_in_proj_w.data_ptr() != mixer.in_proj.weight.data_ptr()
    mixer.in_proj.weight = new_in_proj_w
    assert mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5) is None
    stats = mamba_graph_mod.get_nemotron_mamba_graph_stats()
    assert stats["pointer_mismatches"] == 1
    assert mamba_graph_mod._MIXER_STATES[id(mixer)].entry is None

    # Capture failure gracefully disables the mixer and falls back to eager without raising.
    mamba_graph_mod.clear_nemotron_mamba_graphs()
    mamba_graph_mod.reset_nemotron_mamba_graph_stats()
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_GRAPH_WARMUP", "0")
    monkeypatch.setattr(
        mamba_graph_mod,
        "_capture_mamba_graphs",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("simulated capture failure")),
    )
    assert mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5) is None
    fail_stats = mamba_graph_mod.get_nemotron_mamba_graph_stats()
    assert fail_stats["capture_failures"] == 1
    assert fail_stats["disabled_mixers"] == 1
    # Subsequent call stays disabled without retrying capture.
    assert mamba_graph_mod.maybe_run_graphed_add_rmsnorm_mamba_memopt(mixer, prev_res, hs, block_norm_w, 1e-5) is None
    assert mamba_graph_mod.get_nemotron_mamba_graph_stats()["capture_failures"] == 1

    mamba_graph_mod.clear_nemotron_mamba_graphs()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
