"""CPU unit tests for Phase 6A Nemotron EP8 overlap:
- Legacy V1 Hopper SM default (24) & ``resolved_num_sms`` tracking + ``dispatch_forward_async``
- Single-chunk Split-SharedMLP double overlap (``_NemotronAsyncMoERoutedAndShared``)
- Dual-chunk A/B DeepEP + RoutedExpert pipelining (``_NemotronDualChunkMoERoutedAndShared``)
- EP grad-sync bucket default (8)
"""

from __future__ import annotations

import inspect
import threading
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.families import nemotron_h as nemotron_ep_mod
from halo.distributed.expert_parallel.families.nemotron_h import (
    _NemotronAsyncMoERoutedAndShared,
    _NemotronDualChunkMoERoutedAndShared,
    flush_deferred_expert_wgrads,
    get_nemotron_deferred_wgrad_hits,
    moe_place_fast_scatter_enabled,
    nemotron_deferred_wgrad_scope,
    nemotron_fused_relu2_fwd_bwd_enabled,
    nemotron_save_relu2_small_enabled,
    reset_nemotron_deferred_wgrad_hits,
)
from halo.distributed.expert_parallel.moe_layer import grad_sync as grad_sync_mod
from halo.kernels.fused_rmsnorm_residual import fused_add_rmsnorm_with_rstd
from halo.kernels.moe_permute import padded_gather_reduce
from halo.kernels.moe_route_sort import counting_sort_forward_cuda
from halo.kernels.nemotron_mamba_memopt import resolve_mamba_memopt_mode
from halo.kernels.nemotron_memopt import (
    get_nemotron_memopt_hits,
    reset_nemotron_memopt_hits,
    should_recompute_up_layer,
)


class _MockEventOverlap:
    """Mock DeepEP ``EventOverlap`` verifying single-in-flight V1 buffer safety and wait discipline."""

    def __init__(self, op_name: str, backend: _MockDeepEPBackend) -> None:
        self.op_name = op_name
        self._backend = backend
        self.waited = False
        self.release_handle_seen: list[bool] = []
        self._pending_release = False

    def __call__(self, release_handle: bool = False) -> _MockEventOverlap:
        self._pending_release = bool(release_handle)
        self.release_handle_seen.append(bool(release_handle))
        return self

    def __enter__(self) -> _MockEventOverlap:
        self._backend.trace.append(f"enter:{self.op_name}")
        return self

    def __exit__(self, *exc: object) -> None:
        self.current_stream_wait(release_handle=self._pending_release)
        self._pending_release = False

    def current_stream_wait(self, release_handle: bool = False) -> None:
        if not self.waited:
            self.waited = True
            self._backend.on_event_wait(self.op_name)


class _MockDeepEPBackend:
    """Pure-CPU deterministic single-rank EP transport simulating DeepEP V1 dispatch/combine + nonlocal slots.

    Simulates a subset of global experts ``[0, num_local_experts)`` residing locally (and optionally remote experts
    ``>= num_local_experts`` that map to ``-1`` on local receive), enforcing that at most ONE async V1 comm op is
    in flight at any instant.
    """

    _is_legacy_v1 = False
    supports_async_overlap = True
    accepts_row_strided = False

    def __init__(
        self,
        num_local_experts: int,
        *,
        async_dispatch: bool = True,
        pad_extra_rows: int = 0,
        exact_counts_when_async: bool = False,
    ) -> None:
        self.num_local_experts = num_local_experts
        self.async_dispatch = async_dispatch
        self.pad_extra_rows = pad_extra_rows
        self.exact_counts_when_async = exact_counts_when_async
        self.in_flight: str | None = None
        self.trace: list[str] = []
        self.events: list[_MockEventOverlap] = []

    def _start_comm(self, op_name: str, *, is_async: bool) -> _MockEventOverlap | None:
        assert self.in_flight is None, (
            f"DeepEP V1 buffer race: launched {op_name} while {self.in_flight} was still in flight!"
        )
        self.trace.append(f"launch:{op_name}")
        if is_async:
            self.in_flight = op_name
            evt = _MockEventOverlap(op_name, self)
            self.events.append(evt)
            return evt
        self.trace.append(f"done:{op_name}")
        return None

    def on_event_wait(self, op_name: str) -> None:
        assert self.in_flight == op_name, f"Expected {op_name} in flight, saw {self.in_flight}"
        self.in_flight = None
        self.trace.append(f"done:{op_name}")

    def _build_dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, *, is_async: bool):
        n_rows, top_k = topk_idx.shape
        # Local experts are [0, num_local_experts); remote experts (>= num_local_experts) become -1 on local rank.
        local_mask = (topk_idx >= 0) & (topk_idx < self.num_local_experts)
        recv_ti = torch.where(local_mask, topk_idx, torch.full_like(topk_idx, -1))
        recv_tw = torch.where(local_mask, topk_weights, torch.zeros_like(topk_weights))
        recv_x = x.clone()

        if is_async and not self.exact_counts_when_async:
            if self.pad_extra_rows > 0:
                pad_x = torch.zeros((self.pad_extra_rows, x.shape[-1]), dtype=x.dtype, device=x.device)
                pad_ti = torch.full((self.pad_extra_rows, top_k), -1, dtype=topk_idx.dtype, device=topk_idx.device)
                pad_tw = torch.zeros((self.pad_extra_rows, top_k), dtype=topk_weights.dtype, device=topk_weights.device)
                recv_x = torch.cat((recv_x, pad_x), dim=0)
                recv_ti = torch.cat((recv_ti, pad_ti), dim=0)
                recv_tw = torch.cat((recv_tw, pad_tw), dim=0)
            recv_counts = None
        else:
            counts = [int((recv_ti == e).sum().item()) for e in range(self.num_local_experts)]
            recv_counts = tuple(counts)

        handle = {"n_rows": n_rows, "local_mask": local_mask, "recv_rows": recv_x.shape[0]}
        evt = self._start_comm("dispatch_fwd", is_async=is_async)
        return recv_x, recv_ti, recv_tw, handle, recv_counts, evt

    def dispatch_forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        recv_x, recv_ti, recv_tw, handle, recv_counts, _ = self._build_dispatch(x, topk_idx, topk_weights, is_async=False)
        return recv_x, recv_ti, recv_tw, handle, recv_counts

    def dispatch_forward_async(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        return self._build_dispatch(x, topk_idx, topk_weights, is_async=self.async_dispatch)

    def combine_forward_async(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: dict[str, Any]):
        evt = self._start_comm("combine_fwd", is_async=True)
        out = x[: handle["n_rows"]].clone()
        return out, evt

    def combine_backward_async(self, grad_combined_x: torch.Tensor, handle: dict[str, Any]):
        evt = self._start_comm("combine_bwd", is_async=True)
        n_rows = handle["n_rows"]
        recv_rows = handle["recv_rows"]
        if recv_rows > n_rows:
            pad = torch.zeros(
                (recv_rows - n_rows, grad_combined_x.shape[-1]),
                dtype=grad_combined_x.dtype,
                device=grad_combined_x.device,
            )
            grad_unperm = torch.cat((grad_combined_x, pad), dim=0)
        else:
            grad_unperm = grad_combined_x.clone()
        return grad_unperm, evt

    def dispatch_backward_async(
        self, grad_recv_x: torch.Tensor, grad_recv_topk_weights: torch.Tensor | None, handle: dict[str, Any]
    ):
        evt = self._start_comm("dispatch_bwd", is_async=True)
        n_rows = handle["n_rows"]
        grad_x = grad_recv_x[:n_rows].clone()
        grad_w = None
        if grad_recv_topk_weights is not None:
            grad_w = torch.where(
                handle["local_mask"],
                grad_recv_topk_weights[:n_rows],
                torch.zeros_like(grad_recv_topk_weights[:n_rows]),
            )
        return grad_x, grad_w, evt


def _eager_nemotron_moe_and_shared(
    flat: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    shared_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    num_local_experts: int,
) -> torch.Tensor:
    """Exact eager reference for local routed experts ``[0, num_local_experts)`` + SharedMLP."""
    n_tokens, hidden = flat.shape
    routed = torch.zeros((n_tokens, hidden), dtype=flat.dtype, device=flat.device)
    for e in range(num_local_experts):
        pos = (experts == e).nonzero(as_tuple=False)
        if pos.numel() == 0:
            continue
        tok_idx = pos[:, 0]
        k_idx = pos[:, 1]
        x_e = flat[tok_idx]
        w_e = weights[tok_idx, k_idx].to(flat.dtype).unsqueeze(-1)
        h_e = torch.mm(x_e, up_proj[e])
        a_e = F.relu(h_e.float()).square().to(flat.dtype)
        y_e = torch.mm(a_e, down_proj[e]) * w_e
        routed = routed.index_add(0, tok_idx, y_e)
    sh = torch.mm(flat, shared_up_w.t())
    sa = F.relu(sh.float()).square().to(flat.dtype)
    shared = torch.mm(sa, shared_down_w.t())
    return routed + shared


def _make_problem(
    n_tokens: int,
    hidden: int = 32,
    inter: int = 24,
    shared_inter: int = 20,
    num_local_experts: int = 4,
    num_global_experts: int = 6,
    top_k: int = 2,
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
):
    g = torch.Generator().manual_seed(seed)
    flat = torch.randn((n_tokens, hidden), generator=g, dtype=dtype) * 0.5
    # Distinct top_k experts per token (can include remote experts >= num_local_experts).
    scores = torch.randn((n_tokens, num_global_experts), generator=g, dtype=torch.float32)
    raw_w, experts = scores.topk(top_k, dim=-1)
    weights = F.softmax(raw_w, dim=-1).to(dtype)
    up_proj = torch.randn((num_local_experts, hidden, inter), generator=g, dtype=dtype) * 0.25
    down_proj = torch.randn((num_local_experts, inter, hidden), generator=g, dtype=dtype) * 0.25
    shared_up_w = torch.randn((shared_inter, hidden), generator=g, dtype=dtype) * 0.25
    shared_down_w = torch.randn((hidden, shared_inter), generator=g, dtype=dtype) * 0.25
    grad_out = torch.randn((n_tokens, hidden), generator=g, dtype=dtype) * 0.5
    return flat, experts, weights, up_proj, down_proj, shared_up_w, shared_down_w, grad_out


def test_legacy_backend_hopper_sms_default_24_and_dispatch_forward_async(monkeypatch):
    """Hopper default SMS is 24, stored on ``resolved_num_sms``; ``dispatch_forward_async`` uses ``async_finish=True``
    when ``num_worst_tokens > 0`` and falls back to sync when ``num_worst_tokens == 0``."""
    sms_calls: list[int] = []
    dispatch_calls: list[dict[str, Any]] = []

    class _FakeCfg:
        def get_nvl_buffer_size_hint(self, hidden_bytes: int, ep_size: int) -> int:
            return hidden_bytes * ep_size * 4

    class _FakeEvt:
        pass

    class _FakeBuffer:
        def __init__(self, *args, **kwargs) -> None:
            pass

        @classmethod
        def set_num_sms(cls, n: int) -> None:
            sms_calls.append(n)

        @classmethod
        def get_dispatch_config(cls, ep_size: int) -> _FakeCfg:
            return _FakeCfg()

        @classmethod
        def get_combine_config(cls, ep_size: int) -> _FakeCfg:
            return _FakeCfg()

        @classmethod
        def capture(cls) -> str:
            return "captured_evt"

        def get_dispatch_layout(self, topk_idx, num_experts):
            return ("npr", "nprd", "npe", "in_rank", None)

        def dispatch(self, x, **kwargs):
            dispatch_calls.append(kwargs)
            nwt = kwargs.get("num_worst_tokens", 0)
            recv_counts = [] if nwt > 0 else [3, 1]
            evt = _FakeEvt() if kwargs.get("async_finish", False) else None
            return (x, kwargs["topk_idx"], kwargs["topk_weights"], recv_counts, ("h",), evt)

    fake_dep = SimpleNamespace(Buffer=_FakeBuffer)
    monkeypatch.setattr(backends_mod, "deep_ep", lambda: fake_dep)
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", 0)
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.delenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_WORST_TOKENS", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS", raising=False)

    fake_group = object()
    disp = SimpleNamespace(ep_size=8, num_experts=16, dispatch_group=fake_group, spans_domains=False, hidden_dim=2688)
    backend = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    assert backend.resolved_num_sms is None
    backend.ensure(4096, 6, deterministic=False)
    assert sms_calls == [64]
    assert backend.resolved_num_sms == 64

    # Env override still works
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", "48")
    backend2 = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    backend2.ensure(4096, 6, deterministic=False)
    assert sms_calls == [64, 48]
    assert backend2.resolved_num_sms == 48

    # dispatch_forward_async: async when num_worst_tokens > 0, sync fallback when 0
    x = torch.zeros(4, 8)
    ti = torch.zeros(4, 2, dtype=torch.long)
    tw = torch.ones(4, 2)
    backend._enable_async_worst_tokens = True
    prev_open = capacity_scope.open_forwards
    capacity_scope.clear()
    try:
        capacity_scope.open_forwards = 1
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 2, 4096)
        _, _, _, _, rc, evt = backend.dispatch_forward_async(x, ti, tw)
        assert rc is None
        assert isinstance(evt, _FakeEvt)
        assert backend._allow_sync_free_counts is True
        assert dispatch_calls[-1]["num_worst_tokens"] == 8 * 4096
        assert dispatch_calls[-1]["previous_event"] == "captured_evt"
        assert dispatch_calls[-1]["async_finish"] is True

        # Large batch (> 4096): num_worst_tokens == 0 -> sync fallback by default (returns exact counts, event=None)
        monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH", raising=False)
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 2, 49152)
        _, _, _, _, rc2, evt2 = backend.dispatch_forward_async(x, ti, tw)
        assert rc2 == (3, 1)
        assert evt2 is None
        assert backend._allow_sync_free_counts is False
        assert "num_worst_tokens" not in dispatch_calls[-1]
        assert "async_finish" not in dispatch_calls[-1]

        # Opt-in HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH=1 enables async large dispatch returning event
        monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH", "1")
        _, _, _, _, rc3, evt3 = backend.dispatch_forward_async(x, ti, tw)
        assert rc3 == (3, 1)
        assert isinstance(evt3, _FakeEvt)
        assert backend._allow_sync_free_counts is False
        assert dispatch_calls[-1]["previous_event"] == "captured_evt"
        assert dispatch_calls[-1]["async_finish"] is True
    finally:
        capacity_scope.open_forwards = prev_open
        capacity_scope.clear()


def test_grad_sync_bucket_layers_default_8(monkeypatch):
    monkeypatch.delenv("HALO_EP_GRAD_SYNC_BUCKET_LAYERS", raising=False)
    assert grad_sync_mod.ep_grad_sync_bucket_layers() == 8
    monkeypatch.setenv("HALO_EP_GRAD_SYNC_BUCKET_LAYERS", "4")
    assert grad_sync_mod.ep_grad_sync_bucket_layers() == 4


@pytest.mark.parametrize("async_dispatch", [True, False])
@pytest.mark.parametrize("recompute_up", [False, True])
@pytest.mark.parametrize("recompute_shared_h", [False, True])
def test_single_chunk_split_shared_mlp_parity(
    monkeypatch, async_dispatch: bool, recompute_up: bool, recompute_shared_h: bool
):
    """Single-chunk ``_NemotronAsyncMoERoutedAndShared`` matches eager forward & backward with async or sync dispatch."""
    monkeypatch.delenv("HALO_NEMOTRON_ASYNC_DISPATCH_OVERLAP", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_ASYNC_MOE_DEFER_DW_UP", raising=False)
    reset_nemotron_memopt_hits()

    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=12, num_local_experts=num_local, num_global_experts=6, dtype=torch.float32, seed=42
    )

    # Eager reference
    ref_tensors = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    ref_out = _eager_nemotron_moe_and_shared(
        ref_tensors[0], experts, ref_tensors[1], ref_tensors[2], ref_tensors[3], ref_tensors[4], ref_tensors[5], num_local
    )
    ref_out.backward(grad_out)

    # Single-chunk async overlap
    backend = _MockDeepEPBackend(num_local, async_dispatch=async_dispatch, pad_extra_rows=4 if async_dispatch else 0)
    cand_tensors = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    cand_out = _NemotronAsyncMoERoutedAndShared.apply(
        cand_tensors[0],
        experts,
        cand_tensors[1],
        cand_tensors[2],
        cand_tensors[3],
        cand_tensors[4],
        cand_tensors[5],
        backend,
        num_local,
        torch.float32,
        0,
        False,
        101,
        recompute_up,
        recompute_shared_h,
    )
    cand_out.backward(grad_out)

    torch.testing.assert_close(cand_out, ref_out, atol=1e-5, rtol=1e-5)
    for name, ref_t, cand_t in zip(
        ("flat", "weights", "up_proj", "down_proj", "shared_up_w", "shared_down_w"),
        ref_tensors,
        cand_tensors,
        strict=True,
    ):
        assert cand_t.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(cand_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {name}")

    hits = get_nemotron_memopt_hits()
    assert hits["async_dispatch_overlap"] == (1 if async_dispatch else 0)
    assert backend.in_flight is None
    assert all(ev.waited for ev in backend.events)


@pytest.mark.parametrize("n_tokens", [16, 17])
@pytest.mark.parametrize("recompute_up", [False, True])
@pytest.mark.parametrize("recompute_shared_h", [False, True])
def test_dual_chunk_forward_backward_parity_and_schedule(
    n_tokens: int, recompute_up: bool, recompute_shared_h: bool
):
    """Dual-chunk ``_NemotronDualChunkMoERoutedAndShared`` matches eager on even & odd N and obeys V1 single-in-flight."""
    reset_nemotron_memopt_hits()
    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=n_tokens, num_local_experts=num_local, num_global_experts=6, dtype=torch.float32, seed=77 + n_tokens
    )

    ref_tensors = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    ref_out = _eager_nemotron_moe_and_shared(
        ref_tensors[0], experts, ref_tensors[1], ref_tensors[2], ref_tensors[3], ref_tensors[4], ref_tensors[5], num_local
    )
    ref_out.backward(grad_out)

    backend = _MockDeepEPBackend(num_local, async_dispatch=False)
    cand_tensors = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    cand_out = _NemotronDualChunkMoERoutedAndShared.apply(
        cand_tensors[0],
        experts,
        cand_tensors[1],
        cand_tensors[2],
        cand_tensors[3],
        cand_tensors[4],
        cand_tensors[5],
        backend,
        num_local,
        torch.float32,
        0,
        202,
        recompute_up,
        recompute_shared_h,
    )
    cand_out.backward(grad_out)

    torch.testing.assert_close(cand_out, ref_out, atol=1e-5, rtol=1e-5)
    for name, ref_t, cand_t in zip(
        ("flat", "weights", "up_proj", "down_proj", "shared_up_w", "shared_down_w"),
        ref_tensors,
        cand_tensors,
        strict=True,
    ):
        assert cand_t.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(cand_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {name}")

    hits = get_nemotron_memopt_hits()
    assert hits["dual_chunk_moe_fwd"] == 1
    assert backend.in_flight is None
    # Verify exact DeepEP comm sequence: 2 sync dispatches + 2 async combines in fwd, 2 async cb + 2 async db in bwd.
    launch_ops = [entry.split(":", 1)[1] for entry in backend.trace if entry.startswith("launch:")]
    assert launch_ops == [
        "dispatch_fwd",
        "dispatch_fwd",
        "combine_fwd",
        "combine_fwd",
        "combine_bwd",
        "combine_bwd",
        "dispatch_bwd",
        "dispatch_bwd",
    ]
    assert len(backend.events) == 6
    assert all(ev.waited for ev in backend.events)


@pytest.mark.parametrize(
    "grad_flags",
    [
        # Flags order: flat, weights, up_proj, down_proj, shared_up_w, shared_down_w.
        (False, True, True, True, True, True),
        (True, False, True, True, True, True),
        (True, True, False, False, True, True),
        (True, True, True, True, False, False),
        (False, False, False, False, False, True),
        (False, False, False, False, True, False),
        (False, False, True, True, False, False),
    ],
)
def test_dual_chunk_needs_input_grad_combinations(grad_flags: tuple[bool, bool, bool, bool, bool, bool]):
    """Dual-chunk backward handles every ``needs_input_grad`` mask without crashes or grad drift."""
    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=15, num_local_experts=num_local, num_global_experts=6, dtype=torch.float32, seed=99
    )

    ref_tensors = [
        t.clone().requires_grad_(req)
        for t, req in zip((flat, weights, up_p, down_p, su_w, sd_w), grad_flags, strict=True)
    ]
    ref_out = _eager_nemotron_moe_and_shared(
        ref_tensors[0], experts, ref_tensors[1], ref_tensors[2], ref_tensors[3], ref_tensors[4], ref_tensors[5], num_local
    )
    ref_out.backward(grad_out)

    backend = _MockDeepEPBackend(num_local, async_dispatch=False)
    cand_tensors = [
        t.clone().requires_grad_(req)
        for t, req in zip((flat, weights, up_p, down_p, su_w, sd_w), grad_flags, strict=True)
    ]
    cand_out = _NemotronDualChunkMoERoutedAndShared.apply(
        cand_tensors[0],
        experts,
        cand_tensors[1],
        cand_tensors[2],
        cand_tensors[3],
        cand_tensors[4],
        cand_tensors[5],
        backend,
        num_local,
        torch.float32,
        0,
        303,
        True,
        True,
    )
    cand_out.backward(grad_out)

    torch.testing.assert_close(cand_out, ref_out, atol=1e-5, rtol=1e-5)
    for name, req, ref_t, cand_t in zip(
        ("flat", "weights", "up_proj", "down_proj", "shared_up_w", "shared_down_w"),
        grad_flags,
        ref_tensors,
        cand_tensors,
        strict=True,
    ):
        if req:
            assert cand_t.grad is not None, f"Missing grad for {name}"
            torch.testing.assert_close(cand_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {name}")
        else:
            assert cand_t.grad is None, f"Unexpected grad for {name}"


def test_dual_chunk_bf16_lossless_parity():
    """Verify BF16 pure-lossless parity between single-chunk, dual-chunk, and eager."""
    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=18, num_local_experts=num_local, num_global_experts=6, dtype=torch.bfloat16, seed=314
    )

    ref_t = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    ref_out = _eager_nemotron_moe_and_shared(
        ref_t[0], experts, ref_t[1], ref_t[2], ref_t[3], ref_t[4], ref_t[5], num_local
    )
    ref_out.backward(grad_out)

    s_backend = _MockDeepEPBackend(num_local, async_dispatch=True, pad_extra_rows=2)
    s_t = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    s_out = _NemotronAsyncMoERoutedAndShared.apply(
        s_t[0], experts, s_t[1], s_t[2], s_t[3], s_t[4], s_t[5], s_backend, num_local, torch.bfloat16, 0, False, 401, False, False
    )
    s_out.backward(grad_out)

    d_backend = _MockDeepEPBackend(num_local, async_dispatch=False)
    d_t = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    d_out = _NemotronDualChunkMoERoutedAndShared.apply(
        d_t[0], experts, d_t[1], d_t[2], d_t[3], d_t[4], d_t[5], d_backend, num_local, torch.bfloat16, 0, 402, True, True
    )
    d_out.backward(grad_out)

    torch.testing.assert_close(s_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(d_out, ref_out, atol=2e-2, rtol=2e-2)
    for name, rt, st, dt in zip(
        ("flat", "weights", "up_proj", "down_proj", "shared_up_w", "shared_down_w"),
        ref_t,
        s_t,
        d_t,
        strict=True,
    ):
        torch.testing.assert_close(st.grad, rt.grad, atol=3e-2, rtol=3e-2, msg=f"Single-chunk BF16 mismatch: {name}")
        torch.testing.assert_close(dt.grad, rt.grad, atol=3e-2, rtol=3e-2, msg=f"Dual-chunk BF16 mismatch: {name}")


def test_async_dispatch_overlap_kill_switch(monkeypatch):
    """``HALO_NEMOTRON_ASYNC_DISPATCH_OVERLAP=0`` routes single-chunk through sync ``dispatch_forward``."""
    monkeypatch.setenv("HALO_NEMOTRON_ASYNC_DISPATCH_OVERLAP", "0")
    reset_nemotron_memopt_hits()
    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=8, num_local_experts=num_local, num_global_experts=4, dtype=torch.float32, seed=7
    )
    backend = _MockDeepEPBackend(num_local, async_dispatch=True)
    t = [x.clone().requires_grad_(True) for x in (flat, weights, up_p, down_p, su_w, sd_w)]
    out = _NemotronAsyncMoERoutedAndShared.apply(
        t[0], experts, t[1], t[2], t[3], t[4], t[5], backend, num_local, torch.float32, 0, False, 501, False, False
    )
    out.backward(grad_out)
    assert get_nemotron_memopt_hits()["async_dispatch_overlap"] == 0
    # dispatch_fwd was sync, combine_fwd/combine_bwd/dispatch_bwd were async (3 events).
    assert len(backend.events) == 3


def test_nemotron_layer_dual_chunk_gating(monkeypatch):
    """Verify ``EPNemotronHMoELayer._dispatch_compute_combine_shared`` dispatches to dual-chunk vs single-chunk."""
    called: list[str] = []

    def _fake_dual(*args):
        called.append("dual")
        return torch.zeros_like(args[0])

    def _fake_single(*args):
        called.append("single")
        return torch.zeros_like(args[0])

    monkeypatch.setattr(_NemotronDualChunkMoERoutedAndShared, "apply", staticmethod(_fake_dual))
    monkeypatch.setattr(_NemotronAsyncMoERoutedAndShared, "apply", staticmethod(_fake_single))
    monkeypatch.setenv("HALO_NEMOTRON_MOE_DUAL_CHUNK", "1")
    monkeypatch.setenv("HALO_NEMOTRON_MOE_DUAL_CHUNK_MIN_TOKENS", "16")

    shared_mod = SimpleNamespace(
        up_proj=SimpleNamespace(weight=torch.zeros(8, 8)),
        down_proj=SimpleNamespace(weight=torch.zeros(8, 8)),
    )
    fake_layer = SimpleNamespace(
        _shared_expert_attr="shared_experts",
        shared_experts=shared_mod,
        _can_async_moe_overlap=lambda flat, sm: True,
        _warm_expert_kernels=lambda *a, **kw: None,
        _record_expert_load=lambda *a, **kw: None,
        _rank_uniform_dispatch_input=lambda flat, w: flat,
        dispatcher=SimpleNamespace(
            _ensure_buffer=lambda *a, **kw: None,
            backend=SimpleNamespace(_is_legacy_v1=True),
        ),
        _pre_dispatch_tokens=16,
        _wire_padded_cols=lambda h: 0,
        up_proj=torch.zeros(2, 8, 8),
        down_proj=torch.zeros(2, 8, 8),
        experts_per_rank=2,
    )

    flat16 = torch.zeros(16, 8)
    exp16 = torch.zeros(16, 2, dtype=torch.long)
    w16 = torch.ones(16, 2)
    nemotron_ep_mod.EPNemotronHMoELayer._dispatch_compute_combine_shared(
        fake_layer, flat16, exp16, w16, torch.float32, torch.Size([1, 16, 8]), lambda: flat16  # type: ignore[arg-type]
    )
    assert called == ["dual"]

    # Below threshold -> single-chunk
    flat8 = torch.zeros(8, 8)
    exp8 = torch.zeros(8, 2, dtype=torch.long)
    w8 = torch.ones(8, 2)
    nemotron_ep_mod.EPNemotronHMoELayer._dispatch_compute_combine_shared(
        fake_layer, flat8, exp8, w8, torch.float32, torch.Size([1, 8, 8]), lambda: flat8  # type: ignore[arg-type]
    )
    assert called == ["dual", "single"]

    # Default (unset) -> single-chunk (opt-in on Hopper due to persistent-CTA grouped_mm contention)
    monkeypatch.delenv("HALO_NEMOTRON_MOE_DUAL_CHUNK", raising=False)
    nemotron_ep_mod.EPNemotronHMoELayer._dispatch_compute_combine_shared(
        fake_layer, flat16, exp16, w16, torch.float32, torch.Size([1, 16, 8]), lambda: flat16  # type: ignore[arg-type]
    )
    assert called == ["dual", "single", "single"]


@pytest.mark.parametrize("recompute_up", [False, True])
@pytest.mark.parametrize("recompute_shared_h", [False, True])
def test_single_chunk_async_large_dispatch_with_exact_counts_parity(
    monkeypatch, recompute_up: bool, recompute_shared_h: bool
):
    """Phase 7: ``_NemotronAsyncMoERoutedAndShared`` handles ``(recv_counts is not None, disp_evt is not None)``
    (large-batch ``49k`` async dispatch with exact counts) with exact forward/backward parity and 4 overlapped events."""
    monkeypatch.delenv("HALO_NEMOTRON_ASYNC_DISPATCH_OVERLAP", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_ASYNC_MOE_DEFER_DW_UP", raising=False)
    reset_nemotron_memopt_hits()

    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=16, num_local_experts=num_local, num_global_experts=6, dtype=torch.float32, seed=271
    )

    ref_tensors = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    ref_out = _eager_nemotron_moe_and_shared(
        ref_tensors[0], experts, ref_tensors[1], ref_tensors[2], ref_tensors[3], ref_tensors[4], ref_tensors[5], num_local
    )
    ref_out.backward(grad_out)

    backend = _MockDeepEPBackend(num_local, async_dispatch=True, exact_counts_when_async=True)
    cand_tensors = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    cand_out = _NemotronAsyncMoERoutedAndShared.apply(
        cand_tensors[0],
        experts,
        cand_tensors[1],
        cand_tensors[2],
        cand_tensors[3],
        cand_tensors[4],
        cand_tensors[5],
        backend,
        num_local,
        torch.float32,
        0,
        False,
        701,
        recompute_up,
        recompute_shared_h,
    )
    cand_out.backward(grad_out)

    torch.testing.assert_close(cand_out, ref_out, atol=1e-5, rtol=1e-5)
    for name, ref_t, cand_t in zip(
        ("flat", "weights", "up_proj", "down_proj", "shared_up_w", "shared_down_w"),
        ref_tensors,
        cand_tensors,
        strict=True,
    ):
        assert cand_t.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(cand_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {name}")

    hits = get_nemotron_memopt_hits()
    assert hits["async_dispatch_overlap"] == 1
    assert backend.in_flight is None
    assert len(backend.events) == 4
    assert all(ev.waited for ev in backend.events)


def test_place_fast_scatter_signature_flag_and_unsorted_inv_map_equivalence(monkeypatch):
    """Phase 7B: ``counting_sort_forward_cuda`` defaults ``sorted_inv_map=True``, ``moe_place_fast_scatter_enabled``
    defaults ``True``, and unsorted ``inv_map`` matches sorted ``inv_map`` under ``padded_gather_reduce``."""
    sig = inspect.signature(counting_sort_forward_cuda)
    assert "sorted_inv_map" in sig.parameters
    assert sig.parameters["sorted_inv_map"].default is True

    monkeypatch.delenv("HALO_MOE_PLACE_FAST_SCATTER", raising=False)
    assert moe_place_fast_scatter_enabled() is True
    monkeypatch.setenv("HALO_MOE_PLACE_FAST_SCATTER", "0")
    assert moe_place_fast_scatter_enabled() is False

    # Construct routing with mixed local and non-local (-1) slots in unsorted expert order.
    g = torch.Generator().manual_seed(909)
    n_rows, top_k, num_local, hidden = 20, 4, 4, 16
    experts = torch.tensor(
        [
            [3, -1, 0, 2],
            [-1, 2, -1, 1],
            [1, 0, 3, -1],
            [-1, -1, -1, -1],
        ]
        * 5,
        dtype=torch.long,
    )
    weights = torch.rand((n_rows, top_k), generator=g, dtype=torch.float32)

    s_tok_s, s_w_s, s_eid_s, offs_s, inv_sorted, dest_s = nemotron_ep_mod._cpu_counting_sort_forward(
        experts, weights, num_local, None, allow_nonlocal=True, out_weight_dtype=torch.float32, sorted_inv_map=True
    )
    s_tok_u, s_w_u, s_eid_u, offs_u, inv_unsorted, dest_u = nemotron_ep_mod._cpu_counting_sort_forward(
        experts, weights, num_local, None, allow_nonlocal=True, out_weight_dtype=torch.float32, sorted_inv_map=False
    )

    assert torch.equal(s_tok_s, s_tok_u)
    assert torch.equal(s_w_s, s_w_u)
    assert torch.equal(s_eid_s, s_eid_u)
    assert torch.equal(offs_s, offs_u)
    assert torch.equal(dest_s, dest_u)
    # Unsorted inv_map contains the exact same multiset of indices/sentinels per row (and is genuinely unsorted).
    assert torch.equal(inv_unsorted.sort(dim=1).values, inv_sorted)
    assert not torch.equal(inv_unsorted, inv_sorted)

    src = torch.randn((s_tok_s.shape[0], hidden), generator=g, dtype=torch.float32)
    out_sorted = padded_gather_reduce(src, inv_sorted, s_w_s)
    out_unsorted = padded_gather_reduce(src, inv_unsorted, s_w_u)
    torch.testing.assert_close(out_unsorted, out_sorted, atol=1e-6, rtol=1e-6)

    out_sorted_nw = padded_gather_reduce(src, inv_sorted)
    out_unsorted_nw = padded_gather_reduce(src, inv_unsorted)
    torch.testing.assert_close(out_unsorted_nw, out_sorted_nw, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("fast_scatter", [True, False])
def test_phase7b_relu2_saved_a_and_fused_fwd_bwd_parity(monkeypatch, fast_scatter: bool):
    """Phase 7B: verify flags, hit counters, and exact gradient parity across saved-``a`` small-batch path,
    fused ``_relu2_fwd_bwd_and_router_wgrad`` path, and legacy fallback path."""
    monkeypatch.setenv("HALO_MOE_PLACE_FAST_SCATTER", "1" if fast_scatter else "0")
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_RELU2_FWD_BWD", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_SAVE_RELU2_SMALL", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_SAVE_RELU2_MAX_TOKENS", raising=False)

    assert nemotron_fused_relu2_fwd_bwd_enabled() is True
    assert nemotron_save_relu2_small_enabled(4096) is True
    assert nemotron_save_relu2_small_enabled(8192) is True
    assert nemotron_save_relu2_small_enabled(16384) is False

    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=14, num_local_experts=num_local, num_global_experts=6, dtype=torch.float32, seed=707
    )

    ref_t = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
    ref_out = _eager_nemotron_moe_and_shared(
        ref_t[0], experts, ref_t[1], ref_t[2], ref_t[3], ref_t[4], ref_t[5], num_local
    )
    ref_out.backward(grad_out)

    def _run_mode(*, save_small: bool, fused_relu2: bool, recompute_up: bool):
        monkeypatch.setenv("HALO_NEMOTRON_SAVE_RELU2_SMALL", "1" if save_small else "0")
        monkeypatch.setenv("HALO_NEMOTRON_FUSED_RELU2_FWD_BWD", "1" if fused_relu2 else "0")
        reset_nemotron_memopt_hits()
        backend = _MockDeepEPBackend(num_local, async_dispatch=True, exact_counts_when_async=True)
        cand_t = [t.clone().requires_grad_(True) for t in (flat, weights, up_p, down_p, su_w, sd_w)]
        out = _NemotronAsyncMoERoutedAndShared.apply(
            cand_t[0],
            experts,
            cand_t[1],
            cand_t[2],
            cand_t[3],
            cand_t[4],
            cand_t[5],
            backend,
            num_local,
            torch.float32,
            0,
            False,
            710,
            recompute_up,
            False,
        )
        out.backward(grad_out)
        return out, cand_t, get_nemotron_memopt_hits()

    # 1. Small-batch saved_a path (save_small=True, recompute_up=False)
    out_sa, t_sa, hits_sa = _run_mode(save_small=True, fused_relu2=True, recompute_up=False)
    assert hits_sa["save_relu2_small"] == 1
    assert hits_sa["fused_relu2_fwd_bwd"] == 0

    # 2. Fused relu2 fwd+bwd path (save_small=False, fused_relu2=True, recompute_up=False)
    out_fb, t_fb, hits_fb = _run_mode(save_small=False, fused_relu2=True, recompute_up=False)
    assert hits_fb["save_relu2_small"] == 0
    assert hits_fb["fused_relu2_fwd_bwd"] == 1

    # 3. Fused relu2 fwd+bwd path with recompute_up=True (ignores save_small even when True)
    out_fbr, t_fbr, hits_fbr = _run_mode(save_small=True, fused_relu2=True, recompute_up=True)
    assert hits_fbr["save_relu2_small"] == 0
    assert hits_fbr["fused_relu2_fwd_bwd"] == 1

    # 4. Legacy path (both off)
    out_leg, t_leg, hits_leg = _run_mode(save_small=False, fused_relu2=False, recompute_up=False)
    assert hits_leg["save_relu2_small"] == 0
    assert hits_leg["fused_relu2_fwd_bwd"] == 0

    for label, cand_out, cand_t in (
        ("saved_a", out_sa, t_sa),
        ("fused_fwd_bwd", out_fb, t_fb),
        ("fused_fwd_bwd_recompute_up", out_fbr, t_fbr),
        ("legacy", out_leg, t_leg),
    ):
        torch.testing.assert_close(cand_out, ref_out, atol=1e-5, rtol=1e-5, msg=f"Forward mismatch ({label})")
        for name, rt, ct in zip(
            ("flat", "weights", "up_proj", "down_proj", "shared_up_w", "shared_down_w"),
            ref_t,
            cand_t,
            strict=True,
        ):
            torch.testing.assert_close(ct.grad, rt.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch ({label}) on {name}")
        # Verify exact match against legacy path too
        for name, lt, ct in zip(
            ("flat", "weights", "up_proj", "down_proj", "shared_up_w", "shared_down_w"),
            t_leg,
            cand_t,
            strict=True,
        ):
            torch.testing.assert_close(ct.grad, lt.grad, atol=1e-5, rtol=1e-5, msg=f"Legacy mismatch ({label}) on {name}")


@pytest.mark.parametrize("save_small", [True, False])
@pytest.mark.parametrize(
    "grad_flags",
    [
        # Flags order: flat, weights, up_proj, down_proj, shared_up_w, shared_down_w.
        (True, True, True, False, True, True),
        (False, False, False, True, False, False),
        (False, True, False, True, False, False),
        (True, False, True, True, False, False),
    ],
)
def test_phase7b_partial_grad_masks_saved_a_and_fused(
    monkeypatch, save_small: bool, grad_flags: tuple[bool, bool, bool, bool, bool, bool]
):
    """Verify partial ``needs_input_grad`` combinations on both saved-``a`` and fused ``relu2`` backward paths."""
    monkeypatch.setenv("HALO_NEMOTRON_SAVE_RELU2_SMALL", "1" if save_small else "0")
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_RELU2_FWD_BWD", "1")
    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=12, num_local_experts=num_local, num_global_experts=6, dtype=torch.float32, seed=811
    )

    ref_t = [
        t.clone().requires_grad_(req)
        for t, req in zip((flat, weights, up_p, down_p, su_w, sd_w), grad_flags, strict=True)
    ]
    ref_out = _eager_nemotron_moe_and_shared(
        ref_t[0], experts, ref_t[1], ref_t[2], ref_t[3], ref_t[4], ref_t[5], num_local
    )
    ref_out.backward(grad_out)

    backend = _MockDeepEPBackend(num_local, async_dispatch=True, pad_extra_rows=2)
    cand_t = [
        t.clone().requires_grad_(req)
        for t, req in zip((flat, weights, up_p, down_p, su_w, sd_w), grad_flags, strict=True)
    ]
    cand_out = _NemotronAsyncMoERoutedAndShared.apply(
        cand_t[0],
        experts,
        cand_t[1],
        cand_t[2],
        cand_t[3],
        cand_t[4],
        cand_t[5],
        backend,
        num_local,
        torch.float32,
        0,
        False,
        812,
        False,
        False,
    )
    cand_out.backward(grad_out)

    torch.testing.assert_close(cand_out, ref_out, atol=1e-5, rtol=1e-5)
    for name, req, rt, ct in zip(
        ("flat", "weights", "up_proj", "down_proj", "shared_up_w", "shared_down_w"),
        grad_flags,
        ref_t,
        cand_t,
        strict=True,
    ):
        if req:
            assert ct.grad is not None, f"Missing grad for {name}"
            torch.testing.assert_close(ct.grad, rt.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {name}")
        else:
            assert ct.grad is None, f"Unexpected grad for {name}"


def test_mamba_memopt_mode_32k_tiering_and_overrides(monkeypatch):
    """Phase 9 + Track A: ``resolve_mamba_memopt_mode`` uses ``full`` at ``<=16384``, all 23 Mode-A at ``32768`` and
    ``49152`` on 140 GiB H200 (0 Mode-A on 80 GiB H100), and honors explicit per-tier and global overrides."""
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_MEMOPT_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_32K", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_49K", raising=False)
    dev = torch.device("cpu")

    # <= 16384 -> full across all 23 layers
    for n_tok in (4096, 8192, 16384):
        assert [resolve_mamba_memopt_mode(n_tok, r, dev, vram_gib_override=140.0) for r in range(23)] == ["full"] * 23

    # 32768 on 140 GiB H200 -> all 23 Mode-A
    modes_32k = [resolve_mamba_memopt_mode(32768, r, dev, vram_gib_override=140.0) for r in range(23)]
    assert modes_32k == ["recompute_conv_norm"] * 23

    # 49152 on 140 GiB H200 -> all 23 Mode-A (Track A default on >=135 GiB)
    modes_49k = [resolve_mamba_memopt_mode(49152, r, dev, vram_gib_override=140.0) for r in range(23)]
    assert modes_49k == ["recompute_conv_norm"] * 23

    # 49152 on 80 GiB H100 -> 0 Mode-A + 23 Mode-B
    assert [resolve_mamba_memopt_mode(49152, r, dev, vram_gib_override=80.0) for r in range(23)] == [
        "recompute_proj_conv_norm"
    ] * 23

    # B200 (>= 170 GiB) -> all 23 Mode-A at both 32768 and 49152
    assert [resolve_mamba_memopt_mode(32768, r, dev, vram_gib_override=180.0) for r in range(23)] == [
        "recompute_conv_norm"
    ] * 23
    assert [resolve_mamba_memopt_mode(49152, r, dev, vram_gib_override=180.0) for r in range(23)] == [
        "recompute_conv_norm"
    ] * 23

    # HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_32K tunes the 32k tier without affecting 49k
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_32K", "8")
    modes_32k_custom = [resolve_mamba_memopt_mode(32768, r, dev, vram_gib_override=140.0) for r in range(23)]
    assert modes_32k_custom[:8] == ["recompute_conv_norm"] * 8
    assert modes_32k_custom[8:] == ["recompute_proj_conv_norm"] * 15
    assert [resolve_mamba_memopt_mode(49152, r, dev, vram_gib_override=140.0) for r in range(23)] == (
        ["recompute_conv_norm"] * 23
    )

    # HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_49K tunes the 49k tier independently
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_49K", "18")
    assert [resolve_mamba_memopt_mode(49152, r, dev, vram_gib_override=140.0) for r in range(23)] == (
        ["recompute_conv_norm"] * 18 + ["recompute_proj_conv_norm"] * 5
    )

    # Explicit HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS overrides ALL token counts (> min_tokens)
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS", "5")
    for n_tok in (32768, 49152):
        modes = [resolve_mamba_memopt_mode(n_tok, r, dev, vram_gib_override=140.0) for r in range(23)]
        assert modes[:5] == ["recompute_conv_norm"] * 5
        assert modes[5:] == ["recompute_proj_conv_norm"] * 18

    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS", "0")
    assert [resolve_mamba_memopt_mode(32768, r, dev, vram_gib_override=140.0) for r in range(23)] == [
        "recompute_proj_conv_norm"
    ] * 23


def test_phase8_cross_layer_deferred_wgrad_parity_accum_and_guards(monkeypatch):
    """Phase 8A: cross-layer deferred ``dW_down`` + ``dW_up`` matches eager across multi-layer stacks & grad-accum=2,
    honors kill-switch ``=0``, returns real grads to ``autograd.grad`` outside scope, and handles HBM-cap fallback."""
    monkeypatch.delenv("HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_HBM_FRAC", raising=False)
    num_local = 4
    n_layers = 3

    probs = [_make_problem(10, num_local_experts=num_local, seed=900 + i) for i in range(n_layers)]
    ref_x = probs[0][0].clone().requires_grad_(True)
    cand_x = probs[0][0].clone().requires_grad_(True)

    ref_params = []
    cand_params = []
    for _, _, weights, up_p, down_p, su_w, sd_w, _ in probs:
        ref_params.append(
            (
                weights.clone().requires_grad_(True),
                torch.nn.Parameter(up_p.clone()),
                torch.nn.Parameter(down_p.clone()),
                torch.nn.Parameter(su_w.clone()),
                torch.nn.Parameter(sd_w.clone()),
            )
        )
        cand_params.append(
            (
                weights.clone().requires_grad_(True),
                torch.nn.Parameter(up_p.clone()),
                torch.nn.Parameter(down_p.clone()),
                torch.nn.Parameter(su_w.clone()),
                torch.nn.Parameter(sd_w.clone()),
            )
        )

    grad_out = probs[-1][7]

    # Run 2 microsteps (gradient_accumulation_steps=2) to verify += accumulation semantics
    reset_nemotron_deferred_wgrad_hits()
    for _micro in range(2):
        h_ref = ref_x
        for i in range(n_layers):
            w, up, dn, su, sd = ref_params[i]
            h_ref = _eager_nemotron_moe_and_shared(h_ref, probs[i][1], w, up, dn, su, sd, num_local)
        h_ref.backward(grad_out)

        with nemotron_deferred_wgrad_scope():
            h_cand = cand_x
            for i in range(n_layers):
                w, up, dn, su, sd = cand_params[i]
                backend = _MockDeepEPBackend(num_local, async_dispatch=True, pad_extra_rows=2)
                h_cand = _NemotronAsyncMoERoutedAndShared.apply(
                    h_cand,
                    probs[i][1],
                    w,
                    up,
                    dn,
                    su,
                    sd,
                    backend,
                    num_local,
                    torch.float32,
                    0,
                    False,
                    950 + i,
                    False,
                    False,
                )
            h_cand.backward(grad_out)

    hits = get_nemotron_deferred_wgrad_hits()
    assert hits["enqueued_down"] == 2 * n_layers
    assert hits["enqueued_up"] == 2 * n_layers
    assert hits["flushed"] == 4 * n_layers
    assert flush_deferred_expert_wgrads() == 0

    torch.testing.assert_close(cand_x.grad, ref_x.grad, atol=1e-4, rtol=1e-4)
    for i in range(n_layers):
        for r_p, c_p in zip(ref_params[i], cand_params[i], strict=True):
            assert c_p.grad is not None
            torch.testing.assert_close(c_p.grad, r_p.grad, atol=1e-4, rtol=1e-4)

    # Outside nemotron_deferred_wgrad_scope(), torch.autograd.grad MUST receive real grad_up and grad_down (0 hits)
    reset_nemotron_deferred_wgrad_hits()
    flat, experts, weights, up_p, down_p, su_w, sd_w, g_out = probs[0]
    p_up = torch.nn.Parameter(up_p.clone())
    p_dn = torch.nn.Parameter(down_p.clone())
    out = _NemotronAsyncMoERoutedAndShared.apply(
        flat.clone().requires_grad_(True),
        experts,
        weights.clone().requires_grad_(True),
        p_up,
        p_dn,
        su_w.clone().requires_grad_(True),
        sd_w.clone().requires_grad_(True),
        _MockDeepEPBackend(num_local, async_dispatch=True),
        num_local,
        torch.float32,
        0,
        False,
        990,
        False,
        False,
    )
    g_up, g_dn = torch.autograd.grad(out, (p_up, p_dn), g_out)
    assert g_up is not None and g_dn is not None
    h_outside = get_nemotron_deferred_wgrad_hits()
    assert h_outside["flushed"] == 0
    assert h_outside["skip_not_scope"] >= 2

    # Kill-switch HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD=0 -> 0 enqueues even inside scope
    monkeypatch.setenv("HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD", "0")
    reset_nemotron_deferred_wgrad_hits()
    p_up2 = torch.nn.Parameter(up_p.clone())
    p_dn2 = torch.nn.Parameter(down_p.clone())
    with nemotron_deferred_wgrad_scope():
        out2 = _NemotronAsyncMoERoutedAndShared.apply(
            flat.clone().requires_grad_(True),
            experts,
            weights.clone().requires_grad_(True),
            p_up2,
            p_dn2,
            su_w.clone().requires_grad_(True),
            sd_w.clone().requires_grad_(True),
            _MockDeepEPBackend(num_local, async_dispatch=True),
            num_local,
            torch.float32,
            0,
            False,
            991,
            False,
            False,
        )
        out2.backward(g_out)
    h_disabled = get_nemotron_deferred_wgrad_hits()
    assert h_disabled["flushed"] == 0
    assert h_disabled["skip_disabled"] >= 2
    torch.testing.assert_close(p_up2.grad, g_up, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(p_dn2.grad, g_dn, atol=1e-4, rtol=1e-4)

    # HBM-cap fallback -> hbm_skipped > 0 and exact grads still computed inline
    monkeypatch.delenv("HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD", raising=False)
    monkeypatch.setattr(nemotron_ep_mod, "_has_defer_hbm_headroom", lambda _dev, _bytes: (
        nemotron_ep_mod._DEFERRED_WGRAD_HITS.__setitem__(
            "hbm_skipped", nemotron_ep_mod._DEFERRED_WGRAD_HITS["hbm_skipped"] + 1
        )
        or False
    ))
    reset_nemotron_deferred_wgrad_hits()
    p_up3 = torch.nn.Parameter(up_p.clone())
    p_dn3 = torch.nn.Parameter(down_p.clone())
    with nemotron_deferred_wgrad_scope():
        out3 = _NemotronAsyncMoERoutedAndShared.apply(
            flat.clone().requires_grad_(True),
            experts,
            weights.clone().requires_grad_(True),
            p_up3,
            p_dn3,
            su_w.clone().requires_grad_(True),
            sd_w.clone().requires_grad_(True),
            _MockDeepEPBackend(num_local, async_dispatch=True),
            num_local,
            torch.float32,
            0,
            False,
            992,
            False,
            False,
        )
        out3.backward(g_out)
    h3 = get_nemotron_deferred_wgrad_hits()
    assert h3["hbm_skipped"] >= 2
    assert h3["flushed"] == 0
    torch.testing.assert_close(p_up3.grad, g_up, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(p_dn3.grad, g_dn, atol=1e-4, rtol=1e-4)


def test_phase8_cross_thread_deferred_wgrad(monkeypatch):
    """Phase 8B: deferred wgrad scope entered on main thread must be visible when backward runs on a worker thread
    (matching PyTorch's CUDA autograd engine, which runs Function.backward on a dedicated device worker thread)."""
    monkeypatch.delenv("HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD", raising=False)
    reset_nemotron_deferred_wgrad_hits()

    num_local = 4
    flat, experts, weights, up_p, down_p, su_w, sd_w, grad_out = _make_problem(
        n_tokens=10, num_local_experts=num_local, num_global_experts=6, dtype=torch.float32, seed=811
    )
    ref_x = flat.clone().requires_grad_(True)
    ref_w = weights.clone().requires_grad_(True)
    ref_up = torch.nn.Parameter(up_p.clone())
    ref_dn = torch.nn.Parameter(down_p.clone())
    ref_su = torch.nn.Parameter(su_w.clone())
    ref_sd = torch.nn.Parameter(sd_w.clone())
    _eager_nemotron_moe_and_shared(ref_x, experts, ref_w, ref_up, ref_dn, ref_su, ref_sd, num_local).backward(grad_out)

    cand_x = flat.clone().requires_grad_(True)
    cand_w = weights.clone().requires_grad_(True)
    cand_up = torch.nn.Parameter(up_p.clone())
    cand_dn = torch.nn.Parameter(down_p.clone())
    cand_su = torch.nn.Parameter(su_w.clone())
    cand_sd = torch.nn.Parameter(sd_w.clone())

    worker_exc: list[BaseException] = []
    with nemotron_deferred_wgrad_scope():
        out = _NemotronAsyncMoERoutedAndShared.apply(
            cand_x,
            experts,
            cand_w,
            cand_up,
            cand_dn,
            cand_su,
            cand_sd,
            _MockDeepEPBackend(num_local, async_dispatch=True, pad_extra_rows=2),
            num_local,
            torch.float32,
            0,
            False,
            995,
            False,
            False,
        )

        def _run_backward() -> None:
            try:
                out.backward(grad_out)
            except BaseException as exc:  # noqa: BLE001
                worker_exc.append(exc)

        t = threading.Thread(target=_run_backward)
        t.start()
        t.join()

    assert not worker_exc, f"Worker backward raised: {worker_exc[0]!r}"
    hits = get_nemotron_deferred_wgrad_hits()
    assert hits["enqueued_down"] == 1
    assert hits["enqueued_up"] == 1
    assert hits["flushed"] == 2
    assert hits["skip_not_scope"] == 0
    assert flush_deferred_expert_wgrads() == 0
    for r_p, c_p in zip(
        (ref_x, ref_w, ref_up, ref_dn, ref_su, ref_sd),
        (cand_x, cand_w, cand_up, cand_dn, cand_su, cand_sd),
        strict=True,
    ):
        assert c_p.grad is not None
        torch.testing.assert_close(c_p.grad, r_p.grad, atol=1e-4, rtol=1e-4)


def test_phase8_should_recompute_up_h200_zero_default(monkeypatch):
    """Phase 9: ``should_recompute_up_layer`` defaults to 0 on >=135 GiB H200/B200 (all lengths) and 4 on H100."""
    monkeypatch.delenv("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_MIN_TOKENS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # 140 GiB H200 -> 0 recompute-up layers at both 32k and 49k (Phase 9 HBM knapsack frees ~18 GiB at 49k)
    reset_nemotron_memopt_hits()
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=int(139.8 * (1024**3)))
    )
    assert [should_recompute_up_layer(1000 + i, 32768) for i in range(23)] == [False] * 23
    assert [should_recompute_up_layer(1100 + i, 49152) for i in range(23)] == [False] * 23

    # 180 GiB B200 -> 0 recompute-up layers at 49k
    reset_nemotron_memopt_hits()
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=int(180.0 * (1024**3)))
    )
    assert [should_recompute_up_layer(1500 + i, 49152) for i in range(23)] == [False] * 23

    # 80 GiB H100 -> first 4 layers recompute up at 49k
    reset_nemotron_memopt_hits()
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=int(80.0 * (1024**3)))
    )
    assert [should_recompute_up_layer(2000 + i, 49152) for i in range(6)] == [True, True, True, True, False, False]


def test_phase9_deferred_wgrad_bounds_and_moe_knapsack_parity(monkeypatch):
    """Phase 9: verify bounded deferred wgrad (max_tokens & max_layers), MoE ``norm_ctx`` flat recompute, and
    ``save_recv_x`` sorted_tokens recompute all preserve exact gradient parity."""
    monkeypatch.delenv("HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_HBM_FRAC", raising=False)
    num_local = 4
    probs = [_make_problem(10, num_local_experts=num_local, seed=940 + i) for i in range(3)]

    # 1. max_tokens cap -> 0 deferred enqueues, skip_max_tokens > 0, exact grads
    monkeypatch.setenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS", "8")
    monkeypatch.setenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS", "6")
    reset_nemotron_deferred_wgrad_hits()
    flat, experts, weights, up_p, down_p, su_w, sd_w, g_out = probs[0]
    p_up = torch.nn.Parameter(up_p.clone())
    p_dn = torch.nn.Parameter(down_p.clone())
    with nemotron_deferred_wgrad_scope():
        out = _NemotronAsyncMoERoutedAndShared.apply(
            flat.clone().requires_grad_(True),
            experts,
            weights.clone().requires_grad_(True),
            p_up,
            p_dn,
            su_w.clone().requires_grad_(True),
            sd_w.clone().requires_grad_(True),
            _MockDeepEPBackend(num_local, async_dispatch=True),
            num_local,
            torch.float32,
            0,
            False,
            9401,
            False,
            False,
        )
        out.backward(g_out)
    h_tok = get_nemotron_deferred_wgrad_hits()
    assert h_tok["flushed"] == 0
    assert h_tok["skip_max_tokens"] == 1
    assert p_up.grad is not None and p_dn.grad is not None

    # 2. max_layers=2 across 3 layers -> exactly 2 layers deferred (4 flushed), 1 skipped (skip_max_layers == 1)
    monkeypatch.setenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS", "16384")
    monkeypatch.setenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS", "2")
    reset_nemotron_deferred_wgrad_hits()
    cand_x = probs[0][0].clone().requires_grad_(True)
    cand_params = [
        (
            w.clone().requires_grad_(True),
            torch.nn.Parameter(up.clone()),
            torch.nn.Parameter(dn.clone()),
            torch.nn.Parameter(su.clone()),
            torch.nn.Parameter(sd.clone()),
        )
        for _, _, w, up, dn, su, sd, _ in probs
    ]
    with nemotron_deferred_wgrad_scope():
        h = cand_x
        for i in range(3):
            w, up, dn, su, sd = cand_params[i]
            h = _NemotronAsyncMoERoutedAndShared.apply(
                h,
                probs[i][1],
                w,
                up,
                dn,
                su,
                sd,
                _MockDeepEPBackend(num_local, async_dispatch=True),
                num_local,
                torch.float32,
                0,
                False,
                9500 + i,
                False,
                False,
            )
        h.backward(probs[-1][7])
    h_lay = get_nemotron_deferred_wgrad_hits()
    assert h_lay["enqueued_down"] == 2
    assert h_lay["enqueued_up"] == 2
    assert h_lay["flushed"] == 4
    assert h_lay["skip_max_layers"] == 1
    assert all(p.grad is not None for group in cand_params for p in group)

    # 3. MoE norm_ctx (moe_recompute_flat) + save_recv_x (moe_save_recv_x) exact parity vs eager
    monkeypatch.setenv("HALO_NEMOTRON_MOE_SAVE_RECV_X", "1")
    monkeypatch.setenv("HALO_NEMOTRON_MOE_SAVE_RECV_X_MIN_TOKENS", "1")
    reset_nemotron_memopt_hits()
    reset_nemotron_deferred_wgrad_hits()
    # Use top_k=2 with all experts local (0..num_local-1) so sorted_tokens has 2*N rows vs recv_x N rows (N*10 < 2*N*8).
    torch.manual_seed(955)
    n_tok, hidden = 12, 16
    prev_res = torch.randn(n_tok, hidden, dtype=torch.float32)
    delta_in = torch.randn(n_tok, hidden, dtype=torch.float32)
    norm_w = torch.randn(hidden, dtype=torch.float32)
    eps = 1e-5
    experts_local = torch.stack(
        [torch.arange(n_tok) % num_local, (torch.arange(n_tok) + 1) % num_local], dim=1
    ).long()
    weights_l = torch.softmax(torch.randn(n_tok, 2, dtype=torch.float32), dim=-1)
    up_l = torch.randn(num_local, hidden, 24, dtype=torch.float32) * 0.2
    dn_l = torch.randn(num_local, 24, hidden, dtype=torch.float32) * 0.2
    su_l = torch.randn(20, hidden, dtype=torch.float32) * 0.2
    sd_l = torch.randn(hidden, 20, dtype=torch.float32) * 0.2
    dy_l = torch.randn(n_tok, hidden, dtype=torch.float32)

    r_prev = prev_res.clone().requires_grad_(True)
    r_delta = delta_in.clone().requires_grad_(True)
    r_nw = norm_w.clone().requires_grad_(True)
    r_w = weights_l.clone().requires_grad_(True)
    r_up = up_l.clone().requires_grad_(True)
    r_dn = dn_l.clone().requires_grad_(True)
    r_su = su_l.clone().requires_grad_(True)
    r_sd = sd_l.clone().requires_grad_(True)
    r_upd = r_prev + r_delta
    r_flat = (r_upd.float() * torch.rsqrt(r_upd.float().pow(2).mean(-1, keepdim=True) + eps) * r_nw.float()).to(
        r_upd.dtype
    )
    r_out = _eager_nemotron_moe_and_shared(r_flat, experts_local, r_w, r_up, r_dn, r_su, r_sd, num_local)
    (r_out + r_upd).backward(dy_l)

    c_prev = prev_res.clone().requires_grad_(True)
    c_delta = delta_in.clone().requires_grad_(True)
    c_nw = norm_w.clone().requires_grad_(True)
    c_w = weights_l.clone().requires_grad_(True)
    c_up = torch.nn.Parameter(up_l.clone())
    c_dn = torch.nn.Parameter(dn_l.clone())
    c_su = torch.nn.Parameter(su_l.clone())
    c_sd = torch.nn.Parameter(sd_l.clone())
    c_upd, c_flat, c_rstd = fused_add_rmsnorm_with_rstd(c_prev, c_delta, c_nw, eps)
    c_out = _NemotronAsyncMoERoutedAndShared.apply(
        c_flat,
        experts_local,
        c_w,
        c_up,
        c_dn,
        c_su,
        c_sd,
        _MockDeepEPBackend(num_local, async_dispatch=False),
        num_local,
        torch.float32,
        0,
        False,
        9600,
        False,
        True,
        (c_upd.detach(), c_rstd.detach(), c_nw.detach()),
    )
    (c_out + c_upd).backward(dy_l)

    mhits = get_nemotron_memopt_hits()
    assert mhits["moe_recompute_flat"] == 1
    assert mhits["moe_save_recv_x"] == 1
    torch.testing.assert_close(c_out, r_out, atol=1e-5, rtol=1e-5)
    for name, rt, ct in zip(
        ("prev", "delta", "nw", "weights", "up", "down", "su", "sd"),
        (r_prev, r_delta, r_nw, r_w, r_up, r_dn, r_su, r_sd),
        (c_prev, c_delta, c_nw, c_w, c_up, c_dn, c_su, c_sd),
        strict=True,
    ):
        assert ct.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(ct.grad, rt.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {name}")


def test_phase8_capacity_scope_async_prefetch(monkeypatch):
    """Phase 8B: ``capacity_scope.prefetch_async`` overlaps MAX all-reduce and checks expected_local_tokens."""
    waited: list[bool] = []

    class _FakeWork:
        def wait(self) -> None:
            waited.append(True)

    def _fake_all_reduce(tensor, op=None, group=None, async_op=False):
        assert async_op is True
        tensor.fill_(4100)
        return _FakeWork()

    monkeypatch.delenv("HALO_EP_ASYNC_CAPACITY_PREFETCH", raising=False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _g=None: 8)
    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    fake_group = object()
    capacity_scope.clear()
    try:
        assert capacity_scope.prefetch_async(
            fake_group, id(fake_group), 6, 4096, torch.device("cpu"), generation=capacity_scope.generation + 1
        )
        capacity_scope.bump()
        # Lookup matches generation + expected_local_tokens -> waits and returns aligned 4352
        cap = capacity_scope.lookup(id(fake_group), 6, expected_local_tokens=4096)
        assert cap == 4352
        assert len(waited) == 1
        # Cached hit requires no second wait
        assert capacity_scope.lookup(id(fake_group), 6, expected_local_tokens=4096) == 4352
        assert len(waited) == 1

        # Mismatched expected_local_tokens safely waits & returns None (falls back to sync all-reduce)
        assert capacity_scope.prefetch_async(
            fake_group, id(fake_group), 6, 4096, torch.device("cpu"), generation=capacity_scope.generation + 1
        )
        capacity_scope.bump()
        assert capacity_scope.lookup(id(fake_group), 6, expected_local_tokens=2048) is None
        assert len(waited) == 2
    finally:
        capacity_scope.clear()


def test_phase8_prefetch_fsdp2_root_for_next_step(monkeypatch):
    """Phase 8B: ``prefetch_fsdp2_root_for_next_step`` prefetches IDLE resharded ZeRO-2 CUDA groups only."""
    prefetched: list[tuple[object, str]] = []
    monkeypatch.setattr(
        fsdp_mod.FSDPParamGroup,
        "_prefetch_unshard",
        staticmethod(lambda group, mode: prefetched.append((group, mode))),
    )
    monkeypatch.delenv("HALO_FSDP_POST_STEP_PREFETCH", raising=False)

    g_ok1 = SimpleNamespace(
        post_forward_mesh_info=None,
        _training_state=fsdp_mod.TrainingState.IDLE,
        is_unsharded=False,
        _all_gather_result=None,
        device=SimpleNamespace(type="cuda"),
    )
    g_ok2 = SimpleNamespace(
        post_forward_mesh_info=None,
        _training_state=fsdp_mod.TrainingState.IDLE,
        is_unsharded=False,
        _all_gather_result=None,
        device=SimpleNamespace(type="cuda"),
    )
    g_skip_unsharded = SimpleNamespace(
        post_forward_mesh_info=None,
        _training_state=fsdp_mod.TrainingState.IDLE,
        is_unsharded=True,
        _all_gather_result=None,
        device=SimpleNamespace(type="cuda"),
    )
    g_skip_z3 = SimpleNamespace(
        post_forward_mesh_info=object(),
        _training_state=fsdp_mod.TrainingState.IDLE,
        is_unsharded=False,
        _all_gather_result=None,
        device=SimpleNamespace(type="cuda"),
    )
    g_hop2 = SimpleNamespace(
        post_forward_mesh_info=None,
        _training_state=fsdp_mod.TrainingState.IDLE,
        is_unsharded=False,
        _all_gather_result=None,
        device=SimpleNamespace(type="cuda"),
    )
    hop2_state = SimpleNamespace(_fsdp_param_group=g_hop2, _states_to_forward_prefetch=[])
    root_state = SimpleNamespace(
        _fsdp_param_group=None,
        _states_to_forward_prefetch=[
            SimpleNamespace(_fsdp_param_group=g_ok1, _states_to_forward_prefetch=[hop2_state]),
            SimpleNamespace(_fsdp_param_group=g_ok2, _states_to_forward_prefetch=[]),
            SimpleNamespace(_fsdp_param_group=g_skip_unsharded, _states_to_forward_prefetch=[]),
            SimpleNamespace(_fsdp_param_group=g_skip_z3, _states_to_forward_prefetch=[]),
        ],
    )
    fake_model = SimpleNamespace(_get_fsdp_state=lambda: root_state)

    monkeypatch.delenv("HALO_FSDP_POST_STEP_PREFETCH_HOPS", raising=False)
    fsdp_mod.reset_fsdp_post_step_prefetch_hits()
    n = fsdp_mod.prefetch_fsdp2_root_for_next_step(fake_model)  # type: ignore[arg-type]
    assert n == 3
    assert prefetched == [(g_ok1, "forward"), (g_ok2, "forward"), (g_hop2, "forward")]
    assert fsdp_mod.get_fsdp_post_step_prefetch_hits() == 3

    # Hops=1 stops at hop 1 (skips g_hop2)
    prefetched.clear()
    monkeypatch.setenv("HALO_FSDP_POST_STEP_PREFETCH_HOPS", "1")
    n1 = fsdp_mod.prefetch_fsdp2_root_for_next_step(fake_model)  # type: ignore[arg-type]
    assert n1 == 2
    assert prefetched == [(g_ok1, "forward"), (g_ok2, "forward")]

    # Kill-switch =0 -> 0 prefetches
    monkeypatch.setenv("HALO_FSDP_POST_STEP_PREFETCH", "0")
    assert fsdp_mod.prefetch_fsdp2_root_for_next_step(fake_model) == 0  # type: ignore[arg-type]

    # Verify async_finalize_backward flushes deferred expert wgrads BEFORE waiting on pending async RS.
    fsdp_src = inspect.getsource(fsdp_mod)
    i_dp = fsdp_src.index("launch_pending_dp_average_grads()")
    i_wgrad = fsdp_src.index("flush_all_deferred_expert_wgrads()", i_dp)
    i_rs = fsdp_src.index("_flush_pending_async_rs(group.comm_ctx)", i_wgrad)
    assert i_dp < i_wgrad < i_rs


def test_phase10_defer_wgrad_49k_layer_order_and_allocated_hbm_guard(monkeypatch):
    """Phase 10 Lane 1 + Track A: forward-order registration, 23-layer 4k / 23-layer 49k defaults (max_tokens=65536),
    explicit overrides, and allocated-only HBM guard."""
    nemotron_ep_mod.reset_nemotron_deferred_wgrad_hits()
    for var in (
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS",
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS",
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS_SMALL",
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS_LARGE",
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_HBM_FRAC",
    ):
        monkeypatch.delenv(var, raising=False)

    # Register 23 layers in forward order (0..22); backward iterates 22..0.
    layer_keys = [1000 + i for i in range(23)]
    for lk in layer_keys:
        nemotron_ep_mod._register_defer_wgrad_layer_forward(lk)

    # At 4k (<=16384): all 23 layers allowed.
    assert [nemotron_ep_mod._should_defer_wgrad_layer(lk, 4096) for lk in reversed(layer_keys)] == [True] * 23

    # Track A defaults: max_tokens=65536 and max_layers_large=23 (all 23 layers allowed at 16385..65536; >65536 skipped).
    assert [nemotron_ep_mod._should_defer_wgrad_layer(lk, 16385) for lk in reversed(layer_keys)] == [True] * 23
    assert [nemotron_ep_mod._should_defer_wgrad_layer(lk, 49152) for lk in reversed(layer_keys)] == [True] * 23
    assert nemotron_ep_mod._should_defer_wgrad_layer(layer_keys[0], 65537) is False

    # Explicit HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS=16384 restores legacy <=16k cutoff.
    monkeypatch.setenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS", "16384")
    assert nemotron_ep_mod._should_defer_wgrad_layer(layer_keys[0], 16385) is False
    assert nemotron_ep_mod._should_defer_wgrad_layer(layer_keys[0], 49152) is False

    # Explicit HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS_LARGE=15 caps 49k to first 15 forward layers (ranks 0..14);
    # top 8 backward layers (ranks 22..15) skipped.
    monkeypatch.setenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS", "65536")
    monkeypatch.setenv("HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS_LARGE", "15")
    allowed_49k_bwd = [nemotron_ep_mod._should_defer_wgrad_layer(lk, 49152) for lk in reversed(layer_keys)]
    assert allowed_49k_bwd == [False] * 8 + [True] * 15
    assert nemotron_ep_mod._should_defer_wgrad_layer(layer_keys[0], 65537) is False

    # _has_defer_hbm_headroom checks live memory_allocated (NOT latched memory_reserved!).
    gib = 1024**3
    fake_dev = SimpleNamespace(type="cuda", index=0)
    monkeypatch.setattr(nemotron_ep_mod, "_device_total_vram_bytes", lambda _d: 140 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 90 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 136 * gib)
    assert nemotron_ep_mod._has_defer_hbm_headroom(fake_dev, 5 * gib) is True  # 95 <= 114.8 GiB
    assert nemotron_ep_mod._has_defer_hbm_headroom(fake_dev, 30 * gib) is False  # 120 > 114.8 GiB


def test_phase10_fsdp_async_rs_no_premature_flush_on_zero_grad_group():
    """Phase 10B Lane 1: async_post_backward drains completed RS non-blockingly and never flushes pending RS on a
    zero-grad group before async_finalize_backward overlaps deferred expert wgrads."""
    src = inspect.getsource(fsdp_mod._install_async_reduce_scatter)
    i_drain = src.index("_drain_completed_async_rs(comm_ctx)")
    i_no_grad = src.index("if not fsdp_params_with_grad:")
    i_max_pend = src.index('HALO_FSDP_MAX_PENDING_ASYNC_RS", 1')
    assert i_drain < i_no_grad < i_max_pend
    # Ensure unconditional _flush_pending_async_rs is NOT before the fallback guard.
    assert "_flush_pending_async_rs(comm_ctx)" not in src[:i_drain]


def test_phase10c_windowed_defer_wgrad_rank_uniform_and_no_mid_bwd_dp(monkeypatch):
    """Phase 10C: rank-uniform post-combine window flush (0 at <=4k, every 3 layers at 49k, hold Layer 0) never calls
    launch_pending_dp_average_grads() mid-backward."""
    nemotron_ep_mod.reset_nemotron_deferred_wgrad_hits()
    for var in (
        "HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW",
        "HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_SMALL",
        "HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_MID",
        "HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_LARGE",
    ):
        monkeypatch.delenv(var, raising=False)

    dp_calls: list[int] = []
    monkeypatch.setattr(nemotron_ep_mod, "launch_pending_dp_average_grads", lambda: dp_calls.append(1))

    lks = [3000 + i for i in range(15)]
    for i, lk in enumerate(lks):
        assert nemotron_ep_mod._register_defer_wgrad_layer_forward(lk) == i

    offs1 = torch.tensor([1], dtype=torch.int32)

    def _enqueue_one(param: torch.nn.Parameter) -> None:
        nemotron_ep_mod._enqueue_deferred_wgrad(
            param,
            torch.ones((1, 2), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.float32),
            offs1,
            torch.float32,
            kind="down",
        )

    # At <= 4096 tokens: 0 mid-backward flushes at every rank 0..14.
    w_small = torch.nn.Parameter(torch.randn(1, 2, 2))
    _enqueue_one(w_small)
    for lk in reversed(lks):
        assert nemotron_ep_mod._maybe_flush_deferred_wgrad_window(layer_key=lk, n_tokens=4096) == 0
    assert nemotron_ep_mod.get_nemotron_deferred_wgrad_hits()["window_flushes"] == 0
    assert dp_calls == []
    # End-of-backward flush DOES call launch_pending_dp_average_grads().
    assert nemotron_ep_mod.flush_deferred_expert_wgrads() == 1
    assert dp_calls == [1]
    assert nemotron_ep_mod._DEFERRED_WGRAD_QUEUED_BYTES == 0

    # At 49152 tokens: Track A default window_layers=1 flushes every rank > 0 (ranks 14..1), NEVER rank 0,
    # and ZERO DP calls mid-bwd!
    dp_calls.clear()
    flushed_ranks: list[int] = []
    for rank in reversed(range(15)):
        w_l = torch.nn.Parameter(torch.randn(1, 2, 2))
        _enqueue_one(w_l)
        n_flushed = nemotron_ep_mod._maybe_flush_deferred_wgrad_window(layer_key=lks[rank], n_tokens=49152)
        if n_flushed > 0:
            flushed_ranks.append(rank)
    assert flushed_ranks == list(range(14, 0, -1))
    assert dp_calls == [], "mid-backward window flush must never invoke collective DP launch"
    assert nemotron_ep_mod.get_nemotron_deferred_wgrad_hits()["window_flushes"] == 14
    # Remaining 1 layer (rank 0) stays queued for end-of-backward tail RS/DP overlap!
    assert nemotron_ep_mod.flush_deferred_expert_wgrads() == 1
    assert dp_calls == [1]
    assert nemotron_ep_mod._DEFERRED_WGRAD_QUEUED_BYTES == 0

    # Explicit HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_LARGE=3 flushes ONLY at rank in {12, 9, 6, 3}, NEVER rank 0.
    monkeypatch.setenv("HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_LARGE", "3")
    dp_calls.clear()
    flushed_ranks_w3: list[int] = []
    for rank in reversed(range(15)):
        w_l = torch.nn.Parameter(torch.randn(1, 2, 2))
        _enqueue_one(w_l)
        n_flushed = nemotron_ep_mod._maybe_flush_deferred_wgrad_window(layer_key=lks[rank], n_tokens=49152)
        if n_flushed > 0:
            flushed_ranks_w3.append(rank)
    assert flushed_ranks_w3 == [12, 9, 6, 3]
    assert dp_calls == [], "mid-backward window flush must never invoke collective DP launch"
    assert nemotron_ep_mod.get_nemotron_deferred_wgrad_hits()["window_flushes"] == 18
    # Remaining 3 layers (ranks 2, 1, 0) stay queued for end-of-backward tail RS/DP overlap!
    assert nemotron_ep_mod.flush_deferred_expert_wgrads() == 3
    assert dp_calls == [1]
    assert nemotron_ep_mod._DEFERRED_WGRAD_QUEUED_BYTES == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
