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
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.families.nemotron_h import (
    _NemotronAsyncMoERoutedAndShared,
    flush_deferred_expert_wgrads,
    get_nemotron_deferred_wgrad_hits,
    nemotron_deferred_wgrad_scope,
    reset_nemotron_deferred_wgrad_hits,
)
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
                pad_tw = torch.zeros(
                    (self.pad_extra_rows, top_k), dtype=topk_weights.dtype, device=topk_weights.device
                )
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
        recv_x, recv_ti, recv_tw, handle, recv_counts, _ = self._build_dispatch(
            x, topk_idx, topk_weights, is_async=False
        )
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
        ref_tensors[0],
        experts,
        ref_tensors[1],
        ref_tensors[2],
        ref_tensors[3],
        ref_tensors[4],
        ref_tensors[5],
        num_local,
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
        ref_tensors[0],
        experts,
        ref_tensors[1],
        ref_tensors[2],
        ref_tensors[3],
        ref_tensors[4],
        ref_tensors[5],
        num_local,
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


def test_phase10_fsdp_async_rs_no_premature_flush_on_zero_grad_group():
    """Phase 10B Lane 1: async_post_backward drains completed RS non-blockingly and never flushes pending RS on a
    zero-grad group before async_finalize_backward overlaps deferred expert wgrads."""
    src = inspect.getsource(fsdp_mod._install_async_reduce_scatter)
    i_drain = src.index("_drain_completed_async_rs(comm_ctx)")
    i_no_grad = src.index("if not fsdp_params_with_grad:")
    i_max_pend = src.index("max_pending = 1")
    assert i_drain < i_no_grad < i_max_pend
    # Ensure unconditional _flush_pending_async_rs is NOT before the fallback guard.
    assert "_flush_pending_async_rs(comm_ctx)" not in src[:i_drain]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
