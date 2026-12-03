#!/usr/bin/env python
"""Tests for zero-copy wire-padded MoE permute/unpermute, Triton strided gather, and single-launch unsort backward."""

from __future__ import annotations

import pytest
import torch

from halo.distributed.expert_parallel.deepep.backends import (
    _ElasticBackend,
    get_deepep_pad_bypass_hits,
    reset_deepep_pad_bypass_hits,
)
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels import moe_permute, moe_route_sort
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    build_inv_map,
    gather_reduce_rows,
    get_moe_permute_hits,
    moe_fused_wire_pad_enabled,
    reset_moe_permute_hits,
    warm_permute_kernels,
)
from halo.kernels.moe_route_sort import (
    _argsort_routing,
    get_unsort_weights_bwd_hits,
    reset_unsort_weights_bwd_hits,
    sort_routing_by_expert,
    warm_route_sort_kernels,
)

NEMOTRON_HIDDEN = 2688
NEMOTRON_WIRE_HIDDEN = 2816


class _StubDispatcher:
    def __init__(self, hidden_dim: int):
        self.hidden_dim = hidden_dim


def _backend(hidden_dim: int) -> _ElasticBackend:
    return _ElasticBackend(_StubDispatcher(hidden_dim))


def _make_routing(recv_n: int, width: int, seed: int, device: torch.device | str = "cpu"):
    g = torch.Generator().manual_seed(seed)
    counts = torch.randint(0, width + 1, (recv_n,), generator=g)
    idx = torch.repeat_interleave(torch.arange(recv_n), counts)
    perm = torch.randperm(idx.numel(), generator=g)
    sorted_token_idx = idx[perm].contiguous().to(device)
    inv_map = build_inv_map(sorted_token_idx, recv_n, width)
    return sorted_token_idx, inv_map


def test_env_flag_default_and_toggle(monkeypatch):
    monkeypatch.delenv("HALO_MOE_FUSED_WIRE_PAD", raising=False)
    assert moe_fused_wire_pad_enabled() is True
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "0")
    assert moe_fused_wire_pad_enabled() is False
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "1")
    assert moe_fused_wire_pad_enabled() is True


def test_elastic_backend_pad_zero_copy_bypass_and_fallbacks(monkeypatch):
    monkeypatch.delenv("HALO_MOE_FUSED_WIRE_PAD", raising=False)
    backend = _backend(NEMOTRON_HIDDEN)
    assert backend._needs_pad is True
    assert backend._padded_hidden == NEMOTRON_WIRE_HIDDEN

    reset_deepep_pad_bypass_hits()
    n_rows = 19
    buf = torch.zeros((n_rows, NEMOTRON_WIRE_HIDDEN), dtype=torch.bfloat16)
    payload = torch.randn((n_rows, NEMOTRON_HIDDEN), dtype=torch.bfloat16)
    buf[:, :NEMOTRON_HIDDEN].copy_(payload)
    tagged = buf[:, :NEMOTRON_HIDDEN]
    tagged._halo_wire_padded_cols = NEMOTRON_WIRE_HIDDEN

    padded = backend._pad(tagged)
    assert padded.shape == (n_rows, NEMOTRON_WIRE_HIDDEN)
    assert padded.stride() == (NEMOTRON_WIRE_HIDDEN, 1)
    assert padded.data_ptr() == tagged.data_ptr()
    assert torch.equal(padded[:, :NEMOTRON_HIDDEN], payload)
    assert torch.count_nonzero(padded[:, NEMOTRON_HIDDEN:]) == 0
    assert get_deepep_pad_bypass_hits() == 1

    # Flag OFF disables the bypass and falls back to copying.
    reset_deepep_pad_bypass_hits()
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "0")
    padded_off = backend._pad(tagged)
    assert padded_off.data_ptr() != tagged.data_ptr()
    assert torch.equal(padded_off, padded)
    assert get_deepep_pad_bypass_hits() == 0
    monkeypatch.delenv("HALO_MOE_FUSED_WIRE_PAD", raising=False)

    # Untagged strided tensor with dirty tail must NOT bypass and must zero-fill the tail.
    reset_deepep_pad_bypass_hits()
    dirty = torch.full((n_rows, NEMOTRON_WIRE_HIDDEN), 7.0, dtype=torch.bfloat16)
    dirty[:, :NEMOTRON_HIDDEN].copy_(payload)
    untagged = dirty[:, :NEMOTRON_HIDDEN]
    out_untagged = backend._pad(untagged)
    assert out_untagged.data_ptr() != untagged.data_ptr()
    assert torch.equal(out_untagged[:, :NEMOTRON_HIDDEN], payload)
    assert torch.count_nonzero(out_untagged[:, NEMOTRON_HIDDEN:]) == 0
    assert get_deepep_pad_bypass_hits() == 0

    # Wrong tag width must NOT bypass.
    wrong_tag = buf[:, :NEMOTRON_HIDDEN]
    wrong_tag._halo_wire_padded_cols = NEMOTRON_WIRE_HIDDEN + 256
    out_wrong_tag = backend._pad(wrong_tag)
    assert out_wrong_tag.data_ptr() != wrong_tag.data_ptr()
    assert get_deepep_pad_bypass_hits() == 0

    # Contiguous copy (wrong stride) with tag must NOT bypass.
    contig = payload.clone()
    contig._halo_wire_padded_cols = NEMOTRON_WIRE_HIDDEN
    out_contig = backend._pad(contig)
    assert out_contig.data_ptr() != contig.data_ptr()
    assert torch.equal(out_contig[:, :NEMOTRON_HIDDEN], payload)
    assert torch.count_nonzero(out_contig[:, NEMOTRON_HIDDEN:]) == 0
    assert get_deepep_pad_bypass_hits() == 0

    # Non-zero storage_offset with insufficient trailing storage must NOT bypass.
    short_storage = torch.zeros(n_rows * NEMOTRON_WIRE_HIDDEN, dtype=torch.bfloat16)
    shifted = short_storage.as_strided(
        (n_rows, NEMOTRON_HIDDEN), (NEMOTRON_WIRE_HIDDEN, 1), storage_offset=NEMOTRON_WIRE_HIDDEN - NEMOTRON_HIDDEN
    )
    shifted._halo_wire_padded_cols = NEMOTRON_WIRE_HIDDEN
    out_shifted = backend._pad(shifted)
    assert out_shifted.data_ptr() != shifted.data_ptr()
    assert get_deepep_pad_bypass_hits() == 0

    # Zero-row input returns empty (0, padded_hidden) cleanly without bypassing.
    empty = torch.empty((0, NEMOTRON_HIDDEN), dtype=torch.bfloat16)
    out_empty = backend._pad(empty)
    assert out_empty.shape == (0, NEMOTRON_WIRE_HIDDEN)
    assert out_empty.dtype == torch.bfloat16
    assert get_deepep_pad_bypass_hits() == 0


def test_wire_padded_cols_helper():
    class _Layer(EPExpertComputeMixin):
        def __init__(self, dispatcher):
            self.dispatcher = dispatcher

    class _Disp:
        def __init__(self, backend):
            self.backend = backend

    assert _Layer(_Disp(_backend(NEMOTRON_HIDDEN)))._wire_padded_cols(NEMOTRON_HIDDEN) == NEMOTRON_WIRE_HIDDEN
    assert _Layer(_Disp(_backend(2048)))._wire_padded_cols(2048) == 0
    assert _Layer(_Disp(None))._wire_padded_cols(NEMOTRON_HIDDEN) == 0
    assert _Layer(None)._wire_padded_cols(NEMOTRON_HIDDEN) == 0


def test_cpu_permute_and_unpermute_accept_wire_padded_cols():
    recv_n, width, hidden = 17, 6, 48
    sorted_token_idx, inv_map = _make_routing(recv_n, width, seed=42)
    n_sorted = sorted_token_idx.numel()

    tokens = torch.randn(recv_n, hidden, dtype=torch.float64, requires_grad=True)
    gathered = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, 256)
    assert torch.equal(gathered, tokens.detach().index_select(0, sorted_token_idx))
    grad_sorted = torch.randn(n_sorted, hidden, dtype=torch.float64)
    gathered.backward(grad_sorted)
    ref_tok_grad = torch.zeros(recv_n, hidden, dtype=torch.float64).index_add_(0, sorted_token_idx, grad_sorted)
    assert torch.allclose(tokens.grad, ref_tok_grad, rtol=0, atol=1e-9)

    expert_out = torch.randn(n_sorted, hidden, dtype=torch.float64, requires_grad=True)
    weights = torch.rand(n_sorted, dtype=torch.float64, requires_grad=True)
    out = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map, 256)
    grad_out = torch.randn(recv_n, hidden, dtype=torch.float64)
    out.backward(grad_out)

    eo_ref = expert_out.detach().clone().requires_grad_(True)
    w_ref = weights.detach().clone().requires_grad_(True)
    out_ref = torch.zeros(recv_n, hidden, dtype=torch.float64).index_add(
        0, sorted_token_idx, eo_ref * w_ref.unsqueeze(-1)
    )
    out_ref.backward(grad_out)
    assert torch.allclose(out, out_ref, rtol=0, atol=1e-9)
    assert torch.allclose(expert_out.grad, eo_ref.grad, rtol=0, atol=1e-9)
    assert torch.allclose(weights.grad, w_ref.grad, rtol=0, atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("hidden", "wire_hidden"),
    [
        (NEMOTRON_HIDDEN, NEMOTRON_WIRE_HIDDEN),  # 2688 -> 2816 (tail straddles 1024-wide tile)
        (2048, 2304),  # pure-padding tile past hidden (BLOCK_H=1024)
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_wire_pad_gather_permute_and_unpermute_parity_and_hits(monkeypatch, hidden, wire_hidden, dtype):
    device = torch.device("cuda")
    backend = _backend(hidden)
    if hidden == NEMOTRON_HIDDEN:
        assert backend._padded_hidden == wire_hidden
    else:
        # 2048 is already a multiple of 256; force synthetic 2304 wire width to test pure-padding Triton tiles.
        backend._padded_hidden = wire_hidden
        backend._needs_pad = True

    class _DispatchPassthrough(torch.autograd.Function):
        """Models real DeepEP _Dispatch: non-leaf boundary between MoEGatherPermute.backward and backend._pad."""

        captured_grad: list[torch.Tensor] = []

        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_out):
            _DispatchPassthrough.captured_grad.append(grad_out)
            return grad_out

    recv_n, top_k = 73, 6
    sorted_token_idx, inv_map = _make_routing(recv_n, top_k, seed=123, device=device)
    n_sorted = sorted_token_idx.numel()

    torch.manual_seed(7)
    base_buf = torch.randn((recv_n, wire_hidden), device=device, dtype=dtype)
    grad_sorted = torch.randn((n_sorted, hidden), device=device, dtype=dtype)
    expert_out_data = torch.randn((n_sorted, hidden), device=device, dtype=dtype)
    weights_data = torch.rand((n_sorted,), device=device, dtype=dtype)
    grad_out_buf = torch.randn((recv_n, wire_hidden), device=device, dtype=dtype)
    grad_out_strided = grad_out_buf[:, :hidden]

    # ON path
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "1")
    reset_moe_permute_hits()
    reset_deepep_pad_bypass_hits()
    _DispatchPassthrough.captured_grad.clear()

    tok_buf_on = base_buf.clone()
    tok_on = tok_buf_on[:, :hidden].requires_grad_(True)
    assert tok_on.stride() == (wire_hidden, 1)

    disp_on = _DispatchPassthrough.apply(tok_on)
    gathered_on = MoEGatherPermute.apply(disp_on, sorted_token_idx, inv_map, wire_hidden)
    gathered_on.backward(grad_sorted)
    grad_recv_on = _DispatchPassthrough.captured_grad[-1]
    assert getattr(grad_recv_on, "_halo_wire_padded_cols", 0) == wire_hidden
    assert grad_recv_on.stride() == (wire_hidden, 1)
    padded_grad_on = backend._pad(grad_recv_on)
    assert padded_grad_on.data_ptr() == grad_recv_on.data_ptr()
    assert torch.count_nonzero(padded_grad_on[:, hidden:]) == 0

    eo_on = expert_out_data.clone().requires_grad_(True)
    w_on = weights_data.clone().requires_grad_(True)
    unperm_on = MoEWeightedUnpermute.apply(eo_on, w_on, sorted_token_idx, inv_map, wire_hidden)
    assert getattr(unperm_on, "_halo_wire_padded_cols", 0) == wire_hidden
    assert unperm_on.stride() == (wire_hidden, 1)
    padded_unperm_on = backend._pad(unperm_on)
    assert padded_unperm_on.data_ptr() == unperm_on.data_ptr()
    assert torch.count_nonzero(padded_unperm_on[:, hidden:]) == 0
    unperm_on.backward(grad_out_strided)

    hits_on = get_moe_permute_hits()
    bypass_on = get_deepep_pad_bypass_hits()
    assert hits_on["strided_gather_fwd"] > 0
    assert hits_on["fused_wire_pad"] >= 2
    assert bypass_on == 2

    # OFF path
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "0")
    reset_moe_permute_hits()
    reset_deepep_pad_bypass_hits()
    _DispatchPassthrough.captured_grad.clear()

    tok_buf_off = base_buf.clone()
    tok_off = tok_buf_off[:, :hidden].requires_grad_(True)
    disp_off = _DispatchPassthrough.apply(tok_off)
    gathered_off = MoEGatherPermute.apply(disp_off, sorted_token_idx, inv_map, wire_hidden)
    gathered_off.backward(grad_sorted)
    grad_recv_off = _DispatchPassthrough.captured_grad[-1]
    assert getattr(grad_recv_off, "_halo_wire_padded_cols", 0) == 0
    padded_grad_off = backend._pad(grad_recv_off)

    eo_off = expert_out_data.clone().requires_grad_(True)
    w_off = weights_data.clone().requires_grad_(True)
    unperm_off = MoEWeightedUnpermute.apply(eo_off, w_off, sorted_token_idx, inv_map, wire_hidden)
    assert getattr(unperm_off, "_halo_wire_padded_cols", 0) == 0
    padded_unperm_off = backend._pad(unperm_off)
    unperm_off.backward(grad_out_strided)

    hits_off = get_moe_permute_hits()
    assert hits_off["strided_gather_fwd"] == 0
    assert hits_off["fused_wire_pad"] == 0
    assert get_deepep_pad_bypass_hits() == 0

    # Exact parity between ON and OFF paths
    assert torch.equal(gathered_on, gathered_off)
    assert torch.equal(padded_grad_on, padded_grad_off)
    assert torch.equal(padded_unperm_on, padded_unperm_off)
    assert torch.equal(eo_on.grad, eo_off.grad)
    assert torch.equal(w_on.grad, w_off.grad)

    # Also verify gather_reduce_rows directly (Pass-1 Nemotron scope-replay callsite)
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "1")
    direct = gather_reduce_rows(expert_out_data, inv_map, weights_data, wire_padded_cols=wire_hidden)
    assert getattr(direct, "_halo_wire_padded_cols", 0) == wire_hidden
    assert torch.equal(direct, unperm_off)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_counting_sort_unsort_weights_bwd_parity_and_hits(monkeypatch):
    device = torch.device("cuda")
    g = torch.Generator().manual_seed(99)
    n_rows, top_k, n_local = 65, 6, 16
    experts = torch.randint(-1, n_local + 4, (n_rows, top_k), generator=g).to(device)
    weights_data = torch.rand((n_rows, top_k), generator=g, dtype=torch.float32).to(device)
    local_mask = (experts >= 0) & (experts < n_local)
    counts = tuple(torch.bincount(experts[local_mask], minlength=n_local).tolist())
    upstream = torch.randn(sum(counts), device=device, dtype=torch.float32)

    # Reference via _argsort_routing
    w_ref = weights_data.clone().requires_grad_(True)
    sorted_w_ref = _argsort_routing(experts, w_ref, n_local, counts)[1]
    (grad_ref,) = torch.autograd.grad(sorted_w_ref, w_ref, upstream)

    # ON path (Triton _unsort_weights_bwd_kernel)
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "1")
    reset_unsort_weights_bwd_hits()
    w_on = weights_data.clone().requires_grad_(True)
    sorted_w_on = sort_routing_by_expert(experts, w_on, n_local, counts)[1]
    (grad_on,) = torch.autograd.grad(sorted_w_on, w_on, upstream)
    assert get_unsort_weights_bwd_hits() == 1
    assert torch.equal(grad_on, grad_ref)

    # Empty valid slots (all -1) edge case
    empty_experts = torch.full((17, top_k), -1, dtype=torch.long, device=device)
    w_empty = torch.rand((17, top_k), device=device, dtype=torch.float32, requires_grad=True)
    sorted_w_empty = sort_routing_by_expert(empty_experts, w_empty, n_local, (0,) * n_local)[1]
    (grad_empty,) = torch.autograd.grad(sorted_w_empty, w_empty, torch.empty(0, device=device, dtype=torch.float32))
    assert torch.count_nonzero(grad_empty) == 0

    # OFF path
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "0")
    reset_unsort_weights_bwd_hits()
    w_off = weights_data.clone().requires_grad_(True)
    sorted_w_off = sort_routing_by_expert(experts, w_off, n_local, counts)[1]
    (grad_off,) = torch.autograd.grad(sorted_w_off, w_off, upstream)
    assert get_unsort_weights_bwd_hits() == 0
    assert torch.equal(grad_off, grad_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_zero_recompiles_after_warmup(monkeypatch):
    monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "1")
    device = torch.device("cuda")
    hidden, wire_hidden, top_k, n_local = NEMOTRON_HIDDEN, NEMOTRON_WIRE_HIDDEN, 6, 16

    warm_permute_kernels(16, hidden, top_k, device, torch.bfloat16, wire_hidden)
    warm_route_sort_kernels(top_k, n_local, device)

    dev_idx = torch.cuda.current_device()
    kernels = (
        moe_permute._gather_reduce_kernel,
        moe_permute._gather_permute_fwd_kernel,
        moe_permute._weighted_unpermute_bwd_kernel,
        moe_route_sort._unsort_weights_bwd_kernel,
    )
    before = {k.fn.__name__: len(k.device_caches[dev_idx][0]) for k in kernels}

    for n_rows in (1, 7, 16, 33, 257):
        g = torch.Generator().manual_seed(n_rows)
        experts = torch.randint(-1, n_local + 2, (n_rows, top_k), generator=g).to(device)
        weights = torch.rand((n_rows, top_k), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        local_mask = (experts >= 0) & (experts < n_local)
        counts = tuple(torch.bincount(experts[local_mask], minlength=n_local).tolist())
        token_idx, sorted_w, _, _, inv_map = sort_routing_by_expert(experts, weights, n_local, counts)
        tokens_buf = torch.randn((n_rows, wire_hidden), device=device, dtype=torch.bfloat16)
        tokens = tokens_buf[:, :hidden].requires_grad_(True)
        permuted = MoEGatherPermute.apply(tokens, token_idx, inv_map, wire_hidden)
        unpermuted = MoEWeightedUnpermute.apply(permuted, sorted_w.to(torch.bfloat16), token_idx, inv_map, wire_hidden)
        grad_out = torch.randn((n_rows, wire_hidden), device=device, dtype=torch.bfloat16)[:, :hidden]
        torch.autograd.grad(unpermuted, (tokens, weights), grad_out)

    after = {k.fn.__name__: len(k.device_caches[dev_idx][0]) for k in kernels}
    assert after == before, f"post-warmup recompiles detected: before={before}, after={after}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
