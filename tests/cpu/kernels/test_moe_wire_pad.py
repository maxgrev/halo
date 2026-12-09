#!/usr/bin/env python
"""Tests for zero-copy wire-padded MoE permute/unpermute, Triton strided gather, and single-launch unsort backward."""

from __future__ import annotations

import pytest
import torch

from halo.distributed.expert_parallel.deepep.backends import (
    _ElasticBackend,
)
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    build_inv_map,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
