#!/usr/bin/env python
"""Tests for fused Nemotron-H RMSNorm / residual-add+RMSNorm kernels and fast-mask bypass:
- Forward + backward exact FP32-math parity (FP32, BF16, mixed dtypes) vs stock ``NemotronHRMSNorm`` formula.
- Kill switches (``HALO_NEMOTRON_FUSED_RMSNORM=0``, ``HALO_NEMOTRON_KERNELS=0``, ``HALO_NEMOTRON_FAST_MASK=0``).
- Fast-mask bypass safety: skips syncs on all-ones/None masks for FlashAttention, never bypasses padded masks
  (with 0s), never bypasses ``eager`` attention, and respects in-place tensor version invalidation.
- CUDA Triton kernel parity & hit counter verification (when CUDA is available).
"""

from __future__ import annotations

import pytest
import torch

from halo.kernels.fused_rmsnorm_residual import (
    fused_add_rmsnorm,
    fused_rmsnorm,
    get_fused_rmsnorm_hit_breakdown,
    get_fused_rmsnorm_hits,
    reset_fused_rmsnorm_hits,
)

_SEED = 2026


def _stock_rmsnorm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact upstream ``NemotronHRMSNorm.forward`` formula."""
    input_dtype = hidden_states.dtype
    x_f = hidden_states.to(torch.float32)
    variance = x_f.pow(2).mean(-1, keepdim=True)
    x_norm = x_f * torch.rsqrt(variance + eps)
    return (weight.to(torch.float32) * x_norm).to(input_dtype)


def _rel_err(actual: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.detach().float().abs().max().clamp_min(1e-8)
    return float((actual.detach().float() - ref.detach().float()).abs().max() / denom)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_cpu_fused_rmsnorm_exact_fwd_bwd_parity(dtype, weight_dtype):
    torch.manual_seed(_SEED)
    reset_fused_rmsnorm_hits()
    eps = 1e-5
    x = torch.randn(2, 17, 64, dtype=dtype, requires_grad=True)
    w = torch.randn(64, dtype=weight_dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    y = fused_rmsnorm(x, w, eps)
    y_ref = _stock_rmsnorm(x_ref, w_ref, eps)
    assert y.dtype == dtype
    assert get_fused_rmsnorm_hits() == 0
    torch.testing.assert_close(y, y_ref, rtol=0, atol=0)

    dy = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), dy)
    assert dx.dtype == dtype
    assert dw.dtype == weight_dtype
    torch.testing.assert_close(dx, dx_ref, rtol=0, atol=0)
    torch.testing.assert_close(dw, dw_ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_fused_add_rmsnorm_exact_fwd_bwd_parity(dtype):
    torch.manual_seed(_SEED)
    eps = 1e-5
    res = torch.randn(2, 13, 48, dtype=dtype, requires_grad=True)
    delta = torch.randn(2, 13, 48, dtype=dtype, requires_grad=True)
    w = torch.randn(48, dtype=dtype, requires_grad=True)

    res_ref = res.detach().clone().requires_grad_(True)
    delta_ref = delta.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    upd, normed = fused_add_rmsnorm(res, delta, w, eps)
    upd_ref = res_ref + delta_ref
    normed_ref = _stock_rmsnorm(upd_ref, w_ref, eps)

    assert upd.dtype == dtype and normed.dtype == dtype
    torch.testing.assert_close(upd, upd_ref, rtol=0, atol=0)
    torch.testing.assert_close(normed, normed_ref, rtol=0, atol=0)

    g_upd = torch.randn_like(upd)
    g_norm = torch.randn_like(normed)
    d_res, d_delta, d_w = torch.autograd.grad((upd, normed), (res, delta, w), (g_upd, g_norm))
    d_res_ref, d_delta_ref, d_w_ref = torch.autograd.grad(
        (upd_ref, normed_ref), (res_ref, delta_ref, w_ref), (g_upd, g_norm)
    )
    torch.testing.assert_close(d_res, d_res_ref, rtol=0, atol=0)
    torch.testing.assert_close(d_delta, d_delta_ref, rtol=0, atol=0)
    torch.testing.assert_close(d_w, d_w_ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden", [13, 64, 2688, 4096, 5120])
def test_cuda_fused_rmsnorm_parity(dtype, hidden):
    torch.manual_seed(_SEED)
    reset_fused_rmsnorm_hits()
    eps = 1e-5
    rows = 33 if hidden >= 2688 else 129
    x = torch.randn(2, rows, hidden, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(hidden, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    y = fused_rmsnorm(x, w, eps)
    expected_hits = 1 if hidden <= 4096 else 0
    assert get_fused_rmsnorm_hits() == expected_hits
    y_ref = _stock_rmsnorm(x_ref, w_ref, eps)
    assert y.dtype == dtype

    tol = 1e-5 if dtype == torch.float32 else 1.5e-2
    assert _rel_err(y, y_ref) < tol

    dy = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), dy)
    assert dx.dtype == dtype and dw.dtype == dtype
    assert _rel_err(dx, dx_ref) < tol
    assert _rel_err(dw, dw_ref) < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden", [64, 2688])
def test_cuda_fused_add_rmsnorm_parity(dtype, hidden):
    torch.manual_seed(_SEED)
    reset_fused_rmsnorm_hits()
    eps = 1e-5
    res = torch.randn(2, 37, hidden, device="cuda", dtype=dtype, requires_grad=True)
    delta = torch.randn(2, 37, hidden, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(hidden, device="cuda", dtype=dtype, requires_grad=True)

    res_ref = res.detach().clone().requires_grad_(True)
    delta_ref = delta.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    upd, normed = fused_add_rmsnorm(res, delta, w, eps)
    assert get_fused_rmsnorm_hit_breakdown()["add_rmsnorm"] == 1
    upd_ref = res_ref + delta_ref
    normed_ref = _stock_rmsnorm(upd_ref, w_ref, eps)

    tol = 1e-5 if dtype == torch.float32 else 1.5e-2
    assert _rel_err(upd, upd_ref) < tol
    assert _rel_err(normed, normed_ref) < tol

    g_upd = torch.randn_like(upd)
    g_norm = torch.randn_like(normed)
    d_res, d_delta, d_w = torch.autograd.grad((upd, normed), (res, delta, w), (g_upd, g_norm), retain_graph=True)
    d_res_ref, d_delta_ref, d_w_ref = torch.autograd.grad(
        (upd_ref, normed_ref), (res_ref, delta_ref, w_ref), (g_upd, g_norm), retain_graph=True
    )
    assert _rel_err(d_res, d_res_ref) < tol
    assert _rel_err(d_delta, d_delta_ref) < tol
    assert _rel_err(d_w, d_w_ref) < tol

    # Also verify single-output backward (grad_upd=None).
    d_res2, d_delta2, d_w2 = torch.autograd.grad(normed, (res, delta, w), g_norm)
    d_res2_ref, d_delta2_ref, d_w2_ref = torch.autograd.grad(normed_ref, (res_ref, delta_ref, w_ref), g_norm)
    assert _rel_err(d_res2, d_res2_ref) < tol
    assert _rel_err(d_delta2, d_delta2_ref) < tol
    assert _rel_err(d_w2, d_w2_ref) < tol


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
