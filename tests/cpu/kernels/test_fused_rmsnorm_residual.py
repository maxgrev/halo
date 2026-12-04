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
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNorm

from halo.kernels.fused_rmsnorm_residual import (
    fused_add_rmsnorm,
    fused_rmsnorm,
    fused_rmsnorm_enabled,
    get_fused_rmsnorm_hit_breakdown,
    get_fused_rmsnorm_hits,
    reset_fused_rmsnorm_hits,
)
from halo.models.attention.backend_setup import patch_transformers_flash_posids_memo
from halo.models.families.nemotron_h import (
    ALL_ONES_MASK_VERSION_ATTR,
    _maybe_fast_mask,
    apply_nemotron_h_patches,
    get_nemotron_fast_mask_hits,
    nemotron_fast_mask_enabled,
    reset_nemotron_fast_mask_hits,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.packed_flash_varlen import AttentionHostReads, install_reference_flash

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


def test_env_flag_kill_switches_and_hit_counters(monkeypatch):
    for var in ("HALO_NEMOTRON_FUSED_RMSNORM", "HALO_NEMOTRON_KERNELS", "HALO_NEMOTRON_FAST_MASK"):
        monkeypatch.delenv(var, raising=False)

    assert fused_rmsnorm_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_RMSNORM", "0")
    assert fused_rmsnorm_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_RMSNORM", "1")
    assert fused_rmsnorm_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_KERNELS", "0")
    assert fused_rmsnorm_enabled() is False
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)

    assert nemotron_fast_mask_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_FAST_MASK", "0")
    assert nemotron_fast_mask_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_FAST_MASK", "1")
    assert nemotron_fast_mask_enabled() is True

    reset_fused_rmsnorm_hits()
    assert get_fused_rmsnorm_hits() == 0
    assert get_fused_rmsnorm_hit_breakdown() == {"rmsnorm": 0, "add_rmsnorm": 0}
    reset_nemotron_fast_mask_hits()
    assert get_nemotron_fast_mask_hits() == 0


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


def test_fast_mask_bypass_safety_and_invalidation(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_FAST_MASK", raising=False)
    cfg_fa = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg_fa._attn_implementation = "flash_attention_2"
    cfg_eager = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg_eager._attn_implementation = "eager"
    cfg_sdpa = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg_sdpa._attn_implementation = "sdpa"

    ids = torch.randint(4, cfg_fa.vocab_size, (2, 16))
    all_ones = torch.ones((2, 16), dtype=torch.long)
    padded = torch.ones((2, 16), dtype=torch.long)
    padded[1, -4:] = 0

    # 1. Flash attention + None mask -> bypasses cleanly.
    reset_nemotron_fast_mask_hits()
    out_none = _maybe_fast_mask(cfg_fa, ids, None, None, None, False, {}, synthesized_posids=True)
    assert out_none == {"full_attention": None, "linear_attention": None}
    assert get_nemotron_fast_mask_hits() == 1

    # 2. Flash attention + all-ones 2D mask -> bypasses and stamps _halo_all_ones_version.
    out_ones = _maybe_fast_mask(cfg_fa, ids, all_ones, None, None, False, {}, synthesized_posids=True)
    assert out_ones == {"full_attention": None, "linear_attention": None}
    assert getattr(all_ones, ALL_ONES_MASK_VERSION_ATTR, None) == all_ones._version
    assert get_nemotron_fast_mask_hits() == 2

    # 3. Reusing the same all-ones mask hits the zero-sync version tag (0 host reads).
    reads = AttentionHostReads()
    with reads:
        out_cached = _maybe_fast_mask(cfg_fa, ids, all_ones, None, None, False, {}, synthesized_posids=True)
    assert out_cached == {"full_attention": None, "linear_attention": None}
    assert reads.reads == []
    assert get_nemotron_fast_mask_hits() == 3

    # 4. In-place mutation introducing a 0 invalidates the version tag and refuses bypass!
    all_ones[0, -1] = 0
    out_mutated = _maybe_fast_mask(cfg_fa, ids, all_ones, None, None, False, {}, synthesized_posids=True)
    assert out_mutated is all_ones
    assert get_nemotron_fast_mask_hits() == 3

    # 5. Padded batch (contains 0s) must NEVER bypass.
    out_padded = _maybe_fast_mask(cfg_fa, ids, padded, None, None, False, {}, synthesized_posids=True)
    assert out_padded is padded
    assert get_nemotron_fast_mask_hits() == 3

    # 6. Eager attention must NEVER bypass (even with None or all-ones mask).
    fresh_ones = torch.ones((2, 16), dtype=torch.long)
    assert _maybe_fast_mask(cfg_eager, ids, None, None, None, False, {}, synthesized_posids=True) is None
    assert _maybe_fast_mask(cfg_eager, ids, fresh_ones, None, None, False, {}, synthesized_posids=True) is fresh_ones
    assert get_nemotron_fast_mask_hits() == 3

    # 7. SDPA bypasses when position_ids was synthesized/None, but NOT with external position_ids.
    ext_pos = torch.arange(16).unsqueeze(0).expand(2, -1)
    assert (
        _maybe_fast_mask(cfg_sdpa, ids, fresh_ones, ext_pos, None, False, {}, synthesized_posids=False) is fresh_ones
    )
    out_sdpa = _maybe_fast_mask(cfg_sdpa, ids, fresh_ones, ext_pos, None, False, {}, synthesized_posids=True)
    assert out_sdpa == {"full_attention": None, "linear_attention": None}
    assert get_nemotron_fast_mask_hits() == 4

    # 8. Kill switch HALO_NEMOTRON_FAST_MASK=0 and use_cache=True both disable bypass.
    assert _maybe_fast_mask(cfg_fa, ids, fresh_ones, None, None, True, {}, synthesized_posids=True) is fresh_ones
    monkeypatch.setenv("HALO_NEMOTRON_FAST_MASK", "0")
    assert _maybe_fast_mask(cfg_fa, ids, None, None, None, False, {}, synthesized_posids=True) is None
    assert _maybe_fast_mask(cfg_fa, ids, fresh_ones, None, None, False, {}, synthesized_posids=True) is fresh_ones
    assert get_nemotron_fast_mask_hits() == 4


def test_nemotron_model_fast_mask_eager_and_flash_integration(monkeypatch):
    """End-to-end NemotronHForCausalLM check: eager keeps causal mask, flash avoids redundant .all() syncs."""
    monkeypatch.delenv("HALO_NEMOTRON_FAST_MASK", raising=False)
    for attr in ("_is_packed_sequence", "prepare_fa_kwargs_from_position_ids"):
        monkeypatch.setattr(flash_utils, attr, getattr(flash_utils, attr))
    patch_transformers_flash_posids_memo()
    apply_nemotron_h_patches()
    torch.manual_seed(_SEED)

    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "num_hidden_layers": 4,
            "layers_block_type": ["mamba", "full_attention", "moe", "full_attention"],
        }
    )

    # Eager attention: fast mask must stay off and outputs must match kill-switched run bit-for-bit.
    model_eager = NemotronHForCausalLM(cfg).eval()
    model_eager.config._attn_implementation = "eager"
    ids = torch.randint(4, cfg.vocab_size, (2, 12))
    mask_ones = torch.ones_like(ids)
    reset_nemotron_fast_mask_hits()
    with torch.no_grad():
        logits_eager_on = model_eager(input_ids=ids, attention_mask=mask_ones, use_cache=False).logits
    assert get_nemotron_fast_mask_hits() == 0
    monkeypatch.setenv("HALO_NEMOTRON_FAST_MASK", "0")
    with torch.no_grad():
        logits_eager_off = model_eager(input_ids=ids, attention_mask=mask_ones, use_cache=False).logits
    torch.testing.assert_close(logits_eager_on, logits_eager_off, rtol=0, atol=0)
    monkeypatch.delenv("HALO_NEMOTRON_FAST_MASK", raising=False)

    # Flash attention with GC + pre-tagged all-ones 2D mask -> 0 host sync reads in forward + backward.
    model_fa = NemotronHForCausalLM(cfg).train()
    model_fa.config._attn_implementation = "flash_attention_2"
    enable_scoped_gradient_checkpointing(model_fa, gradient_checkpointing_kwargs={"use_reentrant": True})

    reads = AttentionHostReads()
    install_reference_flash(reads, attn_implementation="flash_attention_2")
    reads.attending("flash_attention_2")

    ids1 = torch.randint(4, cfg.vocab_size, (1, 12))
    mask1 = torch.ones_like(ids1)
    # First call performs at most 1 __bool__ check (instead of 2 from create_causal_mask + create_recurrent_attention_mask).
    reset_nemotron_fast_mask_hits()
    reads.reads.clear()
    with reads:
        loss1 = model_fa(input_ids=ids1, attention_mask=mask1, labels=ids1, use_cache=False).loss
        loss1.backward()
    assert get_nemotron_fast_mask_hits() == 1
    assert reads.reads.count("__bool__") <= 1, f"expected <=1 mask sync, got {reads.reads}"

    # Second call with the same all-ones mask hits the version tag -> 0 syncs!
    reads.reads.clear()
    with reads:
        loss2 = model_fa(input_ids=ids1, attention_mask=mask1, labels=ids1, use_cache=False).loss
        loss2.backward()
    assert get_nemotron_fast_mask_hits() == 2
    assert reads.reads == [], f"expected 0 syncs on version-tagged all-ones mask, got {reads.reads}"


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for patched NemotronHRMSNorm test")
def test_cuda_patched_nemotron_rms_norm_matches_stock_and_respects_kill_switch(monkeypatch):
    apply_nemotron_h_patches()
    torch.manual_seed(_SEED)
    norm = NemotronHRMSNorm(2688, eps=1e-5).cuda().to(torch.bfloat16)
    x = torch.randn(1, 64, 2688, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    reset_fused_rmsnorm_hits()
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_RMSNORM", raising=False)
    y = norm(x)
    assert get_fused_rmsnorm_hits() == 1

    monkeypatch.setenv("HALO_NEMOTRON_FUSED_RMSNORM", "0")
    y_stock = norm(x_ref)
    assert get_fused_rmsnorm_hits() == 1
    assert _rel_err(y, y_stock) < 1.5e-2
