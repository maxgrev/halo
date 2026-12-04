#!/usr/bin/env python
"""Tests for fused Nemotron-H RMSNorm / residual-add+RMSNorm kernels and fast-mask bypass:
- Forward + backward exact FP32-math parity (FP32, BF16, mixed dtypes) vs stock ``NemotronHRMSNorm`` formula.
- Kill switches (``HALO_NEMOTRON_FUSED_RMSNORM=0``, ``HALO_NEMOTRON_KERNELS=0``, ``HALO_NEMOTRON_FAST_MASK=0``).
- Fast-mask bypass safety: skips syncs on all-ones/None masks for FlashAttention, never bypasses padded masks
  (with 0s), never bypasses ``eager`` attention, and respects in-place tensor version invalidation.
- CUDA Triton kernel parity & hit counter verification (when CUDA is available).
"""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNorm

from halo.kernels import fused_relu2 as fused_relu2_mod
from halo.kernels.fused_relu2 import _is_1d_aligned8, _launch_relu2_bwd, _launch_relu2_fwd, fused_relu2
from halo.kernels.fused_rmsnorm_residual import (
    fused_add_rmsnorm,
    fused_rmsnorm,
    fused_rmsnorm_enabled,
    get_fused_rmsnorm_hit_breakdown,
    get_fused_rmsnorm_hits,
    reset_fused_rmsnorm_hits,
)
from halo.models.attention.backend_setup import patch_transformers_flash_posids_memo
from halo.models.families import nemotron_h as nemotron_h_mod
from halo.models.families.nemotron_h import (
    ALL_ONES_MASK_VERSION_ATTR,
    _is_plain_nemotron_rms_norm,
    _maybe_fast_mask,
    apply_nemotron_h_patches,
    get_nemotron_fast_mask_hits,
    nemotron_fast_mask_enabled,
    nemotron_fused_residual_norm_enabled,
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
    for var in (
        "HALO_NEMOTRON_FUSED_RMSNORM",
        "HALO_NEMOTRON_FUSED_RESIDUAL_NORM",
        "HALO_NEMOTRON_KERNELS",
        "HALO_NEMOTRON_FAST_MASK",
    ):
        monkeypatch.delenv(var, raising=False)

    assert fused_rmsnorm_enabled() is True
    assert nemotron_fused_residual_norm_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_RESIDUAL_NORM", "0")
    assert nemotron_fused_residual_norm_enabled() is False
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_RESIDUAL_NORM", raising=False)

    monkeypatch.setenv("HALO_NEMOTRON_FUSED_RMSNORM", "0")
    assert fused_rmsnorm_enabled() is False
    assert nemotron_fused_residual_norm_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_RMSNORM", "1")
    assert fused_rmsnorm_enabled() is True
    assert nemotron_fused_residual_norm_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_KERNELS", "0")
    assert fused_rmsnorm_enabled() is False
    assert nemotron_fused_residual_norm_enabled() is False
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


def test_nemotron_model_fused_residual_norm_parity_direct_and_checkpointed(monkeypatch):
    """Multi-layer NemotronHModel fused residual-add + RMSNorm chaining matches unfused reference across
    all-direct layers, mixed direct+checkpointed layers, and final norm_f (including hook safety)."""
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_RESIDUAL_NORM", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_RMSNORM", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)
    apply_nemotron_h_patches()
    torch.manual_seed(_SEED)

    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "num_hidden_layers": 5,
            "layers_block_type": ["mamba", "moe", "full_attention", "moe", "full_attention"],
            "attn_implementation": "eager",
        }
    )
    base = NemotronHForCausalLM(cfg).train()
    ids = torch.randint(4, cfg.vocab_size, (2, 12))

    # Reference with HALO_NEMOTRON_FUSED_RESIDUAL_NORM=0.
    ref = copy.deepcopy(base).train()
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_RESIDUAL_NORM", "0")
    out_ref = ref(input_ids=ids, labels=ids, use_cache=False)
    out_ref.loss.backward()
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_RESIDUAL_NORM", raising=False)

    # 1. All-direct model (no GC): fuses across all 4 consecutive block boundaries + final norm_f = 5 calls.
    direct = copy.deepcopy(base).train()
    fused_calls = 0
    real_fused_add = nemotron_h_mod.fused_add_rmsnorm

    def spy_fused_add(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return real_fused_add(*args, **kwargs)

    with (
        patch.object(nemotron_h_mod, "_is_fused_residual_eligible_tensor", return_value=True),
        patch.object(nemotron_h_mod, "fused_add_rmsnorm", side_effect=spy_fused_add),
    ):
        out_direct = direct(input_ids=ids, labels=ids, use_cache=False)
        out_direct.loss.backward()

    assert fused_calls == 5, f"expected 5 fused_add_rmsnorm calls (layers 1..4 + norm_f), got {fused_calls}"
    torch.testing.assert_close(out_direct.logits, out_ref.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_direct.loss, out_ref.loss, atol=1e-5, rtol=1e-5)
    for (name, p_dir), (_, p_ref) in zip(direct.named_parameters(), ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_dir.grad is None, name
        else:
            torch.testing.assert_close(p_dir.grad, p_ref.grad, atol=1e-4, rtol=1e-4, msg=name)

    # Static RMSNorm check cache must be populated and still respect dynamic hooks.
    assert getattr(direct.model.norm_f, "_halo_plain_rms_static_ok", None) is True
    hook_fired = []
    handle = direct.model.norm_f.register_forward_hook(lambda _m, _inp, out: hook_fired.append(out.shape))
    try:
        assert _is_plain_nemotron_rms_norm(direct.model.norm_f) is False
        fused_calls = 0
        with (
            patch.object(nemotron_h_mod, "_is_fused_residual_eligible_tensor", return_value=True),
            patch.object(nemotron_h_mod, "fused_add_rmsnorm", side_effect=spy_fused_add),
        ):
            direct(input_ids=ids, use_cache=False)
        assert len(hook_fired) == 1
        assert fused_calls == 4  # layers 1..4 fused, norm_f stayed hooked
    finally:
        handle.remove()
    assert _is_plain_nemotron_rms_norm(direct.model.norm_f) is True

    # 2. Mixed direct + checkpointed model: layer 0 (mamba) checkpointed; layers 1..4 (moe/attn) direct ->
    #    boundaries (1->2, 2->3, 3->4, 4->norm_f) fuse (4 calls), checkpointed layer 0 never gets deferred kwargs.
    mixed = copy.deepcopy(base).train()
    enable_scoped_gradient_checkpointing(
        mixed,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        direct_max_tokens=8,
        selective_max_tokens=64,
    )
    fused_calls = 0
    with (
        patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True),
        patch.object(nemotron_h_mod, "_is_fused_residual_eligible_tensor", return_value=True),
        patch.object(nemotron_h_mod, "fused_add_rmsnorm", side_effect=spy_fused_add),
    ):
        out_mixed = mixed(input_ids=ids, labels=ids, use_cache=False)
        out_mixed.loss.backward()

    assert fused_calls == 4, f"expected 4 fused_add_rmsnorm calls on mixed direct+GC model, got {fused_calls}"
    torch.testing.assert_close(out_mixed.logits, out_ref.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_mixed.loss, out_ref.loss, atol=1e-5, rtol=1e-5)
    for (name, p_mix), (_, p_ref) in zip(mixed.named_parameters(), ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_mix.grad is None, name
        else:
            torch.testing.assert_close(p_mix.grad, p_ref.grad, atol=1e-4, rtol=1e-4, msg=name)

    # 3. High-tier budgeted GC: only attention layers (2, 4) are direct; mamba (0) and moe (1, 3) are checkpointed.
    #    Only boundary (4 -> norm_f) fuses (1 call); checkpointed layers 1 and 3 cleanly receive single tensors.
    budgeted = copy.deepcopy(base).train()
    enable_scoped_gradient_checkpointing(
        budgeted,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        direct_max_tokens=4,
        selective_max_tokens=8,
        high_max_tokens=64,
        high_max_layers=2,
    )
    fused_calls = 0
    with (
        patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True),
        patch.object(nemotron_h_mod, "_is_fused_residual_eligible_tensor", return_value=True),
        patch.object(nemotron_h_mod, "fused_add_rmsnorm", side_effect=spy_fused_add),
    ):
        out_budgeted = budgeted(input_ids=ids, labels=ids, use_cache=False)
        out_budgeted.loss.backward()

    assert fused_calls == 1, f"expected 1 fused_add_rmsnorm call (layer 4 -> norm_f), got {fused_calls}"
    torch.testing.assert_close(out_budgeted.logits, out_ref.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_budgeted.loss, out_ref.loss, atol=1e-5, rtol=1e-5)
    for (name, p_bud), (_, p_ref) in zip(budgeted.named_parameters(), ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_bud.grad is None, name
        else:
            torch.testing.assert_close(p_bud.grad, p_ref.grad, atol=1e-4, rtol=1e-4, msg=name)


def test_fused_relu2_1d_kernel_dispatch_and_fallback(monkeypatch):
    """Default-off: contiguous tensors take the 2D tiles. Opt-in ``HALO_FUSED_RELU2_1D=1``: contiguous tensors dispatch to
    vectorized 1D Triton kernels; non-contiguous tensors fall back to 2D kernels."""
    launches: list[tuple[str, tuple, dict]] = []

    def _make_spy(name: str):
        class _SpyKernel:
            def __getitem__(self, grid):
                def _call(*_args, **kwargs):
                    launches.append((name, grid, kwargs))

                return _call

        return _SpyKernel()

    monkeypatch.setattr(fused_relu2_mod, "_relu2_fwd_1d_kernel", _make_spy("fwd_1d"))
    monkeypatch.setattr(fused_relu2_mod, "_relu2_bwd_1d_kernel", _make_spy("bwd_1d"))
    monkeypatch.setattr(fused_relu2_mod, "_relu2_fwd_kernel", _make_spy("fwd_2d"))
    monkeypatch.setattr(fused_relu2_mod, "_relu2_bwd_kernel", _make_spy("bwd_2d"))

    x_contig = torch.randn(16, 128, dtype=torch.bfloat16)
    g_contig = torch.randn(16, 128, dtype=torch.bfloat16)
    assert _is_1d_aligned8(x_contig.numel(), x_contig) is (x_contig.data_ptr() % 16 == 0)

    monkeypatch.delenv("HALO_FUSED_RELU2_1D", raising=False)
    _launch_relu2_fwd(x_contig)
    _launch_relu2_bwd(x_contig, g_contig)
    assert [name for name, _, _ in launches] == ["fwd_2d", "bwd_2d"]

    launches.clear()
    monkeypatch.setenv("HALO_FUSED_RELU2_1D", "1")
    _launch_relu2_fwd(x_contig)
    _launch_relu2_bwd(x_contig, g_contig)
    assert [name for name, _, _ in launches] == ["fwd_1d", "bwd_1d"]
    assert launches[0][1] == (1,)  # 16 * 128 == 2048 -> 1 block
    assert launches[0][2]["BLOCK_SIZE"] == 2048
    assert launches[0][2]["num_warps"] == 8
    assert launches[1][2]["BLOCK_SIZE"] == 2048
    assert launches[1][2]["num_warps"] == 8

    # Non-contiguous 2D tensor with unit last stride (row slice) must fall back to 2D kernels.
    launches.clear()
    x_strided = torch.randn(32, 128, dtype=torch.bfloat16)[::2]
    assert not x_strided.is_contiguous() and x_strided.stride(1) == 1
    _launch_relu2_fwd(x_strided)
    _launch_relu2_bwd(x_strided, g_contig)
    assert [name for name, _, _ in launches] == ["fwd_2d", "bwd_2d"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton fused_relu2 1D parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(13, 37), (64, 1856), (129, 2688)])
def test_cuda_fused_relu2_1d_bit_exact_parity(dtype, shape, monkeypatch):
    """Vectorized 1D contiguous Triton relu2 fwd/bwd matches both 2D strided kernel (0.0 bit-exact) and eager."""
    monkeypatch.setenv("HALO_FUSED_RELU2_1D", "1")
    torch.manual_seed(_SEED)
    rows, width = shape
    x_contig = torch.randn(rows, width, device="cuda", dtype=dtype, requires_grad=True)
    g_contig = torch.randn(rows, width, device="cuda", dtype=dtype)

    # Contiguous 1D path.
    y_1d = fused_relu2(x_contig)
    (dx_1d,) = torch.autograd.grad(y_1d, x_contig, g_contig)

    # Non-contiguous 2D fallback path with identical values.
    x_buf = torch.empty(rows * 2, width, device="cuda", dtype=dtype)
    x_buf[::2].copy_(x_contig.detach())
    x_strided = x_buf[::2]
    assert not x_strided.is_contiguous()
    y_2d = _launch_relu2_fwd(x_strided)
    dx_2d = _launch_relu2_bwd(x_strided, g_contig)

    torch.testing.assert_close(y_1d, y_2d, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dx_1d, dx_2d, atol=0.0, rtol=0.0)

    # Eager FP32-math reference.
    x_ref = x_contig.detach().float().requires_grad_(True)
    y_ref = torch.relu(x_ref).square().to(dtype)
    (dx_ref,) = torch.autograd.grad(torch.relu(x_ref).square(), x_ref, g_contig.float())
    torch.testing.assert_close(y_1d, y_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dx_1d, dx_ref.to(dtype), atol=0.0, rtol=0.0)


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
