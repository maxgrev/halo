"""CPU unit tests for Muse-Glimmer Wave 1 kernels, softcapped sync-free FLCE, and dense HBM-budgeted GC."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.kernels.fused_linear_ce import sync_free_causal_lm_loss
from halo.kernels.muse_glimmer import (
    muse_glimmer_centered_norm_add,
    muse_glimmer_qk_norm_rope,
    muse_glimmer_rms_norm,
    muse_glimmer_sandwich_norm_add_norm,
    muse_glimmer_sigmoid_gate,
    muse_glimmer_swiglu,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.gradient_checkpointing import (
    compute_dense_direct_layer_count,
    estimate_dense_layer_activation_bytes,
)


def test_softcapped_sync_free_flce_matches_muse_head_transform_cpu():
    torch.manual_seed(0)
    B, T, H, V = 2, 16, 32, 128
    logit_scale = 0.19611613513818404
    softcap = 20.0

    hidden_ref = torch.randn(B, T, H, dtype=torch.float32, requires_grad=True)
    weight_ref = torch.randn(V, H, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, V, (B, T))
    labels[:, :4] = -100

    logits = F.linear(hidden_ref, weight_ref) * logit_scale
    logits = torch.tanh(logits / softcap) * softcap
    shift_logits = logits[:, :-1, :].reshape(-1, V)
    shift_labels = labels[:, 1:].reshape(-1)
    loss_ref = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="mean")
    loss_ref.backward()

    hidden_opt = hidden_ref.detach().clone().requires_grad_(True)
    weight_opt = weight_ref.detach().clone().requires_grad_(True)
    loss_opt, acc_opt = sync_free_causal_lm_loss(
        hidden_opt,
        weight_opt,
        labels,
        return_token_accuracy=True,
        chunk_rows=7,
        logit_scale=logit_scale,
        softcap=softcap,
    )
    loss_opt.backward()

    valid = shift_labels != -100
    expected_acc = (shift_logits.argmax(dim=-1)[valid] == shift_labels[valid]).float().mean()
    assert torch.allclose(loss_opt, loss_ref, atol=1e-5, rtol=1e-5)
    assert acc_opt is not None and torch.allclose(acc_opt, expected_acc, atol=1e-6)
    assert torch.allclose(hidden_opt.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(weight_opt.grad, weight_ref.grad, atol=1e-5, rtol=1e-5)


def test_softcapped_sync_free_flce_frozen_head_skips_weight_grad():
    torch.manual_seed(1)
    hidden = torch.randn(1, 12, 16, requires_grad=True)
    weight = torch.randn(64, 16, requires_grad=False)
    labels = torch.randint(0, 64, (1, 12))
    loss, _ = sync_free_causal_lm_loss(
        hidden,
        weight,
        labels,
        return_token_accuracy=True,
        logit_scale=0.196,
        softcap=20.0,
    )
    loss.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert weight.grad is None


def test_muse_glimmer_cpu_fallbacks_match_upstream_formulas():
    torch.manual_seed(2)
    x = torch.randn(2, 8, 64, requires_grad=True)
    r = torch.randn(2, 8, 64, requires_grad=True)
    w1 = torch.randn(64) * 0.1
    w2 = torch.randn(64) * 0.1

    y = muse_glimmer_rms_norm(x, w1, 1e-5, centered=True)
    y_ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w1.float())).type_as(x)
    assert torch.allclose(y, y_ref, atol=1e-6)

    out_add = muse_glimmer_centered_norm_add(x, r, w1, 1e-8)
    ref_add = r + (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-8) * (1.0 + w1.float())).type_as(
        x
    )
    assert torch.allclose(out_add, ref_add, atol=1e-6)

    mid, nxt = muse_glimmer_sandwich_norm_add_norm(x, r, w1, 1e-8, w2, 1e-5)
    assert torch.allclose(mid, ref_add, atol=1e-6)
    nxt_ref = (
        mid.float() * torch.rsqrt(mid.float().pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w2.float())
    ).type_as(mid)
    assert torch.allclose(nxt, nxt_ref, atol=1e-6)

    q = torch.randn(2, 8, 4, 32)
    k = torch.randn(2, 8, 2, 32)
    cos = torch.randn(2, 8, 32)
    sin = torch.randn(2, 8, 32)
    qo, ko = muse_glimmer_qk_norm_rope(q, k, cos, sin, 1e-5, 3.87)
    assert qo.shape == (2, 4, 8, 32) and ko.shape == (2, 2, 8, 32)
    qo_nope, ko_nope = muse_glimmer_qk_norm_rope(q, k, None, None, 1e-5, 3.87)
    assert qo_nope.shape == (2, 4, 8, 32) and ko_nope.shape == (2, 2, 8, 32)

    a = torch.randn(2, 8, 64)
    g = torch.randn(2, 8, 64)
    assert torch.allclose(muse_glimmer_sigmoid_gate(a, g), a * torch.sigmoid(g), atol=1e-6)
    assert torch.allclose(muse_glimmer_swiglu(a, g), F.silu(a) * g, atol=1e-6)


def test_dense_budgeted_gc_layer_counts_across_muse_glimmer_ladder():
    # Muse-Glimmer-30B on 1x H200 (139.81 GiB VRAM, ~57.7 GiB weights+opt, 14 GiB safety reserve -> ~68.1 GiB avail).
    total_vram = int(139.81 * (1024**3))
    static_alloc = int(57.7 * (1024**3))
    num_layers, hidden, inter, q_dim = 52, 6656, 19968, 4096

    k_1k = compute_dense_direct_layer_count(num_layers, 1024, hidden, inter, q_dim, total_vram, static_alloc)
    k_4k = compute_dense_direct_layer_count(num_layers, 4096, hidden, inter, q_dim, total_vram, static_alloc)
    k_8k = compute_dense_direct_layer_count(num_layers, 8192, hidden, inter, q_dim, total_vram, static_alloc)
    k_16k = compute_dense_direct_layer_count(num_layers, 16384, hidden, inter, q_dim, total_vram, static_alloc)
    k_32k = compute_dense_direct_layer_count(num_layers, 32768, hidden, inter, q_dim, total_vram, static_alloc)
    k_49k = compute_dense_direct_layer_count(num_layers, 49152, hidden, inter, q_dim, total_vram, static_alloc)

    assert k_1k == 52
    assert k_4k >= 50
    assert 20 <= k_8k < k_4k
    assert 9 <= k_16k < k_8k
    assert 2 <= k_32k < k_16k
    assert 1 <= k_49k <= k_32k
    assert estimate_dense_layer_activation_bytes(4096, hidden, inter, q_dim) > 1024**3


def test_apply_muse_glimmer_patches_is_idempotent():
    apply_muse_glimmer_patches()
    apply_muse_glimmer_patches()
