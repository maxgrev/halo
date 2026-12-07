"""CPU unit tests for Muse-Glimmer Wave 1/2 kernels, fused LoRA helpers, softcapped FLCE, and dense HBM-budgeted GC."""

from __future__ import annotations

import contextlib
import inspect
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

import halo.models.gradient_checkpointing as gc_mod
from halo.kernels.fused_linear_ce import sync_free_causal_lm_loss
from halo.kernels.fused_lora import (
    _as_mm_2d,
    _branch_fused_params,
    _get_or_pack_weights,
    _philox_2d_counter_lane,
    _philox_dropout,
    _philox_dropout_2x,
    _philox_dropout_3x,
    _philox_dropout_bwd_add_inplace,
    _philox_dual_dropout_bwd_add_inplace,
    _philox_triple_dropout_bwd_add_inplace,
    _qkvg_base_dx_no_cat,
    fused_lora_enabled,
    fused_lora_matmul_enabled,
    fused_lora_no_cat_bwd_enabled,
    fused_swiglu_down_lora,
    get_fused_lora_counts,
    lora_save_xdrop_active,
    muse_glimmer_memopt_swiglu_enabled,
    reset_fused_lora_counts,
    set_lora_save_xdrop_active,
)
from halo.kernels.muse_glimmer import (
    muse_glimmer_centered_norm_add,
    muse_glimmer_memopt_swiglu_dense_enabled,
    muse_glimmer_qk_norm_rope,
    muse_glimmer_rms_norm,
    muse_glimmer_sandwich_norm_add_norm,
    muse_glimmer_sigmoid_gate,
    muse_glimmer_swiglu,
    muse_glimmer_swiglu_down_dense,
    muse_glimmer_swiglu_packed,
)
from halo.models.families.muse_glimmer import (
    ALL_ONES_MASK_VERSION_ATTR,
    _can_use_fused_muse_glimmer_head,
    _ensure_fsdp_lm_head_unsharded,
    _maybe_fast_attention_mask,
    _run_decoder_self_attn,
    apply_muse_glimmer_patches,
)
from halo.models.gradient_checkpointing import (
    _DenseBudgetState,
    _layer_uses_fused_lora,
    _make_dense_budget_checkpoint_func,
    compute_dense_direct_layer_count,
    compute_dense_layer_budget,
    dense_budgeted_gc_fsdp_enabled,
    estimate_dense_layer_activation_bytes,
    estimate_dense_mlp_only_activation_bytes,
    estimate_fsdp_transient_overhead_bytes,
    install_dense_budgeted_gc,
)
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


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


def test_muse_glimmer_swiglu_packed_and_strided_sigmoid_gate_cpu():
    torch.manual_seed(7)
    gu_ref = torch.randn(2, 8, 128, requires_grad=True)
    g_ref, u_ref = gu_ref.chunk(2, dim=-1)
    y_ref = F.silu(g_ref) * u_ref
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)

    gu_opt = gu_ref.detach().clone().requires_grad_(True)
    y_opt = muse_glimmer_swiglu_packed(gu_opt)
    y_opt.backward(dy)
    assert torch.allclose(y_opt, y_ref, atol=1e-6)
    assert torch.allclose(gu_opt.grad, gu_ref.grad, atol=1e-6)

    qkvg = torch.randn(2, 8, 192, requires_grad=True)
    a_ref = torch.randn(2, 8, 64, requires_grad=True)
    gate_strided = qkvg[..., 128:]
    assert not gate_strided.is_contiguous()
    out_ref = a_ref * torch.sigmoid(gate_strided)
    do = torch.randn_like(out_ref)
    out_ref.backward(do)

    qkvg_opt = qkvg.detach().clone().requires_grad_(True)
    a_opt = a_ref.detach().clone().requires_grad_(True)
    out_opt = muse_glimmer_sigmoid_gate(a_opt, qkvg_opt[..., 128:])
    out_opt.backward(do)
    assert torch.allclose(out_opt, out_ref, atol=1e-6)
    assert torch.allclose(a_opt.grad, a_ref.grad, atol=1e-6)
    assert torch.allclose(qkvg_opt.grad, qkvg.grad, atol=1e-6)


def test_dense_budgeted_gc_layer_counts_with_fused_lora():
    total_vram = int(139.81 * (1024**3))
    static_alloc = int(57.7 * (1024**3))
    num_layers, hidden, inter, q_dim = 52, 6656, 19968, 4096

    # MemOpt SwiGLU (default) drops saved swiglu_out and tightens per-layer footprint.
    k_4k = compute_dense_direct_layer_count(
        num_layers, 4096, hidden, inter, q_dim, total_vram, static_alloc, fused_lora=True
    )
    k_16k = compute_dense_direct_layer_count(
        num_layers, 16384, hidden, inter, q_dim, total_vram, static_alloc, fused_lora=True
    )
    k_32k = compute_dense_direct_layer_count(
        num_layers, 32768, hidden, inter, q_dim, total_vram, static_alloc, fused_lora=True
    )

    assert k_4k == 52
    assert 16 <= k_16k <= 20
    assert 5 <= k_32k <= 8
    assert estimate_dense_layer_activation_bytes(4096, hidden, inter, q_dim, fused_lora=True, memopt_swiglu=True) < (
        estimate_dense_layer_activation_bytes(4096, hidden, inter, q_dim, fused_lora=True, memopt_swiglu=False)
    )
    assert estimate_dense_layer_activation_bytes(4096, hidden, inter, q_dim, fused_lora=True, memopt_swiglu=False) < (
        estimate_dense_layer_activation_bytes(4096, hidden, inter, q_dim, fused_lora=False)
    )

    # Legacy (non-MemOpt) SwiGLU estimate remains preserved when memopt_swiglu=False.
    k_16k_legacy = compute_dense_direct_layer_count(
        num_layers, 16384, hidden, inter, q_dim, total_vram, static_alloc, fused_lora=True, memopt_swiglu=False
    )
    k_32k_legacy = compute_dense_direct_layer_count(
        num_layers, 32768, hidden, inter, q_dim, total_vram, static_alloc, fused_lora=True, memopt_swiglu=False
    )
    assert 12 <= k_16k_legacy <= 15
    assert 3 <= k_32k_legacy <= 6


def test_get_or_pack_weights_zero_extra_memory_and_cache_invalidation_cpu():
    torch.manual_seed(11)
    owner = nn.Module()
    w1 = nn.Parameter(torch.randn(16, 32), requires_grad=False)
    w2 = nn.Parameter(torch.randn(8, 32), requires_grad=False)
    w3 = nn.Parameter(torch.randn(24, 32), requires_grad=False)
    w1_orig, w2_orig, w3_orig = w1.clone(), w2.clone(), w3.clone()

    # Default require_cuda=True declines CPU weights cleanly.
    assert _get_or_pack_weights(owner, "_packed", (w1, w2, w3)) is None

    res = _get_or_pack_weights(owner, "_packed", (w1, w2, w3), require_cuda=False)
    assert res is not None
    packed, offsets = res
    assert offsets == (0, 16, 24, 48)
    assert packed.shape == (48, 32)
    assert torch.equal(w1, w1_orig) and torch.equal(w2, w2_orig) and torch.equal(w3, w3_orig)
    assert w1.data_ptr() == packed[0:16].data_ptr()
    assert w2.data_ptr() == packed[16:24].data_ptr()
    assert w3.data_ptr() == packed[24:48].data_ptr()

    # Subsequent lookup hits cache with exact same packed tensor.
    res2 = _get_or_pack_weights(owner, "_packed", (w1, w2, w3), require_cuda=False)
    assert res2 is not None and res2[0] is packed

    # Replacing a weight invalidates the cache and repacks.
    w2_new = nn.Parameter(torch.randn(8, 32), requires_grad=False)
    res3 = _get_or_pack_weights(owner, "_packed", (w1, w2_new, w3), require_cuda=False)
    assert res3 is not None and res3[0] is not packed
    assert w2_new.data_ptr() == res3[0][16:24].data_ptr()


def test_view_return_packed_qkvg_autograd_sanity_cpu():
    torch.manual_seed(13)

    class _PackedSplitFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, w: torch.Tensor, o1: int, o2: int, o3: int, o4: int):
            orig = x.shape
            x2d = x.reshape(-1, orig[-1])
            qkvg = torch.mm(x2d, w.t())
            ctx.save_for_backward(w)
            ctx.meta = (orig, o1, o2, o3, o4)
            qkvg_nd = qkvg.view(*orig[:-1], o4)
            return qkvg_nd[..., :o1], qkvg_nd[..., o1:o2], qkvg_nd[..., o2:o3], qkvg_nd[..., o3:o4]

        @staticmethod
        def backward(ctx, dq, dk, dv, dg):
            (w,) = ctx.saved_tensors
            orig, o1, o2, o3, o4 = ctx.meta
            m = orig[0] * orig[1]
            dqkvg = torch.cat(
                (dq.reshape(m, o1), dk.reshape(m, o2 - o1), dv.reshape(m, o3 - o2), dg.reshape(m, o4 - o3)),
                dim=-1,
            )
            return torch.mm(dqkvg, w).view(orig), None, None, None, None, None

    B, S, H = 2, 6, 32
    o1, o2, o3, o4 = 64, 80, 96, 160
    x0 = torch.randn(B, S, H)
    w = torch.randn(o4, H)

    x_ref = x0.clone().requires_grad_(True)
    y_all = F.linear(x_ref, w)
    q_r = y_all[..., :o1].view(B, S, 4, 16)
    k_r = y_all[..., o1:o2].view(B, S, 1, 16)
    v_r = y_all[..., o2:o3].view(B, S, 1, 16).transpose(1, 2)
    g_r = y_all[..., o3:o4]
    loss_ref = (q_r * 0.5).sum() + (k_r * 0.3).sum() + (v_r * 0.7).sum() + (g_r * 0.2).sum()
    loss_ref.backward()

    x_opt = x0.clone().requires_grad_(True)
    q_o, k_o, v_o, g_o = _PackedSplitFn.apply(x_opt, w, o1, o2, o3, o4)
    q_v = q_o.view(B, S, 4, 16)
    k_v = k_o.view(B, S, 1, 16)
    v_v = v_o.view(B, S, 1, 16).transpose(1, 2)
    loss_opt = (q_v * 0.5).sum() + (k_v * 0.3).sum() + (v_v * 0.7).sum() + (g_o * 0.2).sum()
    loss_opt.backward()

    assert torch.allclose(loss_opt, loss_ref, atol=1e-5)
    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-5)


def test_layer_uses_fused_lora_and_counters(monkeypatch):
    reset_fused_lora_counts()
    assert get_fused_lora_counts() == {
        "single_linear": 0,
        "packed_gate_up": 0,
        "packed_qkv_gate": 0,
        "fused_lora_matmul": 0,
        "xdrop_saved": 0,
        "swiglu_down_lora": 0,
        "wgrad_stream_overlaps": 0,
        "fwd_stream_overlaps": 0,
    }
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL", raising=False)
    monkeypatch.delenv("HALO_FUSED_LORA_NO_CAT_BWD", raising=False)
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU", raising=False)
    assert fused_lora_enabled() is True
    assert fused_lora_matmul_enabled() is False
    assert fused_lora_no_cat_bwd_enabled() is False
    assert muse_glimmer_memopt_swiglu_enabled() is True

    monkeypatch.setenv("HALO_FUSED_LORA_MATMUL", "1")
    monkeypatch.setenv("HALO_FUSED_LORA_NO_CAT_BWD", "1")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU", "0")
    assert fused_lora_matmul_enabled() is True
    assert fused_lora_no_cat_bwd_enabled() is True
    assert muse_glimmer_memopt_swiglu_enabled() is False
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL")
    monkeypatch.delenv("HALO_FUSED_LORA_NO_CAT_BWD")
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU")

    layer = nn.Module()
    layer.mlp = nn.Module()
    base = nn.Linear(16, 32, bias=False)
    base.weight.requires_grad_(False)
    lora_mod = nn.Module()
    lora_mod.base_layer = base
    lora_mod.lora_A = nn.ModuleDict({"default": nn.Linear(16, 4, bias=False)})
    lora_mod.merged = False
    layer.mlp.gate_proj = lora_mod

    assert _layer_uses_fused_lora(layer) is True
    lora_mod.merged = True
    assert _layer_uses_fused_lora(layer) is False
    lora_mod.merged = False
    monkeypatch.setenv("HALO_FUSED_LORA", "0")
    assert _layer_uses_fused_lora(layer) is False


def test_single_gpu_clip_install_and_deferred_scale_cpu():
    class _FakeDeferredOpt:
        def __init__(self, params):
            self.param_groups = [{"params": params}]
            self.deferred = None

        def defer_grad_scale(self, coef):
            self.deferred = coef

    class _FakeTrainer(GradientClippingMixin):
        def __init__(self, params, opt=None):
            self.accelerator = types.SimpleNamespace(
                clip_grad_norm_=lambda p, m, norm_type=2: torch.tensor(-1.0)
            )
            self.optimizer = opt
            self._params = params

    p1 = nn.Parameter(torch.zeros(4))
    p2 = nn.Parameter(torch.zeros(4))
    p1.grad = torch.tensor([3.0, 0.0, 0.0, 0.0])
    p2.grad = torch.tensor([4.0, 0.0, 0.0, 0.0])

    opt = _FakeDeferredOpt([p1, p2])
    trainer = _FakeTrainer([p1, p2], opt=opt)
    trainer._install_single_gpu_clip()

    # Non-L2 delegates to original accelerator clip.
    assert float(trainer.accelerator.clip_grad_norm_([p1, p2], 1.0, norm_type=1)) == -1.0

    # L2 with deferring optimizer computes exact norm (5.0) and defers 1.0 / (5.0 + 1e-6) without touching grads.
    norm = trainer.accelerator.clip_grad_norm_([p1, p2], 1.0, norm_type=2)
    assert torch.allclose(norm, torch.tensor(5.0), atol=1e-5)
    assert opt.deferred is not None and torch.allclose(opt.deferred, torch.tensor(1.0 / (5.0 + 1e-6)), atol=1e-6)
    assert torch.equal(p1.grad, torch.tensor([3.0, 0.0, 0.0, 0.0]))

    # Without deferring optimizer, scales grads in place.
    trainer_eager = _FakeTrainer([p1, p2], opt=None)
    trainer_eager._install_single_gpu_clip()
    norm2 = trainer_eager.accelerator.clip_grad_norm_([p1, p2], 1.0, norm_type=2)
    assert torch.allclose(norm2, torch.tensor(5.0), atol=1e-5)
    assert torch.allclose(torch.sqrt(p1.grad.pow(2).sum() + p2.grad.pow(2).sum()), torch.tensor(1.0), atol=1e-5)


def test_philox_2d_counter_layout_matches_1d_and_tile_invariance_cpu():
    for m, k in ((17, 64), (73, 192), (16, 6656)):
        k_quads = k // 4
        # Check every element on smaller shapes and boundary tiles on 6656-wide shape.
        rows = range(m)
        cols = range(k) if k <= 256 else [*range(128), *range(k - 128, k)]
        for row in rows:
            for col in cols:
                counter_2d, lane_2d = _philox_2d_counter_lane(row, col, k)
                flat = row * k + col
                assert counter_2d == flat // 4
                assert lane_2d == flat % 4
                # Verify tile decomposition for both BLOCK_K=64 and BLOCK_K=128 gives identical counter.
                for block_k in (64, 128):
                    k_start = (col // block_k) * block_k
                    col_quad = (k_start // 4) + ((col - k_start) // 4)
                    assert row * k_quads + col_quad == counter_2d

    has_drop, thresh, eff_scale, seed_i = _branch_fused_params(2.0, 0.05, 12345)
    assert has_drop is True
    assert thresh > 0 and seed_i == 12345
    assert abs(eff_scale - (2.0 / 0.95)) < 1e-12

    has_drop0, thresh0, eff_scale0, seed0 = _branch_fused_params(2.0, 0.05, -1)
    assert (has_drop0, thresh0, eff_scale0, seed0) == (False, 0, 2.0, 0)


def test_qkvg_base_dx_no_cat_matches_cat_matmul_cpu():
    torch.manual_seed(29)
    b, s, k_dim = 2, 7, 32
    m = b * s
    o1, o2, o3, o4 = 64, 80, 96, 160
    w_packed = torch.randn(o4, k_dim)
    dq = torch.randn(b, s, o1)
    dk = torch.randn(b, s, o2 - o1)
    # Non-contiguous transpose mimicking attention value backward.
    dv_src = torch.randn(b, 2, s, (o3 - o2) // 2)
    dv = dv_src.transpose(1, 2)
    dg = torch.randn(b, s, o4 - o3)

    dq_2d = _as_mm_2d(dq, m, o1)
    dk_2d = _as_mm_2d(dk, m, o2 - o1)
    dv_2d = _as_mm_2d(dv, m, o3 - o2)
    dg_2d = _as_mm_2d(dg, m, o4 - o3)

    dx_ref = torch.mm(torch.cat((dq_2d, dk_2d, dv_2d, dg_2d), dim=-1), w_packed)
    dx_opt = _qkvg_base_dx_no_cat(m, k_dim, w_packed, dq_2d, dk_2d, dv_2d, dg_2d, o1, o2, o3, o4)
    assert torch.allclose(dx_opt, dx_ref, atol=1e-5, rtol=1e-5)

    # Partial None slices match zero-filled cat matmul.
    dx_partial_ref = torch.mm(
        torch.cat((dq_2d, torch.zeros_like(dk_2d), dv_2d, torch.zeros_like(dg_2d)), dim=-1), w_packed
    )
    dx_partial_opt = _qkvg_base_dx_no_cat(m, k_dim, w_packed, dq_2d, None, dv_2d, None, o1, o2, o3, o4)
    assert torch.allclose(dx_partial_opt, dx_partial_ref, atol=1e-5, rtol=1e-5)

    # All-None returns exact zeros.
    dx_zero = _qkvg_base_dx_no_cat(m, k_dim, w_packed, None, None, None, None, o1, o2, o3, o4)
    assert dx_zero.shape == (m, k_dim) and torch.equal(dx_zero, torch.zeros(m, k_dim))


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)

    @property
    def is_cuda(self) -> bool:
        return True


class _FakeCudaDTensor(DTensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor, mesh_dim_names: tuple[str, ...], local_numel: int | None = None):
        t = torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)
        t._fake_mesh_dim_names = mesh_dim_names
        t._local_tensor = torch.empty(data.numel() if local_numel is None else local_numel, dtype=data.dtype)
        return t

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device_mesh(self):
        return types.SimpleNamespace(mesh_dim_names=self._fake_mesh_dim_names)

    def detach(self):
        return self

    def requires_grad_(self, requires_grad: bool = True):
        return self


class _FakeFSDPModule(FSDPModule, nn.Module):
    def __new__(cls, *args, **kwargs):
        return nn.Module.__new__(cls)

    def __init__(self, group=None):
        super().__init__()
        self._fake_group = group

    def _get_fsdp_state(self):
        return types.SimpleNamespace(_fsdp_param_group=self._fake_group)


def test_fsdp2_muse_glimmer_head_eligibility_and_unshard_cpu():
    labels = torch.zeros(1, 8, dtype=torch.long)

    # 1. Plain CUDA weight is eligible.
    plain_head = nn.Module()
    plain_head.weight = nn.Parameter(_FakeCudaTensor(torch.zeros(32, 16)))
    plain_head.bias = None
    model = types.SimpleNamespace(training=True, lm_head=plain_head)
    assert _can_use_fused_muse_glimmer_head(model, labels, 0, {}) is True

    # 2. DTensor on a non-FSDPModule (e.g. TP-only) is declined.
    tp_head = nn.Module()
    tp_head.weight = nn.Parameter(_FakeCudaDTensor(torch.zeros(32, 16), ("tp",)))
    tp_head.bias = None
    assert _can_use_fused_muse_glimmer_head(types.SimpleNamespace(training=True, lm_head=tp_head), labels, 0, {}) is False

    # 3. 1D FSDP2 DTensor on FSDPModule is eligible; 2D (dp, tp) DTensor is declined.
    fsdp_head = _FakeFSDPModule()
    fsdp_head.weight = nn.Parameter(_FakeCudaDTensor(torch.zeros(32, 16), ("dp",)))
    fsdp_head.bias = None
    assert _can_use_fused_muse_glimmer_head(types.SimpleNamespace(training=True, lm_head=fsdp_head), labels, 0, {}) is True

    fsdp_tp_head = _FakeFSDPModule()
    fsdp_tp_head.weight = nn.Parameter(_FakeCudaDTensor(torch.zeros(32, 16), ("dp", "tp")))
    fsdp_tp_head.bias = None
    assert (
        _can_use_fused_muse_glimmer_head(types.SimpleNamespace(training=True, lm_head=fsdp_tp_head), labels, 0, {})
        is False
    )

    # 4. Biased or LoRA-wrapped head is declined even under FSDP2.
    fsdp_head.bias = nn.Parameter(torch.zeros(32))
    assert _can_use_fused_muse_glimmer_head(types.SimpleNamespace(training=True, lm_head=fsdp_head), labels, 0, {}) is False
    fsdp_head.bias = None
    fsdp_head.lora_A = nn.ModuleDict()
    assert _can_use_fused_muse_glimmer_head(types.SimpleNamespace(training=True, lm_head=fsdp_head), labels, 0, {}) is False

    # 5. _ensure_fsdp_lm_head_unsharded unshards + hooks once, and skips double-hooking when already unsharded.
    events: list[str] = []

    class _FakeGroup:
        def __init__(self, *, is_unsharded: bool):
            self.is_unsharded = is_unsharded
            self.unshard_async_op = False
            self._all_gather_result = None
            self.reduce_grads = True
            self._training_state = None

        @contextlib.contextmanager
        def use_training_state(self, _state):
            yield

        def unshard(self, _async_op):
            events.append("unshard")
            self.is_unsharded = True

        def wait_for_unshard(self):
            events.append("wait")

        def _register_post_backward_hook(self, args, kwargs):
            events.append("post_bw_hook")
            return args, kwargs

    sharded_group = _FakeGroup(is_unsharded=False)
    head_sharded = _FakeFSDPModule(group=sharded_group)
    hs = torch.randn(1, 8, 16, requires_grad=True)
    out_hs = _ensure_fsdp_lm_head_unsharded(head_sharded, hs)
    assert out_hs is hs
    assert events == ["unshard", "wait", "post_bw_hook"]

    # Calling again when already unsharded (e.g. backbone hook already ran) is a no-op.
    events.clear()
    _ensure_fsdp_lm_head_unsharded(head_sharded, hs)
    assert events == []


def test_dense_budgeted_gc_fsdp2_overhead_and_toggle_cpu(monkeypatch):
    def _make_fsdp_stack(num_layers: int, param_elems: int, *, reshard_after_forward: bool, layers_per_group: int = 1):
        layers = nn.ModuleList()
        groups = [
            types.SimpleNamespace(reshard_after_forward=reshard_after_forward)
            for _ in range((num_layers + layers_per_group - 1) // layers_per_group)
        ]
        for i in range(num_layers):
            layer = _FakeFSDPModule(group=groups[i // layers_per_group])
            layer.w = nn.Parameter(
                _FakeCudaDTensor(
                    torch.zeros(param_elems, dtype=torch.bfloat16), ("dp",), local_numel=param_elems // 8
                )
            )
            layer._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)
            layers.append(layer)
        return layers

    # Non-FSDP stack has zero FSDP overhead.
    plain_layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])
    assert estimate_fsdp_transient_overhead_bytes(list(plain_layers)) == 0

    # FSDP2 FULL_SHARD vs SHARD_GRAD_OP transient overhead ordering.
    stack_full = _make_fsdp_stack(8, 1024 * 1024, reshard_after_forward=True, layers_per_group=1)
    stack_grad_op = _make_fsdp_stack(8, 1024 * 1024, reshard_after_forward=False, layers_per_group=4)
    ov_full = estimate_fsdp_transient_overhead_bytes(list(stack_full))
    ov_grad_op = estimate_fsdp_transient_overhead_bytes(list(stack_grad_op))
    assert ov_full > 0
    assert ov_grad_op > ov_full

    # Muse-Glimmer-30B 8x H200 (139.81 GiB VRAM, ~28 GiB static alloc): FULL_SHARD fits all 52 layers at 4K,
    # while SHARD_GRAD_OP (~68 GiB overhead) safely caps direct layers below 52 to prevent OOM.
    total_vram = int(139.81 * (1024**3))
    static_alloc = int(28.0 * (1024**3))
    k_full = compute_dense_direct_layer_count(
        52, 4096, 6656, 19968, 4096, total_vram, static_alloc, extra_overhead_bytes=int(18.0 * (1024**3))
    )
    k_grad_op = compute_dense_direct_layer_count(
        52, 4096, 6656, 19968, 4096, total_vram, static_alloc, extra_overhead_bytes=int(68.0 * (1024**3))
    )
    assert k_full == 52
    assert 15 <= k_grad_op < 35

    # Env toggle HALO_DENSE_BUDGETED_GC_FSDP=0 disables wrapping FSDP2 stacks cleanly.
    wrapper = nn.Module()
    wrapper.layers = _make_fsdp_stack(4, 1024, reshard_after_forward=True)
    assert dense_budgeted_gc_fsdp_enabled() is True
    monkeypatch.setenv("HALO_DENSE_BUDGETED_GC_FSDP", "0")
    assert dense_budgeted_gc_fsdp_enabled() is False
    assert install_dense_budgeted_gc(wrapper, hook_reenable=False) == 0
    monkeypatch.setenv("HALO_DENSE_BUDGETED_GC_FSDP", "1")
    assert install_dense_budgeted_gc(wrapper, hook_reenable=False) == 4


def test_wave3b_folded_philox_signatures_save_xdrop_and_swiglu_down_guards(monkeypatch):
    # 1. Folded-scaling Philox helper signatures default to 1.0 and short-circuit cleanly on empty tensors.
    for fn, scale_params in (
        (_philox_dropout, ("scale",)),
        (_philox_dropout_2x, ("scale1", "scale2")),
        (_philox_dropout_3x, ("scale1", "scale2", "scale3")),
        (_philox_dropout_bwd_add_inplace, ("scale",)),
        (_philox_dual_dropout_bwd_add_inplace, ("scale1", "scale2")),
        (_philox_triple_dropout_bwd_add_inplace, ("scale1", "scale2", "scale3")),
    ):
        sig = inspect.signature(fn)
        for name in scale_params:
            assert name in sig.parameters
            assert sig.parameters[name].default == 1.0

    empty = torch.empty((0, 16), dtype=torch.bfloat16)
    assert _philox_dropout(empty, 0.05, 7, scale=2.0).shape == (0, 16)
    o1, o2 = _philox_dropout_2x(empty, 0.05, 7, 0.05, 8, scale1=2.0, scale2=3.0)
    assert o1.shape == (0, 16) and o2.shape == (0, 16)
    t1, t2, t3 = _philox_dropout_3x(empty, 0.05, 7, 0.05, 8, 0.05, 9, scale1=2.0, scale2=3.0, scale3=4.0)
    assert t1.shape == (0, 16) and t2.shape == (0, 16) and t3.shape == (0, 16)
    _philox_dropout_bwd_add_inplace(empty, empty, 0.05, 7, scale=2.0)
    _philox_dual_dropout_bwd_add_inplace(empty, empty, 0.05, 7, empty, 0.05, 8, scale1=2.0, scale2=3.0)
    _philox_triple_dropout_bwd_add_inplace(
        empty, empty, 0.05, 7, empty, 0.05, 8, empty, 0.05, 9, scale1=2.0, scale2=3.0, scale3=4.0
    )

    # 2. set_lora_save_xdrop_active / lora_save_xdrop_active honor both runtime arming and env kill-switch.
    monkeypatch.delenv("HALO_FUSED_LORA_SAVE_XDROP", raising=False)
    set_lora_save_xdrop_active(False)
    try:
        assert lora_save_xdrop_active() is False
        set_lora_save_xdrop_active(True)
        assert lora_save_xdrop_active() is True
        monkeypatch.setenv("HALO_FUSED_LORA_SAVE_XDROP", "0")
        assert lora_save_xdrop_active() is False
        monkeypatch.setenv("HALO_FUSED_LORA_SAVE_XDROP", "1")
        assert lora_save_xdrop_active() is True
    finally:
        set_lora_save_xdrop_active(False)

    # 3. fused_swiglu_down_lora guards: CPU tensors, inter % 4 != 0, odd last dim, no_grad, and env kill-switch.
    down = nn.Linear(16, 8, bias=False)
    assert fused_swiglu_down_lora(down, torch.randn(2, 4, 32, dtype=torch.bfloat16)) is None
    assert fused_swiglu_down_lora(down, _FakeCudaTensor(torch.randn(2, 4, 12, dtype=torch.bfloat16))) is None
    assert fused_swiglu_down_lora(down, _FakeCudaTensor(torch.randn(2, 4, 31, dtype=torch.bfloat16))) is None
    with torch.no_grad():
        assert fused_swiglu_down_lora(down, _FakeCudaTensor(torch.randn(2, 4, 32, dtype=torch.bfloat16))) is None
    monkeypatch.setenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU", "0")
    assert fused_swiglu_down_lora(down, _FakeCudaTensor(torch.randn(2, 4, 32, dtype=torch.bfloat16))) is None


def test_wave3b_dense_layer_budget_selective_attn_ckpt_and_save_xdrop(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_LORA_SAVE_XDROP", raising=False)
    monkeypatch.delenv("HALO_MUSE_GLIMMER_SELECTIVE_ATTN_CKPT", raising=False)
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU", raising=False)
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU_DENSE", raising=False)

    total_vram = int(139.81 * (1024**3))
    static_alloc = int(58.5 * (1024**3))
    num_layers, hidden, inter, q_dim = 52, 6656, 19968, 4096

    assert estimate_dense_mlp_only_activation_bytes(4096, hidden, inter, memopt_swiglu=True) < (
        estimate_dense_mlp_only_activation_bytes(4096, hidden, inter, memopt_swiglu=False)
    )

    # 1k, 2k, 4k: all 52 layers full-direct AND x_drop saving fits with >= 10 GiB headroom under default reserve (13 GiB).
    for n_tok in (1024, 2048, 4096):
        k_full, k_mlp, save_xd = compute_dense_layer_budget(
            num_layers,
            n_tok,
            hidden,
            inter,
            q_dim,
            total_vram,
            static_alloc,
            fused_lora=True,
            supports_selective_attn_ckpt=True,
        )
        assert (k_full, k_mlp, save_xd) == (52, 0, True)

    # 8k: 0 full-checkpoint layers (split across full-direct + MLP-direct), save_xdrop=False.
    k_full_8k, k_mlp_8k, save_8k = compute_dense_layer_budget(
        num_layers,
        8192,
        hidden,
        inter,
        q_dim,
        total_vram,
        static_alloc,
        fused_lora=True,
        supports_selective_attn_ckpt=True,
    )
    assert k_full_8k >= 0 and k_mlp_8k > 0
    assert k_full_8k + k_mlp_8k == 52
    assert save_8k is False

    # 16k: calibrated ~23 MLP-direct layers (OOM-free with 13 GiB reserve).
    k_full_16k, k_mlp_16k, save_16k = compute_dense_layer_budget(
        num_layers,
        16384,
        hidden,
        inter,
        q_dim,
        total_vram,
        static_alloc,
        fused_lora=True,
        supports_selective_attn_ckpt=True,
    )
    assert 20 <= k_full_16k + k_mlp_16k <= 32 and k_mlp_16k >= 20
    assert save_16k is False

    # 32k: calibrated ~8 layers skipping MLP recompute (1 full-direct + 7 MLP-direct, 0 allocator retries).
    k_full_32k, k_mlp_32k, save_32k = compute_dense_layer_budget(
        num_layers,
        32768,
        hidden,
        inter,
        q_dim,
        total_vram,
        static_alloc,
        fused_lora=True,
        supports_selective_attn_ckpt=True,
    )
    assert 8 <= k_full_32k + k_mlp_32k <= 13 and k_mlp_32k > 0 and save_32k is False

    # FSDP2 full-FT (fused_lora=False) uses dense MemOpt SwiGLU + selective Attn-ckpt (all 52 MLP-direct at 4k),
    # while keeping save_xdrop=False.
    k_full_fsdp, k_mlp_fsdp, save_fsdp = compute_dense_layer_budget(
        num_layers,
        4096,
        hidden,
        inter,
        q_dim,
        total_vram,
        int(28.0 * (1024**3)),
        reserve_gib=12.0,
        fused_lora=False,
        extra_overhead_bytes=int(54.0 * (1024**3)),
        is_fsdp=True,
        supports_selective_attn_ckpt=True,
    )
    assert k_full_fsdp + k_mlp_fsdp == 52 and k_mlp_fsdp > 0 and save_fsdp is False

    # Env kill-switches cleanly disable selective attn ckpt and x_drop saving.
    monkeypatch.setenv("HALO_FUSED_LORA_SAVE_XDROP", "0")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_SELECTIVE_ATTN_CKPT", "0")
    assert compute_dense_layer_budget(
        num_layers,
        4096,
        hidden,
        inter,
        q_dim,
        total_vram,
        static_alloc,
        fused_lora=True,
        supports_selective_attn_ckpt=True,
    ) == (52, 0, False)
    k_full_16k_off, k_mlp_16k_off, _ = compute_dense_layer_budget(
        num_layers,
        16384,
        hidden,
        inter,
        q_dim,
        total_vram,
        static_alloc,
        fused_lora=True,
        supports_selective_attn_ckpt=True,
    )
    assert k_mlp_16k_off == 0 and k_full_16k_off > 0


def test_wave3c_swiglu_down_dense_guards_fsdp_cache_and_dp_fsdp_clip_cpu(monkeypatch):
    # 1. muse_glimmer_swiglu_down_dense eligibility & CPU fallback guards.
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU_DENSE", raising=False)
    assert muse_glimmer_memopt_swiglu_dense_enabled() is True

    plain = nn.Linear(16, 8, bias=False)
    biased = nn.Linear(16, 8, bias=True)
    g_cpu = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    u_cpu = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    assert muse_glimmer_swiglu_down_dense(plain, g_cpu, u_cpu) is None
    assert muse_glimmer_swiglu_down_dense(biased, _FakeCudaTensor(g_cpu), _FakeCudaTensor(u_cpu)) is None

    lora_wrap = nn.Module()
    lora_wrap.lora_A = nn.ModuleDict()
    assert muse_glimmer_swiglu_down_dense(lora_wrap, _FakeCudaTensor(g_cpu), _FakeCudaTensor(u_cpu)) is None

    monkeypatch.setenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU_DENSE", "0")
    assert muse_glimmer_memopt_swiglu_dense_enabled() is False
    assert muse_glimmer_swiglu_down_dense(plain, _FakeCudaTensor(g_cpu), _FakeCudaTensor(u_cpu)) is None
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU_DENSE", raising=False)

    # 2. _DenseBudgetState.fsdp_checked_after_wrap avoids re-walking parameters after step 0 on single-GPU.
    layer0 = nn.Linear(16, 16, bias=False)
    calls = {"stack_check": 0}
    orig_stack_is_fsdp = gc_mod._stack_is_fsdp

    def _counting_stack_is_fsdp(stack):
        calls["stack_check"] += 1
        return orig_stack_is_fsdp(stack)

    monkeypatch.setattr(gc_mod, "_stack_is_fsdp", _counting_stack_is_fsdp)
    monkeypatch.setattr(gc_mod, "_device_total_vram_bytes", lambda _dev: int(139.81 * (1024**3)))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: int(58.5 * (1024**3)))

    state = _DenseBudgetState([layer0], reserve_gib=13.0)
    assert calls["stack_check"] == 1
    assert state.fsdp_checked_after_wrap is False

    wrapped_ckpt = _make_dense_budget_checkpoint_func(
        lambda fn, *a, **kw: fn(*a, **kw), layer=layer0, layer_idx=0, state=state
    )
    fake_hs = _FakeCudaTensor(torch.randn(1, 8, 16, dtype=torch.bfloat16))
    wrapped_ckpt(lambda x: x, fake_hs)
    assert state.fsdp_checked_after_wrap is True
    assert calls["stack_check"] == 2
    wrapped_ckpt(lambda x: x, fake_hs)
    wrapped_ckpt(lambda x: x, fake_hs)
    assert calls["stack_check"] == 2

    # 3. _install_dp_fsdp_clip installs global norm clip and defers scale to optimizer.
    class _FakeDeferredOpt:
        def __init__(self, params):
            self.param_groups = [{"params": params}]
            self.deferred = None

        def defer_grad_scale(self, coef):
            self.deferred = coef

    class _FakeFSDPTrainer(GradientClippingMixin):
        def __init__(self, params, opt):
            self.accelerator = types.SimpleNamespace(clip_grad_norm_=None)
            self.optimizer = opt
            self._device_mesh = None
            self._fsdp_wrapped = False
            self._ep_config = None
            self._pp_chain_group = None
            self._params = params

        def _get_sharded_expert_param_ids(self):
            return set()

        def _tp_sharded_plain_param_ids(self):
            return set()

    p1 = nn.Parameter(torch.zeros(4))
    p2 = nn.Parameter(torch.zeros(4))
    p1.grad = torch.tensor([3.0, 0.0, 0.0, 0.0])
    p2.grad = torch.tensor([4.0, 0.0, 0.0, 0.0])
    opt = _FakeDeferredOpt([p1, p2])
    trainer = _FakeFSDPTrainer([p1, p2], opt)
    trainer._install_dp_fsdp_clip()
    norm = trainer.accelerator.clip_grad_norm_([p1, p2], 1.0, norm_type=2)
    assert torch.allclose(norm, torch.tensor(5.0), atol=1e-5)
    assert opt.deferred is not None and torch.allclose(opt.deferred, torch.tensor(1.0 / (5.0 + 1e-6)), atol=1e-6)
    assert torch.equal(p1.grad, torch.tensor([3.0, 0.0, 0.0, 0.0]))


def test_selective_attn_only_checkpointing_recomputes_only_attn_cpu():
    torch.manual_seed(41)

    class _ToyAttn(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias=False)
            self.calls = 0

        def forward(self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kw):
            self.calls += 1
            return torch.tanh(self.proj(hidden_states)), None

    class _ToyMLP(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias=False)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return F.silu(self.proj(x))

    class _ToyLayer(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.self_attn = _ToyAttn(dim)
            self.mlp = _ToyMLP(dim)
            self._halo_ckpt_attn_only = False

        def forward(self, x):
            a = _run_decoder_self_attn(self, x, None, None, None, None, {})
            return self.mlp(x + a)

    layer_ref = _ToyLayer(16).train()
    layer_opt = _ToyLayer(16).train()
    layer_opt.load_state_dict(layer_ref.state_dict())
    layer_opt._halo_ckpt_attn_only = True

    x0 = torch.randn(2, 6, 16)
    x_ref = x0.clone().requires_grad_(True)
    y_ref = layer_ref(x_ref)
    y_ref.square().mean().backward()

    x_opt = x0.clone().requires_grad_(True)
    y_opt = layer_opt(x_opt)
    y_opt.square().mean().backward()

    assert layer_ref.self_attn.calls == 1 and layer_ref.mlp.calls == 1
    assert layer_opt.self_attn.calls == 2 and layer_opt.mlp.calls == 1
    assert torch.allclose(y_opt, y_ref, atol=1e-6)
    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-6)
    assert torch.allclose(layer_opt.self_attn.proj.weight.grad, layer_ref.self_attn.proj.weight.grad, atol=1e-6)
    assert torch.allclose(layer_opt.mlp.proj.weight.grad, layer_ref.mlp.proj.weight.grad, atol=1e-6)

    # In eval mode, _halo_ckpt_attn_only must not checkpoint self_attn.
    layer_opt.eval()
    layer_opt.self_attn.calls = 0
    layer_opt(x0)
    assert layer_opt.self_attn.calls == 1


def test_muse_glimmer_fast_all_ones_attention_mask_cpu(monkeypatch):
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FAST_MASK", raising=False)

    # Stamped unmodified 2D mask with text-only inputs strips to None.
    mask = torch.ones((2, 8), dtype=torch.long)
    setattr(mask, ALL_ONES_MASK_VERSION_ATTR, mask._version)
    assert _maybe_fast_attention_mask(mask, None, None) is None

    # Multimodal inputs preserve attention_mask.
    dummy_px = torch.zeros(1, 3, 4, 4)
    assert _maybe_fast_attention_mask(mask, dummy_px, None) is mask
    assert _maybe_fast_attention_mask(mask, None, dummy_px) is mask

    # Kill-switch preserves attention_mask.
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FAST_MASK", "0")
    assert _maybe_fast_attention_mask(mask, None, None) is mask
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FAST_MASK")

    # Unstamped mask is preserved.
    unstamped = torch.ones((2, 8), dtype=torch.long)
    assert _maybe_fast_attention_mask(unstamped, None, None) is unstamped

    # Mutating a stamped mask invalidates its version stamp and preserves it.
    mask[0, -1] = 0
    assert _maybe_fast_attention_mask(mask, None, None) is mask
