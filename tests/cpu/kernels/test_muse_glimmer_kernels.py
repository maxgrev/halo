"""CPU unit tests for Muse-Glimmer Wave 1/2 kernels, fused LoRA helpers, softcapped FLCE, and dense HBM-budgeted GC."""

from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.fused_linear_ce import sync_free_causal_lm_loss
from halo.kernels.fused_lora import (
    _get_or_pack_weights,
    fused_lora_enabled,
    get_fused_lora_counts,
    reset_fused_lora_counts,
)
from halo.kernels.muse_glimmer import (
    muse_glimmer_centered_norm_add,
    muse_glimmer_qk_norm_rope,
    muse_glimmer_rms_norm,
    muse_glimmer_sandwich_norm_add_norm,
    muse_glimmer_sigmoid_gate,
    muse_glimmer_swiglu,
    muse_glimmer_swiglu_packed,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.gradient_checkpointing import (
    _layer_uses_fused_lora,
    compute_dense_direct_layer_count,
    estimate_dense_layer_activation_bytes,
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
    assert 12 <= k_16k <= 15
    assert 3 <= k_32k <= 6
    assert estimate_dense_layer_activation_bytes(4096, hidden, inter, q_dim, fused_lora=True) < (
        estimate_dense_layer_activation_bytes(4096, hidden, inter, q_dim, fused_lora=False)
    )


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
    assert get_fused_lora_counts() == {"single_linear": 0, "packed_gate_up": 0, "packed_qkv_gate": 0}
    assert fused_lora_enabled() is True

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
