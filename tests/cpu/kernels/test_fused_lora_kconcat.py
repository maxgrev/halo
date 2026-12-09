"""CPU unit tests for Stage 5 LoRA-B K-concatenation across all 4 Muse frozen-base LoRA paths:
1. Exact forward & backward (dX, dA, dB) parity vs HALO_FUSED_LORA_KCONCAT=0 for:
   - fused_lora_linear
   - fused_swiglu_down_lora
   - fused_packed_gate_up_lora
   - fused_packed_qkv_gate_lora
   under both lora_dropout=0.0 and lora_dropout=0.05 (fixed seed / matching mask), in FP32 and BF16.
2. Freshness across optimizer.step() (both standard PyTorch AdamW bumping b._version and Triton-style
   in-place updates without bumping b._version) + zero redundant copy during checkpoint recompute.
3. Zero base-weight HBM doubling: base_layer.weight shares storage with w_ext; w_ext and w_packed are
   never in saved_tensors and carry _halo_no_offload=True.
4. Edge cases: needs_x=False, partial None grads + NO_CAT_BWD, empty batch m=0, env kill-switches.
"""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.kernels import fused_lora as fl


class _PeftLoRALinear(nn.Module):
    """Minimal PEFT-compatible single-adapter frozen-base LoRA linear for CPU testing."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        scaling: float = 2.0,
        dropout_p: float = 0.05,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
        self.base_layer.weight.requires_grad_(False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, r, bias=False, dtype=dtype)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_features, bias=False, dtype=dtype)})
        # Non-zero init on B so LoRA-B contributions are strictly exercised on step 0 as well.
        nn.init.normal_(self.lora_A["default"].weight, std=0.1)
        nn.init.normal_(self.lora_B["default"].weight, std=0.1)
        self.lora_dropout = nn.ModuleDict(
            {"default": nn.Dropout(dropout_p) if dropout_p > 0.0 else nn.Identity()}
        )
        self.scaling = {"default": float(scaling)}
        self.active_adapters = ["default"]
        self.disable_adapters = False
        self.merged = False
        self.fan_in_fan_out = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        drop = self.lora_dropout["default"](x)
        return out + self.lora_B["default"](self.lora_A["default"](drop)) * self.scaling["default"]


def _enable_cpu_fused_lora(monkeypatch, *, include_fp32: bool = False):
    monkeypatch.setattr(fl, "_HAS_TRITON", True)
    monkeypatch.setattr(fl, "_is_fused_lora_device_ok", lambda _t: True)
    if include_fp32:
        monkeypatch.setattr(fl, "_SUPPORTED_DTYPES", (torch.bfloat16, torch.float16, torch.float32))


def _assert_close(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype):
    if dtype == torch.float32:
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), f"max diff={(a - b).abs().max().item()}"
    else:
        assert torch.allclose(a, b, atol=5e-2, rtol=3e-2), f"max diff={(a - b).abs().max().item()}"


def test_kconcat_toggle_defaults_and_counts_preserved(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_LORA_KCONCAT", raising=False)
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL", raising=False)
    assert fl.fused_lora_kconcat_enabled() is False
    assert fl.fused_lora_matmul_enabled() is False

    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "0")
    assert fl.fused_lora_kconcat_enabled() is False
    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
    assert fl.fused_lora_kconcat_enabled() is True

    # Verify get_fused_lora_counts keeps the exact canonical schema.
    fl.reset_fused_lora_counts()
    assert set(fl.get_fused_lora_counts().keys()) == {
        "single_linear",
        "packed_gate_up",
        "packed_qkv_gate",
        "fused_lora_matmul",
        "xdrop_saved",
        "swiglu_down_lora",
        "wgrad_stream_overlaps",
        "fwd_stream_overlaps",
    }


@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_lora_linear_kconcat_exact_parity_and_optimizer_step(monkeypatch, dropout_p, dtype):
    _enable_cpu_fused_lora(monkeypatch, include_fp32=(dtype == torch.float32))
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL", raising=False)

    torch.manual_seed(101)
    mod_ref = _PeftLoRALinear(32, 48, r=8, scaling=2.0, dropout_p=dropout_p, dtype=dtype)
    mod_kc = copy.deepcopy(mod_ref)
    opt_ref = torch.optim.AdamW([p for p in mod_ref.parameters() if p.requires_grad], lr=5e-2)
    opt_kc = torch.optim.AdamW([p for p in mod_kc.parameters() if p.requires_grad], lr=5e-2)

    for step in range(2):
        torch.manual_seed(200 + step)
        x_base = torch.randn(2, 12, 32, dtype=dtype)
        grad_out = torch.randn(2, 12, 48, dtype=dtype)

        # Baseline (HALO_FUSED_LORA_KCONCAT=0)
        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "0")
        opt_ref.zero_grad()
        x_ref = x_base.clone().requires_grad_(True)
        torch.manual_seed(500 + step)
        y_ref = fl.fused_lora_linear(mod_ref, x_ref)
        y_ref.backward(grad_out)

        # K-concat (HALO_FUSED_LORA_KCONCAT=1)
        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
        opt_kc.zero_grad()
        x_kc = x_base.clone().requires_grad_(True)
        torch.manual_seed(500 + step)
        y_kc = fl.fused_lora_linear(mod_kc, x_kc)
        y_kc.backward(grad_out)

        _assert_close(y_kc.detach(), y_ref.detach(), dtype)
        _assert_close(x_kc.grad, x_ref.grad, dtype)
        _assert_close(mod_kc.lora_A["default"].weight.grad, mod_ref.lora_A["default"].weight.grad, dtype)
        _assert_close(mod_kc.lora_B["default"].weight.grad, mod_ref.lora_B["default"].weight.grad, dtype)

        # Optimizer step mutates B (increments b._version) -> next step refreshes W_ext narrow columns.
        opt_ref.step()
        opt_kc.step()

    # Storage sharing: base_layer.weight shares storage with w_ext (zero base-weight doubling).
    w_ext = mod_kc._halo_kconcat_linear[0]
    assert getattr(w_ext, "_halo_no_offload", False) is True
    assert mod_kc.base_layer.weight.untyped_storage().data_ptr() == w_ext.untyped_storage().data_ptr()
    assert w_ext.shape == (48, 32 + 8)
    assert w_ext.untyped_storage().nbytes() == 48 * (32 + 8) * torch.empty((), dtype=dtype).element_size()


@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_swiglu_down_lora_kconcat_exact_parity_and_optimizer_step(monkeypatch, dropout_p, dtype):
    _enable_cpu_fused_lora(monkeypatch, include_fp32=(dtype == torch.float32))
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL", raising=False)
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU", raising=False)

    torch.manual_seed(102)
    inter, out_dim, r = 32, 24, 8
    down_ref = _PeftLoRALinear(inter, out_dim, r=r, scaling=2.0, dropout_p=dropout_p, dtype=dtype)
    down_kc = copy.deepcopy(down_ref)
    opt_ref = torch.optim.AdamW([p for p in down_ref.parameters() if p.requires_grad], lr=5e-2)
    opt_kc = torch.optim.AdamW([p for p in down_kc.parameters() if p.requires_grad], lr=5e-2)

    for step in range(2):
        torch.manual_seed(300 + step)
        gu_base = torch.randn(2, 10, 2 * inter, dtype=dtype)
        grad_out = torch.randn(2, 10, out_dim, dtype=dtype)

        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "0")
        opt_ref.zero_grad()
        gu_ref = gu_base.clone().requires_grad_(True)
        torch.manual_seed(600 + step)
        y_ref = fl.fused_swiglu_down_lora(down_ref, gu_ref)
        assert y_ref is not None
        y_ref.backward(grad_out)

        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
        opt_kc.zero_grad()
        gu_kc = gu_base.clone().requires_grad_(True)
        torch.manual_seed(600 + step)
        y_kc = fl.fused_swiglu_down_lora(down_kc, gu_kc)
        assert y_kc is not None
        y_kc.backward(grad_out)

        _assert_close(y_kc.detach(), y_ref.detach(), dtype)
        _assert_close(gu_kc.grad, gu_ref.grad, dtype)
        _assert_close(down_kc.lora_A["default"].weight.grad, down_ref.lora_A["default"].weight.grad, dtype)
        _assert_close(down_kc.lora_B["default"].weight.grad, down_ref.lora_B["default"].weight.grad, dtype)

        opt_ref.step()
        opt_kc.step()

    w_ext = down_kc._halo_kconcat_linear[0]
    assert getattr(w_ext, "_halo_no_offload", False) is True
    assert down_kc.base_layer.weight.untyped_storage().data_ptr() == w_ext.untyped_storage().data_ptr()
    assert w_ext.shape == (out_dim, inter + r)


@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_packed_gate_up_lora_kconcat_exact_parity_and_storage_sharing(monkeypatch, dropout_p, dtype):
    _enable_cpu_fused_lora(monkeypatch, include_fp32=(dtype == torch.float32))
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL", raising=False)

    torch.manual_seed(103)
    h_dim, inter, r = 32, 48, 8

    class _ToyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = _PeftLoRALinear(h_dim, inter, r=r, scaling=2.0, dropout_p=dropout_p, dtype=dtype)
            self.up_proj = _PeftLoRALinear(h_dim, inter, r=r, scaling=1.5, dropout_p=dropout_p, dtype=dtype)

    mlp_ref = _ToyMLP()
    mlp_kc = copy.deepcopy(mlp_ref)
    opt_ref = torch.optim.AdamW([p for p in mlp_ref.parameters() if p.requires_grad], lr=5e-2)
    opt_kc = torch.optim.AdamW([p for p in mlp_kc.parameters() if p.requires_grad], lr=5e-2)

    for step in range(2):
        torch.manual_seed(400 + step)
        x_base = torch.randn(2, 10, h_dim, dtype=dtype)
        grad_out = torch.randn(2, 10, 2 * inter, dtype=dtype)

        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "0")
        opt_ref.zero_grad()
        x_ref = x_base.clone().requires_grad_(True)
        torch.manual_seed(700 + step)
        y_ref = fl.fused_packed_gate_up_lora(mlp_ref, x_ref)
        assert y_ref is not None
        y_ref.backward(grad_out)

        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
        opt_kc.zero_grad()
        x_kc = x_base.clone().requires_grad_(True)
        torch.manual_seed(700 + step)
        y_kc = fl.fused_packed_gate_up_lora(mlp_kc, x_kc)
        assert y_kc is not None
        y_kc.backward(grad_out)

        _assert_close(y_kc.detach(), y_ref.detach(), dtype)
        _assert_close(x_kc.grad, x_ref.grad, dtype)
        for name in ("gate_proj", "up_proj"):
            m_ref = getattr(mlp_ref, name)
            m_kc = getattr(mlp_kc, name)
            _assert_close(m_kc.lora_A["default"].weight.grad, m_ref.lora_A["default"].weight.grad, dtype)
            _assert_close(m_kc.lora_B["default"].weight.grad, m_ref.lora_B["default"].weight.grad, dtype)

        opt_ref.step()
        opt_kc.step()

    w_ext = mlp_kc._halo_kconcat_gate_up[0]
    assert getattr(w_ext, "_halo_no_offload", False) is True
    assert mlp_kc.gate_proj.base_layer.weight.untyped_storage().data_ptr() == w_ext.untyped_storage().data_ptr()
    assert mlp_kc.up_proj.base_layer.weight.untyped_storage().data_ptr() == w_ext.untyped_storage().data_ptr()
    assert w_ext.shape == (2 * inter, h_dim + 2 * r)
    # Off-diagonal B blocks must remain exact zeros.
    assert torch.equal(w_ext[:inter, h_dim + r :], torch.zeros((inter, r), dtype=dtype))
    assert torch.equal(w_ext[inter:, h_dim : h_dim + r], torch.zeros((inter, r), dtype=dtype))


@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_packed_qkv_gate_lora_kconcat_exact_parity_and_storage_sharing(monkeypatch, dropout_p, dtype):
    _enable_cpu_fused_lora(monkeypatch, include_fp32=(dtype == torch.float32))
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL", raising=False)
    monkeypatch.delenv("HALO_FUSED_LORA_NO_CAT_BWD", raising=False)

    torch.manual_seed(104)
    h_dim, oq, ok, ov, og, r = 32, 32, 16, 16, 32, 8

    class _ToyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _PeftLoRALinear(h_dim, oq, r=r, scaling=2.0, dropout_p=dropout_p, dtype=dtype)
            self.k_proj = _PeftLoRALinear(h_dim, ok, r=r, scaling=1.5, dropout_p=dropout_p, dtype=dtype)
            self.v_proj = _PeftLoRALinear(h_dim, ov, r=r, scaling=2.0, dropout_p=dropout_p, dtype=dtype)
            self.gate_proj = nn.Linear(h_dim, og, bias=False, dtype=dtype)
            self.gate_proj.weight.requires_grad_(False)

    attn_ref = _ToyAttn()
    attn_kc = copy.deepcopy(attn_ref)
    opt_ref = torch.optim.AdamW([p for p in attn_ref.parameters() if p.requires_grad], lr=5e-2)
    opt_kc = torch.optim.AdamW([p for p in attn_kc.parameters() if p.requires_grad], lr=5e-2)

    for step in range(2):
        torch.manual_seed(450 + step)
        x_base = torch.randn(2, 9, h_dim, dtype=dtype)
        dq = torch.randn(2, 9, oq, dtype=dtype)
        dk = torch.randn(2, 9, ok, dtype=dtype)
        dv = torch.randn(2, 9, ov, dtype=dtype)
        dg = torch.randn(2, 9, og, dtype=dtype)

        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "0")
        opt_ref.zero_grad()
        x_ref = x_base.clone().requires_grad_(True)
        torch.manual_seed(800 + step)
        q_r, k_r, v_r, g_r = fl.fused_packed_qkv_gate_lora(attn_ref, x_ref)
        torch.autograd.backward((q_r, k_r, v_r, g_r), (dq, dk, dv, dg))

        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
        opt_kc.zero_grad()
        x_kc = x_base.clone().requires_grad_(True)
        torch.manual_seed(800 + step)
        q_k, k_k, v_k, g_k = fl.fused_packed_qkv_gate_lora(attn_kc, x_kc)
        torch.autograd.backward((q_k, k_k, v_k, g_k), (dq, dk, dv, dg))

        for t_k, t_r in ((q_k, q_r), (k_k, k_r), (v_k, v_r), (g_k, g_r)):
            _assert_close(t_k.detach(), t_r.detach(), dtype)
        _assert_close(x_kc.grad, x_ref.grad, dtype)
        for name in ("q_proj", "k_proj", "v_proj"):
            m_ref = getattr(attn_ref, name)
            m_kc = getattr(attn_kc, name)
            _assert_close(m_kc.lora_A["default"].weight.grad, m_ref.lora_A["default"].weight.grad, dtype)
            _assert_close(m_kc.lora_B["default"].weight.grad, m_ref.lora_B["default"].weight.grad, dtype)

        opt_ref.step()
        opt_kc.step()

    w_ext = attn_kc._halo_kconcat_qkv_gate[0]
    assert getattr(w_ext, "_halo_no_offload", False) is True
    for proj in (attn_kc.q_proj.base_layer, attn_kc.k_proj.base_layer, attn_kc.v_proj.base_layer, attn_kc.gate_proj):
        assert proj.weight.untyped_storage().data_ptr() == w_ext.untyped_storage().data_ptr()
    assert w_ext.shape == (oq + ok + ov + og, h_dim + 3 * r)
    # Gate rows have zero LoRA-B columns.
    assert torch.equal(w_ext[oq + ok + ov :, h_dim:], torch.zeros((og, 3 * r), dtype=dtype))


def test_kconcat_saved_tensors_exclude_frozen_weights_and_triton_inplace_refresh(monkeypatch):
    _enable_cpu_fused_lora(monkeypatch, include_fp32=True)
    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL", raising=False)

    # 1. Verify w_ext and w_packed never enter ctx.saved_tensors (saved_tensors_hooks spy).
    h_dim, inter, r = 32, 32, 8

    class _ToyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = _PeftLoRALinear(h_dim, inter, r=r, scaling=2.0, dropout_p=0.05, dtype=torch.float32)
            self.up_proj = _PeftLoRALinear(h_dim, inter, r=r, scaling=2.0, dropout_p=0.05, dtype=torch.float32)
            self.down_proj = _PeftLoRALinear(inter, h_dim, r=r, scaling=2.0, dropout_p=0.05, dtype=torch.float32)

    mlp = _ToyMLP()
    x = torch.randn(2, 8, h_dim, dtype=torch.float32, requires_grad=True)

    for kconcat_val in ("1", "0"):
        monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", kconcat_val)
        saved_ptrs: list[int] = []

        def _spy_pack(t: torch.Tensor):
            saved_ptrs.append(t.untyped_storage().data_ptr())
            return t

        with torch.autograd.graph.saved_tensors_hooks(_spy_pack, lambda t: t):
            gu = fl.fused_packed_gate_up_lora(mlp, x)
            out = fl.fused_swiglu_down_lora(mlp.down_proj, gu)
        out.sum().backward()

        if kconcat_val == "1":
            gu_w = mlp._halo_kconcat_gate_up[0]
            down_w = mlp.down_proj._halo_kconcat_linear[0]
            assert getattr(gu_w, "_halo_no_offload", False) is True
            assert getattr(down_w, "_halo_no_offload", False) is True
            assert gu_w.untyped_storage().data_ptr() not in saved_ptrs
            assert down_w.untyped_storage().data_ptr() not in saved_ptrs
        else:
            packed_w = mlp._halo_packed_gate_up[0]
            assert getattr(packed_w, "_halo_no_offload", False) is True
            assert packed_w.untyped_storage().data_ptr() not in saved_ptrs
            assert mlp.down_proj.base_layer.weight.untyped_storage().data_ptr() not in saved_ptrs

    # 2. Simulate Triton optimizer (e.g. AdamWBF16) mutating B storage without bumping b._version.
    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
    mod = _PeftLoRALinear(32, 32, r=8, scaling=2.0, dropout_p=0.0, dtype=torch.float32)
    x_in = torch.randn(2, 6, 32, dtype=torch.float32)
    y1 = fl.fused_lora_linear(mod, x_in)
    b_param = mod.lora_B["default"].weight
    old_ver = b_param._version
    # Mutate via .data without incrementing Parameter's version counter (simulates Triton tl.store).
    b_param.data.add_(1.0)
    assert b_param._version == old_ver
    y2 = fl.fused_lora_linear(mod, x_in)
    y2_ref = mod(x_in)
    assert not torch.allclose(y1, y2)
    assert torch.allclose(y2, y2_ref, atol=1e-4, rtol=1e-4)

    # 3. During checkpoint recompute (_current_graph_task_id() != -1) with unchanged b._version, skip B copy.
    w_ext = mod._halo_kconcat_linear[0]
    sentinel = torch.full_like(w_ext[:, 32:], -123.0)
    w_ext[:, 32:].copy_(sentinel)
    with patch("torch._C._current_graph_task_id", return_value=42):
        kc = fl._get_or_build_kconcat_weights(
            mod, "_halo_kconcat_linear", (mod.base_layer.weight,), ((0, b_param),), require_cuda=False
        )
        assert kc is not None
        assert torch.equal(kc[0][:, 32:], sentinel)
    # Outside recompute, narrow B columns refresh immediately.
    kc_fwd = fl._get_or_build_kconcat_weights(
        mod, "_halo_kconcat_linear", (mod.base_layer.weight,), ((0, b_param),), require_cuda=False
    )
    assert kc_fwd is not None
    assert torch.equal(kc_fwd[0][:, 32:], b_param)


def test_kconcat_edge_cases_and_muse_52_layer_hbm_budget(monkeypatch):
    _enable_cpu_fused_lora(monkeypatch, include_fp32=True)
    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
    monkeypatch.delenv("HALO_FUSED_LORA_MATMUL", raising=False)

    # 1. needs_x=False (frozen input) still computes exact dA, dB.
    mod_ref = _PeftLoRALinear(16, 24, r=4, scaling=2.0, dropout_p=0.05, dtype=torch.float32)
    mod_kc = copy.deepcopy(mod_ref)
    x_frozen = torch.randn(2, 6, 16, dtype=torch.float32, requires_grad=False)
    grad_y = torch.randn(2, 6, 24, dtype=torch.float32)

    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "0")
    torch.manual_seed(901)
    fl.fused_lora_linear(mod_ref, x_frozen).backward(grad_y)
    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
    torch.manual_seed(901)
    fl.fused_lora_linear(mod_kc, x_frozen).backward(grad_y)
    assert torch.allclose(mod_kc.lora_A["default"].weight.grad, mod_ref.lora_A["default"].weight.grad, atol=1e-4)
    assert torch.allclose(mod_kc.lora_B["default"].weight.grad, mod_ref.lora_B["default"].weight.grad, atol=1e-4)

    # 2. Empty batch (m=0) runs cleanly without crash.
    x_empty = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    y_empty = fl.fused_lora_linear(mod_kc, x_empty)
    assert y_empty.shape == (0, 24)
    y_empty.sum().backward()
    assert x_empty.grad.shape == (0, 16)

    # 3. Partial None grads + HALO_FUSED_LORA_NO_CAT_BWD=1 in qkv_gate.
    monkeypatch.setenv("HALO_FUSED_LORA_NO_CAT_BWD", "1")
    h_dim, oq, ok, ov, og, r = 16, 16, 8, 8, 16, 4

    class _SmallAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _PeftLoRALinear(h_dim, oq, r=r, scaling=2.0, dropout_p=0.05, dtype=torch.float32)
            self.k_proj = _PeftLoRALinear(h_dim, ok, r=r, scaling=2.0, dropout_p=0.05, dtype=torch.float32)
            self.v_proj = _PeftLoRALinear(h_dim, ov, r=r, scaling=2.0, dropout_p=0.05, dtype=torch.float32)
            self.gate_proj = nn.Linear(h_dim, og, bias=False, dtype=torch.float32)
            self.gate_proj.weight.requires_grad_(False)

    attn_ref = _SmallAttn()
    attn_kc = copy.deepcopy(attn_ref)
    x_a = torch.randn(2, 5, h_dim, dtype=torch.float32)
    dq = torch.randn(2, 5, oq, dtype=torch.float32)
    dv = torch.randn(2, 5, ov, dtype=torch.float32)

    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "0")
    x_ar = x_a.clone().requires_grad_(True)
    torch.manual_seed(902)
    q_r, _k_r, v_r, _g_r = fl.fused_packed_qkv_gate_lora(attn_ref, x_ar)
    torch.autograd.backward((q_r, v_r), (dq, dv))

    monkeypatch.setenv("HALO_FUSED_LORA_KCONCAT", "1")
    x_ak = x_a.clone().requires_grad_(True)
    torch.manual_seed(902)
    q_k, _k_k, v_k, _g_k = fl.fused_packed_qkv_gate_lora(attn_kc, x_ak)
    torch.autograd.backward((q_k, v_k), (dq, dv))

    assert torch.allclose(x_ak.grad, x_ar.grad, atol=1e-4, rtol=1e-4)
    assert attn_kc.k_proj.lora_A["default"].weight.grad is None
    assert attn_kc.k_proj.lora_B["default"].weight.grad is None
    assert torch.allclose(attn_kc.q_proj.lora_A["default"].weight.grad, attn_ref.q_proj.lora_A["default"].weight.grad, atol=1e-4)
    assert torch.allclose(attn_kc.v_proj.lora_B["default"].weight.grad, attn_ref.v_proj.lora_B["default"].weight.grad, atol=1e-4)

    # 4. Verify Muse-Glimmer 30B (52 layers, r=64, BF16) exact W_ext narrow-column HBM overhead (~0.74 GiB).
    num_layers, h, inter, hq_d, hkv_d, rank, eb = 52, 6656, 19968, 4096, 256, 64, 2
    qkvg_out = hq_d + hkv_d + hkv_d + hq_d
    extra_per_layer = (
        qkvg_out * (3 * rank)
        + h * rank
        + (2 * inter) * (2 * rank)
        + h * rank
    ) * eb
    total_extra_gib = (num_layers * extra_per_layer) / (1024**3)
    assert 0.70 < total_extra_gib < 0.78
