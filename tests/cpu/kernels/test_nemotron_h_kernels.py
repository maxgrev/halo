#!/usr/bin/env python
"""Tests for Nemotron-H Phase 2 kernels and Flash Attention position_ids memoization:
- Fused relu2 probe and CPU fallback equivalence.
- Flash _is_packed_sequence and prepare_fa_kwargs_from_position_ids memoization under GC.
- CUDA forward+backward parity for fused_relu2, nemotron_rms_norm_gated, and nemotron_ssd_chunk_scan
  (single-document, non-chunk-multiple, cached states, and packed multi-document seq_idx rows in FP32 and BF16).
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.nemotron_h.modeling_nemotron_h import (
    NemotronHMamba2Mixer,
    NemotronHMLP,
    NemotronHMoE,
    NemotronHRMSNormGated,
)

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels import nemotron_ssd as nemotron_ssd_mod
from halo.kernels.fused_relu2 import (
    fused_relu2,
    fused_relu2_op,
    get_fused_relu2_hits,
    is_relu2_activation,
    reset_fused_relu2_hits,
)
from halo.kernels.nemotron_router import (
    can_use_nemotron_router,
    get_nemotron_router_hits,
    nemotron_fused_route,
    nemotron_router_enabled,
    reset_nemotron_router_hits,
)
from halo.kernels.nemotron_ssd import (
    can_use_nemotron_ssd,
    fast_split3_last_dim,
    get_nemotron_kernel_hits,
    nemotron_mamba_zero_cat_enabled,
    nemotron_rms_norm_gated,
    nemotron_ssd_cast_free_enabled,
    nemotron_ssd_chunk_scan,
    nemotron_ssd_save_states_enabled,
    nemotron_ssd_split_and_scan,
    reset_nemotron_kernel_hits,
)
from halo.models.attention.backend_setup import POSIDS_PACKED_MEMO_ATTR, patch_transformers_flash_posids_memo
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import (
    apply_nemotron_h_patches,
    get_nemotron_compile_mlp_hits,
    nemotron_compile_mlp_enabled,
    reset_nemotron_compile_mlp_hits,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.packed_flash_varlen import AttentionHostReads, install_reference_flash
from tests.common.parallelism import single_process_ep_config

_SEED = 2026


def _rel_err(actual: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.detach().float().abs().max().clamp_min(1e-8)
    return float((actual.detach().float() - ref.detach().float()).abs().max() / denom)


def test_nemotron_kernel_env_flag_defaults_and_cpu_router_fallback(monkeypatch):
    for var in (
        "HALO_NEMOTRON_SSD_SAVE_STATES",
        "HALO_NEMOTRON_SSD_CAST_FREE",
        "HALO_NEMOTRON_MAMBA_ZERO_CAT",
        "HALO_NEMOTRON_COMPILE_MLP",
        "HALO_NEMOTRON_FUSED_ROUTER",
        "HALO_NEMOTRON_ROUTER",
        "HALO_NEMOTRON_KERNELS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert nemotron_ssd_save_states_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_SSD_SAVE_STATES", "0")
    assert nemotron_ssd_save_states_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_SSD_SAVE_STATES", "1")
    assert nemotron_ssd_save_states_enabled() is True

    assert nemotron_ssd_cast_free_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_SSD_CAST_FREE", "0")
    assert nemotron_ssd_cast_free_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_SSD_CAST_FREE", "1")
    assert nemotron_ssd_cast_free_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_KERNELS", "0")
    assert nemotron_ssd_cast_free_enabled() is False
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)

    assert nemotron_mamba_zero_cat_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_ZERO_CAT", "0")
    assert nemotron_mamba_zero_cat_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_ZERO_CAT", "1")
    assert nemotron_mamba_zero_cat_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_KERNELS", "0")
    assert nemotron_mamba_zero_cat_enabled() is False
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)

    # CPU fallback of fast_split3_last_dim matches torch.split forward + backward without CUDA hits.
    reset_nemotron_kernel_hits()
    x_cpu = torch.randn(2, 7, 19, dtype=torch.float32, requires_grad=True)
    a_cpu, b_cpu, c_cpu = fast_split3_last_dim(x_cpu, 6, 10, 3)
    assert get_nemotron_kernel_hits()["mamba_zero_cat_split3"] == 0
    a_ref, b_ref, c_ref = x_cpu.detach().split((6, 10, 3), dim=-1)
    assert torch.equal(a_cpu, a_ref) and torch.equal(b_cpu, b_ref) and torch.equal(c_cpu, c_ref)
    (gx_cpu,) = torch.autograd.grad(a_cpu.sum() + 2.0 * c_cpu.sum(), (x_cpu,))
    assert torch.all(gx_cpu[..., :6] == 1.0)
    assert torch.all(gx_cpu[..., 6:16] == 0.0)
    assert torch.all(gx_cpu[..., 16:] == 2.0)

    assert nemotron_compile_mlp_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_COMPILE_MLP", "1")
    assert nemotron_compile_mlp_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_KERNELS", "0")
    assert nemotron_compile_mlp_enabled() is False
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)
    monkeypatch.setenv("HALO_NEMOTRON_COMPILE_MLP", "0")
    assert nemotron_compile_mlp_enabled() is False

    assert nemotron_router_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER", "0")
    assert nemotron_router_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_ROUTER", "1")
    assert nemotron_router_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_ROUTER", "0")
    assert nemotron_router_enabled() is False
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_ROUTER", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER", raising=False)
    monkeypatch.setenv("HALO_NEMOTRON_KERNELS", "0")
    assert nemotron_router_enabled() is False
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)

    # CPU fallback of nemotron_fused_route matches eager routing forward + backward.
    torch.manual_seed(_SEED)
    T, H, E, top_k, scale, eps = 19, 32, 16, 4, 2.5, 1e-20
    for use_bias in (True, False):
        for norm_topk_prob in (True, False):
            flat = torch.randn(T, H, dtype=torch.float32, requires_grad=True)
            weight = torch.randn(E, H, dtype=torch.float32, requires_grad=True)
            bias = torch.linspace(-0.1, 0.1, E, dtype=torch.float32) if use_bias else None

            idx, w = nemotron_fused_route(flat, weight, bias, top_k, scale, norm_topk_prob=norm_topk_prob, eps=eps)
            flat_ref = flat.detach().clone().requires_grad_(True)
            weight_ref = weight.detach().clone().requires_grad_(True)
            logits_ref = F.linear(flat_ref.float(), weight_ref.float())
            scores_ref = logits_ref.sigmoid()
            sel_ref = scores_ref + bias.float() if bias is not None else scores_ref
            idx_ref = torch.topk(sel_ref, k=top_k, dim=-1, sorted=False)[1]
            w_ref = scores_ref.gather(1, idx_ref)
            if norm_topk_prob:
                w_ref = w_ref / (w_ref.sum(dim=-1, keepdim=True) + eps)
            w_ref = w_ref * scale

            s_idx, s_w = _sort_route(idx, w)
            s_idx_ref, s_w_ref = _sort_route(idx_ref, w_ref)
            assert torch.equal(s_idx, s_idx_ref)
            torch.testing.assert_close(s_w, s_w_ref)
            gw = torch.randn_like(s_w)
            df, dw = torch.autograd.grad(s_w, (flat, weight), gw)
            df_ref, dw_ref = torch.autograd.grad(s_w_ref, (flat_ref, weight_ref), gw)
            torch.testing.assert_close(df, df_ref)
            torch.testing.assert_close(dw, dw_ref)


def test_relu2_activation_probe_and_cpu_fallback():
    mlp = NemotronHMLP(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG))
    assert is_relu2_activation(mlp.act_fn)
    assert not is_relu2_activation(F.silu)
    x = torch.randn(4, 16, requires_grad=True)
    y = fused_relu2(x)
    x_ref = x.detach().clone().requires_grad_(True)
    ref = F.relu(x_ref).square()
    torch.testing.assert_close(y, ref)
    gx = torch.autograd.grad(y.pow(2).sum(), x)[0]
    gref = torch.autograd.grad(ref.pow(2).sum(), x_ref)[0]
    torch.testing.assert_close(gx, gref)
    assert torch.all(gx[x <= 0] == 0)

    # Custom op registration supports CPU forward+backward parity and fullgraph tracing.
    x_op = x.detach().clone().requires_grad_(True)
    y_op = fused_relu2_op(x_op)
    torch.testing.assert_close(y_op, ref)
    gx_op = torch.autograd.grad(y_op.pow(2).sum(), x_op)[0]
    torch.testing.assert_close(gx_op, gref)
    assert torch.all(gx_op[x_op <= 0] == 0)


def test_flash_posids_memo_eliminates_host_syncs_under_gc(monkeypatch):
    """Under GC, NemotronHModel without position_ids should trigger 0 _is_packed_sequence host syncs."""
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
    model = NemotronHForCausalLM(cfg).train()
    model.config._attn_implementation = "flash_attention_2"
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})

    reads = AttentionHostReads()
    install_reference_flash(reads, attn_implementation="flash_attention_2")
    reads.attending("flash_attention_2")

    ids = torch.randint(4, cfg.vocab_size, (1, 16))
    with reads:
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    fwd_reads = list(reads.reads)
    loss.backward()
    bwd_reads = list(reads.reads[len(fwd_reads) :])
    assert fwd_reads == [], f"expected 0 host sync reads in forward, got {fwd_reads}"
    assert bwd_reads == [], f"expected 0 host sync reads in recompute, got {bwd_reads}"

    # Verify packed position_ids (single row, multi-doc) memoizes to 1 check + 1 derivation for all layers.
    pos = torch.cat([torch.arange(7), torch.arange(9)]).unsqueeze(0)
    reads.reads.clear()
    with reads:
        loss2 = model(input_ids=ids, position_ids=pos, labels=ids, use_cache=False).loss
        loss2.backward()
    assert getattr(pos, POSIDS_PACKED_MEMO_ATTR)[-1] is True
    # Only the first layer's __bool__ + first derivation's item()/tolist() should run, not 4x across fwd+bwd!
    assert reads.reads.count("__bool__") == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_fused_relu2_parity(dtype):
    torch.manual_seed(_SEED)
    x = torch.randn(3, 129, 512, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    y = fused_relu2(x)
    with torch.amp.autocast("cuda", enabled=False):
        y_ref = F.relu(x_ref).square()
    assert y.dtype == y_ref.dtype == dtype
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    assert _rel_err(y, y_ref) <= tol
    grad_out = torch.randn_like(y)
    (gx,) = torch.autograd.grad(y, (x,), grad_out)
    (gx_ref,) = torch.autograd.grad(y_ref, (x_ref,), grad_out)
    assert _rel_err(gx, gx_ref) <= tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16])
def test_cuda_strided_gated_rmsnorm_parity(batch_size, x_dtype):
    torch.manual_seed(_SEED)
    seq_len, dim, group_size = 131, 4096, 512
    norm = NemotronHRMSNormGated(dim, group_size=group_size, eps=1e-5).cuda().to(torch.bfloat16)
    norm_ref = NemotronHRMSNormGated(dim, group_size=group_size, eps=1e-5).cuda().to(torch.bfloat16)
    norm_ref.load_state_dict(norm.state_dict())

    proj = torch.randn(batch_size, seq_len, 10304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    proj_ref = proj.detach().clone().requires_grad_(True)
    x = torch.randn(batch_size, seq_len, dim, device="cuda", dtype=x_dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    gate = proj[..., :dim]
    gate_ref = proj_ref[..., :dim]
    assert gate.stride() != gate_ref.contiguous().stride() or batch_size == 1

    y = nemotron_rms_norm_gated(x, norm.weight, gate, group_size, norm.variance_epsilon)
    y_ref = norm_ref(x_ref, gate=gate_ref)
    assert y.dtype == y_ref.dtype

    tol = 2e-4 if x_dtype == torch.float32 else 5e-3
    assert _rel_err(y, y_ref) <= tol
    dy = torch.randn_like(y)
    gx, gw, gp = torch.autograd.grad(y, (x, norm.weight, proj), dy)
    gx_r, gw_r, gp_r = torch.autograd.grad(y_ref, (x_ref, norm_ref.weight, proj_ref), dy)
    assert _rel_err(gx, gx_r) <= tol
    assert _rel_err(gw, gw_r) <= tol
    assert _rel_err(gp, gp_r) <= tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True], ids=["single_doc", "packed_docs"])
def test_cuda_ssd_chunk_scan_parity(dtype, packed):
    torch.manual_seed(_SEED)
    batch, seq_len, heads, head_dim, groups, state_size = (1 if packed else 2), 135, 16, 64, 2, 64
    x = torch.randn(batch, seq_len, heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    dt = (torch.randn(batch, seq_len, heads, device="cuda", dtype=dtype) - 2.0).detach().requires_grad_(True)
    A = (-0.1 * torch.arange(1, heads + 1, device="cuda", dtype=torch.float32)).detach().requires_grad_(True)
    B = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=dtype, requires_grad=True)
    C = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=dtype, requires_grad=True)
    D = torch.linspace(0.5, 1.5, heads, device="cuda", dtype=dtype).detach().requires_grad_(True)
    dt_bias = torch.linspace(-0.5, 0.5, heads, device="cuda", dtype=dtype).detach().requires_grad_(True)

    seq_idx = (
        torch.cat([torch.full((25,), 0), torch.full((42,), 1), torch.full((68,), 2)]).int().unsqueeze(0).cuda()
        if packed
        else None
    )

    assert can_use_nemotron_ssd(x, dt, A, B, C, D, dt_bias)
    y = nemotron_ssd_chunk_scan(
        x, dt, A, B, C, D, dt_bias, None, True, (0.0, float("inf")), False, seq_idx=seq_idx
    )

    xr, dtr, Ar, Br, Cr, Dr, dt_bias_r = (t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias))
    if packed:
        splits = (25, 42, 68)
        y_parts = []
        off = 0
        for ln in splits:
            out_i, _ = nemotron_h._grouped_chunk_scan(
                xr[:, off : off + ln],
                dtr[:, off : off + ln],
                Ar,
                Br[:, off : off + ln],
                Cr[:, off : off + ln],
                128,
                Dr,
                dt_bias_r,
                None,
                True,
                (0.0, float("inf")),
            )
            y_parts.append(out_i)
            off += ln
        y_ref = torch.cat(y_parts, dim=1)
    else:
        y_ref, _ = nemotron_h._grouped_chunk_scan(
            xr, dtr, Ar, Br, Cr, 128, Dr, dt_bias_r, None, True, (0.0, float("inf"))
        )

    tol = 5e-5 if dtype == torch.float32 else 5e-3
    assert _rel_err(y, y_ref) <= tol

    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, (x, dt, A, B, C, D, dt_bias), dy)
    grads_ref = torch.autograd.grad(y_ref, (xr, dtr, Ar, Br, Cr, Dr, dt_bias_r), dy.to(y_ref.dtype))
    for name, g, gr in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), grads, grads_ref, strict=True):
        assert _rel_err(g, gr) <= tol * 2, f"grad mismatch for {name}: {_rel_err(g, gr)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
def test_cuda_ssd_initial_and_final_state_parity():
    torch.manual_seed(_SEED)
    batch, seq_len, heads, head_dim, groups, state_size = 2, 130, 16, 64, 2, 64
    x = torch.randn(batch, seq_len, heads, head_dim, device="cuda", dtype=torch.float32, requires_grad=True)
    dt = (torch.randn(batch, seq_len, heads, device="cuda", dtype=torch.float32) - 2.0).requires_grad_(True)
    A = (-0.1 * torch.arange(1, heads + 1, device="cuda", dtype=torch.float32)).requires_grad_(True)
    B = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=torch.float32, requires_grad=True)
    C = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=torch.float32, requires_grad=True)
    D = torch.ones(heads, device="cuda", dtype=torch.float32, requires_grad=True)
    dt_bias = torch.linspace(-0.2, 0.2, heads, device="cuda", dtype=torch.float32).detach().requires_grad_(True)
    init = torch.randn(batch, heads, head_dim, state_size, device="cuda", dtype=torch.float32, requires_grad=True)

    y, fs = nemotron_ssd_chunk_scan(x, dt, A, B, C, D, dt_bias, init, True, (0.0, float("inf")), True, seq_idx=None)

    xr, dtr, Ar, Br, Cr, Dr, dt_bias_r, init_r = (
        t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias, init)
    )
    y_ref, fs_ref = nemotron_h._grouped_chunk_scan(
        xr, dtr, Ar, Br, Cr, 128, Dr, dt_bias_r, init_r, True, (0.0, float("inf"))
    )
    assert _rel_err(y, y_ref) <= 5e-5
    assert _rel_err(fs, fs_ref) <= 5e-5

    dy = torch.randn_like(y)
    dfs = torch.randn_like(fs)
    g = torch.autograd.grad((y, fs), (x, dt, A, B, C, D, dt_bias, init), (dy, dfs))
    gr = torch.autograd.grad((y_ref, fs_ref), (xr, dtr, Ar, Br, Cr, Dr, dt_bias_r, init_r), (dy, dfs))
    for name, ga, gb in zip(("x", "dt", "A", "B", "C", "D", "dt_bias", "init"), g, gr, strict=True):
        assert _rel_err(ga, gb) <= 1e-4, f"{name}: {_rel_err(ga, gb)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("packed", [False, True], ids=["single_doc", "packed_docs"])
def test_cuda_ssd_save_states_toggle_parity(packed, monkeypatch):
    """HALO_NEMOTRON_SSD_SAVE_STATES=1 skips backward prep/state/CB recompute with exact grad parity."""
    torch.manual_seed(_SEED)
    batch, seq_len, heads, head_dim, groups, state_size = (1 if packed else 2), 135, 16, 64, 2, 128
    x_base = torch.randn(batch, seq_len, heads, head_dim, device="cuda", dtype=torch.float32)
    dt_base = torch.randn(batch, seq_len, heads, device="cuda", dtype=torch.float32) - 2.0
    A_base = -0.1 * torch.arange(1, heads + 1, device="cuda", dtype=torch.float32)
    B_base = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=torch.float32)
    C_base = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=torch.float32)
    D_base = torch.linspace(0.5, 1.5, heads, device="cuda", dtype=torch.float32)
    dt_bias_base = torch.linspace(-0.5, 0.5, heads, device="cuda", dtype=torch.float32)
    seq_idx = (
        torch.cat([torch.full((25,), 0), torch.full((42,), 1), torch.full((68,), 2)]).int().unsqueeze(0).cuda()
        if packed
        else None
    )
    dy = torch.randn(batch, seq_len, heads, head_dim, device="cuda", dtype=torch.float32)

    orig_prep = nemotron_ssd_mod._run_ssd_prep_and_states
    orig_cb = nemotron_ssd_mod._run_ssd_cb
    counts = {"prep": 0, "cb": 0}

    def counted_prep(*args, **kwargs):
        counts["prep"] += 1
        return orig_prep(*args, **kwargs)

    def counted_cb(*args, **kwargs):
        counts["cb"] += 1
        return orig_cb(*args, **kwargs)

    monkeypatch.setattr(nemotron_ssd_mod, "_run_ssd_prep_and_states", counted_prep)
    monkeypatch.setattr(nemotron_ssd_mod, "_run_ssd_cb", counted_cb)

    def _run(save_flag: str):
        monkeypatch.setenv("HALO_NEMOTRON_SSD_SAVE_STATES", save_flag)
        counts["prep"] = 0
        counts["cb"] = 0
        tensors = tuple(t.clone().detach().requires_grad_(True) for t in (x_base, dt_base, A_base, B_base, C_base, D_base, dt_bias_base))
        x, dt, A, B, C, D, dt_bias = tensors
        y = nemotron_ssd_chunk_scan(
            x, dt, A, B, C, D, dt_bias, None, True, (0.0, float("inf")), False, seq_idx=seq_idx
        )
        grads = torch.autograd.grad(y, tensors, dy)
        return y, grads, dict(counts)

    y_saved, grads_saved, counts_saved = _run("1")
    y_recomp, grads_recomp, counts_recomp = _run("0")

    assert counts_saved == {"prep": 1, "cb": 1}
    assert counts_recomp == {"prep": 2, "cb": 2}
    torch.testing.assert_close(y_saved, y_recomp, atol=1e-6, rtol=1e-6)
    for name, gs, gr in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), grads_saved, grads_recomp, strict=True):
        torch.testing.assert_close(gs, gr, atol=1e-6, rtol=1e-6, msg=f"save_states grad mismatch for {name}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seq_len", [77, 135])
@pytest.mark.parametrize("packed", [False, True], ids=["single_doc", "packed_docs"])
def test_cuda_ssd_v2_nemotron_lightning_dims_parity(dtype, seq_len, packed):
    """Exact Nemotron-3.5-Lightning dims (H=64, G=8, P=64, N=128) exercise group-shared CB and parallel-ik dBC."""
    torch.manual_seed(_SEED)
    batch, heads, head_dim, groups, state_size = 1, 64, 64, 8, 128
    x = torch.randn(batch, seq_len, heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    dt = (torch.randn(batch, seq_len, heads, device="cuda", dtype=dtype) - 2.0).detach().requires_grad_(True)
    A = (-0.05 * torch.arange(1, heads + 1, device="cuda", dtype=torch.float32)).detach().requires_grad_(True)
    B = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=dtype, requires_grad=True)
    C = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=dtype, requires_grad=True)
    D = torch.linspace(0.5, 1.5, heads, device="cuda", dtype=dtype).detach().requires_grad_(True)
    dt_bias = torch.linspace(-0.5, 0.5, heads, device="cuda", dtype=dtype).detach().requires_grad_(True)

    splits = (29, seq_len - 29) if seq_len == 77 else (25, 42, seq_len - 67)
    seq_idx = (
        torch.cat([torch.full((ln,), i) for i, ln in enumerate(splits)]).int().unsqueeze(0).cuda()
        if packed
        else None
    )

    assert can_use_nemotron_ssd(x, dt, A, B, C, D, dt_bias)
    y = nemotron_ssd_chunk_scan(
        x, dt, A, B, C, D, dt_bias, None, True, (0.0, float("inf")), False, seq_idx=seq_idx
    )

    xr, dtr, Ar, Br, Cr, Dr, dt_bias_r = (t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias))
    if packed:
        y_parts = []
        off = 0
        for ln in splits:
            out_i, _ = nemotron_h._grouped_chunk_scan(
                xr[:, off : off + ln],
                dtr[:, off : off + ln],
                Ar,
                Br[:, off : off + ln],
                Cr[:, off : off + ln],
                128,
                Dr,
                dt_bias_r,
                None,
                True,
                (0.0, float("inf")),
            )
            y_parts.append(out_i)
            off += ln
        y_ref = torch.cat(y_parts, dim=1)
    else:
        y_ref, _ = nemotron_h._grouped_chunk_scan(
            xr, dtr, Ar, Br, Cr, 128, Dr, dt_bias_r, None, True, (0.0, float("inf"))
        )

    tol = 5e-5 if dtype == torch.float32 else 8e-3
    assert _rel_err(y, y_ref) <= tol

    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, (x, dt, A, B, C, D, dt_bias), dy)
    grads_ref = torch.autograd.grad(y_ref, (xr, dtr, Ar, Br, Cr, Dr, dt_bias_r), dy.to(y_ref.dtype))
    for name, g, gr in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), grads, grads_ref, strict=True):
        assert _rel_err(g, gr) <= tol * 2, f"Lightning-dim grad mismatch for {name}: {_rel_err(g, gr)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_dt_bias", [True, False], ids=["with_dt_bias", "no_dt_bias"])
def test_cuda_ssd_cast_free_toggle_parity(dtype, use_dt_bias, monkeypatch):
    """HALO_NEMOTRON_SSD_CAST_FREE=1 keeps native output dtype and fuses param-grad reductions with exact parity."""
    torch.manual_seed(_SEED)
    batch, seq_len, heads, head_dim, groups, state_size = 1, 135, 16, 64, 2, 64
    dim = heads * head_dim
    group_size = dim // groups

    x_base = torch.randn(batch, seq_len, heads, head_dim, device="cuda", dtype=dtype)
    dt_base = torch.randn(batch, seq_len, heads, device="cuda", dtype=dtype) - 2.0
    A_base = -0.1 * torch.arange(1, heads + 1, device="cuda", dtype=torch.float32)
    B_base = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=dtype)
    C_base = torch.randn(batch, seq_len, groups, state_size, device="cuda", dtype=dtype)
    D_base = torch.linspace(0.5, 1.5, heads, device="cuda", dtype=dtype)
    dt_bias_base = torch.linspace(-0.5, 0.5, heads, device="cuda", dtype=dtype) if use_dt_bias else None
    norm_w_base = torch.randn(dim, device="cuda", dtype=dtype) * 0.1 + 1.0
    gate_base = torch.randn(batch, seq_len, dim, device="cuda", dtype=dtype)
    dy = torch.randn(batch, seq_len, dim, device="cuda", dtype=dtype)

    def _run(cast_free_flag: str):
        monkeypatch.setenv("HALO_NEMOTRON_SSD_CAST_FREE", cast_free_flag)
        reset_nemotron_kernel_hits()
        x = x_base.clone().detach().requires_grad_(True)
        dt = dt_base.clone().detach().requires_grad_(True)
        A = A_base.clone().detach().requires_grad_(True)
        B = B_base.clone().detach().requires_grad_(True)
        C = C_base.clone().detach().requires_grad_(True)
        D = D_base.clone().detach().requires_grad_(True)
        dt_bias = dt_bias_base.clone().detach().requires_grad_(True) if dt_bias_base is not None else None
        norm_w = norm_w_base.clone().detach().requires_grad_(True)
        gate = gate_base.clone().detach().requires_grad_(True)

        scan_out = nemotron_ssd_chunk_scan(
            x, dt, A, B, C, D, dt_bias, None, True, (0.0, float("inf")), False, seq_idx=None
        )
        norm_out = nemotron_rms_norm_gated(scan_out.reshape(batch, seq_len, dim), norm_w, gate, group_size, 1e-5)
        inputs = [x, dt, A, B, C, D, norm_w, gate]
        if dt_bias is not None:
            inputs.append(dt_bias)
        grads = torch.autograd.grad(norm_out, tuple(inputs), dy.to(norm_out.dtype))
        return scan_out, norm_out, grads, get_nemotron_kernel_hits()

    scan_on, norm_on, grads_on, hits_on = _run("1")
    scan_off, norm_off, grads_off, hits_off = _run("0")

    assert scan_on.dtype == dtype
    assert norm_on.dtype == dtype
    assert scan_off.dtype == torch.float32
    assert hits_on["ssd_cast_free_out"] == 1
    assert hits_on["ssd_fused_param_reduce"] == 1
    assert hits_on["gated_norm_fused_dw_reduce"] == 1
    assert hits_off["ssd_cast_free_out"] == 0
    assert hits_off["ssd_fused_param_reduce"] == 0
    assert hits_off["gated_norm_fused_dw_reduce"] == 0

    tol = 1e-5 if dtype == torch.float32 else 5e-3
    grad_tol = 2e-5 if dtype == torch.float32 else 2e-2
    assert _rel_err(scan_on, scan_off) <= tol
    assert _rel_err(norm_on, norm_off) <= tol
    names = ["x", "dt", "A", "B", "C", "D", "norm_w", "gate"] + (["dt_bias"] if use_dt_bias else [])
    for name, ga, gb in zip(names, grads_on, grads_off, strict=True):
        assert _rel_err(ga, gb) <= grad_tol, f"cast_free toggle grad mismatch for {name}: {_rel_err(ga, gb)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
def test_cuda_nemotron_compile_mlp_parity_and_zero_recompiles(monkeypatch):
    """HALO_NEMOTRON_COMPILE_MLP=1 compiles NemotronHMLP with dynamic=False, 0 graph breaks, and 0 recompiles."""
    apply_nemotron_h_patches()
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)
    monkeypatch.delenv("HALO_FUSED_RELU2", raising=False)
    torch.manual_seed(_SEED)

    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    mlps_eager = [NemotronHMLP(cfg).cuda().to(torch.bfloat16) for _ in range(3)]
    mlps_comp = [copy.deepcopy(m).cuda().to(torch.bfloat16) for m in mlps_eager]

    x_base = torch.randn(1, 64, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x_base)

    # OFF path: hits stay 0.
    monkeypatch.setenv("HALO_NEMOTRON_COMPILE_MLP", "0")
    reset_nemotron_compile_mlp_hits()
    x_e = x_base.clone().detach().requires_grad_(True)
    y_e = mlps_eager[0](x_e)
    grads_e = torch.autograd.grad(y_e, (x_e, mlps_eager[0].up_proj.weight, mlps_eager[0].down_proj.weight), dy)
    assert get_nemotron_compile_mlp_hits() == 0

    # ON path: hits > 0, exact parity, and 0 recompiles across layers and steps of the same shape.
    monkeypatch.setenv("HALO_NEMOTRON_COMPILE_MLP", "1")
    nemotron_h._COMPILED_RELU2_MLP = None
    reset_nemotron_compile_mlp_hits()
    reset_fused_relu2_hits()

    x_c = x_base.clone().detach().requires_grad_(True)
    y_c = mlps_comp[0](x_c)
    grads_c = torch.autograd.grad(y_c, (x_c, mlps_comp[0].up_proj.weight, mlps_comp[0].down_proj.weight), dy)
    assert get_nemotron_compile_mlp_hits() == 1
    assert get_fused_relu2_hits() == 1
    assert _rel_err(y_c, y_e) <= 2e-3
    for name, ga, gb in zip(("x", "up_w", "down_w"), grads_c, grads_e, strict=True):
        assert _rel_err(ga, gb) <= 5e-3, f"compile_mlp grad mismatch for {name}: {_rel_err(ga, gb)}"

    frames_after_warmup = torch._dynamo.utils.counters["frames"]["total"]
    for mlp in mlps_comp[1:]:
        xi = torch.randn_like(x_base, requires_grad=True)
        yi = mlp(xi)
        torch.autograd.grad(yi, (xi, mlp.up_proj.weight, mlp.down_proj.weight), dy)
    assert torch._dynamo.utils.counters["frames"]["total"] == frames_after_warmup
    assert get_nemotron_compile_mlp_hits() == 3

    # Verify standalone fused_relu2 compiles with fullgraph=True, dynamic=False (0 graph breaks)
    # and respects HALO_FUSED_RELU2=1 (hits > 0) vs HALO_FUSED_RELU2=0 (hits == 0).
    reset_fused_relu2_hits()
    compiled_act = torch.compile(fused_relu2, fullgraph=True, dynamic=False)
    xa = torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ya = compiled_act(xa)
    (gxa,) = torch.autograd.grad(ya, (xa,), torch.ones_like(ya))
    assert ya.dtype == torch.bfloat16 and gxa.dtype == torch.bfloat16
    assert get_fused_relu2_hits() == 1

    monkeypatch.setenv("HALO_FUSED_RELU2", "0")
    torch._dynamo.reset()
    reset_fused_relu2_hits()
    compiled_act_off = torch.compile(fused_relu2, fullgraph=True, dynamic=False)
    ya_off = compiled_act_off(xa)
    assert ya_off.dtype == torch.bfloat16
    assert get_fused_relu2_hits() == 0


def _sort_route(indices: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    order = indices.argsort(dim=-1)
    return indices.gather(1, order), weights.gather(1, order)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_bias", [True, False], ids=["with_bias", "no_bias"])
@pytest.mark.parametrize("norm_topk_prob", [True, False], ids=["norm", "unnorm"])
def test_cuda_nemotron_fused_router_parity(dtype, use_bias, norm_topk_prob, monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_ROUTER", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)
    torch.manual_seed(_SEED)
    T, H, E, top_k = 131, 512, 128, 6
    scale = 2.5
    eps = 1e-20

    flat_base = torch.randn(T, H, device="cuda", dtype=torch.float32) * 0.05
    weight_base = torch.randn(E, H, device="cuda", dtype=torch.float32) * 0.05
    picked = (torch.arange(top_k, device="cuda")[None, :] * 13 + torch.arange(T, device="cuda")[:, None] * 5) % E
    flat_base.scatter_add_(1, picked, torch.linspace(3.0, 1.5, top_k, device="cuda").expand(T, top_k))
    weight_base[:, :E] += torch.eye(E, device="cuda", dtype=torch.float32) * 1.5

    flat = flat_base.to(dtype).detach().requires_grad_(True)
    weight = weight_base.to(dtype).detach().requires_grad_(True)
    bias = torch.linspace(-0.08, 0.08, E, device="cuda", dtype=torch.float32) if use_bias else None

    reset_nemotron_router_hits()
    assert can_use_nemotron_router(flat, weight, top_k)
    idx, w = nemotron_fused_route(flat, weight, bias, top_k, scale, norm_topk_prob=norm_topk_prob, eps=eps)
    assert get_nemotron_router_hits() == 1
    assert idx.dtype == torch.int64
    assert w.dtype == torch.float32

    flat_ref = flat.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", enabled=False):
        logits_ref = F.linear(flat_ref.float(), weight_ref.float())
        scores_ref = logits_ref.sigmoid()
        sel_ref = scores_ref + bias.float() if bias is not None else scores_ref
        idx_ref = torch.topk(sel_ref, k=top_k, dim=-1, sorted=True)[1]
        w_ref = scores_ref.gather(1, idx_ref)
        if norm_topk_prob:
            w_ref = w_ref / (w_ref.sum(dim=-1, keepdim=True) + eps)
        w_ref = w_ref * scale

    assert torch.equal(idx, idx_ref)
    tol = 1e-4 if dtype == torch.float32 else 2e-3
    assert _rel_err(w, w_ref) <= tol

    grad_w = torch.randn_like(w)
    d_flat, d_weight = torch.autograd.grad(w, (flat, weight), grad_w)
    d_flat_ref, d_weight_ref = torch.autograd.grad(w_ref, (flat_ref, weight_ref), grad_w)
    assert d_flat.dtype == dtype
    assert d_weight.dtype == dtype
    assert _rel_err(d_flat, d_flat_ref) <= tol
    assert _rel_err(d_weight, d_weight_ref) <= tol

    # Verify T == 0 empty-batch edge case cleanly produces empty outputs and zero weight grad.
    empty_flat = torch.empty((0, H), device="cuda", dtype=dtype, requires_grad=True)
    empty_weight = weight.detach().clone().requires_grad_(True)
    idx_empty, w_empty = nemotron_fused_route(
        empty_flat, empty_weight, bias, top_k, scale, norm_topk_prob=norm_topk_prob, eps=eps
    )
    assert idx_empty.shape == (0, top_k) and idx_empty.dtype == torch.int64
    assert w_empty.shape == (0, top_k) and w_empty.dtype == torch.float32
    d_ef, d_ew = torch.autograd.grad(w_empty.sum(), (empty_flat, empty_weight))
    assert d_ef.shape == (0, H) and torch.all(d_ew == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
def test_cuda_ep_nemotron_layer_fused_router_parity(monkeypatch):
    torch.manual_seed(_SEED)
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    num_experts = cfg.n_routed_experts
    hidden_size = cfg.hidden_size

    block = NemotronHMoE(cfg, layer_idx=1).to(torch.float32)
    for param in block.parameters():
        nn.init.normal_(param, std=0.2)
    block.gate.e_score_correction_bias.copy_(torch.linspace(-0.08, 0.08, num_experts))

    reference = copy.deepcopy(block).cuda()
    layer = EPNemotronHMoELayer(block, single_process_ep_config(num_experts)).cuda()

    flat_base = torch.randn(64, hidden_size, device="cuda", dtype=torch.float32)
    flat_fused = flat_base.clone().requires_grad_(True)
    flat_off = flat_base.clone().requires_grad_(True)
    flat_ref = flat_base.clone().requires_grad_(True)

    reset_nemotron_router_hits()
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_ROUTER", "1")
    idx_fused, w_fused = layer._route_hidden_states(flat_fused)
    assert get_nemotron_router_hits() == 1

    monkeypatch.setenv("HALO_NEMOTRON_FUSED_ROUTER", "0")
    idx_off, w_off = layer._route_hidden_states(flat_off)
    assert get_nemotron_router_hits() == 1

    _, w_ref, idx_ref = reference.gate(flat_ref)

    s_idx_fused, s_w_fused = _sort_route(idx_fused, w_fused)
    s_idx_off, s_w_off = _sort_route(idx_off, w_off)
    s_idx_ref, s_w_ref = _sort_route(idx_ref, w_ref)

    assert torch.equal(s_idx_fused, s_idx_ref)
    assert torch.equal(s_idx_off, s_idx_ref)
    assert _rel_err(s_w_fused, s_w_ref) <= 1e-4
    assert _rel_err(s_w_off, s_w_ref) <= 1e-4

    grad_w = torch.randn_like(s_w_ref)
    df_fused, dw_fused = torch.autograd.grad(s_w_fused, (flat_fused, layer.gate.weight), grad_w)
    df_ref, dw_ref = torch.autograd.grad(s_w_ref, (flat_ref, reference.gate.weight), grad_w)
    assert _rel_err(df_fused, df_ref) <= 1e-4
    assert _rel_err(dw_fused, dw_ref) <= 1e-4


def test_patched_moe_experts_uses_fused_relu2(monkeypatch):
    class _Relu2Module(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(x).square()

    class _DummyExperts(nn.Module):
        def __init__(self, act_fn):
            super().__init__()
            self.act_fn = act_fn
            self.seen_act_fns: list[object] = []

        def forward(self, hidden_states: torch.Tensor, fail: bool = False) -> torch.Tensor:
            self.seen_act_fns.append(self.act_fn)
            if fail:
                raise RuntimeError("boom")
            return self.act_fn(hidden_states)

    monkeypatch.setattr(nemotron_h.nemotron_modeling, "NemotronHExperts", _DummyExperts, raising=False)
    nemotron_h._patch_moe_experts()

    x = torch.randn(4, 16)
    orig_mod_act = _Relu2Module()
    mod_experts = _DummyExperts(orig_mod_act)

    # CPU tensor without CUDA should not swap act_fn.
    out_cpu = mod_experts(x)
    torch.testing.assert_close(out_cpu, F.relu(x).square())
    assert mod_experts.seen_act_fns == [orig_mod_act]
    assert mod_experts.act_fn is orig_mod_act

    # Simulate CUDA inputs to verify swapping, latching, restoration on exception, and env toggle.
    monkeypatch.setattr(nemotron_h, "_has_cuda_tensor", lambda *_args: True)

    out_swapped = mod_experts(x)
    torch.testing.assert_close(out_swapped, F.relu(x).square())
    assert mod_experts.seen_act_fns[-1] is nemotron_h._FUSED_RELU2_MODULE
    assert mod_experts.act_fn is orig_mod_act

    with pytest.raises(RuntimeError, match="boom"):
        mod_experts(x, fail=True)
    assert mod_experts.seen_act_fns[-1] is nemotron_h._FUSED_RELU2_MODULE
    assert mod_experts.act_fn is orig_mod_act

    # Plain callable act_fn (not nn.Module) swaps to fused_relu2 and restores cleanly.
    def _relu2_fn(tensor: torch.Tensor) -> torch.Tensor:
        return F.relu(tensor).square()

    fn_experts = _DummyExperts(_relu2_fn)
    out_fn = fn_experts(x)
    torch.testing.assert_close(out_fn, F.relu(x).square())
    assert fn_experts.seen_act_fns[-1] is fused_relu2
    assert fn_experts.act_fn is _relu2_fn

    # Changing act_fn to a non-relu2 activation invalidates the latch.
    fn_experts.act_fn = F.silu
    out_silu = fn_experts(x)
    torch.testing.assert_close(out_silu, F.silu(x))
    assert fn_experts.seen_act_fns[-1] is F.silu

    # Disabling HALO_FUSED_RELU2 skips swapping.
    monkeypatch.setenv("HALO_FUSED_RELU2", "0")
    mod_experts(x)
    assert mod_experts.seen_act_fns[-1] is orig_mod_act


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "sizes",
    [(4096, 6144, 64), (17, 1037, 29)],
    ids=["lightning_aligned", "straddling_blocks"],
)
def test_cuda_fast_split3_last_dim_parity(dtype, sizes):
    torch.manual_seed(_SEED)
    s0, s1, s2 = sizes
    total = s0 + s1 + s2
    x_base = torch.randn(2, 37, total, device="cuda", dtype=dtype)

    x = x_base.clone().detach().requires_grad_(True)
    x_ref = x_base.clone().detach().requires_grad_(True)

    reset_nemotron_kernel_hits()
    o0, o1, o2 = fast_split3_last_dim(x, s0, s1, s2)
    assert get_nemotron_kernel_hits()["mamba_zero_cat_split3"] == 1
    r0, r1, r2 = torch.split(x_ref, (s0, s1, s2), dim=-1)
    assert torch.equal(o0, r0) and torch.equal(o1, r1) and torch.equal(o2, r2)

    g0 = torch.randn_like(o0)
    # Exercise a non-contiguous row-strided gradient slice on g1 (e.g. from a transposed layout).
    g1_full = torch.randn(2, 37, s1 + 16, device="cuda", dtype=dtype)
    g1 = g1_full[..., :s1]
    g2 = torch.randn_like(o2)
    (gx,) = torch.autograd.grad((o0, o1, o2), (x,), (g0, g1, g2))
    (gx_ref,) = torch.autograd.grad((r0, r1, r2), (x_ref,), (g0, g1, g2))
    assert gx.dtype == dtype and gx.is_contiguous()
    assert torch.equal(gx, gx_ref)

    # Verify None gradient for each individual output produces exact zeros in that segment.
    for drop_idx in (0, 1, 2):
        xd = x_base.clone().detach().requires_grad_(True)
        xdr = x_base.clone().detach().requires_grad_(True)
        outs = fast_split3_last_dim(xd, s0, s1, s2)
        refs = torch.split(xdr, (s0, s1, s2), dim=-1)
        grads = (g0, g1, g2)
        kept_outs = tuple(outs[i] for i in range(3) if i != drop_idx)
        kept_refs = tuple(refs[i] for i in range(3) if i != drop_idx)
        kept_grads = tuple(grads[i] for i in range(3) if i != drop_idx)
        (gxd,) = torch.autograd.grad(kept_outs, (xd,), kept_grads)
        (gxdr,) = torch.autograd.grad(kept_refs, (xdr,), kept_grads)
        assert torch.equal(gxd, gxdr)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True], ids=["single_doc", "packed_docs"])
def test_cuda_ssd_split_and_scan_parity(dtype, packed):
    torch.manual_seed(_SEED)
    batch, seq_len, heads, head_dim, groups, state_size = (1 if packed else 2), 135, 16, 64, 2, 64
    d_inner = heads * head_dim
    gn = groups * state_size
    xbc_base = torch.randn(batch, seq_len, d_inner + 2 * gn, device="cuda", dtype=dtype)
    dt_base = torch.randn(batch, seq_len, heads, device="cuda", dtype=dtype) - 2.0
    A_base = -0.1 * torch.arange(1, heads + 1, device="cuda", dtype=torch.float32)
    D_base = torch.linspace(0.5, 1.5, heads, device="cuda", dtype=dtype)
    dt_bias_base = torch.linspace(-0.5, 0.5, heads, device="cuda", dtype=dtype)
    seq_idx = (
        torch.cat([torch.full((25,), 0), torch.full((42,), 1), torch.full((68,), 2)]).int().unsqueeze(0).cuda()
        if packed
        else None
    )

    xbc = xbc_base.clone().detach().requires_grad_(True)
    dt = dt_base.clone().detach().requires_grad_(True)
    A = A_base.clone().detach().requires_grad_(True)
    D = D_base.clone().detach().requires_grad_(True)
    dt_bias = dt_bias_base.clone().detach().requires_grad_(True)

    reset_nemotron_kernel_hits()
    y = nemotron_ssd_split_and_scan(
        xbc,
        dt,
        A,
        D,
        dt_bias,
        heads=heads,
        head_dim=head_dim,
        groups=groups,
        state_size=state_size,
        initial_states=None,
        dt_softplus=True,
        dt_limit=(0.0, float("inf")),
        return_final_states=False,
        seq_idx=seq_idx,
    )
    hits = get_nemotron_kernel_hits()
    assert hits["mamba_zero_cat_ssd"] == 1
    assert hits["ssd"] == 1

    xbc_r = xbc_base.clone().detach().requires_grad_(True)
    dt_r = dt_base.clone().detach().requires_grad_(True)
    A_r = A_base.clone().detach().requires_grad_(True)
    D_r = D_base.clone().detach().requires_grad_(True)
    dt_bias_r = dt_bias_base.clone().detach().requires_grad_(True)
    xr, Br, Cr = torch.split(xbc_r, (d_inner, gn, gn), dim=-1)
    y_ref = nemotron_ssd_chunk_scan(
        xr.view(batch, seq_len, heads, head_dim),
        dt_r,
        A_r,
        Br.view(batch, seq_len, groups, state_size),
        Cr.view(batch, seq_len, groups, state_size),
        D_r,
        dt_bias_r,
        None,
        True,
        (0.0, float("inf")),
        False,
        seq_idx=seq_idx,
    )

    assert y.dtype == y_ref.dtype
    torch.testing.assert_close(y, y_ref, atol=1e-6, rtol=1e-6)

    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, (xbc, dt, A, D, dt_bias), dy)
    grads_ref = torch.autograd.grad(y_ref, (xbc_r, dt_r, A_r, D_r, dt_bias_r), dy)
    for name, g, gr in zip(("xBC", "dt", "A", "D", "dt_bias"), grads, grads_ref, strict=True):
        assert g.dtype == gr.dtype
        torch.testing.assert_close(g, gr, atol=1e-6, rtol=1e-6, msg=f"split_and_scan grad mismatch for {name}")


def _grad_fn_names(tensor: torch.Tensor) -> list[str]:
    seen, stack, names = set(), [tensor.grad_fn], []
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.append(type(node).__name__)
        stack.extend(next_node for next_node, _ in node.next_functions)
    return names


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests")
@pytest.mark.parametrize("packed", [False, True], ids=["single_doc", "packed_docs"])
def test_cuda_mamba_mixer_zero_cat_parity(packed, monkeypatch):
    """Full NemotronHMamba2Mixer forward+backward matches HALO_NEMOTRON_MAMBA_ZERO_CAT=0 with 0 split-cat nodes."""
    apply_nemotron_h_patches()
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_SSD", raising=False)
    torch.manual_seed(_SEED)

    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "hidden_size": 256,
            "mamba_num_heads": 16,
            "mamba_head_dim": 64,
            "ssm_state_size": 64,
            "n_groups": 2,
            "chunk_size": 128,
        }
    )
    mixer_on = NemotronHMamba2Mixer(cfg, layer_idx=0).cuda().to(torch.bfloat16).train()
    mixer_off = copy.deepcopy(mixer_on).cuda().to(torch.bfloat16).train()

    batch, seq_len = (1 if packed else 2), 135
    x_base = torch.randn(batch, seq_len, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x_base)
    seq_idx = (
        torch.cat([torch.full((25,), 0), torch.full((42,), 1), torch.full((68,), 2)]).int().unsqueeze(0).cuda()
        if packed
        else None
    )

    def _run(mixer: NemotronHMamba2Mixer, flag: str):
        monkeypatch.setenv("HALO_NEMOTRON_MAMBA_ZERO_CAT", flag)
        reset_nemotron_kernel_hits()
        x = x_base.clone().detach().requires_grad_(True)
        out = mixer(x, seq_idx=seq_idx) if seq_idx is not None else mixer(x)
        fn_names = _grad_fn_names(out)
        params = list(mixer.named_parameters())
        grads = torch.autograd.grad(out, (x, *(p for _, p in params)), dy)
        pgrads = {n: g for (n, _), g in zip(params, grads[1:], strict=True)}
        return out, grads[0], pgrads, fn_names, get_nemotron_kernel_hits()

    out_on, dx_on, pgrads_on, fns_on, hits_on = _run(mixer_on, "1")
    out_off, dx_off, pgrads_off, fns_off, hits_off = _run(mixer_off, "0")

    assert hits_on["mamba_zero_cat_ssd"] == 1
    assert hits_on["mamba_zero_cat_split3"] == 1
    assert hits_on["ssd"] == 1
    assert hits_off["mamba_zero_cat_ssd"] == 0
    assert hits_off["mamba_zero_cat_split3"] == 0
    assert hits_off["ssd"] == 1
    assert fns_on.count("SplitWithSizesBackward0") == 0
    assert fns_off.count("SplitWithSizesBackward0") >= 2

    assert out_on.dtype == out_off.dtype == torch.bfloat16
    assert _rel_err(out_on, out_off) <= 2e-3
    assert _rel_err(dx_on, dx_off) <= 5e-3
    for name in pgrads_on:
        # causal_conv1d backward sums conv1d weight/bias grads with atomics; allow small BF16 atomic jitter.
        tol = 2e-2 if "conv1d" in name else 5e-3
        assert _rel_err(pgrads_on[name], pgrads_off[name]) <= tol, (
            f"mixer zero_cat grad mismatch for {name}: {_rel_err(pgrads_on[name], pgrads_off[name])}"
        )

