#!/usr/bin/env python
"""Tests for Wave 5A V2 MoE permute kernels and Nemotron SSD backward V2 + save_states token cap."""

from __future__ import annotations

import pytest
import torch

from halo.kernels import moe_permute
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    build_inv_map,
    gather_reduce_rows,
    get_moe_permute_hits,
    moe_permute_v2_enabled,
    reset_moe_permute_hits,
    warm_permute_kernels,
)
from halo.kernels.nemotron_ssd import (
    _should_save_ssd_states,
    get_nemotron_kernel_hits,
    nemotron_ssd_bwd_v2_enabled,
    nemotron_ssd_chunk_scan,
    nemotron_ssd_save_states_max_tokens,
    nemotron_ssd_split_and_scan,
    reset_nemotron_kernel_hits,
)

_SEED = 2026


def _make_sparse_ep8_routing(recv_n: int, top_k: int, seed: int, device: torch.device | str = "cpu"):
    """Build EP8-like sparse routing where ~75% of inv_map slots are sentinels."""
    g = torch.Generator().manual_seed(seed)
    # 1/8 chance per slot -> mean ~0.75 active slots out of 6 (~87.5% sentinels), mixed with fuller rows.
    probs = torch.full((recv_n, top_k), 0.25)
    active = torch.bernoulli(probs, generator=g).bool()
    rows = active.nonzero(as_tuple=False)[:, 0]
    perm = torch.randperm(rows.numel(), generator=g)
    sorted_token_idx = rows[perm].contiguous().to(device)
    inv_map = build_inv_map(sorted_token_idx, recv_n, top_k)
    return sorted_token_idx, inv_map


def _rel_err(actual: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.detach().float().abs().max().clamp_min(1e-8)
    return float((actual.detach().float() - ref.detach().float()).abs().max() / denom)


def test_moe_permute_v2_env_flag_hits_and_kernel_contracts(monkeypatch):
    monkeypatch.delenv("HALO_MOE_PERMUTE_V2", raising=False)
    assert moe_permute_v2_enabled() is True
    monkeypatch.setenv("HALO_MOE_PERMUTE_V2", "0")
    assert moe_permute_v2_enabled() is False
    monkeypatch.setenv("HALO_MOE_PERMUTE_V2", "1")
    assert moe_permute_v2_enabled() is True

    reset_moe_permute_hits()
    hits = get_moe_permute_hits()
    for key in ("fused_wire_pad", "strided_gather_fwd", "v2_gather_reduce", "v2_gather_fwd", "v2_unpermute_bwd"):
        assert hits[key] == 0

    for kernel, unspecialized in (
        (moe_permute._gather_reduce_v2_kernel, ("n_src", "out_stride_row")),
        (moe_permute._gather_permute_fwd_v2_kernel, ("n_dst", "src_stride_row")),
        (moe_permute._weighted_unpermute_bwd_v2_kernel, ("grad_out_stride", "weight_grad")),
    ):
        params = {param.name: param for param in kernel.params}
        for name in unspecialized:
            assert params[name].do_not_specialize, f"{kernel.fn.__name__}.{name} must not specialize"


@pytest.mark.parametrize("v2_flag", ["1", "0"])
@pytest.mark.parametrize(("hidden", "wire_cols"), [(48, 0), (48, 256), (37, 0), (37, 64)])
def test_moe_permute_v2_cpu_parity_and_warmup(monkeypatch, v2_flag, hidden, wire_cols):
    monkeypatch.setenv("HALO_MOE_PERMUTE_V2", v2_flag)
    reset_moe_permute_hits()

    recv_n, top_k = 31, 6
    sorted_token_idx, inv_map = _make_sparse_ep8_routing(recv_n, top_k, seed=42)
    n_sorted = sorted_token_idx.numel()

    tokens = torch.randn(recv_n, hidden, dtype=torch.float64, requires_grad=True)
    gathered = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, wire_cols)
    assert torch.equal(gathered, tokens.detach().index_select(0, sorted_token_idx))

    grad_sorted = torch.randn(n_sorted, hidden, dtype=torch.float64)
    gathered.backward(grad_sorted)
    ref_tok_grad = torch.zeros(recv_n, hidden, dtype=torch.float64).index_add_(0, sorted_token_idx, grad_sorted)
    torch.testing.assert_close(tokens.grad, ref_tok_grad, rtol=0, atol=1e-9)

    expert_out = torch.randn(n_sorted, hidden, dtype=torch.float64, requires_grad=True)
    weights = torch.rand(n_sorted, dtype=torch.float64, requires_grad=True)
    out = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map, wire_cols)
    grad_out = torch.randn(recv_n, hidden, dtype=torch.float64)
    out.backward(grad_out)

    eo_ref = expert_out.detach().clone().requires_grad_(True)
    w_ref = weights.detach().clone().requires_grad_(True)
    out_ref = torch.zeros(recv_n, hidden, dtype=torch.float64).index_add(
        0, sorted_token_idx, eo_ref * w_ref.unsqueeze(-1)
    )
    out_ref.backward(grad_out)
    torch.testing.assert_close(out, out_ref, rtol=0, atol=1e-9)
    torch.testing.assert_close(expert_out.grad, eo_ref.grad, rtol=0, atol=1e-9)
    torch.testing.assert_close(weights.grad, w_ref.grad, rtol=0, atol=1e-9)

    direct = gather_reduce_rows(expert_out.detach(), inv_map, weights.detach(), wire_padded_cols=wire_cols)
    torch.testing.assert_close(direct, out_ref.detach(), rtol=0, atol=1e-9)

    rng_before = torch.random.get_rng_state()
    warm_permute_kernels(8, hidden, top_k, torch.device("cpu"), torch.bfloat16, wire_cols)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert get_moe_permute_hits()["v2_gather_reduce"] == 0


def test_nemotron_ssd_save_states_max_tokens_and_bwd_v2_flags(monkeypatch):
    for var in (
        "HALO_NEMOTRON_KERNELS",
        "HALO_NEMOTRON_SSD_BWD_V2",
        "HALO_NEMOTRON_SSD_SAVE_STATES",
        "HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert nemotron_ssd_save_states_max_tokens() == 16384
    assert _should_save_ssd_states(True, 1, 4096) is True
    assert _should_save_ssd_states(True, 1, 16384) is True
    assert _should_save_ssd_states(True, 1, 16385) is False
    assert _should_save_ssd_states(True, 1, 49152) is False
    assert _should_save_ssd_states(True, 4, 4097) is False
    assert _should_save_ssd_states(False, 1, 4096) is False

    # Master save_states flag disables saving even below the token cap.
    monkeypatch.setenv("HALO_NEMOTRON_SSD_SAVE_STATES", "0")
    assert _should_save_ssd_states(True, 1, 4096) is False
    monkeypatch.delenv("HALO_NEMOTRON_SSD_SAVE_STATES", raising=False)

    # Override token cap upward, downward, and to 0 (unlimited).
    monkeypatch.setenv("HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS", "65536")
    assert nemotron_ssd_save_states_max_tokens() == 65536
    assert _should_save_ssd_states(True, 1, 49152) is True

    monkeypatch.setenv("HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS", "2048")
    assert _should_save_ssd_states(True, 1, 4096) is False
    assert _should_save_ssd_states(True, 1, 2048) is True

    monkeypatch.setenv("HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS", "0")
    assert nemotron_ssd_save_states_max_tokens() == 0
    assert _should_save_ssd_states(True, 1, 49152) is True
    assert _should_save_ssd_states(False, 1, 49152) is False

    # HALO_NEMOTRON_SSD_BWD_V2 kill switch + master HALO_NEMOTRON_KERNELS switch.
    assert nemotron_ssd_bwd_v2_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_SSD_BWD_V2", "0")
    assert nemotron_ssd_bwd_v2_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_SSD_BWD_V2", "1")
    assert nemotron_ssd_bwd_v2_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_KERNELS", "0")
    assert nemotron_ssd_bwd_v2_enabled() is False

    reset_nemotron_kernel_hits()
    assert get_nemotron_kernel_hits()["ssd_bwd_v2"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("hidden", "wire_cols"), [(2688, 0), (2688, 2816), (37, 0)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_moe_permute_v2_vs_v1_parity_and_warmup(monkeypatch, hidden, wire_cols, dtype):
    device = torch.device("cuda")
    recv_n, top_k = 129, 6
    sorted_token_idx, inv_map = _make_sparse_ep8_routing(recv_n, top_k, seed=77, device=device)
    n_sorted = sorted_token_idx.numel()

    torch.manual_seed(_SEED)
    stride_cols = wire_cols if wire_cols > hidden else hidden
    tok_base = torch.randn((recv_n, stride_cols), device=device, dtype=dtype)
    grad_sorted = torch.randn((n_sorted, hidden), device=device, dtype=dtype)
    eo_base = torch.randn((n_sorted, hidden), device=device, dtype=dtype)
    w_base = torch.rand((n_sorted,), device=device, dtype=dtype)
    grad_out_base = torch.randn((recv_n, stride_cols), device=device, dtype=dtype)[:, :hidden]

    def _run(v2_flag: str):
        monkeypatch.setenv("HALO_MOE_PERMUTE_V2", v2_flag)
        monkeypatch.setenv("HALO_MOE_FUSED_WIRE_PAD", "1")
        reset_moe_permute_hits()
        tok = tok_base.clone()[:, :hidden].requires_grad_(True)
        gathered = MoEGatherPermute.apply(tok, sorted_token_idx, inv_map, wire_cols)
        (grad_tok,) = torch.autograd.grad(gathered, (tok,), grad_sorted)

        eo = eo_base.clone().requires_grad_(True)
        w = w_base.clone().requires_grad_(True)
        unperm = MoEWeightedUnpermute.apply(eo, w, sorted_token_idx, inv_map, wire_cols)
        grad_eo, grad_w = torch.autograd.grad(unperm, (eo, w), grad_out_base)

        eo_nw = eo_base.clone().requires_grad_(True)
        unperm_nw = MoEWeightedUnpermute.apply(eo_nw, w_base.clone(), sorted_token_idx, inv_map, wire_cols)
        (grad_eo_nw,) = torch.autograd.grad(unperm_nw, (eo_nw,), grad_out_base)
        return gathered, grad_tok, unperm, grad_eo, grad_w, grad_eo_nw, get_moe_permute_hits()

    g2, gt2, u2, geo2, gw2, geonw2, hits2 = _run("1")
    g1, gt1, u1, geo1, gw1, geonw1, hits1 = _run("0")

    assert hits2["v2_gather_fwd"] >= 1
    assert hits2["v2_gather_reduce"] >= 3
    assert hits2["v2_unpermute_bwd"] >= 2
    assert hits1["v2_gather_fwd"] == 0
    assert hits1["v2_gather_reduce"] == 0
    assert hits1["v2_unpermute_bwd"] == 0

    assert torch.equal(g2, g1)
    assert torch.equal(gt2, gt1)
    assert torch.equal(u2, u1)
    assert torch.equal(geo2, geo1)
    assert torch.equal(geonw2, geonw1)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert _rel_err(gw2, gw1) <= tol

    # Verify zero post-warmup recompiles on V2 kernels.
    monkeypatch.setenv("HALO_MOE_PERMUTE_V2", "1")
    warm_permute_kernels(16, hidden, top_k, device, dtype, wire_cols)
    dev_idx = torch.cuda.current_device()
    v2_kernels = (
        moe_permute._gather_reduce_v2_kernel,
        moe_permute._gather_permute_fwd_v2_kernel,
        moe_permute._weighted_unpermute_bwd_v2_kernel,
    )
    before = {k.fn.__name__: len(k.device_caches[dev_idx][0]) for k in v2_kernels}
    for n_rows in (1, 9, 65):
        s_idx, imap = _make_sparse_ep8_routing(n_rows, top_k, seed=n_rows, device=device)
        t_in = torch.randn((n_rows, stride_cols), device=device, dtype=dtype)[:, :hidden].requires_grad_(True)
        p_out = MoEGatherPermute.apply(t_in, s_idx, imap, wire_cols)
        w_in = torch.rand((s_idx.numel(),), device=device, dtype=dtype, requires_grad=True)
        u_out = MoEWeightedUnpermute.apply(p_out, w_in, s_idx, imap, wire_cols)
        g_in = torch.randn((n_rows, stride_cols), device=device, dtype=dtype)[:, :hidden]
        torch.autograd.grad(u_out, (t_in, w_in), g_in)
    after = {k.fn.__name__: len(k.device_caches[dev_idx][0]) for k in v2_kernels}
    assert after == before, f"V2 post-warmup recompiles: before={before}, after={after}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("state_size", [64, 128, 192], ids=["N64", "N128_two_k", "N192_nk3"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("packed", [False, True], ids=["single_doc", "packed_docs"])
def test_cuda_nemotron_ssd_bwd_v2_vs_v1_parity(monkeypatch, state_size, dtype, packed):
    torch.manual_seed(_SEED)
    batch, seq_len, heads, head_dim, groups = (1 if packed else 2), 135, 32, 64, 4
    d_inner = heads * head_dim
    gn = groups * state_size
    xbc_base = torch.randn(batch, seq_len, d_inner + 2 * gn, device="cuda", dtype=dtype)
    dt_base = torch.randn(batch, seq_len, heads, device="cuda", dtype=dtype) - 2.0
    A_base = -0.05 * torch.arange(1, heads + 1, device="cuda", dtype=torch.float32)
    D_base = torch.linspace(0.5, 1.5, heads, device="cuda", dtype=dtype)
    dt_bias_base = torch.linspace(-0.5, 0.5, heads, device="cuda", dtype=dtype)
    seq_idx = (
        torch.cat([torch.full((25,), 0), torch.full((42,), 1), torch.full((68,), 2)]).int().unsqueeze(0).cuda()
        if packed
        else None
    )
    dy = torch.randn(batch, seq_len, heads, head_dim, device="cuda", dtype=dtype)

    def _run_split(v2_flag: str):
        monkeypatch.setenv("HALO_NEMOTRON_SSD_BWD_V2", v2_flag)
        reset_nemotron_kernel_hits()
        xbc = xbc_base.clone().detach().requires_grad_(True)
        dt = dt_base.clone().detach().requires_grad_(True)
        A = A_base.clone().detach().requires_grad_(True)
        D = D_base.clone().detach().requires_grad_(True)
        dt_bias = dt_bias_base.clone().detach().requires_grad_(True)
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
            seq_idx=seq_idx,
        )
        grads = torch.autograd.grad(y, (xbc, dt, A, D, dt_bias), dy.to(y.dtype))
        return y, grads, get_nemotron_kernel_hits()["ssd_bwd_v2"]

    y_v2, grads_v2, hits_v2 = _run_split("1")
    y_v1, grads_v1, hits_v1 = _run_split("0")
    assert hits_v2 == 1
    assert hits_v1 == 0
    assert torch.equal(y_v2, y_v1)

    tol = 2e-5 if dtype == torch.float32 else 1.5e-2
    for name, gv2, gv1 in zip(("xBC", "dt", "A", "D", "dt_bias"), grads_v2, grads_v1, strict=True):
        assert _rel_err(gv2, gv1) <= tol, f"split_and_scan V2 vs V1 mismatch for {name}: {_rel_err(gv2, gv1)}"

    # Also verify nemotron_ssd_chunk_scan directly with N=128.
    if state_size == 128:
        x_base, B_base, C_base = torch.split(xbc_base, (d_inner, gn, gn), dim=-1)
        x_base = x_base.view(batch, seq_len, heads, head_dim)
        B_base = B_base.view(batch, seq_len, groups, state_size)
        C_base = C_base.view(batch, seq_len, groups, state_size)

        def _run_scan(v2_flag: str):
            monkeypatch.setenv("HALO_NEMOTRON_SSD_BWD_V2", v2_flag)
            tensors = tuple(
                t.clone().detach().requires_grad_(True)
                for t in (x_base, dt_base, A_base, B_base, C_base, D_base, dt_bias_base)
            )
            x, dt, A, B, C, D, dt_bias = tensors
            y = nemotron_ssd_chunk_scan(
                x, dt, A, B, C, D, dt_bias, None, True, (0.0, float("inf")), False, seq_idx=seq_idx
            )
            return torch.autograd.grad(y, tensors, dy.to(y.dtype))

        g_scan_v2 = _run_scan("1")
        g_scan_v1 = _run_scan("0")
        for name, gv2, gv1 in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), g_scan_v2, g_scan_v1, strict=True):
            assert _rel_err(gv2, gv1) <= tol, f"chunk_scan V2 vs V1 mismatch for {name}: {_rel_err(gv2, gv1)}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
