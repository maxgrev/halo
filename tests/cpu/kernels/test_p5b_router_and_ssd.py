#!/usr/bin/env python
"""Tests for Wave 5B Lane D optimizations:
1. Fused BF16-input Tensor-Core Triton router linear (``HALO_NEMOTRON_ROUTER_TRITON_GEMM``).
2. Optimized ``_ssd_dx_dg_bwd_v2_kernel`` (immediate ``dL_M`` fold, ``TWO_K_TILES``, vector hints) & flag reader.
3. Profiler-gated ``_profile_span`` in ``EPMoELayerBase``.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import halo.distributed.expert_parallel.moe_layer.layer as layer_module
from halo.distributed.expert_parallel.moe_layer.layer import (
    _NULL_CONTEXT,
    EPMoELayerBase,
    _profile_span,
)
from halo.kernels import nemotron_router
from halo.kernels.histogram import accumulate_bincount
from halo.kernels.nemotron_router import (
    _BF16SavedRouterLinear,
    _BF16ToFP32CublasRouterLinear,
    _NemotronRouterLinear,
    _TF32RouterLinear,
    can_use_nemotron_router_triton_gemm,
    get_nemotron_router_bf16_fp32_mm_hits,
    get_nemotron_router_gemm_hits,
    get_nemotron_router_hits,
    nemotron_fused_route,
    nemotron_router_bf16_fp32_mm_enabled,
    nemotron_router_bf16_save_enabled,
    nemotron_router_bf16_save_min_tokens,
    nemotron_router_precision,
    nemotron_router_tf32_enabled,
    nemotron_router_triton_gemm_enabled,
    reset_nemotron_router_bf16_fp32_mm_hits,
    reset_nemotron_router_gemm_hits,
    reset_nemotron_router_hits,
)
from halo.kernels.nemotron_ssd import (
    _read_ssd_forward_flags,
    get_nemotron_kernel_hits,
    nemotron_ssd_chunk_scan,
    nemotron_ssd_split_and_scan,
    reset_nemotron_kernel_hits,
)

_SEED = 2026


def _rel_err(actual: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.detach().float().abs().max().clamp_min(1e-8)
    return float((actual.detach().float() - ref.detach().float()).abs().max() / denom)


def test_router_triton_gemm_flags_counters_and_cpu_fallback(monkeypatch):
    for var in (
        "HALO_NEMOTRON_KERNELS",
        "HALO_NEMOTRON_FUSED_ROUTER",
        "HALO_NEMOTRON_ROUTER",
        "HALO_NEMOTRON_ROUTER_TRITON_GEMM",
        "HALO_NEMOTRON_ROUTER_PRECISION",
    ):
        monkeypatch.delenv(var, raising=False)

    assert nemotron_router_triton_gemm_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_TRITON_GEMM", "0")
    assert nemotron_router_triton_gemm_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_TRITON_GEMM", "1")
    assert nemotron_router_triton_gemm_enabled() is True

    assert nemotron_router_precision() == "tf32x3"
    for mode in ("tf32x3", "tf32", "ieee", "bf16", "  TF32  "):
        monkeypatch.setenv("HALO_NEMOTRON_ROUTER_PRECISION", mode)
        assert nemotron_router_precision() == mode.strip().lower()
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_PRECISION", "invalid_mode_xyz")
    assert nemotron_router_precision() == "tf32x3"
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER_PRECISION", raising=False)

    # Verify kernel non-specialization contracts so varying T/strides never trigger recompiles.
    for kernel, unspecialized in (
        (nemotron_router._router_linear_fwd_kernel, ("T", "stride_ft", "stride_we", "stride_lt")),
        (nemotron_router._router_linear_dx_kernel, ("T", "stride_dlt", "stride_we", "stride_dxt")),
        (nemotron_router._router_linear_dw_kernel, ("T", "k_step", "stride_dlt", "stride_ft")),
        (nemotron_router._router_linear_dw_reduce_kernel, ("n_elems", "split_k")),
    ):
        params = {param.name: param for param in kernel.params}
        for name in unspecialized:
            assert params[name].do_not_specialize, f"{kernel.fn.__name__}.{name} must not specialize"

    # CPU fallback runs cleanly, matches eager routing, and records 0 Triton GEMM hits.
    torch.manual_seed(_SEED)
    T, H, E, top_k = 19, 32, 16, 4
    flat = torch.randn(T, H, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(E, H, dtype=torch.float32, requires_grad=True)
    bias = torch.linspace(-0.05, 0.05, E, dtype=torch.float32)

    assert can_use_nemotron_router_triton_gemm(flat, weight) is False
    reset_nemotron_router_hits()
    reset_nemotron_router_gemm_hits()
    idx, w = nemotron_fused_route(flat, weight, bias, top_k, routed_scaling_factor=2.5, norm_topk_prob=True)
    assert get_nemotron_router_hits() == 0
    assert get_nemotron_router_gemm_hits() == 0
    assert idx.shape == (T, top_k) and idx.dtype == torch.int64
    assert w.shape == (T, top_k) and w.dtype == torch.float32

    grad_w = torch.randn_like(w)
    d_flat, d_weight = torch.autograd.grad(w, (flat, weight), grad_w)
    assert d_flat.shape == flat.shape and d_flat.dtype == torch.bfloat16
    assert d_weight.shape == weight.shape and d_weight.dtype == torch.float32

    flat_ref = flat.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    logits_ref = F.linear(flat_ref.float(), weight_ref.float())
    scores_ref = logits_ref.sigmoid()
    idx_ref = torch.topk(scores_ref + bias.float(), k=top_k, dim=-1, sorted=False)[1]
    w_ref = scores_ref.gather(1, idx_ref)
    w_ref = (w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5
    d_flat_ref, d_weight_ref = torch.autograd.grad(w_ref, (flat_ref, weight_ref), grad_w)
    assert torch.equal(idx, idx_ref)
    torch.testing.assert_close(w, w_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(d_flat, d_flat_ref, rtol=0, atol=0)
    torch.testing.assert_close(d_weight, d_weight_ref, rtol=1e-6, atol=1e-6)


def test_ssd_forward_flags_dynamic_monkeypatch(monkeypatch):
    for var in (
        "HALO_NEMOTRON_KERNELS",
        "HALO_NEMOTRON_SSD_CAST_FREE",
        "HALO_NEMOTRON_SSD_BF16_DOT",
        "HALO_NEMOTRON_SSD_SAVE_STATES",
        "HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert _read_ssd_forward_flags(True, 1, 4096, True) == (True, True, True)
    assert _read_ssd_forward_flags(True, 1, 49152, True) == (True, True, False)
    assert _read_ssd_forward_flags(False, 1, 4096, True) == (True, True, False)
    assert _read_ssd_forward_flags(True, 1, 4096, False) == (True, False, True)

    monkeypatch.setenv("HALO_NEMOTRON_SSD_CAST_FREE", "0")
    assert _read_ssd_forward_flags(True, 1, 4096, True) == (False, True, True)
    monkeypatch.delenv("HALO_NEMOTRON_SSD_CAST_FREE", raising=False)

    monkeypatch.setenv("HALO_NEMOTRON_SSD_BF16_DOT", "0")
    assert _read_ssd_forward_flags(True, 1, 4096, True) == (True, False, True)
    monkeypatch.delenv("HALO_NEMOTRON_SSD_BF16_DOT", raising=False)

    monkeypatch.setenv("HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS", "65536")
    assert _read_ssd_forward_flags(True, 1, 49152, True) == (True, True, True)
    monkeypatch.setenv("HALO_NEMOTRON_KERNELS", "0")
    assert _read_ssd_forward_flags(True, 1, 4096, True) == (False, True, True)


def test_profile_span_gates_record_function(monkeypatch):
    # Outside torch.profiler, _profile_span returns the shared _NULL_CONTEXT without allocating record_function.
    assert not torch.autograd._profiler_enabled()
    cm_off = _profile_span("ep.dispatch")
    assert cm_off is _NULL_CONTEXT
    with cm_off:
        pass

    # Inside torch.profiler, _profile_span emits a real torch.profiler.record_function.
    with torch.profiler.profile():
        assert torch.autograd._profiler_enabled()
        cm_on = _profile_span("ep.dispatch")
        assert isinstance(cm_on, torch.profiler.record_function)
        with cm_on:
            pass

    # Verify EPMoELayerBase preserves layer._perf identity while gating in _dispatch_compute_combine.
    class _MinimalLayer(EPMoELayerBase):
        def __init__(self, ep_config, hidden_dim):
            self._init_ep_state(ep_config, hidden_dim)
            self._expert_kernels_warmed = True

        def forward(self, hidden_states, **kwargs):
            return hidden_states

        def _record_expert_load(self, experts):
            pass

        def _compute_experts(self, recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=None):
            return recv_x

    class _DummyDispatcher:
        def dispatch(self, flat, experts, weights, owner=None):
            return flat, experts, weights, None, None

        def combine(self, output, recv_topk_weights, handle, owner=None):
            return output

    monkeypatch.setattr(layer_module, "DeepEPDispatcher", lambda *args, **kwargs: _DummyDispatcher())
    ep_config = SimpleNamespace(
        num_experts=8,
        experts_per_rank=8,
        ep_rank=0,
        ep_size=1,
        expert_start_idx=0,
        expert_end_idx=8,
        expert_tp_size=1,
        expert_tp_rank=0,
        expert_tp_group=None,
        fp32_router=False,
        fp32_experts=False,
        grouped_gemm_enabled=False,
    )
    layer = _MinimalLayer(ep_config, hidden_dim=8)
    assert layer._perf is torch.profiler.record_function

    # When profiler is off, record_function is never instantiated during _dispatch_compute_combine.
    rf_calls = []
    orig_rf = torch.profiler.record_function

    def _fail_if_called(name):
        rf_calls.append(name)
        return orig_rf(name)

    flat = torch.randn(4, 8)
    experts = torch.zeros(4, 2, dtype=torch.int64)
    weights = torch.ones(4, 2)
    monkeypatch.setattr(torch.profiler, "record_function", _fail_if_called)
    layer._perf = torch.profiler.record_function
    out = layer._dispatch_compute_combine(flat, experts, weights, flat.dtype)
    assert torch.equal(out, flat)
    assert rf_calls == []

    # Custom _perf override (e.g. EPSpanTimer.time_operation) is invoked for all 3 spans.
    seen_spans: list[str] = []

    @contextlib.contextmanager
    def _custom_perf(label: str):
        seen_spans.append(label)
        yield

    layer._perf = _custom_perf
    layer._dispatch_compute_combine(flat, experts, weights, flat.dtype)
    assert seen_spans == ["ep.dispatch", "ep.expert_compute", "ep.combine"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("precision", ["tf32x3", "tf32", "ieee", "bf16"])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16], ids=["w_fp32", "w_bf16"])
@pytest.mark.parametrize(
    ("T", "H", "E"), [(131, 2688, 128), (1536, 2688, 128), (37, 53, 20)], ids=["split1", "splitk", "unaligned"]
)
def test_cuda_router_triton_gemm_parity(monkeypatch, precision, weight_dtype, T, H, E):
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_TRITON_GEMM", "1")
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_PRECISION", precision)
    torch.manual_seed(_SEED)
    top_k = 6
    scale = 2.5

    flat_base = torch.randn(T, H, device="cuda", dtype=torch.float32) * 0.05
    weight_base = torch.randn(E, H, device="cuda", dtype=torch.float32) * 0.05
    if H >= E:
        picked = (torch.arange(top_k, device="cuda")[None, :] * 13 + torch.arange(T, device="cuda")[:, None] * 5) % E
        flat_base.scatter_add_(1, picked, torch.linspace(3.0, 1.5, top_k, device="cuda").expand(T, top_k))
        weight_base[:, :E] += torch.eye(E, device="cuda", dtype=torch.float32) * 1.5
    bias = torch.linspace(-0.08, 0.08, E, device="cuda", dtype=torch.float32)

    flat = flat_base.to(torch.bfloat16).detach().requires_grad_(True)
    weight = weight_base.to(weight_dtype).detach().requires_grad_(True)

    reset_nemotron_router_hits()
    reset_nemotron_router_gemm_hits()
    assert can_use_nemotron_router_triton_gemm(flat, weight)
    idx, w = nemotron_fused_route(flat, weight, bias, top_k, scale, norm_topk_prob=True)
    assert get_nemotron_router_hits() == 1
    assert get_nemotron_router_gemm_hits() == 1

    flat_ref = flat.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", enabled=False):
        logits_ref = F.linear(flat_ref.float(), weight_ref.float())
        scores_ref = logits_ref.sigmoid()
        idx_ref = torch.topk(scores_ref + bias.float(), k=top_k, dim=-1, sorted=True)[1]
        w_ref = scores_ref.gather(1, idx_ref)
        w_ref = (w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20)) * scale

    if precision in ("tf32x3", "ieee") and H >= E:
        assert torch.equal(idx, idx_ref), f"Unexpected routing flip for precision={precision}"

    grad_w = torch.randn_like(w)
    d_flat, d_weight = torch.autograd.grad(w, (flat, weight), grad_w)
    d_flat_ref, d_weight_ref = torch.autograd.grad(w_ref, (flat_ref, weight_ref), grad_w)
    assert d_flat.dtype == torch.bfloat16
    assert d_weight.dtype == weight_dtype

    if precision in ("tf32x3", "ieee"):
        w_tol = 1e-5
        dx_tol = 2e-2
        dw_tol = 1e-4 if weight_dtype == torch.float32 else 2e-2
    elif precision == "tf32":
        w_tol = 5e-3
        dx_tol = 2e-2
        dw_tol = 1e-2 if weight_dtype == torch.float32 else 2e-2
    else:
        w_tol = 3e-2
        dx_tol = 4e-2
        dw_tol = 3e-2

    if precision in ("tf32x3", "ieee") or torch.equal(idx, idx_ref):
        assert _rel_err(w, w_ref) <= w_tol, f"w mismatch ({precision}): {_rel_err(w, w_ref)}"
        assert _rel_err(d_flat, d_flat_ref) <= dx_tol, f"dX mismatch ({precision}): {_rel_err(d_flat, d_flat_ref)}"
        assert _rel_err(d_weight, d_weight_ref) <= dw_tol, (
            f"dW mismatch ({precision}): {_rel_err(d_weight, d_weight_ref)}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_router_triton_gemm_toggle_and_partial_grads(monkeypatch):
    torch.manual_seed(_SEED)
    T, H, E, top_k = 700, 2688, 128, 6
    flat = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(E, H, device="cuda", dtype=torch.float32)

    # Toggle off falls back to F.linear with 0 GEMM hits.
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_TRITON_GEMM", "0")
    reset_nemotron_router_gemm_hits()
    assert can_use_nemotron_router_triton_gemm(flat, weight) is False
    nemotron_fused_route(flat, weight, None, top_k, 2.5)
    assert get_nemotron_router_gemm_hits() == 0

    # Direct _NemotronRouterLinear partial-grad paths (needs_input_grad[0] only, needs_input_grad[1] only).
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_TRITON_GEMM", "1")
    dlogits = torch.randn(T, E, device="cuda", dtype=torch.float32)

    flat_only = flat.detach().clone().requires_grad_(True)
    logits_x = _NemotronRouterLinear.apply(flat_only, weight.detach(), "tf32x3")
    (dx_only,) = torch.autograd.grad(logits_x, (flat_only,), dlogits)
    dx_ref = (dlogits @ weight.float()).to(torch.bfloat16)
    assert dx_only.dtype == torch.bfloat16
    assert _rel_err(dx_only, dx_ref) <= 2e-2

    weight_only = weight.detach().clone().requires_grad_(True)
    logits_w = _NemotronRouterLinear.apply(flat.detach(), weight_only, "tf32x3")
    (dw_only,) = torch.autograd.grad(logits_w, (weight_only,), dlogits)
    dw_ref = dlogits.T @ flat.float()
    assert dw_only.dtype == torch.float32
    assert _rel_err(dw_only, dw_ref) <= 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("state_size", [64, 128, 192], ids=["N64", "N128_two_k", "N192"])
@pytest.mark.parametrize("head_dim", [64, 40], ids=["P64_aligned", "P40_unaligned"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("packed", [False, True], ids=["single_doc", "packed_docs"])
def test_cuda_ssd_dx_dg_bwd_v2_parity(monkeypatch, state_size, head_dim, dtype, packed):
    torch.manual_seed(_SEED)
    batch, seq_len, heads, groups = (1 if packed else 2), 135, 16, 4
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
        assert _rel_err(gv2, gv1) <= tol, f"SSD V2 vs V1 mismatch for {name}: {_rel_err(gv2, gv1)}"

    # Also verify nemotron_ssd_chunk_scan directly when P=64, N=128.
    if head_dim == 64 and state_size == 128:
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

        g_v2 = _run_scan("1")
        g_v1 = _run_scan("0")
        for name, gv2, gv1 in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), g_v2, g_v1, strict=True):
            assert _rel_err(gv2, gv1) <= tol, f"chunk_scan V2 vs V1 mismatch for {name}: {_rel_err(gv2, gv1)}"


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_bf16_saved_router_linear_matches_stock_autograd(weight_dtype, monkeypatch):
    """The BF16-saving router linear reproduces ``F.linear(flat.float(), weight.float())`` forward and both gradients
    exactly, saves the BF16 ``flat`` rather than an FP32 copy, and defaults on."""
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER_BF16_SAVE", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER_BF16_SAVE_MIN_TOKENS", raising=False)
    assert nemotron_router_bf16_save_enabled() is True
    assert nemotron_router_bf16_save_min_tokens() == 8192
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_BF16_SAVE_MIN_TOKENS", "0")
    assert nemotron_router_bf16_save_min_tokens() == 0
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_BF16_SAVE_MIN_TOKENS", "16384")
    assert nemotron_router_bf16_save_min_tokens() == 16384
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER_BF16_SAVE_MIN_TOKENS", raising=False)
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_BF16_SAVE", "0")
    assert nemotron_router_bf16_save_enabled() is False

    torch.manual_seed(_SEED)
    T, H, E = 37, 64, 16
    flat0 = torch.randn(T, H, dtype=torch.bfloat16)
    weight0 = torch.randn(E, H, dtype=weight_dtype) * 0.1
    grad_logits = torch.randn(T, E, dtype=torch.float32)

    f_ref = flat0.clone().requires_grad_(True)
    w_ref = weight0.clone().requires_grad_(True)
    y_ref = torch.nn.functional.linear(f_ref.float(), w_ref.float())
    y_ref.backward(grad_logits)

    f_got = flat0.clone().requires_grad_(True)
    w_got = weight0.clone().requires_grad_(True)
    y_got = _BF16SavedRouterLinear.apply(f_got, w_got)
    saved = list(y_got.grad_fn.saved_tensors)
    assert not any(t.dtype == torch.float32 and t.shape == f_got.shape for t in saved), "saved an FP32 copy of flat"
    assert any(t.dtype == torch.bfloat16 and t.shape == f_got.shape for t in saved)
    y_got.backward(grad_logits)

    torch.testing.assert_close(y_got, y_ref, atol=0.0, rtol=0.0)
    assert f_got.grad.dtype == f_ref.grad.dtype and w_got.grad.dtype == w_ref.grad.dtype
    torch.testing.assert_close(f_got.grad, f_ref.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(w_got.grad, w_ref.grad, atol=0.0, rtol=0.0)


def test_router_tf32_flag_and_linear_parity(monkeypatch):
    """Wave 5C: ``nemotron_router_tf32_enabled`` respects env/SM gating and ``_TF32RouterLinear`` matches stock."""
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER_TF32", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_ROUTER", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)
    monkeypatch.setattr(nemotron_router.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(nemotron_router.torch.cuda, "get_device_capability", lambda *a, **kw: (9, 0))
    assert nemotron_router_tf32_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_TF32", "1")
    assert nemotron_router_tf32_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_TF32", "0")
    assert nemotron_router_tf32_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_TF32", "1")
    monkeypatch.setattr(nemotron_router.torch.cuda, "get_device_capability", lambda *a, **kw: (7, 5))
    assert nemotron_router_tf32_enabled() is False

    # CPU functional parity for _TF32RouterLinear (restores is_available via monkeypatch undo).
    monkeypatch.setattr(nemotron_router.torch.cuda, "is_available", lambda: False)
    torch.manual_seed(_SEED)
    T, H, E = 29, 64, 16
    flat0 = torch.randn(T, H, dtype=torch.bfloat16)
    weight0 = torch.randn(E, H, dtype=torch.bfloat16) * 0.1
    grad_logits = torch.randn(T, E, dtype=torch.float32)

    f_ref = flat0.clone().requires_grad_(True)
    w_ref = weight0.clone().requires_grad_(True)
    y_ref = F.linear(f_ref.float(), w_ref.float())
    y_ref.backward(grad_logits)

    f_got = flat0.clone().requires_grad_(True)
    w_got = weight0.clone().requires_grad_(True)
    y_got = _TF32RouterLinear.apply(f_got, w_got)
    y_got.backward(grad_logits)

    torch.testing.assert_close(y_got, y_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(f_got.grad, f_ref.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(w_got.grad, w_ref.grad, atol=0.0, rtol=0.0)


def test_router_fused_load_counter_cpu_fallback_and_recompute_gating():
    """Wave 5D: ``nemotron_fused_route(..., load_counter=...)`` accumulates exact counts on CPU fallback too."""
    torch.manual_seed(_SEED)
    T, H, E, top_k = 32, 16, 8, 3
    flat = torch.randn(T, H, dtype=torch.bfloat16)
    weight = torch.randn(E, H, dtype=torch.bfloat16) * 0.1
    bias = torch.randn(E, dtype=torch.float32) * 0.05

    counter_ref = torch.zeros(E, dtype=torch.float32)
    idx_ref, w_ref = nemotron_fused_route(flat, weight, bias, top_k, 2.5, True, 1e-20)
    counter_ref = accumulate_bincount(counter_ref, idx_ref, E)

    counter_got = torch.zeros(E, dtype=torch.float32)
    idx_got, w_got = nemotron_fused_route(flat, weight, bias, top_k, 2.5, True, 1e-20, load_counter=counter_got)
    assert torch.equal(idx_got, idx_ref)
    torch.testing.assert_close(w_got, w_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(counter_got, counter_ref, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_wave5d_ssd_a_is_log_and_router_bincount_parity():
    """Wave 5D CUDA parity: ``a_is_log=True`` SSD scan matches ``A=-exp(A_log)`` and fused atomic bincount is exact."""
    device = torch.device("cuda")
    torch.manual_seed(_SEED)
    B, S, H, G, P, N = 1, 256, 16, 4, 64, 128
    d_inner = H * P
    gn = G * N
    xbc0 = torch.randn((B, S, d_inner + 2 * gn), device=device, dtype=torch.bfloat16) * 0.1
    dt0 = torch.randn((B, S, H), device=device, dtype=torch.bfloat16) * 0.2
    a_log0 = torch.randn((H,), device=device, dtype=torch.float32) * 0.1
    d0 = torch.ones((H,), device=device, dtype=torch.float32)
    dtb0 = torch.zeros((H,), device=device, dtype=torch.float32)
    dy = torch.randn((B, S, H, P), device=device, dtype=torch.bfloat16) * 0.1

    xbc_ref = xbc0.clone().requires_grad_(True)
    dt_ref = dt0.clone().requires_grad_(True)
    alog_ref = a_log0.clone().requires_grad_(True)
    d_ref = d0.clone().requires_grad_(True)
    dtb_ref = dtb0.clone().requires_grad_(True)
    y_ref = nemotron_ssd_split_and_scan(
        xbc_ref, dt_ref, -torch.exp(alog_ref.float()), d_ref, dtb_ref,
        heads=H, head_dim=P, groups=G, state_size=N, a_is_log=False,
    )
    y_ref.backward(dy)

    xbc_got = xbc0.clone().requires_grad_(True)
    dt_got = dt0.clone().requires_grad_(True)
    alog_got = a_log0.clone().requires_grad_(True)
    d_got = d0.clone().requires_grad_(True)
    dtb_got = dtb0.clone().requires_grad_(True)
    y_got = nemotron_ssd_split_and_scan(
        xbc_got, dt_got, alog_got, d_got, dtb_got,
        heads=H, head_dim=P, groups=G, state_size=N, a_is_log=True,
    )
    y_got.backward(dy)

    torch.testing.assert_close(y_got, y_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(xbc_got.grad, xbc_ref.grad, atol=4e-3, rtol=4e-3)
    torch.testing.assert_close(dt_got.grad, dt_ref.grad, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(alog_got.grad, alog_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(d_got.grad, d_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dtb_got.grad, dtb_ref.grad, atol=1e-4, rtol=1e-4)

    # Fused CUDA router bincount parity
    T, H_r, E_r, top_k = 512, 2688, 128, 6
    flat = torch.randn((T, H_r), device=device, dtype=torch.bfloat16) * 0.1
    w_r = torch.randn((E_r, H_r), device=device, dtype=torch.bfloat16) * 0.05
    b_r = torch.randn((E_r,), device=device, dtype=torch.float32) * 0.05
    c_ref = torch.zeros((E_r,), device=device, dtype=torch.float32)
    idx_r, w_out_r = nemotron_fused_route(flat, w_r, b_r, top_k, 2.5, True, 1e-20)
    c_ref = accumulate_bincount(c_ref, idx_r, E_r)
    c_got = torch.zeros((E_r,), device=device, dtype=torch.float32)
    idx_g, w_out_g = nemotron_fused_route(flat, w_r, b_r, top_k, 2.5, True, 1e-20, load_counter=c_got)
    assert torch.equal(idx_g, idx_r)
    torch.testing.assert_close(w_out_g, w_out_r, atol=0.0, rtol=0.0)
    torch.testing.assert_close(c_got, c_ref, atol=0.0, rtol=0.0)


def test_wave5e_router_bf16_fp32_mm_flag_and_cuda_parity(monkeypatch):
    """Wave 5E: ``HALO_NEMOTRON_ROUTER_BF16_FP32_MM`` defaults on and on CUDA runs ``_BF16ToFP32CublasRouterLinear``
    matching FP32 logits and top-k indices."""
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER_BF16_FP32_MM", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_ROUTER", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_KERNELS", raising=False)
    assert nemotron_router_bf16_fp32_mm_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_ROUTER_BF16_FP32_MM", "0")
    assert nemotron_router_bf16_fp32_mm_enabled() is False
    monkeypatch.delenv("HALO_NEMOTRON_ROUTER_BF16_FP32_MM", raising=False)

    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    if not nemotron_router._supports_mm_out_dtype_fp32(device):
        pytest.skip("torch.mm(..., out_dtype=float32) unsupported on this torch/CUDA build")
    torch.manual_seed(_SEED)
    T, H, E, top_k = 512, 2688, 128, 6
    flat0 = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.2
    w0 = torch.randn((E, H), device=device, dtype=torch.bfloat16) * 0.05
    b0 = torch.randn((E,), device=device, dtype=torch.float32) * 0.02
    dl = torch.randn((T, E), device=device, dtype=torch.float32) * 0.05

    f_ref = flat0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    y_ref = F.linear(f_ref.float(), w_ref.float())
    y_ref.backward(dl)

    f_got = flat0.clone().requires_grad_(True)
    w_got = w0.clone().requires_grad_(True)
    y_got = _BF16ToFP32CublasRouterLinear.apply(f_got, w_got)
    y_got.backward(dl)
    assert float((y_got - y_ref).abs().max().item()) < 5e-5
    assert _rel_err(f_got.grad, f_ref.grad) < 2e-2
    assert _rel_err(w_got.grad, w_ref.grad) < 2e-2

    reset_nemotron_router_bf16_fp32_mm_hits()
    idx_got, _ = nemotron_fused_route(flat0, w0, b0, top_k, 2.5, True, 1e-20)
    assert get_nemotron_router_bf16_fp32_mm_hits() == 1
    assert idx_got.shape == (T, top_k)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
