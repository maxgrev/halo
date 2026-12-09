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

import halo.distributed.expert_parallel.moe_layer.layer as layer_module
from halo.distributed.expert_parallel.moe_layer.layer import (
    _NULL_CONTEXT,
    EPMoELayerBase,
    _profile_span,
)
from halo.kernels.histogram import accumulate_bincount
from halo.kernels.nemotron_router import (
    nemotron_fused_route,
)
from halo.kernels.nemotron_ssd import (
    nemotron_ssd_split_and_scan,
)

_SEED = 2026


def _rel_err(actual: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.detach().float().abs().max().clamp_min(1e-8)
    return float((actual.detach().float() - ref.detach().float()).abs().max() / denom)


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
        xbc_ref,
        dt_ref,
        -torch.exp(alog_ref.float()),
        d_ref,
        dtb_ref,
        heads=H,
        head_dim=P,
        groups=G,
        state_size=N,
        a_is_log=False,
    )
    y_ref.backward(dy)

    xbc_got = xbc0.clone().requires_grad_(True)
    dt_got = dt0.clone().requires_grad_(True)
    alog_got = a_log0.clone().requires_grad_(True)
    d_got = d0.clone().requires_grad_(True)
    dtb_got = dtb0.clone().requires_grad_(True)
    y_got = nemotron_ssd_split_and_scan(
        xbc_got,
        dt_got,
        alog_got,
        d_got,
        dtb_got,
        heads=H,
        head_dim=P,
        groups=G,
        state_size=N,
        a_is_log=True,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
