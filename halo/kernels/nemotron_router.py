"""Fused router for Nemotron-H MoE (cuBLAS FP32 GEMM + Triton sigmoid/biased-top-k/renormalization).

Uses cuBLAS FP32 ``F.linear`` for the router projection (faster than a custom Triton GEMM for narrow ``E=128``
outputs on H200) and fuses the post-GEMM routing epilogue (sigmoid + selection-only bias + top-k + unbiased
weight renormalization + scaling) and its analytical backward into single-launch Triton kernels.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.distributed.tensor import DTensor

from halo.env import env_flag

_ROUTER_HITS = 0


def nemotron_router_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_NEMOTRON_FUSED_ROUTER", env_flag("HALO_NEMOTRON_ROUTER", True)) and env_flag(
        "HALO_NEMOTRON_KERNELS", True
    )


def nemotron_fused_router_enabled() -> bool:
    """Backwards-compatible alias for ``nemotron_router_enabled()``."""
    return nemotron_router_enabled()


def get_nemotron_router_hits() -> int:
    return _ROUTER_HITS


def reset_nemotron_router_hits() -> None:
    global _ROUTER_HITS
    _ROUTER_HITS = 0


def can_use_nemotron_router(flat: torch.Tensor, weight: torch.Tensor, top_k: int) -> bool:
    """True when the fused Nemotron router kernel supports these inputs and is enabled."""
    if not (flat.is_cuda and weight.is_cuda and nemotron_router_enabled()):
        return False
    if isinstance(flat, DTensor) or isinstance(weight, DTensor):
        return False
    if flat.ndim != 2 or weight.ndim != 2 or flat.shape[1] != weight.shape[1]:
        return False
    num_experts = weight.shape[0]
    return 1 <= num_experts <= 256 and 1 <= top_k <= min(16, num_experts)


@triton.jit(do_not_specialize=["T"])
def _sigmoid_biased_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    topk_w_ptr,
    raw_scores_ptr,
    denom_ptr,
    T,
    E,
    stride_lt,
    stride_le,
    stride_be,
    stride_it,
    stride_wt,
    stride_st,
    routed_scaling_factor,
    eps,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E
    logits = tl.load(logits_ptr + row * stride_lt + offs_e * stride_le, mask=mask_e, other=0.0).to(tl.float32)
    scores = tl.sigmoid(logits)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_e * stride_be, mask=mask_e, other=0.0).to(tl.float32)
        sel = scores + bias
    else:
        sel = scores
    sel = tl.where(mask_e, sel, float("-inf"))

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < TOP_K
    out_idx = tl.zeros((BLOCK_K,), dtype=tl.int64)
    out_w = tl.zeros((BLOCK_K,), dtype=tl.float32)

    for k in tl.static_range(TOP_K):
        idx = tl.argmax(sel, axis=0)
        w = tl.sum(tl.where(offs_e == idx, scores, 0.0), axis=0)
        out_idx = tl.where(offs_k == k, idx.to(tl.int64), out_idx)
        out_w = tl.where(offs_k == k, w, out_w)
        sel = tl.where(offs_e == idx, float("-inf"), sel)

    tl.store(raw_scores_ptr + row * stride_st + offs_k, out_w, mask=mask_k)

    if NORM_TOPK_PROB:
        denom = tl.sum(out_w, axis=0) + eps
        tl.store(denom_ptr + row, denom)
        out_w = out_w / denom
    out_w = out_w * routed_scaling_factor

    tl.store(topk_idx_ptr + row * stride_it + offs_k, out_idx, mask=mask_k)
    tl.store(topk_w_ptr + row * stride_wt + offs_k, out_w, mask=mask_k)


@triton.jit(do_not_specialize=["T"])
def _sigmoid_biased_topk_bwd_kernel(
    topk_idx_ptr,
    raw_scores_ptr,
    denom_ptr,
    grad_w_ptr,
    grad_logits_ptr,
    T,
    E,
    stride_it,
    stride_ik,
    stride_st,
    stride_sk,
    stride_gwt,
    stride_gwk,
    stride_dlt,
    stride_dle,
    routed_scaling_factor,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if NORM_TOPK_PROB:
        offs_k = tl.arange(0, BLOCK_K)
        mask_k = offs_k < TOP_K
        s_vec = tl.load(raw_scores_ptr + row * stride_st + offs_k * stride_sk, mask=mask_k, other=0.0).to(tl.float32)
        gw_vec = tl.load(grad_w_ptr + row * stride_gwt + offs_k * stride_gwk, mask=mask_k, other=0.0).to(tl.float32)
        denom = tl.load(denom_ptr + row).to(tl.float32)
        dot = tl.sum(tl.where(mask_k, gw_vec * routed_scaling_factor * s_vec, 0.0), axis=0)
    else:
        denom = 1.0
        dot = 0.0

    offs_e = tl.arange(0, BLOCK_E).to(tl.int64)
    mask_e = offs_e < E
    grad_row = tl.zeros((BLOCK_E,), dtype=tl.float32)

    for k in tl.static_range(TOP_K):
        idx_k = tl.load(topk_idx_ptr + row * stride_it + k * stride_ik).to(tl.int64)
        s_k = tl.load(raw_scores_ptr + row * stride_st + k * stride_sk).to(tl.float32)
        g_k = tl.load(grad_w_ptr + row * stride_gwt + k * stride_gwk).to(tl.float32) * routed_scaling_factor
        d_score_k = (g_k - dot / denom) / denom if NORM_TOPK_PROB else g_k
        d_logit_k = d_score_k * s_k * (1.0 - s_k)
        grad_row += tl.where(offs_e == idx_k, d_logit_k, 0.0)

    tl.store(grad_logits_ptr + row * stride_dlt + offs_e * stride_dle, grad_row, mask=mask_e)


class _FusedSigmoidBiasedTopK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, E = logits.shape
        topk_indices = torch.empty((T, top_k), device=logits.device, dtype=torch.int64)
        topk_weights = torch.empty((T, top_k), device=logits.device, dtype=torch.float32)
        raw_topk_scores = torch.empty((T, top_k), device=logits.device, dtype=torch.float32)
        denom = torch.empty((T,), device=logits.device, dtype=torch.float32) if norm_topk_prob else None

        if T > 0:
            bias_1d = None
            if bias is not None:
                bias_1d = bias.reshape(-1)
                if bias_1d.shape[0] != E:
                    raise ValueError(f"Expected router bias length {E}, got {bias_1d.shape[0]}")
                if bias_1d.device != logits.device:
                    bias_1d = bias_1d.to(logits.device)

            block_e = max(16, triton.next_power_of_2(E))
            block_k = max(8, triton.next_power_of_2(top_k))
            _sigmoid_biased_topk_fwd_kernel[(T,)](
                logits,
                bias_1d if bias_1d is not None else logits,
                topk_indices,
                topk_weights,
                raw_topk_scores,
                denom if denom is not None else topk_weights,
                T,
                E,
                logits.stride(0),
                logits.stride(1),
                bias_1d.stride(0) if bias_1d is not None else 0,
                topk_indices.stride(0),
                topk_weights.stride(0),
                raw_topk_scores.stride(0),
                float(routed_scaling_factor),
                float(eps),
                BLOCK_E=block_e,
                BLOCK_K=block_k,
                TOP_K=top_k,
                HAS_BIAS=bias_1d is not None,
                NORM_TOPK_PROB=bool(norm_topk_prob),
                num_warps=4,
            )

        ctx.mark_non_differentiable(topk_indices)
        ctx.save_for_backward(topk_indices, raw_topk_scores, denom)
        ctx.num_experts = E
        ctx.logits_dtype = logits.dtype
        ctx.top_k = top_k
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.norm_topk_prob = bool(norm_topk_prob)
        return topk_indices, topk_weights

    @staticmethod
    def backward(ctx, grad_topk_indices: torch.Tensor | None, grad_topk_weights: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None

        topk_indices, raw_topk_scores, denom = ctx.saved_tensors
        T = topk_indices.shape[0]
        E = ctx.num_experts

        if T == 0 or grad_topk_weights is None:
            grad_logits = torch.zeros((T, E), device=topk_indices.device, dtype=ctx.logits_dtype)
            return grad_logits, None, None, None, None, None

        grad_logits = torch.empty((T, E), device=topk_indices.device, dtype=ctx.logits_dtype)
        block_e = max(16, triton.next_power_of_2(E))
        block_k = max(8, triton.next_power_of_2(ctx.top_k))
        _sigmoid_biased_topk_bwd_kernel[(T,)](
            topk_indices,
            raw_topk_scores,
            denom if denom is not None else raw_topk_scores,
            grad_topk_weights,
            grad_logits,
            T,
            E,
            topk_indices.stride(0),
            topk_indices.stride(1),
            raw_topk_scores.stride(0),
            raw_topk_scores.stride(1),
            grad_topk_weights.stride(0),
            grad_topk_weights.stride(1),
            grad_logits.stride(0),
            grad_logits.stride(1),
            ctx.routed_scaling_factor,
            BLOCK_E=block_e,
            BLOCK_K=block_k,
            TOP_K=ctx.top_k,
            NORM_TOPK_PROB=ctx.norm_topk_prob,
            num_warps=4,
        )
        return grad_logits, None, None, None, None, None


def nemotron_fused_route(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Nemotron-H MoE routing ``(topk_indices, topk_weights)`` using cuBLAS FP32 GEMM
    and a fused Triton post-GEMM sigmoid + biased top-k + renormalization kernel on CUDA."""
    if (bias is None or not isinstance(bias, DTensor)) and can_use_nemotron_router(flat, weight, top_k):
        global _ROUTER_HITS
        _ROUTER_HITS += 1
        with torch.amp.autocast("cuda", enabled=False):
            logits = F.linear(flat.float(), weight.float())
        return _FusedSigmoidBiasedTopK.apply(
            logits,
            bias,
            top_k,
            float(routed_scaling_factor),
            bool(norm_topk_prob),
            float(eps),
        )

    with torch.amp.autocast(flat.device.type, enabled=False) if flat.is_cuda else nullcontext():
        logits = F.linear(flat.float(), weight.float())
        scores = logits.sigmoid()
        selection = scores + bias.float() if bias is not None else scores
        topk_indices = torch.topk(selection, k=top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + float(eps))
        topk_weights = topk_weights * float(routed_scaling_factor)
        return topk_indices, topk_weights
