"""Fused Triton router for Nemotron-H MoE (sigmoid + selection-only bias + top-k + renormalization).

Computes router logits directly from BF16/FP32 inputs without materializing an FP32 ``flat.float()`` HBM copy,
fuses sigmoid + selection bias + top-k + unbiased weight renormalization in registers, and computes exact
backward gradients for ``flat`` and ``weight`` in FP32 accumulation without upcasting ``flat`` in HBM.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.distributed.tensor import DTensor

from halo.env import env_flag

_DEFAULT_SM_COUNT = 132
_ROUTER_HITS = 0


def nemotron_fused_router_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_NEMOTRON_FUSED_ROUTER", False) and env_flag("HALO_NEMOTRON_KERNELS", True)


def nemotron_bf16_router_enabled() -> bool:
    """Enable BF16 tensor-core MMA (FP32 accumulation) when both router inputs are BF16."""
    return env_flag("HALO_NEMOTRON_BF16_ROUTER", True)


def get_nemotron_router_hits() -> int:
    return _ROUTER_HITS


def reset_nemotron_router_hits() -> None:
    global _ROUTER_HITS
    _ROUTER_HITS = 0


def can_use_nemotron_router(flat: torch.Tensor, weight: torch.Tensor, top_k: int) -> bool:
    """True when the fused Triton router kernel supports these inputs and is enabled."""
    if not (flat.is_cuda and weight.is_cuda and nemotron_fused_router_enabled()):
        return False
    if isinstance(flat, DTensor) or isinstance(weight, DTensor):
        return False
    if flat.ndim != 2 or weight.ndim != 2 or flat.shape[1] != weight.shape[1]:
        return False
    num_experts = weight.shape[0]
    return 1 <= num_experts <= 256 and 1 <= top_k <= min(16, num_experts)


@triton.jit(do_not_specialize=["T"])
def _router_gemm_fwd_kernel(
    flat_ptr,
    weight_ptr,
    logits_ptr,
    T,
    E,
    H,
    stride_ft,
    stride_fh,
    stride_we,
    stride_wh,
    stride_lt,
    stride_le,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    mask_m = offs_m < T
    mask_n = offs_n < E

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        offs_k = k0 + tl.arange(0, BK).to(tl.int64)
        mask_k = offs_k < H
        a = tl.load(
            flat_ptr + offs_m[:, None] * stride_ft + offs_k[None, :] * stride_fh,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            weight_ptr + offs_n[:, None] * stride_we + offs_k[None, :] * stride_wh,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc += tl.dot(a.to(tl.bfloat16), tl.trans(b.to(tl.bfloat16)))
        else:
            acc += tl.dot(a.to(tl.float32), tl.trans(b.to(tl.float32)), input_precision="ieee")

    tl.store(
        logits_ptr + offs_m[:, None] * stride_lt + offs_n[None, :] * stride_le,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit(do_not_specialize=["T"])
def _sigmoid_biased_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    topk_w_ptr,
    T,
    E,
    stride_lt,
    stride_le,
    stride_be,
    stride_it,
    stride_wt,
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

    if NORM_TOPK_PROB:
        denom = tl.sum(out_w, axis=0) + eps
        out_w = out_w / denom
    out_w = out_w * routed_scaling_factor

    tl.store(topk_idx_ptr + row * stride_it + offs_k, out_idx, mask=mask_k)
    tl.store(topk_w_ptr + row * stride_wt + offs_k, out_w, mask=mask_k)


@triton.jit(do_not_specialize=["T"])
def _sigmoid_topk_bwd_kernel(
    logits_ptr,
    topk_idx_ptr,
    grad_w_ptr,
    d_logits_ptr,
    T,
    E,
    stride_lt,
    stride_le,
    stride_it,
    stride_ik,
    stride_gwt,
    stride_gwk,
    stride_dlt,
    stride_dle,
    routed_scaling_factor,
    eps,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < TOP_K

    idx = tl.load(topk_idx_ptr + row * stride_it + offs_k * stride_ik, mask=mask_k, other=0).to(tl.int64)
    grad_w = tl.load(grad_w_ptr + row * stride_gwt + offs_k * stride_gwk, mask=mask_k, other=0.0).to(tl.float32)
    logit_k = tl.load(logits_ptr + row * stride_lt + idx * stride_le, mask=mask_k, other=0.0).to(tl.float32)

    u = tl.where(mask_k, tl.sigmoid(logit_k), 0.0)
    g = tl.where(mask_k, grad_w * routed_scaling_factor, 0.0)
    if NORM_TOPK_PROB:
        denom = tl.sum(u, axis=0) + eps
        dot = tl.sum(g * u, axis=0)
        du = (g - dot / denom) / denom
    else:
        du = g
    d_logit_k = tl.where(mask_k, du * u * (1.0 - u), 0.0)

    offs_e = tl.arange(0, BLOCK_E).to(tl.int64)
    mask_e = offs_e < E
    match = (offs_e[:, None] == idx[None, :]) & mask_k[None, :]
    d_row = tl.sum(tl.where(match, d_logit_k[None, :], 0.0), axis=1)
    tl.store(d_logits_ptr + row * stride_dlt + offs_e * stride_dle, d_row, mask=mask_e)


@triton.jit(do_not_specialize=["T"])
def _router_dflat_bwd_kernel(
    d_logits_ptr,
    weight_ptr,
    d_flat_ptr,
    T,
    E,
    H,
    stride_dlt,
    stride_dle,
    stride_we,
    stride_wh,
    stride_dft,
    stride_dfh,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    mask_m = offs_m < T
    mask_n = offs_n < H

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, E, BK):
        offs_k = k0 + tl.arange(0, BK).to(tl.int64)
        mask_k = offs_k < E
        dl = tl.load(
            d_logits_ptr + offs_m[:, None] * stride_dlt + offs_k[None, :] * stride_dle,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        w = tl.load(
            weight_ptr + offs_k[:, None] * stride_we + offs_n[None, :] * stride_wh,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc += tl.dot(dl.to(tl.bfloat16), w.to(tl.bfloat16))
        else:
            acc += tl.dot(dl.to(tl.float32), w.to(tl.float32), input_precision="ieee")

    tl.store(
        d_flat_ptr + offs_m[:, None] * stride_dft + offs_n[None, :] * stride_dfh,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit(do_not_specialize=["T", "t_per_split"])
def _router_dweight_bwd_kernel(
    d_logits_ptr,
    flat_ptr,
    d_weight_ptr,
    T,
    E,
    H,
    t_per_split,
    stride_dlt,
    stride_dle,
    stride_ft,
    stride_fh,
    stride_dws,
    stride_dwe,
    stride_dwh,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2).to(tl.int64)

    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    mask_m = offs_m < E
    mask_n = offs_n < H

    t_start = pid_s * t_per_split
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_off in range(0, t_per_split, BK):
        offs_k = (t_start + k_off) + tl.arange(0, BK).to(tl.int64)
        mask_k = (offs_k < T) & (offs_k < t_start + t_per_split)
        dl = tl.load(
            d_logits_ptr + offs_k[:, None] * stride_dlt + offs_m[None, :] * stride_dle,
            mask=mask_k[:, None] & mask_m[None, :],
            other=0.0,
        )
        x = tl.load(
            flat_ptr + offs_k[:, None] * stride_ft + offs_n[None, :] * stride_fh,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc += tl.dot(tl.trans(dl.to(tl.bfloat16)), x.to(tl.bfloat16))
        else:
            acc += tl.dot(tl.trans(dl.to(tl.float32)), x.to(tl.float32), input_precision="ieee")

    tl.store(
        d_weight_ptr + pid_s * stride_dws + offs_m[:, None] * stride_dwe + offs_n[None, :] * stride_dwh,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


class _FusedNemotronRoute(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, H = flat.shape
        E = weight.shape[0]
        use_bf16_dot = (
            flat.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and nemotron_bf16_router_enabled()
        )

        logits = torch.empty((T, E), device=flat.device, dtype=torch.float32)
        topk_indices = torch.empty((T, top_k), device=flat.device, dtype=torch.int64)
        topk_weights = torch.empty((T, top_k), device=flat.device, dtype=torch.float32)

        if T > 0:
            bm = 64
            bn = min(64, max(16, triton.next_power_of_2(E)))
            bk = 64
            _router_gemm_fwd_kernel[(triton.cdiv(T, bm), triton.cdiv(E, bn))](
                flat,
                weight,
                logits,
                T,
                E,
                H,
                flat.stride(0),
                flat.stride(1),
                weight.stride(0),
                weight.stride(1),
                logits.stride(0),
                logits.stride(1),
                BM=bm,
                BN=bn,
                BK=bk,
                USE_BF16_DOT=use_bf16_dot,
                num_warps=4,
            )

            bias_1d = None
            if bias is not None:
                bias_1d = bias.reshape(-1)
                if bias_1d.shape[0] != E:
                    raise ValueError(f"Expected router bias length {E}, got {bias_1d.shape[0]}")
                if bias_1d.device != flat.device:
                    bias_1d = bias_1d.to(flat.device)

            block_e = max(16, triton.next_power_of_2(E))
            block_k = max(8, triton.next_power_of_2(top_k))
            _sigmoid_biased_topk_fwd_kernel[(T,)](
                logits,
                bias_1d if bias_1d is not None else logits,
                topk_indices,
                topk_weights,
                T,
                E,
                logits.stride(0),
                logits.stride(1),
                bias_1d.stride(0) if bias_1d is not None else 0,
                topk_indices.stride(0),
                topk_weights.stride(0),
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
        ctx.save_for_backward(flat, weight, logits, topk_indices)
        ctx.top_k = top_k
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.norm_topk_prob = bool(norm_topk_prob)
        ctx.eps = float(eps)
        ctx.use_bf16_dot = use_bf16_dot
        return topk_indices, topk_weights

    @staticmethod
    def backward(ctx, grad_topk_indices: torch.Tensor | None, grad_topk_weights: torch.Tensor | None):
        need_flat = ctx.needs_input_grad[0]
        need_weight = ctx.needs_input_grad[1]
        if not (need_flat or need_weight):
            return None, None, None, None, None, None, None

        flat, weight, logits, topk_indices = ctx.saved_tensors
        T, H = flat.shape
        E = weight.shape[0]

        if T == 0 or grad_topk_weights is None:
            d_flat = torch.zeros_like(flat) if need_flat else None
            d_weight = torch.zeros_like(weight) if need_weight else None
            return d_flat, d_weight, None, None, None, None, None

        d_logits = torch.empty((T, E), device=flat.device, dtype=torch.float32)
        block_e = max(16, triton.next_power_of_2(E))
        block_k = max(8, triton.next_power_of_2(ctx.top_k))
        _sigmoid_topk_bwd_kernel[(T,)](
            logits,
            topk_indices,
            grad_topk_weights,
            d_logits,
            T,
            E,
            logits.stride(0),
            logits.stride(1),
            topk_indices.stride(0),
            topk_indices.stride(1),
            grad_topk_weights.stride(0),
            grad_topk_weights.stride(1),
            d_logits.stride(0),
            d_logits.stride(1),
            ctx.routed_scaling_factor,
            ctx.eps,
            BLOCK_E=block_e,
            BLOCK_K=block_k,
            TOP_K=ctx.top_k,
            NORM_TOPK_PROB=ctx.norm_topk_prob,
            num_warps=4,
        )

        d_flat = None
        if need_flat:
            d_flat = torch.empty((T, H), device=flat.device, dtype=flat.dtype)
            bm_df = 64
            bn_df = 64
            bk_df = min(64, max(16, triton.next_power_of_2(E)))
            _router_dflat_bwd_kernel[(triton.cdiv(T, bm_df), triton.cdiv(H, bn_df))](
                d_logits,
                weight,
                d_flat,
                T,
                E,
                H,
                d_logits.stride(0),
                d_logits.stride(1),
                weight.stride(0),
                weight.stride(1),
                d_flat.stride(0),
                d_flat.stride(1),
                BM=bm_df,
                BN=bn_df,
                BK=bk_df,
                USE_BF16_DOT=ctx.use_bf16_dot,
                num_warps=4,
            )

        d_weight = None
        if need_weight:
            bm_dw = min(64, max(16, triton.next_power_of_2(E)))
            bn_dw = 64
            bk_dw = 64
            tiles = triton.cdiv(E, bm_dw) * triton.cdiv(H, bn_dw)
            sm_count = torch.cuda.get_device_properties(flat.device).multi_processor_count or _DEFAULT_SM_COUNT
            max_splits = max(1, triton.cdiv(T, bk_dw))
            splits = min(max_splits, max(1, triton.cdiv(sm_count, max(1, tiles))), 8) if T >= 256 else 1
            t_per_split = triton.cdiv(T, splits)

            if splits == 1:
                d_weight = torch.empty((E, H), device=flat.device, dtype=weight.dtype)
                _router_dweight_bwd_kernel[(triton.cdiv(E, bm_dw), triton.cdiv(H, bn_dw), 1)](
                    d_logits,
                    flat,
                    d_weight,
                    T,
                    E,
                    H,
                    t_per_split,
                    d_logits.stride(0),
                    d_logits.stride(1),
                    flat.stride(0),
                    flat.stride(1),
                    0,
                    d_weight.stride(0),
                    d_weight.stride(1),
                    BM=bm_dw,
                    BN=bn_dw,
                    BK=bk_dw,
                    USE_BF16_DOT=ctx.use_bf16_dot,
                    num_warps=4,
                )
            else:
                dw_partial = torch.empty((splits, E, H), device=flat.device, dtype=torch.float32)
                _router_dweight_bwd_kernel[(triton.cdiv(E, bm_dw), triton.cdiv(H, bn_dw), splits)](
                    d_logits,
                    flat,
                    dw_partial,
                    T,
                    E,
                    H,
                    t_per_split,
                    d_logits.stride(0),
                    d_logits.stride(1),
                    flat.stride(0),
                    flat.stride(1),
                    dw_partial.stride(0),
                    dw_partial.stride(1),
                    dw_partial.stride(2),
                    BM=bm_dw,
                    BN=bn_dw,
                    BK=bk_dw,
                    USE_BF16_DOT=ctx.use_bf16_dot,
                    num_warps=4,
                )
                d_weight = dw_partial.sum(dim=0).to(weight.dtype)

        return d_flat, d_weight, None, None, None, None, None


def nemotron_fused_route(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Nemotron-H MoE routing ``(topk_indices, topk_weights)`` via fused Triton on CUDA when eligible."""
    if (bias is None or not isinstance(bias, DTensor)) and can_use_nemotron_router(flat, weight, top_k):
        global _ROUTER_HITS
        _ROUTER_HITS += 1
        return _FusedNemotronRoute.apply(
            flat, weight, bias, top_k, float(routed_scaling_factor), bool(norm_topk_prob), float(eps)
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
