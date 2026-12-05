"""Fused vectorized Triton kernels for Meta Muse-Glimmer-30B text decoder layers.

Covers the four non-GEMM hotspots exposed by Chrome-trace profiling on 1x H200:
1. Centered ``(1 + w)`` RMSNorm, ``MuseGlimmerRMSNorm`` (weighted & weightless), fused
   ``post_norm(x) + residual``, and fused sandwich ``post_norm(x) + residual -> pre_norm(res)``
   supporting ``hidden_size = 6656`` (up to ``8192`` in a single register-resident pass) with a
   frozen-weight backward fast path that skips ``dW`` reduction when ``not weight.requires_grad``.
2. Fused weightless QK-RMSNorm + ``qk_scale_factor`` + optional RoPE + ``[B, S, H, D] -> [B, H, S, D]``
   layout transpose in a single combined Q+K launch (handles both RoPE and NoPE layers).
3. Fused attention output sigmoid gate ``attn_out * sigmoid(gate)``.
4. Fused SwiGLU ``silu(gate) * up``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from halo.env import env_flag

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_MAX_FUSED_HIDDEN = 8192
_DEFAULT_SM_COUNT = 132
_SM_COUNT_CACHE: dict[int, int] = {}
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_COUNTS: dict[str, int] = {
    "rms_norm": 0,
    "norm_add": 0,
    "sandwich_norm_add_norm": 0,
    "qk_norm_rope": 0,
    "sigmoid_gate": 0,
    "swiglu": 0,
    "swiglu_packed": 0,
    "swiglu_down_dense": 0,
}


def muse_glimmer_kernels_enabled() -> bool:
    """Dynamic toggle so in-process A/B benchmarks can disable without reloading."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def muse_glimmer_memopt_swiglu_dense_enabled() -> bool:
    """Dynamic toggle for non-LoRA MemOpt SwiGLU + dense ``down_proj`` (drops saved ``swiglu_out``)."""
    return env_flag("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU_DENSE", True)


def get_muse_glimmer_kernel_counts() -> dict[str, int]:
    """Snapshot of CUDA Triton forward hit counters."""
    return dict(_COUNTS)


def reset_muse_glimmer_kernel_counts() -> None:
    """Zero all Muse-Glimmer kernel counters."""
    for k in _COUNTS:
        _COUNTS[k] = 0


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = torch.cuda.get_device_properties(idx).multi_processor_count or _DEFAULT_SM_COUNT
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _num_warps_for_hidden(block_h: int) -> int:
    if block_h >= 4096:
        return 8
    if block_h >= 1024:
        return 4
    return 2


def _as_2d(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    orig = tensor.shape
    hidden = orig[-1]
    if tensor.ndim == 2:
        t2d = tensor if tensor.stride(1) == 1 else tensor.contiguous()
        return t2d, orig
    if tensor.ndim == 3 and tensor.shape[0] == 1 and tensor.stride(2) == 1:
        return tensor.squeeze(0), orig
    t2d = tensor.reshape(-1, hidden)
    if t2d.stride(1) != 1:
        t2d = t2d.contiguous()
    return t2d, orig


def _can_fuse_norm(x: torch.Tensor, weight: torch.Tensor | None = None) -> bool:
    if not (_HAS_TRITON and muse_glimmer_kernels_enabled()):
        return False
    if not x.is_cuda or x.dtype not in _SUPPORTED_DTYPES:
        return False
    if isinstance(x, DTensor) or isinstance(weight, DTensor):
        return False
    if x.ndim < 1 or x.shape[-1] == 0 or x.shape[-1] > _MAX_FUSED_HIDDEN:
        return False
    return not (weight is not None and (not weight.is_cuda or weight.dtype not in _SUPPORTED_DTYPES))


if _HAS_TRITON:

    @triton.jit
    def _mg_rms_norm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        Rstd_ptr,
        stride_x,
        stride_y,
        H,
        eps,
        BLOCK_H: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        CENTERED: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / H
        rstd = tl.math.rsqrt(mean_sq + eps)
        tl.store(Rstd_ptr + row, rstd)
        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * (1.0 + w) if CENTERED else y * w
        tl.store(Y_ptr + row * stride_y + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_rms_norm_bwd_dx_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        Rstd_ptr,
        DX_ptr,
        stride_x,
        stride_dy,
        stride_dx,
        H,
        BLOCK_H: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        CENTERED: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd_ptr + row).to(tl.float32)
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            m = dy * (1.0 + w) if CENTERED else dy * w
        else:
            m = dy
        x_hat = x * rstd
        c = tl.sum(m * x_hat, axis=0) / H
        dx = rstd * (m - x_hat * c)
        tl.store(DX_ptr + row * stride_dx + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_rms_norm_bwd_dx_dw_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        Rstd_ptr,
        DX_ptr,
        DW_part_ptr,
        stride_x,
        stride_dy,
        stride_dx,
        N,
        H,
        NUM_CTAS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        CENTERED: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w_eff = (1.0 + w) if CENTERED else w
        dw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        row = pid
        while row < N:
            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(Rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            dw_acc += dy * x_hat
            m = dy * w_eff
            c = tl.sum(m * x_hat, axis=0) / H
            dx = rstd * (m - x_hat * c)
            tl.store(DX_ptr + row * stride_dx + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)
            row += NUM_CTAS
        tl.store(DW_part_ptr + pid * H + cols, dw_acc, mask=mask)

    @triton.jit
    def _mg_norm_add_fwd_kernel(
        X_ptr,
        R_ptr,
        W_ptr,
        Out_ptr,
        Rstd_ptr,
        stride_x,
        stride_r,
        stride_o,
        H,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / H
        rstd = tl.math.rsqrt(mean_sq + eps)
        tl.store(Rstd_ptr + row, rstd)
        normed = (x * rstd * (1.0 + w)).to(Out_ptr.dtype.element_ty)
        out = r.to(tl.float32) + normed.to(tl.float32)
        tl.store(Out_ptr + row * stride_o + cols, out.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_sandwich_fwd_kernel(
        X_ptr,
        R_ptr,
        W_post_ptr,
        W_pre_ptr,
        Res_mid_ptr,
        Next_in_ptr,
        Rstd_post_ptr,
        Rstd_pre_ptr,
        stride_x,
        stride_r,
        stride_mid,
        stride_next,
        H,
        eps_post,
        eps_pre,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0)
        w_post = tl.load(W_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w_pre = tl.load(W_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        rstd_post = tl.math.rsqrt(tl.sum(x * x, axis=0) / H + eps_post)
        tl.store(Rstd_post_ptr + row, rstd_post)
        post_out = (x * rstd_post * (1.0 + w_post)).to(Res_mid_ptr.dtype.element_ty)
        res_mid_cast = (r.to(tl.float32) + post_out.to(tl.float32)).to(Res_mid_ptr.dtype.element_ty)
        tl.store(Res_mid_ptr + row * stride_mid + cols, res_mid_cast, mask=mask)

        res_mid_f = res_mid_cast.to(tl.float32)
        rstd_pre = tl.math.rsqrt(tl.sum(res_mid_f * res_mid_f, axis=0) / H + eps_pre)
        tl.store(Rstd_pre_ptr + row, rstd_pre)
        next_in = (res_mid_f * rstd_pre * (1.0 + w_pre)).to(Next_in_ptr.dtype.element_ty)
        tl.store(Next_in_ptr + row * stride_next + cols, next_in, mask=mask)

    @triton.jit
    def _mg_sandwich_bwd_dx_kernel(
        X_ptr,
        Res_mid_ptr,
        W_post_ptr,
        W_pre_ptr,
        DRes_mid_ptr,
        DNext_in_ptr,
        Rstd_post_ptr,
        Rstd_pre_ptr,
        DX_ptr,
        DR_ptr,
        stride_x,
        stride_mid,
        stride_dmid,
        stride_dnext,
        stride_dx,
        stride_dr,
        H,
        BLOCK_H: tl.constexpr,
        HAS_DRES_MID: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H

        res_mid = tl.load(Res_mid_ptr + row * stride_mid + cols, mask=mask, other=0.0).to(tl.float32)
        dnext = tl.load(DNext_in_ptr + row * stride_dnext + cols, mask=mask, other=0.0).to(tl.float32)
        w_pre = tl.load(W_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_pre = tl.load(Rstd_pre_ptr + row).to(tl.float32)

        m_pre = dnext * (1.0 + w_pre)
        mid_hat = res_mid * rstd_pre
        c_pre = tl.sum(m_pre * mid_hat, axis=0) / H
        d_mid_from_pre = rstd_pre * (m_pre - mid_hat * c_pre)

        if HAS_DRES_MID:
            d_mid_ext = tl.load(DRes_mid_ptr + row * stride_dmid + cols, mask=mask, other=0.0).to(tl.float32)
            d_mid = d_mid_ext + d_mid_from_pre
        else:
            d_mid = d_mid_from_pre

        tl.store(DR_ptr + row * stride_dr + cols, d_mid.to(DR_ptr.dtype.element_ty), mask=mask)

        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w_post = tl.load(W_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_post = tl.load(Rstd_post_ptr + row).to(tl.float32)
        m_post = d_mid * (1.0 + w_post)
        x_hat = x * rstd_post
        c_post = tl.sum(m_post * x_hat, axis=0) / H
        dx = rstd_post * (m_post - x_hat * c_post)
        tl.store(DX_ptr + row * stride_dx + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_sandwich_bwd_dx_dw_kernel(
        X_ptr,
        Res_mid_ptr,
        W_post_ptr,
        W_pre_ptr,
        DRes_mid_ptr,
        DNext_in_ptr,
        Rstd_post_ptr,
        Rstd_pre_ptr,
        DX_ptr,
        DR_ptr,
        DW_post_part_ptr,
        DW_pre_part_ptr,
        stride_x,
        stride_mid,
        stride_dmid,
        stride_dnext,
        stride_dx,
        stride_dr,
        N,
        H,
        NUM_CTAS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_DRES_MID: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        w_post = tl.load(W_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w_pre = tl.load(W_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        wp_eff = 1.0 + w_post
        wpr_eff = 1.0 + w_pre
        dw_post_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        dw_pre_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        row = pid
        while row < N:
            res_mid = tl.load(Res_mid_ptr + row * stride_mid + cols, mask=mask, other=0.0).to(tl.float32)
            dnext = tl.load(DNext_in_ptr + row * stride_dnext + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_pre = tl.load(Rstd_pre_ptr + row).to(tl.float32)
            mid_hat = res_mid * rstd_pre
            dw_pre_acc += dnext * mid_hat
            m_pre = dnext * wpr_eff
            c_pre = tl.sum(m_pre * mid_hat, axis=0) / H
            d_mid_from_pre = rstd_pre * (m_pre - mid_hat * c_pre)
            if HAS_DRES_MID:
                d_mid_ext = tl.load(DRes_mid_ptr + row * stride_dmid + cols, mask=mask, other=0.0).to(tl.float32)
                d_mid = d_mid_ext + d_mid_from_pre
            else:
                d_mid = d_mid_from_pre
            tl.store(DR_ptr + row * stride_dr + cols, d_mid.to(DR_ptr.dtype.element_ty), mask=mask)

            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_post = tl.load(Rstd_post_ptr + row).to(tl.float32)
            x_hat = x * rstd_post
            dw_post_acc += d_mid * x_hat
            m_post = d_mid * wp_eff
            c_post = tl.sum(m_post * x_hat, axis=0) / H
            dx = rstd_post * (m_post - x_hat * c_post)
            tl.store(DX_ptr + row * stride_dx + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)
            row += NUM_CTAS
        tl.store(DW_post_part_ptr + pid * H + cols, dw_post_acc, mask=mask)
        tl.store(DW_pre_part_ptr + pid * H + cols, dw_pre_acc, mask=mask)

    @triton.jit
    def _mg_qk_norm_rope_fwd_kernel(
        Q_in_ptr,
        K_in_ptr,
        Q_out_ptr,
        K_out_ptr,
        Rstd_ptr,
        Cos_ptr,
        Sin_ptr,
        q_in_sb,
        q_in_ss,
        q_in_sh,
        k_in_sb,
        k_in_ss,
        k_in_sh,
        q_out_sb,
        q_out_sh,
        q_out_ss,
        k_out_sb,
        k_out_sh,
        k_out_ss,
        cos_sb,
        cos_ss,
        S,
        H_q,
        H_kv,
        eps,
        qk_scale,
        HALF_D: tl.constexpr,
        HAS_ROPE: tl.constexpr,
    ):
        bs = tl.program_id(0).to(tl.int64)
        h_all = tl.program_id(1).to(tl.int64)
        b = bs // S
        s = bs % S
        is_q = h_all < H_q
        offs = tl.arange(0, HALF_D)
        D = 2 * HALF_D

        if is_q:
            in_base = Q_in_ptr + b * q_in_sb + s * q_in_ss + h_all * q_in_sh
            out_base = Q_out_ptr + b * q_out_sb + h_all * q_out_sh + s * q_out_ss
            scale = qk_scale
        else:
            hk = h_all - H_q
            in_base = K_in_ptr + b * k_in_sb + s * k_in_ss + hk * k_in_sh
            out_base = K_out_ptr + b * k_out_sb + hk * k_out_sh + s * k_out_ss
            scale = 1.0

        x1 = tl.load(in_base + offs).to(tl.float32)
        x2 = tl.load(in_base + HALF_D + offs).to(tl.float32)
        mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
        rstd = tl.math.rsqrt(mean_sq + eps)
        tl.store(Rstd_ptr + bs * (H_q + H_kv) + h_all, rstd)

        n1 = x1 * rstd * scale
        n2 = x2 * rstd * scale

        if HAS_ROPE:
            cs_base = b * cos_sb + s * cos_ss
            c1 = tl.load(Cos_ptr + cs_base + offs).to(tl.float32)
            c2 = tl.load(Cos_ptr + cs_base + HALF_D + offs).to(tl.float32)
            s1 = tl.load(Sin_ptr + cs_base + offs).to(tl.float32)
            s2 = tl.load(Sin_ptr + cs_base + HALF_D + offs).to(tl.float32)
            y1 = n1 * c1 - n2 * s1
            y2 = n2 * c2 + n1 * s2
        else:
            y1 = n1
            y2 = n2

        tl.store(out_base + offs, y1.to(Q_out_ptr.dtype.element_ty))
        tl.store(out_base + HALF_D + offs, y2.to(Q_out_ptr.dtype.element_ty))

    @triton.jit
    def _mg_qk_norm_rope_bwd_kernel(
        Q_in_ptr,
        K_in_ptr,
        DQ_out_ptr,
        DK_out_ptr,
        DQ_in_ptr,
        DK_in_ptr,
        Rstd_ptr,
        Cos_ptr,
        Sin_ptr,
        q_in_sb,
        q_in_ss,
        q_in_sh,
        k_in_sb,
        k_in_ss,
        k_in_sh,
        dq_out_sb,
        dq_out_sh,
        dq_out_ss,
        dk_out_sb,
        dk_out_sh,
        dk_out_ss,
        dq_in_sb,
        dq_in_ss,
        dq_in_sh,
        dk_in_sb,
        dk_in_ss,
        dk_in_sh,
        cos_sb,
        cos_ss,
        S,
        H_q,
        H_kv,
        qk_scale,
        HALF_D: tl.constexpr,
        HAS_ROPE: tl.constexpr,
    ):
        bs = tl.program_id(0).to(tl.int64)
        h_all = tl.program_id(1).to(tl.int64)
        b = bs // S
        s = bs % S
        is_q = h_all < H_q
        offs = tl.arange(0, HALF_D)
        D = 2 * HALF_D

        if is_q:
            x_base = Q_in_ptr + b * q_in_sb + s * q_in_ss + h_all * q_in_sh
            dy_base = DQ_out_ptr + b * dq_out_sb + h_all * dq_out_sh + s * dq_out_ss
            dx_base = DQ_in_ptr + b * dq_in_sb + s * dq_in_ss + h_all * dq_in_sh
            scale = qk_scale
        else:
            hk = h_all - H_q
            x_base = K_in_ptr + b * k_in_sb + s * k_in_ss + hk * k_in_sh
            dy_base = DK_out_ptr + b * dk_out_sb + hk * dk_out_sh + s * dk_out_ss
            dx_base = DK_in_ptr + b * dk_in_sb + s * dk_in_ss + hk * dk_in_sh
            scale = 1.0

        dy1 = tl.load(dy_base + offs).to(tl.float32)
        dy2 = tl.load(dy_base + HALF_D + offs).to(tl.float32)

        if HAS_ROPE:
            cs_base = b * cos_sb + s * cos_ss
            c1 = tl.load(Cos_ptr + cs_base + offs).to(tl.float32)
            c2 = tl.load(Cos_ptr + cs_base + HALF_D + offs).to(tl.float32)
            s1 = tl.load(Sin_ptr + cs_base + offs).to(tl.float32)
            s2 = tl.load(Sin_ptr + cs_base + HALF_D + offs).to(tl.float32)
            dn1 = (dy1 * c1 + dy2 * s2) * scale
            dn2 = (dy2 * c2 - dy1 * s1) * scale
        else:
            dn1 = dy1 * scale
            dn2 = dy2 * scale

        x1 = tl.load(x_base + offs).to(tl.float32)
        x2 = tl.load(x_base + HALF_D + offs).to(tl.float32)
        rstd = tl.load(Rstd_ptr + bs * (H_q + H_kv) + h_all).to(tl.float32)

        u1 = x1 * rstd
        u2 = x2 * rstd
        dot = (tl.sum(dn1 * u1, axis=0) + tl.sum(dn2 * u2, axis=0)) / D
        dx1 = rstd * (dn1 - u1 * dot)
        dx2 = rstd * (dn2 - u2 * dot)

        tl.store(dx_base + offs, dx1.to(DQ_in_ptr.dtype.element_ty))
        tl.store(dx_base + HALF_D + offs, dx2.to(DQ_in_ptr.dtype.element_ty))

    @triton.jit
    def _mg_sigmoid_gate_fwd_kernel(
        A_ptr,
        G_ptr,
        O_ptr,
        stride_a_row,
        stride_g_row,
        stride_o_row,
        cols,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        col = col_block * BLOCK + tl.arange(0, BLOCK)
        mask = col < cols
        a = tl.load(A_ptr + row * stride_a_row + col, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + row * stride_g_row + col, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        o = a * sig
        tl.store(O_ptr + row * stride_o_row + col, o.to(O_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_sigmoid_gate_bwd_kernel(
        A_ptr,
        G_ptr,
        DO_ptr,
        DA_ptr,
        DG_ptr,
        stride_a_row,
        stride_g_row,
        stride_do_row,
        stride_da_row,
        stride_dg_row,
        cols,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        col = col_block * BLOCK + tl.arange(0, BLOCK)
        mask = col < cols
        a = tl.load(A_ptr + row * stride_a_row + col, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + row * stride_g_row + col, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DO_ptr + row * stride_do_row + col, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        da = do * sig
        dg = da * a * (1.0 - sig)
        tl.store(DA_ptr + row * stride_da_row + col, da.to(DA_ptr.dtype.element_ty), mask=mask)
        tl.store(DG_ptr + row * stride_dg_row + col, dg.to(DG_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_swiglu_fwd_kernel(
        G_ptr,
        U_ptr,
        O_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        o = (g * sig) * u
        tl.store(O_ptr + offs, o.to(O_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_swiglu_bwd_kernel(
        G_ptr,
        U_ptr,
        DO_ptr,
        DG_ptr,
        DU_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DO_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        du = do * silu
        dg = do * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(DG_ptr + offs, dg.to(DG_ptr.dtype.element_ty), mask=mask)
        tl.store(DU_ptr + offs, du.to(DU_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_swiglu_packed_fwd_kernel(
        GU_ptr,
        O_ptr,
        stride_gu_row,
        stride_out_row,
        inter,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        col = col_block * BLOCK + tl.arange(0, BLOCK)
        mask = col < inter
        gu_row = GU_ptr + row * stride_gu_row
        g = tl.load(gu_row + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_row + inter + col, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        o = (g * sig) * u
        tl.store(O_ptr + row * stride_out_row + col, o.to(O_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_swiglu_packed_bwd_kernel(
        GU_ptr,
        DO_ptr,
        DGU_ptr,
        stride_gu_row,
        stride_do_row,
        stride_dgu_row,
        inter,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        col = col_block * BLOCK + tl.arange(0, BLOCK)
        mask = col < inter
        gu_row = GU_ptr + row * stride_gu_row
        g = tl.load(gu_row + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_row + inter + col, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DO_ptr + row * stride_do_row + col, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        du = do * silu
        dg = do * u * sig * (1.0 + g * (1.0 - sig))
        dgu_row = DGU_ptr + row * stride_dgu_row
        tl.store(dgu_row + col, dg.to(DGU_ptr.dtype.element_ty), mask=mask)
        tl.store(dgu_row + inter + col, du.to(DGU_ptr.dtype.element_ty), mask=mask)


class _MuseGlimmerRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, centered: bool) -> torch.Tensor:
        x2d, orig_shape = _as_2d(x)
        n_rows, hidden = x2d.shape
        y2d = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        has_weight = weight is not None
        w_arg = weight.contiguous() if has_weight else x2d
        _mg_rms_norm_fwd_kernel[(n_rows,)](
            x2d,
            w_arg,
            y2d,
            rstd,
            x2d.stride(0),
            y2d.stride(0),
            hidden,
            float(eps),
            BLOCK_H=block_h,
            HAS_WEIGHT=has_weight,
            CENTERED=centered,
            num_warps=_num_warps_for_hidden(block_h),
        )
        _COUNTS["rms_norm"] += 1
        ctx.save_for_backward(x2d, weight if has_weight else None, rstd)
        ctx.orig_shape = orig_shape
        ctx.hidden = hidden
        ctx.block_h = block_h
        ctx.has_weight = has_weight
        ctx.centered = centered
        return y2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        dy2d, _ = _as_2d(dy)
        n_rows, hidden = x2d.shape
        dx2d = torch.empty_like(x2d)
        need_dw = ctx.has_weight and weight is not None and ctx.needs_input_grad[1]
        dw = None
        if need_dw:
            w_c = weight.contiguous()
            num_ctas = min(n_rows, _get_sm_count(x2d.device) * 2)
            dw_part = torch.empty((num_ctas, hidden), device=x2d.device, dtype=torch.float32)
            _mg_rms_norm_bwd_dx_dw_kernel[(num_ctas,)](
                x2d,
                w_c,
                dy2d,
                rstd,
                dx2d,
                dw_part,
                x2d.stride(0),
                dy2d.stride(0),
                dx2d.stride(0),
                n_rows,
                hidden,
                NUM_CTAS=num_ctas,
                BLOCK_H=ctx.block_h,
                CENTERED=ctx.centered,
                num_warps=_num_warps_for_hidden(ctx.block_h),
            )
            dw = dw_part.sum(dim=0).to(weight.dtype)
        else:
            w_arg = weight.contiguous() if ctx.has_weight and weight is not None else x2d
            _mg_rms_norm_bwd_dx_kernel[(n_rows,)](
                x2d,
                w_arg,
                dy2d,
                rstd,
                dx2d,
                x2d.stride(0),
                dy2d.stride(0),
                dx2d.stride(0),
                hidden,
                BLOCK_H=ctx.block_h,
                HAS_WEIGHT=ctx.has_weight,
                CENTERED=ctx.centered,
                num_warps=_num_warps_for_hidden(ctx.block_h),
            )
        return dx2d.view(ctx.orig_shape), dw, None, None


class _MuseGlimmerCenteredNormAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x2d, orig_shape = _as_2d(x)
        r2d, _ = _as_2d(residual)
        w_c = weight.contiguous()
        n_rows, hidden = x2d.shape
        out2d = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        _mg_norm_add_fwd_kernel[(n_rows,)](
            x2d,
            r2d,
            w_c,
            out2d,
            rstd,
            x2d.stride(0),
            r2d.stride(0),
            out2d.stride(0),
            hidden,
            float(eps),
            BLOCK_H=block_h,
            num_warps=_num_warps_for_hidden(block_h),
        )
        _COUNTS["norm_add"] += 1
        ctx.save_for_backward(x2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.hidden = hidden
        ctx.block_h = block_h
        ctx.weight_dtype = weight.dtype
        return out2d.view(orig_shape)

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        x2d, w_c, rstd = ctx.saved_tensors
        dy2d, _ = _as_2d(d_out)
        n_rows, hidden = x2d.shape
        dx2d = torch.empty_like(x2d)
        need_dw = ctx.needs_input_grad[2]
        dw = None
        if need_dw:
            num_ctas = min(n_rows, _get_sm_count(x2d.device) * 2)
            dw_part = torch.empty((num_ctas, hidden), device=x2d.device, dtype=torch.float32)
            _mg_rms_norm_bwd_dx_dw_kernel[(num_ctas,)](
                x2d,
                w_c,
                dy2d,
                rstd,
                dx2d,
                dw_part,
                x2d.stride(0),
                dy2d.stride(0),
                dx2d.stride(0),
                n_rows,
                hidden,
                NUM_CTAS=num_ctas,
                BLOCK_H=ctx.block_h,
                CENTERED=True,
                num_warps=_num_warps_for_hidden(ctx.block_h),
            )
            dw = dw_part.sum(dim=0).to(ctx.weight_dtype)
        else:
            _mg_rms_norm_bwd_dx_kernel[(n_rows,)](
                x2d,
                w_c,
                dy2d,
                rstd,
                dx2d,
                x2d.stride(0),
                dy2d.stride(0),
                dx2d.stride(0),
                hidden,
                BLOCK_H=ctx.block_h,
                HAS_WEIGHT=True,
                CENTERED=True,
                num_warps=_num_warps_for_hidden(ctx.block_h),
            )
        d_res = d_out if ctx.needs_input_grad[1] else None
        return dx2d.view(ctx.orig_shape), d_res, dw, None


class _MuseGlimmerSandwichNormAddNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        eps_post: float,
        w_pre: torch.Tensor,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x2d, orig_shape = _as_2d(x)
        r2d, _ = _as_2d(residual)
        wp_c = w_post.contiguous()
        wpr_c = w_pre.contiguous()
        n_rows, hidden = x2d.shape
        res_mid2d = torch.empty_like(x2d)
        next_in2d = torch.empty_like(x2d)
        rstd_post = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)
        rstd_pre = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        _mg_sandwich_fwd_kernel[(n_rows,)](
            x2d,
            r2d,
            wp_c,
            wpr_c,
            res_mid2d,
            next_in2d,
            rstd_post,
            rstd_pre,
            x2d.stride(0),
            r2d.stride(0),
            res_mid2d.stride(0),
            next_in2d.stride(0),
            hidden,
            float(eps_post),
            float(eps_pre),
            BLOCK_H=block_h,
            num_warps=_num_warps_for_hidden(block_h),
        )
        _COUNTS["sandwich_norm_add_norm"] += 1
        ctx.save_for_backward(x2d, res_mid2d, wp_c, wpr_c, rstd_post, rstd_pre)
        ctx.orig_shape = orig_shape
        ctx.hidden = hidden
        ctx.block_h = block_h
        ctx.w_post_dtype = w_post.dtype
        ctx.w_pre_dtype = w_pre.dtype
        return res_mid2d.view(orig_shape), next_in2d.view(orig_shape)

    @staticmethod
    def backward(ctx, d_res_mid: torch.Tensor | None, d_next_in: torch.Tensor):
        x2d, res_mid2d, wp_c, wpr_c, rstd_post, rstd_pre = ctx.saved_tensors
        dnext2d, _ = _as_2d(d_next_in)
        has_dmid = d_res_mid is not None
        dmid2d = _as_2d(d_res_mid)[0] if has_dmid else dnext2d
        n_rows, hidden = x2d.shape
        dx2d = torch.empty_like(x2d)
        dr2d = torch.empty_like(x2d)
        need_dw = ctx.needs_input_grad[2] or ctx.needs_input_grad[4]
        dw_post = None
        dw_pre = None
        if need_dw:
            num_ctas = min(n_rows, _get_sm_count(x2d.device) * 2)
            dw_post_part = torch.empty((num_ctas, hidden), device=x2d.device, dtype=torch.float32)
            dw_pre_part = torch.empty((num_ctas, hidden), device=x2d.device, dtype=torch.float32)
            _mg_sandwich_bwd_dx_dw_kernel[(num_ctas,)](
                x2d,
                res_mid2d,
                wp_c,
                wpr_c,
                dmid2d,
                dnext2d,
                rstd_post,
                rstd_pre,
                dx2d,
                dr2d,
                dw_post_part,
                dw_pre_part,
                x2d.stride(0),
                res_mid2d.stride(0),
                dmid2d.stride(0),
                dnext2d.stride(0),
                dx2d.stride(0),
                dr2d.stride(0),
                n_rows,
                hidden,
                NUM_CTAS=num_ctas,
                BLOCK_H=ctx.block_h,
                HAS_DRES_MID=has_dmid,
                num_warps=_num_warps_for_hidden(ctx.block_h),
            )
            if ctx.needs_input_grad[2]:
                dw_post = dw_post_part.sum(dim=0).to(ctx.w_post_dtype)
            if ctx.needs_input_grad[4]:
                dw_pre = dw_pre_part.sum(dim=0).to(ctx.w_pre_dtype)
        else:
            _mg_sandwich_bwd_dx_kernel[(n_rows,)](
                x2d,
                res_mid2d,
                wp_c,
                wpr_c,
                dmid2d,
                dnext2d,
                rstd_post,
                rstd_pre,
                dx2d,
                dr2d,
                x2d.stride(0),
                res_mid2d.stride(0),
                dmid2d.stride(0),
                dnext2d.stride(0),
                dx2d.stride(0),
                dr2d.stride(0),
                hidden,
                BLOCK_H=ctx.block_h,
                HAS_DRES_MID=has_dmid,
                num_warps=_num_warps_for_hidden(ctx.block_h),
            )
        return dx2d.view(ctx.orig_shape), dr2d.view(ctx.orig_shape), dw_post, None, dw_pre, None


class _MuseGlimmerQKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        qk_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H_q, D = q_bshd.shape
        H_kv = k_bshd.shape[2]
        half_d = D // 2
        q_in = q_bshd if q_bshd.stride(3) == 1 else q_bshd.contiguous()
        k_in = k_bshd if k_bshd.stride(3) == 1 else k_bshd.contiguous()
        q_out = torch.empty((B, H_q, S, D), device=q_in.device, dtype=q_in.dtype)
        k_out = torch.empty((B, H_kv, S, D), device=k_in.device, dtype=k_in.dtype)
        rstd = torch.empty((B * S, H_q + H_kv), device=q_in.device, dtype=torch.float32)

        has_rope = cos is not None and sin is not None
        if has_rope:
            cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
            sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
            cos_sb = cos_c.stride(0) if cos_c.ndim == 3 and cos_c.shape[0] > 1 else 0
            cos_ss = cos_c.stride(-2)
        else:
            cos_c = q_in
            sin_c = q_in
            cos_sb = 0
            cos_ss = 0

        _mg_qk_norm_rope_fwd_kernel[(B * S, H_q + H_kv)](
            q_in,
            k_in,
            q_out,
            k_out,
            rstd,
            cos_c,
            sin_c,
            q_in.stride(0),
            q_in.stride(1),
            q_in.stride(2),
            k_in.stride(0),
            k_in.stride(1),
            k_in.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            cos_sb,
            cos_ss,
            S,
            H_q,
            H_kv,
            float(eps),
            float(qk_scale),
            HALF_D=half_d,
            HAS_ROPE=has_rope,
            num_warps=2 if half_d <= 64 else 4,
        )
        _COUNTS["qk_norm_rope"] += 1
        ctx.save_for_backward(q_in, k_in, rstd, cos_c if has_rope else None, sin_c if has_rope else None)
        ctx.meta = (B, S, H_q, H_kv, half_d, float(qk_scale), has_rope, cos_sb, cos_ss)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        q_in, k_in, rstd, cos_c, sin_c = ctx.saved_tensors
        B, S, H_q, H_kv, half_d, qk_scale, has_rope, cos_sb, cos_ss = ctx.meta
        dq_o = dq_out if dq_out.stride(3) == 1 else dq_out.contiguous()
        dk_o = dk_out if dk_out.stride(3) == 1 else dk_out.contiguous()
        dq_in = torch.empty((B, S, H_q, 2 * half_d), device=q_in.device, dtype=q_in.dtype)
        dk_in = torch.empty((B, S, H_kv, 2 * half_d), device=k_in.device, dtype=k_in.dtype)
        cos_arg = cos_c if has_rope and cos_c is not None else q_in
        sin_arg = sin_c if has_rope and sin_c is not None else q_in
        _mg_qk_norm_rope_bwd_kernel[(B * S, H_q + H_kv)](
            q_in,
            k_in,
            dq_o,
            dk_o,
            dq_in,
            dk_in,
            rstd,
            cos_arg,
            sin_arg,
            q_in.stride(0),
            q_in.stride(1),
            q_in.stride(2),
            k_in.stride(0),
            k_in.stride(1),
            k_in.stride(2),
            dq_o.stride(0),
            dq_o.stride(1),
            dq_o.stride(2),
            dk_o.stride(0),
            dk_o.stride(1),
            dk_o.stride(2),
            dq_in.stride(0),
            dq_in.stride(1),
            dq_in.stride(2),
            dk_in.stride(0),
            dk_in.stride(1),
            dk_in.stride(2),
            cos_sb,
            cos_ss,
            S,
            H_q,
            H_kv,
            qk_scale,
            HALF_D=half_d,
            HAS_ROPE=has_rope,
            num_warps=2 if half_d <= 64 else 4,
        )
        return dq_in, dk_in, None, None, None, None


class _MuseGlimmerSigmoidGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        a2d, orig_shape = _as_2d(attn_out)
        g2d, _ = _as_2d(gate)
        n_rows, cols = a2d.shape
        out2d = torch.empty((n_rows, cols), device=a2d.device, dtype=a2d.dtype)
        block = 1024
        _mg_sigmoid_gate_fwd_kernel[(n_rows, triton.cdiv(cols, block))](
            a2d,
            g2d,
            out2d,
            a2d.stride(0),
            g2d.stride(0),
            out2d.stride(0),
            cols,
            BLOCK=block,
            num_warps=4,
        )
        _COUNTS["sigmoid_gate"] += 1
        ctx.save_for_backward(a2d, g2d)
        ctx.orig_shape = orig_shape
        return out2d.view(orig_shape)

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        a2d, g2d = ctx.saved_tensors
        do2d, _ = _as_2d(do)
        n_rows, cols = a2d.shape
        da2d = torch.empty((n_rows, cols), device=a2d.device, dtype=a2d.dtype)
        dg2d = torch.empty((n_rows, cols), device=g2d.device, dtype=g2d.dtype)
        block = 1024
        _mg_sigmoid_gate_bwd_kernel[(n_rows, triton.cdiv(cols, block))](
            a2d,
            g2d,
            do2d,
            da2d,
            dg2d,
            a2d.stride(0),
            g2d.stride(0),
            do2d.stride(0),
            da2d.stride(0),
            dg2d.stride(0),
            cols,
            BLOCK=block,
            num_warps=4,
        )
        return da2d.view(ctx.orig_shape), dg2d.view(ctx.orig_shape)


class _MuseGlimmerSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g = gate.contiguous()
        u = up.contiguous()
        out = torch.empty_like(g)
        n = g.numel()
        block = 1024
        _mg_swiglu_fwd_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block, num_warps=4)
        _COUNTS["swiglu"] += 1
        ctx.save_for_backward(g, u)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        g, u = ctx.saved_tensors
        do_c = do.contiguous()
        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        n = g.numel()
        block = 1024
        _mg_swiglu_bwd_kernel[(triton.cdiv(n, block),)](g, u, do_c, dg, du, n, BLOCK=block, num_warps=4)
        return dg, du


class _MuseGlimmerSwiGLUPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        gu2d, orig_shape = _as_2d(gate_up)
        n_rows, two_inter = gu2d.shape
        inter = two_inter // 2
        out2d = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
        block = 1024
        _mg_swiglu_packed_fwd_kernel[(n_rows, triton.cdiv(inter, block))](
            gu2d,
            out2d,
            gu2d.stride(0),
            out2d.stride(0),
            inter,
            BLOCK=block,
            num_warps=4,
        )
        _COUNTS["swiglu_packed"] += 1
        ctx.save_for_backward(gu2d)
        ctx.orig_shape = orig_shape
        return out2d.view(*orig_shape[:-1], inter)

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        (gu2d,) = ctx.saved_tensors
        do2d, _ = _as_2d(do)
        n_rows, two_inter = gu2d.shape
        inter = two_inter // 2
        dgu2d = torch.empty((n_rows, two_inter), device=gu2d.device, dtype=gu2d.dtype)
        block = 1024
        _mg_swiglu_packed_bwd_kernel[(n_rows, triton.cdiv(inter, block))](
            gu2d,
            do2d,
            dgu2d,
            gu2d.stride(0),
            do2d.stride(0),
            dgu2d.stride(0),
            inter,
            BLOCK=block,
            num_warps=4,
        )
        return dgu2d.view(ctx.orig_shape)


def muse_glimmer_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    centered: bool = False,
) -> torch.Tensor:
    """Fused RMSNorm for ``MuseGlimmerRMSNorm`` (``centered=False``) and ``MuseGlimmerTextCenteredRMSNorm`` (``centered=True``)."""
    if _can_fuse_norm(x, weight):
        return _MuseGlimmerRMSNormFn.apply(x, weight, float(eps), bool(centered))
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * ((1.0 + weight.float()) if centered else weight.float())
    return normed.type_as(x)


def muse_glimmer_centered_norm_add(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused ``residual + MuseGlimmerTextCenteredRMSNorm(x, weight, eps)``."""
    if (
        _can_fuse_norm(x, weight)
        and residual.is_cuda
        and residual.dtype == x.dtype
        and residual.shape == x.shape
        and not isinstance(residual, DTensor)
    ):
        return _MuseGlimmerCenteredNormAddFn.apply(x, residual, weight, float(eps))
    return residual + muse_glimmer_rms_norm(x, weight, eps, centered=True)


def muse_glimmer_sandwich_norm_add_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``res_mid = residual + post_norm(x); next_in = pre_norm(res_mid)`` in a single Triton pass."""
    if (
        _can_fuse_norm(x, w_post)
        and _can_fuse_norm(residual, w_pre)
        and residual.dtype == x.dtype
        and residual.shape == x.shape
    ):
        return _MuseGlimmerSandwichNormAddNormFn.apply(
            x, residual, w_post, float(eps_post), w_pre, float(eps_pre)
        )
    res_mid = residual + muse_glimmer_rms_norm(x, w_post, eps_post, centered=True)
    return res_mid, muse_glimmer_rms_norm(res_mid, w_pre, eps_pre, centered=True)


def muse_glimmer_qk_norm_rope(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused weightless QK-RMSNorm + ``qk_scale`` on Q + optional RoPE + ``[B, S, H, D] -> [B, H, S, D]`` transpose."""
    D = q_bshd.shape[-1]
    half_d = D // 2
    can_fuse = (
        _HAS_TRITON
        and muse_glimmer_kernels_enabled()
        and q_bshd.is_cuda
        and k_bshd.is_cuda
        and q_bshd.dtype == k_bshd.dtype
        and q_bshd.dtype in _SUPPORTED_DTYPES
        and q_bshd.ndim == 4
        and k_bshd.ndim == 4
        and k_bshd.shape[-1] == D
        and D % 2 == 0
        and (half_d & (half_d - 1)) == 0
        and half_d <= 256
        and not isinstance(q_bshd, DTensor)
        and not isinstance(k_bshd, DTensor)
        and (
            (cos is None and sin is None)
            or (
                cos is not None
                and sin is not None
                and cos.is_cuda
                and sin.is_cuda
                and cos.shape[-1] == D
                and sin.shape[-1] == D
            )
        )
    )
    if can_fuse:
        return _MuseGlimmerQKNormRopeFn.apply(q_bshd, k_bshd, cos, sin, float(eps), float(qk_scale))

    q = q_bshd.transpose(1, 2)
    k = k_bshd.transpose(1, 2)
    q = muse_glimmer_rms_norm(q, None, eps, centered=False) * qk_scale
    k = muse_glimmer_rms_norm(k, None, eps, centered=False)
    if cos is not None and sin is not None:
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        q = (q * c) + (torch.cat((-q[..., half_d:], q[..., :half_d]), dim=-1) * s)
        k = (k * c) + (torch.cat((-k[..., half_d:], k[..., :half_d]), dim=-1) * s)
    return q, k


def muse_glimmer_sigmoid_gate(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused ``attn_out * torch.sigmoid(gate)``."""
    if (
        _HAS_TRITON
        and muse_glimmer_kernels_enabled()
        and attn_out.is_cuda
        and gate.is_cuda
        and attn_out.dtype == gate.dtype
        and attn_out.dtype in _SUPPORTED_DTYPES
        and attn_out.shape == gate.shape
        and not isinstance(attn_out, DTensor)
        and not isinstance(gate, DTensor)
    ):
        return _MuseGlimmerSigmoidGateFn.apply(attn_out, gate)
    return attn_out * torch.sigmoid(gate)


def muse_glimmer_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused ``F.silu(gate) * up``."""
    if (
        _HAS_TRITON
        and muse_glimmer_kernels_enabled()
        and gate.is_cuda
        and up.is_cuda
        and gate.dtype == up.dtype
        and gate.dtype in _SUPPORTED_DTYPES
        and gate.shape == up.shape
        and not isinstance(gate, DTensor)
        and not isinstance(up, DTensor)
    ):
        return _MuseGlimmerSwiGLUFn.apply(gate, up)
    return F.silu(gate) * up


def muse_glimmer_swiglu_packed(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused ``F.silu(gate_up[..., :I]) * gate_up[..., I:]`` operating directly on packed ``[M, 2*I]`` storage."""
    if (
        _HAS_TRITON
        and muse_glimmer_kernels_enabled()
        and gate_up.is_cuda
        and gate_up.dtype in _SUPPORTED_DTYPES
        and gate_up.ndim >= 2
        and gate_up.shape[-1] > 0
        and gate_up.shape[-1] % 2 == 0
        and not isinstance(gate_up, DTensor)
    ):
        return _MuseGlimmerSwiGLUPackedFn.apply(gate_up)
    g, u = gate_up.chunk(2, dim=-1)
    return F.silu(g) * u


class _MuseGlimmerSwiGLUDownDenseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
        g2d, orig_shape = _as_2d(gate)
        u2d, _ = _as_2d(up)
        n_rows = g2d.shape[0]
        n_out = w_down.shape[0]
        if n_rows == 0:
            y2d = torch.empty((0, n_out), device=g2d.device, dtype=g2d.dtype)
        else:
            swiglu = torch.empty_like(g2d)
            n_elems = g2d.numel()
            _mg_swiglu_fwd_kernel[(triton.cdiv(n_elems, 1024),)](
                g2d, u2d, swiglu, n_elems, BLOCK=1024, num_warps=4
            )
            y2d = torch.mm(swiglu, w_down.t())
            del swiglu
        _COUNTS["swiglu_down_dense"] += 1
        ctx.save_for_backward(g2d, u2d, w_down)
        ctx.orig_shape = orig_shape
        ctx.n_out = n_out
        return y2d.view(*orig_shape[:-1], n_out)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        g2d, u2d, w_down = ctx.saved_tensors
        dy2d = dy.reshape(-1, ctx.n_out)
        if dy2d.stride(1) != 1:
            dy2d = dy2d.contiguous()
        needs_g, needs_u, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        n_elems = g2d.numel()

        dw = None
        if needs_w:
            if n_elems == 0:
                dw = torch.zeros_like(w_down)
            else:
                swiglu = torch.empty_like(g2d)
                _mg_swiglu_fwd_kernel[(triton.cdiv(n_elems, 1024),)](
                    g2d, u2d, swiglu, n_elems, BLOCK=1024, num_warps=4
                )
                dw = torch.mm(dy2d.t(), swiglu)
                del swiglu

        dg = None
        du = None
        if needs_g or needs_u:
            if n_elems == 0:
                dg = torch.empty(ctx.orig_shape, device=g2d.device, dtype=g2d.dtype) if needs_g else None
                du = torch.empty(ctx.orig_shape, device=u2d.device, dtype=u2d.dtype) if needs_u else None
            else:
                d_swiglu = torch.mm(dy2d, w_down)
                if d_swiglu.stride(1) != 1:
                    d_swiglu = d_swiglu.contiguous()
                dg2d = torch.empty_like(g2d)
                du2d = torch.empty_like(u2d)
                _mg_swiglu_bwd_kernel[(triton.cdiv(n_elems, 1024),)](
                    g2d, u2d, d_swiglu, dg2d, du2d, n_elems, BLOCK=1024, num_warps=4
                )
                del d_swiglu
                dg = dg2d.view(ctx.orig_shape) if needs_g else None
                du = du2d.view(ctx.orig_shape) if needs_u else None

        return dg, du, dw


def muse_glimmer_swiglu_down_dense(
    down_proj: nn.Module, gate: torch.Tensor, up: torch.Tensor
) -> torch.Tensor | None:
    """Compute ``down_proj(silu(gate) * up)`` for a plain dense ``nn.Linear`` without saving ``swiglu_out``."""
    if not (
        _HAS_TRITON
        and muse_glimmer_kernels_enabled()
        and muse_glimmer_memopt_swiglu_dense_enabled()
        and gate.is_cuda
        and up.is_cuda
        and torch.is_grad_enabled()
        and gate.shape == up.shape
        and gate.dtype == up.dtype
        and gate.device == up.device
        and gate.dtype in _SUPPORTED_DTYPES
        and not isinstance(gate, DTensor)
        and not isinstance(up, DTensor)
        and type(down_proj) is nn.Linear
        and down_proj.bias is None
        and not hasattr(down_proj, "lora_A")
    ):
        return None
    if (
        down_proj._forward_hooks
        or down_proj._forward_pre_hooks
        or down_proj._backward_hooks
        or down_proj._backward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    ):
        return None
    w = down_proj.weight
    if (
        not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or isinstance(w, DTensor)
        or hasattr(w, "_local_tensor")
        or w.ndim != 2
        or w.dtype != gate.dtype
        or w.device != gate.device
        or w.shape[1] != gate.shape[-1]
    ):
        return None
    return _MuseGlimmerSwiGLUDownDenseFn.apply(gate, up, w)
