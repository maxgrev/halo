"""Fused Triton kernels for Nemotron-H's Mamba-2 mixer:
1. Grouped gated RMSNorm (``NemotronHRMSNormGated``, ``norm_before_gate=False``) reading strided ``gate`` slices zero-copy.
2. Mamba-2 SSD chunk scan (``chunk_size`` 64) with native GPU ``seq_idx`` packed-document isolation, eliminating
   ``_scan_documents`` host syncs, pad/split/stack copies, and FP32 ``segment_sum`` / ``einsum`` traffic.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag, env_non_negative_int
from halo.kernels.triton_launch import fast_launch, int_spec_mask, tensor_spec_mask

_BT = 64
_DEFAULT_SM_COUNT = 132
_SM_COUNT_CACHE: dict[int, int] = {}

_KERNEL_HITS = {
    "ssd": 0,
    "ssd_bwd_v2": 0,
    "gated_norm": 0,
    "ssd_cast_free_out": 0,
    "ssd_fused_param_reduce": 0,
    "gated_norm_fused_dw_reduce": 0,
    "mamba_zero_cat_ssd": 0,
    "mamba_zero_cat_split3": 0,
}


def nemotron_kernels_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_KERNELS", True)


def nemotron_ssd_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_SSD", True) and nemotron_kernels_enabled()


def nemotron_gated_norm_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_GATED_NORM", True) and nemotron_kernels_enabled()


def nemotron_gated_norm_bwd_v2_enabled() -> bool:
    """Vectorized V2 grouped gated RMSNorm fwd (1.30x) and 1D-per-row bwd (2.31x on H200)."""
    return env_flag("HALO_NEMOTRON_GATED_NORM_BWD_V2", True) and nemotron_gated_norm_enabled()


def nemotron_ssd_bf16_dot_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_SSD_BF16_DOT", True)


def nemotron_ssd_bf16_states_enabled() -> bool:
    """Store inter-chunk SSD ``h_starts`` / ``dh_ends`` in BF16 when ``use_bf16_dot`` is active (FP32 recurrence)."""
    return env_flag("HALO_NEMOTRON_SSD_BF16_STATES", True) and nemotron_kernels_enabled()


def nemotron_ssd_save_states_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_SSD_SAVE_STATES", True)


def nemotron_ssd_save_states_max_tokens() -> int:
    return env_non_negative_int("HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS", 16384)


def nemotron_ssd_bwd_v2_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_SSD_BWD_V2", True) and nemotron_kernels_enabled()


def _should_save_ssd_states(grad_enabled: bool, batch: int, seq_len: int) -> bool:
    if not grad_enabled or not nemotron_ssd_save_states_enabled():
        return False
    max_tokens = nemotron_ssd_save_states_max_tokens()
    return max_tokens == 0 or (batch * seq_len <= max_tokens)


def _read_ssd_forward_flags(grad_enabled: bool, batch: int, seq_len: int, is_bf16: bool) -> tuple[bool, bool, bool]:
    """Read forward-path SSD env flags once per call without caching across calls (preserves ``monkeypatch``)."""
    kernels_on = env_flag("HALO_NEMOTRON_KERNELS", True)
    cast_free = kernels_on and env_flag("HALO_NEMOTRON_SSD_CAST_FREE", True)
    use_bf16_dot = is_bf16 and env_flag("HALO_NEMOTRON_SSD_BF16_DOT", True)
    if grad_enabled and env_flag("HALO_NEMOTRON_SSD_SAVE_STATES", True):
        max_tokens = env_non_negative_int("HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS", 16384)
        save_states = max_tokens == 0 or (batch * seq_len <= max_tokens)
    else:
        save_states = False
    return cast_free, use_bf16_dot, save_states


def nemotron_ssd_cast_free_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_SSD_CAST_FREE", True) and nemotron_kernels_enabled()


def nemotron_mamba_zero_cat_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_MAMBA_ZERO_CAT", True) and nemotron_kernels_enabled()


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(idx).multi_processor_count or _DEFAULT_SM_COUNT
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def get_nemotron_kernel_hits() -> dict[str, int]:
    return dict(_KERNEL_HITS)


def reset_nemotron_kernel_hits() -> None:
    for key in _KERNEL_HITS:
        _KERNEL_HITS[key] = 0


def can_use_nemotron_ssd(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor | None,
) -> bool:
    """True when CUDA Triton SSD supports these tensor devices, shapes, and env flags."""
    if not hidden_states.is_cuda or not nemotron_ssd_enabled():
        return False
    if hidden_states.ndim != 4 or dt.ndim != 3 or B.ndim != 4 or C.ndim != 4:
        return False
    _, seq_len, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2], B.shape[3]
    if seq_len < 1 or heads < 1 or groups < 1 or heads % groups != 0:
        return False
    if head_dim < 16 or state_size < 16:
        return False
    if A.shape != (heads,) or D.shape != (heads,):
        return False
    return dt_bias is None or dt_bias.shape == (heads,)


# ---------------------------------------------------------------------------
# Kernel 1: Zero-copy strided grouped gated RMSNorm (norm_before_gate=False)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["B", "S"])
def _norm_gated_fwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_x_b,
    stride_x_s,
    stride_g_b,
    stride_g_s,
    stride_y_b,
    stride_y_s,
    B,
    S,
    G: tl.constexpr,
    D_G: tl.constexpr,
    eps,
    BD: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ig = tl.program_id(1).to(tl.int64)
    ib = row // S
    is_ = row % S

    cols = tl.arange(0, BD)
    mask = cols < D_G
    x_off = ib * stride_x_b + is_ * stride_x_s + ig * D_G + cols
    u = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        g_off = ib * stride_g_b + is_ * stride_g_s + ig * D_G + cols
        g = tl.load(g_ptr + g_off, mask=mask, other=0.0).to(tl.float32)
        u = u * (g * tl.sigmoid(g))

    var = tl.sum(u * u, axis=0) / D_G
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row * G + ig, rstd)

    w = tl.load(w_ptr + ig * D_G + cols, mask=mask, other=0.0).to(tl.float32)
    y = (u * rstd) * w
    y_off = ib * stride_y_b + is_ * stride_y_s + ig * D_G + cols
    tl.store(y_ptr + y_off, y, mask=mask)


@triton.jit(do_not_specialize=["T_TOTAL", "stride_g_row"])
def _norm_gated_fwd_v2_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_g_row,
    T_TOTAL,
    eps,
    D: tl.constexpr,
    G: tl.constexpr,
    D_G: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_GATE: tl.constexpr,
    EXACT_BD: tl.constexpr,
    STORE_RSTD: tl.constexpr,
):
    """Vectorized multi-row forward kernel for grouped gated RMSNorm with row-strided ``gate`` support."""
    row_base = tl.program_id(0).to(tl.int64) * BLOCK_R
    ig = tl.program_id(1).to(tl.int64)
    if HAS_GATE:
        tl.assume(stride_g_row % 8 == 0)

    cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, BD), 8), 8)
    mask_c = cols < D_G
    g_col_off = ig * D_G + cols

    if EXACT_BD:
        w = tl.load(w_ptr + g_col_off).to(tl.float32)
    else:
        w = tl.load(w_ptr + g_col_off, mask=mask_c, other=0.0).to(tl.float32)

    rows = row_base + tl.arange(0, BLOCK_R)
    mask_r = rows < T_TOTAL
    mask_2d = mask_r[:, None] if EXACT_BD else (mask_r[:, None] & mask_c[None, :])
    ptrs_2d = rows[:, None].to(tl.int64) * D + g_col_off[None, :]

    u = tl.load(x_ptr + ptrs_2d, mask=mask_2d, other=0.0).to(tl.float32)
    if HAS_GATE:
        g_ptrs = rows[:, None].to(tl.int64) * stride_g_row + g_col_off[None, :]
        g = tl.load(g_ptr + g_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        u = u * (g * tl.sigmoid(g))

    var = tl.sum(u * u, axis=1) / D_G
    rstd = tl.rsqrt(var + eps)
    if STORE_RSTD:
        tl.store(rstd_ptr + rows.to(tl.int64) * G + ig, rstd, mask=mask_r)

    y = (u * rstd[:, None]) * w[None, :]
    tl.store(y_ptr + ptrs_2d, y, mask=mask_2d)


@triton.jit(do_not_specialize=["B", "S", "T_TOTAL", "BS"])
def _norm_gated_bwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dg_ptr,
    dw_ptr,
    stride_x_b,
    stride_x_s,
    stride_g_b,
    stride_g_s,
    stride_dy_b,
    stride_dy_s,
    stride_dx_b,
    stride_dx_s,
    stride_dg_b,
    stride_dg_s,
    stride_dw_row,
    B,
    S,
    T_TOTAL,
    BS,
    G: tl.constexpr,
    D_G: tl.constexpr,
    BD: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    i_s = tl.program_id(0).to(tl.int64)
    ig = tl.program_id(1).to(tl.int64)

    cols = tl.arange(0, BD)
    mask = cols < D_G
    w = tl.load(w_ptr + ig * D_G + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BD], dtype=tl.float32)

    row_start = i_s * BS
    row_end = tl.minimum(row_start + BS, T_TOTAL)
    for row in range(row_start, row_end):
        ib = row // S
        is_ = row % S
        x_val = tl.load(x_ptr + ib * stride_x_b + is_ * stride_x_s + ig * D_G + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        rstd = tl.load(rstd_ptr + row * G + ig)
        dy_val = tl.load(dy_ptr + ib * stride_dy_b + is_ * stride_dy_s + ig * D_G + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        if HAS_GATE:
            g_val = tl.load(g_ptr + ib * stride_g_b + is_ * stride_g_s + ig * D_G + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            sig = tl.sigmoid(g_val)
            silu_g = g_val * sig
            u = x_val * silu_g
        else:
            sig = 0.0
            silu_g = 1.0
            u = x_val

        xhat = u * rstd
        wdy = w * dy_val
        c1 = tl.sum(xhat * wdy, axis=0) / D_G
        du = (wdy - xhat * c1) * rstd
        dw_acc += dy_val * xhat

        if HAS_GATE:
            dsilu = sig * (1.0 + g_val * (1.0 - sig))
            dx_val = du * silu_g
            dg_val = du * x_val * dsilu
            tl.store(dg_ptr + ib * stride_dg_b + is_ * stride_dg_s + ig * D_G + cols, dg_val, mask=mask)
        else:
            dx_val = du
        tl.store(dx_ptr + ib * stride_dx_b + is_ * stride_dx_s + ig * D_G + cols, dx_val, mask=mask)

    tl.store(dw_ptr + i_s * stride_dw_row + ig * D_G + cols, dw_acc, mask=mask)


@triton.jit(do_not_specialize=["T_TOTAL", "BS", "stride_g_row", "stride_dg_row", "stride_dw_row"])
def _norm_gated_bwd_v2_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dg_ptr,
    dw_ptr,
    stride_g_row,
    stride_dg_row,
    stride_dw_row,
    T_TOTAL,
    BS,
    D: tl.constexpr,
    G: tl.constexpr,
    D_G: tl.constexpr,
    BD: tl.constexpr,
    HAS_GATE: tl.constexpr,
    EXACT_BD: tl.constexpr,
):
    """Vectorized 1D-per-row backward kernel for grouped gated RMSNorm with row-strided ``gate`` / ``dg`` support."""
    i_s = tl.program_id(0).to(tl.int64)
    ig = tl.program_id(1).to(tl.int64)
    if HAS_GATE:
        tl.assume(stride_g_row % 8 == 0)
        tl.assume(stride_dg_row % 8 == 0)

    cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, BD), 8), 8)
    mask_c = cols < D_G
    g_col_off = ig * D_G + cols

    if EXACT_BD:
        w = tl.load(w_ptr + g_col_off).to(tl.float32)
    else:
        w = tl.load(w_ptr + g_col_off, mask=mask_c, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BD], dtype=tl.float32)

    row_start = i_s * BS
    row_end = tl.minimum(row_start + BS, T_TOTAL)

    for row in range(row_start, row_end):
        row64 = row.to(tl.int64)
        base_off = row64 * D + g_col_off
        if EXACT_BD:
            x_val = tl.load(x_ptr + base_off, eviction_policy="evict_first").to(tl.float32)
            dy_val = tl.load(dy_ptr + base_off, eviction_policy="evict_first").to(tl.float32)
        else:
            x_val = tl.load(x_ptr + base_off, mask=mask_c, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dy_val = tl.load(dy_ptr + base_off, mask=mask_c, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row64 * G + ig)

        if HAS_GATE:
            g_off = row64 * stride_g_row + g_col_off
            if EXACT_BD:
                g_val = tl.load(g_ptr + g_off, eviction_policy="evict_first").to(tl.float32)
            else:
                g_val = tl.load(g_ptr + g_off, mask=mask_c, other=0.0, eviction_policy="evict_first").to(tl.float32)
            sig = tl.sigmoid(g_val)
            silu_g = g_val * sig
            u = x_val * silu_g
        else:
            sig = 0.0
            silu_g = 1.0
            u = x_val

        xhat = u * rstd
        wdy = dy_val * w
        c1 = tl.sum(xhat * wdy, axis=0) / D_G
        du = (wdy - xhat * c1) * rstd
        dw_acc += dy_val * xhat

        if HAS_GATE:
            dsilu = sig * (1.0 + g_val * (1.0 - sig))
            dx_val = du * silu_g
            dg_val = du * x_val * dsilu
            dg_off = row64 * stride_dg_row + g_col_off
            if EXACT_BD:
                tl.store(dg_ptr + dg_off, dg_val, eviction_policy="evict_first")
            else:
                tl.store(dg_ptr + dg_off, dg_val, mask=mask_c, eviction_policy="evict_first")
        else:
            dx_val = du
        if EXACT_BD:
            tl.store(dx_ptr + base_off, dx_val, eviction_policy="evict_first")
        else:
            tl.store(dx_ptr + base_off, dx_val, mask=mask_c, eviction_policy="evict_first")

    if EXACT_BD:
        tl.store(dw_ptr + i_s * stride_dw_row + g_col_off, dw_acc)
    else:
        tl.store(dw_ptr + i_s * stride_dw_row + g_col_off, dw_acc, mask=mask_c)


@triton.jit(do_not_specialize=["N_ROWS", "stride_row"])
def _reduce_rows_to_dtype_kernel(
    part_ptr,
    out_ptr,
    stride_row,
    N_ROWS,
    D: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_d = pid * BD + tl.arange(0, BD)
    mask_d = offs_d < D
    acc = tl.zeros([BD], dtype=tl.float32)
    for ir in range(0, tl.cdiv(N_ROWS, BR)):
        offs_r = (ir * BR + tl.arange(0, BR)).to(tl.int64)
        mask = (offs_r[:, None] < N_ROWS) & mask_d[None, :]
        vals = tl.load(part_ptr + offs_r[:, None] * stride_row + offs_d[None, :], mask=mask, other=0.0)
        acc += tl.sum(vals, axis=0)
    tl.store(out_ptr + offs_d, acc, mask=mask_d)


def _as_3d_strided(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    orig_shape = tensor.shape
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.ndim == 3:
        return tensor, orig_shape
    if tensor.ndim == 2:
        return tensor.unsqueeze(0), orig_shape
    if tensor.ndim == 1:
        return tensor.view(1, 1, -1), orig_shape
    return tensor.reshape(-1, 1, orig_shape[-1]), orig_shape


def _to_3d_matching(tensor: torch.Tensor, B: int, S: int, D: int) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.ndim == 3:
        return tensor
    if tensor.ndim == 2:
        return tensor.unsqueeze(0)
    if tensor.ndim == 1:
        return tensor.view(1, 1, D)
    return tensor.reshape(B, S, D)


def _is_row_strided_8(t: torch.Tensor, S: int) -> bool:
    """True when 3D ``[B, S, D]`` tensor is a flat 2D row-strided view with 8-element row-stride & 16-byte alignment."""
    return (
        t.stride(-1) == 1
        and (t.stride(1) & 7) == 0
        and (t.shape[0] == 1 or t.stride(0) == S * t.stride(1))
        and (t.data_ptr() & 15) == 0
    )


def launch_norm_gated_fwd(
    x3: torch.Tensor,
    g3: torch.Tensor | None,
    weight_c: torch.Tensor,
    y: torch.Tensor,
    rstd: torch.Tensor | None,
    group_size: int,
    eps: float,
    *,
    store_rstd: bool = True,
) -> None:
    """Launch grouped gated RMSNorm forward (vectorized V2 when aligned & row-strided, else V1 fallback)."""
    B, S, D = x3.shape
    T_total = B * S
    if T_total <= 0 or D <= 0:
        return
    G = D // group_size
    BD = triton.next_power_of_2(group_size)
    dev_idx = x3.device.index if x3.device.index is not None else torch.cuda.current_device()
    rstd_arg = rstd if (store_rstd and rstd is not None) else y
    use_v2 = (
        nemotron_gated_norm_bwd_v2_enabled()
        and (group_size & 7) == 0
        and x3.is_contiguous()
        and y.is_contiguous()
        and (x3.data_ptr() & 15) == 0
        and (y.data_ptr() & 15) == 0
        and (weight_c.data_ptr() & 15) == 0
        and (g3 is None or _is_row_strided_8(g3, S))
    )
    if use_v2:
        block_r = 4
        num_warps = min(max(BD // 64, 4), 8)
        g_arg = g3 if g3 is not None else x3
        s_g = g3.stride(1) if g3 is not None else D
        exact_bd = group_size == BD
        fast_launch(
            _norm_gated_fwd_v2_kernel,
            (
                x3.dtype,
                g_arg.dtype,
                weight_c.dtype,
                y.dtype,
                rstd_arg.dtype,
                D,
                G,
                group_size,
                BD,
                block_r,
                g3 is not None,
                exact_bd,
                store_rstd,
                num_warps,
                tensor_spec_mask((x3, g_arg, weight_c, y, rstd_arg)),
            ),
            (triton.cdiv(T_total, block_r), G),
            (x3, g_arg, weight_c, y, rstd_arg, s_g, T_total, float(eps)),
            {
                "D": D,
                "G": G,
                "D_G": group_size,
                "BD": BD,
                "BLOCK_R": block_r,
                "HAS_GATE": g3 is not None,
                "EXACT_BD": exact_bd,
                "STORE_RSTD": store_rstd,
                "num_warps": num_warps,
            },
            dev_idx=dev_idx,
        )
        return
    num_warps = min(max(BD // 128, 2), 8)
    g_arg = g3 if g3 is not None else x3
    _norm_gated_fwd_kernel[(T_total, G)](
        x3,
        g_arg,
        weight_c,
        y,
        rstd_arg if store_rstd else torch.empty((T_total, G), device=x3.device, dtype=torch.float32),
        x3.stride(0),
        x3.stride(1),
        g3.stride(0) if g3 is not None else 0,
        g3.stride(1) if g3 is not None else 0,
        y.stride(0),
        y.stride(1),
        B,
        S,
        G=G,
        D_G=group_size,
        eps=float(eps),
        BD=BD,
        HAS_GATE=g3 is not None,
        num_warps=num_warps,
    )


def _norm_gated_backward_core(
    x3: torch.Tensor,
    weight_c: torch.Tensor,
    g3: torch.Tensor | None,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
    cast_free: bool,
    *,
    dg_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Core Triton backward for grouped gated RMSNorm; optionally writes ``dg`` directly into ``dg_out``."""
    B, S, D = x3.shape
    G = D // group_size
    T_total = B * S
    dy3 = _to_3d_matching(grad_out, B, S, D)

    dx = torch.empty((B, S, D), device=x3.device, dtype=x3.dtype)
    if g3 is None:
        dg = None
    elif dg_out is not None:
        dg = dg_out
    else:
        dg = torch.empty((B, S, D), device=x3.device, dtype=g3.dtype)

    if T_total > 0 and D > 0:
        BD = triton.next_power_of_2(group_size)
        sm_count = _get_sm_count(x3.device)
        dev_idx = x3.device.index if x3.device.index is not None else torch.cuda.current_device()
        use_v2 = (
            nemotron_gated_norm_bwd_v2_enabled()
            and (group_size & 7) == 0
            and x3.is_contiguous()
            and dy3.is_contiguous()
            and (x3.data_ptr() & 15) == 0
            and (dy3.data_ptr() & 15) == 0
            and (dx.data_ptr() & 15) == 0
            and (weight_c.data_ptr() & 15) == 0
            and (g3 is None or (_is_row_strided_8(g3, S) and dg is not None and _is_row_strided_8(dg, S)))
        )
        if use_v2:
            num_warps = 2 if BD <= 512 else min(max(BD // 128, 4), 8)
            ns = max(1, min(T_total, math.ceil(sm_count * 8 / G)))
            bs = triton.cdiv(T_total, ns)
            dw_partial = torch.empty((ns, D), device=x3.device, dtype=torch.float32)
            g_arg = g3 if g3 is not None else x3
            dg_arg = dg if dg is not None else dx
            s_g = g3.stride(1) if g3 is not None else D
            s_dg = dg.stride(1) if dg is not None else D
            s_dw = dw_partial.stride(0)
            exact_bd = group_size == BD
            fast_launch(
                _norm_gated_bwd_v2_kernel,
                (
                    x3.dtype,
                    g_arg.dtype,
                    weight_c.dtype,
                    dy3.dtype,
                    dx.dtype,
                    dg_arg.dtype,
                    D,
                    G,
                    group_size,
                    BD,
                    g3 is not None,
                    exact_bd,
                    num_warps,
                    tensor_spec_mask((x3, g_arg, weight_c, rstd, dy3, dx, dg_arg, dw_partial)),
                ),
                (ns, G),
                (x3, g_arg, weight_c, rstd, dy3, dx, dg_arg, dw_partial, s_g, s_dg, s_dw, T_total, bs),
                {
                    "D": D,
                    "G": G,
                    "D_G": group_size,
                    "BD": BD,
                    "HAS_GATE": g3 is not None,
                    "EXACT_BD": exact_bd,
                    "num_warps": num_warps,
                },
                dev_idx=dev_idx,
            )
        else:
            num_warps = min(max(BD // 128, 2), 8)
            ns = max(1, min(T_total, math.ceil(sm_count * 2 / G)))
            bs = triton.cdiv(T_total, ns)
            dw_partial = torch.empty((ns, D), device=x3.device, dtype=torch.float32)
            _norm_gated_bwd_kernel[(ns, G)](
                x3,
                g3 if g3 is not None else x3,
                weight_c,
                rstd,
                dy3,
                dx,
                dg if dg is not None else dx,
                dw_partial,
                x3.stride(0),
                x3.stride(1),
                g3.stride(0) if g3 is not None else 0,
                g3.stride(1) if g3 is not None else 0,
                dy3.stride(0),
                dy3.stride(1),
                dx.stride(0),
                dx.stride(1),
                dg.stride(0) if dg is not None else 0,
                dg.stride(1) if dg is not None else 0,
                dw_partial.stride(0),
                B,
                S,
                T_total,
                bs,
                G=G,
                D_G=group_size,
                BD=BD,
                HAS_GATE=g3 is not None,
                num_warps=num_warps,
            )
        if cast_free:
            _KERNEL_HITS["gated_norm_fused_dw_reduce"] += 1
            dw = torch.empty((D,), device=x3.device, dtype=weight_c.dtype)
            bd_red = min(256, max(16, triton.next_power_of_2(D)))
            fast_launch(
                _reduce_rows_to_dtype_kernel,
                (dw_partial.dtype, dw.dtype, D, bd_red, tensor_spec_mask((dw_partial, dw))),
                (triton.cdiv(D, bd_red),),
                (dw_partial, dw, dw_partial.stride(0), ns),
                {"D": D, "BD": bd_red, "BR": 16, "num_warps": 4},
                dev_idx=dev_idx,
            )
        else:
            dw = dw_partial.sum(dim=0).to(weight_c.dtype)
    else:
        dw = torch.zeros_like(weight_c)

    return (
        dx.view(orig_shape),
        dw,
        (dg if dg_out is not None else dg.view(orig_shape)) if dg is not None else None,
    )


class _FusedNemotronRMSNormGated(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        x3, orig_shape = _as_3d_strided(hidden_states)
        B, S, D = x3.shape
        G = D // group_size
        if gate is not None:
            if gate.shape != orig_shape:
                raise ValueError(f"gate shape {gate.shape} != hidden_states shape {orig_shape}")
            g3 = _to_3d_matching(gate, B, S, D)
        else:
            g3 = None

        weight_c = weight if weight.is_contiguous() else weight.contiguous()
        out_dtype = weight_c.dtype if weight_c.dtype == x3.dtype else torch.promote_types(weight_c.dtype, x3.dtype)
        y = torch.empty((B, S, D), device=x3.device, dtype=out_dtype)
        rstd = torch.empty((B * S, G), device=x3.device, dtype=torch.float32)

        if B * S > 0 and D > 0:
            launch_norm_gated_fwd(x3, g3, weight_c, y, rstd, group_size, float(eps), store_rstd=True)

        ctx.save_for_backward(x3, weight_c, g3, rstd)
        ctx.orig_shape = orig_shape
        ctx.group_size = group_size
        ctx.cast_free = nemotron_ssd_cast_free_enabled()
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x3, weight_c, g3, rstd = ctx.saved_tensors
        dx, dw, dg = _norm_gated_backward_core(
            x3, weight_c, g3, rstd, grad_out, ctx.orig_shape, ctx.group_size, ctx.cast_free
        )
        return dx, dw, dg, None, None


def nemotron_rms_norm_gated(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """Fused grouped gated RMSNorm matching ``NemotronHRMSNormGated`` with zero-copy strided gate reads."""
    _KERNEL_HITS["gated_norm"] += 1
    return _FusedNemotronRMSNormGated.apply(hidden_states, weight, gate, group_size, eps)


# ---------------------------------------------------------------------------
# Kernel 2: Mamba-2 SSD Chunk Scan with native GPU seq_idx document isolation
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_prep_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    g_cs_ptr,
    stride_dt_b,
    stride_dt_t,
    stride_seq_b,
    stride_seq_t,
    T,
    NT,
    dt_min,
    dt_max,
    H: tl.constexpr,
    BT: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_DT_MAX: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    A_IS_LOG: tl.constexpr = False,
):
    i_bc = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_b = i_bc // NT
    i_c = i_bc % NT

    offs = tl.arange(0, BT)
    t = i_c * BT + offs
    valid = t < T

    dt_raw = tl.load(dt_ptr + i_b * stride_dt_b + t * stride_dt_t + i_h, mask=valid, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + i_h).to(tl.float32)
        dt_raw = dt_raw + bias
    dt_sp = tl.where(dt_raw > 20.0, dt_raw, tl.log(1.0 + tl.exp(dt_raw))) if DT_SOFTPLUS else dt_raw
    dt_clamped = tl.maximum(dt_sp, dt_min)
    if HAS_DT_MAX:
        dt_clamped = tl.minimum(dt_clamped, dt_max)
    dt_clamped = tl.where(valid, dt_clamped, 0.0)

    a_h = tl.load(A_ptr + i_h).to(tl.float32)
    if A_IS_LOG:
        a_h = -tl.exp(a_h)
    g_val = tl.where(valid, a_h * dt_clamped, 0.0)

    if HAS_SEQ_IDX:
        s_id = tl.load(seq_idx_ptr + i_b * stride_seq_b + t * stride_seq_t, mask=valid, other=-1)
        same_doc_inc = (s_id[:, None] == s_id[None, :]) & (offs[:, None] >= offs[None, :]) & valid[:, None]
        g_cs = tl.sum(tl.where(same_doc_inc, g_val[None, :], 0.0), axis=1)
    else:
        g_cs = tl.cumsum(g_val, axis=0)

    tl.store(dt_out_ptr + ((i_b * T + t) * H + i_h), dt_clamped, mask=valid)
    tl.store(g_cs_ptr + ((i_b * NT + i_c) * H + i_h) * BT + offs, g_cs)


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_state_fwd_kernel(
    x_ptr,
    dt_out_ptr,
    B_ptr,
    g_cs_ptr,
    seq_idx_ptr,
    init_state_ptr,
    h_starts_ptr,
    final_state_ptr,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_B_b,
    stride_B_t,
    stride_B_g,
    stride_seq_b,
    stride_seq_t,
    stride_init_b,
    stride_init_h,
    stride_init_p,
    T,
    NT,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
    NP: tl.constexpr,
    NN: tl.constexpr,
    Q: tl.constexpr,
    HAS_INIT_STATE: tl.constexpr,
    RETURN_FINAL_STATE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    i_bh = tl.program_id(0).to(tl.int64)
    i_pn = tl.program_id(1).to(tl.int64)
    i_b = i_bh // H
    i_h = i_bh % H
    i_g = i_h // Q
    i_p = i_pn // NN
    i_n = i_pn % NN

    offs_l = tl.arange(0, BT)
    offs_p = i_p * BP + tl.arange(0, BP)
    offs_n = i_n * BN + tl.arange(0, BN)
    mask_p = offs_p < P
    mask_n = offs_n < N

    if HAS_INIT_STATE:
        p_init = (
            init_state_ptr
            + i_b * stride_init_b
            + i_h * stride_init_h
            + offs_p[:, None] * stride_init_p
            + offs_n[None, :]
        )
        b_h = tl.load(p_init, mask=mask_p[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    else:
        b_h = tl.zeros([BP, BN], dtype=tl.float32)

    for i_c in range(0, NT):
        if HAS_SEQ_IDX and i_c > 0:
            t_cur = i_c * BT
            s_prev = tl.load(seq_idx_ptr + i_b * stride_seq_b + (t_cur - 1) * stride_seq_t)
            s_cur = tl.load(seq_idx_ptr + i_b * stride_seq_b + t_cur * stride_seq_t)
            b_h = tl.where(s_prev == s_cur, b_h, 0.0)

        p_hs = h_starts_ptr + (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N + offs_n[None, :]
        tl.store(p_hs, b_h, mask=mask_p[:, None] & mask_n[None, :], eviction_policy="evict_first")

        t = i_c * BT + offs_l
        valid = t < T
        last_idx = tl.minimum(BT, T - i_c * BT) - 1

        p_gcs = g_cs_ptr + ((i_b * NT + i_c) * H + i_h) * BT
        g_cs = tl.load(p_gcs + offs_l)
        g_last = tl.load(p_gcs + last_idx)

        if HAS_SEQ_IDX:
            s_id = tl.load(seq_idx_ptr + i_b * stride_seq_b + t * stride_seq_t, mask=valid, other=-1)
            s_start = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT) * stride_seq_t)
            s_end = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT + last_idx) * stride_seq_t)
            span_all = s_start == s_end
            in_end_doc = (s_id == s_end) & valid
        else:
            span_all = True
            in_end_doc = valid

        chunk_decay = tl.where(span_all, tl.exp(g_last), 0.0)
        decay_end = tl.where(in_end_doc, tl.exp(g_last - g_cs), 0.0)

        dt_c = tl.load(dt_out_ptr + ((i_b * T + t) * H + i_h), mask=valid, other=0.0)
        x_raw = tl.load(
            x_ptr + i_b * stride_x_b + t[:, None] * stride_x_t + i_h * stride_x_h + offs_p[None, :],
            mask=valid[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        x_dec = x_raw * (dt_c * decay_end)[:, None]
        if USE_BF16_DOT:
            b_tile = tl.load(
                B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_n[None, :],
                mask=valid[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            b_h = b_h * chunk_decay + tl.dot(tl.trans(x_dec.to(tl.bfloat16)), b_tile)
        else:
            b_tile = tl.load(
                B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_n[None, :],
                mask=valid[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            b_h = b_h * chunk_decay + tl.dot(tl.trans(x_dec), b_tile, input_precision="ieee")

    if RETURN_FINAL_STATE:
        p_fs = final_state_ptr + ((i_b * H + i_h) * P + offs_p[:, None]) * N + offs_n[None, :]
        tl.store(p_fs, b_h, mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_cb_kernel(
    B_ptr,
    C_ptr,
    cb_ptr,
    stride_B_b,
    stride_B_t,
    stride_B_g,
    stride_C_b,
    stride_C_t,
    stride_C_g,
    T,
    NT,
    G: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_bg = tl.program_id(1).to(tl.int64)
    i_b = i_bg // G
    i_g = i_bg % G

    offs_l = tl.arange(0, BT)
    t = i_c * BT + offs_l
    valid = t < T

    b_cb = tl.zeros([BT, BT], dtype=tl.float32)
    for ik in range(0, tl.cdiv(N, BK)):
        offs_k = ik * BK + tl.arange(0, BK)
        mask_k = offs_k < N
        c_tile = tl.load(
            C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k[None, :],
            mask=valid[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        b_tile = tl.load(
            B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_k[None, :],
            mask=valid[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        if USE_BF16_DOT:
            b_cb += tl.dot(c_tile.to(tl.bfloat16), tl.trans(b_tile.to(tl.bfloat16)))
        else:
            b_cb += tl.dot(c_tile, tl.trans(b_tile), input_precision="ieee")

    tl.store(
        cb_ptr + ((i_b * NT + i_c) * G + i_g) * BT * BT + offs_l[:, None] * BT + offs_l[None, :],
        b_cb,
    )


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_out_fwd_kernel(
    x_ptr,
    dt_out_ptr,
    C_ptr,
    D_ptr,
    g_cs_ptr,
    seq_idx_ptr,
    h_starts_ptr,
    cb_ptr,
    out_ptr,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_C_b,
    stride_C_t,
    stride_C_g,
    stride_seq_b,
    stride_seq_t,
    T,
    NT,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BK: tl.constexpr,
    Q: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    ALIGNED_P8: tl.constexpr = False,
    ALIGNED_N8: tl.constexpr = False,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b = i_bh // H
    i_h = i_bh % H
    i_g = i_h // Q
    if ALIGNED_P8:
        tl.assume(stride_x_b % 8 == 0)
        tl.assume(stride_x_t % 8 == 0)
        tl.assume(stride_x_h % 8 == 0)
    if ALIGNED_N8:
        tl.assume(stride_C_b % 8 == 0)
        tl.assume(stride_C_t % 8 == 0)
        tl.assume(stride_C_g % 8 == 0)

    offs_l = tl.arange(0, BT)
    t = i_c * BT + offs_l
    valid = t < T

    g_cs = tl.load(g_cs_ptr + ((i_b * NT + i_c) * H + i_h) * BT + offs_l)
    dt_c = tl.load(dt_out_ptr + ((i_b * T + t) * H + i_h), mask=valid, other=0.0)
    D_h = tl.load(D_ptr + i_h).to(tl.float32)

    if HAS_SEQ_IDX:
        s_id = tl.load(seq_idx_ptr + i_b * stride_seq_b + t * stride_seq_t, mask=valid, other=-1)
        s_start = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT) * stride_seq_t)
        m_intra = (
            (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :] & (s_id[:, None] == s_id[None, :])
        )
        m_off = valid & (s_id == s_start)
    else:
        m_intra = (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :]
        m_off = valid

    b_cb = tl.load(
        cb_ptr + ((i_b * NT + i_c) * G + i_g) * BT * BT + offs_l[:, None] * BT + offs_l[None, :],
    )

    b_M = tl.where(m_intra, b_cb * tl.exp(g_cs[:, None] - g_cs[None, :]), 0.0)
    exp_gcs = tl.where(m_off, tl.exp(g_cs), 0.0)

    for ip in range(0, tl.cdiv(P, BP)):
        offs_p = ip * BP + tl.arange(0, BP)
        if ALIGNED_P8:
            offs_p = tl.max_contiguous(tl.multiple_of(offs_p, 8), 8)
        mask_p = offs_p < P

        x_raw = tl.load(
            x_ptr + i_b * stride_x_b + t[:, None] * stride_x_t + i_h * stride_x_h + offs_p[None, :],
            mask=valid[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        x_scaled = x_raw * dt_c[:, None]
        if USE_BF16_DOT:
            b_diag = tl.dot(b_M.to(tl.bfloat16), x_scaled.to(tl.bfloat16))
        else:
            b_diag = tl.dot(b_M, x_scaled, input_precision="ieee")

        b_off = tl.zeros([BT, BP], dtype=tl.float32)
        for ik in range(0, tl.cdiv(N, BK)):
            offs_k = ik * BK + tl.arange(0, BK)
            if ALIGNED_N8:
                offs_k = tl.max_contiguous(tl.multiple_of(offs_k, 8), 8)
            mask_k = offs_k < N
            if USE_BF16_DOT:
                c_tile = tl.load(
                    C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k[None, :],
                    mask=valid[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                h_tile = tl.load(
                    h_starts_ptr + (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N + offs_k[None, :],
                    mask=mask_p[:, None] & mask_k[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                b_off = tl.dot(c_tile, tl.trans(h_tile), acc=b_off)
            else:
                c_tile = tl.load(
                    C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k[None, :],
                    mask=valid[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                h_tile = tl.load(
                    h_starts_ptr + (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N + offs_k[None, :],
                    mask=mask_p[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_off += tl.dot(c_tile, tl.trans(h_tile), input_precision="ieee")

        b_out = b_diag + b_off * exp_gcs[:, None] + D_h * x_raw
        tl.store(
            out_ptr + ((i_b * T + t[:, None]) * H + i_h) * P + offs_p[None, :],
            b_out,
            mask=valid[:, None] & mask_p[None, :],
        )


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_state_bwd_kernel(
    dout_ptr,
    C_ptr,
    g_cs_ptr,
    seq_idx_ptr,
    d_final_state_ptr,
    dh_ends_ptr,
    d_init_state_ptr,
    stride_dout_b,
    stride_dout_t,
    stride_dout_h,
    stride_C_b,
    stride_C_t,
    stride_C_g,
    stride_seq_b,
    stride_seq_t,
    T,
    NT,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
    NN: tl.constexpr,
    Q: tl.constexpr,
    HAS_INIT_STATE: tl.constexpr,
    HAS_D_FINAL_STATE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    i_bh = tl.program_id(0).to(tl.int64)
    i_pn = tl.program_id(1).to(tl.int64)
    i_b = i_bh // H
    i_h = i_bh % H
    i_g = i_h // Q
    i_p = i_pn // NN
    i_n = i_pn % NN

    offs_l = tl.arange(0, BT)
    offs_p = i_p * BP + tl.arange(0, BP)
    offs_n = i_n * BN + tl.arange(0, BN)
    mask_p = offs_p < P
    mask_n = offs_n < N

    if HAS_D_FINAL_STATE:
        p_dfs = d_final_state_ptr + ((i_b * H + i_h) * P + offs_p[:, None]) * N + offs_n[None, :]
        b_dh_next = tl.load(p_dfs, mask=mask_p[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    else:
        b_dh_next = tl.zeros([BP, BN], dtype=tl.float32)

    for i_c in range(NT - 1, -1, -1):
        if HAS_SEQ_IDX and i_c < NT - 1:
            t_boundary = (i_c + 1) * BT
            s_prev = tl.load(seq_idx_ptr + i_b * stride_seq_b + (t_boundary - 1) * stride_seq_t)
            s_cur = tl.load(seq_idx_ptr + i_b * stride_seq_b + t_boundary * stride_seq_t)
            b_dh_end = tl.where(s_prev == s_cur, b_dh_next, 0.0)
        else:
            b_dh_end = b_dh_next

        p_dhe = dh_ends_ptr + (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N + offs_n[None, :]
        tl.store(p_dhe, b_dh_end, mask=mask_p[:, None] & mask_n[None, :], eviction_policy="evict_first")

        t = i_c * BT + offs_l
        valid = t < T
        last_idx = tl.minimum(BT, T - i_c * BT) - 1

        p_gcs = g_cs_ptr + ((i_b * NT + i_c) * H + i_h) * BT
        g_cs = tl.load(p_gcs + offs_l)
        g_last = tl.load(p_gcs + last_idx)

        if HAS_SEQ_IDX:
            s_id = tl.load(seq_idx_ptr + i_b * stride_seq_b + t * stride_seq_t, mask=valid, other=-1)
            s_start = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT) * stride_seq_t)
            s_end = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT + last_idx) * stride_seq_t)
            span_all = s_start == s_end
            in_start_doc = (s_id == s_start) & valid
        else:
            span_all = True
            in_start_doc = valid

        chunk_decay = tl.where(span_all, tl.exp(g_last), 0.0)
        exp_off = tl.where(in_start_doc, tl.exp(g_cs), 0.0)

        dout_tile = tl.load(
            dout_ptr + i_b * stride_dout_b + t[:, None] * stride_dout_t + i_h * stride_dout_h + offs_p[None, :],
            mask=valid[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        dout_off = dout_tile * exp_off[:, None]
        if USE_BF16_DOT:
            c_tile = tl.load(
                C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_n[None, :],
                mask=valid[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            b_dh_next = b_dh_end * chunk_decay + tl.dot(tl.trans(dout_off.to(tl.bfloat16)), c_tile)
        else:
            c_tile = tl.load(
                C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_n[None, :],
                mask=valid[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            b_dh_next = b_dh_end * chunk_decay + tl.dot(tl.trans(dout_off), c_tile, input_precision="ieee")

    if HAS_INIT_STATE:
        p_dis = d_init_state_ptr + ((i_b * H + i_h) * P + offs_p[:, None]) * N + offs_n[None, :]
        tl.store(p_dis, b_dh_next, mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_dx_dg_bwd_kernel(
    x_ptr,
    dt_raw_ptr,
    dt_out_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    dt_bias_ptr,
    g_cs_ptr,
    seq_idx_ptr,
    h_starts_ptr,
    dh_ends_ptr,
    cb_ptr,
    dout_ptr,
    dx_ptr,
    d_dt_ptr,
    d_A_part_ptr,
    d_D_part_ptr,
    d_dt_bias_part_ptr,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_dt_b,
    stride_dt_t,
    stride_B_b,
    stride_B_t,
    stride_B_g,
    stride_C_b,
    stride_C_t,
    stride_C_g,
    stride_seq_b,
    stride_seq_t,
    stride_dout_b,
    stride_dout_t,
    stride_dout_h,
    stride_dx_b,
    stride_dx_t,
    T,
    NT,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BK: tl.constexpr,
    Q: tl.constexpr,
    dt_min,
    dt_max,
    DT_SOFTPLUS: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_DT_MAX: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    A_IS_LOG: tl.constexpr = False,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b = i_bh // H
    i_h = i_bh % H
    i_g = i_h // Q

    offs_l = tl.arange(0, BT)
    t = i_c * BT + offs_l
    valid = t < T
    last_idx = tl.minimum(BT, T - i_c * BT) - 1

    p_gcs = g_cs_ptr + ((i_b * NT + i_c) * H + i_h) * BT
    g_cs = tl.load(p_gcs + offs_l)
    g_last = tl.load(p_gcs + last_idx)
    dt_c = tl.load(dt_out_ptr + ((i_b * T + t) * H + i_h), mask=valid, other=0.0)
    a_h = tl.load(A_ptr + i_h).to(tl.float32)
    if A_IS_LOG:
        a_h = -tl.exp(a_h)
    d_h = tl.load(D_ptr + i_h).to(tl.float32)

    if HAS_SEQ_IDX:
        s_id = tl.load(seq_idx_ptr + i_b * stride_seq_b + t * stride_seq_t, mask=valid, other=-1)
        s_start = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT) * stride_seq_t)
        s_end = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT + last_idx) * stride_seq_t)
        span_all = s_start == s_end
        m_intra = (
            (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :] & (s_id[:, None] == s_id[None, :])
        )
        m_off = valid & (s_id == s_start)
        m_end = valid & (s_id == s_end)
        same_doc_inc = (s_id[:, None] == s_id[None, :]) & (offs_l[:, None] >= offs_l[None, :]) & valid[:, None]
    else:
        span_all = True
        m_intra = (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :]
        m_off = valid
        m_end = valid
        same_doc_inc = (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :]

    b_cb = tl.load(
        cb_ptr + ((i_b * NT + i_c) * G + i_g) * BT * BT + offs_l[:, None] * BT + offs_l[None, :],
    )

    decay_mat = tl.where(m_intra, tl.exp(g_cs[:, None] - g_cs[None, :]), 0.0)
    b_M = tl.where(m_intra, b_cb * decay_mat, 0.0)
    decay_end = tl.where(m_end, tl.exp(g_last - g_cs), 0.0)
    exp_off = tl.where(m_off, tl.exp(g_cs), 0.0)

    ddt_from_x = tl.zeros([BT], dtype=tl.float32)
    dD_acc = 0.0
    dot_hh = 0.0
    dL_M_acc = tl.zeros([BT, BT], dtype=tl.float32)
    dg_off = tl.zeros([BT], dtype=tl.float32)
    u_end = tl.zeros([BT], dtype=tl.float32)

    for ip in range(0, tl.cdiv(P, BP)):
        offs_p = ip * BP + tl.arange(0, BP)
        mask_p = offs_p < P

        x_raw = tl.load(
            x_ptr + i_b * stride_x_b + t[:, None] * stride_x_t + i_h * stride_x_h + offs_p[None, :],
            mask=valid[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        dout_tile = tl.load(
            dout_ptr + i_b * stride_dout_b + t[:, None] * stride_dout_t + i_h * stride_dout_h + offs_p[None, :],
            mask=valid[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        x_scaled = x_raw * dt_c[:, None]
        if USE_BF16_DOT:
            dout_dot = dout_tile.to(tl.bfloat16)
            dx_diag = tl.dot(tl.trans(b_M).to(tl.bfloat16), dout_dot)
            dL_M_acc += b_M * tl.dot(dout_dot, tl.trans(x_scaled.to(tl.bfloat16)))
        else:
            dx_diag = tl.dot(tl.trans(b_M), dout_tile, input_precision="ieee")
            dL_M_acc += b_M * tl.dot(dout_tile, tl.trans(x_scaled), input_precision="ieee")

        b_off = tl.zeros([BT, BP], dtype=tl.float32)
        b_Bdh = tl.zeros([BT, BP], dtype=tl.float32)
        for ik in range(0, tl.cdiv(N, BK)):
            offs_k = ik * BK + tl.arange(0, BK)
            mask_k = offs_k < N
            c_tile = tl.load(
                C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k[None, :],
                mask=valid[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            b_tile = tl.load(
                B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_k[None, :],
                mask=valid[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            hs_tile = tl.load(
                h_starts_ptr + (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N + offs_k[None, :],
                mask=mask_p[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            dhe_tile = tl.load(
                dh_ends_ptr + (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N + offs_k[None, :],
                mask=mask_p[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            dot_hh += tl.sum(hs_tile * dhe_tile)
            if USE_BF16_DOT:
                b_off += tl.dot(c_tile.to(tl.bfloat16), tl.trans(hs_tile.to(tl.bfloat16)))
                b_Bdh += tl.dot(b_tile.to(tl.bfloat16), tl.trans(dhe_tile.to(tl.bfloat16)))
            else:
                b_off += tl.dot(c_tile, tl.trans(hs_tile), input_precision="ieee")
                b_Bdh += tl.dot(b_tile, tl.trans(dhe_tile), input_precision="ieee")

        dx_scaled = dx_diag + b_Bdh * decay_end[:, None]
        d_x_tile = dx_scaled * dt_c[:, None] + d_h * dout_tile
        tl.store(
            dx_ptr + i_b * stride_dx_b + t[:, None] * stride_dx_t + i_h * P + offs_p[None, :],
            d_x_tile,
            mask=valid[:, None] & mask_p[None, :],
        )

        ddt_from_x += tl.sum(dx_scaled * x_raw, axis=1)
        dD_acc += tl.sum(dout_tile * x_raw)
        dg_off += tl.sum(dout_tile * b_off, axis=1) * exp_off
        u_end += tl.sum(x_scaled * b_Bdh, axis=1) * decay_end

    d_chunk_decay = tl.where(span_all, tl.exp(g_last) * dot_hh, 0.0)

    dg_cs = dg_off + tl.sum(dL_M_acc, axis=1) - tl.sum(dL_M_acc, axis=0) - u_end
    add_last = tl.sum(u_end, axis=0) + d_chunk_decay
    dg_cs = tl.where(offs_l == last_idx, dg_cs + add_last, dg_cs)

    # Exact transpose of `g_cs[l] = sum_k same_doc_inc[l, k] * g[k]`.
    dg = tl.sum(tl.where(same_doc_inc, dg_cs[:, None], 0.0), axis=0)

    dA_chunk = tl.sum(dg * dt_c)
    ddt_clamped = ddt_from_x + dg * a_h

    dt_raw = tl.load(dt_raw_ptr + i_b * stride_dt_b + t * stride_dt_t + i_h, mask=valid, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        dt_raw = dt_raw + tl.load(dt_bias_ptr + i_h).to(tl.float32)
    if DT_SOFTPLUS:
        dt_sp = tl.where(dt_raw > 20.0, dt_raw, tl.log(1.0 + tl.exp(dt_raw)))
        sp_grad = tl.sigmoid(dt_raw)
    else:
        dt_sp = dt_raw
        sp_grad = 1.0
    in_clamp = (dt_sp >= dt_min) & valid
    if HAS_DT_MAX:
        in_clamp = in_clamp & (dt_sp <= dt_max)
    ddt_pre = tl.where(in_clamp, ddt_clamped * sp_grad, 0.0)

    tl.store(d_dt_ptr + ((i_b * T + t) * H + i_h), ddt_pre, mask=valid)
    tl.store(d_A_part_ptr + (i_b * NT + i_c) * H + i_h, dA_chunk)
    tl.store(d_D_part_ptr + (i_b * NT + i_c) * H + i_h, dD_acc)
    if HAS_DT_BIAS:
        tl.store(d_dt_bias_part_ptr + (i_b * NT + i_c) * H + i_h, tl.sum(ddt_pre))


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_dBC_bwd_kernel(
    x_ptr,
    dt_out_ptr,
    B_ptr,
    C_ptr,
    g_cs_ptr,
    seq_idx_ptr,
    h_starts_ptr,
    dh_ends_ptr,
    dout_ptr,
    dB_ptr,
    dC_ptr,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_B_b,
    stride_B_t,
    stride_B_g,
    stride_C_b,
    stride_C_t,
    stride_C_g,
    stride_seq_b,
    stride_seq_t,
    stride_dout_b,
    stride_dout_t,
    stride_dout_h,
    stride_dB_b,
    stride_dB_t,
    stride_dC_b,
    stride_dC_t,
    T,
    NT,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BK: tl.constexpr,
    NK: tl.constexpr,
    Q: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_bgk = tl.program_id(1).to(tl.int64)
    ik = i_bgk % NK
    i_bg = i_bgk // NK
    i_b = i_bg // G
    i_g = i_bg % G

    offs_l = tl.arange(0, BT)
    t = i_c * BT + offs_l
    valid = t < T
    last_idx = tl.minimum(BT, T - i_c * BT) - 1

    if HAS_SEQ_IDX:
        s_id = tl.load(seq_idx_ptr + i_b * stride_seq_b + t * stride_seq_t, mask=valid, other=-1)
        s_start = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT) * stride_seq_t)
        s_end = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT + last_idx) * stride_seq_t)
        m_intra = (
            (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :] & (s_id[:, None] == s_id[None, :])
        )
        m_off = valid & (s_id == s_start)
        m_end = valid & (s_id == s_end)
    else:
        m_intra = (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :]
        m_off = valid
        m_end = valid

    offs_k = ik * BK + tl.arange(0, BK)
    mask_k = offs_k < N
    b_tile = tl.load(
        B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_k[None, :],
        mask=valid[:, None] & mask_k[None, :],
        other=0.0,
    ).to(tl.float32)
    c_tile = tl.load(
        C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k[None, :],
        mask=valid[:, None] & mask_k[None, :],
        other=0.0,
    ).to(tl.float32)

    dB_acc = tl.zeros([BT, BK], dtype=tl.float32)
    dC_acc = tl.zeros([BT, BK], dtype=tl.float32)

    for q in range(0, Q):
        i_h = i_g * Q + q
        p_gcs = g_cs_ptr + ((i_b * NT + i_c) * H + i_h) * BT
        g_cs = tl.load(p_gcs + offs_l)
        g_last = tl.load(p_gcs + last_idx)
        dt_c = tl.load(dt_out_ptr + ((i_b * T + t) * H + i_h), mask=valid, other=0.0)
        decay_end = tl.where(m_end, tl.exp(g_last - g_cs), 0.0)
        exp_off = tl.where(m_off, tl.exp(g_cs), 0.0)
        decay_mat = tl.where(m_intra, tl.exp(g_cs[:, None] - g_cs[None, :]), 0.0)

        dM_sum = tl.zeros([BT, BT], dtype=tl.float32)
        for ip in range(0, tl.cdiv(P, BP)):
            offs_p = ip * BP + tl.arange(0, BP)
            mask_p = offs_p < P

            x_raw = tl.load(
                x_ptr + i_b * stride_x_b + t[:, None] * stride_x_t + i_h * stride_x_h + offs_p[None, :],
                mask=valid[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            dout_tile = tl.load(
                dout_ptr + i_b * stride_dout_b + t[:, None] * stride_dout_t + i_h * stride_dout_h + offs_p[None, :],
                mask=valid[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)

            x_scaled = x_raw * dt_c[:, None]
            x_dec = x_scaled * decay_end[:, None]
            dout_off = dout_tile * exp_off[:, None]

            hs_tile = tl.load(
                h_starts_ptr + (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N + offs_k[None, :],
                mask=mask_p[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            dhe_tile = tl.load(
                dh_ends_ptr + (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N + offs_k[None, :],
                mask=mask_p[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)

            if USE_BF16_DOT:
                dM_sum += tl.dot(dout_tile.to(tl.bfloat16), tl.trans(x_scaled.to(tl.bfloat16)))
                dC_acc += tl.dot(dout_off.to(tl.bfloat16), hs_tile.to(tl.bfloat16))
                dB_acc += tl.dot(x_dec.to(tl.bfloat16), dhe_tile.to(tl.bfloat16))
            else:
                dM_sum += tl.dot(dout_tile, tl.trans(x_scaled), input_precision="ieee")
                dC_acc += tl.dot(dout_off, hs_tile, input_precision="ieee")
                dB_acc += tl.dot(x_dec, dhe_tile, input_precision="ieee")

        dM_masked = tl.where(m_intra, dM_sum * decay_mat, 0.0)
        if USE_BF16_DOT:
            dC_acc += tl.dot(dM_masked.to(tl.bfloat16), b_tile.to(tl.bfloat16))
            dB_acc += tl.dot(tl.trans(dM_masked).to(tl.bfloat16), c_tile.to(tl.bfloat16))
        else:
            dC_acc += tl.dot(dM_masked, b_tile, input_precision="ieee")
            dB_acc += tl.dot(tl.trans(dM_masked), c_tile, input_precision="ieee")

    tl.store(
        dB_ptr + i_b * stride_dB_b + t[:, None] * stride_dB_t + i_g * N + offs_k[None, :],
        dB_acc,
        mask=valid[:, None] & mask_k[None, :],
    )
    tl.store(
        dC_ptr + i_b * stride_dC_b + t[:, None] * stride_dC_t + i_g * N + offs_k[None, :],
        dC_acc,
        mask=valid[:, None] & mask_k[None, :],
    )


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_dx_dg_bwd_v2_kernel(
    x_ptr,
    dt_raw_ptr,
    dt_out_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    dt_bias_ptr,
    g_cs_ptr,
    seq_idx_ptr,
    h_starts_ptr,
    dh_ends_ptr,
    cb_ptr,
    dout_ptr,
    dx_ptr,
    d_dt_ptr,
    d_A_part_ptr,
    d_D_part_ptr,
    d_dt_bias_part_ptr,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_dt_b,
    stride_dt_t,
    stride_B_b,
    stride_B_t,
    stride_B_g,
    stride_C_b,
    stride_C_t,
    stride_C_g,
    stride_seq_b,
    stride_seq_t,
    stride_dout_b,
    stride_dout_t,
    stride_dout_h,
    stride_dx_b,
    stride_dx_t,
    T,
    NT,
    dt_min,
    dt_max,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BK: tl.constexpr,
    TWO_K_TILES: tl.constexpr,
    Q: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_DT_MAX: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    ALIGNED_P8: tl.constexpr,
    ALIGNED_N8: tl.constexpr,
    A_IS_LOG: tl.constexpr = False,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b = i_bh // H
    i_h = i_bh % H
    i_g = i_h // Q

    if ALIGNED_P8:
        tl.assume(stride_x_b % 8 == 0)
        tl.assume(stride_x_t % 8 == 0)
        tl.assume(stride_x_h % 8 == 0)
        tl.assume(stride_dout_b % 8 == 0)
        tl.assume(stride_dout_t % 8 == 0)
        tl.assume(stride_dout_h % 8 == 0)
        tl.assume(stride_dx_b % 8 == 0)
        tl.assume(stride_dx_t % 8 == 0)
    if ALIGNED_N8:
        tl.assume(stride_B_b % 8 == 0)
        tl.assume(stride_B_t % 8 == 0)
        tl.assume(stride_B_g % 8 == 0)
        tl.assume(stride_C_b % 8 == 0)
        tl.assume(stride_C_t % 8 == 0)
        tl.assume(stride_C_g % 8 == 0)

    offs_l = tl.arange(0, BT)
    t = i_c * BT + offs_l
    valid = t < T
    last_idx = tl.minimum(BT, T - i_c * BT) - 1

    p_gcs = g_cs_ptr + ((i_b * NT + i_c) * H + i_h) * BT
    g_cs = tl.load(p_gcs + offs_l)
    g_last = tl.load(p_gcs + last_idx)
    dt_c = tl.load(dt_out_ptr + ((i_b * T + t) * H + i_h), mask=valid, other=0.0)
    a_h = tl.load(A_ptr + i_h).to(tl.float32)
    if A_IS_LOG:
        a_h = -tl.exp(a_h)
    d_h = tl.load(D_ptr + i_h).to(tl.float32)

    if HAS_SEQ_IDX:
        s_id = tl.load(seq_idx_ptr + i_b * stride_seq_b + t * stride_seq_t, mask=valid, other=-1)
        s_start = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT) * stride_seq_t)
        s_end = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT + last_idx) * stride_seq_t)
        span_all = s_start == s_end
        m_intra = (
            (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :] & (s_id[:, None] == s_id[None, :])
        )
        m_off = valid & (s_id == s_start)
        m_end = valid & (s_id == s_end)
    else:
        span_all = True
        m_intra = (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :]
        m_off = valid
        m_end = valid

    b_cb = tl.load(
        cb_ptr + ((i_b * NT + i_c) * G + i_g) * BT * BT + offs_l[:, None] * BT + offs_l[None, :],
    )

    decay_mat = tl.where(m_intra, tl.exp(g_cs[:, None] - g_cs[None, :]), 0.0)
    b_M = tl.where(m_intra, b_cb * decay_mat, 0.0)
    if USE_BF16_DOT:
        b_M_T_bf16 = tl.trans(b_M).to(tl.bfloat16)
    decay_end = tl.where(m_end, tl.exp(g_last - g_cs), 0.0)
    exp_off = tl.where(m_off, tl.exp(g_cs), 0.0)

    ddt_from_x = tl.zeros([BT], dtype=tl.float32)
    dD_acc = 0.0
    dot_hh = 0.0
    dg_intra = tl.zeros([BT], dtype=tl.float32)
    dg_off = tl.zeros([BT], dtype=tl.float32)
    u_end = tl.zeros([BT], dtype=tl.float32)

    c_row_base = C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g
    b_row_base = B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g

    for ip in range(0, tl.cdiv(P, BP)):
        offs_p = ip * BP + tl.arange(0, BP)
        if ALIGNED_P8:
            offs_p = tl.max_contiguous(tl.multiple_of(offs_p, 8), 8)
        mask_p = offs_p < P

        x_raw = tl.load(
            x_ptr + i_b * stride_x_b + t[:, None] * stride_x_t + i_h * stride_x_h + offs_p[None, :],
            mask=valid[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        dout_raw = tl.load(
            dout_ptr + i_b * stride_dout_b + t[:, None] * stride_dout_t + i_h * stride_dout_h + offs_p[None, :],
            mask=valid[:, None] & mask_p[None, :],
            other=0.0,
        )
        dout_tile = dout_raw.to(tl.float32)
        x_scaled = x_raw * dt_c[:, None]
        if USE_BF16_DOT:
            dout_dot = dout_raw.to(tl.bfloat16)
            dx_diag = tl.dot(b_M_T_bf16, dout_dot)
            dL_M = b_M * tl.dot(dout_dot, tl.trans(x_scaled.to(tl.bfloat16)))
        else:
            dx_diag = tl.dot(tl.trans(b_M), dout_tile, input_precision="ieee")
            dL_M = b_M * tl.dot(dout_tile, tl.trans(x_scaled), input_precision="ieee")
        # Fold [BT, BT] intra-chunk gradient into 1D [BT] immediately to free registers before the K loop.
        dg_intra += tl.sum(dL_M, axis=1) - tl.sum(dL_M, axis=0)

        h_base = (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N
        if TWO_K_TILES:
            offs_k0 = tl.arange(0, BK)
            offs_k1 = BK + tl.arange(0, BK)
            if ALIGNED_N8:
                offs_k0 = tl.max_contiguous(tl.multiple_of(offs_k0, 8), 8)
                offs_k1 = tl.max_contiguous(tl.multiple_of(offs_k1, 8), 8)
            mask_k0 = offs_k0 < N
            mask_k1 = offs_k1 < N

            if USE_BF16_DOT:
                hs_tile0 = tl.load(
                    h_starts_ptr + h_base + offs_k0[None, :],
                    mask=mask_p[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dhe_tile0 = tl.load(
                    dh_ends_ptr + h_base + offs_k0[None, :],
                    mask=mask_p[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dot_hh += tl.sum(hs_tile0.to(tl.float32) * dhe_tile0.to(tl.float32))
                c_tile0 = tl.load(
                    c_row_base + offs_k0[None, :],
                    mask=valid[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                b_tile0 = tl.load(
                    b_row_base + offs_k0[None, :],
                    mask=valid[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                b_off = tl.dot(c_tile0, tl.trans(hs_tile0))
                b_Bdh = tl.dot(b_tile0, tl.trans(dhe_tile0))

                hs_tile1 = tl.load(
                    h_starts_ptr + h_base + offs_k1[None, :],
                    mask=mask_p[:, None] & mask_k1[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dhe_tile1 = tl.load(
                    dh_ends_ptr + h_base + offs_k1[None, :],
                    mask=mask_p[:, None] & mask_k1[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dot_hh += tl.sum(hs_tile1.to(tl.float32) * dhe_tile1.to(tl.float32))
                c_tile1 = tl.load(
                    c_row_base + offs_k1[None, :],
                    mask=valid[:, None] & mask_k1[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                b_tile1 = tl.load(
                    b_row_base + offs_k1[None, :],
                    mask=valid[:, None] & mask_k1[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                b_off = tl.dot(c_tile1, tl.trans(hs_tile1), acc=b_off)
                b_Bdh = tl.dot(b_tile1, tl.trans(dhe_tile1), acc=b_Bdh)
            else:
                hs_tile0 = tl.load(
                    h_starts_ptr + h_base + offs_k0[None, :],
                    mask=mask_p[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.float32)
                dhe_tile0 = tl.load(
                    dh_ends_ptr + h_base + offs_k0[None, :],
                    mask=mask_p[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.float32)
                dot_hh += tl.sum(hs_tile0 * dhe_tile0)
                c_tile0 = tl.load(
                    c_row_base + offs_k0[None, :],
                    mask=valid[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_tile0 = tl.load(
                    b_row_base + offs_k0[None, :],
                    mask=valid[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_off = tl.dot(c_tile0, tl.trans(hs_tile0), input_precision="ieee")
                b_Bdh = tl.dot(b_tile0, tl.trans(dhe_tile0), input_precision="ieee")

                hs_tile1 = tl.load(
                    h_starts_ptr + h_base + offs_k1[None, :],
                    mask=mask_p[:, None] & mask_k1[None, :],
                    other=0.0,
                ).to(tl.float32)
                dhe_tile1 = tl.load(
                    dh_ends_ptr + h_base + offs_k1[None, :],
                    mask=mask_p[:, None] & mask_k1[None, :],
                    other=0.0,
                ).to(tl.float32)
                dot_hh += tl.sum(hs_tile1 * dhe_tile1)
                c_tile1 = tl.load(
                    c_row_base + offs_k1[None, :],
                    mask=valid[:, None] & mask_k1[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_tile1 = tl.load(
                    b_row_base + offs_k1[None, :],
                    mask=valid[:, None] & mask_k1[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_off = tl.dot(c_tile1, tl.trans(hs_tile1), acc=b_off, input_precision="ieee")
                b_Bdh = tl.dot(b_tile1, tl.trans(dhe_tile1), acc=b_Bdh, input_precision="ieee")
        else:
            b_off = tl.zeros([BT, BP], dtype=tl.float32)
            b_Bdh = tl.zeros([BT, BP], dtype=tl.float32)
            for ik in range(0, tl.cdiv(N, BK)):
                offs_k = ik * BK + tl.arange(0, BK)
                if ALIGNED_N8:
                    offs_k = tl.max_contiguous(tl.multiple_of(offs_k, 8), 8)
                mask_k = offs_k < N
                if USE_BF16_DOT:
                    hs_tile = tl.load(
                        h_starts_ptr + h_base + offs_k[None, :],
                        mask=mask_p[:, None] & mask_k[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.bfloat16)
                    dhe_tile = tl.load(
                        dh_ends_ptr + h_base + offs_k[None, :],
                        mask=mask_p[:, None] & mask_k[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.bfloat16)
                    dot_hh += tl.sum(hs_tile.to(tl.float32) * dhe_tile.to(tl.float32))
                    c_tile = tl.load(
                        c_row_base + offs_k[None, :],
                        mask=valid[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                    b_tile = tl.load(
                        b_row_base + offs_k[None, :],
                        mask=valid[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                    b_off = tl.dot(c_tile, tl.trans(hs_tile), acc=b_off)
                    b_Bdh = tl.dot(b_tile, tl.trans(dhe_tile), acc=b_Bdh)
                else:
                    hs_tile = tl.load(
                        h_starts_ptr + h_base + offs_k[None, :],
                        mask=mask_p[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dhe_tile = tl.load(
                        dh_ends_ptr + h_base + offs_k[None, :],
                        mask=mask_p[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dot_hh += tl.sum(hs_tile * dhe_tile)
                    c_tile = tl.load(
                        c_row_base + offs_k[None, :],
                        mask=valid[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_tile = tl.load(
                        b_row_base + offs_k[None, :],
                        mask=valid[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_off = tl.dot(c_tile, tl.trans(hs_tile), acc=b_off, input_precision="ieee")
                    b_Bdh = tl.dot(b_tile, tl.trans(dhe_tile), acc=b_Bdh, input_precision="ieee")

        dx_scaled = dx_diag + b_Bdh * decay_end[:, None]
        d_x_tile = dx_scaled * dt_c[:, None] + d_h * dout_tile
        tl.store(
            dx_ptr + i_b * stride_dx_b + t[:, None] * stride_dx_t + i_h * P + offs_p[None, :],
            d_x_tile,
            mask=valid[:, None] & mask_p[None, :],
        )

        ddt_from_x += tl.sum(dx_scaled * x_raw, axis=1)
        dD_acc += tl.sum(dout_tile * x_raw)
        dg_off += tl.sum(dout_tile * b_off, axis=1) * exp_off
        u_end += tl.sum(x_scaled * b_Bdh, axis=1) * decay_end

    d_chunk_decay = tl.where(span_all, tl.exp(g_last) * dot_hh, 0.0)

    dg_cs = dg_off + dg_intra - u_end
    add_last = tl.sum(u_end, axis=0) + d_chunk_decay
    dg_cs = tl.where(offs_l == last_idx, dg_cs + add_last, dg_cs)

    # Exact transpose of `g_cs[l] = sum_k same_doc_inc[l, k] * g[k]`.
    # Single-document chunks (98%+ of chunks) use a 1D reverse cumsum instead of a [BT, BT] matrix.
    if HAS_SEQ_IDX:
        if span_all:
            dg = tl.where(valid, tl.cumsum(tl.where(valid, dg_cs, 0.0), axis=0, reverse=True), 0.0)
        else:
            same_doc_inc = (s_id[:, None] == s_id[None, :]) & (offs_l[:, None] >= offs_l[None, :]) & valid[:, None]
            dg = tl.sum(tl.where(same_doc_inc, dg_cs[:, None], 0.0), axis=0)
    else:
        dg = tl.where(valid, tl.cumsum(tl.where(valid, dg_cs, 0.0), axis=0, reverse=True), 0.0)

    dA_chunk = tl.sum(dg * dt_c)
    ddt_clamped = ddt_from_x + dg * a_h

    dt_raw = tl.load(dt_raw_ptr + i_b * stride_dt_b + t * stride_dt_t + i_h, mask=valid, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        dt_raw = dt_raw + tl.load(dt_bias_ptr + i_h).to(tl.float32)
    if DT_SOFTPLUS:
        dt_sp = tl.where(dt_raw > 20.0, dt_raw, tl.log(1.0 + tl.exp(dt_raw)))
        sp_grad = tl.sigmoid(dt_raw)
    else:
        dt_sp = dt_raw
        sp_grad = 1.0
    in_clamp = (dt_sp >= dt_min) & valid
    if HAS_DT_MAX:
        in_clamp = in_clamp & (dt_sp <= dt_max)
    ddt_pre = tl.where(in_clamp, ddt_clamped * sp_grad, 0.0)

    tl.store(d_dt_ptr + ((i_b * T + t) * H + i_h), ddt_pre, mask=valid)
    tl.store(d_A_part_ptr + (i_b * NT + i_c) * H + i_h, dA_chunk)
    tl.store(d_D_part_ptr + (i_b * NT + i_c) * H + i_h, dD_acc)
    if HAS_DT_BIAS:
        tl.store(d_dt_bias_part_ptr + (i_b * NT + i_c) * H + i_h, tl.sum(ddt_pre))


@triton.jit(do_not_specialize=["T", "NT"])
def _ssd_dBC_bwd_v2_kernel(
    x_ptr,
    dt_out_ptr,
    B_ptr,
    C_ptr,
    g_cs_ptr,
    seq_idx_ptr,
    h_starts_ptr,
    dh_ends_ptr,
    dout_ptr,
    dB_ptr,
    dC_ptr,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_B_b,
    stride_B_t,
    stride_B_g,
    stride_C_b,
    stride_C_t,
    stride_C_g,
    stride_seq_b,
    stride_seq_t,
    stride_dout_b,
    stride_dout_t,
    stride_dout_h,
    stride_dB_b,
    stride_dB_t,
    stride_dC_b,
    stride_dC_t,
    T,
    NT,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BK: tl.constexpr,
    NK: tl.constexpr,
    TWO_K_TILES: tl.constexpr,
    Q: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    i_c = tl.program_id(0).to(tl.int64)
    if NK == 1:
        ik = 0
        i_bg = tl.program_id(1).to(tl.int64)
    else:
        i_bgk = tl.program_id(1).to(tl.int64)
        ik = i_bgk % NK
        i_bg = i_bgk // NK
    i_b = i_bg // G
    i_g = i_bg % G

    offs_l = tl.arange(0, BT)
    t = i_c * BT + offs_l
    valid = t < T
    last_idx = tl.minimum(BT, T - i_c * BT) - 1

    if HAS_SEQ_IDX:
        s_id = tl.load(seq_idx_ptr + i_b * stride_seq_b + t * stride_seq_t, mask=valid, other=-1)
        s_start = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT) * stride_seq_t)
        s_end = tl.load(seq_idx_ptr + i_b * stride_seq_b + (i_c * BT + last_idx) * stride_seq_t)
        m_intra = (
            (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :] & (s_id[:, None] == s_id[None, :])
        )
        m_off = valid & (s_id == s_start)
        m_end = valid & (s_id == s_end)
    else:
        m_intra = (offs_l[:, None] >= offs_l[None, :]) & valid[:, None] & valid[None, :]
        m_off = valid
        m_end = valid

    offs_k0 = ik * BK + tl.arange(0, BK)
    mask_k0 = offs_k0 < N
    dB_acc0 = tl.zeros([BT, BK], dtype=tl.float32)
    dC_acc0 = tl.zeros([BT, BK], dtype=tl.float32)
    if TWO_K_TILES:
        offs_k1 = (ik + 1) * BK + tl.arange(0, BK)
        mask_k1 = offs_k1 < N
        dB_acc1 = tl.zeros([BT, BK], dtype=tl.float32)
        dC_acc1 = tl.zeros([BT, BK], dtype=tl.float32)
    dM_group_acc = tl.zeros([BT, BT], dtype=tl.float32)

    for q in range(0, Q):
        i_h = i_g * Q + q
        p_gcs = g_cs_ptr + ((i_b * NT + i_c) * H + i_h) * BT
        g_cs = tl.load(p_gcs + offs_l)
        g_last = tl.load(p_gcs + last_idx)
        dt_c = tl.load(dt_out_ptr + ((i_b * T + t) * H + i_h), mask=valid, other=0.0)
        decay_end = tl.where(m_end, tl.exp(g_last - g_cs), 0.0)
        exp_off = tl.where(m_off, tl.exp(g_cs), 0.0)
        decay_mat = tl.where(m_intra, tl.exp(g_cs[:, None] - g_cs[None, :]), 0.0)

        dM_sum = tl.zeros([BT, BT], dtype=tl.float32)
        for ip in range(0, tl.cdiv(P, BP)):
            offs_p = ip * BP + tl.arange(0, BP)
            mask_p = offs_p < P

            x_raw = tl.load(
                x_ptr + i_b * stride_x_b + t[:, None] * stride_x_t + i_h * stride_x_h + offs_p[None, :],
                mask=valid[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            dout_raw = tl.load(
                dout_ptr + i_b * stride_dout_b + t[:, None] * stride_dout_t + i_h * stride_dout_h + offs_p[None, :],
                mask=valid[:, None] & mask_p[None, :],
                other=0.0,
            )
            dout_tile = dout_raw.to(tl.float32)

            x_scaled = x_raw * dt_c[:, None]
            x_dec = x_scaled * decay_end[:, None]
            dout_off = dout_tile * exp_off[:, None]

            h_base = (((i_b * NT + i_c) * H + i_h) * P + offs_p[:, None]) * N
            if USE_BF16_DOT:
                dout_dot = dout_raw.to(tl.bfloat16)
                dout_off_dot = dout_off.to(tl.bfloat16)
                x_dec_dot = x_dec.to(tl.bfloat16)
                dM_sum += tl.dot(dout_dot, tl.trans(x_scaled.to(tl.bfloat16)))
                hs_tile0 = tl.load(
                    h_starts_ptr + h_base + offs_k0[None, :],
                    mask=mask_p[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dhe_tile0 = tl.load(
                    dh_ends_ptr + h_base + offs_k0[None, :],
                    mask=mask_p[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dC_acc0 += tl.dot(dout_off_dot, hs_tile0)
                dB_acc0 += tl.dot(x_dec_dot, dhe_tile0)
                if TWO_K_TILES:
                    hs_tile1 = tl.load(
                        h_starts_ptr + h_base + offs_k1[None, :],
                        mask=mask_p[:, None] & mask_k1[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                    dhe_tile1 = tl.load(
                        dh_ends_ptr + h_base + offs_k1[None, :],
                        mask=mask_p[:, None] & mask_k1[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                    dC_acc1 += tl.dot(dout_off_dot, hs_tile1)
                    dB_acc1 += tl.dot(x_dec_dot, dhe_tile1)
            else:
                dM_sum += tl.dot(dout_tile, tl.trans(x_scaled), input_precision="ieee")
                hs_tile0 = tl.load(
                    h_starts_ptr + h_base + offs_k0[None, :],
                    mask=mask_p[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.float32)
                dhe_tile0 = tl.load(
                    dh_ends_ptr + h_base + offs_k0[None, :],
                    mask=mask_p[:, None] & mask_k0[None, :],
                    other=0.0,
                ).to(tl.float32)
                dC_acc0 += tl.dot(dout_off, hs_tile0, input_precision="ieee")
                dB_acc0 += tl.dot(x_dec, dhe_tile0, input_precision="ieee")
                if TWO_K_TILES:
                    hs_tile1 = tl.load(
                        h_starts_ptr + h_base + offs_k1[None, :],
                        mask=mask_p[:, None] & mask_k1[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dhe_tile1 = tl.load(
                        dh_ends_ptr + h_base + offs_k1[None, :],
                        mask=mask_p[:, None] & mask_k1[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dC_acc1 += tl.dot(dout_off, hs_tile1, input_precision="ieee")
                    dB_acc1 += tl.dot(x_dec, dhe_tile1, input_precision="ieee")

        dM_group_acc += tl.where(m_intra, dM_sum * decay_mat, 0.0)

    # Algebraic factoring: B and C are shared across all Q heads in the group, so the intra-chunk
    # GEMMs run once after the q loop instead of Q times, keeping B/C out of registers during the loop.
    if USE_BF16_DOT:
        dM_group_dot = dM_group_acc.to(tl.bfloat16)
        dM_group_T_dot = tl.trans(dM_group_dot)
        b_tile0 = tl.load(
            B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_k0[None, :],
            mask=valid[:, None] & mask_k0[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        c_tile0 = tl.load(
            C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k0[None, :],
            mask=valid[:, None] & mask_k0[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        dC_acc0 += tl.dot(dM_group_dot, b_tile0)
        dB_acc0 += tl.dot(dM_group_T_dot, c_tile0)
    else:
        dM_group_T = tl.trans(dM_group_acc)
        b_tile0 = tl.load(
            B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_k0[None, :],
            mask=valid[:, None] & mask_k0[None, :],
            other=0.0,
        ).to(tl.float32)
        c_tile0 = tl.load(
            C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k0[None, :],
            mask=valid[:, None] & mask_k0[None, :],
            other=0.0,
        ).to(tl.float32)
        dC_acc0 += tl.dot(dM_group_acc, b_tile0, input_precision="ieee")
        dB_acc0 += tl.dot(dM_group_T, c_tile0, input_precision="ieee")

    tl.store(
        dB_ptr + i_b * stride_dB_b + t[:, None] * stride_dB_t + i_g * N + offs_k0[None, :],
        dB_acc0,
        mask=valid[:, None] & mask_k0[None, :],
    )
    tl.store(
        dC_ptr + i_b * stride_dC_b + t[:, None] * stride_dC_t + i_g * N + offs_k0[None, :],
        dC_acc0,
        mask=valid[:, None] & mask_k0[None, :],
    )

    if TWO_K_TILES:
        if USE_BF16_DOT:
            b_tile1 = tl.load(
                B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_k1[None, :],
                mask=valid[:, None] & mask_k1[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            c_tile1 = tl.load(
                C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k1[None, :],
                mask=valid[:, None] & mask_k1[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            dC_acc1 += tl.dot(dM_group_dot, b_tile1)
            dB_acc1 += tl.dot(dM_group_T_dot, c_tile1)
        else:
            b_tile1 = tl.load(
                B_ptr + i_b * stride_B_b + t[:, None] * stride_B_t + i_g * stride_B_g + offs_k1[None, :],
                mask=valid[:, None] & mask_k1[None, :],
                other=0.0,
            ).to(tl.float32)
            c_tile1 = tl.load(
                C_ptr + i_b * stride_C_b + t[:, None] * stride_C_t + i_g * stride_C_g + offs_k1[None, :],
                mask=valid[:, None] & mask_k1[None, :],
                other=0.0,
            ).to(tl.float32)
            dC_acc1 += tl.dot(dM_group_acc, b_tile1, input_precision="ieee")
            dB_acc1 += tl.dot(dM_group_T, c_tile1, input_precision="ieee")

        tl.store(
            dB_ptr + i_b * stride_dB_b + t[:, None] * stride_dB_t + i_g * N + offs_k1[None, :],
            dB_acc1,
            mask=valid[:, None] & mask_k1[None, :],
        )
        tl.store(
            dC_ptr + i_b * stride_dC_b + t[:, None] * stride_dC_t + i_g * N + offs_k1[None, :],
            dC_acc1,
            mask=valid[:, None] & mask_k1[None, :],
        )


@triton.jit(do_not_specialize=["N_PART"])
def _ssd_reduce_param_grads_kernel(
    dA_part_ptr,
    dD_part_ptr,
    d_dt_bias_part_ptr,
    A_ptr,
    dA_ptr,
    dD_ptr,
    d_dt_bias_ptr,
    N_PART,
    H: tl.constexpr,
    BH: tl.constexpr,
    BR: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    A_IS_LOG: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_h = pid * BH + tl.arange(0, BH)
    mask_h = offs_h < H
    acc_a = tl.zeros([BH], dtype=tl.float32)
    acc_d = tl.zeros([BH], dtype=tl.float32)
    acc_b = tl.zeros([BH], dtype=tl.float32)

    for ir in range(0, tl.cdiv(N_PART, BR)):
        offs_r = (ir * BR + tl.arange(0, BR)).to(tl.int64)
        mask = (offs_r[:, None] < N_PART) & mask_h[None, :]
        offs = offs_r[:, None] * H + offs_h[None, :]
        acc_a += tl.sum(tl.load(dA_part_ptr + offs, mask=mask, other=0.0), axis=0)
        acc_d += tl.sum(tl.load(dD_part_ptr + offs, mask=mask, other=0.0), axis=0)
        if HAS_DT_BIAS:
            acc_b += tl.sum(tl.load(d_dt_bias_part_ptr + offs, mask=mask, other=0.0), axis=0)

    if A_IS_LOG:
        a_log = tl.load(A_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        acc_a = acc_a * (-tl.exp(a_log))
    tl.store(dA_ptr + offs_h, acc_a, mask=mask_h)
    tl.store(dD_ptr + offs_h, acc_d, mask=mask_h)
    if HAS_DT_BIAS:
        tl.store(d_dt_bias_ptr + offs_h, acc_b, mask=mask_h)


def _ensure_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _run_ssd_prep_and_states(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    use_bf16_dot: bool,
    a_is_log: bool = False,
):
    batch, seq_len, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2], B.shape[3]
    q_per_group = heads // groups
    nt = triton.cdiv(seq_len, _BT)

    dt_out = torch.empty((batch, seq_len, heads), device=hidden_states.device, dtype=torch.float32)
    g_cs = torch.empty((batch, nt, heads, _BT), device=hidden_states.device, dtype=torch.float32)
    state_dtype = torch.bfloat16 if (use_bf16_dot and nemotron_ssd_bf16_states_enabled()) else torch.float32
    h_starts = torch.empty((batch, nt, heads, head_dim, state_size), device=hidden_states.device, dtype=state_dtype)
    final_state = (
        torch.empty((batch, heads, head_dim, state_size), device=hidden_states.device, dtype=torch.float32)
        if return_final_states
        else None
    )

    dt_min = float(dt_limit[0])
    has_dt_max = math.isfinite(float(dt_limit[1]))
    dt_max = float(dt_limit[1]) if has_dt_max else 0.0
    dt_s0, dt_s1, _ = dt.stride()
    has_seq = seq_idx is not None
    seq_s0, seq_s1 = seq_idx.stride() if has_seq else (0, 0)
    seq_arg = seq_idx if has_seq else dt
    dt_bias_arg = dt_bias if dt_bias is not None else A
    dev_idx = hidden_states.device.index if hidden_states.device.index is not None else torch.cuda.current_device()
    fast_launch(
        _ssd_prep_fwd_kernel,
        (
            dt.dtype,
            A.dtype,
            dt_bias_arg.dtype,
            seq_arg.dtype,
            heads,
            _BT,
            dt_softplus,
            dt_bias is not None,
            has_dt_max,
            has_seq,
            a_is_log,
            tensor_spec_mask((dt, A, dt_bias_arg, seq_arg, dt_out, g_cs)),
            int_spec_mask((dt_s0, dt_s1, seq_s0, seq_s1)),
        ),
        (batch * nt, heads),
        (dt, A, dt_bias_arg, seq_arg, dt_out, g_cs, dt_s0, dt_s1, seq_s0, seq_s1, seq_len, nt, dt_min, dt_max),
        {
            "H": heads,
            "BT": _BT,
            "DT_SOFTPLUS": dt_softplus,
            "HAS_DT_BIAS": dt_bias is not None,
            "HAS_DT_MAX": has_dt_max,
            "HAS_SEQ_IDX": has_seq,
            "A_IS_LOG": a_is_log,
            "num_warps": 4,
        },
        dev_idx=dev_idx,
    )

    sm_count = _get_sm_count(hidden_states.device)
    bp = min(64, max(16, triton.next_power_of_2(head_dim)))
    bn = (
        128
        if (use_bf16_dot and batch * heads >= sm_count * 2 and state_size >= 128)
        else min(64, max(16, triton.next_power_of_2(state_size)))
    )
    state_fwd_stages = 2 if use_bf16_dot else 3
    np_tiles = triton.cdiv(head_dim, bp)
    nn_tiles = triton.cdiv(state_size, bn)
    x_s0, x_s1, x_s2, _ = hidden_states.stride()
    b_s0, b_s1, b_s2, _ = B.stride()
    has_init = initial_states is not None
    init_s0, init_s1, init_s2, _ = initial_states.stride() if has_init else (0, 0, 0, 0)
    init_arg = initial_states if has_init else hidden_states
    fs_arg = final_state if final_state is not None else hidden_states
    fast_launch(
        _ssd_state_fwd_kernel,
        (
            hidden_states.dtype,
            B.dtype,
            seq_arg.dtype,
            init_arg.dtype,
            h_starts.dtype,
            fs_arg.dtype,
            heads,
            groups,
            head_dim,
            state_size,
            _BT,
            bp,
            bn,
            np_tiles,
            nn_tiles,
            q_per_group,
            has_init,
            return_final_states,
            has_seq,
            use_bf16_dot,
            state_fwd_stages,
            tensor_spec_mask((hidden_states, dt_out, B, g_cs, seq_arg, init_arg, h_starts, fs_arg)),
            int_spec_mask((x_s0, x_s1, x_s2, b_s0, b_s1, b_s2, seq_s0, seq_s1, init_s0, init_s1, init_s2)),
        ),
        (batch * heads, np_tiles * nn_tiles),
        (
            hidden_states,
            dt_out,
            B,
            g_cs,
            seq_arg,
            init_arg,
            h_starts,
            fs_arg,
            x_s0,
            x_s1,
            x_s2,
            b_s0,
            b_s1,
            b_s2,
            seq_s0,
            seq_s1,
            init_s0,
            init_s1,
            init_s2,
            seq_len,
            nt,
        ),
        {
            "H": heads,
            "G": groups,
            "P": head_dim,
            "N": state_size,
            "BT": _BT,
            "BP": bp,
            "BN": bn,
            "NP": np_tiles,
            "NN": nn_tiles,
            "Q": q_per_group,
            "HAS_INIT_STATE": has_init,
            "RETURN_FINAL_STATE": return_final_states,
            "HAS_SEQ_IDX": has_seq,
            "USE_BF16_DOT": use_bf16_dot,
            "num_warps": 4,
            "num_stages": state_fwd_stages,
        },
        dev_idx=dev_idx,
    )
    return dt_out, g_cs, h_starts, final_state


def _run_ssd_cb(
    B: torch.Tensor,
    C: torch.Tensor,
    seq_len: int,
    nt: int,
    use_bf16_dot: bool,
    bp: int,
) -> torch.Tensor:
    batch, _, groups, state_size = B.shape
    cb = torch.empty((batch, nt, groups, _BT, _BT), device=B.device, dtype=torch.float32)
    bk = min(64, max(16, triton.next_power_of_2(state_size)))
    num_warps = 8 if (_BT >= 64 and bp >= 64) else 4
    b_s0, b_s1, b_s2, _ = B.stride()
    c_s0, c_s1, c_s2, _ = C.stride()
    fast_launch(
        _ssd_cb_kernel,
        (
            B.dtype,
            C.dtype,
            groups,
            state_size,
            _BT,
            bk,
            use_bf16_dot,
            num_warps,
            tensor_spec_mask((B, C, cb)),
            int_spec_mask((b_s0, b_s1, b_s2, c_s0, c_s1, c_s2)),
        ),
        (nt, batch * groups),
        (B, C, cb, b_s0, b_s1, b_s2, c_s0, c_s1, c_s2, seq_len, nt),
        {"G": groups, "N": state_size, "BT": _BT, "BK": bk, "USE_BF16_DOT": use_bf16_dot, "num_warps": num_warps},
        dev_idx=B.device.index if B.device.index is not None else torch.cuda.current_device(),
    )
    return cb


def _ssd_forward_core(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias_c: torch.Tensor | None,
    init_c: torch.Tensor | None,
    seq_c: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    cast_free: bool,
    use_bf16_dot: bool,
    a_is_log: bool = False,
):
    batch, seq_len, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2], B.shape[3]
    nt = triton.cdiv(seq_len, _BT)

    dt_out, g_cs, h_starts, final_state = _run_ssd_prep_and_states(
        hidden_states,
        dt,
        A,
        B,
        dt_bias_c,
        init_c,
        seq_c,
        dt_softplus,
        dt_limit,
        return_final_states,
        use_bf16_dot,
        a_is_log=a_is_log,
    )

    out_dtype = hidden_states.dtype if cast_free else torch.float32
    if cast_free:
        _KERNEL_HITS["ssd_cast_free_out"] += 1
    out = torch.empty((batch, seq_len, heads, head_dim), device=hidden_states.device, dtype=out_dtype)
    bp = min(64, max(16, triton.next_power_of_2(head_dim)))
    bk = (
        min(128, max(16, triton.next_power_of_2(state_size)))
        if use_bf16_dot
        else min(64, max(16, triton.next_power_of_2(state_size)))
    )
    num_warps = 4 if use_bf16_dot else (8 if (_BT >= 64 and bp >= 64) else 4)
    num_stages_out = 2 if use_bf16_dot else 3
    cb = _run_ssd_cb(B, C, seq_len, nt, use_bf16_dot, bp)
    x_s0, x_s1, x_s2, _ = hidden_states.stride()
    c_s0, c_s1, c_s2, _ = C.stride()
    aligned_p8 = (head_dim % 8 == 0) and (x_s0 % 8 == 0) and (x_s1 % 8 == 0) and (x_s2 % 8 == 0)
    aligned_n8 = (state_size % 8 == 0) and (c_s0 % 8 == 0) and (c_s1 % 8 == 0) and (c_s2 % 8 == 0)
    has_seq = seq_c is not None
    seq_s0, seq_s1 = seq_c.stride() if has_seq else (0, 0)
    seq_out_arg = seq_c if has_seq else dt
    fast_launch(
        _ssd_out_fwd_kernel,
        (
            hidden_states.dtype,
            C.dtype,
            D.dtype,
            seq_out_arg.dtype,
            h_starts.dtype,
            out.dtype,
            heads,
            groups,
            head_dim,
            state_size,
            _BT,
            bp,
            bk,
            has_seq,
            use_bf16_dot,
            aligned_p8,
            aligned_n8,
            num_warps,
            num_stages_out,
            tensor_spec_mask((hidden_states, dt_out, C, D, g_cs, seq_out_arg, h_starts, cb, out)),
            int_spec_mask((x_s0, x_s1, x_s2, c_s0, c_s1, c_s2, seq_s0, seq_s1)),
        ),
        (nt, batch * heads),
        (
            hidden_states,
            dt_out,
            C,
            D,
            g_cs,
            seq_out_arg,
            h_starts,
            cb,
            out,
            x_s0,
            x_s1,
            x_s2,
            c_s0,
            c_s1,
            c_s2,
            seq_s0,
            seq_s1,
            seq_len,
            nt,
        ),
        {
            "H": heads,
            "G": groups,
            "P": head_dim,
            "N": state_size,
            "BT": _BT,
            "BP": bp,
            "BK": bk,
            "Q": heads // groups,
            "HAS_SEQ_IDX": has_seq,
            "USE_BF16_DOT": use_bf16_dot,
            "ALIGNED_P8": aligned_p8,
            "ALIGNED_N8": aligned_n8,
            "num_warps": num_warps,
            "num_stages": num_stages_out,
        },
        dev_idx=hidden_states.device.index if hidden_states.device.index is not None else torch.cuda.current_device(),
    )
    return out, final_state, dt_out, g_cs, h_starts, cb


def _ssd_backward_core(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias_c: torch.Tensor | None,
    init_c: torch.Tensor | None,
    seq_c: torch.Tensor | None,
    dout: torch.Tensor,
    d_final_state: torch.Tensor | None,
    dx: torch.Tensor,
    dB: torch.Tensor,
    dC: torch.Tensor,
    *,
    dt_out: torch.Tensor | None,
    g_cs: torch.Tensor | None,
    h_starts: torch.Tensor | None,
    cb: torch.Tensor | None,
    has_saved_states: bool,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    use_bf16_dot: bool,
    cast_free: bool,
    a_is_log: bool = False,
):
    batch, seq_len, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2], B.shape[3]
    q_per_group = heads // groups
    nt = triton.cdiv(seq_len, _BT)
    sm_count = _get_sm_count(hidden_states.device)
    bp = min(64, max(16, triton.next_power_of_2(head_dim)))
    bn = (
        128
        if (use_bf16_dot and batch * heads >= sm_count * 2 and state_size >= 128)
        else min(64, max(16, triton.next_power_of_2(state_size)))
    )
    state_bwd_stages = 2 if bn >= 128 else 3
    bk = min(64, max(16, triton.next_power_of_2(state_size)))
    num_warps_block = 8 if (_BT >= 64 and bp >= 64) else 4

    if not has_saved_states:
        dt_out, g_cs, h_starts, _ = _run_ssd_prep_and_states(
            hidden_states,
            dt,
            A,
            B,
            dt_bias_c,
            init_c,
            seq_c,
            dt_softplus,
            dt_limit,
            False,
            use_bf16_dot,
            a_is_log=a_is_log,
        )
        cb = _run_ssd_cb(B, C, seq_len, nt, use_bf16_dot, bp)

    dh_state_dtype = torch.bfloat16 if (use_bf16_dot and nemotron_ssd_bf16_states_enabled()) else torch.float32
    dh_ends = torch.empty((batch, nt, heads, head_dim, state_size), device=hidden_states.device, dtype=dh_state_dtype)
    d_init = (
        torch.empty((batch, heads, head_dim, state_size), device=hidden_states.device, dtype=init_c.dtype)
        if init_c is not None
        else None
    )

    np_tiles = triton.cdiv(head_dim, bp)
    nn_tiles = triton.cdiv(state_size, bn)
    x_s0, x_s1, x_s2, _ = hidden_states.stride()
    dt_s0, dt_s1, _ = dt.stride()
    b_s0, b_s1, b_s2, _ = B.stride()
    c_s0, c_s1, c_s2, _ = C.stride()
    dout_s0, dout_s1, dout_s2, _ = dout.stride()
    dx_s0, dx_s1 = dx.stride(0), dx.stride(1)
    dB_s0, dB_s1 = dB.stride(0), dB.stride(1)
    dC_s0, dC_s1 = dC.stride(0), dC.stride(1)
    has_seq = seq_c is not None
    seq_s0, seq_s1 = seq_c.stride() if has_seq else (0, 0)
    seq_arg = seq_c if has_seq else dt
    has_dt_bias = dt_bias_c is not None
    dt_bias_arg = dt_bias_c if has_dt_bias else A

    dev_idx = hidden_states.device.index if hidden_states.device.index is not None else torch.cuda.current_device()
    dfs_arg = d_final_state if d_final_state is not None else hidden_states
    dinit_arg = d_init if d_init is not None else hidden_states
    fast_launch(
        _ssd_state_bwd_kernel,
        (
            dout.dtype,
            C.dtype,
            seq_arg.dtype,
            dfs_arg.dtype,
            dh_ends.dtype,
            dinit_arg.dtype,
            heads,
            head_dim,
            state_size,
            _BT,
            bp,
            bn,
            nn_tiles,
            q_per_group,
            init_c is not None,
            d_final_state is not None,
            has_seq,
            use_bf16_dot,
            state_bwd_stages,
            tensor_spec_mask((dout, C, g_cs, seq_arg, dfs_arg, dh_ends, dinit_arg)),
            int_spec_mask((dout_s0, dout_s1, dout_s2, c_s0, c_s1, c_s2, seq_s0, seq_s1)),
        ),
        (batch * heads, np_tiles * nn_tiles),
        (
            dout,
            C,
            g_cs,
            seq_arg,
            dfs_arg,
            dh_ends,
            dinit_arg,
            dout_s0,
            dout_s1,
            dout_s2,
            c_s0,
            c_s1,
            c_s2,
            seq_s0,
            seq_s1,
            seq_len,
            nt,
        ),
        {
            "H": heads,
            "P": head_dim,
            "N": state_size,
            "BT": _BT,
            "BP": bp,
            "BN": bn,
            "NN": nn_tiles,
            "Q": q_per_group,
            "HAS_INIT_STATE": init_c is not None,
            "HAS_D_FINAL_STATE": d_final_state is not None,
            "HAS_SEQ_IDX": has_seq,
            "USE_BF16_DOT": use_bf16_dot,
            "num_warps": 4,
            "num_stages": state_bwd_stages,
        },
        dev_idx=dev_idx,
    )

    d_dt = torch.empty((batch, seq_len, heads), device=hidden_states.device, dtype=dt.dtype)
    n_part = batch * nt
    if cast_free:
        n_kinds = 3 if has_dt_bias else 2
        param_parts = torch.empty((n_kinds, n_part, heads), device=hidden_states.device, dtype=torch.float32)
        dA_part = param_parts[0]
        dD_part = param_parts[1]
        d_dt_bias_part = param_parts[2] if has_dt_bias else dA_part
    else:
        dA_part = torch.empty((n_part, heads), device=hidden_states.device, dtype=torch.float32)
        dD_part = torch.empty((n_part, heads), device=hidden_states.device, dtype=torch.float32)
        d_dt_bias_part = (
            torch.empty((n_part, heads), device=hidden_states.device, dtype=torch.float32) if has_dt_bias else dA_part
        )

    has_dt_max = math.isfinite(float(dt_limit[1]))
    dt_max = float(dt_limit[1]) if has_dt_max else 0.0
    use_bwd_v2 = nemotron_ssd_bwd_v2_enabled()
    if use_bwd_v2:
        _KERNEL_HITS["ssd_bwd_v2"] += 1
        # Rolled K loop (two_k_tiles_dx=False) cuts register pressure in _ssd_dx_dg_bwd_v2_kernel (1.184x on H200);
        # _ssd_dBC_bwd_v2_kernel keeps two_k_tiles=True where NK=1 + 3-stage pipeline is fastest.
        two_k_tiles = bk < state_size <= 2 * bk
        two_k_tiles_dx = two_k_tiles and env_flag("HALO_NEMOTRON_SSD_DX_DG_TWO_K_TILES", False)
        aligned_p8 = (
            (head_dim % 8 == 0)
            and (x_s0 % 8 == 0)
            and (x_s1 % 8 == 0)
            and (x_s2 % 8 == 0)
            and (dout_s0 % 8 == 0)
            and (dout_s1 % 8 == 0)
            and (dout_s2 % 8 == 0)
            and (dx_s0 % 8 == 0)
            and (dx_s1 % 8 == 0)
        )
        aligned_n8 = (
            (state_size % 8 == 0)
            and (b_s0 % 8 == 0)
            and (b_s1 % 8 == 0)
            and (b_s2 % 8 == 0)
            and (c_s0 % 8 == 0)
            and (c_s1 % 8 == 0)
            and (c_s2 % 8 == 0)
        )
        v2_stages = 3 if use_bf16_dot else 2
        dx_dg_warps = env_non_negative_int("HALO_NEMOTRON_SSD_DX_DG_V2_WARPS", 4) or 4
        dx_dg_stages = env_non_negative_int("HALO_NEMOTRON_SSD_DX_DG_V2_STAGES", 2) or 2
        dt_min_f = float(dt_limit[0])
        fast_launch(
            _ssd_dx_dg_bwd_v2_kernel,
            (
                hidden_states.dtype,
                dt.dtype,
                A.dtype,
                B.dtype,
                C.dtype,
                D.dtype,
                dt_bias_arg.dtype,
                seq_arg.dtype,
                h_starts.dtype,
                dh_ends.dtype,
                dout.dtype,
                dx.dtype,
                d_dt.dtype,
                heads,
                groups,
                head_dim,
                state_size,
                _BT,
                bp,
                bk,
                two_k_tiles_dx,
                q_per_group,
                dt_softplus,
                has_dt_bias,
                has_dt_max,
                has_seq,
                use_bf16_dot,
                aligned_p8,
                aligned_n8,
                a_is_log,
                dx_dg_warps,
                dx_dg_stages,
                tensor_spec_mask(
                    (
                        hidden_states,
                        dt,
                        dt_out,
                        A,
                        B,
                        C,
                        D,
                        dt_bias_arg,
                        g_cs,
                        seq_arg,
                        h_starts,
                        dh_ends,
                        cb,
                        dout,
                        dx,
                        d_dt,
                        dA_part,
                        dD_part,
                        d_dt_bias_part,
                    )
                ),
                int_spec_mask(
                    (
                        x_s0,
                        x_s1,
                        x_s2,
                        dt_s0,
                        dt_s1,
                        b_s0,
                        b_s1,
                        b_s2,
                        c_s0,
                        c_s1,
                        c_s2,
                        seq_s0,
                        seq_s1,
                        dout_s0,
                        dout_s1,
                        dout_s2,
                        dx_s0,
                        dx_s1,
                    )
                ),
            ),
            (nt, batch * heads),
            (
                hidden_states,
                dt,
                dt_out,
                A,
                B,
                C,
                D,
                dt_bias_arg,
                g_cs,
                seq_arg,
                h_starts,
                dh_ends,
                cb,
                dout,
                dx,
                d_dt,
                dA_part,
                dD_part,
                d_dt_bias_part,
                x_s0,
                x_s1,
                x_s2,
                dt_s0,
                dt_s1,
                b_s0,
                b_s1,
                b_s2,
                c_s0,
                c_s1,
                c_s2,
                seq_s0,
                seq_s1,
                dout_s0,
                dout_s1,
                dout_s2,
                dx_s0,
                dx_s1,
                seq_len,
                nt,
                dt_min_f,
                dt_max,
            ),
            {
                "H": heads,
                "G": groups,
                "P": head_dim,
                "N": state_size,
                "BT": _BT,
                "BP": bp,
                "BK": bk,
                "TWO_K_TILES": two_k_tiles_dx,
                "Q": q_per_group,
                "DT_SOFTPLUS": dt_softplus,
                "HAS_DT_BIAS": has_dt_bias,
                "HAS_DT_MAX": has_dt_max,
                "HAS_SEQ_IDX": has_seq,
                "USE_BF16_DOT": use_bf16_dot,
                "ALIGNED_P8": aligned_p8,
                "ALIGNED_N8": aligned_n8,
                "A_IS_LOG": a_is_log,
                "num_warps": dx_dg_warps,
                "num_stages": dx_dg_stages,
            },
            dev_idx=dev_idx,
        )

        nk_grid = 1 if state_size <= 2 * bk else triton.cdiv(state_size, bk)
        fast_launch(
            _ssd_dBC_bwd_v2_kernel,
            (
                hidden_states.dtype,
                B.dtype,
                C.dtype,
                seq_arg.dtype,
                h_starts.dtype,
                dh_ends.dtype,
                dout.dtype,
                dB.dtype,
                dC.dtype,
                heads,
                groups,
                head_dim,
                state_size,
                _BT,
                bp,
                bk,
                nk_grid,
                two_k_tiles,
                q_per_group,
                has_seq,
                use_bf16_dot,
                num_warps_block,
                v2_stages,
                tensor_spec_mask((hidden_states, dt_out, B, C, g_cs, seq_arg, h_starts, dh_ends, dout, dB, dC)),
                int_spec_mask(
                    (
                        x_s0,
                        x_s1,
                        x_s2,
                        b_s0,
                        b_s1,
                        b_s2,
                        c_s0,
                        c_s1,
                        c_s2,
                        seq_s0,
                        seq_s1,
                        dout_s0,
                        dout_s1,
                        dout_s2,
                        dB_s0,
                        dB_s1,
                        dC_s0,
                        dC_s1,
                    )
                ),
            ),
            (nt, batch * groups * nk_grid),
            (
                hidden_states,
                dt_out,
                B,
                C,
                g_cs,
                seq_arg,
                h_starts,
                dh_ends,
                dout,
                dB,
                dC,
                x_s0,
                x_s1,
                x_s2,
                b_s0,
                b_s1,
                b_s2,
                c_s0,
                c_s1,
                c_s2,
                seq_s0,
                seq_s1,
                dout_s0,
                dout_s1,
                dout_s2,
                dB_s0,
                dB_s1,
                dC_s0,
                dC_s1,
                seq_len,
                nt,
            ),
            {
                "H": heads,
                "G": groups,
                "P": head_dim,
                "N": state_size,
                "BT": _BT,
                "BP": bp,
                "BK": bk,
                "NK": nk_grid,
                "TWO_K_TILES": two_k_tiles,
                "Q": q_per_group,
                "HAS_SEQ_IDX": has_seq,
                "USE_BF16_DOT": use_bf16_dot,
                "num_warps": num_warps_block,
                "num_stages": v2_stages,
            },
            dev_idx=dev_idx,
        )
    else:
        _ssd_dx_dg_bwd_kernel[(nt, batch * heads)](
            hidden_states,
            dt,
            dt_out,
            A,
            B,
            C,
            D,
            dt_bias_arg,
            g_cs,
            seq_arg,
            h_starts,
            dh_ends,
            cb,
            dout,
            dx,
            d_dt,
            dA_part,
            dD_part,
            d_dt_bias_part,
            x_s0,
            x_s1,
            x_s2,
            dt_s0,
            dt_s1,
            b_s0,
            b_s1,
            b_s2,
            c_s0,
            c_s1,
            c_s2,
            seq_s0,
            seq_s1,
            dout_s0,
            dout_s1,
            dout_s2,
            dx_s0,
            dx_s1,
            seq_len,
            nt,
            H=heads,
            G=groups,
            P=head_dim,
            N=state_size,
            BT=_BT,
            BP=bp,
            BK=bk,
            Q=q_per_group,
            dt_min=float(dt_limit[0]),
            dt_max=dt_max,
            DT_SOFTPLUS=dt_softplus,
            HAS_DT_BIAS=has_dt_bias,
            HAS_DT_MAX=has_dt_max,
            HAS_SEQ_IDX=has_seq,
            USE_BF16_DOT=use_bf16_dot,
            A_IS_LOG=a_is_log,
            num_warps=num_warps_block,
        )

        nk = triton.cdiv(state_size, bk)
        _ssd_dBC_bwd_kernel[(nt, batch * groups * nk)](
            hidden_states,
            dt_out,
            B,
            C,
            g_cs,
            seq_arg,
            h_starts,
            dh_ends,
            dout,
            dB,
            dC,
            x_s0,
            x_s1,
            x_s2,
            b_s0,
            b_s1,
            b_s2,
            c_s0,
            c_s1,
            c_s2,
            seq_s0,
            seq_s1,
            dout_s0,
            dout_s1,
            dout_s2,
            dB_s0,
            dB_s1,
            dC_s0,
            dC_s1,
            seq_len,
            nt,
            H=heads,
            G=groups,
            P=head_dim,
            N=state_size,
            BT=_BT,
            BP=bp,
            BK=bk,
            NK=nk,
            Q=q_per_group,
            HAS_SEQ_IDX=has_seq,
            USE_BF16_DOT=use_bf16_dot,
            A_IS_LOG=a_is_log,
            num_warps=num_warps_block,
        )

    if cast_free:
        _KERNEL_HITS["ssd_fused_param_reduce"] += 1
        dA = torch.empty((heads,), device=hidden_states.device, dtype=A.dtype)
        dD = torch.empty((heads,), device=hidden_states.device, dtype=D.dtype)
        d_dt_bias = (
            torch.empty((heads,), device=hidden_states.device, dtype=dt_bias_c.dtype)
            if dt_bias_c is not None
            else None
        )
        bh = min(16, max(1, triton.next_power_of_2(heads)))
        br_red = 64
        d_dtb_arg = d_dt_bias if d_dt_bias is not None else dA
        fast_launch(
            _ssd_reduce_param_grads_kernel,
            (
                A.dtype,
                dA.dtype,
                dD.dtype,
                d_dtb_arg.dtype,
                heads,
                bh,
                br_red,
                dt_bias_c is not None,
                a_is_log,
                tensor_spec_mask((dA_part, dD_part, d_dt_bias_part, A, dA, dD, d_dtb_arg)),
            ),
            (triton.cdiv(heads, bh),),
            (dA_part, dD_part, d_dt_bias_part, A, dA, dD, d_dtb_arg, n_part),
            {
                "H": heads,
                "BH": bh,
                "BR": br_red,
                "HAS_DT_BIAS": dt_bias_c is not None,
                "A_IS_LOG": a_is_log,
                "num_warps": 4,
            },
            dev_idx=dev_idx,
        )
    else:
        dA_f32 = dA_part.sum(dim=0)
        if a_is_log:
            dA_f32 = dA_f32 * (-torch.exp(A.float()))
        dA = dA_f32.to(A.dtype)
        dD = dD_part.sum(dim=0).to(D.dtype)
        d_dt_bias = d_dt_bias_part.sum(dim=0).to(dt_bias_c.dtype) if dt_bias_c is not None else None
    return d_dt, dA, dD, d_dt_bias, d_init


class _NemotronSSDChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        return_final_states: bool,
        grad_enabled: bool = False,
        a_is_log: bool = False,
    ):
        if hidden_states.stride(-1) != 1:
            hidden_states = hidden_states.contiguous()
        if dt.stride(-1) != 1:
            dt = dt.contiguous()
        if B.stride(-1) != 1:
            B = B.contiguous()
        if C.stride(-1) != 1:
            C = C.contiguous()
        if not A.is_contiguous():
            A = A.contiguous()
        if not D.is_contiguous():
            D = D.contiguous()
        dt_bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if dt_bias is not None else None
        init_c = (
            (initial_states if initial_states.stride(-1) == 1 else initial_states.contiguous())
            if initial_states is not None
            else None
        )
        seq_c = (seq_idx if seq_idx.is_contiguous() else seq_idx.contiguous()) if seq_idx is not None else None

        batch, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        cast_free, use_bf16_dot, save_states = _read_ssd_forward_flags(
            grad_enabled, batch, seq_len, hidden_states.dtype == torch.bfloat16
        )

        out, final_state, dt_out, g_cs, h_starts, cb = _ssd_forward_core(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias_c,
            init_c,
            seq_c,
            dt_softplus,
            dt_limit,
            return_final_states,
            cast_free,
            use_bf16_dot,
        )

        # Save dt_out/g_cs/h_starts/cb when grad is enabled and within the token cap so backward skips recomputing them.
        # Under reentrant GC Pass 1 caller grad_enabled is False (0 extra bytes persisted across layers);
        # above HALO_NEMOTRON_SSD_SAVE_STATES_MAX_TOKENS (default 16384), skip saving to avoid 1.61 GiB/layer h_starts.
        ctx.has_saved_states = save_states
        if save_states:
            ctx.save_for_backward(
                hidden_states,
                dt,
                A,
                B,
                C,
                D,
                dt_bias_c,
                init_c,
                seq_c,
                dt_out,
                g_cs,
                h_starts,
                cb,
            )
        else:
            ctx.save_for_backward(hidden_states, dt, A, B, C, D, dt_bias_c, init_c, seq_c)
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.use_bf16_dot = use_bf16_dot
        ctx.return_final_states = return_final_states
        ctx.cast_free = cast_free
        return (out, final_state) if return_final_states else out

    @staticmethod
    def backward(ctx, *grad_outputs):
        dout = grad_outputs[0]
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        d_final_state = None
        if ctx.return_final_states and grad_outputs[1] is not None:
            dfs = grad_outputs[1]
            d_final_state = dfs if dfs.stride(-1) == 1 else dfs.contiguous()
        if ctx.has_saved_states:
            (
                hidden_states,
                dt,
                A,
                B,
                C,
                D,
                dt_bias_c,
                init_c,
                seq_c,
                dt_out,
                g_cs,
                h_starts,
                cb,
            ) = ctx.saved_tensors
        else:
            hidden_states, dt, A, B, C, D, dt_bias_c, init_c, seq_c = ctx.saved_tensors
            dt_out = g_cs = h_starts = cb = None

        batch, seq_len, heads, head_dim = hidden_states.shape
        groups, state_size = B.shape[2], B.shape[3]
        dx = torch.empty((batch, seq_len, heads, head_dim), device=hidden_states.device, dtype=hidden_states.dtype)
        dB = torch.empty((batch, seq_len, groups, state_size), device=hidden_states.device, dtype=B.dtype)
        dC = torch.empty((batch, seq_len, groups, state_size), device=hidden_states.device, dtype=C.dtype)
        d_dt, dA, dD, d_dt_bias, d_init = _ssd_backward_core(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias_c,
            init_c,
            seq_c,
            dout,
            d_final_state,
            dx,
            dB,
            dC,
            dt_out=dt_out,
            g_cs=g_cs,
            h_starts=h_starts,
            cb=cb,
            has_saved_states=ctx.has_saved_states,
            dt_softplus=ctx.dt_softplus,
            dt_limit=ctx.dt_limit,
            use_bf16_dot=ctx.use_bf16_dot,
            cast_free=ctx.cast_free,
        )
        return dx, d_dt, dA, dB, dC, dD, d_dt_bias, d_init, None, None, None, None, None


def nemotron_ssd_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    seq_idx: torch.Tensor | None = None,
):
    """Fused Triton SSD chunk scan returning ``output`` (in ``hidden_states.dtype`` when cast-free is enabled, else
    float32) or ``(output, final_state)``."""
    _KERNEL_HITS["ssd"] += 1
    grad_enabled = torch.is_grad_enabled()
    return _NemotronSSDChunkScan.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        dt_softplus,
        dt_limit,
        return_final_states,
        grad_enabled,
    )


class _NemotronSSDSplitAndScan(torch.autograd.Function):
    """Zero-``chunk_cat`` SSD scan operating directly on packed ``xBC = [x | B | C]`` views in forward and writing
    ``dx``, ``dB``, ``dC`` strided directly into a single contiguous ``d_xBC`` buffer in backward."""

    @staticmethod
    def forward(
        ctx,
        xBC: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        heads: int,
        head_dim: int,
        groups: int,
        state_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        return_final_states: bool,
        grad_enabled: bool = False,
        a_is_log: bool = False,
    ):
        if xBC.stride(-1) != 1:
            xBC = xBC.contiguous()
        if dt.stride(-1) != 1:
            dt = dt.contiguous()
        if not A.is_contiguous():
            A = A.contiguous()
        if not D.is_contiguous():
            D = D.contiguous()
        dt_bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if dt_bias is not None else None
        init_c = (
            (initial_states if initial_states.stride(-1) == 1 else initial_states.contiguous())
            if initial_states is not None
            else None
        )
        seq_c = (seq_idx if seq_idx.is_contiguous() else seq_idx.contiguous()) if seq_idx is not None else None

        batch, seq_len, total_dim = xBC.shape
        d_inner = heads * head_dim
        gn = groups * state_size
        if total_dim != d_inner + 2 * gn:
            raise ValueError(f"xBC last dim {total_dim} != heads*head_dim + 2*groups*state_size ({d_inner + 2 * gn})")
        hidden_states = xBC[:, :, :d_inner].view(batch, seq_len, heads, head_dim)
        B = xBC[:, :, d_inner : d_inner + gn].view(batch, seq_len, groups, state_size)
        C = xBC[:, :, d_inner + gn :].view(batch, seq_len, groups, state_size)

        cast_free, use_bf16_dot, save_states = _read_ssd_forward_flags(
            grad_enabled, batch, seq_len, xBC.dtype == torch.bfloat16
        )

        out, final_state, dt_out, g_cs, h_starts, cb = _ssd_forward_core(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias_c,
            init_c,
            seq_c,
            dt_softplus,
            dt_limit,
            return_final_states,
            cast_free,
            use_bf16_dot,
            a_is_log=a_is_log,
        )

        ctx.has_saved_states = save_states
        if save_states:
            ctx.save_for_backward(xBC, dt, A, D, dt_bias_c, init_c, seq_c, dt_out, g_cs, h_starts, cb)
        else:
            ctx.save_for_backward(xBC, dt, A, D, dt_bias_c, init_c, seq_c)
        ctx.heads = heads
        ctx.head_dim = head_dim
        ctx.groups = groups
        ctx.state_size = state_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.use_bf16_dot = use_bf16_dot
        ctx.return_final_states = return_final_states
        ctx.cast_free = cast_free
        ctx.a_is_log = a_is_log
        return (out, final_state) if return_final_states else out

    @staticmethod
    def backward(ctx, *grad_outputs):
        dout = grad_outputs[0]
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        d_final_state = None
        if ctx.return_final_states and grad_outputs[1] is not None:
            dfs = grad_outputs[1]
            d_final_state = dfs if dfs.stride(-1) == 1 else dfs.contiguous()
        if ctx.has_saved_states:
            xBC, dt, A, D, dt_bias_c, init_c, seq_c, dt_out, g_cs, h_starts, cb = ctx.saved_tensors
        else:
            xBC, dt, A, D, dt_bias_c, init_c, seq_c = ctx.saved_tensors
            dt_out = g_cs = h_starts = cb = None

        batch, seq_len, total_dim = xBC.shape
        heads, head_dim, groups, state_size = ctx.heads, ctx.head_dim, ctx.groups, ctx.state_size
        d_inner = heads * head_dim
        gn = groups * state_size
        hidden_states = xBC[:, :, :d_inner].view(batch, seq_len, heads, head_dim)
        B = xBC[:, :, d_inner : d_inner + gn].view(batch, seq_len, groups, state_size)
        C = xBC[:, :, d_inner + gn :].view(batch, seq_len, groups, state_size)

        d_xBC = torch.empty((batch, seq_len, total_dim), device=xBC.device, dtype=xBC.dtype)
        dx = d_xBC[:, :, :d_inner].view(batch, seq_len, heads, head_dim)
        dB = d_xBC[:, :, d_inner : d_inner + gn].view(batch, seq_len, groups, state_size)
        dC = d_xBC[:, :, d_inner + gn :].view(batch, seq_len, groups, state_size)

        d_dt, dA, dD, d_dt_bias, d_init = _ssd_backward_core(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias_c,
            init_c,
            seq_c,
            dout,
            d_final_state,
            dx,
            dB,
            dC,
            dt_out=dt_out,
            g_cs=g_cs,
            h_starts=h_starts,
            cb=cb,
            has_saved_states=ctx.has_saved_states,
            dt_softplus=ctx.dt_softplus,
            dt_limit=ctx.dt_limit,
            use_bf16_dot=ctx.use_bf16_dot,
            cast_free=ctx.cast_free,
            a_is_log=ctx.a_is_log,
        )
        return (
            d_xBC,
            d_dt,
            dA,
            dD,
            d_dt_bias,
            d_init,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def nemotron_ssd_split_and_scan(
    xBC: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor | None,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
    a_is_log: bool = False,
):
    """Fused zero-``chunk_cat`` Triton SSD scan directly over packed ``xBC = [x | B | C]``."""
    _KERNEL_HITS["ssd"] += 1
    _KERNEL_HITS["mamba_zero_cat_ssd"] += 1
    grad_enabled = torch.is_grad_enabled()
    return _NemotronSSDSplitAndScan.apply(
        xBC,
        dt,
        A,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        heads,
        head_dim,
        groups,
        state_size,
        dt_softplus,
        dt_limit,
        return_final_states,
        grad_enabled,
        bool(a_is_log),
    )


# ---------------------------------------------------------------------------
# Kernel 3: Native-dtype 3-way last-dim split with single-pass Triton backward packer
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "s0_stride", "s1_stride", "s2_stride"])
def _pack3_last_dim_kernel(
    g0_ptr,
    g1_ptr,
    g2_ptr,
    dx_ptr,
    n_rows,
    s0_stride,
    s1_stride,
    s2_stride,
    S0: tl.constexpr,
    S1: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_G0: tl.constexpr,
    HAS_G1: tl.constexpr,
    HAS_G2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    c_start = pid_c * BLOCK_C
    offs = c_start + tl.arange(0, BLOCK_C)
    valid = offs < TOTAL
    out_dtype = dx_ptr.dtype.element_ty
    s01 = S0 + S1

    if c_start + BLOCK_C <= S0:
        if HAS_G0:
            vals = tl.load(g0_ptr + row * s0_stride + offs, mask=valid, other=0.0).to(out_dtype)
        else:
            vals = tl.zeros([BLOCK_C], dtype=out_dtype)
    elif (c_start >= S0) & (c_start + BLOCK_C <= s01):
        if HAS_G1:
            vals = tl.load(g1_ptr + row * s1_stride + (offs - S0), mask=valid, other=0.0).to(out_dtype)
        else:
            vals = tl.zeros([BLOCK_C], dtype=out_dtype)
    elif c_start >= s01:
        if HAS_G2:
            vals = tl.load(g2_ptr + row * s2_stride + (offs - s01), mask=valid, other=0.0).to(out_dtype)
        else:
            vals = tl.zeros([BLOCK_C], dtype=out_dtype)
    else:
        vals = tl.zeros([BLOCK_C], dtype=out_dtype)
        if HAS_G0:
            m0 = valid & (offs < S0)
            v0 = tl.load(g0_ptr + row * s0_stride + offs, mask=m0, other=0.0).to(out_dtype)
            vals = tl.where(m0, v0, vals)
        if HAS_G1:
            m1 = valid & (offs >= S0) & (offs < s01)
            v1 = tl.load(g1_ptr + row * s1_stride + (offs - S0), mask=m1, other=0.0).to(out_dtype)
            vals = tl.where(m1, v1, vals)
        if HAS_G2:
            m2 = valid & (offs >= s01)
            v2 = tl.load(g2_ptr + row * s2_stride + (offs - s01), mask=m2, other=0.0).to(out_dtype)
            vals = tl.where(m2, v2, vals)

    tl.store(dx_ptr + row * TOTAL + offs, vals, mask=valid)


def _as_2d_grad_slice(grad: torch.Tensor | None, n_rows: int, cols: int) -> torch.Tensor | None:
    if grad is None or cols == 0:
        return None
    if grad.stride(-1) != 1:
        grad = grad.contiguous()
    grad_2d = grad.reshape(n_rows, cols)
    if grad_2d.stride(-1) != 1:
        grad_2d = grad_2d.contiguous()
    return grad_2d


class _FastSplit3LastDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, s0: int, s1: int, s2: int):
        total = s0 + s1 + s2
        if x.shape[-1] != total:
            raise ValueError(f"fast_split3_last_dim expected last dim {total}, got {x.shape[-1]}")
        ctx.orig_shape = x.shape
        ctx.dtype = x.dtype
        ctx.device = x.device
        ctx.s0 = s0
        ctx.s1 = s1
        ctx.s2 = s2
        return x[..., :s0], x[..., s0 : s0 + s1], x[..., s0 + s1 :]

    @staticmethod
    def backward(ctx, g0: torch.Tensor | None, g1: torch.Tensor | None, g2: torch.Tensor | None):
        if g0 is None and g1 is None and g2 is None:
            return None, None, None, None
        orig_shape = ctx.orig_shape
        s0, s1, s2 = ctx.s0, ctx.s1, ctx.s2
        total = s0 + s1 + s2
        n_rows = math.prod(orig_shape[:-1])
        if n_rows == 0 or total == 0:
            return torch.empty(orig_shape, device=ctx.device, dtype=ctx.dtype), None, None, None

        g0_2d = _as_2d_grad_slice(g0, n_rows, s0)
        g1_2d = _as_2d_grad_slice(g1, n_rows, s1)
        g2_2d = _as_2d_grad_slice(g2, n_rows, s2)

        dx = torch.empty((n_rows, total), device=ctx.device, dtype=ctx.dtype)
        block_c = 1024
        _pack3_last_dim_kernel[(n_rows, triton.cdiv(total, block_c))](
            g0_2d if g0_2d is not None else dx,
            g1_2d if g1_2d is not None else dx,
            g2_2d if g2_2d is not None else dx,
            dx,
            n_rows,
            g0_2d.stride(0) if g0_2d is not None else 0,
            g1_2d.stride(0) if g1_2d is not None else 0,
            g2_2d.stride(0) if g2_2d is not None else 0,
            S0=s0,
            S1=s1,
            TOTAL=total,
            BLOCK_C=block_c,
            HAS_G0=g0_2d is not None,
            HAS_G1=g1_2d is not None,
            HAS_G2=g2_2d is not None,
            num_warps=8,
        )
        return dx.view(orig_shape), None, None, None


def fast_split3_last_dim(
    x: torch.Tensor,
    s0: int,
    s1: int,
    s2: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy 3-way split on the last dim with a single native-dtype Triton backward packer on CUDA."""
    if not x.is_cuda:
        return x.split((s0, s1, s2), dim=-1)
    _KERNEL_HITS["mamba_zero_cat_split3"] += 1
    return _FastSplit3LastDim.apply(x, s0, s1, s2)
