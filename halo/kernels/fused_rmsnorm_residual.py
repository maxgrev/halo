"""Fused vectorized Triton kernels for Nemotron-H's ``NemotronHRMSNorm`` and residual-add + RMSNorm.

Computes exact FP32 variance, reciprocal RMS, and FP32 weight multiplication before casting to the input dtype,
matching upstream ``NemotronHRMSNorm.forward`` (Gemma-style FP32 weight multiply) without materializing intermediate
FP32 tensors or launching 7-8 unfused eager ATen kernels per norm.

Backward uses a persistent strided CTA kernel that accumulates ``dw`` per CTA in registers and reduces partial
sums in a single small deterministic launch (zero float32 atomic contention).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.distributed.tensor import DTensor

from halo.env import env_flag
from halo.kernels.triton_launch import fast_launch, int_spec_mask, tensor_spec_mask

_MAX_FUSED_HIDDEN = 4096
_DEFAULT_SM_COUNT = 132
_SM_COUNT_CACHE: dict[int, int] = {}
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_RMSNORM_HITS = 0
_ADD_RMSNORM_HITS = 0


def fused_rmsnorm_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_NEMOTRON_FUSED_RMSNORM", True) and env_flag("HALO_NEMOTRON_KERNELS", True)


def get_fused_rmsnorm_hits() -> int:
    """Total CUDA Triton forward hits across ``fused_rmsnorm`` and ``fused_add_rmsnorm``."""
    return _RMSNORM_HITS + _ADD_RMSNORM_HITS


def get_fused_rmsnorm_hit_breakdown() -> dict[str, int]:
    """Per-op CUDA Triton forward hit counts."""
    return {"rmsnorm": _RMSNORM_HITS, "add_rmsnorm": _ADD_RMSNORM_HITS}


def reset_fused_rmsnorm_hits() -> None:
    """Zero the fused RMSNorm hit counters."""
    global _RMSNORM_HITS, _ADD_RMSNORM_HITS
    _RMSNORM_HITS = 0
    _ADD_RMSNORM_HITS = 0


def bump_fused_rmsnorm_hit(*, is_add: bool) -> None:
    """Increment fused RMSNorm / Add+RMSNorm hit counters from fused block callers."""
    global _RMSNORM_HITS, _ADD_RMSNORM_HITS
    if is_add:
        _ADD_RMSNORM_HITS += 1
    else:
        _RMSNORM_HITS += 1


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(idx).multi_processor_count or _DEFAULT_SM_COUNT
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def _num_warps_for_block(block_h: int) -> int:
    if block_h >= 2048:
        return 8
    if block_h >= 512:
        return 4
    return 2


def _as_2d(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """View ``(*leading, H)`` as ``(N, H)`` with unit last stride, copying only when non-contiguous."""
    orig_shape = tensor.shape
    hidden = orig_shape[-1]
    if tensor.ndim == 2:
        t2d = tensor if tensor.stride(1) == 1 else tensor.contiguous()
        return t2d, orig_shape
    if tensor.ndim == 1:
        t2d = (tensor if tensor.stride(0) == 1 else tensor.contiguous()).unsqueeze(0)
        return t2d, orig_shape
    if tensor.ndim == 3 and tensor.shape[0] == 1 and tensor.stride(2) == 1:
        return tensor.squeeze(0), orig_shape
    t2d = tensor.reshape(-1, hidden)
    if t2d.stride(1) != 1:
        t2d = t2d.contiguous()
    return t2d, orig_shape


def _is_aligned8(hidden: int, *tensors: torch.Tensor) -> bool:
    if hidden % 8 != 0:
        return False
    for tensor in tensors:
        if tensor.data_ptr() % 16 != 0:
            return False
        if tensor.ndim >= 2 and tensor.stride(0) % 8 != 0:
            return False
    return True


def _can_use_fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (x.is_cuda and weight.is_cuda and fused_rmsnorm_enabled()):
        return False
    if torch.compiler.is_compiling():
        return False
    if isinstance(x, DTensor) or isinstance(weight, DTensor):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        return False
    if x.ndim < 1 or weight.ndim != 1:
        return False
    hidden = x.shape[-1]
    return 0 < hidden <= _MAX_FUSED_HIDDEN and weight.shape[0] == hidden


def _can_use_fused_add_rmsnorm(residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (residual.is_cuda and delta.is_cuda and weight.is_cuda and fused_rmsnorm_enabled()):
        return False
    if torch.compiler.is_compiling():
        return False
    if isinstance(residual, DTensor) or isinstance(delta, DTensor) or isinstance(weight, DTensor):
        return False
    if residual.dtype not in _SUPPORTED_DTYPES or delta.dtype not in _SUPPORTED_DTYPES:
        return False
    if weight.dtype not in _SUPPORTED_DTYPES:
        return False
    if residual.ndim < 1 or residual.shape != delta.shape or weight.ndim != 1:
        return False
    hidden = residual.shape[-1]
    return 0 < hidden <= _MAX_FUSED_HIDDEN and weight.shape[0] == hidden


def _eager_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact FP32 reference matching ``NemotronHRMSNorm.forward``."""
    input_dtype = x.dtype
    x_f = x.to(torch.float32)
    variance = x_f.pow(2).mean(-1, keepdim=True)
    x_norm = x_f * torch.rsqrt(variance + eps)
    return (weight.to(torch.float32) * x_norm).to(input_dtype)


def _eager_add_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference for fused residual add + ``NemotronHRMSNorm``."""
    updated_residual = residual + delta
    normed = _eager_rmsnorm(updated_residual, weight, eps)
    return updated_residual, normed


@triton.jit(do_not_specialize=["n_rows"])
def _rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    stride_x,
    stride_y,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    if ALIGNED8:
        tl.assume(stride_x % 8 == 0)
        tl.assume(stride_y % 8 == 0)

    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    x_offs = row * stride_x + cols
    y_offs = row * stride_y + cols
    if ALIGNED8:
        x_offs = tl.multiple_of(x_offs, 8)
        y_offs = tl.multiple_of(y_offs, 8)

    x_f = tl.load(x_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x_f * x_f, axis=0) / HIDDEN
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)

    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x_f * rstd) * w_f
    tl.store(y_ptr + y_offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _add_rmsnorm_fwd_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    upd_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    stride_res,
    stride_delta,
    stride_upd,
    stride_y,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    if ALIGNED8:
        tl.assume(stride_res % 8 == 0)
        tl.assume(stride_delta % 8 == 0)
        tl.assume(stride_upd % 8 == 0)
        tl.assume(stride_y % 8 == 0)

    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    res_offs = row * stride_res + cols
    delta_offs = row * stride_delta + cols
    upd_offs = row * stride_upd + cols
    y_offs = row * stride_y + cols
    if ALIGNED8:
        res_offs = tl.multiple_of(res_offs, 8)
        delta_offs = tl.multiple_of(delta_offs, 8)
        upd_offs = tl.multiple_of(upd_offs, 8)
        y_offs = tl.multiple_of(y_offs, 8)

    res_f = tl.load(res_ptr + res_offs, mask=mask, other=0.0).to(tl.float32)
    delta_f = tl.load(delta_ptr + delta_offs, mask=mask, other=0.0).to(tl.float32)
    upd = (res_f + delta_f).to(upd_ptr.dtype.element_ty)
    tl.store(upd_ptr + upd_offs, upd, mask=mask)

    x_f = upd.to(tl.float32)
    var = tl.sum(x_f * x_f, axis=0) / HIDDEN
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)

    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x_f * rstd) * w_f
    tl.store(y_ptr + y_offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rmsnorm_apply_rstd_kernel(
    upd_ptr,
    w_ptr,
    rstd_ptr,
    y_ptr,
    n_rows,
    stride_upd,
    stride_y,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    """Recompute ``y = (upd * rstd) * w`` in FP32 using cached ``rstd`` (no variance reduction)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    if ALIGNED8:
        tl.assume(stride_upd % 8 == 0)
        tl.assume(stride_y % 8 == 0)

    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    upd_offs = row * stride_upd + cols
    y_offs = row * stride_y + cols
    if ALIGNED8:
        upd_offs = tl.multiple_of(upd_offs, 8)
        y_offs = tl.multiple_of(y_offs, 8)

    x_f = tl.load(upd_ptr + upd_offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x_f * rstd) * w_f
    tl.store(y_ptr + y_offs, y.to(y_ptr.dtype.element_ty), mask=mask)


def launch_rmsnorm_apply_rstd(upd2d: torch.Tensor, w_c: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """Recompute normalized ``y2d`` from ``(upd2d, w_c, rstd)`` without re-reducing variance."""
    n_rows, hidden = upd2d.shape
    if not upd2d.is_cuda:
        if n_rows == 0:
            return torch.empty((0, hidden), device=upd2d.device, dtype=upd2d.dtype)
        return ((upd2d.float() * rstd.unsqueeze(-1)) * w_c.float()).to(upd2d.dtype)
    y = torch.empty((n_rows, hidden), device=upd2d.device, dtype=upd2d.dtype)
    if n_rows > 0:
        block_h = max(16, triton.next_power_of_2(hidden))
        num_warps = _num_warps_for_block(block_h)
        aligned8 = _is_aligned8(hidden, upd2d, w_c, y)
        s_u, s_y = upd2d.stride(0), y.stride(0)
        fast_launch(
            _rmsnorm_apply_rstd_kernel,
            (
                upd2d.dtype,
                w_c.dtype,
                y.dtype,
                hidden,
                block_h,
                aligned8,
                num_warps,
                tensor_spec_mask((upd2d, w_c, rstd, y)),
                int_spec_mask((s_u, s_y)),
            ),
            (n_rows,),
            (upd2d, w_c, rstd, y, n_rows, s_u, s_y),
            {"HIDDEN": hidden, "BLOCK_H": block_h, "ALIGNED8": aligned8, "num_warps": num_warps},
            dev_idx=upd2d.device.index if upd2d.device.index is not None else torch.cuda.current_device(),
        )
    return y


@triton.jit(do_not_specialize=["n_rows"])
def _rmsnorm_bwd_dx_dw_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dupd_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    stride_x,
    stride_dy,
    stride_dupd,
    stride_dx,
    stride_dw_part,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED8: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    HAS_DUPD: tl.constexpr,
):
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    if ALIGNED8:
        tl.assume(stride_x % 8 == 0)
        tl.assume(stride_dy % 8 == 0)
        tl.assume(stride_dx % 8 == 0)
        tl.assume(stride_dw_part % 8 == 0)
        if HAS_DUPD:
            tl.assume(stride_dupd % 8 == 0)

    cols = tl.arange(0, BLOCK_H)
    if ALIGNED8:
        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
    mask = cols < HIDDEN
    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    if COMPUTE_DW:
        dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for row in range(pid, n_rows, num_ctas):
        row_i64 = row.to(tl.int64)
        x_offs = row_i64 * stride_x + cols
        dy_offs = row_i64 * stride_dy + cols
        if ALIGNED8:
            x_offs = tl.multiple_of(x_offs, 8)
            dy_offs = tl.multiple_of(dy_offs, 8)

        x_f = tl.load(x_ptr + x_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy_f = tl.load(dy_ptr + dy_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row_i64)

        x_norm = x_f * rstd
        if COMPUTE_DX:
            m = dy_f * w_f
            c = tl.sum(m * x_norm, axis=0) / HIDDEN
            dx = (m - x_norm * c) * rstd
            if HAS_DUPD:
                dupd_offs = row_i64 * stride_dupd + cols
                if ALIGNED8:
                    dupd_offs = tl.multiple_of(dupd_offs, 8)
                dupd_f = tl.load(dupd_ptr + dupd_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                dx = dx + dupd_f
            dx_offs = row_i64 * stride_dx + cols
            if ALIGNED8:
                dx_offs = tl.multiple_of(dx_offs, 8)
            tl.store(dx_ptr + dx_offs, dx.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        if COMPUTE_DW:
            dw_acc += dy_f * x_norm

    if COMPUTE_DW:
        dw_offs = pid.to(tl.int64) * stride_dw_part + cols
        if ALIGNED8:
            dw_offs = tl.multiple_of(dw_offs, 8)
        tl.store(dw_part_ptr + dw_offs, dw_acc, mask=mask)


@triton.jit(do_not_specialize=["n_partials"])
def _reduce_dw_kernel(
    dw_part_ptr,
    dw_ptr,
    n_partials,
    stride_part,
    HIDDEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    col_mask = cols < HIDDEN
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for ir in range(0, tl.cdiv(n_partials, BLOCK_R)):
        rows = (ir * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        mask = (rows[:, None] < n_partials) & col_mask[None, :]
        vals = tl.load(dw_part_ptr + rows[:, None] * stride_part + cols[None, :], mask=mask, other=0.0)
        acc += tl.sum(vals, axis=0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=col_mask)


def _launch_rmsnorm_bwd(
    x2d: torch.Tensor,
    w_c: torch.Tensor,
    rstd: torch.Tensor,
    dy2d: torch.Tensor,
    *,
    dupd2d: torch.Tensor | None,
    compute_dx: bool,
    compute_dw: bool,
    dx_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, hidden = x2d.shape
    dx = torch.empty((n_rows, hidden), device=x2d.device, dtype=dx_dtype) if compute_dx else None
    if n_rows == 0:
        dw = torch.zeros_like(w_c) if compute_dw else None
        return dx, dw

    block_h = max(16, triton.next_power_of_2(hidden))
    num_warps = 4 if block_h >= 512 else 2
    num_ctas = min(n_rows, _get_sm_count(x2d.device) * 8)
    dw_partial = torch.empty((num_ctas, hidden), device=x2d.device, dtype=torch.float32) if compute_dw else None

    aligned_tensors = [x2d, w_c, dy2d]
    if dx is not None:
        aligned_tensors.append(dx)
    if dw_partial is not None:
        aligned_tensors.append(dw_partial)
    if dupd2d is not None:
        aligned_tensors.append(dupd2d)
    aligned8 = _is_aligned8(hidden, *aligned_tensors)

    dupd_arg = dupd2d if dupd2d is not None else dy2d
    dx_arg = dx if dx is not None else x2d
    dw_part_arg = dw_partial if dw_partial is not None else w_c
    s_x, s_dy = x2d.stride(0), dy2d.stride(0)
    s_dupd = dupd2d.stride(0) if dupd2d is not None else 0
    s_dx = dx.stride(0) if dx is not None else 0
    s_dwp = dw_partial.stride(0) if dw_partial is not None else 0
    dev_idx = x2d.device.index if x2d.device.index is not None else torch.cuda.current_device()
    fast_launch(
        _rmsnorm_bwd_dx_dw_kernel,
        (
            x2d.dtype,
            w_c.dtype,
            dy2d.dtype,
            dupd_arg.dtype,
            dx_arg.dtype,
            dw_part_arg.dtype,
            hidden,
            block_h,
            aligned8,
            compute_dx,
            compute_dw,
            dupd2d is not None,
            num_warps,
            tensor_spec_mask((x2d, w_c, rstd, dy2d, dupd_arg, dx_arg, dw_part_arg)),
            int_spec_mask((s_x, s_dy, s_dupd, s_dx, s_dwp)),
        ),
        (num_ctas,),
        (
            x2d,
            w_c,
            rstd,
            dy2d,
            dupd_arg,
            dx_arg,
            dw_part_arg,
            n_rows,
            s_x,
            s_dy,
            s_dupd,
            s_dx,
            s_dwp,
        ),
        {
            "HIDDEN": hidden,
            "BLOCK_H": block_h,
            "ALIGNED8": aligned8,
            "COMPUTE_DX": compute_dx,
            "COMPUTE_DW": compute_dw,
            "HAS_DUPD": dupd2d is not None,
            "num_warps": num_warps,
        },
        dev_idx=dev_idx,
    )

    dw: torch.Tensor | None = None
    if dw_partial is not None:
        dw = torch.empty((hidden,), device=x2d.device, dtype=w_c.dtype)
        block_c = 64 if hidden > 256 else max(16, triton.next_power_of_2(hidden))
        s_part = dw_partial.stride(0)
        fast_launch(
            _reduce_dw_kernel,
            (
                dw_partial.dtype,
                dw.dtype,
                hidden,
                block_c,
                tensor_spec_mask((dw_partial, dw)),
                int_spec_mask((s_part,)),
            ),
            (triton.cdiv(hidden, block_c),),
            (dw_partial, dw, num_ctas, s_part),
            {"HIDDEN": hidden, "BLOCK_C": block_c, "BLOCK_R": 32, "num_warps": 4},
            dev_idx=dev_idx,
        )
    return dx, dw


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x2d, orig_shape = _as_2d(x)
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        n_rows, hidden = x2d.shape
        y = torch.empty((n_rows, hidden), device=x2d.device, dtype=x2d.dtype)
        rstd = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)

        if n_rows > 0:
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = _num_warps_for_block(block_h)
            aligned8 = _is_aligned8(hidden, x2d, w_c, y)
            s_x, s_y = x2d.stride(0), y.stride(0)
            fast_launch(
                _rmsnorm_fwd_kernel,
                (
                    x2d.dtype,
                    w_c.dtype,
                    y.dtype,
                    hidden,
                    block_h,
                    aligned8,
                    num_warps,
                    tensor_spec_mask((x2d, w_c, y, rstd)),
                    int_spec_mask((s_x, s_y)),
                ),
                (n_rows,),
                (x2d, w_c, y, rstd, n_rows, s_x, s_y, float(eps)),
                {"HIDDEN": hidden, "BLOCK_H": block_h, "ALIGNED8": aligned8, "num_warps": num_warps},
                dev_idx=x2d.device.index if x2d.device.index is not None else torch.cuda.current_device(),
            )

        ctx.save_for_backward(x2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dw = bool(ctx.needs_input_grad[1])
        if not (compute_dx or compute_dw):
            return None, None, None

        x2d, w_c, rstd = ctx.saved_tensors
        dy2d, _ = _as_2d(grad_out)
        dx, dw = _launch_rmsnorm_bwd(
            x2d,
            w_c,
            rstd,
            dy2d,
            dupd2d=None,
            compute_dx=compute_dx,
            compute_dw=compute_dw,
            dx_dtype=x2d.dtype,
        )
        return dx.view(ctx.orig_shape) if dx is not None else None, dw, None


class _FusedAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res2d, orig_shape = _as_2d(residual)
        delta2d, _ = _as_2d(delta)
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        n_rows, hidden = res2d.shape
        out_dtype = torch.promote_types(res2d.dtype, delta2d.dtype)
        upd = torch.empty((n_rows, hidden), device=res2d.device, dtype=out_dtype)
        y = torch.empty((n_rows, hidden), device=res2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=res2d.device, dtype=torch.float32)

        if n_rows > 0:
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = _num_warps_for_block(block_h)
            aligned8 = _is_aligned8(hidden, res2d, delta2d, w_c, upd, y)
            s_r, s_d, s_u, s_y = res2d.stride(0), delta2d.stride(0), upd.stride(0), y.stride(0)
            fast_launch(
                _add_rmsnorm_fwd_kernel,
                (
                    res2d.dtype,
                    delta2d.dtype,
                    w_c.dtype,
                    out_dtype,
                    hidden,
                    block_h,
                    aligned8,
                    num_warps,
                    tensor_spec_mask((res2d, delta2d, w_c, upd, y, rstd)),
                    int_spec_mask((s_r, s_d, s_u, s_y)),
                ),
                (n_rows,),
                (res2d, delta2d, w_c, upd, y, rstd, n_rows, s_r, s_d, s_u, s_y, float(eps)),
                {"HIDDEN": hidden, "BLOCK_H": block_h, "ALIGNED8": aligned8, "num_warps": num_warps},
                dev_idx=res2d.device.index if res2d.device.index is not None else torch.cuda.current_device(),
            )

        ctx.save_for_backward(upd, w_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        return upd.view(orig_shape), y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_upd: torch.Tensor | None, grad_normed: torch.Tensor | None):
        need_res = bool(ctx.needs_input_grad[0])
        need_delta = bool(ctx.needs_input_grad[1])
        need_w = bool(ctx.needs_input_grad[2])
        if (grad_upd is None and grad_normed is None) or not (need_res or need_delta or need_w):
            return None, None, None, None

        upd2d, w_c, rstd = ctx.saved_tensors
        compute_dx = need_res or need_delta
        if grad_normed is None:
            d_total = grad_upd.reshape(upd2d.shape) if compute_dx and grad_upd is not None else None
            dw = torch.zeros_like(w_c) if need_w else None
        else:
            dy2d, _ = _as_2d(grad_normed)
            dupd2d = _as_2d(grad_upd)[0] if (grad_upd is not None and compute_dx) else None
            d_total, dw = _launch_rmsnorm_bwd(
                upd2d,
                w_c,
                rstd,
                dy2d,
                dupd2d=dupd2d,
                compute_dx=compute_dx,
                compute_dw=need_w,
                dx_dtype=upd2d.dtype,
            )

        d_res: torch.Tensor | None = None
        d_delta: torch.Tensor | None = None
        if d_total is not None:
            if need_res and need_delta and ctx.res_dtype == ctx.delta_dtype:
                d_cast = d_total if d_total.dtype == ctx.res_dtype else d_total.to(ctx.res_dtype)
                d_res = d_cast.view(ctx.orig_shape)
                d_delta = d_res
            else:
                if need_res:
                    d_cast = d_total if d_total.dtype == ctx.res_dtype else d_total.to(ctx.res_dtype)
                    d_res = d_cast.view(ctx.orig_shape)
                if need_delta:
                    d_cast = d_total if d_total.dtype == ctx.delta_dtype else d_total.to(ctx.delta_dtype)
                    d_delta = d_cast.view(ctx.orig_shape)
        return d_res, d_delta, dw, None


class _FusedAddRMSNormWithRstd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res2d, orig_shape = _as_2d(residual)
        delta2d, _ = _as_2d(delta)
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        n_rows, hidden = res2d.shape
        out_dtype = torch.promote_types(res2d.dtype, delta2d.dtype)
        upd = torch.empty((n_rows, hidden), device=res2d.device, dtype=out_dtype)
        y = torch.empty((n_rows, hidden), device=res2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=res2d.device, dtype=torch.float32)

        if n_rows > 0:
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = _num_warps_for_block(block_h)
            aligned8 = _is_aligned8(hidden, res2d, delta2d, w_c, upd, y)
            s_r, s_d, s_u, s_y = res2d.stride(0), delta2d.stride(0), upd.stride(0), y.stride(0)
            fast_launch(
                _add_rmsnorm_fwd_kernel,
                (
                    res2d.dtype,
                    delta2d.dtype,
                    w_c.dtype,
                    out_dtype,
                    hidden,
                    block_h,
                    aligned8,
                    num_warps,
                    tensor_spec_mask((res2d, delta2d, w_c, upd, y, rstd)),
                    int_spec_mask((s_r, s_d, s_u, s_y)),
                ),
                (n_rows,),
                (res2d, delta2d, w_c, upd, y, rstd, n_rows, s_r, s_d, s_u, s_y, float(eps)),
                {"HIDDEN": hidden, "BLOCK_H": block_h, "ALIGNED8": aligned8, "num_warps": num_warps},
                dev_idx=res2d.device.index if res2d.device.index is not None else torch.cuda.current_device(),
            )

        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(upd, w_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        return upd.view(orig_shape), y.view(orig_shape), rstd

    @staticmethod
    def backward(ctx, grad_upd: torch.Tensor | None, grad_normed: torch.Tensor | None, _grad_rstd: torch.Tensor | None):
        return _FusedAddRMSNorm.backward(ctx, grad_upd, grad_normed)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute exact FP32-math RMSNorm matching ``NemotronHRMSNorm`` via Triton on CUDA, else eager."""
    if _can_use_fused_rmsnorm(x, weight):
        global _RMSNORM_HITS
        _RMSNORM_HITS += 1
        return _FusedRMSNorm.apply(x, weight, eps)
    return _eager_rmsnorm(x, weight, eps)


def fused_add_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``updated_residual = residual + delta`` and ``normed = rmsnorm(updated_residual, weight, eps)``."""
    if _can_use_fused_add_rmsnorm(residual, delta, weight):
        global _ADD_RMSNORM_HITS
        _ADD_RMSNORM_HITS += 1
        return _FusedAddRMSNorm.apply(residual, delta, weight, eps)
    return _eager_add_rmsnorm(residual, delta, weight, eps)


def fused_add_rmsnorm_with_rstd(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Like :func:`fused_add_rmsnorm`, also returning the non-differentiable per-row ``rstd`` tensor so downstream
    layers (e.g. EP MoE at 49k) can drop duplicate saved ``normed`` activations and recompute them via
    :func:`launch_rmsnorm_apply_rstd` with zero extra HBM."""
    if _can_use_fused_add_rmsnorm(residual, delta, weight):
        global _ADD_RMSNORM_HITS
        _ADD_RMSNORM_HITS += 1
        return _FusedAddRMSNormWithRstd.apply(residual, delta, weight, eps)
    upd = residual + delta
    x_f = upd.reshape(-1, upd.shape[-1]).float()
    rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1) + float(eps))
    normed = ((x_f * rstd.unsqueeze(-1)) * weight.float()).to(upd.dtype).view(upd.shape)
    return upd, normed, rstd.detach()
