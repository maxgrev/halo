"""Fused gateless ``relu2`` (``relu(x).square()``) Triton kernel pair for Nemotron-H experts and shared MLPs.

Computes the squaring in FP32 registers and stores directly in the input dtype (BF16/FP16/FP32) without
materializing the intermediate ReLU tensor or autocast FP32 upcast copies.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.fused_glu import _as_rows, _computes_exactly, _glu_launch
from halo.kernels.triton_launch import fast_launch, int_spec_mask, tensor_spec_mask

_RELU2_HITS = 0


def fused_relu2_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_FUSED_RELU2", True) and env_flag("HALO_NEMOTRON_KERNELS", True)


def fused_relu2_1d_enabled() -> bool:
    """Opt-in flat 1D relu2 kernels (default False): bit-exact but measured 1.7-3.4x slower than the 2D tiles on H200."""
    return env_flag("HALO_FUSED_RELU2_1D", False)


def get_fused_relu2_hits() -> int:
    return _RELU2_HITS


def reset_fused_relu2_hits() -> None:
    global _RELU2_HITS
    _RELU2_HITS = 0


@torch._dynamo.assume_constant_result
def _fused_relu2_enabled_const() -> bool:
    return fused_relu2_enabled()


def is_relu2_activation(act_fn: object) -> bool:
    """Bit-for-bit probe matching ``F.relu(x).square()``, latched at layer construction."""
    return _computes_exactly(act_fn, lambda x: F.relu(x).square(), "relu2")


_RELU2_1D_BLOCK = 2048


def _is_1d_aligned8(n_elements: int, *tensors: torch.Tensor) -> bool:
    return n_elements % 8 == 0 and all(t.data_ptr() % 16 == 0 for t in tensors)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_1d_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if ALIGNED8:
        tl.assume(n_elements % 8 == 0)
        offs = tl.multiple_of(offs, 8)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    pos = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, pos * pos, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_1d_kernel(
    x_ptr,
    dout_ptr,
    dx_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if ALIGNED8:
        tl.assume(n_elements % 8 == 0)
        offs = tl.multiple_of(offs, 8)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.where(x > 0.0, 2.0 * x * dout, 0.0)
    tl.store(dx_ptr + offs, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _relu2_fwd_kernel(
    x_ptr,
    out_ptr,
    active_rows_ptr,
    n_rows,
    width,
    stride_x,
    HAS_ACTIVE_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    ALIGNED8: tl.constexpr = False,
):
    if ALIGNED8:
        tl.assume(width % 8 == 0)
        tl.assume(stride_x % 8 == 0)
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    if ALIGNED8:
        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
    col_mask = cols < width
    if HAS_ACTIVE_ROWS:
        limit = tl.load(active_rows_ptr).to(tl.int64)
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        step = tl.num_programs(0).to(tl.int64) * ROWS
        while row0 < limit:
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < limit)
                x_off = row * stride_x
                o_off = row * width
                if ALIGNED8:
                    x_off = tl.multiple_of(x_off, 8)
                    o_off = tl.multiple_of(o_off, 8)
                    x = tl.load(x_ptr + x_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    pos = tl.maximum(x, 0.0)
                    tl.store(out_ptr + o_off + cols, pos * pos, mask=mask, eviction_policy="evict_first")
                else:
                    x = tl.load(x_ptr + x_off + cols, mask=mask, other=0.0).to(tl.float32)
                    pos = tl.maximum(x, 0.0)
                    tl.store(out_ptr + o_off + cols, pos * pos, mask=mask)
            row0 += step
        return
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x_off = row * stride_x
        o_off = row * width
        if ALIGNED8:
            x_off = tl.multiple_of(x_off, 8)
            o_off = tl.multiple_of(o_off, 8)
            x = tl.load(x_ptr + x_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            pos = tl.maximum(x, 0.0)
            tl.store(out_ptr + o_off + cols, pos * pos, mask=mask, eviction_policy="evict_first")
        else:
            x = tl.load(x_ptr + x_off + cols, mask=mask, other=0.0).to(tl.float32)
            pos = tl.maximum(x, 0.0)
            tl.store(out_ptr + o_off + cols, pos * pos, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _relu2_bwd_kernel(
    x_ptr,
    dout_ptr,
    dx_ptr,
    n_rows,
    width,
    stride_x,
    stride_dout,
    stride_dx,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dout, 0.0)
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


def _launch_relu2_fwd(x2d: torch.Tensor, active_rows_ptr: torch.Tensor | None = None) -> torch.Tensor:
    n_rows, width = x2d.shape
    out = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
    n_elements = n_rows * width
    if n_elements > 0:
        if active_rows_ptr is None and x2d.is_contiguous() and fused_relu2_1d_enabled():
            grid = (triton.cdiv(n_elements, _RELU2_1D_BLOCK),)
            aligned8 = _is_1d_aligned8(n_elements, x2d, out)
            _relu2_fwd_1d_kernel[grid](
                x2d,
                out,
                n_elements,
                BLOCK_SIZE=_RELU2_1D_BLOCK,
                ALIGNED8=aligned8,
                num_warps=8,
            )
        else:
            has_active = active_rows_ptr is not None
            s_x = x2d.stride(0)
            aligned8 = (
                width % 8 == 0
                and s_x % 8 == 0
                and (x2d.data_ptr() & 15) == 0
                and (out.data_ptr() & 15) == 0
            )
            if aligned8 and width >= 1024:
                block_m, rows, num_warps = 2048, 2, 8
                grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
                tile = {"BLOCK_M": block_m, "ROWS": rows, "num_warps": num_warps}
            else:
                grid, tile = _glu_launch(n_rows, width)
            if has_active:
                grid = (min(grid[0], 1024), grid[1])
            act_arg = active_rows_ptr if has_active else out
            fast_launch(
                _relu2_fwd_kernel,
                (
                    x2d.dtype,
                    act_arg.dtype,
                    has_active,
                    aligned8,
                    tile["BLOCK_M"],
                    tile["ROWS"],
                    tile.get("num_warps", 4),
                    tensor_spec_mask((x2d, out, act_arg)),
                    int_spec_mask((width, s_x)),
                ),
                grid,
                (x2d, out, act_arg, n_rows, width, s_x),
                {"HAS_ACTIVE_ROWS": has_active, "ALIGNED8": aligned8, **tile},
                dev_idx=(
                    x2d.device.index
                    if x2d.device.index is not None
                    else (torch.cuda.current_device() if x2d.is_cuda else -1)
                ),
            )
    return out


def _launch_relu2_bwd(x2d: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    n_rows, width = x2d.shape
    dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
    n_elements = n_rows * width
    if n_elements > 0:
        dout2d = _as_rows(grad_out)
        if x2d.is_contiguous() and dout2d.is_contiguous() and fused_relu2_1d_enabled():
            grid = (triton.cdiv(n_elements, _RELU2_1D_BLOCK),)
            aligned8 = _is_1d_aligned8(n_elements, x2d, dout2d, dx)
            _relu2_bwd_1d_kernel[grid](
                x2d,
                dout2d,
                dx,
                n_elements,
                BLOCK_SIZE=_RELU2_1D_BLOCK,
                ALIGNED8=aligned8,
                num_warps=8,
            )
        else:
            grid, tile = _glu_launch(n_rows, width)
            s_x, s_do, s_dx = x2d.stride(0), dout2d.stride(0), dx.stride(0)
            fast_launch(
                _relu2_bwd_kernel,
                (
                    x2d.dtype,
                    dout2d.dtype,
                    tile["BLOCK_M"],
                    tile["ROWS"],
                    tile.get("num_warps", 4),
                    tensor_spec_mask((x2d, dout2d, dx)),
                    int_spec_mask((width, s_x, s_do, s_dx)),
                ),
                grid,
                (x2d, dout2d, dx, n_rows, width, s_x, s_do, s_dx),
                tile,
                dev_idx=(
                    x2d.device.index
                    if x2d.device.index is not None
                    else (torch.cuda.current_device() if x2d.is_cuda else -1)
                ),
            )
    return dx


@torch.library.custom_op("halo::fused_relu2_fwd", mutates_args=())
def fused_relu2_op(x: torch.Tensor) -> torch.Tensor:
    """Opaque custom op for ``relu(x).square()`` so ``torch.compile`` traces zero graph breaks."""
    if not x.is_cuda:
        return F.relu(x).square().contiguous()
    global _RELU2_HITS
    _RELU2_HITS += 1
    shape = x.shape
    return _launch_relu2_fwd(_as_rows(x)).view(shape)


@fused_relu2_op.register_fake
def _fused_relu2_fwd_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("halo::fused_relu2_bwd", mutates_args=())
def _fused_relu2_bwd_op(x: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        x_f = x.float()
        return torch.where(x_f > 0.0, 2.0 * x_f * grad_out.float(), 0.0).to(x.dtype).contiguous()
    shape = x.shape
    return _launch_relu2_bwd(_as_rows(x), grad_out).view(shape)


@_fused_relu2_bwd_op.register_fake
def _fused_relu2_bwd_fake(x: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _fused_relu2_setup_context(ctx, inputs, output) -> None:
    (x,) = inputs
    ctx.save_for_backward(x)


def _fused_relu2_autograd_bwd(ctx, grad_out: torch.Tensor | None):
    if grad_out is None:
        return None
    (x,) = ctx.saved_tensors
    return _fused_relu2_bwd_op(x, grad_out)


fused_relu2_op.register_autograd(_fused_relu2_autograd_bwd, setup_context=_fused_relu2_setup_context)


class _FusedRelu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2d = _as_rows(x)
        ctx.save_for_backward(x2d)
        ctx.shape = shape
        return _launch_relu2_fwd(x2d).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x2d,) = ctx.saved_tensors
        return _launch_relu2_bwd(x2d, grad_out).view(ctx.shape)


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Compute ``relu(x).square()`` via fused Triton on CUDA when enabled, else eager with autocast off."""
    if torch.compiler.is_compiling():
        if x.is_cuda and _fused_relu2_enabled_const():
            return fused_relu2_op(x)
        with torch.amp.autocast(x.device.type, enabled=False) if x.is_cuda else nullcontext():
            return F.relu(x).square()
    if x.is_cuda and fused_relu2_enabled():
        global _RELU2_HITS
        _RELU2_HITS += 1
        return _FusedRelu2.apply(x)
    with torch.amp.autocast(x.device.type, enabled=False) if x.is_cuda else nullcontext():
        return F.relu(x).square()
