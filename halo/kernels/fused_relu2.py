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

_RELU2_HITS = 0


def fused_relu2_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_FUSED_RELU2", True) and env_flag("HALO_NEMOTRON_KERNELS", True)


def get_fused_relu2_hits() -> int:
    return _RELU2_HITS


def reset_fused_relu2_hits() -> None:
    global _RELU2_HITS
    _RELU2_HITS = 0


def is_relu2_activation(act_fn: object) -> bool:
    """Bit-for-bit probe matching ``F.relu(x).square()``, latched at layer construction."""
    return _computes_exactly(act_fn, lambda x: F.relu(x).square(), "relu2")


@triton.jit(do_not_specialize=["n_rows"])
def _relu2_fwd_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    width,
    stride_x,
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
        pos = tl.maximum(x, 0.0)
        tl.store(out_ptr + row * width + cols, pos * pos, mask=mask)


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


class _FusedRelu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2d = _as_rows(x)
        n_rows, width = x2d.shape
        ctx.save_for_backward(x2d)
        ctx.shape = shape
        out = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        if n_rows > 0 and width > 0:
            grid, tile = _glu_launch(n_rows, width)
            _relu2_fwd_kernel[grid](x2d, out, n_rows, width, x2d.stride(0), **tile)
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x2d,) = ctx.saved_tensors
        n_rows, width = x2d.shape
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        if n_rows > 0 and width > 0:
            dout2d = _as_rows(grad_out)
            grid, tile = _glu_launch(n_rows, width)
            _relu2_bwd_kernel[grid](
                x2d,
                dout2d,
                dx,
                n_rows,
                width,
                x2d.stride(0),
                dout2d.stride(0),
                dx.stride(0),
                **tile,
            )
        return dx.view(ctx.shape)


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Compute ``relu(x).square()`` via fused Triton on CUDA when enabled, else eager with autocast off."""
    if x.is_cuda and fused_relu2_enabled():
        global _RELU2_HITS
        _RELU2_HITS += 1
        return _FusedRelu2.apply(x)
    with torch.amp.autocast(x.device.type, enabled=False) if x.is_cuda else nullcontext():
        return F.relu(x).square()
