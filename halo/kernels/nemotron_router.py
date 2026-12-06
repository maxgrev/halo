"""Fused router for Nemotron-H MoE (BF16-input Triton Tensor-Core GEMM + Triton sigmoid/biased-top-k/renormalization).

Fuses the BF16-input router projection (``HALO_NEMOTRON_ROUTER_TRITON_GEMM``, default ``True``, saving ``flat`` in
native BF16 instead of materializing an FP32 copy and running Tensor-Core ``tf32x3``/``tf32``/``ieee``/``bf16`` GEMMs
with Split-K ``dW``) alongside the post-GEMM routing epilogue (sigmoid + selection-only bias + top-k + unbiased weight
renormalization + scaling) and its analytical backward.
"""

from __future__ import annotations

import contextlib
import logging
from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.distributed.tensor import DTensor

from halo.env import env_flag, env_non_negative_int, env_str
from halo.kernels.fused_rmsnorm_residual import launch_rmsnorm_apply_rstd
from halo.kernels.histogram import accumulate_bincount
from halo.kernels.triton_launch import fast_launch, int_spec_mask, tensor_spec_mask

logger = logging.getLogger(__name__)

_ROUTER_HITS = 0
_ROUTER_GEMM_HITS = 0
_VALID_ROUTER_PRECISIONS = frozenset({"tf32x3", "tf32", "ieee", "bf16"})
_WARNED_ROUTER_PRECISIONS: set[str] = set()


def nemotron_router_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_NEMOTRON_FUSED_ROUTER", env_flag("HALO_NEMOTRON_ROUTER", True)) and env_flag(
        "HALO_NEMOTRON_KERNELS", True
    )


def nemotron_fused_router_enabled() -> bool:
    """Backwards-compatible alias for ``nemotron_router_enabled()``."""
    return nemotron_router_enabled()


def nemotron_router_triton_gemm_enabled() -> bool:
    """Opt-in (default False) BF16-input Triton router GEMM: measured 0.55x vs cuBLAS FP32 on H200 and its dX kernel
    failed parity (rel err 0.35), so it stays off until reworked."""
    return env_flag("HALO_NEMOTRON_ROUTER_TRITON_GEMM", False)


def nemotron_router_bf16_fp32_mm_enabled() -> bool:
    """Default-on native ``torch.mm(bf16, bf16, out_dtype=float32)`` Tensor-Core router linear (4.3x at 4k, 10.5x at
    49k on Hopper with 100% top-k match and BF16 activation saving)."""
    return env_flag("HALO_NEMOTRON_ROUTER_BF16_FP32_MM", True) and nemotron_router_enabled()


def nemotron_router_bf16_save_enabled() -> bool:
    """Default-on cuBLAS FP32 router linear that saves the BF16 ``flat`` (not its FP32 copy) for backward."""
    return env_flag("HALO_NEMOTRON_ROUTER_BF16_SAVE", True)


def nemotron_router_bf16_save_min_tokens() -> int:
    """Minimum token count ``T`` at which ``_BF16SavedRouterLinear`` activates (default 8192).

    Small batches (<=8K) have ample HBM headroom and skip the backward BF16->FP32 recast (~1.66 ms/step);
    large batches (>8K, e.g. 49K) save ~505 MiB/layer of saved FP32 router activations.
    """
    return env_non_negative_int("HALO_NEMOTRON_ROUTER_BF16_SAVE_MIN_TOKENS", 8192)


def nemotron_router_tf32_enabled() -> bool:
    """Opt-in (default False) TF32 Tensor-Core GEMM for BF16-input FP32 router projections on SM >= 8.0.

    1x H200 calibration measured 0.98x at 4k and a top-k routing flip at 49k, so keep default OFF.
    """
    return (
        env_flag("HALO_NEMOTRON_ROUTER_TF32", False)
        and nemotron_router_enabled()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8
    )


@contextlib.contextmanager
def _tf32_matmul_context(enabled: bool):
    if not enabled or not torch.cuda.is_available():
        yield
        return
    matmul_backend = torch.backends.cuda.matmul
    if hasattr(matmul_backend, "fp32_precision"):
        prev_prec = matmul_backend.fp32_precision
        matmul_backend.fp32_precision = "tf32"
        try:
            yield
        finally:
            matmul_backend.fp32_precision = prev_prec
    else:
        prev_allow = matmul_backend.allow_tf32
        matmul_backend.allow_tf32 = True
        try:
            yield
        finally:
            matmul_backend.allow_tf32 = prev_allow


def nemotron_router_precision() -> str:
    """Precision mode for ``_NemotronRouterLinear``: ``tf32x3`` (default), ``tf32``, ``ieee``, or ``bf16``."""
    raw = env_str("HALO_NEMOTRON_ROUTER_PRECISION")
    if not raw or not raw.strip():
        return "tf32x3"
    mode = raw.strip().lower()
    if mode in _VALID_ROUTER_PRECISIONS:
        return mode
    if mode not in _WARNED_ROUTER_PRECISIONS:
        _WARNED_ROUTER_PRECISIONS.add(mode)
        logger.warning(
            f"Ignoring invalid HALO_NEMOTRON_ROUTER_PRECISION={raw!r} "
            f"(expected one of {sorted(_VALID_ROUTER_PRECISIONS)}); using 'tf32x3'."
        )
    return "tf32x3"


def get_nemotron_router_hits() -> int:
    return _ROUTER_HITS


def reset_nemotron_router_hits() -> None:
    global _ROUTER_HITS, _ROUTER_BF16_FP32_MM_HITS
    _ROUTER_HITS = 0
    _ROUTER_BF16_FP32_MM_HITS = 0


def get_nemotron_router_gemm_hits() -> int:
    return _ROUTER_GEMM_HITS


def reset_nemotron_router_gemm_hits() -> None:
    global _ROUTER_GEMM_HITS
    _ROUTER_GEMM_HITS = 0


_ROUTER_BF16_SAVE_HITS = 0
_ROUTER_BF16_FP32_MM_HITS = 0
_MM_OUT_DTYPE_FP32_SUPPORT: dict[int, bool] = {}


def get_nemotron_router_bf16_save_hits() -> int:
    return _ROUTER_BF16_SAVE_HITS


def reset_nemotron_router_bf16_save_hits() -> None:
    global _ROUTER_BF16_SAVE_HITS
    _ROUTER_BF16_SAVE_HITS = 0


def get_nemotron_router_bf16_fp32_mm_hits() -> int:
    return _ROUTER_BF16_FP32_MM_HITS


def reset_nemotron_router_bf16_fp32_mm_hits() -> None:
    global _ROUTER_BF16_FP32_MM_HITS
    _ROUTER_BF16_FP32_MM_HITS = 0


def _supports_mm_out_dtype_fp32(device: torch.device) -> bool:
    """Probe once per CUDA device whether ``torch.mm(bf16, bf16, out_dtype=torch.float32)`` is supported."""
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _MM_OUT_DTYPE_FP32_SUPPORT.get(idx)
    if cached is not None:
        return cached
    try:
        a = torch.zeros((2, 2), device=device, dtype=torch.bfloat16)
        b = torch.zeros((2, 2), device=device, dtype=torch.bfloat16)
        out = torch.mm(a, b, out_dtype=torch.float32)
        ok = out.dtype == torch.float32
    except Exception:
        ok = False
    _MM_OUT_DTYPE_FP32_SUPPORT[idx] = ok
    return ok


class _BF16ToFP32CublasRouterLinear(torch.autograd.Function):
    """Exact BF16-input -> FP32-output cuBLAS Tensor-Core router linear via ``torch.mm(..., out_dtype=float32)``.

    Saves ``flat`` in native BF16 (0 FP32 upcast copy), computes FP32 logits via Hopper WGMMA BF16->FP32 accumulation
    (100% top-k parity vs FP32 matmul at 4.3-10.5x speedup), and runs BF16 Tensor-Core GEMMs in backward.
    """

    @staticmethod
    def forward(ctx, flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        flat_c = flat.contiguous()
        w_c = weight.contiguous()
        with torch.amp.autocast("cuda", enabled=False):
            logits = torch.mm(flat_c, w_c.t(), out_dtype=torch.float32)
        ctx.save_for_backward(flat_c, w_c)
        return logits

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        flat_c, w_c = ctx.saved_tensors
        grad_flat = grad_weight = None
        with torch.amp.autocast("cuda", enabled=False):
            dl = grad_logits.to(flat_c.dtype)
            if ctx.needs_input_grad[0]:
                grad_flat = torch.mm(dl, w_c)
            if ctx.needs_input_grad[1]:
                grad_weight = torch.mm(dl.t(), flat_c)
        return grad_flat, grad_weight


class _BF16SavedRouterLinear(torch.autograd.Function):
    """``F.linear(flat.float(), weight.float())`` that saves ``flat`` in its own dtype instead of the FP32 copy autograd
    would keep (528 MB per MoE layer at 49k tokens). Backward re-casts it and runs the same cuBLAS FP32 (or TF32
    Tensor-Core) GEMMs as the stock autograd graph, then casts each gradient back to its input's dtype."""

    @staticmethod
    def forward(ctx, flat: torch.Tensor, weight: torch.Tensor, use_tf32: bool = False) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False), _tf32_matmul_context(use_tf32):
            logits = F.linear(flat.float(), weight.float())
        ctx.save_for_backward(flat, weight)
        ctx.use_tf32 = bool(use_tf32)
        return logits

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        flat, weight = ctx.saved_tensors
        grad_flat = grad_weight = None
        with torch.amp.autocast("cuda", enabled=False), _tf32_matmul_context(ctx.use_tf32):
            grad = grad_logits.float()
            if ctx.needs_input_grad[0]:
                grad_flat = grad.mm(weight.float())
                if grad_flat.dtype != flat.dtype:
                    grad_flat = grad_flat.to(flat.dtype)
            if ctx.needs_input_grad[1]:
                grad_weight = grad.t().mm(flat.float())
                if grad_weight.dtype != weight.dtype:
                    grad_weight = grad_weight.to(weight.dtype)
        return grad_flat, grad_weight, None


class _TF32RouterLinear(torch.autograd.Function):
    """Small-batch router linear running both forward and backward in TF32 Tensor Cores while saving ``flat_f`` and
    ``weight_f`` to avoid redundant backward BF16->FP32 recasts."""

    @staticmethod
    def forward(ctx, flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False), _tf32_matmul_context(True):
            flat_f = flat.float()
            weight_f = weight.float()
            logits = F.linear(flat_f, weight_f)
        ctx.save_for_backward(flat_f, weight_f)
        ctx.flat_dtype = flat.dtype
        ctx.weight_dtype = weight.dtype
        return logits

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        flat_f, weight_f = ctx.saved_tensors
        grad_flat = grad_weight = None
        with torch.amp.autocast("cuda", enabled=False), _tf32_matmul_context(True):
            grad = grad_logits.float()
            if ctx.needs_input_grad[0]:
                grad_flat = grad.mm(weight_f)
                if grad_flat.dtype != ctx.flat_dtype:
                    grad_flat = grad_flat.to(ctx.flat_dtype)
            if ctx.needs_input_grad[1]:
                grad_weight = grad.t().mm(flat_f)
                if grad_weight.dtype != ctx.weight_dtype:
                    grad_weight = grad_weight.to(ctx.weight_dtype)
        return grad_flat, grad_weight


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


def can_use_nemotron_router_triton_gemm(flat: torch.Tensor, weight: torch.Tensor) -> bool:
    """True when the BF16-input Triton router linear GEMM supports these inputs and is enabled."""
    if not (flat.is_cuda and weight.is_cuda and nemotron_router_triton_gemm_enabled()):
        return False
    if isinstance(flat, DTensor) or isinstance(weight, DTensor):
        return False
    if flat.dtype != torch.bfloat16 or weight.dtype not in (torch.bfloat16, torch.float32):
        return False
    if flat.ndim != 2 or weight.ndim != 2 or flat.shape[1] != weight.shape[1]:
        return False
    return flat.shape[0] > 0 and 1 <= weight.shape[0] <= 256 and flat.shape[1] >= 16


@triton.jit(do_not_specialize=["T", "stride_ft", "stride_we", "stride_lt"])
def _router_linear_fwd_kernel(
    flat_ptr,
    weight_ptr,
    logits_ptr,
    T,
    E,
    H,
    stride_ft,
    stride_we,
    stride_lt,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    INPUT_PREC: tl.constexpr,
    ALIGNED8: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    if ALIGNED8:
        tl.assume(stride_ft % 8 == 0)
        tl.assume(stride_we % 8 == 0)
        tl.assume(stride_lt % 8 == 0)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, 8), 8)
        offs_n = tl.max_contiguous(tl.multiple_of(offs_n, 8), 8)

    mask_m = offs_m < T
    mask_n = offs_n < E

    a_ptrs = flat_ptr + offs_m[:, None] * stride_ft + offs_k[None, :]
    b_ptrs = weight_ptr + offs_n[:, None].to(tl.int64) * stride_we + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_idx in range(0, tl.cdiv(H, BK)):
        if EVEN_K:
            a_raw = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b_raw = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            k_mask = (k_idx * BK + offs_k) < H
            a_raw = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
            b_raw = tl.load(b_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0.0)

        if USE_BF16_DOT:
            acc = tl.dot(a_raw.to(tl.bfloat16), tl.trans(b_raw.to(tl.bfloat16)), acc=acc)
        else:
            acc = tl.dot(a_raw.to(tl.float32), tl.trans(b_raw.to(tl.float32)), acc=acc, input_precision=INPUT_PREC)

        a_ptrs += BK
        b_ptrs += BK

    out_ptrs = logits_ptr + offs_m[:, None] * stride_lt + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["T", "stride_dlt", "stride_we", "stride_dxt"])
def _router_linear_dx_kernel(
    dlogits_ptr,
    weight_ptr,
    dx_ptr,
    T,
    E,
    H,
    stride_dlt,
    stride_we,
    stride_dxt,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    INPUT_PREC: tl.constexpr,
    ALIGNED8: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    if ALIGNED8:
        tl.assume(stride_dlt % 8 == 0)
        tl.assume(stride_we % 8 == 0)
        tl.assume(stride_dxt % 8 == 0)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, 8), 8)
        offs_n = tl.max_contiguous(tl.multiple_of(offs_n, 8), 8)

    mask_m = offs_m < T
    mask_n = offs_n < H

    a_ptrs = dlogits_ptr + offs_m[:, None] * stride_dlt + offs_k[None, :]
    b_ptrs = weight_ptr + offs_k[:, None].to(tl.int64) * stride_we + offs_n[None, :]
    b_step = (tl.zeros((), dtype=tl.int64) + BK) * stride_we

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_idx in range(0, tl.cdiv(E, BK)):
        if EVEN_K:
            a_raw = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b_raw = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            k_mask = (k_idx * BK + offs_k) < E
            a_raw = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
            b_raw = tl.load(b_ptrs, mask=k_mask[:, None] & mask_n[None, :], other=0.0)

        if USE_BF16_DOT:
            acc = tl.dot(a_raw.to(tl.bfloat16), b_raw.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(a_raw.to(tl.float32), b_raw.to(tl.float32), acc=acc, input_precision=INPUT_PREC)

        a_ptrs += BK
        b_ptrs += b_step

    out_ptrs = dx_ptr + offs_m[:, None] * stride_dxt + offs_n[None, :]
    tl.store(out_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["T", "k_step", "stride_dlt", "stride_ft", "stride_sk", "stride_om"])
def _router_linear_dw_kernel(
    dlogits_ptr,
    flat_ptr,
    out_ptr,
    T,
    E,
    H,
    k_step,
    stride_dlt,
    stride_ft,
    stride_sk,
    stride_om,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    INPUT_PREC: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2).to(tl.int64)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    if ALIGNED8:
        tl.assume(stride_dlt % 8 == 0)
        tl.assume(stride_ft % 8 == 0)
        tl.assume(stride_om % 8 == 0)
        offs_m = tl.max_contiguous(tl.multiple_of(offs_m, 8), 8)
        offs_n = tl.max_contiguous(tl.multiple_of(offs_n, 8), 8)

    mask_m = offs_m < E
    mask_n = offs_n < H

    k_start = pid_k * k_step
    k_end = tl.minimum(T, k_start + k_step)
    num_iters = tl.cdiv(tl.maximum(k_end - k_start, 0), BK).to(tl.int32)

    a_ptrs = dlogits_ptr + (k_start + offs_k[:, None].to(tl.int64)) * stride_dlt + offs_m[None, :]
    b_ptrs = flat_ptr + (k_start + offs_k[:, None].to(tl.int64)) * stride_ft + offs_n[None, :]
    a_step = (tl.zeros((), dtype=tl.int64) + BK) * stride_dlt
    b_step = (tl.zeros((), dtype=tl.int64) + BK) * stride_ft

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for it in range(0, num_iters):
        k_mask = (k_start + it * BK + offs_k) < k_end
        a_raw = tl.load(a_ptrs, mask=k_mask[:, None] & mask_m[None, :], other=0.0)
        b_raw = tl.load(b_ptrs, mask=k_mask[:, None] & mask_n[None, :], other=0.0)

        if USE_BF16_DOT:
            acc = tl.dot(tl.trans(a_raw.to(tl.bfloat16)), b_raw.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(tl.trans(a_raw.to(tl.float32)), b_raw.to(tl.float32), acc=acc, input_precision=INPUT_PREC)

        a_ptrs += a_step
        b_ptrs += b_step

    out_ptrs = out_ptr + pid_k * stride_sk + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["n_elems", "split_k"])
def _router_linear_dw_reduce_kernel(
    partials_ptr,
    dw_ptr,
    n_elems,
    split_k,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < n_elems
    stride_s = tl.zeros((), dtype=tl.int64) + n_elems
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for s in range(0, split_k):
        acc += tl.load(partials_ptr + s * stride_s + offs, mask=mask, other=0.0)
    tl.store(dw_ptr + offs, acc.to(dw_ptr.dtype.element_ty), mask=mask)


class _NemotronRouterLinear(torch.autograd.Function):
    """BF16-input router projection saving ``flat`` in native BF16 and running Tensor-Core Triton GEMMs."""

    @staticmethod
    def forward(ctx, flat: torch.Tensor, weight: torch.Tensor, precision: str) -> torch.Tensor:
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        if weight.stride(-1) != 1:
            weight = weight.contiguous()

        T, H = flat.shape
        E = weight.shape[0]
        logits = torch.empty((T, E), device=flat.device, dtype=torch.float32)

        use_bf16_dot = precision == "bf16"
        input_prec = "tf32x3" if use_bf16_dot else precision
        bm = 128
        bn = min(128, max(16, triton.next_power_of_2(E)))
        bk = 64 if H >= 64 else (32 if H >= 32 else 16)
        s_ft = flat.stride(0)
        s_we = weight.stride(0)
        s_lt = logits.stride(0)
        aligned8 = (H % 8 == 0) and (E % 8 == 0) and (s_ft % 8 == 0) and (s_we % 8 == 0) and (s_lt % 8 == 0)

        _router_linear_fwd_kernel[(triton.cdiv(T, bm), triton.cdiv(E, bn))](
            flat,
            weight,
            logits,
            T,
            E,
            H,
            s_ft,
            s_we,
            s_lt,
            BM=bm,
            BN=bn,
            BK=bk,
            USE_BF16_DOT=use_bf16_dot,
            INPUT_PREC=input_prec,
            ALIGNED8=aligned8,
            EVEN_K=(H % bk == 0),
            num_warps=4,
            num_stages=3,
        )

        # Save ``flat`` in its native BF16 dtype (zero FP32 activation copy in HBM).
        ctx.save_for_backward(flat, weight)
        ctx.precision = precision
        return logits

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor | None):
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_logits is None or not (need_dx or need_dw):
            return None, None, None

        flat, weight = ctx.saved_tensors
        if grad_logits.dtype != torch.float32:
            grad_logits = grad_logits.float()
        if grad_logits.stride(-1) != 1:
            grad_logits = grad_logits.contiguous()

        T, H = flat.shape
        E = weight.shape[0]
        precision = ctx.precision
        use_bf16_dot = precision == "bf16"
        input_prec = "tf32x3" if use_bf16_dot else precision
        s_dlt = grad_logits.stride(0)

        dx = None
        if need_dx:
            dx = torch.empty((T, H), device=flat.device, dtype=flat.dtype)
            bm = 128
            bn = min(128, max(16, triton.next_power_of_2(H)))
            bk = 64 if E >= 64 else max(16, triton.next_power_of_2(E))
            s_we = weight.stride(0)
            s_dxt = dx.stride(0)
            aligned8 = (H % 8 == 0) and (E % 8 == 0) and (s_dlt % 8 == 0) and (s_we % 8 == 0) and (s_dxt % 8 == 0)
            _router_linear_dx_kernel[(triton.cdiv(T, bm), triton.cdiv(H, bn))](
                grad_logits,
                weight,
                dx,
                T,
                E,
                H,
                s_dlt,
                s_we,
                s_dxt,
                BM=bm,
                BN=bn,
                BK=bk,
                USE_BF16_DOT=use_bf16_dot,
                INPUT_PREC=input_prec,
                ALIGNED8=aligned8,
                EVEN_K=(E % bk == 0),
                num_warps=4,
                num_stages=2 if 2 * bk >= E else 3,
            )

        dw = None
        if need_dw:
            bm = min(128, max(16, triton.next_power_of_2(E)))
            bn = min(128, max(16, triton.next_power_of_2(H)))
            bk = 64
            split_k = min(32, max(1, triton.cdiv(T, 512)))
            k_blocks_per_split = triton.cdiv(triton.cdiv(T, bk), split_k)
            k_step = k_blocks_per_split * bk
            s_ft = flat.stride(0)
            grid = (triton.cdiv(E, bm), triton.cdiv(H, bn), split_k)

            if split_k == 1:
                dw = torch.empty((E, H), device=flat.device, dtype=weight.dtype)
                s_om = dw.stride(0)
                aligned8 = (H % 8 == 0) and (E % 8 == 0) and (s_dlt % 8 == 0) and (s_ft % 8 == 0) and (s_om % 8 == 0)
                _router_linear_dw_kernel[grid](
                    grad_logits,
                    flat,
                    dw,
                    T,
                    E,
                    H,
                    k_step,
                    s_dlt,
                    s_ft,
                    0,
                    s_om,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    USE_BF16_DOT=use_bf16_dot,
                    INPUT_PREC=input_prec,
                    ALIGNED8=aligned8,
                    num_warps=4,
                    num_stages=3,
                )
            else:
                partials = torch.empty((split_k, E, H), device=flat.device, dtype=torch.float32)
                s_sk = partials.stride(0)
                s_om = partials.stride(1)
                aligned8 = (H % 8 == 0) and (E % 8 == 0) and (s_dlt % 8 == 0) and (s_ft % 8 == 0) and (s_om % 8 == 0)
                _router_linear_dw_kernel[grid](
                    grad_logits,
                    flat,
                    partials,
                    T,
                    E,
                    H,
                    k_step,
                    s_dlt,
                    s_ft,
                    s_sk,
                    s_om,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    USE_BF16_DOT=use_bf16_dot,
                    INPUT_PREC=input_prec,
                    ALIGNED8=aligned8,
                    num_warps=4,
                    num_stages=3,
                )
                dw = torch.empty((E, H), device=flat.device, dtype=weight.dtype)
                n_elems = E * H
                block_n = 512
                _router_linear_dw_reduce_kernel[(triton.cdiv(n_elems, block_n),)](
                    partials,
                    dw,
                    n_elems,
                    split_k,
                    BLOCK_N=block_n,
                    num_warps=4,
                )

        return dx, dw, None


@triton.jit(do_not_specialize=["T"])
def _sigmoid_biased_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    topk_w_ptr,
    raw_scores_ptr,
    denom_ptr,
    counter_ptr,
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
    COUNT_LOAD: tl.constexpr = False,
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
        if COUNT_LOAD:
            tl.atomic_add(counter_ptr + idx, 1.0)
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
        load_counter: torch.Tensor | None = None,
        norm_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, E = logits.shape
        topk_indices = torch.empty((T, top_k), device=logits.device, dtype=torch.int64)
        topk_weights = torch.empty((T, top_k), device=logits.device, dtype=torch.float32)
        raw_topk_scores = torch.empty((T, top_k), device=logits.device, dtype=torch.float32)
        denom = torch.empty((T,), device=logits.device, dtype=torch.float32) if norm_topk_prob else None

        can_fuse_count = (
            load_counter is not None
            and load_counter.is_cuda
            and load_counter.device == logits.device
            and load_counter.dtype == torch.float32
            and load_counter.is_contiguous()
            and load_counter.shape == (E,)
        )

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
            bias_arg = bias_1d if bias_1d is not None else logits
            denom_arg = denom if denom is not None else topk_weights
            counter_arg = load_counter if can_fuse_count else topk_weights
            s_lt, s_le = logits.stride(0), logits.stride(1)
            s_be = bias_1d.stride(0) if bias_1d is not None else 0
            s_it, s_wt, s_st = topk_indices.stride(0), topk_weights.stride(0), raw_topk_scores.stride(0)
            fast_launch(
                _sigmoid_biased_topk_fwd_kernel,
                (
                    logits.dtype,
                    bias_arg.dtype,
                    topk_indices.dtype,
                    topk_weights.dtype,
                    counter_arg.dtype,
                    block_e,
                    block_k,
                    top_k,
                    bias_1d is not None,
                    bool(norm_topk_prob),
                    can_fuse_count,
                    tensor_spec_mask((logits, bias_arg, topk_indices, topk_weights, raw_topk_scores, denom_arg, counter_arg)),
                    int_spec_mask((E, s_lt, s_le, s_be, s_it, s_wt, s_st)),
                ),
                (T,),
                (
                    logits,
                    bias_arg,
                    topk_indices,
                    topk_weights,
                    raw_topk_scores,
                    denom_arg,
                    counter_arg,
                    T,
                    E,
                    s_lt,
                    s_le,
                    s_be,
                    s_it,
                    s_wt,
                    s_st,
                    float(routed_scaling_factor),
                    float(eps),
                ),
                {
                    "BLOCK_E": block_e,
                    "BLOCK_K": block_k,
                    "TOP_K": top_k,
                    "HAS_BIAS": bias_1d is not None,
                    "NORM_TOPK_PROB": bool(norm_topk_prob),
                    "COUNT_LOAD": can_fuse_count,
                    "num_warps": 4,
                },
                dev_idx=logits.device.index if logits.device.index is not None else torch.cuda.current_device(),
            )
            if load_counter is not None and not can_fuse_count:
                with torch.no_grad():
                    accumulate_bincount(load_counter, topk_indices, E)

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
            return None, None, None, None, None, None, None

        topk_indices, raw_topk_scores, denom = ctx.saved_tensors
        T = topk_indices.shape[0]
        E = ctx.num_experts

        if T == 0 or grad_topk_weights is None:
            grad_logits = torch.zeros((T, E), device=topk_indices.device, dtype=ctx.logits_dtype)
            return grad_logits, None, None, None, None, None, None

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
        return grad_logits, None, None, None, None, None, None


class _FusedBF16CublasRouter(torch.autograd.Function):
    """Single-autograd-node BF16->FP32 cuBLAS router linear + fused sigmoid/biased-top-k/renorm.

    Combines ``torch.mm(flat, weight.t(), out_dtype=float32)`` with ``_sigmoid_biased_topk_fwd_kernel`` in one
    ``autograd.Function`` (saving ``flat`` in native BF16 and dropping ``logits``) and writes ``grad_logits``
    directly in BF16 from ``_sigmoid_biased_topk_bwd_kernel`` (eliminating both the second Python autograd node
    and the ``grad_logits.to(bf16)`` cast kernel).
    """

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
        load_counter: torch.Tensor | None = None,
        norm_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat_c = flat if flat.is_contiguous() else flat.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        T, E = flat_c.shape[0], w_c.shape[0]
        topk_indices = torch.empty((T, top_k), device=flat_c.device, dtype=torch.int64)
        topk_weights = torch.empty((T, top_k), device=flat_c.device, dtype=torch.float32)
        raw_topk_scores = torch.empty((T, top_k), device=flat_c.device, dtype=torch.float32)
        denom = torch.empty((T,), device=flat_c.device, dtype=torch.float32) if norm_topk_prob else None

        if T > 0:
            with torch.amp.autocast("cuda", enabled=False):
                logits = torch.mm(flat_c, w_c.t(), out_dtype=torch.float32)
            can_fuse_count = (
                load_counter is not None
                and load_counter.is_cuda
                and load_counter.device == flat_c.device
                and load_counter.dtype == torch.float32
                and load_counter.is_contiguous()
                and load_counter.shape == (E,)
            )
            bias_1d = None
            if bias is not None:
                bias_1d = bias.reshape(-1)
                if bias_1d.shape[0] != E:
                    raise ValueError(f"Expected router bias length {E}, got {bias_1d.shape[0]}")
                if bias_1d.device != flat_c.device:
                    bias_1d = bias_1d.to(flat_c.device)

            block_e = max(16, triton.next_power_of_2(E))
            block_k = max(8, triton.next_power_of_2(top_k))
            bias_arg = bias_1d if bias_1d is not None else logits
            denom_arg = denom if denom is not None else topk_weights
            counter_arg = load_counter if can_fuse_count else topk_weights
            s_lt, s_le = logits.stride(0), logits.stride(1)
            s_be = bias_1d.stride(0) if bias_1d is not None else 0
            s_it, s_wt, s_st = topk_indices.stride(0), topk_weights.stride(0), raw_topk_scores.stride(0)
            fast_launch(
                _sigmoid_biased_topk_fwd_kernel,
                (
                    logits.dtype,
                    bias_arg.dtype,
                    topk_indices.dtype,
                    topk_weights.dtype,
                    counter_arg.dtype,
                    block_e,
                    block_k,
                    top_k,
                    bias_1d is not None,
                    bool(norm_topk_prob),
                    can_fuse_count,
                    tensor_spec_mask((logits, bias_arg, topk_indices, topk_weights, raw_topk_scores, denom_arg, counter_arg)),
                    int_spec_mask((E, s_lt, s_le, s_be, s_it, s_wt, s_st)),
                ),
                (T,),
                (
                    logits,
                    bias_arg,
                    topk_indices,
                    topk_weights,
                    raw_topk_scores,
                    denom_arg,
                    counter_arg,
                    T,
                    E,
                    s_lt,
                    s_le,
                    s_be,
                    s_it,
                    s_wt,
                    s_st,
                    float(routed_scaling_factor),
                    float(eps),
                ),
                {
                    "BLOCK_E": block_e,
                    "BLOCK_K": block_k,
                    "TOP_K": top_k,
                    "HAS_BIAS": bias_1d is not None,
                    "NORM_TOPK_PROB": bool(norm_topk_prob),
                    "COUNT_LOAD": can_fuse_count,
                    "num_warps": 4,
                },
                dev_idx=logits.device.index if logits.device.index is not None else torch.cuda.current_device(),
            )
            del logits
            if load_counter is not None and not can_fuse_count:
                with torch.no_grad():
                    accumulate_bincount(load_counter, topk_indices, E)

        ctx.mark_non_differentiable(topk_indices)
        if norm_ctx is not None and norm_ctx[0].numel() == flat_c.numel() and norm_ctx[0].dtype == flat_c.dtype:
            saved_flat: torch.Tensor | None = None
            saved_norm_res: torch.Tensor | None = norm_ctx[0]
            saved_norm_rstd: torch.Tensor | None = norm_ctx[1]
            saved_norm_w: torch.Tensor | None = norm_ctx[2]
        else:
            saved_flat = flat_c
            saved_norm_res = saved_norm_rstd = saved_norm_w = None
        ctx.save_for_backward(
            saved_flat, w_c, topk_indices, raw_topk_scores, denom, saved_norm_res, saved_norm_rstd, saved_norm_w
        )
        ctx.flat_dtype = flat_c.dtype
        ctx.flat_hidden = flat_c.shape[-1]
        ctx.num_experts = E
        ctx.top_k = top_k
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.norm_topk_prob = bool(norm_topk_prob)
        return topk_indices, topk_weights

    @staticmethod
    def backward(ctx, _grad_topk_indices: torch.Tensor | None, grad_topk_weights: torch.Tensor | None):
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_topk_weights is None or not (need_dx or need_dw):
            return (None,) * 9

        flat_c, w_c, topk_indices, raw_topk_scores, denom, norm_res, norm_rstd, norm_w = ctx.saved_tensors
        T = topk_indices.shape[0]
        E = ctx.num_experts
        if T == 0:
            grad_flat = torch.zeros((0, ctx.flat_hidden), device=w_c.device, dtype=ctx.flat_dtype) if need_dx else None
            grad_weight = torch.zeros_like(w_c) if need_dw else None
            return grad_flat, grad_weight, None, None, None, None, None, None, None

        grad_logits = torch.empty((T, E), device=w_c.device, dtype=ctx.flat_dtype)
        block_e = max(16, triton.next_power_of_2(E))
        block_k = max(8, triton.next_power_of_2(ctx.top_k))
        denom_arg = denom if denom is not None else raw_topk_scores
        s_it, s_ik = topk_indices.stride(0), topk_indices.stride(1)
        s_st, s_sk = raw_topk_scores.stride(0), raw_topk_scores.stride(1)
        s_gwt, s_gwk = grad_topk_weights.stride(0), grad_topk_weights.stride(1)
        s_dlt, s_dle = grad_logits.stride(0), grad_logits.stride(1)
        fast_launch(
            _sigmoid_biased_topk_bwd_kernel,
            (
                topk_indices.dtype,
                raw_topk_scores.dtype,
                grad_topk_weights.dtype,
                grad_logits.dtype,
                block_e,
                block_k,
                ctx.top_k,
                ctx.norm_topk_prob,
                tensor_spec_mask((topk_indices, raw_topk_scores, denom_arg, grad_topk_weights, grad_logits)),
                int_spec_mask((E, s_it, s_ik, s_st, s_sk, s_gwt, s_gwk, s_dlt, s_dle)),
            ),
            (T,),
            (
                topk_indices,
                raw_topk_scores,
                denom_arg,
                grad_topk_weights,
                grad_logits,
                T,
                E,
                s_it,
                s_ik,
                s_st,
                s_sk,
                s_gwt,
                s_gwk,
                s_dlt,
                s_dle,
                ctx.routed_scaling_factor,
            ),
            {
                "BLOCK_E": block_e,
                "BLOCK_K": block_k,
                "TOP_K": ctx.top_k,
                "NORM_TOPK_PROB": ctx.norm_topk_prob,
                "num_warps": 4,
            },
            dev_idx=w_c.device.index if w_c.device.index is not None else torch.cuda.current_device(),
        )
        grad_flat = grad_weight = None
        with torch.amp.autocast("cuda", enabled=False):
            if need_dx:
                grad_flat = torch.mm(grad_logits, w_c)
            if need_dw:
                if flat_c is None:
                    flat_c = launch_rmsnorm_apply_rstd(norm_res.reshape(-1, ctx.flat_hidden), norm_w, norm_rstd)
                grad_weight = torch.mm(grad_logits.t(), flat_c)
        return grad_flat, grad_weight, None, None, None, None, None, None, None


def nemotron_fused_route(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
    load_counter: torch.Tensor | None = None,
    norm_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Nemotron-H MoE routing ``(topk_indices, topk_weights)`` using the BF16-input Triton Tensor-Core GEMM
    (or cuBLAS FP32 ``F.linear`` fallback) and a fused Triton post-GEMM sigmoid + biased top-k + renormalization kernel
    on CUDA (optionally fusing atomic ``load_counter`` accumulation in the same launch)."""
    if (bias is None or not isinstance(bias, DTensor)) and can_use_nemotron_router(flat, weight, top_k):
        global _ROUTER_HITS, _ROUTER_GEMM_HITS, _ROUTER_BF16_SAVE_HITS, _ROUTER_BF16_FP32_MM_HITS
        _ROUTER_HITS += 1
        if (
            not nemotron_router_triton_gemm_enabled()
            and not nemotron_router_tf32_enabled()
            and nemotron_router_bf16_fp32_mm_enabled()
            and flat.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and _supports_mm_out_dtype_fp32(flat.device)
        ):
            _ROUTER_BF16_FP32_MM_HITS += 1
            return _FusedBF16CublasRouter.apply(
                flat,
                weight,
                bias,
                top_k,
                float(routed_scaling_factor),
                bool(norm_topk_prob),
                float(eps),
                load_counter,
                norm_ctx,
            )
        if can_use_nemotron_router_triton_gemm(flat, weight):
            _ROUTER_GEMM_HITS += 1
            logits = _NemotronRouterLinear.apply(flat, weight, nemotron_router_precision())
        elif (
            nemotron_router_bf16_save_enabled()
            and flat.shape[0] > nemotron_router_bf16_save_min_tokens()
            and flat.dtype != torch.float32
            and torch.is_grad_enabled()
            and (flat.requires_grad or weight.requires_grad)
        ):
            _ROUTER_BF16_SAVE_HITS += 1
            use_tf32 = nemotron_router_tf32_enabled() and flat.dtype == torch.bfloat16
            logits = _BF16SavedRouterLinear.apply(flat, weight, use_tf32)
        elif nemotron_router_tf32_enabled() and flat.dtype == torch.bfloat16:
            logits = _TF32RouterLinear.apply(flat, weight)
        else:
            with torch.amp.autocast("cuda", enabled=False):
                logits = F.linear(flat.float(), weight.float())
        return _FusedSigmoidBiasedTopK.apply(
            logits,
            bias,
            top_k,
            float(routed_scaling_factor),
            bool(norm_topk_prob),
            float(eps),
            load_counter,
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
        if load_counter is not None:
            with torch.no_grad():
                accumulate_bincount(load_counter, topk_indices, weight.shape[0])
        return topk_indices, topk_weights
