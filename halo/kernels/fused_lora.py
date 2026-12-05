"""Fused LoRA linear kernels with stateless Philox dropout and zero-extra-HBM packed QKV+Gate / Gate+Up GEMMs.

Eliminates per-projection PEFT autograd overhead and saved ``dropout(x)`` / boolean mask activation buffers while
preserving exact ``Bernoulli(1 - p) / (1 - p)`` LoRA dropout semantics (e.g. ``lora_dropout=0.05``) in pure BF16/FP16:

1. Stateless Triton Philox dropout (`tl.rand`) seeded from CPU RNG (`_next_philox_seed`, zero CUDA sync, compatible
   with `torch.utils.checkpoint(..., preserve_rng_state=True)`) recomputes dropout masks on the fly in backward and
   fuses `dx += drop_bwd(d_drop)` for 1, 2, or 3 parallel LoRA branches in a single Triton launch.
2. Zero-extra-HBM lazy weight packing (`_get_or_pack_weights`) concatenates frozen base weights into one contiguous
   buffer and re-binds each base parameter's `.data` to its contiguous dim-0 slice, turning 2 MLP GEMMs (`gate_proj`,
   `up_proj`) into 1 packed GEMM and 4 attention GEMMs (`q_proj`, `k_proj`, `v_proj`, `gate_proj`) into 1 packed GEMM
   in both forward and backward.
"""

from __future__ import annotations

import torch
import torch.nn as nn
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

_BLOCK_SIZE = 1024
_QUARTER = _BLOCK_SIZE // 4
_BLOCKS_PER_PROGRAM = 4
_ELEMS_PER_PROGRAM = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
_NUM_WARPS = 8  # 256 threads = 1 thread per Philox4x32 lane of 4 BF16 elements (matches AdamWBF16 3.8 TB/s layout)
_PHILOX_ROUNDS = 7
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def _prob_to_u32(p: float) -> int:
    """Convert dropout probability ``p`` to an unsigned 32-bit Philox threshold (passed as int64)."""
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return 0xFFFFFFFF
    return min(0xFFFFFFFF, max(0, int(p * 4294967296.0)))

_COUNTS: dict[str, int] = {
    "single_linear": 0,
    "packed_gate_up": 0,
    "packed_qkv_gate": 0,
}


def fused_lora_enabled() -> bool:
    """Dynamic toggle so in-process A/B benchmarks can disable fused LoRA without reloading."""
    return env_flag("HALO_FUSED_LORA", True)


def get_fused_lora_counts() -> dict[str, int]:
    """Snapshot of CUDA fused-LoRA forward hit counters."""
    return dict(_COUNTS)


def reset_fused_lora_counts() -> None:
    """Zero all fused-LoRA hit counters."""
    for key in _COUNTS:
        _COUNTS[key] = 0


def _next_philox_seed() -> int:
    """Draw a 31-bit Philox seed from CPU RNG (zero CUDA sync, respects `torch.manual_seed` & checkpoint RNG)."""
    return int(torch.randint(0, 0x7FFFFFFF, (), device="cpu"))


if _HAS_TRITON:

    @triton.jit
    def _philox_keep_4x(seed, counter, thresh_u32, QUARTER: tl.constexpr, N_ROUNDS: tl.constexpr):
        r0, r1, r2, r3 = tl.randint4x(seed, counter.to(tl.int32), n_rounds=N_ROUNDS)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        return bits >= thresh_u32

    @triton.jit
    def _philox_dropout_fwd_kernel(
        x_ptr,
        out_ptr,
        n_elements,
        thresh_i64,
        inv_keep,
        seed,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        thresh_u32 = thresh_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                keep = _philox_keep_4x(seed, block * QUARTER + lane, thresh_u32, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                out = tl.where(keep, x * inv_keep, 0.0)
                tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dropout_2x_fwd_kernel(
        x_ptr,
        out1_ptr,
        out2_ptr,
        n_elements,
        thresh1_i64,
        inv1,
        s1,
        thresh2_i64,
        inv2,
        s2,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                counter = block * QUARTER + lane
                x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                o1 = tl.where(k1, x * inv1, 0.0)
                o2 = tl.where(k2, x * inv2, 0.0)
                tl.store(out1_ptr + offsets, o1.to(out1_ptr.dtype.element_ty), mask=mask)
                tl.store(out2_ptr + offsets, o2.to(out2_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dropout_3x_fwd_kernel(
        x_ptr,
        out1_ptr,
        out2_ptr,
        out3_ptr,
        n_elements,
        thresh1_i64,
        inv1,
        s1,
        thresh2_i64,
        inv2,
        s2,
        thresh3_i64,
        inv3,
        s3,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        t3 = thresh3_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                counter = block * QUARTER + lane
                x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                k3 = _philox_keep_4x(s3, counter, t3, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                o1 = tl.where(k1, x * inv1, 0.0)
                o2 = tl.where(k2, x * inv2, 0.0)
                o3 = tl.where(k3, x * inv3, 0.0)
                tl.store(out1_ptr + offsets, o1.to(out1_ptr.dtype.element_ty), mask=mask)
                tl.store(out2_ptr + offsets, o2.to(out2_ptr.dtype.element_ty), mask=mask)
                tl.store(out3_ptr + offsets, o3.to(out3_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dropout_bwd_add_kernel(
        dx_ptr,
        d_drop_ptr,
        n_elements,
        thresh_i64,
        inv_keep,
        seed,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        thresh_u32 = thresh_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                dx = tl.load(dx_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                dd = tl.load(d_drop_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                keep = _philox_keep_4x(seed, block * QUARTER + lane, thresh_u32, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                dx = dx + tl.where(keep, dd * inv_keep, 0.0)
                tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dual_dropout_bwd_add_kernel(
        dx_ptr,
        d1_ptr,
        thresh1_i64,
        inv1,
        s1,
        d2_ptr,
        thresh2_i64,
        inv2,
        s2,
        n_elements,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                counter = block * QUARTER + lane
                dx = tl.load(dx_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d1 = tl.load(d1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d2 = tl.load(d2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                if HAS_DROP1:
                    k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k1, d1 * inv1, 0.0)
                else:
                    dx = dx + d1
                if HAS_DROP2:
                    k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k2, d2 * inv2, 0.0)
                else:
                    dx = dx + d2
                tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_triple_dropout_bwd_add_kernel(
        dx_ptr,
        d1_ptr,
        thresh1_i64,
        inv1,
        s1,
        d2_ptr,
        thresh2_i64,
        inv2,
        s2,
        d3_ptr,
        thresh3_i64,
        inv3,
        s3,
        n_elements,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        HAS_DROP3: tl.constexpr,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        t3 = thresh3_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                counter = block * QUARTER + lane
                dx = tl.load(dx_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d1 = tl.load(d1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d2 = tl.load(d2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d3 = tl.load(d3_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                if HAS_DROP1:
                    k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k1, d1 * inv1, 0.0)
                else:
                    dx = dx + d1
                if HAS_DROP2:
                    k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k2, d2 * inv2, 0.0)
                else:
                    dx = dx + d2
                if HAS_DROP3:
                    k3 = _philox_keep_4x(s3, counter, t3, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k3, d3 * inv3, 0.0)
                else:
                    dx = dx + d3
                tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _philox_dropout(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Apply vectorized 4-wide stateless Triton Philox dropout to a contiguous CUDA tensor."""
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out
    inv_keep = 1.0 / (1.0 - p)
    _philox_dropout_fwd_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        x_c,
        out,
        n,
        _prob_to_u32(p),
        float(inv_keep),
        int(seed),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )
    return out


def _philox_dropout_2x(
    x: torch.Tensor, p1: float, s1: int, p2: float, s2: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read ``x`` once and emit two independently seeded Philox-dropped tensors."""
    x_c = x if x.is_contiguous() else x.contiguous()
    out1 = torch.empty_like(x_c)
    out2 = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out1, out2
    _philox_dropout_2x_fwd_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        x_c,
        out1,
        out2,
        n,
        _prob_to_u32(p1),
        float(1.0 / (1.0 - p1)),
        int(s1),
        _prob_to_u32(p2),
        float(1.0 / (1.0 - p2)),
        int(s2),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )
    return out1, out2


def _philox_dropout_3x(
    x: torch.Tensor, p1: float, s1: int, p2: float, s2: int, p3: float, s3: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read ``x`` once and emit three independently seeded Philox-dropped tensors."""
    x_c = x if x.is_contiguous() else x.contiguous()
    out1 = torch.empty_like(x_c)
    out2 = torch.empty_like(x_c)
    out3 = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out1, out2, out3
    _philox_dropout_3x_fwd_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        x_c,
        out1,
        out2,
        out3,
        n,
        _prob_to_u32(p1),
        float(1.0 / (1.0 - p1)),
        int(s1),
        _prob_to_u32(p2),
        float(1.0 / (1.0 - p2)),
        int(s2),
        _prob_to_u32(p3),
        float(1.0 / (1.0 - p3)),
        int(s3),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )
    return out1, out2, out3


def _philox_dropout_bwd_add_inplace(dx: torch.Tensor, d_drop: torch.Tensor, p: float, seed: int) -> None:
    """In-place ``dx += philox_dropout_bwd(d_drop, p, seed)`` on contiguous CUDA tensors."""
    n = dx.numel()
    if n == 0:
        return
    inv_keep = 1.0 / (1.0 - p)
    d_drop_c = d_drop if d_drop.is_contiguous() else d_drop.contiguous()
    _philox_dropout_bwd_add_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        dx,
        d_drop_c,
        n,
        _prob_to_u32(p),
        float(inv_keep),
        int(seed),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )


def _philox_dual_dropout_bwd_add_inplace(
    dx: torch.Tensor,
    d1: torch.Tensor,
    p1: float,
    s1: int,
    d2: torch.Tensor,
    p2: float,
    s2: int,
) -> None:
    """In-place ``dx += drop_bwd(d1, p1, s1) + drop_bwd(d2, p2, s2)`` in one Triton launch."""
    n = dx.numel()
    if n == 0:
        return
    inv1 = (1.0 / (1.0 - p1)) if s1 >= 0 else 1.0
    inv2 = (1.0 / (1.0 - p2)) if s2 >= 0 else 1.0
    d1_c = d1 if d1.is_contiguous() else d1.contiguous()
    d2_c = d2 if d2.is_contiguous() else d2.contiguous()
    _philox_dual_dropout_bwd_add_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        dx,
        d1_c,
        _prob_to_u32(p1) if s1 >= 0 else 0,
        float(inv1),
        int(s1),
        d2_c,
        _prob_to_u32(p2) if s2 >= 0 else 0,
        float(inv2),
        int(s2),
        n,
        HAS_DROP1=s1 >= 0,
        HAS_DROP2=s2 >= 0,
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )


def _philox_triple_dropout_bwd_add_inplace(
    dx: torch.Tensor,
    d1: torch.Tensor,
    p1: float,
    s1: int,
    d2: torch.Tensor,
    p2: float,
    s2: int,
    d3: torch.Tensor,
    p3: float,
    s3: int,
) -> None:
    """In-place ``dx += drop_bwd(d1) + drop_bwd(d2) + drop_bwd(d3)`` in one Triton launch."""
    n = dx.numel()
    if n == 0:
        return
    inv1 = (1.0 / (1.0 - p1)) if s1 >= 0 else 1.0
    inv2 = (1.0 / (1.0 - p2)) if s2 >= 0 else 1.0
    inv3 = (1.0 / (1.0 - p3)) if s3 >= 0 else 1.0
    d1_c = d1 if d1.is_contiguous() else d1.contiguous()
    d2_c = d2 if d2.is_contiguous() else d2.contiguous()
    d3_c = d3 if d3.is_contiguous() else d3.contiguous()
    _philox_triple_dropout_bwd_add_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        dx,
        d1_c,
        _prob_to_u32(p1) if s1 >= 0 else 0,
        float(inv1),
        int(s1),
        d2_c,
        _prob_to_u32(p2) if s2 >= 0 else 0,
        float(inv2),
        int(s2),
        d3_c,
        _prob_to_u32(p3) if s3 >= 0 else 0,
        float(inv3),
        int(s3),
        n,
        HAS_DROP1=s1 >= 0,
        HAS_DROP2=s2 >= 0,
        HAS_DROP3=s3 >= 0,
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )


class _PhiloxDropoutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
        ctx.p = float(p)
        ctx.seed = int(seed)
        return _philox_dropout(x, ctx.p, ctx.seed)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        return _philox_dropout(dy, ctx.p, ctx.seed), None, None


def philox_dropout_cuda(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Autograd-compatible deterministic Philox dropout helper (for CUDA parity tests)."""
    if p <= 0.0 or seed < 0:
        return x
    if not (_HAS_TRITON and x.is_cuda):
        raise RuntimeError("philox_dropout_cuda requires Triton and a CUDA tensor.")
    return _PhiloxDropoutFn.apply(x, float(p), int(seed))


def _extract_single_lora(
    mod: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, bool] | None:
    """Extract ``(W, A, B, scaling, dropout_p, training)`` from a single-adapter frozen-base PEFT LoRA Linear."""
    if not (
        hasattr(mod, "base_layer")
        and hasattr(mod, "lora_A")
        and hasattr(mod, "lora_B")
        and hasattr(mod, "lora_dropout")
        and hasattr(mod, "scaling")
    ):
        return None
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False) or getattr(mod, "fan_in_fan_out", False):
        return None

    active_adapters = getattr(mod, "active_adapters", None)
    if not active_adapters or len(active_adapters) != 1:
        return None
    adapter = active_adapters[0]
    if adapter not in mod.lora_A or adapter not in mod.lora_B:
        return None
    if adapter in getattr(mod, "lora_variant", {}):
        return None
    if getattr(mod, "lora_bias", {}).get(adapter, False):
        return None

    base = mod.base_layer
    if not isinstance(base, nn.Linear) or base.bias is not None:
        return None
    w = base.weight
    if (
        w.ndim != 2
        or not w.is_cuda
        or w.requires_grad
        or isinstance(w, DTensor)
        or w.is_meta
        or w.dtype not in _SUPPORTED_DTYPES
    ):
        return None

    lora_a = mod.lora_A[adapter]
    lora_b = mod.lora_B[adapter]
    if not isinstance(lora_a, nn.Linear) or not isinstance(lora_b, nn.Linear):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    a = lora_a.weight
    b = lora_b.weight
    if (
        a.ndim != 2
        or b.ndim != 2
        or not a.is_cuda
        or not b.is_cuda
        or a.dtype != w.dtype
        or b.dtype != w.dtype
        or a.device != w.device
        or b.device != w.device
        or isinstance(a, DTensor)
        or isinstance(b, DTensor)
        or a.is_meta
        or b.is_meta
    ):
        return None

    drop = mod.lora_dropout[adapter]
    training = bool(mod.training)
    if isinstance(drop, nn.Dropout):
        dropout_p = float(drop.p) if training else 0.0
    elif isinstance(drop, nn.Identity):
        dropout_p = 0.0
    else:
        return None
    if dropout_p < 0.0 or dropout_p >= 1.0:
        return None

    scaling = float(mod.scaling[adapter])
    return w, a, b, scaling, dropout_p, training


def _get_or_pack_weights(
    owner: nn.Module,
    cache_attr: str,
    base_weights: tuple[torch.Tensor, ...],
    *,
    require_cuda: bool = True,
) -> tuple[torch.Tensor, tuple[int, ...]] | None:
    """Lazily concatenate frozen 2D base weights into one contiguous buffer with zero extra HBM.

    Re-binds each input parameter's ``.data`` to its contiguous dim-0 slice in ``packed`` so the old separate
    storages are immediately released and pointer identity validates the cache on subsequent steps.
    """
    if not base_weights:
        return None
    w0 = base_weights[0]
    if (
        w0.ndim != 2
        or w0.requires_grad
        or isinstance(w0, DTensor)
        or w0.is_meta
        or (require_cuda and not w0.is_cuda)
    ):
        return None
    device = w0.device
    dtype = w0.dtype
    in_features = int(w0.shape[1])
    for w in base_weights[1:]:
        if (
            w.ndim != 2
            or w.requires_grad
            or isinstance(w, DTensor)
            or w.is_meta
            or w.device != device
            or w.dtype != dtype
            or int(w.shape[1]) != in_features
        ):
            return None

    cached = getattr(owner, cache_attr, None)
    if cached is not None:
        packed, offsets, expected_ptrs = cached
        if (
            len(expected_ptrs) == len(base_weights)
            and packed.device == device
            and packed.dtype == dtype
            and all(w.data_ptr() == ptr for w, ptr in zip(base_weights, expected_ptrs, strict=True))
        ):
            return packed, offsets

    offsets_list: list[int] = [0]
    for w in base_weights:
        offsets_list.append(offsets_list[-1] + int(w.shape[0]))
    total_out = offsets_list[-1]
    offsets = tuple(offsets_list)

    with torch.no_grad():
        packed = torch.empty((total_out, in_features), device=device, dtype=dtype)
        for idx, w in enumerate(base_weights):
            s, e = offsets[idx], offsets[idx + 1]
            packed[s:e].copy_(w)
            w.data = packed[s:e]
        expected_ptrs = tuple(w.data_ptr() for w in base_weights)
    setattr(owner, cache_attr, (packed, offsets, expected_ptrs))
    return packed, offsets


class _FusedLoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        n = w.shape[0]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        y2d = torch.mm(x2d, w.t())
        if training and dropout_p > 0.0:
            seed = _next_philox_seed()
            x_drop = _philox_dropout(x2d, dropout_p, seed)
        else:
            seed = -1
            x_drop = x2d

        h = torch.mm(x_drop, a.t())
        if seed >= 0:
            del x_drop
        y2d.addmm_(h, b.t(), beta=1.0, alpha=scaling)

        _COUNTS["single_linear"] += 1
        ctx.save_for_backward(x2d, w, a, b, h)
        ctx.meta = (orig_shape, n, float(scaling), float(dropout_p), seed)
        return y2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, w, a, b, h = ctx.saved_tensors
        orig_shape, n, scaling, dropout_p, seed = ctx.meta
        dy2d = dy.reshape(-1, n)
        if dy2d.stride(1) != 1:
            dy2d = dy2d.contiguous()

        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[2]
        needs_b = ctx.needs_input_grad[3]

        db = torch.mm(dy2d.t(), h * scaling) if needs_b else None
        dh = torch.mm(dy2d, b).mul_(scaling) if (needs_x or needs_a) else None

        da = None
        if needs_a:
            x_drop = _philox_dropout(x2d, dropout_p, seed) if seed >= 0 else x2d
            da = torch.mm(dh.t(), x_drop)
            if seed >= 0:
                del x_drop

        dx = None
        if needs_x:
            dx2d = torch.mm(dy2d, w)
            if seed >= 0:
                d_drop = torch.mm(dh, a)
                _philox_dropout_bwd_add_inplace(dx2d, d_drop, dropout_p, seed)
                del d_drop
            else:
                dx2d.addmm_(dh, a, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

        return dx, None, da, db, None, None, None


def fused_lora_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run a single PEFT LoRA linear via stateless Philox dropout + in-place ``addmm_``, or fall back to ``mod(x)``."""
    if not (_HAS_TRITON and fused_lora_enabled() and x.is_cuda and torch.is_grad_enabled() and not isinstance(x, DTensor)):
        return mod(x)
    extracted = _extract_single_lora(mod)
    if extracted is None:
        return mod(x)
    w, a, b, scaling, dropout_p, training = extracted
    if x.dtype != w.dtype or x.device != w.device or x.shape[-1] != w.shape[1]:
        return mod(x)
    return _FusedLoRALinearFn.apply(x, w, a, b, scaling, dropout_p, training)


class _FusedPackedGateUpLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        a_g: torch.Tensor,
        b_g: torch.Tensor,
        s_g: float,
        p_g: float,
        tr_g: bool,
        a_u: torch.Tensor,
        b_u: torch.Tensor,
        s_u: float,
        p_u: float,
        tr_u: bool,
        inter_size: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        gu = torch.mm(x2d, w_packed.t())

        seed_g = _next_philox_seed() if (tr_g and p_g > 0.0) else -1
        seed_u = _next_philox_seed() if (tr_u and p_u > 0.0) else -1
        if seed_g >= 0 and seed_u >= 0:
            x_dg, x_du = _philox_dropout_2x(x2d, p_g, seed_g, p_u, seed_u)
            h_g = torch.mm(x_dg, a_g.t())
            del x_dg
            gu[:, :inter_size].addmm_(h_g, b_g.t(), beta=1.0, alpha=s_g)
            h_u = torch.mm(x_du, a_u.t())
            del x_du
            gu[:, inter_size:].addmm_(h_u, b_u.t(), beta=1.0, alpha=s_u)
        else:
            x_dg = _philox_dropout(x2d, p_g, seed_g) if seed_g >= 0 else x2d
            h_g = torch.mm(x_dg, a_g.t())
            if seed_g >= 0:
                del x_dg
            gu[:, :inter_size].addmm_(h_g, b_g.t(), beta=1.0, alpha=s_g)

            x_du = _philox_dropout(x2d, p_u, seed_u) if seed_u >= 0 else x2d
            h_u = torch.mm(x_du, a_u.t())
            if seed_u >= 0:
                del x_du
            gu[:, inter_size:].addmm_(h_u, b_u.t(), beta=1.0, alpha=s_u)

        _COUNTS["packed_gate_up"] += 1
        ctx.save_for_backward(x2d, w_packed, a_g, b_g, h_g, a_u, b_u, h_u)
        ctx.meta = (orig_shape, inter_size, float(s_g), float(p_g), seed_g, float(s_u), float(p_u), seed_u)
        return gu.view(*orig_shape[:-1], 2 * inter_size)

    @staticmethod
    def backward(ctx, dgu: torch.Tensor):
        x2d, w_packed, a_g, b_g, h_g, a_u, b_u, h_u = ctx.saved_tensors
        orig_shape, inter_size, s_g, p_g, seed_g, s_u, p_u, seed_u = ctx.meta
        dgu2d = dgu.reshape(-1, 2 * inter_size)
        if dgu2d.stride(1) != 1:
            dgu2d = dgu2d.contiguous()

        dg = dgu2d[:, :inter_size]
        du = dgu2d[:, inter_size:]

        needs_x = ctx.needs_input_grad[0]
        needs_ag = ctx.needs_input_grad[2]
        needs_bg = ctx.needs_input_grad[3]
        needs_au = ctx.needs_input_grad[7]
        needs_bu = ctx.needs_input_grad[8]

        db_g = torch.mm(dg.t(), h_g * s_g) if needs_bg else None
        db_u = torch.mm(du.t(), h_u * s_u) if needs_bu else None
        d_hg = torch.mm(dg, b_g).mul_(s_g) if (needs_x or needs_ag) else None
        d_hu = torch.mm(du, b_u).mul_(s_u) if (needs_x or needs_au) else None

        da_g = None
        da_u = None
        if needs_ag and needs_au and seed_g >= 0 and seed_u >= 0:
            x_dg, x_du = _philox_dropout_2x(x2d, p_g, seed_g, p_u, seed_u)
            da_g = torch.mm(d_hg.t(), x_dg)
            del x_dg
            da_u = torch.mm(d_hu.t(), x_du)
            del x_du
        else:
            if needs_ag:
                x_dg = _philox_dropout(x2d, p_g, seed_g) if seed_g >= 0 else x2d
                da_g = torch.mm(d_hg.t(), x_dg)
                if seed_g >= 0:
                    del x_dg
            if needs_au:
                x_du = _philox_dropout(x2d, p_u, seed_u) if seed_u >= 0 else x2d
                da_u = torch.mm(d_hu.t(), x_du)
                if seed_u >= 0:
                    del x_du

        dx = None
        if needs_x:
            dx2d = torch.mm(dgu2d, w_packed)
            if seed_g >= 0 or seed_u >= 0:
                d_drop_g = torch.mm(d_hg, a_g)
                d_drop_u = torch.mm(d_hu, a_u)
                _philox_dual_dropout_bwd_add_inplace(dx2d, d_drop_g, p_g, seed_g, d_drop_u, p_u, seed_u)
                del d_drop_g, d_drop_u
            else:
                dx2d.addmm_(d_hg, a_g, beta=1.0, alpha=1.0)
                dx2d.addmm_(d_hu, a_u, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

        return dx, None, da_g, db_g, None, None, None, da_u, db_u, None, None, None, None


def fused_packed_gate_up_lora(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Compute packed ``[gate_proj(x), up_proj(x)]`` in one base GEMM + dual LoRA adapters, or return ``None``."""
    if not (
        _HAS_TRITON
        and fused_lora_enabled()
        and env_flag("HALO_MUSE_GLIMMER_PACKED_LORA", True)
        and x.is_cuda
        and torch.is_grad_enabled()
        and not isinstance(x, DTensor)
    ):
        return None
    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    if gate_proj is None or up_proj is None:
        return None
    g_info = _extract_single_lora(gate_proj)
    u_info = _extract_single_lora(up_proj)
    if g_info is None or u_info is None:
        return None

    w_g, a_g, b_g, s_g, p_g, tr_g = g_info
    w_u, a_u, b_u, s_u, p_u, tr_u = u_info
    if (
        w_g.dtype != x.dtype
        or w_u.dtype != x.dtype
        or w_g.device != x.device
        or w_u.device != x.device
        or w_g.shape != w_u.shape
        or x.shape[-1] != w_g.shape[1]
    ):
        return None

    packed_res = _get_or_pack_weights(mlp, "_halo_packed_gate_up", (w_g, w_u))
    if packed_res is None:
        return None
    w_packed, offsets = packed_res
    return _FusedPackedGateUpLoRAFn.apply(
        x,
        w_packed,
        a_g,
        b_g,
        s_g,
        p_g,
        tr_g,
        a_u,
        b_u,
        s_u,
        p_u,
        tr_u,
        offsets[1],
    )


class _FusedPackedQKVGateLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        s_q: float,
        p_q: float,
        tr_q: bool,
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        s_k: float,
        p_k: float,
        tr_k: bool,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        s_v: float,
        p_v: float,
        tr_v: bool,
        o1: int,
        o2: int,
        o3: int,
        o4: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        k = orig_shape[-1]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        qkvg = torch.mm(x2d, w_packed.t())

        seed_q = _next_philox_seed() if (tr_q and p_q > 0.0) else -1
        seed_k = _next_philox_seed() if (tr_k and p_k > 0.0) else -1
        seed_v = _next_philox_seed() if (tr_v and p_v > 0.0) else -1
        if seed_q >= 0 and seed_k >= 0 and seed_v >= 0:
            x_dq, x_dk, x_dv = _philox_dropout_3x(x2d, p_q, seed_q, p_k, seed_k, p_v, seed_v)
            h_q = torch.mm(x_dq, a_q.t())
            del x_dq
            qkvg[:, :o1].addmm_(h_q, b_q.t(), beta=1.0, alpha=s_q)
            h_k = torch.mm(x_dk, a_k.t())
            del x_dk
            qkvg[:, o1:o2].addmm_(h_k, b_k.t(), beta=1.0, alpha=s_k)
            h_v = torch.mm(x_dv, a_v.t())
            del x_dv
            qkvg[:, o2:o3].addmm_(h_v, b_v.t(), beta=1.0, alpha=s_v)
        else:
            x_dq = _philox_dropout(x2d, p_q, seed_q) if seed_q >= 0 else x2d
            h_q = torch.mm(x_dq, a_q.t())
            if seed_q >= 0:
                del x_dq
            qkvg[:, :o1].addmm_(h_q, b_q.t(), beta=1.0, alpha=s_q)

            x_dk = _philox_dropout(x2d, p_k, seed_k) if seed_k >= 0 else x2d
            h_k = torch.mm(x_dk, a_k.t())
            if seed_k >= 0:
                del x_dk
            qkvg[:, o1:o2].addmm_(h_k, b_k.t(), beta=1.0, alpha=s_k)

            x_dv = _philox_dropout(x2d, p_v, seed_v) if seed_v >= 0 else x2d
            h_v = torch.mm(x_dv, a_v.t())
            if seed_v >= 0:
                del x_dv
            qkvg[:, o2:o3].addmm_(h_v, b_v.t(), beta=1.0, alpha=s_v)

        _COUNTS["packed_qkv_gate"] += 1
        ctx.save_for_backward(x2d, w_packed, a_q, b_q, h_q, a_k, b_k, h_k, a_v, b_v, h_v)
        ctx.meta = (
            orig_shape,
            o1,
            o2,
            o3,
            o4,
            float(s_q),
            float(p_q),
            seed_q,
            float(s_k),
            float(p_k),
            seed_k,
            float(s_v),
            float(p_v),
            seed_v,
        )
        qkvg_nd = qkvg.view(*orig_shape[:-1], o4)
        return qkvg_nd[..., :o1], qkvg_nd[..., o1:o2], qkvg_nd[..., o2:o3], qkvg_nd[..., o3:o4]

    @staticmethod
    def backward(
        ctx,
        dq: torch.Tensor | None,
        dk: torch.Tensor | None,
        dv: torch.Tensor | None,
        dg: torch.Tensor | None,
    ):
        x2d, w_packed, a_q, b_q, h_q, a_k, b_k, h_k, a_v, b_v, h_v = ctx.saved_tensors
        (
            orig_shape,
            o1,
            o2,
            o3,
            o4,
            s_q,
            p_q,
            seed_q,
            s_k,
            p_k,
            seed_k,
            s_v,
            p_v,
            seed_v,
        ) = ctx.meta

        m = x2d.shape[0]
        dq2d = dq.reshape(m, o1) if dq is not None else torch.zeros((m, o1), device=x2d.device, dtype=x2d.dtype)
        dk2d = (
            dk.reshape(m, o2 - o1) if dk is not None else torch.zeros((m, o2 - o1), device=x2d.device, dtype=x2d.dtype)
        )
        dv2d = (
            dv.reshape(m, o3 - o2) if dv is not None else torch.zeros((m, o3 - o2), device=x2d.device, dtype=x2d.dtype)
        )
        dg2d = (
            dg.reshape(m, o4 - o3) if dg is not None else torch.zeros((m, o4 - o3), device=x2d.device, dtype=x2d.dtype)
        )
        dqkvg = torch.cat((dq2d, dk2d, dv2d, dg2d), dim=-1)

        dq_s = dqkvg[:, :o1]
        dk_s = dqkvg[:, o1:o2]
        dv_s = dqkvg[:, o2:o3]

        needs_x = ctx.needs_input_grad[0]
        needs_aq, needs_bq = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        needs_ak, needs_bk = ctx.needs_input_grad[7], ctx.needs_input_grad[8]
        needs_av, needs_bv = ctx.needs_input_grad[12], ctx.needs_input_grad[13]

        db_q = torch.mm(dq_s.t(), h_q * s_q) if needs_bq else None
        db_k = torch.mm(dk_s.t(), h_k * s_k) if needs_bk else None
        db_v = torch.mm(dv_s.t(), h_v * s_v) if needs_bv else None

        d_hq = torch.mm(dq_s, b_q).mul_(s_q) if (needs_x or needs_aq) else None
        d_hk = torch.mm(dk_s, b_k).mul_(s_k) if (needs_x or needs_ak) else None
        d_hv = torch.mm(dv_s, b_v).mul_(s_v) if (needs_x or needs_av) else None

        da_q = None
        da_k = None
        da_v = None
        if needs_aq and needs_ak and needs_av and seed_q >= 0 and seed_k >= 0 and seed_v >= 0:
            x_dq, x_dk, x_dv = _philox_dropout_3x(x2d, p_q, seed_q, p_k, seed_k, p_v, seed_v)
            da_q = torch.mm(d_hq.t(), x_dq)
            del x_dq
            da_k = torch.mm(d_hk.t(), x_dk)
            del x_dk
            da_v = torch.mm(d_hv.t(), x_dv)
            del x_dv
        else:
            if needs_aq:
                x_dq = _philox_dropout(x2d, p_q, seed_q) if seed_q >= 0 else x2d
                da_q = torch.mm(d_hq.t(), x_dq)
                if seed_q >= 0:
                    del x_dq
            if needs_ak:
                x_dk = _philox_dropout(x2d, p_k, seed_k) if seed_k >= 0 else x2d
                da_k = torch.mm(d_hk.t(), x_dk)
                if seed_k >= 0:
                    del x_dk
            if needs_av:
                x_dv = _philox_dropout(x2d, p_v, seed_v) if seed_v >= 0 else x2d
                da_v = torch.mm(d_hv.t(), x_dv)
                if seed_v >= 0:
                    del x_dv

        dx = None
        if needs_x:
            dx2d = torch.mm(dqkvg, w_packed)
            if seed_q >= 0 or seed_k >= 0 or seed_v >= 0:
                d_drop_q = torch.mm(d_hq, a_q)
                d_drop_k = torch.mm(d_hk, a_k)
                d_drop_v = torch.mm(d_hv, a_v)
                _philox_triple_dropout_bwd_add_inplace(
                    dx2d,
                    d_drop_q,
                    p_q,
                    seed_q,
                    d_drop_k,
                    p_k,
                    seed_k,
                    d_drop_v,
                    p_v,
                    seed_v,
                )
                del d_drop_q, d_drop_k, d_drop_v
            else:
                dx2d.addmm_(d_hq, a_q, beta=1.0, alpha=1.0)
                dx2d.addmm_(d_hk, a_k, beta=1.0, alpha=1.0)
                dx2d.addmm_(d_hv, a_v, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

        return (
            dx,
            None,
            da_q,
            db_q,
            None,
            None,
            None,
            da_k,
            db_k,
            None,
            None,
            None,
            da_v,
            db_v,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_packed_qkv_gate_lora(
    attn: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute ``(q, k, v, gate)`` in one packed base GEMM + 3 LoRA adapters, or return ``None``."""
    if not (
        _HAS_TRITON
        and fused_lora_enabled()
        and env_flag("HALO_MUSE_GLIMMER_PACKED_LORA", True)
        and x.is_cuda
        and torch.is_grad_enabled()
        and not isinstance(x, DTensor)
    ):
        return None
    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    gate_proj = getattr(attn, "gate_proj", None)
    if q_proj is None or k_proj is None or v_proj is None or gate_proj is None:
        return None
    if not isinstance(gate_proj, nn.Linear) or hasattr(gate_proj, "lora_A") or gate_proj.bias is not None:
        return None
    w_gate = gate_proj.weight
    if (
        w_gate.ndim != 2
        or not w_gate.is_cuda
        or w_gate.requires_grad
        or isinstance(w_gate, DTensor)
        or w_gate.is_meta
        or w_gate.dtype != x.dtype
        or w_gate.device != x.device
        or x.shape[-1] != w_gate.shape[1]
    ):
        return None

    q_info = _extract_single_lora(q_proj)
    k_info = _extract_single_lora(k_proj)
    v_info = _extract_single_lora(v_proj)
    if q_info is None or k_info is None or v_info is None:
        return None

    w_q, a_q, b_q, s_q, p_q, tr_q = q_info
    w_k, a_k, b_k, s_k, p_k, tr_k = k_info
    w_v, a_v, b_v, s_v, p_v, tr_v = v_info
    for w in (w_q, w_k, w_v):
        if w.dtype != x.dtype or w.device != x.device or w.shape[1] != x.shape[-1]:
            return None

    packed_res = _get_or_pack_weights(attn, "_halo_packed_qkv_gate", (w_q, w_k, w_v, w_gate))
    if packed_res is None:
        return None
    w_packed, offsets = packed_res
    return _FusedPackedQKVGateLoRAFn.apply(
        x,
        w_packed,
        a_q,
        b_q,
        s_q,
        p_q,
        tr_q,
        a_k,
        b_k,
        s_k,
        p_k,
        tr_k,
        a_v,
        b_v,
        s_v,
        p_v,
        tr_v,
        offsets[1],
        offsets[2],
        offsets[3],
        offsets[4],
    )
