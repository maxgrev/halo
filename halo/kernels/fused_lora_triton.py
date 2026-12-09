"""Stateless Philox dropout and fused SwiGLU-Philox Triton kernels for ``halo.kernels.fused_lora``."""

from __future__ import annotations

import torch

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
_NUM_WARPS = 8  # 256 threads = 1 thread per Philox4x32 lane of 4 BF16 elements
_SWIGLU_BLOCK = 512  # Divides 19968 (= 39 * 512) cleanly with zero tail waste
_SWIGLU_QUARTER = _SWIGLU_BLOCK // 4
_SWIGLU_ROWS_PER_PROGRAM = 8
_SWIGLU_NUM_WARPS = 4  # 128 threads = 1 thread per Philox4x32 lane of 4 BF16 elements
_PHILOX_ROUNDS = 7


def _prob_to_u32(p: float) -> int:
    """Convert dropout probability ``p`` to an unsigned 32-bit Philox threshold (passed as int64)."""
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return 0xFFFFFFFF
    return min(0xFFFFFFFF, max(0, int(p * 4294967296.0)))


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

    @triton.jit
    def _mg_swiglu_packed_philox_fwd_kernel(
        gu_ptr,
        y_ptr,
        xdrop_ptr,
        gu_row_stride,
        out_row_stride,
        inter,
        n_rows,
        prob_u32,
        inv_keep_scaled,
        seed,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        WRITE_Y: tl.constexpr,
        WRITE_XDROP: tl.constexpr,
    ):
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        col_block = tl.program_id(1).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        col = col_block * BLOCK + (lane[:, None] * 4 + sub[None, :])
        col_mask = col < inter
        inter_quads = inter // 4
        thresh_u32 = prob_u32.to(tl.uint32)

        for r_off in tl.static_range(ROWS_PER_PROGRAM):
            row = row_base + r_off
            mask = (row < n_rows) & col_mask

            gu_row = gu_ptr + row * gu_row_stride
            g = tl.load(gu_row + col, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(gu_row + inter + col, mask=mask, other=0.0).to(tl.float32)
            s = (g * tl.sigmoid(g)) * u
            s_cast = s.to(y_ptr.dtype.element_ty)

            out_offs = row * out_row_stride + col
            if WRITE_Y:
                tl.store(y_ptr + out_offs, s_cast, mask=mask)
            if WRITE_XDROP:
                counter = row * inter_quads + col_block * QUARTER + lane
                keep = _philox_keep_4x(seed, counter, thresh_u32, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                x_drop = tl.where(keep, s_cast.to(tl.float32) * inv_keep_scaled, 0.0)
                tl.store(xdrop_ptr + out_offs, x_drop.to(xdrop_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_swiglu_packed_philox_bwd_kernel(
        gu_ptr,
        d_swiglu_ptr,
        d_drop_ptr,
        dgu_ptr,
        gu_row_stride,
        ds_row_stride,
        dd_row_stride,
        dgu_row_stride,
        inter,
        n_rows,
        prob_u32,
        inv_keep_scaled,
        seed,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        HAS_DROP: tl.constexpr,
    ):
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        col_block = tl.program_id(1).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        col = col_block * BLOCK + (lane[:, None] * 4 + sub[None, :])
        col_mask = col < inter
        inter_quads = inter // 4
        thresh_u32 = prob_u32.to(tl.uint32)

        for r_off in tl.static_range(ROWS_PER_PROGRAM):
            row = row_base + r_off
            mask = (row < n_rows) & col_mask

            gu_row = gu_ptr + row * gu_row_stride
            g = tl.load(gu_row + col, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(gu_row + inter + col, mask=mask, other=0.0).to(tl.float32)
            ds = tl.load(d_swiglu_ptr + row * ds_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            if HAS_DROP:
                dd = tl.load(d_drop_ptr + row * dd_row_stride + col, mask=mask, other=0.0).to(tl.float32)
                counter = row * inter_quads + col_block * QUARTER + lane
                keep = _philox_keep_4x(seed, counter, thresh_u32, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                ds = ds + tl.where(keep, dd * inv_keep_scaled, 0.0)

            sig = tl.sigmoid(g)
            silu = g * sig
            du = ds * silu
            dg = ds * u * sig * (1.0 + g * (1.0 - sig))

            dgu_row = dgu_ptr + row * dgu_row_stride
            tl.store(dgu_row + col, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
            tl.store(dgu_row + inter + col, du.to(dgu_ptr.dtype.element_ty), mask=mask)


def _philox_dropout(x: torch.Tensor, p: float, seed: int, scale: float = 1.0) -> torch.Tensor:
    """Apply vectorized 4-wide stateless Triton Philox dropout (with optional folded ``scale``) on CUDA."""
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out
    inv_keep = float(scale) / (1.0 - float(p))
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
    x: torch.Tensor,
    p1: float,
    s1: int,
    p2: float,
    s2: int,
    scale1: float = 1.0,
    scale2: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read ``x`` once and emit two independently seeded Philox-dropped tensors (with optional folded scales)."""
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
        float(scale1) / (1.0 - float(p1)),
        int(s1),
        _prob_to_u32(p2),
        float(scale2) / (1.0 - float(p2)),
        int(s2),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )
    return out1, out2


def _philox_dropout_3x(
    x: torch.Tensor,
    p1: float,
    s1: int,
    p2: float,
    s2: int,
    p3: float,
    s3: int,
    scale1: float = 1.0,
    scale2: float = 1.0,
    scale3: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read ``x`` once and emit three independently seeded Philox-dropped tensors (with optional folded scales)."""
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
        float(scale1) / (1.0 - float(p1)),
        int(s1),
        _prob_to_u32(p2),
        float(scale2) / (1.0 - float(p2)),
        int(s2),
        _prob_to_u32(p3),
        float(scale3) / (1.0 - float(p3)),
        int(s3),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )
    return out1, out2, out3


def _philox_dropout_bwd_add_inplace(
    dx: torch.Tensor, d_drop: torch.Tensor, p: float, seed: int, scale: float = 1.0
) -> None:
    """In-place ``dx += scale * philox_dropout_bwd(d_drop, p, seed)`` on contiguous CUDA tensors."""
    n = dx.numel()
    if n == 0:
        return
    inv_keep = float(scale) / (1.0 - float(p))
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
    scale1: float = 1.0,
    scale2: float = 1.0,
) -> None:
    """In-place ``dx += scale1 * drop_bwd(d1, p1, s1) + scale2 * drop_bwd(d2, p2, s2)`` in one Triton launch."""
    n = dx.numel()
    if n == 0:
        return
    inv1 = (float(scale1) / (1.0 - float(p1))) if s1 >= 0 else 1.0
    inv2 = (float(scale2) / (1.0 - float(p2))) if s2 >= 0 else 1.0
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
    scale1: float = 1.0,
    scale2: float = 1.0,
    scale3: float = 1.0,
) -> None:
    """In-place ``dx += scale1 * drop_bwd(d1) + scale2 * drop_bwd(d2) + scale3 * drop_bwd(d3)`` in one launch."""
    n = dx.numel()
    if n == 0:
        return
    inv1 = (float(scale1) / (1.0 - float(p1))) if s1 >= 0 else 1.0
    inv2 = (float(scale2) / (1.0 - float(p2))) if s2 >= 0 else 1.0
    inv3 = (float(scale3) / (1.0 - float(p3))) if s3 >= 0 else 1.0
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


def _swiglu_packed_philox_fwd(
    gu2d: torch.Tensor,
    y_out: torch.Tensor,
    xdrop_out: torch.Tensor,
    inter: int,
    n_rows: int,
    dropout_p: float,
    inv_keep_scaled: float,
    seed: int,
    *,
    write_y: bool,
    write_xdrop: bool,
) -> None:
    """Launch ``_mg_swiglu_packed_philox_fwd_kernel`` over ``[n_rows, 2 * inter]`` packed Gate+Up activations."""
    grid = (triton.cdiv(n_rows, _SWIGLU_ROWS_PER_PROGRAM), triton.cdiv(inter, _SWIGLU_BLOCK))
    prob_u32 = _prob_to_u32(dropout_p) if write_xdrop else 0
    _mg_swiglu_packed_philox_fwd_kernel[grid](
        gu2d,
        y_out,
        xdrop_out,
        gu2d.stride(0),
        (y_out if write_y else xdrop_out).stride(0),
        inter,
        n_rows,
        prob_u32,
        float(inv_keep_scaled) if write_xdrop else 1.0,
        int(seed) if write_xdrop else 0,
        BLOCK=_SWIGLU_BLOCK,
        QUARTER=_SWIGLU_QUARTER,
        ROWS_PER_PROGRAM=_SWIGLU_ROWS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        WRITE_Y=write_y,
        WRITE_XDROP=write_xdrop,
        num_warps=_SWIGLU_NUM_WARPS,
    )


def _swiglu_packed_philox_bwd(
    gu2d: torch.Tensor,
    d_swiglu: torch.Tensor,
    d_drop: torch.Tensor,
    dgu2d: torch.Tensor,
    inter: int,
    n_rows: int,
    dropout_p: float,
    inv_keep_scaled: float,
    seed: int,
    *,
    has_drop: bool,
) -> None:
    """Launch ``_mg_swiglu_packed_philox_bwd_kernel`` computing ``d(gate, up)`` from ``d_swiglu`` and ``d_drop``."""
    grid = (triton.cdiv(n_rows, _SWIGLU_ROWS_PER_PROGRAM), triton.cdiv(inter, _SWIGLU_BLOCK))
    _mg_swiglu_packed_philox_bwd_kernel[grid](
        gu2d,
        d_swiglu,
        d_drop,
        dgu2d,
        gu2d.stride(0),
        d_swiglu.stride(0),
        d_drop.stride(0),
        dgu2d.stride(0),
        inter,
        n_rows,
        _prob_to_u32(dropout_p) if has_drop else 0,
        float(inv_keep_scaled) if has_drop else 1.0,
        int(seed) if has_drop else 0,
        BLOCK=_SWIGLU_BLOCK,
        QUARTER=_SWIGLU_QUARTER,
        ROWS_PER_PROGRAM=_SWIGLU_ROWS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        HAS_DROP=has_drop,
        num_warps=_SWIGLU_NUM_WARPS,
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
