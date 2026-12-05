"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.histogram import sync_free_bincount
from halo.kernels.triton_launch import fast_launch, int_spec_mask, tensor_spec_mask

_BLOCK_H = 1024
_BLOCK_H_V2 = 512
_BLOCK_H_V3 = 1024
_DEFAULT_SM_COUNT = 132
_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = torch.cuda.get_device_properties(idx).multi_processor_count or _DEFAULT_SM_COUNT
        _SM_COUNT_CACHE[idx] = sm
    return sm
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16

_MOE_PERMUTE_HITS: dict[str, int] = {
    "fused_wire_pad": 0,
    "strided_gather_fwd": 0,
    "v2_gather_reduce": 0,
    "v2_gather_fwd": 0,
    "v2_unpermute_bwd": 0,
}


def moe_fused_wire_pad_enabled() -> bool:
    """Gate fused wire-width zero-padding on MoE gather/unpermute and strided Triton gather/unsort."""
    return env_flag("HALO_MOE_FUSED_WIRE_PAD", True)


def moe_permute_v2_enabled() -> bool:
    """Gate V2 MoE permute/unpermute Triton kernels (sentinel skip, BLOCK_H=512, 128-bit vector IO)."""
    return env_flag("HALO_MOE_PERMUTE_V2", True)


def get_moe_permute_hits() -> dict[str, int]:
    """Return a copy of the MoE permute runtime activation counters."""
    return dict(_MOE_PERMUTE_HITS)


def reset_moe_permute_hits() -> None:
    """Reset the MoE permute runtime activation counters."""
    for key in _MOE_PERMUTE_HITS:
        _MOE_PERMUTE_HITS[key] = 0


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src", "out_stride_row"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    out_stride_row,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    OUT_COLS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1) * BLOCK_H
    cols = col_start + tl.arange(0, BLOCK_H)
    out_mask = cols < OUT_COLS
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if col_start < hidden:
        col_mask = cols < hidden
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k)
            valid = src_row < n_src
            vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
            acc += vals
        if col_start + BLOCK_H > hidden:
            acc = tl.where(col_mask, acc, 0.0)
    tl.store(out_ptr + row * out_stride_row + cols, acc, mask=out_mask)


@triton.jit(do_not_specialize=["n_dst", "src_stride_row"])
def _gather_permute_fwd_kernel(
    src_ptr,
    idx_ptr,
    dst_ptr,
    n_dst,
    hidden,
    src_stride_row,
    BLOCK_H: tl.constexpr,
):
    """Gather rows from row-strided ``src`` (stride ``(src_stride_row, 1)``) into contiguous ``[n_dst, hidden]``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_dst:
        return
    src_row = tl.load(idx_ptr + row).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    vals = tl.load(src_ptr + src_row * src_stride_row + cols, mask=mask)
    tl.store(dst_ptr + row * hidden + cols, vals, mask=mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


@triton.jit(do_not_specialize=["n_src", "out_stride_row"])
def _gather_reduce_v2_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    active_rows_ptr,
    n_src,
    hidden,
    out_stride_row,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    OUT_COLS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED8: tl.constexpr,
    HAS_ACTIVE_ROWS: tl.constexpr = False,
):
    """V2 gather-reduce with warp-uniform sentinel skip, BLOCK_H=512, 128-bit vector IO, and active-rows skip."""
    col_start = tl.program_id(1) * BLOCK_H
    cols = col_start + tl.arange(0, BLOCK_H)
    if ALIGNED8:
        tl.assume(hidden % 8 == 0)
        tl.assume(out_stride_row % 8 == 0)
        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
    out_mask = cols < OUT_COLS
    col_mask = cols < hidden
    if HAS_ACTIVE_ROWS:
        limit = tl.load(active_rows_ptr).to(tl.int64)
        row = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        while row < limit:
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if col_start < hidden:
                inv_row_ptr = inv_map_ptr + row * TOP_K
                for k in tl.static_range(TOP_K):
                    src_row = tl.load(inv_row_ptr + k).to(tl.int64)
                    if src_row < n_src:
                        src_off = src_row * hidden
                        if ALIGNED8:
                            src_off = tl.multiple_of(src_off, 8)
                        vals = tl.load(src_ptr + src_off + cols, mask=col_mask, other=0.0).to(tl.float32)
                        if HAS_WEIGHT:
                            vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                        acc += vals
                if col_start + BLOCK_H > hidden:
                    acc = tl.where(col_mask, acc, 0.0)
            out_off = row * out_stride_row
            if ALIGNED8:
                out_off = tl.multiple_of(out_off, 8)
            tl.store(out_ptr + out_off + cols, acc, mask=out_mask)
            row += step
        return
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if col_start < hidden:
        inv_row_ptr = inv_map_ptr + row * TOP_K
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_row_ptr + k).to(tl.int64)
            if src_row < n_src:
                src_off = src_row * hidden
                if ALIGNED8:
                    src_off = tl.multiple_of(src_off, 8)
                vals = tl.load(src_ptr + src_off + cols, mask=col_mask, other=0.0).to(tl.float32)
                if HAS_WEIGHT:
                    vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                acc += vals
        if col_start + BLOCK_H > hidden:
            acc = tl.where(col_mask, acc, 0.0)
    out_off = row * out_stride_row
    if ALIGNED8:
        out_off = tl.multiple_of(out_off, 8)
    tl.store(out_ptr + out_off + cols, acc, mask=out_mask)


@triton.jit(do_not_specialize=["n_src", "n_out", "out_stride_row"])
def _gather_reduce_v3_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    active_rows_ptr,
    n_src,
    n_out,
    hidden,
    out_stride_row,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    OUT_COLS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED8: tl.constexpr,
    HAS_ACTIVE_ROWS: tl.constexpr = False,
    SORTED_INV_MAP: tl.constexpr = False,
):
    """Persistent 1-CTA-per-row gather-reduce: reads ``inv_map`` once per row across all ``BLOCK_H`` tiles, uses
    streaming ``evict_first`` loads/stores, and optionally early-exits on the first sorted sentinel."""
    if ALIGNED8:
        tl.assume(hidden % 8 == 0)
        tl.assume(out_stride_row % 8 == 0)
    limit = tl.load(active_rows_ptr).to(tl.int64) if HAS_ACTIVE_ROWS else n_out.to(tl.int64)
    row = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    while row < limit:
        inv_row_ptr = inv_map_ptr + row * TOP_K
        out_off = row * out_stride_row
        if ALIGNED8:
            out_off = tl.multiple_of(out_off, 8)
        for col_start in range(0, OUT_COLS, BLOCK_H):
            cols = col_start + tl.arange(0, BLOCK_H)
            if ALIGNED8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            out_mask = cols < OUT_COLS
            col_mask = cols < hidden
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if col_start < hidden:
                if SORTED_INV_MAP:
                    k = 0
                    active = True
                    while k < TOP_K and active:
                        src_row = tl.load(inv_row_ptr + k).to(tl.int64)
                        if src_row < n_src:
                            src_off = src_row * hidden
                            if ALIGNED8:
                                src_off = tl.multiple_of(src_off, 8)
                            vals = tl.load(
                                src_ptr + src_off + cols,
                                mask=col_mask,
                                other=0.0,
                                eviction_policy="evict_first",
                            ).to(tl.float32)
                            if HAS_WEIGHT:
                                vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                            acc += vals
                            k += 1
                        else:
                            active = False
                else:
                    for k in tl.static_range(TOP_K):
                        src_row = tl.load(inv_row_ptr + k).to(tl.int64)
                        if src_row < n_src:
                            src_off = src_row * hidden
                            if ALIGNED8:
                                src_off = tl.multiple_of(src_off, 8)
                            vals = tl.load(
                                src_ptr + src_off + cols,
                                mask=col_mask,
                                other=0.0,
                                eviction_policy="evict_first",
                            ).to(tl.float32)
                            if HAS_WEIGHT:
                                vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                            acc += vals
                if col_start + BLOCK_H > hidden:
                    acc = tl.where(col_mask, acc, 0.0)
            tl.store(out_ptr + out_off + cols, acc, mask=out_mask, eviction_policy="evict_first")
        row += step


@triton.jit(do_not_specialize=["n_dst", "src_stride_row"])
def _gather_permute_fwd_v2_kernel(
    src_ptr,
    idx_ptr,
    dst_ptr,
    active_n_ptr,
    n_dst,
    hidden,
    src_stride_row,
    HAS_ACTIVE_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    """V2 persistent grid-stride gather from row-strided ``src`` into contiguous ``[n_dst, hidden]``."""
    col_start = tl.program_id(1) * BLOCK_H
    cols = col_start + tl.arange(0, BLOCK_H)
    if ALIGNED8:
        tl.assume(hidden % 8 == 0)
        tl.assume(src_stride_row % 8 == 0)
        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
    mask = cols < hidden
    limit = tl.load(active_n_ptr).to(tl.int64) if HAS_ACTIVE_N else n_dst.to(tl.int64)
    row = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    while row < limit:
        src_row = tl.load(idx_ptr + row).to(tl.int64)
        src_off = src_row * src_stride_row
        dst_off = row * hidden
        if ALIGNED8:
            src_off = tl.multiple_of(src_off, 8)
            dst_off = tl.multiple_of(dst_off, 8)
        vals = tl.load(src_ptr + src_off + cols, mask=mask)
        tl.store(dst_ptr + dst_off + cols, vals, mask=mask, eviction_policy="evict_first")
        row += step


@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_v2_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    active_n_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    HAS_ACTIVE_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    """V2 weighted unpermute backward with BLOCK_H=512, 128-bit IO hints, and L2-preserving eviction policies."""
    if ALIGNED8:
        tl.assume(hidden % 8 == 0)
        tl.assume(grad_out_stride % 8 == 0)
    if HAS_ACTIVE_N:
        limit = tl.load(active_n_ptr).to(tl.int64)
        row = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        while row < limit:
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            weight = tl.load(weight_ptr + row).to(tl.float32)
            grad_out_row_off = token * grad_out_stride
            expert_row_off = row * hidden
            if ALIGNED8:
                grad_out_row_off = tl.multiple_of(grad_out_row_off, 8)
                expert_row_off = tl.multiple_of(expert_row_off, 8)
            dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                if ALIGNED8:
                    cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                mask = cols < hidden
                grad = tl.load(grad_out_ptr + grad_out_row_off + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(
                    grad_expert_ptr + expert_row_off + cols,
                    grad * weight,
                    mask=mask,
                    eviction_policy="evict_first",
                )
                if weight_grad:
                    y = tl.load(
                        expert_out_ptr + expert_row_off + cols,
                        mask=mask,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    dot += grad * y
            if weight_grad:
                tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))
            row += step
        return
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    grad_out_row_off = token * grad_out_stride
    expert_row_off = row * hidden
    if ALIGNED8:
        grad_out_row_off = tl.multiple_of(grad_out_row_off, 8)
        expert_row_off = tl.multiple_of(expert_row_off, 8)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        if ALIGNED8:
            cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + grad_out_row_off + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            grad_expert_ptr + expert_row_off + cols,
            grad * weight,
            mask=mask,
            eviction_policy="evict_first",
        )
        if weight_grad:
            y = tl.load(
                expert_out_ptr + expert_row_off + cols,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    wire_padded_cols: int = 0,
    active_rows_ptr: torch.Tensor | None = None,
    sorted_inv_map: bool = False,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight.

    When ``wire_padded_cols > hidden`` and ``HALO_MOE_FUSED_WIRE_PAD`` is enabled, allocates a wire-width buffer
    ``[n_out, wire_padded_cols]``, zero-fills ``[hidden:wire_padded_cols]`` in the same Triton pass, and returns the
    ``[:, :hidden]`` view tagged with ``_halo_wire_padded_cols`` so DeepEP's ``_pad`` can zero-copy bypass it.
    """
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    use_wire_pad = wire_padded_cols > hidden and moe_fused_wire_pad_enabled()
    if use_wire_pad:
        out_cols = wire_padded_cols
        buf = torch.empty((n_out, out_cols), device=src.device, dtype=src.dtype)
        out = buf[:, :hidden]
        out._halo_wire_padded_cols = out_cols
    else:
        out_cols = hidden
        buf = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
        out = buf
    if n_out == 0:
        return out
    if not src.is_contiguous():
        src = src.contiguous()
    weight_c = (weight if weight.is_contiguous() else weight.contiguous()) if weight is not None else src
    inv_map_c = inv_map if inv_map.is_contiguous() else inv_map.contiguous()
    has_active = active_rows_ptr is not None
    if moe_permute_v2_enabled() or has_active:
        act_arg = active_rows_ptr if has_active else inv_map_c
        aligned8 = hidden % 8 == 0 and out_cols % 8 == 0
        block_h = _BLOCK_H_V3 if out_cols >= _BLOCK_H_V3 else _BLOCK_H_V2
        sm_count = _get_sm_count(src.device)
        grid = (min(n_out, sm_count * 16),)
        dev_idx = src.device.index if src.device.index is not None else torch.cuda.current_device()
        fast_launch(
            _gather_reduce_v3_kernel,
            (
                src.dtype,
                weight_c.dtype,
                inv_map_c.dtype,
                buf.dtype,
                act_arg.dtype,
                top_k,
                weight is not None,
                out_cols,
                block_h,
                aligned8,
                has_active,
                sorted_inv_map,
                int_spec_mask((hidden,)),
                tensor_spec_mask((src, weight_c, inv_map_c, buf, act_arg)),
            ),
            grid,
            (src, weight_c, inv_map_c, buf, act_arg, src.shape[0], n_out, hidden, out_cols),
            {
                "TOP_K": top_k,
                "HAS_WEIGHT": weight is not None,
                "OUT_COLS": out_cols,
                "BLOCK_H": block_h,
                "ALIGNED8": aligned8,
                "HAS_ACTIVE_ROWS": has_active,
                "SORTED_INV_MAP": sorted_inv_map,
                "num_warps": 4,
            },
            dev_idx=dev_idx,
        )
        _MOE_PERMUTE_HITS["v2_gather_reduce"] += 1
    else:
        grid = (n_out, triton.cdiv(out_cols, _BLOCK_H))
        _gather_reduce_kernel[grid](
            src,
            weight_c,
            inv_map_c,
            buf,
            src.shape[0],
            hidden,
            out_cols,
            TOP_K=top_k,
            HAS_WEIGHT=weight is not None,
            OUT_COLS=out_cols,
            BLOCK_H=_BLOCK_H,
        )
    if use_wire_pad:
        _MOE_PERMUTE_HITS["fused_wire_pad"] += 1
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    wire_padded_cols: int = 0,
    active_rows_ptr: torch.Tensor | None = None,
    sorted_inv_map: bool = False,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(
            src,
            inv_map,
            weight,
            wire_padded_cols=wire_padded_cols,
            active_rows_ptr=active_rows_ptr,
            sorted_inv_map=sorted_inv_map,
        )
    return padded_gather_reduce(src, inv_map, weight)


def gather_permute_forward_cuda(
    tokens: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    *,
    active_n_ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather ``tokens[sorted_token_idx]`` on CUDA without creating an autograd node."""
    if (
        tokens.is_cuda
        and tokens.ndim == 2
        and tokens.stride(-1) == 1
        and tokens.shape[1] > 0
        and sorted_token_idx.ndim == 1
        and sorted_token_idx.numel() > 0
        and moe_fused_wire_pad_enabled()
    ):
        idx = sorted_token_idx.contiguous()
        n_dst = idx.shape[0]
        hidden = tokens.shape[1]
        out = torch.empty((n_dst, hidden), device=tokens.device, dtype=tokens.dtype)
        has_active = active_n_ptr is not None
        if moe_permute_v2_enabled() or has_active:
            src_stride = tokens.stride(0)
            act_arg = active_n_ptr if has_active else idx
            aligned8 = hidden % 8 == 0 and src_stride % 8 == 0
            block_h = _BLOCK_H_V3 if hidden >= _BLOCK_H_V3 else _BLOCK_H_V2
            sm_count = _get_sm_count(tokens.device)
            grid = (min(n_dst, sm_count * 16), triton.cdiv(hidden, block_h))
            dev_idx = tokens.device.index if tokens.device.index is not None else torch.cuda.current_device()
            fast_launch(
                _gather_permute_fwd_v2_kernel,
                (
                    tokens.dtype,
                    idx.dtype,
                    out.dtype,
                    act_arg.dtype,
                    has_active,
                    block_h,
                    aligned8,
                    int_spec_mask((hidden,)),
                    tensor_spec_mask((tokens, idx, out, act_arg)),
                ),
                grid,
                (tokens, idx, out, act_arg, n_dst, hidden, src_stride),
                {
                    "HAS_ACTIVE_N": has_active,
                    "BLOCK_H": block_h,
                    "ALIGNED8": aligned8,
                    "num_warps": 4,
                },
                dev_idx=dev_idx,
            )
            _MOE_PERMUTE_HITS["v2_gather_fwd"] += 1
        else:
            grid = (n_dst, triton.cdiv(hidden, _BLOCK_H))
            _gather_permute_fwd_kernel[grid](
                tokens,
                idx,
                out,
                n_dst,
                hidden,
                tokens.stride(0),
                BLOCK_H=_BLOCK_H,
                num_warps=8,
            )
        _MOE_PERMUTE_HITS["strided_gather_fwd"] += 1
        return out
    return tokens.index_select(0, sorted_token_idx)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    _supports_wire_pad = True

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        wire_padded_cols: int = 0,
        active_n_ptr: torch.Tensor | None = None,
    ):
        ctx.save_for_backward(inv_map)
        ctx.wire_padded_cols = int(wire_padded_cols)
        return gather_permute_forward_cuda(tokens, sorted_token_idx, active_n_ptr=active_n_ptr)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map, wire_padded_cols=ctx.wire_padded_cols), None, None, None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    _supports_wire_pad = True

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map, wire_padded_cols: int = 0):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights, wire_padded_cols=int(wire_padded_cols))

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            if moe_permute_v2_enabled():
                grad_out_stride = grad_out.stride(0)
                exp_arg = expert_out if ctx.weight_grad else grad_expert
                aligned8 = hidden % 8 == 0 and grad_out_stride % 8 == 0
                dev_idx = grad_out.device.index if grad_out.device.index is not None else torch.cuda.current_device()
                fast_launch(
                    _weighted_unpermute_bwd_v2_kernel,
                    (
                        grad_out.dtype,
                        exp_arg.dtype,
                        weights.dtype,
                        sorted_token_idx.dtype,
                        grad_expert.dtype,
                        grad_weights.dtype,
                        False,
                        _BLOCK_H,
                        aligned8,
                        int_spec_mask((hidden,)),
                        tensor_spec_mask(
                            (grad_out, exp_arg, weights, sorted_token_idx, grad_expert, grad_weights, sorted_token_idx)
                        ),
                    ),
                    (n_sorted,),
                    (
                        grad_out,
                        exp_arg,
                        weights,
                        sorted_token_idx,
                        grad_expert,
                        grad_weights,
                        sorted_token_idx,
                        hidden,
                        grad_out_stride,
                        int(ctx.weight_grad),
                    ),
                    {
                        "HAS_ACTIVE_N": False,
                        "BLOCK_H": _BLOCK_H,
                        "ALIGNED8": aligned8,
                        "num_warps": 4,
                    },
                    dev_idx=dev_idx,
                )
                _MOE_PERMUTE_HITS["v2_unpermute_bwd"] += 1
            else:
                _weighted_unpermute_bwd_kernel[(n_sorted,)](
                    grad_out,
                    # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                    expert_out if ctx.weight_grad else grad_expert,
                    weights,
                    sorted_token_idx,
                    grad_expert,
                    grad_weights,
                    hidden,
                    grad_out.stride(0),
                    int(ctx.weight_grad),
                    BLOCK_H=_BLOCK_H,
                )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(
    num_tokens: int,
    hidden: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    wire_padded_cols: int = 0,
) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    if wire_padded_cols > hidden:
        strided_tokens = torch.zeros((num_tokens, wire_padded_cols), device=device, dtype=dtype)[:, :hidden]
        strided_tokens.requires_grad_(True)
        permuted_w = MoEGatherPermute.apply(strided_tokens, sorted_token_idx, inv_map, wire_padded_cols)
        unpermuted_w = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map, wire_padded_cols)
        grad_unperm = torch.zeros((num_tokens, wire_padded_cols), device=device, dtype=dtype)[:, :hidden]
        torch.autograd.grad(
            (permuted_w, unpermuted_w),
            (strided_tokens, expert_out, weights),
            (torch.zeros_like(permuted_w), grad_unperm),
        )
    elif device.type == "cuda":
        strided_tokens = torch.zeros((num_tokens, hidden + 16), device=device, dtype=dtype)[:, :hidden]
        MoEGatherPermute.apply(strided_tokens, sorted_token_idx, inv_map)
    if device.type == "cuda" and moe_permute_v2_enabled() and hidden % 8 == 0:
        unaligned_stride = hidden + 1
        unaligned_tokens = torch.zeros((num_tokens, unaligned_stride), device=device, dtype=dtype)[:, :hidden]
        MoEGatherPermute.apply(unaligned_tokens, sorted_token_idx, inv_map)
        unpermuted_u = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
        grad_unaligned = torch.zeros((num_tokens, unaligned_stride), device=device, dtype=dtype)[:, :hidden]
        torch.autograd.grad(unpermuted_u, (expert_out, weights), grad_unaligned)
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
