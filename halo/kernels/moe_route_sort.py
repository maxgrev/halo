"""Expert-sorted routing for the grouped-GEMM MoE compute. On CUDA a counting sort in three Triton launches, sized by
the dispatch's host-side receive counts or, at ``ep_size`` 1, by every slot; off CUDA the torch construction."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount
from halo.kernels.moe_permute import build_inv_map, moe_fused_wire_pad_enabled
from halo.kernels.triton_launch import fast_launch, int_spec_mask, tensor_spec_mask

_UNSORT_WEIGHTS_BWD_HITS = 0


def get_unsort_weights_bwd_hits() -> int:
    """Return the count of single-launch Triton unsort-weights backward launches."""
    return _UNSORT_WEIGHTS_BWD_HITS


def reset_unsort_weights_bwd_hits() -> None:
    """Reset the single-launch Triton unsort-weights backward hit counter."""
    global _UNSORT_WEIGHTS_BWD_HITS
    _UNSORT_WEIGHTS_BWD_HITS = 0


# Whole rows of the padded top_k, so every slot of a row lands in the one program that builds its ``inv_map``.
_BLOCK_SLOTS = 1024
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
# Elements of one scan tile, blocks x padded local experts.
_SCAN_TILE = 2048
RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
# At ep_size 1 no dispatch pads, so an id outside the local range came from the routing itself.
NONLOCAL_EXPERT_ID_MESSAGE = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)


@triton.jit
def _block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
    # This program's ROWS rows as ROWS * K_PAD lanes in slot order; lanes past TOP_K or the last row hold no slot.
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
    local = exists & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


# The row, block and slot counts change every dispatch; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _histogram_kernel(
    experts_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
):
    # hist[b, e] = the local slots of block b routed to expert e.
    _, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit(do_not_specialize=["n_blocks", "n_valid", "n_rows"])
def _scan_kernel(
    hist_ptr,
    offs_ptr,
    shift_ptr,
    ok_ptr,
    active_rows_ptr,
    n_blocks,
    n_local,
    n_valid,
    n_rows,
    E_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
    ROWS: tl.constexpr = 1,
    ALLOW_CAP_BOUND: tl.constexpr = False,
    TRACK_ACTIVE_ROWS: tl.constexpr = False,
):
    # offs[e] = the end of expert e's group, its slots and every lower expert's summed over the blocks.
    # shift[b, e] = where block b's first expert-e slot lands, minus that slot's position in the block's sorted order.
    # ok = the local slots match n_valid (or <= n_valid under fixed-capacity async dispatch).
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    max_blk = tl.full((), -1, dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
        if TRACK_ACTIVE_ROWS:
            has_any = (tl.sum(h, axis=1) > 0) & (b < n_blocks)
            blk_max = tl.max(tl.where(has_any, b, -1), axis=0)
            max_blk = tl.maximum(max_blk, blk_max)
    end = tl.cumsum(totals, axis=0)
    tl.store(offs_ptr + e, end, mask=e < n_local)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)
    total_valid = tl.sum(totals, axis=0)
    ok_val = (total_valid <= n_valid) if ALLOW_CAP_BOUND else (total_valid == n_valid)
    tl.store(ok_ptr, ok_val.to(tl.int32))
    if TRACK_ACTIVE_ROWS:
        active_rows = tl.where(
            max_blk >= 0,
            tl.minimum((max_blk.to(tl.int64) + 1) * ROWS, n_rows.to(tl.int64)),
            0,
        )
        tl.store(active_rows_ptr, active_rows.to(tl.int32))


@triton.jit(do_not_specialize=["n_rows", "n_valid"])
def _place_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    active_rows_ptr,
    n_rows,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
    HAS_ACTIVE_ROWS: tl.constexpr = False,
    SORTED_INV_MAP: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64)
    if HAS_ACTIVE_ROWS:
        active_rows = tl.load(active_rows_ptr).to(tl.int64)
        if pid * ROWS >= active_rows:
            return
    lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    # The block's slots by expert, in slot order within one: (expert, lane) packed in one int64 and sorted, the
    # non-local slots keyed past every expert. A sorted lane's position is its index ``lane``.
    key = tl.where(local, expert, n_local).to(tl.int64)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
    s_key = packed >> LANE_BITS
    s_lane = packed - (s_key << LANE_BITS)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_valid)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot_in_row = s_lane % K_PAD
    s_slot = s_row * TOP_K + s_slot_in_row
    tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
    tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
    tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
    if SORTED_INV_MAP:
        # Back in slot order by a sort on the lane (every lane distinct), then each row's sorted positions ascending, its
        # non-local slots last as the sentinel n_valid.
        dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
        tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
        row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
        tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))
    else:
        # Fast direct scatter: skips both the 1024-elem inverse sort and per-row inv_map sort.
        # ``dest`` is bit-identical; ``inv_map`` holds the same per-row destinations + sentinels in original top_k order.
        s_exists = (s_row < n_rows) & (s_slot_in_row < TOP_K)
        tl.store(dest_ptr + s_slot, s_dest.to(tl.int32), mask=s_exists)
        tl.store(inv_map_ptr + s_slot, s_dest, mask=s_exists)


@triton.jit(do_not_specialize=["n_slots", "n_valid"])
def _unsort_weights_bwd_kernel(
    sorted_grad_ptr,
    dest_ptr,
    grad_out_ptr,
    active_rows_ptr,
    n_slots,
    n_valid,
    BLOCK: tl.constexpr,
    TOP_K: tl.constexpr = 1,
    HAS_ACTIVE_ROWS: tl.constexpr = False,
):
    """Gather each routing slot's weight gradient from ``sorted_grad_ptr[dest[idx]]``, zeroing sentinel/inactive slots."""
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_range = idx < n_slots
    if HAS_ACTIVE_ROWS:
        active_slots = tl.load(active_rows_ptr).to(tl.int64) * TOP_K
        in_active = in_range & (idx < active_slots)
        d = tl.load(dest_ptr + idx, mask=in_active, other=n_valid).to(tl.int64)
        val = tl.load(sorted_grad_ptr + d, mask=in_active & (d >= 0) & (d < n_valid), other=0.0)
    else:
        d = tl.load(dest_ptr + idx, mask=in_range, other=n_valid).to(tl.int64)
        val = tl.load(sorted_grad_ptr + d, mask=in_range & (d >= 0) & (d < n_valid), other=0.0)
    tl.store(grad_out_ptr + idx, val, mask=in_range)


def counting_sort_forward_cuda(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    *,
    allow_nonlocal: bool = False,
    zero_init_token_idx: bool = True,
    out_weight_dtype: torch.dtype | None = None,
    return_active_rows: bool = False,
    sorted_inv_map: bool = True,
):
    """Run the 3-launch CUDA counting sort without creating an autograd node.

    Returns ``(sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest)``, or a 7-tuple appending
    ``active_rows`` (1-element int32 GPU tensor upper-bounding active received rows) when ``return_active_rows=True``.
    """
    n_rows, top_k = experts.shape
    device = experts.device
    dev_idx = (
        device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else 0)
    )
    k_pad = triton.next_power_of_2(top_k)
    rows = _BLOCK_SLOTS // k_pad
    e_pad = triton.next_power_of_2(num_local_experts)
    n_blocks = triton.cdiv(n_rows, rows)
    fixed_cap = counts is None and bool(allow_nonlocal)
    n_valid = n_rows * top_k if counts is None else sum(counts)
    if not experts.is_contiguous():
        experts = experts.contiguous()
    if not weights.is_contiguous():
        weights = weights.contiguous()
    hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
    shift = torch.empty_like(hist)
    offs = torch.empty(num_local_experts, dtype=torch.int32, device=device)
    ok = torch.empty(1, dtype=torch.int32, device=device)
    track_active = bool(return_active_rows)
    active_rows = torch.empty(1, dtype=torch.int32, device=device) if track_active else ok
    dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
    sorted_token_idx = (
        torch.zeros(n_valid, dtype=torch.long, device=device)
        if (fixed_cap and zero_init_token_idx)
        else torch.empty(n_valid, dtype=torch.long, device=device)
    )
    sw_dtype = out_weight_dtype if out_weight_dtype is not None else weights.dtype
    sorted_weights = torch.empty(n_valid, dtype=sw_dtype, device=device)
    sorted_expert_ids = torch.empty(n_valid, dtype=experts.dtype, device=device)
    inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
    block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
    n_local_spec = int_spec_mask((num_local_experts,))
    if n_blocks > 0:
        fast_launch(
            _histogram_kernel,
            (
                experts.dtype,
                top_k,
                k_pad,
                rows,
                e_pad,
                n_local_spec,
                tensor_spec_mask((experts, hist)),
            ),
            (n_blocks,),
            (experts, hist, n_rows, num_local_experts),
            block,
            dev_idx=dev_idx,
        )
    scan_chunk = max(1, _SCAN_TILE // e_pad)
    fast_launch(
        _scan_kernel,
        (
            e_pad,
            scan_chunk,
            rows,
            fixed_cap,
            track_active,
            n_local_spec,
            tensor_spec_mask((hist, offs, shift, ok, active_rows)),
        ),
        (1,),
        (hist, offs, shift, ok, active_rows, n_blocks, num_local_experts, n_valid, n_rows),
        {
            "E_PAD": e_pad,
            "CHUNK": scan_chunk,
            "ROWS": rows,
            "ALLOW_CAP_BOUND": fixed_cap,
            "TRACK_ACTIVE_ROWS": track_active,
        },
        dev_idx=dev_idx,
    )
    # Before the placement, as a wrong total would write past the outputs the counts sized or leave them short.
    # Under fixed_cap, n_valid == n_rows * top_k >= total_valid always holds by construction.
    if not fixed_cap:
        torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
    if n_blocks > 0:
        sorted_inv = bool(sorted_inv_map)
        fast_launch(
            _place_kernel,
            (
                experts.dtype,
                weights.dtype,
                sw_dtype,
                top_k,
                k_pad,
                rows,
                e_pad,
                _LANE_BITS,
                track_active,
                sorted_inv,
                n_local_spec,
                tensor_spec_mask(
                    (
                        experts,
                        weights,
                        shift,
                        dest,
                        sorted_token_idx,
                        sorted_weights,
                        sorted_expert_ids,
                        inv_map,
                        active_rows,
                    )
                ),
            ),
            (n_blocks,),
            (
                experts,
                weights,
                shift,
                dest,
                sorted_token_idx,
                sorted_weights,
                sorted_expert_ids,
                inv_map,
                active_rows,
                n_rows,
                num_local_experts,
                n_valid,
            ),
            {
                "LANE_BITS": _LANE_BITS,
                "HAS_ACTIVE_ROWS": track_active,
                "SORTED_INV_MAP": sorted_inv,
                **block,
            },
            dev_idx=dev_idx,
        )
    if track_active:
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, active_rows
    return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest


def counting_sort_backward_cuda(
    sorted_weights_grad: torch.Tensor,
    dest: torch.Tensor,
    weights_shape: torch.Size | tuple[int, ...],
    *,
    active_rows_ptr: torch.Tensor | None = None,
    top_k: int = 1,
) -> torch.Tensor:
    """Unsort routing weight gradients using the single-launch Triton kernel."""
    if sorted_weights_grad.is_cuda and moe_fused_wire_pad_enabled():
        n_slots = dest.numel()
        grad_out = torch.empty(n_slots, dtype=sorted_weights_grad.dtype, device=sorted_weights_grad.device)
        if n_slots > 0:
            sorted_grad = (
                sorted_weights_grad if sorted_weights_grad.is_contiguous() else sorted_weights_grad.contiguous()
            )
            dest_c = dest if dest.is_contiguous() else dest.contiguous()
            n_valid = sorted_grad.shape[0]
            has_active = active_rows_ptr is not None
            act_arg = active_rows_ptr if has_active else dest_c
            dev_idx = (
                sorted_grad.device.index
                if sorted_grad.device.index is not None
                else (torch.cuda.current_device() if sorted_grad.device.type == "cuda" else 0)
            )
            fast_launch(
                _unsort_weights_bwd_kernel,
                (
                    sorted_grad.dtype,
                    dest_c.dtype,
                    grad_out.dtype,
                    act_arg.dtype,
                    _BLOCK_SLOTS,
                    top_k,
                    has_active,
                    tensor_spec_mask((sorted_grad, dest_c, grad_out, act_arg)),
                ),
                (triton.cdiv(n_slots, _BLOCK_SLOTS),),
                (sorted_grad, dest_c, grad_out, act_arg, n_slots, n_valid),
                {
                    "BLOCK": _BLOCK_SLOTS,
                    "TOP_K": top_k,
                    "HAS_ACTIVE_ROWS": has_active,
                },
                dev_idx=dev_idx,
            )
            global _UNSORT_WEIGHTS_BWD_HITS
            _UNSORT_WEIGHTS_BWD_HITS += 1
        return grad_out.view(weights_shape)
    grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest)
    return grad.view(weights_shape)


class _CountingSort(torch.autograd.Function):
    """Only the gate weights carry a gradient, each slot's read back at its sorted position."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
        allow_nonlocal: bool = False,
    ):
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest = counting_sort_forward_cuda(
            experts,
            weights,
            num_local_experts,
            counts,
            allow_nonlocal=allow_nonlocal,
            zero_init_token_idx=True,
        )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        # The integer outputs take no gradient; materialized, each would cost a zero-fill in every backward.
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None, None
        (dest,) = ctx.saved_tensors
        return counting_sort_backward_cuda(sorted_weights_grad, dest, ctx.weights_shape), None, None, None, None


# Eager under torch.compile, as its kernels are already fused and, traced, the host counts would become graph inputs
# that change every step.
@torch.compiler.disable
def _counting_sort(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    *,
    allow_nonlocal: bool = False,
):
    return _CountingSort.apply(weights, experts, num_local_experts, counts, bool(allow_nonlocal))


def _argsort_routing(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    *,
    allow_nonlocal: bool = False,
):
    """``counts`` sizes the compaction, None when every id is local (or ``allow_nonlocal=True`` filters valid ids)."""
    n_rows, top_k = experts.shape
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None and not allow_nonlocal:
        # An id outside the range would be sorted in as an expert of its own, misaligning the groups.
        torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
    elif counts is None:
        valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    else:
        num_valid = sum(counts)
        # A count that disagrees with the received ids would silently truncate or -1-pad the compaction.
        torch._assert_async(valid.sum() == num_valid, RECEIVE_COUNTS_DISAGREE)
        valid_idx = torch.nonzero_static(valid, size=num_valid).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    # unique_consecutive(return_counts=True) would size its output from the run count.
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_rows, top_k)
    return sorted_token_idx, flat_weights[order], sorted_expert_ids, offs, inv_map


def sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    *,
    allow_nonlocal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each local expert's slots in slot order, ids outside ``[0, num_local_experts)`` (DeepEP's ``-1``) dropped,
    ``offs`` the int32 group ends. ``counts[e]`` is the host-side slot count of expert ``e``, None when every id is
    local (or when ``allow_nonlocal=True`` allocates a fixed upper-bound capacity under sync-free dispatch); a size
    that disagrees with the ids trips a device-side assert. On CUDA nothing is read back and the kernels take only
    unspecialized launch scalars, so one compile serves every receive, where the torch argsort picks kernels by slot
    count. A per-sort copy of the counts would stage through a pinned host block and grow the pinned pool. Both paths
    return the same integers in the same order."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if experts.is_cuda:
        if allow_nonlocal:
            return _counting_sort(experts, weights, num_local_experts, counts, allow_nonlocal=True)
        return _counting_sort(experts, weights, num_local_experts, counts)
    if allow_nonlocal:
        return _argsort_routing(experts, weights, num_local_experts, counts, allow_nonlocal=True)
    return _argsort_routing(experts, weights, num_local_experts, counts)


def warm_route_sort_kernels(top_k: int, num_local_experts: int, device: torch.device) -> None:
    """Sort one synthetic receive forward and backward with grad enabled; one call covers every receive size, with
    counts or without. The ids and weights carry the dtypes the expert compute is handed: int64 (DeepEP's
    ``topk_idx_t``, the routers' top-k) and fp32 (DeepEP's, and every family's routing casts to it)."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_weights = sort_routing_by_expert(experts, weights, num_local_experts, counts)[1]
    torch.autograd.grad(sorted_weights.sum(), weights)
    if device.type == "cuda":
        sorted_weights_cap = sort_routing_by_expert(experts, weights, num_local_experts, None, allow_nonlocal=True)[1]
        torch.autograd.grad(sorted_weights_cap.sum(), weights)
