"""Sync-free large-slab Fused Linear Cross-Entropy (FLCE) for causal LM training.

Replaces Liger's ``LigerForCausalLMLoss`` hot path on CUDA with a 100% device-resident forward/backward:
- Zero host-device synchronizations on forward or backward (no scalar readbacks, no tensor equality checks, no dynamic boolean indexing).
- Fixed-cap slab chunking (4096 rows on >=75 GiB GPUs for ``V <= 160_000`` in 16-bit), executing a full
  ``4096x1`` microbatch in a single cuBLAS GEMM + single Triton FP32 online-softmax CE launch with one reused
  slab buffer (zero variable-shape allocator staircases).
- Fused on-device ``token_accuracy`` computation with exact smallest-index argmax tie-breaking.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from halo.env import env_flag, env_non_negative_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as tl_tanh

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    tl_tanh = None  # type: ignore[assignment]
    _HAS_TRITON = False


_sync_free_flce_counts: dict[str, int] = {
    "calls": 0,
    "triton_chunks": 0,
    "torch_chunks": 0,
    "fallback_calls": 0,
    "compacted_calls": 0,
    "rows_skipped": 0,
    "balanced_calls": 0,
}

_NON_DP_GROUP_DESCS = frozenset(
    {
        "mesh_tp",
        "mesh_cp",
        "mesh_pp",
        "CP group",
        "pipeline chain",
        "pipeline stage group",
        "DP-scope group",
        "expert-TP group",
    }
)

_device_vram_gib_cache: dict[int, float] = {}

_COMPACT_MIN_ROWS = 256
_COMPACT_TILE_BLOCK = 1024
_COMPACT_SCAN_BLOCK = 1024
_COMPACT_ROW_ALIGN = 128
_COMPACT_GATHER_BLOCK_H = 1024
_COMPACT_MAX_KEEP_RATIO = 0.88


def sync_free_flce_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_SYNC_FREE_FLCE", True)


def flce_compact_masked_enabled() -> bool:
    """Read dynamically so in-process A/B benchmarks can toggle masked-row compaction without reloading."""
    return env_flag("HALO_FLCE_COMPACT_MASKED", True)


def flce_balance_tokens_enabled() -> bool:
    """Read dynamically so in-process A/B benchmarks can toggle cross-rank FLCE token balancing without reloading."""
    return env_flag("HALO_FLCE_BALANCE_TOKENS", True)


def _plan_token_balance_exchange(
    counts: Sequence[int],
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    """Deterministically plan a zero-self-send token exchange that equalizes valid row counts across ranks.

    Returns ``(targets, send_matrix, recv_matrix)`` where ``send_matrix[r][d] == recv_matrix[d][r]`` is the number of
    rows sent from rank ``r`` to rank ``d``, with diagonal entries equal to ``0``.
    """
    world_size = len(counts)
    if world_size == 0:
        return [], [], []
    total = sum(counts)
    base, rem = divmod(total, world_size)
    targets = [base + (1 if r < rem else 0) for r in range(world_size)]
    send_matrix = [[0] * world_size for _ in range(world_size)]
    recv_matrix = [[0] * world_size for _ in range(world_size)]

    surplus = [[r, counts[r] - targets[r]] for r in range(world_size) if counts[r] > targets[r]]
    deficit = [[d, targets[d] - counts[d]] for d in range(world_size) if counts[d] < targets[d]]
    si = 0
    di = 0
    while si < len(surplus) and di < len(deficit):
        s_rank, s_amt = surplus[si]
        d_rank, d_amt = deficit[di]
        amt = s_amt if s_amt < d_amt else d_amt
        send_matrix[s_rank][d_rank] = amt
        recv_matrix[d_rank][s_rank] = amt
        surplus[si][1] -= amt
        deficit[di][1] -= amt
        if surplus[si][1] == 0:
            si += 1
        if deficit[di][1] == 0:
            di += 1

    return targets, send_matrix, recv_matrix


def _has_non_dp_world_parallelism(world_size: int) -> bool:
    """True when active TP/PP/CP/ETP process groups split the world away from pure DP/FSDP2."""
    world = getattr(dist.distributed_c10d, "_world", None)
    pg_map = getattr(world, "pg_map", None)
    if not pg_map:
        return False
    for pg in pg_map:
        desc = getattr(pg, "group_desc", None)
        if desc in _NON_DP_GROUP_DESCS:
            if desc in ("pipeline chain", "pipeline stage group", "DP-scope group"):
                return True
            try:
                if pg.size() > 1:
                    return True
            except Exception:
                return True
        elif desc == "mesh_dp":
            try:
                if pg.size() < world_size:
                    return True
            except Exception:
                return True
    return False


def _get_balance_gloo_group() -> tuple[bool, dist.ProcessGroup | None]:
    """Return ``(ok, group)`` for a CPU Gloo world all-gather, avoiding CUDA stream syncs on NCCL."""
    backend = dist.get_backend()
    if backend == dist.Backend.GLOO:
        return True, None
    if backend == dist.Backend.NCCL:
        from halo.distributed.fsdp import _get_world_gloo_group  # noqa: PLC0415

        gloo_pg = _get_world_gloo_group()
        if gloo_pg is not None:
            return True, gloo_pg
    return False, None


def _encode_balance_denom(
    num_items_in_batch: int | float | torch.Tensor | None,
    *,
    local_ready: bool,
) -> tuple[int, int]:
    """Encode local denominator metadata as ``(denom_flag, denom_bits_int64)`` without CUDA host syncs.

    - ``denom_flag == 1``: CPU/Python finite positive scalar whose exact IEEE-754 float64 bits are in ``denom_bits``.
    - ``denom_flag == 2``: 1-element CUDA tensor (verified/scaled purely on-device with zero host-device syncs).
    - ``denom_flag == 0``: ineligible or not ready.
    """
    if not local_ready or num_items_in_batch is None:
        return 0, 0
    if torch.is_tensor(num_items_in_batch):
        if num_items_in_batch.numel() != 1:
            return 0, 0
        if num_items_in_batch.is_cuda:
            return 2, 0
        denom_val = float(num_items_in_batch.reshape(()).item())
    else:
        denom_val = float(num_items_in_batch)
    if not math.isfinite(denom_val) or denom_val <= 0.0:
        return 0, 0
    denom_bits = struct.unpack("<q", struct.pack("<d", denom_val))[0]
    return 1, denom_bits


def _can_balance_flce_across_world(
    *,
    device: torch.device,
    bias: torch.Tensor | None,
    num_items_in_batch: int | float | torch.Tensor | None,
    need_d_weight: bool,
    weight: torch.Tensor | None = None,
    n_rows: int | None = None,
) -> bool:
    """Rank-uniform safety gate before consulting the CPU Gloo group for cross-rank FLCE token balancing."""
    if not flce_balance_tokens_enabled():
        return False
    if bias is not None or num_items_in_batch is None or not need_d_weight:
        return False
    if weight is not None and hasattr(weight, "_local_tensor"):
        return False
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return False
    if device.type == "cuda":
        if torch.cuda.is_current_stream_capturing():
            return False
        if n_rows is not None and n_rows < env_non_negative_int("HALO_FLCE_BALANCE_MIN_ROWS", 8192):
            return False
    elif device.type != "cpu":
        return False
    if _has_non_dp_world_parallelism(dist.get_world_size()):
        return False
    gloo_ok, _ = _get_balance_gloo_group()
    return gloo_ok


@dataclass
class _DeviceCompactionState:
    prep_stream: torch.cuda.Stream
    ready_event: torch.cuda.Event
    done_event: torch.cuda.Event
    consumed_event: torch.cuda.Event
    host_valid_count: torch.Tensor
    total_valid_dev: torch.Tensor
    valid_indices_buf: torch.Tensor
    valid_targets_buf: torch.Tensor
    tile_counts_buf: torch.Tensor
    tile_offsets_buf: torch.Tensor
    stats_buf: torch.Tensor
    capacity: int
    tile_capacity: int
    generation: int = 0
    has_consumed: bool = False


@dataclass
class _AsyncFLCECompactionPlan:
    n_rows: int
    ignore_index: int
    device_index: int
    is_shift_labels: bool
    src_ptr: int
    src_ver: int
    src_shape: tuple[int, ...]
    targets_ptr: int
    targets_ver: int
    generation: int
    done_event: torch.cuda.Event
    host_valid_count: torch.Tensor
    valid_indices_buf: torch.Tensor
    valid_targets_buf: torch.Tensor
    state: _DeviceCompactionState
    _keep_alive: tuple[torch.Tensor, ...]


_compaction_state: dict[int, _DeviceCompactionState] = {}


def get_sync_free_flce_counts() -> dict[str, int]:
    """Return a snapshot of runtime activation counters (ON > 0, OFF == 0)."""
    return dict(_sync_free_flce_counts)


def reset_sync_free_flce_counts() -> None:
    """Reset runtime activation counters to zero."""
    for key in _sync_free_flce_counts:
        _sync_free_flce_counts[key] = 0


def record_sync_free_flce_fallback() -> None:
    """Record a fallback to Liger's upstream FLCE path."""
    _sync_free_flce_counts["fallback_calls"] += 1


def _device_total_vram_gib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    index = device.index if device.index is not None else torch.cuda.current_device()
    cached = _device_vram_gib_cache.get(index)
    if cached is None:
        total_bytes = torch.cuda.get_device_properties(index).total_memory
        cached = total_bytes / (1024.0**3)
        _device_vram_gib_cache[index] = cached
    return cached


def choose_slab_rows(
    n_rows: int,
    vocab_size: int,
    device: torch.device,
    elem_bytes: int = 2,
    chunk_rows: int | None = None,
) -> tuple[int, int]:
    """Return ``(step_rows, alloc_rows)`` for fixed-cap slab chunking.

    On CUDA without an explicit ``chunk_rows`` override, ``alloc_rows`` is pinned to the fixed cap (e.g. 4096
    on >=75 GiB GPUs for ``V <= 160_000`` in 16-bit) so varying sequence lengths always reuse the exact same
    caching-allocator block size (zero allocator staircases).
    """
    if n_rows <= 0:
        return 0, 0
    if chunk_rows is not None:
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
        rows = min(n_rows, chunk_rows)
        return rows, rows
    vram_gib = _device_total_vram_gib(device)
    if (
        device.type == "cuda"
        and n_rows > 8192
        and vocab_size <= 160_000
        and elem_bytes <= 2
        and vram_gib >= 120.0
        and env_flag("HALO_FLCE_LARGE_SLAB", True)
    ):
        cap = 8192
        max_bytes = int(2.5 * (1024**3))
    else:
        cap = 4096 if device.type == "cuda" and vocab_size <= 160_000 and elem_bytes <= 2 and vram_gib >= 75.0 else 2048
        if device.type == "cuda" and vocab_size > 160_000 and elem_bytes <= 2 and vram_gib >= 75.0:
            if vram_gib >= 120.0 and vocab_size <= 220_000 and env_flag("HALO_FLCE_LARGE_SLAB", True):
                cap = 4096
                max_bytes = int(1.75 * (1024**3))
            else:
                cap = 2048
                max_bytes = int(1.0 * (1024**3))
        else:
            max_bytes = int(1.5 * (1024**3)) if vram_gib >= 75.0 else int(0.75 * (1024**3))
    row_bytes = max(vocab_size, 1) * max(elem_bytes, 1)
    while cap > 128 and cap * row_bytes > max_bytes:
        cap //= 2
    step_rows = min(n_rows, cap)
    alloc_rows = cap if device.type == "cuda" else step_rows
    return step_rows, alloc_rows


def can_use_sync_free_flce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    kwargs: dict[str, Any],
) -> bool:
    """True when the sync-free CUDA FLCE path supports these inputs, kwargs, and env flag."""
    if not sync_free_flce_enabled():
        return False
    if not (hidden_states.is_cuda and lm_head_weight.is_cuda):
        return False
    if hasattr(hidden_states, "_local_tensor") or hasattr(lm_head_weight, "_local_tensor"):
        return False
    if hidden_states.ndim < 2 or lm_head_weight.ndim != 2:
        return False
    if hidden_states.shape[-1] != lm_head_weight.shape[-1]:
        return False
    if lm_head_weight.shape[0] <= 0:
        return False
    if shift_labels is None:
        if labels is None or hidden_states.shape[:-1] != labels.shape:
            return False
    elif shift_labels.numel() != hidden_states[..., 0].numel():
        return False
    if kwargs.get("ce_weight") is not None or kwargs.get("weight") is not None:
        return False
    if kwargs.get("label_smoothing", 0.0) != 0.0:
        return False
    if kwargs.get("lse_square_scale", 0.0) != 0.0:
        return False
    if kwargs.get("softcap") is not None:
        return False
    if kwargs.get("return_z_loss", False):
        return False
    if kwargs.get("use_token_scaling", False):
        return False
    if kwargs.get("return_predicted_tokens", False):
        return False
    if kwargs.get("reduction") not in (None, "mean"):
        return False
    return kwargs.get("accum_dtype") in (None, torch.float32)


if _HAS_TRITON:

    @triton.jit
    def _sync_free_ce_chunk_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        valid_ptr,
        correct_ptr,
        stride_row,
        n_cols,
        ignore_index,
        logit_scale,
        softcap,
        inv_softcap,
        BLOCK_SIZE: tl.constexpr,
        STORE_GRAD: tl.constexpr,
        COMPUTE_ACC: tl.constexpr,
        ALIGNED8: tl.constexpr = False,
        EXACT_COLS: tl.constexpr = False,
        USE_EXP2: tl.constexpr = True,
        HAS_LOGIT_SCALE: tl.constexpr = False,
        HAS_SOFTCAP: tl.constexpr = False,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        row_idx = tl.program_id(0).to(tl.int64)
        target = tl.load(targets_ptr + row_idx).to(tl.int64)
        if ALIGNED8:
            tl.assume(stride_row % 8 == 0)
            row_ptr = logits_ptr + tl.multiple_of(row_idx * stride_row, 8)
        else:
            row_ptr = logits_ptr + row_idx * stride_row

        if target == ignore_index:
            tl.store(losses_ptr + row_idx, 0.0)
            tl.store(valid_ptr + row_idx, 0.0)
            tl.store(correct_ptr + row_idx, 0.0)
            if STORE_GRAD:
                zeros = tl.zeros([BLOCK_SIZE], dtype=tl.float32).to(logits_ptr.dtype.element_ty)
                for col_start in range(0, n_cols, BLOCK_SIZE):
                    cols = col_start + tl.arange(0, BLOCK_SIZE)
                    if ALIGNED8:
                        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                    if EXACT_COLS:
                        tl.store(row_ptr + cols, zeros, eviction_policy="evict_first")
                    else:
                        tl.store(row_ptr + cols, zeros, mask=cols < n_cols, eviction_policy="evict_first")
        else:
            in_bounds = (target >= 0) & (target < n_cols)
            target_logit = tl.load(row_ptr + target, mask=in_bounds, other=0.0).to(tl.float32)
            if HAS_LOGIT_SCALE:
                target_logit = target_logit * logit_scale
            if HAS_SOFTCAP:
                target_logit = tl_tanh(target_logit * inv_softcap) * softcap
            m = tl.full((), -float("inf"), dtype=tl.float32)
            d = tl.full((), 0.0, dtype=tl.float32)
            beaten = tl.full((), 0, dtype=tl.int32)

            for col_start in range(0, n_cols, BLOCK_SIZE):
                cols = col_start + tl.arange(0, BLOCK_SIZE)
                if ALIGNED8:
                    cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                if EXACT_COLS:
                    x = tl.load(row_ptr + cols).to(tl.float32)
                    if HAS_LOGIT_SCALE:
                        x = x * logit_scale
                    if HAS_SOFTCAP:
                        x = tl_tanh(x * inv_softcap) * softcap
                else:
                    mask = cols < n_cols
                    x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    if HAS_LOGIT_SCALE:
                        x = x * logit_scale
                    if HAS_SOFTCAP:
                        x = tl_tanh(x * inv_softcap) * softcap
                    x = tl.where(mask, x, -float("inf"))
                block_max = tl.max(x, axis=0)
                new_m = tl.maximum(m, block_max)
                if USE_EXP2:
                    d = tl.where(
                        m == -float("inf"), 0.0, d * tl.math.exp2((m - new_m) * LOG2E)
                    ) + tl.sum(tl.math.exp2((x - new_m) * LOG2E), axis=0)
                else:
                    d = tl.where(m == -float("inf"), 0.0, d * tl.exp(m - new_m)) + tl.sum(tl.exp(x - new_m), axis=0)
                m = new_m
                if COMPUTE_ACC:
                    cols_i64 = cols.to(tl.int64)
                    beats = ((cols_i64 < target) & (x >= target_logit)) | ((cols_i64 > target) & (x > target_logit))
                    if not EXACT_COLS:
                        beats = beats & (cols < n_cols)
                    beaten = beaten + tl.sum(tl.where(beats, 1, 0), axis=0)

            lse = (m + tl.math.log2(d) * LN2) if USE_EXP2 else (m + tl.log(d))
            tl.store(losses_ptr + row_idx, lse - target_logit)
            tl.store(valid_ptr + row_idx, 1.0)
            if COMPUTE_ACC:
                tl.store(correct_ptr + row_idx, tl.where(beaten == 0, 1.0, 0.0))
            else:
                tl.store(correct_ptr + row_idx, 0.0)

            if STORE_GRAD:
                for col_start in range(0, n_cols, BLOCK_SIZE):
                    cols = col_start + tl.arange(0, BLOCK_SIZE)
                    if ALIGNED8:
                        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                    if EXACT_COLS:
                        x = tl.load(row_ptr + cols).to(tl.float32)
                        if HAS_LOGIT_SCALE:
                            x = x * logit_scale
                        if HAS_SOFTCAP:
                            t = tl_tanh(x * inv_softcap)
                            x = t * softcap
                    else:
                        mask = cols < n_cols
                        x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                        if HAS_LOGIT_SCALE:
                            x = x * logit_scale
                        if HAS_SOFTCAP:
                            t = tl_tanh(x * inv_softcap)
                            x = t * softcap
                        x = tl.where(mask, x, -float("inf"))
                    p = tl.math.exp2((x - lse) * LOG2E) if USE_EXP2 else tl.exp(x - lse)
                    p = tl.where(cols.to(tl.int64) == target, p - 1.0, p)
                    if HAS_SOFTCAP:
                        p = p * (1.0 - t * t)
                    if HAS_LOGIT_SCALE:
                        p = p * logit_scale
                    if EXACT_COLS:
                        tl.store(row_ptr + cols, p.to(logits_ptr.dtype.element_ty), eviction_policy="evict_first")
                    else:
                        tl.store(
                            row_ptr + cols,
                            p.to(logits_ptr.dtype.element_ty),
                            mask=cols < n_cols,
                            eviction_policy="evict_first",
                        )

    @triton.jit
    def _flce_count_valid_tiles_kernel(
        targets_ptr,
        tile_counts_ptr,
        n_rows,
        ignore_index,
        shift_len,
        seq_stride,
        base_offset,
        BLOCK: tl.constexpr,
        HAS_STRIDE: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        idx = tile_id.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        in_bounds = idx < n_rows
        if HAS_STRIDE:  # noqa: SIM108
            src_idx = (idx // shift_len) * seq_stride + (idx % shift_len) + base_offset
        else:
            src_idx = idx
        t = tl.load(targets_ptr + src_idx, mask=in_bounds, other=0).to(tl.int64)
        is_valid = in_bounds & (t != ignore_index)
        count = tl.sum(tl.where(is_valid, 1, 0), axis=0).to(tl.int32)
        tl.store(tile_counts_ptr + tile_id, count)

    @triton.jit
    def _flce_scan_tiles_kernel(
        tile_counts_ptr,
        tile_offsets_ptr,
        total_valid_ptr,
        n_tiles,
        BLOCK_TILES: tl.constexpr,
    ):
        running = tl.full((), 0, dtype=tl.int32)
        for start in range(0, n_tiles, BLOCK_TILES):
            offs = start + tl.arange(0, BLOCK_TILES)
            mask = offs < n_tiles
            c = tl.load(tile_counts_ptr + offs, mask=mask, other=0).to(tl.int32)
            incl = tl.cumsum(c, axis=0)
            excl = running + incl - c
            tl.store(tile_offsets_ptr + offs, excl, mask=mask)
            running = running + tl.sum(c, axis=0)
        tl.store(total_valid_ptr, running.to(tl.int64))

    @triton.jit
    def _flce_compact_valid_kernel(
        targets_ptr,
        tile_offsets_ptr,
        total_valid_ptr,
        valid_indices_ptr,
        valid_targets_ptr,
        n_rows,
        ignore_index,
        shift_len,
        seq_stride,
        base_offset,
        BLOCK: tl.constexpr,
        HAS_STRIDE: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        idx = tile_id.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        in_bounds = idx < n_rows
        if HAS_STRIDE:  # noqa: SIM108
            src_idx = (idx // shift_len) * seq_stride + (idx % shift_len) + base_offset
        else:
            src_idx = idx
        t = tl.load(targets_ptr + src_idx, mask=in_bounds, other=0).to(tl.int64)
        is_valid = in_bounds & (t != ignore_index)
        valid_i32 = tl.where(is_valid, 1, 0).to(tl.int32)
        local_pos = tl.cumsum(valid_i32, axis=0) - valid_i32
        base = tl.load(tile_offsets_ptr + tile_id).to(tl.int32)
        out_pos = (base + local_pos).to(tl.int64)
        tl.store(valid_indices_ptr + out_pos, idx.to(tl.int32), mask=is_valid)
        tl.store(valid_targets_ptr + out_pos, t, mask=is_valid)

        # Pad [K, min(n_rows, cdiv(K, 128) * 128)) on GPU so padded rows read safe index 0 with ignore_index.
        if tile_id == 0:
            k_total = tl.load(total_valid_ptr).to(tl.int64)
            n_rows_i64 = tl.full((), 0, dtype=tl.int64) + n_rows
            k_aligned = tl.minimum(((k_total + 127) // 128) * 128, n_rows_i64)
            pad_pos = k_total + tl.arange(0, 128).to(tl.int64)
            pad_mask = pad_pos < k_aligned
            tl.store(valid_indices_ptr + pad_pos, tl.zeros([128], dtype=tl.int32), mask=pad_mask)
            tl.store(valid_targets_ptr + pad_pos, tl.zeros([128], dtype=tl.int64) + ignore_index, mask=pad_mask)

    @triton.jit
    def _flce_gather_rows_i32_kernel(
        src_ptr,
        indices_ptr,
        dst_ptr,
        stride_src,
        stride_dst,
        hidden_size,
        BLOCK_H: tl.constexpr,
    ):
        row_out = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        row_in = tl.load(indices_ptr + row_out).to(tl.int64)
        cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < hidden_size
        vals = tl.load(src_ptr + row_in * stride_src + cols, mask=mask)
        tl.store(dst_ptr + row_out * stride_dst + cols, vals, mask=mask)

    @triton.jit
    def _flce_scatter_rows_i32_kernel(
        src_ptr,
        indices_ptr,
        dst_ptr,
        stride_src,
        stride_dst,
        hidden_size,
        BLOCK_H: tl.constexpr,
    ):
        row_in = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        row_out = tl.load(indices_ptr + row_in).to(tl.int64)
        cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < hidden_size
        vals = tl.load(src_ptr + row_in * stride_src + cols, mask=mask)
        tl.store(dst_ptr + row_out * stride_dst + cols, vals, mask=mask)


def _next_pow2_at_least(n: int, floor: int) -> int:
    val = max(n, floor)
    return 1 << (val - 1).bit_length()


def _get_or_init_compaction_state(device_index: int, n_rows: int) -> _DeviceCompactionState:
    req_cap = ((n_rows + _COMPACT_ROW_ALIGN - 1) // _COMPACT_ROW_ALIGN) * _COMPACT_ROW_ALIGN
    n_tiles = (n_rows + _COMPACT_TILE_BLOCK - 1) // _COMPACT_TILE_BLOCK
    device = torch.device("cuda", device_index)
    state = _compaction_state.get(device_index)
    if state is None:
        cap = _next_pow2_at_least(req_cap, 4096)
        tile_cap = _next_pow2_at_least(n_tiles, 64)
        with torch.cuda.device(device):
            prep_stream = torch.cuda.Stream(device=device)
            state = _DeviceCompactionState(
                prep_stream=prep_stream,
                ready_event=torch.cuda.Event(enable_timing=False),
                done_event=torch.cuda.Event(enable_timing=False),
                consumed_event=torch.cuda.Event(enable_timing=False),
                host_valid_count=torch.empty((1,), dtype=torch.int64, pin_memory=True),
                total_valid_dev=torch.empty((1,), device=device, dtype=torch.int64),
                valid_indices_buf=torch.empty((cap,), device=device, dtype=torch.int32),
                valid_targets_buf=torch.empty((cap,), device=device, dtype=torch.int64),
                tile_counts_buf=torch.empty((tile_cap,), device=device, dtype=torch.int32),
                tile_offsets_buf=torch.empty((tile_cap,), device=device, dtype=torch.int32),
                stats_buf=torch.empty((3, cap), device=device, dtype=torch.float32),
                capacity=cap,
                tile_capacity=tile_cap,
            )
            state.total_valid_dev.record_stream(prep_stream)
            state.valid_indices_buf.record_stream(prep_stream)
            state.valid_targets_buf.record_stream(prep_stream)
            state.tile_counts_buf.record_stream(prep_stream)
            state.tile_offsets_buf.record_stream(prep_stream)
        _compaction_state[device_index] = state
        return state

    if req_cap > state.capacity:
        new_cap = _next_pow2_at_least(req_cap, 4096)
        with torch.cuda.device(device):
            state.valid_indices_buf = torch.empty((new_cap,), device=device, dtype=torch.int32)
            state.valid_targets_buf = torch.empty((new_cap,), device=device, dtype=torch.int64)
            state.stats_buf = torch.empty((3, new_cap), device=device, dtype=torch.float32)
            state.valid_indices_buf.record_stream(state.prep_stream)
            state.valid_targets_buf.record_stream(state.prep_stream)
        state.capacity = new_cap
    if n_tiles > state.tile_capacity:
        new_tile_cap = _next_pow2_at_least(n_tiles, 64)
        with torch.cuda.device(device):
            state.tile_counts_buf = torch.empty((new_tile_cap,), device=device, dtype=torch.int32)
            state.tile_offsets_buf = torch.empty((new_tile_cap,), device=device, dtype=torch.int32)
            state.tile_counts_buf.record_stream(state.prep_stream)
            state.tile_offsets_buf.record_stream(state.prep_stream)
        state.tile_capacity = new_tile_cap
    return state


def prepare_async_flce_compaction(
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    logits_to_keep: int | torch.Tensor = 0,
) -> _AsyncFLCECompactionPlan | None:
    """Launch non-blocking GPU label compaction on a side stream before the backbone runs.

    Returns an ``_AsyncFLCECompactionPlan`` whose ``done_event.query()`` can later be polled with zero host syncs,
    or ``None`` whenever compaction is disabled, unsupported, or ineligible.
    """
    if not (_HAS_TRITON and flce_compact_masked_enabled() and sync_free_flce_enabled()):
        return None
    if not (isinstance(logits_to_keep, int) and not isinstance(logits_to_keep, bool) and logits_to_keep == 0):
        return None

    is_shift_labels = shift_labels is not None
    src_tensor = shift_labels if is_shift_labels else labels
    if not isinstance(src_tensor, torch.Tensor) or not src_tensor.is_cuda:
        return None
    if hasattr(src_tensor, "_local_tensor"):
        return None
    if src_tensor.dtype not in (torch.int64, torch.int32):
        return None
    if torch.cuda.get_sync_debug_mode() != 0:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    if is_shift_labels:
        shift_targets = src_tensor
    else:
        if src_tensor.ndim < 1 or src_tensor.shape[-1] < 2:
            return None
        shift_targets = src_tensor[..., 1:]

    n_rows = int(shift_targets.numel())
    if n_rows < _COMPACT_MIN_ROWS or n_rows > (2**31 - 1):
        return None

    if shift_targets.is_contiguous():
        t_base = shift_targets.reshape(-1)
        has_stride = False
        shift_len = 1
        seq_stride = 0
        base_offset = 0
    elif not is_shift_labels and src_tensor.is_contiguous():
        t_base = src_tensor.reshape(-1)
        has_stride = True
        seq_stride = int(src_tensor.shape[-1])
        shift_len = seq_stride - 1
        base_offset = 1
    elif shift_targets.ndim == 2 and shift_targets.stride(1) == 1:
        t_base = shift_targets
        has_stride = True
        seq_stride = int(shift_targets.stride(0))
        shift_len = int(shift_targets.shape[1])
        base_offset = 0
    else:
        return None

    device = src_tensor.device
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    state = _get_or_init_compaction_state(device_index, n_rows)
    n_tiles = (n_rows + _COMPACT_TILE_BLOCK - 1) // _COMPACT_TILE_BLOCK
    ignore_val = int(ignore_index)

    caller_stream = torch.cuda.current_stream(device)
    state.ready_event.record(caller_stream)
    state.prep_stream.wait_event(state.ready_event)
    if state.has_consumed:
        state.prep_stream.wait_event(state.consumed_event)

    src_tensor.record_stream(state.prep_stream)
    if t_base is not src_tensor:
        t_base.record_stream(state.prep_stream)

    with torch.cuda.stream(state.prep_stream):
        _flce_count_valid_tiles_kernel[(n_tiles,)](
            t_base,
            state.tile_counts_buf,
            n_rows,
            ignore_val,
            shift_len,
            seq_stride,
            base_offset,
            BLOCK=_COMPACT_TILE_BLOCK,
            HAS_STRIDE=has_stride,
            num_warps=4,
        )
        _flce_scan_tiles_kernel[(1,)](
            state.tile_counts_buf,
            state.tile_offsets_buf,
            state.total_valid_dev,
            n_tiles,
            BLOCK_TILES=_COMPACT_SCAN_BLOCK,
            num_warps=4,
        )
        _flce_compact_valid_kernel[(n_tiles,)](
            t_base,
            state.tile_offsets_buf,
            state.total_valid_dev,
            state.valid_indices_buf,
            state.valid_targets_buf,
            n_rows,
            ignore_val,
            shift_len,
            seq_stride,
            base_offset,
            BLOCK=_COMPACT_TILE_BLOCK,
            HAS_STRIDE=has_stride,
            num_warps=4,
        )
        state.host_valid_count.copy_(state.total_valid_dev, non_blocking=True)
        state.done_event.record(state.prep_stream)

    state.generation += 1
    keep_alive = (src_tensor,) if t_base is src_tensor else (src_tensor, t_base)
    return _AsyncFLCECompactionPlan(
        n_rows=n_rows,
        ignore_index=ignore_val,
        device_index=device_index,
        is_shift_labels=is_shift_labels,
        src_ptr=src_tensor.data_ptr(),
        src_ver=src_tensor._version,
        src_shape=tuple(src_tensor.shape),
        targets_ptr=t_base.data_ptr(),
        targets_ver=t_base._version,
        generation=state.generation,
        done_event=state.done_event,
        host_valid_count=state.host_valid_count,
        valid_indices_buf=state.valid_indices_buf,
        valid_targets_buf=state.valid_targets_buf,
        state=state,
        _keep_alive=keep_alive,
    )


def _gather_rows_i32(src: torch.Tensor, indices: torch.Tensor, dst: torch.Tensor) -> None:
    cur_rows = indices.shape[0]
    if cur_rows == 0:
        return
    hidden_size = src.shape[1]
    grid = (cur_rows, triton.cdiv(hidden_size, _COMPACT_GATHER_BLOCK_H))
    _flce_gather_rows_i32_kernel[grid](
        src,
        indices,
        dst,
        src.stride(0),
        dst.stride(0),
        hidden_size,
        BLOCK_H=_COMPACT_GATHER_BLOCK_H,
        num_warps=4,
    )


def _scatter_rows_i32(src: torch.Tensor, indices: torch.Tensor, dst: torch.Tensor) -> None:
    cur_rows = indices.shape[0]
    if cur_rows == 0:
        return
    hidden_size = dst.shape[1]
    grid = (cur_rows, triton.cdiv(hidden_size, _COMPACT_GATHER_BLOCK_H))
    _flce_scatter_rows_i32_kernel[grid](
        src,
        indices,
        dst,
        src.stride(0),
        dst.stride(0),
        hidden_size,
        BLOCK_H=_COMPACT_GATHER_BLOCK_H,
        num_warps=4,
    )


def _ce_triton_launch_cfg(n_cols: int) -> tuple[int, int]:
    if n_cols <= 1024:
        return triton.next_power_of_2(max(n_cols, 16)), 4
    if n_cols <= 4096:
        return triton.next_power_of_2(n_cols), 8
    return 4096, 16


def _ce_chunk_triton(
    logits_chunk: torch.Tensor,
    targets_chunk: torch.Tensor,
    stats_chunk: torch.Tensor,
    ignore_index: int,
    store_grad: bool,
    compute_acc: bool,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> None:
    cur_rows, n_cols = logits_chunk.shape
    if cur_rows == 0:
        return
    block_size, num_warps = _ce_triton_launch_cfg(n_cols)
    stride_row = logits_chunk.stride(0)
    aligned8 = (stride_row % 8 == 0) and ((logits_chunk.data_ptr() & 15) == 0)
    exact_cols = (n_cols % block_size) == 0
    has_scale = logit_scale is not None
    has_softcap = softcap is not None
    scale_val = float(logit_scale) if has_scale else 1.0
    cap_val = float(softcap) if has_softcap else 1.0
    inv_cap_val = (1.0 / cap_val) if has_softcap else 1.0
    _sync_free_ce_chunk_kernel[(cur_rows,)](
        logits_chunk,
        targets_chunk,
        stats_chunk[0],
        stats_chunk[1],
        stats_chunk[2],
        stride_row,
        n_cols,
        ignore_index,
        scale_val,
        cap_val,
        inv_cap_val,
        BLOCK_SIZE=block_size,
        STORE_GRAD=store_grad,
        COMPUTE_ACC=compute_acc,
        ALIGNED8=aligned8,
        EXACT_COLS=exact_cols,
        USE_EXP2=True,
        HAS_LOGIT_SCALE=has_scale,
        HAS_SOFTCAP=has_softcap,
        num_warps=num_warps,
    )
    _sync_free_flce_counts["triton_chunks"] += 1


def _ce_chunk_torch(
    logits_chunk: torch.Tensor,
    targets_chunk: torch.Tensor,
    stats_chunk: torch.Tensor,
    ignore_index: int,
    store_grad: bool,
    compute_acc: bool,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> None:
    """Sync-free pure-PyTorch FP32 CE chunk used on CPU (and if Triton is unavailable)."""
    logits_f32 = logits_chunk.float()
    if logit_scale is not None:
        logits_f32 = logits_f32 * float(logit_scale)
    tanh_vals: torch.Tensor | None = None
    if softcap is not None:
        cap = float(softcap)
        tanh_vals = torch.tanh(logits_f32 / cap)
        logits_f32 = tanh_vals * cap
    valid_mask = targets_chunk != ignore_index
    safe_targets = targets_chunk.masked_fill(~valid_mask, 0)
    lse = torch.logsumexp(logits_f32, dim=-1)
    target_logits = logits_f32.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    row_losses = torch.where(valid_mask, lse - target_logits, torch.zeros_like(lse))
    stats_chunk[0].copy_(row_losses)
    stats_chunk[1].copy_(valid_mask.to(torch.float32))
    if compute_acc:
        preds = logits_f32.argmax(dim=-1)
        correct = valid_mask & (preds == safe_targets)
        stats_chunk[2].copy_(correct.to(torch.float32))
    else:
        stats_chunk[2].zero_()
    if store_grad:
        probs = torch.exp(logits_f32 - lse.unsqueeze(-1))
        probs.scatter_add_(
            -1,
            safe_targets.unsqueeze(-1),
            torch.where(valid_mask, -1.0, 0.0).to(torch.float32).unsqueeze(-1),
        )
        probs.mul_(valid_mask.to(torch.float32).unsqueeze(-1))
        if tanh_vals is not None:
            probs.mul_(1.0 - tanh_vals * tanh_vals)
        if logit_scale is not None:
            probs.mul_(float(logit_scale))
        logits_chunk.copy_(probs.to(logits_chunk.dtype))
    _sync_free_flce_counts["torch_chunks"] += 1


def _resolve_compute_dtype(hidden_2d: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if hidden_2d.dtype == weight.dtype:
        return hidden_2d.dtype
    if torch.is_autocast_enabled(hidden_2d.device.type):
        return torch.get_autocast_dtype(hidden_2d.device.type)
    return hidden_2d.dtype


class _SyncFreeFusedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_1d: torch.Tensor,
        ignore_index: int,
        num_items_in_batch: int | float | torch.Tensor | None,
        return_token_accuracy: bool,
        chunk_rows: int | None,
        grad_enabled: bool,
        compaction_plan: _AsyncFLCECompactionPlan | None,
        logit_scale: float | None,
        softcap: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = hidden_2d.device
        n_rows, hidden_size = hidden_2d.shape
        vocab_size = weight.shape[0]

        need_d_hidden = grad_enabled and ctx.needs_input_grad[0]
        need_d_weight = grad_enabled and ctx.needs_input_grad[1]
        need_d_bias = grad_enabled and bias is not None and ctx.needs_input_grad[2]
        need_any_grad = need_d_hidden or need_d_weight or need_d_bias

        ctx.hidden_dtype = hidden_2d.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.inv_denom_scalar = 1.0

        if n_rows == 0:
            loss = torch.zeros((), device=device, dtype=torch.float32)
            token_accuracy = torch.zeros((), device=device, dtype=torch.float32)
            ctx.mark_non_differentiable(token_accuracy)
            d_hidden = torch.zeros_like(hidden_2d) if need_d_hidden else None
            d_weight = torch.zeros_like(weight) if need_d_weight else None
            d_bias = torch.zeros_like(bias) if need_d_bias else None
            ctx.inv_denom_scalar = 0.0
            ctx.save_for_backward(d_hidden, d_weight, d_bias, None, None)
            return loss, token_accuracy

        has_cuda_plan = (
            compaction_plan is not None
            and device.type == "cuda"
            and _HAS_TRITON
            and not torch.cuda.is_current_stream_capturing()
            and compaction_plan.n_rows == n_rows
            and compaction_plan.generation == compaction_plan.state.generation
            and compaction_plan.done_event.query()
        )
        use_compaction = False
        k_valid = n_rows
        k_aligned = n_rows
        if has_cuda_plan and compaction_plan is not None:
            torch.cuda.current_stream(device).wait_event(compaction_plan.done_event)
            k_valid = max(0, min(n_rows, int(compaction_plan.host_valid_count[0].item())))
            k_aligned = min(
                n_rows,
                ((k_valid + _COMPACT_ROW_ALIGN - 1) // _COMPACT_ROW_ALIGN) * _COMPACT_ROW_ALIGN,
            )

        use_balance = False
        balance_device_denom = False
        balance_rank = 0
        balance_world_size = 1
        balance_targets: list[int] = []
        balance_send_splits: list[int] = []
        balance_recv_splits: list[int] = []
        balance_k_valid = k_valid
        cpu_valid_indices: torch.Tensor | None = None
        cpu_valid_targets: torch.Tensor | None = None

        if _can_balance_flce_across_world(
            device=device,
            bias=bias,
            num_items_in_batch=num_items_in_batch,
            need_d_weight=need_d_weight,
            weight=weight,
            n_rows=n_rows,
        ):
            if device.type == "cuda":
                local_ready = has_cuda_plan
                balance_k_valid = k_valid if has_cuda_plan else 0
            else:
                cpu_t_flat = targets_1d.to(device=device, dtype=torch.long).contiguous()
                cpu_valid_indices = torch.nonzero(cpu_t_flat != ignore_index, as_tuple=False).reshape(-1)
                cpu_valid_targets = cpu_t_flat.index_select(0, cpu_valid_indices)
                balance_k_valid = int(cpu_valid_indices.shape[0])
                local_ready = True

            denom_flag, denom_bits = _encode_balance_denom(num_items_in_batch, local_ready=local_ready)
            _, gloo_pg = _get_balance_gloo_group()
            balance_world_size = dist.get_world_size()
            balance_rank = dist.get_rank()
            local_meta = torch.tensor([balance_k_valid, denom_flag, denom_bits], dtype=torch.int64)
            gathered_meta = [torch.empty(3, dtype=torch.int64) for _ in range(balance_world_size)]
            dist.all_gather(gathered_meta, local_meta, group=gloo_pg)
            meta_rows = [t.tolist() for t in gathered_meta]
            world_counts = [int(r[0]) for r in meta_rows]
            world_flags = [int(r[1]) for r in meta_rows]
            world_bits = [int(r[2]) for r in meta_rows]

            default_min_skew = 1024 if device.type == "cuda" else 256
            min_skew = env_non_negative_int("HALO_FLCE_BALANCE_MIN_SKEW", default_min_skew)
            skew = max(world_counts) - min(world_counts)
            all_flag1_agree = all(f == 1 for f in world_flags) and len(set(world_bits)) == 1
            all_flag2_agree = device.type == "cuda" and all(f == 2 for f in world_flags)
            if (all_flag1_agree or all_flag2_agree) and sum(world_counts) > 0 and skew >= min_skew and skew > 0:
                targets, send_matrix, recv_matrix = _plan_token_balance_exchange(world_counts)
                if any(c != t for c, t in zip(world_counts, targets, strict=True)):
                    use_balance = True
                    balance_device_denom = all_flag2_agree
                    balance_targets = targets
                    balance_send_splits = send_matrix[balance_rank]
                    balance_recv_splits = recv_matrix[balance_rank]
                    _sync_free_flce_counts["balanced_calls"] += 1
                    if has_cuda_plan:
                        _sync_free_flce_counts["compacted_calls"] += 1
                        _sync_free_flce_counts["rows_skipped"] += n_rows - k_valid

        if not use_balance and has_cuda_plan and compaction_plan is not None:
            if k_valid == 0:
                compaction_plan.state.consumed_event.record(torch.cuda.current_stream(device))
                compaction_plan.state.has_consumed = True
                _sync_free_flce_counts["compacted_calls"] += 1
                _sync_free_flce_counts["rows_skipped"] += n_rows
                loss = torch.zeros((), device=device, dtype=torch.float32)
                token_accuracy = torch.zeros((), device=device, dtype=torch.float32)
                ctx.mark_non_differentiable(token_accuracy)
                d_hidden = torch.zeros_like(hidden_2d) if need_d_hidden else None
                d_weight = torch.zeros_like(weight) if need_d_weight else None
                d_bias = torch.zeros_like(bias) if need_d_bias else None
                ctx.inv_denom_scalar = 0.0
                ctx.save_for_backward(d_hidden, d_weight, d_bias, None, None)
                return loss, token_accuracy
            if k_aligned <= int(_COMPACT_MAX_KEEP_RATIO * n_rows):
                use_compaction = True
                _sync_free_flce_counts["compacted_calls"] += 1
                _sync_free_flce_counts["rows_skipped"] += n_rows - k_valid

        compute_dtype = _resolve_compute_dtype(hidden_2d, weight)
        h_proj = hidden_2d.to(dtype=compute_dtype).contiguous()
        w_proj = weight.to(dtype=compute_dtype).contiguous()
        w_t = w_proj.t()
        b_proj = bias.to(dtype=compute_dtype).contiguous() if bias is not None else None

        target_rows = balance_targets[balance_rank] if use_balance else n_rows
        slab_query_rows = max(n_rows, target_rows) if use_balance else n_rows
        slab_rows, alloc_rows = choose_slab_rows(
            slab_query_rows, vocab_size, device, h_proj.element_size(), chunk_rows=chunk_rows
        )
        if use_balance:
            keep_local = min(balance_k_valid, target_rows)
            recv_total = target_rows - keep_local
            local_chunks = (keep_local + slab_rows - 1) // slab_rows if keep_local > 0 else 0
            recv_chunks = (recv_total + slab_rows - 1) // slab_rows if recv_total > 0 else 0
            multi_chunk = (local_chunks + recv_chunks) > 1
        else:
            keep_local = 0
            recv_total = 0
            active_rows = k_aligned if use_compaction else n_rows
            multi_chunk = active_rows > slab_rows
        bf16_addmm_ok = (
            device.type == "cuda"
            and compute_dtype == torch.bfloat16
            and slab_rows >= 4096
            and multi_chunk
            and env_flag("HALO_FLCE_BF16_ADDMM", True)
        )
        use_fp32_dweight = compute_dtype == torch.float16 or (
            multi_chunk and compute_dtype == torch.bfloat16 and not bf16_addmm_ok
        )
        use_triton = _HAS_TRITON and device.type == "cuda"

        if need_d_weight:
            d_weight: torch.Tensor | None = (
                torch.zeros((vocab_size, hidden_size), device=device, dtype=torch.float32)
                if use_fp32_dweight
                else None
            )
        else:
            d_weight = None
        d_bias = torch.zeros((vocab_size,), device=device, dtype=torch.float32) if need_d_bias else None

        # Single fixed-cap slab buffer reused across all chunks -> zero variable-shape allocations.
        logits_buf = torch.empty((alloc_rows, vocab_size), device=device, dtype=compute_dtype)

        d_weight_inv_denom_tensor: torch.Tensor | None = None
        if use_balance:
            send_total = balance_k_valid - keep_local
            local_rel_scale: torch.Tensor | None = None
            recv_row_rel_scale: torch.Tensor | None = None
            if balance_device_denom:
                assert torch.is_tensor(num_items_in_batch)
                denom_dev = num_items_in_batch.reshape(()).to(device=device, dtype=torch.float32)
                valid_denom = torch.isfinite(denom_dev) & (denom_dev > 0)
                safe_denom_dev = torch.where(valid_denom, denom_dev, torch.ones_like(denom_dev))
                inv_denom_dev = torch.where(valid_denom, safe_denom_dev.reciprocal(), torch.zeros_like(denom_dev))
                all_inv_denom = torch.empty((balance_world_size,), device=device, dtype=torch.float32)
                dist.all_gather_into_tensor(all_inv_denom, inv_denom_dev.reshape(1))
                max_inv_denom = all_inv_denom.max()
                safe_max_inv = torch.where(max_inv_denom > 0, max_inv_denom, torch.ones_like(max_inv_denom))
                rel_scales = torch.where(
                    max_inv_denom > 0, all_inv_denom / safe_max_inv, torch.zeros_like(all_inv_denom)
                )
                d_weight_inv_denom_tensor = max_inv_denom
                local_rel_scale = rel_scales[balance_rank].to(dtype=compute_dtype)
                if recv_total > 0:
                    recv_splits_t = torch.tensor(balance_recv_splits, dtype=torch.long)
                    recv_src_ranks = torch.repeat_interleave(
                        torch.arange(balance_world_size, dtype=torch.long), recv_splits_t
                    ).to(device=device, non_blocking=True)
                    recv_row_rel_scale = (
                        rel_scales.index_select(0, recv_src_ranks).to(dtype=compute_dtype).unsqueeze(1)
                    )

            if has_cuda_plan and compaction_plan is not None:
                valid_indices = compaction_plan.valid_indices_buf[:balance_k_valid]
                valid_targets = compaction_plan.valid_targets_buf[:balance_k_valid]
            else:
                assert cpu_valid_indices is not None and cpu_valid_targets is not None
                valid_indices = cpu_valid_indices
                valid_targets = cpu_valid_targets

            if send_total > 0:
                send_indices = valid_indices[keep_local:balance_k_valid]
                if has_cuda_plan:
                    send_h = torch.empty((send_total, hidden_size), device=device, dtype=compute_dtype)
                    _gather_rows_i32(h_proj, send_indices, send_h)
                else:
                    send_h = h_proj.index_select(0, send_indices).contiguous()
                send_t = valid_targets[keep_local:balance_k_valid].contiguous()
            else:
                send_h = torch.empty((0, hidden_size), device=device, dtype=compute_dtype)
                send_t = torch.empty((0,), device=device, dtype=torch.int64)

            recv_h = torch.empty((recv_total, hidden_size), device=device, dtype=compute_dtype)
            recv_t = torch.empty((recv_total,), device=device, dtype=torch.int64)
            dist.all_to_all_single(
                recv_h,
                send_h,
                output_split_sizes=balance_recv_splits,
                input_split_sizes=balance_send_splits,
            )
            dist.all_to_all_single(
                recv_t,
                send_t,
                output_split_sizes=balance_recv_splits,
                input_split_sizes=balance_send_splits,
            )
            del send_h, send_t

            d_hidden = (
                torch.zeros((n_rows, hidden_size), device=device, dtype=compute_dtype) if need_d_hidden else None
            )
            local_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            local_correct_sum = torch.zeros((), device=device, dtype=torch.float32)

            if keep_local > 0:
                local_stats = (
                    compaction_plan.state.stats_buf[:, :keep_local]
                    if (has_cuda_plan and compaction_plan is not None)
                    else torch.empty((3, keep_local), device=device, dtype=torch.float32)
                )
                h_slab = torch.empty((min(keep_local, alloc_rows), hidden_size), device=device, dtype=compute_dtype)
                for start in range(0, keep_local, slab_rows):
                    end = min(start + slab_rows, keep_local)
                    cur_rows = end - start
                    idx_chunk = valid_indices[start:end]
                    t_chunk = valid_targets[start:end]
                    h_chunk = h_slab[:cur_rows]
                    logits_chunk = logits_buf[:cur_rows]
                    stats_chunk = local_stats[:, start:end]

                    if has_cuda_plan:
                        _gather_rows_i32(h_proj, idx_chunk, h_chunk)
                    else:
                        torch.index_select(h_proj, 0, idx_chunk, out=h_chunk)

                    torch.mm(h_chunk, w_t, out=logits_chunk)
                    if use_triton:
                        _ce_chunk_triton(
                            logits_chunk,
                            t_chunk,
                            stats_chunk,
                            ignore_index,
                            need_any_grad,
                            return_token_accuracy,
                            logit_scale=logit_scale,
                            softcap=softcap,
                        )
                    else:
                        _ce_chunk_torch(
                            logits_chunk,
                            t_chunk,
                            stats_chunk,
                            ignore_index,
                            need_any_grad,
                            return_token_accuracy,
                            logit_scale=logit_scale,
                            softcap=softcap,
                        )

                    if need_d_weight:
                        if local_rel_scale is not None:
                            h_chunk.mul_(local_rel_scale)
                        if use_fp32_dweight and d_weight is not None:
                            d_weight.add_(torch.mm(logits_chunk.t(), h_chunk))
                        elif d_weight is None:
                            d_weight = torch.mm(logits_chunk.t(), h_chunk)
                        else:
                            torch.addmm(d_weight, logits_chunk.t(), h_chunk, out=d_weight)

                    if need_d_hidden and d_hidden is not None:
                        dh_chunk = h_slab[:cur_rows]
                        torch.mm(logits_chunk, w_proj, out=dh_chunk)
                        if has_cuda_plan:
                            _scatter_rows_i32(dh_chunk, idx_chunk, d_hidden)
                        else:
                            d_hidden.index_copy_(0, idx_chunk, dh_chunk)

                local_totals = local_stats.sum(dim=1)
                local_loss_sum = local_totals[0]
                local_correct_sum = local_totals[2]
                del h_slab

            dh_recv = (
                torch.empty((recv_total, hidden_size), device=device, dtype=compute_dtype) if need_d_hidden else None
            )
            recv_stats = torch.empty((3, recv_total), device=device, dtype=torch.float32) if recv_total > 0 else None
            if recv_total > 0:
                assert recv_stats is not None
                for start in range(0, recv_total, slab_rows):
                    end = min(start + slab_rows, recv_total)
                    cur_rows = end - start
                    h_chunk = recv_h[start:end]
                    t_chunk = recv_t[start:end]
                    logits_chunk = logits_buf[:cur_rows]
                    stats_chunk = recv_stats[:, start:end]

                    torch.mm(h_chunk, w_t, out=logits_chunk)
                    if use_triton:
                        _ce_chunk_triton(
                            logits_chunk,
                            t_chunk,
                            stats_chunk,
                            ignore_index,
                            need_any_grad,
                            return_token_accuracy,
                            logit_scale=logit_scale,
                            softcap=softcap,
                        )
                    else:
                        _ce_chunk_torch(
                            logits_chunk,
                            t_chunk,
                            stats_chunk,
                            ignore_index,
                            need_any_grad,
                            return_token_accuracy,
                            logit_scale=logit_scale,
                            softcap=softcap,
                        )

                    if need_d_hidden and dh_recv is not None:
                        torch.mm(logits_chunk, w_proj, out=dh_recv[start:end])

                    if need_d_weight:
                        if recv_row_rel_scale is not None:
                            h_chunk.mul_(recv_row_rel_scale[start:end])
                        if use_fp32_dweight and d_weight is not None:
                            d_weight.add_(torch.mm(logits_chunk.t(), h_chunk))
                        elif d_weight is None:
                            d_weight = torch.mm(logits_chunk.t(), h_chunk)
                        else:
                            torch.addmm(d_weight, logits_chunk.t(), h_chunk, out=d_weight)

            del recv_h, recv_t

            if need_d_weight and d_weight is None:
                d_weight = torch.zeros((vocab_size, hidden_size), device=device, dtype=compute_dtype)

            if need_d_hidden and d_hidden is not None:
                assert dh_recv is not None
                dh_sent = torch.empty((send_total, hidden_size), device=device, dtype=compute_dtype)
                dist.all_to_all_single(
                    dh_sent,
                    dh_recv.contiguous(),
                    output_split_sizes=balance_send_splits,
                    input_split_sizes=balance_recv_splits,
                )
                del dh_recv
                if send_total > 0:
                    send_indices = valid_indices[keep_local:balance_k_valid]
                    if has_cuda_plan:
                        _scatter_rows_i32(dh_sent, send_indices, d_hidden)
                    else:
                        d_hidden.index_copy_(0, send_indices, dh_sent)
                del dh_sent
            else:
                del dh_recv

            peer_stats_send = torch.zeros((balance_world_size, 2), device=device, dtype=torch.float32)
            if recv_total > 0 and recv_stats is not None:
                offset = 0
                for src, cnt in enumerate(balance_recv_splits):
                    if cnt > 0:
                        peer_stats_send[src, 0] = recv_stats[0, offset : offset + cnt].sum()
                        peer_stats_send[src, 1] = recv_stats[2, offset : offset + cnt].sum()
                        offset += cnt
            peer_stats_recv = torch.empty((balance_world_size, 2), device=device, dtype=torch.float32)
            dist.all_to_all_single(peer_stats_recv, peer_stats_send)
            returned_totals = peer_stats_recv.sum(dim=0)
            loss_sum = local_loss_sum + returned_totals[0]
            correct_count = local_correct_sum + returned_totals[1]
            valid_count = torch.full((), float(balance_k_valid), device=device, dtype=torch.float32)

            if has_cuda_plan and compaction_plan is not None:
                compaction_plan.state.consumed_event.record(torch.cuda.current_stream(device))
                compaction_plan.state.has_consumed = True
            del logits_buf
        elif use_compaction and compaction_plan is not None:
            stats = compaction_plan.state.stats_buf[:, :k_aligned]
            d_hidden = (
                torch.zeros((n_rows, hidden_size), device=device, dtype=compute_dtype) if need_d_hidden else None
            )
            h_slab = torch.empty((alloc_rows, hidden_size), device=device, dtype=compute_dtype)
            valid_indices = compaction_plan.valid_indices_buf
            valid_targets = compaction_plan.valid_targets_buf

            for start in range(0, k_aligned, slab_rows):
                end = min(start + slab_rows, k_aligned)
                cur_rows = end - start
                idx_chunk = valid_indices[start:end]
                t_chunk = valid_targets[start:end]
                h_chunk = h_slab[:cur_rows]
                logits_chunk = logits_buf[:cur_rows]
                stats_chunk = stats[:, start:end]

                _gather_rows_i32(h_proj, idx_chunk, h_chunk)
                torch.mm(h_chunk, w_t, out=logits_chunk)
                if b_proj is not None:
                    logits_chunk.add_(b_proj)

                _ce_chunk_triton(
                    logits_chunk,
                    t_chunk,
                    stats_chunk,
                    ignore_index,
                    need_any_grad,
                    return_token_accuracy,
                    logit_scale=logit_scale,
                    softcap=softcap,
                )

                if need_d_weight:
                    if use_fp32_dweight and d_weight is not None:
                        d_weight.add_(torch.mm(logits_chunk.t(), h_chunk))
                    elif d_weight is None:
                        d_weight = torch.mm(logits_chunk.t(), h_chunk)
                    else:
                        torch.addmm(d_weight, logits_chunk.t(), h_chunk, out=d_weight)

                if need_d_bias and d_bias is not None:
                    d_bias.add_(logits_chunk.sum(dim=0, dtype=torch.float32))

                scatter_rows = min(end, k_valid) - start
                if need_d_hidden and d_hidden is not None and scatter_rows > 0:
                    dh_chunk = h_slab[:scatter_rows]
                    torch.mm(logits_chunk[:scatter_rows], w_proj, out=dh_chunk)
                    _scatter_rows_i32(dh_chunk, idx_chunk[:scatter_rows], d_hidden)

            compaction_plan.state.consumed_event.record(torch.cuda.current_stream(device))
            compaction_plan.state.has_consumed = True
            del h_slab
            del logits_buf
            totals = stats.sum(dim=1)
            loss_sum = totals[0]
            valid_count = totals[1]
            correct_count = totals[2]
        else:
            t_flat = targets_1d.to(device=device, dtype=torch.long).contiguous()
            stats = torch.empty((3, n_rows), device=device, dtype=torch.float32)
            d_hidden = (
                torch.empty((n_rows, hidden_size), device=device, dtype=compute_dtype) if need_d_hidden else None
            )

            for start in range(0, n_rows, slab_rows):
                end = min(start + slab_rows, n_rows)
                cur_rows = end - start
                h_chunk = h_proj[start:end]
                t_chunk = t_flat[start:end]
                logits_chunk = logits_buf[:cur_rows]
                stats_chunk = stats[:, start:end]

                torch.mm(h_chunk, w_t, out=logits_chunk)
                if b_proj is not None:
                    logits_chunk.add_(b_proj)

                if use_triton:
                    _ce_chunk_triton(
                        logits_chunk,
                        t_chunk,
                        stats_chunk,
                        ignore_index,
                        need_any_grad,
                        return_token_accuracy,
                        logit_scale=logit_scale,
                        softcap=softcap,
                    )
                else:
                    _ce_chunk_torch(
                        logits_chunk,
                        t_chunk,
                        stats_chunk,
                        ignore_index,
                        need_any_grad,
                        return_token_accuracy,
                        logit_scale=logit_scale,
                        softcap=softcap,
                    )

                if need_d_hidden and d_hidden is not None:
                    torch.mm(logits_chunk, w_proj, out=d_hidden[start:end])

                if need_d_weight:
                    if use_fp32_dweight and d_weight is not None:
                        d_weight.add_(torch.mm(logits_chunk.t(), h_chunk))
                    elif d_weight is None:
                        d_weight = torch.mm(logits_chunk.t(), h_chunk)
                    else:
                        torch.addmm(d_weight, logits_chunk.t(), h_chunk, out=d_weight)

                if need_d_bias and d_bias is not None:
                    d_bias.add_(logits_chunk.sum(dim=0, dtype=torch.float32))

            del logits_buf
            totals = stats.sum(dim=1)
            loss_sum = totals[0]
            valid_count = totals[1]
            correct_count = totals[2]

        safe_valid = torch.where(valid_count > 0, valid_count, torch.ones_like(valid_count))
        if return_token_accuracy:
            token_accuracy = torch.where(valid_count > 0, correct_count / safe_valid, torch.zeros_like(valid_count))
        else:
            token_accuracy = torch.zeros((), device=device, dtype=torch.float32)
        ctx.mark_non_differentiable(token_accuracy)

        inv_denom_tensor: torch.Tensor | None = None
        if num_items_in_batch is None:
            inv_denom_tensor = torch.where(valid_count > 0, safe_valid.reciprocal(), torch.zeros_like(valid_count))
            loss = loss_sum * inv_denom_tensor
        elif torch.is_tensor(num_items_in_batch):
            denom = num_items_in_batch.reshape(()).to(device=device, dtype=torch.float32)
            safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
            inv_denom_tensor = torch.where(denom > 0, safe_denom.reciprocal(), torch.zeros_like(denom))
            loss = loss_sum * inv_denom_tensor
        else:
            denom_val = float(num_items_in_batch)
            inv_val = (1.0 / denom_val) if denom_val > 0.0 else 0.0
            ctx.inv_denom_scalar = inv_val
            loss = loss_sum * inv_val

        ctx.save_for_backward(d_hidden, d_weight, d_bias, inv_denom_tensor, d_weight_inv_denom_tensor)
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        d_hidden, d_weight, d_bias, inv_denom_tensor, d_weight_inv_denom_tensor = ctx.saved_tensors
        grad_loss_f32 = grad_loss.reshape(()).to(torch.float32)
        grad_scale = grad_loss_f32
        if inv_denom_tensor is not None:
            grad_scale = grad_scale * inv_denom_tensor
        elif ctx.inv_denom_scalar != 1.0:
            grad_scale = grad_scale * ctx.inv_denom_scalar

        if d_hidden is not None:
            d_hidden = (d_hidden * grad_scale.to(d_hidden.dtype)).to(ctx.hidden_dtype)
        if d_weight is not None:
            w_scale = (
                grad_loss_f32 * d_weight_inv_denom_tensor if d_weight_inv_denom_tensor is not None else grad_scale
            )
            if d_weight.dtype == torch.float32 and ctx.weight_dtype in (torch.float16, torch.bfloat16):
                d_weight = (d_weight * w_scale).to(ctx.weight_dtype)
            else:
                d_weight = (d_weight * w_scale.to(d_weight.dtype)).to(ctx.weight_dtype)
        if d_bias is not None:
            d_bias = (d_bias * grad_scale).to(ctx.bias_dtype)

        return d_hidden, d_weight, d_bias, None, None, None, None, None, None, None, None, None


def sync_free_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    return_token_accuracy: bool = False,
    chunk_rows: int | None = None,
    compaction_plan: _AsyncFLCECompactionPlan | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute causal-LM fused linear cross-entropy and optional token accuracy with zero host syncs.

    Matches ``LigerForCausalLMLoss`` / ``ForCausalLMLoss`` shift and ``num_items_in_batch`` semantics:
    - When ``shift_labels is None``, ``hidden_states[..., :-1, :]`` predicts ``labels[..., 1:]``.
    - When ``shift_labels is not None``, all positions of ``hidden_states`` predict ``shift_labels``.
    - When ``num_items_in_batch is not None``, divides the summed CE loss by ``num_items_in_batch``;
      otherwise averages over non-ignored tokens (returning ``0.0`` if all tokens are ignored).
    """
    is_shift_labels = shift_labels is not None
    if not is_shift_labels:
        if labels is None:
            raise ValueError("sync_free_causal_lm_loss requires either labels or shift_labels")
        shift_hidden = hidden_states[..., :-1, :]
        shift_targets = labels[..., 1:]
        src_tensor = labels
    else:
        shift_hidden = hidden_states
        shift_targets = shift_labels
        src_tensor = shift_labels

    hidden_size = lm_head_weight.shape[-1]
    hidden_2d = shift_hidden.reshape(-1, hidden_size)
    targets_1d = shift_targets.reshape(-1)
    n_rows = hidden_2d.shape[0]
    if n_rows != targets_1d.shape[0]:
        raise ValueError(
            f"sync_free_causal_lm_loss row mismatch: hidden has {n_rows} rows, targets has {targets_1d.shape[0]} entries"
        )

    active_plan: _AsyncFLCECompactionPlan | None = None
    if (
        compaction_plan is not None
        and flce_compact_masked_enabled()
        and _HAS_TRITON
        and hidden_2d.is_cuda
        and compaction_plan.n_rows == n_rows
        and compaction_plan.ignore_index == int(ignore_index)
        and compaction_plan.is_shift_labels == is_shift_labels
        and src_tensor is not None
        and src_tensor.data_ptr() == compaction_plan.src_ptr
        and src_tensor._version == compaction_plan.src_ver
        and tuple(src_tensor.shape) == compaction_plan.src_shape
        and compaction_plan.generation == compaction_plan.state.generation
    ):
        dev = hidden_2d.device
        dev_index = dev.index if dev.index is not None else torch.cuda.current_device()
        if compaction_plan.device_index == dev_index:
            active_plan = compaction_plan

    _sync_free_flce_counts["calls"] += 1
    loss, token_accuracy = _SyncFreeFusedLinearCE.apply(
        hidden_2d,
        lm_head_weight,
        bias,
        targets_1d,
        ignore_index,
        num_items_in_batch,
        return_token_accuracy,
        chunk_rows,
        torch.is_grad_enabled(),
        active_plan,
        logit_scale,
        softcap,
    )
    return loss, token_accuracy if return_token_accuracy else None
