"""1-launch binary-searched multi-tensor Triton L2 gradient-norm squared reducer.

Replaces hundreds of ``torch._foreach_norm`` kernel launches on CUDA with one Triton launch per dtype
(chunked at 256 tensors) that binary-searches a pinned int64 index table per program, accumulates squared
elements in FP32 registers, and atomically reduces one FP32 scalar per 65,536-element program into a
single device-resident 0-dim scalar with zero host synchronizations.
"""

from __future__ import annotations

import array
import threading
from collections import defaultdict

import torch

from halo.env import env_flag

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_MAX_TENSORS_PER_LAUNCH = 256
_MAX_TENSORS_HALVINGS = _MAX_TENSORS_PER_LAUNCH.bit_length() - 1
_BLOCK_SIZE = 2048
_BLOCKS_PER_PROGRAM = 32
_NUM_WARPS = 8
_ELIGIBLE_DTYPES = (torch.bfloat16, torch.float32, torch.float16)

if _HAS_TRITON:
    _ROW_FIRST_PROGRAM = tl.constexpr(0)
    _ROW_NUMEL = tl.constexpr(1)
    _ROW_OFFSET = tl.constexpr(2)
else:
    _ROW_FIRST_PROGRAM = 0
    _ROW_NUMEL = 1
    _ROW_OFFSET = 2

_FUSED_GRAD_NORM_COUNTS: dict[str, int] = {
    "calls": 0,
    "triton_launches": 0,
    "fallback_shards": 0,
}


def fused_grad_norm_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_FUSED_GRAD_NORM", True)


def fused_grad_norm_available() -> bool:
    """True when Triton is installed and CUDA is available for the fused grad-norm reducer."""
    return _HAS_TRITON and torch.cuda.is_available()


def get_fused_grad_norm_counts() -> dict[str, int]:
    """Return a snapshot of runtime activation counters (ON > 0, OFF == 0)."""
    return dict(_FUSED_GRAD_NORM_COUNTS)


def reset_fused_grad_norm_counts() -> None:
    """Reset runtime activation counters to zero."""
    for key in _FUSED_GRAD_NORM_COUNTS:
        _FUSED_GRAD_NORM_COUNTS[key] = 0


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["num_tensors"])
    def _multi_tensor_l2_norm_sq_kernel(
        base_ptr,
        index_table,
        num_tensors,
        out_sq_ptr,
        TABLE_SIZE: tl.constexpr,
        HALVINGS: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Accumulate squared L2 norms across up to ``TABLE_SIZE`` same-dtype contiguous tensors into ``out_sq_ptr``."""
        pid = tl.program_id(0).to(tl.int64)
        tensor = 0
        for level in tl.static_range(HALVINGS):
            probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
            tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)

        n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
        elem_off = tl.load(index_table + _ROW_OFFSET * num_tensors + tensor)
        first_block = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
        end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))

        tensor_ptr = base_ptr + elem_off
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for block in range(first_block, end_block):
            offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            vals = tl.load(tensor_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            acc += vals * vals

        prog_sq = tl.sum(acc, axis=0)
        tl.atomic_add(out_sq_ptr, prog_sq, sem="relaxed")


class _PinnedSlot:
    __slots__ = ("buf", "event", "used")

    def __init__(self, buf: torch.Tensor) -> None:
        self.buf = buf
        self.event = torch.cuda.Event()
        self.used = False


_PINNED_POOL_CAP = 32
_PINNED_POOL_LOCK = threading.Lock()
_PINNED_POOL: dict[int | None, list[_PinnedSlot]] = defaultdict(list)
_INDEX_TABLE_CACHE_CAP = 64
_INDEX_TABLE_CACHE: dict[tuple, tuple[torch.Tensor, int]] = {}


def _stage_index_to_device(cpu_tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy a small int64 index table to ``device`` asynchronously using a stream-safe pinned staging ring."""
    if device.type != "cuda":
        return cpu_tensor.to(device)
    numel = cpu_tensor.numel()
    min_cap = 3 * _MAX_TENSORS_PER_LAUNCH
    if numel > min_cap:
        return cpu_tensor.pin_memory().to(device, non_blocking=True)
    key = device.index
    slot: _PinnedSlot | None = None
    with _PINNED_POOL_LOCK:
        pool = _PINNED_POOL[key]
        for i, candidate in enumerate(pool):
            if not candidate.used or candidate.event.query():
                slot = pool.pop(i)
                break
        if slot is None:
            if len(pool) < _PINNED_POOL_CAP:
                slot = _PinnedSlot(torch.empty(min_cap, dtype=torch.int64, pin_memory=True))
            else:
                slot = pool.pop(0)
    if slot.used and not slot.event.query():
        slot.event.synchronize()
    staging = slot.buf[:numel].view(cpu_tensor.shape)
    staging.copy_(cpu_tensor)
    gpu_tensor = staging.to(device, non_blocking=True)
    slot.event.record(torch.cuda.current_stream(device))
    slot.used = True
    with _PINNED_POOL_LOCK:
        _PINNED_POOL[key].append(slot)
    return gpu_tensor


def _build_index_table(chunk: list[torch.Tensor]) -> tuple[torch.Tensor, int]:
    """Build the ``[3, len(chunk)]`` int64 index table (first_program, numel, elem_offset) and total program count."""
    base_ptr = chunk[0].data_ptr()
    elem_size = chunk[0].element_size()
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM

    first_programs = array.array("q")
    numels = array.array("q")
    offsets = array.array("q")
    num_programs = 0
    for tensor in chunk:
        n = tensor.numel()
        first_programs.append(num_programs)
        numels.append(n)
        offsets.append((tensor.data_ptr() - base_ptr) // elem_size)
        num_programs += (n + per_program - 1) // per_program

    n_u = len(chunk)
    index_table = torch.empty((3, n_u), dtype=torch.int64)
    index_table[0].copy_(torch.frombuffer(first_programs, dtype=torch.int64))
    index_table[1].copy_(torch.frombuffer(numels, dtype=torch.int64))
    index_table[2].copy_(torch.frombuffer(offsets, dtype=torch.int64))
    return index_table, num_programs


def _build_index_table_cached(chunk: list[torch.Tensor]) -> tuple[torch.Tensor, int]:
    elem_size = chunk[0].element_size()
    cache_key = (
        tuple(t.data_ptr() for t in chunk),
        tuple(t.numel() for t in chunk),
        elem_size,
    )
    cached = _INDEX_TABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    built = _build_index_table(chunk)
    if len(_INDEX_TABLE_CACHE) >= _INDEX_TABLE_CACHE_CAP:
        _INDEX_TABLE_CACHE.clear()
    _INDEX_TABLE_CACHE[cache_key] = built
    return built


def _resolve_device(device: torch.device | str) -> torch.device:
    target = torch.device(device)
    if target.type == "cuda" and target.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return target


def fused_local_grad_norm_sq(shards: list[torch.Tensor], *, device: torch.device) -> torch.Tensor:
    """Compute the summed FP32 squared L2 norm of ``shards`` on ``device`` via binary-searched Triton launches."""
    target_device = _resolve_device(device)
    if not shards:
        return torch.zeros((), device=target_device, dtype=torch.float32)

    can_triton = fused_grad_norm_available() and target_device.type == "cuda"
    eligible_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    fallback: list[torch.Tensor] = []

    for tensor in shards:
        if tensor.numel() == 0:
            continue
        if (
            can_triton
            and tensor.device == target_device
            and tensor.is_contiguous()
            and tensor.dtype in _ELIGIBLE_DTYPES
        ):
            group = eligible_by_dtype.setdefault(tensor.dtype, [])
            if not group or (tensor.data_ptr() - group[0].data_ptr()) % tensor.element_size() == 0:
                group.append(tensor)
                continue
        fallback.append(tensor)

    out_sq = torch.zeros((), device=target_device, dtype=torch.float32)

    if eligible_by_dtype:
        with torch.cuda.device(target_device):
            for group in eligible_by_dtype.values():
                for start in range(0, len(group), _MAX_TENSORS_PER_LAUNCH):
                    chunk = group[start : start + _MAX_TENSORS_PER_LAUNCH]
                    index_table, num_programs = _build_index_table_cached(chunk)
                    # Stage through pre-allocated pinned ring (avoids per-step cudaHostRegister overhead).
                    index_gpu = _stage_index_to_device(index_table, target_device)
                    _multi_tensor_l2_norm_sq_kernel[(num_programs,)](
                        chunk[0],
                        index_gpu,
                        len(chunk),
                        out_sq,
                        TABLE_SIZE=_MAX_TENSORS_PER_LAUNCH,
                        HALVINGS=_MAX_TENSORS_HALVINGS,
                        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                        BLOCK_SIZE=_BLOCK_SIZE,
                        num_warps=_NUM_WARPS,
                    )
                    _FUSED_GRAD_NORM_COUNTS["triton_launches"] += 1

    if fallback:
        _FUSED_GRAD_NORM_COUNTS["fallback_shards"] += len(fallback)
        fallback_by_device: dict[torch.device, list[torch.Tensor]] = {}
        for tensor in fallback:
            fallback_by_device.setdefault(tensor.device, []).append(tensor)
        for dev_tensors in fallback_by_device.values():
            norms = torch._foreach_norm(dev_tensors, dtype=torch.float32)
            out_sq.add_(torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(target_device))

    _FUSED_GRAD_NORM_COUNTS["calls"] += 1
    return out_sq
