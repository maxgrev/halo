"""Async pinned-CPU activation offload with 2-layer backward prefetch for dense decoder stacks.

Eliminates full-layer GEMM recomputation when a dense model's saved activations exceed GPU HBM
(e.g., Muse-Glimmer 30B LoRA on 1x H200 at 8k/16k/32k or large ``batch``, and FSDP2 at 4k/8k/16k/32k)
by streaming large saved activation tensors (``>= HALO_ACTIVATION_OFFLOAD_MIN_MB`` MiB) to reusable
pinned host RAM buffers on a dedicated non-blocking D2H CUDA stream during forward, and prefetching
layers ``L - 1`` and ``L - 2`` back to HBM on a dedicated H2D CUDA stream during layer ``L``'s backward.

Safety invariants:
- Pure lossless BF16/FP16/FP32 exact tensor memcpy (zero numeric approximation).
- Never offloads ``nn.Parameter``, ``DTensor``, or tensors with ``_local_tensor`` (safe under FSDP2).
- Always calls ``tensor.record_stream(d2h_stream)`` and ``gpu_buf.record_stream(compute_stream)`` so
  PyTorch's CUDA caching allocator never recycles a buffer before DMA completes.
- Hard host-RAM budget cap (default <= 50% of ``MemAvailable`` and <= 180 GiB) so overflow layers
  gracefully fall back to selective/standard gradient checkpointing with zero host OOM risk.
"""

from __future__ import annotations

import collections
import contextlib
import logging
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.env import env_flag, env_float, env_int

logger = logging.getLogger(__name__)

_OFFLOAD_STATS: dict[str, int] = {
    "layers_offloaded": 0,
    "tensors_offloaded": 0,
    "tensors_deduped": 0,
    "tensors_prefetched": 0,
    "tensors_sync_fallback": 0,
    "tensors_budget_skipped": 0,
    "pool_hits": 0,
    "pool_misses": 0,
}


def get_activation_offload_stats() -> dict[str, int]:
    """Return cumulative async activation offload counters."""
    return dict(_OFFLOAD_STATS)


def reset_activation_offload_stats() -> None:
    """Zero cumulative async activation offload counters."""
    for key in _OFFLOAD_STATS:
        _OFFLOAD_STATS[key] = 0


def dense_activation_offload_enabled() -> bool:
    """Master toggle for async pinned-CPU activation offload on dense decoder stacks."""
    return env_flag("HALO_DENSE_ACTIVATION_OFFLOAD", False)


def dense_activation_offload_fsdp_enabled() -> bool:
    """Toggle for async pinned-CPU activation offload on FSDP2-wrapped dense decoder stacks."""
    return env_flag("HALO_DENSE_ACTIVATION_OFFLOAD_FSDP", False)


def activation_offload_min_bytes() -> int:
    """Minimum tensor size (bytes) eligible for async CPU offload (default 24 MiB)."""
    min_mb = max(1, env_int("HALO_ACTIVATION_OFFLOAD_MIN_MB", 24))
    return min_mb * 1024 * 1024


def gu_only_min_tensor_bytes(num_tokens: int, hidden_size: int, elem_bytes: int = 2) -> int:
    """Minimum tensor size (bytes) that skips ``[N, H]`` activations and targets only ``gu = [N, 2*I]``."""
    return max(
        64 * 1024 * 1024,
        int(1.5 * max(1, int(num_tokens)) * max(1, int(hidden_size)) * max(1, int(elem_bytes))),
    )


def _cgroup_available_ram_bytes() -> int | None:
    """Return available RAM under Linux cgroup v2/v1 memory limits, or ``None`` if unlimited/unavailable."""
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="utf-8") as fh:
            raw_max = fh.read().strip()
        if raw_max and raw_max != "max":
            cg_max = int(raw_max)
            with open("/sys/fs/cgroup/memory.current", encoding="utf-8") as fh:
                cg_cur = int(fh.read().strip())
            return max(0, cg_max - cg_cur)
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/memory/memory.limit_in_bytes", encoding="utf-8") as fh:
            cg_lim = int(fh.read().strip())
        if 0 < cg_lim < (1 << 60):
            with open("/sys/fs/cgroup/memory/memory.usage_in_bytes", encoding="utf-8") as fh:
                cg_use = int(fh.read().strip())
            return max(0, cg_lim - cg_use)
    except (OSError, ValueError):
        pass
    return None


def available_host_ram_bytes() -> int:
    """Return available Linux host RAM in bytes from ``/proc/meminfo`` capped by container cgroup limits."""
    avail = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail = int(parts[1]) * 1024
                        break
    except OSError:
        return 0
    if avail <= 0:
        return 0
    cg_avail = _cgroup_available_ram_bytes()
    if cg_avail is not None:
        return min(avail, cg_avail)
    return avail


def default_host_offload_budget_bytes(*, min_avail_gib: float = 40.0, local_world_size: int = 1) -> int:
    """Compute a safe per-rank host RAM budget (bytes) for pinned activation offload, or 0 if host RAM is tight."""
    override_gib = env_float("HALO_ACTIVATION_OFFLOAD_MAX_HOST_GIB", -1.0)
    avail = available_host_ram_bytes()
    div = max(1, int(local_world_size))
    if override_gib >= 0.0:
        cap = int(override_gib * (1024**3))
        total = min(cap, int(avail * 0.65)) if avail > 0 else cap
        return total // div
    if avail < int(min_avail_gib * (1024**3)):
        return 0
    max_cap = int(180.0 * (1024**3))
    return min(int(avail * 0.50), max_cap) // div


@dataclass
class _OffloadHandle:
    layer_idx: int
    shape: torch.Size
    dtype: torch.dtype
    device: torch.device
    nbytes: int
    cpu_buf: torch.Tensor
    d2h_done: torch.cuda.Event | None = None
    h2d_done: torch.cuda.Event | None = None
    release_evt: torch.cuda.Event | None = None
    gpu_buf: torch.Tensor | None = None
    unpacked_gpu_buf: torch.Tensor | None = None
    prefetched: bool = False
    unpacked: bool = False
    released: bool = False
    is_full_storage: bool = False
    refcount: int = 1


@dataclass
class _OffloadAlias:
    handle: _OffloadHandle
    shape: torch.Size
    stride: tuple[int, ...]
    storage_offset: int


class AsyncPinnedOffloadController:
    """Per-stack controller managing pinned CPU ring-buffer slabs, async D2H offload, and 2-layer H2D prefetch."""

    def __init__(
        self,
        *,
        device: torch.device,
        host_budget_bytes: int,
        min_tensor_bytes: int | None = None,
        prefetch_depth: int = 2,
        max_inflight_d2h: int = 2,
        min_ring_slabs: int = 4,
        allow_cpu_for_test: bool = False,
    ):
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.allow_cpu_for_test = bool(allow_cpu_for_test)
        self.host_budget_bytes = max(0, int(host_budget_bytes))
        self.min_tensor_bytes = (
            max(1, int(min_tensor_bytes)) if min_tensor_bytes is not None else activation_offload_min_bytes()
        )
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.max_inflight_d2h = max(1, int(max_inflight_d2h))
        self.min_ring_slabs = max(4, int(min_ring_slabs))

        self.d2h_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if self.is_cuda else None
        )
        self.h2d_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if self.is_cuda else None
        )

        self.used_host_bytes: int = 0
        self.pool_bytes: int = 0
        self._step_idx: int = 0
        self._layer_handles: dict[int, list[_OffloadHandle]] = {}
        self._layer_d2h_done: dict[int, torch.cuda.Event] = {}
        self._offloaded_layers: list[int] = []
        self._layer_pos: dict[int, int] = {}
        # FIFO ring pool keyed by (dtype, numel) -> deque of (cpu_buf, last_used_step, ready_event)
        self._pinned_pool: dict[
            tuple[torch.dtype, int], collections.deque[tuple[torch.Tensor, int, torch.cuda.Event | None]]
        ] = {}
        self._allocated_slabs: dict[tuple[torch.dtype, int], int] = {}

    def set_host_budget(self, host_budget_bytes: int) -> None:
        self.host_budget_bytes = max(0, int(host_budget_bytes))

    def set_min_tensor_bytes(self, min_tensor_bytes: int) -> None:
        self.min_tensor_bytes = max(1, int(min_tensor_bytes))

    def reset_step(self) -> None:
        """Reset per-step handles while keeping recently used pinned CPU buffers warm."""
        # Return any still-held buffers (e.g. if backward was skipped) cleanly to the ring pool.
        for handles in self._layer_handles.values():
            for handle in handles:
                handle.gpu_buf = None
                handle.unpacked_gpu_buf = None
                if not handle.released and handle.cpu_buf is not None:
                    ready_evt = handle.release_evt or handle.h2d_done or handle.d2h_done
                    self._release_cpu_buf(handle.cpu_buf, ready_event=ready_evt)
                    handle.release_evt = None
                    handle.released = True
                    handle.unpacked = True
        self._layer_handles.clear()
        self._layer_d2h_done.clear()
        self._offloaded_layers.clear()
        self._layer_pos.clear()
        self.used_host_bytes = 0
        self._step_idx += 1

        # Trim stale pinned slabs unused for > 3 steps so memory returns cleanly on seq-len changes.
        if self._pinned_pool:
            stale_keys: list[tuple[torch.dtype, int]] = []
            for key, entries in self._pinned_pool.items():
                kept = collections.deque(item for item in entries if (self._step_idx - item[1]) <= 3)
                dropped = len(entries) - len(kept)
                if dropped > 0:
                    dtype, numel = key
                    elem_bytes = torch.empty((), dtype=dtype).element_size()
                    self.pool_bytes = max(0, self.pool_bytes - dropped * numel * elem_bytes)
                    self._allocated_slabs[key] = max(0, self._allocated_slabs.get(key, 0) - dropped)
                if kept:
                    self._pinned_pool[key] = kept
                else:
                    stale_keys.append(key)
            for key in stale_keys:
                del self._pinned_pool[key]
                self._allocated_slabs.pop(key, None)

    def _acquire_cpu_buf(
        self, shape: torch.Size, dtype: torch.dtype, nbytes: int
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        numel = int(shape.numel())
        key = (dtype, numel)
        entries = self._pinned_pool.get(key)
        if entries:
            oldest_evt = entries[0][2]
            should_grow_ring = (
                self.is_cuda
                and oldest_evt is not None
                and not oldest_evt.query()
                and self._allocated_slabs.get(key, 0) < self.min_ring_slabs
                and (self.used_host_bytes + self.pool_bytes + nbytes) <= self.host_budget_bytes
            )
            if not should_grow_ring:
                buf, _, ready_evt = entries.popleft()
                self.pool_bytes = max(0, self.pool_bytes - nbytes)
                _OFFLOAD_STATS["pool_hits"] += 1
                return buf.view(shape), ready_evt
        _OFFLOAD_STATS["pool_misses"] += 1
        self._allocated_slabs[key] = self._allocated_slabs.get(key, 0) + 1
        if self.is_cuda:
            return torch.empty(numel, dtype=dtype, device="cpu", pin_memory=True).view(shape), None
        return torch.empty(numel, dtype=dtype, device="cpu").view(shape), None

    def _release_cpu_buf(
        self, cpu_buf: torch.Tensor, *, ready_event: torch.cuda.Event | None = None
    ) -> None:
        flat = cpu_buf.reshape(-1)
        nbytes = flat.numel() * flat.element_size()
        key = (flat.dtype, flat.numel())
        if self.pool_bytes + nbytes > self.host_budget_bytes:
            self._allocated_slabs[key] = max(0, self._allocated_slabs.get(key, 0) - 1)
            return
        self._pinned_pool.setdefault(key, collections.deque()).append((flat, self._step_idx, ready_event))
        self.pool_bytes += nbytes

    def _is_eligible_tensor(self, tensor: object) -> bool:
        if not isinstance(tensor, torch.Tensor):
            return False
        if isinstance(tensor, (nn.Parameter, DTensor)) or hasattr(tensor, "_local_tensor"):
            return False
        if getattr(tensor, "_halo_no_offload", False):
            return False
        if not tensor.is_floating_point():
            return False
        if self.is_cuda:
            if not tensor.is_cuda or tensor.device != self.device:
                return False
        elif not self.allow_cpu_for_test:
            return False
        nbytes = tensor.numel() * tensor.element_size()
        return nbytes >= self.min_tensor_bytes

    def prefetch_layer(self, target_layer_idx: int) -> None:
        """Asynchronously prefetch all offloaded tensors for ``target_layer_idx`` on ``h2d_stream``."""
        handles = self._layer_handles.get(target_layer_idx)
        if not handles:
            return
        if self.is_cuda:
            assert self.h2d_stream is not None
            with torch.cuda.stream(self.h2d_stream):
                for handle in handles:
                    if handle.prefetched or handle.unpacked:
                        continue
                    if handle.d2h_done is not None:
                        self.h2d_stream.wait_event(handle.d2h_done)
                    gpu_buf = torch.empty(handle.shape, dtype=handle.dtype, device=handle.device)
                    gpu_buf.copy_(handle.cpu_buf, non_blocking=True)
                    h2d_done = torch.cuda.Event()
                    h2d_done.record(self.h2d_stream)
                    handle.gpu_buf = gpu_buf
                    handle.h2d_done = h2d_done
                    handle.prefetched = True
                    _OFFLOAD_STATS["tensors_prefetched"] += 1
        else:
            for handle in handles:
                if handle.prefetched or handle.unpacked:
                    continue
                handle.gpu_buf = handle.cpu_buf.clone()
                handle.prefetched = True
                _OFFLOAD_STATS["tensors_prefetched"] += 1

    def trigger_initial_prefetch(self) -> None:
        """Kick off prefetch for the highest offloaded layers as backward enters the decoder stack."""
        if not self._offloaded_layers:
            return
        for target_idx in reversed(self._offloaded_layers[-self.prefetch_depth :]):
            self.prefetch_layer(target_idx)

    def _unpack_handle(self, packed: _OffloadHandle) -> torch.Tensor:
        if not packed.unpacked:
            # Trigger lookahead H2D prefetch for preceding offloaded layers behind current backward GEMMs.
            pos = self._layer_pos.get(packed.layer_idx)
            if pos is not None:
                for offset in range(1, self.prefetch_depth + 1):
                    if pos - offset >= 0:
                        self.prefetch_layer(self._offloaded_layers[pos - offset])
            else:
                for offset in range(1, self.prefetch_depth + 1):
                    self.prefetch_layer(packed.layer_idx - offset)

        if packed.unpacked_gpu_buf is not None:
            gpu_buf = packed.unpacked_gpu_buf
        else:
            if self.is_cuda:
                compute_stream = torch.cuda.current_stream(self.device)
                if packed.gpu_buf is not None:
                    gpu_buf = packed.gpu_buf
                    if packed.h2d_done is not None:
                        compute_stream.wait_event(packed.h2d_done)
                        packed.release_evt = packed.h2d_done
                    gpu_buf.record_stream(compute_stream)
                else:
                    _OFFLOAD_STATS["tensors_sync_fallback"] += 1
                    if packed.d2h_done is not None:
                        compute_stream.wait_event(packed.d2h_done)
                    gpu_buf = torch.empty(packed.shape, dtype=packed.dtype, device=packed.device)
                    gpu_buf.copy_(packed.cpu_buf, non_blocking=True)
                    done_evt = torch.cuda.Event()
                    done_evt.record(compute_stream)
                    packed.release_evt = done_evt
            else:
                if packed.gpu_buf is not None:
                    gpu_buf = packed.gpu_buf
                else:
                    _OFFLOAD_STATS["tensors_sync_fallback"] += 1
                    gpu_buf = packed.cpu_buf.clone()

            packed.gpu_buf = None
            packed.h2d_done = None
            packed.d2h_done = None
            packed.unpacked = True
            if packed.refcount > 1:
                packed.unpacked_gpu_buf = gpu_buf

        packed.refcount = max(0, packed.refcount - 1)
        if packed.refcount == 0:
            packed.unpacked_gpu_buf = None
            if not packed.released:
                self._release_cpu_buf(packed.cpu_buf, ready_event=packed.release_evt)
                packed.release_evt = None
                packed.released = True
        return gpu_buf

    @contextlib.contextmanager
    def offload_layer(self, layer_idx: int) -> Iterator[None]:
        """Autograd saved-tensor hook context that asynchronously offloads large saved tensors for ``layer_idx``."""
        if self.host_budget_bytes <= 0 or (self.is_cuda and torch.cuda.is_current_stream_capturing()):
            yield
            return

        # Bound in-flight GPU D2H source buffers via a non-blocking GPU stream wait (zero host .synchronize()).
        if self.is_cuda and len(self._offloaded_layers) >= self.max_inflight_d2h:
            prev_evt = self._layer_d2h_done.get(self._offloaded_layers[-self.max_inflight_d2h])
            if prev_evt is not None:
                torch.cuda.current_stream(self.device).wait_event(prev_evt)

        layer_offloaded_any = False
        seen_storages: dict[int, _OffloadHandle] = {}
        seen_views: dict[tuple, _OffloadHandle] = {}

        def _pack(tensor: torch.Tensor):
            nonlocal layer_offloaded_any
            if not self._is_eligible_tensor(tensor):
                return tensor

            storage = tensor.untyped_storage()
            sptr = storage.data_ptr()
            view_key = (sptr, tensor.storage_offset(), tensor.shape, tensor.stride(), tensor.dtype)
            existing_view = seen_views.get(view_key)
            if existing_view is not None:
                existing_view.refcount += 1
                _OFFLOAD_STATS["tensors_deduped"] += 1
                return existing_view

            existing_storage = seen_storages.get(sptr)
            if (
                existing_storage is not None
                and existing_storage.is_full_storage
                and existing_storage.dtype == tensor.dtype
            ):
                existing_storage.refcount += 1
                _OFFLOAD_STATS["tensors_deduped"] += 1
                return _OffloadAlias(
                    handle=existing_storage,
                    shape=tensor.shape,
                    stride=tensor.stride(),
                    storage_offset=tensor.storage_offset(),
                )

            elem_size = tensor.element_size()
            tensor_nbytes = tensor.numel() * elem_size
            storage_nbytes = storage.nbytes()
            is_full_storage = False
            return_alias = False
            if tensor.is_contiguous() and tensor.storage_offset() == 0 and tensor_nbytes == storage_nbytes:
                src = tensor
                is_full_storage = True
            elif (
                storage_nbytes > 0
                and (storage_nbytes % elem_size) == 0
                and storage_nbytes <= 2 * tensor_nbytes
                and (self.used_host_bytes + storage_nbytes) <= self.host_budget_bytes
            ):
                src = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
                    storage, 0, (storage_nbytes // elem_size,)
                )
                is_full_storage = True
                return_alias = True
            else:
                src = tensor if tensor.is_contiguous() else tensor.contiguous()

            nbytes = src.numel() * src.element_size()
            if self.used_host_bytes + nbytes > self.host_budget_bytes:
                _OFFLOAD_STATS["tensors_budget_skipped"] += 1
                return tensor

            cpu_buf, slab_ready_evt = self._acquire_cpu_buf(src.shape, src.dtype, nbytes)
            d2h_done: torch.cuda.Event | None = None
            if self.is_cuda:
                assert self.d2h_stream is not None
                compute_stream = torch.cuda.current_stream(self.device)
                fwd_evt = torch.cuda.Event()
                fwd_evt.record(compute_stream)
                with torch.cuda.stream(self.d2h_stream):
                    self.d2h_stream.wait_event(fwd_evt)
                    if slab_ready_evt is not None:
                        self.d2h_stream.wait_event(slab_ready_evt)
                    cpu_buf.copy_(src, non_blocking=True)
                    d2h_done = torch.cuda.Event()
                    d2h_done.record(self.d2h_stream)
                src.record_stream(self.d2h_stream)
                if src is not tensor:
                    tensor.record_stream(self.d2h_stream)
            else:
                cpu_buf.copy_(src)

            handle = _OffloadHandle(
                layer_idx=layer_idx,
                shape=src.shape,
                dtype=src.dtype,
                device=src.device,
                nbytes=nbytes,
                cpu_buf=cpu_buf,
                d2h_done=d2h_done,
                is_full_storage=is_full_storage,
                refcount=1,
            )
            self.used_host_bytes += nbytes
            self._layer_handles.setdefault(layer_idx, []).append(handle)
            if is_full_storage:
                seen_storages[sptr] = handle
            if not layer_offloaded_any:
                layer_offloaded_any = True
                if layer_idx not in self._layer_pos:
                    self._layer_pos[layer_idx] = len(self._offloaded_layers)
                    self._offloaded_layers.append(layer_idx)
                _OFFLOAD_STATS["layers_offloaded"] += 1
            _OFFLOAD_STATS["tensors_offloaded"] += 1
            if return_alias:
                return _OffloadAlias(
                    handle=handle,
                    shape=tensor.shape,
                    stride=tensor.stride(),
                    storage_offset=tensor.storage_offset(),
                )
            seen_views[view_key] = handle
            return handle

        def _unpack(packed):
            if isinstance(packed, _OffloadAlias):
                gpu_base = self._unpack_handle(packed.handle)
                return gpu_base.as_strided(packed.shape, packed.stride, packed.storage_offset)
            if isinstance(packed, _OffloadHandle):
                return self._unpack_handle(packed)
            return packed

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            yield

        if self.is_cuda and layer_offloaded_any and self.d2h_stream is not None:
            layer_done = torch.cuda.Event()
            layer_done.record(self.d2h_stream)
            self._layer_d2h_done[layer_idx] = layer_done
