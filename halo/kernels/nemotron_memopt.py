"""Memory-efficient direct-grad Nemotron-H MoE FFN and shared MLP with opt-in async pinned-CPU offload.

Eliminates intermediate ``act_out = relu2(up_out)`` activation storage (~1.04 GiB/layer for routed experts and
~0.35 GiB/layer for shared MLP at 49k tokens) by recomputing the cheap elementwise ``relu2`` (~0.2 ms) directly
from ``up_out`` during backward via Triton kernels (no nested ``torch.enable_grad()``).

Multi-rank EP8 defaults to pure HBM (``HALO_NEMOTRON_ASYNC_OFFLOAD=0``) to avoid rank-skewed PCIe barrier stalls
and cross-stream allocator fragmentation. For single-GPU or uniform-PCIe workloads at long sequences
(``> HALO_NEMOTRON_OFFLOAD_MIN_TOKENS``, default 16,384), opting in with ``HALO_NEMOTRON_ASYNC_OFFLOAD=1`` lets the
first ``HALO_NEMOTRON_OFFLOAD_MAX_LAYERS`` (default 12) MoE layers asynchronously offload ``up_out`` to a reusable
pinned-CPU buffer pool on a dedicated D2H stream and prefetch it back on a dedicated H2D stream one layer ahead
during backward, hiding transfers behind compute with zero per-step ``pin_memory()`` allocations after step 1.
"""

from __future__ import annotations

import contextlib
import threading
import weakref

import torch
import torch.nn.functional as F

from halo.env import env_flag, env_non_negative_int
from halo.kernels.fused_glu import _as_rows
from halo.kernels.fused_relu2 import _launch_relu2_bwd, _launch_relu2_fwd, fused_relu2
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_grads

_PINNED_ALIGN_BYTES = 4 * 1024 * 1024  # 4 MiB rounding granularity
_PINNED_HEADROOM = 1.15

_MEMOPT_HITS: dict[str, int] = {
    "ffn_fwd": 0,
    "ffn_recompute_up": 0,
    "ffn_offload": 0,
    "ffn_reload": 0,
    "ffn_prefetch": 0,
    "shared_mlp_fwd": 0,
    "shared_mlp_recompute_h": 0,
    "shared_mlp_offload": 0,
    "shared_mlp_reload": 0,
}

_OFFLOAD_LAYER_ORDER: dict[int, int] = {}
_RECOMPUTE_UP_LAYER_ORDER: dict[int, int] = {}
_RECOMPUTE_SHARED_H_LAYER_ORDER: dict[int, int] = {}
_D2H_STREAMS: dict[int, torch.cuda.Stream] = {}
_H2D_STREAMS: dict[int, torch.cuda.Stream] = {}
_ACTIVE_OFFLOADS: dict[int, list[weakref.ref[_OffloadHandle]]] = {}
_STATE_LOCK = threading.Lock()


def nemotron_memopt_ffn_enabled() -> bool:
    """Read dynamically so in-process A/B tests and benchmarks can toggle without reloading."""
    return env_flag("HALO_NEMOTRON_MEMOPT_FFN", True) and env_flag("HALO_NEMOTRON_KERNELS", True)


def get_nemotron_memopt_hits() -> dict[str, int]:
    """Snapshot of memopt FFN, shared MLP, offload, prefetch, and reload counters."""
    return dict(_MEMOPT_HITS)


def reset_nemotron_memopt_hits() -> None:
    """Zero memopt counters and clear the ordered offload and recompute-up layer registries."""
    for key in _MEMOPT_HITS:
        _MEMOPT_HITS[key] = 0
    with _STATE_LOCK:
        _OFFLOAD_LAYER_ORDER.clear()
        _RECOMPUTE_UP_LAYER_ORDER.clear()
        _RECOMPUTE_SHARED_H_LAYER_ORDER.clear()


def should_recompute_up_layer(layer_key: int, n_tokens: int) -> bool:
    """Return True when ``_MemOptNemotronFFN`` should drop ``up_out`` (~1.02 GiB/layer at 49k) and recompute it
    from ``sorted_tokens`` in backward.

    Active above ``HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_MIN_TOKENS`` (default 16,384) on the first
    ``HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS`` MoE layers (default 16 on <170 GiB H200, 0 on >=170 GiB B200),
    keeping ``up_out`` resident on the highest-index layers that free first in backward.
    """
    if not nemotron_memopt_ffn_enabled():
        return False
    min_tokens = env_non_negative_int("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_MIN_TOKENS", 16384)
    if n_tokens <= min_tokens:
        return False
    default_recompute = (
        0
        if (
            torch.cuda.is_available()
            and torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3) >= 170.0
        )
        else 16
    )
    max_layers = env_non_negative_int("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS", default_recompute)
    if max_layers <= 0:
        return False
    with _STATE_LOCK:
        rank = _RECOMPUTE_UP_LAYER_ORDER.get(layer_key)
        if rank is None:
            rank = len(_RECOMPUTE_UP_LAYER_ORDER)
            _RECOMPUTE_UP_LAYER_ORDER[layer_key] = rank
    return rank < max_layers


def should_recompute_shared_h_layer(layer_key: int, n_tokens: int) -> bool:
    """Return True when ``_MemOptNemotronSharedMLP`` should drop ``h`` (~380 MiB/layer, -8.54 GiB across 23 layers
    at 49k) and recompute ``x @ up_weight.T`` in backward (overlapped behind DeepEP combine backward on the side
    stream). Active above ``HALO_NEMOTRON_SHARED_RECOMPUTE_H_MIN_TOKENS`` (default 16,384) on the first
    ``HALO_NEMOTRON_SHARED_RECOMPUTE_H_LAYERS`` layers (default 23 on <170 GiB H200, 0 on >=170 GiB B200)."""
    if not nemotron_memopt_ffn_enabled():
        return False
    min_tokens = env_non_negative_int("HALO_NEMOTRON_SHARED_RECOMPUTE_H_MIN_TOKENS", 16384)
    if n_tokens <= min_tokens:
        return False
    default_recompute = (
        0
        if (
            torch.cuda.is_available()
            and torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3) >= 170.0
        )
        else 23
    )
    max_layers = env_non_negative_int("HALO_NEMOTRON_SHARED_RECOMPUTE_H_LAYERS", default_recompute)
    if max_layers <= 0:
        return False
    with _STATE_LOCK:
        rank = _RECOMPUTE_SHARED_H_LAYER_ORDER.get(layer_key)
        if rank is None:
            rank = len(_RECOMPUTE_SHARED_H_LAYER_ORDER)
            _RECOMPUTE_SHARED_H_LAYER_ORDER[layer_key] = rank
    return rank < max_layers


def should_offload_layer(layer_key: int, n_tokens: int) -> bool:
    """Return True when opt-in ``HALO_NEMOTRON_ASYNC_OFFLOAD=1`` is set, ``layer_key`` is within the first
    ``HALO_NEMOTRON_OFFLOAD_MAX_LAYERS`` MoE layers, and ``n_tokens`` exceeds ``HALO_NEMOTRON_OFFLOAD_MIN_TOKENS``."""
    if not nemotron_memopt_ffn_enabled():
        return False
    if not env_flag("HALO_NEMOTRON_ASYNC_OFFLOAD", False):
        return False
    max_layers = env_non_negative_int("HALO_NEMOTRON_OFFLOAD_MAX_LAYERS", 12)
    if max_layers <= 0:
        return False
    min_tokens = env_non_negative_int("HALO_NEMOTRON_OFFLOAD_MIN_TOKENS", 16384)
    if n_tokens <= min_tokens:
        return False
    with _STATE_LOCK:
        rank = _OFFLOAD_LAYER_ORDER.get(layer_key)
        if rank is None:
            rank = len(_OFFLOAD_LAYER_ORDER)
            _OFFLOAD_LAYER_ORDER[layer_key] = rank
    return rank < max_layers


def _cuda_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _get_d2h_stream(dev_idx: int) -> torch.cuda.Stream:
    stream = _D2H_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx)
        _D2H_STREAMS[dev_idx] = stream
    return stream


def _get_h2d_stream(dev_idx: int) -> torch.cuda.Stream:
    stream = _H2D_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx)
        _H2D_STREAMS[dev_idx] = stream
    return stream


def _round_pinned_bytes(needed_bytes: int) -> int:
    target = int(needed_bytes * _PINNED_HEADROOM) + _PINNED_ALIGN_BYTES - 1
    return max(_PINNED_ALIGN_BYTES, (target // _PINNED_ALIGN_BYTES) * _PINNED_ALIGN_BYTES)


class _PinnedEntry:
    __slots__ = ("storage", "ready_event")

    def __init__(self, storage: torch.Tensor) -> None:
        self.storage = storage
        self.ready_event: torch.cuda.Event | None = None


class _PinnedBufferPool:
    """Reusable flat 1D pinned-CPU byte buffers keyed by ``(dev_idx, kind)`` for zero per-step ``pin_memory()``
    allocations across dynamic MoE routing shapes."""

    def __init__(self) -> None:
        self._free: dict[tuple[int, str], list[_PinnedEntry]] = {}
        self._lock = threading.Lock()

    def acquire(
        self,
        pool_key: tuple[int, str],
        needed_bytes: int,
        wait_stream: torch.cuda.Stream | None = None,
    ) -> _PinnedEntry:
        evict_entry: _PinnedEntry | None = None
        chosen: _PinnedEntry | None = None
        with self._lock:
            bucket = self._free.setdefault(pool_key, [])
            best_idx = -1
            best_size = -1
            for idx, entry in enumerate(bucket):
                size = entry.storage.numel()
                if size >= needed_bytes and (best_idx < 0 or size < best_size):
                    best_idx = idx
                    best_size = size
            if best_idx >= 0:
                chosen = bucket.pop(best_idx)
            elif bucket:
                # Sequence length or routing skew outgrew existing pooled buffers: drop the smallest undersized one
                # so pinned host memory stays bounded instead of accumulating dead tiers.
                smallest_idx = min(range(len(bucket)), key=lambda i: bucket[i].storage.numel())
                evict_entry = bucket.pop(smallest_idx)

        if evict_entry is not None:
            evt = evict_entry.ready_event
            if evt is not None and not evt.query():
                evt.synchronize()
            evict_entry.ready_event = None
            del evict_entry

        if chosen is not None:
            evt = chosen.ready_event
            if evt is not None and wait_stream is not None:
                wait_stream.wait_event(evt)
            chosen.ready_event = None
            return chosen

        alloc_bytes = _round_pinned_bytes(needed_bytes)
        storage = torch.empty(alloc_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
        return _PinnedEntry(storage)

    def release(
        self,
        pool_key: tuple[int, str],
        entry: _PinnedEntry,
        ready_event: torch.cuda.Event | None,
    ) -> None:
        entry.ready_event = ready_event
        with self._lock:
            self._free.setdefault(pool_key, []).append(entry)


_PINNED_POOL = _PinnedBufferPool()


class _OffloadHandle:
    """Tracks one in-flight D2H/H2D activation offload and returns its pinned buffer to the pool on finish or GC."""

    __slots__ = (
        "pool_key",
        "dev_idx",
        "entry",
        "pinned_view",
        "d2h_done",
        "shape",
        "dtype",
        "device",
        "prefetched_gpu",
        "h2d_done",
        "prefetch_started",
        "released",
        "__weakref__",
    )

    def __init__(
        self,
        *,
        pool_key: tuple[int, str],
        dev_idx: int,
        entry: _PinnedEntry,
        pinned_view: torch.Tensor,
        d2h_done: torch.cuda.Event,
        shape: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.pool_key = pool_key
        self.dev_idx = dev_idx
        self.entry: _PinnedEntry | None = entry
        self.pinned_view: torch.Tensor | None = pinned_view
        self.d2h_done: torch.cuda.Event | None = d2h_done
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.prefetched_gpu: torch.Tensor | None = None
        self.h2d_done: torch.cuda.Event | None = None
        self.prefetch_started = False
        self.released = False

    def start_h2d(self, h2d_stream: torch.cuda.Stream) -> bool:
        """Kick off non-blocking H2D reload on ``h2d_stream``. Returns True if newly launched."""
        if self.prefetch_started or self.released or self.pinned_view is None:
            return False
        if self.d2h_done is not None:
            h2d_stream.wait_event(self.d2h_done)
        with torch.cuda.stream(h2d_stream):
            gpu_buf = torch.empty(self.shape, dtype=self.dtype, device=self.device)
            gpu_buf.copy_(self.pinned_view, non_blocking=True)
        h2d_done = torch.cuda.Event()
        h2d_done.record(h2d_stream)
        self.prefetched_gpu = gpu_buf
        self.h2d_done = h2d_done
        self.prefetch_started = True
        return True

    def finish_h2d(self, cur_stream: torch.cuda.Stream) -> torch.Tensor:
        """Synchronize ``cur_stream`` with the H2D copy, register ``cur_stream`` on the GPU tensor, and recycle the
        pinned buffer back to the pool once ``h2d_done`` completes."""
        if self.h2d_done is not None:
            cur_stream.wait_event(self.h2d_done)
        gpu_buf = self.prefetched_gpu
        assert gpu_buf is not None
        gpu_buf.record_stream(cur_stream)
        self.release(ready_event=self.h2d_done)
        return gpu_buf

    def release(self, ready_event: torch.cuda.Event | None = None) -> None:
        if self.released:
            return
        self.released = True
        evt = (
            ready_event if ready_event is not None else (self.h2d_done if self.h2d_done is not None else self.d2h_done)
        )
        entry = self.entry
        self.entry = None
        self.pinned_view = None
        self.prefetched_gpu = None
        self.d2h_done = None
        self.h2d_done = None
        if entry is not None:
            _PINNED_POOL.release(self.pool_key, entry, evt)

    def __del__(self) -> None:
        if not self.released:
            with contextlib.suppress(Exception):
                self.release()


def _offload_tensor_async(tensor: torch.Tensor, *, kind: str) -> _OffloadHandle:
    """Asynchronously copy a CUDA tensor to a reusable pinned-CPU buffer on the device's D2H stream."""
    tensor_c = tensor.contiguous()
    dev_idx = _cuda_device_index(tensor_c.device)
    pool_key = (dev_idx, kind)
    needed_bytes = tensor_c.numel() * tensor_c.element_size()

    cur_stream = torch.cuda.current_stream(tensor_c.device)
    d2h_stream = _get_d2h_stream(dev_idx)
    entry = _PINNED_POOL.acquire(pool_key, needed_bytes, wait_stream=d2h_stream)
    d2h_stream.wait_stream(cur_stream)

    pinned_view = entry.storage[:needed_bytes].view(tensor_c.dtype).view(tensor_c.shape)
    with torch.cuda.stream(d2h_stream):
        pinned_view.copy_(tensor_c, non_blocking=True)
    d2h_done = torch.cuda.Event()
    d2h_done.record(d2h_stream)
    tensor_c.record_stream(d2h_stream)

    handle = _OffloadHandle(
        pool_key=pool_key,
        dev_idx=dev_idx,
        entry=entry,
        pinned_view=pinned_view,
        d2h_done=d2h_done,
        shape=tensor_c.shape,
        dtype=tensor_c.dtype,
        device=tensor_c.device,
    )
    with _STATE_LOCK:
        stack = _ACTIVE_OFFLOADS.setdefault(dev_idx, [])
        stack[:] = [ref for ref in stack if ref() is not None]
        stack.append(weakref.ref(handle))
    return handle


def _pop_and_prefetch_prev(
    dev_idx: int,
    handle: _OffloadHandle,
    h2d_stream: torch.cuda.Stream | None,
) -> bool:
    """Remove ``handle`` from the per-device offload stack and prefetch the immediately preceding offloaded layer."""
    prev_handle: _OffloadHandle | None = None
    with _STATE_LOCK:
        stack = _ACTIVE_OFFLOADS.get(dev_idx)
        if stack is not None:
            live: list[_OffloadHandle] = []
            for ref in stack:
                obj = ref()
                if obj is not None and not obj.released:
                    live.append(obj)
            match_idx = -1
            for idx in range(len(live) - 1, -1, -1):
                if live[idx] is handle:
                    match_idx = idx
                    break
            if match_idx >= 0:
                if match_idx > 0:
                    prev_handle = live[match_idx - 1]
                live.pop(match_idx)
            stack[:] = [weakref.ref(obj) for obj in live]

    if prev_handle is not None and h2d_stream is not None and env_flag("HALO_NEMOTRON_OFFLOAD_PREFETCH", True):
        return prev_handle.start_h2d(h2d_stream)
    return False


def _restore_offloaded_tensor(handle: _OffloadHandle, *, prefetch_hit_key: str | None = None) -> torch.Tensor:
    """Reload an offloaded CUDA tensor on ``h2d_stream``, immediately prefetching the previous offloaded layer."""
    h2d_stream = _get_h2d_stream(handle.dev_idx)
    cur_stream = torch.cuda.current_stream(handle.device)
    handle.start_h2d(h2d_stream)
    prefetched = _pop_and_prefetch_prev(handle.dev_idx, handle, h2d_stream)
    if prefetched and prefetch_hit_key is not None:
        _MEMOPT_HITS[prefetch_hit_key] += 1
    return handle.finish_h2d(cur_stream)


def _relu2_fwd(x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        return _launch_relu2_fwd(_as_rows(x)).view_as(x)
    return F.relu(x.float()).square().to(x.dtype)


def _relu2_bwd(x: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        return _launch_relu2_bwd(_as_rows(x), grad_out).view_as(x)
    x_f = x.float()
    return torch.where(x_f > 0.0, 2.0 * x_f * grad_out.float(), 0.0).to(x.dtype)


class _MemOptNemotronFFN(torch.autograd.Function):
    """Direct-grad Nemotron-H routed MoE FFN that drops ``act_out`` and optionally async-offloads ``up_out``."""

    @staticmethod
    def forward(
        ctx,
        sorted_tokens: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs_i32: torch.Tensor,
        output_dtype: torch.dtype,
        offload: bool,
        layer_key: int,
        recompute_up: bool = False,
    ) -> torch.Tensor:
        offs = offs_i32.to(torch.int32)
        st = sorted_tokens.to(output_dtype)
        up_w = up_proj.to(output_dtype)
        down_w = down_proj.to(output_dtype)

        up_out = F.grouped_mm(st, up_w, offs=offs)
        act_out = _relu2_fwd(up_out)
        expert_out = F.grouped_mm(act_out, down_w, offs=offs)
        del act_out

        ctx.output_dtype = output_dtype
        ctx.layer_key = layer_key

        if offload and up_out.is_cuda and up_out.numel() > 0:
            handle = _offload_tensor_async(up_out, kind="ffn")
            del up_out
            ctx.save_for_backward(sorted_tokens, None, up_proj, down_proj, offs)
            ctx._offload_handle = handle
            ctx.recompute_up = False
            _MEMOPT_HITS["ffn_offload"] += 1
        elif recompute_up:
            del up_out
            ctx.save_for_backward(sorted_tokens, None, up_proj, down_proj, offs)
            ctx._offload_handle = None
            ctx.recompute_up = True
            _MEMOPT_HITS["ffn_recompute_up"] += 1
        else:
            ctx.save_for_backward(sorted_tokens, up_out, up_proj, down_proj, offs)
            ctx._offload_handle = None
            ctx.recompute_up = False

        _MEMOPT_HITS["ffn_fwd"] += 1
        return expert_out

    @staticmethod
    def backward(ctx, grad_expert: torch.Tensor):
        sorted_tokens, up_out, up_proj, down_proj, offs = ctx.saved_tensors
        handle: _OffloadHandle | None = ctx._offload_handle
        ctx._offload_handle = None

        needs_sorted = ctx.needs_input_grad[0]
        needs_up = ctx.needs_input_grad[1]
        needs_down = ctx.needs_input_grad[2]
        needs_up_stage = needs_sorted or needs_up
        needs_any = needs_up_stage or needs_down

        if handle is not None:
            if needs_any:
                up_out = _restore_offloaded_tensor(handle, prefetch_hit_key="ffn_prefetch")
                _MEMOPT_HITS["ffn_reload"] += 1
            else:
                _pop_and_prefetch_prev(handle.dev_idx, handle, None)
                handle.release()
                return None, None, None, None, None, None, None, None

        if not needs_any:
            return None, None, None, None, None, None, None, None

        output_dtype = ctx.output_dtype
        if ctx.recompute_up:
            up_out = F.grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = _relu2_fwd(up_out)
        grad_act, grad_down = grouped_mm_grads(
            act_out,
            down_proj.to(output_dtype),
            grad_expert.to(output_dtype),
            offs,
            needs_up_stage,
            needs_down,
        )
        del act_out

        grad_sorted = None
        grad_up = None
        if needs_up_stage:
            grad_up_out = _relu2_bwd(up_out, grad_act)
            del grad_act, up_out
            grad_sorted, grad_up = grouped_mm_grads(
                sorted_tokens.to(output_dtype),
                up_proj.to(output_dtype),
                grad_up_out.to(output_dtype),
                offs,
                needs_sorted,
                needs_up,
            )
            del grad_up_out

        if grad_sorted is not None and grad_sorted.dtype != sorted_tokens.dtype:
            grad_sorted = grad_sorted.to(sorted_tokens.dtype)
        if grad_up is not None and grad_up.dtype != up_proj.dtype:
            grad_up = grad_up.to(up_proj.dtype)
        if grad_down is not None and grad_down.dtype != down_proj.dtype:
            grad_down = grad_down.to(down_proj.dtype)

        return grad_sorted, grad_up, grad_down, None, None, None, None, None


class _MemOptNemotronSharedMLP(torch.autograd.Function):
    """Direct-grad Nemotron-H bias-free ``relu2`` shared MLP that drops ``a = relu2(h)`` and recomputes it via
    Triton during backward (optionally async-offloading ``h`` if requested)."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        offload: bool,
        layer_key: int,
        h_out: torch.Tensor | None = None,
        recompute_h: bool = False,
    ) -> torch.Tensor:
        if h_out is not None and not recompute_h:
            x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
            w_up = up_weight if up_weight.dtype == x_2d.dtype else up_weight.to(x_2d.dtype)
            torch.mm(x_2d, w_up.t(), out=h_out.view(-1, up_weight.shape[0]))
            h = h_out
        else:
            h = F.linear(hidden_states, up_weight)
        compute_dtype = h.dtype
        a = _relu2_fwd(h)
        if recompute_h and not offload:
            del h
            h = None
        y = F.linear(a, down_weight)
        del a

        ctx.layer_key = layer_key
        ctx.compute_dtype = compute_dtype
        if offload and h is not None and h.is_cuda and h.numel() > 0:
            handle = _offload_tensor_async(h, kind="shared")
            del h
            ctx.save_for_backward(hidden_states, None, up_weight, down_weight)
            ctx._offload_handle = handle
            ctx.recompute_h = False
            _MEMOPT_HITS["shared_mlp_offload"] += 1
        elif recompute_h:
            ctx.save_for_backward(hidden_states, None, up_weight, down_weight)
            ctx._offload_handle = None
            ctx.recompute_h = True
            _MEMOPT_HITS["shared_mlp_recompute_h"] += 1
        else:
            ctx.save_for_backward(hidden_states, h, up_weight, down_weight)
            ctx._offload_handle = None
            ctx.recompute_h = False

        _MEMOPT_HITS["shared_mlp_fwd"] += 1
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hidden_states, h, up_weight, down_weight = ctx.saved_tensors
        handle: _OffloadHandle | None = ctx._offload_handle
        ctx._offload_handle = None

        needs_x = ctx.needs_input_grad[0]
        needs_up_w = ctx.needs_input_grad[1]
        needs_down_w = ctx.needs_input_grad[2]
        needs_any = needs_x or needs_up_w or needs_down_w

        if handle is not None:
            if needs_any:
                h = _restore_offloaded_tensor(handle)
                _MEMOPT_HITS["shared_mlp_reload"] += 1
            else:
                _pop_and_prefetch_prev(handle.dev_idx, handle, None)
                handle.release()
                return None, None, None, None, None, None, None

        if not needs_any:
            return None, None, None, None, None, None, None

        compute_dtype = ctx.compute_dtype if h is None else h.dtype
        orig_shape = hidden_states.shape
        x_2d = None
        if h is None and getattr(ctx, "recompute_h", False):
            x_2d = hidden_states.to(compute_dtype).reshape(-1, orig_shape[-1])
            w_up = up_weight if up_weight.dtype == compute_dtype else up_weight.to(compute_dtype)
            h_2d = torch.mm(x_2d, w_up.t())
        else:
            h_2d = _as_rows(h)
        grad_out_2d = grad_out.to(compute_dtype).reshape(-1, grad_out.shape[-1])
        a_2d = _relu2_fwd(h_2d)

        grad_down_w = None
        if needs_down_w:
            grad_down_w = grad_out_2d.t().matmul(a_2d)
            if grad_down_w.dtype != down_weight.dtype:
                grad_down_w = grad_down_w.to(down_weight.dtype)
        del a_2d

        grad_x = None
        grad_up_w = None
        if needs_x or needs_up_w:
            grad_a = grad_out_2d.matmul(down_weight.to(compute_dtype))
            grad_h = _relu2_bwd(h_2d, grad_a)
            del grad_a, h_2d
            if needs_up_w:
                if x_2d is None:
                    x_2d = hidden_states.to(compute_dtype).reshape(-1, orig_shape[-1])
                grad_up_w = grad_h.t().matmul(x_2d)
                if grad_up_w.dtype != up_weight.dtype:
                    grad_up_w = grad_up_w.to(up_weight.dtype)
            if needs_x:
                grad_x = grad_h.matmul(up_weight.to(compute_dtype)).view(orig_shape)
                if grad_x.dtype != hidden_states.dtype:
                    grad_x = grad_x.to(hidden_states.dtype)

        return grad_x, grad_up_w, grad_down_w, None, None, None, None


def nemotron_memopt_ffn(
    sorted_tokens: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    offs_i32: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    offload: bool = False,
    layer_key: int = 0,
    recompute_up: bool = False,
) -> torch.Tensor:
    """Memory-efficient direct-grad Nemotron MoE FFN (drops ``act_out``; optionally drops or offloads ``up_out``)."""
    if not nemotron_memopt_ffn_enabled():
        offs = offs_i32.to(torch.int32)
        up_out = grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = fused_relu2(up_out).to(output_dtype)
        return grouped_mm(act_out, down_proj.to(output_dtype), offs=offs)

    if not torch.is_grad_enabled() or not (
        sorted_tokens.requires_grad or up_proj.requires_grad or down_proj.requires_grad
    ):
        offs = offs_i32.to(torch.int32)
        up_out = F.grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = _relu2_fwd(up_out)
        return F.grouped_mm(act_out, down_proj.to(output_dtype), offs=offs)

    return _MemOptNemotronFFN.apply(
        sorted_tokens,
        up_proj,
        down_proj,
        offs_i32,
        output_dtype,
        bool(offload),
        layer_key,
        bool(recompute_up),
    )


def nemotron_memopt_shared_mlp(
    hidden_states: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    offload: bool = False,
    layer_key: int = 0,
    h_out: torch.Tensor | None = None,
    recompute_h: bool = False,
) -> torch.Tensor:
    """Memory-efficient direct-grad Nemotron bias-free ``relu2`` shared MLP (drops ``a = relu2(h)`` and optionally
    recomputes ``h = x @ up_weight.T`` in backward)."""
    if not nemotron_memopt_ffn_enabled():
        h = F.linear(hidden_states, up_weight)
        a = fused_relu2(h).to(h.dtype)
        return F.linear(a, down_weight)

    if not torch.is_grad_enabled() or not (
        hidden_states.requires_grad or up_weight.requires_grad or down_weight.requires_grad
    ):
        h = F.linear(hidden_states, up_weight)
        a = _relu2_fwd(h)
        return F.linear(a, down_weight)

    return _MemOptNemotronSharedMLP.apply(
        hidden_states,
        up_weight,
        down_weight,
        bool(offload),
        layer_key,
        h_out,
        bool(recompute_h),
    )
