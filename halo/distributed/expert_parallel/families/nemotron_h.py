"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

import contextlib
import os
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.distributed.expert_parallel.deepep.backends import deep_ep
from halo.distributed.expert_parallel.deepep.dispatcher import _prepare_wire_input
from halo.distributed.expert_parallel.moe_layer.grad_sync import (
    deferred_expert_wgrad_scope,
    in_deferred_expert_wgrad_scope,
    launch_pending_dp_average_grads,
    register_deferred_expert_wgrad_flusher,
    register_side_compute_stream,
)
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag, env_float, env_non_negative_int
from halo.kernels import moe_permute
from halo.kernels.fused_relu2 import fused_relu2, fused_relu2_enabled, is_relu2_activation
from halo.kernels.fused_rmsnorm_residual import launch_rmsnorm_apply_rstd
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.moe_route_sort import counting_sort_backward_cuda, counting_sort_forward_cuda
from halo.kernels.nemotron_memopt import (
    _MEMOPT_HITS,
    _offload_tensor_async,
    _pop_and_prefetch_prev,
    _relu2_bwd,
    _relu2_bwd_and_router_wgrad_kernel,
    _relu2_fwd,
    _restore_offloaded_tensor,
    nemotron_memopt_ffn_and_unpermute,
    nemotron_memopt_ffn_enabled,
    nemotron_memopt_shared_mlp,
    should_offload_layer,
    should_recompute_shared_h_layer,
    should_recompute_up_layer,
)
from halo.kernels.nemotron_router import can_use_nemotron_router, nemotron_fused_route
from halo.kernels.triton_launch import fast_launch, int_spec_mask, tensor_spec_mask
from halo.models.gradient_checkpointing import active_recompute_scope, counts_toward_expert_load
from halo.models.moe.balancing import BALANCING_BIASES_ATTR, resolve_expert_load_weights
from halo.models.moe.family_specs import NEMOTRON_H

_nemotron_shared_streams: dict[int, torch.cuda.Stream] = {}
_MOE_PACER_LOCK = threading.Lock()
_MOE_PACER_RINGS: dict[int, list[torch.cuda.Event | None]] = {}
_MOE_PACER_POS: dict[int, int] = {}
_ASYNC_MOE_OVERLAP_HITS = 0


def _pace_moe_launch_ahead(device: torch.device) -> None:
    """Keep CPU launch-ahead bounded to ``depth`` MoE layers (~12-16 ms of GPU queue = 0 GPU idle) so
    PyTorch's caching allocator continuously reclaims cross-stream ``record_stream`` blocks instead of
    accumulating 46+ layers of delayed-free HBM and triggering ``cudaMalloc`` retries."""
    depth = env_non_negative_int("HALO_NEMOTRON_MOE_PACER_DEPTH", 4)
    if depth <= 0 or device.type != "cuda" or not torch.cuda.is_available():
        return
    idx = device.index if device.index is not None else torch.cuda.current_device()
    with _MOE_PACER_LOCK:
        ring = _MOE_PACER_RINGS.get(idx)
        if ring is None or len(ring) != depth:
            ring = [None] * depth
            _MOE_PACER_RINGS[idx] = ring
            _MOE_PACER_POS[idx] = 0
        pos = _MOE_PACER_POS[idx]
        old_evt = ring[pos]
        evt = old_evt if old_evt is not None else torch.cuda.Event()
        ring[pos] = evt
        _MOE_PACER_POS[idx] = (pos + 1) % depth
    if old_evt is not None and not old_evt.query():
        old_evt.synchronize()
    evt.record(torch.cuda.current_stream(device))
_MEMOPT_HITS.setdefault("async_dispatch_overlap", 0)
_MEMOPT_HITS.setdefault("dual_chunk_moe_fwd", 0)
_MEMOPT_HITS.setdefault("fused_relu2_fwd_bwd", 0)
_MEMOPT_HITS.setdefault("save_relu2_small", 0)
_MEMOPT_HITS.setdefault("moe_recompute_flat", 0)
_MEMOPT_HITS.setdefault("moe_save_recv_x", 0)

# Process-global deferred wgrad queue protected by a lock (must NOT be threading.local(): CUDA autograd executes
# Function.backward on its device worker thread while flush runs via queue_callback or scope exit on the main thread).
_DEFERRED_WGRAD_LOCK = threading.Lock()
_DEFERRED_WGRAD_QUEUE: list[tuple[nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype]] = []
_DEFERRED_WGRAD_QUEUED_BYTES: int = 0
_DEFERRED_WGRAD_CALLBACK_QUEUED: bool = False
_DEFERRED_WGRAD_LAYER_ORDER: dict[int, int] = {}
_DEVICE_TOTAL_VRAM: dict[int, int] = {}
_DEFERRED_WGRAD_HITS: dict[str, int] = {
    "enqueued_down": 0,
    "enqueued_up": 0,
    "flushed": 0,
    "window_flushes": 0,
    "hbm_skipped": 0,
    "skip_disabled": 0,
    "skip_not_scope": 0,
    "skip_not_param": 0,
    "skip_dtensor": 0,
    "skip_hooks": 0,
    "skip_max_tokens": 0,
    "skip_max_layers": 0,
}


def nemotron_cross_layer_defer_wgrad_enabled() -> bool:
    """Defer EP-local routed expert ``dW_down`` / ``dW_up`` across layers to end-of-backward to collapse per-layer
    DeepEP barrier straggler skew and overlap tail FSDP2/DP collectives."""
    return env_flag("HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD", True)


def get_nemotron_deferred_wgrad_hits() -> dict[str, int]:
    """Snapshot of cross-layer deferred expert wgrad queue counters."""
    return dict(_DEFERRED_WGRAD_HITS)


def reset_nemotron_deferred_wgrad_hits() -> None:
    """Reset cross-layer deferred expert wgrad queue counters and forward-order layer registry."""
    global _DEFERRED_WGRAD_QUEUED_BYTES
    for key in _DEFERRED_WGRAD_HITS:
        _DEFERRED_WGRAD_HITS[key] = 0
    with _DEFERRED_WGRAD_LOCK:
        _DEFERRED_WGRAD_LAYER_ORDER.clear()
        _DEFERRED_WGRAD_QUEUED_BYTES = 0


def _register_defer_wgrad_layer_forward(layer_key: int) -> int:
    """Assign each MoE layer its 0-based forward-pass ordinal so ``rank < max_layers`` selects the bottom-most
    layers (executed LAST in backward, after top-layer activations have freed)."""
    with _DEFERRED_WGRAD_LOCK:
        rank = _DEFERRED_WGRAD_LAYER_ORDER.get(layer_key)
        if rank is None:
            rank = len(_DEFERRED_WGRAD_LAYER_ORDER)
            _DEFERRED_WGRAD_LAYER_ORDER[layer_key] = rank
        return rank


def _should_defer_wgrad_layer(layer_key: int, n_tokens: int) -> bool:
    """Gate cross-layer deferred expert wgrads to ``<= HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS`` (default 16384) and the
    first ``K`` MoE layers in forward order (default 23 for ``<= 16384`` tokens and 15 for ``> 16384`` tokens when
    ``MAX_TOKENS`` is raised; i.e. the LAST ``K`` MoE layers executed in backward, after forward activations have freed
    and directly overlapping tail FSDP2 ReduceScatter + DP AllReduce)."""
    max_tokens = env_non_negative_int("HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS", 16384)
    if n_tokens > max_tokens:
        _DEFERRED_WGRAD_HITS["skip_max_tokens"] += 1
        return False
    if os.environ.get("HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS") is not None:
        max_layers = env_non_negative_int("HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS", 23)
    elif n_tokens <= 16384:
        max_layers = env_non_negative_int("HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS_SMALL", 23)
    else:
        max_layers = env_non_negative_int("HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS_LARGE", 15)
    if max_layers <= 0:
        _DEFERRED_WGRAD_HITS["skip_max_layers"] += 1
        return False
    rank = _register_defer_wgrad_layer_forward(layer_key)
    if rank >= max_layers:
        _DEFERRED_WGRAD_HITS["skip_max_layers"] += 1
        return False
    return True


def _device_total_vram_bytes(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _DEVICE_TOTAL_VRAM.get(idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(idx).total_memory)
        _DEVICE_TOTAL_VRAM[idx] = total
    return total


def _can_defer_expert_param(param: Any) -> bool:
    if not nemotron_cross_layer_defer_wgrad_enabled():
        _DEFERRED_WGRAD_HITS["skip_disabled"] += 1
        return False
    if not in_deferred_expert_wgrad_scope():
        _DEFERRED_WGRAD_HITS["skip_not_scope"] += 1
        return False
    if not isinstance(param, nn.Parameter) or not param.requires_grad:
        _DEFERRED_WGRAD_HITS["skip_not_param"] += 1
        return False
    if hasattr(param, "_local_tensor"):
        _DEFERRED_WGRAD_HITS["skip_dtensor"] += 1
        return False
    if getattr(param, "_post_accumulate_grad_hooks", None) or getattr(param, "_backward_hooks", None):
        _DEFERRED_WGRAD_HITS["skip_hooks"] += 1
        return False
    return True


def _has_defer_hbm_headroom(device: torch.device, extra_bytes: int) -> bool:
    if device.type != "cuda":
        return True
    max_frac = env_float("HALO_NEMOTRON_DEFER_WGRAD_MAX_HBM_FRAC", 0.90)
    if max_frac <= 0.0:
        _DEFERRED_WGRAD_HITS["hbm_skipped"] += 1
        return False
    cap_bytes = int(_device_total_vram_bytes(device) * max_frac)
    # Check live memory_allocated (not latched memory_reserved): mid-backward PyTorch's caching allocator holds
    # 40-70 GiB of free cached blocks under the forward high-water mark that deferred dW tensors reuse cleanly.
    used_bytes = int(torch.cuda.memory_allocated(device))
    if used_bytes + int(extra_bytes) <= cap_bytes:
        return True
    _DEFERRED_WGRAD_HITS["hbm_skipped"] += 1
    return False


def flush_deferred_expert_wgrads(*, launch_dp: bool = True) -> int:
    """Drain all queued cross-layer routed expert ``dW_down`` / ``dW_up`` GEMMs and accumulate into ``param.grad``."""
    global _DEFERRED_WGRAD_CALLBACK_QUEUED, _DEFERRED_WGRAD_QUEUED_BYTES
    with _DEFERRED_WGRAD_LOCK:
        _DEFERRED_WGRAD_CALLBACK_QUEUED = False
        _DEFERRED_WGRAD_QUEUED_BYTES = 0
        if not _DEFERRED_WGRAD_QUEUE:
            return 0
        entries = deque(_DEFERRED_WGRAD_QUEUE)
        _DEFERRED_WGRAD_QUEUE.clear()
    # Kick any open DP-average grad buckets asynchronously ONLY at end-of-backward (launch_dp=True); mid-backward
    # window flushes stay 100% rank-local with zero collective calls.
    if launch_dp:
        launch_pending_dp_average_grads()
    flushed = 0
    with torch.no_grad():
        while entries:
            param, x_2d, grad_y_2d, offs, output_dtype = entries.popleft()
            w_det = param.detach()
            w_c = w_det if w_det.dtype == output_dtype else w_det.to(output_dtype)
            if x_2d.is_cuda:
                _, grad_w = grouped_mm_grads(x_2d, w_c, grad_y_2d, offs, False, True)
            else:
                _, grad_w = _cpu_grouped_mm_grads(x_2d, w_c, grad_y_2d, offs, False, True)
            del x_2d, grad_y_2d, offs, w_c, w_det
            if grad_w is not None:
                if grad_w.dtype != param.dtype:
                    grad_w = grad_w.to(param.dtype)
                if param.grad is None:
                    param.grad = grad_w
                else:
                    param.grad.add_(grad_w)
                del grad_w
            flushed += 1
            _DEFERRED_WGRAD_HITS["flushed"] += 1
    return flushed


def _enqueue_deferred_wgrad(
    param: nn.Parameter,
    x_2d: torch.Tensor,
    grad_y_2d: torch.Tensor,
    offs: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    kind: str,
) -> None:
    global _DEFERRED_WGRAD_CALLBACK_QUEUED, _DEFERRED_WGRAD_QUEUED_BYTES
    need_callback = False
    entry_bytes = x_2d.numel() * x_2d.element_size() + grad_y_2d.numel() * grad_y_2d.element_size()
    with _DEFERRED_WGRAD_LOCK:
        _DEFERRED_WGRAD_QUEUE.append((param, x_2d, grad_y_2d, offs, output_dtype))
        _DEFERRED_WGRAD_QUEUED_BYTES += entry_bytes
        _DEFERRED_WGRAD_HITS[f"enqueued_{kind}"] += 1
        if not _DEFERRED_WGRAD_CALLBACK_QUEUED:
            _DEFERRED_WGRAD_CALLBACK_QUEUED = True
            need_callback = True
    if need_callback:
        with contextlib.suppress(RuntimeError):
            # Outside an active autograd engine task: the enclosing scope's finally block flushes safely.
            torch.autograd.Variable._execution_engine.queue_callback(flush_deferred_expert_wgrads)


def _maybe_flush_deferred_wgrad_window(*, layer_key: int | None, n_tokens: int) -> int:
    """Auto-flush queued deferred expert wgrads post-combine on a 100% rank-uniform layer cadence (no collectives).

    - ``<= 4096`` tokens (1k, 2k, 4k): ``0`` mid-backward flushes (all 23 layers held to end-of-backward).
    - ``4097..16384`` tokens (8k, 16k): flush every 6 layers.
    - ``> 16384`` tokens (32k, 49k): flush every 3 layers (``window_layers=3``, ``rank > 0 and rank % 3 == 0``),
      holding at most 3 layers per flush while keeping ``rank == 0`` (Layer 0) queued for tail FSDP2/DP overlap.
    """
    if _DEFERRED_WGRAD_QUEUED_BYTES <= 0 or layer_key is None:
        return 0
    if os.environ.get("HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW") is not None:
        window_layers = env_non_negative_int("HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW", 0)
    elif n_tokens <= 4096:
        window_layers = env_non_negative_int("HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_SMALL", 0)
    elif n_tokens <= 16384:
        window_layers = env_non_negative_int("HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_MID", 6)
    else:
        window_layers = env_non_negative_int("HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_LARGE", 3)
    if window_layers <= 0:
        return 0
    with _DEFERRED_WGRAD_LOCK:
        rank = _DEFERRED_WGRAD_LAYER_ORDER.get(layer_key)
    if rank is None or rank <= 0 or (rank % window_layers) != 0:
        return 0
    flushed = flush_deferred_expert_wgrads(launch_dp=False)
    if flushed > 0:
        _DEFERRED_WGRAD_HITS["window_flushes"] += 1
    return flushed


nemotron_deferred_wgrad_scope = deferred_expert_wgrad_scope
register_deferred_expert_wgrad_flusher(flush_deferred_expert_wgrads)


def moe_place_fast_scatter_enabled() -> bool:
    """Skip the two inverse/row-sort passes in ``_place_kernel`` via direct unsorted scatter into ``dest``/``inv_map``."""
    return env_flag("HALO_MOE_PLACE_FAST_SCATTER", True)


def nemotron_fused_relu2_fwd_bwd_enabled() -> bool:
    """Fuse ``_relu2_fwd`` + ``_relu2_bwd_and_router_wgrad`` into one pass over ``up_out`` in routed backward."""
    return env_flag("HALO_NEMOTRON_FUSED_RELU2_FWD_BWD", True)


def nemotron_save_relu2_small_enabled(n_tokens: int) -> bool:
    """Save ``act_out = relu2(up_out)`` across small-batch forwards (``<= 8192`` tokens) to skip recompute in backward."""
    return env_flag("HALO_NEMOTRON_SAVE_RELU2_SMALL", True) and n_tokens <= env_non_negative_int(
        "HALO_NEMOTRON_SAVE_RELU2_MAX_TOKENS", 8192
    )


@triton.jit(do_not_specialize=["n_rows"])
def _relu2_fwd_bwd_and_router_wgrad_kernel(
    up_ptr,
    ga_ptr,
    w_ptr,
    act_ptr,
    dx_ptr,
    gw_ptr,
    active_n_ptr,
    n_rows,
    width,
    stride_up,
    stride_ga,
    stride_act,
    stride_dx,
    COMPUTE_WGRAD: tl.constexpr,
    HAS_ACTIVE_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    ALIGNED8: tl.constexpr,
    INPLACE_DX: tl.constexpr = False,
):
    """Single-pass fused ``relu2`` forward + backward + algebraic router weight gradient over ``(up_out, grad_act, sw)``.

    Reads ``up_out`` once instead of twice (eliminating a full ``_relu2_fwd`` launch and HBM read). When ``INPLACE_DX``
    is True, writes ``grad_up_out`` in-place back into ``ga_ptr`` after consuming ``ga`` so peak HBM is unchanged.
    """
    if ALIGNED8:
        tl.assume(width % 8 == 0)
        tl.assume(stride_up % 8 == 0)
        tl.assume(stride_ga % 8 == 0)
        tl.assume(stride_act % 8 == 0)
        tl.assume(stride_dx % 8 == 0)
    if HAS_ACTIVE_N:
        limit = tl.minimum(tl.load(active_n_ptr).to(tl.int64), n_rows.to(tl.int64))
        row = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_M)
            if ALIGNED8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < width
            while row < limit:
                up_off = row * stride_up
                ga_off = row * stride_ga
                act_off = row * stride_act
                dx_off = row * stride_dx
                if ALIGNED8:
                    up_off = tl.multiple_of(up_off, 8)
                    ga_off = tl.multiple_of(ga_off, 8)
                    act_off = tl.multiple_of(act_off, 8)
                    dx_off = tl.multiple_of(dx_off, 8)
                u = tl.load(up_ptr + up_off + cols, mask=mask, other=0.0).to(tl.float32)
                ga = tl.load(ga_ptr + ga_off + cols, mask=mask, other=0.0).to(tl.float32)
                pos = u > 0.0
                a_cast = tl.where(pos, u * u, 0.0).to(act_ptr.dtype.element_ty)
                tl.store(act_ptr + act_off + cols, a_cast, mask=mask)
                if COMPUTE_WGRAD:
                    total = tl.sum(a_cast.to(tl.float32) * ga, axis=0)
                    w_j = tl.load(w_ptr + row).to(tl.float32)
                    gw = tl.where(tl.abs(w_j) > 1e-20, total / w_j, 0.0)
                    tl.store(gw_ptr + row, gw)
                dx = tl.where(pos, 2.0 * u * ga, 0.0)
                if INPLACE_DX:
                    tl.store(ga_ptr + ga_off + cols, dx, mask=mask)
                else:
                    tl.store(dx_ptr + dx_off + cols, dx, mask=mask)
                row += step
        else:
            while row < limit:
                up_off = row * stride_up
                ga_off = row * stride_ga
                act_off = row * stride_act
                dx_off = row * stride_dx
                if ALIGNED8:
                    up_off = tl.multiple_of(up_off, 8)
                    ga_off = tl.multiple_of(ga_off, 8)
                    act_off = tl.multiple_of(act_off, 8)
                    dx_off = tl.multiple_of(dx_off, 8)
                dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
                for col_start in range(0, width, BLOCK_M):
                    cols = col_start + tl.arange(0, BLOCK_M)
                    if ALIGNED8:
                        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                    mask = cols < width
                    u = tl.load(up_ptr + up_off + cols, mask=mask, other=0.0).to(tl.float32)
                    ga = tl.load(ga_ptr + ga_off + cols, mask=mask, other=0.0).to(tl.float32)
                    pos = u > 0.0
                    a_cast = tl.where(pos, u * u, 0.0).to(act_ptr.dtype.element_ty)
                    tl.store(act_ptr + act_off + cols, a_cast, mask=mask)
                    if COMPUTE_WGRAD:
                        dot += a_cast.to(tl.float32) * ga
                    dx = tl.where(pos, 2.0 * u * ga, 0.0)
                    if INPLACE_DX:
                        tl.store(ga_ptr + ga_off + cols, dx, mask=mask)
                    else:
                        tl.store(dx_ptr + dx_off + cols, dx, mask=mask)
                if COMPUTE_WGRAD:
                    total = tl.sum(dot, axis=0)
                    w_j = tl.load(w_ptr + row).to(tl.float32)
                    gw = tl.where(tl.abs(w_j) > 1e-20, total / w_j, 0.0)
                    tl.store(gw_ptr + row, gw)
                row += step
        return
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    up_off = row * stride_up
    ga_off = row * stride_ga
    act_off = row * stride_act
    dx_off = row * stride_dx
    if ALIGNED8:
        up_off = tl.multiple_of(up_off, 8)
        ga_off = tl.multiple_of(ga_off, 8)
        act_off = tl.multiple_of(act_off, 8)
        dx_off = tl.multiple_of(dx_off, 8)
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_M)
        if ALIGNED8:
            cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
        mask = cols < width
        u = tl.load(up_ptr + up_off + cols, mask=mask, other=0.0).to(tl.float32)
        ga = tl.load(ga_ptr + ga_off + cols, mask=mask, other=0.0).to(tl.float32)
        pos = u > 0.0
        a_cast = tl.where(pos, u * u, 0.0).to(act_ptr.dtype.element_ty)
        tl.store(act_ptr + act_off + cols, a_cast, mask=mask)
        if COMPUTE_WGRAD:
            total = tl.sum(a_cast.to(tl.float32) * ga, axis=0)
            w_j = tl.load(w_ptr + row).to(tl.float32)
            gw = tl.where(tl.abs(w_j) > 1e-20, total / w_j, 0.0)
            tl.store(gw_ptr + row, gw)
        dx = tl.where(pos, 2.0 * u * ga, 0.0)
        if INPLACE_DX:
            tl.store(ga_ptr + ga_off + cols, dx, mask=mask)
        else:
            tl.store(dx_ptr + dx_off + cols, dx, mask=mask)
    else:
        dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for col_start in range(0, width, BLOCK_M):
            cols = col_start + tl.arange(0, BLOCK_M)
            if ALIGNED8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < width
            u = tl.load(up_ptr + up_off + cols, mask=mask, other=0.0).to(tl.float32)
            ga = tl.load(ga_ptr + ga_off + cols, mask=mask, other=0.0).to(tl.float32)
            pos = u > 0.0
            a_cast = tl.where(pos, u * u, 0.0).to(act_ptr.dtype.element_ty)
            tl.store(act_ptr + act_off + cols, a_cast, mask=mask)
            if COMPUTE_WGRAD:
                dot += a_cast.to(tl.float32) * ga
            dx = tl.where(pos, 2.0 * u * ga, 0.0)
            if INPLACE_DX:
                tl.store(ga_ptr + ga_off + cols, dx, mask=mask)
            else:
                tl.store(dx_ptr + dx_off + cols, dx, mask=mask)
        if COMPUTE_WGRAD:
            total = tl.sum(dot, axis=0)
            w_j = tl.load(w_ptr + row).to(tl.float32)
            gw = tl.where(tl.abs(w_j) > 1e-20, total / w_j, 0.0)
            tl.store(gw_ptr + row, gw)


def _overlap_event(evt: Any) -> Any:
    """Normalize DeepEP ``EventOverlap`` (callable returning a context manager) or plain context-manager mocks."""
    return evt(release_handle=True) if callable(evt) else evt


def _resolve_topk_idx_dtype(backend: Any, experts: torch.Tensor) -> torch.dtype:
    if getattr(backend, "_is_legacy_v1", False):
        return deep_ep().topk_idx_t
    return experts.dtype


def _cpu_counting_sort_forward(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    *,
    allow_nonlocal: bool,
    out_weight_dtype: torch.dtype,
    return_active_rows: bool = False,
    sorted_inv_map: bool = True,
):
    n_rows, top_k = experts.shape
    fixed_cap = counts is None and allow_nonlocal
    exp_flat = experts.reshape(-1).tolist()
    w_flat = weights.reshape(-1).tolist()
    buckets: list[list[tuple[int, int, float]]] = [[] for _ in range(num_local_experts)]
    for flat_i, eid in enumerate(exp_flat):
        if 0 <= eid < num_local_experts:
            buckets[eid].append((flat_i // top_k, flat_i % top_k, float(w_flat[flat_i])))
    total_active = sum(len(b) for b in buckets)
    n_valid = n_rows * top_k if fixed_cap else total_active
    sorted_token_idx = torch.zeros(n_valid, dtype=torch.long)
    sorted_weights = torch.zeros(n_valid, dtype=out_weight_dtype)
    sorted_expert_ids = torch.zeros(n_valid, dtype=experts.dtype)
    inv_map = torch.full((n_rows, top_k), n_valid, dtype=torch.long)
    sort_dest = torch.full((n_rows * top_k,), -1, dtype=torch.int32)
    offs = torch.empty(num_local_experts, dtype=torch.int32)
    pos = 0
    for eid, items in enumerate(buckets):
        for row, k, wv in items:
            sorted_token_idx[pos] = row
            sorted_weights[pos] = wv
            sorted_expert_ids[pos] = eid
            inv_map[row, k] = pos
            sort_dest[row * top_k + k] = pos
            pos += 1
        offs[eid] = pos
    if sorted_inv_map:
        inv_map = inv_map.sort(dim=1).values
    if return_active_rows:
        active_rows = torch.tensor([n_rows], dtype=torch.int32)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, sort_dest, active_rows
    return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, sort_dest


def _cpu_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((a.shape[0], b.shape[2]), device=a.device, dtype=a.dtype)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            out[start:end] = torch.mm(a[start:end], b[e])
        start = end
    return out


def _cpu_grouped_mm_grads(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    grad_output: torch.Tensor,
    offs: torch.Tensor,
    needs_a: bool,
    needs_b: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    grad_a = torch.zeros_like(mat_a) if needs_a else None
    grad_b = torch.zeros_like(mat_b) if needs_b else None
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            go = grad_output[start:end]
            if grad_a is not None:
                grad_a[start:end] = torch.mm(go, mat_b[e].t())
            if grad_b is not None:
                grad_b[e] = torch.mm(mat_a[start:end].t(), go)
        start = end
    return grad_a, grad_b


def _routed_chunk_forward(
    recv_x: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    recv_counts: tuple[int, ...] | None,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    num_local_experts: int,
    output_dtype: torch.dtype,
    wire_padded_cols: int,
    *,
    save_act: bool = False,
) -> tuple[torch.Tensor, tuple[Any, ...]]:
    """Run local routed expert forward (sort -> permute -> grouped_mm up -> relu2 -> grouped_mm down -> unpermute)."""
    fixed_cap = recv_counts is None
    track_active_rows = fixed_cap and env_flag("HALO_MOE_ACTIVE_ROWS_SKIP", True)
    sorted_inv_map = not moe_place_fast_scatter_enabled()
    if recv_x.is_cuda:
        if track_active_rows:
            (
                sorted_token_idx,
                sorted_weights,
                _sorted_expert_ids,
                offs,
                inv_map,
                sort_dest,
                active_rows_ptr,
            ) = counting_sort_forward_cuda(
                recv_topk_idx,
                recv_topk_weights,
                num_local_experts,
                recv_counts,
                allow_nonlocal=True,
                zero_init_token_idx=False,
                out_weight_dtype=output_dtype,
                return_active_rows=True,
                sorted_inv_map=sorted_inv_map,
            )
        else:
            active_rows_ptr = None
            sorted_token_idx, sorted_weights, _sorted_expert_ids, offs, inv_map, sort_dest = counting_sort_forward_cuda(
                recv_topk_idx,
                recv_topk_weights,
                num_local_experts,
                recv_counts,
                allow_nonlocal=fixed_cap,
                zero_init_token_idx=False,
                out_weight_dtype=output_dtype,
                sorted_inv_map=sorted_inv_map,
            )
    elif track_active_rows:
        (
            sorted_token_idx,
            sorted_weights,
            _sorted_expert_ids,
            offs,
            inv_map,
            sort_dest,
            active_rows_ptr,
        ) = _cpu_counting_sort_forward(
            recv_topk_idx,
            recv_topk_weights,
            num_local_experts,
            recv_counts,
            allow_nonlocal=True,
            out_weight_dtype=output_dtype,
            return_active_rows=True,
            sorted_inv_map=sorted_inv_map,
        )
    else:
        active_rows_ptr = None
        sorted_token_idx, sorted_weights, _sorted_expert_ids, offs, inv_map, sort_dest = _cpu_counting_sort_forward(
            recv_topk_idx,
            recv_topk_weights,
            num_local_experts,
            recv_counts,
            allow_nonlocal=fixed_cap,
            out_weight_dtype=output_dtype,
            sorted_inv_map=sorted_inv_map,
        )
    offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
    active_n_ptr = offs_i32[-1:] if fixed_cap else None
    sorted_tokens = moe_permute.gather_permute_forward_cuda(recv_x, sorted_token_idx, active_n_ptr=active_n_ptr)

    st = sorted_tokens if sorted_tokens.dtype == output_dtype else sorted_tokens.to(output_dtype)
    up_w = up_proj if up_proj.dtype == output_dtype else up_proj.to(output_dtype)
    down_w = down_proj if down_proj.dtype == output_dtype else down_proj.to(output_dtype)
    sw = (
        sorted_weights
        if (sorted_weights.dtype == output_dtype and sorted_weights.is_contiguous())
        else sorted_weights.to(output_dtype).contiguous()
    )

    if st.is_cuda:
        up_out = F.grouped_mm(st, up_w, offs=offs_i32)
        act_out = _relu2_fwd(up_out, active_rows_ptr=active_n_ptr)
        expert_out = F.grouped_mm(act_out, down_w, offs=offs_i32)
    else:
        up_out = _cpu_grouped_mm(st, up_w, offs_i32)
        act_out = _relu2_fwd(up_out, active_rows_ptr=active_n_ptr)
        expert_out = _cpu_grouped_mm(act_out, down_w, offs_i32)
    saved_act = act_out if save_act else None
    del act_out
    exp_c = (
        expert_out
        if (expert_out.dtype == output_dtype and expert_out.is_contiguous())
        else expert_out.to(output_dtype).contiguous()
    )
    unperm = moe_permute.gather_reduce_rows(
        exp_c,
        inv_map,
        sw,
        wire_padded_cols=int(wire_padded_cols),
        active_rows_ptr=active_rows_ptr,
        sorted_inv_map=sorted_inv_map,
    )
    del expert_out, exp_c
    sti_c = sorted_token_idx if sorted_token_idx.is_contiguous() else sorted_token_idx.contiguous()
    return unperm, (
        sorted_tokens,
        up_out,
        saved_act,
        sw,
        sti_c,
        inv_map,
        sort_dest,
        offs_i32,
        active_rows_ptr,
        fixed_cap,
        sorted_inv_map,
    )


def _routed_chunk_backward(
    grad_unperm: torch.Tensor,
    sorted_tokens: torch.Tensor,
    up_out: torch.Tensor | None,
    sw: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    sort_dest: torch.Tensor,
    offs: torch.Tensor,
    active_rows_ptr: torch.Tensor | None,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    input_dtype: torch.dtype,
    output_dtype: torch.dtype,
    recv_weights_shape: torch.Size,
    top_k: int,
    wire_padded_cols: int,
    fixed_cap: bool,
    recompute_up: bool,
    needs_flat: bool,
    needs_weights: bool,
    needs_up: bool,
    needs_down: bool,
    defer_dw_up: bool = False,
    saved_a: torch.Tensor | None = None,
    sorted_inv_map: bool = True,
    defer_down_param: nn.Parameter | None = None,
    defer_up_param: nn.Parameter | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
]:
    """Run local routed expert backward for one chunk and return ``(grad_recv_x, grad_recv_w, grad_up, grad_down, defer_up_args)``."""
    needs_routed_up_stage = needs_flat or needs_up
    needs_routed_any = needs_routed_up_stage or needs_weights or needs_down
    hidden = grad_unperm.shape[-1]
    device = grad_unperm.device
    n_sorted = sorted_token_idx.shape[0]
    active_n_ptr = offs[-1:] if fixed_cap else None
    grad_up = None
    grad_down = None
    grad_recv_w = None
    defer_up_args = None

    if not needs_routed_any:
        grad_recv_x = torch.zeros((inv_map.shape[0], hidden), device=device, dtype=input_dtype)
        return grad_recv_x, None, None, None, None

    is_cuda = grad_unperm.is_cuda
    grad_unperm_w = grad_unperm if grad_unperm.dtype == output_dtype else grad_unperm.to(output_dtype)
    if grad_unperm_w.stride(-1) != 1:
        grad_unperm_w = grad_unperm_w.contiguous()

    if is_cuda:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        grad_expert = torch.empty((n_sorted, hidden), device=device, dtype=output_dtype)
        dummy_gw = torch.empty(0, device=device, dtype=torch.float32)
        if n_sorted > 0:
            has_active = active_n_ptr is not None
            act_arg = active_n_ptr if has_active else sorted_token_idx
            unperm_bwd_grid = (min(n_sorted, 2048),) if has_active else (n_sorted,)
            gu_stride = grad_unperm_w.stride(0)
            aligned8 = hidden % 8 == 0 and gu_stride % 8 == 0
            fast_launch(
                moe_permute._weighted_unpermute_bwd_v2_kernel,
                (
                    grad_unperm_w.dtype,
                    grad_expert.dtype,
                    sw.dtype,
                    sorted_token_idx.dtype,
                    dummy_gw.dtype,
                    act_arg.dtype,
                    has_active,
                    moe_permute._BLOCK_H,
                    aligned8,
                    int_spec_mask((hidden,)),
                    tensor_spec_mask(
                        (grad_unperm_w, grad_expert, sw, sorted_token_idx, grad_expert, dummy_gw, act_arg)
                    ),
                ),
                unperm_bwd_grid,
                (
                    grad_unperm_w,
                    grad_expert,
                    sw,
                    sorted_token_idx,
                    grad_expert,
                    dummy_gw,
                    act_arg,
                    hidden,
                    gu_stride,
                    0,
                ),
                {
                    "HAS_ACTIVE_N": has_active,
                    "BLOCK_H": moe_permute._BLOCK_H,
                    "ALIGNED8": aligned8,
                    "num_warps": 4,
                },
                dev_idx=dev_idx,
            )
    else:
        grad_expert = torch.zeros((n_sorted, hidden), device=device, dtype=output_dtype)
        if n_sorted > 0:
            active_n = int(offs[-1].item()) if (fixed_cap and offs.numel() > 0) else n_sorted
            if active_n > 0:
                grad_expert[:active_n] = (
                    grad_unperm_w[sorted_token_idx[:active_n]].float() * sw[:active_n].float().unsqueeze(-1)
                ).to(output_dtype)
    del grad_unperm_w

    st_c = sorted_tokens if sorted_tokens.dtype == output_dtype else sorted_tokens.to(output_dtype)
    up_w_c = up_proj if up_proj.dtype == output_dtype else up_proj.to(output_dtype)
    down_w_c = down_proj if down_proj.dtype == output_dtype else down_proj.to(output_dtype)
    if recompute_up:
        up_out = F.grouped_mm(st_c, up_w_c, offs=offs) if is_cuda else _cpu_grouped_mm(st_c, up_w_c, offs)

    needs_act_grad = needs_routed_up_stage or needs_weights
    use_fused_relu2_fwd_bwd = (
        saved_a is None and needs_down and needs_act_grad and nemotron_fused_relu2_fwd_bwd_enabled()
    )
    grad_up_out = None
    gw_f32 = None

    if use_fused_relu2_fwd_bwd:
        if is_cuda:
            grad_act, _ = grouped_mm_grads(up_out, down_w_c, grad_expert, offs, True, False)
            act_out = torch.empty_like(up_out)
            inplace_dx = (
                grad_act.dtype == up_out.dtype and grad_act.shape == up_out.shape and grad_act.is_contiguous()
            )
            grad_up_out = grad_act if inplace_dx else torch.empty_like(up_out)
            gw_f32 = (
                torch.empty((n_sorted,), device=up_out.device, dtype=torch.float32)
                if needs_weights
                else torch.empty(0, device=up_out.device, dtype=torch.float32)
            )
            if n_sorted > 0:
                width = up_out.shape[-1]
                has_active = active_n_ptr is not None
                act_arg = active_n_ptr if has_active else sorted_token_idx
                single_pass = width <= 2048
                block_m = max(16, triton.next_power_of_2(width)) if single_pass else 1024
                num_warps = 8 if single_pass and block_m >= 1024 else 4
                relu2_bwd_grid = (min(n_sorted, 2048),) if has_active else (n_sorted,)
                s_up = up_out.stride(0)
                s_ga = grad_act.stride(0)
                s_act = act_out.stride(0)
                s_dx = grad_up_out.stride(0)
                dx_arg = act_out if inplace_dx else grad_up_out
                aligned8_r = (
                    width % 8 == 0
                    and s_up % 8 == 0
                    and s_ga % 8 == 0
                    and s_act % 8 == 0
                    and s_dx % 8 == 0
                    and (up_out.data_ptr() & 15) == 0
                    and (grad_act.data_ptr() & 15) == 0
                    and (act_out.data_ptr() & 15) == 0
                    and (grad_up_out.data_ptr() & 15) == 0
                )
                fast_launch(
                    _relu2_fwd_bwd_and_router_wgrad_kernel,
                    (
                        up_out.dtype,
                        grad_act.dtype,
                        sw.dtype,
                        act_out.dtype,
                        dx_arg.dtype,
                        gw_f32.dtype,
                        act_arg.dtype,
                        bool(needs_weights),
                        has_active,
                        block_m,
                        single_pass,
                        aligned8_r,
                        inplace_dx,
                        num_warps,
                        int_spec_mask((width, s_up, s_ga, s_act, s_dx)),
                        tensor_spec_mask((up_out, grad_act, sw, act_out, dx_arg, gw_f32, act_arg)),
                    ),
                    relu2_bwd_grid,
                    (
                        up_out,
                        grad_act,
                        sw,
                        act_out,
                        dx_arg,
                        gw_f32,
                        act_arg,
                        n_sorted,
                        width,
                        s_up,
                        s_ga,
                        s_act,
                        s_dx,
                    ),
                    {
                        "COMPUTE_WGRAD": bool(needs_weights),
                        "HAS_ACTIVE_N": has_active,
                        "BLOCK_M": block_m,
                        "SINGLE_PASS": single_pass,
                        "ALIGNED8": aligned8_r,
                        "INPLACE_DX": inplace_dx,
                        "num_warps": num_warps,
                    },
                    dev_idx=dev_idx,
                )
        else:
            grad_act, _ = _cpu_grouped_mm_grads(up_out, down_w_c, grad_expert, offs, True, False)
            active_n = int(offs[-1].item()) if (fixed_cap and offs.numel() > 0) else n_sorted
            act_out = torch.zeros_like(up_out)
            grad_up_out = torch.zeros_like(up_out)
            gw_f32 = (
                torch.zeros((n_sorted,), device=up_out.device, dtype=torch.float32)
                if needs_weights
                else torch.empty(0, device=up_out.device, dtype=torch.float32)
            )
            if active_n > 0:
                u_f = up_out[:active_n].float()
                ga_f = grad_act[:active_n].float()
                pos = u_f > 0.0
                a_act_t = torch.where(pos, u_f * u_f, 0.0).to(output_dtype)
                act_out[:active_n] = a_act_t
                grad_up_out[:active_n] = torch.where(pos, 2.0 * u_f * ga_f, 0.0).to(up_out.dtype)
                if needs_weights:
                    total = (a_act_t.float() * ga_f).sum(dim=-1)
                    w_f = sw[:active_n].float()
                    gw_f32[:active_n] = torch.where(w_f.abs() > 1e-20, total / w_f, 0.0)
        _MEMOPT_HITS["fused_relu2_fwd_bwd"] = _MEMOPT_HITS.get("fused_relu2_fwd_bwd", 0) + 1
        del grad_act, up_out
        if (
            defer_down_param is not None
            and _can_defer_expert_param(defer_down_param)
            and _has_defer_hbm_headroom(
                grad_expert.device,
                act_out.numel() * act_out.element_size() + grad_expert.numel() * grad_expert.element_size(),
            )
        ):
            _enqueue_deferred_wgrad(defer_down_param, act_out, grad_expert, offs, output_dtype, kind="down")
            grad_down = None
        else:
            if is_cuda:
                _, grad_down = grouped_mm_grads(act_out, down_w_c, grad_expert, offs, False, True)
            else:
                _, grad_down = _cpu_grouped_mm_grads(act_out, down_w_c, grad_expert, offs, False, True)
        del act_out, grad_expert
    else:
        if saved_a is not None:
            act_out = saved_a if saved_a.dtype == output_dtype else saved_a.to(output_dtype)
            del saved_a
        elif needs_down or not nemotron_fused_relu2_fwd_bwd_enabled():
            act_out = _relu2_fwd(up_out, active_rows_ptr=active_n_ptr)
        else:
            # needs_down is False: grouped_mm_grads(..., True, False) does not read mat_a.
            act_out = up_out
        defer_down_now = (
            needs_down
            and defer_down_param is not None
            and _can_defer_expert_param(defer_down_param)
            and _has_defer_hbm_headroom(
                grad_expert.device,
                act_out.numel() * act_out.element_size() + grad_expert.numel() * grad_expert.element_size(),
            )
        )
        if is_cuda:
            grad_act, grad_down = grouped_mm_grads(
                act_out,
                down_w_c,
                grad_expert,
                offs,
                needs_act_grad,
                needs_down and not defer_down_now,
            )
        else:
            grad_act, grad_down = _cpu_grouped_mm_grads(
                act_out,
                down_w_c,
                grad_expert,
                offs,
                needs_act_grad,
                needs_down and not defer_down_now,
            )
        if defer_down_now:
            _enqueue_deferred_wgrad(defer_down_param, act_out, grad_expert, offs, output_dtype, kind="down")
            grad_down = None
        del act_out, grad_expert

        if needs_act_grad:
            if is_cuda:
                grad_up_out = torch.empty_like(up_out)
                gw_f32 = (
                    torch.empty((n_sorted,), device=up_out.device, dtype=torch.float32)
                    if needs_weights
                    else torch.empty(0, device=up_out.device, dtype=torch.float32)
                )
                if n_sorted > 0:
                    width = up_out.shape[-1]
                    has_active = active_n_ptr is not None
                    act_arg = active_n_ptr if has_active else sorted_token_idx
                    single_pass = width <= 2048
                    block_m = max(16, triton.next_power_of_2(width)) if single_pass else 1024
                    num_warps = 8 if single_pass and block_m >= 1024 else 4
                    relu2_bwd_grid = (min(n_sorted, 2048),) if has_active else (n_sorted,)
                    s_up = up_out.stride(0)
                    s_ga = grad_act.stride(0)
                    s_dx = grad_up_out.stride(0)
                    aligned8_r = width % 8 == 0 and s_up % 8 == 0 and s_ga % 8 == 0
                    fast_launch(
                        _relu2_bwd_and_router_wgrad_kernel,
                        (
                            up_out.dtype,
                            grad_act.dtype,
                            sw.dtype,
                            grad_up_out.dtype,
                            gw_f32.dtype,
                            act_arg.dtype,
                            bool(needs_weights),
                            has_active,
                            block_m,
                            single_pass,
                            aligned8_r,
                            num_warps,
                            int_spec_mask((width, s_up, s_ga, s_dx)),
                            tensor_spec_mask((up_out, grad_act, sw, grad_up_out, gw_f32, act_arg)),
                        ),
                        relu2_bwd_grid,
                        (
                            up_out,
                            grad_act,
                            sw,
                            grad_up_out,
                            gw_f32,
                            act_arg,
                            n_sorted,
                            width,
                            s_up,
                            s_ga,
                            s_dx,
                        ),
                        {
                            "COMPUTE_WGRAD": bool(needs_weights),
                            "HAS_ACTIVE_N": has_active,
                            "BLOCK_M": block_m,
                            "SINGLE_PASS": single_pass,
                            "ALIGNED8": aligned8_r,
                            "num_warps": num_warps,
                        },
                        dev_idx=dev_idx,
                    )
            else:
                active_n = int(offs[-1].item()) if (fixed_cap and offs.numel() > 0) else n_sorted
                grad_up_out = torch.zeros_like(up_out)
                gw_f32 = (
                    torch.zeros((n_sorted,), device=up_out.device, dtype=torch.float32)
                    if needs_weights
                    else torch.empty(0, device=up_out.device, dtype=torch.float32)
                )
                if active_n > 0:
                    u_f = up_out[:active_n].float()
                    ga_f = grad_act[:active_n].float()
                    pos = u_f > 0.0
                    grad_up_out[:active_n] = torch.where(pos, 2.0 * u_f * ga_f, 0.0).to(up_out.dtype)
                    if needs_weights:
                        a_act = torch.where(pos, (u_f * u_f).to(output_dtype).float(), 0.0)
                        total = (a_act * ga_f).sum(dim=-1)
                        w_f = sw[:active_n].float()
                        gw_f32[:active_n] = torch.where(w_f.abs() > 1e-20, total / w_f, 0.0)
            del grad_act, up_out
        else:
            del up_out

    grad_sorted = None
    if needs_act_grad:
        if needs_weights:
            if is_cuda:
                grad_recv_w_raw = counting_sort_backward_cuda(
                    gw_f32,
                    sort_dest,
                    recv_weights_shape,
                    active_rows_ptr=active_rows_ptr,
                    top_k=top_k,
                )
            else:
                grad_recv_w_raw = torch.zeros(recv_weights_shape, device=device, dtype=torch.float32)
                flat_dest = sort_dest.reshape(-1)
                valid_mask = flat_dest >= 0
                if valid_mask.any():
                    grad_recv_w_raw.reshape(-1)[valid_mask] = gw_f32[flat_dest[valid_mask].long()]
            grad_recv_w = (
                grad_recv_w_raw
                if (grad_recv_w_raw.dtype == torch.float32 and grad_recv_w_raw.is_contiguous())
                else grad_recv_w_raw.to(torch.float32).contiguous()
            )
        del gw_f32
        if needs_routed_up_stage:
            grad_up_out_c = grad_up_out if grad_up_out.dtype == output_dtype else grad_up_out.to(output_dtype)
            defer_up_cross_layer = (
                needs_up
                and defer_up_param is not None
                and _can_defer_expert_param(defer_up_param)
                and _has_defer_hbm_headroom(
                    st_c.device,
                    st_c.numel() * st_c.element_size() + grad_up_out_c.numel() * grad_up_out_c.element_size(),
                )
            )
            if defer_up_cross_layer:
                if needs_flat:
                    grad_sorted, _ = (
                        grouped_mm_grads(st_c, up_w_c, grad_up_out_c, offs, True, False)
                        if is_cuda
                        else _cpu_grouped_mm_grads(st_c, up_w_c, grad_up_out_c, offs, True, False)
                    )
                _enqueue_deferred_wgrad(defer_up_param, st_c, grad_up_out_c, offs, output_dtype, kind="up")
                grad_up = None
                del grad_up_out_c
            elif defer_dw_up and needs_up:
                if needs_flat:
                    grad_sorted, _ = (
                        grouped_mm_grads(st_c, up_w_c, grad_up_out_c, offs, True, False)
                        if is_cuda
                        else _cpu_grouped_mm_grads(st_c, up_w_c, grad_up_out_c, offs, True, False)
                    )
                defer_up_args = (st_c, up_w_c, grad_up_out_c)
            else:
                grad_sorted, grad_up = (
                    grouped_mm_grads(st_c, up_w_c, grad_up_out_c, offs, needs_flat, needs_up)
                    if is_cuda
                    else _cpu_grouped_mm_grads(st_c, up_w_c, grad_up_out_c, offs, needs_flat, needs_up)
                )
                del grad_up_out_c
        del grad_up_out

    if needs_flat and grad_sorted is not None:
        grad_recv_x = moe_permute.gather_reduce_rows(
            grad_sorted,
            inv_map,
            wire_padded_cols=wire_padded_cols,
            active_rows_ptr=active_rows_ptr,
            sorted_inv_map=sorted_inv_map,
        )
    else:
        grad_recv_x = torch.zeros((inv_map.shape[0], hidden), device=device, dtype=input_dtype)
    del grad_sorted
    return grad_recv_x, grad_recv_w, grad_up, grad_down, defer_up_args


def nemotron_async_moe_overlap_enabled() -> bool:
    """Zero-side-stream native DeepEP ``async_finish=True`` + ``SharedMLP`` dual-window overlap."""
    return env_flag("HALO_NEMOTRON_ASYNC_MOE_OVERLAP", True) and nemotron_memopt_ffn_enabled()


def get_nemotron_async_moe_overlap_hits() -> int:
    return _ASYNC_MOE_OVERLAP_HITS


def reset_nemotron_async_moe_overlap_hits() -> None:
    global _ASYNC_MOE_OVERLAP_HITS
    _ASYNC_MOE_OVERLAP_HITS = 0


def _is_replayable_shared_mlp(shared: nn.Module | None) -> bool:
    """True when ``shared`` is a plain bias-free two-linear ``relu2`` MLP (``NemotronHMLP``)."""
    if shared is None or not (hasattr(shared, "up_proj") and hasattr(shared, "down_proj")):
        return False
    if type(shared.up_proj) is not nn.Linear or type(shared.down_proj) is not nn.Linear:
        return False
    if shared.up_proj.bias is not None or shared.down_proj.bias is not None:
        return False
    act_fn = getattr(shared, "act_fn", None)
    uses_relu2 = getattr(shared, "_halo_uses_relu2", None)
    if uses_relu2 is None or getattr(shared, "_halo_latched_act_fn", None) is not act_fn:
        uses_relu2 = is_relu2_activation(act_fn)
        shared._halo_uses_relu2 = uses_relu2
        shared._halo_latched_act_fn = act_fn
    return bool(uses_relu2)


class _ReplayNemotronFFNAndUnpermute(torch.autograd.Function):
    """Recompute-pass replay of Nemotron-H's gateless routed FFN + weighted unpermute.

    Pass 1 (under reentrant checkpoint's ``no_grad``) already computed ``up_out``, ``expert_out``, and ``unpermuted``.
    Pass 2 returns ``cached_unpermuted`` with zero GPU kernels while preserving the exact backward (recomputing only
    the cheap elementwise ``fused_relu2`` activation during backward).
    """

    @staticmethod
    def forward(
        ctx,
        sorted_tokens: torch.Tensor,
        sorted_w: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs_i32: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        up_out: torch.Tensor,
        expert_out: torch.Tensor,
        cached_unpermuted: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.save_for_backward(
            sorted_tokens,
            sorted_w,
            up_proj,
            down_proj,
            offs_i32,
            sorted_token_idx,
            up_out,
            expert_out,
        )
        ctx.output_dtype = output_dtype
        return cached_unpermuted

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        sorted_tokens, sorted_w, up_proj, down_proj, offs_i32, sorted_token_idx, up_out, expert_out = ctx.saved_tensors
        weight_grad = ctx.needs_input_grad[1]
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights_f32 = torch.empty(n_sorted if weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            moe_permute._weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                expert_out if weight_grad else grad_expert,
                sorted_w,
                sorted_token_idx,
                grad_expert,
                grad_weights_f32,
                hidden,
                grad_out.stride(0),
                int(weight_grad),
                BLOCK_H=moe_permute._BLOCK_H,
            )
        grad_weights = grad_weights_f32.to(sorted_w.dtype) if weight_grad else None

        needs_up_stage = ctx.needs_input_grad[0] or ctx.needs_input_grad[2]
        grad_sorted_tokens = None
        grad_up = None
        grad_down = None
        if needs_up_stage or ctx.needs_input_grad[3]:
            with torch.enable_grad():
                u_req = up_out.detach().requires_grad_(True)
                a_req = fused_relu2(u_req)
            grad_act, grad_down = grouped_mm_grads(
                a_req.detach(),
                down_proj.to(ctx.output_dtype),
                grad_expert.to(ctx.output_dtype),
                offs_i32,
                needs_up_stage,
                ctx.needs_input_grad[3],
            )
            if needs_up_stage:
                (grad_up_out,) = torch.autograd.grad(a_req, u_req, grad_act)
                grad_sorted_tokens, grad_up = grouped_mm_grads(
                    sorted_tokens.to(ctx.output_dtype),
                    up_proj.to(ctx.output_dtype),
                    grad_up_out.to(ctx.output_dtype),
                    offs_i32,
                    ctx.needs_input_grad[0],
                    ctx.needs_input_grad[2],
                )

        if grad_sorted_tokens is not None and grad_sorted_tokens.dtype != sorted_tokens.dtype:
            grad_sorted_tokens = grad_sorted_tokens.to(sorted_tokens.dtype)
        if grad_up is not None and grad_up.dtype != up_proj.dtype:
            grad_up = grad_up.to(up_proj.dtype)
        if grad_down is not None and grad_down.dtype != down_proj.dtype:
            grad_down = grad_down.to(down_proj.dtype)

        return grad_sorted_tokens, grad_weights, grad_up, grad_down, None, None, None, None, None, None


class _ReplayNemotronSharedMLP(torch.autograd.Function):
    """Recompute-pass replay of Nemotron-H's gateless bias-free ``relu2`` shared MLP."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        cached_h: torch.Tensor,
        cached_y: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(hidden_states, up_weight, down_weight, cached_h)
        return cached_y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hidden_states, up_weight, down_weight, h = ctx.saved_tensors
        compute_dtype = h.dtype
        orig_shape = hidden_states.shape
        needs_x, needs_up_w, needs_down_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]

        grad_x = None
        grad_up_w = None
        grad_down_w = None

        if needs_x or needs_up_w or needs_down_w:
            grad_out_2d = grad_out.to(compute_dtype).reshape(-1, grad_out.shape[-1])
            h_2d = h.reshape(-1, h.shape[-1])
            with torch.enable_grad():
                h_req = h_2d.detach().requires_grad_(True)
                a_req = fused_relu2(h_req)
            if needs_down_w:
                grad_down_w = grad_out_2d.t().matmul(a_req.detach())
                if grad_down_w.dtype != down_weight.dtype:
                    grad_down_w = grad_down_w.to(down_weight.dtype)
            if needs_x or needs_up_w:
                grad_a = grad_out_2d.matmul(down_weight.to(compute_dtype))
                (grad_h,) = torch.autograd.grad(a_req, h_req, grad_a)
                grad_h = grad_h.to(compute_dtype)
                if needs_up_w:
                    x_2d = hidden_states.to(compute_dtype).reshape(-1, orig_shape[-1])
                    grad_up_w = grad_h.t().matmul(x_2d)
                    if grad_up_w.dtype != up_weight.dtype:
                        grad_up_w = grad_up_w.to(up_weight.dtype)
                if needs_x:
                    grad_x = grad_h.matmul(up_weight.to(compute_dtype)).view(orig_shape)
                    if grad_x.dtype != hidden_states.dtype:
                        grad_x = grad_x.to(hidden_states.dtype)

        return grad_x, grad_up_w, grad_down_w, None, None


class _NemotronAsyncMoERoutedAndShared(torch.autograd.Function):
    """Single-autograd-node routed EP MoE + SharedMLP with zero-side-stream DeepEP ``async_finish=True`` overlap.

    Launches DeepEP kernels FIRST on DeepEP's internal comm stream and overlaps SharedMLP compute on the current
    stream's remaining SMs across all NVLink windows:
    - Forward Window F1 (when ``dispatch_forward_async`` returns an event): ``dispatch_forward_async`` || ``SharedMLP up+relu2``
    - Forward Window F2: ``combine_forward_async`` || ``SharedMLP down`` (or full ``SharedMLP`` when dispatch is sync)
    - Backward Window B1: ``combine_backward_async`` || ``SharedMLP backward Part 1``
    - Backward Window B2: ``dispatch_backward_async`` || ``SharedMLP backward Part 2``
    """

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        shared_up_w: torch.Tensor,
        shared_down_w: torch.Tensor,
        backend: Any,
        num_local_experts: int,
        output_dtype: torch.dtype,
        wire_padded_cols: int,
        offload: bool,
        layer_key: int,
        recompute_up: bool,
        recompute_shared_h: bool,
        norm_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        flat_wire = _prepare_wire_input(flat, backend)
        topk_idx_dtype = _resolve_topk_idx_dtype(backend, experts)
        experts_c = (
            experts
            if (experts.dtype == topk_idx_dtype and experts.is_contiguous())
            else experts.contiguous().to(topk_idx_dtype)
        )
        weights_f32 = (
            weights
            if (weights.dtype == torch.float32 and weights.is_contiguous())
            else weights.to(dtype=torch.float32).contiguous()
        )

        disp_evt = None
        if env_flag("HALO_NEMOTRON_ASYNC_DISPATCH_OVERLAP", True) and hasattr(backend, "dispatch_forward_async"):
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, disp_evt = backend.dispatch_forward_async(
                flat_wire, experts_c, weights_f32
            )
        else:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = backend.dispatch_forward(
                flat_wire, experts_c, weights_f32
            )

        shared_h = None
        shared_a = None
        if disp_evt is not None:
            with _overlap_event(disp_evt):
                flat_c = flat if flat.dtype == output_dtype else flat.to(output_dtype)
                su_w = shared_up_w if shared_up_w.dtype == output_dtype else shared_up_w.to(output_dtype)
                shared_h = torch.mm(flat_c, su_w.t())
                del flat_c, su_w
                shared_a = _relu2_fwd(shared_h)
                if recompute_shared_h:
                    del shared_h
                    shared_h = None
            _MEMOPT_HITS["async_dispatch_overlap"] = _MEMOPT_HITS.get("async_dispatch_overlap", 0) + 1
        del flat_wire, experts_c, weights_f32

        fixed_cap_dispatch = recv_counts is None
        disable_save_act_fixed_cap = fixed_cap_dispatch and env_flag("HALO_NEMOTRON_FIXED_CAP_NO_SAVE_ACT", True)
        save_act = (
            (not offload)
            and (not recompute_up)
            and (not disable_save_act_fixed_cap)
            and nemotron_save_relu2_small_enabled(flat.shape[0])
        )
        (
            unperm,
            (
                sorted_tokens,
                up_out,
                saved_act,
                sw,
                sorted_token_idx,
                inv_map,
                sort_dest,
                offs_i32,
                active_rows_ptr,
                fixed_cap,
                sorted_inv_map,
            ),
        ) = _routed_chunk_forward(
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            recv_counts,
            up_proj,
            down_proj,
            num_local_experts,
            output_dtype,
            wire_padded_cols,
            save_act=save_act,
        )

        # Prepare combine inputs on current_stream BEFORE capturing the handoff event.
        unperm_wire = _prepare_wire_input(unperm, backend)
        combine_w_f32 = (
            recv_topk_weights
            if (recv_topk_weights.dtype == torch.float32 and recv_topk_weights.is_contiguous())
            else recv_topk_weights.to(dtype=torch.float32).contiguous()
        )
        recv_weights_shape = recv_topk_weights.shape
        save_recv_x = (
            (
                flat.shape[0] > env_non_negative_int("HALO_NEMOTRON_MOE_SAVE_RECV_X_MIN_TOKENS", 32768)
                or (fixed_cap and env_flag("HALO_NEMOTRON_FIXED_CAP_SAVE_RECV_X", True))
            )
            and env_flag("HALO_NEMOTRON_MOE_SAVE_RECV_X", True)
            and wire_padded_cols == 0
            and recv_x.is_contiguous()
            and recv_x.shape[0] * 10 < sorted_tokens.shape[0] * 8
        )
        if save_recv_x:
            saved_sorted_tokens: torch.Tensor | None = None
            saved_recv_x: torch.Tensor | None = recv_x
            del sorted_tokens
            _MEMOPT_HITS["moe_save_recv_x"] = _MEMOPT_HITS.get("moe_save_recv_x", 0) + 1
        else:
            saved_sorted_tokens = sorted_tokens
            saved_recv_x = None
            del recv_x
        del recv_topk_idx, recv_topk_weights
        routed_combined, combine_evt = backend.combine_forward_async(unperm_wire, combine_w_f32, handle)

        with _overlap_event(combine_evt):
            sd_w = shared_down_w if shared_down_w.dtype == output_dtype else shared_down_w.to(output_dtype)
            if shared_a is not None:
                shared_out = torch.mm(shared_a, sd_w.t())
                del shared_a
            else:
                flat_c = flat if flat.dtype == output_dtype else flat.to(output_dtype)
                su_w = shared_up_w if shared_up_w.dtype == output_dtype else shared_up_w.to(output_dtype)
                shared_h = torch.mm(flat_c, su_w.t())
                del flat_c, su_w
                shared_a_tmp = _relu2_fwd(shared_h)
                if recompute_shared_h:
                    del shared_h
                    shared_h = None
                shared_out = torch.mm(shared_a_tmp, sd_w.t())
                del shared_a_tmp

        # Keep unperm_wire / combine_w_f32 alive until combine_evt waited on current_stream above.
        del unperm_wire, unperm, combine_w_f32

        if routed_combined.dtype != output_dtype:
            routed_combined = routed_combined.to(output_dtype)
        routed_combined.add_(shared_out)
        del shared_out

        ctx.backend = backend
        ctx.handle = handle
        ctx.input_dtype = flat.dtype
        ctx.weights_dtype = weights.dtype
        ctx.output_dtype = output_dtype
        ctx.recv_weights_shape = recv_weights_shape
        ctx.top_k = experts.shape[1]
        ctx.wire_padded_cols = int(wire_padded_cols)
        ctx.fixed_cap = bool(fixed_cap)
        ctx.sorted_inv_map = bool(sorted_inv_map)
        ctx.layer_key = layer_key
        _register_defer_wgrad_layer_forward(layer_key)
        ctx.n_local_tokens = int(flat.shape[0])
        rank_uniform_tokens = int(getattr(backend, "_last_max_per_rank", 0) or 0) if fixed_cap else 0
        ctx.defer_window_tokens = rank_uniform_tokens if rank_uniform_tokens > 0 else ctx.n_local_tokens
        ctx.flat_hidden = int(flat.shape[-1])
        ctx._up_param = up_proj if isinstance(up_proj, nn.Parameter) else None
        ctx._down_param = down_proj if isinstance(down_proj, nn.Parameter) else None

        if norm_ctx is not None and norm_ctx[0].numel() == flat.numel() and norm_ctx[0].dtype == flat.dtype:
            saved_flat: torch.Tensor | None = None
            saved_norm_res: torch.Tensor | None = norm_ctx[0]
            saved_norm_rstd: torch.Tensor | None = norm_ctx[1]
            saved_norm_w: torch.Tensor | None = norm_ctx[2]
            _MEMOPT_HITS["moe_recompute_flat"] = _MEMOPT_HITS.get("moe_recompute_flat", 0) + 1
        else:
            saved_flat = flat
            saved_norm_res = saved_norm_rstd = saved_norm_w = None

        if recompute_shared_h:
            if shared_h is not None:
                del shared_h
            saved_shared_h = None
            ctx.recompute_shared_h = True
            _MEMOPT_HITS["shared_mlp_recompute_h"] += 1
        else:
            saved_shared_h = shared_h
            ctx.recompute_shared_h = False

        if offload and up_out.is_cuda and up_out.numel() > 0:
            offload_handle = _offload_tensor_async(up_out, kind="ffn")
            del up_out
            saved_up_out = None
            saved_act = None
            ctx._offload_handle = offload_handle
            ctx.recompute_up = False
            _MEMOPT_HITS["ffn_offload"] += 1
        elif recompute_up:
            del up_out
            saved_up_out = None
            saved_act = None
            ctx._offload_handle = None
            ctx.recompute_up = True
            _MEMOPT_HITS["ffn_recompute_up"] += 1
        else:
            saved_up_out = up_out
            ctx._offload_handle = None
            ctx.recompute_up = False
            if saved_act is not None:
                _MEMOPT_HITS["save_relu2_small"] = _MEMOPT_HITS.get("save_relu2_small", 0) + 1

        ctx.save_for_backward(
            saved_flat,
            saved_sorted_tokens,
            saved_up_out,
            saved_act,
            sw,
            sorted_token_idx,
            inv_map,
            sort_dest,
            offs_i32,
            active_rows_ptr,
            up_proj,
            down_proj,
            shared_up_w,
            shared_down_w,
            saved_shared_h,
            saved_recv_x,
            saved_norm_res,
            saved_norm_rstd,
            saved_norm_w,
        )
        global _ASYNC_MOE_OVERLAP_HITS
        _ASYNC_MOE_OVERLAP_HITS += 1
        _MEMOPT_HITS["ffn_unpermute_fwd"] += 1
        _MEMOPT_HITS["ffn_fwd"] += 1
        _MEMOPT_HITS["shared_mlp_fwd"] += 1
        _pace_moe_launch_ahead(routed_combined.device)
        return routed_combined

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            flat,
            sorted_tokens,
            up_out,
            saved_act,
            sw,
            sorted_token_idx,
            inv_map,
            sort_dest,
            offs,
            active_rows_ptr,
            up_proj,
            down_proj,
            shared_up_w,
            shared_down_w,
            saved_shared_h,
            saved_recv_x,
            norm_res,
            norm_rstd,
            norm_w,
        ) = ctx.saved_tensors
        offload_handle = ctx._offload_handle
        ctx._offload_handle = None
        defer_up_param = getattr(ctx, "_up_param", None)
        defer_down_param = getattr(ctx, "_down_param", None)
        ctx._up_param = None
        ctx._down_param = None
        defer_window_tokens = int(getattr(ctx, "defer_window_tokens", ctx.n_local_tokens))
        allow_layer_defer = _should_defer_wgrad_layer(ctx.layer_key, defer_window_tokens)
        if not allow_layer_defer:
            defer_up_param = None
            defer_down_param = None

        needs_flat = ctx.needs_input_grad[0]
        needs_weights = ctx.needs_input_grad[2]
        needs_up = ctx.needs_input_grad[3]
        needs_down = ctx.needs_input_grad[4]
        needs_shared_up = ctx.needs_input_grad[5]
        needs_shared_down = ctx.needs_input_grad[6]
        needs_routed_up_stage = needs_flat or needs_up
        needs_routed_any = needs_routed_up_stage or needs_weights or needs_down
        needs_shared_any = needs_flat or needs_shared_up or needs_shared_down

        if offload_handle is not None:
            if needs_routed_any:
                up_out = _restore_offloaded_tensor(offload_handle, prefetch_hit_key="ffn_prefetch")
                _MEMOPT_HITS["ffn_reload"] += 1
            else:
                _pop_and_prefetch_prev(offload_handle.dev_idx, offload_handle, None)
                offload_handle.release()

        hidden = ctx.flat_hidden
        output_dtype = ctx.output_dtype
        grad_out_2d = grad_out.reshape(-1, hidden)
        grad_out_wire = _prepare_wire_input(grad_out_2d.to(ctx.input_dtype), ctx.backend)
        grad_out_c = grad_out_2d.to(output_dtype)
        su_w = shared_up_w.to(output_dtype)
        sd_w = shared_down_w.to(output_dtype)

        # Window B1: launch DeepEP combine_backward FIRST, overlap SharedMLP BWD Part 1 on current_stream.
        # defer_dw_up defaults to False because CUTLASS persistent-CTA grouped_mm (dW_up) contends with DeepEP
        # dispatch_backward in Window B2 while non-persistent cuBLAS SharedMLP Part 2 co-executes cleanly.
        defer_dw_up = env_flag("HALO_NEMOTRON_ASYNC_MOE_DEFER_DW_UP", False)
        grad_unperm, combine_bwd_evt = ctx.backend.combine_backward_async(grad_out_wire, ctx.handle)

        grad_shared_down_w = None
        grad_shared_up_w = None
        grad_flat_shared = None
        grad_a = None
        h_2d = None
        flat_c: torch.Tensor | None = None
        with _overlap_event(combine_bwd_evt):
            if needs_shared_any:
                if flat is None:
                    flat = launch_rmsnorm_apply_rstd(norm_res.reshape(-1, hidden), norm_w, norm_rstd)
                flat_c = flat if flat.dtype == output_dtype else flat.to(output_dtype)
                del flat
                if saved_shared_h is None and ctx.recompute_shared_h:
                    h_2d = torch.mm(flat_c, su_w.t())
                else:
                    h_2d = saved_shared_h.reshape(-1, su_w.shape[0])
                if needs_shared_down:
                    a_2d = _relu2_fwd(h_2d)
                    grad_shared_down_w = torch.mm(grad_out_c.t(), a_2d)
                    del a_2d
                if defer_dw_up:
                    if needs_flat or needs_shared_up:
                        grad_a = torch.mm(grad_out_c, sd_w)
                        grad_h = _relu2_bwd(h_2d, grad_a)
                        del grad_a, h_2d
                        grad_a = None
                        h_2d = None
                        if needs_shared_up:
                            grad_shared_up_w = torch.mm(grad_h.t(), flat_c)
                        if needs_flat:
                            grad_flat_shared = torch.mm(grad_h, su_w)
                        del grad_h
                    elif h_2d is not None:
                        del h_2d
                        h_2d = None
                elif (not ctx.recompute_shared_h) and (needs_flat or needs_shared_up):
                    grad_a = torch.mm(grad_out_c, sd_w)

        del grad_out_wire, norm_res, norm_rstd, norm_w
        if defer_dw_up:
            del grad_out_c
            if flat_c is not None:
                del flat_c
                flat_c = None

        if sorted_tokens is None and saved_recv_x is not None:
            if needs_routed_up_stage or ctx.recompute_up:
                active_n_ptr = offs[-1:] if ctx.fixed_cap else None
                sorted_tokens = moe_permute.gather_permute_forward_cuda(
                    saved_recv_x, sorted_token_idx, active_n_ptr=active_n_ptr
                )
            else:
                sorted_tokens = saved_recv_x
            del saved_recv_x

        grad_recv_x, grad_recv_w, grad_up, grad_down, defer_up_args = _routed_chunk_backward(
            grad_unperm,
            sorted_tokens,
            up_out,
            sw,
            sorted_token_idx,
            inv_map,
            sort_dest,
            offs,
            active_rows_ptr,
            up_proj,
            down_proj,
            input_dtype=ctx.input_dtype,
            output_dtype=output_dtype,
            recv_weights_shape=ctx.recv_weights_shape,
            top_k=ctx.top_k,
            wire_padded_cols=ctx.wire_padded_cols,
            fixed_cap=ctx.fixed_cap,
            recompute_up=ctx.recompute_up,
            needs_flat=needs_flat,
            needs_weights=needs_weights,
            needs_up=needs_up,
            needs_down=needs_down,
            defer_dw_up=defer_dw_up,
            saved_a=saved_act,
            sorted_inv_map=ctx.sorted_inv_map,
            defer_down_param=defer_down_param,
            defer_up_param=defer_up_param,
        )
        del grad_unperm, sorted_tokens, up_out, saved_act

        # Window B2: launch DeepEP dispatch_backward FIRST, overlap routed dW_up (or SharedMLP Part 2) on current_stream.
        grad_recv_x_wire = _prepare_wire_input(grad_recv_x.to(ctx.input_dtype), ctx.backend)
        grad_flat_routed, grad_weights, dispatch_bwd_evt = ctx.backend.dispatch_backward_async(
            grad_recv_x_wire, grad_recv_w, ctx.handle
        )

        with _overlap_event(dispatch_bwd_evt):
            if defer_up_args is not None:
                _, grad_up = (
                    grouped_mm_grads(defer_up_args[0], defer_up_args[1], defer_up_args[2], offs, False, True)
                    if defer_up_args[0].is_cuda
                    else _cpu_grouped_mm_grads(defer_up_args[0], defer_up_args[1], defer_up_args[2], offs, False, True)
                )
                defer_up_args = None
            if not defer_dw_up:
                if needs_flat or needs_shared_up:
                    if grad_a is None:
                        grad_a = torch.mm(grad_out_c, sd_w)
                    grad_h = _relu2_bwd(h_2d, grad_a)
                    del grad_a, h_2d
                    if needs_shared_up:
                        grad_shared_up_w = torch.mm(grad_h.t(), flat_c)
                    if needs_flat:
                        grad_flat_shared = torch.mm(grad_h, su_w)
                    del grad_h
                elif h_2d is not None:
                    del h_2d

        ctx.handle = None
        del grad_recv_x_wire, grad_recv_x, grad_recv_w, grad_out_2d
        if not defer_dw_up:
            del grad_out_c
            if flat_c is not None:
                del flat_c
        _maybe_flush_deferred_wgrad_window(layer_key=ctx.layer_key, n_tokens=defer_window_tokens)

        grad_flat = None
        if needs_flat:
            if grad_flat_routed.dtype != ctx.input_dtype:
                grad_flat_routed = grad_flat_routed.to(ctx.input_dtype)
            if grad_flat_shared is not None:
                grad_flat_routed.add_(
                    grad_flat_shared
                    if grad_flat_shared.dtype == ctx.input_dtype
                    else grad_flat_shared.to(ctx.input_dtype)
                )
            grad_flat = grad_flat_routed

        if grad_weights is not None and grad_weights.dtype != ctx.weights_dtype:
            grad_weights = grad_weights.to(ctx.weights_dtype)
        if grad_up is not None and grad_up.dtype != up_proj.dtype:
            grad_up = grad_up.to(up_proj.dtype)
        if grad_down is not None and grad_down.dtype != down_proj.dtype:
            grad_down = grad_down.to(down_proj.dtype)
        if grad_shared_up_w is not None and grad_shared_up_w.dtype != shared_up_w.dtype:
            grad_shared_up_w = grad_shared_up_w.to(shared_up_w.dtype)
        if grad_shared_down_w is not None and grad_shared_down_w.dtype != shared_down_w.dtype:
            grad_shared_down_w = grad_shared_down_w.to(shared_down_w.dtype)

        _pace_moe_launch_ahead(grad_out.device)
        return (
            grad_flat,
            None,
            grad_weights,
            grad_up,
            grad_down,
            grad_shared_up_w,
            grad_shared_down_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _NemotronDualChunkMoERoutedAndShared(torch.autograd.Function):
    """Dual-chunk A/B pipelined EP MoE + SharedMLP for large batches (``>=16k`` tokens).

    Splits tokens into Chunk A (``[:mid]``) and Chunk B (``[mid:]``) so only one DeepEP V1 comm op uses the shared
    buffer at a time while overlapping both forward combines and all four handle-based backward DeepEP ops:
    - Forward: ``dispatch(A)`` -> ``Routed(A)`` -> ``dispatch(B)`` -> (``combine_async(A)`` || ``Routed(B)``) ->
      (``combine_async(B)`` || ``SharedMLP(flat)``)
    - Backward: (``combine_bwd_async(A)`` || ``SharedMLP_bwd Part 1``) ->
      (``combine_bwd_async(B)`` || ``Routed_bwd(A)``) ->
      (``dispatch_bwd_async(A)`` || ``Routed_bwd(B)`` + grad accum) ->
      (``dispatch_bwd_async(B)`` || ``SharedMLP_bwd Part 2``)
    """

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        shared_up_w: torch.Tensor,
        shared_down_w: torch.Tensor,
        backend: Any,
        num_local_experts: int,
        output_dtype: torch.dtype,
        wire_padded_cols: int,
        layer_key: int,
        recompute_up: bool,
        recompute_shared_h: bool,
        norm_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        mid = flat.shape[0] // 2
        topk_idx_dtype = _resolve_topk_idx_dtype(backend, experts)

        # 1. Dispatch Chunk A
        flat_a_wire = _prepare_wire_input(flat[:mid], backend)
        exp_a = experts[:mid]
        exp_a_c = (
            exp_a
            if (exp_a.dtype == topk_idx_dtype and exp_a.is_contiguous())
            else exp_a.contiguous().to(topk_idx_dtype)
        )
        w_a = weights[:mid]
        w_a_f32 = w_a if (w_a.dtype == torch.float32 and w_a.is_contiguous()) else w_a.to(dtype=torch.float32).contiguous()
        recv_x_a, recv_ti_a, recv_tw_a, handle_a, recv_counts_a = backend.dispatch_forward(flat_a_wire, exp_a_c, w_a_f32)
        del flat_a_wire, exp_a_c, w_a_f32

        # 2. Routed experts Chunk A
        unperm_a, saved_a = _routed_chunk_forward(
            recv_x_a,
            recv_ti_a,
            recv_tw_a,
            recv_counts_a,
            up_proj,
            down_proj,
            num_local_experts,
            output_dtype,
            wire_padded_cols,
        )
        unperm_a_wire = _prepare_wire_input(unperm_a, backend)
        comb_w_a_f32 = (
            recv_tw_a
            if (recv_tw_a.dtype == torch.float32 and recv_tw_a.is_contiguous())
            else recv_tw_a.to(dtype=torch.float32).contiguous()
        )
        recv_weights_shape_a = recv_tw_a.shape
        del recv_x_a, recv_ti_a, recv_tw_a

        # 3. Dispatch Chunk B (V1 buffer idle before launching async combine A)
        flat_b_wire = _prepare_wire_input(flat[mid:], backend)
        exp_b = experts[mid:]
        exp_b_c = (
            exp_b
            if (exp_b.dtype == topk_idx_dtype and exp_b.is_contiguous())
            else exp_b.contiguous().to(topk_idx_dtype)
        )
        w_b = weights[mid:]
        w_b_f32 = w_b if (w_b.dtype == torch.float32 and w_b.is_contiguous()) else w_b.to(dtype=torch.float32).contiguous()
        recv_x_b, recv_ti_b, recv_tw_b, handle_b, recv_counts_b = backend.dispatch_forward(flat_b_wire, exp_b_c, w_b_f32)
        del flat_b_wire, exp_b_c, w_b_f32

        # 4-5. Combine Chunk A (async) || Routed experts Chunk B
        routed_a, comb_evt_a = backend.combine_forward_async(unperm_a_wire, comb_w_a_f32, handle_a)
        with _overlap_event(comb_evt_a):
            unperm_b, saved_b = _routed_chunk_forward(
                recv_x_b,
                recv_ti_b,
                recv_tw_b,
                recv_counts_b,
                up_proj,
                down_proj,
                num_local_experts,
                output_dtype,
                wire_padded_cols,
            )
        del unperm_a_wire, unperm_a, comb_w_a_f32

        unperm_b_wire = _prepare_wire_input(unperm_b, backend)
        comb_w_b_f32 = (
            recv_tw_b
            if (recv_tw_b.dtype == torch.float32 and recv_tw_b.is_contiguous())
            else recv_tw_b.to(dtype=torch.float32).contiguous()
        )
        recv_weights_shape_b = recv_tw_b.shape
        del recv_x_b, recv_ti_b, recv_tw_b

        # 6-7. Combine Chunk B (async) || Full SharedMLP(flat)
        routed_b, comb_evt_b = backend.combine_forward_async(unperm_b_wire, comb_w_b_f32, handle_b)
        with _overlap_event(comb_evt_b):
            flat_c = flat if flat.dtype == output_dtype else flat.to(output_dtype)
            su_w = shared_up_w if shared_up_w.dtype == output_dtype else shared_up_w.to(output_dtype)
            sd_w = shared_down_w if shared_down_w.dtype == output_dtype else shared_down_w.to(output_dtype)
            shared_h = torch.mm(flat_c, su_w.t())
            shared_a = _relu2_fwd(shared_h)
            shared_out = torch.mm(shared_a, sd_w.t())
            del shared_a
        del unperm_b_wire, unperm_b, comb_w_b_f32

        # 8. In-place accumulate routed chunks onto shared_out ([N, H]) to save a full [N, H] allocation.
        out = shared_out
        out[:mid].add_(routed_a if routed_a.dtype == output_dtype else routed_a.to(output_dtype))
        out[mid:].add_(routed_b if routed_b.dtype == output_dtype else routed_b.to(output_dtype))
        del routed_a, routed_b

        st_a, up_out_a, _saved_act_a, sw_a, sti_a, inv_a, dest_a, offs_a, act_rows_a, fixed_cap_a, sorted_inv_a = saved_a
        st_b, up_out_b, _saved_act_b, sw_b, sti_b, inv_b, dest_b, offs_b, act_rows_b, fixed_cap_b, sorted_inv_b = saved_b

        ctx.backend = backend
        ctx.handle_a = handle_a
        ctx.handle_b = handle_b
        ctx.mid = mid
        ctx.input_dtype = flat.dtype
        ctx.weights_dtype = weights.dtype
        ctx.output_dtype = output_dtype
        ctx.recv_weights_shape_a = recv_weights_shape_a
        ctx.recv_weights_shape_b = recv_weights_shape_b
        ctx.top_k = experts.shape[1]
        ctx.wire_padded_cols = int(wire_padded_cols)
        ctx.fixed_cap_a = bool(fixed_cap_a)
        ctx.fixed_cap_b = bool(fixed_cap_b)
        ctx.sorted_inv_map_a = bool(sorted_inv_a)
        ctx.sorted_inv_map_b = bool(sorted_inv_b)
        ctx.layer_key = layer_key

        if recompute_shared_h:
            del shared_h
            saved_shared_h = None
            ctx.recompute_shared_h = True
            _MEMOPT_HITS["shared_mlp_recompute_h"] += 1
        else:
            saved_shared_h = shared_h
            ctx.recompute_shared_h = False

        if recompute_up:
            del up_out_a, up_out_b
            saved_up_a = None
            saved_up_b = None
            ctx.recompute_up = True
            _MEMOPT_HITS["ffn_recompute_up"] += 1
        else:
            saved_up_a = up_out_a
            saved_up_b = up_out_b
            ctx.recompute_up = False

        ctx.save_for_backward(
            flat,
            up_proj,
            down_proj,
            shared_up_w,
            shared_down_w,
            saved_shared_h,
            st_a,
            saved_up_a,
            sw_a,
            sti_a,
            inv_a,
            dest_a,
            offs_a,
            act_rows_a,
            st_b,
            saved_up_b,
            sw_b,
            sti_b,
            inv_b,
            dest_b,
            offs_b,
            act_rows_b,
        )
        global _ASYNC_MOE_OVERLAP_HITS
        _ASYNC_MOE_OVERLAP_HITS += 1
        _MEMOPT_HITS["dual_chunk_moe_fwd"] = _MEMOPT_HITS.get("dual_chunk_moe_fwd", 0) + 1
        _MEMOPT_HITS["ffn_unpermute_fwd"] += 1
        _MEMOPT_HITS["ffn_fwd"] += 1
        _MEMOPT_HITS["shared_mlp_fwd"] += 1
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            flat,
            up_proj,
            down_proj,
            shared_up_w,
            shared_down_w,
            saved_shared_h,
            st_a,
            up_out_a,
            sw_a,
            sti_a,
            inv_a,
            dest_a,
            offs_a,
            act_rows_a,
            st_b,
            up_out_b,
            sw_b,
            sti_b,
            inv_b,
            dest_b,
            offs_b,
            act_rows_b,
        ) = ctx.saved_tensors

        needs_flat = ctx.needs_input_grad[0]
        needs_weights = ctx.needs_input_grad[2]
        needs_up = ctx.needs_input_grad[3]
        needs_down = ctx.needs_input_grad[4]
        needs_shared_up = ctx.needs_input_grad[5]
        needs_shared_down = ctx.needs_input_grad[6]
        needs_shared_any = needs_flat or needs_shared_up or needs_shared_down

        hidden = flat.shape[-1]
        mid = ctx.mid
        input_dtype = ctx.input_dtype
        output_dtype = ctx.output_dtype
        grad_out_2d = grad_out.reshape(-1, hidden)
        grad_out_a_wire = _prepare_wire_input(grad_out_2d[:mid].to(input_dtype), ctx.backend)
        grad_out_b_wire = _prepare_wire_input(grad_out_2d[mid:].to(input_dtype), ctx.backend)
        grad_out_c = grad_out_2d if grad_out_2d.dtype == output_dtype else grad_out_2d.to(output_dtype)
        flat_c = flat if flat.dtype == output_dtype else flat.to(output_dtype)
        su_w = shared_up_w if shared_up_w.dtype == output_dtype else shared_up_w.to(output_dtype)
        sd_w = shared_down_w if shared_down_w.dtype == output_dtype else shared_down_w.to(output_dtype)

        # Window 1: combine_backward_async(A) || SharedMLP BWD Part 1
        grad_unperm_a, cb_evt_a = ctx.backend.combine_backward_async(grad_out_a_wire, ctx.handle_a)
        grad_shared_down_w = None
        grad_shared_up_w = None
        grad_flat_shared = None
        grad_h = None
        with _overlap_event(cb_evt_a):
            if needs_shared_any:
                if saved_shared_h is None and ctx.recompute_shared_h:
                    h_2d = torch.mm(flat_c, su_w.t())
                else:
                    h_2d = saved_shared_h.reshape(-1, su_w.shape[0])
                if needs_shared_down:
                    a_2d = _relu2_fwd(h_2d)
                    grad_shared_down_w = torch.mm(grad_out_c.t(), a_2d)
                    del a_2d
                if needs_flat or needs_shared_up:
                    grad_a = torch.mm(grad_out_c, sd_w)
                    grad_h = _relu2_bwd(h_2d, grad_a)
                    del grad_a
                del h_2d
        del grad_out_a_wire, grad_out_c

        # Window 2: combine_backward_async(B) || Routed_bwd(A)
        grad_unperm_b, cb_evt_b = ctx.backend.combine_backward_async(grad_out_b_wire, ctx.handle_b)
        with _overlap_event(cb_evt_b):
            grad_recv_x_a, grad_recv_w_a, grad_up_a, grad_down_a, _ = _routed_chunk_backward(
                grad_unperm_a,
                st_a,
                up_out_a,
                sw_a,
                sti_a,
                inv_a,
                dest_a,
                offs_a,
                act_rows_a,
                up_proj,
                down_proj,
                input_dtype=input_dtype,
                output_dtype=output_dtype,
                recv_weights_shape=ctx.recv_weights_shape_a,
                top_k=ctx.top_k,
                wire_padded_cols=ctx.wire_padded_cols,
                fixed_cap=ctx.fixed_cap_a,
                recompute_up=ctx.recompute_up,
                needs_flat=needs_flat,
                needs_weights=needs_weights,
                needs_up=needs_up,
                needs_down=needs_down,
                defer_dw_up=False,
                sorted_inv_map=ctx.sorted_inv_map_a,
            )
            del grad_unperm_a, st_a, up_out_a, sw_a, sti_a, inv_a, dest_a, offs_a, act_rows_a
        del grad_out_b_wire

        # Window 3: dispatch_backward_async(A) || Routed_bwd(B) + accumulate expert weight grads
        grad_recv_x_a_wire = _prepare_wire_input(
            grad_recv_x_a if grad_recv_x_a.dtype == input_dtype else grad_recv_x_a.to(input_dtype),
            ctx.backend,
        )
        grad_flat_a, grad_w_a, db_evt_a = ctx.backend.dispatch_backward_async(
            grad_recv_x_a_wire, grad_recv_w_a, ctx.handle_a
        )
        with _overlap_event(db_evt_a):
            grad_recv_x_b, grad_recv_w_b, grad_up_b, grad_down_b, _ = _routed_chunk_backward(
                grad_unperm_b,
                st_b,
                up_out_b,
                sw_b,
                sti_b,
                inv_b,
                dest_b,
                offs_b,
                act_rows_b,
                up_proj,
                down_proj,
                input_dtype=input_dtype,
                output_dtype=output_dtype,
                recv_weights_shape=ctx.recv_weights_shape_b,
                top_k=ctx.top_k,
                wire_padded_cols=ctx.wire_padded_cols,
                fixed_cap=ctx.fixed_cap_b,
                recompute_up=ctx.recompute_up,
                needs_flat=needs_flat,
                needs_weights=needs_weights,
                needs_up=needs_up,
                needs_down=needs_down,
                defer_dw_up=False,
                sorted_inv_map=ctx.sorted_inv_map_b,
            )
            del grad_unperm_b, st_b, up_out_b, sw_b, sti_b, inv_b, dest_b, offs_b, act_rows_b
            if grad_up_a is not None and grad_up_b is not None:
                grad_up_a.add_(grad_up_b)
                del grad_up_b
            elif grad_up_b is not None:
                grad_up_a = grad_up_b
            if grad_down_a is not None and grad_down_b is not None:
                grad_down_a.add_(grad_down_b)
                del grad_down_b
            elif grad_down_b is not None:
                grad_down_a = grad_down_b
        ctx.handle_a = None
        del grad_recv_x_a_wire, grad_recv_x_a, grad_recv_w_a

        # Window 4: dispatch_backward_async(B) || SharedMLP BWD Part 2
        grad_recv_x_b_wire = _prepare_wire_input(
            grad_recv_x_b if grad_recv_x_b.dtype == input_dtype else grad_recv_x_b.to(input_dtype),
            ctx.backend,
        )
        grad_flat_b, grad_w_b, db_evt_b = ctx.backend.dispatch_backward_async(
            grad_recv_x_b_wire, grad_recv_w_b, ctx.handle_b
        )
        with _overlap_event(db_evt_b):
            if grad_h is not None:
                if needs_shared_up:
                    grad_shared_up_w = torch.mm(grad_h.t(), flat_c)
                if needs_flat:
                    grad_flat_shared = torch.mm(grad_h, su_w)
                del grad_h
        ctx.handle_b = None
        del grad_recv_x_b_wire, grad_recv_x_b, grad_recv_w_b, flat_c

        grad_flat = None
        if needs_flat:
            gf_a = grad_flat_a if grad_flat_a.dtype == input_dtype else grad_flat_a.to(input_dtype)
            gf_b = grad_flat_b if grad_flat_b.dtype == input_dtype else grad_flat_b.to(input_dtype)
            if grad_flat_shared is not None:
                if grad_flat_shared.dtype != input_dtype:
                    grad_flat_shared = grad_flat_shared.to(input_dtype)
                grad_flat_shared[:mid].add_(gf_a)
                grad_flat_shared[mid:].add_(gf_b)
                grad_flat = grad_flat_shared
            else:
                grad_flat = torch.cat((gf_a, gf_b), dim=0)
        del grad_flat_a, grad_flat_b

        grad_weights = None
        if needs_weights and grad_w_a is not None and grad_w_b is not None:
            grad_weights = torch.cat((grad_w_a, grad_w_b), dim=0)
            if grad_weights.dtype != ctx.weights_dtype:
                grad_weights = grad_weights.to(ctx.weights_dtype)

        grad_up = grad_up_a
        grad_down = grad_down_a
        if grad_up is not None and grad_up.dtype != up_proj.dtype:
            grad_up = grad_up.to(up_proj.dtype)
        if grad_down is not None and grad_down.dtype != down_proj.dtype:
            grad_down = grad_down.to(down_proj.dtype)
        if grad_shared_up_w is not None and grad_shared_up_w.dtype != shared_up_w.dtype:
            grad_shared_up_w = grad_shared_up_w.to(shared_up_w.dtype)
        if grad_shared_down_w is not None and grad_shared_down_w.dtype != shared_down_w.dtype:
            grad_shared_down_w = grad_shared_down_w.to(shared_down_w.dtype)

        _pace_moe_launch_ahead(grad_out.device)
        return (
            grad_flat,
            None,
            grad_weights,
            grad_up,
            grad_down,
            grad_shared_up_w,
            grad_shared_down_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _eplb_map_experts(layer: Any, experts: torch.Tensor) -> torch.Tensor:
    """Map logical routed expert IDs to physical EPLB slots when ``layer`` holds a non-identity permutation."""
    l2p = getattr(layer, "_eplb_l2p_dev", None)
    if not getattr(layer, "_eplb_is_identity", True) and l2p is not None:
        if l2p.device != experts.device:
            l2p = l2p.to(experts.device)
            layer._eplb_l2p_dev = l2p
        return l2p[experts.long()].to(experts.dtype) if experts.dtype != torch.int64 else l2p[experts]
    return experts


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True
    _supports_norm_recompute_flat = True
    _eplb_supported = True
    _eplb_is_identity: bool = True
    _eplb_physical_to_logical: list[int] | None = None
    _eplb_l2p_dev: torch.Tensor | None = None

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        self._latched_act_fn = self.act_fn
        self._uses_fused_relu2 = is_relu2_activation(self.act_fn)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())
        # Plain attributes (never registered buffers) so state_dict() keys stay invariant under EPLB.
        self._eplb_is_identity = True
        self._eplb_physical_to_logical = None
        self._eplb_l2p_dev = None

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        if (
            tokens.is_cuda
            and getattr(self, "_uses_fused_relu2", False)
            and self.act_fn is getattr(self, "_latched_act_fn", None)
            and fused_relu2_enabled()
        ):
            return fused_relu2(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), self.gate.weight.float())

    def _can_fuse_expert_load_counter(self, flat: torch.Tensor) -> bool:
        """True when ``_record_expert_load`` would accumulate unweighted counts and can fuse into the router kernel."""
        if not (
            env_flag("HALO_NEMOTRON_ROUTER_FUSED_BINCOUNT", True)
            and flat.is_cuda
            and self.training
            and getattr(self, BALANCING_BIASES_ATTR, None) is not None
            and counts_toward_expert_load()
        ):
            return False
        return resolve_expert_load_weights(flat[:, :1]) is None

    def _record_expert_load(self, indices: torch.Tensor) -> None:
        if getattr(self, "_eplb_skip_base_record_load", False):
            return
        if getattr(self, "_fused_load_recorded", False):
            self._fused_load_recorded = False
            return
        super()._record_expert_load(indices)

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        self._fused_load_recorded = False
        if (
            self.n_group == 1
            and self._forced_topk_indices is None
            and self._transient_balancing_bias(flat) is None
            and can_use_nemotron_router(flat, self.gate.weight, self.top_k)
        ):
            target = self._native_balancing_target()
            if target is None and self._native_balancing_attr and not self._native_slot_absence_is_legal():
                raise AttributeError(
                    f"{type(self).__name__} declares the balancing slot "
                    f"'{self._native_balancing_attr}' as the bias its own selection applies, but this "
                    f"instance carries no such tensor — the family renamed it upstream. Routing on would "
                    f"silently drop the pretrained correction bias. Fix the declaration, or override "
                    f"_native_slot_absence_is_legal() to answer True for the configuration that omits it."
                )
            bias = getattr(*target) if target is not None else None
            load_counter = None
            if self._can_fuse_expert_load_counter(flat):
                counter = getattr(self, "expert_load_counter", None)
                if counter is None or counter.device != flat.device or counter.dtype != torch.float32:
                    counter = torch.zeros(self.num_experts, dtype=torch.float32, device=flat.device)
                    self.expert_load_counter = counter
                load_counter = counter
            out = nemotron_fused_route(
                flat,
                self.gate.weight,
                bias,
                self.top_k,
                self.routed_scaling_factor,
                norm_topk_prob=self.norm_topk_prob,
                eps=self._TOPK_WEIGHT_NORM_EPS,
                load_counter=load_counter,
                norm_ctx=getattr(self, "_halo_norm_ctx", None),
            )
            if load_counter is not None:
                self._fused_load_recorded = True
            return out
        return super()._route_hidden_states(flat, **kwargs)

    def _sync_legacy_async_worst_tokens(self) -> None:
        backend = getattr(getattr(self, "dispatcher", None), "backend", None)
        if backend is not None and getattr(backend, "_is_legacy_v1", False):
            backend._enable_async_worst_tokens = bool(
                self.training and torch.is_grad_enabled() and self._can_memopt_ffn() and active_recompute_scope() is None
            )

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        self._pre_dispatch_tokens = hidden_states.numel() // hidden_states.shape[-1]
        self._sync_legacy_async_worst_tokens()
        return super().forward(hidden_states, **kwargs)

    def _can_scope_replay(self) -> bool:
        return (
            self.ep_size > 1
            and not self.ep_config.experts_fsdp_managed
            and self._use_grouped_mm
            and self._lowp is None
            and not self._expert_lora_attrs
            and getattr(self, "_uses_fused_relu2", False)
            and self.act_fn is getattr(self, "_latched_act_fn", None)
            and fused_relu2_enabled()
            and isinstance(self.fc1_latent_proj, nn.Identity)
            and isinstance(self.fc2_latent_proj, nn.Identity)
            and env_flag("HALO_NEMOTRON_MOE_SCOPE_REPLAY", True)
        )

    def _can_memopt_ffn(self) -> bool:
        return (
            self.ep_size >= 1
            and not self.ep_config.experts_fsdp_managed
            and self._use_grouped_mm
            and self._lowp is None
            and not self._expert_lora_attrs
            and getattr(self, "_uses_fused_relu2", False)
            and self.act_fn is getattr(self, "_latched_act_fn", None)
            and fused_relu2_enabled()
            and isinstance(self.fc1_latent_proj, nn.Identity)
            and isinstance(self.fc2_latent_proj, nn.Identity)
            and nemotron_memopt_ffn_enabled()
        )

    def _should_use_memopt_ffn(self) -> bool:
        return (
            getattr(self, "_pre_dispatch_tokens", 0) > env_non_negative_int("HALO_NEMOTRON_MEMOPT_MIN_TOKENS", 8192)
            and self._can_memopt_ffn()
        )

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        scope = active_recompute_scope()
        if scope is None:
            sync_free_cap = self.ep_size > 1 and recv_counts is None
            if (
                self.training
                and torch.is_grad_enabled()
                and tokens.is_cuda
                and self._can_memopt_ffn()
                and (self._should_use_memopt_ffn() or sync_free_cap)
            ):
                sorted_tokens, offs, sorted_token_idx, sorted_weights, _sorted_expert_ids, inv_map = (
                    self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
                )
                layer_key = id(self)
                n_tok = getattr(self, "_pre_dispatch_tokens", 0)
                offload = should_offload_layer(layer_key, n_tok)
                recompute_up = False if offload else should_recompute_up_layer(layer_key, n_tok)
                wire_padded_cols = self._wire_padded_cols(tokens.shape[-1])
                return nemotron_memopt_ffn_and_unpermute(
                    sorted_tokens,
                    sorted_weights,
                    self.up_proj,
                    self.down_proj,
                    offs.to(torch.int32),
                    sorted_token_idx,
                    inv_map,
                    output_dtype,
                    wire_padded_cols=wire_padded_cols,
                    offload=offload,
                    layer_key=layer_key,
                    recompute_up=recompute_up,
                    fixed_cap=sync_free_cap,
                )
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        if not scope.grad_enabled or not self._can_scope_replay():
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

        slot = scope.slot(self, "nemotron_moe_ffn")
        if not scope.is_recompute:
            allow = (
                tokens.is_cuda
                and not torch.is_grad_enabled()
                and getattr(self, "_pre_dispatch_tokens", 0)
                <= env_non_negative_int("HALO_NEMOTRON_SCOPE_REPLAY_MAX_TOKENS", 16384)
            )
            slot["replayed"] = allow
            if not allow:
                return super()._compute_experts_grouped(
                    tokens, experts, weights, output_dtype, recv_counts=recv_counts
                )
            sorted_tokens, offs, _sorted_token_idx, sorted_weights, _sorted_expert_ids, inv_map = (
                self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
            )
            offs_i32 = offs.to(torch.int32)
            with torch.amp.autocast("cuda", dtype=output_dtype):
                up_out = F.grouped_mm(sorted_tokens, self.up_proj.to(output_dtype), offs=offs_i32)
                act_out = fused_relu2(up_out)
                expert_out = F.grouped_mm(act_out, self.down_proj.to(output_dtype), offs=offs_i32)
            expert_out_c = expert_out.to(output_dtype).contiguous()
            sorted_w_dt = sorted_weights.to(output_dtype).contiguous()
            wire_padded_cols = self._wire_padded_cols(tokens.shape[-1])
            unpermuted = moe_permute.gather_reduce_rows(
                expert_out_c, inv_map, sorted_w_dt, wire_padded_cols=wire_padded_cols
            )
            slot.update(
                up_out=up_out.detach(),
                expert_out=expert_out_c.detach(),
                unpermuted=unpermuted.detach(),
            )
            return unpermuted

        if not slot.get("replayed", False):
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

        sorted_tokens, offs, sorted_token_idx, sorted_weights, _sorted_expert_ids, _inv_map = (
            self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
        )
        return _ReplayNemotronFFNAndUnpermute.apply(
            sorted_tokens,
            sorted_weights.to(output_dtype).contiguous(),
            self.up_proj,
            self.down_proj,
            offs.to(torch.int32),
            sorted_token_idx.contiguous(),
            slot["up_out"],
            slot["expert_out"],
            slot["unpermuted"],
            output_dtype,
        )

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        scope = active_recompute_scope()
        shared = getattr(self, self._shared_expert_attr, None)
        if scope is None:
            if (
                self.training
                and torch.is_grad_enabled()
                and hidden_states.is_cuda
                and self._should_use_memopt_ffn()
                and _is_replayable_shared_mlp(shared)
            ):
                prealloc_h = getattr(self, "_prealloc_shared_h", None)
                if prealloc_h is not None:
                    self._prealloc_shared_h = None
                recompute_h = should_recompute_shared_h_layer(id(self), getattr(self, "_pre_dispatch_tokens", 0))
                return nemotron_memopt_shared_mlp(
                    hidden_states,
                    shared.up_proj.weight,
                    shared.down_proj.weight,
                    offload=False,
                    layer_key=id(self),
                    h_out=None if recompute_h else prealloc_h,
                    recompute_h=recompute_h,
                )
            return super()._shared_expert_output(hidden_states)
        if not scope.grad_enabled or not self._can_scope_replay() or not _is_replayable_shared_mlp(shared):
            return super()._shared_expert_output(hidden_states)

        slot = scope.slot(self, "nemotron_shared_mlp")
        if not scope.is_recompute:
            allow = (
                hidden_states.is_cuda
                and not torch.is_grad_enabled()
                and getattr(self, "_pre_dispatch_tokens", 0)
                <= env_non_negative_int("HALO_NEMOTRON_SHARED_REPLAY_MAX_TOKENS", 49152)
            )
            slot["replayed"] = allow
            if not allow:
                return super()._shared_expert_output(hidden_states)
            h = F.linear(hidden_states, shared.up_proj.weight)
            a = fused_relu2(h)
            y = F.linear(a, shared.down_proj.weight)
            slot.update(h=h.detach(), y=y.detach())
            return y

        if not slot.get("replayed", False):
            return super()._shared_expert_output(hidden_states)

        return _ReplayNemotronSharedMLP.apply(
            hidden_states,
            shared.up_proj.weight,
            shared.down_proj.weight,
            slot["h"],
            slot["y"],
        )

    def _should_overlap_shared(self, flat: torch.Tensor) -> bool:
        if not flat.is_cuda:
            return False
        backend = getattr(getattr(self, "dispatcher", None), "backend", None)
        n_tok = getattr(self, "_pre_dispatch_tokens", 0)
        min_tokens = env_non_negative_int("HALO_NEMOTRON_SHARED_OVERLAP_MIN_TOKENS", 8192)
        max_tokens = env_non_negative_int("HALO_NEMOTRON_SHARED_OVERLAP_MAX_TOKENS", 65536)
        default_on = bool(getattr(backend, "_is_legacy_v1", False)) and min_tokens < n_tok <= max_tokens
        return env_flag("HALO_NEMOTRON_SHARED_OVERLAP", default_on)

    def _can_async_moe_overlap(self, flat: torch.Tensor, shared_mod: nn.Module | None) -> bool:
        backend = getattr(getattr(self, "dispatcher", None), "backend", None)
        return (
            shared_mod is not None
            and flat.is_cuda
            and self.training
            and torch.is_grad_enabled()
            and active_recompute_scope() is None
            and self.ep_size > 1
            and self.expert_tp_size == 1
            and not self._capture_routing
            and nemotron_async_moe_overlap_enabled()
            and self._can_memopt_ffn()
            and getattr(backend, "supports_async_overlap", False)
            and _is_replayable_shared_mlp(shared_mod)
        )

    def _dispatch_compute_combine_shared(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        orig_shape: torch.Size,
        shared_fn: Callable[[], torch.Tensor] | None,
    ) -> torch.Tensor:
        shared_mod = getattr(self, self._shared_expert_attr, None) if shared_fn is not None else None
        if shared_fn is not None and self._can_async_moe_overlap(flat, shared_mod):
            self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
            self._record_expert_load(experts)
            dispatch_experts = _eplb_map_experts(self, experts)
            flat = self._rank_uniform_dispatch_input(flat, weights)
            self.dispatcher._ensure_buffer(flat.shape[0], dispatch_experts.shape[1])
            layer_key = id(self)
            n_tok = getattr(self, "_pre_dispatch_tokens", flat.shape[0])
            offload = should_offload_layer(layer_key, n_tok)
            recompute_up = False if offload else should_recompute_up_layer(layer_key, n_tok)
            recompute_shared_h = should_recompute_shared_h_layer(layer_key, n_tok)
            wire_padded_cols = self._wire_padded_cols(flat.shape[-1])
            use_dual_chunk = (
                env_flag("HALO_NEMOTRON_MOE_DUAL_CHUNK", False)
                and getattr(self.dispatcher.backend, "_is_legacy_v1", False)
                and not offload
                and flat.shape[0] >= env_non_negative_int("HALO_NEMOTRON_MOE_DUAL_CHUNK_MIN_TOKENS", 16384)
                and flat.shape[0] >= 2
                and self.experts_per_rank > 0
            )
            if use_dual_chunk:
                out = _NemotronDualChunkMoERoutedAndShared.apply(
                    flat,
                    dispatch_experts,
                    weights,
                    self.up_proj,
                    self.down_proj,
                    shared_mod.up_proj.weight,
                    shared_mod.down_proj.weight,
                    self.dispatcher.backend,
                    self.experts_per_rank,
                    input_dtype,
                    wire_padded_cols,
                    layer_key,
                    recompute_up,
                    recompute_shared_h,
                )
            else:
                out = _NemotronAsyncMoERoutedAndShared.apply(
                    flat,
                    dispatch_experts,
                    weights,
                    self.up_proj,
                    self.down_proj,
                    shared_mod.up_proj.weight,
                    shared_mod.down_proj.weight,
                    self.dispatcher.backend,
                    self.experts_per_rank,
                    input_dtype,
                    wire_padded_cols,
                    offload,
                    layer_key,
                    recompute_up,
                    recompute_shared_h,
                    getattr(self, "_halo_norm_ctx", None),
                )
            return out.view(*orig_shape)

        if shared_fn is not None and self._should_overlap_shared(flat):
            idx = flat.device.index if flat.device.index is not None else torch.cuda.current_device()
            if idx not in _nemotron_shared_streams:
                _nemotron_shared_streams[idx] = torch.cuda.Stream(device=idx)
            side = _nemotron_shared_streams[idx]
            register_side_compute_stream(idx, side)
            current = torch.cuda.current_stream()

            # Pre-allocate persistent shared MLP activation on current_stream to prevent cross-stream
            # caching-allocator pool trapping at large batch sizes (skip when recompute_h drops h).
            shared_mod = getattr(self, self._shared_expert_attr, None)
            if (
                active_recompute_scope() is None
                and self.training
                and torch.is_grad_enabled()
                and self._should_use_memopt_ffn()
                and _is_replayable_shared_mlp(shared_mod)
                and not should_recompute_shared_h_layer(id(self), getattr(self, "_pre_dispatch_tokens", 0))
            ):
                h_buf = torch.empty(
                    (*orig_shape[:-1], shared_mod.up_proj.weight.shape[0]),
                    device=flat.device,
                    dtype=flat.dtype,
                )
                h_buf.record_stream(side)
                self._prealloc_shared_h = h_buf

            side.wait_stream(current)
            try:
                with torch.cuda.stream(side):
                    shared = shared_fn()
            finally:
                self._prealloc_shared_h = None
            routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
            current.wait_stream(side)
            shared.record_stream(current)
            return routed + shared
        return super()._dispatch_compute_combine_shared(flat, experts, weights, input_dtype, orig_shape, shared_fn)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        if not getattr(self, "_eplb_is_identity", True) and getattr(self, "_eplb_l2p_dev", None) is not None:
            # Record load and routing capture in logical expert space once before mapping to physical EPLB slots.
            self._record_expert_load(experts)
            if getattr(self, "_capture_routing", False):
                self._captured_routing_chunks.append(experts.detach().to(torch.int16))
            dispatch_experts = _eplb_map_experts(self, experts)
            prev_skip = getattr(self, "_eplb_skip_base_record_load", False)
            prev_capture = getattr(self, "_capture_routing", False)
            self._eplb_skip_base_record_load = True
            self._capture_routing = False
            try:
                routed = super()._dispatch_compute_combine(
                    self.fc1_latent_proj(flat), dispatch_experts, weights, input_dtype
                )
            finally:
                self._eplb_skip_base_record_load = prev_skip
                self._capture_routing = prev_capture
            return self.fc2_latent_proj(routed)
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
