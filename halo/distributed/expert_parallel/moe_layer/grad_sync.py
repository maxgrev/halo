"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. Expert
grads take no hook; their divide and cross-replica sum run once per optimizer step in the trainer's post-backward
sweep, which every rank enters."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad

# In-flight coalesced DP-average reductions: (work, flat_buf, params, post_divisor, dp_stream).
_PENDING_DP_GRAD_REDUCTIONS: list[tuple[Any, torch.Tensor, list[torch.nn.Parameter], int, Any]] = []
# Open multi-layer buckets waiting to hit ``ep_grad_sync_bucket_layers()`` or end-of-backward flush.
# Keyed by (id(group), divisor, fp32, device) -> [group, layer_count, params, param_ids].
_READY_BUCKETS: dict[tuple[int, int, bool, torch.device], list[Any]] = {}
# Layers with partially accumulated slots that did not yet launch (straggler safety net).
_PENDING_LAYERS: list[Any] = []
# Outer backward GraphTask id with an armed flush callback (spans reentrant checkpoint blocks).
_OUTER_FLUSH_TASK_ID: int | None = None
# Direct-backward flush callback guard when no outer checkpoint recompute armed one.
_FLUSH_CALLBACK_QUEUED: bool = False
# Registered side compute streams (e.g. shared-expert overlap) that must sync before bucketing replicated grads.
_SIDE_COMPUTE_STREAMS: dict[int, torch.cuda.Stream] = {}
# Dedicated high-priority streams for off-stream DP bucket pack + async all-reduce.
_DP_SYNC_STREAMS: dict[int, torch.cuda.Stream] = {}
# Process-global scope depth for cross-layer deferred EP-local expert wgrads (drains at end of backward).
# Must NOT be threading.local(): PyTorch's CUDA autograd engine executes Function.backward on its dedicated
# device worker thread, which would otherwise see depth == 0.
_DEFERRED_EXPERT_WGRAD_DEPTH: int = 0
_DEFERRED_EXPERT_WGRAD_FLUSHERS: list[Callable[[], int]] = []


def register_deferred_expert_wgrad_flusher(flusher: Callable[[], int]) -> None:
    """Register an EP family's deferred expert-wgrad flusher (idempotent)."""
    if flusher not in _DEFERRED_EXPERT_WGRAD_FLUSHERS:
        _DEFERRED_EXPERT_WGRAD_FLUSHERS.append(flusher)


def in_deferred_expert_wgrad_scope() -> bool:
    """True inside a trainer ``loss.backward()`` scope where EP-local ``param.grad`` accumulation is guaranteed."""
    return _DEFERRED_EXPERT_WGRAD_DEPTH > 0


def flush_all_deferred_expert_wgrads() -> int:
    """Flush every registered EP family's deferred expert-wgrad queue."""
    total = 0
    for flusher in _DEFERRED_EXPERT_WGRAD_FLUSHERS:
        total += flusher()
    return total


@contextlib.contextmanager
def deferred_expert_wgrad_scope():
    """Enable cross-layer deferred expert wgrad accumulation for ``loss.backward()`` and guarantee flush on exit."""
    global _DEFERRED_EXPERT_WGRAD_DEPTH
    _DEFERRED_EXPERT_WGRAD_DEPTH += 1
    try:
        yield
    finally:
        try:
            flush_all_deferred_expert_wgrads()
        finally:
            _DEFERRED_EXPERT_WGRAD_DEPTH = max(0, _DEFERRED_EXPERT_WGRAD_DEPTH - 1)


def _get_dp_sync_stream(dev_idx: int) -> torch.cuda.Stream:
    stream = _DP_SYNC_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx, priority=-1)
        _DP_SYNC_STREAMS[dev_idx] = stream
    return stream


def register_side_compute_stream(dev_idx: int, stream: torch.cuda.Stream) -> None:
    """Register a side compute stream whose replicated-param grads must be synchronized before DP all-reduce."""
    _SIDE_COMPUTE_STREAMS[dev_idx] = stream


def ep_async_dp_grad_sync_enabled() -> bool:
    """Coalesce each EP layer's DP-averaged router/replicated grads into one ``async_op=True`` all-reduce."""
    return True


def ep_grad_sync_bucket_layers() -> int:
    """Number of completed MoE layers to coalesce into one async DP-average all-reduce (1 = per-layer)."""
    return 8


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


def build_dp_average_grad_hook(ep_config: EPConfig) -> Callable[[torch.Tensor], None]:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce

    def router_grad_hook(param):
        if param.grad is not None and should_sync_gradients():
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)

    return router_grad_hook


_DEFAULT_BUILD_DP_AVERAGE_GRAD_HOOK = build_dp_average_grad_hook


def _scatter_reduced_buffer(
    work: Any,
    flat_buf: torch.Tensor,
    params: list[torch.nn.Parameter],
    divisor: int,
    dp_stream: Any = None,
) -> None:
    if work is not None:
        work.wait()
    if dp_stream is not None and flat_buf.is_cuda:
        cur_stream = torch.cuda.current_stream(flat_buf.device)
        if cur_stream != dp_stream:
            cur_stream.wait_stream(dp_stream)
            flat_buf.record_stream(cur_stream)
    if divisor != 1:
        flat_buf.mul_(1.0 / divisor)
    buf_dtype = flat_buf.dtype
    same_dtype_dst: list[torch.Tensor] = []
    same_dtype_src: list[torch.Tensor] = []
    bf16_entries: list[tuple[torch.Tensor, int, int]] = []
    offset = 0
    for param in params:
        grad = param.grad
        n = param.numel()
        if grad is not None:
            if grad.dtype == buf_dtype:
                same_dtype_dst.append(grad)
                same_dtype_src.append(flat_buf[offset : offset + n].view_as(grad))
            elif buf_dtype == torch.float32 and grad.dtype == torch.bfloat16:
                bf16_entries.append((grad, offset, n))
            else:
                grad.copy_(flat_buf[offset : offset + n].view_as(grad))
        offset += n
    if same_dtype_dst:
        if len(same_dtype_dst) == 1:
            same_dtype_dst[0].copy_(same_dtype_src[0])
        else:
            torch._foreach_copy_(same_dtype_dst, same_dtype_src)
    if bf16_entries:
        for grad, start, n in bf16_entries:
            grad.copy_(flat_buf[start : start + n].view_as(grad))


def _drain_completed_dp_grad_reductions() -> int:
    """Scatter any leading in-flight DP-average reductions whose async work has already completed, and opportunistically
    drain completed FSDP2 async reduce-scatter buffers to release HBM mid-backward."""
    from halo.distributed.grad_reduce import drain_registered_fsdp_async_rs  # noqa: PLC0415

    drain_registered_fsdp_async_rs()
    drained = 0
    while _PENDING_DP_GRAD_REDUCTIONS:
        work = _PENDING_DP_GRAD_REDUCTIONS[0][0]
        is_completed = getattr(work, "is_completed", None)
        if not (callable(is_completed) and is_completed()):
            break
        work, flat_buf, params, divisor, dp_stream = _PENDING_DP_GRAD_REDUCTIONS.pop(0)
        _scatter_reduced_buffer(work, flat_buf, params, divisor, dp_stream)
        drained += 1
    return drained


def _resolve_dp_reduce_op(divisor: int, group: Any, *, is_cuda: bool) -> tuple[Any, int]:
    """Use ``ReduceOp.AVG`` on CUDA when ``divisor == group.size()`` so NCCL fuses the divide and skips
    ``flat_buf.mul_(1 / divisor)``."""
    if divisor > 1 and is_cuda and group is not None and (True):
        size_fn = getattr(group, "size", None)
        if callable(size_fn) and size_fn() == divisor:
            return dist.ReduceOp.AVG, 1
    return dist.ReduceOp.SUM, divisor


def _pack_grads_into_flat(ready_params: list[torch.nn.Parameter], flat_buf: torch.Tensor) -> None:
    buf_dtype = flat_buf.dtype
    same_dst: list[torch.Tensor] = []
    same_src: list[torch.Tensor] = []
    offset = 0
    for p in ready_params:
        g = p.grad.detach().reshape(-1)
        n = g.numel()
        dst_slice = flat_buf[offset : offset + n]
        if g.dtype == buf_dtype:
            same_dst.append(dst_slice)
            same_src.append(g)
        else:
            dst_slice.copy_(g)
        offset += n
    if same_dst:
        if len(same_dst) == 1:
            same_dst[0].copy_(same_src[0])
        else:
            torch._foreach_copy_(same_dst, same_src)


def _launch_dp_grad_bucket(
    params: list[torch.nn.Parameter],
    *,
    divisor: int,
    group: Any,
    fp32: bool,
) -> None:
    _drain_completed_dp_grad_reductions()
    ready_params = [p for p in params if p.grad is not None]
    if not ready_params:
        return
    first_grad = ready_params[0].grad
    is_cuda = first_grad is not None and first_grad.is_cuda
    reduce_op, post_divisor = _resolve_dp_reduce_op(divisor, group, is_cuda=is_cuda)
    if is_cuda:
        dev = first_grad.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        side = _SIDE_COMPUTE_STREAMS.get(dev_idx)
        default = torch.cuda.default_stream(dev)
        cur = torch.cuda.current_stream(dev)
        if True:
            dp_stream = _get_dp_sync_stream(dev_idx)
            total_numel = sum(p.grad.numel() for p in ready_params)
            buf_dtype = torch.float32 if fp32 else first_grad.dtype
            # Allocate flat_buf on default_stream (never inside dp_stream) to prevent cross-stream allocator pools.
            with torch.cuda.stream(default):
                flat_buf = torch.empty((total_numel,), dtype=buf_dtype, device=dev)
                flat_buf.record_stream(dp_stream)
            dp_stream.wait_stream(default)
            if cur != default:
                dp_stream.wait_stream(cur)
            if side is not None and side != dp_stream:
                dp_stream.wait_stream(side)
            for p in ready_params:
                if p.grad is not None:
                    p.grad.record_stream(dp_stream)
            with torch.cuda.stream(dp_stream):
                _pack_grads_into_flat(ready_params, flat_buf)
                work = dist.all_reduce(flat_buf, op=reduce_op, group=group, async_op=True)
            _PENDING_DP_GRAD_REDUCTIONS.append((work, flat_buf, ready_params, post_divisor, dp_stream))
            return
        if side is not None:
            default.wait_stream(side)
            if cur != default:
                default.wait_stream(cur)
            with torch.cuda.stream(default):
                for p in ready_params:
                    if p.grad is not None:
                        p.grad.record_stream(default)
                flat_buf = torch.cat(
                    [(p.grad.detach().float() if fp32 else p.grad.detach()).reshape(-1) for p in ready_params]
                )
                work = dist.all_reduce(flat_buf, op=reduce_op, group=group, async_op=True)
            _PENDING_DP_GRAD_REDUCTIONS.append((work, flat_buf, ready_params, post_divisor, None))
            return
    flat_buf = torch.cat([(p.grad.detach().float() if fp32 else p.grad.detach()).reshape(-1) for p in ready_params])
    work = dist.all_reduce(flat_buf, op=reduce_op, group=group, async_op=True)
    _PENDING_DP_GRAD_REDUCTIONS.append((work, flat_buf, ready_params, post_divisor, None))


def _enqueue_completed_layer_params(
    params: list[torch.nn.Parameter],
    *,
    divisor: int,
    group: Any,
    fp32: bool,
) -> None:
    ready_params = [p for p in params if p.grad is not None]
    if not ready_params:
        return
    bucket_layers = ep_grad_sync_bucket_layers()
    if bucket_layers <= 1:
        _launch_dp_grad_bucket(ready_params, divisor=divisor, group=group, fp32=fp32)
        return
    key = (id(group), divisor, fp32, ready_params[0].grad.device)
    bucket = _READY_BUCKETS.get(key)
    new_ids = {id(p) for p in ready_params}
    if bucket is not None and not bucket[3].isdisjoint(new_ids):
        # Same parameter fired again (e.g. multi-segment recompute): flush the open bucket before re-queuing.
        _READY_BUCKETS.pop(key, None)
        _launch_dp_grad_bucket(bucket[2], divisor=divisor, group=bucket[0], fp32=fp32)
        bucket = None
    if bucket is None:
        bucket = [group, 0, [], set()]
        _READY_BUCKETS[key] = bucket
    bucket[1] += 1
    bucket[2].extend(ready_params)
    bucket[3].update(new_ids)
    if bucket[1] >= bucket_layers:
        _READY_BUCKETS.pop(key, None)
        _launch_dp_grad_bucket(bucket[2], divisor=divisor, group=bucket[0], fp32=fp32)


def _flush_ready_buckets() -> None:
    if not _READY_BUCKETS:
        return
    buckets = list(_READY_BUCKETS.items())
    _READY_BUCKETS.clear()
    for (_group_id, divisor, fp32, _device), (group, _layer_count, params, _param_ids) in buckets:
        _launch_dp_grad_bucket(params, divisor=divisor, group=group, fp32=fp32)


def launch_pending_dp_average_grads(
    ep_layers: Iterable[Any] | None = None,
    ep_config: EPConfig | None = None,
) -> int:
    """Non-blocking launch of any open DP-average buckets and partial-layer stragglers without waiting on in-flight
    works. Safe and idempotent; lets the final DP all-reduce overlap with FSDP2's end-of-backward reduce-scatter."""
    before = len(_PENDING_DP_GRAD_REDUCTIONS)
    candidates: list[Any] = list(_PENDING_LAYERS)
    _PENDING_LAYERS.clear()
    if ep_layers is not None:
        seen = {id(layer) for layer in candidates}
        for layer in ep_layers:
            if id(layer) not in seen and getattr(layer, "_dp_avg_ready_slots", None):
                candidates.append(layer)
                seen.add(id(layer))

    for layer in candidates:
        ready_slots = getattr(layer, "_dp_avg_ready_slots", None)
        if not ready_slots:
            continue
        trainable = getattr(layer, "_dp_avg_trainable_params", ())
        ready_params = [
            trainable[i] for i in sorted(ready_slots) if i < len(trainable) and trainable[i].grad is not None
        ]
        ready_slots.clear()
        if not ready_params:
            continue
        cfg = getattr(layer, "ep_config", ep_config)
        if cfg is None:
            continue
        _enqueue_completed_layer_params(
            ready_params,
            divisor=cfg.stage_world_size,
            group=cfg.dp_scope_group,
            fp32=cfg.fp32_grad_reduce,
        )

    _flush_ready_buckets()
    return len(_PENDING_DP_GRAD_REDUCTIONS) - before


def flush_pending_dp_average_grads(
    ep_layers: Iterable[Any] | None = None,
    ep_config: EPConfig | None = None,
) -> None:
    """Wait on all in-flight DP-average reductions, scale by ``1 / divisor``, and scatter back into
    ``param.grad``. Also flushes any open layer buckets and partial-layer stragglers whose slots did not all fire.
    Idempotent."""
    global _OUTER_FLUSH_TASK_ID, _FLUSH_CALLBACK_QUEUED
    try:
        launch_pending_dp_average_grads(ep_layers=ep_layers, ep_config=ep_config)

        if _PENDING_DP_GRAD_REDUCTIONS:
            pending = list(_PENDING_DP_GRAD_REDUCTIONS)
            _PENDING_DP_GRAD_REDUCTIONS.clear()
            for work, flat_buf, params, divisor, dp_stream in pending:
                _scatter_reduced_buffer(work, flat_buf, params, divisor, dp_stream)
    finally:
        _OUTER_FLUSH_TASK_ID = None
        _FLUSH_CALLBACK_QUEUED = False


def _flush_on_backward_end() -> None:
    flush_pending_dp_average_grads()


def _arm_outer_flush_callback() -> None:
    """Called from a layer's forward pre-hook. Under reentrant gradient checkpointing, recompute runs inside the
    outer backward GraphTask before the nested per-block ``autograd.backward``, so queuing the callback here lets
    every layer's async all-reduce overlap across all subsequent blocks until the outer backward completes."""
    global _OUTER_FLUSH_TASK_ID
    task_id = torch._C._current_graph_task_id()
    if task_id == -1:
        if not _PENDING_DP_GRAD_REDUCTIONS and not _PENDING_LAYERS and not _READY_BUCKETS:
            _OUTER_FLUSH_TASK_ID = None
        return
    if task_id != _OUTER_FLUSH_TASK_ID:
        _OUTER_FLUSH_TASK_ID = task_id
        torch.autograd.Variable._execution_engine.queue_callback(_flush_on_backward_end)


def _ensure_flush_callback_queued() -> None:
    """Queue a single end-of-backward flush when no outer checkpoint recompute callback is already armed."""
    global _FLUSH_CALLBACK_QUEUED
    if _OUTER_FLUSH_TASK_ID is not None or _FLUSH_CALLBACK_QUEUED:
        return
    _FLUSH_CALLBACK_QUEUED = True
    torch.autograd.Variable._execution_engine.queue_callback(_flush_on_backward_end)


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _grad_sync_hooks: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # Remove any prior handles so reattach_dp_average_grad_hooks() never double-syncs a shared/replicated param.
        for handle in self._grad_sync_hooks:
            handle.remove()
        self._grad_sync_hooks.clear()
        self._dp_avg_ready_slots: set[int] = set()
        self._dp_avg_trainable_params: list[torch.nn.Parameter] = []

        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0

        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        self._dp_avg_trainable_params = trainable
        if not trainable:
            return 0

        divisor, group, fp32 = (
            self.ep_config.stage_world_size,
            self.ep_config.dp_scope_group,
            self.ep_config.fp32_grad_reduce,
        )

        if hasattr(self, "register_forward_pre_hook"):
            self._grad_sync_hooks.append(
                self.register_forward_pre_hook(lambda _mod, _inputs: _arm_outer_flush_callback())
            )

        if (
            build_dp_average_grad_hook is not _DEFAULT_BUILD_DP_AVERAGE_GRAD_HOOK
            or not ep_async_dp_grad_sync_enabled()
        ):
            hook = build_dp_average_grad_hook(self.ep_config)
            for param in trainable:
                self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(hook))
            return len(trainable)

        for slot_idx, param in enumerate(trainable):

            def _make_hook(idx: int) -> Callable[[torch.Tensor], None]:
                def _dp_avg_hook(p: torch.Tensor) -> None:
                    if p.grad is None or not should_sync_gradients():
                        return
                    if not ep_async_dp_grad_sync_enabled() or len(trainable) == 0:
                        reduce_grad(p.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)
                        return
                    self._dp_avg_ready_slots.add(idx)
                    _ensure_flush_callback_queued()
                    if len(self._dp_avg_ready_slots) == len(trainable):
                        self._dp_avg_ready_slots.clear()
                        _enqueue_completed_layer_params(trainable, divisor=divisor, group=group, fp32=fp32)
                    elif not any(layer is self for layer in _PENDING_LAYERS):
                        _PENDING_LAYERS.append(self)

                return _dp_avg_hook

            self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(_make_hook(slot_idx)))
        return len(trainable)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()


def _ep_post_backward_flush_for_fsdp() -> None:
    launch_pending_dp_average_grads()
    flush_all_deferred_expert_wgrads()


from halo.distributed.grad_reduce import register_ep_post_backward_flusher as _reg_ep_flush  # noqa: E402

_reg_ep_flush(_ep_post_backward_flush_for_fsdp)
