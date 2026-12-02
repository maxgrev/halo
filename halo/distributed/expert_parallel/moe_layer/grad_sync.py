"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. Expert
grads take no hook; their divide and cross-replica sum run once per optimizer step in the trainer's post-backward
sweep, which every rank enters."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad
from halo.env import env_flag

# In-flight per-layer coalesced DP-average reductions: (work, flat_buf, params, divisor).
_PENDING_DP_GRAD_REDUCTIONS: list[tuple[Any, torch.Tensor, list[torch.nn.Parameter], int]] = []
# Layers with partially accumulated slots that did not yet launch (straggler safety net).
_PENDING_LAYERS: list[Any] = []
# Outer backward GraphTask id with an armed flush callback (spans reentrant checkpoint blocks).
_OUTER_FLUSH_TASK_ID: int | None = None
# Direct-backward flush callback guard when no outer checkpoint recompute armed one.
_FLUSH_CALLBACK_QUEUED: bool = False


def ep_async_dp_grad_sync_enabled() -> bool:
    """Coalesce each EP layer's DP-averaged router/replicated grads into one ``async_op=True`` all-reduce."""
    return env_flag("HALO_EP_ASYNC_DP_GRAD_SYNC", True)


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


def _scatter_reduced_buffer(
    work: Any, flat_buf: torch.Tensor, params: list[torch.nn.Parameter], divisor: int
) -> None:
    if work is not None:
        work.wait()
    if divisor != 1:
        flat_buf.mul_(1.0 / divisor)
    offset = 0
    for param in params:
        grad = param.grad
        n = param.numel()
        if grad is not None:
            grad.copy_(flat_buf[offset : offset + n].view_as(grad))
        offset += n


def flush_pending_dp_average_grads(
    ep_layers: Iterable[Any] | None = None,
    ep_config: EPConfig | None = None,
) -> None:
    """Wait on all in-flight per-layer DP-average reductions, scale by ``1 / divisor``, and scatter back into
    ``param.grad``. Also flushes any partial-layer stragglers whose slots did not all fire. Idempotent."""
    global _OUTER_FLUSH_TASK_ID, _FLUSH_CALLBACK_QUEUED
    try:
        if _PENDING_DP_GRAD_REDUCTIONS:
            pending = list(_PENDING_DP_GRAD_REDUCTIONS)
            _PENDING_DP_GRAD_REDUCTIONS.clear()
            for work, flat_buf, params, divisor in pending:
                _scatter_reduced_buffer(work, flat_buf, params, divisor)

        candidates: list[Any] = list(_PENDING_LAYERS)
        _PENDING_LAYERS.clear()
        if ep_layers is not None:
            seen = {id(layer) for layer in candidates}
            for layer in ep_layers:
                if id(layer) not in seen and getattr(layer, "_dp_avg_ready_slots", None):
                    candidates.append(layer)
                    seen.add(id(layer))

        stragglers: list[tuple[Any, torch.Tensor, list[torch.nn.Parameter], int]] = []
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
            divisor, group, fp32 = cfg.stage_world_size, cfg.dp_scope_group, cfg.fp32_grad_reduce
            flat_buf = torch.cat(
                [(p.grad.detach().float() if fp32 else p.grad.detach()).reshape(-1) for p in ready_params]
            )
            work = dist.all_reduce(flat_buf, op=dist.ReduceOp.SUM, group=group, async_op=True)
            stragglers.append((work, flat_buf, ready_params, divisor))
        for work, flat_buf, params, divisor in stragglers:
            _scatter_reduced_buffer(work, flat_buf, params, divisor)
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
        if not _PENDING_DP_GRAD_REDUCTIONS and not _PENDING_LAYERS:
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
                        flat_buf = torch.cat(
                            [(tp.grad.detach().float() if fp32 else tp.grad.detach()).reshape(-1) for tp in trainable]
                        )
                        work = dist.all_reduce(flat_buf, op=dist.ReduceOp.SUM, group=group, async_op=True)
                        _PENDING_DP_GRAD_REDUCTIONS.append((work, flat_buf, trainable, divisor))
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
