"""FSDP2 (``fully_shard``) data-parallel gradient sync for every torchrun mode, plus sharding-state helpers. A
multi-layer unit's hooks and :func:`complete_fsdp2_post_backward` drive FSDP2 internals of the installed torch."""

import contextlib
import functools
import logging
import threading
import weakref
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    _div_if_needed,
    _get_gradient_divide_factors,
    foreach_reduce_scatter_copy_in,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    DDPMeshInfo,
    FSDPMeshInfo,
    TrainingState,
    _cast_fp_tensor,
    _get_dim0_padded_size,
    _to_dtype_if_needed,
    compiled_autograd_enabled,
    is_bw,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.fsdp._fully_shard._fsdp_state import disable_if_config_true
from torch.distributed.tensor import DTensor
from torch.distributed.utils import _apply_to_tensors
from torch.profiler import record_function
from transformers.modeling_utils import PreTrainedModel

from halo.distributed.mesh import MeshDim, build_dp_mesh, mesh_dim_names
from halo.env import env_flag, env_int, env_non_negative_int
from halo.models.introspection.loops import module_calls
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.introspection.module_tree import (
    DECODER_LAYER_LIST_ATTRS,
    backbone_with_layers,
    decoder_layers,
    input_embedding_backbone,
)
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR, fp32_pinned_names
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.mtp.head import find_mtp_head
from halo.runtime.collectives import collective_side_stream, nccl_safe_broadcast
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_FSDP_POST_STEP_PREFETCH_HITS = 0
_FSDP_STATIC_AG_WRAPPED_PARAMS = 0
_FSDP_STATIC_AG_REUSE_SKIPS = 0
_FSDP_STATIC_AG_RELEASES = 0


def get_fsdp_static_all_gather_stats() -> dict[str, int]:
    """Return counters for FSDP2 persistent static all-gather buffer reuse."""
    return {
        "wrapped_params": _FSDP_STATIC_AG_WRAPPED_PARAMS,
        "reuse_skips": _FSDP_STATIC_AG_REUSE_SKIPS,
        "releases": _FSDP_STATIC_AG_RELEASES,
    }


def reset_fsdp_static_all_gather_stats() -> None:
    """Reset FSDP2 persistent static all-gather buffer counters."""
    global _FSDP_STATIC_AG_WRAPPED_PARAMS, _FSDP_STATIC_AG_REUSE_SKIPS, _FSDP_STATIC_AG_RELEASES
    _FSDP_STATIC_AG_WRAPPED_PARAMS = 0
    _FSDP_STATIC_AG_REUSE_SKIPS = 0
    _FSDP_STATIC_AG_RELEASES = 0


def _install_static_all_gather_buffers(group: FSDPParamGroup) -> int:
    """Keep per-param ``_all_gather_outputs`` storage resident across ``reshard()`` under ``SHARD_GRAD_OP``
    (``reshard_after_forward=False``) so every unsharded weight preserves its exact ``data_ptr()`` across steps
    (enabling CUDA-graph replay and eliminating per-step ``storage.resize_(0)/resize_(N)`` churn) with zero extra
    peak forward/backward HBM. Freed cleanly by :func:`release_fsdp2_static_all_gather_buffers` and
    :func:`reshard_fsdp2_modules`."""
    global _FSDP_STATIC_AG_WRAPPED_PARAMS
    if not env_flag("HALO_FSDP_STATIC_ALLGATHER_BUF", False):
        return 0
    if getattr(group, "post_forward_mesh_info", None) is not None:
        return 0
    fsdp_params = getattr(group, "fsdp_params", None)
    if not fsdp_params:
        return 0
    if any(getattr(p, "offload_to_cpu", False) for p in fsdp_params):
        return 0

    wrapped = 0
    for fsdp_param in fsdp_params:
        if getattr(fsdp_param, "_halo_orig_free_unsharded_param", None) is not None:
            fsdp_param._halo_static_ag_active = True
            continue
        orig_free = getattr(fsdp_param, "free_unsharded_param", None)
        if not callable(orig_free) or not hasattr(fsdp_param, "_all_gather_outputs"):
            continue
        fsdp_param._halo_orig_free_unsharded_param = orig_free
        fsdp_param._halo_static_ag_active = True

        def _make_static_free(param: Any, fallback: Any):
            def _static_free_unsharded_param() -> None:
                global _FSDP_STATIC_AG_REUSE_SKIPS
                if getattr(param, "_halo_static_ag_active", False) and not getattr(
                    param, "_unsharded_inner_tensors", None
                ):
                    _FSDP_STATIC_AG_REUSE_SKIPS += 1
                    return
                fallback()

            return _static_free_unsharded_param

        fsdp_param.free_unsharded_param = _make_static_free(fsdp_param, orig_free)
        wrapped += 1

    _FSDP_STATIC_AG_WRAPPED_PARAMS += wrapped
    return wrapped


def release_fsdp2_static_all_gather_buffers(model: nn.Module, *, keep_enabled: bool = True) -> int:
    """Free retained static ``_all_gather_outputs`` storages on every sharded FSDP2 param of ``model``.

    When ``keep_enabled=False``, also disables future static retention until re-installed.
    """
    global _FSDP_STATIC_AG_RELEASES
    released = 0
    for group in fsdp2_param_groups(model):
        group_is_unsharded = bool(getattr(group, "is_unsharded", False))
        for fsdp_param in getattr(group, "fsdp_params", ()):
            orig_free = getattr(fsdp_param, "_halo_orig_free_unsharded_param", None)
            if not callable(orig_free):
                continue
            prev_active = bool(getattr(fsdp_param, "_halo_static_ag_active", False))
            fsdp_param._halo_static_ag_active = False
            if not group_is_unsharded:
                orig_free()
                released += 1
            if keep_enabled and prev_active:
                fsdp_param._halo_static_ag_active = True
    _FSDP_STATIC_AG_RELEASES += released
    return released


def get_fsdp_post_step_prefetch_hits() -> int:
    """Count of FSDP2 groups prefetched right after ``optimizer.step()`` for the next training forward."""
    return _FSDP_POST_STEP_PREFETCH_HITS


def reset_fsdp_post_step_prefetch_hits() -> None:
    """Reset the post-step FSDP2 prefetch activation counter."""
    global _FSDP_POST_STEP_PREFETCH_HITS
    _FSDP_POST_STEP_PREFETCH_HITS = 0


_FSDP_PREFETCH_TAIL_TLS = threading.local()


@contextlib.contextmanager
def defer_fsdp2_prefetch_tail():
    """Capture FSDP2 prefetch groups after the first hop into a list so EP expert AdamW can launch without
    head-of-line blocking under ``CUDA_DEVICE_MAX_CONNECTIONS=1``."""
    deferred: list[Any] = []
    prev = getattr(_FSDP_PREFETCH_TAIL_TLS, "sink", None)
    _FSDP_PREFETCH_TAIL_TLS.sink = deferred
    try:
        yield deferred
    finally:
        _FSDP_PREFETCH_TAIL_TLS.sink = prev


def flush_deferred_fsdp2_prefetch_tail(
    deferred: Sequence[Any],
    *,
    ready_event: torch.cuda.Event | None = None,
) -> int:
    """Launch deferred FSDP2 forward-prefetch groups on FSDP2's own ``all_gather_copy_in_stream`` waiting only on
    ``ready_event`` (recorded after FSDP param updates) so they overlap EP expert AdamW without blocking it."""
    global _FSDP_POST_STEP_PREFETCH_HITS
    if not deferred:
        return 0
    flushed = 0
    waited_streams: set[int] = set()
    for group in deferred:
        if (
            getattr(group, "post_forward_mesh_info", None) is not None
            or getattr(group, "_training_state", None) != TrainingState.IDLE
            or getattr(group, "is_unsharded", True)
            or getattr(group, "_all_gather_result", None) is not None
        ):
            continue
        comm_ctx = getattr(group, "comm_ctx", None)
        copy_in_stream = getattr(comm_ctx, "all_gather_copy_in_stream", None)
        if copy_in_stream is not None and torch.cuda.is_available():
            if ready_event is not None and id(copy_in_stream) not in waited_streams:
                copy_in_stream.wait_event(ready_event)
                waited_streams.add(id(copy_in_stream))
            with torch.cuda.stream(copy_in_stream):
                FSDPParamGroup._prefetch_unshard(group, "forward")
        else:
            FSDPParamGroup._prefetch_unshard(group, "forward")
        flushed += 1
    _FSDP_POST_STEP_PREFETCH_HITS += flushed
    return flushed


def prefetch_fsdp2_root_for_next_step(model: nn.Module, *, max_hops: int | None = None) -> int:
    """Launch async forward ``AllGather`` for the FSDP2 root + forward-prefetch chain right after ``optimizer.step()``
    (or overlapped with EP expert AdamW) so weight unsharding overlaps remaining compute, step-boundary callbacks,
    metrics, and DataLoader latency under ZeRO-2."""
    global _FSDP_POST_STEP_PREFETCH_HITS
    if not env_flag("HALO_FSDP_POST_STEP_PREFETCH", True):
        return 0
    if not hasattr(model, "_get_fsdp_state"):
        return 0
    state = model._get_fsdp_state()
    if state is None:
        return 0
    candidates: list[Any] = []
    seen_ids: set[int] = set()
    root_group = getattr(state, "_fsdp_param_group", None)
    if root_group is not None:
        candidates.append(root_group)
        seen_ids.add(id(root_group))
    hops = env_non_negative_int("HALO_FSDP_POST_STEP_PREFETCH_HOPS", 2) if max_hops is None else max(0, int(max_hops))
    frontier: list[Any] = [state]
    visited_states: set[int] = {id(state)}
    for _ in range(hops):
        next_frontier: list[Any] = []
        for cur_state in frontier:
            for target_state in getattr(cur_state, "_states_to_forward_prefetch", ()) or ():
                if id(target_state) not in visited_states:
                    visited_states.add(id(target_state))
                    next_frontier.append(target_state)
                target_group = getattr(target_state, "_fsdp_param_group", None)
                if target_group is not None and id(target_group) not in seen_ids:
                    candidates.append(target_group)
                    seen_ids.add(id(target_group))
        if not next_frontier:
            break
        frontier = next_frontier

    eligible: list[Any] = []
    for group in candidates:
        if (
            getattr(group, "post_forward_mesh_info", None) is not None
            or getattr(group, "_training_state", None) != TrainingState.IDLE
            or getattr(group, "is_unsharded", True)
            or getattr(group, "_all_gather_result", None) is not None
        ):
            continue
        dev = getattr(group, "device", None)
        if dev is not None and getattr(dev, "type", None) != "cuda":
            continue
        eligible.append(group)

    tail_sink = getattr(_FSDP_PREFETCH_TAIL_TLS, "sink", None)
    if (
        tail_sink is not None
        and len(eligible) > 1
        and env_flag("HALO_FSDP_SPLIT_OVERLAPPED_PREFETCH", True)
    ):
        FSDPParamGroup._prefetch_unshard(eligible[0], "forward")
        _FSDP_POST_STEP_PREFETCH_HITS += 1
        tail_sink.extend(eligible[1:])
        return len(eligible)

    prefetched = 0
    for group in eligible:
        FSDPParamGroup._prefetch_unshard(group, "forward")
        prefetched += 1
    _FSDP_POST_STEP_PREFETCH_HITS += prefetched
    return prefetched

# Decoder layers per FSDP2 shard group under ZeRO-2; a group all-gathers and reduce-scatters once for all of them.
# ZeRO-2 keeps every layer gathered from forward to backward anyway; under ZeRO-3 FSDP2 holds the running group and its
# prefetch, so units would multiply the gathered window ZeRO-3 exists to bound. On CUDA, 16 layers per unit cuts
# AllGather/ReduceScatter/chunk_cat launches by 8x vs the 2-layer default with zero extra HBM under ZeRO-2.
LAYERS_PER_UNIT = 2
_CUDA_LAYERS_PER_UNIT = 16


class _ForwardOnlyPrefetchList(list):
    """Forward-prefetch target list that yields nothing during backward (reentrant ``__call__`` recompute).

    Without this guard, a reentrant checkpoint wrapping ``layer.__call__`` re-enters ``state._pre_forward`` during
    backward with ``_training_state == IDLE`` and would re-unshard an already-resharded later unit."""

    def __iter__(self):
        if is_bw():
            return iter(())
        return super().__iter__()


class IdentityParamSet:
    """id()-based membership: FSDP2's ``param not in ignored_params`` falls back to tensor ``__eq__``
    on a hash collision, which raises across shapes (EP's fused 3D experts vs 2D weights)."""

    def __init__(self, params=()):
        self._ids = {id(p) for p in params}

    def __contains__(self, item):
        return id(item) in self._ids

    def __bool__(self):
        return bool(self._ids)


def mixed_precision_policy(
    compute_dtype: torch.dtype, *, fp32_reduce: bool, cast_forward_inputs: bool
) -> MixedPrecisionPolicy:
    """FSDP2 policy computing in ``compute_dtype``, reducing in fp32 under ``fp32_reduce`` (a bf16 sum loses ~10^4x
    precision). ``fully_shard`` requires a non-None policy, so an fp32 run gets a no-op all-fp32 one."""
    return MixedPrecisionPolicy(
        param_dtype=compute_dtype,
        reduce_dtype=torch.float32 if fp32_reduce else compute_dtype,
        cast_forward_inputs=cast_forward_inputs,
    )


def _should_cast_forward_inputs(model: nn.Module) -> bool:
    """False when a layer class declares :data:`FP32_INTERLAYER_RESIDUAL_ATTR`: an fp32 tensor crosses its boundary,
    which one process keeps fp32. A bf16 cast would round it at every boundary, and under non-reentrant GC would save
    bf16 where the recompute keeps fp32, which torch rejects."""
    return not any(getattr(type(module), FP32_INTERLAYER_RESIDUAL_ATTR, False) for module in model.modules())


def _reject_unreachable_decoder_layers(model: nn.Module) -> None:
    """Raise when a generative decoder exposes no decoder-layer list, since the whole model would be one shard group,
    all-gathered for the entire forward. Layer-less shapes this wrap serves (a SentenceTransformer, a classification
    backbone, a PP stage) do not generate."""
    inner = base_transformers_model(model)
    if not (isinstance(inner, PreTrainedModel) and inner.can_generate()):
        return
    raise RuntimeError(
        f"FSDP2 found no decoder-layer list on {type(inner).__name__}: none of "
        f"{DECODER_LAYER_LIST_ATTRS} is reachable from it, so the whole model would be wrapped as one "
        f"shard group and all-gathered for the entire forward instead of per layer. Add this family's "
        f"spelling to DECODER_LAYER_LIST_ATTRS, which every layer-list consumer reads."
    )


def _warn_fp32_pins_cast_by_policy(model: nn.Module, mp_policy: MixedPrecisionPolicy) -> None:
    """Warn when the policy will compute fp32-pinned params in low precision: ``MixedPrecisionPolicy`` casts a whole
    group with no per-parameter dtype, where a single-GPU run keeps fp32."""
    if mp_policy.param_dtype in (None, torch.float32):
        return
    pinned = fp32_pinned_names(model)
    cast_params = [name for name, p in model.named_parameters() if p.dtype == torch.float32 and name in pinned]
    if not cast_params or not is_global_main_process():
        return
    pinned_modules = sorted({name.rsplit(".", 1)[0] for name in cast_params})
    logger.warning(
        f"  FSDP2 mixed precision (param_dtype={mp_policy.param_dtype}) will cast "
        f"{len(cast_params)} fp32-pinned parameter(s) — transformers "
        f"_keep_in_fp32_modules(_strict) on {type(model).__name__} — to {mp_policy.param_dtype} "
        f"for forward/backward compute (storage and optimizer state stay fp32; a single-GPU run "
        f"computes these in fp32). Affected modules: {pinned_modules[:20]}"
        f"{' …' if len(pinned_modules) > 20 else ''}"
    )


def _tied_parameters(model: nn.Module) -> "IdentityParamSet":
    """Parameters reachable under more than one name (``tie_word_embeddings``): ``fully_shard``
    rebinds a shared parameter only within one call, so a tie straddling two calls splits in two."""
    seen: set[int] = set()
    tied = []
    for _name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in seen:
            tied.append(param)
        seen.add(id(param))
    return IdentityParamSet(tied)


def _uniform_dtype_split(layer: nn.Module, left_out: "IdentityParamSet") -> list[nn.Module]:
    """Submodules of ``layer`` needing their own ``fully_shard`` group, innermost first, so every group's trainable
    params share one dtype (FSDP2 asserts it; an ``fp32_router`` breaks it). The layer keeps the dtype needing fewest
    extra groups; ``left_out`` holds params no group takes. Raises where one module directly owns two dtypes."""

    def trainable(module: nn.Module, *, recurse: bool) -> list[nn.Parameter]:
        return [p for p in module.parameters(recurse=recurse) if p.requires_grad and p not in left_out]

    def own_dtype(module: nn.Module) -> torch.dtype | None:
        dtypes = {p.dtype for p in trainable(module, recurse=False)}
        if len(dtypes) > 1:
            raise RuntimeError(
                f"FSDP2 needs one dtype per shard group, but {type(module).__name__} (in "
                f"{type(layer).__name__}) directly owns trainable parameters of dtypes "
                f"{sorted(map(str, dtypes))}, which no split into submodule groups can separate. Store "
                f"that module's trainable parameters in one dtype."
            )
        return next(iter(dtypes), None)

    def smallest_holder(module: nn.Module) -> nn.Module:
        while not trainable(module, recurse=False):
            holders = [child for child in module.children() if trainable(child, recurse=True)]
            if len(holders) != 1:
                break
            module = holders[0]
        return module

    def split_below(module: nn.Module, group_dtype: torch.dtype) -> list[nn.Module]:
        split = []
        for child in module.children():
            dtypes = {p.dtype for p in trainable(child, recurse=True)}
            if dtypes <= {group_dtype}:
                continue
            if len(dtypes) == 1:
                split.append(smallest_holder(child))
                continue
            own = own_dtype(child)
            if own is not None and own != group_dtype:
                split += [*split_below(child, own), child]
            else:
                split += split_below(child, group_dtype)
        return split

    dtypes = {p.dtype for p in trainable(layer, recurse=True)}
    if len(dtypes) < 2:
        return []
    own = own_dtype(layer)
    candidates = [own] if own is not None else sorted(dtypes, key=str)
    return min((split_below(layer, dtype) for dtype in candidates), key=len)


def _unshard_with_layer(layer: nn.Module, split: list[nn.Module]) -> None:
    """Unshard the ``split`` groups whenever ``layer`` runs forward, since a family can read a submodule's parameters
    without calling it (``F.linear(x, self.gate.weight)``), skipping its own pre-hook. The root post-backward callback
    still reduces their gradients."""

    def _pre_forward(_module: nn.Module, _args: tuple) -> None:
        for module in split:
            module.unshard()

    layer.register_forward_pre_hook(_pre_forward)


def _layer_units(
    layers: Sequence[nn.Module],
    splits: list[list[nn.Module]],
    left_out: list["IdentityParamSet"],
    layers_per_unit: int,
    calls: Sequence[int] | None = None,
    first_unit_layers: int | None = None,
    max_unit_bytes: int = 0,
) -> list[list[int]]:
    """Indices of consecutive decoder layers, up to ``layers_per_unit`` per unit (or ``first_unit_layers`` for unit 0
    when set, trimming the cold-start all-gather and end-of-backward reduce-scatter stalls) and optionally capped by
    ``max_unit_bytes`` of trainable parameters (keeping at least 1 layer per unit). A layer whose trainable dtype
    (outside ``splits`` and ``left_out``) differs from its unit's opens the next, since FSDP2 asserts one per group,
    and so does a layer called a different number of times per forward (``calls``, a looped model's loop bound):
    the unit's hooks gather at its first layer and reduce after its last, which a layer called alone between them would
    skip."""
    units: list[list[int]] = []
    unit_dtypes: set[torch.dtype] = set()
    unit_bytes = 0
    first_cap = (
        first_unit_layers
        if (first_unit_layers is not None and 0 < first_unit_layers < layers_per_unit)
        else layers_per_unit
    )
    for index, layer in enumerate(layers):
        in_split = IdentityParamSet(p for module in splits[index] for p in module.parameters())
        layer_params = [
            p for p in layer.parameters() if p.requires_grad and p not in left_out[index] and p not in in_split
        ]
        dtypes = {p.dtype for p in layer_params}
        layer_bytes = sum(p.numel() * p.element_size() for p in layer_params) if max_unit_bytes > 0 else 0
        same_calls = calls is None or not units or calls[units[-1][0]] == calls[index]
        unit_cap = first_cap if len(units) == 1 else layers_per_unit
        fits_bytes = max_unit_bytes <= 0 or (unit_bytes + layer_bytes <= max_unit_bytes)
        if units and len(units[-1]) < unit_cap and len(unit_dtypes | dtypes) <= 1 and same_calls and fits_bytes:
            units[-1].append(index)
            unit_dtypes |= dtypes
            unit_bytes += layer_bytes
        else:
            units.append([index])
            unit_dtypes = dtypes
            unit_bytes = layer_bytes
    return units


def layers_per_shard_group(reshard_after_forward: bool, *, device_type: str | None = None) -> int:
    if reshard_after_forward:
        return 1
    override = env_int("HALO_FSDP_LAYERS_PER_UNIT", None)
    if override is not None and override > 0:
        return override
    if device_type is not None:
        return _CUDA_LAYERS_PER_UNIT if device_type == "cuda" else LAYERS_PER_UNIT
    return _CUDA_LAYERS_PER_UNIT if torch.cuda.is_available() else LAYERS_PER_UNIT


def _install_unit_hooks(unit: list[nn.Module]) -> None:
    """Replace torch's forward hooks on a multi-layer ``fully_shard`` group so its layers train as in groups of their
    own, per-layer GC included. The first layer's pre-forward and the last's post-forward bracket the forward, and each
    later layer casts its inputs as its own group would. transformers checkpoints a layer's ``forward``, inside these
    hooks; a decoder loop checkpointing the layer's ``__call__`` (Bailing/Ling remote code) runs them in the recompute.
    There torch would start the group at whichever module runs first, in a reentrant recompute its last layer, whose
    post-backward would reduce and reshard the group before the layers below ran backward. So the first layer's
    recompute registers the backward hooks a reentrant forward under ``no_grad`` could not, and each later layer
    re-gathers what a reshard after forward freed."""
    state = unit[0]._get_fsdp_state()
    group = state._fsdp_param_group
    if group is None:
        return
    # One handle covers torch's pre- and post-forward hooks on every module of the group.
    state._pre_forward_hook_handle.remove()
    first, last = unit[0], unit[-1]
    policy = state._mp_policy
    target_dtype = policy.param_dtype if policy.cast_forward_inputs and policy.param_dtype else None
    cast = functools.partial(_cast_fp_tensor, target_dtype) if target_dtype is not None else None

    @disable_if_config_true
    def first_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        args, kwargs = state._pre_forward(module, args, kwargs)
        if is_bw() and group._training_state == TrainingState.PRE_BACKWARD:
            # PRE_BACKWARD here means a reentrant checkpoint around this layer alone, whose forward registered nothing.
            # A non-reentrant recompute builds a graph that never runs backward, so the hook is inert there.
            args, kwargs = group._register_post_backward_hook(args, kwargs)
        return args, kwargs

    @disable_if_config_true
    def first_post_forward(module: nn.Module, args: tuple, output):
        return state._post_forward(module, args, output) if is_bw() else output

    @disable_if_config_true
    def later_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        # FSDP2's pre-forward casts unless the group is in PRE_BACKWARD, as in a non-reentrant recompute.
        if cast is not None and state._training_state != TrainingState.PRE_BACKWARD:
            needs_cast = False
            for x in args:
                if isinstance(x, torch.Tensor):
                    if x.is_floating_point() and x.dtype != target_dtype:
                        needs_cast = True
                        break
                elif x is not None and not isinstance(x, (bool, int, float, str)):
                    needs_cast = True
                    break
            if not needs_cast and kwargs:
                for x in kwargs.values():
                    if isinstance(x, torch.Tensor):
                        if x.is_floating_point() and x.dtype != target_dtype:
                            needs_cast = True
                            break
                    elif x is not None and not isinstance(x, (bool, int, float, str)):
                        needs_cast = True
                        break
            if needs_cast:
                args, kwargs = _apply_to_tensors(cast, args), _apply_to_tensors(cast, kwargs)
        if not group.is_unsharded and is_bw():
            group.unshard()
            group.wait_for_unshard()
        return args, kwargs

    @disable_if_config_true
    def last_post_forward(module: nn.Module, args: tuple, output):
        return output if is_bw() else state._post_forward(module, args, output)

    first.register_forward_pre_hook(first_pre_forward, prepend=True, with_kwargs=True)
    first.register_forward_hook(first_post_forward)
    for layer in unit[1:]:
        layer.register_forward_pre_hook(later_pre_forward, prepend=True, with_kwargs=True)
    last.register_forward_hook(last_post_forward)


_WORLD_GLOO_GROUP_CACHE: tuple[int, dist.ProcessGroup | None] | None = None


def _get_world_gloo_group() -> dist.ProcessGroup | None:
    """COLLECTIVE (world). Return a cached CPU Gloo group spanning the full world when the default group is NCCL,
    so small host-metadata all-reduces (e.g. multimodal grad-presence bitmasks) never stall or drain CUDA streams."""
    global _WORLD_GLOO_GROUP_CACHE
    if not env_flag("HALO_FSDP_GLOO_GRAD_AGREE", True):
        return None
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return None
    if dist.get_backend() != dist.Backend.NCCL:
        return None
    default_pg = dist.distributed_c10d._get_default_group()
    pg_key = id(default_pg)
    if _WORLD_GLOO_GROUP_CACHE is not None and _WORLD_GLOO_GROUP_CACHE[0] == pg_key:
        return _WORLD_GLOO_GROUP_CACHE[1]
    try:
        gloo_pg = dist.new_group(backend="gloo")
    except Exception:
        gloo_pg = None
    _WORLD_GLOO_GROUP_CACHE = (pg_key, gloo_pg)
    return gloo_pg


def _can_use_world_gloo_for_group(group: FSDPParamGroup) -> bool:
    """True when ``group``'s reduce spans the entire world on 1D FSDP so a world Gloo MAX all-reduce is exact."""
    if not (isinstance(group.mesh_info, FSDPMeshInfo) and not isinstance(group.mesh_info, DDPMeshInfo)):
        return False
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return False
    rs_pg = getattr(group, "_reduce_scatter_process_group", None)
    return rs_pg is not None and rs_pg.size() == dist.get_world_size()


def _agree_unsharded_grad_presence(
    group: FSDPParamGroup,
    *,
    gloo_group: dist.ProcessGroup | None = None,
) -> None:
    """COLLECTIVE over the group's reduce: a rank whose batch holds no image reaches no tower parameter, so its
    reduce-scatter would take a smaller list than its peers' and fault or hang. Zero-filled where another rank holds a
    gradient; what no rank reached keeps ``grad is None``, so a text-only run never writes its tower."""
    trainable = [fsdp_param for fsdp_param in group.fsdp_params if fsdp_param.sharded_param.requires_grad]
    if not trainable:
        return
    local = [
        fsdp_param.unsharded_param.grad is not None or fsdp_param.unsharded_accumulated_grad is not None
        for fsdp_param in trainable
    ]
    if gloo_group is not None:
        present = torch.tensor(local, dtype=torch.uint8)
        dist.all_reduce(present, op=dist.ReduceOp.MAX, group=gloo_group)
        anywhere_list = present.tolist()
    elif getattr(group.device, "type", None) == "cuda":
        n = len(local)
        host_buf = getattr(group, "_halo_grad_agree_pinned", None)
        if host_buf is None or host_buf.numel() < n:
            host_buf = torch.empty(n, dtype=torch.uint8, pin_memory=True)
            group._halo_grad_agree_pinned = host_buf
        host_view = host_buf[:n]
        host_view.copy_(torch.tensor(local, dtype=torch.uint8))
        side_stream = collective_side_stream()
        if side_stream is not None:
            with torch.cuda.stream(side_stream):
                present = host_view.to(group.device, non_blocking=True)
                if isinstance(group.mesh_info, FSDPMeshInfo):
                    dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._reduce_scatter_process_group)
                if isinstance(group.mesh_info, DDPMeshInfo):
                    dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._all_reduce_process_group)
                host_view.copy_(present, non_blocking=True)
            side_stream.synchronize()
            anywhere_list = host_view.tolist()
        else:
            present = host_view.to(group.device, non_blocking=True)
            if isinstance(group.mesh_info, FSDPMeshInfo):
                dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._reduce_scatter_process_group)
            if isinstance(group.mesh_info, DDPMeshInfo):
                dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._all_reduce_process_group)
            anywhere_list = present.tolist()
    else:
        present = torch.tensor(local, dtype=torch.uint8, device=group.device)
        # MAX along the shard dim, then along the replicate dim, is the MAX over every rank of an HSDP mesh.
        if isinstance(group.mesh_info, FSDPMeshInfo):
            dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._reduce_scatter_process_group)
        if isinstance(group.mesh_info, DDPMeshInfo):
            dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._all_reduce_process_group)
        anywhere_list = present.tolist()
    for fsdp_param, here, anywhere in zip(trainable, local, anywhere_list, strict=True):
        if anywhere and not here:
            fsdp_param.unsharded_param.grad = torch.zeros_like(fsdp_param.unsharded_param)
    # The reduce takes one dtype, and an earlier microstep moved its parameters' gradients to the reduce dtype.
    if any(fsdp_param.unsharded_accumulated_grad is not None for fsdp_param in trainable):
        for fsdp_param in trainable:
            fsdp_param.accumulate_unsharded_grad_if_needed()
            fsdp_param.to_accumulated_grad_if_needed()


def _agree_grad_presence_before_reducing(module: nn.Module) -> None:
    """On a composite's embedding and root groups, the ones holding what only an image row reaches."""
    group = module._get_fsdp_state()._fsdp_param_group if isinstance(module, FSDPModule) else None
    if group is None:
        return
    gloo_group = _get_world_gloo_group() if _can_use_world_gloo_for_group(group) else None
    post_backward = group.post_backward

    def agreeing_post_backward(*unused) -> None:
        # Both flags are rank-uniform, so every rank enters together: a backward leaves a group resharded or, held
        # gathered, still gathered everywhere, and an accumulating one reduces nothing yet.
        if group.reduce_grads and group.is_unsharded:
            _agree_unsharded_grad_presence(group, gloo_group=gloo_group)
        post_backward(*unused)

    group.post_backward = agreeing_post_backward


def _enable_async_all_gather_streams(comm_ctx: Any) -> None:
    """Ensure PyTorch 2.11 ``FSDPCommContext.get_all_gather_streams`` returns the dedicated high-priority
    ``all_gather_copy_in_stream`` and ``all_gather_stream`` for forward-prefetched ``IDLE``/``FORWARD``/``PRE_BACKWARD``
    groups even when ``async_op=True`` (stock PyTorch falls back to ``current_stream`` whenever ``async_op=True`` or
    ``training_state == TrainingState.IDLE``, serializing prefetched AllGathers behind compute)."""
    if comm_ctx is None or getattr(comm_ctx, "_halo_async_ag_streams", False):
        return
    orig_get_streams = getattr(comm_ctx, "get_all_gather_streams", None)
    if not callable(orig_get_streams):
        return
    comm_ctx._halo_async_ag_streams = True

    def async_get_all_gather_streams(async_op: bool, training_state: Any):
        if (
            training_state in (TrainingState.IDLE, TrainingState.FORWARD, TrainingState.PRE_BACKWARD)
            and hasattr(comm_ctx, "all_gather_copy_in_stream")
            and hasattr(comm_ctx, "all_gather_stream")
        ):
            return comm_ctx.all_gather_copy_in_stream, comm_ctx.all_gather_stream
        return orig_get_streams(async_op, training_state)

    comm_ctx.get_all_gather_streams = async_get_all_gather_streams


def _enable_async_forward_prefetch(group: FSDPParamGroup) -> None:
    """Launch forward-prefetched ``AllGather`` with ``async_op=True`` on ``all_gather_stream`` so it does not emit an
    immediate ``cudaStreamWaitEvent`` on ``all_gather_stream`` and head-of-line block compute under
    ``CUDA_DEVICE_MAX_CONNECTIONS=1``."""
    _enable_async_all_gather_streams(getattr(group, "comm_ctx", None))
    if getattr(group, "_halo_async_forward_prefetch", False):
        return
    group._halo_async_forward_prefetch = True
    if hasattr(group, "unshard_async_op"):
        group.unshard_async_op = True
    orig_unshard = group.unshard

    def async_forward_unshard(async_op: bool = False):
        _enable_async_all_gather_streams(getattr(group, "comm_ctx", None))
        if not async_op and not is_bw() and group._training_state in (TrainingState.IDLE, TrainingState.FORWARD):
            async_op = True
        return orig_unshard(async_op)

    group.unshard = async_forward_unshard


def _set_forward_prefetch(src: nn.Module, targets: list[nn.Module], *, async_prefetch: bool) -> None:
    if not hasattr(src, "set_modules_to_forward_prefetch"):
        return
    src.set_modules_to_forward_prefetch(targets)
    if hasattr(src, "_get_fsdp_state"):
        state = src._get_fsdp_state()
        state._states_to_forward_prefetch = _ForwardOnlyPrefetchList(state._states_to_forward_prefetch)
    if async_prefetch:
        for target in targets:
            if hasattr(target, "_get_fsdp_state"):
                target_group = target._get_fsdp_state()._fsdp_param_group
                if target_group is not None:
                    _enable_async_forward_prefetch(target_group)


def _gradient_divide_factors_and_op(
    reduce_scatter_group: dist.ProcessGroup,
    reduce_dtype: torch.dtype,
    device_type: str,
    *,
    gradient_divide_factor: float | None = None,
    force_sum_reduction_for_comms: bool = False,
    reduce_scatter_reduce_op: Any = None,
) -> tuple[float | None, float | None, Any]:
    if (
        reduce_dtype in (torch.float32, torch.bfloat16)
        and device_type != "mtia"
        and not force_sum_reduction_for_comms
        and gradient_divide_factor is None
    ):
        reduce_op = reduce_scatter_reduce_op
        if reduce_op is None:
            reduce_op = dist.ReduceOp.SUM if reduce_scatter_group.size() == 1 else dist.ReduceOp.AVG
        return None, None, reduce_op
    factors = _get_gradient_divide_factors(
        reduce_scatter_group,
        None,
        reduce_dtype,
        device_type,
        gradient_divide_factor,
        force_sum_reduction_for_comms,
    )
    if len(factors) == 4:
        predivide_factor, postdivide_factor, reduce_op, _all_reduce_op = factors
    else:
        predivide_factor, postdivide_factor = factors
        reduce_op = dist.ReduceOp.AVG if predivide_factor is None else dist.ReduceOp.SUM
    if reduce_scatter_reduce_op is not None:
        reduce_op = reduce_scatter_reduce_op
    return predivide_factor, postdivide_factor, reduce_op


_ASYNC_RS_COMM_CTXS: list[weakref.ref] = []


def _register_async_rs_comm_ctx(comm_ctx: Any) -> None:
    target_id = id(comm_ctx)
    live: list[weakref.ref] = []
    seen = False
    for ref in _ASYNC_RS_COMM_CTXS:
        obj = ref()
        if obj is not None:
            live.append(ref)
            if id(obj) == target_id:
                seen = True
    if not seen:
        live.append(weakref.ref(comm_ctx))
    _ASYNC_RS_COMM_CTXS[:] = live


@torch.no_grad()
def _finalize_async_rs_entry(entry: tuple[Any, ...]) -> None:
    (
        work,
        rs_input,
        rs_output,
        fsdp_params,
        padded_unsharded_sizes,
        postdivide_factor,
        orig_dtype,
        world_size,
    ) = entry
    if work is not None:
        work.wait()
    del rs_input
    _div_if_needed(rs_output, postdivide_factor)
    rs_output = _to_dtype_if_needed(rs_output, orig_dtype)
    flat_grad_offset = 0
    for padded_unsharded_size, fsdp_param in zip(padded_unsharded_sizes, fsdp_params, strict=True):
        new_sharded_grad = torch.as_strided(
            rs_output,
            size=fsdp_param.sharded_size,
            stride=fsdp_param.contiguous_sharded_stride,
            storage_offset=flat_grad_offset,
        )
        if fsdp_param.sharded_param.grad is not None:
            assert isinstance(fsdp_param.sharded_param.grad, DTensor)
            fsdp_param.sharded_param.grad._local_tensor += new_sharded_grad
        else:
            fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(new_sharded_grad)
        if not compiled_autograd_enabled():
            for hook in (getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", {}) or {}).values():
                hook(fsdp_param.sharded_param)
        flat_grad_offset += padded_unsharded_size.numel() // world_size


@torch.no_grad()
def _drain_completed_async_rs(comm_ctx: Any) -> int:
    """Finalize and release leading pending async ``reduce_scatter_tensor`` entries that have already completed."""
    pending = getattr(comm_ctx, "_halo_pending_rs", None)
    if not pending:
        return 0
    drained = 0
    while pending:
        work = pending[0][0]
        if work is not None:
            is_completed = getattr(work, "is_completed", None)
            if not (callable(is_completed) and is_completed()):
                break
        entry = pending.pop(0)
        _finalize_async_rs_entry(entry)
        drained += 1
    return drained


def drain_completed_fsdp2_async_rs() -> int:
    """Non-blocking drain of completed FSDP2 async ``reduce_scatter_tensor`` buffers across active comm contexts."""
    if not _ASYNC_RS_COMM_CTXS:
        return 0
    drained = 0
    live: list[weakref.ref] = []
    for ref in list(_ASYNC_RS_COMM_CTXS):
        comm_ctx = ref()
        if comm_ctx is None:
            continue
        live.append(ref)
        drained += _drain_completed_async_rs(comm_ctx)
    _ASYNC_RS_COMM_CTXS[:] = live
    return drained


@torch.no_grad()
def _flush_pending_async_rs(comm_ctx: Any) -> int:
    """Wait on every deferred async FSDP2 ``reduce_scatter_tensor`` on ``comm_ctx`` and write/accumulate sharded
    grads onto each parameter, releasing the kept ``rs_input`` buffer only after ``work.wait()``."""
    pending = getattr(comm_ctx, "_halo_pending_rs", None)
    if not pending:
        return 0
    entries = list(pending)
    pending.clear()
    for entry in entries:
        _finalize_async_rs_entry(entry)
    return len(entries)


def _install_async_reduce_scatter(group: FSDPParamGroup) -> None:
    """Wrap a 1D CUDA FSDP2 group's ``post_backward`` and ``finalize_backward`` to launch ``reduce_scatter_tensor``
    with ``async_op=True`` on the current stream and defer ``work.wait()`` + sharded grad write-out to the next
    group's ``post_backward`` (or ``finalize_backward`` / ``complete_fsdp2_post_backward``)."""
    if getattr(group, "_halo_async_rs_installed", False):
        return
    if (
        group._is_hsdp
        or not isinstance(group.mesh_info, FSDPMeshInfo)
        or isinstance(group.mesh_info, DDPMeshInfo)
        or group._all_reduce_hook is not None
        or any(p.offload_to_cpu for p in group.fsdp_params)
    ):
        return
    group._halo_async_rs_installed = True
    orig_post_backward = group.post_backward
    orig_finalize_backward = group.finalize_backward

    def async_post_backward(*unused: Any) -> None:
        if (
            group._training_state == TrainingState.POST_BACKWARD
            and not _holds_unsharded_grad(group)
            and (not group.reshard_after_backward or group.is_sharded)
        ):
            return
        comm_ctx = group.comm_ctx
        _drain_completed_async_rs(comm_ctx)

        if (
            not group.reduce_grads
            or group._is_hsdp
            or not isinstance(group.mesh_info, FSDPMeshInfo)
            or isinstance(group.mesh_info, DDPMeshInfo)
            or group._all_reduce_hook is not None
            or any(p.offload_to_cpu for p in group.fsdp_params)
            or compiled_autograd_enabled()
            or getattr(group, "gradient_divide_factor", None) is not None
            or getattr(group, "_gradient_divide_factor", None) is not None
            or getattr(group, "force_sum_reduction_for_comms", False)
            or getattr(group, "_force_sum_reduction_for_comms", False)
            or getattr(group, "post_reduce_grad_fn", None) is not None
            or any(p.fsdp_placement.dim != 0 for p in group.fsdp_params)
        ):
            _flush_pending_async_rs(comm_ctx)
            orig_post_backward(*unused)
            return

        group._training_state = TrainingState.POST_BACKWARD
        with record_function(group._with_fqn("FSDP::post_backward_accumulate")):
            for fsdp_param in group.fsdp_params:
                fsdp_param.accumulate_unsharded_grad_if_needed()

        grad_dtypes: set[torch.dtype] = set()
        for fsdp_param in group.fsdp_params:
            if not hasattr(fsdp_param, "_unsharded_param"):
                continue
            if fsdp_param.unsharded_accumulated_grad is not None:
                grad_dtypes.add(fsdp_param.unsharded_accumulated_grad_data.dtype)
            elif fsdp_param.unsharded_param.grad is not None:
                grad_dtypes.add(fsdp_param.unsharded_grad_data.dtype)
        if len(grad_dtypes) > 1:
            _flush_pending_async_rs(comm_ctx)
            orig_post_backward(*unused)
            return

        with record_function(group._with_fqn("FSDP::post_backward_reshard")):
            fsdp_params_with_grad: list[FSDPParam] = []
            unsharded_grads: list[torch.Tensor] = []
            for fsdp_param in group.fsdp_params:
                if not hasattr(fsdp_param, "_unsharded_param"):
                    continue
                if fsdp_param.unsharded_accumulated_grad is not None:
                    fsdp_params_with_grad.append(fsdp_param)
                    unsharded_grads.append(fsdp_param.unsharded_accumulated_grad_data)
                    fsdp_param.unsharded_accumulated_grad = None
                elif fsdp_param.unsharded_param.grad is not None:
                    fsdp_params_with_grad.append(fsdp_param)
                    unsharded_grads.append(fsdp_param.unsharded_grad_data)
                    fsdp_param.unsharded_param.grad = None
            if group.reshard_after_backward:
                group.reshard()
        if not fsdp_params_with_grad:
            return

        with record_function(group._with_fqn("FSDP::post_backward_async_reduce")), torch.no_grad():
            _drain_completed_async_rs(comm_ctx)
            pending_existing = getattr(comm_ctx, "_halo_pending_rs", None)
            max_pending = max(1, env_non_negative_int("HALO_FSDP_MAX_PENDING_ASYNC_RS", 1))
            if pending_existing:
                while len(pending_existing) >= max_pending:
                    _finalize_async_rs_entry(pending_existing.pop(0))
            if comm_ctx.reduce_scatter_state is not None:
                if comm_ctx.reduce_scatter_state.event is not None:
                    group.device_handle.current_stream().wait_event(comm_ctx.reduce_scatter_state.event)
                comm_ctx.reduce_scatter_state = None
            group._wait_for_post_backward()

            grad_dtype = unsharded_grads[0].dtype
            reduce_dtype = group._reduce_dtype or grad_dtype
            rs_pg = group._reduce_scatter_process_group
            predivide_factor, postdivide_factor, reduce_op = _gradient_divide_factors_and_op(
                rs_pg,
                reduce_dtype,
                group.device.type,
                gradient_divide_factor=getattr(group, "gradient_divide_factor", None),
                force_sum_reduction_for_comms=getattr(group, "force_sum_reduction_for_comms", False),
                reduce_scatter_reduce_op=getattr(group, "reduce_scatter_reduce_op", None),
            )
            world_size = rs_pg.size()
            padded_unsharded_sizes = tuple(_get_dim0_padded_size(grad.size(), world_size) for grad in unsharded_grads)
            rs_input_numel = sum(s.numel() for s in padded_unsharded_sizes)
            rs_output_numel = rs_input_numel // world_size
            rs_input = torch.empty((rs_input_numel,), dtype=reduce_dtype, device=group.device)
            rs_output = rs_input.new_empty((rs_output_numel,))
            rs_stream = (
                getattr(comm_ctx, "reduce_scatter_stream", None)
                if group.device.type == "cuda" and env_flag("HALO_FSDP_ASYNC_RS_COPY_STREAM", True)
                else None
            )
            if rs_stream is not None:
                cur_stream = group.device_handle.current_stream()
                rs_stream.wait_stream(cur_stream)
                for grad in unsharded_grads:
                    grad.record_stream(rs_stream)
                rs_input.record_stream(rs_stream)
                rs_output.record_stream(rs_stream)
                with group.device_handle.stream(rs_stream):
                    foreach_reduce_scatter_copy_in(unsharded_grads, rs_input, world_size)
                    unsharded_grads.clear()
                    _div_if_needed(rs_input, predivide_factor)
                    work = dist.reduce_scatter_tensor(
                        output=rs_output,
                        input=rs_input,
                        group=rs_pg,
                        op=reduce_op,
                        async_op=True,
                    )
            else:
                foreach_reduce_scatter_copy_in(unsharded_grads, rs_input, world_size)
                unsharded_grads.clear()
                _div_if_needed(rs_input, predivide_factor)
                work = dist.reduce_scatter_tensor(
                    output=rs_output,
                    input=rs_input,
                    group=rs_pg,
                    op=reduce_op,
                    async_op=True,
                )
            _register_async_rs_comm_ctx(comm_ctx)
            pending = getattr(comm_ctx, "_halo_pending_rs", None)
            if pending is None:
                pending = []
                comm_ctx._halo_pending_rs = pending
            pending.append(
                (
                    work,
                    rs_input,
                    rs_output,
                    fsdp_params_with_grad,
                    padded_unsharded_sizes,
                    postdivide_factor,
                    group._orig_dtype,
                    world_size,
                )
            )

    def async_finalize_backward() -> None:
        from halo.distributed.expert_parallel.moe_layer.grad_sync import (  # noqa: PLC0415
            flush_all_deferred_expert_wgrads,
            launch_pending_dp_average_grads,
        )

        # Launch any remaining EP DP-average bucket asynchronously on dp_stream, then run any deferred EP expert
        # wgrad GEMMs on the compute stream BEFORE waiting on FSDP2's final reduce-scatters so the GEMMs overlap
        # both root ReduceScatter and tail DP AllReduce instead of stalling behind _flush_pending_async_rs.
        launch_pending_dp_average_grads()
        flush_all_deferred_expert_wgrads()
        _flush_pending_async_rs(group.comm_ctx)
        orig_finalize_backward()

    group.post_backward = async_post_backward
    group.finalize_backward = async_finalize_backward


_ISOLATED_VISION_ATTRS: tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "visual",
    "vision_adapter",
    "vision_projection",
    "multi_modal_projector",
    "mm_projector",
)
_MEDIA_FORWARD_KWARGS: tuple[str, ...] = (
    "pixel_values",
    "pixel_values_videos",
    "input_features",
    "audio_values",
    "mm_encoder_outputs",
    "image_grid_thw",
    "video_grid_thw",
)


def _find_isolated_vision_modules(
    model: nn.Module,
    embed_backbone: nn.Module,
    lm_head: nn.Module | None,
    root_reserved: IdentityParamSet,
    ignored_params: IdentityParamSet,
    *,
    underlying_model: nn.Module | None = None,
) -> list[nn.Module]:
    """Return vision-tower and multimodal-projector submodules that can be sharded into their own FSDP2 groups so
    text-only steps never AllGather vision weights (~5 GB / ~32 ms saved per step on Muse-Glimmer-30B)."""
    text_backbone = underlying_model if underlying_model is not None else embed_backbone
    # Exclude modules inside the text decoder backbone (decoder layers / text embeddings). On composites such as
    # MuseGlimmerForConditionalGeneration, ``embed_backbone`` is ``model.model`` (holding both ``language_model`` and
    # ``vision_tower``), while ``underlying_model`` is ``language_model`` so ``model.model.vision_tower`` is eligible.
    text_backbone_module_ids = {id(m) for m in text_backbone.modules()} if text_backbone is not model else set()
    if underlying_model is None and embed_backbone is not getattr(model, "model", None):
        text_backbone_module_ids |= {id(m) for m in embed_backbone.modules()}

    roots: list[nn.Module] = [model]
    inner_model = getattr(model, "model", None)
    if isinstance(inner_model, nn.Module) and inner_model is not model:
        roots.append(inner_model)
    base_model = base_transformers_model(model)
    if isinstance(base_model, nn.Module) and base_model not in roots:
        roots.append(base_model)
        base_inner = getattr(base_model, "model", None)
        if isinstance(base_inner, nn.Module) and base_inner not in roots:
            roots.append(base_inner)

    excluded_ids = {id(model), id(embed_backbone)}
    if underlying_model is not None:
        excluded_ids.add(id(underlying_model))
    if lm_head is not None:
        excluded_ids.add(id(lm_head))

    raw_candidates: list[nn.Module] = []
    seen_ids: set[int] = set()
    for root in roots:
        for attr in _ISOLATED_VISION_ATTRS:
            vmod = getattr(root, attr, None)
            if not isinstance(vmod, nn.Module):
                continue
            vid = id(vmod)
            if vid in seen_ids or vid in excluded_ids or isinstance(vmod, FSDPModule):
                continue
            if vid in text_backbone_module_ids:
                continue
            vmod_sub_ids = {id(m) for m in vmod.modules()}
            if id(embed_backbone) in vmod_sub_ids or (
                underlying_model is not None and id(underlying_model) in vmod_sub_ids
            ):
                continue
            params = list(vmod.parameters())
            if not params:
                continue
            if any(p in root_reserved for p in params):
                continue
            if not any(p not in ignored_params for p in params):
                continue
            seen_ids.add(vid)
            raw_candidates.append(vmod)

    # Drop any candidate nested inside another selected vision module (order-independent).
    selected: list[nn.Module] = []
    for cand in raw_candidates:
        cid = id(cand)
        if any(other is not cand and any(id(sub) == cid for sub in other.modules()) for other in raw_candidates):
            continue
        selected.append(cand)
    return selected


def _install_isolated_vision_media_unshard_hook(
    model: nn.Module,
    vision_modules: Sequence[nn.Module],
    dp_mesh: DeviceMesh,
) -> None:
    """Keep isolated vision FSDP2 groups sharded on all-text steps and lockstep-unshard them across DP ranks whenever
    any rank receives media inputs (avoiding deadlocks on mixed image+text multimodal batches under ZeRO-2)."""
    if not vision_modules or dp_mesh.size() <= 1 or getattr(model, "_halo_vision_media_hook", False):
        return
    model._halo_vision_media_hook = True
    fsdp_vision_modules = tuple(m for m in vision_modules if isinstance(m, FSDPModule))
    if not fsdp_vision_modules:
        return
    gloo_pg = _get_world_gloo_group() if (dist.is_initialized() and dp_mesh.size() == dist.get_world_size()) else None

    @disable_if_config_true
    def _maybe_unshard_vision(_module: nn.Module, _args: tuple, kwargs: dict) -> None:
        if is_bw():
            return
        local_has_media = any(kwargs.get(k) is not None for k in _MEDIA_FORWARD_KWARGS)
        if gloo_pg is not None:
            flag = torch.tensor([1 if local_has_media else 0], dtype=torch.int32, device="cpu")
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=gloo_pg)
            any_has_media = int(flag.item()) != 0
        else:
            dev = getattr(dp_mesh, "device_type", "cpu")
            flag = torch.tensor([1 if local_has_media else 0], dtype=torch.int32, device=dev)
            if dp_mesh.ndim == 1:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=dp_mesh.get_group())
            else:
                for dim in range(dp_mesh.ndim):
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=dp_mesh.get_group(dim))
            any_has_media = int(flag.item()) != 0
        if not any_has_media:
            return
        for vmod in fsdp_vision_modules:
            vgroup = vmod._get_fsdp_state()._fsdp_param_group
            if vgroup is not None and not vgroup.is_unsharded:
                vmod.unshard()

    model.register_forward_pre_hook(_maybe_unshard_vision, prepend=False, with_kwargs=True)


def _find_untied_lm_head(
    model: nn.Module,
    embed_backbone: nn.Module,
    root_reserved: IdentityParamSet,
    ignored_params: IdentityParamSet,
) -> nn.Module | None:
    """Return ``model``'s untied ``lm_head`` when it lives outside ``embed_backbone`` and can be its own shard group."""
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Module):
        inner = base_transformers_model(model)
        get_output_embeddings = getattr(inner, "get_output_embeddings", None)
        lm_head = get_output_embeddings() if callable(get_output_embeddings) else None
    if not isinstance(lm_head, nn.Module):
        return None
    if lm_head is model or lm_head is embed_backbone or isinstance(lm_head, FSDPModule):
        return None
    backbone_module_ids = {id(m) for m in embed_backbone.modules()}
    if id(lm_head) in backbone_module_ids:
        return None
    model_module_ids = {id(m) for m in model.modules()}
    if id(lm_head) not in model_module_ids:
        return None
    trainable = [p for p in lm_head.parameters() if p.requires_grad]
    if not trainable:
        return None
    if any(p in root_reserved or p in ignored_params for p in trainable):
        return None
    if len({p.dtype for p in trainable}) != 1:
        return None
    return lm_head


def _attach_post_backward_hook_to_output(group: FSDPParamGroup, output: Any) -> Any:
    if hasattr(output, "last_hidden_state") and torch.is_tensor(output.last_hidden_state):
        hidden = output.last_hidden_state
        if hidden.requires_grad:
            (new_hidden,), _ = group._register_post_backward_hook((hidden,), {})
            output.last_hidden_state = new_hidden
        return output
    if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
        if output[0].requires_grad:
            (new_hidden,), _ = group._register_post_backward_hook((output[0],), {})
            return (new_hidden, *output[1:])
        return output
    if isinstance(output, list) and output and torch.is_tensor(output[0]):
        if output[0].requires_grad:
            (new_hidden,), _ = group._register_post_backward_hook((output[0],), {})
            output[0] = new_hidden
        return output
    if torch.is_tensor(output):
        if output.requires_grad:
            (new_hidden,), _ = group._register_post_backward_hook((output,), {})
            return new_hidden
        return output
    return output


def _install_lm_head_backbone_hook(
    embed_backbone: nn.Module, lm_head: nn.Module, *, defer_post_backward: bool = False
) -> None:
    """Unshard ``lm_head`` and optionally register its post-backward hook on ``embed_backbone``'s output so Liger FLCE
    (``skip_logits=True``, which reads ``lm_head.weight`` without calling ``lm_head(...)``) sees unsharded weights.
    When ``defer_post_backward=True`` (ZeRO-2 default), the post-backward ``ReduceScatter`` is deferred to FSDP2's
    end-of-backward final callback (and ``complete_fsdp2_post_backward``) instead of firing right after FLCE backward,
    preventing ``lm_head``'s large ``ReduceScatter`` from colliding with top-layer DeepEP collectives."""

    @disable_if_config_true
    def _after_backbone_forward(_module: nn.Module, _args: tuple, output: Any) -> Any:
        if not isinstance(lm_head, FSDPModule):
            return output
        lm_group = lm_head._get_fsdp_state()._fsdp_param_group
        if lm_group is None:
            return output
        if not lm_group.is_unsharded:
            with lm_group.use_training_state(TrainingState.FORWARD):
                lm_group.unshard(lm_group.unshard_async_op)
                lm_group.wait_for_unshard()
        elif lm_group._all_gather_result is not None:
            with lm_group.use_training_state(TrainingState.FORWARD):
                lm_group.wait_for_unshard()
        if (
            not defer_post_backward
            and torch.is_grad_enabled()
            and not is_bw()
            and lm_group.reduce_grads
            and lm_group._training_state != TrainingState.POST_BACKWARD
        ):
            output = _attach_post_backward_hook_to_output(lm_group, output)
        return output

    embed_backbone.register_forward_hook(_after_backbone_forward)


def _defer_lm_head_post_backward(lm_head: nn.Module) -> None:
    """Suppress mid-backward post-backward hook registration on ``lm_head``'s ``FSDPParamGroup`` so its
    ``ReduceScatter`` runs in FSDP2's end-of-backward final callback (and ``complete_fsdp2_post_backward``) after all
    decoder/MoE layers finish backward. Only safe under ZeRO-2 (``reshard_after_forward=False``), where ``lm_head``
    stays unsharded from forward through backward."""
    if not isinstance(lm_head, FSDPModule):
        return
    lm_group = lm_head._get_fsdp_state()._fsdp_param_group
    if lm_group is None or getattr(lm_group, "_halo_defer_post_backward", False):
        return
    lm_group._halo_defer_post_backward = True

    def _skip_mid_backward_hook(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        return args, kwargs

    lm_group._register_post_backward_hook = _skip_mid_backward_hook


def _install_root_prefetch_hook_if_paramless(root: nn.Module) -> None:
    """Trigger forward prefetch on a param-less FSDP2 root module (e.g. untied ``lm_head`` and ``embed_backbone``
    sharded separately, leaving ``root._get_fsdp_state()._fsdp_param_group is None``) right after FSDP2's
    ``_root_pre_forward`` completes lazy init, in case PyTorch's ``FSDPState._pre_forward`` skips
    ``_states_to_forward_prefetch`` when the root owns no parameters."""
    if not isinstance(root, FSDPModule):
        return
    state = root._get_fsdp_state()
    if state._fsdp_param_group is not None or getattr(state, "_halo_root_prefetch_hook", False):
        return
    state._halo_root_prefetch_hook = True

    @disable_if_config_true
    def _root_prefetch(_module: nn.Module, _args: tuple, _kwargs: dict) -> None:
        if is_bw():
            return
        for target_state in state._states_to_forward_prefetch:
            target_group = getattr(target_state, "_fsdp_param_group", None)
            if (
                target_group is not None
                and not target_group.is_unsharded
                and target_group._all_gather_result is None
            ):
                FSDPParamGroup._prefetch_unshard(target_group, "forward")

    root.register_forward_pre_hook(_root_prefetch, prepend=False, with_kwargs=True)


def apply_fsdp2_per_layer(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy,
    reshard_after_forward: bool,
    ignored_params: "IdentityParamSet",
    *,
    layers_per_unit: int | None = None,
) -> int:
    """Apply FSDP2 per unit of consecutive decoder layers, then to the backbone and the root; returns the group count.
    A layer mixing trainable dtypes first gets nested groups. An MTP head is a unit of its own on either placement: it
    runs past every trunk layer from the backbone's forward hook, and in a shared group a reshard frees the weights its
    backward reads before the gradient reaches the hidden state that would re-gather them."""
    _warn_fp32_pins_cast_by_policy(model, mp_policy)
    underlying_model = backbone_with_layers(model) or model

    # Shard the module whose forward consumes ``embed_tokens``: a group on a nested backbone unshards
    # it after the composite parent above has already embedded the ids.
    embed_backbone = input_embedding_backbone(model) or underlying_model

    # A tied weight spans two `_shard` calls; reserve it for the root call or fully_shard silently
    # severs the tie, leaving each half with half the gradient.
    root_reserved = _tied_parameters(model) if model is not embed_backbone else IdentityParamSet()

    def _left_out(modules: tuple[nn.Module, ...], reserved: "IdentityParamSet") -> "IdentityParamSet":
        return IdentityParamSet(
            p for module in modules for p in module.parameters() if p in ignored_params or p in reserved
        )

    def _shard(*modules: nn.Module, reserved: "IdentityParamSet") -> None:
        scoped = _left_out(modules, reserved)
        fully_shard(
            modules[0] if len(modules) == 1 else list(modules),
            mesh=dp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
            **({"ignored_params": scoped} if scoped else {}),
        )

    layers = decoder_layers(underlying_model)
    if layers is None:
        _reject_unreachable_decoder_layers(model)

    sharded = 0
    split_off: list[str] = []
    isolated_vision_groups: list[nn.Module] = []
    device_type = getattr(dp_mesh, "device_type", None)
    explicit_prefetch = env_flag("HALO_FSDP_EXPLICIT_PREFETCH", True)
    async_prefetch = device_type == "cuda" and env_flag("HALO_FSDP_ASYNC_PREFETCH", True)
    isolate_vision = (
        device_type == "cuda"
        and not reshard_after_forward
        and config_declares_multimodality(getattr(model, "config", None))
        and env_flag("HALO_FSDP_ISOLATE_VISION_TOWER", True)
    )

    def _shard_isolated_vision(lm_head_mod: nn.Module | None) -> None:
        nonlocal sharded
        if not isolate_vision or isolated_vision_groups:
            return
        vision_mods = _find_isolated_vision_modules(
            model,
            embed_backbone,
            lm_head_mod,
            root_reserved,
            ignored_params,
            underlying_model=underlying_model,
        )
        for vmod in vision_mods:
            vmod_left_out = _left_out((vmod,), root_reserved)
            vmod_splits = _uniform_dtype_split(vmod, vmod_left_out)
            for sub in vmod_splits:
                _shard(sub, reserved=root_reserved)
                sharded += 1
                isolated_vision_groups.append(sub)
            _shard(vmod, reserved=root_reserved)
            sharded += 1
            isolated_vision_groups.append(vmod)
            if vmod_splits:
                _unshard_with_layer(vmod, vmod_splits)
        if vision_mods and is_global_main_process():
            logger.info(
                f"    - Isolated {len(vision_mods)} vision/multimodal submodule(s) into dedicated FSDP2 group(s): "
                f"{[type(m).__name__ for m in vision_mods]}"
            )

    lm_head: nn.Module | None = None
    if layers is not None:
        head = find_mtp_head(model)
        trunk = [layer for layer in layers if layer is not head]
        layers = trunk if head is None else [*trunk, head]
        left_out = [_left_out((layer,), root_reserved) for layer in layers]
        splits = [_uniform_dtype_split(layer, scoped) for layer, scoped in zip(layers, left_out, strict=True)]
        per_unit = (
            layers_per_shard_group(reshard_after_forward, device_type=device_type)
            if layers_per_unit is None
            else layers_per_unit
        )
        layer_calls = module_calls(model)
        first_unit_layers = (
            env_non_negative_int("HALO_FSDP_FIRST_UNIT_LAYERS", 4)
            if (device_type == "cuda" and not reshard_after_forward and per_unit >= 12 and len(trunk) > 12)
            else None
        )
        max_unit_bytes = (
            env_non_negative_int("HALO_FSDP_MAX_UNIT_BYTES", 4 * (1024**3))
            if (device_type == "cuda" and not reshard_after_forward and layers_per_unit is None)
            else 0
        )
        units = _layer_units(
            trunk,
            splits,
            left_out,
            per_unit,
            [layer_calls.get(id(layer), 1) for layer in trunk],
            first_unit_layers=first_unit_layers,
            max_unit_bytes=max_unit_bytes,
        )
        if head is not None:
            units.append([len(trunk)])
        unit_roots: list[nn.Module] = []
        for unit in units:
            unit_layers = [layers[index] for index in unit]
            for index in unit:
                split_off += [type(module).__name__ for module in splits[index]]
                for module in splits[index]:
                    _shard(module, reserved=root_reserved)
            _shard(*unit_layers, reserved=root_reserved)
            if len(unit_layers) > 1:
                _install_unit_hooks(unit_layers)
            unit_roots.append(unit_layers[0])
            for index in unit:
                if splits[index]:
                    _unshard_with_layer(layers[index], splits[index])
            sharded += 1 + sum(len(splits[index]) for index in unit)
        if explicit_prefetch and len(unit_roots) > 1:
            for i in range(len(unit_roots) - 1):
                _set_forward_prefetch(unit_roots[i], [unit_roots[i + 1]], async_prefetch=async_prefetch)
            for i in range(1, len(unit_roots)):
                if hasattr(unit_roots[i], "set_modules_to_backward_prefetch"):
                    unit_roots[i].set_modules_to_backward_prefetch([unit_roots[i - 1]])
        if model is not embed_backbone and device_type == "cuda" and env_flag("HALO_FSDP_SHARD_LM_HEAD", True):
            lm_head = _find_untied_lm_head(model, embed_backbone, root_reserved, ignored_params)
        # Isolate vision/multimodal submodules BEFORE sharding ``embed_backbone`` (composites like
        # MuseGlimmerForConditionalGeneration place ``vision_tower`` inside ``embed_backbone = model.model``) and
        # before sharding ``model`` root so text-only steps never AllGather vision weights.
        _shard_isolated_vision(lm_head)
        _shard(embed_backbone, reserved=root_reserved)
        sharded += 1
        if explicit_prefetch and unit_roots:
            _set_forward_prefetch(embed_backbone, [unit_roots[0]], async_prefetch=async_prefetch)
        if lm_head is not None:
            _shard(lm_head, reserved=root_reserved)
            sharded += 1
            if explicit_prefetch and unit_roots:
                _set_forward_prefetch(unit_roots[-1], [lm_head], async_prefetch=async_prefetch)
            defer_lm_head_rs = not reshard_after_forward and env_flag("HALO_FSDP_DEFER_LM_HEAD_RS", False)
            _install_lm_head_backbone_hook(embed_backbone, lm_head, defer_post_backward=defer_lm_head_rs)
            if defer_lm_head_rs:
                _defer_lm_head_post_backward(lm_head)
        if split_off and is_global_main_process():
            logger.info(
                f"    - {len(split_off)} submodule(s) sharded as their own group for a uniform trainable "
                f"dtype per group: {sorted(set(split_off))}"
            )

    # With no reachable layer list the root is sharded anyway, or nothing would sync its gradients.
    _shard_isolated_vision(lm_head)
    if model is not embed_backbone or layers is None:
        _shard(model, reserved=IdentityParamSet())
        sharded += 1
        if (
            layers is not None
            and explicit_prefetch
            and unit_roots
            and model is not embed_backbone
            and env_flag("HALO_FSDP_PREFETCH_FIRST_UNIT", True)
        ):
            root_targets: list[nn.Module] = []
            if (
                isinstance(embed_backbone, FSDPModule)
                and embed_backbone._get_fsdp_state()._fsdp_param_group is not None
            ):
                root_targets.append(embed_backbone)
            root_targets.append(unit_roots[0])
            _set_forward_prefetch(model, root_targets, async_prefetch=async_prefetch)
            _install_root_prefetch_hook_if_paramless(model)

    if device_type == "cuda" and env_flag("HALO_FSDP_ASYNC_REDUCE_SCATTER", True):
        for group in fsdp2_param_groups(model):
            _install_async_reduce_scatter(group)

    if device_type == "cuda" and not reshard_after_forward and env_flag("HALO_FSDP_STATIC_ALLGATHER_BUF", False):
        vision_group_ids = {
            id(vmod._get_fsdp_state()._fsdp_param_group)
            for vmod in isolated_vision_groups
            if isinstance(vmod, FSDPModule) and vmod._get_fsdp_state()._fsdp_param_group is not None
        }
        for group in fsdp2_param_groups(model):
            if id(group) not in vision_group_ids:
                _install_static_all_gather_buffers(group)

    if isolated_vision_groups:
        _install_isolated_vision_media_unshard_hook(model, isolated_vision_groups, dp_mesh)

    if config_declares_multimodality(getattr(model, "config", None)):
        seen_agree: set[int] = set()
        for module in (*isolated_vision_groups, embed_backbone, model):
            if id(module) not in seen_agree:
                seen_agree.add(id(module))
                _agree_grad_presence_before_reducing(module)
    return sharded


def _apply_fsdp2(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    topology: str,
    ignored_params: list[nn.Parameter] | None = None,
    reshard_after_forward: bool = False,
) -> None:
    mp_policy = mixed_precision_policy(
        compute_dtype,
        fp32_reduce=fp32_reduce,
        cast_forward_inputs=_should_cast_forward_inputs(model),
    )
    label = "FULL_SHARD" if reshard_after_forward else "SHARD_GRAD_OP"

    if is_global_main_process():
        logger.info(f"  Applying FSDP2 for data parallelism ({label}, {topology}):")
        logger.info(f"    - DP group size: {dp_mesh.size()}")
        logger.info(f"    - Mixed precision: {mp_policy.param_dtype}")
        logger.info(f"    - reshard_after_forward: {reshard_after_forward}")
        logger.info(
            f"    - Decoder layers per shard group: "
            f"{layers_per_shard_group(reshard_after_forward, device_type=getattr(dp_mesh, 'device_type', None))}"
        )
        if not mp_policy.cast_forward_inputs:
            logger.info("    - cast_forward_inputs: False (model maintains an fp32 inter-layer residual)")
        if ignored_params:
            logger.info(f"    - Ignored params: {len(ignored_params)} (EP-module params and frozen dtype exclusions)")

    sharded = apply_fsdp2_per_layer(
        model,
        dp_mesh,
        mp_policy,
        reshard_after_forward,
        IdentityParamSet(ignored_params or ()),
    )

    if is_global_main_process():
        logger.info(f"  ✓ FSDP2 ({label}) applied for data parallelism ({sharded} shard groups)")


def _require_single_device_params(model: nn.Module) -> None:
    """Raise unless every param is on one device. The check is rank-local and the mesh construction after it
    collective, so one rank skipping instead would hang the others."""
    devices = {p.device for p in model.parameters()}
    if len(devices) > 1:
        raise RuntimeError(
            f"FSDP2 requires single-device modules, but this rank's model has parameters on "
            f"{sorted(str(d) for d in devices)}. This comes from device_map='auto'/offload; use "
            f"device_map=None under torchrun and let FSDP place the shards."
        )


def _broadcast_from_first_coordinate(tensor: torch.Tensor, mesh: DeviceMesh, dims: list[int]) -> None:
    """COLLECTIVE over ``mesh``'s groups along ``dims``, in order: ``tensor`` takes each group's first copy."""
    wire = tensor if tensor.is_contiguous() else tensor.contiguous()
    for dim in dims:
        group = mesh.get_group(dim)
        nccl_safe_broadcast(wire, src=dist.get_global_rank(group, 0), group=group)
    if wire is not tensor:
        tensor.copy_(wire)


def _start_replicas_identical(model: nn.Module, dp_mesh: DeviceMesh, replicated: IdentityParamSet) -> int:
    """COLLECTIVE over ``dp_mesh``: every parameter more than one DP rank holds a copy of takes the first copy; returns
    how many this rank broadcast. FSDP2, unlike DDP, broadcasts no module state and those copies only average
    gradients, so a tensor drawn per rank (a LoRA adapter, a new head row) stays different all run."""
    broadcast = 0
    with torch.no_grad():
        for param in model.parameters():
            data = param.data
            if isinstance(data, DTensor) and data.device_mesh == dp_mesh:
                tensor = to_local(data)
                dims = [dim for dim, placement in enumerate(data.placements) if placement.is_replicate()]
            elif param in replicated:
                tensor, dims = data, list(range(dp_mesh.ndim))
            else:
                continue
            # A group shares its shard index, so an empty shard (dim 0 narrower than the shard group) is empty on each.
            if dims and tensor.numel():
                _broadcast_from_first_coordinate(tensor, dp_mesh, dims)
                broadcast += 1
    return broadcast


def apply_fsdp2_for_dp(
    model: nn.Module,
    dp_size: int,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    ignored_params: list[nn.Parameter] | None = None,
    dp_group: dist.ProcessGroup | None = None,
    reshard_after_forward: bool = False,
    dp_replicate_size: int = 1,
    ignored_params_replicated: bool = False,
) -> bool:
    """Wrap ``model`` per unit of decoder layers for data-parallel grad sync in place; returns whether it ran.
    ``ignored_params`` (EP modules, frozen params of a dtype no trainable one shares) stay out;
    ``ignored_params_replicated`` declares each a whole copy on every DP rank. ``dp_replicate_size > 1`` shards within
    a domain, replicates across (HSDP)."""
    if dp_size <= 1:
        if is_global_main_process():
            logger.info("  Single GPU — skipping FSDP2")
        return False

    _require_single_device_params(model)

    dp_mesh = build_dp_mesh(dp_size, dp_replicate_size=dp_replicate_size, dp_group=dp_group)
    _apply_fsdp2(
        model,
        dp_mesh,
        compute_dtype=compute_dtype,
        fp32_reduce=fp32_reduce,
        topology=(
            f"HSDP {dp_replicate_size}×{dp_size // dp_replicate_size} (replicate×shard)"
            if dp_replicate_size > 1
            else "1D full-shard"
        ),
        ignored_params=ignored_params,
        reshard_after_forward=reshard_after_forward,
    )
    replicated = IdentityParamSet((ignored_params or ()) if ignored_params_replicated else ())
    broadcast = _start_replicas_identical(model, dp_mesh, replicated)
    if broadcast and is_global_main_process():
        logger.info(f"  ✓ {broadcast} replicated parameters start from their first copy")
    return True


def apply_fsdp2_for_tp(
    model: nn.Module,
    device_mesh: DeviceMesh,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    dp_size: int,
    ignored_params: list[nn.Parameter] | None = None,
    reshard_after_forward: bool = False,
) -> bool:
    """Wrap the DP dimension of a TP run over ``device_mesh``, the one its params are sharded on; returns whether it
    ran. ``dp_size`` is the caller's ``data_parallel_size``, never ``world // tp_size``. ``ignored_params`` are EP
    modules, which sync themselves."""
    if dp_size <= 1:
        logger.info("  DP=1 under TP: no FSDP2 wrap (DTensor and EP sync carry the gradients)")
        return False

    _require_single_device_params(model)

    if MeshDim.DP not in mesh_dim_names(device_mesh):
        raise RuntimeError(
            f"TP+DP (dp_size={dp_size}) requires a device mesh with a {MeshDim.DP!r} dimension, but the "
            f"model's mesh has {mesh_dim_names(device_mesh)}. Rebuild the mesh via "
            f"build_dp_tp_mesh — training without DP grad sync silently diverges."
        )

    _apply_fsdp2(
        model,
        device_mesh[MeshDim.DP],
        compute_dtype=compute_dtype,
        fp32_reduce=fp32_reduce,
        topology=f"DP×TP {dp_size}×{device_mesh[MeshDim.TP].size()}",
        ignored_params=ignored_params,
        reshard_after_forward=reshard_after_forward,
    )
    return True


def fsdp2_modules(model: nn.Module) -> list[FSDPModule]:
    """Every ``fully_shard``-wrapped module under ``model``, as a list so the per-window toggle can cache it."""
    return [module for module in model.modules() if isinstance(module, FSDPModule)]


def reshard_fsdp2_modules(model: nn.Module) -> None:
    """Re-register every FSDP2 module's sharded DTensor params before a state-dict API call (per-rank). An eval forward
    leaves the transient unsharded params registered: ``get_optimizer_state_dict`` maps params by identity
    (``KeyError: 0``) and ``set_model_state_dict`` would write into buffers the next unshard discards."""
    groups = fsdp2_param_groups(model)
    reactivate: list[Any] = []
    for group in groups:
        for fsdp_param in getattr(group, "fsdp_params", ()):
            if getattr(fsdp_param, "_halo_static_ag_active", False):
                fsdp_param._halo_static_ag_active = False
                reactivate.append(fsdp_param)
    try:
        for module in fsdp2_modules(model):
            module.reshard()
        # Groups that were already sharded skip free_unsharded_param inside module.reshard(); release retained
        # static storages explicitly so eval/checkpointing never holds extra unsharded weight buffers.
        release_fsdp2_static_all_gather_buffers(model, keep_enabled=False)
    finally:
        for fsdp_param in reactivate:
            fsdp_param._halo_static_ag_active = True


def fsdp2_param_groups(model: nn.Module) -> list[FSDPParamGroup]:
    """Each ``fully_shard`` module's parameter group, once each (a multi-layer unit's layers share one)."""
    groups = (module._get_fsdp_state()._fsdp_param_group for module in fsdp2_modules(model))
    return list({id(group): group for group in groups if group is not None}.values())


def _holds_unsharded_grad(group: FSDPParamGroup) -> bool:
    """Whether a parameter of ``group`` holds a gradient FSDP2 has not reduce-scattered onto its shard: autograd's
    on the unsharded parameter, or the accumulator a ``set_requires_gradient_sync(False)`` microstep keeps."""
    return any(
        hasattr(fsdp_param, "_unsharded_param")
        and (fsdp_param.unsharded_param.grad is not None or fsdp_param.unsharded_accumulated_grad is not None)
        for fsdp_param in group.fsdp_params
    )


def complete_fsdp2_post_backward(groups: list[FSDPParamGroup]) -> int:
    """COLLECTIVE where a group reduces: run FSDP2's post-backward on every group a finished backward left gathered or
    holding an unsharded gradient, then make the current stream wait on the reductions; returns how many
    reduce-scattered. Which groups reduce follows rank-local gradient state, so every rank must run each layer equally
    often per backward. A one-module group whose hooks run inside a reentrant checkpoint (a nested group inside a
    checkpointed layer, or a module whose call the checkpoint wraps) and which runs K>1 times in one backward gets
    FSDP2's post-backward hook in only one recompute. The others find it PRE_BACKWARD, re-gather it and accumulate into
    the unsharded gradient, and the root's final callback skips it as POST_BACKWARD: K-1 contributions never reach the
    sharded gradient, and the gathered params outlive the optimizer step. transformers' ``GradientCheckpointingLayer``
    checkpoints ``forward``, inside its own group's hooks, so each of its forwards is hooked. A multi-layer unit's group
    is finished by the callback's later visit. Since ``post_backward`` is idempotent and honours the window flags, this
    is a no-op wherever every forward was hooked."""
    pending = [group for group in groups if group.is_unsharded or _holds_unsharded_grad(group)]
    busy = [
        f"{group!r}: {group._training_state.name}" for group in pending if group._training_state != TrainingState.IDLE
    ]
    if busy:
        raise RuntimeError(
            f"complete_fsdp2_post_backward ran while FSDP2 groups were mid-pass ({busy[:4]}): it finishes a "
            f"backward whose root final callback has already run, never one in flight."
        )
    reducing = [group for group in pending if group.reduce_grads and _holds_unsharded_grad(group)]
    for group in pending:
        with group.use_training_state(TrainingState.IDLE):
            group.post_backward()
    # The root final callback's tail: each group's reduce and HSDP all-reduce, then the last reduce-scatter,
    # whose input buffer stays referenced until the stream has consumed it.
    for group in pending:
        group.finalize_backward()
    for comm_ctx in {id(group.comm_ctx): group.comm_ctx for group in groups}.values():
        _flush_pending_async_rs(comm_ctx)
    for comm_ctx in {id(group.comm_ctx): group.comm_ctx for group in pending}.values():
        reduce_scatter = comm_ctx.reduce_scatter_state
        if reduce_scatter is None:
            continue
        if reduce_scatter.event is not None:
            comm_ctx.device_handle.current_stream().wait_event(reduce_scatter.event)
        comm_ctx.reduce_scatter_state = None
    return len(reducing)


def reject_unfinished_fsdp2_backward(groups: list[FSDPParamGroup]) -> None:
    """Raise if a group's post-backward is undone after :func:`complete_fsdp2_post_backward`: an unreduced gradient is
    missing from what the clip and optimizer read, and a group left gathered feeds the next forward params the step
    never reached. Rank-local, so a leftover on some ranks raises there while peers wait in the next collective."""
    unreduced = [repr(group) for group in groups if group.reduce_grads and _holds_unsharded_grad(group)]
    gathered = [repr(group) for group in groups if group.reshard_after_backward and group.is_unsharded]
    pending_rs = [repr(group) for group in groups if getattr(group.comm_ctx, "_halo_pending_rs", None)]
    if not unreduced and not gathered and not pending_rs:
        return
    raise RuntimeError(
        f"FSDP2 post-backward left undone after complete_fsdp2_post_backward: {len(unreduced)} group(s) still "
        f"hold an unreduced gradient {unreduced[:4]}, {len(gathered)} armed to reshard are still gathered "
        f"{gathered[:4]}, and {len(pending_rs)} have unflushed async reduce-scatters {pending_rs[:4]}. Training on "
        f"would step sharded gradients missing those contributions. Either a backward ran outside the trainer's "
        f"training_step, or the FSDP2 internals the completion drives (FSDPParamGroup.post_backward and the unsharded "
        f"gradients it reduces) changed in torch {torch.__version__}."
    )
