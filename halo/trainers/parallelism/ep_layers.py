"""The model's EP layers and the per-run facts read off them. Layers and parameters are identified by module
membership, never by name, so shared experts and dense MLPs are not misclassified."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, ep_dispatch_capacity
from halo.distributed.expert_parallel.deepep.settings import EP_CAPACITY_DEDUP
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.env import env_flag
from halo.hardware import current_device
from halo.kernels.nemotron_mamba_memopt import nemotron_mamba_memopt_enabled
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.moe.config_fields import has_routed_experts
from halo.runtime.allocator import configure_cuda_allocator
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.trainer_rules import reject_ep_gradient_checkpointing

logger = logging.getLogger(__name__)


def uses_reentrant_checkpointing(parallelism_config, model_config) -> bool:
    """CP's all-to-alls do not survive non-reentrant recompute, EP's DeepEP barriers desync under it, and a MoE's
    near-tie pick can flip and change routing shapes, which it rejects. PP is the exception: reentrant runs the forward
    in no_grad, so FSDP2 registers no pre-backward hooks."""
    if parallelism_config.is_pp_mode:
        return False
    return parallelism_config.has_ep_group or parallelism_config.is_cp_mode or has_routed_experts(model_config)


def resolve_use_reentrant(parallelism_config, model_config, configured: bool | None) -> bool | None:
    """``True`` where :func:`uses_reentrant_checkpointing` requires it, warning when that overrides ``False``."""
    if not uses_reentrant_checkpointing(parallelism_config, model_config):
        return configured
    if configured is False and is_global_main_process():
        logger.warning(
            "Expert/Context Parallelism and MoE routing use use_reentrant=True for gradient "
            "checkpointing; overriding the configured use_reentrant=False. CP's sequence "
            "all-to-alls do not survive non-reentrant recompute, and a recomputed router may "
            "route differently, which non-reentrant checkpointing rejects; non-reentrant is "
            "validated only under pipeline parallelism, which requires it."
        )
    return True


def apply_checkpointing_args(training_args, checkpointing_kwargs: dict, *, enabled: bool | None = None) -> None:
    """Write the checkpoint kwargs, and ``enabled`` when given, under both of transformers' spellings.
    ``TrainingArguments`` mirrors ``gradient_checkpointing*`` and ``activation_checkpointing*`` only at construction:
    its Trainer reads the second pair in ``train()``, TRL the first."""
    training_args.gradient_checkpointing_kwargs = checkpointing_kwargs
    training_args.activation_checkpointing_kwargs = checkpointing_kwargs
    if enabled is not None:
        training_args.gradient_checkpointing = enabled
        training_args.activation_checkpointing = enabled


def require_ep_config(ep_config):
    """Raise on a path that only runs with EP layers present: without ``ep_config`` every process group would come back
    ``None``, turning each collective into a silent no-op."""
    if ep_config is None:
        raise RuntimeError(
            "EP state is required on this path but no EPConfig was captured: _configure_distributed_modes "
            "must capture it from a model carrying EP layers first."
        )
    return ep_config


def _resolve_rank_uniform_tokens(
    local_tokens: int,
    device: torch.device,
    token_sync_spec: tuple[object, int] | None,
) -> int:
    """Resolve a rank-uniform token count across an EP dispatch group by sharing DeepEP's ``capacity_scope``."""
    if token_sync_spec is None:
        return local_tokens
    dispatch_group, top_k = token_sync_spec
    if dispatch_group is None or top_k <= 0 or not dist.is_initialized():
        return local_tokens
    if not (EP_CAPACITY_DEDUP and capacity_scope.open_forwards > 0):
        return local_tokens
    if dist.get_world_size(dispatch_group) <= 1:
        return local_tokens
    gid = id(dispatch_group)
    cached = capacity_scope.lookup(gid, top_k, expected_local_tokens=local_tokens)
    if cached is not None:
        return cached
    cap = torch.empty((1,), device=device, dtype=torch.int64).fill_(int(local_tokens))
    dist.all_reduce(cap, op=dist.ReduceOp.MAX, group=dispatch_group)
    needed = ep_dispatch_capacity(int(cap.item()))
    capacity_scope.store(dispatch_group, gid, top_k, needed)
    return needed


def _make_token_sync_fn(token_sync_spec: tuple[object, int]) -> Callable[[int, torch.device], int]:
    def _sync(local_tokens: int, device: torch.device) -> int:
        return _resolve_rank_uniform_tokens(local_tokens, device, token_sync_spec)

    _sync._token_sync_spec = token_sync_spec
    return _sync


def _resolve_ep_adaptive_gc_thresholds(ep_config, parallelism_config) -> tuple[int, int]:
    """Return ``(direct_max_tokens, selective_max_tokens)`` for ZeRO-2 EP on >=120 GiB GPUs, else ``(0, 0)``."""
    if not (
        env_flag("HALO_EP_ADAPTIVE_GC", True)
        and ep_config is not None
        and getattr(ep_config, "ep_size", 0) > 1
        and not parallelism_config.is_pp_mode
        and not parallelism_config.fsdp_reshard_after_forward
        and torch.cuda.is_available()
    ):
        return 0, 0
    total_gib = torch.cuda.get_device_properties(current_device()).total_memory / (1024**3)
    if total_gib < 120.0:
        return 0, 0
    direct_max_tokens = 8192
    selective_max_tokens = 24576 if total_gib >= 170.0 else 16384
    return direct_max_tokens, selective_max_tokens


def _resolve_ep_high_gc_budget(
    ep_config, parallelism_config, direct_max_tokens: int, selective_max_tokens: int
) -> tuple[int, int]:
    """Return ``(high_max_tokens, high_max_layers)`` for HBM-budgeted Attn+MoE direct-grad on >=120 GiB ZeRO-2 EP GPUs."""
    if not (
        direct_max_tokens > 0
        and env_flag("HALO_EP_ADAPTIVE_GC", True)
        and ep_config is not None
        and getattr(ep_config, "ep_size", 0) > 1
        and not parallelism_config.is_pp_mode
        and not parallelism_config.fsdp_reshard_after_forward
        and torch.cuda.is_available()
    ):
        return 0, 0
    total_gib = torch.cuda.get_device_properties(current_device()).total_memory / (1024**3)
    if total_gib < 120.0:
        return 0, 0
    # Bound high-tier uncheckpointed token budget by device HBM (32k on ~140 GiB H200, 48k on >=170 GiB B200/B300)
    # so larger variable-length or large-batch forwards drop safely into RecomputeScope checkpointing without OOM.
    high_max_tokens = 49152 if total_gib >= 170.0 else 32768
    if high_max_tokens <= max(direct_max_tokens, selective_max_tokens):
        return 0, 0
    return high_max_tokens, 29


def _resolve_ep_high_mamba_budget(ep_config, parallelism_config, high_max_tokens: int) -> int:
    """Return ``high_mamba_max_layers`` for budgeted Mamba-2 direct-grad up to ``high_max_tokens`` on >=120 GiB
    ZeRO-2 EP GPUs, else ``0``."""
    if not (
        high_max_tokens > 0
        and env_flag("HALO_EP_ADAPTIVE_GC", True)
        and ep_config is not None
        and getattr(ep_config, "ep_size", 0) > 1
        and not parallelism_config.is_pp_mode
        and not parallelism_config.fsdp_reshard_after_forward
        and torch.cuda.is_available()
    ):
        return 0
    total_gib = torch.cuda.get_device_properties(current_device()).total_memory / (1024**3)
    if total_gib < 120.0:
        return 0
    return 23 if (total_gib >= 170.0 or nemotron_mamba_memopt_enabled()) else 0


class EPLayersMixin:
    # ``id(param)`` sets by name. FSDP2 replaces the Parameter objects it manages, so a set taken before
    # the wrap names dead objects: the wrap clears them all.
    _param_id_caches: dict[str, set[int]]

    def _ep_layers(self) -> list[EPMoELayerBase]:
        """Memoized per model object, since it is read every logging step and save. Module objects survive the FSDP2
        wrap (``fully_shard`` swaps their class in place), so unlike the id sets it needs no clearing."""
        model, layers = getattr(self, "_ep_layers_of", (None, None))
        if model is not self.model:
            layers = [layer for _name, layer in named_ep_layers(self.model)]
            self._ep_layers_of = (self.model, layers)
        return layers

    def _memoized_param_ids(self, key: str, build: Callable[[], set[int]]) -> set[int]:
        if key not in self._param_id_caches:
            self._param_id_caches[key] = build()
        return self._param_id_caches[key]

    def _get_ep_param_ids(self) -> set[int]:
        """Ids of every EP layer's parameters, the replicated router and shared expert included."""
        return self._memoized_param_ids(
            "ep", lambda: {id(param) for layer in self._ep_layers() for param in layer.parameters()}
        )

    def _get_sharded_expert_param_ids(self) -> set[int]:
        """Expert-bucket membership; a replicated parameter would be over-counted there. ep1 FSDP-managed experts are
        left out: they are normed over their FSDP shard group, and the expert legs reduce nothing at ep1."""
        return self._memoized_param_ids(
            "sharded_experts",
            lambda: {
                id(param)
                for layer in self._ep_layers()
                if not layer.ep_config.experts_fsdp_managed
                for _name, param in layer.expert_named_params()
                if param is not None
            },
        )

    def _install_ep_gradient_checkpointing(self) -> None:
        """Enabled here rather than by HF: EP's recompute must replay the checkpoint frame's dispatch/combine results
        rather than issue a second DeepEP cycle."""
        configure_cuda_allocator()
        ep_layers = self._ep_layers()
        if not ep_layers:
            return
        config = self.parallelism_config
        # Combine and cross-replica grad-sync are different-membership collectives, hence deferred averaging.
        if config.num_ep_groups > 1 and not config.is_expert_tp_mode:
            # Outside the logging gate, so a missing EP config raises on every rank rather than rank 0 alone.
            deferred_dp = require_ep_config(self._ep_config).is_deferred_dp
            if deferred_dp and is_global_main_process():
                scope = "node-local across domains" if config.ep_scope == "node" else "cross-node"
                logger.info(
                    f"Multi-group EP ({scope}, {config.num_ep_groups} EP groups, "
                    f"ep_group_size={config.ep_group_size}): cross-replica DP average deferred to a "
                    "post-backward sweep (EP-group FSDP + DeepEP combine only during backward)."
                )
        if not self.args.gradient_checkpointing:
            return
        reject_ep_gradient_checkpointing(ep_layers)
        gc_kwargs = self.args.gradient_checkpointing_kwargs or {}
        model_config = getattr(self._top_level_model(), "config", None)
        use_reentrant = resolve_use_reentrant(config, model_config, gc_kwargs.get("use_reentrant"))
        # Explicit where nothing forces reentrancy too: the PP stage's checkpoint takes the value as given.
        gc_kwargs = {**gc_kwargs, "use_reentrant": bool(use_reentrant)}
        direct_max_tokens, selective_max_tokens = _resolve_ep_adaptive_gc_thresholds(self._ep_config, config)
        high_max_tokens, high_max_layers = _resolve_ep_high_gc_budget(
            self._ep_config, config, direct_max_tokens, selective_max_tokens
        )
        high_mamba_max_layers = _resolve_ep_high_mamba_budget(self._ep_config, config, high_max_tokens)
        gc_extra: dict[str, object] = {}
        if direct_max_tokens > 0:
            gc_extra["direct_max_tokens"] = direct_max_tokens
        if selective_max_tokens > 0:
            gc_extra["selective_max_tokens"] = selective_max_tokens
        if high_max_tokens > 0 and high_max_layers > 0:
            gc_extra["high_max_tokens"] = high_max_tokens
            gc_extra["high_max_layers"] = high_max_layers
            if high_mamba_max_layers > 0:
                gc_extra["high_mamba_max_layers"] = high_mamba_max_layers
        if gc_extra:
            first_disp = getattr(ep_layers[0], "dispatcher", None)
            first_group = getattr(first_disp, "dispatch_group", None)
            first_topk = int(getattr(ep_layers[0], "top_k", 0) or 0)
            if first_group is not None and first_topk > 0:
                gc_extra["token_sync_fn"] = _make_token_sync_fn((first_group, first_topk))
        enable_scoped_gradient_checkpointing(self.model, gradient_checkpointing_kwargs=gc_kwargs, **gc_extra)
        # TRL's disable_gradient_checkpointing context manager re-enables GC from these kwargs on exit. Left on,
        # transformers' Trainer re-installs a bare checkpoint in train().
        apply_checkpointing_args(self.args, gc_kwargs, enabled=False)
