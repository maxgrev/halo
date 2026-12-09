"""The trainer spine every distributed trainer composes before its TRL/HF base; each concern lives in a sibling
module."""

import gc
import logging
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.data_loader import DataLoaderDispatcher, DataLoaderShard
from accelerate.utils import send_to_device

from halo.checkpoint.parallel.adapters import reject_adapters_over_drawn_weights
from halo.checkpoint.parallel.ep import reject_unmergeable_ep_sharded_save
from halo.configs.script_arguments import DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS
from halo.distributed.expert_parallel.deepep.backends import free_retired_ep_buffers, free_unclaimed_ep_buffers
from halo.distributed.expert_parallel.deepep.capacity import (
    capacity_scope,
    layers_need_capacity_allreduce,
    register_forward_generation_hook,
)
from halo.distributed.expert_parallel.moe_layer.expert_lora import (
    install_ep_aware_disable_adapter,
    model_has_expert_lora,
)
from halo.distributed.expert_parallel.moe_layer.grad_sync import deferred_expert_wgrad_scope
from halo.distributed.fsdp import prefetch_fsdp2_root_for_next_step, reshard_fsdp2_modules
from halo.distributed.parallelism_rules import (
    reject_cross_domain_determinism,
    reject_custom_parallelism_under_accelerate,
)
from halo.distributed.rank_uniform_env import agree_rank_uniform_env
from halo.env import env_flag, env_non_negative_int, env_positive_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.dispatch import (
    sanitize_liger_config,
    trl_reapplication_config,
    warn_if_flce_unreachable,
)
from halo.model_loading.parallel.frozen_models import (
    PREFERENCE_REFERENCE_ALTERNATIVES,
    ReferenceAlternatives,
    warn_unparallelized_reference,
)
from halo.model_loading.parallel.peft_setup import (
    apply_cp_adapter_trainability,
    apply_expert_lora_trainability,
    verify_adapters_trainable,
)
from halo.models.attention.sdpa_flex_sliding import reject_full_determinism_after_warmup
from halo.models.families.qwen4_exp.forwards import verify_qwen4_exp_patched
from halo.models.gradient_checkpointing import _dense_gc_reserve_gib, install_dense_budgeted_gc
from halo.models.introspection.config_access import (
    ROUTER_AUX_FIELDS,
    SPECIAL_TOKEN_ID_FIELDS,
    restore_config_fields,
    set_config_field_run_scoped,
    snapshot_config_fields,
)
from halo.models.introspection.context_window import bounded_row_length
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.introspection.unwrapping import find_peft_model, unwrap_framework_wrappers
from halo.models.moe.config_fields import resolve_active_router_aux_loss_coef
from halo.models.moe.router_logits import mark_router_logits_forced_off
from halo.optimizers.registry import (
    NAMED_OPTIMIZER_BUILDERS,
    optim_name,
)
from halo.runtime.collectives import barrier
from halo.runtime.filesystem import verify_output_filesystem_sharing
from halo.runtime.ranks import (
    get_global_rank,
    get_global_world_size,
    is_global_main_process,
)
from halo.trainers.construction.accelerator import AcceleratorMixin, accelerate_manages_ddp, accelerate_manages_fsdp
from halo.trainers.construction.ctor_slots import get_ctor_model_and_config
from halo.trainers.construction.optimizer_selection import build_optimizer, resolve_bf16_optimizer
from halo.trainers.construction.trainer_rules import (
    INERT_AUX_LOSS_DETAIL,
    reject_hybrid_cp_training,
    reject_inert_aux_loss_balancing,
    reject_reference_sinks_mismatch,
    reject_stock_adamw_on_mixed_params,
    reject_sync_ref_model_on_sharded_policy,
    reject_trainer_router_aux_loss_coef,
    reject_unreachable_mtp_term,
    reject_unreloadable_best_model,
    reject_unsaveable_external_tables,
    verify_lowp_conversion,
)
from halo.trainers.construction.training_args_overrides import (
    align_save_on_each_node,
    disable_trl_liger,
    uses_evaluation,
)
from halo.trainers.loop.checkpointing import CheckpointingMixin
from halo.trainers.loop.dataloaders import DataParallelLoaderMixin
from halo.trainers.loop.evaluation import EvaluationMixin
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.metrics.token_metrics import TokenMetricsMixin
from halo.trainers.parallelism.adapter_rules import (
    reject_expert_lora_peft_conflicts,
    reject_lora_under_tp,
    reject_peft_lora_in_ep_layers,
    reject_peft_model_below_fsdp2_root,
    reject_unexportable_tied_embedding_lora,
    reject_unmergeable_expert_lora_save,
    reject_unrealized_expert_lora,
    reject_unsaved_grown_vocabulary,
)
from halo.trainers.parallelism.ep_layers import EPLayersMixin, apply_checkpointing_args, resolve_use_reentrant
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from halo.trainers.parallelism.mode_setup import ModeSetupMixin, reject_unsynced_trainable_params
from halo.trainers.parallelism.pipeline_rules import reject_pp_named_optimizer
from halo.trainers.parallelism.pipeline_trainer import PipelineTrainerMixin
from halo.trainers.parallelism.tp_leader import TPLeaderBroadcastMixin

logger = logging.getLogger(__name__)

# Peak-allocated device fraction: a rank this close to full after the first optimizer step OOMs on a later backward.
MEMORY_MARGIN_WARN_RATIO = 0.92
# Must match halo.models.families.nemotron_h.ALL_ONES_MASK_VERSION_ATTR without eagerly importing model-family patches.
ALL_ONES_MASK_VERSION_ATTR = "_halo_all_ones_version"
# Version-checked CPU metadata stamped onto CUDA-transferred batch tensors to avoid per-step GPU metric kernels/syncs.
CPU_MASK_SUM_VERSION_ATTR = "_halo_cpu_mask_sum"
CPU_UNMASKED_COUNT_VERSION_ATTR = "_halo_cpu_unmasked_count"
CPU_CU_SEQLENS_VERSION_ATTR = "_halo_cpu_cu_seqlens"
CPU_GROUP_SIZE_VERSION_ATTR = "_halo_cpu_group_size"
_EXTRA_CPU_MASK_KEYS = ("prompt_attention_mask", "completion_attention_mask")
_MAX_CPU_PRECOUNT_NUMEL = 1_048_576
_MAX_CPU_CU_SEQLENS_NUMEL = 4096
_STAMPING_LOADER_CLASSES: dict[type, type] = {}


def _is_cpu_all_ones_2d_mask(mask: Any) -> bool:
    return (
        isinstance(mask, torch.Tensor)
        and mask.device.type == "cpu"
        and mask.ndim == 2
        and mask.numel() > 0
        and (bool(mask.all()) if mask.dtype == torch.bool else bool((mask == 1).all()))
    )


def _all_cpu_tensors_pinned(obj: Any) -> bool:
    """True when ``obj`` contains at least one CPU tensor and every CPU tensor in it is page-locked (pinned)."""
    found_cpu = False

    def _walk(item: Any) -> bool:
        nonlocal found_cpu
        if isinstance(item, torch.Tensor):
            if item.device.type == "cpu":
                found_cpu = True
                return item.is_pinned()
            return True
        if isinstance(item, Mapping):
            return all(_walk(v) for v in item.values())
        if isinstance(item, (list, tuple)):
            return all(_walk(v) for v in item)
        return True

    return _walk(obj) and found_cpu


def _extract_batch_cpu_stamps(batch: Any, *, include_metric_counts: bool) -> dict[str, Any] | None:
    """Inspect a CPU batch before device transfer and capture version-checked metadata (all-ones mask, mask sum,
    unmasked label count, small 1D ``cu_seq_lens_q``) so CUDA training steps avoid GPU metric kernels and D2H syncs."""
    if not isinstance(batch, Mapping):
        return None
    stamps: dict[str, Any] = {}
    mask = batch.get("attention_mask")
    if isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.ndim == 2 and mask.numel() > 0:
        if (
            include_metric_counts
            and mask.numel() <= _MAX_CPU_PRECOUNT_NUMEL
            and not mask.is_floating_point()
            and not mask.is_complex()
        ):
            mask_sum = int(mask.sum())
            stamps["mask_sum"] = (tuple(mask.shape), mask.dtype, mask_sum)
            if mask_sum == mask.numel() and (mask.dtype == torch.bool or bool((mask == 1).all())):
                stamps["all_ones"] = (tuple(mask.shape), mask.dtype)
        elif _is_cpu_all_ones_2d_mask(mask):
            stamps["all_ones"] = (tuple(mask.shape), mask.dtype)
    elif (
        isinstance(mask, torch.Tensor)
        and mask.ndim == 2
        and mask.numel() > 0
        and not mask.is_inference()
    ):
        if getattr(mask, ALL_ONES_MASK_VERSION_ATTR, None) == mask._version:
            stamps["all_ones"] = (tuple(mask.shape), mask.dtype)
        existing_sum = getattr(mask, CPU_MASK_SUM_VERSION_ATTR, None)
        if existing_sum is not None and existing_sum[0] == mask._version:
            stamps["mask_sum"] = (tuple(mask.shape), mask.dtype, existing_sum[1])

    if include_metric_counts:
        input_ids = batch.get("input_ids")
        labels = batch.get("labels")
        if (
            isinstance(labels, torch.Tensor)
            and isinstance(input_ids, torch.Tensor)
            and labels.shape == input_ids.shape
            and labels.numel() <= _MAX_CPU_PRECOUNT_NUMEL
        ):
            if labels.device.type == "cpu":
                stamps["unmasked_count"] = (
                    tuple(labels.shape),
                    labels.dtype,
                    int((labels != LABEL_IGNORE_INDEX).sum()),
                )
            elif not labels.is_inference():
                existing_unmasked = getattr(labels, CPU_UNMASKED_COUNT_VERSION_ATTR, None)
                if existing_unmasked is not None and existing_unmasked[0] == labels._version:
                    stamps["unmasked_count"] = (tuple(labels.shape), labels.dtype, existing_unmasked[1])

        cu_seq_lens = batch.get("cu_seq_lens_q")
        if isinstance(cu_seq_lens, torch.Tensor) and cu_seq_lens.ndim == 1 and 0 < cu_seq_lens.numel() <= _MAX_CPU_CU_SEQLENS_NUMEL:
            if cu_seq_lens.device.type == "cpu":
                stamps["cu_seq_lens_q"] = (
                    tuple(cu_seq_lens.shape),
                    cu_seq_lens.dtype,
                    cu_seq_lens.detach().clone(),
                )
            elif not cu_seq_lens.is_inference():
                existing_cu = getattr(cu_seq_lens, CPU_CU_SEQLENS_VERSION_ATTR, None)
                if existing_cu is not None and existing_cu[0] == cu_seq_lens._version:
                    stamps["cu_seq_lens_q"] = (tuple(cu_seq_lens.shape), cu_seq_lens.dtype, existing_cu[1])

        for extra_key in _EXTRA_CPU_MASK_KEYS:
            extra_mask = batch.get(extra_key)
            if (
                isinstance(extra_mask, torch.Tensor)
                and extra_mask.ndim == 2
                and 0 < extra_mask.numel() <= _MAX_CPU_PRECOUNT_NUMEL
                and not extra_mask.is_floating_point()
                and not extra_mask.is_complex()
            ):
                if extra_mask.device.type == "cpu":
                    stamps[f"mask_sum:{extra_key}"] = (
                        tuple(extra_mask.shape),
                        extra_mask.dtype,
                        int(extra_mask.sum()),
                    )
                elif not extra_mask.is_inference():
                    existing = getattr(extra_mask, CPU_MASK_SUM_VERSION_ATTR, None)
                    if existing is not None and existing[0] == extra_mask._version:
                        stamps[f"mask_sum:{extra_key}"] = (tuple(extra_mask.shape), extra_mask.dtype, existing[1])

        group_size = batch.get("group_size")
        if isinstance(group_size, torch.Tensor) and group_size.ndim == 1 and 0 < group_size.numel() <= _MAX_CPU_CU_SEQLENS_NUMEL:
            if group_size.device.type == "cpu":
                stamps["group_size"] = (
                    tuple(group_size.shape),
                    group_size.dtype,
                    group_size.detach().clone(),
                )
            elif not group_size.is_inference():
                existing_gs = getattr(group_size, CPU_GROUP_SIZE_VERSION_ATTR, None)
                if existing_gs is not None and existing_gs[0] == group_size._version:
                    stamps["group_size"] = (tuple(group_size.shape), group_size.dtype, existing_gs[1])

    return stamps or None


def _apply_batch_cpu_stamps(batch: Any, stamps: dict[str, Any] | None) -> None:
    if not stamps or not isinstance(batch, Mapping):
        return
    all_ones = stamps.get("all_ones")
    mask_sum = stamps.get("mask_sum")
    if all_ones is not None or mask_sum is not None:
        gpu_mask = batch.get("attention_mask")
        if isinstance(gpu_mask, torch.Tensor) and not gpu_mask.is_inference():
            if all_ones is not None and tuple(gpu_mask.shape) == all_ones[0] and gpu_mask.dtype == all_ones[1]:
                setattr(gpu_mask, ALL_ONES_MASK_VERSION_ATTR, gpu_mask._version)
            if mask_sum is not None and tuple(gpu_mask.shape) == mask_sum[0] and gpu_mask.dtype == mask_sum[1]:
                setattr(gpu_mask, CPU_MASK_SUM_VERSION_ATTR, (gpu_mask._version, mask_sum[2]))

    unmasked = stamps.get("unmasked_count")
    if unmasked is not None:
        gpu_labels = batch.get("labels")
        if (
            isinstance(gpu_labels, torch.Tensor)
            and not gpu_labels.is_inference()
            and tuple(gpu_labels.shape) == unmasked[0]
            and gpu_labels.dtype == unmasked[1]
        ):
            setattr(gpu_labels, CPU_UNMASKED_COUNT_VERSION_ATTR, (gpu_labels._version, unmasked[2]))

    cu_stamp = stamps.get("cu_seq_lens_q")
    if cu_stamp is not None:
        gpu_cu = batch.get("cu_seq_lens_q")
        if (
            isinstance(gpu_cu, torch.Tensor)
            and not gpu_cu.is_inference()
            and tuple(gpu_cu.shape) == cu_stamp[0]
            and gpu_cu.dtype == cu_stamp[1]
        ):
            setattr(gpu_cu, CPU_CU_SEQLENS_VERSION_ATTR, (gpu_cu._version, cu_stamp[2]))

    for extra_key in _EXTRA_CPU_MASK_KEYS:
        extra_stamp = stamps.get(f"mask_sum:{extra_key}")
        if extra_stamp is not None:
            gpu_extra = batch.get(extra_key)
            if (
                isinstance(gpu_extra, torch.Tensor)
                and not gpu_extra.is_inference()
                and tuple(gpu_extra.shape) == extra_stamp[0]
                and gpu_extra.dtype == extra_stamp[1]
            ):
                setattr(gpu_extra, CPU_MASK_SUM_VERSION_ATTR, (gpu_extra._version, extra_stamp[2]))

    gs_stamp = stamps.get("group_size")
    if gs_stamp is not None:
        gpu_gs = batch.get("group_size")
        if (
            isinstance(gpu_gs, torch.Tensor)
            and not gpu_gs.is_inference()
            and tuple(gpu_gs.shape) == gs_stamp[0]
            and gpu_gs.dtype == gs_stamp[1]
        ):
            setattr(gpu_gs, CPU_GROUP_SIZE_VERSION_ATTR, (gpu_gs._version, gs_stamp[2]))


def _stamp_all_ones_mask(batch: Any, mask_shape: tuple[int, ...] | None, mask_dtype: torch.dtype | None) -> None:
    if mask_shape is None or mask_dtype is None:
        return
    _apply_batch_cpu_stamps(batch, {"all_ones": (mask_shape, mask_dtype)})


def _wrap_dataloader_stamp_all_ones_mask(loader: Any) -> Any:
    """Wrap an accelerate ``DataLoaderShard`` so CPU batches are inspected right before ``send_to_device``:
    - Stamps ``ALL_ONES_MASK_VERSION_ATTR`` on all-ones 2D ``attention_mask`` tensors (avoiding GPU-to-CPU sync in
      ``_maybe_fast_mask``).
    - On CUDA transfers, stamps version-checked CPU token counts (``attention_mask`` sum, ``labels`` unmasked count)
      and small 1D ``cu_seq_lens_q`` copies (avoiding per-step GPU metric kernels and D2H syncs).
    - Uses ``non_blocking=True`` when transferring page-locked (pinned) CPU tensors to CUDA."""
    if not env_flag("HALO_CPU_PRECHECK_ATTENTION_MASK", True):
        return loader
    if getattr(loader, "_halo_stamps_all_ones_mask", False):
        return loader
    if not isinstance(loader, DataLoaderShard) or isinstance(loader, DataLoaderDispatcher):
        return loader
    if getattr(loader, "device", None) is None:
        return loader

    base_cls = type(loader)
    subcls = _STAMPING_LOADER_CLASSES.get(base_cls)
    if subcls is None:

        class _AllOnesMaskStampingLoader(base_cls):
            _halo_stamps_all_ones_mask = True

            def __iter__(self):
                target_device = self.device
                if target_device is None or not env_flag("HALO_CPU_PRECHECK_ATTENTION_MASK", True):
                    yield from super().__iter__()
                    return
                target_is_cuda = isinstance(target_device, torch.device) and target_device.type == "cuda"
                if not target_is_cuda and isinstance(target_device, str):
                    target_is_cuda = target_device.startswith("cuda")
                base_non_blocking = getattr(self, "non_blocking", False)
                allow_pinned_async = target_is_cuda and env_flag("HALO_NON_BLOCKING_H2D", True)
                self.device = None
                try:
                    for batch in super().__iter__():
                        stamps = _extract_batch_cpu_stamps(batch, include_metric_counts=target_is_cuda)
                        non_blocking = base_non_blocking or (allow_pinned_async and _all_cpu_tensors_pinned(batch))
                        batch = send_to_device(batch, target_device, non_blocking=non_blocking)
                        if stamps is not None:
                            _apply_batch_cpu_stamps(batch, stamps)
                        yield batch
                finally:
                    self.device = target_device

        _AllOnesMaskStampingLoader.__name__ = f"_AllOnesMaskStamping{base_cls.__name__}"
        _STAMPING_LOADER_CLASSES[base_cls] = _AllOnesMaskStampingLoader
        subcls = _AllOnesMaskStampingLoader

    wrapped = object.__new__(subcls)
    wrapped.__dict__.update(loader.__dict__)
    return wrapped


def thin_memory_margin_message(peak_bytes: int, total_bytes: int, rank: int) -> str | None:
    if total_bytes <= 0 or peak_bytes < MEMORY_MARGIN_WARN_RATIO * total_bytes:
        return None
    gib = 1024**3
    return (
        f"RANK {rank}: peak allocated {peak_bytes / gib:.1f} GiB is {peak_bytes / total_bytes:.0%} of "
        f"the device's {total_bytes / gib:.1f} GiB after the first optimizer step — "
        f"{(total_bytes - peak_bytes) / gib:.1f} GiB of margin for the rest of the run. Later batches "
        f"routinely peak higher (routing skew on MoE, longer packed rows), so expect an OOM mid-run: "
        f"lower per_device_train_batch_size (scale gradient_accumulation_steps to keep the effective "
        f"batch), or shrink max_length."
    )


def verify_no_meta_tensors(model: nn.Module) -> None:
    """Raise on parameters or buffers still on meta at placement: allocating one would train or score uninitialized
    memory that differs per rank (a zero ``inv_freq`` degenerates RoPE to NoPE at a plausible loss)."""
    meta_buffer_names = []
    meta_param_names = []
    for name, module in model.named_modules():
        for attr_name, buf in module._buffers.items():
            if buf is not None and buf.device.type == "meta":
                meta_buffer_names.append(f"{name}.{attr_name}" if name else attr_name)
        for attr_name, param in module._parameters.items():
            if param is not None and param.device.type == "meta":
                meta_param_names.append(f"{name}.{attr_name}" if name else attr_name)

    if meta_param_names:
        raise RuntimeError(
            f"{len(meta_param_names)} model PARAMETER(s) reached device placement still on the "
            f"meta device, so they hold no weights at all: {meta_param_names[:20]}. Training them "
            f"would optimize uninitialized memory that also differs across ranks. The checkpoint "
            f"load lost these tensors — check the loader's key mapping, or load with "
            f"ep_lazy_loading=False to route through from_pretrained."
        )

    if meta_buffer_names:
        raise RuntimeError(
            f"{len(meta_buffer_names)} model BUFFER(s) reached device placement still on the "
            f"meta device, so they hold no values at all: {meta_buffer_names[:20]}. Allocating "
            f"them would run on uninitialized memory that also differs across ranks. The load "
            f"path skipped finalize_loaded_model, or this buffer belongs to a family its fixes "
            f"do not recompute — extend the _ROTARY_FIXERS / _NON_PERSISTENT_FIXERS chains that "
            f"finalize_loaded_model runs."
        )


def _parallelism_log_fields(config, ep_config, has_ep_layers: bool) -> dict[str, float]:
    fields = {"parallelism/dp_size": config.data_parallel_size}
    if config.has_ep_group and config.is_tp_mode:
        fields["parallelism/ep_tp_mode"] = 1.0
    elif config.has_ep_group and config.is_cp_mode:
        fields["parallelism/ep_cp_mode"] = 1.0
    if config.is_tp_mode:
        fields["parallelism/tp_size"] = config.tp_size
    if has_ep_layers:
        fields["parallelism/ep_size"] = config.ep_size
        fields["parallelism/num_ep_groups"] = getattr(ep_config, "num_ep_groups", 1)
        if config.use_grouped_gemm and not config.has_ep_group:
            fields["parallelism/grouped_gemm_only"] = 1.0
    if config.is_expert_tp_mode:
        fields["parallelism/expert_tp_size"] = config.expert_tp_size
        fields["parallelism/ep_group_size"] = config.ep_group_size
    if config.is_cp_mode:
        fields["parallelism/cp_size"] = config.cp_size
    return fields


class DistributedTrainerMixin(
    AcceleratorMixin,
    CheckpointingMixin,
    DataParallelLoaderMixin,
    EPLayersMixin,
    EvaluationMixin,
    GradientClippingMixin,
    GradientSyncMixin,
    ModeSetupMixin,
    NonFiniteStepGuardMixin,
    PipelineTrainerMixin,
    TokenMetricsMixin,
    TPLeaderBroadcastMixin,
):
    """EP/CP/TP/PP machinery for a TRL/HF trainer: call ``_init_distributed_config()`` before ``super().__init__()``
    and ``_configure_distributed_modes()`` after it. No trainer refuses EP, ETP or TP; CP and PP run only where
    declared below. ``cp_config`` is set only under CP, ``_ep_config`` whenever the model carries EP layers."""

    # CP and PP are declare-to-enable: both fail silently on a loss nobody verified under them.
    SUPPORTS_CP: ClassVar[bool] = False
    SUPPORTS_HYBRID_CP: ClassVar[bool] = False
    # Why this trainer refuses PP; None admits it.
    PP_REFUSAL: ClassVar[str | None] = (
        "a pipeline stage holds only a contiguous subset of the layers, so this trainer's "
        "loss cannot be expressed as a last-stage function of logits and labels"
    )
    SUPPORTS_LOWP_PRECISION: ClassVar[bool] = False
    # ``lowp_backend: native``, the experts on DeepGEMM's kernels, beside ``SUPPORTS_LOWP_PRECISION``.
    SUPPORTS_NATIVE_LOWP: ClassVar[bool] = False
    # Sequence rows one model call carries per dataset example; the EP dispatch gate multiplies by it.
    FORWARD_ROWS_PER_EXAMPLE: ClassVar[int] = 1
    # Rows come from generation, so the config has no ``max_length``: the bound is :meth:`declared_row_length`, and an
    # unbounded one is judged only where the Gin ceiling applies.
    GENERATION_SHAPED_ROWS: ClassVar[bool] = False
    # The loss runs outside the forward with no labels (the GRPO family): no router aux term, no Liger CE.
    POLICY_GRADIENT_LOSS: ClassVar[bool] = False
    SYNCS_TO_EXTERNAL_GENERATOR: ClassVar[bool] = False
    # What adds the router aux loss: the model's ``labels`` forward, TRL's own loss, or nothing.
    ROUTER_AUX_LOSS_ADDED_BY: ClassVar[Literal["model_forward", "trl_loss"] | None] = None
    # compute_loss returns the batch's own mean: HF must neither rescale it nor drop its /grad_accum division.
    LOSS_IS_OWN_MEAN: ClassVar[bool] = False
    # A trainer's way around holding a frozen reference, named by every reference warning and refusal.
    REFERENCE_ALTERNATIVES: ClassVar[ReferenceAlternatives] = PREFERENCE_REFERENCE_ALTERNATIVES

    @classmethod
    def declared_row_length(cls, training_config, *sources) -> int | None:
        """The longest row one forward carries as the config bounds it, or ``None`` where it does not (the model's
        context window then bounds it); ``sources`` are further objects that carry the bound."""
        return bounded_row_length(training_config, *sources)

    @classmethod
    def reject_undeclared_axes(cls, *, cp_size: int, pp_size: int) -> None:
        if cp_size > 1 and not cls.SUPPORTS_CP:
            raise ValueError(
                f"{cls.__name__} does not support Context Parallelism (CP). Use Expert Parallelism (EP) and/or "
                "Tensor Parallelism (TP) instead, or remove context_parallel_size."
            )
        if pp_size > 1 and cls.PP_REFUSAL is not None:
            raise ValueError(
                f"{cls.__name__} does not support Pipeline Parallelism (PP): {cls.PP_REFUSAL}. Use Expert "
                "Parallelism (EP) and/or Tensor Parallelism (TP) instead, or remove pipeline_parallel_size."
            )

    def _init_distributed_config(
        self,
        kwargs: dict,
        training_args=None,
        ctor_args: tuple = (),
        ctor_positions: dict[str, int] | None = None,
        **explicit,
    ) -> dict:
        """COLLECTIVE. Pop the distributed kwargs, take over the TrainingArguments fields the toolkit owns and run the
        construction refusals; returns the remaining kwargs. A ``(*args, **kwargs)`` trainer passes its positionals as
        ``ctor_args`` with its base's ``ctor_positions``."""
        if explicit:
            kwargs = {**explicit, **kwargs}
        parallelism_config = kwargs.pop("parallelism_config", None)
        if parallelism_config is None:
            raise ValueError(
                "parallelism_config is required. Pass a ParallelismConfig instance.\n"
                "For standard DDP (no parallelism): ParallelismConfig()\n"
                "For EP: ParallelismConfig(ep_size=8)\n"
                "For TP: ParallelismConfig(tp_size=8)"
            )
        self.parallelism_config = parallelism_config
        self.save_sharded_ep = kwargs.pop("save_sharded_ep", False)
        self.save_max_shard_size = kwargs.pop("save_max_shard_size", None)
        self.allow_optimizer_warm_restart = kwargs.pop("allow_optimizer_warm_restart", False)
        self._max_consecutive_nonfinite_steps = kwargs.pop(
            "max_consecutive_nonfinite_steps", DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS
        )
        # The PP split gate and the inert-aux-loss refusal key raise-vs-warn off this value.
        self._moe_balancing = kwargs.pop("moe_balancing", "auto")
        # Datasets pre-sharded per DP rank: re-sharding in the DataLoader drops ~(N-1)/N of each slice.
        self._dataset_presharded = kwargs.pop("dataset_presharded", False)
        self._eval_dataloaders: dict[str, Any] = {}

        model, ctor_training_args = get_ctor_model_and_config(ctor_args, kwargs, ctor_positions)
        if training_args is None:
            training_args = ctor_training_args
        # A subclass must opt in itself: inheriting SFT's flag does not verify its loss under hybrid CP.
        reject_hybrid_cp_training(
            model,
            training_args,
            parallelism_config,
            supported=vars(type(self)).get("SUPPORTS_HYBRID_CP", False),
            peft_config=kwargs.get("peft_config"),
        )
        model_config = getattr(model, "config", None)
        self._accelerate_manages_fsdp = accelerate_manages_fsdp(parallelism_config)
        self._accelerate_manages_ddp = accelerate_manages_ddp(parallelism_config)
        self._bf16_optimizer = resolve_bf16_optimizer(
            kwargs.pop("bf16_optimizer", None),
            parallelism_config,
            training_args,
            replicated_ddp=self._accelerate_manages_ddp,
        )
        self._snapshot_model_config_state(model_config)
        self._apply_training_args_overrides(training_args, model)

        self.cp_config = None
        self._ep_config = None
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._param_id_caches = {}
        self._param_dicts_cache = {}
        self._window_modules = []
        self._window_end_armed = True
        self._warned_empty_labels = False
        self._memory_margin_checked = False

        type(self).reject_undeclared_axes(cp_size=parallelism_config.cp_size, pp_size=parallelism_config.pp_size)
        reject_pp_named_optimizer(training_args, parallelism_config)
        reject_custom_parallelism_under_accelerate(parallelism_config)
        full_determinism = getattr(training_args, "full_determinism", False)
        # Before HF's Trainer.__init__ turns on the deterministic mode the warmed graphs were compiled without.
        reject_full_determinism_after_warmup(full_determinism)
        reject_cross_domain_determinism(parallelism_config, full_determinism)
        return self._split_pipeline_stage(kwargs, training_args)

    def _snapshot_model_config_state(self, model_config) -> None:
        """Snapshot what TRL's constructor writes: the special-token ids every save restores (HF's
        ``align_special_tokens`` also collapses a list-valued ``eos_token_id`` at train()) and the router aux-loss
        fields."""
        self._pristine_special_token_ids = (
            snapshot_config_fields(model_config, SPECIAL_TOKEN_ID_FIELDS) if model_config else []
        )
        self._router_aux_fields = snapshot_config_fields(model_config, ROUTER_AUX_FIELDS) if model_config else []

    def _apply_training_args_overrides(self, training_args, model) -> None:
        config = self.parallelism_config
        model_config = getattr(model, "config", None)
        if training_args is None:
            self._deferred_liger_kernel = False
            return
        if hasattr(training_args, "router_aux_loss_coef"):
            # TRL reads an unset coefficient off the model config and would train a hub coefficient under any
            # balancing mode; it gets the mode's coefficient only where its own loss adds the term.
            reject_trainer_router_aux_loss_coef(training_args)
            trl_adds_term = self.ROUTER_AUX_LOSS_ADDED_BY == "trl_loss"
            training_args.router_aux_loss_coef = resolve_active_router_aux_loss_coef(model) if trl_adds_term else 0.0
        # Every entry point, the Python API included; free after an entry script's own probe.
        verify_output_filesystem_sharing(training_args.output_dir)
        align_save_on_each_node(training_args)
        # The mixin owns the sharding.
        training_args.fsdp = ""
        # HF re-applies Liger at train() on the wrapped model, bypassing the load-time filtering.
        if getattr(training_args, "use_liger_kernel", False):
            safe_config = dict(getattr(training_args, "liger_kernel_config", None) or {})
            safe_config.setdefault("fused_linear_cross_entropy", False)
            training_args.liger_kernel_config = trl_reapplication_config(
                model_config,
                sanitize_liger_config(
                    safe_config,
                    needs_ep_layers=config.needs_ep_layers,
                    model_config=model_config,
                    tp_size=config.tp_size,
                    cp_size=config.cp_size,
                    pp_size=config.pp_size,
                ),
            )
        # Deferred past TRL.__init__ (which would re-apply Liger on EP-wrapped experts); restored before train().
        self._deferred_liger_kernel = config.needs_ep_layers and disable_trl_liger(training_args)
        # Force use_reentrant before super().__init__ enables GC. Not under PP, which requires non-reentrant.
        if getattr(training_args, "gradient_checkpointing", False):
            gc_kwargs = getattr(training_args, "gradient_checkpointing_kwargs", None) or {}
            configured = gc_kwargs.get("use_reentrant")
            use_reentrant = resolve_use_reentrant(config, model_config, configured)
            if use_reentrant != configured:
                apply_checkpointing_args(training_args, {**gc_kwargs, "use_reentrant": use_reentrant})

    def _configure_distributed_modes(self) -> None:
        """COLLECTIVE. Wrap the model for its parallel mode and run the post-wrap gates; call after
        ``super().__init__()``."""
        config = self.parallelism_config
        self._restore_trl_overrides()
        model_config = getattr(self.model, "config", None)
        if self.POLICY_GRADIENT_LOSS and model_config is not None:
            warn_if_flce_unreachable(model_config, type(self).__name__)
        if is_global_main_process():
            optim = optim_name(self.args.optim)
            if self._bf16_optimizer:
                logger.info("  Optimizer: AdamWBF16 (stochastic rounding, 6B/param)")
            elif optim in NAMED_OPTIMIZER_BUILDERS:
                logger.info(f"  Optimizer: {NAMED_OPTIMIZER_BUILDERS[optim][1]}")
        # Latched, so an entry script's own pre-load call makes this free; a trainer built without the script
        # scaffold needs it for the bucketed grad sweeps (TP replicated, QLoRA) over groups spanning OS nodes.
        agree_rank_uniform_env()

        # Before any wrapping: adapters sit outside the TP graph and would train rank-inconsistently.
        if config.is_tp_mode:
            reject_lora_under_tp(self._top_level_model())
        if (peft_model := find_peft_model(self.model)) is not None:
            apply_expert_lora_trainability(peft_model)
            if self._find_cp_wrapper() is not None:
                apply_cp_adapter_trainability(peft_model)
            verify_adapters_trainable(peft_model)
        self._disable_inert_router_logits()
        reject_unreachable_mtp_term(
            self._top_level_model(),
            trainer=type(self).__name__,
            labelled_forward=self.ROUTER_AUX_LOSS_ADDED_BY == "model_forward",
            is_cp_mode=config.is_cp_mode,
            pops_labels=self.label_smoother is not None or self.compute_loss_func is not None,
            rows_per_forward=self.args.per_device_train_batch_size,
            eval_rows_per_forward=self.args.per_device_eval_batch_size if uses_evaluation(self.args) else 1,
        )
        verify_qwen4_exp_patched(self._top_level_model())
        # A model handed in, or built from an id, never passed the loader's lowp step.
        verify_lowp_conversion(self._top_level_model(), config.lowp)
        reject_unreloadable_best_model(self.args, config, self.model)
        reject_unsaveable_external_tables(
            self._top_level_model(), accelerate_manages_fsdp=self._accelerate_manages_fsdp
        )
        reject_unsaved_grown_vocabulary(self._top_level_model(), accelerate_manages_fsdp=self._accelerate_manages_fsdp)
        # Before any step: every adapter save of such a run raises, or names the wrong base under accelerate's FSDP.
        reject_adapters_over_drawn_weights(self._top_level_model())
        # FSDP2 needs one dtype per group; before the fp32_non_ep upcast so that mode wins.
        self._cast_peft_params_to_compute_dtype()
        # FP32 master weights before FSDP2 wrapping so it sees fp32 params and produces fp32 grads.
        if config.fp32_non_ep_params:
            self._upcast_non_ep_params_to_fp32()
        # Captured once, ahead of the parallel-mode setup: the FSDP2 wrap, the deferred grad sweep, the
        # global grad norm and the ETP generation broadcast all read the process groups it holds.
        ep_layers = self._ep_layers()
        self._ep_config = ep_layers[0].ep_config if ep_layers else None

        self._wrap_for_parallel_mode()

        if self._fsdp_wrapped:
            reject_peft_model_below_fsdp2_root(
                self._top_level_model(), reshard_after_forward=config.fsdp_reshard_after_forward
            )
        if config.needs_ep_layers:
            reject_peft_lora_in_ep_layers(self._top_level_model())
            self._install_ep_layer_hooks()
        # Every run and never gated on the model: under PP a stage may hold no EP layer and the check is
        # collective, and a model can carry EP layers its config does not declare.
        reject_unsynced_trainable_params(self.model, self._fsdp_excluded_params(), self._ep_layers(), self._ep_config)
        reject_unrealized_expert_lora(self._top_level_model(), config.expert_lora)
        # After the wrap and after TRL's dropout disabling, so they read what the run will actually use.
        reject_expert_lora_peft_conflicts(self._top_level_model(), config.expert_lora)
        self._warn_on_zeroed_lora_dropout()
        self._configure_wrapped_model()

        self._verify_save_disk_space()
        # Setup varies per rank (TP materialization, EP patching), so ranks re-align before the first step.
        barrier()

    def _restore_trl_overrides(self) -> None:
        """Take back what TRL's constructor changed: the router aux-loss fields, the deferred Liger flag, HF's inferred
        loss-kwargs scaling and the TP width TRL's token counter divides by."""
        if self.LOSS_IS_OWN_MEAN:
            self.model_accepts_loss_kwargs = False
            # A compute_loss_func, which these losses never call, would otherwise also drop the /grad_accum division.
            self.loss_is_scaled_for_ga = False
        # TRL reads the ranks sharing a batch off accelerate's parallelism config, which the toolkit's accelerator
        # never carries, so its world-gathered attended-token counter would count a TP/ETP/CP batch once per rank.
        if hasattr(self, "_tp_size"):
            self._tp_size = self.parallelism_config.non_dp_replication_factor
        # TRL's entropy guard needs the flag to skip logits access when FusedLinearCE yields logits=None.
        if self._deferred_liger_kernel:
            self.args.use_liger_kernel = True
        restore_config_fields(getattr(self, "_router_aux_fields", []))
        if not getattr(self, "_pristine_special_token_ids", None):
            self._snapshot_model_config_state(getattr(getattr(self, "model", None), "config", None))

    def _disable_inert_router_logits(self) -> None:
        """Refuse, or turn off, MoE balancing that rides an aux loss this trainer never adds. Under ``auto`` the router
        logits go back off; set outside the balancing strategy, they stay on with a warning."""
        if self.ROUTER_AUX_LOSS_ADDED_BY is not None:
            return
        model = self._top_level_model()
        coef = resolve_active_router_aux_loss_coef(model)
        if coef <= 0:
            return
        trainer = type(self).__name__
        reject_inert_aux_loss_balancing(trainer, self._moe_balancing)
        if self._moe_balancing == "auto":
            # ``auto`` set the flag before this trainer was built; clear it rather than pay for the tensor.
            # The stamp is what makes it stick: MoEMetricsCallback re-enables the flag at train begin.
            set_config_field_run_scoped(model.config, "output_router_logits", False)
            mark_router_logits_forced_off(model.config)
            action = (
                "moe_balancing='auto' resolved to aux_loss before this trainer was built, so "
                "output_router_logits is being turned back OFF for this run (moe/* metrics go with it)."
            )
        else:
            action = (
                f"output_router_logits was set outside the balancing strategy "
                f"(moe_balancing='{self._moe_balancing}'), so it is left ON and keeps costing that "
                f"tensor every forward."
            )
        if is_global_main_process():
            logger.warning(
                f"output_router_logits is ON with router_aux_loss_coef={coef}, but that aux loss is "
                f"INERT here. {INERT_AUX_LOSS_DETAIL.format(trainer=trainer)} {action} Set "
                f"moe_balancing='bias_update' for real balancing on families whose EP layers support it."
            )

    def _warn_on_zeroed_lora_dropout(self) -> None:
        """Warn when ``lora_dropout`` was zeroed: TRL's ``disable_dropout`` runs after the adapter wrap and zeroes
        PEFT's dropout too."""
        peft_model = find_peft_model(self.model)
        spec = self.parallelism_config.expert_lora
        configured = max(
            [float(getattr(cfg, "lora_dropout", 0) or 0) for cfg in getattr(peft_model, "peft_config", {}).values()]
            + [spec.dropout if spec is not None else 0.0]
        )
        if configured <= 0:
            return
        # One substring covers PEFT's ``lora_dropout.<adapter>`` and the EP layers' ``expert_lora_dropout``.
        live = [
            module.p
            for name, module in self._top_level_model().named_modules()
            if isinstance(module, nn.Dropout) and "lora_dropout" in name
        ]
        if live and not any(p > 0 for p in live) and is_global_main_process():
            logger.warning(
                f"lora_dropout={configured} is configured but every LoRA dropout in the live model is 0: "
                f"this trainer disables dropout after the adapter wrap (disable_dropout=True), which "
                f"zeroes PEFT's lora_dropout along with the model's own. Set disable_dropout=False to keep "
                f"it, or set lora_dropout: 0.0 to stop expecting regularization that is not applied."
            )

    def _install_ep_layer_hooks(self) -> None:
        if self._ep_layers():
            # The loop calls this model, which may reach the EP-patched one through .forward(), running none of its
            # hooks; nested in this one's, the patched model's hook opens no second scope.
            register_forward_generation_hook(self.model)
        # modules_to_save swaps in a router copy the ctor-time DP-sync hook never saw.
        if find_peft_model(self.model) is not None:
            attached = sum(module.reattach_dp_average_grad_hooks() for module in self._ep_layers())
            if attached and is_global_main_process():
                logger.info(f"  Re-attached EP router DP-sync hook to {attached} trainable modules_to_save params")

    def _configure_wrapped_model(self) -> None:
        """Everything that must follow the wrap, in order."""
        config = self.parallelism_config
        # FSDP2 replaces managed Parameter objects, so an id memoized pre-wrap names a dead object.
        self._param_id_caches.clear()
        self._param_dicts_cache.clear()
        self._fsdp_full_group_cache = None
        self._deferred_params_cache = None
        self._install_grad_accum_window()
        self._install_ep_gradient_checkpointing()
        self._install_dense_adaptive_gradient_checkpointing()
        if (
            not self._ep_layers()
            and not config.is_tp_mode
            and not config.is_pp_mode
            and get_global_world_size() == 1
            and torch.cuda.is_available()
            and env_flag("HALO_SINGLE_GPU_FUSED_CLIP", True)
        ):
            self._install_single_gpu_clip()
        elif (
            not self._ep_layers()
            and not config.is_tp_mode
            and not config.is_pp_mode
            and self._fsdp_wrapped
            and not self._accelerate_manages_wrap
            and torch.cuda.is_available()
            and env_flag("HALO_FSDP_FUSED_CLIP", True)
        ):
            self._install_dp_fsdp_clip()
        # The reference passes run under peft's disable_adapter(): it must drop the native expert adapters too,
        # so they see a frozen base.
        peft_model = find_peft_model(self.model)
        if peft_model is not None and model_has_expert_lora(self.model):
            install_ep_aware_disable_adapter(peft_model)
        # Ahead of the merged-save gate, whose fold refusal names no export path for this mix.
        reject_unexportable_tied_embedding_lora(self.model, merge_expert_lora_on_save=config.merge_expert_lora_on_save)
        reject_unmergeable_expert_lora_save(
            self.model,
            merge_expert_lora_on_save=config.merge_expert_lora_on_save,
            accelerate_manages_fsdp=self._accelerate_manages_fsdp,
        )
        # Before any evaluate(): a DP-sharded loader needs a DP-scoped metric gather.
        self._install_dp_metric_gather()
        if self.save_sharded_ep:
            reject_unmergeable_ep_sharded_save(self.model, merge_expert_lora_on_save=config.merge_expert_lora_on_save)
        reject_sync_ref_model_on_sharded_policy(
            self.args, sharded=self._fsdp_wrapped or config.has_ep_group or config.is_tp_mode
        )
        # FSDP2's dynamic subclass is absent from _CAN_RECORD_REGISTRY, so router logits go uncaptured.
        if self._fsdp_wrapped:
            self._register_output_capturing_for_fsdp()
        self._apply_torch_compile()

    def _install_dense_adaptive_gradient_checkpointing(self) -> None:
        """Arm dynamic HBM-budgeted GC on single-GPU dense models with ``>=75 GiB`` VRAM."""
        if self._ep_layers() or not getattr(self.args, "gradient_checkpointing", False):
            return
        config = self.parallelism_config
        if (
            not env_flag("HALO_DENSE_ADAPTIVE_GC", True)
            or config.is_pp_mode
            or config.is_cp_mode
            or config.is_tp_mode
            or get_global_world_size() != 1
            or not torch.cuda.is_available()
        ):
            return
        total_gib = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3)
        if total_gib < 75.0:
            return
        reserve_gib = _dense_gc_reserve_gib()
        wrapped = install_dense_budgeted_gc(self.model, reserve_gib=reserve_gib)
        if wrapped > 0 and is_global_main_process():
            logger.info(
                f"Dense HBM-budgeted gradient checkpointing armed on {wrapped} modules "
                f"(VRAM={total_gib:.1f} GiB, reserve={reserve_gib:.1f} GiB)"
            )

    def _move_model_to_device(self, model, device):
        verify_no_meta_tensors(model)
        model.to(device)

    def _backbone_model(self) -> nn.Module:
        """``model.model``, without ``lm_head``; work covering every trainable parameter takes
        :meth:`_top_level_model`."""
        model = self._top_level_model()
        if hasattr(model, "model"):
            return model.model
        return model

    def _top_level_model(self) -> nn.Module:
        """The full model under accelerate/DDP and ``torch.compile``; its parameters include an untied ``lm_head``."""
        model = self.model
        state = getattr(self, "state", None)
        in_train = state is not None and int(getattr(state, "global_step", 0)) >= 1
        if in_train and getattr(self, "_cached_top_level_src", None) is model:
            cached = getattr(self, "_cached_top_level_dst", None)
            if cached is not None:
                return cached
        unwrapped = unwrap_framework_wrappers(model)
        if in_train:
            self._cached_top_level_src = model
            self._cached_top_level_dst = unwrapped
        return unwrapped

    def get_total_train_batch_size(self, args) -> int:
        """Over the toolkit's DP width: the base Trainer's divisors read state the toolkit never sets and have no PP or
        ETP term."""
        return self._train_batch_size * args.gradient_accumulation_steps * self.parallelism_config.data_parallel_size

    def _validate_reference_model(self, ref_model) -> None:
        if ref_model is not None:
            warn_unparallelized_reference(self.parallelism_config, self.REFERENCE_ALTERNATIVES)

    def _validate_held_reference_model(self) -> None:
        """A sinks mismatch biases the KL and raises; an unsharded replica wastes memory and warns. TRL nulls
        ``ref_model`` where it holds none."""
        ref_model = getattr(self, "ref_model", None)
        if ref_model is None:
            return
        reject_reference_sinks_mismatch(
            getattr(self, "model", None), ref_model, self.REFERENCE_ALTERNATIVES.under(self.parallelism_config)
        )
        warn_unparallelized_reference(self.parallelism_config, self.REFERENCE_ALTERNATIVES)

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """COLLECTIVE. After the first step, add the parallelism fields and the world-summed token and FLOPs counts
        (:meth:`_drain_token_counts`). TRL's attended-token counter logs as ``num_attended_tokens_seen``, beside
        ``num_input_tokens_seen`` (padding included) and ``num_unmasked_output_tokens_seen`` (loss tokens)."""
        if hasattr(self, "_tp_size"):
            for mode_metrics in self._metrics.values():
                if "num_tokens" in mode_metrics:
                    mode_metrics["num_attended_tokens_seen"] = mode_metrics.pop("num_tokens")
        if hasattr(self, "state") and self.state.global_step != 0:
            logs.update(_parallelism_log_fields(self.parallelism_config, self._ep_config, bool(self._ep_layers())))
            self._drain_token_counts()
            total_output_tokens = getattr(self, "_cumulative_unmasked_output_tokens", None)
            if total_output_tokens is not None:
                logs["num_unmasked_output_tokens_seen"] = total_output_tokens
        super().log(logs, start_time)

    def get_train_dataloader(self):
        return _wrap_dataloader_stamp_all_ones_mask(super().get_train_dataloader())

    def get_eval_dataloader(self, eval_dataset=None):
        return _wrap_dataloader_stamp_all_ones_mask(super().get_eval_dataloader(eval_dataset=eval_dataset))

    def _prepare_inputs(self, inputs):
        """Pre-check 2D CPU ``attention_mask`` (and on CUDA transfers, token counts and small ``cu_seq_lens_q``)
        before device transfer, preserving stamps from ``_wrap_dataloader_stamp_all_ones_mask``."""
        stamps = None
        if env_flag("HALO_CPU_PRECHECK_ATTENTION_MASK", True) and isinstance(inputs, Mapping):
            target_dev = getattr(getattr(self, "args", None), "device", None)
            target_is_cuda = isinstance(target_dev, torch.device) and target_dev.type == "cuda"
            stamps = _extract_batch_cpu_stamps(inputs, include_metric_counts=target_is_cuda)
        prepared = super()._prepare_inputs(inputs)
        if stamps is not None:
            _apply_batch_cpu_stamps(prepared, stamps)
        return prepared

    def _prefetch_ep_capacity_scope(self, inputs: Any) -> None:
        """Start the per-forward EP token-capacity ``MAX`` all-reduce asynchronously before ``model(**inputs)`` so it
        overlaps FSDP2 root unsharding and token embedding with zero pageable H2D sync."""
        if (
            not torch.cuda.is_available()
            or self.parallelism_config.is_cp_mode
            or capacity_scope.open_forwards != 0
            or not isinstance(inputs, Mapping)
            or "pixel_values" in inputs
        ):
            return
        ep_layers = self._ep_layers()
        if not ep_layers or not layers_need_capacity_allreduce(ep_layers):
            return
        model_cfg = getattr(self._top_level_model(), "config", None)
        if config_declares_multimodality(model_cfg):
            return
        input_ids = inputs.get("input_ids")
        if not (isinstance(input_ids, torch.Tensor) and input_ids.ndim == 2 and input_ids.numel() > 0):
            return
        first_disp = getattr(ep_layers[0], "dispatcher", None)
        first_group = getattr(first_disp, "dispatch_group", None)
        first_topk = int(getattr(ep_layers[0], "top_k", 0) or 0)
        if first_group is None or first_topk <= 0:
            return
        device = input_ids.device if input_ids.is_cuda else torch.device("cuda", torch.cuda.current_device())
        capacity_scope.prefetch_async(
            first_group,
            id(first_group),
            first_topk,
            int(input_ids.numel()),
            device,
            generation=capacity_scope.generation + 1,
        )

    def _register_fsdp2_post_step_prefetch_hook(self) -> None:
        """Prefetch FSDP2 root + forward-prefetch chain right after FSDP2 AdamW chunks (overlapping EP expert AdamW)
        or right after ``optimizer.step()`` under ZeRO-2 so AllGather overlaps remaining compute, step-boundary
        callbacks, metrics, and DataLoader latency."""
        if (
            self.optimizer is None
            or getattr(self, "_fsdp2_post_step_prefetch_registered", False)
            or not self._fsdp_wrapped
            or self.parallelism_config.fsdp_reshard_after_forward
            or not torch.cuda.is_available()
        ):
            return

        def _should_prefetch_next_step() -> bool:
            if getattr(self, "_materializing_optimizer_state", False):
                return False
            if not getattr(self.model, "training", False):
                return False
            state = getattr(self, "state", None)
            if state is None:
                return False
            next_step = int(getattr(state, "global_step", 0)) + 1
            max_steps = int(getattr(state, "max_steps", 0))
            if max_steps <= 0 or next_step >= max_steps:
                return False
            eval_strat = str(getattr(self.args, "eval_strategy", "no")).lower()
            if eval_strat != "no" and eval_strat != "intervalstrategy.no":
                eval_steps = int(getattr(self.args, "eval_steps", 0) or 0)
                if eval_steps <= 0 or (next_step % eval_steps == 0):
                    return False
            save_strat = str(getattr(self.args, "save_strategy", "no")).lower()
            if save_strat != "no" and save_strat != "savestrategy.no":
                save_steps = int(getattr(self.args, "save_steps", 0) or 0)
                if save_steps <= 0 or (next_step % save_steps == 0):
                    return False
            return True

        def _overlapped_prefetch() -> None:
            if not _should_prefetch_next_step():
                return
            self._overlapped_prefetch_last_step = int(getattr(self.state, "global_step", -1))
            prefetch_fsdp2_root_for_next_step(
                self._top_level_model(),
                max_hops=env_non_negative_int("HALO_FSDP_OVERLAPPED_PREFETCH_HOPS", 3),
            )

        def _post_step_prefetch(_optimizer, _args, _kwargs) -> None:
            if not _should_prefetch_next_step():
                return
            if getattr(self, "_overlapped_prefetch_last_step", -2) == int(getattr(self.state, "global_step", -1)):
                return
            prefetch_fsdp2_root_for_next_step(self._top_level_model())

        inner_opt = getattr(self.optimizer, "optimizer", self.optimizer)
        if (
            hasattr(inner_opt, "set_post_fsdp_step_hook")
            and self._ep_config is not None
            and env_flag("HALO_FSDP_OVERLAP_PREFETCH_WITH_ADAMW", True)
        ):
            inner_opt.set_post_fsdp_step_hook(_overlapped_prefetch)
        self.optimizer.register_step_post_hook(_post_step_prefetch)
        self._fsdp2_post_step_prefetch_registered = True

    def _maybe_sync_python_gc(self) -> None:
        """Pause unsynchronized cyclic GC on multi-rank CUDA steps so random ranks do not trigger 200ms STW pauses
        mid-backward while peer ranks spin at DeepEP/NCCL barriers. Re-enabled cleanly in ``_finalize_training``."""
        if not (
            env_flag("HALO_SYNC_PYTHON_GC", True)
            and torch.cuda.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            return
        step = int(getattr(getattr(self, "state", None), "global_step", 0))
        if step < 1:
            return
        if not getattr(self, "_gc_paused_for_training", False):
            if gc.isenabled():
                gc.collect()
                gc.disable()
                self._gc_paused_for_training = True
                self._gc_last_sync_step = step
            return
        interval = env_positive_int("HALO_SYNC_PYTHON_GC_INTERVAL", 50)
        if step > getattr(self, "_gc_last_sync_step", 0) and step % interval == 0:
            gc.collect(1)
            self._gc_last_sync_step = step

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Arm FSDP2's per-window toggles and complete its post-backward after the inherited step. COLLECTIVE once a
        step's last backward is done, which frees the DeepEP buffers its grows retired."""
        self._maybe_sync_python_gc()
        self._accumulate_unmasked_output_tokens(self._extract_output_token_count(inputs))
        self._accumulate_attention_flops(inputs)
        if self._pp_runner is not None:
            # The schedule drives forward and backward, so the inherited step must not also run them.
            loss = self._pp_training_step(inputs)
            free_retired_ep_buffers()
            return loss
        self._warn_once_on_thin_memory_margin()
        # HF sets sync_gradients before every training_step, so this is the window's last microbatch.
        self._set_window_end(self.accelerator.sync_gradients)
        self._prefetch_ep_capacity_scope(inputs)
        try:
            with deferred_expert_wgrad_scope():
                loss = super().training_step(model, inputs, num_items_in_batch)
        except torch.OutOfMemoryError as e:
            # The peers die on launch failures in whatever kernel is on-stream (DeepEP combine, cuBLAS; Xid 43),
            # which read like a compute bug, so the rank that ran out of memory says so, whichever rank it is.
            logger.error(
                f"RANK {get_global_rank()}: torch.OutOfMemoryError in training_step — THIS RANK IS THE PRIMARY "
                f"FAILURE. Peer ranks will report DeepEP/NCCL/cuBLAS launch failures (Xid 43) as collateral of this "
                f"context tearing down; diagnose this OOM, not those. {e}"
            )
            raise
        self._finish_fsdp2_backward(model)
        if self.accelerator.sync_gradients:
            free_retired_ep_buffers()
        return loss

    def _warn_once_on_thin_memory_margin(self):
        """After the first optimizer step, where weights, grads, optimizer state and a backward's activations first
        coexist, warn per rank if the peak is near device memory; MoE routing skew loads the hot ranks."""
        if self._memory_margin_checked or self.state.global_step < 1:
            return
        self._memory_margin_checked = True
        if not torch.cuda.is_available():
            return
        message = thin_memory_margin_message(
            torch.cuda.max_memory_allocated(),
            torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
            get_global_rank(),
        )
        if message is not None:
            logger.warning(message)

    def prediction_step(self, model, inputs, prediction_loss_only=True, ignore_keys=None):
        """Under PP the eval step must run through the schedule (no rank holds the whole model)."""
        if model is not None:
            model._halo_train_mode_clean = False
        if self.model is not None and self.model is not model:
            self.model._halo_train_mode_clean = False
        if self._pp_runner is not None:
            return self._pp_prediction_step(inputs, prediction_loss_only)
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)

    def create_optimizer(self, model=None):  # base Trainer passes it; the mixin builds from self
        if self.optimizer is None:
            # An evaluate() before train() leaves FSDP2 modules gathered (reshard_after_forward=False), and param
            # groups built over their transient unsharded params update orphans the next unshard discards.
            reshard_fsdp2_modules(self.model)
            self.optimizer = build_optimizer(
                self.model,
                self.args,
                self.get_decay_parameter_names(self.model),
                bf16_optimizer=self._bf16_optimizer,
                config=self.parallelism_config,
                has_ep_layers=bool(self._ep_layers()),
                get_optimizer_cls_and_kwargs=self.get_optimizer_cls_and_kwargs,
            )
            if self.optimizer is None:
                reject_stock_adamw_on_mixed_params(
                    optim_name(self.args.optim), self.parallelism_config, getattr(self.model, "config", None)
                )
                super().create_optimizer()

        self._register_grad_sync_step_hooks()
        self._install_nonfinite_step_skip()
        self._register_fsdp2_post_step_prefetch_hook()
        self._install_fast_zero_grad()
        self._install_fast_model_train()
        return self.optimizer

    def _install_fast_model_train(self) -> None:
        """Short-circuit redundant per-microbatch ``model.train(True)`` recursive module-tree walks when the model is
        already cleanly in training mode. Any ``model.eval()`` / ``model.train(False)`` or external mutation of
        ``model.training`` clears the flag so the next ``model.train(True)`` performs a full walk."""
        if not env_flag("HALO_FAST_MODEL_TRAIN", True):
            return
        model = self.model
        if model is None or getattr(model, "_halo_fast_model_train_installed", False):
            return
        orig_train = model.train
        model._halo_train_mode_clean = False

        def _fast_train(mode: bool = True):
            if mode is True and getattr(model, "_halo_train_mode_clean", False) and model.training:
                return model
            res = orig_train(mode)
            model._halo_train_mode_clean = bool(mode)
            return res

        model.train = _fast_train  # type: ignore[method-assign]
        model._halo_fast_model_train_installed = True

    def _install_fast_zero_grad(self) -> None:
        """Cache flat parameter access so per-step ``model.zero_grad()`` avoids recursively walking thousands of
        ``nn.Module`` dicts in Python. Uses live module ``_parameters`` dicts when FSDP2 may swap parameter objects."""
        if not env_flag("HALO_FAST_ZERO_GRAD", True):
            return
        model = self.model
        if model is None or getattr(model, "_halo_fast_zero_grad_installed", False):
            return
        if not self._fsdp_wrapped:
            all_params = tuple(model.parameters())
            if not all_params:
                return

            def _fast_zero_grad(set_to_none: bool = True) -> None:
                for p in all_params:
                    grad = p.grad
                    if grad is not None:
                        if set_to_none:
                            p.grad = None
                        else:
                            if grad.grad_fn is not None:
                                grad.detach_()
                            else:
                                grad.requires_grad_(False)
                            grad.zero_()
        else:
            param_dicts = tuple(m._parameters for m in model.modules() if m._parameters)
            if not param_dicts:
                return

            def _fast_zero_grad(set_to_none: bool = True) -> None:
                for pdict in param_dicts:
                    for p in pdict.values():
                        if p is None:
                            continue
                        grad = p.grad
                        if grad is not None:
                            if set_to_none:
                                p.grad = None
                            else:
                                if grad.grad_fn is not None:
                                    grad.detach_()
                                else:
                                    grad.requires_grad_(False)
                                grad.zero_()

        model.zero_grad = _fast_zero_grad  # type: ignore[method-assign]
        model._halo_fast_zero_grad_installed = True

    def cleanup_ep(self):
        """COLLECTIVE. Destroy the DeepEP buffers; call when done with the trainer, before GC tears down the CUDA
        context."""
        # Align first: destroy is a device-side barrier (~100 s spin), so the wait belongs under the PG timeout.
        barrier()
        count = 0
        # Through the EP-layer registry rather than a hasattr check on ``dispatcher``, which matches too widely.
        for module in self._ep_layers():
            try:
                module.dispatcher.destroy()
                count += 1
            except Exception as e:
                if is_global_main_process():
                    logger.warning(f"Failed to destroy DeepEP buffer for {type(module).__name__}: {e}")
        # Layers already collected freed nothing (a finalizer must not run a collective); swept here instead.
        freed = free_unclaimed_ep_buffers()
        if (count > 0 or freed > 0) and is_global_main_process():
            logger.info(f"✓ Released {count} DeepEP layers, freed {freed} buffers")
        barrier()
