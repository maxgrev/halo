"""Muse Glimmer text-decoder and softcapped-head fast paths on CUDA.

Installs idempotent class patches on ``transformers.models.muse_glimmer.modeling_muse_glimmer``:
- Fused ``MuseGlimmerRMSNorm`` and ``MuseGlimmerTextCenteredRMSNorm`` (exact FP32 variance & ``1 + w`` scaling).
- Fused sandwich ``post_attention_layernorm + residual + pre_feedforward_layernorm`` and
  ``post_feedforward_layernorm + residual`` inside ``MuseGlimmerTextDecoderLayer``.
- Fused weightless QK-RMSNorm + ``qk_scale_factor`` + optional RoPE + ``[B, S, H, D] -> [B, H, S, D]`` layout
  transpose and fused attention output sigmoid gate inside ``MuseGlimmerTextAttention``.
- Fused SwiGLU inside ``MuseGlimmerTextMLP`` (keeping ``gate_proj``/``up_proj``/``down_proj`` as ordinary modules so
  PEFT LoRA adapters run unchanged).
- Sync-free chunked softcapped linear cross-entropy with async masked-row compaction on
  ``MuseGlimmerForConditionalGeneration`` during CUDA training when ``labels`` are provided and full logits are not
  requested.

CPU tensors and non-training calls fall straight through to upstream transformers implementations.
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState, is_bw
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.distributed.mesh import has_tp_dim
from halo.env import env_flag, env_float
from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.fused_linear_ce import (
    prepare_async_flce_compaction,
    sync_free_causal_lm_loss,
    sync_free_flce_enabled,
)
from halo.kernels.fused_lora import (
    fused_lora_linear,
    fused_packed_gate_up_lora,
    fused_packed_qkv_gate_lora,
    fused_swiglu_down_lora,
)
from halo.kernels.muse_glimmer import (
    muse_glimmer_centered_norm_add,
    muse_glimmer_kernels_enabled,
    muse_glimmer_qk_norm_rope,
    muse_glimmer_rms_norm,
    muse_glimmer_sandwich_norm_add_norm,
    muse_glimmer_sigmoid_gate,
    muse_glimmer_swiglu,
    muse_glimmer_swiglu_down_dense,
    muse_glimmer_swiglu_packed,
)
from halo.models.gradient_checkpointing import (
    dense_budgeted_gc_fsdp_enabled,
    in_backward_pass,
    install_dense_budgeted_gc,
    patch_layer_forward,
)

logger = logging.getLogger(__name__)

# Must match halo.trainers.distributed_trainer.ALL_ONES_MASK_VERSION_ATTR without importing trainer modules.
ALL_ONES_MASK_VERSION_ATTR = "_halo_all_ones_version"

_UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
_UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
_UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
_UPSTREAM_ATTN_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
_UPSTREAM_DECODER_LAYER_FORWARD = getattr(
    modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward,
    "__wrapped__",
    modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward,
)
_UPSTREAM_FOR_COND_GEN_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward

_SILU_ACT_CACHE: dict[int, bool] = {}
_PATCHED = False


def _is_silu_cached(act_fn: object) -> bool:
    key = id(act_fn)
    cached = _SILU_ACT_CACHE.get(key)
    if cached is None:
        cached = is_silu_activation(act_fn)
        _SILU_ACT_CACHE[key] = cached
    return cached


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.is_cuda and muse_glimmer_kernels_enabled():
        weight = self.weight if getattr(self, "with_scale", True) else None
        return muse_glimmer_rms_norm(hidden_states, weight, self.eps, centered=False)
    return _UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and muse_glimmer_kernels_enabled():
        return muse_glimmer_rms_norm(x, self.weight, self.eps, centered=True)
    return _UPSTREAM_CENTERED_NORM_FORWARD(self, x)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and muse_glimmer_kernels_enabled() and _is_silu_cached(self.act_fn):
        gu = fused_packed_gate_up_lora(self, x)
        if gu is not None:
            out = fused_swiglu_down_lora(self.down_proj, gu)
            if out is not None:
                return out
            return fused_lora_linear(self.down_proj, muse_glimmer_swiglu_packed(gu))
        g = fused_lora_linear(self.gate_proj, x)
        u = fused_lora_linear(self.up_proj, x)
        out = muse_glimmer_swiglu_down_dense(self.down_proj, g, u)
        if out is not None:
            return out
        return fused_lora_linear(self.down_proj, muse_glimmer_swiglu(g, u))
    return _UPSTREAM_MLP_FORWARD(self, x)


def _attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    if (
        not hidden_states.is_cuda
        or not muse_glimmer_kernels_enabled()
        or getattr(self.qk_norm, "with_scale", False)
    ):
        return _UPSTREAM_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    packed = fused_packed_qkv_gate_lora(self, hidden_states)
    if packed is not None:
        q_flat, k_flat, v_flat, gate_states = packed
        q_bshd = q_flat.view(hidden_shape)
        k_bshd = k_flat.view(hidden_shape)
        value_states = v_flat.view(hidden_shape).transpose(1, 2)
    else:
        q_bshd = fused_lora_linear(self.q_proj, hidden_states).view(hidden_shape)
        k_bshd = fused_lora_linear(self.k_proj, hidden_states).view(hidden_shape)
        value_states = fused_lora_linear(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)
        gate_states = None

    if position_embeddings is not None:
        cos, sin = position_embeddings
    else:
        cos, sin = None, None

    query_states, key_states = muse_glimmer_qk_norm_rope(
        q_bshd,
        k_bshd,
        cos,
        sin,
        self.qk_norm.eps,
        self.qk_scale_factor,
    )

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1)
    if gate_states is None:
        gate_states = self.gate_proj(hidden_states)
    attn_output = muse_glimmer_sigmoid_gate(attn_output, gate_states)
    attn_output = fused_lora_linear(self.o_proj, attn_output)
    return attn_output, attn_weights


def _run_decoder_self_attn(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    kwargs: dict,
) -> torch.Tensor:
    """Execute ``layer.self_attn``, selectively checkpointing ONLY attention when ``_halo_ckpt_attn_only`` is armed."""
    if (
        getattr(layer, "_halo_ckpt_attn_only", False)
        and layer.training
        and torch.is_grad_enabled()
        and not in_backward_pass()
    ):

        def _attn_ckpt_fn(hs, pos_emb, attn_mask, pos_ids):
            attn_out, _ = layer.self_attn(
                hidden_states=hs,
                position_embeddings=pos_emb,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache=cache,
                **kwargs,
            )
            return attn_out

        return torch_checkpoint(
            _attn_ckpt_fn,
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids,
            use_reentrant=False,
        )

    attn_out, _ = layer.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    return attn_out


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if (
        not hidden_states.is_cuda
        or not muse_glimmer_kernels_enabled()
        or not isinstance(self.input_layernorm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        or not isinstance(self.post_attention_layernorm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        or not isinstance(self.pre_feedforward_layernorm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        or not isinstance(self.post_feedforward_layernorm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
    ):
        return _UPSTREAM_DECODER_LAYER_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")

    residual = hidden_states
    hidden_states = muse_glimmer_rms_norm(
        hidden_states, self.input_layernorm.weight, self.input_layernorm.eps, centered=True
    )

    hidden_states = _run_decoder_self_attn(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        position_ids,
        cache,
        kwargs,
    )

    residual, hidden_states = muse_glimmer_sandwich_norm_add_norm(
        hidden_states,
        residual,
        self.post_attention_layernorm.weight,
        self.post_attention_layernorm.eps,
        self.pre_feedforward_layernorm.weight,
        self.pre_feedforward_layernorm.eps,
    )

    hidden_states = self.mlp(hidden_states)
    hidden_states = muse_glimmer_centered_norm_add(
        hidden_states,
        residual,
        self.post_feedforward_layernorm.weight,
        self.post_feedforward_layernorm.eps,
    )
    return hidden_states


def _can_use_fused_muse_glimmer_head(
    model: torch.nn.Module,
    labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    kwargs: dict,
) -> bool:
    """True when Muse-Glimmer's softcapped head can run through sync-free FLCE (including FSDP2-sharded ``lm_head``)."""
    lm_head = getattr(model, "lm_head", None)
    lm_weight = getattr(lm_head, "weight", None)
    if not (
        model.training
        and labels is not None
        and env_flag("HALO_MUSE_GLIMMER_FUSED_HEAD", True)
        and sync_free_flce_enabled()
        and isinstance(logits_to_keep, int)
        and not isinstance(logits_to_keep, bool)
        and logits_to_keep == 0
        and isinstance(lm_weight, torch.Tensor)
        and lm_weight.is_cuda
        and getattr(lm_head, "bias", None) is None
        and not hasattr(lm_head, "lora_A")
        and not kwargs.get("return_logits", False)
        and kwargs.get("return_dict", True) is not False
    ):
        return False
    if isinstance(lm_weight, DTensor):
        if not isinstance(lm_head, FSDPModule):
            return False
        if has_tp_dim(getattr(lm_weight, "device_mesh", None)):
            return False
    return True


def _ensure_fsdp_lm_head_unsharded(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Ensure an FSDP2-wrapped ``lm_head`` is unsharded and wired for post-backward reduction.

    When Halo's ``_install_lm_head_backbone_hook`` already unsharded ``lm_head`` and attached the post-backward
    hook at the end of ``embed_backbone``, this is a no-op so the hook is never registered twice.
    """
    if not isinstance(lm_head, FSDPModule):
        return hidden_states
    lm_group = getattr(lm_head._get_fsdp_state(), "_fsdp_param_group", None)
    if lm_group is None:
        return hidden_states
    we_unsharded = False
    if not lm_group.is_unsharded:
        with lm_group.use_training_state(TrainingState.FORWARD):
            lm_group.unshard(lm_group.unshard_async_op)
            lm_group.wait_for_unshard()
        we_unsharded = True
    elif lm_group._all_gather_result is not None:
        with lm_group.use_training_state(TrainingState.FORWARD):
            lm_group.wait_for_unshard()
        we_unsharded = True
    if (
        we_unsharded
        and torch.is_grad_enabled()
        and not is_bw()
        and lm_group.reduce_grads
        and lm_group._training_state != TrainingState.POST_BACKWARD
        and hidden_states.requires_grad
    ):
        (hidden_states,), _ = lm_group._register_post_backward_hook((hidden_states,), {})
    return hidden_states


def _maybe_arm_fsdp_dense_budgeted_gc(model: torch.nn.Module) -> None:
    """Lazily arm FSDP2-aware dense HBM-budgeted GC on high-VRAM GPUs when the trainer skipped multi-GPU GC."""
    if getattr(model, "_halo_fsdp_dense_gc_checked", False):
        return
    if not (
        model.training
        and env_flag("HALO_DENSE_ADAPTIVE_GC", True)
        and dense_budgeted_gc_fsdp_enabled()
        and torch.cuda.is_available()
    ):
        return
    model._halo_fsdp_dense_gc_checked = True
    total_gib = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3)
    if total_gib < 75.0:
        return
    for param in model.parameters():
        if isinstance(param, DTensor) and has_tp_dim(getattr(param, "device_mesh", None)):
            return
    for mod in model.modules():
        gc_fn = getattr(mod, "_gradient_checkpointing_func", None)
        if gc_fn is not None and (getattr(gc_fn, "_dense_budget_wrapped", False) or getattr(gc_fn, "_ep_scoped", False)):
            return
    install_dense_budgeted_gc(model, reserve_gib=env_float("HALO_DENSE_GC_FSDP_RESERVE_GIB", 18.0))


_VISION_SUBMODULE_NAMES = (
    "vision_tower",
    "vision_adapter",
    "vision_projection",
    "multi_modal_projector",
)


def _find_frozen_vision_submodules(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Return frozen, non-DTensor vision encoder/projector submodules for lazy single-GPU CPU offload."""
    candidates: list[torch.nn.Module] = []
    seen_ids: set[int] = set()
    roots: list[torch.nn.Module] = [model]
    for attr in ("model", "base_model"):
        child = getattr(model, attr, None)
        if isinstance(child, torch.nn.Module) and id(child) not in {id(r) for r in roots}:
            roots.append(child)
            grand = getattr(child, "model", None)
            if isinstance(grand, torch.nn.Module) and id(grand) not in {id(r) for r in roots}:
                roots.append(grand)
    for root in roots:
        for name in _VISION_SUBMODULE_NAMES:
            sub = getattr(root, name, None)
            if isinstance(sub, torch.nn.Module) and id(sub) not in seen_ids:
                seen_ids.add(id(sub))
                candidates.append(sub)
    if not candidates:
        return []
    for sub in candidates:
        if isinstance(sub, FSDPModule):
            return []
        for param in sub.parameters():
            if param.requires_grad or isinstance(param, DTensor) or hasattr(param, "_local_tensor"):
                return []
    return candidates


def _maybe_manage_frozen_vision_offload(model: torch.nn.Module, *, has_media: bool) -> bool:
    """Lazily offload frozen unused vision submodules to CPU on single-GPU text-only training steps.

    Restores them transparently to their original device if any subsequent step supplies ``pixel_values``
    or ``pixel_values_videos``. Returns True when vision submodules are currently offloaded on CPU.
    """
    if not (model.training and env_flag("HALO_MUSE_GLIMMER_OFFLOAD_FROZEN_VISION", True)):
        return False
    if isinstance(model, FSDPModule) or isinstance(getattr(model, "lm_head", None), FSDPModule):
        return False
    if dist.is_initialized() and dist.get_world_size() > 1:
        return False

    offloaded_device: torch.device | None = getattr(model, "_halo_vision_offloaded_device", None)
    offloaded_mods: list[torch.nn.Module] = getattr(model, "_halo_vision_offloaded_mods", [])

    if has_media:
        if offloaded_device is not None and offloaded_mods:
            for sub in offloaded_mods:
                sub.to(offloaded_device)
            model._halo_vision_offloaded_device = None
            logger.info("Muse-Glimmer vision_offload restored %d frozen vision submodule(s) to %s", len(offloaded_mods), offloaded_device)
        return False

    if offloaded_device is not None:
        return True

    subs = _find_frozen_vision_submodules(model)
    if not subs:
        return False
    orig_device: torch.device | None = None
    total_bytes = 0
    for sub in subs:
        for param in sub.parameters():
            if orig_device is None:
                orig_device = param.device
            total_bytes += param.numel() * param.element_size()
        for buf in sub.buffers():
            total_bytes += buf.numel() * buf.element_size()
    if orig_device is None or orig_device.type != "cuda":
        return False

    for sub in subs:
        sub.to("cpu", non_blocking=False)
    torch.cuda.empty_cache()
    model._halo_vision_offloaded_device = orig_device
    model._halo_vision_offloaded_mods = subs
    logger.info(
        "Muse-Glimmer vision_offload moved %d frozen vision submodule(s) (%.2f GiB) from %s to CPU",
        len(subs),
        total_bytes / (1024**3),
        orig_device,
    )
    return True


def _maybe_fast_attention_mask(
    attention_mask: torch.Tensor | None,
    pixel_values: torch.Tensor | None,
    pixel_values_videos: torch.Tensor | None,
) -> torch.Tensor | None:
    """Drop an unmodified stamped all-ones 2D text mask to avoid GPU-to-CPU sync and 4D mask construction."""
    if (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2
        and not attention_mask.is_inference()
        and getattr(attention_mask, ALL_ONES_MASK_VERSION_ATTR, None) == attention_mask._version
        and pixel_values is None
        and pixel_values_videos is None
        and env_flag("HALO_MUSE_GLIMMER_FAST_MASK", True)
    ):
        return None
    return attention_mask


@functools.wraps(_UPSTREAM_FOR_COND_GEN_FORWARD)
def _for_conditional_generation_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs=None,
    **kwargs,
):
    lm_head = self.lm_head
    if self.training and (isinstance(self, FSDPModule) or isinstance(lm_head, FSDPModule)):
        _maybe_arm_fsdp_dense_budgeted_gc(self)
    else:
        _maybe_manage_frozen_vision_offload(
            self, has_media=(pixel_values is not None or pixel_values_videos is not None)
        )

    model_attention_mask = _maybe_fast_attention_mask(attention_mask, pixel_values, pixel_values_videos)
    use_fused_head = _can_use_fused_muse_glimmer_head(self, labels, logits_to_keep, kwargs)

    if not use_fused_head:
        effective_mask = model_attention_mask if (cache is None and "past_key_values" not in kwargs) else attention_mask
        return _UPSTREAM_FOR_COND_GEN_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=effective_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")

    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    compaction_plan = prepare_async_flce_compaction(labels=labels, logits_to_keep=logits_to_keep)

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=model_attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )

    hidden_states = _ensure_fsdp_lm_head_unsharded(lm_head, outputs.last_hidden_state)
    lm_weight = getattr(lm_head, "weight", None)
    if (
        not hidden_states.is_cuda
        or isinstance(hidden_states, DTensor)
        or not isinstance(lm_weight, torch.Tensor)
        or not lm_weight.is_cuda
        or isinstance(lm_weight, DTensor)
        or hasattr(lm_weight, "_local_tensor")
        or lm_weight.ndim != 2
        or lm_weight.shape[-1] != hidden_states.shape[-1]
    ):
        logits = self.lm_head(hidden_states)
        text_cfg = self.config.text_config
        logits = logits * text_cfg.output_multiplier
        logits = torch.tanh(logits / text_cfg.final_logit_softcapping) * text_cfg.final_logit_softcapping
        loss = self.loss_function(
            logits, labels, text_cfg.vocab_size, num_items_in_batch=num_items_in_batch, **kwargs
        )
        return modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )

    text_cfg = self.config.text_config
    loss, token_accuracy = sync_free_causal_lm_loss(
        hidden_states,
        lm_weight,
        labels,
        num_items_in_batch=num_items_in_batch,
        return_token_accuracy=True,
        compaction_plan=compaction_plan,
        logit_scale=text_cfg.output_multiplier,
        softcap=text_cfg.final_logit_softcapping,
    )
    out = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )
    out.token_accuracy = token_accuracy
    return out


def apply_muse_glimmer_patches() -> None:
    """Install CUDA fused-kernel and softcapped-FLCE patches on Muse Glimmer. Idempotent."""
    global _PATCHED
    if _PATCHED:
        return
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerRMSNorm, _rms_norm_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, _centered_rms_norm_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextMLP, _mlp_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextAttention, _attn_forward)
    modeling_muse_glimmer.MuseGlimmerTextDecoderLayer._supports_halo_ckpt_attn_only = True
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextDecoderLayer, _decoder_layer_forward)
    patch_layer_forward(
        modeling_muse_glimmer.MuseGlimmerForConditionalGeneration, _for_conditional_generation_forward
    )
    _PATCHED = True
