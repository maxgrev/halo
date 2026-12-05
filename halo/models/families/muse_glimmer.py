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
from torch.distributed.tensor import DTensor
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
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
)
from halo.kernels.muse_glimmer import (
    muse_glimmer_centered_norm_add,
    muse_glimmer_kernels_enabled,
    muse_glimmer_qk_norm_rope,
    muse_glimmer_rms_norm,
    muse_glimmer_sandwich_norm_add_norm,
    muse_glimmer_sigmoid_gate,
    muse_glimmer_swiglu,
    muse_glimmer_swiglu_packed,
)
from halo.models.gradient_checkpointing import patch_layer_forward

logger = logging.getLogger(__name__)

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
            return fused_lora_linear(self.down_proj, muse_glimmer_swiglu_packed(gu))
        return fused_lora_linear(
            self.down_proj,
            muse_glimmer_swiglu(fused_lora_linear(self.gate_proj, x), fused_lora_linear(self.up_proj, x)),
        )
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

    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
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
    lm_weight = getattr(lm_head, "weight", None)
    use_fused_head = (
        self.training
        and labels is not None
        and env_flag("HALO_MUSE_GLIMMER_FUSED_HEAD", True)
        and sync_free_flce_enabled()
        and isinstance(logits_to_keep, int)
        and not isinstance(logits_to_keep, bool)
        and logits_to_keep == 0
        and isinstance(lm_weight, torch.Tensor)
        and lm_weight.is_cuda
        and not isinstance(lm_weight, DTensor)
        and getattr(lm_head, "bias", None) is None
        and not hasattr(lm_head, "lora_A")
        and not kwargs.get("return_logits", False)
        and kwargs.get("return_dict", True) is not False
    )

    if not use_fused_head:
        return _UPSTREAM_FOR_COND_GEN_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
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
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    if not hidden_states.is_cuda or isinstance(hidden_states, DTensor):
        logits = self.lm_head(hidden_states)
        text_cfg = self.config.text_config
        logits = logits * text_cfg.output_multiplier
        logits = torch.tanh(logits / text_cfg.final_logit_softcapping) * text_cfg.final_logit_softcapping
        loss = self.loss_function(logits, labels, text_cfg.vocab_size, **kwargs)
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
    modeling_muse_glimmer.MuseGlimmerRMSNorm.forward = _rms_norm_forward
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = _centered_rms_norm_forward
    modeling_muse_glimmer.MuseGlimmerTextMLP.forward = _mlp_forward
    modeling_muse_glimmer.MuseGlimmerTextAttention.forward = _attn_forward
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextDecoderLayer, _decoder_layer_forward)
    modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward = _for_conditional_generation_forward
    _PATCHED = True
