"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.grad_sync import register_side_compute_stream
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag, env_non_negative_int
from halo.kernels import moe_permute
from halo.kernels.fused_relu2 import fused_relu2, fused_relu2_enabled, is_relu2_activation
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.nemotron_memopt import (
    nemotron_memopt_ffn_and_unpermute,
    nemotron_memopt_ffn_enabled,
    nemotron_memopt_shared_mlp,
    should_offload_layer,
    should_recompute_shared_h_layer,
    should_recompute_up_layer,
)
from halo.kernels.nemotron_router import can_use_nemotron_router, nemotron_fused_route
from halo.models.gradient_checkpointing import active_recompute_scope, counts_toward_expert_load
from halo.models.moe.balancing import BALANCING_BIASES_ATTR, resolve_expert_load_weights
from halo.models.moe.family_specs import NEMOTRON_H

_nemotron_shared_streams: dict[int, torch.cuda.Stream] = {}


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


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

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

    def _dispatch_compute_combine_shared(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        orig_shape: torch.Size,
        shared_fn: Callable[[], torch.Tensor] | None,
    ) -> torch.Tensor:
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
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
