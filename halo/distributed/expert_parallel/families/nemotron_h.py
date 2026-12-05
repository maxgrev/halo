"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from halo.distributed.expert_parallel.deepep.backends import deep_ep
from halo.distributed.expert_parallel.deepep.dispatcher import _prepare_wire_input
from halo.distributed.expert_parallel.moe_layer.grad_sync import register_side_compute_stream
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag, env_non_negative_int
from halo.kernels import moe_permute
from halo.kernels.fused_relu2 import fused_relu2, fused_relu2_enabled, is_relu2_activation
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
_ASYNC_MOE_OVERLAP_HITS = 0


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

    Launches 48-SM DeepEP kernels FIRST on DeepEP's internal comm stream and overlaps SharedMLP compute on the current
    stream's remaining 84 SMs across all three NVLink windows:
    - Forward: ``combine_forward_async`` || ``SharedMLP forward``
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
    ) -> torch.Tensor:
        flat_wire = _prepare_wire_input(flat, backend)
        topk_idx_dtype = deep_ep().topk_idx_t if getattr(backend, "_is_legacy_v1", False) else experts.dtype
        experts_c = experts if (experts.dtype == topk_idx_dtype and experts.is_contiguous()) else experts.contiguous().to(topk_idx_dtype)
        weights_f32 = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.to(dtype=torch.float32).contiguous()

        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = backend.dispatch_forward(
            flat_wire, experts_c, weights_f32
        )
        fixed_cap = recv_counts is None
        track_active_rows = fixed_cap and env_flag("HALO_MOE_ACTIVE_ROWS_SKIP", True)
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
            )
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        active_n_ptr = offs_i32[-1:] if fixed_cap else None
        sorted_tokens = moe_permute.gather_permute_forward_cuda(recv_x, sorted_token_idx, active_n_ptr=active_n_ptr)

        st = sorted_tokens if sorted_tokens.dtype == output_dtype else sorted_tokens.to(output_dtype)
        up_w = up_proj if up_proj.dtype == output_dtype else up_proj.to(output_dtype)
        down_w = down_proj if down_proj.dtype == output_dtype else down_proj.to(output_dtype)
        sw = sorted_weights if (sorted_weights.dtype == output_dtype and sorted_weights.is_contiguous()) else sorted_weights.to(output_dtype).contiguous()

        up_out = F.grouped_mm(st, up_w, offs=offs_i32)
        act_out = _relu2_fwd(up_out, active_rows_ptr=active_n_ptr)
        expert_out = F.grouped_mm(act_out, down_w, offs=offs_i32)
        del act_out
        exp_c = expert_out if (expert_out.dtype == output_dtype and expert_out.is_contiguous()) else expert_out.to(output_dtype).contiguous()
        unperm = moe_permute.gather_reduce_rows(
            exp_c,
            inv_map,
            sw,
            wire_padded_cols=int(wire_padded_cols),
            active_rows_ptr=active_rows_ptr,
            sorted_inv_map=True,
        )
        del expert_out, exp_c

        # Prepare combine inputs on current_stream BEFORE capturing the handoff event.
        unperm_wire = _prepare_wire_input(unperm, backend)
        combine_w_f32 = (
            recv_topk_weights
            if (recv_topk_weights.dtype == torch.float32 and recv_topk_weights.is_contiguous())
            else recv_topk_weights.to(dtype=torch.float32).contiguous()
        )
        routed_combined, combine_evt = backend.combine_forward_async(unperm_wire, combine_w_f32, handle)

        with combine_evt(release_handle=True):
            flat_c = flat if flat.dtype == output_dtype else flat.to(output_dtype)
            su_w = shared_up_w if shared_up_w.dtype == output_dtype else shared_up_w.to(output_dtype)
            sd_w = shared_down_w if shared_down_w.dtype == output_dtype else shared_down_w.to(output_dtype)
            shared_h = torch.mm(flat_c, su_w.t())
            shared_a = _relu2_fwd(shared_h)
            shared_out = torch.mm(shared_a, sd_w.t())
            del shared_a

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
        ctx.recv_weights_shape = recv_topk_weights.shape
        ctx.top_k = experts.shape[1]
        ctx.wire_padded_cols = int(wire_padded_cols)
        ctx.fixed_cap = bool(fixed_cap)
        ctx.layer_key = layer_key

        if recompute_shared_h:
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
            ctx._offload_handle = offload_handle
            ctx.recompute_up = False
            _MEMOPT_HITS["ffn_offload"] += 1
        elif recompute_up:
            del up_out
            saved_up_out = None
            ctx._offload_handle = None
            ctx.recompute_up = True
            _MEMOPT_HITS["ffn_recompute_up"] += 1
        else:
            saved_up_out = up_out
            ctx._offload_handle = None
            ctx.recompute_up = False

        ctx.save_for_backward(
            flat,
            sorted_tokens,
            saved_up_out,
            sw,
            sorted_token_idx if sorted_token_idx.is_contiguous() else sorted_token_idx.contiguous(),
            inv_map,
            sort_dest,
            offs_i32,
            active_rows_ptr,
            up_proj,
            down_proj,
            shared_up_w,
            shared_down_w,
            saved_shared_h,
        )
        global _ASYNC_MOE_OVERLAP_HITS
        _ASYNC_MOE_OVERLAP_HITS += 1
        _MEMOPT_HITS["ffn_unpermute_fwd"] += 1
        _MEMOPT_HITS["ffn_fwd"] += 1
        _MEMOPT_HITS["shared_mlp_fwd"] += 1
        return routed_combined

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            flat,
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
            shared_up_w,
            shared_down_w,
            saved_shared_h,
        ) = ctx.saved_tensors
        offload_handle = ctx._offload_handle
        ctx._offload_handle = None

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

        hidden = flat.shape[-1]
        output_dtype = ctx.output_dtype
        grad_out_2d = grad_out.reshape(-1, hidden)
        grad_out_wire = _prepare_wire_input(grad_out_2d.to(ctx.input_dtype), ctx.backend)
        grad_out_c = grad_out_2d.to(output_dtype)
        flat_c = flat.to(output_dtype)
        su_w = shared_up_w.to(output_dtype)
        sd_w = shared_down_w.to(output_dtype)

        # Window B1: launch 48-SM DeepEP combine_backward FIRST, overlap SharedMLP BWD Part 1 on current_stream.
        # defer_dw_up defaults to False because CUTLASS persistent-CTA grouped_mm (dW_up) contends with 48-SM DeepEP
        # dispatch_backward in Window B2 while non-persistent cuBLAS SharedMLP Part 2 co-executes cleanly.
        defer_dw_up = env_flag("HALO_NEMOTRON_ASYNC_MOE_DEFER_DW_UP", False)
        grad_unperm, combine_bwd_evt = ctx.backend.combine_backward_async(grad_out_wire, ctx.handle)

        grad_shared_down_w = None
        grad_shared_up_w = None
        grad_flat_shared = None
        grad_a = None
        h_2d = None
        with combine_bwd_evt(release_handle=True):
            if needs_shared_any:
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

        del grad_out_wire
        if defer_dw_up:
            del grad_out_c, flat_c

        # Local routed expert backward
        n_sorted = sorted_token_idx.shape[0]
        active_n_ptr = offs[-1:] if ctx.fixed_cap else None
        grad_up = None
        grad_down = None
        grad_recv_w = None
        defer_up_args = None

        if needs_routed_any:
            dev_idx = grad_out.device.index if grad_out.device.index is not None else torch.cuda.current_device()
            grad_unperm_w = grad_unperm if grad_unperm.dtype == output_dtype else grad_unperm.to(output_dtype)
            if grad_unperm_w.stride(-1) != 1:
                grad_unperm_w = grad_unperm_w.contiguous()
            grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=output_dtype)
            dummy_gw = torch.empty(0, device=grad_out.device, dtype=torch.float32)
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
            del grad_unperm, grad_unperm_w

            st_c = sorted_tokens if sorted_tokens.dtype == output_dtype else sorted_tokens.to(output_dtype)
            up_w_c = up_proj if up_proj.dtype == output_dtype else up_proj.to(output_dtype)
            down_w_c = down_proj if down_proj.dtype == output_dtype else down_proj.to(output_dtype)
            if ctx.recompute_up:
                up_out = F.grouped_mm(st_c, up_w_c, offs=offs)
            act_out = _relu2_fwd(up_out, active_rows_ptr=active_n_ptr)
            grad_act, grad_down = grouped_mm_grads(
                act_out,
                down_w_c,
                grad_expert,
                offs,
                needs_routed_up_stage or needs_weights,
                needs_down,
            )
            del act_out, grad_expert

            grad_sorted = None
            if needs_routed_up_stage or needs_weights:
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
                del grad_act, up_out
                if needs_weights:
                    grad_recv_w_raw = counting_sort_backward_cuda(
                        gw_f32,
                        sort_dest,
                        ctx.recv_weights_shape,
                        active_rows_ptr=active_rows_ptr,
                        top_k=ctx.top_k,
                    )
                    grad_recv_w = (
                        grad_recv_w_raw
                        if (grad_recv_w_raw.dtype == torch.float32 and grad_recv_w_raw.is_contiguous())
                        else grad_recv_w_raw.to(torch.float32).contiguous()
                    )
                del gw_f32
                if needs_routed_up_stage:
                    grad_up_out_c = grad_up_out if grad_up_out.dtype == output_dtype else grad_up_out.to(output_dtype)
                    if defer_dw_up and needs_up:
                        if needs_flat:
                            grad_sorted, _ = grouped_mm_grads(st_c, up_w_c, grad_up_out_c, offs, True, False)
                        defer_up_args = (st_c, up_w_c, grad_up_out_c)
                    else:
                        grad_sorted, grad_up = grouped_mm_grads(
                            st_c,
                            up_w_c,
                            grad_up_out_c,
                            offs,
                            needs_flat,
                            needs_up,
                        )
                        del grad_up_out_c
                del grad_up_out

            if needs_flat and grad_sorted is not None:
                grad_recv_x = moe_permute.gather_reduce_rows(
                    grad_sorted,
                    inv_map,
                    wire_padded_cols=ctx.wire_padded_cols,
                    active_rows_ptr=active_rows_ptr,
                    sorted_inv_map=True,
                )
            else:
                grad_recv_x = torch.zeros((inv_map.shape[0], hidden), device=flat.device, dtype=ctx.input_dtype)
            del grad_sorted
        else:
            del grad_unperm
            grad_recv_x = torch.zeros((inv_map.shape[0], hidden), device=flat.device, dtype=ctx.input_dtype)

        # Window B2: launch 48-SM DeepEP dispatch_backward FIRST, overlap routed dW_up (or SharedMLP Part 2) on current_stream.
        grad_recv_x_wire = _prepare_wire_input(grad_recv_x.to(ctx.input_dtype), ctx.backend)
        grad_flat_routed, grad_weights, dispatch_bwd_evt = ctx.backend.dispatch_backward_async(
            grad_recv_x_wire, grad_recv_w, ctx.handle
        )

        with dispatch_bwd_evt(release_handle=True):
            if defer_up_args is not None:
                _, grad_up = grouped_mm_grads(defer_up_args[0], defer_up_args[1], defer_up_args[2], offs, False, True)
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

        del grad_recv_x_wire, grad_recv_x, grad_recv_w

        grad_flat = None
        if needs_flat:
            if grad_flat_routed.dtype != ctx.input_dtype:
                grad_flat_routed = grad_flat_routed.to(ctx.input_dtype)
            if grad_flat_shared is not None:
                grad_flat_routed.add_(
                    grad_flat_shared if grad_flat_shared.dtype == ctx.input_dtype else grad_flat_shared.to(ctx.input_dtype)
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
        )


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
            flat = self._rank_uniform_dispatch_input(flat, weights)
            self.dispatcher._ensure_buffer(flat.shape[0], experts.shape[1])
            layer_key = id(self)
            n_tok = getattr(self, "_pre_dispatch_tokens", flat.shape[0])
            offload = should_offload_layer(layer_key, n_tok)
            recompute_up = False if offload else should_recompute_up_layer(layer_key, n_tok)
            recompute_shared_h = should_recompute_shared_h_layer(layer_key, n_tok)
            wire_padded_cols = self._wire_padded_cols(flat.shape[-1])
            out = _NemotronAsyncMoERoutedAndShared.apply(
                flat,
                experts,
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
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
