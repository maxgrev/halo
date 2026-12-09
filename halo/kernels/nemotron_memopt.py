"""Memory-optimized fused ReLU-squared MoE FFN, unpermute, and shared-MLP operators for Nemotron-H."""

from __future__ import annotations

import threading

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels import moe_permute
from halo.kernels.fused_glu import _as_rows
from halo.kernels.fused_relu2 import _launch_relu2_bwd, _launch_relu2_fwd, fused_relu2
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_grads

_MEMOPT_HITS: dict[str, int] = {
    "ffn_fwd": 0,
    "ffn_unpermute_fwd": 0,
    "ffn_recompute_up": 0,
    "shared_mlp_fwd": 0,
    "shared_mlp_recompute_h": 0,
}

_RECOMPUTE_UP_LAYER_ORDER: dict[int, int] = {}
_RECOMPUTE_SHARED_H_LAYER_ORDER: dict[int, int] = {}
_STATE_LOCK = threading.Lock()


def nemotron_memopt_ffn_enabled() -> bool:
    """Read dynamically so in-process A/B tests and benchmarks can toggle without reloading."""
    return env_flag("HALO_NEMOTRON_KERNELS", True)


def get_nemotron_memopt_hits() -> dict[str, int]:
    """Snapshot of memopt FFN, shared MLP, and recompute counters."""
    return dict(_MEMOPT_HITS)


def reset_nemotron_memopt_hits() -> None:
    """Zero memopt counters and clear the ordered recompute-up layer registries."""
    for key in _MEMOPT_HITS:
        _MEMOPT_HITS[key] = 0
    with _STATE_LOCK:
        _RECOMPUTE_UP_LAYER_ORDER.clear()
        _RECOMPUTE_SHARED_H_LAYER_ORDER.clear()


def should_recompute_up_layer(layer_key: int, n_tokens: int) -> bool:
    """Return True when ``_MemOptNemotronFFN`` should drop ``up_out`` (~1.02 GiB/layer at 49k) and recompute it
    from ``sorted_tokens`` in backward.

    Active above ``HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_MIN_TOKENS`` (default 16,384) on the first
    ``HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS`` MoE layers: default 0 on >=135 GiB H200/B200 (Phase 9 HBM knapsack
    frees ~18 GiB at 49k via Mamba ``drop_scan``, MoE ``recompute_flat``, and ``save_recv_x``), and 4 on <135 GiB GPUs
    such as 80 GiB H100.
    """
    if not nemotron_memopt_ffn_enabled():
        return False
    min_tokens = 16384
    if n_tokens <= min_tokens:
        return False
    if torch.cuda.is_available():
        vram_gib = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3)
        default_recompute = 0 if vram_gib >= 135.0 else 4
    else:
        default_recompute = 4
    max_layers = default_recompute
    if max_layers <= 0:
        return False
    with _STATE_LOCK:
        rank = _RECOMPUTE_UP_LAYER_ORDER.get(layer_key)
        if rank is None:
            rank = len(_RECOMPUTE_UP_LAYER_ORDER)
            _RECOMPUTE_UP_LAYER_ORDER[layer_key] = rank
    return rank < max_layers


def should_recompute_shared_h_layer(layer_key: int, n_tokens: int) -> bool:
    """Return True when ``_MemOptNemotronSharedMLP`` should drop ``h`` (~380 MiB/layer, -8.54 GiB across 23 layers
    at 49k) and recompute ``x @ up_weight.T`` in backward (overlapped behind DeepEP combine backward on the side
    stream). Active above ``HALO_NEMOTRON_SHARED_RECOMPUTE_H_MIN_TOKENS`` (default 16,384) on the first
    ``HALO_NEMOTRON_SHARED_RECOMPUTE_H_LAYERS`` layers (default 23 on <170 GiB H200, 0 on >=170 GiB B200)."""
    if not nemotron_memopt_ffn_enabled():
        return False
    min_tokens = 16384
    if n_tokens <= min_tokens:
        return False
    default_recompute = (
        0
        if (
            torch.cuda.is_available()
            and torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3) >= 170.0
        )
        else 23
    )
    max_layers = default_recompute
    if max_layers <= 0:
        return False
    with _STATE_LOCK:
        rank = _RECOMPUTE_SHARED_H_LAYER_ORDER.get(layer_key)
        if rank is None:
            rank = len(_RECOMPUTE_SHARED_H_LAYER_ORDER)
            _RECOMPUTE_SHARED_H_LAYER_ORDER[layer_key] = rank
    return rank < max_layers


def _relu2_fwd(x: torch.Tensor, *, active_rows_ptr: torch.Tensor | None = None) -> torch.Tensor:
    if x.is_cuda:
        return _launch_relu2_fwd(_as_rows(x), active_rows_ptr=active_rows_ptr).view_as(x)
    return F.relu(x.float()).square().to(x.dtype)


def _relu2_bwd(x: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        return _launch_relu2_bwd(_as_rows(x), grad_out).view_as(x)
    x_f = x.float()
    return torch.where(x_f > 0.0, 2.0 * x_f * grad_out.float(), 0.0).to(x.dtype)


@triton.jit(do_not_specialize=["n_rows"])
def _relu2_bwd_and_router_wgrad_kernel(
    up_ptr,
    ga_ptr,
    w_ptr,
    dx_ptr,
    gw_ptr,
    active_n_ptr,
    n_rows,
    width,
    stride_up,
    stride_ga,
    stride_dx,
    COMPUTE_WGRAD: tl.constexpr,
    HAS_ACTIVE_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    ALIGNED8: tl.constexpr,
):
    """Fused ``relu2`` backward + algebraic router weight gradient ``gw[j] = <relu2(up[j]), ga[j]> / w[j]``.

    Eliminates saving and reading ``expert_out`` (~1.48 GiB/layer at 49k) in ``MoEWeightedUnpermute``.
    """
    if HAS_ACTIVE_N:
        limit = tl.load(active_n_ptr).to(tl.int64)
        row = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_M)
            if ALIGNED8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < width
            while row < limit:
                u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
                ga = tl.load(ga_ptr + row * stride_ga + cols, mask=mask, other=0.0).to(tl.float32)
                pos = u > 0.0
                dx = tl.where(pos, 2.0 * u * ga, 0.0)
                tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
                if COMPUTE_WGRAD:
                    a_bf16 = tl.where(pos, (u * u).to(tl.bfloat16).to(tl.float32), 0.0)
                    total = tl.sum(a_bf16 * ga, axis=0)
                    w_j = tl.load(w_ptr + row).to(tl.float32)
                    gw = tl.where(tl.abs(w_j) > 1e-20, total / w_j, 0.0)
                    tl.store(gw_ptr + row, gw)
                row += step
        else:
            while row < limit:
                dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
                for col_start in range(0, width, BLOCK_M):
                    cols = col_start + tl.arange(0, BLOCK_M)
                    if ALIGNED8:
                        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                    mask = cols < width
                    u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
                    ga = tl.load(ga_ptr + row * stride_ga + cols, mask=mask, other=0.0).to(tl.float32)
                    pos = u > 0.0
                    dx = tl.where(pos, 2.0 * u * ga, 0.0)
                    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
                    if COMPUTE_WGRAD:
                        a_bf16 = tl.where(pos, (u * u).to(tl.bfloat16).to(tl.float32), 0.0)
                        dot += a_bf16 * ga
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
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_M)
        if ALIGNED8:
            cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
        mask = cols < width
        u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        ga = tl.load(ga_ptr + row * stride_ga + cols, mask=mask, other=0.0).to(tl.float32)
        pos = u > 0.0
        dx = tl.where(pos, 2.0 * u * ga, 0.0)
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
        if COMPUTE_WGRAD:
            a_bf16 = tl.where(pos, (u * u).to(tl.bfloat16).to(tl.float32), 0.0)
            total = tl.sum(a_bf16 * ga, axis=0)
            w_j = tl.load(w_ptr + row).to(tl.float32)
            gw = tl.where(tl.abs(w_j) > 1e-20, total / w_j, 0.0)
            tl.store(gw_ptr + row, gw)
    else:
        dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for col_start in range(0, width, BLOCK_M):
            cols = col_start + tl.arange(0, BLOCK_M)
            if ALIGNED8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < width
            u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            ga = tl.load(ga_ptr + row * stride_ga + cols, mask=mask, other=0.0).to(tl.float32)
            pos = u > 0.0
            dx = tl.where(pos, 2.0 * u * ga, 0.0)
            tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
            if COMPUTE_WGRAD:
                a_bf16 = tl.where(pos, (u * u).to(tl.bfloat16).to(tl.float32), 0.0)
                dot += a_bf16 * ga
        if COMPUTE_WGRAD:
            total = tl.sum(dot, axis=0)
            w_j = tl.load(w_ptr + row).to(tl.float32)
            gw = tl.where(tl.abs(w_j) > 1e-20, total / w_j, 0.0)
            tl.store(gw_ptr + row, gw)


class _MemOptNemotronFFNAndUnpermute(torch.autograd.Function):
    """Fused direct-grad Nemotron-H MoE FFN + weighted unpermute that drops BOTH ``act_out`` and ``expert_out``
    (~1.48 GiB/layer at 49k, -34 GiB across 23 layers) by recovering ``grad_weights[j] = <act_out[j], grad_act[j]> /
    w[j]`` inside the ``relu2`` backward kernel with zero extra GEMMs and zero ``expert_out`` reads."""

    @staticmethod
    def forward(
        ctx,
        sorted_tokens: torch.Tensor,
        sorted_weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs_i32: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        output_dtype: torch.dtype,
        wire_padded_cols: int = 0,
        offload: bool = False,
        layer_key: int = 0,
        recompute_up: bool = False,
        fixed_cap: bool = False,
    ) -> torch.Tensor:
        offs = offs_i32.to(torch.int32)
        st = sorted_tokens.to(output_dtype)
        up_w = up_proj.to(output_dtype)
        down_w = down_proj.to(output_dtype)
        sw = sorted_weights.to(output_dtype).contiguous()
        active_n_ptr = offs[-1:] if (fixed_cap and st.is_cuda) else None

        up_out = F.grouped_mm(st, up_w, offs=offs)
        act_out = _relu2_fwd(up_out, active_rows_ptr=active_n_ptr)
        expert_out = F.grouped_mm(act_out, down_w, offs=offs)
        del act_out
        unperm = moe_permute.gather_reduce_rows(
            expert_out.to(output_dtype).contiguous(),
            inv_map,
            sw,
            wire_padded_cols=int(wire_padded_cols),
        )
        del expert_out

        ctx.output_dtype = output_dtype
        ctx.layer_key = layer_key
        ctx.fixed_cap = bool(fixed_cap)

        if recompute_up:
            del up_out
            ctx.save_for_backward(sorted_tokens, None, sw, sorted_token_idx.contiguous(), up_proj, down_proj, offs)
            ctx.recompute_up = True
            _MEMOPT_HITS["ffn_recompute_up"] += 1
        else:
            ctx.save_for_backward(sorted_tokens, up_out, sw, sorted_token_idx.contiguous(), up_proj, down_proj, offs)
            ctx.recompute_up = False

        _MEMOPT_HITS["ffn_unpermute_fwd"] += 1
        _MEMOPT_HITS["ffn_fwd"] += 1
        return unperm

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        sorted_tokens, up_out, sw, sorted_token_idx, up_proj, down_proj, offs = ctx.saved_tensors

        needs_sorted = ctx.needs_input_grad[0]
        needs_weights = ctx.needs_input_grad[1]
        needs_up = ctx.needs_input_grad[2]
        needs_down = ctx.needs_input_grad[3]
        needs_up_stage = needs_sorted or needs_up
        needs_any = needs_up_stage or needs_weights or needs_down

        if not needs_any:
            return (None,) * 13

        output_dtype = ctx.output_dtype
        n_sorted = sorted_token_idx.shape[0]
        hidden = grad_out.shape[-1]
        active_n_ptr = offs[-1:] if (ctx.fixed_cap and grad_out.is_cuda) else None

        if grad_out.is_cuda:
            grad_out_w = grad_out.to(output_dtype)
            if grad_out_w.stride(-1) != 1:
                grad_out_w = grad_out_w.contiguous()
            grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=output_dtype)
            dummy_gw = torch.empty(0, device=grad_out.device, dtype=torch.float32)
            if n_sorted > 0:
                has_active = active_n_ptr is not None
                unperm_bwd_grid = (min(n_sorted, 2048),) if has_active else (n_sorted,)
                moe_permute._weighted_unpermute_bwd_v2_kernel[unperm_bwd_grid](
                    grad_out_w,
                    grad_expert,  # unread when weight_grad=0
                    sw,
                    sorted_token_idx,
                    grad_expert,
                    dummy_gw,
                    active_n_ptr if has_active else sorted_token_idx,
                    hidden,
                    grad_out_w.stride(0),
                    0,  # weight_grad=0 -> zero expert_out reads
                    HAS_ACTIVE_N=has_active,
                    BLOCK_H=moe_permute._BLOCK_H,
                    ALIGNED8=(hidden % 8 == 0 and grad_out_w.stride(0) % 8 == 0),
                    num_warps=4,
                )
        else:
            gathered = grad_out.to(output_dtype).index_select(0, sorted_token_idx)
            grad_expert = gathered * sw.unsqueeze(-1).to(output_dtype)

        if ctx.recompute_up:
            up_out = F.grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = _relu2_fwd(up_out, active_rows_ptr=active_n_ptr)
        grad_act, grad_down = grouped_mm_grads(
            act_out,
            down_proj.to(output_dtype),
            grad_expert,
            offs,
            needs_up_stage or needs_weights,
            needs_down,
        )
        del act_out, grad_expert

        grad_sorted = None
        grad_weights = None
        grad_up = None
        if needs_up_stage or needs_weights:
            if grad_out.is_cuda:
                grad_up_out = torch.empty_like(up_out)
                gw_f32 = (
                    torch.empty((n_sorted,), device=up_out.device, dtype=torch.float32)
                    if needs_weights
                    else torch.empty(0, device=up_out.device, dtype=torch.float32)
                )
                if n_sorted > 0:
                    width = up_out.shape[-1]
                    has_active = active_n_ptr is not None
                    single_pass = width <= 2048
                    block_m = max(16, triton.next_power_of_2(width)) if single_pass else 1024
                    num_warps = 8 if single_pass and block_m >= 1024 else 4
                    relu2_bwd_grid = (min(n_sorted, 2048),) if has_active else (n_sorted,)
                    _relu2_bwd_and_router_wgrad_kernel[relu2_bwd_grid](
                        up_out,
                        grad_act,
                        sw,
                        grad_up_out,
                        gw_f32,
                        active_n_ptr if has_active else sorted_token_idx,
                        n_sorted,
                        width,
                        up_out.stride(0),
                        grad_act.stride(0),
                        grad_up_out.stride(0),
                        COMPUTE_WGRAD=bool(needs_weights),
                        HAS_ACTIVE_N=has_active,
                        BLOCK_M=block_m,
                        SINGLE_PASS=single_pass,
                        ALIGNED8=(width % 8 == 0 and up_out.stride(0) % 8 == 0 and grad_act.stride(0) % 8 == 0),
                        num_warps=num_warps,
                    )
                del grad_act, up_out
                if needs_weights:
                    grad_weights = gw_f32.to(sw.dtype)
            else:
                u_f = up_out.float()
                ga_f = grad_act.float()
                grad_up_out = torch.where(u_f > 0.0, 2.0 * u_f * ga_f, 0.0).to(output_dtype)
                if needs_weights:
                    a_f = F.relu(u_f).square().to(output_dtype).float()
                    dot = (a_f * ga_f).sum(dim=-1)
                    w_f = sw.float()
                    grad_weights = torch.where(w_f.abs() > 1e-20, dot / w_f, torch.zeros_like(dot)).to(sw.dtype)
                del grad_act, up_out
            if needs_up_stage:
                grad_sorted, grad_up = grouped_mm_grads(
                    sorted_tokens.to(output_dtype),
                    up_proj.to(output_dtype),
                    grad_up_out.to(output_dtype),
                    offs,
                    needs_sorted,
                    needs_up,
                )
            del grad_up_out

        if grad_sorted is not None and grad_sorted.dtype != sorted_tokens.dtype:
            grad_sorted = grad_sorted.to(sorted_tokens.dtype)
        if grad_weights is not None and grad_weights.dtype != sw.dtype:
            grad_weights = grad_weights.to(sw.dtype)
        if grad_up is not None and grad_up.dtype != up_proj.dtype:
            grad_up = grad_up.to(up_proj.dtype)
        if grad_down is not None and grad_down.dtype != down_proj.dtype:
            grad_down = grad_down.to(down_proj.dtype)

        return grad_sorted, grad_weights, grad_up, grad_down, None, None, None, None, None, None, None, None, None


class _MemOptNemotronFFN(torch.autograd.Function):
    """Direct-grad Nemotron-H routed MoE FFN that drops ``act_out`` and optionally async-offloads ``up_out``."""

    @staticmethod
    def forward(
        ctx,
        sorted_tokens: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs_i32: torch.Tensor,
        output_dtype: torch.dtype,
        offload: bool,
        layer_key: int,
        recompute_up: bool = False,
    ) -> torch.Tensor:
        offs = offs_i32.to(torch.int32)
        st = sorted_tokens.to(output_dtype)
        up_w = up_proj.to(output_dtype)
        down_w = down_proj.to(output_dtype)

        up_out = F.grouped_mm(st, up_w, offs=offs)
        act_out = _relu2_fwd(up_out)
        expert_out = F.grouped_mm(act_out, down_w, offs=offs)
        del act_out

        ctx.output_dtype = output_dtype
        ctx.layer_key = layer_key

        if recompute_up:
            del up_out
            ctx.save_for_backward(sorted_tokens, None, up_proj, down_proj, offs)
            ctx.recompute_up = True
            _MEMOPT_HITS["ffn_recompute_up"] += 1
        else:
            ctx.save_for_backward(sorted_tokens, up_out, up_proj, down_proj, offs)
            ctx.recompute_up = False

        _MEMOPT_HITS["ffn_fwd"] += 1
        return expert_out

    @staticmethod
    def backward(ctx, grad_expert: torch.Tensor):
        sorted_tokens, up_out, up_proj, down_proj, offs = ctx.saved_tensors

        needs_sorted = ctx.needs_input_grad[0]
        needs_up = ctx.needs_input_grad[1]
        needs_down = ctx.needs_input_grad[2]
        needs_up_stage = needs_sorted or needs_up
        needs_any = needs_up_stage or needs_down

        if not needs_any:
            return None, None, None, None, None, None, None, None

        output_dtype = ctx.output_dtype
        if ctx.recompute_up:
            up_out = F.grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = _relu2_fwd(up_out)
        grad_act, grad_down = grouped_mm_grads(
            act_out,
            down_proj.to(output_dtype),
            grad_expert.to(output_dtype),
            offs,
            needs_up_stage,
            needs_down,
        )
        del act_out

        grad_sorted = None
        grad_up = None
        if needs_up_stage:
            grad_up_out = _relu2_bwd(up_out, grad_act)
            del grad_act, up_out
            grad_sorted, grad_up = grouped_mm_grads(
                sorted_tokens.to(output_dtype),
                up_proj.to(output_dtype),
                grad_up_out.to(output_dtype),
                offs,
                needs_sorted,
                needs_up,
            )
            del grad_up_out

        if grad_sorted is not None and grad_sorted.dtype != sorted_tokens.dtype:
            grad_sorted = grad_sorted.to(sorted_tokens.dtype)
        if grad_up is not None and grad_up.dtype != up_proj.dtype:
            grad_up = grad_up.to(up_proj.dtype)
        if grad_down is not None and grad_down.dtype != down_proj.dtype:
            grad_down = grad_down.to(down_proj.dtype)

        return grad_sorted, grad_up, grad_down, None, None, None, None, None


class _MemOptNemotronSharedMLP(torch.autograd.Function):
    """Direct-grad Nemotron-H bias-free ``relu2`` shared MLP that drops ``a = relu2(h)`` and recomputes it via
    Triton during backward (optionally async-offloading ``h`` if requested)."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        offload: bool,
        layer_key: int,
        h_out: torch.Tensor | None = None,
        recompute_h: bool = False,
    ) -> torch.Tensor:
        if h_out is not None and not recompute_h:
            x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
            w_up = up_weight if up_weight.dtype == x_2d.dtype else up_weight.to(x_2d.dtype)
            torch.mm(x_2d, w_up.t(), out=h_out.view(-1, up_weight.shape[0]))
            h = h_out
        else:
            h = F.linear(hidden_states, up_weight)
        compute_dtype = h.dtype
        a = _relu2_fwd(h)
        if recompute_h:
            del h
            h = None
        y = F.linear(a, down_weight)
        del a

        ctx.layer_key = layer_key
        ctx.compute_dtype = compute_dtype
        if recompute_h:
            ctx.save_for_backward(hidden_states, None, up_weight, down_weight)
            ctx.recompute_h = True
            _MEMOPT_HITS["shared_mlp_recompute_h"] += 1
        else:
            ctx.save_for_backward(hidden_states, h, up_weight, down_weight)
            ctx.recompute_h = False

        _MEMOPT_HITS["shared_mlp_fwd"] += 1
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hidden_states, h, up_weight, down_weight = ctx.saved_tensors

        needs_x = ctx.needs_input_grad[0]
        needs_up_w = ctx.needs_input_grad[1]
        needs_down_w = ctx.needs_input_grad[2]
        needs_any = needs_x or needs_up_w or needs_down_w

        if not needs_any:
            return None, None, None, None, None, None, None

        compute_dtype = ctx.compute_dtype if h is None else h.dtype
        orig_shape = hidden_states.shape
        x_2d = None
        if h is None and getattr(ctx, "recompute_h", False):
            x_2d = hidden_states.to(compute_dtype).reshape(-1, orig_shape[-1])
            w_up = up_weight if up_weight.dtype == compute_dtype else up_weight.to(compute_dtype)
            h_2d = torch.mm(x_2d, w_up.t())
        else:
            h_2d = _as_rows(h)
        grad_out_2d = grad_out.to(compute_dtype).reshape(-1, grad_out.shape[-1])
        a_2d = _relu2_fwd(h_2d)

        grad_down_w = None
        if needs_down_w:
            grad_down_w = grad_out_2d.t().matmul(a_2d)
            if grad_down_w.dtype != down_weight.dtype:
                grad_down_w = grad_down_w.to(down_weight.dtype)
        del a_2d

        grad_x = None
        grad_up_w = None
        if needs_x or needs_up_w:
            grad_a = grad_out_2d.matmul(down_weight.to(compute_dtype))
            grad_h = _relu2_bwd(h_2d, grad_a)
            del grad_a, h_2d
            if needs_up_w:
                if x_2d is None:
                    x_2d = hidden_states.to(compute_dtype).reshape(-1, orig_shape[-1])
                grad_up_w = grad_h.t().matmul(x_2d)
                if grad_up_w.dtype != up_weight.dtype:
                    grad_up_w = grad_up_w.to(up_weight.dtype)
            if needs_x:
                grad_x = grad_h.matmul(up_weight.to(compute_dtype)).view(orig_shape)
                if grad_x.dtype != hidden_states.dtype:
                    grad_x = grad_x.to(hidden_states.dtype)

        return grad_x, grad_up_w, grad_down_w, None, None, None, None


def nemotron_memopt_ffn(
    sorted_tokens: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    offs_i32: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    offload: bool = False,
    layer_key: int = 0,
    recompute_up: bool = False,
) -> torch.Tensor:
    """Memory-efficient direct-grad Nemotron MoE FFN (drops ``act_out``; optionally drops or offloads ``up_out``)."""
    if not nemotron_memopt_ffn_enabled():
        offs = offs_i32.to(torch.int32)
        up_out = grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = fused_relu2(up_out).to(output_dtype)
        return grouped_mm(act_out, down_proj.to(output_dtype), offs=offs)

    if not torch.is_grad_enabled() or not (
        sorted_tokens.requires_grad or up_proj.requires_grad or down_proj.requires_grad
    ):
        offs = offs_i32.to(torch.int32)
        up_out = F.grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = _relu2_fwd(up_out)
        return F.grouped_mm(act_out, down_proj.to(output_dtype), offs=offs)

    return _MemOptNemotronFFN.apply(
        sorted_tokens,
        up_proj,
        down_proj,
        offs_i32,
        output_dtype,
        bool(offload),
        layer_key,
        bool(recompute_up),
    )


def nemotron_memopt_ffn_and_unpermute(
    sorted_tokens: torch.Tensor,
    sorted_weights: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    offs_i32: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    wire_padded_cols: int = 0,
    offload: bool = False,
    layer_key: int = 0,
    recompute_up: bool = False,
    fixed_cap: bool = False,
) -> torch.Tensor:
    """Fused direct-grad Nemotron MoE FFN + weighted unpermute dropping both ``act_out`` and ``expert_out``."""
    if not nemotron_memopt_ffn_enabled():
        offs = offs_i32.to(torch.int32)
        up_out = grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = fused_relu2(up_out).to(output_dtype)
        expert_out = grouped_mm(act_out, down_proj.to(output_dtype), offs=offs)
        return moe_permute.MoEWeightedUnpermute.apply(
            expert_out.to(output_dtype).contiguous(),
            sorted_weights.to(output_dtype),
            sorted_token_idx,
            inv_map,
            int(wire_padded_cols),
        )

    if not torch.is_grad_enabled() or not (
        sorted_tokens.requires_grad or sorted_weights.requires_grad or up_proj.requires_grad or down_proj.requires_grad
    ):
        offs = offs_i32.to(torch.int32)
        active_n_ptr = offs[-1:] if (fixed_cap and sorted_tokens.is_cuda) else None
        up_out = F.grouped_mm(sorted_tokens.to(output_dtype), up_proj.to(output_dtype), offs=offs)
        act_out = _relu2_fwd(up_out, active_rows_ptr=active_n_ptr)
        expert_out = F.grouped_mm(act_out, down_proj.to(output_dtype), offs=offs)
        return moe_permute.gather_reduce_rows(
            expert_out.to(output_dtype).contiguous(),
            inv_map,
            sorted_weights.to(output_dtype).contiguous(),
            wire_padded_cols=int(wire_padded_cols),
        )

    return _MemOptNemotronFFNAndUnpermute.apply(
        sorted_tokens,
        sorted_weights,
        up_proj,
        down_proj,
        offs_i32,
        sorted_token_idx,
        inv_map,
        output_dtype,
        int(wire_padded_cols),
        bool(offload),
        layer_key,
        bool(recompute_up),
        bool(fixed_cap),
    )


def nemotron_memopt_shared_mlp(
    hidden_states: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    offload: bool = False,
    layer_key: int = 0,
    h_out: torch.Tensor | None = None,
    recompute_h: bool = False,
) -> torch.Tensor:
    """Memory-efficient direct-grad Nemotron bias-free ``relu2`` shared MLP (drops ``a = relu2(h)`` and optionally
    recomputes ``h = x @ up_weight.T`` in backward)."""
    if not nemotron_memopt_ffn_enabled():
        h = F.linear(hidden_states, up_weight)
        a = fused_relu2(h).to(h.dtype)
        return F.linear(a, down_weight)

    if not torch.is_grad_enabled() or not (
        hidden_states.requires_grad or up_weight.requires_grad or down_weight.requires_grad
    ):
        h = F.linear(hidden_states, up_weight)
        a = _relu2_fwd(h)
        return F.linear(a, down_weight)

    return _MemOptNemotronSharedMLP.apply(
        hidden_states,
        up_weight,
        down_weight,
        bool(offload),
        layer_key,
        h_out,
        bool(recompute_h),
    )
