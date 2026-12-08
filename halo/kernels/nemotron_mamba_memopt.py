"""Single-autograd-node memory-optimized Nemotron-H Mamba-2 mixer with tiered HBM modes.

Replaces 6 separate autograd nodes (``in_proj`` -> ``fast_split3_last_dim`` -> ``causal_conv1d_fn`` ->
``nemotron_ssd_split_and_scan`` -> ``_FusedNemotronRMSNormGated`` -> ``out_proj``) with one fused
``autograd.Function`` supporting three HBM modes:

- ``"full"`` (``<= 16,384`` tokens, e.g. ``4096x1``): keeps all intermediates, zero extra recompute, eliminates
  5 autograd nodes/layer (115 across 23 Mamba-2 layers) and eliminates ``_pack3_last_dim_kernel`` by writing
  ``d_gate``, ``d_xbc``, and ``d_dt`` directly into ``d_proj``.
- ``"recompute_conv_norm"`` (Mode A, last ``K_A`` layers at ``> 16,384`` tokens; default 5 on <170 GiB H200,
  23 on >=170 GiB B200): drops ``conv_out`` (576 MiB) + ``norm_out`` (384 MiB) = -960 MiB/layer at 49k and
  recomputes only those two cheap kernels (~0.84 ms) in backward.
- ``"recompute_proj_conv_norm"`` (Mode B, remaining bottom layers at ``> 16,384`` tokens on <170 GiB H200):
  also drops ``proj`` (966 MiB), saving only ``x`` + ``scan_3d`` + ``rstd`` (+0.376 GiB net over full checkpoint!)
  while avoiding SSD scan recomputation and keeping all 23 Mamba-2 layers direct for fused ``Add+RMSNorm``.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from halo.env import env_flag, env_non_negative_int
from halo.kernels.fused_rmsnorm_residual import (
    _add_rmsnorm_fwd_kernel,
    _as_2d,
    _is_aligned8,
    _launch_rmsnorm_bwd,
    _num_warps_for_block,
    _rmsnorm_fwd_kernel,
    bump_fused_rmsnorm_hit,
    launch_rmsnorm_apply_rstd,
)
from halo.kernels.nemotron_ssd import (
    _KERNEL_HITS,
    _norm_gated_backward_core,
    _read_ssd_forward_flags,
    _ssd_backward_core,
    _ssd_forward_core,
    launch_norm_gated_fwd,
    nemotron_gated_norm_enabled,
)
from halo.kernels.triton_launch import fast_launch, int_spec_mask, tensor_spec_mask

_MAMBA_MEMOPT_HITS: dict[str, int] = {
    "full": 0,
    "recompute_conv_norm": 0,
    "recompute_proj_conv_norm": 0,
    "drop_scan": 0,
}

_VRAM_GIB_CACHE: dict[int, float] = {}
_CAUSAL_CONV1D_FUNCS: tuple | None = None
_CAUSAL_CONV1D_PROBED = False


def nemotron_mamba_memopt_enabled() -> bool:
    """Single-node tiered memory-optimized Mamba-2 mixer."""
    return env_flag("HALO_NEMOTRON_MAMBA_MEMOPT", True) and env_flag("HALO_NEMOTRON_KERNELS", True)


def get_nemotron_mamba_memopt_hits() -> dict[str, int]:
    return dict(_MAMBA_MEMOPT_HITS)


def reset_nemotron_mamba_memopt_hits() -> None:
    for k in _MAMBA_MEMOPT_HITS:
        _MAMBA_MEMOPT_HITS[k] = 0


def _get_causal_conv1d_funcs():
    global _CAUSAL_CONV1D_FUNCS, _CAUSAL_CONV1D_PROBED
    if not _CAUSAL_CONV1D_PROBED:
        _CAUSAL_CONV1D_PROBED = True
        try:
            from causal_conv1d.causal_conv1d_interface import (  # noqa: PLC0415
                causal_conv1d_bwd_function,
                causal_conv1d_fwd_function,
            )

            _CAUSAL_CONV1D_FUNCS = (causal_conv1d_fwd_function, causal_conv1d_bwd_function)
        except Exception:
            _CAUSAL_CONV1D_FUNCS = None
    return _CAUSAL_CONV1D_FUNCS


def _device_vram_gib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _VRAM_GIB_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_properties(idx).total_memory / (1024.0**3)
        _VRAM_GIB_CACHE[idx] = cached
    return cached


def should_drop_mamba_scan(
    n_tokens: int,
    mode: str,
    device: torch.device,
    *,
    rank_from_top: int | None = None,
    vram_gib_override: float | None = None,
) -> bool:
    """Drop ``scan_3d`` (~0.375 GiB/layer = 8.63 GiB across 23 layers at 49k) in non-full Mamba memopt modes on
    <170 GiB GPUs above 32k tokens, recomputing it cheaply via ``_ssd_forward_core`` in backward (+0.61 ms/layer)
    while reusing ``(dt_out, g_cs, h_starts, cb)`` with zero duplicate SSD state work.

    On >=135 GiB GPUs (e.g. H200), keeps ``scan_3d`` in the top ``HALO_NEMOTRON_MAMBA_KEEP_SCAN_LAYERS_49K``
    (default 0; set > 0 to trade HBM for less scan recompute) layers when ``rank_from_top`` is provided unless
    ``HALO_NEMOTRON_MAMBA_DROP_SCAN`` is explicitly set.
    """
    if mode == "full":
        return False
    vram_gib = _device_vram_gib(device) if vram_gib_override is None else float(vram_gib_override)
    default_drop = n_tokens > 32768 and vram_gib < 170.0
    raw_override = os.environ.get("HALO_NEMOTRON_MAMBA_DROP_SCAN")
    if raw_override is not None and raw_override.strip():
        return env_flag("HALO_NEMOTRON_MAMBA_DROP_SCAN", default_drop)
    if default_drop and rank_from_top is not None and vram_gib >= 135.0:
        keep_scan_layers = env_non_negative_int("HALO_NEMOTRON_MAMBA_KEEP_SCAN_LAYERS_49K", 0)
        if rank_from_top < keep_scan_layers:
            return False
    return default_drop


def resolve_mamba_memopt_mode(
    n_tokens: int,
    rank_from_top: int | None,
    device: torch.device,
    *,
    vram_gib_override: float | None = None,
) -> str:
    """Choose ``'full'``, ``'recompute_conv_norm'`` (Mode A), or ``'recompute_proj_conv_norm'`` (Mode B)."""
    min_tokens = env_non_negative_int("HALO_NEMOTRON_MAMBA_MEMOPT_MIN_TOKENS", 16384)
    if n_tokens <= min_tokens:
        return "full"
    vram_gib = _device_vram_gib(device) if vram_gib_override is None else float(vram_gib_override)
    if vram_gib >= 170.0:
        default_mode_a = 23
    elif n_tokens <= 32768:
        default_mode_a = env_non_negative_int("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_32K", 23)
    elif vram_gib >= 135.0:
        default_mode_a = env_non_negative_int("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_49K", 18)
    else:
        default_mode_a = 0
    if os.environ.get("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS") is not None:
        mode_a_layers = env_non_negative_int("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS", default_mode_a)
    else:
        mode_a_layers = default_mode_a
    if rank_from_top is None or rank_from_top < mode_a_layers:
        return "recompute_conv_norm"
    return "recompute_proj_conv_norm"


def _is_plain_bias_free_linear(mod: object) -> bool:
    if type(mod) is not nn.Linear or mod.bias is not None:
        return False
    if mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks or mod._backward_pre_hooks:
        return False
    return not (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    )


def can_use_nemotron_mamba_memopt(mixer: nn.Module) -> bool:
    """True when ``mixer`` is a plain adapter-free NemotronHMamba2Mixer eligible for ``_FusedMemOptMamba2``."""
    if not (nemotron_mamba_memopt_enabled() and nemotron_gated_norm_enabled()):
        return False
    if _get_causal_conv1d_funcs() is None:
        return False
    if not _is_plain_bias_free_linear(getattr(mixer, "in_proj", None)):
        return False
    if not _is_plain_bias_free_linear(getattr(mixer, "out_proj", None)):
        return False
    conv = getattr(mixer, "conv1d", None)
    if type(conv) is not nn.Conv1d:
        return False
    if conv._forward_hooks or conv._forward_pre_hooks or conv._backward_hooks or conv._backward_pre_hooks:
        return False
    norm = getattr(mixer, "norm", None)
    if norm is None or type(norm).__name__ != "NemotronHRMSNormGated":
        return False
    if norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks:
        return False
    return getattr(mixer, "activation", None) in ("silu", "swish")


class _FusedMemOptMamba2(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_in: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        a_log: torch.Tensor,
        d_param: torch.Tensor,
        dt_bias: torch.Tensor | None,
        norm_w: torch.Tensor,
        w_out: torch.Tensor,
        seq_idx: torch.Tensor | None,
        heads: int,
        head_dim: int,
        groups: int,
        state_size: int,
        group_size: int,
        norm_eps: float,
        dt_limit: tuple[float, float],
        mode: str,
        rank_from_top: int | None = None,
    ) -> torch.Tensor:
        conv_fwd_fn, _ = _get_causal_conv1d_funcs()
        B, S, _ = x.shape
        d_inner = heads * head_dim
        gn = groups * state_size
        conv_dim = d_inner + 2 * gn

        proj = F.linear(x, w_in)
        gate = proj[:, :, :d_inner]
        xbc_in = proj[:, :, d_inner : d_inner + conv_dim]
        dt = proj[:, :, d_inner + conv_dim :]

        conv_w_2d = conv_w.squeeze(1)
        if not conv_w_2d.is_contiguous():
            conv_w_2d = conv_w_2d.contiguous()
        conv_b_c = (conv_b if conv_b.is_contiguous() else conv_b.contiguous()) if conv_b is not None else None
        seq_c = (seq_idx if seq_idx.is_contiguous() else seq_idx.contiguous()) if seq_idx is not None else None

        xbc_cl = xbc_in.transpose(1, 2)
        if xbc_cl.stride(2) != 1 and xbc_cl.stride(1) != 1:
            xbc_cl = xbc_cl.contiguous()
        conv_out = conv_fwd_fn(xbc_cl, conv_w_2d, conv_b_c, seq_c, None, None, True).transpose(1, 2)
        if conv_out.stride(-1) != 1:
            conv_out = conv_out.contiguous()

        a_log_c = a_log if a_log.is_contiguous() else a_log.contiguous()
        d_c = d_param if d_param.is_contiguous() else d_param.contiguous()
        dt_bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if dt_bias is not None else None

        h_view = conv_out[:, :, :d_inner].view(B, S, heads, head_dim)
        b_view = conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size)
        c_view = conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size)
        cast_free, use_bf16_dot, save_states = _read_ssd_forward_flags(True, B, S, conv_out.dtype == torch.bfloat16)
        if mode != "full":
            save_states = False

        scan_out, _, dt_out, g_cs, h_starts, cb = _ssd_forward_core(
            h_view,
            dt,
            a_log_c,
            b_view,
            c_view,
            d_c,
            dt_bias_c,
            None,
            seq_c,
            True,
            dt_limit,
            False,
            cast_free,
            use_bf16_dot,
            a_is_log=True,
        )
        scan_3d = scan_out.reshape(B, S, d_inner)
        del scan_out, h_view, b_view, c_view, xbc_cl, xbc_in, dt
        if not save_states:
            del dt_out, g_cs, h_starts, cb
        if mode != "full":
            del conv_out

        norm_w_c = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
        norm_out_dtype = (
            norm_w_c.dtype if norm_w_c.dtype == scan_3d.dtype else torch.promote_types(norm_w_c.dtype, scan_3d.dtype)
        )
        norm_out = torch.empty((B, S, d_inner), device=x.device, dtype=norm_out_dtype)
        rstd = torch.empty((B * S, groups), device=x.device, dtype=torch.float32)
        if B * S > 0 and d_inner > 0:
            launch_norm_gated_fwd(scan_3d, gate, norm_w_c, norm_out, rstd, group_size, float(norm_eps), store_rstd=True)
        del gate
        if mode == "recompute_proj_conv_norm":
            del proj
        norm_in = norm_out if norm_out.dtype == x.dtype else norm_out.to(x.dtype)
        del norm_out
        y = F.linear(norm_in, w_out)
        if mode != "full":
            del norm_in

        ctx.mode = mode
        ctx.has_saved_states = save_states
        ctx.cast_free = cast_free
        ctx.use_bf16_dot = use_bf16_dot
        ctx.heads = heads
        ctx.head_dim = head_dim
        ctx.groups = groups
        ctx.state_size = state_size
        ctx.group_size = group_size
        ctx.norm_eps = float(norm_eps)
        ctx.dt_limit = dt_limit
        ctx.conv_w_shape = conv_w.shape
        ctx.orig_dtypes = (
            x.dtype,
            w_in.dtype,
            conv_w.dtype,
            conv_b.dtype if conv_b is not None else None,
            a_log.dtype,
            d_param.dtype,
            dt_bias.dtype if dt_bias is not None else None,
            norm_w.dtype,
            w_out.dtype,
        )

        drop_scan = should_drop_mamba_scan(B * S, mode, x.device, rank_from_top=rank_from_top)
        if drop_scan:
            saved_scan_3d = None
            del scan_3d
            _MAMBA_MEMOPT_HITS["drop_scan"] += 1
        else:
            saved_scan_3d = scan_3d

        if mode == "recompute_proj_conv_norm":
            ctx.save_for_backward(
                x,
                None,
                None,
                None,
                w_in,
                conv_w_2d,
                conv_b_c,
                a_log_c,
                d_c,
                dt_bias_c,
                norm_w_c,
                w_out,
                saved_scan_3d,
                rstd,
                seq_c,
            )
        elif mode == "recompute_conv_norm":
            ctx.save_for_backward(
                x,
                proj,
                None,
                None,
                w_in,
                conv_w_2d,
                conv_b_c,
                a_log_c,
                d_c,
                dt_bias_c,
                norm_w_c,
                w_out,
                saved_scan_3d,
                rstd,
                seq_c,
            )
        else:
            if save_states:
                ctx.save_for_backward(
                    x,
                    proj,
                    conv_out,
                    norm_in,
                    w_in,
                    conv_w_2d,
                    conv_b_c,
                    a_log_c,
                    d_c,
                    dt_bias_c,
                    norm_w_c,
                    w_out,
                    scan_3d,
                    rstd,
                    seq_c,
                    dt_out,
                    g_cs,
                    h_starts,
                    cb,
                )
            else:
                ctx.save_for_backward(
                    x,
                    proj,
                    conv_out,
                    norm_in,
                    w_in,
                    conv_w_2d,
                    conv_b_c,
                    a_log_c,
                    d_c,
                    dt_bias_c,
                    norm_w_c,
                    w_out,
                    scan_3d,
                    rstd,
                    seq_c,
                )

        _MAMBA_MEMOPT_HITS[mode] += 1
        _KERNEL_HITS["ssd"] += 1
        _KERNEL_HITS["mamba_zero_cat_ssd"] += 1
        _KERNEL_HITS["gated_norm"] += 1
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        conv_fwd_fn, conv_bwd_fn = _get_causal_conv1d_funcs()
        saved = ctx.saved_tensors
        if ctx.has_saved_states:
            (
                x,
                proj,
                conv_out,
                norm_in,
                w_in,
                conv_w_2d,
                conv_b_c,
                a_log_c,
                d_c,
                dt_bias_c,
                norm_w_c,
                w_out,
                scan_3d,
                rstd,
                seq_c,
                dt_out,
                g_cs,
                h_starts,
                cb,
            ) = saved
        else:
            (
                x,
                proj,
                conv_out,
                norm_in,
                w_in,
                conv_w_2d,
                conv_b_c,
                a_log_c,
                d_c,
                dt_bias_c,
                norm_w_c,
                w_out,
                scan_3d,
                rstd,
                seq_c,
            ) = saved
            dt_out = g_cs = h_starts = cb = None
        del saved

        B, S, H = x.shape
        heads, head_dim, groups, state_size = ctx.heads, ctx.head_dim, ctx.groups, ctx.state_size
        group_size = ctx.group_size
        d_inner = heads * head_dim
        gn = groups * state_size
        conv_dim = d_inner + 2 * gn
        proj_dim = d_inner + conv_dim + heads

        # 1. Recompute proj if Mode B
        if proj is None:
            proj = F.linear(x, w_in)
        gate = proj[:, :, :d_inner]
        xbc_in = proj[:, :, d_inner : d_inner + conv_dim]
        dt = proj[:, :, d_inner + conv_dim :]

        # 1b. Recompute conv_out + scan_3d + SSD states if drop_scan dropped scan_3d (reuses states in step 6!)
        has_saved_states = ctx.has_saved_states
        xbc_cl: torch.Tensor | None = None
        if scan_3d is None:
            xbc_cl = xbc_in.transpose(1, 2)
            if xbc_cl.stride(2) != 1 and xbc_cl.stride(1) != 1:
                xbc_cl = xbc_cl.contiguous()
            if conv_out is None:
                conv_out = conv_fwd_fn(xbc_cl, conv_w_2d, conv_b_c, seq_c, None, None, True).transpose(1, 2)
                if conv_out.stride(-1) != 1:
                    conv_out = conv_out.contiguous()
            h_view_fwd = conv_out[:, :, :d_inner].view(B, S, heads, head_dim)
            b_view_fwd = conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size)
            c_view_fwd = conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size)
            scan_out, _, dt_out, g_cs, h_starts, cb = _ssd_forward_core(
                h_view_fwd,
                dt,
                a_log_c,
                b_view_fwd,
                c_view_fwd,
                d_c,
                dt_bias_c,
                None,
                seq_c,
                True,
                ctx.dt_limit,
                False,
                ctx.cast_free,
                ctx.use_bf16_dot,
                a_is_log=True,
            )
            scan_3d = scan_out.reshape(B, S, d_inner)
            del scan_out, h_view_fwd, b_view_fwd, c_view_fwd
            has_saved_states = True

        # 2. Recompute norm_in if Mode A / Mode B
        if norm_in is None:
            norm_out_dtype = (
                norm_w_c.dtype if norm_w_c.dtype == scan_3d.dtype else torch.promote_types(norm_w_c.dtype, scan_3d.dtype)
            )
            norm_out = torch.empty((B, S, d_inner), device=x.device, dtype=norm_out_dtype)
            if B * S > 0 and d_inner > 0:
                launch_norm_gated_fwd(
                    scan_3d, gate, norm_w_c, norm_out, None, group_size, ctx.norm_eps, store_rstd=False
                )
            norm_in = norm_out if norm_out.dtype == x.dtype else norm_out.to(x.dtype)
            del norm_out

        # 3. out_proj backward
        gy2 = grad_y.reshape(-1, H)
        w_out_c = w_out if w_out.dtype == gy2.dtype else w_out.to(gy2.dtype)
        d_norm_out = torch.mm(gy2, w_out_c).view(B, S, d_inner)
        dw_out = torch.mm(gy2.t(), norm_in.reshape(-1, d_inner)) if ctx.needs_input_grad[8] else None
        del norm_in, gy2

        # Allocate d_proj once so d_gate, d_xbc, and d_dt write directly without _pack3_last_dim_kernel!
        d_proj = torch.empty((B, S, proj_dim), device=x.device, dtype=x.dtype)

        # 4. norm_gated backward -> write d_gate directly into d_proj[:, :, :d_inner]!
        d_scan_3d, d_norm_w, _ = _norm_gated_backward_core(
            scan_3d,
            norm_w_c,
            gate,
            rstd,
            d_norm_out,
            (B, S, d_inner),
            group_size,
            ctx.cast_free,
            dg_out=d_proj[:, :, :d_inner],
        )
        del d_norm_out, scan_3d, rstd, gate

        # 5. Recompute conv_out if Mode A / Mode B (skip when step 1b already computed it)
        if xbc_cl is None:
            xbc_cl = xbc_in.transpose(1, 2)
            if xbc_cl.stride(2) != 1 and xbc_cl.stride(1) != 1:
                xbc_cl = xbc_cl.contiguous()
        if conv_out is None:
            conv_out = conv_fwd_fn(xbc_cl, conv_w_2d, conv_b_c, seq_c, None, None, True).transpose(1, 2)
            if conv_out.stride(-1) != 1:
                conv_out = conv_out.contiguous()

        # 6. SSD backward
        h_view = conv_out[:, :, :d_inner].view(B, S, heads, head_dim)
        b_view = conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size)
        c_view = conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size)
        d_conv_out = torch.empty((B, S, conv_dim), device=x.device, dtype=conv_out.dtype)
        d_dt, d_alog, d_d, d_dt_bias, _ = _ssd_backward_core(
            h_view,
            dt,
            a_log_c,
            b_view,
            c_view,
            d_c,
            dt_bias_c,
            None,
            seq_c,
            d_scan_3d.view(B, S, heads, head_dim),
            None,
            d_conv_out[:, :, :d_inner].view(B, S, heads, head_dim),
            d_conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size),
            d_conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size),
            dt_out=dt_out,
            g_cs=g_cs,
            h_starts=h_starts,
            cb=cb,
            has_saved_states=has_saved_states,
            dt_softplus=True,
            dt_limit=ctx.dt_limit,
            use_bf16_dot=ctx.use_bf16_dot,
            cast_free=ctx.cast_free,
            a_is_log=True,
        )
        del h_view, b_view, c_view, conv_out, d_scan_3d, dt, dt_out, g_cs, h_starts, cb

        # 7. Copy d_dt into d_proj and run causal_conv1d backward directly into d_proj[:, :, d_inner:d_inner+conv_dim]!
        d_proj[:, :, d_inner + conv_dim :].copy_(d_dt)
        del d_dt
        dxbc_buf = d_proj[:, :, d_inner : d_inner + conv_dim].transpose(1, 2)
        d_conv_out_cl = d_conv_out.transpose(1, 2)
        dx_out, d_conv_w_2d, d_conv_b, _ = conv_bwd_fn(
            xbc_cl,
            conv_w_2d,
            conv_b_c,
            d_conv_out_cl,
            seq_c,
            None,
            None,
            dxbc_buf,
            False,
            True,
        )
        if dx_out.data_ptr() != dxbc_buf.data_ptr():
            dxbc_buf.copy_(dx_out)
        del d_conv_out, d_conv_out_cl, dx_out, dxbc_buf, xbc_cl, xbc_in, proj

        # 8. in_proj backward
        dp2 = d_proj.view(-1, proj_dim)
        w_in_c = w_in if w_in.dtype == dp2.dtype else w_in.to(dp2.dtype)
        dx = torch.mm(dp2, w_in_c).view(B, S, H) if ctx.needs_input_grad[0] else None
        dw_in = torch.mm(dp2.t(), x.reshape(-1, H)) if ctx.needs_input_grad[1] else None
        del d_proj, dp2

        d_x_dt, d_win_dt, d_cw_dt, d_cb_dt, d_al_dt, d_d_dt, d_dtb_dt, d_nw_dt, d_wout_dt = ctx.orig_dtypes
        if dx is not None and dx.dtype != d_x_dt:
            dx = dx.to(d_x_dt)
        if dw_in is not None and dw_in.dtype != d_win_dt:
            dw_in = dw_in.to(d_win_dt)
        d_conv_w = None
        if ctx.needs_input_grad[2]:
            d_conv_w = d_conv_w_2d.view(ctx.conv_w_shape)
            if d_conv_w.dtype != d_cw_dt:
                d_conv_w = d_conv_w.to(d_cw_dt)
        if conv_b_c is None or not ctx.needs_input_grad[3]:
            d_conv_b = None
        elif d_conv_b is not None and d_cb_dt is not None and d_conv_b.dtype != d_cb_dt:
            d_conv_b = d_conv_b.to(d_cb_dt)
        if not ctx.needs_input_grad[4]:
            d_alog = None
        elif d_alog is not None and d_alog.dtype != d_al_dt:
            d_alog = d_alog.to(d_al_dt)
        if not ctx.needs_input_grad[5]:
            d_d = None
        elif d_d is not None and d_d.dtype != d_d_dt:
            d_d = d_d.to(d_d_dt)
        if dt_bias_c is None or not ctx.needs_input_grad[6]:
            d_dt_bias = None
        elif d_dt_bias is not None and d_dtb_dt is not None and d_dt_bias.dtype != d_dtb_dt:
            d_dt_bias = d_dt_bias.to(d_dtb_dt)
        if not ctx.needs_input_grad[7]:
            d_norm_w = None
        elif d_norm_w is not None and d_norm_w.dtype != d_nw_dt:
            d_norm_w = d_norm_w.to(d_nw_dt)
        if dw_out is not None and dw_out.dtype != d_wout_dt:
            dw_out = dw_out.to(d_wout_dt)

        return (
            dx,
            dw_in,
            d_conv_w,
            d_conv_b,
            d_alog,
            d_d,
            d_dt_bias,
            d_norm_w,
            dw_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def nemotron_mamba_memopt_forward(
    mixer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    seq_idx: torch.Tensor | None = None,
    mode: str | None = None,
) -> torch.Tensor:
    """Run ``mixer`` through single-node ``_FusedMemOptMamba2``."""
    n_tokens = hidden_states.shape[0] * hidden_states.shape[1]
    rank_from_top = getattr(mixer, "_halo_mamba_rank_from_top", None)
    resolved_mode = mode if mode is not None else resolve_mamba_memopt_mode(n_tokens, rank_from_top, hidden_states.device)
    return _FusedMemOptMamba2.apply(
        hidden_states,
        mixer.in_proj.weight,
        mixer.conv1d.weight,
        mixer.conv1d.bias,
        mixer.A_log,
        mixer.D,
        mixer.dt_bias,
        mixer.norm.weight,
        mixer.out_proj.weight,
        seq_idx,
        mixer.num_heads,
        mixer.head_dim,
        mixer.n_groups,
        mixer.ssm_state_size,
        mixer.norm.group_size,
        float(mixer.norm.variance_epsilon),
        mixer.time_step_limit,
        resolved_mode,
        rank_from_top,
    )


def _bump_add_rmsnorm_mamba_memopt_hits(mode: str, *, has_prev_res: bool) -> None:
    bump_fused_rmsnorm_hit(is_add=has_prev_res)
    _MAMBA_MEMOPT_HITS[mode] += 1
    _KERNEL_HITS["ssd"] += 1
    _KERNEL_HITS["mamba_zero_cat_ssd"] += 1
    _KERNEL_HITS["gated_norm"] += 1


def _mamba_memopt_full_forward_core(
    prev_residual: torch.Tensor | None,
    delta_in: torch.Tensor,
    block_norm_w: torch.Tensor,
    w_in: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    a_log: torch.Tensor,
    d_param: torch.Tensor,
    dt_bias: torch.Tensor | None,
    norm_w: torch.Tensor,
    w_out: torch.Tensor,
    seq_idx: torch.Tensor | None,
    block_norm_eps: float,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    group_size: int,
    norm_eps: float,
    dt_limit: tuple[float, float],
) -> tuple[
    torch.Tensor | None,
    torch.Tensor,
    tuple[torch.Tensor | None, ...],
    tuple[torch.Tensor | None, ...],
    torch.Tensor | None,
    tuple[tuple[int, ...], bool, bool, bool],
]:
    """Pure-compute forward for ``mode='full'`` fused ``Add+RMSNorm`` + Mamba-2 mixer.

    Shared between eager ``_FusedAddRMSNormMemOptMamba2`` and per-layer CUDA-graph capture in
    ``halo.kernels.nemotron_mamba_graph`` so both paths execute identical kernels and tensor layouts.
    """
    conv_fwd_fn, _ = _get_causal_conv1d_funcs()
    B, S, H = delta_in.shape
    n_rows = B * S
    d_inner = heads * head_dim
    gn = groups * state_size
    conv_dim = d_inner + 2 * gn

    block_norm_w_c = block_norm_w if block_norm_w.is_contiguous() else block_norm_w.contiguous()
    delta2d, orig_shape = _as_2d(delta_in)
    dev_idx = delta2d.device.index if delta2d.device.index is not None else torch.cuda.current_device()
    has_prev_res = prev_residual is not None
    block_rstd = torch.empty((n_rows,), device=delta2d.device, dtype=torch.float32)

    if has_prev_res:
        res2d, _ = _as_2d(prev_residual)
        out_dtype = torch.promote_types(res2d.dtype, delta2d.dtype)
        upd2d = torch.empty((n_rows, H), device=delta2d.device, dtype=out_dtype)
        x2d = torch.empty((n_rows, H), device=delta2d.device, dtype=out_dtype)
        if n_rows > 0:
            block_h = max(16, triton.next_power_of_2(H))
            num_warps = _num_warps_for_block(block_h)
            aligned8 = _is_aligned8(H, res2d, delta2d, block_norm_w_c, upd2d, x2d)
            s_r, s_d, s_u, s_y = res2d.stride(0), delta2d.stride(0), upd2d.stride(0), x2d.stride(0)
            fast_launch(
                _add_rmsnorm_fwd_kernel,
                (
                    res2d.dtype,
                    delta2d.dtype,
                    block_norm_w_c.dtype,
                    out_dtype,
                    H,
                    block_h,
                    aligned8,
                    num_warps,
                    tensor_spec_mask((res2d, delta2d, block_norm_w_c, upd2d, x2d, block_rstd)),
                    int_spec_mask((s_r, s_d, s_u, s_y)),
                ),
                (n_rows,),
                (res2d, delta2d, block_norm_w_c, upd2d, x2d, block_rstd, n_rows, s_r, s_d, s_u, s_y, float(block_norm_eps)),
                {"HIDDEN": H, "BLOCK_H": block_h, "ALIGNED8": aligned8, "num_warps": num_warps},
                dev_idx=dev_idx,
            )
    else:
        upd2d = delta2d
        x2d = torch.empty((n_rows, H), device=delta2d.device, dtype=delta2d.dtype)
        if n_rows > 0:
            block_h = max(16, triton.next_power_of_2(H))
            num_warps = _num_warps_for_block(block_h)
            aligned8 = _is_aligned8(H, upd2d, block_norm_w_c, x2d)
            s_x, s_y = upd2d.stride(0), x2d.stride(0)
            fast_launch(
                _rmsnorm_fwd_kernel,
                (
                    upd2d.dtype,
                    block_norm_w_c.dtype,
                    x2d.dtype,
                    H,
                    block_h,
                    aligned8,
                    num_warps,
                    tensor_spec_mask((upd2d, block_norm_w_c, x2d, block_rstd)),
                    int_spec_mask((s_x, s_y)),
                ),
                (n_rows,),
                (upd2d, block_norm_w_c, x2d, block_rstd, n_rows, s_x, s_y, float(block_norm_eps)),
                {"HIDDEN": H, "BLOCK_H": block_h, "ALIGNED8": aligned8, "num_warps": num_warps},
                dev_idx=dev_idx,
            )

    x = x2d.view(B, S, H)
    x_dtype = x.dtype
    x_device = x.device
    proj = F.linear(x, w_in)
    gate = proj[:, :, :d_inner]
    xbc_in = proj[:, :, d_inner : d_inner + conv_dim]
    dt = proj[:, :, d_inner + conv_dim :]

    conv_w_2d = conv_w.squeeze(1)
    if not conv_w_2d.is_contiguous():
        conv_w_2d = conv_w_2d.contiguous()
    conv_b_c = (conv_b if conv_b.is_contiguous() else conv_b.contiguous()) if conv_b is not None else None
    seq_c = (seq_idx if seq_idx.is_contiguous() else seq_idx.contiguous()) if seq_idx is not None else None

    xbc_cl = xbc_in.transpose(1, 2)
    if xbc_cl.stride(2) != 1 and xbc_cl.stride(1) != 1:
        xbc_cl = xbc_cl.contiguous()
    conv_out = conv_fwd_fn(xbc_cl, conv_w_2d, conv_b_c, seq_c, None, None, True).transpose(1, 2)
    if conv_out.stride(-1) != 1:
        conv_out = conv_out.contiguous()

    a_log_c = a_log if a_log.is_contiguous() else a_log.contiguous()
    d_c = d_param if d_param.is_contiguous() else d_param.contiguous()
    dt_bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if dt_bias is not None else None

    h_view = conv_out[:, :, :d_inner].view(B, S, heads, head_dim)
    b_view = conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size)
    c_view = conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size)
    cast_free, use_bf16_dot, save_states = _read_ssd_forward_flags(True, B, S, conv_out.dtype == torch.bfloat16)

    scan_out, _, dt_out, g_cs, h_starts, cb = _ssd_forward_core(
        h_view,
        dt,
        a_log_c,
        b_view,
        c_view,
        d_c,
        dt_bias_c,
        None,
        seq_c,
        True,
        dt_limit,
        False,
        cast_free,
        use_bf16_dot,
        a_is_log=True,
    )
    scan_3d = scan_out.reshape(B, S, d_inner)
    del scan_out, h_view, b_view, c_view, xbc_cl, xbc_in, dt
    if not save_states:
        dt_out = g_cs = h_starts = cb = None

    norm_w_c = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
    norm_out_dtype = (
        norm_w_c.dtype if norm_w_c.dtype == scan_3d.dtype else torch.promote_types(norm_w_c.dtype, scan_3d.dtype)
    )
    norm_out = torch.empty((B, S, d_inner), device=x_device, dtype=norm_out_dtype)
    rstd = torch.empty((B * S, groups), device=x_device, dtype=torch.float32)
    if n_rows > 0 and d_inner > 0:
        launch_norm_gated_fwd(scan_3d, gate, norm_w_c, norm_out, rstd, group_size, float(norm_eps), store_rstd=True)
    del gate
    norm_in = norm_out if norm_out.dtype == x_dtype else norm_out.to(x_dtype)
    del norm_out
    delta_out = F.linear(norm_in, w_out)

    res_out = upd2d.view(orig_shape) if has_prev_res else None
    saved = (upd2d, x, block_rstd, proj, conv_out, norm_in, scan_3d, rstd, dt_out, g_cs, h_starts, cb)
    contig_weights = (block_norm_w_c, w_in, conv_w_2d, conv_b_c, a_log_c, d_c, dt_bias_c, norm_w_c, w_out)
    meta = (orig_shape, save_states, cast_free, use_bf16_dot)
    return res_out, delta_out, saved, contig_weights, seq_c, meta


def _mamba_memopt_full_backward_core(
    grad_upd: torch.Tensor | None,
    grad_delta: torch.Tensor,
    saved: tuple[torch.Tensor | None, ...],
    contig_weights: tuple[torch.Tensor | None, ...],
    seq_c: torch.Tensor | None,
    *,
    orig_shape: tuple[int, ...],
    has_prev_res: bool,
    has_saved_states: bool,
    cast_free: bool,
    use_bf16_dot: bool,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    group_size: int,
    dt_limit: tuple[float, float],
    conv_w_shape: torch.Size | tuple[int, ...],
    orig_dtypes: tuple[torch.dtype | None, ...],
    needs_input_grad: tuple[bool, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Pure-compute backward for ``mode='full'`` fused ``Add+RMSNorm`` + Mamba-2 mixer."""
    _, conv_bwd_fn = _get_causal_conv1d_funcs()
    upd2d, x, block_rstd, proj, conv_out, norm_in, scan_3d, rstd, dt_out, g_cs, h_starts, cb = saved
    block_norm_w_c, w_in, conv_w_2d, conv_b_c, a_log_c, d_c, dt_bias_c, norm_w_c, w_out = contig_weights

    B, S, H = orig_shape
    d_inner = heads * head_dim
    gn = groups * state_size
    conv_dim = d_inner + 2 * gn
    proj_dim = d_inner + conv_dim + heads

    need_prev_res = has_prev_res and bool(needs_input_grad[0])
    need_delta_in = bool(needs_input_grad[1])
    need_block_norm_w = bool(needs_input_grad[2])
    need_dx = need_prev_res or need_delta_in or need_block_norm_w

    gate = proj[:, :, :d_inner]
    xbc_in = proj[:, :, d_inner : d_inner + conv_dim]
    dt = proj[:, :, d_inner + conv_dim :]

    # 3. out_proj backward
    gy2 = grad_delta.reshape(-1, H)
    w_out_c = w_out if w_out.dtype == gy2.dtype else w_out.to(gy2.dtype)
    d_norm_out = torch.mm(gy2, w_out_c).view(B, S, d_inner)
    dw_out = torch.mm(gy2.t(), norm_in.reshape(-1, d_inner)) if needs_input_grad[10] else None
    del gy2

    d_proj = torch.empty((B, S, proj_dim), device=x.device, dtype=x.dtype)

    # 4. norm_gated backward -> write d_gate directly into d_proj[:, :, :d_inner]
    d_scan_3d, d_norm_w, _ = _norm_gated_backward_core(
        scan_3d,
        norm_w_c,
        gate,
        rstd,
        d_norm_out,
        (B, S, d_inner),
        group_size,
        cast_free,
        dg_out=d_proj[:, :, :d_inner],
    )
    del d_norm_out, gate

    # 5. Prepare xbc_cl
    xbc_cl = xbc_in.transpose(1, 2)
    if xbc_cl.stride(2) != 1 and xbc_cl.stride(1) != 1:
        xbc_cl = xbc_cl.contiguous()

    # 6. SSD backward
    h_view = conv_out[:, :, :d_inner].view(B, S, heads, head_dim)
    b_view = conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size)
    c_view = conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size)
    d_conv_out = torch.empty((B, S, conv_dim), device=x.device, dtype=conv_out.dtype)
    d_dt, d_alog, d_d, d_dt_bias, _ = _ssd_backward_core(
        h_view,
        dt,
        a_log_c,
        b_view,
        c_view,
        d_c,
        dt_bias_c,
        None,
        seq_c,
        d_scan_3d.view(B, S, heads, head_dim),
        None,
        d_conv_out[:, :, :d_inner].view(B, S, heads, head_dim),
        d_conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size),
        d_conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size),
        dt_out=dt_out,
        g_cs=g_cs,
        h_starts=h_starts,
        cb=cb,
        has_saved_states=has_saved_states,
        dt_softplus=True,
        dt_limit=dt_limit,
        use_bf16_dot=use_bf16_dot,
        cast_free=cast_free,
        a_is_log=True,
    )
    del h_view, b_view, c_view, d_scan_3d, dt

    # 7. causal_conv1d backward directly into d_proj[:, :, d_inner:d_inner+conv_dim]
    d_proj[:, :, d_inner + conv_dim :].copy_(d_dt)
    del d_dt
    dxbc_buf = d_proj[:, :, d_inner : d_inner + conv_dim].transpose(1, 2)
    d_conv_out_cl = d_conv_out.transpose(1, 2)
    dx_out, d_conv_w_2d, d_conv_b, _ = conv_bwd_fn(
        xbc_cl,
        conv_w_2d,
        conv_b_c,
        d_conv_out_cl,
        seq_c,
        None,
        None,
        dxbc_buf,
        False,
        True,
    )
    if dx_out.data_ptr() != dxbc_buf.data_ptr():
        dxbc_buf.copy_(dx_out)
    del d_conv_out, d_conv_out_cl, dx_out, dxbc_buf, xbc_cl, xbc_in

    # 8. in_proj backward
    dp2 = d_proj.view(-1, proj_dim)
    w_in_c = w_in if w_in.dtype == dp2.dtype else w_in.to(dp2.dtype)
    dx2d = torch.mm(dp2, w_in_c) if need_dx else None
    dw_in = torch.mm(dp2.t(), x.reshape(-1, H)) if needs_input_grad[3] else None
    del d_proj, dp2

    # 9. Block Add+RMSNorm (or standalone RMSNorm) backward
    compute_res_dx = need_prev_res or need_delta_in
    d_total: torch.Tensor | None = None
    d_block_norm_w: torch.Tensor | None = None
    if dx2d is not None and (compute_res_dx or need_block_norm_w):
        dupd2d = _as_2d(grad_upd)[0] if (grad_upd is not None and compute_res_dx) else None
        d_total, d_block_norm_w = _launch_rmsnorm_bwd(
            upd2d,
            block_norm_w_c,
            block_rstd,
            dx2d,
            dupd2d=dupd2d,
            compute_dx=compute_res_dx,
            compute_dw=need_block_norm_w,
            dx_dtype=upd2d.dtype,
        )
        del dx2d

    (
        d_res_dt,
        d_din_dt,
        d_bnw_dt,
        d_win_dt,
        d_cw_dt,
        d_cb_dt,
        d_al_dt,
        d_d_dt,
        d_dtb_dt,
        d_nw_dt,
        d_wout_dt,
    ) = orig_dtypes

    d_prev_res: torch.Tensor | None = None
    d_delta_in: torch.Tensor | None = None
    if d_total is not None:
        if has_prev_res and need_prev_res and need_delta_in and d_res_dt == d_din_dt:
            d_cast = d_total if d_total.dtype == d_res_dt else d_total.to(d_res_dt)
            d_prev_res = d_cast.view(orig_shape)
            d_delta_in = d_prev_res
        else:
            if need_prev_res and d_res_dt is not None:
                d_cast = d_total if d_total.dtype == d_res_dt else d_total.to(d_res_dt)
                d_prev_res = d_cast.view(orig_shape)
            if need_delta_in:
                d_cast = d_total if d_total.dtype == d_din_dt else d_total.to(d_din_dt)
                d_delta_in = d_cast.view(orig_shape)

    if d_block_norm_w is not None and d_block_norm_w.dtype != d_bnw_dt:
        d_block_norm_w = d_block_norm_w.to(d_bnw_dt)
    if dw_in is not None and dw_in.dtype != d_win_dt:
        dw_in = dw_in.to(d_win_dt)
    d_conv_w = None
    if needs_input_grad[4]:
        d_conv_w = d_conv_w_2d.view(conv_w_shape)
        if d_conv_w.dtype != d_cw_dt:
            d_conv_w = d_conv_w.to(d_cw_dt)
    if conv_b_c is None or not needs_input_grad[5]:
        d_conv_b = None
    elif d_conv_b is not None and d_cb_dt is not None and d_conv_b.dtype != d_cb_dt:
        d_conv_b = d_conv_b.to(d_cb_dt)
    if not needs_input_grad[6]:
        d_alog = None
    elif d_alog is not None and d_alog.dtype != d_al_dt:
        d_alog = d_alog.to(d_al_dt)
    if not needs_input_grad[7]:
        d_d = None
    elif d_d is not None and d_d.dtype != d_d_dt:
        d_d = d_d.to(d_d_dt)
    if dt_bias_c is None or not needs_input_grad[8]:
        d_dt_bias = None
    elif d_dt_bias is not None and d_dtb_dt is not None and d_dt_bias.dtype != d_dtb_dt:
        d_dt_bias = d_dt_bias.to(d_dtb_dt)
    if not needs_input_grad[9]:
        d_norm_w = None
    elif d_norm_w is not None and d_norm_w.dtype != d_nw_dt:
        d_norm_w = d_norm_w.to(d_nw_dt)
    if dw_out is not None and dw_out.dtype != d_wout_dt:
        dw_out = dw_out.to(d_wout_dt)

    return (
        d_prev_res,
        d_delta_in,
        d_block_norm_w,
        dw_in,
        d_conv_w,
        d_conv_b,
        d_alog,
        d_d,
        d_dt_bias,
        d_norm_w,
        dw_out,
    )


class _FusedAddRMSNormMemOptMamba2(torch.autograd.Function):
    """Single-autograd-node fused ``Add+RMSNorm`` (or standalone ``RMSNorm`` at Layer 0) + tiered MemOpt Mamba-2.

    Eliminates 23 ``_FusedAddRMSNorm`` autograd nodes at ``4k`` and drops the duplicate ``x = norm(residual)``
    activation (``-252 MiB/layer = -5.66 GiB`` across 23 layers at ``49k``!) in Mode A and Mode B by recomputing
    ``x = (upd * block_rstd) * block_norm_w`` in backward via ``_rmsnorm_apply_rstd_kernel`` (~0.09 ms/layer).
    """

    @staticmethod
    def forward(
        ctx,
        prev_residual: torch.Tensor | None,
        delta_in: torch.Tensor,
        block_norm_w: torch.Tensor,
        w_in: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        a_log: torch.Tensor,
        d_param: torch.Tensor,
        dt_bias: torch.Tensor | None,
        norm_w: torch.Tensor,
        w_out: torch.Tensor,
        seq_idx: torch.Tensor | None,
        block_norm_eps: float,
        heads: int,
        head_dim: int,
        groups: int,
        state_size: int,
        group_size: int,
        norm_eps: float,
        dt_limit: tuple[float, float],
        mode: str,
        rank_from_top: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        has_prev_res = prev_residual is not None
        if mode == "full":
            res_out, delta_out, saved, contig_weights, seq_c, meta = _mamba_memopt_full_forward_core(
                prev_residual,
                delta_in,
                block_norm_w,
                w_in,
                conv_w,
                conv_b,
                a_log,
                d_param,
                dt_bias,
                norm_w,
                w_out,
                seq_idx,
                block_norm_eps,
                heads,
                head_dim,
                groups,
                state_size,
                group_size,
                norm_eps,
                dt_limit,
            )
            orig_shape, save_states, cast_free, use_bf16_dot = meta
            upd2d, x, block_rstd, proj, conv_out, norm_in, scan_3d, rstd, dt_out, g_cs, h_starts, cb = saved
            block_norm_w_c, w_in_c, conv_w_2d, conv_b_c, a_log_c, d_c, dt_bias_c, norm_w_c, w_out_c = contig_weights

            ctx.mode = mode
            ctx.has_prev_res = has_prev_res
            ctx.orig_shape = orig_shape
            ctx.has_saved_states = save_states
            ctx.cast_free = cast_free
            ctx.use_bf16_dot = use_bf16_dot
            ctx.heads = heads
            ctx.head_dim = head_dim
            ctx.groups = groups
            ctx.state_size = state_size
            ctx.group_size = group_size
            ctx.norm_eps = float(norm_eps)
            ctx.dt_limit = dt_limit
            ctx.conv_w_shape = conv_w.shape
            ctx.orig_dtypes = (
                prev_residual.dtype if has_prev_res else None,
                delta_in.dtype,
                block_norm_w.dtype,
                w_in.dtype,
                conv_w.dtype,
                conv_b.dtype if conv_b is not None else None,
                a_log.dtype,
                d_param.dtype,
                dt_bias.dtype if dt_bias is not None else None,
                norm_w.dtype,
                w_out.dtype,
            )
            if save_states:
                ctx.save_for_backward(
                    upd2d,
                    x,
                    block_rstd,
                    block_norm_w_c,
                    proj,
                    conv_out,
                    norm_in,
                    w_in_c,
                    conv_w_2d,
                    conv_b_c,
                    a_log_c,
                    d_c,
                    dt_bias_c,
                    norm_w_c,
                    w_out_c,
                    scan_3d,
                    rstd,
                    seq_c,
                    dt_out,
                    g_cs,
                    h_starts,
                    cb,
                )
            else:
                ctx.save_for_backward(
                    upd2d,
                    x,
                    block_rstd,
                    block_norm_w_c,
                    proj,
                    conv_out,
                    norm_in,
                    w_in_c,
                    conv_w_2d,
                    conv_b_c,
                    a_log_c,
                    d_c,
                    dt_bias_c,
                    norm_w_c,
                    w_out_c,
                    scan_3d,
                    rstd,
                    seq_c,
                )
            _bump_add_rmsnorm_mamba_memopt_hits(mode, has_prev_res=has_prev_res)
            return res_out, delta_out

        conv_fwd_fn, _ = _get_causal_conv1d_funcs()
        B, S, H = delta_in.shape
        n_rows = B * S
        d_inner = heads * head_dim
        gn = groups * state_size
        conv_dim = d_inner + 2 * gn

        block_norm_w_c = block_norm_w if block_norm_w.is_contiguous() else block_norm_w.contiguous()
        delta2d, orig_shape = _as_2d(delta_in)
        dev_idx = delta2d.device.index if delta2d.device.index is not None else torch.cuda.current_device()
        block_rstd = torch.empty((n_rows,), device=delta2d.device, dtype=torch.float32)

        if has_prev_res:
            res2d, _ = _as_2d(prev_residual)
            out_dtype = torch.promote_types(res2d.dtype, delta2d.dtype)
            upd2d = torch.empty((n_rows, H), device=delta2d.device, dtype=out_dtype)
            x2d = torch.empty((n_rows, H), device=delta2d.device, dtype=out_dtype)
            if n_rows > 0:
                block_h = max(16, triton.next_power_of_2(H))
                num_warps = _num_warps_for_block(block_h)
                aligned8 = _is_aligned8(H, res2d, delta2d, block_norm_w_c, upd2d, x2d)
                s_r, s_d, s_u, s_y = res2d.stride(0), delta2d.stride(0), upd2d.stride(0), x2d.stride(0)
                fast_launch(
                    _add_rmsnorm_fwd_kernel,
                    (
                        res2d.dtype,
                        delta2d.dtype,
                        block_norm_w_c.dtype,
                        out_dtype,
                        H,
                        block_h,
                        aligned8,
                        num_warps,
                        tensor_spec_mask((res2d, delta2d, block_norm_w_c, upd2d, x2d, block_rstd)),
                        int_spec_mask((s_r, s_d, s_u, s_y)),
                    ),
                    (n_rows,),
                    (res2d, delta2d, block_norm_w_c, upd2d, x2d, block_rstd, n_rows, s_r, s_d, s_u, s_y, float(block_norm_eps)),
                    {"HIDDEN": H, "BLOCK_H": block_h, "ALIGNED8": aligned8, "num_warps": num_warps},
                    dev_idx=dev_idx,
                )
        else:
            upd2d = delta2d
            x2d = torch.empty((n_rows, H), device=delta2d.device, dtype=delta2d.dtype)
            if n_rows > 0:
                block_h = max(16, triton.next_power_of_2(H))
                num_warps = _num_warps_for_block(block_h)
                aligned8 = _is_aligned8(H, upd2d, block_norm_w_c, x2d)
                s_x, s_y = upd2d.stride(0), x2d.stride(0)
                fast_launch(
                    _rmsnorm_fwd_kernel,
                    (
                        upd2d.dtype,
                        block_norm_w_c.dtype,
                        x2d.dtype,
                        H,
                        block_h,
                        aligned8,
                        num_warps,
                        tensor_spec_mask((upd2d, block_norm_w_c, x2d, block_rstd)),
                        int_spec_mask((s_x, s_y)),
                    ),
                    (n_rows,),
                    (upd2d, block_norm_w_c, x2d, block_rstd, n_rows, s_x, s_y, float(block_norm_eps)),
                    {"HIDDEN": H, "BLOCK_H": block_h, "ALIGNED8": aligned8, "num_warps": num_warps},
                    dev_idx=dev_idx,
                )

        x = x2d.view(B, S, H)
        x_dtype = x.dtype
        x_device = x.device
        proj = F.linear(x, w_in)
        if mode != "full":
            del x, x2d
        gate = proj[:, :, :d_inner]
        xbc_in = proj[:, :, d_inner : d_inner + conv_dim]
        dt = proj[:, :, d_inner + conv_dim :]

        conv_w_2d = conv_w.squeeze(1)
        if not conv_w_2d.is_contiguous():
            conv_w_2d = conv_w_2d.contiguous()
        conv_b_c = (conv_b if conv_b.is_contiguous() else conv_b.contiguous()) if conv_b is not None else None
        seq_c = (seq_idx if seq_idx.is_contiguous() else seq_idx.contiguous()) if seq_idx is not None else None

        xbc_cl = xbc_in.transpose(1, 2)
        if xbc_cl.stride(2) != 1 and xbc_cl.stride(1) != 1:
            xbc_cl = xbc_cl.contiguous()
        conv_out = conv_fwd_fn(xbc_cl, conv_w_2d, conv_b_c, seq_c, None, None, True).transpose(1, 2)
        if conv_out.stride(-1) != 1:
            conv_out = conv_out.contiguous()

        a_log_c = a_log if a_log.is_contiguous() else a_log.contiguous()
        d_c = d_param if d_param.is_contiguous() else d_param.contiguous()
        dt_bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if dt_bias is not None else None

        h_view = conv_out[:, :, :d_inner].view(B, S, heads, head_dim)
        b_view = conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size)
        c_view = conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size)
        cast_free, use_bf16_dot, save_states = _read_ssd_forward_flags(True, B, S, conv_out.dtype == torch.bfloat16)
        if mode != "full":
            save_states = False

        scan_out, _, dt_out, g_cs, h_starts, cb = _ssd_forward_core(
            h_view,
            dt,
            a_log_c,
            b_view,
            c_view,
            d_c,
            dt_bias_c,
            None,
            seq_c,
            True,
            dt_limit,
            False,
            cast_free,
            use_bf16_dot,
            a_is_log=True,
        )
        scan_3d = scan_out.reshape(B, S, d_inner)
        del scan_out, h_view, b_view, c_view, xbc_cl, xbc_in, dt
        if not save_states:
            del dt_out, g_cs, h_starts, cb
        if mode != "full":
            del conv_out

        norm_w_c = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
        norm_out_dtype = (
            norm_w_c.dtype if norm_w_c.dtype == scan_3d.dtype else torch.promote_types(norm_w_c.dtype, scan_3d.dtype)
        )
        norm_out = torch.empty((B, S, d_inner), device=x_device, dtype=norm_out_dtype)
        rstd = torch.empty((B * S, groups), device=x_device, dtype=torch.float32)
        if n_rows > 0 and d_inner > 0:
            launch_norm_gated_fwd(scan_3d, gate, norm_w_c, norm_out, rstd, group_size, float(norm_eps), store_rstd=True)
        del gate
        if mode == "recompute_proj_conv_norm":
            del proj
        norm_in = norm_out if norm_out.dtype == x_dtype else norm_out.to(x_dtype)
        del norm_out
        delta_out = F.linear(norm_in, w_out)
        if mode != "full":
            del norm_in

        ctx.mode = mode
        ctx.has_prev_res = has_prev_res
        ctx.orig_shape = orig_shape
        ctx.has_saved_states = save_states
        ctx.cast_free = cast_free
        ctx.use_bf16_dot = use_bf16_dot
        ctx.heads = heads
        ctx.head_dim = head_dim
        ctx.groups = groups
        ctx.state_size = state_size
        ctx.group_size = group_size
        ctx.norm_eps = float(norm_eps)
        ctx.dt_limit = dt_limit
        ctx.conv_w_shape = conv_w.shape
        ctx.orig_dtypes = (
            prev_residual.dtype if has_prev_res else None,
            delta_in.dtype,
            block_norm_w.dtype,
            w_in.dtype,
            conv_w.dtype,
            conv_b.dtype if conv_b is not None else None,
            a_log.dtype,
            d_param.dtype,
            dt_bias.dtype if dt_bias is not None else None,
            norm_w.dtype,
            w_out.dtype,
        )

        drop_scan = should_drop_mamba_scan(n_rows, mode, x_device, rank_from_top=rank_from_top)
        if drop_scan:
            saved_scan_3d = None
            del scan_3d
            _MAMBA_MEMOPT_HITS["drop_scan"] += 1
        else:
            saved_scan_3d = scan_3d

        if mode == "recompute_proj_conv_norm":
            ctx.save_for_backward(
                upd2d,
                None,
                block_rstd,
                block_norm_w_c,
                None,
                None,
                None,
                w_in,
                conv_w_2d,
                conv_b_c,
                a_log_c,
                d_c,
                dt_bias_c,
                norm_w_c,
                w_out,
                saved_scan_3d,
                rstd,
                seq_c,
            )
        elif mode == "recompute_conv_norm":
            ctx.save_for_backward(
                upd2d,
                None,
                block_rstd,
                block_norm_w_c,
                proj,
                None,
                None,
                w_in,
                conv_w_2d,
                conv_b_c,
                a_log_c,
                d_c,
                dt_bias_c,
                norm_w_c,
                w_out,
                saved_scan_3d,
                rstd,
                seq_c,
            )
        else:
            if save_states:
                ctx.save_for_backward(
                    upd2d,
                    x,
                    block_rstd,
                    block_norm_w_c,
                    proj,
                    conv_out,
                    norm_in,
                    w_in,
                    conv_w_2d,
                    conv_b_c,
                    a_log_c,
                    d_c,
                    dt_bias_c,
                    norm_w_c,
                    w_out,
                    scan_3d,
                    rstd,
                    seq_c,
                    dt_out,
                    g_cs,
                    h_starts,
                    cb,
                )
            else:
                ctx.save_for_backward(
                    upd2d,
                    x,
                    block_rstd,
                    block_norm_w_c,
                    proj,
                    conv_out,
                    norm_in,
                    w_in,
                    conv_w_2d,
                    conv_b_c,
                    a_log_c,
                    d_c,
                    dt_bias_c,
                    norm_w_c,
                    w_out,
                    scan_3d,
                    rstd,
                    seq_c,
                )

        bump_fused_rmsnorm_hit(is_add=has_prev_res)
        _MAMBA_MEMOPT_HITS[mode] += 1
        _KERNEL_HITS["ssd"] += 1
        _KERNEL_HITS["mamba_zero_cat_ssd"] += 1
        _KERNEL_HITS["gated_norm"] += 1
        return (upd2d.view(orig_shape) if has_prev_res else None), delta_out

    @staticmethod
    def backward(ctx, grad_upd: torch.Tensor | None, grad_delta: torch.Tensor | None):
        conv_fwd_fn, conv_bwd_fn = _get_causal_conv1d_funcs()
        saved = ctx.saved_tensors
        if ctx.has_saved_states:
            (
                upd2d,
                x,
                block_rstd,
                block_norm_w_c,
                proj,
                conv_out,
                norm_in,
                w_in,
                conv_w_2d,
                conv_b_c,
                a_log_c,
                d_c,
                dt_bias_c,
                norm_w_c,
                w_out,
                scan_3d,
                rstd,
                seq_c,
                dt_out,
                g_cs,
                h_starts,
                cb,
            ) = saved
        else:
            (
                upd2d,
                x,
                block_rstd,
                block_norm_w_c,
                proj,
                conv_out,
                norm_in,
                w_in,
                conv_w_2d,
                conv_b_c,
                a_log_c,
                d_c,
                dt_bias_c,
                norm_w_c,
                w_out,
                scan_3d,
                rstd,
                seq_c,
            ) = saved
            dt_out = g_cs = h_starts = cb = None
        del saved

        if ctx.mode == "full" and x is not None and proj is not None and conv_out is not None and norm_in is not None and scan_3d is not None:
            grads = _mamba_memopt_full_backward_core(
                grad_upd,
                grad_delta,
                (upd2d, x, block_rstd, proj, conv_out, norm_in, scan_3d, rstd, dt_out, g_cs, h_starts, cb),
                (block_norm_w_c, w_in, conv_w_2d, conv_b_c, a_log_c, d_c, dt_bias_c, norm_w_c, w_out),
                seq_c,
                orig_shape=ctx.orig_shape,
                has_prev_res=ctx.has_prev_res,
                has_saved_states=ctx.has_saved_states,
                cast_free=ctx.cast_free,
                use_bf16_dot=ctx.use_bf16_dot,
                heads=ctx.heads,
                head_dim=ctx.head_dim,
                groups=ctx.groups,
                state_size=ctx.state_size,
                group_size=ctx.group_size,
                dt_limit=ctx.dt_limit,
                conv_w_shape=ctx.conv_w_shape,
                orig_dtypes=ctx.orig_dtypes,
                needs_input_grad=ctx.needs_input_grad,
            )
            return (*grads, None, None, None, None, None, None, None, None, None, None, None)

        B, S, H = ctx.orig_shape
        heads, head_dim, groups, state_size = ctx.heads, ctx.head_dim, ctx.groups, ctx.state_size
        group_size = ctx.group_size
        d_inner = heads * head_dim
        gn = groups * state_size
        conv_dim = d_inner + 2 * gn
        proj_dim = d_inner + conv_dim + heads

        need_prev_res = ctx.has_prev_res and bool(ctx.needs_input_grad[0])
        need_delta_in = bool(ctx.needs_input_grad[1])
        need_block_norm_w = bool(ctx.needs_input_grad[2])
        need_dx = need_prev_res or need_delta_in or need_block_norm_w

        # 0. Recompute x from (upd2d, block_norm_w_c, block_rstd) if dropped in Mode A / Mode B
        if x is None:
            x = launch_rmsnorm_apply_rstd(upd2d, block_norm_w_c, block_rstd).view(B, S, H)

        # 1. Recompute proj if Mode B
        if proj is None:
            proj = F.linear(x, w_in)
        gate = proj[:, :, :d_inner]
        xbc_in = proj[:, :, d_inner : d_inner + conv_dim]
        dt = proj[:, :, d_inner + conv_dim :]

        # 1b. Recompute conv_out + scan_3d + SSD states if drop_scan dropped scan_3d (reuses states in step 6!)
        has_saved_states = ctx.has_saved_states
        xbc_cl: torch.Tensor | None = None
        if scan_3d is None:
            xbc_cl = xbc_in.transpose(1, 2)
            if xbc_cl.stride(2) != 1 and xbc_cl.stride(1) != 1:
                xbc_cl = xbc_cl.contiguous()
            if conv_out is None:
                conv_out = conv_fwd_fn(xbc_cl, conv_w_2d, conv_b_c, seq_c, None, None, True).transpose(1, 2)
                if conv_out.stride(-1) != 1:
                    conv_out = conv_out.contiguous()
            h_view_fwd = conv_out[:, :, :d_inner].view(B, S, heads, head_dim)
            b_view_fwd = conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size)
            c_view_fwd = conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size)
            scan_out, _, dt_out, g_cs, h_starts, cb = _ssd_forward_core(
                h_view_fwd,
                dt,
                a_log_c,
                b_view_fwd,
                c_view_fwd,
                d_c,
                dt_bias_c,
                None,
                seq_c,
                True,
                ctx.dt_limit,
                False,
                ctx.cast_free,
                ctx.use_bf16_dot,
                a_is_log=True,
            )
            scan_3d = scan_out.reshape(B, S, d_inner)
            del scan_out, h_view_fwd, b_view_fwd, c_view_fwd
            has_saved_states = True

        # 2. Recompute norm_in if Mode A / Mode B
        if norm_in is None:
            norm_out_dtype = (
                norm_w_c.dtype if norm_w_c.dtype == scan_3d.dtype else torch.promote_types(norm_w_c.dtype, scan_3d.dtype)
            )
            norm_out = torch.empty((B, S, d_inner), device=x.device, dtype=norm_out_dtype)
            if B * S > 0 and d_inner > 0:
                launch_norm_gated_fwd(
                    scan_3d, gate, norm_w_c, norm_out, None, group_size, ctx.norm_eps, store_rstd=False
                )
            norm_in = norm_out if norm_out.dtype == x.dtype else norm_out.to(x.dtype)
            del norm_out

        # 3. out_proj backward
        gy2 = grad_delta.reshape(-1, H)
        w_out_c = w_out if w_out.dtype == gy2.dtype else w_out.to(gy2.dtype)
        d_norm_out = torch.mm(gy2, w_out_c).view(B, S, d_inner)
        dw_out = torch.mm(gy2.t(), norm_in.reshape(-1, d_inner)) if ctx.needs_input_grad[10] else None
        del norm_in, gy2

        d_proj = torch.empty((B, S, proj_dim), device=x.device, dtype=x.dtype)

        # 4. norm_gated backward -> write d_gate directly into d_proj[:, :, :d_inner]
        d_scan_3d, d_norm_w, _ = _norm_gated_backward_core(
            scan_3d,
            norm_w_c,
            gate,
            rstd,
            d_norm_out,
            (B, S, d_inner),
            group_size,
            ctx.cast_free,
            dg_out=d_proj[:, :, :d_inner],
        )
        del d_norm_out, scan_3d, rstd, gate

        # 5. Recompute conv_out if Mode A / Mode B (skip when step 1b already computed it)
        if xbc_cl is None:
            xbc_cl = xbc_in.transpose(1, 2)
            if xbc_cl.stride(2) != 1 and xbc_cl.stride(1) != 1:
                xbc_cl = xbc_cl.contiguous()
        if conv_out is None:
            conv_out = conv_fwd_fn(xbc_cl, conv_w_2d, conv_b_c, seq_c, None, None, True).transpose(1, 2)
            if conv_out.stride(-1) != 1:
                conv_out = conv_out.contiguous()

        # 6. SSD backward
        h_view = conv_out[:, :, :d_inner].view(B, S, heads, head_dim)
        b_view = conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size)
        c_view = conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size)
        d_conv_out = torch.empty((B, S, conv_dim), device=x.device, dtype=conv_out.dtype)
        d_dt, d_alog, d_d, d_dt_bias, _ = _ssd_backward_core(
            h_view,
            dt,
            a_log_c,
            b_view,
            c_view,
            d_c,
            dt_bias_c,
            None,
            seq_c,
            d_scan_3d.view(B, S, heads, head_dim),
            None,
            d_conv_out[:, :, :d_inner].view(B, S, heads, head_dim),
            d_conv_out[:, :, d_inner : d_inner + gn].view(B, S, groups, state_size),
            d_conv_out[:, :, d_inner + gn :].view(B, S, groups, state_size),
            dt_out=dt_out,
            g_cs=g_cs,
            h_starts=h_starts,
            cb=cb,
            has_saved_states=has_saved_states,
            dt_softplus=True,
            dt_limit=ctx.dt_limit,
            use_bf16_dot=ctx.use_bf16_dot,
            cast_free=ctx.cast_free,
            a_is_log=True,
        )
        del h_view, b_view, c_view, conv_out, d_scan_3d, dt, dt_out, g_cs, h_starts, cb

        # 7. causal_conv1d backward directly into d_proj[:, :, d_inner:d_inner+conv_dim]
        d_proj[:, :, d_inner + conv_dim :].copy_(d_dt)
        del d_dt
        dxbc_buf = d_proj[:, :, d_inner : d_inner + conv_dim].transpose(1, 2)
        d_conv_out_cl = d_conv_out.transpose(1, 2)
        dx_out, d_conv_w_2d, d_conv_b, _ = conv_bwd_fn(
            xbc_cl,
            conv_w_2d,
            conv_b_c,
            d_conv_out_cl,
            seq_c,
            None,
            None,
            dxbc_buf,
            False,
            True,
        )
        if dx_out.data_ptr() != dxbc_buf.data_ptr():
            dxbc_buf.copy_(dx_out)
        del d_conv_out, d_conv_out_cl, dx_out, dxbc_buf, xbc_cl, xbc_in, proj

        # 8. in_proj backward
        dp2 = d_proj.view(-1, proj_dim)
        w_in_c = w_in if w_in.dtype == dp2.dtype else w_in.to(dp2.dtype)
        dx2d = torch.mm(dp2, w_in_c) if need_dx else None
        dw_in = torch.mm(dp2.t(), x.reshape(-1, H)) if ctx.needs_input_grad[3] else None
        del d_proj, dp2, x

        # 9. Block Add+RMSNorm (or standalone RMSNorm) backward
        compute_res_dx = need_prev_res or need_delta_in
        d_total: torch.Tensor | None = None
        d_block_norm_w: torch.Tensor | None = None
        if dx2d is not None and (compute_res_dx or need_block_norm_w):
            dupd2d = _as_2d(grad_upd)[0] if (grad_upd is not None and compute_res_dx) else None
            d_total, d_block_norm_w = _launch_rmsnorm_bwd(
                upd2d,
                block_norm_w_c,
                block_rstd,
                dx2d,
                dupd2d=dupd2d,
                compute_dx=compute_res_dx,
                compute_dw=need_block_norm_w,
                dx_dtype=upd2d.dtype,
            )
            del dx2d

        (
            d_res_dt,
            d_din_dt,
            d_bnw_dt,
            d_win_dt,
            d_cw_dt,
            d_cb_dt,
            d_al_dt,
            d_d_dt,
            d_dtb_dt,
            d_nw_dt,
            d_wout_dt,
        ) = ctx.orig_dtypes

        d_prev_res: torch.Tensor | None = None
        d_delta_in: torch.Tensor | None = None
        if d_total is not None:
            if ctx.has_prev_res and need_prev_res and need_delta_in and d_res_dt == d_din_dt:
                d_cast = d_total if d_total.dtype == d_res_dt else d_total.to(d_res_dt)
                d_prev_res = d_cast.view(ctx.orig_shape)
                d_delta_in = d_prev_res
            else:
                if need_prev_res and d_res_dt is not None:
                    d_cast = d_total if d_total.dtype == d_res_dt else d_total.to(d_res_dt)
                    d_prev_res = d_cast.view(ctx.orig_shape)
                if need_delta_in:
                    d_cast = d_total if d_total.dtype == d_din_dt else d_total.to(d_din_dt)
                    d_delta_in = d_cast.view(ctx.orig_shape)

        if d_block_norm_w is not None and d_block_norm_w.dtype != d_bnw_dt:
            d_block_norm_w = d_block_norm_w.to(d_bnw_dt)
        if dw_in is not None and dw_in.dtype != d_win_dt:
            dw_in = dw_in.to(d_win_dt)
        d_conv_w = None
        if ctx.needs_input_grad[4]:
            d_conv_w = d_conv_w_2d.view(ctx.conv_w_shape)
            if d_conv_w.dtype != d_cw_dt:
                d_conv_w = d_conv_w.to(d_cw_dt)
        if conv_b_c is None or not ctx.needs_input_grad[5]:
            d_conv_b = None
        elif d_conv_b is not None and d_cb_dt is not None and d_conv_b.dtype != d_cb_dt:
            d_conv_b = d_conv_b.to(d_cb_dt)
        if not ctx.needs_input_grad[6]:
            d_alog = None
        elif d_alog is not None and d_alog.dtype != d_al_dt:
            d_alog = d_alog.to(d_al_dt)
        if not ctx.needs_input_grad[7]:
            d_d = None
        elif d_d is not None and d_d.dtype != d_d_dt:
            d_d = d_d.to(d_d_dt)
        if dt_bias_c is None or not ctx.needs_input_grad[8]:
            d_dt_bias = None
        elif d_dt_bias is not None and d_dtb_dt is not None and d_dt_bias.dtype != d_dtb_dt:
            d_dt_bias = d_dt_bias.to(d_dtb_dt)
        if not ctx.needs_input_grad[9]:
            d_norm_w = None
        elif d_norm_w is not None and d_norm_w.dtype != d_nw_dt:
            d_norm_w = d_norm_w.to(d_nw_dt)
        if dw_out is not None and dw_out.dtype != d_wout_dt:
            dw_out = dw_out.to(d_wout_dt)

        return (
            d_prev_res,
            d_delta_in,
            d_block_norm_w,
            dw_in,
            d_conv_w,
            d_conv_b,
            d_alog,
            d_d,
            d_dt_bias,
            d_norm_w,
            dw_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def nemotron_add_rmsnorm_mamba_memopt_forward(
    mixer: nn.Module,
    prev_residual: torch.Tensor | None,
    hidden_states: torch.Tensor,
    block_norm_w: torch.Tensor,
    block_norm_eps: float,
    *,
    seq_idx: torch.Tensor | None = None,
    mode: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused ``Add+RMSNorm`` (or standalone ``RMSNorm`` when ``prev_residual is None``) + ``_FusedMemOptMamba2``."""
    n_tokens = hidden_states.shape[0] * hidden_states.shape[1]
    rank_from_top = getattr(mixer, "_halo_mamba_rank_from_top", None)
    resolved_mode = mode if mode is not None else resolve_mamba_memopt_mode(n_tokens, rank_from_top, hidden_states.device)
    if resolved_mode == "full" and seq_idx is None:
        from halo.kernels.nemotron_mamba_graph import (  # noqa: PLC0415
            maybe_run_graphed_add_rmsnorm_mamba_memopt,
            nemotron_mamba_cuda_graph_enabled,
        )

        if nemotron_mamba_cuda_graph_enabled():
            graphed = maybe_run_graphed_add_rmsnorm_mamba_memopt(
                mixer,
                prev_residual,
                hidden_states,
                block_norm_w,
                float(block_norm_eps),
            )
            if graphed is not None:
                return graphed
    res_out, delta_out = _FusedAddRMSNormMemOptMamba2.apply(
        prev_residual,
        hidden_states,
        block_norm_w,
        mixer.in_proj.weight,
        mixer.conv1d.weight,
        mixer.conv1d.bias,
        mixer.A_log,
        mixer.D,
        mixer.dt_bias,
        mixer.norm.weight,
        mixer.out_proj.weight,
        seq_idx,
        float(block_norm_eps),
        mixer.num_heads,
        mixer.head_dim,
        mixer.n_groups,
        mixer.ssm_state_size,
        mixer.norm.group_size,
        float(mixer.norm.variance_epsilon),
        mixer.time_step_limit,
        resolved_mode,
        rank_from_top,
    )
    return (hidden_states if prev_residual is None else res_out), delta_out
