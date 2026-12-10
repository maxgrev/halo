"""Fused LoRA linear autograd ops with stateless Philox dropout, dual-stream overlap, and zero-extra-HBM weight packing.

Replaces per-projection PEFT autograd graphs and saved dropout masks with packed base-weight cuBLAS GEMMs,
side-stream overlapped LoRA adapter GEMMs, and fused MemOpt SwiGLU + ``down_proj`` LoRA execution.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.env import env_flag, env_int
from halo.kernels.fused_lora_triton import (
    _HAS_TRITON,
    _philox_dropout,
    _philox_dropout_2x,
    _philox_dropout_3x,
    _philox_dropout_bwd_add_inplace,
    _philox_dual_dropout_bwd_add_inplace,
    _philox_triple_dropout_bwd_add_inplace,
    _swiglu_packed_philox_bwd,
    _swiglu_packed_philox_fwd,
    philox_dropout_cuda,
)

__all__ = [
    "_as_mm_2d",
    "_get_lora_fwd_stream",
    "_get_lora_wgrad_stream",
    "_get_or_create_lora_side_stream",
    "_get_or_pack_weights",
    "_lora_wgrad_stream_max_m",
    "_lora_wgrad_stream_min_m",
    "_philox_dropout",
    "_philox_dropout_2x",
    "_philox_dropout_3x",
    "_philox_dropout_bwd_add_inplace",
    "_philox_dual_dropout_bwd_add_inplace",
    "_philox_triple_dropout_bwd_add_inplace",
    "fused_lora_enabled",
    "fused_lora_fwd_stream_enabled",
    "fused_lora_linear",
    "fused_lora_wgrad_stream_enabled",
    "fused_packed_gate_up_lora",
    "fused_packed_qkv_gate_lora",
    "fused_swiglu_down_lora",
    "get_fused_lora_counts",
    "lora_save_xdrop_active",
    "muse_glimmer_memopt_swiglu_enabled",
    "philox_dropout_cuda",
    "reset_fused_lora_counts",
    "set_lora_save_xdrop_active",
]

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_LORA_STREAM_MIN_M = 2048
_LORA_EVENT_RING_SIZE = 8

_COUNTS: dict[str, int] = {
    "single_linear": 0,
    "packed_gate_up": 0,
    "packed_qkv_gate": 0,
    "xdrop_saved": 0,
    "swiglu_down_lora": 0,
    "wgrad_stream_overlaps": 0,
    "fwd_stream_overlaps": 0,
}

_LORA_SAVE_XDROP_ACTIVE: bool = False
_lora_wgrad_streams: dict[int, torch.cuda.Stream] = {}
_lora_stream_events: dict[int, tuple[list[tuple[torch.cuda.Event, torch.cuda.Event]], int]] = {}


def _is_dtensor(t: object) -> bool:
    """Sharding-agnostic DTensor check without importing ``torch.distributed`` inside ``halo.kernels``."""
    return (
        type(t) is not torch.Tensor
        and type(t) is not nn.Parameter
        and (hasattr(t, "_local_tensor") or hasattr(t, "device_mesh"))
    )


def fused_lora_enabled() -> bool:
    """Dynamic toggle so in-process A/B benchmarks can disable fused LoRA without reloading."""
    return env_flag("HALO_FUSED_LORA", True)


def muse_glimmer_memopt_swiglu_enabled() -> bool:
    """True when fused MemOpt SwiGLU + ``down_proj`` LoRA (dropping saved ``swiglu_out``) is active."""
    return fused_lora_enabled()


def fused_lora_wgrad_stream_enabled() -> bool:
    """Dynamic toggle for overlapping LoRA forward/backward GEMMs and Philox dropout on a dedicated side stream."""
    return env_flag("HALO_FUSED_LORA_WGRAD_STREAM", True)


def fused_lora_fwd_stream_enabled() -> bool:
    """Dynamic toggle for overlapping LoRA forward dropout + ``A`` GEMM behind frozen base GEMMs."""
    return fused_lora_wgrad_stream_enabled()


def _lora_wgrad_stream_min_m() -> int:
    """Minimum token rows ``m`` required to arm dual-stream LoRA overlap (2048 avoids 1k launch overhead)."""
    return _LORA_STREAM_MIN_M


def _lora_wgrad_stream_max_m() -> int:
    """Maximum token rows ``m`` for dual-stream LoRA overlap (default 4096 to avoid 2-stream HBM fragmentation at 8k+; 0 disables cap)."""
    return max(0, env_int("HALO_FUSED_LORA_WGRAD_STREAM_MAX_M", 4096))


def _get_or_create_lora_side_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _lora_wgrad_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _lora_wgrad_streams[idx] = stream
    return stream


def _next_lora_stream_events(device: torch.device) -> tuple[torch.cuda.Event, torch.cuda.Event]:
    """Return a pre-allocated reusable ``(ready_evt, done_evt)`` pair from a per-device ring of 8."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _lora_stream_events.get(idx)
    if entry is None:
        ring = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(_LORA_EVENT_RING_SIZE)]
        _lora_stream_events[idx] = (ring, 1)
        return ring[0]
    ring, cursor = entry
    pair = ring[cursor]
    _lora_stream_events[idx] = (ring, (cursor + 1) & (_LORA_EVENT_RING_SIZE - 1))
    return pair


def _get_lora_wgrad_stream(device: torch.device, m: int = 2048) -> torch.cuda.Stream | None:
    max_m = _lora_wgrad_stream_max_m()
    if not (
        fused_lora_wgrad_stream_enabled()
        and m >= _lora_wgrad_stream_min_m()
        and (max_m == 0 or m <= max_m)
        and device.type == "cuda"
        and torch.cuda.is_available()
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    return _get_or_create_lora_side_stream(device)


def _get_lora_fwd_stream(device: torch.device, m: int = 2048) -> torch.cuda.Stream | None:
    max_m = _lora_wgrad_stream_max_m()
    if not (
        fused_lora_fwd_stream_enabled()
        and m >= _lora_wgrad_stream_min_m()
        and (max_m == 0 or m <= max_m)
        and device.type == "cuda"
        and torch.cuda.is_available()
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    return _get_or_create_lora_side_stream(device)


def set_lora_save_xdrop_active(enabled: bool) -> None:
    """Arm or disarm forward ``x_drop`` caching for the current step (controlled by Layer 0's HBM budget)."""
    global _LORA_SAVE_XDROP_ACTIVE
    _LORA_SAVE_XDROP_ACTIVE = bool(enabled)


def lora_save_xdrop_active() -> bool:
    """True when forward ``x_drop`` saving is armed and ``HALO_FUSED_LORA`` is enabled."""
    return _LORA_SAVE_XDROP_ACTIVE and fused_lora_enabled()


def _should_save_xdrop() -> bool:
    """Save ``x_drop`` only during forward when armed and outside autograd backward / checkpoint recompute."""
    return lora_save_xdrop_active() and torch._C._current_graph_task_id() == -1


def _as_mm_2d(t: torch.Tensor | None, m: int, cols: int) -> torch.Tensor | None:
    """Reshape a gradient tensor to a 2D ``[m, cols]`` view safe for cuBLAS ``mm`` / ``addmm_``."""
    if t is None:
        return None
    t2d = t.reshape(m, cols)
    if t2d.stride(1) != 1:
        t2d = t2d.contiguous()
    return t2d


def get_fused_lora_counts() -> dict[str, int]:
    """Snapshot of CUDA fused-LoRA forward/backward hit counters."""
    return dict(_COUNTS)


def reset_fused_lora_counts() -> None:
    """Zero all fused-LoRA hit counters."""
    for key in _COUNTS:
        _COUNTS[key] = 0


def _next_philox_seed() -> int:
    """Draw a 31-bit Philox seed from CPU RNG (zero CUDA sync, respects ``torch.manual_seed`` & checkpoint RNG)."""
    return int(torch.randint(0, 0x7FFFFFFF, (), device="cpu"))


def _extract_single_lora(
    mod: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, bool] | None:
    """Extract ``(W, A, B, scaling, dropout_p, training)`` from a single-adapter frozen-base PEFT LoRA Linear."""
    if not (
        hasattr(mod, "base_layer")
        and hasattr(mod, "lora_A")
        and hasattr(mod, "lora_B")
        and hasattr(mod, "lora_dropout")
        and hasattr(mod, "scaling")
    ):
        return None
    if (
        getattr(mod, "disable_adapters", False)
        or getattr(mod, "merged", False)
        or getattr(mod, "fan_in_fan_out", False)
    ):
        return None

    active_adapters = getattr(mod, "active_adapters", None)
    if not active_adapters or len(active_adapters) != 1:
        return None
    adapter = active_adapters[0]
    if adapter not in mod.lora_A or adapter not in mod.lora_B:
        return None
    if adapter in getattr(mod, "lora_variant", {}):
        return None
    if getattr(mod, "lora_bias", {}).get(adapter, False):
        return None

    base = mod.base_layer
    if not isinstance(base, nn.Linear) or base.bias is not None:
        return None
    w = base.weight
    if (
        w.ndim != 2
        or not w.is_cuda
        or w.requires_grad
        or _is_dtensor(w)
        or w.is_meta
        or w.dtype not in _SUPPORTED_DTYPES
    ):
        return None

    lora_a = mod.lora_A[adapter]
    lora_b = mod.lora_B[adapter]
    if not isinstance(lora_a, nn.Linear) or not isinstance(lora_b, nn.Linear):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    a = lora_a.weight
    b = lora_b.weight
    if (
        a.ndim != 2
        or b.ndim != 2
        or not a.is_cuda
        or not b.is_cuda
        or a.dtype != w.dtype
        or b.dtype != w.dtype
        or a.device != w.device
        or b.device != w.device
        or _is_dtensor(a)
        or _is_dtensor(b)
        or a.is_meta
        or b.is_meta
    ):
        return None

    drop = mod.lora_dropout[adapter]
    training = bool(mod.training)
    if isinstance(drop, nn.Dropout):
        dropout_p = float(drop.p) if training else 0.0
    elif isinstance(drop, nn.Identity):
        dropout_p = 0.0
    else:
        return None
    if dropout_p < 0.0 or dropout_p >= 1.0:
        return None

    scaling = float(mod.scaling[adapter])
    return w, a, b, scaling, dropout_p, training


def _get_or_pack_weights(
    owner: nn.Module,
    cache_attr: str,
    base_weights: tuple[torch.Tensor, ...],
    *,
    require_cuda: bool = True,
) -> tuple[torch.Tensor, tuple[int, ...]] | None:
    """Lazily concatenate frozen 2D base weights into one contiguous buffer with zero extra HBM.

    Re-binds each input parameter's ``.data`` to its contiguous dim-0 slice in ``packed`` so the old separate
    storages are immediately released and pointer identity validates the cache on subsequent steps.
    """
    if not base_weights:
        return None
    w0 = base_weights[0]
    if w0.ndim != 2 or w0.requires_grad or _is_dtensor(w0) or w0.is_meta or (require_cuda and not w0.is_cuda):
        return None
    device = w0.device
    dtype = w0.dtype
    in_features = int(w0.shape[1])
    for w in base_weights[1:]:
        if (
            w.ndim != 2
            or w.requires_grad
            or _is_dtensor(w)
            or w.is_meta
            or w.device != device
            or w.dtype != dtype
            or int(w.shape[1]) != in_features
        ):
            return None

    cached = getattr(owner, cache_attr, None)
    if cached is not None:
        packed, offsets, expected_ptrs = cached
        if (
            len(expected_ptrs) == len(base_weights)
            and packed.device == device
            and packed.dtype == dtype
            and all(w.data_ptr() == ptr for w, ptr in zip(base_weights, expected_ptrs, strict=True))
        ):
            return packed, offsets

    offsets_list: list[int] = [0]
    for w in base_weights:
        offsets_list.append(offsets_list[-1] + int(w.shape[0]))
    total_out = offsets_list[-1]
    offsets = tuple(offsets_list)

    with torch.no_grad():
        packed = torch.empty((total_out, in_features), device=device, dtype=dtype)
        for idx, w in enumerate(base_weights):
            s, e = offsets[idx], offsets[idx + 1]
            packed[s:e].copy_(w)
            w.data = packed[s:e]
        expected_ptrs = tuple(w.data_ptr() for w in base_weights)
    setattr(owner, cache_attr, (packed, offsets, expected_ptrs))
    return packed, offsets


class _FusedLoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        n = w.shape[0]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        seed = _next_philox_seed() if (training and dropout_p > 0.0) else -1
        saved_x_drop: torch.Tensor | None = None
        fwd_stream = _get_lora_fwd_stream(x2d.device, x2d.shape[0])
        if fwd_stream is not None:
            main_stream = torch.cuda.current_stream(x2d.device)
            ready_evt, done_evt = _next_lora_stream_events(x2d.device)
            ready_evt.record(main_stream)
            y2d = torch.mm(x2d, w.t())
            save_xdrop = _should_save_xdrop()
            with torch.cuda.stream(fwd_stream):
                fwd_stream.wait_event(ready_evt)
                x2d.record_stream(fwd_stream)
                a.record_stream(fwd_stream)
                if seed >= 0:
                    x_drop = _philox_dropout(x2d, dropout_p, seed, scale=scaling)
                    h = torch.mm(x_drop, a.t())
                    if save_xdrop:
                        saved_x_drop = x_drop
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_drop
                else:
                    h = torch.mm(x2d, a.t())
                done_evt.record(fwd_stream)
            main_stream.wait_event(done_evt)
            h.record_stream(main_stream)
            if saved_x_drop is not None:
                saved_x_drop.record_stream(main_stream)
            y2d.addmm_(h, b.t(), beta=1.0, alpha=1.0 if seed >= 0 else scaling)
            _COUNTS["fwd_stream_overlaps"] += 1
        else:
            y2d = torch.mm(x2d, w.t())
            if seed >= 0:
                x_drop = _philox_dropout(x2d, dropout_p, seed, scale=scaling)
                h = torch.mm(x_drop, a.t())
                if _should_save_xdrop():
                    saved_x_drop = x_drop
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_drop
                y2d.addmm_(h, b.t(), beta=1.0, alpha=1.0)
            else:
                h = torch.mm(x2d, a.t())
                y2d.addmm_(h, b.t(), beta=1.0, alpha=scaling)

        _COUNTS["single_linear"] += 1
        ctx.save_for_backward(x2d, w, a, b, h, saved_x_drop)
        ctx.meta = (orig_shape, n, float(scaling), float(dropout_p), seed)
        return y2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, w, a, b, h, saved_x_drop = ctx.saved_tensors
        orig_shape, n, scaling, dropout_p, seed = ctx.meta
        dy2d = dy.reshape(-1, n)
        if dy2d.stride(1) != 1:
            dy2d = dy2d.contiguous()

        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[2]
        needs_b = ctx.needs_input_grad[3]

        pre_scaled = seed >= 0
        wgrad_stream = (
            _get_lora_wgrad_stream(dy2d.device, dy2d.shape[0]) if (needs_x and (needs_a or needs_b)) else None
        )
        if wgrad_stream is not None:
            main_stream = torch.cuda.current_stream(dy2d.device)
            ready_evt, done_evt = _next_lora_stream_events(dy2d.device)
            ready_evt.record(main_stream)

            dx2d = torch.mm(dy2d, w)

            with torch.cuda.stream(wgrad_stream):
                wgrad_stream.wait_event(ready_evt)
                dy2d.record_stream(wgrad_stream)
                h.record_stream(wgrad_stream)
                b.record_stream(wgrad_stream)
                db = (torch.mm(dy2d.t(), h) if pre_scaled else torch.mm(dy2d.t(), h * scaling)) if needs_b else None
                dh = (
                    (torch.mm(dy2d, b) if pre_scaled else torch.mm(dy2d, b).mul_(scaling))
                    if (needs_x or needs_a)
                    else None
                )
                da = None
                if needs_a:
                    if saved_x_drop is not None:
                        saved_x_drop.record_stream(wgrad_stream)
                        da = torch.mm(dh.t(), saved_x_drop)
                    elif seed >= 0:
                        x2d.record_stream(wgrad_stream)
                        x_drop = _philox_dropout(x2d, dropout_p, seed, scale=scaling)
                        da = torch.mm(dh.t(), x_drop)
                        del x_drop
                    else:
                        x2d.record_stream(wgrad_stream)
                        da = torch.mm(dh.t(), x2d)
                d_drop = None
                if seed >= 0 and dh is not None:
                    a.record_stream(wgrad_stream)
                    d_drop = torch.mm(dh, a)
                done_evt.record(wgrad_stream)

            main_stream.wait_event(done_evt)
            if db is not None:
                db.record_stream(main_stream)
            if da is not None:
                da.record_stream(main_stream)
            if d_drop is not None:
                d_drop.record_stream(main_stream)
            elif dh is not None:
                dh.record_stream(main_stream)
            _COUNTS["wgrad_stream_overlaps"] += 1

            if seed >= 0:
                _philox_dropout_bwd_add_inplace(dx2d, d_drop, dropout_p, seed, scale=scaling)
                del d_drop
            else:
                dx2d.addmm_(dh, a, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)
            return dx, None, da, db, None, None, None

        db = (torch.mm(dy2d.t(), h) if pre_scaled else torch.mm(dy2d.t(), h * scaling)) if needs_b else None
        dh = (torch.mm(dy2d, b) if pre_scaled else torch.mm(dy2d, b).mul_(scaling)) if (needs_x or needs_a) else None

        da = None
        if needs_a:
            if saved_x_drop is not None:
                da = torch.mm(dh.t(), saved_x_drop)
            elif seed >= 0:
                x_drop = _philox_dropout(x2d, dropout_p, seed, scale=scaling)
                da = torch.mm(dh.t(), x_drop)
                del x_drop
            else:
                da = torch.mm(dh.t(), x2d)

        dx = None
        if needs_x:
            dx2d = torch.mm(dy2d, w)
            if seed >= 0:
                d_drop = torch.mm(dh, a)
                _philox_dropout_bwd_add_inplace(dx2d, d_drop, dropout_p, seed, scale=scaling)
                del d_drop
            else:
                dx2d.addmm_(dh, a, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

        return dx, None, da, db, None, None, None


def fused_lora_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run a single PEFT LoRA linear via stateless Philox dropout + in-place ``addmm_``, or fall back to ``mod(x)``."""
    if not (_HAS_TRITON and fused_lora_enabled() and x.is_cuda and torch.is_grad_enabled() and not _is_dtensor(x)):
        return mod(x)
    extracted = _extract_single_lora(mod)
    if extracted is None:
        return mod(x)
    w, a, b, scaling, dropout_p, training = extracted
    if x.dtype != w.dtype or x.device != w.device or x.shape[-1] != w.shape[1]:
        return mod(x)
    return _FusedLoRALinearFn.apply(x, w, a, b, scaling, dropout_p, training)


class _FusedPackedGateUpLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        a_g: torch.Tensor,
        b_g: torch.Tensor,
        s_g: float,
        p_g: float,
        tr_g: bool,
        a_u: torch.Tensor,
        b_u: torch.Tensor,
        s_u: float,
        p_u: float,
        tr_u: bool,
        inter_size: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        seed_g = _next_philox_seed() if (tr_g and p_g > 0.0) else -1
        seed_u = _next_philox_seed() if (tr_u and p_u > 0.0) else -1
        saved_xdg: torch.Tensor | None = None
        saved_xdu: torch.Tensor | None = None
        fwd_stream = _get_lora_fwd_stream(x2d.device, x2d.shape[0])
        if fwd_stream is not None:
            main_stream = torch.cuda.current_stream(x2d.device)
            ready_evt, done_evt = _next_lora_stream_events(x2d.device)
            ready_evt.record(main_stream)
            gu = torch.mm(x2d, w_packed.t())
            save_xdrop = _should_save_xdrop()
            with torch.cuda.stream(fwd_stream):
                fwd_stream.wait_event(ready_evt)
                x2d.record_stream(fwd_stream)
                a_g.record_stream(fwd_stream)
                a_u.record_stream(fwd_stream)
                if seed_g >= 0 and seed_u >= 0:
                    x_dg, x_du = _philox_dropout_2x(x2d, p_g, seed_g, p_u, seed_u, s_g, s_u)
                    h_g = torch.mm(x_dg, a_g.t())
                    if save_xdrop:
                        saved_xdg = x_dg
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_dg
                    h_u = torch.mm(x_du, a_u.t())
                    if save_xdrop:
                        saved_xdu = x_du
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_du
                else:
                    if seed_g >= 0:
                        x_dg = _philox_dropout(x2d, p_g, seed_g, scale=s_g)
                        h_g = torch.mm(x_dg, a_g.t())
                        if save_xdrop:
                            saved_xdg = x_dg
                            _COUNTS["xdrop_saved"] += 1
                        else:
                            del x_dg
                    else:
                        h_g = torch.mm(x2d, a_g.t())
                    if seed_u >= 0:
                        x_du = _philox_dropout(x2d, p_u, seed_u, scale=s_u)
                        h_u = torch.mm(x_du, a_u.t())
                        if save_xdrop:
                            saved_xdu = x_du
                            _COUNTS["xdrop_saved"] += 1
                        else:
                            del x_du
                    else:
                        h_u = torch.mm(x2d, a_u.t())
                done_evt.record(fwd_stream)
            main_stream.wait_event(done_evt)
            h_g.record_stream(main_stream)
            h_u.record_stream(main_stream)
            if saved_xdg is not None:
                saved_xdg.record_stream(main_stream)
            if saved_xdu is not None:
                saved_xdu.record_stream(main_stream)
            gu[:, :inter_size].addmm_(h_g, b_g.t(), beta=1.0, alpha=1.0 if seed_g >= 0 else s_g)
            gu[:, inter_size:].addmm_(h_u, b_u.t(), beta=1.0, alpha=1.0 if seed_u >= 0 else s_u)
            _COUNTS["fwd_stream_overlaps"] += 1
        else:
            gu = torch.mm(x2d, w_packed.t())
            save_xdrop = _should_save_xdrop()
            if seed_g >= 0 and seed_u >= 0:
                x_dg, x_du = _philox_dropout_2x(x2d, p_g, seed_g, p_u, seed_u, s_g, s_u)
                h_g = torch.mm(x_dg, a_g.t())
                if save_xdrop:
                    saved_xdg = x_dg
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_dg
                gu[:, :inter_size].addmm_(h_g, b_g.t(), beta=1.0, alpha=1.0)
                h_u = torch.mm(x_du, a_u.t())
                if save_xdrop:
                    saved_xdu = x_du
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_du
                gu[:, inter_size:].addmm_(h_u, b_u.t(), beta=1.0, alpha=1.0)
            else:
                if seed_g >= 0:
                    x_dg = _philox_dropout(x2d, p_g, seed_g, scale=s_g)
                    h_g = torch.mm(x_dg, a_g.t())
                    if save_xdrop:
                        saved_xdg = x_dg
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_dg
                    gu[:, :inter_size].addmm_(h_g, b_g.t(), beta=1.0, alpha=1.0)
                else:
                    h_g = torch.mm(x2d, a_g.t())
                    gu[:, :inter_size].addmm_(h_g, b_g.t(), beta=1.0, alpha=s_g)

                if seed_u >= 0:
                    x_du = _philox_dropout(x2d, p_u, seed_u, scale=s_u)
                    h_u = torch.mm(x_du, a_u.t())
                    if save_xdrop:
                        saved_xdu = x_du
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_du
                    gu[:, inter_size:].addmm_(h_u, b_u.t(), beta=1.0, alpha=1.0)
                else:
                    h_u = torch.mm(x2d, a_u.t())
                    gu[:, inter_size:].addmm_(h_u, b_u.t(), beta=1.0, alpha=s_u)

        _COUNTS["packed_gate_up"] += 1
        ctx.save_for_backward(x2d, w_packed, a_g, b_g, h_g, a_u, b_u, h_u, saved_xdg, saved_xdu)
        ctx.meta = (orig_shape, inter_size, float(s_g), float(p_g), seed_g, float(s_u), float(p_u), seed_u)
        return gu.view(*orig_shape[:-1], 2 * inter_size)

    @staticmethod
    def backward(ctx, dgu: torch.Tensor):
        x2d, w_packed, a_g, b_g, h_g, a_u, b_u, h_u, saved_xdg, saved_xdu = ctx.saved_tensors
        orig_shape, inter_size, s_g, p_g, seed_g, s_u, p_u, seed_u = ctx.meta
        dgu2d = dgu.reshape(-1, 2 * inter_size)
        if dgu2d.stride(1) != 1:
            dgu2d = dgu2d.contiguous()

        dg = dgu2d[:, :inter_size]
        du = dgu2d[:, inter_size:]

        needs_x = ctx.needs_input_grad[0]
        needs_ag = ctx.needs_input_grad[2]
        needs_bg = ctx.needs_input_grad[3]
        needs_au = ctx.needs_input_grad[7]
        needs_bu = ctx.needs_input_grad[8]

        pre_g = seed_g >= 0
        pre_u = seed_u >= 0
        wgrad_stream = (
            _get_lora_wgrad_stream(dgu2d.device, dgu2d.shape[0])
            if (needs_x and (needs_ag or needs_bg or needs_au or needs_bu))
            else None
        )
        if wgrad_stream is not None:
            main_stream = torch.cuda.current_stream(dgu2d.device)
            ready_evt, done_evt = _next_lora_stream_events(dgu2d.device)
            ready_evt.record(main_stream)

            dx2d = torch.mm(dgu2d, w_packed)

            with torch.cuda.stream(wgrad_stream):
                wgrad_stream.wait_event(ready_evt)
                dgu2d.record_stream(wgrad_stream)
                h_g.record_stream(wgrad_stream)
                h_u.record_stream(wgrad_stream)
                b_g.record_stream(wgrad_stream)
                b_u.record_stream(wgrad_stream)
                db_g = (torch.mm(dg.t(), h_g) if pre_g else torch.mm(dg.t(), h_g * s_g)) if needs_bg else None
                db_u = (torch.mm(du.t(), h_u) if pre_u else torch.mm(du.t(), h_u * s_u)) if needs_bu else None
                d_hg = (torch.mm(dg, b_g) if pre_g else torch.mm(dg, b_g).mul_(s_g)) if (needs_x or needs_ag) else None
                d_hu = (torch.mm(du, b_u) if pre_u else torch.mm(du, b_u).mul_(s_u)) if (needs_x or needs_au) else None

                da_g = None
                if needs_ag and saved_xdg is not None:
                    saved_xdg.record_stream(wgrad_stream)
                    da_g = torch.mm(d_hg.t(), saved_xdg)
                da_u = None
                if needs_au and saved_xdu is not None:
                    saved_xdu.record_stream(wgrad_stream)
                    da_u = torch.mm(d_hu.t(), saved_xdu)
                need_recomp_g = needs_ag and da_g is None
                need_recomp_u = needs_au and da_u is None
                if need_recomp_g or need_recomp_u:
                    x2d.record_stream(wgrad_stream)
                if need_recomp_g and need_recomp_u and seed_g >= 0 and seed_u >= 0:
                    x_dg, x_du = _philox_dropout_2x(x2d, p_g, seed_g, p_u, seed_u, s_g, s_u)
                    da_g = torch.mm(d_hg.t(), x_dg)
                    del x_dg
                    da_u = torch.mm(d_hu.t(), x_du)
                    del x_du
                else:
                    if need_recomp_g:
                        x_dg = _philox_dropout(x2d, p_g, seed_g, scale=s_g) if seed_g >= 0 else x2d
                        da_g = torch.mm(d_hg.t(), x_dg)
                        if seed_g >= 0:
                            del x_dg
                    if need_recomp_u:
                        x_du = _philox_dropout(x2d, p_u, seed_u, scale=s_u) if seed_u >= 0 else x2d
                        da_u = torch.mm(d_hu.t(), x_du)
                        if seed_u >= 0:
                            del x_du
                d_drop_g = None
                d_drop_u = None
                if seed_g >= 0 or seed_u >= 0:
                    a_g.record_stream(wgrad_stream)
                    a_u.record_stream(wgrad_stream)
                    d_drop_g = torch.mm(d_hg, a_g)
                    d_drop_u = torch.mm(d_hu, a_u)
                done_evt.record(wgrad_stream)

            main_stream.wait_event(done_evt)
            for t in (db_g, db_u, da_g, da_u):
                if t is not None:
                    t.record_stream(main_stream)
            if d_drop_g is not None and d_drop_u is not None:
                d_drop_g.record_stream(main_stream)
                d_drop_u.record_stream(main_stream)
            else:
                if d_hg is not None:
                    d_hg.record_stream(main_stream)
                if d_hu is not None:
                    d_hu.record_stream(main_stream)
            _COUNTS["wgrad_stream_overlaps"] += 1

            if seed_g >= 0 or seed_u >= 0:
                _philox_dual_dropout_bwd_add_inplace(dx2d, d_drop_g, p_g, seed_g, d_drop_u, p_u, seed_u, s_g, s_u)
                del d_drop_g, d_drop_u
            else:
                dx2d.addmm_(d_hg, a_g, beta=1.0, alpha=1.0)
                dx2d.addmm_(d_hu, a_u, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)
            return dx, None, da_g, db_g, None, None, None, da_u, db_u, None, None, None, None

        db_g = (torch.mm(dg.t(), h_g) if pre_g else torch.mm(dg.t(), h_g * s_g)) if needs_bg else None
        db_u = (torch.mm(du.t(), h_u) if pre_u else torch.mm(du.t(), h_u * s_u)) if needs_bu else None
        d_hg = (torch.mm(dg, b_g) if pre_g else torch.mm(dg, b_g).mul_(s_g)) if (needs_x or needs_ag) else None
        d_hu = (torch.mm(du, b_u) if pre_u else torch.mm(du, b_u).mul_(s_u)) if (needs_x or needs_au) else None

        da_g = torch.mm(d_hg.t(), saved_xdg) if (needs_ag and saved_xdg is not None) else None
        da_u = torch.mm(d_hu.t(), saved_xdu) if (needs_au and saved_xdu is not None) else None
        need_recomp_g = needs_ag and da_g is None
        need_recomp_u = needs_au and da_u is None
        if need_recomp_g and need_recomp_u and seed_g >= 0 and seed_u >= 0:
            x_dg, x_du = _philox_dropout_2x(x2d, p_g, seed_g, p_u, seed_u, s_g, s_u)
            da_g = torch.mm(d_hg.t(), x_dg)
            del x_dg
            da_u = torch.mm(d_hu.t(), x_du)
            del x_du
        else:
            if need_recomp_g:
                x_dg = _philox_dropout(x2d, p_g, seed_g, scale=s_g) if seed_g >= 0 else x2d
                da_g = torch.mm(d_hg.t(), x_dg)
                if seed_g >= 0:
                    del x_dg
            if need_recomp_u:
                x_du = _philox_dropout(x2d, p_u, seed_u, scale=s_u) if seed_u >= 0 else x2d
                da_u = torch.mm(d_hu.t(), x_du)
                if seed_u >= 0:
                    del x_du

        dx = None
        if needs_x:
            dx2d = torch.mm(dgu2d, w_packed)
            if seed_g >= 0 or seed_u >= 0:
                d_drop_g = torch.mm(d_hg, a_g)
                d_drop_u = torch.mm(d_hu, a_u)
                _philox_dual_dropout_bwd_add_inplace(dx2d, d_drop_g, p_g, seed_g, d_drop_u, p_u, seed_u, s_g, s_u)
                del d_drop_g, d_drop_u
            else:
                dx2d.addmm_(d_hg, a_g, beta=1.0, alpha=1.0)
                dx2d.addmm_(d_hu, a_u, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

        return dx, None, da_g, db_g, None, None, None, da_u, db_u, None, None, None, None


def fused_packed_gate_up_lora(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Compute packed ``[gate_proj(x), up_proj(x)]`` in one base GEMM + dual LoRA adapters, or return ``None``."""
    if not (_HAS_TRITON and fused_lora_enabled() and x.is_cuda and torch.is_grad_enabled() and not _is_dtensor(x)):
        return None
    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    if gate_proj is None or up_proj is None:
        return None
    g_info = _extract_single_lora(gate_proj)
    u_info = _extract_single_lora(up_proj)
    if g_info is None or u_info is None:
        return None

    w_g, a_g, b_g, s_g, p_g, tr_g = g_info
    w_u, a_u, b_u, s_u, p_u, tr_u = u_info
    if (
        w_g.dtype != x.dtype
        or w_u.dtype != x.dtype
        or w_g.device != x.device
        or w_u.device != x.device
        or w_g.shape != w_u.shape
        or x.shape[-1] != w_g.shape[1]
    ):
        return None

    packed_res = _get_or_pack_weights(mlp, "_halo_packed_gate_up", (w_g, w_u))
    if packed_res is None:
        return None
    w_packed, offsets = packed_res
    return _FusedPackedGateUpLoRAFn.apply(
        x,
        w_packed,
        a_g,
        b_g,
        s_g,
        p_g,
        tr_g,
        a_u,
        b_u,
        s_u,
        p_u,
        tr_u,
        offsets[1],
    )


class _FusedPackedQKVGateLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        s_q: float,
        p_q: float,
        tr_q: bool,
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        s_k: float,
        p_k: float,
        tr_k: bool,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        s_v: float,
        p_v: float,
        tr_v: bool,
        o1: int,
        o2: int,
        o3: int,
        o4: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        k = orig_shape[-1]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        seed_q = _next_philox_seed() if (tr_q and p_q > 0.0) else -1
        seed_k = _next_philox_seed() if (tr_k and p_k > 0.0) else -1
        seed_v = _next_philox_seed() if (tr_v and p_v > 0.0) else -1
        saved_xdq: torch.Tensor | None = None
        saved_xdk: torch.Tensor | None = None
        saved_xdv: torch.Tensor | None = None
        fwd_stream = _get_lora_fwd_stream(x2d.device, x2d.shape[0])
        if fwd_stream is not None:
            main_stream = torch.cuda.current_stream(x2d.device)
            ready_evt, done_evt = _next_lora_stream_events(x2d.device)
            ready_evt.record(main_stream)
            qkvg = torch.mm(x2d, w_packed.t())
            save_xdrop = _should_save_xdrop()
            with torch.cuda.stream(fwd_stream):
                fwd_stream.wait_event(ready_evt)
                x2d.record_stream(fwd_stream)
                a_q.record_stream(fwd_stream)
                a_k.record_stream(fwd_stream)
                a_v.record_stream(fwd_stream)
                if seed_q >= 0 and seed_k >= 0 and seed_v >= 0:
                    x_dq, x_dk, x_dv = _philox_dropout_3x(x2d, p_q, seed_q, p_k, seed_k, p_v, seed_v, s_q, s_k, s_v)
                    h_q = torch.mm(x_dq, a_q.t())
                    if save_xdrop:
                        saved_xdq = x_dq
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_dq
                    h_k = torch.mm(x_dk, a_k.t())
                    if save_xdrop:
                        saved_xdk = x_dk
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_dk
                    h_v = torch.mm(x_dv, a_v.t())
                    if save_xdrop:
                        saved_xdv = x_dv
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_dv
                else:
                    if seed_q >= 0:
                        x_dq = _philox_dropout(x2d, p_q, seed_q, scale=s_q)
                        h_q = torch.mm(x_dq, a_q.t())
                        if save_xdrop:
                            saved_xdq = x_dq
                            _COUNTS["xdrop_saved"] += 1
                        else:
                            del x_dq
                    else:
                        h_q = torch.mm(x2d, a_q.t())
                    if seed_k >= 0:
                        x_dk = _philox_dropout(x2d, p_k, seed_k, scale=s_k)
                        h_k = torch.mm(x_dk, a_k.t())
                        if save_xdrop:
                            saved_xdk = x_dk
                            _COUNTS["xdrop_saved"] += 1
                        else:
                            del x_dk
                    else:
                        h_k = torch.mm(x2d, a_k.t())
                    if seed_v >= 0:
                        x_dv = _philox_dropout(x2d, p_v, seed_v, scale=s_v)
                        h_v = torch.mm(x_dv, a_v.t())
                        if save_xdrop:
                            saved_xdv = x_dv
                            _COUNTS["xdrop_saved"] += 1
                        else:
                            del x_dv
                    else:
                        h_v = torch.mm(x2d, a_v.t())
                done_evt.record(fwd_stream)
            main_stream.wait_event(done_evt)
            h_q.record_stream(main_stream)
            h_k.record_stream(main_stream)
            h_v.record_stream(main_stream)
            if saved_xdq is not None:
                saved_xdq.record_stream(main_stream)
            if saved_xdk is not None:
                saved_xdk.record_stream(main_stream)
            if saved_xdv is not None:
                saved_xdv.record_stream(main_stream)
            qkvg[:, :o1].addmm_(h_q, b_q.t(), beta=1.0, alpha=1.0 if seed_q >= 0 else s_q)
            qkvg[:, o1:o2].addmm_(h_k, b_k.t(), beta=1.0, alpha=1.0 if seed_k >= 0 else s_k)
            qkvg[:, o2:o3].addmm_(h_v, b_v.t(), beta=1.0, alpha=1.0 if seed_v >= 0 else s_v)
            _COUNTS["fwd_stream_overlaps"] += 1
        else:
            qkvg = torch.mm(x2d, w_packed.t())
            save_xdrop = _should_save_xdrop()
            if seed_q >= 0 and seed_k >= 0 and seed_v >= 0:
                x_dq, x_dk, x_dv = _philox_dropout_3x(x2d, p_q, seed_q, p_k, seed_k, p_v, seed_v, s_q, s_k, s_v)
                h_q = torch.mm(x_dq, a_q.t())
                if save_xdrop:
                    saved_xdq = x_dq
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_dq
                qkvg[:, :o1].addmm_(h_q, b_q.t(), beta=1.0, alpha=1.0)
                h_k = torch.mm(x_dk, a_k.t())
                if save_xdrop:
                    saved_xdk = x_dk
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_dk
                qkvg[:, o1:o2].addmm_(h_k, b_k.t(), beta=1.0, alpha=1.0)
                h_v = torch.mm(x_dv, a_v.t())
                if save_xdrop:
                    saved_xdv = x_dv
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_dv
                qkvg[:, o2:o3].addmm_(h_v, b_v.t(), beta=1.0, alpha=1.0)
            else:
                if seed_q >= 0:
                    x_dq = _philox_dropout(x2d, p_q, seed_q, scale=s_q)
                    h_q = torch.mm(x_dq, a_q.t())
                    if save_xdrop:
                        saved_xdq = x_dq
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_dq
                    qkvg[:, :o1].addmm_(h_q, b_q.t(), beta=1.0, alpha=1.0)
                else:
                    h_q = torch.mm(x2d, a_q.t())
                    qkvg[:, :o1].addmm_(h_q, b_q.t(), beta=1.0, alpha=s_q)

                if seed_k >= 0:
                    x_dk = _philox_dropout(x2d, p_k, seed_k, scale=s_k)
                    h_k = torch.mm(x_dk, a_k.t())
                    if save_xdrop:
                        saved_xdk = x_dk
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_dk
                    qkvg[:, o1:o2].addmm_(h_k, b_k.t(), beta=1.0, alpha=1.0)
                else:
                    h_k = torch.mm(x2d, a_k.t())
                    qkvg[:, o1:o2].addmm_(h_k, b_k.t(), beta=1.0, alpha=s_k)

                if seed_v >= 0:
                    x_dv = _philox_dropout(x2d, p_v, seed_v, scale=s_v)
                    h_v = torch.mm(x_dv, a_v.t())
                    if save_xdrop:
                        saved_xdv = x_dv
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_dv
                    qkvg[:, o2:o3].addmm_(h_v, b_v.t(), beta=1.0, alpha=1.0)
                else:
                    h_v = torch.mm(x2d, a_v.t())
                    qkvg[:, o2:o3].addmm_(h_v, b_v.t(), beta=1.0, alpha=s_v)

        _COUNTS["packed_qkv_gate"] += 1
        ctx.save_for_backward(
            x2d, w_packed, a_q, b_q, h_q, a_k, b_k, h_k, a_v, b_v, h_v, saved_xdq, saved_xdk, saved_xdv
        )
        ctx.meta = (
            orig_shape,
            o1,
            o2,
            o3,
            o4,
            float(s_q),
            float(p_q),
            seed_q,
            float(s_k),
            float(p_k),
            seed_k,
            float(s_v),
            float(p_v),
            seed_v,
        )
        qkvg_nd = qkvg.view(*orig_shape[:-1], o4)
        return qkvg_nd[..., :o1], qkvg_nd[..., o1:o2], qkvg_nd[..., o2:o3], qkvg_nd[..., o3:o4]

    @staticmethod
    def backward(
        ctx,
        dq: torch.Tensor | None,
        dk: torch.Tensor | None,
        dv: torch.Tensor | None,
        dg: torch.Tensor | None,
    ):
        (
            x2d,
            w_packed,
            a_q,
            b_q,
            h_q,
            a_k,
            b_k,
            h_k,
            a_v,
            b_v,
            h_v,
            saved_xdq,
            saved_xdk,
            saved_xdv,
        ) = ctx.saved_tensors
        (
            orig_shape,
            o1,
            o2,
            o3,
            o4,
            s_q,
            p_q,
            seed_q,
            s_k,
            p_k,
            seed_k,
            s_v,
            p_v,
            seed_v,
        ) = ctx.meta

        m = x2d.shape[0]
        dq2d = dq.reshape(m, o1) if dq is not None else torch.zeros((m, o1), device=x2d.device, dtype=x2d.dtype)
        dk2d = (
            dk.reshape(m, o2 - o1) if dk is not None else torch.zeros((m, o2 - o1), device=x2d.device, dtype=x2d.dtype)
        )
        dv2d = (
            dv.reshape(m, o3 - o2) if dv is not None else torch.zeros((m, o3 - o2), device=x2d.device, dtype=x2d.dtype)
        )
        dg2d = (
            dg.reshape(m, o4 - o3) if dg is not None else torch.zeros((m, o4 - o3), device=x2d.device, dtype=x2d.dtype)
        )
        dqkvg = torch.cat((dq2d, dk2d, dv2d, dg2d), dim=-1)
        dq_s = dqkvg[:, :o1]
        dk_s = dqkvg[:, o1:o2]
        dv_s = dqkvg[:, o2:o3]

        needs_x = ctx.needs_input_grad[0]
        needs_aq, needs_bq = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        needs_ak, needs_bk = ctx.needs_input_grad[7], ctx.needs_input_grad[8]
        needs_av, needs_bv = ctx.needs_input_grad[12], ctx.needs_input_grad[13]

        pre_q = seed_q >= 0
        pre_k = seed_k >= 0
        pre_v = seed_v >= 0
        wgrad_stream = (
            _get_lora_wgrad_stream(x2d.device, m)
            if (needs_x and (needs_aq or needs_bq or needs_ak or needs_bk or needs_av or needs_bv))
            else None
        )
        if wgrad_stream is not None:
            main_stream = torch.cuda.current_stream(x2d.device)
            ready_evt, done_evt = _next_lora_stream_events(x2d.device)
            ready_evt.record(main_stream)

            dx2d = torch.mm(dqkvg, w_packed)

            with torch.cuda.stream(wgrad_stream):
                wgrad_stream.wait_event(ready_evt)
                for src_t in (dqkvg, dq_s, dk_s, dv_s, h_q, h_k, h_v, b_q, b_k, b_v):
                    if src_t is not None:
                        src_t.record_stream(wgrad_stream)
                db_q = (
                    (torch.mm(dq_s.t(), h_q) if pre_q else torch.mm(dq_s.t(), h_q * s_q))
                    if (needs_bq and dq_s is not None)
                    else None
                )
                db_k = (
                    (torch.mm(dk_s.t(), h_k) if pre_k else torch.mm(dk_s.t(), h_k * s_k))
                    if (needs_bk and dk_s is not None)
                    else None
                )
                db_v = (
                    (torch.mm(dv_s.t(), h_v) if pre_v else torch.mm(dv_s.t(), h_v * s_v))
                    if (needs_bv and dv_s is not None)
                    else None
                )

                d_hq = (
                    (torch.mm(dq_s, b_q) if pre_q else torch.mm(dq_s, b_q).mul_(s_q))
                    if ((needs_x or needs_aq) and dq_s is not None)
                    else None
                )
                d_hk = (
                    (torch.mm(dk_s, b_k) if pre_k else torch.mm(dk_s, b_k).mul_(s_k))
                    if ((needs_x or needs_ak) and dk_s is not None)
                    else None
                )
                d_hv = (
                    (torch.mm(dv_s, b_v) if pre_v else torch.mm(dv_s, b_v).mul_(s_v))
                    if ((needs_x or needs_av) and dv_s is not None)
                    else None
                )

                da_q = None
                if needs_aq and d_hq is not None and saved_xdq is not None:
                    saved_xdq.record_stream(wgrad_stream)
                    da_q = torch.mm(d_hq.t(), saved_xdq)
                da_k = None
                if needs_ak and d_hk is not None and saved_xdk is not None:
                    saved_xdk.record_stream(wgrad_stream)
                    da_k = torch.mm(d_hk.t(), saved_xdk)
                da_v = None
                if needs_av and d_hv is not None and saved_xdv is not None:
                    saved_xdv.record_stream(wgrad_stream)
                    da_v = torch.mm(d_hv.t(), saved_xdv)
                need_recomp_q = needs_aq and d_hq is not None and da_q is None
                need_recomp_k = needs_ak and d_hk is not None and da_k is None
                need_recomp_v = needs_av and d_hv is not None and da_v is None
                if need_recomp_q or need_recomp_k or need_recomp_v:
                    x2d.record_stream(wgrad_stream)
                if need_recomp_q and need_recomp_k and need_recomp_v and seed_q >= 0 and seed_k >= 0 and seed_v >= 0:
                    x_dq, x_dk, x_dv = _philox_dropout_3x(x2d, p_q, seed_q, p_k, seed_k, p_v, seed_v, s_q, s_k, s_v)
                    da_q = torch.mm(d_hq.t(), x_dq)
                    del x_dq
                    da_k = torch.mm(d_hk.t(), x_dk)
                    del x_dk
                    da_v = torch.mm(d_hv.t(), x_dv)
                    del x_dv
                else:
                    if need_recomp_q:
                        x_dq = _philox_dropout(x2d, p_q, seed_q, scale=s_q) if seed_q >= 0 else x2d
                        da_q = torch.mm(d_hq.t(), x_dq)
                        if seed_q >= 0:
                            del x_dq
                    if need_recomp_k:
                        x_dk = _philox_dropout(x2d, p_k, seed_k, scale=s_k) if seed_k >= 0 else x2d
                        da_k = torch.mm(d_hk.t(), x_dk)
                        if seed_k >= 0:
                            del x_dk
                    if need_recomp_v:
                        x_dv = _philox_dropout(x2d, p_v, seed_v, scale=s_v) if seed_v >= 0 else x2d
                        da_v = torch.mm(d_hv.t(), x_dv)
                        if seed_v >= 0:
                            del x_dv

                d_drop_q = None
                d_drop_k = None
                d_drop_v = None
                all_three = d_hq is not None and d_hk is not None and d_hv is not None
                if all_three and (seed_q >= 0 or seed_k >= 0 or seed_v >= 0):
                    a_q.record_stream(wgrad_stream)
                    a_k.record_stream(wgrad_stream)
                    a_v.record_stream(wgrad_stream)
                    d_drop_q = torch.mm(d_hq, a_q)
                    d_drop_k = torch.mm(d_hk, a_k)
                    d_drop_v = torch.mm(d_hv, a_v)
                elif not all_three:
                    if d_hq is not None and seed_q >= 0:
                        a_q.record_stream(wgrad_stream)
                        d_drop_q = torch.mm(d_hq, a_q)
                    if d_hk is not None and seed_k >= 0:
                        a_k.record_stream(wgrad_stream)
                        d_drop_k = torch.mm(d_hk, a_k)
                    if d_hv is not None and seed_v >= 0:
                        a_v.record_stream(wgrad_stream)
                        d_drop_v = torch.mm(d_hv, a_v)
                done_evt.record(wgrad_stream)

            main_stream.wait_event(done_evt)
            for t in (db_q, db_k, db_v, da_q, da_k, da_v, d_drop_q, d_drop_k, d_drop_v):
                if t is not None:
                    t.record_stream(main_stream)
            if d_drop_q is None and d_hq is not None:
                d_hq.record_stream(main_stream)
            if d_drop_k is None and d_hk is not None:
                d_hk.record_stream(main_stream)
            if d_drop_v is None and d_hv is not None:
                d_hv.record_stream(main_stream)
            _COUNTS["wgrad_stream_overlaps"] += 1

            if all_three:
                if seed_q >= 0 or seed_k >= 0 or seed_v >= 0:
                    _philox_triple_dropout_bwd_add_inplace(
                        dx2d,
                        d_drop_q,
                        p_q,
                        seed_q,
                        d_drop_k,
                        p_k,
                        seed_k,
                        d_drop_v,
                        p_v,
                        seed_v,
                        s_q,
                        s_k,
                        s_v,
                    )
                    del d_drop_q, d_drop_k, d_drop_v
                else:
                    dx2d.addmm_(d_hq, a_q, beta=1.0, alpha=1.0)
                    dx2d.addmm_(d_hk, a_k, beta=1.0, alpha=1.0)
                    dx2d.addmm_(d_hv, a_v, beta=1.0, alpha=1.0)
            else:
                for dh_b, ddrop_b, a_b, p_b, seed_b, s_b in (
                    (d_hq, d_drop_q, a_q, p_q, seed_q, s_q),
                    (d_hk, d_drop_k, a_k, p_k, seed_k, s_k),
                    (d_hv, d_drop_v, a_v, p_v, seed_v, s_v),
                ):
                    if dh_b is None:
                        continue
                    if seed_b >= 0:
                        _philox_dropout_bwd_add_inplace(dx2d, ddrop_b, p_b, seed_b, scale=s_b)
                    else:
                        dx2d.addmm_(dh_b, a_b, beta=1.0, alpha=1.0)
                del d_drop_q, d_drop_k, d_drop_v
            dx = dx2d.view(orig_shape)
            return (
                dx,
                None,
                da_q,
                db_q,
                None,
                None,
                None,
                da_k,
                db_k,
                None,
                None,
                None,
                da_v,
                db_v,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        db_q = (
            (torch.mm(dq_s.t(), h_q) if pre_q else torch.mm(dq_s.t(), h_q * s_q))
            if (needs_bq and dq_s is not None)
            else None
        )
        db_k = (
            (torch.mm(dk_s.t(), h_k) if pre_k else torch.mm(dk_s.t(), h_k * s_k))
            if (needs_bk and dk_s is not None)
            else None
        )
        db_v = (
            (torch.mm(dv_s.t(), h_v) if pre_v else torch.mm(dv_s.t(), h_v * s_v))
            if (needs_bv and dv_s is not None)
            else None
        )

        d_hq = (
            (torch.mm(dq_s, b_q) if pre_q else torch.mm(dq_s, b_q).mul_(s_q))
            if ((needs_x or needs_aq) and dq_s is not None)
            else None
        )
        d_hk = (
            (torch.mm(dk_s, b_k) if pre_k else torch.mm(dk_s, b_k).mul_(s_k))
            if ((needs_x or needs_ak) and dk_s is not None)
            else None
        )
        d_hv = (
            (torch.mm(dv_s, b_v) if pre_v else torch.mm(dv_s, b_v).mul_(s_v))
            if ((needs_x or needs_av) and dv_s is not None)
            else None
        )

        da_q = torch.mm(d_hq.t(), saved_xdq) if (needs_aq and d_hq is not None and saved_xdq is not None) else None
        da_k = torch.mm(d_hk.t(), saved_xdk) if (needs_ak and d_hk is not None and saved_xdk is not None) else None
        da_v = torch.mm(d_hv.t(), saved_xdv) if (needs_av and d_hv is not None and saved_xdv is not None) else None
        need_recomp_q = needs_aq and d_hq is not None and da_q is None
        need_recomp_k = needs_ak and d_hk is not None and da_k is None
        need_recomp_v = needs_av and d_hv is not None and da_v is None
        if need_recomp_q and need_recomp_k and need_recomp_v and seed_q >= 0 and seed_k >= 0 and seed_v >= 0:
            x_dq, x_dk, x_dv = _philox_dropout_3x(x2d, p_q, seed_q, p_k, seed_k, p_v, seed_v, s_q, s_k, s_v)
            da_q = torch.mm(d_hq.t(), x_dq)
            del x_dq
            da_k = torch.mm(d_hk.t(), x_dk)
            del x_dk
            da_v = torch.mm(d_hv.t(), x_dv)
            del x_dv
        else:
            if need_recomp_q:
                x_dq = _philox_dropout(x2d, p_q, seed_q, scale=s_q) if seed_q >= 0 else x2d
                da_q = torch.mm(d_hq.t(), x_dq)
                if seed_q >= 0:
                    del x_dq
            if need_recomp_k:
                x_dk = _philox_dropout(x2d, p_k, seed_k, scale=s_k) if seed_k >= 0 else x2d
                da_k = torch.mm(d_hk.t(), x_dk)
                if seed_k >= 0:
                    del x_dk
            if need_recomp_v:
                x_dv = _philox_dropout(x2d, p_v, seed_v, scale=s_v) if seed_v >= 0 else x2d
                da_v = torch.mm(d_hv.t(), x_dv)
                if seed_v >= 0:
                    del x_dv

        dx = None
        if needs_x:
            dx2d = torch.mm(dqkvg, w_packed)
            if d_hq is not None and d_hk is not None and d_hv is not None:
                if seed_q >= 0 or seed_k >= 0 or seed_v >= 0:
                    d_drop_q = torch.mm(d_hq, a_q)
                    d_drop_k = torch.mm(d_hk, a_k)
                    d_drop_v = torch.mm(d_hv, a_v)
                    _philox_triple_dropout_bwd_add_inplace(
                        dx2d,
                        d_drop_q,
                        p_q,
                        seed_q,
                        d_drop_k,
                        p_k,
                        seed_k,
                        d_drop_v,
                        p_v,
                        seed_v,
                        s_q,
                        s_k,
                        s_v,
                    )
                    del d_drop_q, d_drop_k, d_drop_v
                else:
                    dx2d.addmm_(d_hq, a_q, beta=1.0, alpha=1.0)
                    dx2d.addmm_(d_hk, a_k, beta=1.0, alpha=1.0)
                    dx2d.addmm_(d_hv, a_v, beta=1.0, alpha=1.0)
            else:
                for dh_b, a_b, p_b, seed_b, s_b in (
                    (d_hq, a_q, p_q, seed_q, s_q),
                    (d_hk, a_k, p_k, seed_k, s_k),
                    (d_hv, a_v, p_v, seed_v, s_v),
                ):
                    if dh_b is None:
                        continue
                    if seed_b >= 0:
                        d_drop = torch.mm(dh_b, a_b)
                        _philox_dropout_bwd_add_inplace(dx2d, d_drop, p_b, seed_b, scale=s_b)
                        del d_drop
                    else:
                        dx2d.addmm_(dh_b, a_b, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

        return (
            dx,
            None,
            da_q,
            db_q,
            None,
            None,
            None,
            da_k,
            db_k,
            None,
            None,
            None,
            da_v,
            db_v,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_packed_qkv_gate_lora(
    attn: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute ``(q, k, v, gate)`` in one packed base GEMM + 3 LoRA adapters, or return ``None``."""
    if not (_HAS_TRITON and fused_lora_enabled() and x.is_cuda and torch.is_grad_enabled() and not _is_dtensor(x)):
        return None
    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    gate_proj = getattr(attn, "gate_proj", None)
    if q_proj is None or k_proj is None or v_proj is None or gate_proj is None:
        return None
    if not isinstance(gate_proj, nn.Linear) or hasattr(gate_proj, "lora_A") or gate_proj.bias is not None:
        return None
    w_gate = gate_proj.weight
    if (
        w_gate.ndim != 2
        or not w_gate.is_cuda
        or w_gate.requires_grad
        or _is_dtensor(w_gate)
        or w_gate.is_meta
        or w_gate.dtype != x.dtype
        or w_gate.device != x.device
        or x.shape[-1] != w_gate.shape[1]
    ):
        return None

    q_info = _extract_single_lora(q_proj)
    k_info = _extract_single_lora(k_proj)
    v_info = _extract_single_lora(v_proj)
    if q_info is None or k_info is None or v_info is None:
        return None

    w_q, a_q, b_q, s_q, p_q, tr_q = q_info
    w_k, a_k, b_k, s_k, p_k, tr_k = k_info
    w_v, a_v, b_v, s_v, p_v, tr_v = v_info
    for w in (w_q, w_k, w_v):
        if w.dtype != x.dtype or w.device != x.device or w.shape[1] != x.shape[-1]:
            return None

    packed_res = _get_or_pack_weights(attn, "_halo_packed_qkv_gate", (w_q, w_k, w_v, w_gate))
    if packed_res is None:
        return None
    w_packed, offsets = packed_res
    return _FusedPackedQKVGateLoRAFn.apply(
        x,
        w_packed,
        a_q,
        b_q,
        s_q,
        p_q,
        tr_q,
        a_k,
        b_k,
        s_k,
        p_k,
        tr_k,
        a_v,
        b_v,
        s_v,
        p_v,
        tr_v,
        offsets[1],
        offsets[2],
        offsets[3],
        offsets[4],
    )


class _FusedSwiGLUDownLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        w_down: torch.Tensor,
        a_down: torch.Tensor,
        b_down: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = gate_up.shape
        two_inter = orig_shape[-1]
        inter = two_inter // 2
        n_out = w_down.shape[0]
        gu2d = gate_up.reshape(-1, two_inter)
        if gu2d.stride(1) != 1:
            gu2d = gu2d.contiguous()
        n_rows = gu2d.shape[0]

        seed = _next_philox_seed() if (training and dropout_p > 0.0) else -1
        saved_x_drop: torch.Tensor | None = None
        if n_rows == 0:
            y2d = torch.empty((0, n_out), device=gu2d.device, dtype=gu2d.dtype)
            h = torch.empty((0, a_down.shape[0]), device=gu2d.device, dtype=gu2d.dtype)
        elif seed >= 0:
            swiglu_out = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
            x_drop = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
            inv_keep_scaled = float(scaling) / (1.0 - float(dropout_p))
            _swiglu_packed_philox_fwd(
                gu2d,
                swiglu_out,
                x_drop,
                inter,
                n_rows,
                dropout_p,
                inv_keep_scaled,
                seed,
                write_y=True,
                write_xdrop=True,
            )
            fwd_stream = _get_lora_fwd_stream(gu2d.device, n_rows)
            if fwd_stream is not None:
                main_stream = torch.cuda.current_stream(gu2d.device)
                ready_evt, done_evt = _next_lora_stream_events(gu2d.device)
                ready_evt.record(main_stream)
                y2d = torch.mm(swiglu_out, w_down.t())
                del swiglu_out
                save_xdrop = _should_save_xdrop()
                with torch.cuda.stream(fwd_stream):
                    fwd_stream.wait_event(ready_evt)
                    x_drop.record_stream(fwd_stream)
                    a_down.record_stream(fwd_stream)
                    h = torch.mm(x_drop, a_down.t())
                    if save_xdrop:
                        saved_x_drop = x_drop
                        _COUNTS["xdrop_saved"] += 1
                    else:
                        del x_drop
                    done_evt.record(fwd_stream)
                main_stream.wait_event(done_evt)
                h.record_stream(main_stream)
                if saved_x_drop is not None:
                    saved_x_drop.record_stream(main_stream)
                y2d.addmm_(h, b_down.t(), beta=1.0, alpha=1.0)
                _COUNTS["fwd_stream_overlaps"] += 1
            else:
                y2d = torch.mm(swiglu_out, w_down.t())
                del swiglu_out
                h = torch.mm(x_drop, a_down.t())
                if _should_save_xdrop():
                    saved_x_drop = x_drop
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_drop
                y2d.addmm_(h, b_down.t(), beta=1.0, alpha=1.0)
        else:
            swiglu_out = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
            _swiglu_packed_philox_fwd(
                gu2d,
                swiglu_out,
                swiglu_out,
                inter,
                n_rows,
                0.0,
                1.0,
                0,
                write_y=True,
                write_xdrop=False,
            )
            fwd_stream = _get_lora_fwd_stream(gu2d.device, n_rows)
            if fwd_stream is not None:
                main_stream = torch.cuda.current_stream(gu2d.device)
                ready_evt, done_evt = _next_lora_stream_events(gu2d.device)
                ready_evt.record(main_stream)
                y2d = torch.mm(swiglu_out, w_down.t())
                with torch.cuda.stream(fwd_stream):
                    fwd_stream.wait_event(ready_evt)
                    swiglu_out.record_stream(fwd_stream)
                    a_down.record_stream(fwd_stream)
                    h = torch.mm(swiglu_out, a_down.t())
                    done_evt.record(fwd_stream)
                main_stream.wait_event(done_evt)
                del swiglu_out
                h.record_stream(main_stream)
                y2d.addmm_(h, b_down.t(), beta=1.0, alpha=scaling)
                _COUNTS["fwd_stream_overlaps"] += 1
            else:
                y2d = torch.mm(swiglu_out, w_down.t())
                h = torch.mm(swiglu_out, a_down.t())
                del swiglu_out
                y2d.addmm_(h, b_down.t(), beta=1.0, alpha=scaling)

        _COUNTS["swiglu_down_lora"] += 1
        ctx.save_for_backward(gu2d, w_down, a_down, b_down, h, saved_x_drop)
        ctx.meta = (orig_shape, inter, n_out, float(scaling), float(dropout_p), seed)
        return y2d.view(*orig_shape[:-1], n_out)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gu2d, w_down, a_down, b_down, h, saved_x_drop = ctx.saved_tensors
        orig_shape, inter, n_out, scaling, dropout_p, seed = ctx.meta
        dy2d = dy.reshape(-1, n_out)
        if dy2d.stride(1) != 1:
            dy2d = dy2d.contiguous()
        n_rows = gu2d.shape[0]

        needs_gu = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[2]
        needs_b = ctx.needs_input_grad[3]

        pre_scaled = seed >= 0
        wgrad_stream = (
            _get_lora_wgrad_stream(dy2d.device, n_rows) if (needs_gu and n_rows > 0 and (needs_a or needs_b)) else None
        )
        if wgrad_stream is not None:
            main_stream = torch.cuda.current_stream(dy2d.device)
            ready_evt, done_evt = _next_lora_stream_events(dy2d.device)
            ready_evt.record(main_stream)

            d_swiglu = torch.mm(dy2d, w_down)
            if d_swiglu.stride(1) != 1:
                d_swiglu = d_swiglu.contiguous()

            with torch.cuda.stream(wgrad_stream):
                wgrad_stream.wait_event(ready_evt)
                dy2d.record_stream(wgrad_stream)
                h.record_stream(wgrad_stream)
                b_down.record_stream(wgrad_stream)
                db = (torch.mm(dy2d.t(), h) if pre_scaled else torch.mm(dy2d.t(), h * scaling)) if needs_b else None
                dh = (
                    (torch.mm(dy2d, b_down) if pre_scaled else torch.mm(dy2d, b_down).mul_(scaling))
                    if (needs_gu or needs_a)
                    else None
                )
                da = None
                if needs_a:
                    if saved_x_drop is not None:
                        saved_x_drop.record_stream(wgrad_stream)
                        da = torch.mm(dh.t(), saved_x_drop)
                    elif seed >= 0:
                        gu2d.record_stream(wgrad_stream)
                        x_drop = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
                        inv_keep_scaled = float(scaling) / (1.0 - float(dropout_p))
                        _swiglu_packed_philox_fwd(
                            gu2d,
                            x_drop,
                            x_drop,
                            inter,
                            n_rows,
                            dropout_p,
                            inv_keep_scaled,
                            seed,
                            write_y=False,
                            write_xdrop=True,
                        )
                        da = torch.mm(dh.t(), x_drop)
                        del x_drop
                    else:
                        gu2d.record_stream(wgrad_stream)
                        swiglu_recomp = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
                        _swiglu_packed_philox_fwd(
                            gu2d,
                            swiglu_recomp,
                            swiglu_recomp,
                            inter,
                            n_rows,
                            0.0,
                            1.0,
                            0,
                            write_y=True,
                            write_xdrop=False,
                        )
                        da = torch.mm(dh.t(), swiglu_recomp)
                        del swiglu_recomp
                d_drop = None
                if seed >= 0 and dh is not None:
                    a_down.record_stream(wgrad_stream)
                    d_drop = torch.mm(dh, a_down)
                    if d_drop.stride(1) != 1:
                        d_drop = d_drop.contiguous()
                done_evt.record(wgrad_stream)

            main_stream.wait_event(done_evt)
            for t in (db, da):
                if t is not None:
                    t.record_stream(main_stream)
            if d_drop is not None:
                d_drop.record_stream(main_stream)
            elif dh is not None:
                dh.record_stream(main_stream)
            _COUNTS["wgrad_stream_overlaps"] += 1

            dgu2d = torch.empty((n_rows, 2 * inter), device=gu2d.device, dtype=gu2d.dtype)
            if seed >= 0:
                inv_keep_scaled = float(scaling) / (1.0 - float(dropout_p))
                _swiglu_packed_philox_bwd(
                    gu2d,
                    d_swiglu,
                    d_drop,
                    dgu2d,
                    inter,
                    n_rows,
                    dropout_p,
                    inv_keep_scaled,
                    seed,
                    has_drop=True,
                )
                del d_drop
            else:
                d_swiglu.addmm_(dh, a_down, beta=1.0, alpha=1.0)
                _swiglu_packed_philox_bwd(
                    gu2d,
                    d_swiglu,
                    d_swiglu,
                    dgu2d,
                    inter,
                    n_rows,
                    0.0,
                    1.0,
                    0,
                    has_drop=False,
                )
            del d_swiglu
            return dgu2d.view(orig_shape), None, da, db, None, None, None

        db = (torch.mm(dy2d.t(), h) if pre_scaled else torch.mm(dy2d.t(), h * scaling)) if needs_b else None
        dh = (
            (torch.mm(dy2d, b_down) if pre_scaled else torch.mm(dy2d, b_down).mul_(scaling))
            if (needs_gu or needs_a)
            else None
        )

        da = None
        if needs_a:
            if n_rows == 0:
                da = torch.zeros_like(a_down)
            elif saved_x_drop is not None:
                da = torch.mm(dh.t(), saved_x_drop)
            elif seed >= 0:
                x_drop = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
                inv_keep_scaled = float(scaling) / (1.0 - float(dropout_p))
                _swiglu_packed_philox_fwd(
                    gu2d,
                    x_drop,
                    x_drop,
                    inter,
                    n_rows,
                    dropout_p,
                    inv_keep_scaled,
                    seed,
                    write_y=False,
                    write_xdrop=True,
                )
                da = torch.mm(dh.t(), x_drop)
                del x_drop
            else:
                swiglu_recomp = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
                _swiglu_packed_philox_fwd(
                    gu2d,
                    swiglu_recomp,
                    swiglu_recomp,
                    inter,
                    n_rows,
                    0.0,
                    1.0,
                    0,
                    write_y=True,
                    write_xdrop=False,
                )
                da = torch.mm(dh.t(), swiglu_recomp)
                del swiglu_recomp

        dgu = None
        if needs_gu:
            if n_rows == 0:
                dgu = torch.empty(orig_shape, device=gu2d.device, dtype=gu2d.dtype)
            else:
                d_swiglu = torch.mm(dy2d, w_down)
                if d_swiglu.stride(1) != 1:
                    d_swiglu = d_swiglu.contiguous()
                dgu2d = torch.empty((n_rows, 2 * inter), device=gu2d.device, dtype=gu2d.dtype)
                if seed >= 0:
                    d_drop = torch.mm(dh, a_down)
                    if d_drop.stride(1) != 1:
                        d_drop = d_drop.contiguous()
                    inv_keep_scaled = float(scaling) / (1.0 - float(dropout_p))
                    _swiglu_packed_philox_bwd(
                        gu2d,
                        d_swiglu,
                        d_drop,
                        dgu2d,
                        inter,
                        n_rows,
                        dropout_p,
                        inv_keep_scaled,
                        seed,
                        has_drop=True,
                    )
                    del d_drop
                else:
                    d_swiglu.addmm_(dh, a_down, beta=1.0, alpha=1.0)
                    _swiglu_packed_philox_bwd(
                        gu2d,
                        d_swiglu,
                        d_swiglu,
                        dgu2d,
                        inter,
                        n_rows,
                        0.0,
                        1.0,
                        0,
                        has_drop=False,
                    )
                del d_swiglu
                dgu = dgu2d.view(orig_shape)

        return dgu, None, da, db, None, None, None


def fused_swiglu_down_lora(down_proj: nn.Module, gate_up: torch.Tensor) -> torch.Tensor | None:
    """Compute ``down_proj(silu(gate) * up)`` from packed ``gate_up`` without saving ``swiglu_out``, or return ``None``."""
    if not (
        _HAS_TRITON
        and fused_lora_enabled()
        and muse_glimmer_memopt_swiglu_enabled()
        and gate_up.is_cuda
        and torch.is_grad_enabled()
        and not _is_dtensor(gate_up)
        and gate_up.ndim >= 2
        and gate_up.shape[-1] > 0
        and gate_up.shape[-1] % 2 == 0
    ):
        return None
    inter = gate_up.shape[-1] // 2
    if inter % 4 != 0:
        return None
    extracted = _extract_single_lora(down_proj)
    if extracted is None:
        return None
    w, a, b, scaling, dropout_p, training = extracted
    if gate_up.dtype != w.dtype or gate_up.device != w.device or inter != w.shape[1]:
        return None
    return _FusedSwiGLUDownLoRAFn.apply(gate_up, w, a, b, scaling, dropout_p, training)
