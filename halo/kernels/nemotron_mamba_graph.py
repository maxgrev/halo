"""Per-layer static-pointer-verified CUDA Graphs for Nemotron-H fused Add+RMSNorm+Mamba-2.

Eliminates ~20+ Python/Triton/cuBLAS kernel-launch calls per Mamba-2 layer (x23 layers in forward and backward)
at ``<= 8192`` tokens in ``mode='full'`` while remaining 100% lossless BF16 and zero-stale-pointer safe under FSDP2:

- Every cached graph entry stores the exact ``data_ptr()`` of all 9 live layer weight tensors (plus shapes, dtypes,
  strides, epsilons, mixer geometry, and ``needs_input_grad`` mask).
- Every replay verifies ``weight_ptrs`` before invoking ``fwd_graph.replay()``. If any weight pointer changed (for
  example, if FSDP2 resharded without static all-gather buffer reuse), the entry is immediately invalidated and the
  call falls back cleanly to eager ``_FusedAddRMSNormMemOptMamba2``.
- Forward graphs keep per-layer saved activations alive on the entry (using a shared forward graph pool only for
  transient forward scratch); backward graphs run strictly sequentially across layers and copy gradients into shared
  I/O buffers before releasing all local tensors inside capture so all 23 backward graphs share a single scratch pool.
- Backward replays return cloned gradient tensors so ``grad_accum > 1`` and FSDP2 async ``reduce_scatter_tensor``
  (``record_stream``) never alias or overwrite graph-owned static buffers.
"""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag, env_non_negative_int
from halo.kernels.nemotron_mamba_memopt import (
    _bump_add_rmsnorm_mamba_memopt_hits,
    _mamba_memopt_full_backward_core,
    _mamba_memopt_full_forward_core,
)

try:
    from torch.distributed.tensor import DTensor as _DTensor
except Exception:  # pragma: no cover - older/minimal torch builds
    _DTensor = ()  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_STATS: dict[str, int] = {
    "hits": 0,
    "captures": 0,
    "warmup_skips": 0,
    "ineligible_skips": 0,
    "in_flight_skips": 0,
    "pointer_mismatches": 0,
    "shape_mismatches": 0,
    "capture_failures": 0,
    "disabled_mixers": 0,
}

_MIXER_STATES: dict[int, _MixerGraphState] = {}
_FWD_POOLS: dict[int, Any] = {}
_BWD_POOLS: dict[int, Any] = {}
_CAPTURE_STREAMS: dict[int, torch.cuda.Stream] = {}
_SHARED_FWD_INS: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
_SHARED_BWD_IOS: dict[tuple[Any, ...], _SharedBwdIO] = {}
_WARNED_CAPTURE_FAILURE = False


def nemotron_mamba_cuda_graph_enabled() -> bool:
    """Gate per-layer CUDA graphs for Nemotron-H Mamba-2 ``mode='full'``."""
    return env_flag("HALO_NEMOTRON_MAMBA_CUDA_GRAPH", False)


def nemotron_mamba_graph_max_tokens() -> int:
    """Maximum ``B * S`` token count eligible for per-layer Mamba-2 CUDA graphs."""
    return env_non_negative_int("HALO_NEMOTRON_MAMBA_GRAPH_MAX_TOKENS", 8192)


def nemotron_mamba_graph_warmup_calls() -> int:
    """Number of eager warmup calls per mixer+key before capturing CUDA graphs."""
    return env_non_negative_int("HALO_NEMOTRON_MAMBA_GRAPH_WARMUP", 2)


def nemotron_mamba_graph_max_rebuilds() -> int:
    """Maximum invalidations per mixer before permanently falling back to eager (prevents thrashing)."""
    return env_non_negative_int("HALO_NEMOTRON_MAMBA_GRAPH_MAX_REBUILDS", 2)


def get_nemotron_mamba_graph_stats() -> dict[str, int]:
    """Return a snapshot of Mamba-2 CUDA graph hit/miss/capture/invalidation counters."""
    return dict(_STATS)


def reset_nemotron_mamba_graph_stats() -> None:
    """Zero all Mamba-2 CUDA graph counters (leaves cached graphs intact)."""
    for key in _STATS:
        _STATS[key] = 0


def clear_nemotron_mamba_graphs() -> None:
    """Release all cached Mamba-2 CUDA graphs, pools, streams, and shared static buffers."""
    global _WARNED_CAPTURE_FAILURE
    _MIXER_STATES.clear()
    _SHARED_FWD_INS.clear()
    _SHARED_BWD_IOS.clear()
    _FWD_POOLS.clear()
    _BWD_POOLS.clear()
    _CAPTURE_STREAMS.clear()
    _WARNED_CAPTURE_FAILURE = False


class _InFlightToken:
    """Plain Python sentinel held on autograd ``ctx`` so weakref tracks live un-backpropagated forwards."""


@dataclass
class _SharedBwdIO:
    grad_upd: torch.Tensor | None
    grad_delta: torch.Tensor
    out_grads: tuple[torch.Tensor | None, ...]


@dataclass
class _MambaGraphEntry:
    shape_key: tuple[Any, ...]
    weight_ptrs: tuple[int, ...]
    has_prev_res: bool
    static_prev_res: torch.Tensor | None
    static_hs: torch.Tensor
    static_out_res: torch.Tensor | None
    static_out_delta: torch.Tensor
    static_saved: tuple[torch.Tensor | None, ...]
    shared_bwd_io: _SharedBwdIO
    fwd_graph: Any
    bwd_graph: Any
    active_token_ref: weakref.ref[_InFlightToken] | None = None

    @property
    def full_key(self) -> tuple[tuple[Any, ...], tuple[int, ...]]:
        return (self.shape_key, self.weight_ptrs)

    def is_in_flight(self) -> bool:
        return self.active_token_ref is not None and self.active_token_ref() is not None


@dataclass
class _MixerGraphState:
    mixer_ref: weakref.ref[nn.Module]
    warmup_key: tuple[Any, ...] | None = None
    warmup_seen: int = 0
    entry: _MambaGraphEntry | None = None
    rebuilds: int = 0
    disabled: bool = False


def _is_plain_cuda_tensor(t: torch.Tensor | None, *, require_contiguous: bool = False) -> bool:
    if t is None:
        return True
    if not isinstance(t, torch.Tensor):
        return False
    if _DTensor and isinstance(t, _DTensor):
        return False
    if not t.is_cuda:
        return False
    if require_contiguous and not t.is_contiguous():
        return False
    return True


def _build_keys(
    mixer: nn.Module,
    prev_residual: torch.Tensor | None,
    hidden_states: torch.Tensor,
    block_norm_eps: float,
    weight_tensors: tuple[torch.Tensor | None, ...],
    needs_input_grad: tuple[bool, ...],
) -> tuple[tuple[Any, ...], tuple[int, ...]]:
    """Build ``(shape_key, weight_ptrs)`` uniquely identifying geometry, dtypes, flags, and live weight pointers."""
    weight_ptrs = tuple(t.data_ptr() if t is not None else 0 for t in weight_tensors)
    weight_meta = tuple(
        (tuple(t.shape), t.dtype, tuple(t.stride())) if t is not None else None for t in weight_tensors
    )
    n_heads = int(mixer.num_heads)
    head_dim = int(mixer.head_dim)
    d_inner = n_heads * head_dim
    n_groups = int(mixer.n_groups)
    d_state = int(mixer.ssm_state_size)
    group_size = int(mixer.norm.group_size)
    norm_eps = float(mixer.norm.variance_epsilon)
    dt_limit = tuple(float(v) for v in mixer.time_step_limit)
    chunk_size = int(getattr(mixer, "chunk_size", 0) or 0)
    shape_key = (
        tuple(hidden_states.shape),
        hidden_states.dtype,
        hidden_states.device,
        prev_residual is not None,
        prev_residual.dtype if prev_residual is not None else None,
        float(block_norm_eps),
        d_inner,
        n_groups,
        d_state,
        n_heads,
        head_dim,
        chunk_size,
        group_size,
        norm_eps,
        dt_limit,
        needs_input_grad,
        weight_meta,
    )
    return shape_key, weight_ptrs


def _get_device_pools_and_stream(dev_idx: int) -> tuple[Any, Any, torch.cuda.Stream]:
    fwd_pool = _FWD_POOLS.get(dev_idx)
    if fwd_pool is None:
        fwd_pool = torch.cuda.graph_pool_handle()
        _FWD_POOLS[dev_idx] = fwd_pool
    bwd_pool = _BWD_POOLS.get(dev_idx)
    if bwd_pool is None:
        bwd_pool = torch.cuda.graph_pool_handle()
        _BWD_POOLS[dev_idx] = bwd_pool
    stream = _CAPTURE_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx)
        _CAPTURE_STREAMS[dev_idx] = stream
    return fwd_pool, bwd_pool, stream


def _get_shared_fwd_in(
    prev_residual: torch.Tensor,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (
        hidden_states.device,
        tuple(hidden_states.shape),
        prev_residual.dtype,
        hidden_states.dtype,
    )
    bufs = _SHARED_FWD_INS.get(key)
    if bufs is None:
        bufs = (
            torch.empty(prev_residual.shape, device=prev_residual.device, dtype=prev_residual.dtype),
            torch.empty(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype),
        )
        _SHARED_FWD_INS[key] = bufs
    return bufs


def _get_shared_bwd_io(
    shape_key: tuple[Any, ...],
    *,
    has_prev_res: bool,
    res_dtype: torch.dtype | None,
    hs_shape: tuple[int, ...],
    hs_dtype: torch.dtype,
    device: torch.device,
    weight_tensors: tuple[torch.Tensor | None, ...],
    needs_input_grad: tuple[bool, ...],
) -> _SharedBwdIO:
    io = _SHARED_BWD_IOS.get(shape_key)
    if io is not None:
        return io

    out_dtype = torch.promote_types(res_dtype, hs_dtype) if (has_prev_res and res_dtype is not None) else hs_dtype
    grad_upd = torch.zeros(hs_shape, device=device, dtype=out_dtype) if has_prev_res else None
    grad_delta = torch.zeros(hs_shape, device=device, dtype=hs_dtype)

    out_grads: list[torch.Tensor | None] = [None] * 11
    need_prev_res = has_prev_res and needs_input_grad[0]
    need_delta_in = needs_input_grad[1]
    if has_prev_res and need_prev_res and need_delta_in and res_dtype == hs_dtype:
        shared_res_grad = torch.empty(hs_shape, device=device, dtype=hs_dtype)
        out_grads[0] = shared_res_grad
        out_grads[1] = shared_res_grad
    else:
        if need_prev_res and res_dtype is not None:
            out_grads[0] = torch.empty(hs_shape, device=device, dtype=res_dtype)
        if need_delta_in:
            out_grads[1] = torch.empty(hs_shape, device=device, dtype=hs_dtype)

    for w_idx, w in enumerate(weight_tensors):
        grad_idx = 2 + w_idx
        if w is not None and needs_input_grad[grad_idx]:
            out_grads[grad_idx] = torch.empty(w.shape, device=w.device, dtype=w.dtype)

    io = _SharedBwdIO(grad_upd=grad_upd, grad_delta=grad_delta, out_grads=tuple(out_grads))
    _SHARED_BWD_IOS[shape_key] = io
    return io


def _capture_mamba_graphs(
    mixer: nn.Module,
    prev_residual: torch.Tensor | None,
    hidden_states: torch.Tensor,
    block_norm_eps: float,
    weight_tensors: tuple[torch.Tensor | None, ...],
    needs_input_grad: tuple[bool, ...],
    shape_key: tuple[Any, ...],
    weight_ptrs: tuple[int, ...],
) -> _MambaGraphEntry:
    """Warm up and capture ``(fwd_graph, bwd_graph)`` for ``mixer`` on a dedicated side stream."""
    block_norm_w, w_in, conv_w, conv_b, a_log, d_param, dt_bias, norm_w, w_out = weight_tensors
    assert block_norm_w is not None and w_in is not None and conv_w is not None
    assert a_log is not None and d_param is not None and norm_w is not None and w_out is not None

    has_prev_res = prev_residual is not None
    dev = hidden_states.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    fwd_pool, bwd_pool, capture_stream = _get_device_pools_and_stream(dev_idx)

    heads = int(mixer.num_heads)
    head_dim = int(mixer.head_dim)
    groups = int(mixer.n_groups)
    state_size = int(mixer.ssm_state_size)
    group_size = int(mixer.norm.group_size)
    norm_eps = float(mixer.norm.variance_epsilon)
    dt_limit = mixer.time_step_limit
    conv_w_shape = conv_w.shape
    orig_dtypes = (
        prev_residual.dtype if has_prev_res else None,
        hidden_states.dtype,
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

    if has_prev_res:
        assert prev_residual is not None
        static_prev_res, static_hs = _get_shared_fwd_in(prev_residual, hidden_states)
    else:
        # When prev_residual is None, upd2d aliases static_hs so Layer 0 owns its static_hs buffer.
        static_prev_res = None
        static_hs = torch.empty(hidden_states.shape, device=dev, dtype=hidden_states.dtype)

    shared_bwd_io = _get_shared_bwd_io(
        shape_key,
        has_prev_res=has_prev_res,
        res_dtype=prev_residual.dtype if has_prev_res else None,
        hs_shape=tuple(hidden_states.shape),
        hs_dtype=hidden_states.dtype,
        device=dev,
        weight_tensors=weight_tensors,
        needs_input_grad=needs_input_grad,
    )

    cur_stream = torch.cuda.current_stream(dev_idx)
    capture_stream.wait_stream(cur_stream)
    try:
        with torch.no_grad(), torch.cuda.stream(capture_stream):
            static_hs.copy_(hidden_states)
            if static_prev_res is not None and prev_residual is not None:
                static_prev_res.copy_(prev_residual)
            if shared_bwd_io.grad_upd is not None:
                shared_bwd_io.grad_upd.zero_()
            shared_bwd_io.grad_delta.zero_()

            # Warmup 1 full fwd+bwd on capture_stream so PyTorch's caching allocator, cuBLAS, Triton, and
            # causal_conv1d initialize all internal workspaces on capture_stream before cudaStreamBeginCapture.
            w_res, w_delta, w_saved, w_contig, _w_seq, w_meta = _mamba_memopt_full_forward_core(
                static_prev_res,
                static_hs,
                block_norm_w,
                w_in,
                conv_w,
                conv_b,
                a_log,
                d_param,
                dt_bias,
                norm_w,
                w_out,
                None,
                block_norm_eps,
                heads,
                head_dim,
                groups,
                state_size,
                group_size,
                norm_eps,
                dt_limit,
            )
            w_orig_shape, w_save_states, w_cast_free, w_use_bf16_dot = w_meta
            w_grads = _mamba_memopt_full_backward_core(
                shared_bwd_io.grad_upd,
                shared_bwd_io.grad_delta,
                w_saved,
                w_contig,
                None,
                orig_shape=w_orig_shape,
                has_prev_res=has_prev_res,
                has_saved_states=w_save_states,
                cast_free=w_cast_free,
                use_bf16_dot=w_use_bf16_dot,
                heads=heads,
                head_dim=head_dim,
                groups=groups,
                state_size=state_size,
                group_size=group_size,
                dt_limit=dt_limit,
                conv_w_shape=conv_w_shape,
                orig_dtypes=orig_dtypes,
                needs_input_grad=needs_input_grad,
            )
            del w_res, w_delta, w_saved, w_contig, w_grads

            # Capture forward graph: saved activations and outputs stay referenced on the entry so they remain
            # pinned in fwd_pool for this layer, while transient scratch inside fwd_pool is shared across layers.
            fwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(fwd_graph, pool=fwd_pool, stream=capture_stream):
                static_out_res, static_out_delta, static_saved, contig_weights, _seq_c, meta = (
                    _mamba_memopt_full_forward_core(
                        static_prev_res,
                        static_hs,
                        block_norm_w,
                        w_in,
                        conv_w,
                        conv_b,
                        a_log,
                        d_param,
                        dt_bias,
                        norm_w,
                        w_out,
                        None,
                        block_norm_eps,
                        heads,
                        head_dim,
                        groups,
                        state_size,
                        group_size,
                        norm_eps,
                        dt_limit,
                    )
                )
            orig_shape, save_states, cast_free, use_bf16_dot = meta

            # Capture backward graph: copy final grads into shared_bwd_io.out_grads and drop all local tensors
            # BEFORE exiting capture so every layer's backward graph reuses the exact same bwd_pool memory.
            bwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bwd_graph, pool=bwd_pool, stream=capture_stream):
                bwd_grads = _mamba_memopt_full_backward_core(
                    shared_bwd_io.grad_upd,
                    shared_bwd_io.grad_delta,
                    static_saved,
                    contig_weights,
                    None,
                    orig_shape=orig_shape,
                    has_prev_res=has_prev_res,
                    has_saved_states=save_states,
                    cast_free=cast_free,
                    use_bf16_dot=use_bf16_dot,
                    heads=heads,
                    head_dim=head_dim,
                    groups=groups,
                    state_size=state_size,
                    group_size=group_size,
                    dt_limit=dt_limit,
                    conv_w_shape=conv_w_shape,
                    orig_dtypes=orig_dtypes,
                    needs_input_grad=needs_input_grad,
                )
                for idx, (g, dst) in enumerate(zip(bwd_grads, shared_bwd_io.out_grads, strict=True)):
                    if dst is None or g is None:
                        continue
                    if idx == 1 and dst is shared_bwd_io.out_grads[0]:
                        continue
                    dst.copy_(g)
                del bwd_grads
    finally:
        cur_stream.wait_stream(capture_stream)

    return _MambaGraphEntry(
        shape_key=shape_key,
        weight_ptrs=weight_ptrs,
        has_prev_res=has_prev_res,
        static_prev_res=static_prev_res,
        static_hs=static_hs,
        static_out_res=static_out_res,
        static_out_delta=static_out_delta,
        static_saved=static_saved,
        shared_bwd_io=shared_bwd_io,
        fwd_graph=fwd_graph,
        bwd_graph=bwd_graph,
    )


class _GraphedAddRMSNormMemOptMamba2(torch.autograd.Function):
    """Lightweight autograd wrapper replaying a layer's pointer-verified forward and backward CUDA graphs."""

    @staticmethod
    def forward(
        ctx,
        prev_residual: torch.Tensor | None,
        hidden_states: torch.Tensor,
        block_norm_w: torch.Tensor,
        w_in: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        a_log: torch.Tensor,
        d_param: torch.Tensor,
        dt_bias: torch.Tensor | None,
        norm_w: torch.Tensor,
        w_out: torch.Tensor,
        entry: _MambaGraphEntry,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        entry.static_hs.copy_(hidden_states)
        if entry.has_prev_res and entry.static_prev_res is not None and prev_residual is not None:
            entry.static_prev_res.copy_(prev_residual)
        entry.fwd_graph.replay()

        token = _InFlightToken()
        ctx._entry = entry
        ctx._in_flight_token = token
        entry.active_token_ref = weakref.ref(token)

        _bump_add_rmsnorm_mamba_memopt_hits("full", has_prev_res=entry.has_prev_res)
        res_out = entry.static_out_res.detach() if (entry.has_prev_res and entry.static_out_res is not None) else None
        return res_out, entry.static_out_delta.detach()

    @staticmethod
    def backward(ctx, grad_upd: torch.Tensor | None, grad_delta: torch.Tensor | None):
        entry: _MambaGraphEntry = ctx._entry
        io = entry.shared_bwd_io
        if io.grad_upd is not None:
            if grad_upd is not None:
                io.grad_upd.copy_(grad_upd)
            else:
                io.grad_upd.zero_()
        if grad_delta is not None:
            io.grad_delta.copy_(grad_delta)
        else:
            io.grad_delta.zero_()

        entry.bwd_graph.replay()

        # Clone out of shared_bwd_io so grad_accum > 1 and FSDP2 async reduce_scatter never alias static buffers.
        out: list[torch.Tensor | None] = [None] * 11
        for idx, buf in enumerate(io.out_grads):
            if buf is None:
                continue
            if idx == 1 and buf is io.out_grads[0]:
                out[1] = out[0]
            else:
                out[idx] = buf.clone()

        entry.active_token_ref = None
        ctx._in_flight_token = None
        return (*out, None)


def maybe_run_graphed_add_rmsnorm_mamba_memopt(
    mixer: nn.Module,
    prev_residual: torch.Tensor | None,
    hidden_states: torch.Tensor,
    block_norm_w: torch.Tensor,
    block_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Try to run fused Add+RMSNorm+Mamba-2 via per-layer static-pointer-verified CUDA graphs.

    Returns ``(residual, delta)`` on a graph hit (including immediately after capture on call ``warmup + 1``), or
    ``None`` when the caller should fall back to eager ``_FusedAddRMSNormMemOptMamba2``.
    """
    global _WARNED_CAPTURE_FAILURE

    if (
        not nemotron_mamba_cuda_graph_enabled()
        or not torch.is_grad_enabled()
        or hidden_states.ndim != 3
        or not _is_plain_cuda_tensor(hidden_states)
        or not _is_plain_cuda_tensor(prev_residual)
    ):
        _STATS["ineligible_skips"] += 1
        return None

    n_tokens = int(hidden_states.shape[0] * hidden_states.shape[1])
    if n_tokens <= 0 or n_tokens > nemotron_mamba_graph_max_tokens():
        _STATS["ineligible_skips"] += 1
        return None

    if prev_residual is not None and prev_residual.shape != hidden_states.shape:
        _STATS["ineligible_skips"] += 1
        return None

    if torch.cuda.is_current_stream_capturing():
        _STATS["ineligible_skips"] += 1
        return None

    weight_tensors: tuple[torch.Tensor | None, ...] = (
        block_norm_w,
        mixer.in_proj.weight,
        mixer.conv1d.weight,
        mixer.conv1d.bias,
        mixer.A_log,
        mixer.D,
        mixer.dt_bias,
        mixer.norm.weight,
        mixer.out_proj.weight,
    )
    if not all(_is_plain_cuda_tensor(w, require_contiguous=True) for w in weight_tensors):
        _STATS["ineligible_skips"] += 1
        return None

    conv_w = weight_tensors[2]
    if conv_w is None or conv_w.ndim != 3 or conv_w.shape[1] != 1:
        _STATS["ineligible_skips"] += 1
        return None

    all_inputs: tuple[torch.Tensor | None, ...] = (prev_residual, hidden_states, *weight_tensors)
    needs_input_grad = tuple(t is not None and bool(t.requires_grad) for t in all_inputs)
    if not any(needs_input_grad):
        _STATS["ineligible_skips"] += 1
        return None

    shape_key, weight_ptrs = _build_keys(
        mixer, prev_residual, hidden_states, block_norm_eps, weight_tensors, needs_input_grad
    )
    full_key = (shape_key, weight_ptrs)

    mixer_id = id(mixer)
    state = _MIXER_STATES.get(mixer_id)
    if state is None or state.mixer_ref() is not mixer:
        state = _MixerGraphState(mixer_ref=weakref.ref(mixer))
        _MIXER_STATES[mixer_id] = state

    if state.disabled:
        return None

    entry = state.entry
    if entry is not None:
        if entry.full_key == full_key:
            if entry.is_in_flight():
                _STATS["in_flight_skips"] += 1
                return None
            _STATS["hits"] += 1
            res_out, delta_out = _GraphedAddRMSNormMemOptMamba2.apply(
                prev_residual,
                hidden_states,
                *weight_tensors,
                entry,
            )
            return (hidden_states if prev_residual is None else res_out), delta_out

        # Key mismatch: invalidate immediately so stale pointers can never be replayed.
        if entry.shape_key == shape_key:
            _STATS["pointer_mismatches"] += 1
        else:
            _STATS["shape_mismatches"] += 1
        state.entry = None
        state.rebuilds += 1
        if state.rebuilds > nemotron_mamba_graph_max_rebuilds():
            state.disabled = True
            _STATS["disabled_mixers"] += 1
        else:
            state.warmup_key = full_key
            state.warmup_seen = 1
        return None

    # No captured entry yet: run warmup_calls eager steps on this exact (shape_key, weight_ptrs) first.
    warmup_target = nemotron_mamba_graph_warmup_calls()
    if state.warmup_key != full_key:
        state.warmup_key = full_key
        state.warmup_seen = 1
    else:
        state.warmup_seen += 1

    if state.warmup_seen <= warmup_target:
        _STATS["warmup_skips"] += 1
        return None

    try:
        captured = _capture_mamba_graphs(
            mixer,
            prev_residual,
            hidden_states,
            block_norm_eps,
            weight_tensors,
            needs_input_grad,
            shape_key,
            weight_ptrs,
        )
    except Exception as exc:
        _STATS["capture_failures"] += 1
        _STATS["disabled_mixers"] += 1
        state.entry = None
        state.disabled = True
        if not _WARNED_CAPTURE_FAILURE:
            _WARNED_CAPTURE_FAILURE = True
            logger.warning(
                "Nemotron-H Mamba-2 CUDA graph capture failed (%s); falling back to eager memopt.",
                exc,
            )
        return None

    state.entry = captured
    _STATS["captures"] += 1
    _STATS["hits"] += 1
    res_out, delta_out = _GraphedAddRMSNormMemOptMamba2.apply(
        prev_residual,
        hidden_states,
        *weight_tensors,
        captured,
    )
    return (hidden_states if prev_residual is None else res_out), delta_out
