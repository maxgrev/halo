"""Fused LoRA linear kernels with stateless Philox dropout and zero-extra-HBM packed QKV+Gate / Gate+Up GEMMs.

Eliminates per-projection PEFT autograd overhead and saved ``dropout(x)`` / boolean mask activation buffers while
preserving exact ``Bernoulli(1 - p) / (1 - p)`` LoRA dropout semantics (e.g. ``lora_dropout=0.05``) in pure BF16/FP16:

1. Stateless Triton Philox dropout (`tl.rand`) seeded from CPU RNG (`_next_philox_seed`, zero CUDA sync, compatible
   with `torch.utils.checkpoint(..., preserve_rng_state=True)`) recomputes dropout masks on the fly in backward and
   fuses `dx += drop_bwd(d_drop)` for 1, 2, or 3 parallel LoRA branches in a single Triton launch.
2. Zero-extra-HBM lazy weight packing (`_get_or_pack_weights`) concatenates frozen base weights into one contiguous
   buffer and re-binds each base parameter's `.data` to its contiguous dim-0 slice, turning 2 MLP GEMMs (`gate_proj`,
   `up_proj`) into 1 packed GEMM and 4 attention GEMMs (`q_proj`, `k_proj`, `v_proj`, `gate_proj`) into 1 packed GEMM
   in both forward and backward.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.env import env_flag, env_int

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_BLOCK_SIZE = 1024
_QUARTER = _BLOCK_SIZE // 4
_BLOCKS_PER_PROGRAM = 4
_ELEMS_PER_PROGRAM = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
_NUM_WARPS = 8  # 256 threads = 1 thread per Philox4x32 lane of 4 BF16 elements (matches AdamWBF16 3.8 TB/s layout)
_SWIGLU_BLOCK = 512  # Divides 19968 (= 39 * 512) cleanly with zero tail waste
_SWIGLU_QUARTER = _SWIGLU_BLOCK // 4
_SWIGLU_ROWS_PER_PROGRAM = 8
_SWIGLU_NUM_WARPS = 4  # 128 threads = 1 thread per Philox4x32 lane of 4 BF16 elements
_PHILOX_ROUNDS = 7
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def _prob_to_u32(p: float) -> int:
    """Convert dropout probability ``p`` to an unsigned 32-bit Philox threshold (passed as int64)."""
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return 0xFFFFFFFF
    return min(0xFFFFFFFF, max(0, int(p * 4294967296.0)))

_COUNTS: dict[str, int] = {
    "single_linear": 0,
    "packed_gate_up": 0,
    "packed_qkv_gate": 0,
    "fused_lora_matmul": 0,
    "xdrop_saved": 0,
    "swiglu_down_lora": 0,
    "wgrad_stream_overlaps": 0,
    "fwd_stream_overlaps": 0,
}

_LORA_SAVE_XDROP_ACTIVE: bool = False
_LORA_WGRAD_STREAMS: dict[int, torch.cuda.Stream] = {}
_LORA_STREAM_EVENTS: dict[int, tuple[list[tuple[torch.cuda.Event, torch.cuda.Event]], int]] = {}
_LORA_EVENT_RING_SIZE = 8


def fused_lora_wgrad_stream_enabled() -> bool:
    """Dynamic toggle for overlapping LoRA ``dA``/``dB``/``d_drop`` backward GEMMs on a dedicated side stream."""
    return env_flag("HALO_FUSED_LORA_WGRAD_STREAM", True)


def fused_lora_fwd_stream_enabled() -> bool:
    """Dynamic toggle for overlapping LoRA forward dropout + ``A`` GEMM behind frozen base GEMMs."""
    return env_flag("HALO_FUSED_LORA_FWD_STREAM", True)


def _lora_wgrad_stream_min_m() -> int:
    """Minimum token rows ``m`` required to arm dual-stream LoRA overlap (default 2048 to avoid 1k launch overhead)."""
    return max(1, env_int("HALO_FUSED_LORA_WGRAD_STREAM_MIN_M", 2048))


def _lora_wgrad_stream_max_m() -> int:
    """Maximum token rows ``m`` for dual-stream LoRA overlap (default 4096 to avoid 2-stream HBM fragmentation at 8k+; 0 disables)."""
    return max(0, env_int("HALO_FUSED_LORA_WGRAD_STREAM_MAX_M", 4096))


def _get_or_create_lora_side_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _LORA_WGRAD_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _LORA_WGRAD_STREAMS[idx] = stream
    return stream


def _next_lora_stream_events(device: torch.device) -> tuple[torch.cuda.Event, torch.cuda.Event]:
    """Return a pre-allocated reusable ``(ready_evt, done_evt)`` pair from a per-device ring of 8."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _LORA_STREAM_EVENTS.get(idx)
    if entry is None:
        ring = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(_LORA_EVENT_RING_SIZE)]
        _LORA_STREAM_EVENTS[idx] = (ring, 1)
        return ring[0]
    ring, cursor = entry
    pair = ring[cursor]
    _LORA_STREAM_EVENTS[idx] = (ring, (cursor + 1) & (_LORA_EVENT_RING_SIZE - 1))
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


def fused_lora_enabled() -> bool:
    """Dynamic toggle so in-process A/B benchmarks can disable fused LoRA without reloading."""
    return env_flag("HALO_FUSED_LORA", True)


def fused_lora_matmul_enabled() -> bool:
    """Dynamic toggle for zero-``x_drop`` / zero-``d_drop`` fused Triton Philox-LoRA matmul kernels."""
    return env_flag("HALO_FUSED_LORA_MATMUL", False)


def fused_lora_kconcat_enabled() -> bool:
    """Dynamic toggle for LoRA-B K-concatenation ``[x, h] @ [W, B]^T`` (default True; ``=0`` kill-switch)."""
    return env_flag("HALO_FUSED_LORA_KCONCAT", True)


def _is_fused_lora_device_ok(tensor: torch.Tensor) -> bool:
    """Device gate for fused LoRA entrypoints (CUDA in production; monkeypatchable for CPU unit tests)."""
    return bool(tensor.is_cuda)


def _cpu_philox_keep_mask(numel: int, p: float, seed: int) -> torch.Tensor:
    """Deterministic CPU Bernoulli(1 - p) mask keyed by ``seed`` so forward and backward masks match bit-for-bit."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    return torch.rand(numel, generator=gen, dtype=torch.float32) >= float(p)


def muse_glimmer_memopt_swiglu_enabled() -> bool:
    """Dynamic toggle for fused MemOpt SwiGLU + ``down_proj`` LoRA (drops saved ``swiglu_out``)."""
    return env_flag("HALO_MUSE_GLIMMER_MEMOPT_SWIGLU", True)


def set_lora_save_xdrop_active(enabled: bool) -> None:
    """Arm or disarm forward ``x_drop`` caching for the current step (controlled by Layer 0's HBM budget)."""
    global _LORA_SAVE_XDROP_ACTIVE
    _LORA_SAVE_XDROP_ACTIVE = bool(enabled)


def lora_save_xdrop_active() -> bool:
    """True when forward ``x_drop`` saving is armed and ``HALO_FUSED_LORA_SAVE_XDROP`` is enabled."""
    return _LORA_SAVE_XDROP_ACTIVE and env_flag("HALO_FUSED_LORA_SAVE_XDROP", True)


def _should_save_xdrop() -> bool:
    """Save ``x_drop`` only during forward when armed and outside autograd backward / checkpoint recompute."""
    return lora_save_xdrop_active() and torch._C._current_graph_task_id() == -1


def fused_lora_no_cat_bwd_enabled() -> bool:
    """Opt-in toggle for slice-wise ``addmm_`` in packed QKV+Gate backward (default False: 1 packed GEMM + cat is
    ~0.085 ms/layer faster on H200 than 4 separate slice GEMMs)."""
    return env_flag("HALO_FUSED_LORA_NO_CAT_BWD", False)


def _philox_2d_counter_lane(row: int, col: int, k: int) -> tuple[int, int]:
    """Map ``(row, col)`` in an ``[M, K]`` tensor (``K % 4 == 0``) to ``(philox_counter, sub_lane)``.

    Matches both the Wave 2 1D ``_philox_keep_4x`` layout and the Wave 3 2D ``_philox_keep_tile_2d`` layout.
    """
    return row * (k // 4) + (col // 4), col % 4


def _branch_fused_params(scaling: float, p: float, seed: int) -> tuple[bool, int, float, int]:
    """Return ``(has_drop, thresh_u32_i64, eff_scale, seed_i32)`` for fused Philox-LoRA kernels."""
    if seed >= 0 and p > 0.0:
        return True, _prob_to_u32(p), float(scaling) / (1.0 - float(p)), int(seed)
    return False, 0, float(scaling), 0


def _as_mm_2d(t: torch.Tensor | None, m: int, cols: int) -> torch.Tensor | None:
    """Reshape a gradient tensor to a 2D ``[m, cols]`` view safe for cuBLAS ``mm`` / ``addmm_``."""
    if t is None:
        return None
    t2d = t.reshape(m, cols)
    if t2d.stride(1) != 1:
        t2d = t2d.contiguous()
    return t2d


def _qkvg_base_dx_no_cat(
    m: int,
    k: int,
    w_packed: torch.Tensor,
    dq2d: torch.Tensor | None,
    dk2d: torch.Tensor | None,
    dv2d: torch.Tensor | None,
    dg2d: torch.Tensor | None,
    o1: int,
    o2: int,
    o3: int,
    o4: int,
) -> torch.Tensor:
    """Compute ``dq @ W_q + dk @ W_k + dv @ W_v + dg @ W_g`` directly from contiguous weight slices without ``cat``."""
    dx2d: torch.Tensor | None = None
    for grad_slice, start, end in (
        (dq2d, 0, o1),
        (dk2d, o1, o2),
        (dv2d, o2, o3),
        (dg2d, o3, o4),
    ):
        if grad_slice is None:
            continue
        w_slice = w_packed[start:end]
        if dx2d is None:
            dx2d = torch.mm(grad_slice, w_slice)
        else:
            dx2d.addmm_(grad_slice, w_slice, beta=1.0, alpha=1.0)
    if dx2d is None:
        dx2d = torch.zeros((m, k), device=w_packed.device, dtype=w_packed.dtype)
    return dx2d


def _can_use_fused_lora_matmul(x2d: torch.Tensor, a_tensors: tuple[torch.Tensor, ...]) -> bool:
    """Eligibility check for zero-``x_drop`` / zero-``d_drop`` fused Triton Philox-LoRA Tensor-Core kernels."""
    if not (_HAS_TRITON and fused_lora_matmul_enabled() and x2d.is_cuda and x2d.is_contiguous()):
        return False
    if x2d.dtype not in _SUPPORTED_DTYPES or x2d.ndim != 2:
        return False
    m, k = x2d.shape
    if m <= 0 or k <= 0 or (k & 3) != 0:
        return False
    for a in a_tensors:
        if (
            a.ndim != 2
            or not a.is_cuda
            or a.dtype != x2d.dtype
            or a.device != x2d.device
            or a.shape[1] != k
            or a.shape[0] <= 0
            or a.shape[0] > 128
        ):
            return False
    return True


def get_fused_lora_counts() -> dict[str, int]:
    """Snapshot of CUDA fused-LoRA forward hit counters."""
    return dict(_COUNTS)


def reset_fused_lora_counts() -> None:
    """Zero all fused-LoRA hit counters."""
    for key in _COUNTS:
        _COUNTS[key] = 0


def _next_philox_seed() -> int:
    """Draw a 31-bit Philox seed from CPU RNG (zero CUDA sync, respects `torch.manual_seed` & checkpoint RNG)."""
    return int(torch.randint(0, 0x7FFFFFFF, (), device="cpu"))


if _HAS_TRITON:
    @triton.jit
    def _philox_keep_4x(seed, counter, thresh_u32, QUARTER: tl.constexpr, N_ROUNDS: tl.constexpr):
        r0, r1, r2, r3 = tl.randint4x(seed, counter.to(tl.int32), n_rounds=N_ROUNDS)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        return bits >= thresh_u32

    @triton.jit
    def _philox_dropout_fwd_kernel(
        x_ptr,
        out_ptr,
        n_elements,
        thresh_i64,
        inv_keep,
        seed,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        thresh_u32 = thresh_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                keep = _philox_keep_4x(seed, block * QUARTER + lane, thresh_u32, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                out = tl.where(keep, x * inv_keep, 0.0)
                tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dropout_2x_fwd_kernel(
        x_ptr,
        out1_ptr,
        out2_ptr,
        n_elements,
        thresh1_i64,
        inv1,
        s1,
        thresh2_i64,
        inv2,
        s2,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                counter = block * QUARTER + lane
                x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                o1 = tl.where(k1, x * inv1, 0.0)
                o2 = tl.where(k2, x * inv2, 0.0)
                tl.store(out1_ptr + offsets, o1.to(out1_ptr.dtype.element_ty), mask=mask)
                tl.store(out2_ptr + offsets, o2.to(out2_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dropout_3x_fwd_kernel(
        x_ptr,
        out1_ptr,
        out2_ptr,
        out3_ptr,
        n_elements,
        thresh1_i64,
        inv1,
        s1,
        thresh2_i64,
        inv2,
        s2,
        thresh3_i64,
        inv3,
        s3,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        t3 = thresh3_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                counter = block * QUARTER + lane
                x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                k3 = _philox_keep_4x(s3, counter, t3, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                o1 = tl.where(k1, x * inv1, 0.0)
                o2 = tl.where(k2, x * inv2, 0.0)
                o3 = tl.where(k3, x * inv3, 0.0)
                tl.store(out1_ptr + offsets, o1.to(out1_ptr.dtype.element_ty), mask=mask)
                tl.store(out2_ptr + offsets, o2.to(out2_ptr.dtype.element_ty), mask=mask)
                tl.store(out3_ptr + offsets, o3.to(out3_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dropout_bwd_add_kernel(
        dx_ptr,
        d_drop_ptr,
        n_elements,
        thresh_i64,
        inv_keep,
        seed,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        thresh_u32 = thresh_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                dx = tl.load(dx_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                dd = tl.load(d_drop_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                keep = _philox_keep_4x(seed, block * QUARTER + lane, thresh_u32, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                dx = dx + tl.where(keep, dd * inv_keep, 0.0)
                tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dual_dropout_bwd_add_kernel(
        dx_ptr,
        d1_ptr,
        thresh1_i64,
        inv1,
        s1,
        d2_ptr,
        thresh2_i64,
        inv2,
        s2,
        n_elements,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                counter = block * QUARTER + lane
                dx = tl.load(dx_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d1 = tl.load(d1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d2 = tl.load(d2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                if HAS_DROP1:
                    k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k1, d1 * inv1, 0.0)
                else:
                    dx = dx + d1
                if HAS_DROP2:
                    k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k2, d2 * inv2, 0.0)
                else:
                    dx = dx + d2
                tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_triple_dropout_bwd_add_kernel(
        dx_ptr,
        d1_ptr,
        thresh1_i64,
        inv1,
        s1,
        d2_ptr,
        thresh2_i64,
        inv2,
        s2,
        d3_ptr,
        thresh3_i64,
        inv3,
        s3,
        n_elements,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        HAS_DROP3: tl.constexpr,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        t3 = thresh3_i64.to(tl.uint32)
        base_block = pid * BLOCKS_PER_PROGRAM
        for b in range(BLOCKS_PER_PROGRAM):
            block = base_block + b
            if block * BLOCK < n_elements:
                offsets = block * BLOCK + (lane[:, None] * 4 + sub[None, :])
                mask = offsets < n_elements
                counter = block * QUARTER + lane
                dx = tl.load(dx_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d1 = tl.load(d1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d2 = tl.load(d2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                d3 = tl.load(d3_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                if HAS_DROP1:
                    k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k1, d1 * inv1, 0.0)
                else:
                    dx = dx + d1
                if HAS_DROP2:
                    k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k2, d2 * inv2, 0.0)
                else:
                    dx = dx + d2
                if HAS_DROP3:
                    k3 = _philox_keep_4x(s3, counter, t3, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                    dx = dx + tl.where(k3, d3 * inv3, 0.0)
                else:
                    dx = dx + d3
                tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_keep_tile_2d(
        seed,
        row_offs,
        col_quad_offs,
        K_quads,
        thresh_u32,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        """Stateless 2D Philox keep mask over a ``[BLOCK_M, BLOCK_K]`` tile (``BLOCK_K % 4 == 0``).

        Shared across ``a_fwd``, ``da_bwd``, and ``dx_add`` so forward and backward masks are 100% bit-identical
        for every ``(row, col)`` element regardless of tile shape.
        """
        counter = row_offs[:, None].to(tl.int64) * K_quads + col_quad_offs[None, :].to(tl.int64)
        r0, r1, r2, r3 = tl.randint4x(seed, counter.to(tl.int32), n_rounds=N_ROUNDS)
        bits = tl.reshape(
            tl.join(tl.join(r0, r1), tl.join(r2, r3)),
            (BLOCK_M, BLOCK_K),
        ).to(tl.uint32, bitcast=True)
        return bits >= thresh_u32

    @triton.jit
    def _philox_mask_x_tile(
        x_tile,
        zero_x,
        seed,
        offs_m,
        col_quad_offs,
        K_quads,
        thresh_u32,
        HAS_DROP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        if HAS_DROP:
            keep = _philox_keep_tile_2d(
                seed,
                offs_m,
                col_quad_offs,
                K_quads,
                thresh_u32,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            out = tl.where(keep, x_tile, zero_x)
        else:
            out = x_tile
        return out

    @triton.jit
    def _fused_philox_lora_a_fwd_1x_kernel(
        x_ptr,
        a1_ptr,
        h1_ptr,
        M,
        K,
        R,
        K_quads,
        stride_xm,
        stride_xk,
        stride_a1r,
        stride_a1k,
        stride_h1m,
        stride_h1r,
        thresh1_i64,
        scale1,
        seed1,
        HAS_DROP1: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_r = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_m = offs_m < M
        mask_r = offs_r < R
        offs_m64 = offs_m.to(tl.int64)
        offs_r64 = offs_r.to(tl.int64)
        t1 = thresh1_i64.to(tl.uint32)
        zero_x = tl.zeros((BLOCK_M, BLOCK_K), dtype=x_ptr.dtype.element_ty)
        acc1 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            offs_k64 = offs_k.to(tl.int64)
            mask_k = offs_k < K
            col_quad_offs = (k_start // 4) + tl.arange(0, BLOCK_K // 4)
            x_tile = tl.load(
                x_ptr + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            a1_tile = tl.load(
                a1_ptr + offs_r64[:, None] * stride_a1r + offs_k64[None, :] * stride_a1k,
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            )
            x1 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed1,
                offs_m,
                col_quad_offs,
                K_quads,
                t1,
                HAS_DROP=HAS_DROP1,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc1 = tl.dot(x1, tl.trans(a1_tile), acc=acc1)

        out1 = (acc1 * scale1).to(h1_ptr.dtype.element_ty)
        tl.store(
            h1_ptr + offs_m64[:, None] * stride_h1m + offs_r64[None, :] * stride_h1r,
            out1,
            mask=mask_m[:, None] & mask_r[None, :],
        )

    @triton.jit
    def _fused_philox_lora_a_fwd_2x_kernel(
        x_ptr,
        a1_ptr,
        h1_ptr,
        a2_ptr,
        h2_ptr,
        M,
        K,
        R,
        K_quads,
        stride_xm,
        stride_xk,
        stride_a1r,
        stride_a1k,
        stride_h1m,
        stride_h1r,
        stride_a2r,
        stride_a2k,
        stride_h2m,
        stride_h2r,
        thresh1_i64,
        scale1,
        seed1,
        thresh2_i64,
        scale2,
        seed2,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_r = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_m = offs_m < M
        mask_r = offs_r < R
        offs_m64 = offs_m.to(tl.int64)
        offs_r64 = offs_r.to(tl.int64)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        zero_x = tl.zeros((BLOCK_M, BLOCK_K), dtype=x_ptr.dtype.element_ty)
        acc1 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            offs_k64 = offs_k.to(tl.int64)
            mask_k = offs_k < K
            col_quad_offs = (k_start // 4) + tl.arange(0, BLOCK_K // 4)
            x_tile = tl.load(
                x_ptr + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            a1_tile = tl.load(
                a1_ptr + offs_r64[:, None] * stride_a1r + offs_k64[None, :] * stride_a1k,
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            )
            x1 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed1,
                offs_m,
                col_quad_offs,
                K_quads,
                t1,
                HAS_DROP=HAS_DROP1,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc1 = tl.dot(x1, tl.trans(a1_tile), acc=acc1)

            a2_tile = tl.load(
                a2_ptr + offs_r64[:, None] * stride_a2r + offs_k64[None, :] * stride_a2k,
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            )
            x2 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed2,
                offs_m,
                col_quad_offs,
                K_quads,
                t2,
                HAS_DROP=HAS_DROP2,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc2 = tl.dot(x2, tl.trans(a2_tile), acc=acc2)

        mask_mr = mask_m[:, None] & mask_r[None, :]
        tl.store(
            h1_ptr + offs_m64[:, None] * stride_h1m + offs_r64[None, :] * stride_h1r,
            (acc1 * scale1).to(h1_ptr.dtype.element_ty),
            mask=mask_mr,
        )
        tl.store(
            h2_ptr + offs_m64[:, None] * stride_h2m + offs_r64[None, :] * stride_h2r,
            (acc2 * scale2).to(h2_ptr.dtype.element_ty),
            mask=mask_mr,
        )

    @triton.jit
    def _fused_philox_lora_a_fwd_3x_kernel(
        x_ptr,
        a1_ptr,
        h1_ptr,
        a2_ptr,
        h2_ptr,
        a3_ptr,
        h3_ptr,
        M,
        K,
        R,
        K_quads,
        stride_xm,
        stride_xk,
        stride_a1r,
        stride_a1k,
        stride_h1m,
        stride_h1r,
        stride_a2r,
        stride_a2k,
        stride_h2m,
        stride_h2r,
        stride_a3r,
        stride_a3k,
        stride_h3m,
        stride_h3r,
        thresh1_i64,
        scale1,
        seed1,
        thresh2_i64,
        scale2,
        seed2,
        thresh3_i64,
        scale3,
        seed3,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        HAS_DROP3: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_r = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_m = offs_m < M
        mask_r = offs_r < R
        offs_m64 = offs_m.to(tl.int64)
        offs_r64 = offs_r.to(tl.int64)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        t3 = thresh3_i64.to(tl.uint32)
        zero_x = tl.zeros((BLOCK_M, BLOCK_K), dtype=x_ptr.dtype.element_ty)
        acc1 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            offs_k64 = offs_k.to(tl.int64)
            mask_k = offs_k < K
            col_quad_offs = (k_start // 4) + tl.arange(0, BLOCK_K // 4)
            x_tile = tl.load(
                x_ptr + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            a1_tile = tl.load(
                a1_ptr + offs_r64[:, None] * stride_a1r + offs_k64[None, :] * stride_a1k,
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            )
            x1 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed1,
                offs_m,
                col_quad_offs,
                K_quads,
                t1,
                HAS_DROP=HAS_DROP1,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc1 = tl.dot(x1, tl.trans(a1_tile), acc=acc1)

            a2_tile = tl.load(
                a2_ptr + offs_r64[:, None] * stride_a2r + offs_k64[None, :] * stride_a2k,
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            )
            x2 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed2,
                offs_m,
                col_quad_offs,
                K_quads,
                t2,
                HAS_DROP=HAS_DROP2,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc2 = tl.dot(x2, tl.trans(a2_tile), acc=acc2)

            a3_tile = tl.load(
                a3_ptr + offs_r64[:, None] * stride_a3r + offs_k64[None, :] * stride_a3k,
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            )
            x3 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed3,
                offs_m,
                col_quad_offs,
                K_quads,
                t3,
                HAS_DROP=HAS_DROP3,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc3 = tl.dot(x3, tl.trans(a3_tile), acc=acc3)

        mask_mr = mask_m[:, None] & mask_r[None, :]
        tl.store(
            h1_ptr + offs_m64[:, None] * stride_h1m + offs_r64[None, :] * stride_h1r,
            (acc1 * scale1).to(h1_ptr.dtype.element_ty),
            mask=mask_mr,
        )
        tl.store(
            h2_ptr + offs_m64[:, None] * stride_h2m + offs_r64[None, :] * stride_h2r,
            (acc2 * scale2).to(h2_ptr.dtype.element_ty),
            mask=mask_mr,
        )
        tl.store(
            h3_ptr + offs_m64[:, None] * stride_h3m + offs_r64[None, :] * stride_h3r,
            (acc3 * scale3).to(h3_ptr.dtype.element_ty),
            mask=mask_mr,
        )

    @triton.jit
    def _fused_philox_lora_da_bwd_1x_kernel(
        x_ptr,
        dh1_ptr,
        da1_ptr,
        M,
        K,
        R,
        K_quads,
        rows_per_split,
        stride_xm,
        stride_xk,
        stride_dh1m,
        stride_dh1r,
        stride_da1s,
        stride_da1r,
        stride_da1k,
        thresh1_i64,
        scale1,
        seed1,
        HAS_DROP1: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_r = tl.program_id(2)
        k_start = pid_k * BLOCK_K
        offs_k = k_start + tl.arange(0, BLOCK_K)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_k = offs_k < K
        mask_r = offs_r < R
        offs_k64 = offs_k.to(tl.int64)
        offs_r64 = offs_r.to(tl.int64)
        col_quad_offs = (k_start // 4) + tl.arange(0, BLOCK_K // 4)
        t1 = thresh1_i64.to(tl.uint32)
        zero_x = tl.zeros((BLOCK_M, BLOCK_K), dtype=x_ptr.dtype.element_ty)
        acc1 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)

        split_m_start = pid_s * rows_per_split
        split_m_end = tl.minimum(split_m_start + rows_per_split, M)
        for m_start in range(split_m_start, split_m_end, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            offs_m64 = offs_m.to(tl.int64)
            mask_m = offs_m < split_m_end
            x_tile = tl.load(
                x_ptr + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            dh1_tile = tl.load(
                dh1_ptr + offs_m64[:, None] * stride_dh1m + offs_r64[None, :] * stride_dh1r,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            x1 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed1,
                offs_m,
                col_quad_offs,
                K_quads,
                t1,
                HAS_DROP=HAS_DROP1,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc1 = tl.dot(tl.trans(dh1_tile), x1, acc=acc1)

        out1 = (acc1 * scale1).to(da1_ptr.dtype.element_ty)
        tl.store(
            da1_ptr + pid_s.to(tl.int64) * stride_da1s + offs_r64[:, None] * stride_da1r + offs_k64[None, :] * stride_da1k,
            out1,
            mask=mask_r[:, None] & mask_k[None, :],
        )

    @triton.jit
    def _fused_philox_lora_da_bwd_2x_kernel(
        x_ptr,
        dh1_ptr,
        da1_ptr,
        dh2_ptr,
        da2_ptr,
        M,
        K,
        R,
        K_quads,
        rows_per_split,
        stride_xm,
        stride_xk,
        stride_dh1m,
        stride_dh1r,
        stride_da1s,
        stride_da1r,
        stride_da1k,
        stride_dh2m,
        stride_dh2r,
        stride_da2s,
        stride_da2r,
        stride_da2k,
        thresh1_i64,
        scale1,
        seed1,
        thresh2_i64,
        scale2,
        seed2,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_r = tl.program_id(2)
        k_start = pid_k * BLOCK_K
        offs_k = k_start + tl.arange(0, BLOCK_K)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_k = offs_k < K
        mask_r = offs_r < R
        offs_k64 = offs_k.to(tl.int64)
        offs_r64 = offs_r.to(tl.int64)
        col_quad_offs = (k_start // 4) + tl.arange(0, BLOCK_K // 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        zero_x = tl.zeros((BLOCK_M, BLOCK_K), dtype=x_ptr.dtype.element_ty)
        acc1 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)

        split_m_start = pid_s * rows_per_split
        split_m_end = tl.minimum(split_m_start + rows_per_split, M)
        for m_start in range(split_m_start, split_m_end, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            offs_m64 = offs_m.to(tl.int64)
            mask_m = offs_m < split_m_end
            x_tile = tl.load(
                x_ptr + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            dh1_tile = tl.load(
                dh1_ptr + offs_m64[:, None] * stride_dh1m + offs_r64[None, :] * stride_dh1r,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            x1 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed1,
                offs_m,
                col_quad_offs,
                K_quads,
                t1,
                HAS_DROP=HAS_DROP1,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc1 = tl.dot(tl.trans(dh1_tile), x1, acc=acc1)

            dh2_tile = tl.load(
                dh2_ptr + offs_m64[:, None] * stride_dh2m + offs_r64[None, :] * stride_dh2r,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            x2 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed2,
                offs_m,
                col_quad_offs,
                K_quads,
                t2,
                HAS_DROP=HAS_DROP2,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc2 = tl.dot(tl.trans(dh2_tile), x2, acc=acc2)

        pid_s64 = pid_s.to(tl.int64)
        mask_rk = mask_r[:, None] & mask_k[None, :]
        tl.store(
            da1_ptr + pid_s64 * stride_da1s + offs_r64[:, None] * stride_da1r + offs_k64[None, :] * stride_da1k,
            (acc1 * scale1).to(da1_ptr.dtype.element_ty),
            mask=mask_rk,
        )
        tl.store(
            da2_ptr + pid_s64 * stride_da2s + offs_r64[:, None] * stride_da2r + offs_k64[None, :] * stride_da2k,
            (acc2 * scale2).to(da2_ptr.dtype.element_ty),
            mask=mask_rk,
        )

    @triton.jit
    def _fused_philox_lora_da_bwd_3x_kernel(
        x_ptr,
        dh1_ptr,
        da1_ptr,
        dh2_ptr,
        da2_ptr,
        dh3_ptr,
        da3_ptr,
        M,
        K,
        R,
        K_quads,
        rows_per_split,
        stride_xm,
        stride_xk,
        stride_dh1m,
        stride_dh1r,
        stride_da1s,
        stride_da1r,
        stride_da1k,
        stride_dh2m,
        stride_dh2r,
        stride_da2s,
        stride_da2r,
        stride_da2k,
        stride_dh3m,
        stride_dh3r,
        stride_da3s,
        stride_da3r,
        stride_da3k,
        thresh1_i64,
        scale1,
        seed1,
        thresh2_i64,
        scale2,
        seed2,
        thresh3_i64,
        scale3,
        seed3,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        HAS_DROP3: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_r = tl.program_id(2)
        k_start = pid_k * BLOCK_K
        offs_k = k_start + tl.arange(0, BLOCK_K)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_k = offs_k < K
        mask_r = offs_r < R
        offs_k64 = offs_k.to(tl.int64)
        offs_r64 = offs_r.to(tl.int64)
        col_quad_offs = (k_start // 4) + tl.arange(0, BLOCK_K // 4)
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        t3 = thresh3_i64.to(tl.uint32)
        zero_x = tl.zeros((BLOCK_M, BLOCK_K), dtype=x_ptr.dtype.element_ty)
        acc1 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)

        split_m_start = pid_s * rows_per_split
        split_m_end = tl.minimum(split_m_start + rows_per_split, M)
        for m_start in range(split_m_start, split_m_end, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            offs_m64 = offs_m.to(tl.int64)
            mask_m = offs_m < split_m_end
            x_tile = tl.load(
                x_ptr + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            dh1_tile = tl.load(
                dh1_ptr + offs_m64[:, None] * stride_dh1m + offs_r64[None, :] * stride_dh1r,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            x1 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed1,
                offs_m,
                col_quad_offs,
                K_quads,
                t1,
                HAS_DROP=HAS_DROP1,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc1 = tl.dot(tl.trans(dh1_tile), x1, acc=acc1)

            dh2_tile = tl.load(
                dh2_ptr + offs_m64[:, None] * stride_dh2m + offs_r64[None, :] * stride_dh2r,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            x2 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed2,
                offs_m,
                col_quad_offs,
                K_quads,
                t2,
                HAS_DROP=HAS_DROP2,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc2 = tl.dot(tl.trans(dh2_tile), x2, acc=acc2)

            dh3_tile = tl.load(
                dh3_ptr + offs_m64[:, None] * stride_dh3m + offs_r64[None, :] * stride_dh3r,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            x3 = _philox_mask_x_tile(
                x_tile,
                zero_x,
                seed3,
                offs_m,
                col_quad_offs,
                K_quads,
                t3,
                HAS_DROP=HAS_DROP3,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            acc3 = tl.dot(tl.trans(dh3_tile), x3, acc=acc3)

        pid_s64 = pid_s.to(tl.int64)
        mask_rk = mask_r[:, None] & mask_k[None, :]
        tl.store(
            da1_ptr + pid_s64 * stride_da1s + offs_r64[:, None] * stride_da1r + offs_k64[None, :] * stride_da1k,
            (acc1 * scale1).to(da1_ptr.dtype.element_ty),
            mask=mask_rk,
        )
        tl.store(
            da2_ptr + pid_s64 * stride_da2s + offs_r64[:, None] * stride_da2r + offs_k64[None, :] * stride_da2k,
            (acc2 * scale2).to(da2_ptr.dtype.element_ty),
            mask=mask_rk,
        )
        tl.store(
            da3_ptr + pid_s64 * stride_da3s + offs_r64[:, None] * stride_da3r + offs_k64[None, :] * stride_da3k,
            (acc3 * scale3).to(da3_ptr.dtype.element_ty),
            mask=mask_rk,
        )

    @triton.jit
    def _dx_add_branch(
        dx_acc,
        dh_ptr,
        a_ptr,
        stride_dhm,
        stride_dhr,
        stride_ar,
        stride_ak,
        offs_m,
        offs_m64,
        offs_k64,
        col_quad_offs,
        mask_m,
        mask_k,
        R,
        K_quads,
        thresh_u32,
        scale,
        seed,
        HAS_DROP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        d_drop = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for r_start in range(0, R, BLOCK_R):
            offs_r = r_start + tl.arange(0, BLOCK_R)
            offs_r64 = offs_r.to(tl.int64)
            mask_r = offs_r < R
            dh_tile = tl.load(
                dh_ptr + offs_m64[:, None] * stride_dhm + offs_r64[None, :] * stride_dhr,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            a_tile = tl.load(
                a_ptr + offs_r64[:, None] * stride_ar + offs_k64[None, :] * stride_ak,
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            )
            d_drop = tl.dot(dh_tile, a_tile, acc=d_drop)
        if HAS_DROP:
            keep = _philox_keep_tile_2d(
                seed,
                offs_m,
                col_quad_offs,
                K_quads,
                thresh_u32,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                N_ROUNDS=N_ROUNDS,
            )
            out = dx_acc + tl.where(keep, d_drop * scale, 0.0)
        else:
            out = dx_acc + d_drop * scale
        return out

    @triton.jit
    def _fused_philox_lora_dx_add_kernel(
        dx_ptr,
        dh1_ptr,
        a1_ptr,
        dh2_ptr,
        a2_ptr,
        dh3_ptr,
        a3_ptr,
        M,
        K,
        R1,
        R2,
        R3,
        K_quads,
        stride_dxm,
        stride_dxk,
        stride_dh1m,
        stride_dh1r,
        stride_a1r,
        stride_a1k,
        stride_dh2m,
        stride_dh2r,
        stride_a2r,
        stride_a2k,
        stride_dh3m,
        stride_dh3r,
        stride_a3r,
        stride_a3k,
        thresh1_i64,
        scale1,
        seed1,
        thresh2_i64,
        scale2,
        seed2,
        thresh3_i64,
        scale3,
        seed3,
        NUM_BRANCHES: tl.constexpr,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        HAS_DROP3: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R1: tl.constexpr,
        BLOCK_R2: tl.constexpr,
        BLOCK_R3: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        k_start = pid_k * BLOCK_K
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_k = offs_k < K
        offs_m64 = offs_m.to(tl.int64)
        offs_k64 = offs_k.to(tl.int64)
        col_quad_offs = (k_start // 4) + tl.arange(0, BLOCK_K // 4)
        mask_mk = mask_m[:, None] & mask_k[None, :]
        dx_ptrs = dx_ptr + offs_m64[:, None] * stride_dxm + offs_k64[None, :] * stride_dxk
        dx_acc = tl.load(dx_ptrs, mask=mask_mk, other=0.0).to(tl.float32)

        dx_acc = _dx_add_branch(
            dx_acc,
            dh1_ptr,
            a1_ptr,
            stride_dh1m,
            stride_dh1r,
            stride_a1r,
            stride_a1k,
            offs_m,
            offs_m64,
            offs_k64,
            col_quad_offs,
            mask_m,
            mask_k,
            R1,
            K_quads,
            thresh1_i64.to(tl.uint32),
            scale1,
            seed1,
            HAS_DROP=HAS_DROP1,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            BLOCK_R=BLOCK_R1,
            N_ROUNDS=N_ROUNDS,
        )
        if NUM_BRANCHES >= 2:
            dx_acc = _dx_add_branch(
                dx_acc,
                dh2_ptr,
                a2_ptr,
                stride_dh2m,
                stride_dh2r,
                stride_a2r,
                stride_a2k,
                offs_m,
                offs_m64,
                offs_k64,
                col_quad_offs,
                mask_m,
                mask_k,
                R2,
                K_quads,
                thresh2_i64.to(tl.uint32),
                scale2,
                seed2,
                HAS_DROP=HAS_DROP2,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                BLOCK_R=BLOCK_R2,
                N_ROUNDS=N_ROUNDS,
            )
        if NUM_BRANCHES >= 3:
            dx_acc = _dx_add_branch(
                dx_acc,
                dh3_ptr,
                a3_ptr,
                stride_dh3m,
                stride_dh3r,
                stride_a3r,
                stride_a3k,
                offs_m,
                offs_m64,
                offs_k64,
                col_quad_offs,
                mask_m,
                mask_k,
                R3,
                K_quads,
                thresh3_i64.to(tl.uint32),
                scale3,
                seed3,
                HAS_DROP=HAS_DROP3,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                BLOCK_R=BLOCK_R3,
                N_ROUNDS=N_ROUNDS,
            )
        tl.store(dx_ptrs, dx_acc.to(dx_ptr.dtype.element_ty), mask=mask_mk)

    @triton.jit
    def _philox_dropout_bwd_add_strided_kernel(
        dx_in_ptr,
        d1_ptr,
        dx_out_ptr,
        dx_in_row_stride,
        d1_row_stride,
        dx_out_row_stride,
        k_cols,
        n_rows,
        thresh1_i64,
        inv1,
        s1,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        col_block = tl.program_id(1).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        col = col_block * BLOCK + (lane[:, None] * 4 + sub[None, :])
        col_mask = col < k_cols
        k_quads = k_cols // 4
        t1 = thresh1_i64.to(tl.uint32)

        for r_off in tl.static_range(ROWS_PER_PROGRAM):
            row = row_base + r_off
            mask = (row < n_rows) & col_mask
            dx = tl.load(dx_in_ptr + row * dx_in_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(d1_ptr + row * d1_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            counter = row * k_quads + col_block * QUARTER + lane
            k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
            dx = dx + tl.where(k1, d1 * inv1, 0.0)
            tl.store(dx_out_ptr + row * dx_out_row_stride + col, dx.to(dx_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_dual_dropout_bwd_add_strided_kernel(
        dx_in_ptr,
        d1_ptr,
        thresh1_i64,
        inv1,
        s1,
        d2_ptr,
        thresh2_i64,
        inv2,
        s2,
        dx_out_ptr,
        dx_in_row_stride,
        d1_row_stride,
        d2_row_stride,
        dx_out_row_stride,
        k_cols,
        n_rows,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        col_block = tl.program_id(1).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        col = col_block * BLOCK + (lane[:, None] * 4 + sub[None, :])
        col_mask = col < k_cols
        k_quads = k_cols // 4
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)

        for r_off in tl.static_range(ROWS_PER_PROGRAM):
            row = row_base + r_off
            mask = (row < n_rows) & col_mask
            counter = row * k_quads + col_block * QUARTER + lane
            dx = tl.load(dx_in_ptr + row * dx_in_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(d1_ptr + row * d1_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            d2 = tl.load(d2_ptr + row * d2_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            if HAS_DROP1:
                k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                dx = dx + tl.where(k1, d1 * inv1, 0.0)
            else:
                dx = dx + d1
            if HAS_DROP2:
                k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                dx = dx + tl.where(k2, d2 * inv2, 0.0)
            else:
                dx = dx + d2
            tl.store(dx_out_ptr + row * dx_out_row_stride + col, dx.to(dx_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _philox_triple_dropout_bwd_add_strided_kernel(
        dx_in_ptr,
        d1_ptr,
        thresh1_i64,
        inv1,
        s1,
        d2_ptr,
        thresh2_i64,
        inv2,
        s2,
        d3_ptr,
        thresh3_i64,
        inv3,
        s3,
        dx_out_ptr,
        dx_in_row_stride,
        d1_row_stride,
        d2_row_stride,
        d3_row_stride,
        dx_out_row_stride,
        k_cols,
        n_rows,
        HAS_DROP1: tl.constexpr,
        HAS_DROP2: tl.constexpr,
        HAS_DROP3: tl.constexpr,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
    ):
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        col_block = tl.program_id(1).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        col = col_block * BLOCK + (lane[:, None] * 4 + sub[None, :])
        col_mask = col < k_cols
        k_quads = k_cols // 4
        t1 = thresh1_i64.to(tl.uint32)
        t2 = thresh2_i64.to(tl.uint32)
        t3 = thresh3_i64.to(tl.uint32)

        for r_off in tl.static_range(ROWS_PER_PROGRAM):
            row = row_base + r_off
            mask = (row < n_rows) & col_mask
            counter = row * k_quads + col_block * QUARTER + lane
            dx = tl.load(dx_in_ptr + row * dx_in_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(d1_ptr + row * d1_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            d2 = tl.load(d2_ptr + row * d2_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            d3 = tl.load(d3_ptr + row * d3_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            if HAS_DROP1:
                k1 = _philox_keep_4x(s1, counter, t1, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                dx = dx + tl.where(k1, d1 * inv1, 0.0)
            else:
                dx = dx + d1
            if HAS_DROP2:
                k2 = _philox_keep_4x(s2, counter, t2, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                dx = dx + tl.where(k2, d2 * inv2, 0.0)
            else:
                dx = dx + d2
            if HAS_DROP3:
                k3 = _philox_keep_4x(s3, counter, t3, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                dx = dx + tl.where(k3, d3 * inv3, 0.0)
            else:
                dx = dx + d3
            tl.store(dx_out_ptr + row * dx_out_row_stride + col, dx.to(dx_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_swiglu_packed_philox_fwd_kernel(
        gu_ptr,
        y_ptr,
        xdrop_ptr,
        gu_row_stride,
        y_row_stride,
        xdrop_row_stride,
        inter,
        n_rows,
        prob_u32,
        inv_keep_scaled,
        seed,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        WRITE_Y: tl.constexpr,
        WRITE_XDROP: tl.constexpr,
    ):
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        col_block = tl.program_id(1).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        col = col_block * BLOCK + (lane[:, None] * 4 + sub[None, :])
        col_mask = col < inter
        inter_quads = inter // 4
        thresh_u32 = prob_u32.to(tl.uint32)

        for r_off in tl.static_range(ROWS_PER_PROGRAM):
            row = row_base + r_off
            mask = (row < n_rows) & col_mask

            gu_row = gu_ptr + row * gu_row_stride
            g = tl.load(gu_row + col, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(gu_row + inter + col, mask=mask, other=0.0).to(tl.float32)
            s = (g * tl.sigmoid(g)) * u
            s_cast = s.to(y_ptr.dtype.element_ty)

            if WRITE_Y:
                tl.store(y_ptr + row * y_row_stride + col, s_cast, mask=mask)
            if WRITE_XDROP:
                counter = row * inter_quads + col_block * QUARTER + lane
                keep = _philox_keep_4x(seed, counter, thresh_u32, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                x_drop = tl.where(keep, s_cast.to(tl.float32) * inv_keep_scaled, 0.0)
                tl.store(xdrop_ptr + row * xdrop_row_stride + col, x_drop.to(xdrop_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mg_swiglu_packed_philox_bwd_kernel(
        gu_ptr,
        d_swiglu_ptr,
        d_drop_ptr,
        dgu_ptr,
        gu_row_stride,
        ds_row_stride,
        dd_row_stride,
        dgu_row_stride,
        inter,
        n_rows,
        prob_u32,
        inv_keep_scaled,
        seed,
        BLOCK: tl.constexpr,
        QUARTER: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        HAS_DROP: tl.constexpr,
    ):
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        col_block = tl.program_id(1).to(tl.int64)
        lane = tl.arange(0, QUARTER)
        sub = tl.arange(0, 4)
        col = col_block * BLOCK + (lane[:, None] * 4 + sub[None, :])
        col_mask = col < inter
        inter_quads = inter // 4
        thresh_u32 = prob_u32.to(tl.uint32)

        for r_off in tl.static_range(ROWS_PER_PROGRAM):
            row = row_base + r_off
            mask = (row < n_rows) & col_mask

            gu_row = gu_ptr + row * gu_row_stride
            g = tl.load(gu_row + col, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(gu_row + inter + col, mask=mask, other=0.0).to(tl.float32)
            ds = tl.load(d_swiglu_ptr + row * ds_row_stride + col, mask=mask, other=0.0).to(tl.float32)
            if HAS_DROP:
                dd = tl.load(d_drop_ptr + row * dd_row_stride + col, mask=mask, other=0.0).to(tl.float32)
                counter = row * inter_quads + col_block * QUARTER + lane
                keep = _philox_keep_4x(seed, counter, thresh_u32, QUARTER=QUARTER, N_ROUNDS=N_ROUNDS)
                ds = ds + tl.where(keep, dd * inv_keep_scaled, 0.0)

            sig = tl.sigmoid(g)
            silu = g * sig
            du = ds * silu
            dg = ds * u * sig * (1.0 + g * (1.0 - sig))

            dgu_row = dgu_ptr + row * dgu_row_stride
            tl.store(dgu_row + col, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
            tl.store(dgu_row + inter + col, du.to(dgu_ptr.dtype.element_ty), mask=mask)


def _philox_dropout(x: torch.Tensor, p: float, seed: int, scale: float = 1.0) -> torch.Tensor:
    """Apply vectorized 4-wide stateless Triton Philox dropout (with optional folded ``scale``) on CUDA (CPU fallback for tests)."""
    x_c = x if x.is_contiguous() else x.contiguous()
    n = x_c.numel()
    if n == 0:
        return torch.empty_like(x_c)
    inv_keep = float(scale) / (1.0 - float(p))
    if not x_c.is_cuda:
        mask = _cpu_philox_keep_mask(n, p, seed).view(x_c.shape)
        return torch.where(mask, x_c.float() * inv_keep, 0.0).to(x_c.dtype)
    out = torch.empty_like(x_c)
    _philox_dropout_fwd_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        x_c,
        out,
        n,
        _prob_to_u32(p),
        float(inv_keep),
        int(seed),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )
    return out


def _philox_dropout_2x(
    x: torch.Tensor,
    p1: float,
    s1: int,
    p2: float,
    s2: int,
    scale1: float = 1.0,
    scale2: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read ``x`` once and emit two independently seeded Philox-dropped tensors (with optional folded scales)."""
    x_c = x if x.is_contiguous() else x.contiguous()
    n = x_c.numel()
    if n == 0:
        return torch.empty_like(x_c), torch.empty_like(x_c)
    if not x_c.is_cuda:
        return _philox_dropout(x_c, p1, s1, scale=scale1), _philox_dropout(x_c, p2, s2, scale=scale2)
    out1 = torch.empty_like(x_c)
    out2 = torch.empty_like(x_c)
    _philox_dropout_2x_fwd_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        x_c,
        out1,
        out2,
        n,
        _prob_to_u32(p1),
        float(scale1) / (1.0 - float(p1)),
        int(s1),
        _prob_to_u32(p2),
        float(scale2) / (1.0 - float(p2)),
        int(s2),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )
    return out1, out2


def _philox_dropout_3x(
    x: torch.Tensor,
    p1: float,
    s1: int,
    p2: float,
    s2: int,
    p3: float,
    s3: int,
    scale1: float = 1.0,
    scale2: float = 1.0,
    scale3: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read ``x`` once and emit three independently seeded Philox-dropped tensors (with optional folded scales)."""
    x_c = x if x.is_contiguous() else x.contiguous()
    n = x_c.numel()
    if n == 0:
        return torch.empty_like(x_c), torch.empty_like(x_c), torch.empty_like(x_c)
    if not x_c.is_cuda:
        return (
            _philox_dropout(x_c, p1, s1, scale=scale1),
            _philox_dropout(x_c, p2, s2, scale=scale2),
            _philox_dropout(x_c, p3, s3, scale=scale3),
        )
    out1 = torch.empty_like(x_c)
    out2 = torch.empty_like(x_c)
    out3 = torch.empty_like(x_c)
    _philox_dropout_3x_fwd_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        x_c,
        out1,
        out2,
        out3,
        n,
        _prob_to_u32(p1),
        float(scale1) / (1.0 - float(p1)),
        int(s1),
        _prob_to_u32(p2),
        float(scale2) / (1.0 - float(p2)),
        int(s2),
        _prob_to_u32(p3),
        float(scale3) / (1.0 - float(p3)),
        int(s3),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )
    return out1, out2, out3


def _philox_dropout_bwd_add_inplace(
    dx: torch.Tensor, d_drop: torch.Tensor, p: float, seed: int, scale: float = 1.0
) -> None:
    """In-place ``dx += scale * philox_dropout_bwd(d_drop, p, seed)`` on contiguous tensors."""
    n = dx.numel()
    if n == 0:
        return
    if not dx.is_cuda:
        dx.add_(_philox_dropout(d_drop, p, seed, scale=scale))
        return
    inv_keep = float(scale) / (1.0 - float(p))
    d_drop_c = d_drop if d_drop.is_contiguous() else d_drop.contiguous()
    _philox_dropout_bwd_add_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        dx,
        d_drop_c,
        n,
        _prob_to_u32(p),
        float(inv_keep),
        int(seed),
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )


def _philox_dual_dropout_bwd_add_inplace(
    dx: torch.Tensor,
    d1: torch.Tensor,
    p1: float,
    s1: int,
    d2: torch.Tensor,
    p2: float,
    s2: int,
    scale1: float = 1.0,
    scale2: float = 1.0,
) -> None:
    """In-place ``dx += scale1 * drop_bwd(d1, p1, s1) + scale2 * drop_bwd(d2, p2, s2)`` in one launch."""
    n = dx.numel()
    if n == 0:
        return
    if not dx.is_cuda:
        t1 = _philox_dropout(d1, p1, s1, scale=scale1) if s1 >= 0 else d1
        t2 = _philox_dropout(d2, p2, s2, scale=scale2) if s2 >= 0 else d2
        dx.copy_((dx.float() + t1.float() + t2.float()).to(dx.dtype))
        return
    inv1 = (float(scale1) / (1.0 - float(p1))) if s1 >= 0 else 1.0
    inv2 = (float(scale2) / (1.0 - float(p2))) if s2 >= 0 else 1.0
    d1_c = d1 if d1.is_contiguous() else d1.contiguous()
    d2_c = d2 if d2.is_contiguous() else d2.contiguous()
    _philox_dual_dropout_bwd_add_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        dx,
        d1_c,
        _prob_to_u32(p1) if s1 >= 0 else 0,
        float(inv1),
        int(s1),
        d2_c,
        _prob_to_u32(p2) if s2 >= 0 else 0,
        float(inv2),
        int(s2),
        n,
        HAS_DROP1=s1 >= 0,
        HAS_DROP2=s2 >= 0,
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )


def _philox_triple_dropout_bwd_add_inplace(
    dx: torch.Tensor,
    d1: torch.Tensor,
    p1: float,
    s1: int,
    d2: torch.Tensor,
    p2: float,
    s2: int,
    d3: torch.Tensor,
    p3: float,
    s3: int,
    scale1: float = 1.0,
    scale2: float = 1.0,
    scale3: float = 1.0,
) -> None:
    """In-place ``dx += scale1 * drop_bwd(d1) + scale2 * drop_bwd(d2) + scale3 * drop_bwd(d3)`` in one launch."""
    n = dx.numel()
    if n == 0:
        return
    if not dx.is_cuda:
        t1 = _philox_dropout(d1, p1, s1, scale=scale1) if s1 >= 0 else d1
        t2 = _philox_dropout(d2, p2, s2, scale=scale2) if s2 >= 0 else d2
        t3 = _philox_dropout(d3, p3, s3, scale=scale3) if s3 >= 0 else d3
        dx.copy_((dx.float() + t1.float() + t2.float() + t3.float()).to(dx.dtype))
        return
    inv1 = (float(scale1) / (1.0 - float(p1))) if s1 >= 0 else 1.0
    inv2 = (float(scale2) / (1.0 - float(p2))) if s2 >= 0 else 1.0
    inv3 = (float(scale3) / (1.0 - float(p3))) if s3 >= 0 else 1.0
    d1_c = d1 if d1.is_contiguous() else d1.contiguous()
    d2_c = d2 if d2.is_contiguous() else d2.contiguous()
    d3_c = d3 if d3.is_contiguous() else d3.contiguous()
    _philox_triple_dropout_bwd_add_kernel[(triton.cdiv(n, _ELEMS_PER_PROGRAM),)](
        dx,
        d1_c,
        _prob_to_u32(p1) if s1 >= 0 else 0,
        float(inv1),
        int(s1),
        d2_c,
        _prob_to_u32(p2) if s2 >= 0 else 0,
        float(inv2),
        int(s2),
        d3_c,
        _prob_to_u32(p3) if s3 >= 0 else 0,
        float(inv3),
        int(s3),
        n,
        HAS_DROP1=s1 >= 0,
        HAS_DROP2=s2 >= 0,
        HAS_DROP3=s3 >= 0,
        BLOCK=_BLOCK_SIZE,
        QUARTER=_QUARTER,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=_NUM_WARPS,
    )


def _philox_dropout_bwd_add_out(
    dx_in: torch.Tensor, d_drop: torch.Tensor, p: float, seed: int, scale: float = 1.0
) -> torch.Tensor:
    """Out-of-place strided-input ``dx_out = dx_in + scale * drop_bwd(d_drop, p, seed)`` returning contiguous ``[M, K]``."""
    n_rows, k_cols = dx_in.shape
    if n_rows == 0 or k_cols == 0:
        return torch.empty((n_rows, k_cols), device=dx_in.device, dtype=dx_in.dtype)
    if _HAS_TRITON and dx_in.is_cuda and dx_in.stride(1) == 1 and (k_cols % 4) == 0:
        dx_out = torch.empty((n_rows, k_cols), device=dx_in.device, dtype=dx_in.dtype)
        d_c = d_drop if d_drop.stride(1) == 1 else d_drop.contiguous()
        inv_keep = float(scale) / (1.0 - float(p))
        grid = (triton.cdiv(n_rows, _SWIGLU_ROWS_PER_PROGRAM), triton.cdiv(k_cols, _SWIGLU_BLOCK))
        _philox_dropout_bwd_add_strided_kernel[grid](
            dx_in,
            d_c,
            dx_out,
            dx_in.stride(0),
            d_c.stride(0),
            dx_out.stride(0),
            k_cols,
            n_rows,
            _prob_to_u32(p),
            float(inv_keep),
            int(seed),
            BLOCK=_SWIGLU_BLOCK,
            QUARTER=_SWIGLU_QUARTER,
            ROWS_PER_PROGRAM=_SWIGLU_ROWS_PER_PROGRAM,
            N_ROUNDS=_PHILOX_ROUNDS,
            num_warps=_SWIGLU_NUM_WARPS,
        )
        return dx_out
    dx_out = dx_in.contiguous()
    _philox_dropout_bwd_add_inplace(dx_out, d_drop, p, seed, scale=scale)
    return dx_out


def _philox_dual_dropout_bwd_add_out(
    dx_in: torch.Tensor,
    d1: torch.Tensor,
    p1: float,
    s1: int,
    d2: torch.Tensor,
    p2: float,
    s2: int,
    scale1: float = 1.0,
    scale2: float = 1.0,
) -> torch.Tensor:
    """Out-of-place strided-input dual dropout-backward add returning contiguous ``[M, K]``."""
    n_rows, k_cols = dx_in.shape
    if n_rows == 0 or k_cols == 0:
        return torch.empty((n_rows, k_cols), device=dx_in.device, dtype=dx_in.dtype)
    if _HAS_TRITON and dx_in.is_cuda and dx_in.stride(1) == 1 and (k_cols % 4) == 0:
        dx_out = torch.empty((n_rows, k_cols), device=dx_in.device, dtype=dx_in.dtype)
        d1_c = d1 if d1.stride(1) == 1 else d1.contiguous()
        d2_c = d2 if d2.stride(1) == 1 else d2.contiguous()
        inv1 = (float(scale1) / (1.0 - float(p1))) if s1 >= 0 else 1.0
        inv2 = (float(scale2) / (1.0 - float(p2))) if s2 >= 0 else 1.0
        grid = (triton.cdiv(n_rows, _SWIGLU_ROWS_PER_PROGRAM), triton.cdiv(k_cols, _SWIGLU_BLOCK))
        _philox_dual_dropout_bwd_add_strided_kernel[grid](
            dx_in,
            d1_c,
            _prob_to_u32(p1) if s1 >= 0 else 0,
            float(inv1),
            int(s1),
            d2_c,
            _prob_to_u32(p2) if s2 >= 0 else 0,
            float(inv2),
            int(s2),
            dx_out,
            dx_in.stride(0),
            d1_c.stride(0),
            d2_c.stride(0),
            dx_out.stride(0),
            k_cols,
            n_rows,
            HAS_DROP1=s1 >= 0,
            HAS_DROP2=s2 >= 0,
            BLOCK=_SWIGLU_BLOCK,
            QUARTER=_SWIGLU_QUARTER,
            ROWS_PER_PROGRAM=_SWIGLU_ROWS_PER_PROGRAM,
            N_ROUNDS=_PHILOX_ROUNDS,
            num_warps=_SWIGLU_NUM_WARPS,
        )
        return dx_out
    dx_out = dx_in.contiguous()
    _philox_dual_dropout_bwd_add_inplace(dx_out, d1, p1, s1, d2, p2, s2, scale1=scale1, scale2=scale2)
    return dx_out


def _philox_triple_dropout_bwd_add_out(
    dx_in: torch.Tensor,
    d1: torch.Tensor,
    p1: float,
    s1: int,
    d2: torch.Tensor,
    p2: float,
    s2: int,
    d3: torch.Tensor,
    p3: float,
    s3: int,
    scale1: float = 1.0,
    scale2: float = 1.0,
    scale3: float = 1.0,
) -> torch.Tensor:
    """Out-of-place strided-input triple dropout-backward add returning contiguous ``[M, K]``."""
    n_rows, k_cols = dx_in.shape
    if n_rows == 0 or k_cols == 0:
        return torch.empty((n_rows, k_cols), device=dx_in.device, dtype=dx_in.dtype)
    if _HAS_TRITON and dx_in.is_cuda and dx_in.stride(1) == 1 and (k_cols % 4) == 0:
        dx_out = torch.empty((n_rows, k_cols), device=dx_in.device, dtype=dx_in.dtype)
        d1_c = d1 if d1.stride(1) == 1 else d1.contiguous()
        d2_c = d2 if d2.stride(1) == 1 else d2.contiguous()
        d3_c = d3 if d3.stride(1) == 1 else d3.contiguous()
        inv1 = (float(scale1) / (1.0 - float(p1))) if s1 >= 0 else 1.0
        inv2 = (float(scale2) / (1.0 - float(p2))) if s2 >= 0 else 1.0
        inv3 = (float(scale3) / (1.0 - float(p3))) if s3 >= 0 else 1.0
        grid = (triton.cdiv(n_rows, _SWIGLU_ROWS_PER_PROGRAM), triton.cdiv(k_cols, _SWIGLU_BLOCK))
        _philox_triple_dropout_bwd_add_strided_kernel[grid](
            dx_in,
            d1_c,
            _prob_to_u32(p1) if s1 >= 0 else 0,
            float(inv1),
            int(s1),
            d2_c,
            _prob_to_u32(p2) if s2 >= 0 else 0,
            float(inv2),
            int(s2),
            d3_c,
            _prob_to_u32(p3) if s3 >= 0 else 0,
            float(inv3),
            int(s3),
            dx_out,
            dx_in.stride(0),
            d1_c.stride(0),
            d2_c.stride(0),
            d3_c.stride(0),
            dx_out.stride(0),
            k_cols,
            n_rows,
            HAS_DROP1=s1 >= 0,
            HAS_DROP2=s2 >= 0,
            HAS_DROP3=s3 >= 0,
            BLOCK=_SWIGLU_BLOCK,
            QUARTER=_SWIGLU_QUARTER,
            ROWS_PER_PROGRAM=_SWIGLU_ROWS_PER_PROGRAM,
            N_ROUNDS=_PHILOX_ROUNDS,
            num_warps=_SWIGLU_NUM_WARPS,
        )
        return dx_out
    dx_out = dx_in.contiguous()
    _philox_triple_dropout_bwd_add_inplace(
        dx_out, d1, p1, s1, d2, p2, s2, d3, p3, s3, scale1=scale1, scale2=scale2, scale3=scale3
    )
    return dx_out


def _swiglu_packed_philox_fwd(
    gu2d: torch.Tensor,
    y_out: torch.Tensor,
    xdrop_out: torch.Tensor,
    inter: int,
    n_rows: int,
    dropout_p: float,
    inv_keep_scaled: float,
    seed: int,
    *,
    write_y: bool,
    write_xdrop: bool,
) -> None:
    """Compute packed SwiGLU and/or Philox-dropped SwiGLU into ``y_out`` / ``xdrop_out`` (CUDA Triton or CPU fallback)."""
    if n_rows == 0:
        return
    if gu2d.is_cuda:
        _mg_swiglu_packed_philox_fwd_kernel[
            (triton.cdiv(n_rows, _SWIGLU_ROWS_PER_PROGRAM), triton.cdiv(inter, _SWIGLU_BLOCK))
        ](
            gu2d,
            y_out,
            xdrop_out,
            gu2d.stride(0),
            y_out.stride(0),
            xdrop_out.stride(0),
            inter,
            n_rows,
            _prob_to_u32(dropout_p) if write_xdrop else 0,
            float(inv_keep_scaled),
            int(seed),
            BLOCK=_SWIGLU_BLOCK,
            QUARTER=_SWIGLU_QUARTER,
            ROWS_PER_PROGRAM=_SWIGLU_ROWS_PER_PROGRAM,
            N_ROUNDS=_PHILOX_ROUNDS,
            WRITE_Y=write_y,
            WRITE_XDROP=write_xdrop,
            num_warps=_SWIGLU_NUM_WARPS,
        )
        return
    g = gu2d[:, :inter].float()
    u = gu2d[:, inter:].float()
    s_cast = ((g * torch.sigmoid(g)) * u).to(y_out.dtype)
    if write_y:
        y_out.copy_(s_cast)
    if write_xdrop:
        mask = _cpu_philox_keep_mask(n_rows * inter, dropout_p, seed).view(n_rows, inter)
        x_drop = torch.where(mask, s_cast.float() * float(inv_keep_scaled), 0.0).to(xdrop_out.dtype)
        xdrop_out.copy_(x_drop)


def _swiglu_packed_philox_bwd(
    gu2d: torch.Tensor,
    d_swiglu: torch.Tensor,
    d_drop: torch.Tensor,
    dgu2d: torch.Tensor,
    inter: int,
    n_rows: int,
    dropout_p: float,
    inv_keep_scaled: float,
    seed: int,
    *,
    has_drop: bool,
) -> None:
    """Compute packed SwiGLU backward (optionally fusing Philox dropout backward) on CUDA Triton or CPU fallback."""
    if n_rows == 0:
        return
    if gu2d.is_cuda:
        grid = (triton.cdiv(n_rows, _SWIGLU_ROWS_PER_PROGRAM), triton.cdiv(inter, _SWIGLU_BLOCK))
        _mg_swiglu_packed_philox_bwd_kernel[grid](
            gu2d,
            d_swiglu,
            d_drop,
            dgu2d,
            gu2d.stride(0),
            d_swiglu.stride(0),
            d_drop.stride(0),
            dgu2d.stride(0),
            inter,
            n_rows,
            _prob_to_u32(dropout_p) if has_drop else 0,
            float(inv_keep_scaled),
            int(seed),
            BLOCK=_SWIGLU_BLOCK,
            QUARTER=_SWIGLU_QUARTER,
            ROWS_PER_PROGRAM=_SWIGLU_ROWS_PER_PROGRAM,
            N_ROUNDS=_PHILOX_ROUNDS,
            HAS_DROP=has_drop,
            num_warps=_SWIGLU_NUM_WARPS,
        )
        return
    g = gu2d[:, :inter].float()
    u = gu2d[:, inter:].float()
    ds = d_swiglu.float()
    if has_drop:
        mask = _cpu_philox_keep_mask(n_rows * inter, dropout_p, seed).view(n_rows, inter)
        ds = ds + torch.where(mask, d_drop.float() * float(inv_keep_scaled), 0.0)
    sig = torch.sigmoid(g)
    silu = g * sig
    du = ds * silu
    dg = ds * u * sig * (1.0 + g * (1.0 - sig))
    dgu2d[:, :inter].copy_(dg.to(dgu2d.dtype))
    dgu2d[:, inter:].copy_(du.to(dgu2d.dtype))


def _block_r_for_rank(r: int) -> int:
    return min(64, max(16, triton.next_power_of_2(r)))


def _fused_philox_lora_a_fwd_1x(
    x2d: torch.Tensor, a1: torch.Tensor, s1: float, p1: float, seed1: int
) -> torch.Tensor:
    m, k = x2d.shape
    r = a1.shape[0]
    h1 = torch.empty((m, r), device=x2d.device, dtype=x2d.dtype)
    has_drop1, thresh1, scale1, s1_i = _branch_fused_params(s1, p1, seed1)
    block_m = 32 if m <= 4096 else 64
    block_k = 64
    block_r = _block_r_for_rank(r)
    grid = (triton.cdiv(m, block_m), triton.cdiv(r, block_r))
    _fused_philox_lora_a_fwd_1x_kernel[grid](
        x2d,
        a1,
        h1,
        m,
        k,
        r,
        k // 4,
        x2d.stride(0),
        x2d.stride(1),
        a1.stride(0),
        a1.stride(1),
        h1.stride(0),
        h1.stride(1),
        thresh1,
        scale1,
        s1_i,
        HAS_DROP1=has_drop1,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=4,
        num_stages=3,
    )
    return h1


def _fused_philox_lora_a_fwd_2x(
    x2d: torch.Tensor,
    a1: torch.Tensor,
    s1: float,
    p1: float,
    seed1: int,
    a2: torch.Tensor,
    s2: float,
    p2: float,
    seed2: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x2d.shape
    r = a1.shape[0]
    h1 = torch.empty((m, r), device=x2d.device, dtype=x2d.dtype)
    h2 = torch.empty((m, r), device=x2d.device, dtype=x2d.dtype)
    has_drop1, thresh1, scale1, s1_i = _branch_fused_params(s1, p1, seed1)
    has_drop2, thresh2, scale2, s2_i = _branch_fused_params(s2, p2, seed2)
    block_m = 32 if m <= 4096 else 64
    block_k = 64
    block_r = _block_r_for_rank(r)
    grid = (triton.cdiv(m, block_m), triton.cdiv(r, block_r))
    _fused_philox_lora_a_fwd_2x_kernel[grid](
        x2d,
        a1,
        h1,
        a2,
        h2,
        m,
        k,
        r,
        k // 4,
        x2d.stride(0),
        x2d.stride(1),
        a1.stride(0),
        a1.stride(1),
        h1.stride(0),
        h1.stride(1),
        a2.stride(0),
        a2.stride(1),
        h2.stride(0),
        h2.stride(1),
        thresh1,
        scale1,
        s1_i,
        thresh2,
        scale2,
        s2_i,
        HAS_DROP1=has_drop1,
        HAS_DROP2=has_drop2,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=4,
        num_stages=3,
    )
    return h1, h2


def _fused_philox_lora_a_fwd_3x(
    x2d: torch.Tensor,
    a1: torch.Tensor,
    s1: float,
    p1: float,
    seed1: int,
    a2: torch.Tensor,
    s2: float,
    p2: float,
    seed2: int,
    a3: torch.Tensor,
    s3: float,
    p3: float,
    seed3: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x2d.shape
    r = a1.shape[0]
    h1 = torch.empty((m, r), device=x2d.device, dtype=x2d.dtype)
    h2 = torch.empty((m, r), device=x2d.device, dtype=x2d.dtype)
    h3 = torch.empty((m, r), device=x2d.device, dtype=x2d.dtype)
    has_drop1, thresh1, scale1, s1_i = _branch_fused_params(s1, p1, seed1)
    has_drop2, thresh2, scale2, s2_i = _branch_fused_params(s2, p2, seed2)
    has_drop3, thresh3, scale3, s3_i = _branch_fused_params(s3, p3, seed3)
    block_m = 32 if m <= 4096 else 64
    block_k = 64
    block_r = _block_r_for_rank(r)
    grid = (triton.cdiv(m, block_m), triton.cdiv(r, block_r))
    _fused_philox_lora_a_fwd_3x_kernel[grid](
        x2d,
        a1,
        h1,
        a2,
        h2,
        a3,
        h3,
        m,
        k,
        r,
        k // 4,
        x2d.stride(0),
        x2d.stride(1),
        a1.stride(0),
        a1.stride(1),
        h1.stride(0),
        h1.stride(1),
        a2.stride(0),
        a2.stride(1),
        h2.stride(0),
        h2.stride(1),
        a3.stride(0),
        a3.stride(1),
        h3.stride(0),
        h3.stride(1),
        thresh1,
        scale1,
        s1_i,
        thresh2,
        scale2,
        s2_i,
        thresh3,
        scale3,
        s3_i,
        HAS_DROP1=has_drop1,
        HAS_DROP2=has_drop2,
        HAS_DROP3=has_drop3,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=4,
        num_stages=3,
    )
    return h1, h2, h3


def _da_bwd_split_params(m: int, block_m: int) -> tuple[int, int]:
    if m >= 512:
        rows_per_split = triton.cdiv(triton.cdiv(m, 8), block_m) * block_m
        split_m = triton.cdiv(m, rows_per_split)
        return split_m, rows_per_split
    return 1, m


def _fused_philox_lora_da_bwd_1x(
    x2d: torch.Tensor, dh1: torch.Tensor, a1: torch.Tensor, s1: float, p1: float, seed1: int
) -> torch.Tensor:
    m, k = x2d.shape
    r = a1.shape[0]
    block_m, block_k = 64, 64
    block_r = _block_r_for_rank(r)
    split_m, rows_per_split = _da_bwd_split_params(m, block_m)
    has_drop1, thresh1, scale1, s1_i = _branch_fused_params(s1, p1, seed1)
    if split_m == 1:
        da1_buf = torch.empty((r, k), device=x2d.device, dtype=a1.dtype)
        stride_s, stride_r, stride_k = 0, da1_buf.stride(0), da1_buf.stride(1)
    else:
        da1_buf = torch.empty((split_m, r, k), device=x2d.device, dtype=torch.float32)
        stride_s, stride_r, stride_k = da1_buf.stride(0), da1_buf.stride(1), da1_buf.stride(2)
    grid = (triton.cdiv(k, block_k), split_m, triton.cdiv(r, block_r))
    _fused_philox_lora_da_bwd_1x_kernel[grid](
        x2d,
        dh1,
        da1_buf,
        m,
        k,
        r,
        k // 4,
        rows_per_split,
        x2d.stride(0),
        x2d.stride(1),
        dh1.stride(0),
        dh1.stride(1),
        stride_s,
        stride_r,
        stride_k,
        thresh1,
        scale1,
        s1_i,
        HAS_DROP1=has_drop1,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=4,
        num_stages=2,
    )
    return da1_buf if split_m == 1 else da1_buf.sum(dim=0).to(a1.dtype)


def _fused_philox_lora_da_bwd_2x(
    x2d: torch.Tensor,
    dh1: torch.Tensor,
    a1: torch.Tensor,
    s1: float,
    p1: float,
    seed1: int,
    dh2: torch.Tensor,
    a2: torch.Tensor,
    s2: float,
    p2: float,
    seed2: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x2d.shape
    r = a1.shape[0]
    block_m, block_k = 64, 64
    block_r = _block_r_for_rank(r)
    split_m, rows_per_split = _da_bwd_split_params(m, block_m)
    has_drop1, thresh1, scale1, s1_i = _branch_fused_params(s1, p1, seed1)
    has_drop2, thresh2, scale2, s2_i = _branch_fused_params(s2, p2, seed2)
    if split_m == 1:
        da1_buf = torch.empty((r, k), device=x2d.device, dtype=a1.dtype)
        da2_buf = torch.empty((r, k), device=x2d.device, dtype=a2.dtype)
        s1_s, s1_r, s1_k = 0, da1_buf.stride(0), da1_buf.stride(1)
        s2_s, s2_r, s2_k = 0, da2_buf.stride(0), da2_buf.stride(1)
    else:
        da1_buf = torch.empty((split_m, r, k), device=x2d.device, dtype=torch.float32)
        da2_buf = torch.empty((split_m, r, k), device=x2d.device, dtype=torch.float32)
        s1_s, s1_r, s1_k = da1_buf.stride(0), da1_buf.stride(1), da1_buf.stride(2)
        s2_s, s2_r, s2_k = da2_buf.stride(0), da2_buf.stride(1), da2_buf.stride(2)
    grid = (triton.cdiv(k, block_k), split_m, triton.cdiv(r, block_r))
    _fused_philox_lora_da_bwd_2x_kernel[grid](
        x2d,
        dh1,
        da1_buf,
        dh2,
        da2_buf,
        m,
        k,
        r,
        k // 4,
        rows_per_split,
        x2d.stride(0),
        x2d.stride(1),
        dh1.stride(0),
        dh1.stride(1),
        s1_s,
        s1_r,
        s1_k,
        dh2.stride(0),
        dh2.stride(1),
        s2_s,
        s2_r,
        s2_k,
        thresh1,
        scale1,
        s1_i,
        thresh2,
        scale2,
        s2_i,
        HAS_DROP1=has_drop1,
        HAS_DROP2=has_drop2,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=4,
        num_stages=2,
    )
    if split_m == 1:
        return da1_buf, da2_buf
    return da1_buf.sum(dim=0).to(a1.dtype), da2_buf.sum(dim=0).to(a2.dtype)


def _fused_philox_lora_da_bwd_3x(
    x2d: torch.Tensor,
    dh1: torch.Tensor,
    a1: torch.Tensor,
    s1: float,
    p1: float,
    seed1: int,
    dh2: torch.Tensor,
    a2: torch.Tensor,
    s2: float,
    p2: float,
    seed2: int,
    dh3: torch.Tensor,
    a3: torch.Tensor,
    s3: float,
    p3: float,
    seed3: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x2d.shape
    r = a1.shape[0]
    block_m, block_k = 64, 64
    block_r = _block_r_for_rank(r)
    split_m, rows_per_split = _da_bwd_split_params(m, block_m)
    has_drop1, thresh1, scale1, s1_i = _branch_fused_params(s1, p1, seed1)
    has_drop2, thresh2, scale2, s2_i = _branch_fused_params(s2, p2, seed2)
    has_drop3, thresh3, scale3, s3_i = _branch_fused_params(s3, p3, seed3)
    if split_m == 1:
        da1_buf = torch.empty((r, k), device=x2d.device, dtype=a1.dtype)
        da2_buf = torch.empty((r, k), device=x2d.device, dtype=a2.dtype)
        da3_buf = torch.empty((r, k), device=x2d.device, dtype=a3.dtype)
        s1_s, s1_r, s1_k = 0, da1_buf.stride(0), da1_buf.stride(1)
        s2_s, s2_r, s2_k = 0, da2_buf.stride(0), da2_buf.stride(1)
        s3_s, s3_r, s3_k = 0, da3_buf.stride(0), da3_buf.stride(1)
    else:
        da1_buf = torch.empty((split_m, r, k), device=x2d.device, dtype=torch.float32)
        da2_buf = torch.empty((split_m, r, k), device=x2d.device, dtype=torch.float32)
        da3_buf = torch.empty((split_m, r, k), device=x2d.device, dtype=torch.float32)
        s1_s, s1_r, s1_k = da1_buf.stride(0), da1_buf.stride(1), da1_buf.stride(2)
        s2_s, s2_r, s2_k = da2_buf.stride(0), da2_buf.stride(1), da2_buf.stride(2)
        s3_s, s3_r, s3_k = da3_buf.stride(0), da3_buf.stride(1), da3_buf.stride(2)
    grid = (triton.cdiv(k, block_k), split_m, triton.cdiv(r, block_r))
    _fused_philox_lora_da_bwd_3x_kernel[grid](
        x2d,
        dh1,
        da1_buf,
        dh2,
        da2_buf,
        dh3,
        da3_buf,
        m,
        k,
        r,
        k // 4,
        rows_per_split,
        x2d.stride(0),
        x2d.stride(1),
        dh1.stride(0),
        dh1.stride(1),
        s1_s,
        s1_r,
        s1_k,
        dh2.stride(0),
        dh2.stride(1),
        s2_s,
        s2_r,
        s2_k,
        dh3.stride(0),
        dh3.stride(1),
        s3_s,
        s3_r,
        s3_k,
        thresh1,
        scale1,
        s1_i,
        thresh2,
        scale2,
        s2_i,
        thresh3,
        scale3,
        s3_i,
        HAS_DROP1=has_drop1,
        HAS_DROP2=has_drop2,
        HAS_DROP3=has_drop3,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=4,
        num_stages=2,
    )
    if split_m == 1:
        return da1_buf, da2_buf, da3_buf
    return da1_buf.sum(dim=0).to(a1.dtype), da2_buf.sum(dim=0).to(a2.dtype), da3_buf.sum(dim=0).to(a3.dtype)


def _fused_philox_lora_da_bwd_many(
    x2d: torch.Tensor,
    branches: list[tuple[torch.Tensor, torch.Tensor, float, float, int]],
) -> list[torch.Tensor]:
    """Compute ``dA_j`` for 1-3 active LoRA branches reading ``x2d`` once when ranks match."""
    n = len(branches)
    if n == 0:
        return []
    if n == 1:
        dh1, a1, s1, p1, seed1 = branches[0]
        return [_fused_philox_lora_da_bwd_1x(x2d, dh1, a1, s1, p1, seed1)]
    if n == 2 and branches[0][1].shape[0] == branches[1][1].shape[0]:
        (dh1, a1, s1, p1, seed1), (dh2, a2, s2, p2, seed2) = branches
        return list(_fused_philox_lora_da_bwd_2x(x2d, dh1, a1, s1, p1, seed1, dh2, a2, s2, p2, seed2))
    if n == 3 and branches[0][1].shape[0] == branches[1][1].shape[0] == branches[2][1].shape[0]:
        (dh1, a1, s1, p1, seed1), (dh2, a2, s2, p2, seed2), (dh3, a3, s3, p3, seed3) = branches
        return list(
            _fused_philox_lora_da_bwd_3x(
                x2d, dh1, a1, s1, p1, seed1, dh2, a2, s2, p2, seed2, dh3, a3, s3, p3, seed3
            )
        )
    return [_fused_philox_lora_da_bwd_1x(x2d, dh, a, s, p, seed) for dh, a, s, p, seed in branches]


def _fused_philox_lora_dx_add_inplace(
    dx2d: torch.Tensor,
    branches: list[tuple[torch.Tensor, torch.Tensor, float, float, int]],
) -> None:
    """In-place ``dx2d += sum_j philox_mask(dh_j @ A_j) * (scaling_j * inv_keep_j)`` in one Triton launch."""
    num_branches = len(branches)
    if num_branches == 0 or dx2d.numel() == 0:
        return
    m, k = dx2d.shape
    dh1, a1, s1, p1, seed1 = branches[0]
    has_drop1, thresh1, scale1, s1_i = _branch_fused_params(s1, p1, seed1)
    r1 = a1.shape[0]
    br1 = _block_r_for_rank(r1)

    if num_branches >= 2:
        dh2, a2, s2, p2, seed2 = branches[1]
        has_drop2, thresh2, scale2, s2_i = _branch_fused_params(s2, p2, seed2)
        r2 = a2.shape[0]
        br2 = _block_r_for_rank(r2)
    else:
        dh2, a2, has_drop2, thresh2, scale2, s2_i, r2, br2 = dh1, a1, False, 0, 0.0, 0, r1, br1

    if num_branches >= 3:
        dh3, a3, s3, p3, seed3 = branches[2]
        has_drop3, thresh3, scale3, s3_i = _branch_fused_params(s3, p3, seed3)
        r3 = a3.shape[0]
        br3 = _block_r_for_rank(r3)
    else:
        dh3, a3, has_drop3, thresh3, scale3, s3_i, r3, br3 = dh1, a1, False, 0, 0.0, 0, r1, br1

    block_m, block_k = 64, 64
    grid = (triton.cdiv(m, block_m), triton.cdiv(k, block_k))
    _fused_philox_lora_dx_add_kernel[grid](
        dx2d,
        dh1,
        a1,
        dh2,
        a2,
        dh3,
        a3,
        m,
        k,
        r1,
        r2,
        r3,
        k // 4,
        dx2d.stride(0),
        dx2d.stride(1),
        dh1.stride(0),
        dh1.stride(1),
        a1.stride(0),
        a1.stride(1),
        dh2.stride(0),
        dh2.stride(1),
        a2.stride(0),
        a2.stride(1),
        dh3.stride(0),
        dh3.stride(1),
        a3.stride(0),
        a3.stride(1),
        thresh1,
        scale1,
        s1_i,
        thresh2,
        scale2,
        s2_i,
        thresh3,
        scale3,
        s3_i,
        NUM_BRANCHES=num_branches,
        HAS_DROP1=has_drop1,
        HAS_DROP2=has_drop2,
        HAS_DROP3=has_drop3,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R1=br1,
        BLOCK_R2=br2,
        BLOCK_R3=br3,
        N_ROUNDS=_PHILOX_ROUNDS,
        num_warps=4,
        num_stages=2,
    )


class _PhiloxDropoutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
        ctx.p = float(p)
        ctx.seed = int(seed)
        return _philox_dropout(x, ctx.p, ctx.seed)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        return _philox_dropout(dy, ctx.p, ctx.seed), None, None


def philox_dropout_cuda(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Autograd-compatible deterministic Philox dropout helper (for CUDA parity tests)."""
    if p <= 0.0 or seed < 0:
        return x
    if not (_HAS_TRITON and x.is_cuda):
        raise RuntimeError("philox_dropout_cuda requires Triton and a CUDA tensor.")
    return _PhiloxDropoutFn.apply(x, float(p), int(seed))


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
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False) or getattr(mod, "fan_in_fan_out", False):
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
        or not _is_fused_lora_device_ok(w)
        or w.requires_grad
        or isinstance(w, DTensor)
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
        or not _is_fused_lora_device_ok(a)
        or not _is_fused_lora_device_ok(b)
        or a.dtype != w.dtype
        or b.dtype != w.dtype
        or a.device != w.device
        or b.device != w.device
        or isinstance(a, DTensor)
        or isinstance(b, DTensor)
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
    stale_kconcat_attr: str | None = None,
) -> tuple[torch.Tensor, tuple[int, ...]] | None:
    """Lazily concatenate frozen 2D base weights into one contiguous buffer with zero extra HBM.

    Re-binds each input parameter's ``.data`` to its contiguous dim-0 slice in ``packed`` so the old separate
    storages are immediately released and pointer identity validates the cache on subsequent steps.
    """
    if not base_weights:
        return None
    w0 = base_weights[0]
    if (
        w0.ndim != 2
        or w0.requires_grad
        or isinstance(w0, DTensor)
        or hasattr(w0, "_local_tensor")
        or w0.is_meta
        or (require_cuda and not _is_fused_lora_device_ok(w0))
    ):
        return None
    device = w0.device
    dtype = w0.dtype
    in_features = int(w0.shape[1])
    for w in base_weights[1:]:
        if (
            w.ndim != 2
            or w.requires_grad
            or isinstance(w, DTensor)
            or hasattr(w, "_local_tensor")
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
        packed._halo_no_offload = True
        expected_ptrs = tuple(w.data_ptr() for w in base_weights)
    if stale_kconcat_attr is not None and hasattr(owner, stale_kconcat_attr):
        setattr(owner, stale_kconcat_attr, None)
    setattr(owner, cache_attr, (packed, offsets, expected_ptrs))
    return packed, offsets


def _get_or_build_kconcat_weights(
    owner: nn.Module,
    cache_attr: str,
    base_weights: tuple[torch.Tensor, ...],
    lora_b_specs: tuple[tuple[int, torch.Tensor], ...],
    *,
    require_cuda: bool = True,
    stale_pack_attr: str | None = None,
) -> tuple[torch.Tensor, tuple[int, ...], tuple[int, ...]] | None:
    """Lazily build ``W_ext = [W_packed, B_block_diag]`` of shape ``[Out, In + r_total]`` with zero base-weight doubling.

    Storage-sharing invariant:
    - Re-binds every frozen plain ``base_weights[i].data`` to its view ``w_ext[s:e, :In]`` so the original standalone
      ``W`` storage is immediately freed. Across all 52 Muse-Glimmer 30B layers (``r=64``, BF16), the total extra HBM
      is only the narrow LoRA-B columns (~0.74 GiB) rather than a second ~53 GiB copy of the frozen weights.
    - Strictly refuses ``requires_grad=True``, ``DTensor``, ``_local_tensor``, meta, or custom tensor subclasses.
    - Tags ``w_ext._halo_no_offload = True`` so activation offloading never offloads frozen weights.
    - Refreshes only the narrow LoRA-B columns on every forward outside autograd backward/recompute (or whenever any
      ``(id(b), b.data_ptr(), b._version)`` changes), guaranteeing exact freshness under both PyTorch optimizers and
      Triton in-place optimizers (e.g. ``AdamWBF16``) while doing zero redundant copies during checkpoint recompute.
    """
    if not base_weights or not lora_b_specs:
        return None
    w0 = base_weights[0]
    if (
        w0.ndim != 2
        or w0.requires_grad
        or type(w0) not in (torch.Tensor, nn.Parameter)
        or type(w0.data) is not torch.Tensor
        or isinstance(w0, DTensor)
        or hasattr(w0, "_local_tensor")
        or w0.is_meta
        or (require_cuda and not _is_fused_lora_device_ok(w0))
    ):
        return None
    device = w0.device
    dtype = w0.dtype
    in_features = int(w0.shape[1])
    for w in base_weights[1:]:
        if (
            w.ndim != 2
            or w.requires_grad
            or type(w) not in (torch.Tensor, nn.Parameter)
            or type(w.data) is not torch.Tensor
            or isinstance(w, DTensor)
            or hasattr(w, "_local_tensor")
            or w.is_meta
            or w.device != device
            or w.dtype != dtype
            or int(w.shape[1]) != in_features
        ):
            return None

    r_offsets_list: list[int] = [0]
    seen_w_idx: set[int] = set()
    for w_idx, b in lora_b_specs:
        if (
            w_idx < 0
            or w_idx >= len(base_weights)
            or w_idx in seen_w_idx
            or b.ndim != 2
            or b.device != device
            or b.dtype != dtype
            or isinstance(b, DTensor)
            or hasattr(b, "_local_tensor")
            or b.is_meta
            or int(b.shape[0]) != int(base_weights[w_idx].shape[0])
            or int(b.shape[1]) <= 0
        ):
            return None
        seen_w_idx.add(w_idx)
        r_offsets_list.append(r_offsets_list[-1] + int(b.shape[1]))

    r_offsets = tuple(r_offsets_list)
    r_total = r_offsets[-1]
    k_ext = in_features + r_total
    if w0.is_cuda and (k_ext % 8) != 0:
        return None

    offsets_list: list[int] = [0]
    for w in base_weights:
        offsets_list.append(offsets_list[-1] + int(w.shape[0]))
    total_out = offsets_list[-1]
    offsets = tuple(offsets_list)

    cur_b_meta = tuple((id(b), b.data_ptr(), b._version) for _, b in lora_b_specs)
    cached = getattr(owner, cache_attr, None)
    if cached is not None:
        w_ext, c_offsets, c_r_offsets, expected_w_ptrs, expected_b_meta = cached
        if (
            len(expected_w_ptrs) == len(base_weights)
            and c_offsets == offsets
            and c_r_offsets == r_offsets
            and w_ext.device == device
            and w_ext.dtype == dtype
            and w_ext.shape == (total_out, k_ext)
            and all(w.data_ptr() == ptr for w, ptr in zip(base_weights, expected_w_ptrs, strict=True))
        ):
            in_recompute = torch._C._current_graph_task_id() != -1
            if not (in_recompute and cur_b_meta == expected_b_meta):
                with torch.no_grad():
                    for b_idx, (w_idx, b) in enumerate(lora_b_specs):
                        s, e = offsets[w_idx], offsets[w_idx + 1]
                        cs, ce = in_features + r_offsets[b_idx], in_features + r_offsets[b_idx + 1]
                        w_ext[s:e, cs:ce].copy_(b)
                if cur_b_meta != expected_b_meta:
                    setattr(owner, cache_attr, (w_ext, offsets, r_offsets, expected_w_ptrs, cur_b_meta))
            return w_ext, offsets, r_offsets

    with torch.no_grad():
        w_ext = torch.empty((total_out, k_ext), device=device, dtype=dtype)
        w_ext[:, in_features:].zero_()
        for idx, w in enumerate(base_weights):
            s, e = offsets[idx], offsets[idx + 1]
            w_ext[s:e, :in_features].copy_(w)
            w.data = w_ext[s:e, :in_features]
        for b_idx, (w_idx, b) in enumerate(lora_b_specs):
            s, e = offsets[w_idx], offsets[w_idx + 1]
            cs, ce = in_features + r_offsets[b_idx], in_features + r_offsets[b_idx + 1]
            w_ext[s:e, cs:ce].copy_(b)
        w_ext._halo_no_offload = True
        expected_w_ptrs = tuple(w.data_ptr() for w in base_weights)
    if stale_pack_attr is not None and hasattr(owner, stale_pack_attr):
        setattr(owner, stale_pack_attr, None)
    setattr(owner, cache_attr, (w_ext, offsets, r_offsets, expected_w_ptrs, cur_b_meta))
    return w_ext, offsets, r_offsets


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
        use_fused_mm = _can_use_fused_lora_matmul(x2d, (a,))
        saved_x_drop: torch.Tensor | None = None
        fwd_stream = _get_lora_fwd_stream(x2d.device, x2d.shape[0]) if not use_fused_mm else None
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
            if use_fused_mm:
                h = _fused_philox_lora_a_fwd_1x(x2d, a, scaling, dropout_p, seed)
                y2d.addmm_(h, b.t(), beta=1.0, alpha=1.0)
                _COUNTS["fused_lora_matmul"] += 1
            elif seed >= 0:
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
        ctx._w = w
        ctx.save_for_backward(x2d, a, b, h, saved_x_drop)
        ctx.meta = (orig_shape, n, float(scaling), float(dropout_p), seed, use_fused_mm)
        return y2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, a, b, h, saved_x_drop = ctx.saved_tensors
        w = ctx._w
        orig_shape, n, scaling, dropout_p, seed, used_fused_mm = ctx.meta
        dy2d = dy.reshape(-1, n)
        if dy2d.stride(1) != 1:
            dy2d = dy2d.contiguous()

        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[2]
        needs_b = ctx.needs_input_grad[3]

        if used_fused_mm:
            db = torch.mm(dy2d.t(), h) if needs_b else None
            dh = torch.mm(dy2d, b) if (needs_x or needs_a) else None
            da = _fused_philox_lora_da_bwd_1x(x2d, dh, a, scaling, dropout_p, seed) if needs_a else None
            dx = None
            if needs_x:
                dx2d = torch.mm(dy2d, w)
                _fused_philox_lora_dx_add_inplace(dx2d, [(dh, a, scaling, dropout_p, seed)])
                dx = dx2d.view(orig_shape)
            return dx, None, da, db, None, None, None

        pre_scaled = seed >= 0
        wgrad_stream = (
            _get_lora_wgrad_stream(dy2d.device, dy2d.shape[0]) if (needs_x and (needs_a or needs_b)) else None
        )
        if wgrad_stream is not None:
            main_stream = torch.cuda.current_stream(dy2d.device)
            ready_evt, done_evt = _next_lora_stream_events(dy2d.device)
            ready_evt.record(main_stream)

            # Critical path: launch heavy frozen-base dX GEMM on main_stream first.
            dx2d = torch.mm(dy2d, w)

            # Concurrently on wgrad_stream: compute dB, dH, dA, and (when dropout active) d_drop behind base dX.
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


class _FusedLoRALinearKConcatFn(torch.autograd.Function):
    """Exact BF16 LoRA-B K-concatenation: ``Y = [x, h] @ [W, B]^T`` and ``[dX, dH] = dY @ [W, B]``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_ext: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        n = w_ext.shape[0]
        r = a.shape[0]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = x2d.shape[0]

        seed = _next_philox_seed() if (training and dropout_p > 0.0) else -1
        saved_x_drop: torch.Tensor | None = None
        if m == 0:
            y2d = torch.empty((0, n), device=x2d.device, dtype=x2d.dtype)
            h = torch.empty((0, r), device=x2d.device, dtype=x2d.dtype)
        else:
            if seed >= 0:
                x_drop = _philox_dropout(x2d, dropout_p, seed, scale=scaling)
                h = torch.mm(x_drop, a.t())
                if _should_save_xdrop():
                    saved_x_drop = x_drop
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_drop
            else:
                h = torch.mm(x2d, a.t())
                if scaling != 1.0:
                    h.mul_(scaling)
            x_ext = torch.cat((x2d, h), dim=-1)
            y2d = torch.mm(x_ext, w_ext.t())
            del x_ext

        _COUNTS["single_linear"] += 1
        ctx._w_ext = w_ext
        ctx.save_for_backward(x2d, a, b, h, saved_x_drop)
        ctx.meta = (orig_shape, k, n, r, float(scaling), float(dropout_p), seed)
        return y2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, a, b, h, saved_x_drop = ctx.saved_tensors
        w_ext = ctx._w_ext
        orig_shape, k, n, _r, scaling, dropout_p, seed = ctx.meta
        dy2d = dy.reshape(-1, n)
        if dy2d.stride(1) != 1:
            dy2d = dy2d.contiguous()
        m = dy2d.shape[0]

        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[2]
        needs_b = ctx.needs_input_grad[3]

        if m == 0:
            dx = torch.empty(orig_shape, device=dy2d.device, dtype=dy2d.dtype) if needs_x else None
            da = torch.zeros_like(a) if needs_a else None
            db = torch.zeros_like(b) if needs_b else None
            return dx, None, da, db, None, None, None

        if needs_x:
            wgrad_stream = _get_lora_wgrad_stream(dy2d.device, m) if needs_b else None
            if wgrad_stream is not None:
                main_stream = torch.cuda.current_stream(dy2d.device)
                ready_evt, done_evt = _next_lora_stream_events(dy2d.device)
                ready_evt.record(main_stream)
                dx_ext = torch.mm(dy2d, w_ext)
                with torch.cuda.stream(wgrad_stream):
                    wgrad_stream.wait_event(ready_evt)
                    dy2d.record_stream(wgrad_stream)
                    h.record_stream(wgrad_stream)
                    db = torch.mm(dy2d.t(), h)
                    done_evt.record(wgrad_stream)
            else:
                dx_ext = torch.mm(dy2d, w_ext)
                db = torch.mm(dy2d.t(), h) if needs_b else None

            dh_raw = dx_ext[:, k:]
            dh = dh_raw.contiguous() if (seed >= 0 or scaling == 1.0) else (dh_raw * scaling)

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

            if seed >= 0:
                d_drop = torch.mm(dh, a)
                dx2d = _philox_dropout_bwd_add_out(dx_ext[:, :k], d_drop, dropout_p, seed, scale=scaling)
                del d_drop, dx_ext
            else:
                dx2d = dx_ext[:, :k].contiguous()
                del dx_ext
                dx2d.addmm_(dh, a, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

            if wgrad_stream is not None:
                main_stream.wait_event(done_evt)
                db.record_stream(main_stream)
                _COUNTS["wgrad_stream_overlaps"] += 1
            return dx, None, da, db, None, None, None

        db = torch.mm(dy2d.t(), h) if needs_b else None
        da = None
        if needs_a:
            dh = torch.mm(dy2d, b)
            if seed < 0 and scaling != 1.0:
                dh.mul_(scaling)
            if saved_x_drop is not None:
                da = torch.mm(dh.t(), saved_x_drop)
            elif seed >= 0:
                x_drop = _philox_dropout(x2d, dropout_p, seed, scale=scaling)
                da = torch.mm(dh.t(), x_drop)
                del x_drop
            else:
                da = torch.mm(dh.t(), x2d)
        return None, None, da, db, None, None, None


def fused_lora_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run a single PEFT LoRA linear via stateless Philox dropout + K-concat (or ``addmm_``), or fall back to ``mod(x)``."""
    if not (
        _HAS_TRITON
        and fused_lora_enabled()
        and _is_fused_lora_device_ok(x)
        and torch.is_grad_enabled()
        and not isinstance(x, DTensor)
    ):
        return mod(x)
    extracted = _extract_single_lora(mod)
    if extracted is None:
        return mod(x)
    w, a, b, scaling, dropout_p, training = extracted
    if x.dtype != w.dtype or x.device != w.device or x.shape[-1] != w.shape[1]:
        return mod(x)
    if fused_lora_kconcat_enabled() and not fused_lora_matmul_enabled():
        kc = _get_or_build_kconcat_weights(mod, "_halo_kconcat_linear", (w,), ((0, b),))
        if kc is not None:
            w_ext, _offsets, _r_offsets = kc
            return _FusedLoRALinearKConcatFn.apply(x, w_ext, a, b, scaling, dropout_p, training)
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
        use_fused_mm = _can_use_fused_lora_matmul(x2d, (a_g, a_u))
        saved_xdg: torch.Tensor | None = None
        saved_xdu: torch.Tensor | None = None
        fwd_stream = _get_lora_fwd_stream(x2d.device, x2d.shape[0]) if not use_fused_mm else None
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
            if use_fused_mm:
                if a_g.shape[0] == a_u.shape[0]:
                    h_g, h_u = _fused_philox_lora_a_fwd_2x(x2d, a_g, s_g, p_g, seed_g, a_u, s_u, p_u, seed_u)
                else:
                    h_g = _fused_philox_lora_a_fwd_1x(x2d, a_g, s_g, p_g, seed_g)
                    h_u = _fused_philox_lora_a_fwd_1x(x2d, a_u, s_u, p_u, seed_u)
                gu[:, :inter_size].addmm_(h_g, b_g.t(), beta=1.0, alpha=1.0)
                gu[:, inter_size:].addmm_(h_u, b_u.t(), beta=1.0, alpha=1.0)
                _COUNTS["fused_lora_matmul"] += 1
            else:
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
        ctx._w_packed = w_packed
        ctx.save_for_backward(x2d, a_g, b_g, h_g, a_u, b_u, h_u, saved_xdg, saved_xdu)
        ctx.meta = (orig_shape, inter_size, float(s_g), float(p_g), seed_g, float(s_u), float(p_u), seed_u, use_fused_mm)
        return gu.view(*orig_shape[:-1], 2 * inter_size)

    @staticmethod
    def backward(ctx, dgu: torch.Tensor):
        x2d, a_g, b_g, h_g, a_u, b_u, h_u, saved_xdg, saved_xdu = ctx.saved_tensors
        w_packed = ctx._w_packed
        orig_shape, inter_size, s_g, p_g, seed_g, s_u, p_u, seed_u, used_fused_mm = ctx.meta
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

        if used_fused_mm:
            db_g = torch.mm(dg.t(), h_g) if needs_bg else None
            db_u = torch.mm(du.t(), h_u) if needs_bu else None
            d_hg = torch.mm(dg, b_g) if (needs_x or needs_ag) else None
            d_hu = torch.mm(du, b_u) if (needs_x or needs_au) else None

            da_g = None
            da_u = None
            da_branches: list[tuple[torch.Tensor, torch.Tensor, float, float, int]] = []
            da_slots: list[str] = []
            if needs_ag:
                da_branches.append((d_hg, a_g, s_g, p_g, seed_g))
                da_slots.append("g")
            if needs_au:
                da_branches.append((d_hu, a_u, s_u, p_u, seed_u))
                da_slots.append("u")
            if da_branches:
                da_outs = _fused_philox_lora_da_bwd_many(x2d, da_branches)
                for slot, da_val in zip(da_slots, da_outs, strict=True):
                    if slot == "g":
                        da_g = da_val
                    else:
                        da_u = da_val

            dx = None
            if needs_x:
                dx2d = torch.mm(dgu2d, w_packed)
                _fused_philox_lora_dx_add_inplace(
                    dx2d, [(d_hg, a_g, s_g, p_g, seed_g), (d_hu, a_u, s_u, p_u, seed_u)]
                )
                dx = dx2d.view(orig_shape)

            return dx, None, da_g, db_g, None, None, None, da_u, db_u, None, None, None, None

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

            # Critical path: launch packed 2*inter frozen-base dX GEMM on main_stream first.
            dx2d = torch.mm(dgu2d, w_packed)

            # Concurrently on wgrad_stream: compute dB_g/u, dH_g/u, dA_g/u, and d_drop_g/u behind base dX.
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
                _philox_dual_dropout_bwd_add_inplace(
                    dx2d, d_drop_g, p_g, seed_g, d_drop_u, p_u, seed_u, s_g, s_u
                )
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
                _philox_dual_dropout_bwd_add_inplace(
                    dx2d, d_drop_g, p_g, seed_g, d_drop_u, p_u, seed_u, s_g, s_u
                )
                del d_drop_g, d_drop_u
            else:
                dx2d.addmm_(d_hg, a_g, beta=1.0, alpha=1.0)
                dx2d.addmm_(d_hu, a_u, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

        return dx, None, da_g, db_g, None, None, None, da_u, db_u, None, None, None, None


class _FusedPackedGateUpLoRAKConcatFn(torch.autograd.Function):
    """Exact BF16 packed Gate+Up LoRA-B K-concatenation eliminating 2× ``[N, I]`` RMW ``addmm_`` & ``dH`` GEMMs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_ext: torch.Tensor,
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
        r_g = a_g.shape[0]
        r_u = a_u.shape[0]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = x2d.shape[0]

        seed_g = _next_philox_seed() if (tr_g and p_g > 0.0) else -1
        seed_u = _next_philox_seed() if (tr_u and p_u > 0.0) else -1
        saved_xdg: torch.Tensor | None = None
        saved_xdu: torch.Tensor | None = None

        if m == 0:
            gu = torch.empty((0, 2 * inter_size), device=x2d.device, dtype=x2d.dtype)
            h_g = torch.empty((0, r_g), device=x2d.device, dtype=x2d.dtype)
            h_u = torch.empty((0, r_u), device=x2d.device, dtype=x2d.dtype)
        else:
            save_xdrop = _should_save_xdrop()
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
                    if s_g != 1.0:
                        h_g.mul_(s_g)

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
                    if s_u != 1.0:
                        h_u.mul_(s_u)

            x_ext = torch.cat((x2d, h_g, h_u), dim=-1)
            gu = torch.mm(x_ext, w_ext.t())
            del x_ext

        _COUNTS["packed_gate_up"] += 1
        ctx._w_ext = w_ext
        ctx.save_for_backward(x2d, a_g, b_g, h_g, a_u, b_u, h_u, saved_xdg, saved_xdu)
        ctx.meta = (orig_shape, k, inter_size, r_g, r_u, float(s_g), float(p_g), seed_g, float(s_u), float(p_u), seed_u)
        return gu.view(*orig_shape[:-1], 2 * inter_size)

    @staticmethod
    def backward(ctx, dgu: torch.Tensor):
        x2d, a_g, b_g, h_g, a_u, b_u, h_u, saved_xdg, saved_xdu = ctx.saved_tensors
        w_ext = ctx._w_ext
        orig_shape, k, inter_size, r_g, r_u, s_g, p_g, seed_g, s_u, p_u, seed_u = ctx.meta
        dgu2d = dgu.reshape(-1, 2 * inter_size)
        if dgu2d.stride(1) != 1:
            dgu2d = dgu2d.contiguous()
        m = dgu2d.shape[0]
        dg = dgu2d[:, :inter_size]
        du = dgu2d[:, inter_size:]

        needs_x = ctx.needs_input_grad[0]
        needs_ag = ctx.needs_input_grad[2]
        needs_bg = ctx.needs_input_grad[3]
        needs_au = ctx.needs_input_grad[7]
        needs_bu = ctx.needs_input_grad[8]

        if m == 0:
            dx = torch.empty(orig_shape, device=dgu2d.device, dtype=dgu2d.dtype) if needs_x else None
            da_g = torch.zeros_like(a_g) if needs_ag else None
            db_g = torch.zeros_like(b_g) if needs_bg else None
            da_u = torch.zeros_like(a_u) if needs_au else None
            db_u = torch.zeros_like(b_u) if needs_bu else None
            return dx, None, da_g, db_g, None, None, None, da_u, db_u, None, None, None, None

        if needs_x:
            wgrad_stream = _get_lora_wgrad_stream(dgu2d.device, m) if (needs_bg or needs_bu) else None
            if wgrad_stream is not None:
                main_stream = torch.cuda.current_stream(dgu2d.device)
                ready_evt, done_evt = _next_lora_stream_events(dgu2d.device)
                ready_evt.record(main_stream)
                dx_ext = torch.mm(dgu2d, w_ext)
                with torch.cuda.stream(wgrad_stream):
                    wgrad_stream.wait_event(ready_evt)
                    dgu2d.record_stream(wgrad_stream)
                    h_g.record_stream(wgrad_stream)
                    h_u.record_stream(wgrad_stream)
                    db_g = torch.mm(dg.t(), h_g) if needs_bg else None
                    db_u = torch.mm(du.t(), h_u) if needs_bu else None
                    done_evt.record(wgrad_stream)
            else:
                dx_ext = torch.mm(dgu2d, w_ext)
                db_g = torch.mm(dg.t(), h_g) if needs_bg else None
                db_u = torch.mm(du.t(), h_u) if needs_bu else None

            d_hg_raw = dx_ext[:, k : k + r_g]
            d_hu_raw = dx_ext[:, k + r_g : k + r_g + r_u]
            d_hg = d_hg_raw.contiguous() if (seed_g >= 0 or s_g == 1.0) else (d_hg_raw * s_g)
            d_hu = d_hu_raw.contiguous() if (seed_u >= 0 or s_u == 1.0) else (d_hu_raw * s_u)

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

            if seed_g >= 0 or seed_u >= 0:
                d_drop_g = torch.mm(d_hg, a_g)
                d_drop_u = torch.mm(d_hu, a_u)
                dx2d = _philox_dual_dropout_bwd_add_out(
                    dx_ext[:, :k], d_drop_g, p_g, seed_g, d_drop_u, p_u, seed_u, s_g, s_u
                )
                del d_drop_g, d_drop_u, dx_ext
            else:
                dx2d = dx_ext[:, :k].contiguous()
                del dx_ext
                dx2d.addmm_(d_hg, a_g, beta=1.0, alpha=1.0)
                dx2d.addmm_(d_hu, a_u, beta=1.0, alpha=1.0)
            dx = dx2d.view(orig_shape)

            if wgrad_stream is not None:
                main_stream.wait_event(done_evt)
                for t in (db_g, db_u):
                    if t is not None:
                        t.record_stream(main_stream)
                _COUNTS["wgrad_stream_overlaps"] += 1
            return dx, None, da_g, db_g, None, None, None, da_u, db_u, None, None, None, None

        db_g = torch.mm(dg.t(), h_g) if needs_bg else None
        db_u = torch.mm(du.t(), h_u) if needs_bu else None
        d_hg = (torch.mm(dg, b_g) if (seed_g >= 0 or s_g == 1.0) else torch.mm(dg, b_g).mul_(s_g)) if needs_ag else None
        d_hu = (torch.mm(du, b_u) if (seed_u >= 0 or s_u == 1.0) else torch.mm(du, b_u).mul_(s_u)) if needs_au else None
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
        return None, None, da_g, db_g, None, None, None, da_u, db_u, None, None, None, None


def fused_packed_gate_up_lora(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Compute packed ``[gate_proj(x), up_proj(x)]`` in one base GEMM + dual LoRA adapters, or return ``None``."""
    if not (
        _HAS_TRITON
        and fused_lora_enabled()
        and env_flag("HALO_MUSE_GLIMMER_PACKED_LORA", True)
        and _is_fused_lora_device_ok(x)
        and torch.is_grad_enabled()
        and not isinstance(x, DTensor)
    ):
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

    if fused_lora_kconcat_enabled() and not fused_lora_matmul_enabled():
        kc = _get_or_build_kconcat_weights(
            mlp,
            "_halo_kconcat_gate_up",
            (w_g, w_u),
            ((0, b_g), (1, b_u)),
            stale_pack_attr="_halo_packed_gate_up",
        )
        if kc is not None:
            w_ext, offsets, _r_offsets = kc
            return _FusedPackedGateUpLoRAKConcatFn.apply(
                x,
                w_ext,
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

    packed_res = _get_or_pack_weights(
        mlp,
        "_halo_packed_gate_up",
        (w_g, w_u),
        stale_kconcat_attr="_halo_kconcat_gate_up",
    )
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
        ctx.set_materialize_grads(False)
        orig_shape = x.shape
        k = orig_shape[-1]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        seed_q = _next_philox_seed() if (tr_q and p_q > 0.0) else -1
        seed_k = _next_philox_seed() if (tr_k and p_k > 0.0) else -1
        seed_v = _next_philox_seed() if (tr_v and p_v > 0.0) else -1
        use_fused_mm = _can_use_fused_lora_matmul(x2d, (a_q, a_k, a_v))
        saved_xdq: torch.Tensor | None = None
        saved_xdk: torch.Tensor | None = None
        saved_xdv: torch.Tensor | None = None
        fwd_stream = _get_lora_fwd_stream(x2d.device, x2d.shape[0]) if not use_fused_mm else None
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
            if use_fused_mm:
                if a_q.shape[0] == a_k.shape[0] == a_v.shape[0]:
                    h_q, h_k, h_v = _fused_philox_lora_a_fwd_3x(
                        x2d, a_q, s_q, p_q, seed_q, a_k, s_k, p_k, seed_k, a_v, s_v, p_v, seed_v
                    )
                else:
                    h_q = _fused_philox_lora_a_fwd_1x(x2d, a_q, s_q, p_q, seed_q)
                    h_k = _fused_philox_lora_a_fwd_1x(x2d, a_k, s_k, p_k, seed_k)
                    h_v = _fused_philox_lora_a_fwd_1x(x2d, a_v, s_v, p_v, seed_v)
                qkvg[:, :o1].addmm_(h_q, b_q.t(), beta=1.0, alpha=1.0)
                qkvg[:, o1:o2].addmm_(h_k, b_k.t(), beta=1.0, alpha=1.0)
                qkvg[:, o2:o3].addmm_(h_v, b_v.t(), beta=1.0, alpha=1.0)
                _COUNTS["fused_lora_matmul"] += 1
            else:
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
        ctx._w_packed = w_packed
        ctx.save_for_backward(
            x2d, a_q, b_q, h_q, a_k, b_k, h_k, a_v, b_v, h_v, saved_xdq, saved_xdk, saved_xdv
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
            use_fused_mm,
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
        w_packed = ctx._w_packed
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
            used_fused_mm,
        ) = ctx.meta

        m, k_dim = x2d.shape
        if dq is None and dk is None and dv is None and dg is None:
            return (None,) * 21
        no_cat = fused_lora_no_cat_bwd_enabled()
        if no_cat:
            dq_s = _as_mm_2d(dq, m, o1)
            dk_s = _as_mm_2d(dk, m, o2 - o1)
            dv_s = _as_mm_2d(dv, m, o3 - o2)
            dg_s = _as_mm_2d(dg, m, o4 - o3)
            dqkvg = None
        else:
            dq2d = dq.reshape(m, o1) if dq is not None else torch.zeros((m, o1), device=x2d.device, dtype=x2d.dtype)
            dk2d = (
                dk.reshape(m, o2 - o1)
                if dk is not None
                else torch.zeros((m, o2 - o1), device=x2d.device, dtype=x2d.dtype)
            )
            dv2d = (
                dv.reshape(m, o3 - o2)
                if dv is not None
                else torch.zeros((m, o3 - o2), device=x2d.device, dtype=x2d.dtype)
            )
            dg2d = (
                dg.reshape(m, o4 - o3)
                if dg is not None
                else torch.zeros((m, o4 - o3), device=x2d.device, dtype=x2d.dtype)
            )
            dqkvg = torch.cat((dq2d, dk2d, dv2d, dg2d), dim=-1)
            dq_s = dqkvg[:, :o1]
            dk_s = dqkvg[:, o1:o2]
            dv_s = dqkvg[:, o2:o3]
            dg_s = None

        needs_x = ctx.needs_input_grad[0]
        needs_aq, needs_bq = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        needs_ak, needs_bk = ctx.needs_input_grad[7], ctx.needs_input_grad[8]
        needs_av, needs_bv = ctx.needs_input_grad[12], ctx.needs_input_grad[13]

        if used_fused_mm:
            db_q = torch.mm(dq_s.t(), h_q) if (needs_bq and dq_s is not None) else None
            db_k = torch.mm(dk_s.t(), h_k) if (needs_bk and dk_s is not None) else None
            db_v = torch.mm(dv_s.t(), h_v) if (needs_bv and dv_s is not None) else None

            d_hq = torch.mm(dq_s, b_q) if ((needs_x or needs_aq) and dq_s is not None) else None
            d_hk = torch.mm(dk_s, b_k) if ((needs_x or needs_ak) and dk_s is not None) else None
            d_hv = torch.mm(dv_s, b_v) if ((needs_x or needs_av) and dv_s is not None) else None

            da_q = None
            da_k = None
            da_v = None
            da_branches: list[tuple[torch.Tensor, torch.Tensor, float, float, int]] = []
            da_slots: list[str] = []
            if needs_aq and d_hq is not None:
                da_branches.append((d_hq, a_q, s_q, p_q, seed_q))
                da_slots.append("q")
            if needs_ak and d_hk is not None:
                da_branches.append((d_hk, a_k, s_k, p_k, seed_k))
                da_slots.append("k")
            if needs_av and d_hv is not None:
                da_branches.append((d_hv, a_v, s_v, p_v, seed_v))
                da_slots.append("v")
            if da_branches:
                da_outs = _fused_philox_lora_da_bwd_many(x2d, da_branches)
                for slot, da_val in zip(da_slots, da_outs, strict=True):
                    if slot == "q":
                        da_q = da_val
                    elif slot == "k":
                        da_k = da_val
                    else:
                        da_v = da_val

            dx = None
            if needs_x:
                dx2d = (
                    _qkvg_base_dx_no_cat(m, k_dim, w_packed, dq_s, dk_s, dv_s, dg_s, o1, o2, o3, o4)
                    if no_cat
                    else torch.mm(dqkvg, w_packed)
                )
                dx_branches: list[tuple[torch.Tensor, torch.Tensor, float, float, int]] = []
                if d_hq is not None:
                    dx_branches.append((d_hq, a_q, s_q, p_q, seed_q))
                if d_hk is not None:
                    dx_branches.append((d_hk, a_k, s_k, p_k, seed_k))
                if d_hv is not None:
                    dx_branches.append((d_hv, a_v, s_v, p_v, seed_v))
                if dx_branches:
                    _fused_philox_lora_dx_add_inplace(dx2d, dx_branches)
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

            # Critical path: launch packed QKV+Gate frozen-base dX GEMM on main_stream first.
            dx2d = (
                _qkvg_base_dx_no_cat(m, k_dim, w_packed, dq_s, dk_s, dv_s, dg_s, o1, o2, o3, o4)
                if no_cat
                else torch.mm(dqkvg, w_packed)
            )

            # Concurrently on wgrad_stream: compute dB_q/k/v, dH_q/k/v, dA_q/k/v, and d_drop_q/k/v behind base dX.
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

        db_q = (torch.mm(dq_s.t(), h_q) if pre_q else torch.mm(dq_s.t(), h_q * s_q)) if (needs_bq and dq_s is not None) else None
        db_k = (torch.mm(dk_s.t(), h_k) if pre_k else torch.mm(dk_s.t(), h_k * s_k)) if (needs_bk and dk_s is not None) else None
        db_v = (torch.mm(dv_s.t(), h_v) if pre_v else torch.mm(dv_s.t(), h_v * s_v)) if (needs_bv and dv_s is not None) else None

        d_hq = (torch.mm(dq_s, b_q) if pre_q else torch.mm(dq_s, b_q).mul_(s_q)) if ((needs_x or needs_aq) and dq_s is not None) else None
        d_hk = (torch.mm(dk_s, b_k) if pre_k else torch.mm(dk_s, b_k).mul_(s_k)) if ((needs_x or needs_ak) and dk_s is not None) else None
        d_hv = (torch.mm(dv_s, b_v) if pre_v else torch.mm(dv_s, b_v).mul_(s_v)) if ((needs_x or needs_av) and dv_s is not None) else None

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
            dx2d = (
                _qkvg_base_dx_no_cat(m, k_dim, w_packed, dq_s, dk_s, dv_s, dg_s, o1, o2, o3, o4)
                if no_cat
                else torch.mm(dqkvg, w_packed)
            )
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


class _FusedPackedQKVGateLoRAKConcatFn(torch.autograd.Function):
    """Exact BF16 packed QKV+Gate LoRA-B K-concatenation eliminating 3× RMW ``addmm_`` & 3× ``dH`` GEMMs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_ext: torch.Tensor,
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
        ctx.set_materialize_grads(False)
        orig_shape = x.shape
        k = orig_shape[-1]
        r_q = a_q.shape[0]
        r_k = a_k.shape[0]
        r_v = a_v.shape[0]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = x2d.shape[0]

        seed_q = _next_philox_seed() if (tr_q and p_q > 0.0) else -1
        seed_k = _next_philox_seed() if (tr_k and p_k > 0.0) else -1
        seed_v = _next_philox_seed() if (tr_v and p_v > 0.0) else -1
        saved_xdq: torch.Tensor | None = None
        saved_xdk: torch.Tensor | None = None
        saved_xdv: torch.Tensor | None = None

        if m == 0:
            qkvg = torch.empty((0, o4), device=x2d.device, dtype=x2d.dtype)
            h_q = torch.empty((0, r_q), device=x2d.device, dtype=x2d.dtype)
            h_k = torch.empty((0, r_k), device=x2d.device, dtype=x2d.dtype)
            h_v = torch.empty((0, r_v), device=x2d.device, dtype=x2d.dtype)
        else:
            save_xdrop = _should_save_xdrop()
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
                    if s_q != 1.0:
                        h_q.mul_(s_q)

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
                    if s_k != 1.0:
                        h_k.mul_(s_k)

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
                    if s_v != 1.0:
                        h_v.mul_(s_v)

            x_ext = torch.cat((x2d, h_q, h_k, h_v), dim=-1)
            qkvg = torch.mm(x_ext, w_ext.t())
            del x_ext

        _COUNTS["packed_qkv_gate"] += 1
        ctx._w_ext = w_ext
        ctx.save_for_backward(
            x2d, a_q, b_q, h_q, a_k, b_k, h_k, a_v, b_v, h_v, saved_xdq, saved_xdk, saved_xdv
        )
        ctx.meta = (
            orig_shape,
            k,
            r_q,
            r_k,
            r_v,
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
        w_ext = ctx._w_ext
        (
            orig_shape,
            k_dim,
            r_q,
            r_k,
            r_v,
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
        needs_x = ctx.needs_input_grad[0]
        needs_aq, needs_bq = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        needs_ak, needs_bk = ctx.needs_input_grad[7], ctx.needs_input_grad[8]
        needs_av, needs_bv = ctx.needs_input_grad[12], ctx.needs_input_grad[13]

        if m == 0:
            dx = torch.empty(orig_shape, device=x2d.device, dtype=x2d.dtype) if needs_x else None
            da_q = torch.zeros_like(a_q) if needs_aq else None
            db_q = torch.zeros_like(b_q) if needs_bq else None
            da_k = torch.zeros_like(a_k) if needs_ak else None
            db_k = torch.zeros_like(b_k) if needs_bk else None
            da_v = torch.zeros_like(a_v) if needs_av else None
            db_v = torch.zeros_like(b_v) if needs_bv else None
            return (
                dx, None, da_q, db_q, None, None, None, da_k, db_k, None, None, None, da_v, db_v,
                None, None, None, None, None, None, None,
            )

        if dq is None and dk is None and dv is None and dg is None:
            return (None,) * 21

        has_dq = dq is not None
        has_dk = dk is not None
        has_dv = dv is not None
        no_cat = fused_lora_no_cat_bwd_enabled()
        if no_cat:
            dq_s = _as_mm_2d(dq, m, o1)
            dk_s = _as_mm_2d(dk, m, o2 - o1)
            dv_s = _as_mm_2d(dv, m, o3 - o2)
            dg_s = _as_mm_2d(dg, m, o4 - o3)
            dqkvg = None
        else:
            dq2d = dq.reshape(m, o1) if has_dq else torch.zeros((m, o1), device=x2d.device, dtype=x2d.dtype)
            dk2d = (
                dk.reshape(m, o2 - o1) if has_dk else torch.zeros((m, o2 - o1), device=x2d.device, dtype=x2d.dtype)
            )
            dv2d = (
                dv.reshape(m, o3 - o2) if has_dv else torch.zeros((m, o3 - o2), device=x2d.device, dtype=x2d.dtype)
            )
            dg2d = (
                dg.reshape(m, o4 - o3)
                if dg is not None
                else torch.zeros((m, o4 - o3), device=x2d.device, dtype=x2d.dtype)
            )
            dqkvg = torch.cat((dq2d, dk2d, dv2d, dg2d), dim=-1)
            dq_s = dqkvg[:, :o1] if has_dq else None
            dk_s = dqkvg[:, o1:o2] if has_dk else None
            dv_s = dqkvg[:, o2:o3] if has_dv else None
            dg_s = None

        if needs_x:
            wgrad_stream = _get_lora_wgrad_stream(x2d.device, m) if (needs_bq or needs_bk or needs_bv) else None
            k_ext = k_dim + r_q + r_k + r_v
            if wgrad_stream is not None:
                main_stream = torch.cuda.current_stream(x2d.device)
                ready_evt, done_evt = _next_lora_stream_events(x2d.device)
                ready_evt.record(main_stream)
                dx_ext = (
                    _qkvg_base_dx_no_cat(m, k_ext, w_ext, dq_s, dk_s, dv_s, dg_s, o1, o2, o3, o4)
                    if no_cat
                    else torch.mm(dqkvg, w_ext)
                )
                with torch.cuda.stream(wgrad_stream):
                    wgrad_stream.wait_event(ready_evt)
                    for src_t in (dqkvg, dq_s, dk_s, dv_s, h_q, h_k, h_v):
                        if src_t is not None:
                            src_t.record_stream(wgrad_stream)
                    db_q = torch.mm(dq_s.t(), h_q) if (needs_bq and dq_s is not None) else None
                    db_k = torch.mm(dk_s.t(), h_k) if (needs_bk and dk_s is not None) else None
                    db_v = torch.mm(dv_s.t(), h_v) if (needs_bv and dv_s is not None) else None
                    done_evt.record(wgrad_stream)
            else:
                dx_ext = (
                    _qkvg_base_dx_no_cat(m, k_ext, w_ext, dq_s, dk_s, dv_s, dg_s, o1, o2, o3, o4)
                    if no_cat
                    else torch.mm(dqkvg, w_ext)
                )
                db_q = torch.mm(dq_s.t(), h_q) if (needs_bq and dq_s is not None) else None
                db_k = torch.mm(dk_s.t(), h_k) if (needs_bk and dk_s is not None) else None
                db_v = torch.mm(dv_s.t(), h_v) if (needs_bv and dv_s is not None) else None

            c1 = k_dim + r_q
            c2 = c1 + r_k
            c3 = c2 + r_v
            d_hq = (
                (dx_ext[:, k_dim:c1].contiguous() if (seed_q >= 0 or s_q == 1.0) else (dx_ext[:, k_dim:c1] * s_q))
                if has_dq
                else None
            )
            d_hk = (
                (dx_ext[:, c1:c2].contiguous() if (seed_k >= 0 or s_k == 1.0) else (dx_ext[:, c1:c2] * s_k))
                if has_dk
                else None
            )
            d_hv = (
                (dx_ext[:, c2:c3].contiguous() if (seed_v >= 0 or s_v == 1.0) else (dx_ext[:, c2:c3] * s_v))
                if has_dv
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

            if d_hq is not None and d_hk is not None and d_hv is not None:
                if seed_q >= 0 or seed_k >= 0 or seed_v >= 0:
                    d_drop_q = torch.mm(d_hq, a_q)
                    d_drop_k = torch.mm(d_hk, a_k)
                    d_drop_v = torch.mm(d_hv, a_v)
                    dx2d = _philox_triple_dropout_bwd_add_out(
                        dx_ext[:, :k_dim],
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
                    del d_drop_q, d_drop_k, d_drop_v, dx_ext
                else:
                    dx2d = dx_ext[:, :k_dim].contiguous()
                    del dx_ext
                    dx2d.addmm_(d_hq, a_q, beta=1.0, alpha=1.0)
                    dx2d.addmm_(d_hk, a_k, beta=1.0, alpha=1.0)
                    dx2d.addmm_(d_hv, a_v, beta=1.0, alpha=1.0)
            else:
                dx2d = dx_ext[:, :k_dim].contiguous()
                del dx_ext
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

            if wgrad_stream is not None:
                main_stream.wait_event(done_evt)
                for t in (db_q, db_k, db_v):
                    if t is not None:
                        t.record_stream(main_stream)
                _COUNTS["wgrad_stream_overlaps"] += 1
            return (
                dx, None, da_q, db_q, None, None, None, da_k, db_k, None, None, None, da_v, db_v,
                None, None, None, None, None, None, None,
            )

        db_q = torch.mm(dq_s.t(), h_q) if (needs_bq and dq_s is not None) else None
        db_k = torch.mm(dk_s.t(), h_k) if (needs_bk and dk_s is not None) else None
        db_v = torch.mm(dv_s.t(), h_v) if (needs_bv and dv_s is not None) else None
        d_hq = (
            (torch.mm(dq_s, b_q) if (seed_q >= 0 or s_q == 1.0) else torch.mm(dq_s, b_q).mul_(s_q))
            if (needs_aq and dq_s is not None)
            else None
        )
        d_hk = (
            (torch.mm(dk_s, b_k) if (seed_k >= 0 or s_k == 1.0) else torch.mm(dk_s, b_k).mul_(s_k))
            if (needs_ak and dk_s is not None)
            else None
        )
        d_hv = (
            (torch.mm(dv_s, b_v) if (seed_v >= 0 or s_v == 1.0) else torch.mm(dv_s, b_v).mul_(s_v))
            if (needs_av and dv_s is not None)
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
        return (
            None, None, da_q, db_q, None, None, None, da_k, db_k, None, None, None, da_v, db_v,
            None, None, None, None, None, None, None,
        )


def fused_packed_qkv_gate_lora(
    attn: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute ``(q, k, v, gate)`` in one packed base GEMM + 3 LoRA adapters, or return ``None``."""
    if not (
        _HAS_TRITON
        and fused_lora_enabled()
        and env_flag("HALO_MUSE_GLIMMER_PACKED_LORA", True)
        and _is_fused_lora_device_ok(x)
        and torch.is_grad_enabled()
        and not isinstance(x, DTensor)
    ):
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
        or not _is_fused_lora_device_ok(w_gate)
        or w_gate.requires_grad
        or isinstance(w_gate, DTensor)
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

    if fused_lora_kconcat_enabled() and not fused_lora_matmul_enabled():
        kc = _get_or_build_kconcat_weights(
            attn,
            "_halo_kconcat_qkv_gate",
            (w_q, w_k, w_v, w_gate),
            ((0, b_q), (1, b_k), (2, b_v)),
            stale_pack_attr="_halo_packed_qkv_gate",
        )
        if kc is not None:
            w_ext, offsets, _r_offsets = kc
            return _FusedPackedQKVGateLoRAKConcatFn.apply(
                x,
                w_ext,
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

    packed_res = _get_or_pack_weights(
        attn,
        "_halo_packed_qkv_gate",
        (w_q, w_k, w_v, w_gate),
        stale_kconcat_attr="_halo_kconcat_qkv_gate",
    )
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
        ctx._w_down = w_down
        ctx.save_for_backward(gu2d, a_down, b_down, h, saved_x_drop)
        ctx.meta = (orig_shape, inter, n_out, float(scaling), float(dropout_p), seed)
        return y2d.view(*orig_shape[:-1], n_out)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gu2d, a_down, b_down, h, saved_x_drop = ctx.saved_tensors
        w_down = ctx._w_down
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
            _get_lora_wgrad_stream(dy2d.device, n_rows)
            if (needs_gu and n_rows > 0 and (needs_a or needs_b))
            else None
        )
        if wgrad_stream is not None:
            main_stream = torch.cuda.current_stream(dy2d.device)
            ready_evt, done_evt = _next_lora_stream_events(dy2d.device)
            ready_evt.record(main_stream)

            # Critical path: launch heavy frozen down_proj d_swiglu = dy @ W_down on main_stream first.
            d_swiglu = torch.mm(dy2d, w_down)
            if d_swiglu.stride(1) != 1:
                d_swiglu = d_swiglu.contiguous()

            # Concurrently on wgrad_stream: compute dB, dH, dA, and (when dropout active) d_drop behind d_swiglu GEMM.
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
            dgu = dgu2d.view(orig_shape)
            return dgu, None, da, db, None, None, None

        db = (torch.mm(dy2d.t(), h) if pre_scaled else torch.mm(dy2d.t(), h * scaling)) if needs_b else None
        dh = (torch.mm(dy2d, b_down) if pre_scaled else torch.mm(dy2d, b_down).mul_(scaling)) if (
            needs_gu or needs_a
        ) else None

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


class _FusedSwiGLUDownLoRAKConcatFn(torch.autograd.Function):
    """Exact BF16 MemOpt SwiGLU + ``down_proj`` LoRA-B K-concatenation with zero ``swiglu_out`` copy."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        w_ext: torch.Tensor,
        a_down: torch.Tensor,
        b_down: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = gate_up.shape
        two_inter = orig_shape[-1]
        inter = two_inter // 2
        n_out = w_ext.shape[0]
        r = a_down.shape[0]
        gu2d = gate_up.reshape(-1, two_inter)
        if gu2d.stride(1) != 1:
            gu2d = gu2d.contiguous()
        n_rows = gu2d.shape[0]

        seed = _next_philox_seed() if (training and dropout_p > 0.0) else -1
        saved_x_drop: torch.Tensor | None = None
        if n_rows == 0:
            y2d = torch.empty((0, n_out), device=gu2d.device, dtype=gu2d.dtype)
            h = torch.empty((0, r), device=gu2d.device, dtype=gu2d.dtype)
        else:
            # Write swiglu_out directly into x_ext[:, :inter] to avoid an extra [N, inter] copy.
            x_ext = torch.empty((n_rows, inter + r), device=gu2d.device, dtype=gu2d.dtype)
            swiglu_view = x_ext[:, :inter]
            if seed >= 0:
                x_drop = torch.empty((n_rows, inter), device=gu2d.device, dtype=gu2d.dtype)
                inv_keep_scaled = float(scaling) / (1.0 - float(dropout_p))
                _swiglu_packed_philox_fwd(
                    gu2d,
                    swiglu_view,
                    x_drop,
                    inter,
                    n_rows,
                    dropout_p,
                    inv_keep_scaled,
                    seed,
                    write_y=True,
                    write_xdrop=True,
                )
                h = torch.mm(x_drop, a_down.t())
                if _should_save_xdrop():
                    saved_x_drop = x_drop
                    _COUNTS["xdrop_saved"] += 1
                else:
                    del x_drop
            else:
                _swiglu_packed_philox_fwd(
                    gu2d,
                    swiglu_view,
                    swiglu_view,
                    inter,
                    n_rows,
                    0.0,
                    1.0,
                    0,
                    write_y=True,
                    write_xdrop=False,
                )
                h = torch.mm(swiglu_view, a_down.t())
                if scaling != 1.0:
                    h.mul_(scaling)
            # Keep h as its own tiny [N, r] tensor so del x_ext frees [N, inter + r] immediately.
            x_ext[:, inter:].copy_(h)
            y2d = torch.mm(x_ext, w_ext.t())
            del x_ext

        _COUNTS["swiglu_down_lora"] += 1
        ctx._w_ext = w_ext
        ctx.save_for_backward(gu2d, a_down, b_down, h, saved_x_drop)
        ctx.meta = (orig_shape, inter, n_out, r, float(scaling), float(dropout_p), seed)
        return y2d.view(*orig_shape[:-1], n_out)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gu2d, a_down, b_down, h, saved_x_drop = ctx.saved_tensors
        w_ext = ctx._w_ext
        orig_shape, inter, n_out, _r, scaling, dropout_p, seed = ctx.meta
        dy2d = dy.reshape(-1, n_out)
        if dy2d.stride(1) != 1:
            dy2d = dy2d.contiguous()
        n_rows = gu2d.shape[0]

        needs_gu = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[2]
        needs_b = ctx.needs_input_grad[3]

        if n_rows == 0:
            dgu = torch.empty(orig_shape, device=gu2d.device, dtype=gu2d.dtype) if needs_gu else None
            da = torch.zeros_like(a_down) if needs_a else None
            db = torch.zeros_like(b_down) if needs_b else None
            return dgu, None, da, db, None, None, None

        if needs_gu:
            wgrad_stream = _get_lora_wgrad_stream(dy2d.device, n_rows) if needs_b else None
            if wgrad_stream is not None:
                main_stream = torch.cuda.current_stream(dy2d.device)
                ready_evt, done_evt = _next_lora_stream_events(dy2d.device)
                ready_evt.record(main_stream)
                dx_ext = torch.mm(dy2d, w_ext)
                with torch.cuda.stream(wgrad_stream):
                    wgrad_stream.wait_event(ready_evt)
                    dy2d.record_stream(wgrad_stream)
                    h.record_stream(wgrad_stream)
                    db = torch.mm(dy2d.t(), h)
                    done_evt.record(wgrad_stream)
            else:
                dx_ext = torch.mm(dy2d, w_ext)
                db = torch.mm(dy2d.t(), h) if needs_b else None

            dh_raw = dx_ext[:, inter:]
            dh = dh_raw.contiguous() if (seed >= 0 or scaling == 1.0) else (dh_raw * scaling)

            da = None
            if needs_a:
                if saved_x_drop is not None:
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

            d_swiglu = dx_ext[:, :inter]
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
                del d_drop, dx_ext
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
                del dx_ext
            dgu = dgu2d.view(orig_shape)

            if wgrad_stream is not None:
                main_stream.wait_event(done_evt)
                db.record_stream(main_stream)
                _COUNTS["wgrad_stream_overlaps"] += 1
            return dgu, None, da, db, None, None, None

        db = torch.mm(dy2d.t(), h) if needs_b else None
        da = None
        if needs_a:
            dh = torch.mm(dy2d, b_down)
            if seed < 0 and scaling != 1.0:
                dh.mul_(scaling)
            if saved_x_drop is not None:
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
        return None, None, da, db, None, None, None


def fused_swiglu_down_lora(down_proj: nn.Module, gate_up: torch.Tensor) -> torch.Tensor | None:
    """Compute ``down_proj(silu(gate) * up)`` from packed ``gate_up`` without saving ``swiglu_out``, or return ``None``."""
    if not (
        _HAS_TRITON
        and fused_lora_enabled()
        and muse_glimmer_memopt_swiglu_enabled()
        and _is_fused_lora_device_ok(gate_up)
        and torch.is_grad_enabled()
        and not isinstance(gate_up, DTensor)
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
    if fused_lora_kconcat_enabled() and not fused_lora_matmul_enabled():
        kc = _get_or_build_kconcat_weights(down_proj, "_halo_kconcat_linear", (w,), ((0, b),))
        if kc is not None:
            w_ext, _offsets, _r_offsets = kc
            return _FusedSwiGLUDownLoRAKConcatFn.apply(gate_up, w_ext, a, b, scaling, dropout_p, training)
    return _FusedSwiGLUDownLoRAFn.apply(gate_up, w, a, b, scaling, dropout_p, training)
