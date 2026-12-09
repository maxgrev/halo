"""Low-overhead direct launch cache for warmed Triton ``CompiledKernel`` instances.

Dispatches warmed Triton kernels directly through ``CompiledKernel._run`` using ``_cuda_getCurrentRawStream``,
requiring callers to supply a specialization-complete ``cache_key``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_FAST_LAUNCH_ENABLED = True

# (id(jit_fn), dev_idx, cache_key) -> (run_fn, fn_handle, packed_meta)
_compiled_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
_FAST_LAUNCH_HITS = 0
_FAST_LAUNCH_MISSES = 0


def triton_fast_launch_enabled() -> bool:
    """Gate direct ``CompiledKernel._run`` dispatch (falls back cleanly to ``jit_fn[grid](...)`` when off)."""
    return _FAST_LAUNCH_ENABLED


def get_triton_fast_launch_hits() -> int:
    return _FAST_LAUNCH_HITS


def get_triton_fast_launch_stats() -> dict[str, int]:
    return {
        "hits": _FAST_LAUNCH_HITS,
        "misses": _FAST_LAUNCH_MISSES,
        "cached_kernels": len(_compiled_cache),
    }


def reset_triton_fast_launch_hits() -> None:
    global _FAST_LAUNCH_HITS, _FAST_LAUNCH_MISSES
    _FAST_LAUNCH_HITS = 0
    _FAST_LAUNCH_MISSES = 0


def clear_triton_fast_launch_cache() -> None:
    _compiled_cache.clear()


def int_spec_key(val: int) -> int:
    """Compact specialization key matching Triton's default integer specialization (==1, divisible by 16)."""
    if val == 1:
        return 1
    return 16 if (val & 15) == 0 else 0


def tensor_spec_mask(tensors: Sequence[torch.Tensor]) -> int:
    """Compact bitmask encoding 16-byte pointer alignment for each tensor in ``tensors``."""
    mask = 0
    for i, t in enumerate(tensors):
        if (t.data_ptr() & 15) == 0:
            mask |= 1 << i
    return mask


def int_spec_mask(vals: Sequence[int]) -> int:
    """Compact 2-bit-per-int mask encoding Triton's default specialization (==1 vs %16==0 vs other)."""
    mask = 0
    for i, v in enumerate(vals):
        code = 1 if v == 1 else (2 if (v & 15) == 0 else 0)
        mask |= code << (i * 2)
    return mask


def fast_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: Sequence[Any],
    constexpr_kwargs: Mapping[str, Any],
    *,
    dev_idx: int,
) -> Any:
    """Launch ``jit_fn`` via cached ``CompiledKernel._run`` when warmed, else compile via ``jit_fn[grid](...)``."""
    global _FAST_LAUNCH_HITS, _FAST_LAUNCH_MISSES
    get_stream = _GET_RAW_STREAM
    if dev_idx < 0 or get_stream is None or not triton_fast_launch_enabled():
        return jit_fn[grid](*runtime_args, **constexpr_kwargs)

    full_key = (id(jit_fn), dev_idx, cache_key)
    entry = _compiled_cache.get(full_key)
    if entry is not None:
        run_fn, fn_handle, packed_meta = entry
        n_grid = len(grid)
        g0 = grid[0]
        g1 = grid[1] if n_grid > 1 else 1
        g2 = grid[2] if n_grid > 2 else 1
        stream = get_stream(dev_idx)
        _FAST_LAUNCH_HITS += 1
        return run_fn(g0, g1, g2, stream, fn_handle, packed_meta, None, None, None, *runtime_args)

    _FAST_LAUNCH_MISSES += 1
    compiled = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    if (
        compiled is not None
        and hasattr(compiled, "_run")
        and hasattr(compiled, "function")
        and hasattr(compiled, "packed_metadata")
        and not any(a is None for a in runtime_args)
    ):
        _compiled_cache[full_key] = (compiled._run, compiled.function, compiled.packed_metadata)
    return compiled
