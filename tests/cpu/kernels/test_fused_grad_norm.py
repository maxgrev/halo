#!/usr/bin/env python
"""Unit tests for 1-launch binary-searched multi-tensor Triton L2 grad-norm reducer (``halo.kernels.grad_norm``)."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.grad_norm import (
    _BLOCK_SIZE,
    _BLOCKS_PER_PROGRAM,
    _MAX_TENSORS_PER_LAUNCH,
    _build_index_table,
    fused_grad_norm_available,
    fused_grad_norm_enabled,
    fused_local_grad_norm_sq,
    get_fused_grad_norm_counts,
    reset_fused_grad_norm_counts,
)
from halo.trainers.parallelism.grad_clipping import clip_coefficient, local_grad_norm_sq

_SEED = 2026
_CUDA_SKIP = pytest.mark.skipif(
    not (torch.cuda.is_available() and fused_grad_norm_available()),
    reason="CUDA + Triton required",
)


def _reference_foreach_norm_sq(shards: list[torch.Tensor], *, device: torch.device | str) -> torch.Tensor:
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def _simulate_binary_search(first_programs: list[int], pid: int, table_size: int = _MAX_TENSORS_PER_LAUNCH) -> int:
    """Exact Python mirror of the Triton kernel's ``_halvings(TABLE_SIZE)`` binary search."""
    num_tensors = len(first_programs)
    tensor = 0
    for level in range(table_size.bit_length() - 1):
        probe = min(tensor + (table_size >> (level + 1)), num_tensors - 1)
        if first_programs[probe] <= pid:
            tensor = probe
    return tensor


def test_local_grad_norm_sq_cpu_skips_triton():
    reset_fused_grad_norm_counts()
    g = torch.Generator().manual_seed(_SEED)
    shards = [
        torch.randn(1, generator=g, dtype=torch.float32),
        torch.randn(17, generator=g, dtype=torch.bfloat16),
        torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        torch.randn(13, 19, generator=g, dtype=torch.float32).t(),
    ]

    got = local_grad_norm_sq(shards, device="cpu")
    want = _reference_foreach_norm_sq(shards, device="cpu")

    assert got.dtype == torch.float32 and got.shape == () and got.device.type == "cpu"
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    counts = get_fused_grad_norm_counts()
    assert counts == {"calls": 0, "triton_launches": 0, "fallback_shards": 0}


def test_local_grad_norm_sq_cpu_empty_and_nonfinite():
    reset_fused_grad_norm_counts()
    empty = local_grad_norm_sq([], device="cpu")
    assert empty.dtype == torch.float32 and empty.shape == () and empty.item() == 0.0

    nan_out = local_grad_norm_sq([torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)], device="cpu")
    assert torch.isnan(nan_out)
    assert clip_coefficient(1.0, nan_out.sqrt()).item() == 1.0

    inf_out = local_grad_norm_sq([torch.tensor([1.0, float("-inf")], dtype=torch.float32)], device="cpu")
    assert torch.isinf(inf_out) and inf_out.item() > 0.0
    assert clip_coefficient(1.0, inf_out.sqrt()).item() == 0.0
    assert get_fused_grad_norm_counts()["triton_launches"] == 0


def test_fused_grad_norm_env_flag_and_counters(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_GRAD_NORM", raising=False)
    assert fused_grad_norm_enabled() is True

    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "0")
    assert fused_grad_norm_enabled() is False

    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "1")
    assert fused_grad_norm_enabled() is True

    reset_fused_grad_norm_counts()
    snap = get_fused_grad_norm_counts()
    snap["calls"] = 99
    assert get_fused_grad_norm_counts() == {"calls": 0, "triton_launches": 0, "fallback_shards": 0}


@pytest.mark.parametrize("num_tensors", [1, 2, 17, 255, 256])
def test_build_index_table_and_binary_search_model(num_tensors):
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    # Exercise 1-element, exact-boundary, boundary+1, and multi-program tensors plus negative/positive ptr offsets.
    backing = torch.empty(per_program * 3 + 512, dtype=torch.bfloat16)
    sizes = [1, 17, 4096, per_program, per_program + 1, per_program * 2 + 13]
    chunk: list[torch.Tensor] = []
    for idx in range(num_tensors):
        if idx < len(sizes):
            size = sizes[idx]
            offset = 0 if idx == 0 else (idx % 2) * 32
            chunk.append(backing[offset : offset + size])
        else:
            chunk.append(torch.empty((idx % 37) + 1, dtype=torch.bfloat16))

    index_table, num_programs = _build_index_table(chunk)
    assert index_table.shape == (3, num_tensors)
    assert index_table.dtype == torch.int64

    first_programs = index_table[0].tolist()
    numels = index_table[1].tolist()
    offsets = index_table[2].tolist()
    base_ptr = chunk[0].data_ptr()
    elem_size = chunk[0].element_size()

    for idx, tensor in enumerate(chunk):
        assert numels[idx] == tensor.numel()
        assert offsets[idx] == (tensor.data_ptr() - base_ptr) // elem_size

    covered = [0] * num_tensors
    for pid in range(num_programs):
        slot = _simulate_binary_search(first_programs, pid)
        first_block = (pid - first_programs[slot]) * _BLOCKS_PER_PROGRAM
        total_blocks = (numels[slot] + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        end_block = min(first_block + _BLOCKS_PER_PROGRAM, total_blocks)
        assert first_block < end_block
        covered[slot] += end_block - first_block

    for idx in range(num_tensors):
        expected_blocks = (numels[idx] + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        assert covered[idx] == expected_blocks


def test_fused_local_grad_norm_sq_cpu_fallback_path():
    reset_fused_grad_norm_counts()
    assert fused_local_grad_norm_sq([], device=torch.device("cpu")).item() == 0.0
    assert get_fused_grad_norm_counts() == {"calls": 0, "triton_launches": 0, "fallback_shards": 0}

    g = torch.Generator().manual_seed(_SEED)
    shards = [
        torch.randn(19, generator=g, dtype=torch.bfloat16),
        torch.empty(0, dtype=torch.float32),
        torch.randn(5, 7, generator=g, dtype=torch.float32),
    ]
    got = fused_local_grad_norm_sq(shards, device=torch.device("cpu"))
    want = _reference_foreach_norm_sq(shards, device="cpu")
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    assert get_fused_grad_norm_counts() == {"calls": 1, "triton_launches": 0, "fallback_shards": 2}


@_CUDA_SKIP
def test_cuda_parity_mixed_sizes_and_dtypes(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "1")
    reset_fused_grad_norm_counts()
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(_SEED)

    shards = [
        torch.randn(1, generator=g, device=device, dtype=torch.bfloat16),
        torch.randn(17, generator=g, device=device, dtype=torch.bfloat16),
        torch.randn(4096, generator=g, device=device, dtype=torch.bfloat16),
        torch.randn(65536, generator=g, device=device, dtype=torch.bfloat16),
        torch.randn(65537, generator=g, device=device, dtype=torch.bfloat16),
        torch.randn(2_000_000, generator=g, device=device, dtype=torch.bfloat16),
        torch.randn(1, generator=g, device=device, dtype=torch.float32),
        torch.randn(17, generator=g, device=device, dtype=torch.float32),
        torch.randn(4096, generator=g, device=device, dtype=torch.float32),
        torch.randn(2_000_000, generator=g, device=device, dtype=torch.float32),
        torch.randn(1024, generator=g, device=device, dtype=torch.float16),
    ]

    got = local_grad_norm_sq(shards, device="cuda")
    want = _reference_foreach_norm_sq(shards, device=device)

    assert got.dtype == torch.float32 and got.shape == () and got.device == device
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    counts = get_fused_grad_norm_counts()
    assert counts["calls"] == 1
    assert counts["triton_launches"] == 3
    assert counts["fallback_shards"] == 0


@_CUDA_SKIP
def test_cuda_more_than_256_tensors_chunks_into_two_launches(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "1")
    reset_fused_grad_norm_counts()
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(_SEED + 1)

    shards = [torch.randn(1 + (i * 131) % 4096, generator=g, device=device, dtype=torch.bfloat16) for i in range(300)]

    got = local_grad_norm_sq(shards, device=device)
    want = _reference_foreach_norm_sq(shards, device=device)

    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    counts = get_fused_grad_norm_counts()
    assert counts["calls"] == 1
    assert counts["triton_launches"] == 2
    assert counts["fallback_shards"] == 0


@_CUDA_SKIP
def test_cuda_non_contiguous_empty_and_zero_numel(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "1")
    device = torch.device("cuda", torch.cuda.current_device())

    reset_fused_grad_norm_counts()
    empty = local_grad_norm_sq([], device=device)
    assert empty.dtype == torch.float32 and empty.shape == () and empty.device == device and empty.item() == 0.0
    assert get_fused_grad_norm_counts()["triton_launches"] == 0

    g = torch.Generator(device=device).manual_seed(_SEED + 2)
    shards = [
        torch.randn(4096, generator=g, device=device, dtype=torch.bfloat16),
        torch.randn(31, 47, generator=g, device=device, dtype=torch.bfloat16).t(),
        torch.randn(1024, generator=g, device=device, dtype=torch.float32)[::2],
        torch.empty(0, device=device, dtype=torch.bfloat16),
    ]

    got = local_grad_norm_sq(shards, device=device)
    want = _reference_foreach_norm_sq(shards, device=device)

    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    counts = get_fused_grad_norm_counts()
    assert counts["calls"] == 1
    assert counts["triton_launches"] == 1
    assert counts["fallback_shards"] == 2


@_CUDA_SKIP
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("special", [float("nan"), float("inf"), float("-inf")])
def test_cuda_nan_and_inf_propagation(monkeypatch, dtype, special):
    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "1")
    reset_fused_grad_norm_counts()
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(_SEED + 3)

    bad = torch.randn(4096, generator=g, device=device, dtype=dtype)
    bad[137] = special
    shards = [
        torch.randn(1024, generator=g, device=device, dtype=dtype),
        bad,
        torch.randn(17, generator=g, device=device, dtype=dtype),
    ]

    got = local_grad_norm_sq(shards, device=device)
    coeff = clip_coefficient(1.0, got.sqrt())

    assert get_fused_grad_norm_counts()["triton_launches"] == 1
    if special != special:  # NaN
        assert torch.isnan(got)
        assert coeff.item() == 1.0
    else:
        assert torch.isinf(got) and got.item() > 0.0
        assert coeff.item() == 0.0


@_CUDA_SKIP
def test_cuda_zero_host_sync(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "1")
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(_SEED + 4)

    bf16_shards = [torch.randn(1024, generator=g, device=device, dtype=torch.bfloat16) for _ in range(300)]
    fp32_shards = [torch.randn(2048, generator=g, device=device, dtype=torch.float32) for _ in range(8)]
    all_shards = bf16_shards + fp32_shards

    # Warm up Triton compilation and pinned-memory pool before arming strict sync detection.
    _ = local_grad_norm_sq(all_shards, device=device)
    torch.cuda.synchronize(device)

    reset_fused_grad_norm_counts()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = local_grad_norm_sq(all_shards, device=device)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    want = _reference_foreach_norm_sq(all_shards, device=device)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    counts = get_fused_grad_norm_counts()
    assert counts["calls"] == 1
    assert counts["triton_launches"] == 3
    assert counts["fallback_shards"] == 0


@_CUDA_SKIP
def test_cuda_activation_flag_on_vs_off(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(_SEED + 5)
    shards = [
        torch.randn(4096, generator=g, device=device, dtype=torch.bfloat16),
        torch.randn(8192, generator=g, device=device, dtype=torch.float32),
    ]

    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "1")
    reset_fused_grad_norm_counts()
    out_on = local_grad_norm_sq(shards, device=device)
    counts_on = get_fused_grad_norm_counts()
    assert counts_on["calls"] > 0 and counts_on["triton_launches"] > 0

    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "0")
    reset_fused_grad_norm_counts()
    out_off = local_grad_norm_sq(shards, device=device)
    counts_off = get_fused_grad_norm_counts()
    assert counts_off == {"calls": 0, "triton_launches": 0, "fallback_shards": 0}

    torch.testing.assert_close(out_on, out_off, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
