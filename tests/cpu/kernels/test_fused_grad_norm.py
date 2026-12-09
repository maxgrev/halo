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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
