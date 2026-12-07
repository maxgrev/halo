#!/usr/bin/env python
"""Unit and multi-rank CPU Gloo tests for cross-rank token-balanced FLCE (``halo.kernels.fused_linear_ce``).

Verifies:
- ``_plan_token_balance_exchange`` invariants across diverse skewed distributions.
- ``_can_balance_flce_across_world`` and ``_has_non_dp_world_parallelism`` safety gates.
- Multi-rank CPU Gloo (``world_size=2`` and ``4``) exact numerical parity of per-rank ``loss``,
  ``token_accuracy``, ``d_hidden``, and global ``sum_r(d_weight)`` against unbalanced FLCE in FP32 and BF16,
  including all-masked ranks (``k_valid == 0``), chunked slabs, ``shift_labels``, and softcap/logit_scale.
- Graceful skip (``balanced_calls == 0``) when ``num_items_in_batch`` is ``None``, differs across ranks,
  skew is below ``HALO_FLCE_BALANCE_MIN_SKEW``, ``bias`` is provided, or TP/PP/CP parallelism is active.
"""

from __future__ import annotations

import os
import socket
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from halo.kernels import fused_linear_ce as flce
from halo.kernels.fused_linear_ce import (
    _can_balance_flce_across_world,
    _has_non_dp_world_parallelism,
    _plan_token_balance_exchange,
    get_sync_free_flce_counts,
    reset_sync_free_flce_counts,
    sync_free_causal_lm_loss,
)

_SEED = 202607


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_labels_with_valid_count(
    seq_len: int,
    valid_count: int,
    vocab_size: int,
    generator: torch.Generator,
    *,
    shifted: bool = True,
) -> torch.Tensor:
    """Create ``[1, seq_len]`` labels whose shifted (or unshifted) target slice has exactly ``valid_count`` non-``-100`` entries."""
    n_targets = seq_len - 1 if shifted else seq_len
    assert 0 <= valid_count <= n_targets
    targets = torch.full((n_targets,), -100, dtype=torch.long)
    if valid_count > 0:
        perm = torch.randperm(n_targets, generator=generator)[:valid_count]
        vals = torch.randint(0, vocab_size, (valid_count,), dtype=torch.long, generator=generator)
        targets[perm] = vals
    if not shifted:
        return targets.unsqueeze(0)
    full = torch.full((1, seq_len), -100, dtype=torch.long)
    full[0, 1:] = targets
    return full


@pytest.mark.parametrize(
    "counts",
    [
        [],
        [0],
        [42],
        [0, 0, 0, 0],
        [64, 64, 64, 64],
        [11, 10],
        [10, 11],
        [8, 120],
        [0, 100],
        [1, 0, 0, 0],
        [0, 17, 105, 3],
        [32000, 35123, 39876, 44100, 31500, 40200, 36789, 43900],
        [4096, 4096, 128, 0, 4095, 512, 3900, 200],
    ],
)
def test_plan_token_balance_exchange_invariants(counts: list[int]):
    targets, send_matrix, recv_matrix = _plan_token_balance_exchange(counts)
    w = len(counts)
    assert len(targets) == w
    assert len(send_matrix) == w
    assert len(recv_matrix) == w
    if w == 0:
        return

    assert sum(targets) == sum(counts)
    assert max(targets) - min(targets) <= 1

    # Deterministic across repeated calls.
    assert _plan_token_balance_exchange(counts) == (targets, send_matrix, recv_matrix)

    for r in range(w):
        assert len(send_matrix[r]) == w
        assert len(recv_matrix[r]) == w
        assert send_matrix[r][r] == 0
        assert recv_matrix[r][r] == 0
        for d in range(w):
            assert send_matrix[r][d] >= 0
            assert send_matrix[r][d] == recv_matrix[d][r]

        sent = sum(send_matrix[r])
        recvd = sum(recv_matrix[r])
        assert sent == max(0, counts[r] - targets[r])
        assert recvd == max(0, targets[r] - counts[r])
        assert counts[r] - sent + recvd == targets[r]
        assert sent == 0 or recvd == 0


def test_non_dp_parallelism_detection_and_local_gate(monkeypatch):
    class _FakePG:
        def __init__(self, desc: str | None, size: int):
            self.group_desc = desc
            self._size = size

        def size(self) -> int:
            return self._size

    fake_world = types.SimpleNamespace(pg_map={})
    monkeypatch.setattr(dist.distributed_c10d, "_world", fake_world)

    # Pure DP / HSDP / EP8 / world Gloo groups are eligible.
    fake_world.pg_map = {
        _FakePG("default_pg", 8): None,
        _FakePG("EP group", 8): None,
        _FakePG("expert-replica group", 2): None,
        _FakePG("mesh_dp_replicate", 2): None,
        _FakePG("mesh_dp_shard", 4): None,
        _FakePG("undefined", 8): None,
    }
    assert _has_non_dp_world_parallelism(8) is False

    # TP, PP, CP, ETP, and sub-world mesh_dp must all be rejected.
    for blocked_pg in (
        _FakePG("mesh_tp", 2),
        _FakePG("mesh_dp", 4),
        _FakePG("mesh_cp", 2),
        _FakePG("CP group", 2),
        _FakePG("mesh_pp", 2),
        _FakePG("pipeline chain", 2),
        _FakePG("pipeline stage group", 1),
        _FakePG("DP-scope group", 4),
        _FakePG("expert-TP group", 2),
    ):
        fake_world.pg_map = {_FakePG("default_pg", 8): None, blocked_pg: None}
        assert _has_non_dp_world_parallelism(8) is True, blocked_pg.group_desc

    # Local gate checks with mocked initialized world.
    fake_world.pg_map = {_FakePG("default_pg", 4): None}
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(flce, "_get_balance_gloo_group", lambda: (True, None))
    monkeypatch.delenv("HALO_FLCE_BALANCE_TOKENS", raising=False)

    w = torch.randn(32, 16)
    cpu = torch.device("cpu")
    assert _can_balance_flce_across_world(device=cpu, bias=None, num_items_in_batch=100, need_d_weight=True, weight=w)
    assert not _can_balance_flce_across_world(
        device=cpu, bias=torch.zeros(32), num_items_in_batch=100, need_d_weight=True, weight=w
    )
    assert not _can_balance_flce_across_world(
        device=cpu, bias=None, num_items_in_batch=None, need_d_weight=True, weight=w
    )
    assert not _can_balance_flce_across_world(
        device=cpu, bias=None, num_items_in_batch=100, need_d_weight=False, weight=w
    )

    dtensor_like = torch.randn(32, 16).as_subclass(type("_DT", (torch.Tensor,), {}))
    dtensor_like._local_tensor = torch.randn(32, 16)
    assert not _can_balance_flce_across_world(
        device=cpu, bias=None, num_items_in_batch=100, need_d_weight=True, weight=dtensor_like
    )

    monkeypatch.setenv("HALO_FLCE_BALANCE_TOKENS", "0")
    assert not _can_balance_flce_across_world(
        device=cpu, bias=None, num_items_in_batch=100, need_d_weight=True, weight=w
    )


def _worker_parity(
    rank: int,
    world_size: int,
    port: int,
    valid_counts: list[int],
    dtype_name: str,
    use_tensor_denom: bool,
    use_shift_labels: bool,
    use_softcap: bool,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["HALO_FLCE_BALANCE_MIN_SKEW"] = "8"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        dtype = getattr(torch, dtype_name)
        seq_len = 132
        hidden_size = 24
        vocab_size = 67
        chunk_rows = 19

        # Identical shared lm_head.weight across all ranks.
        w_gen = torch.Generator().manual_seed(_SEED)
        weight_base = torch.randn((vocab_size, hidden_size), generator=w_gen, dtype=torch.float32).to(dtype)

        # Distinct per-rank hidden states and skewed valid completion masks.
        r_gen = torch.Generator().manual_seed(_SEED + 100 + rank)
        hidden_base = torch.randn((1, seq_len, hidden_size), generator=r_gen, dtype=torch.float32).to(dtype)
        labels = _make_labels_with_valid_count(
            seq_len,
            valid_counts[rank],
            vocab_size,
            r_gen,
            shifted=not use_shift_labels,
        )
        total_valid = sum(valid_counts)
        num_items: int | torch.Tensor = (
            torch.tensor(total_valid, dtype=torch.float32) if use_tensor_denom else total_valid
        )
        labels_kw = {"shift_labels": labels} if use_shift_labels else {"labels": labels}
        extra_kw = {"logit_scale": 0.5, "softcap": 15.0} if use_softcap else {}
        grad_out = torch.tensor(1.75, dtype=torch.float32)

        # 1) Unbalanced reference (HALO_FLCE_BALANCE_TOKENS=0).
        os.environ["HALO_FLCE_BALANCE_TOKENS"] = "0"
        reset_sync_free_flce_counts()
        h_ref = hidden_base.clone().requires_grad_(True)
        w_ref = weight_base.clone().requires_grad_(True)
        loss_ref, acc_ref = sync_free_causal_lm_loss(
            h_ref,
            w_ref,
            num_items_in_batch=num_items,
            return_token_accuracy=True,
            chunk_rows=chunk_rows,
            **labels_kw,
            **extra_kw,
        )
        loss_ref.backward(grad_out)
        assert get_sync_free_flce_counts()["balanced_calls"] == 0
        assert h_ref.grad is not None and w_ref.grad is not None
        global_dw_ref = w_ref.grad.detach().float().clone()
        dist.all_reduce(global_dw_ref, op=dist.ReduceOp.SUM)

        # 2) Balanced path (HALO_FLCE_BALANCE_TOKENS=1).
        os.environ["HALO_FLCE_BALANCE_TOKENS"] = "1"
        reset_sync_free_flce_counts()
        h_bal = hidden_base.clone().requires_grad_(True)
        w_bal = weight_base.clone().requires_grad_(True)
        loss_bal, acc_bal = sync_free_causal_lm_loss(
            h_bal,
            w_bal,
            num_items_in_batch=num_items,
            return_token_accuracy=True,
            chunk_rows=chunk_rows,
            **labels_kw,
            **extra_kw,
        )
        loss_bal.backward(grad_out)
        assert get_sync_free_flce_counts()["balanced_calls"] == 1
        assert h_bal.grad is not None and w_bal.grad is not None
        global_dw_bal = w_bal.grad.detach().float().clone()
        dist.all_reduce(global_dw_bal, op=dist.ReduceOp.SUM)

        assert acc_ref is not None and acc_bal is not None
        torch.testing.assert_close(loss_bal, loss_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(acc_bal, acc_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(h_bal.grad.float(), h_ref.grad.float(), atol=1e-4, rtol=1e-4)
        dw_atol, dw_rtol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-3, 2e-2)
        torch.testing.assert_close(global_dw_bal, global_dw_ref, atol=dw_atol, rtol=dw_rtol)

        if valid_counts[rank] == 0:
            assert float(loss_bal.detach()) == 0.0
            assert float(acc_bal.detach()) == 0.0
            torch.testing.assert_close(h_bal.grad, torch.zeros_like(h_bal.grad), atol=0.0, rtol=0.0)
    finally:
        dist.destroy_process_group()


def _worker_graceful_skips(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["HALO_FLCE_BALANCE_TOKENS"] = "1"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        seq_len, hidden_size, vocab_size = 132, 16, 41
        valid_counts = [8, 120]
        w_gen = torch.Generator().manual_seed(_SEED + 500)
        weight_base = torch.randn((vocab_size, hidden_size), generator=w_gen)
        r_gen = torch.Generator().manual_seed(_SEED + 600 + rank)
        hidden_base = torch.randn((1, seq_len, hidden_size), generator=r_gen)
        labels = _make_labels_with_valid_count(seq_len, valid_counts[rank], vocab_size, r_gen)

        # Case 1: num_items_in_batch is None -> must skip gracefully.
        os.environ["HALO_FLCE_BALANCE_MIN_SKEW"] = "8"
        reset_sync_free_flce_counts()
        h = hidden_base.clone().requires_grad_(True)
        w = weight_base.clone().requires_grad_(True)
        loss, acc = sync_free_causal_lm_loss(h, w, labels=labels, num_items_in_batch=None, return_token_accuracy=True)
        loss.backward()
        assert get_sync_free_flce_counts()["balanced_calls"] == 0
        assert acc is not None and torch.isfinite(loss)

        # Case 2: num_items_in_batch differs across ranks (Python int) -> must skip gracefully and match unbalanced.
        for bad_denom in (100 + rank * 50, torch.tensor(100 + rank * 50, dtype=torch.float32)):
            os.environ["HALO_FLCE_BALANCE_TOKENS"] = "0"
            h_ref = hidden_base.clone().requires_grad_(True)
            w_ref = weight_base.clone().requires_grad_(True)
            loss_ref, acc_ref = sync_free_causal_lm_loss(
                h_ref, w_ref, labels=labels, num_items_in_batch=bad_denom, return_token_accuracy=True
            )
            loss_ref.backward()

            os.environ["HALO_FLCE_BALANCE_TOKENS"] = "1"
            reset_sync_free_flce_counts()
            h_got = hidden_base.clone().requires_grad_(True)
            w_got = weight_base.clone().requires_grad_(True)
            loss_got, acc_got = sync_free_causal_lm_loss(
                h_got, w_got, labels=labels, num_items_in_batch=bad_denom, return_token_accuracy=True
            )
            loss_got.backward()
            assert get_sync_free_flce_counts()["balanced_calls"] == 0
            torch.testing.assert_close(loss_got, loss_ref, atol=1e-6, rtol=1e-6)
            assert acc_got is not None and acc_ref is not None
            torch.testing.assert_close(acc_got, acc_ref, atol=1e-6, rtol=1e-6)
            assert h_got.grad is not None and h_ref.grad is not None
            assert w_got.grad is not None and w_ref.grad is not None
            torch.testing.assert_close(h_got.grad, h_ref.grad, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(w_got.grad, w_ref.grad, atol=1e-6, rtol=1e-6)

        # Case 3: skew (112) below HALO_FLCE_BALANCE_MIN_SKEW (256) -> must skip gracefully.
        os.environ["HALO_FLCE_BALANCE_MIN_SKEW"] = "256"
        reset_sync_free_flce_counts()
        h = hidden_base.clone().requires_grad_(True)
        w = weight_base.clone().requires_grad_(True)
        loss, _ = sync_free_causal_lm_loss(h, w, labels=labels, num_items_in_batch=128, return_token_accuracy=True)
        loss.backward()
        assert get_sync_free_flce_counts()["balanced_calls"] == 0

        # Case 4: bias is not None -> must skip gracefully.
        os.environ["HALO_FLCE_BALANCE_MIN_SKEW"] = "8"
        reset_sync_free_flce_counts()
        h = hidden_base.clone().requires_grad_(True)
        w = weight_base.clone().requires_grad_(True)
        b = torch.zeros(vocab_size, requires_grad=True)
        loss, _ = sync_free_causal_lm_loss(
            h, w, labels=labels, bias=b, num_items_in_batch=128, return_token_accuracy=True
        )
        loss.backward()
        assert get_sync_free_flce_counts()["balanced_calls"] == 0
    finally:
        dist.destroy_process_group()


def _worker_tp_mesh_skip(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["HALO_FLCE_BALANCE_TOKENS"] = "1"
    os.environ["HALO_FLCE_BALANCE_MIN_SKEW"] = "4"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # Build a real 2D (dp=2, tp=2) DeviceMesh and confirm FLCE balancing safely skips.
        _mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
        assert _has_non_dp_world_parallelism(world_size) is True

        seq_len, hidden_size, vocab_size = 64, 16, 37
        valid_counts = [4, 4, 60, 60]
        r_gen = torch.Generator().manual_seed(_SEED + 900 + rank)
        h = torch.randn((1, seq_len, hidden_size), generator=r_gen, requires_grad=True)
        w = torch.randn(
            (vocab_size, hidden_size), generator=torch.Generator().manual_seed(_SEED + 901), requires_grad=True
        )
        labels = _make_labels_with_valid_count(seq_len, valid_counts[rank], vocab_size, r_gen)

        reset_sync_free_flce_counts()
        loss, _ = sync_free_causal_lm_loss(
            h, w, labels=labels, num_items_in_batch=sum(valid_counts), return_token_accuracy=True
        )
        loss.backward()
        assert get_sync_free_flce_counts()["balanced_calls"] == 0
        del _mesh
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("use_tensor_denom", [False, True])
def test_multirank_gloo_world2_parity(dtype_name: str, use_tensor_denom: bool):
    port = _find_free_port()
    mp.spawn(
        _worker_parity,
        args=(2, port, [8, 120], dtype_name, use_tensor_denom, False, False),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_multirank_gloo_world4_parity_with_zero_valid_rank_and_softcap(dtype_name: str):
    port = _find_free_port()
    mp.spawn(
        _worker_parity,
        args=(4, port, [0, 17, 105, 14], dtype_name, False, True, True),
        nprocs=4,
        join=True,
    )


def test_multirank_gloo_graceful_skips():
    port = _find_free_port()
    mp.spawn(_worker_graceful_skips, args=(2, port), nprocs=2, join=True)


def test_multirank_gloo_skips_when_tp_mesh_active():
    port = _find_free_port()
    mp.spawn(_worker_tp_mesh_skip, args=(4, port), nprocs=4, join=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
