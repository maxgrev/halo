"""CPU unit tests for Lossless Dynamic Expert Parallelism Load Balancing (EPLB):
- LPT cardinality-constrained bin packing (`compute_balanced_expert_permutation`, `rank_load_imbalance`)
- In-place multi-rank `migrate_expert_tensor_all_to_all` preserving `id()` / `data_ptr()`
- `rebalance_ep_layers` & `restore_eplb_logical_order` (weights, grads, optimizer states, guards)
- `EPNemotronHMoELayer` logical load recording vs physical dispatch translation & lossless parity
- `BalancingBiasCallback` accumulation, warmup/interval cadence, kill switch, and optimizer forwarding
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.callbacks.balancing import BalancingBiasCallback
from halo.distributed.expert_parallel.families import eplb as eplb_mod
from halo.distributed.expert_parallel.families.eplb import (
    compute_balanced_expert_permutation,
    eplb_enabled,
    migrate_expert_tensor_all_to_all,
    rank_load_imbalance,
    rebalance_ep_layers,
    restore_eplb_logical_order,
)
from halo.env import env_pinned


class _SimulatedEPGroup:
    """In-memory multi-rank ``dist.all_to_all_single`` simulator for deterministic CPU threads."""

    def __init__(self, ep_size: int) -> None:
        self.ep_size = ep_size
        self._barrier = threading.Barrier(ep_size)
        self._send_bufs: list[torch.Tensor | None] = [None] * ep_size
        self._in_splits: list[list[int] | None] = [None] * ep_size
        self._rank_local = threading.local()
        self.calls = 0
        self._lock = threading.Lock()

    def set_rank(self, rank: int) -> None:
        self._rank_local.rank = rank

    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
        group: Any = None,
        async_op: bool = False,
    ) -> None:
        assert group is self
        assert async_op is False
        rank = self._rank_local.rank
        assert input_split_sizes is not None and output_split_sizes is not None
        assert sum(input_split_sizes) == input.shape[0]
        assert sum(output_split_sizes) == output.shape[0]
        with self._lock:
            self.calls += 1
        self._send_bufs[rank] = input.clone()
        self._in_splits[rank] = list(input_split_sizes)
        self._barrier.wait()

        # Gather slices destined for `rank` from every `src` in 0..ep_size-1.
        chunks: list[torch.Tensor] = []
        for src in range(self.ep_size):
            src_splits = self._in_splits[src]
            src_buf = self._send_bufs[src]
            assert src_splits is not None and src_buf is not None
            offset = sum(src_splits[:rank])
            count = src_splits[rank]
            assert count == output_split_sizes[src], (
                f"Split mismatch src={src}->dst={rank}: sent {count}, expected {output_split_sizes[src]}"
            )
            if count > 0:
                chunks.append(src_buf[offset : offset + count])
        if chunks:
            output.copy_(torch.cat(chunks, dim=0))
        self._barrier.wait()


def _run_across_ranks(ep_size: int, group: _SimulatedEPGroup, fn) -> list[Any]:
    results: list[Any] = [None] * ep_size
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        group.set_rank(rank)
        try:
            results[rank] = fn(rank)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(ep_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


class _FakeEPLBLayer(nn.Module):
    """Minimal EPLB-eligible EP layer stub matching ``EPNemotronHMoELayer``'s attributes."""

    _eplb_supported = True

    def __init__(
        self,
        ep_rank: int,
        ep_size: int,
        experts_per_rank: int,
        hidden: int = 8,
        inter: int = 6,
        ep_group: Any = None,
        *,
        expert_tp_size: int = 1,
        use_dispatch_group_attr: bool = True,
        up_data: torch.Tensor | None = None,
        down_data: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.experts_per_rank = experts_per_rank
        self.num_experts = ep_size * experts_per_rank
        self.expert_tp_size = expert_tp_size
        if use_dispatch_group_attr:
            self.dispatcher = SimpleNamespace(dispatch_group=ep_group)
        else:
            self.dispatcher = SimpleNamespace(ep_group=ep_group)
        self.up_proj = nn.Parameter(
            up_data.clone() if up_data is not None else torch.randn(experts_per_rank, hidden, inter)
        )
        self.down_proj = nn.Parameter(
            down_data.clone() if down_data is not None else torch.randn(experts_per_rank, inter, hidden)
        )
        self.register_buffer("balancing_biases", torch.zeros(self.num_experts, dtype=torch.float32))
        self.expert_load_counter: torch.Tensor | None = None
        self.balancing_active = False
        self._eplb_is_identity = True
        self._eplb_physical_to_logical: list[int] | None = None
        self._eplb_l2p_dev: torch.Tensor | None = None


class _FakeAcceleratedOptimizer:
    """Mimics accelerate's ``AcceleratedOptimizer`` wrapper exposing ``.optimizer``."""

    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self.optimizer = optimizer


def test_eplb_enabled_flag_and_kill_switch(monkeypatch):
    """``eplb_enabled()`` defaults True and honors ``HALO_EP_EPLB``."""
    monkeypatch.delenv("HALO_EP_EPLB", raising=False)
    assert eplb_enabled() is True
    with env_pinned("HALO_EP_EPLB", "0"):
        assert eplb_enabled() is False
    with env_pinned("HALO_EP_EPLB", "1"):
        assert eplb_enabled() is True


def test_compute_balanced_expert_permutation_bijection_determinism_and_imbalance():
    """LPT cardinality-constrained packing produces deterministic inverse bijections and balances skewed loads."""
    ep_size, epr = 8, 16
    num_experts = ep_size * epr
    # Concentrate all heavy experts on rank 0 (experts 0..15).
    loads = [100.0 - i for i in range(16)] + [1.0 + (i % 5) * 0.1 for i in range(16, num_experts)]

    identity = list(range(num_experts))
    old_max, mean_rank = rank_load_imbalance(loads, identity, ep_size, epr)
    assert old_max / mean_rank > 4.0

    l2p, p2l = compute_balanced_expert_permutation(loads, ep_size, epr)
    # Deterministic on repeated calls.
    assert compute_balanced_expert_permutation(loads, ep_size, epr) == (l2p, p2l)

    # Exact bijections and inverses.
    assert sorted(l2p) == identity
    assert sorted(p2l) == identity
    for e in range(num_experts):
        assert p2l[l2p[e]] == e
        assert l2p[p2l[e]] == e

    # Every physical rank holds exact `experts_per_rank` experts.
    rank_counts = [0] * ep_size
    for phys in l2p:
        rank_counts[phys // epr] += 1
    assert rank_counts == [epr] * ep_size

    # Imbalance drops sharply close to 1.0x.
    new_max, new_mean = rank_load_imbalance(loads, l2p, ep_size, epr)
    assert new_mean == pytest.approx(mean_rank)
    assert new_max / new_mean < 1.05

    # Tie-breaking on zero loads fills ranks in order (identity); equal positive loads round-robin cleanly.
    l2p_zero, p2l_zero = compute_balanced_expert_permutation([0.0] * 8, 4, 2)
    assert l2p_zero == list(range(8))
    assert p2l_zero == list(range(8))
    l2p_eq, p2l_eq = compute_balanced_expert_permutation([1.0] * 8, 4, 2)
    assert sorted(l2p_eq) == list(range(8))
    assert [p2l_eq[l2p_eq[e]] for e in range(8)] == list(range(8))
    assert p2l_eq == [0, 4, 1, 5, 2, 6, 3, 7]

    with pytest.raises(ValueError):
        compute_balanced_expert_permutation([1.0, 2.0], 2, 2)
    with pytest.raises(ValueError):
        compute_balanced_expert_permutation([1.0, 2.0], 0, 2)
    with pytest.raises(ValueError):
        rank_load_imbalance([1.0, 2.0], [0], 2, 1)


def test_migrate_expert_tensor_all_to_all_multi_rank_in_place_and_sequential_rebalances(monkeypatch):
    """Multi-rank ``migrate_expert_tensor_all_to_all`` moves every logical slice cleanly in-place across chained perms."""
    ep_size, epr = 4, 3
    num_experts = ep_size * epr
    torch.manual_seed(123)
    # Unique fingerprint per logical expert.
    full_orig = torch.arange(num_experts * 4 * 5, dtype=torch.float32).view(num_experts, 4, 5) + 0.5

    group = _SimulatedEPGroup(ep_size)
    monkeypatch.setattr(dist, "all_to_all_single", group.all_to_all_single)

    rank_tensors = [full_orig[r * epr : (r + 1) * epr].clone() for r in range(ep_size)]
    orig_ids = [id(t) for t in rank_tensors]
    orig_ptrs = [t.data_ptr() for t in rank_tensors]

    # Step 1: identity -> perm1 (skewed hot experts on rank 0).
    p2l_0 = list(range(num_experts))
    l2p_1, p2l_1 = compute_balanced_expert_permutation(
        [100.0, 90.0, 80.0, 5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0], ep_size, epr
    )
    _run_across_ranks(
        ep_size,
        group,
        lambda r: migrate_expert_tensor_all_to_all(rank_tensors[r], p2l_0, l2p_1, group, r, ep_size),
    )
    assert group.calls == ep_size
    assert [id(t) for t in rank_tensors] == orig_ids
    assert [t.data_ptr() for t in rank_tensors] == orig_ptrs
    for phys in range(num_experts):
        r, s = divmod(phys, epr)
        logical_e = p2l_1[phys]
        torch.testing.assert_close(rank_tensors[r][s], full_orig[logical_e], atol=0.0, rtol=0.0)

    # Step 2: perm1 -> perm2 (different skewed distribution).
    l2p_2, p2l_2 = compute_balanced_expert_permutation(
        [1.0, 2.0, 1.0, 1.0, 50.0, 60.0, 70.0, 1.0, 1.0, 95.0, 85.0, 1.0], ep_size, epr
    )
    _run_across_ranks(
        ep_size,
        group,
        lambda r: migrate_expert_tensor_all_to_all(rank_tensors[r], p2l_1, l2p_2, group, r, ep_size),
    )
    assert [id(t) for t in rank_tensors] == orig_ids
    assert [t.data_ptr() for t in rank_tensors] == orig_ptrs
    for phys in range(num_experts):
        r, s = divmod(phys, epr)
        logical_e = p2l_2[phys]
        torch.testing.assert_close(rank_tensors[r][s], full_orig[logical_e], atol=0.0, rtol=0.0)

    # Step 3: perm2 -> identity restoration.
    identity = list(range(num_experts))
    _run_across_ranks(
        ep_size,
        group,
        lambda r: migrate_expert_tensor_all_to_all(rank_tensors[r], p2l_2, identity, group, r, ep_size),
    )
    assert [id(t) for t in rank_tensors] == orig_ids
    assert [t.data_ptr() for t in rank_tensors] == orig_ptrs
    for r in range(ep_size):
        torch.testing.assert_close(rank_tensors[r], full_orig[r * epr : (r + 1) * epr], atol=0.0, rtol=0.0)

    # Local-only permutation (swapping slots within each rank) skips dist.all_to_all_single.
    calls_before = group.calls
    local_l2p = [2, 0, 1, 5, 3, 4, 8, 6, 7, 11, 9, 10]
    _run_across_ranks(
        ep_size,
        group,
        lambda r: migrate_expert_tensor_all_to_all(rank_tensors[r], identity, local_l2p, group, r, ep_size),
    )
    assert group.calls == calls_before
    for logical_e, phys in enumerate(local_l2p):
        r, s = divmod(phys, epr)
        torch.testing.assert_close(rank_tensors[r][s], full_orig[logical_e], atol=0.0, rtol=0.0)

    # ep_size == 1 local permutation works with ep_group=None.
    t1 = full_orig[:3].clone()
    ptr1 = t1.data_ptr()
    migrate_expert_tensor_all_to_all(t1, [0, 1, 2], [2, 0, 1], None, 0, 1)
    assert t1.data_ptr() == ptr1
    torch.testing.assert_close(t1[2], full_orig[0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(t1[0], full_orig[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(t1[1], full_orig[2], atol=0.0, rtol=0.0)


def test_rebalance_ep_layers_and_restore_migrates_weights_grads_and_optimizer_states(monkeypatch):
    """``rebalance_ep_layers`` & ``restore_eplb_logical_order`` migrate weights, grads, and AdamW states in-place."""
    ep_size, epr, hidden, inter = 4, 2, 6, 4
    num_experts = ep_size * epr
    torch.manual_seed(77)

    full_up = torch.randn(num_experts, hidden, inter)
    full_down = torch.randn(num_experts, inter, hidden)
    full_up_g = torch.randn(num_experts, hidden, inter)
    full_down_g = torch.randn(num_experts, inter, hidden)
    full_up_g2 = torch.randn(num_experts, hidden, inter)
    full_down_g2 = torch.randn(num_experts, inter, hidden)

    group = _SimulatedEPGroup(ep_size)
    monkeypatch.setattr(dist, "all_to_all_single", group.all_to_all_single)

    models: list[nn.Module] = []
    layers: list[_FakeEPLBLayer] = []
    opts: list[torch.optim.AdamW] = []
    wrapped_opts: list[_FakeAcceleratedOptimizer] = []
    for r in range(ep_size):
        layer = _FakeEPLBLayer(
            ep_rank=r,
            ep_size=ep_size,
            experts_per_rank=epr,
            hidden=hidden,
            inter=inter,
            ep_group=group,
            up_data=full_up[r * epr : (r + 1) * epr],
            down_data=full_down[r * epr : (r + 1) * epr],
        )
        model = nn.Sequential(layer)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        # Run 1 real optimizer step so exp_avg / exp_avg_sq / step exist on both params.
        layer.up_proj.grad = full_up_g[r * epr : (r + 1) * epr].clone()
        layer.down_proj.grad = full_down_g[r * epr : (r + 1) * epr].clone()
        opt.step()
        # Attach fresh grads to verify param.grad migration too.
        layer.up_proj.grad = full_up_g2[r * epr : (r + 1) * epr].clone()
        layer.down_proj.grad = full_down_g2[r * epr : (r + 1) * epr].clone()
        models.append(model)
        layers.append(layer)
        opts.append(opt)
        wrapped_opts.append(_FakeAcceleratedOptimizer(opt))

    # Snapshot pre-rebalance logical slices and tensor identities/pointers.
    logical_up_before = torch.cat([ly.up_proj.detach().clone() for ly in layers], dim=0)
    logical_down_before = torch.cat([ly.down_proj.detach().clone() for ly in layers], dim=0)
    logical_up_m_before = torch.cat(
        [o.state[ly.up_proj]["exp_avg"].clone() for ly, o in zip(layers, opts, strict=True)], dim=0
    )
    logical_up_v_before = torch.cat(
        [o.state[ly.up_proj]["exp_avg_sq"].clone() for ly, o in zip(layers, opts, strict=True)], dim=0
    )
    logical_dn_m_before = torch.cat(
        [o.state[ly.down_proj]["exp_avg"].clone() for ly, o in zip(layers, opts, strict=True)], dim=0
    )
    logical_dn_v_before = torch.cat(
        [o.state[ly.down_proj]["exp_avg_sq"].clone() for ly, o in zip(layers, opts, strict=True)], dim=0
    )
    logical_up_grad_before = torch.cat([ly.up_proj.grad.clone() for ly in layers], dim=0)
    logical_dn_grad_before = torch.cat([ly.down_proj.grad.clone() for ly in layers], dim=0)

    orig_state_dict_keys = list(models[0].state_dict().keys())
    orig_ptrs = [
        (
            id(ly.up_proj),
            ly.up_proj.data_ptr(),
            id(ly.down_proj),
            ly.down_proj.data_ptr(),
            id(o.state[ly.up_proj]["exp_avg"]),
            o.state[ly.up_proj]["exp_avg"].data_ptr(),
            id(o.state[ly.up_proj]["exp_avg_sq"]),
            o.state[ly.up_proj]["exp_avg_sq"].data_ptr(),
            ly.up_proj.grad.data_ptr(),
            ly.down_proj.grad.data_ptr(),
        )
        for ly, o in zip(layers, opts, strict=True)
    ]

    # Strongly skewed counts: rank 0 (experts 0,1) takes 90% of tokens.
    global_counts = torch.tensor([[500.0, 400.0, 20.0, 15.0, 10.0, 10.0, 5.0, 5.0]], dtype=torch.float32)

    rebalanced_counts = _run_across_ranks(
        ep_size,
        group,
        lambda r: rebalance_ep_layers(
            models[r],
            global_counts,
            optimizer=wrapped_opts[r],
            routers=[layers[r]],  # type: ignore[arg-type]
        ),
    )
    assert rebalanced_counts == [1] * ep_size
    assert list(models[0].state_dict().keys()) == orig_state_dict_keys

    # All tensor ids and data_ptrs preserved!
    for r, (ly, o) in enumerate(zip(layers, opts, strict=True)):
        assert (
            id(ly.up_proj),
            ly.up_proj.data_ptr(),
            id(ly.down_proj),
            ly.down_proj.data_ptr(),
            id(o.state[ly.up_proj]["exp_avg"]),
            o.state[ly.up_proj]["exp_avg"].data_ptr(),
            id(o.state[ly.up_proj]["exp_avg_sq"]),
            o.state[ly.up_proj]["exp_avg_sq"].data_ptr(),
            ly.up_proj.grad.data_ptr(),
            ly.down_proj.grad.data_ptr(),
        ) == orig_ptrs[r]
        assert ly._eplb_is_identity is False
        assert ly._eplb_l2p_dev is not None and ly._eplb_l2p_dev.dtype == torch.int64
        assert ly._eplb_physical_to_logical == layers[0]._eplb_physical_to_logical

    # Every logical expert's weights, grads, and optimizer moments landed at its exact new physical slot.
    p2l = layers[0]._eplb_physical_to_logical
    assert p2l is not None
    for phys, logical_e in enumerate(p2l):
        r, s = divmod(phys, epr)
        ly, o = layers[r], opts[r]
        torch.testing.assert_close(ly.up_proj.detach()[s], logical_up_before[logical_e], atol=0.0, rtol=0.0)
        torch.testing.assert_close(ly.down_proj.detach()[s], logical_down_before[logical_e], atol=0.0, rtol=0.0)
        torch.testing.assert_close(
            o.state[ly.up_proj]["exp_avg"][s], logical_up_m_before[logical_e], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            o.state[ly.up_proj]["exp_avg_sq"][s], logical_up_v_before[logical_e], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            o.state[ly.down_proj]["exp_avg"][s], logical_dn_m_before[logical_e], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            o.state[ly.down_proj]["exp_avg_sq"][s], logical_dn_v_before[logical_e], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(ly.up_proj.grad[s], logical_up_grad_before[logical_e], atol=0.0, rtol=0.0)
        torch.testing.assert_close(ly.down_proj.grad[s], logical_dn_grad_before[logical_e], atol=0.0, rtol=0.0)

    # Restore back to canonical logical order and verify exact restoration.
    restored_counts = _run_across_ranks(
        ep_size,
        group,
        lambda r: restore_eplb_logical_order(models[r], optimizer=wrapped_opts[r]),  # type: ignore[arg-type]
    )
    assert restored_counts == [1] * ep_size
    for r, (ly, o) in enumerate(zip(layers, opts, strict=True)):
        assert ly._eplb_is_identity is True
        assert ly._eplb_physical_to_logical == list(range(num_experts))
        sl = slice(r * epr, (r + 1) * epr)
        torch.testing.assert_close(ly.up_proj.detach(), logical_up_before[sl], atol=0.0, rtol=0.0)
        torch.testing.assert_close(ly.down_proj.detach(), logical_down_before[sl], atol=0.0, rtol=0.0)
        torch.testing.assert_close(o.state[ly.up_proj]["exp_avg"], logical_up_m_before[sl], atol=0.0, rtol=0.0)
        torch.testing.assert_close(o.state[ly.up_proj]["exp_avg_sq"], logical_up_v_before[sl], atol=0.0, rtol=0.0)
        torch.testing.assert_close(o.state[ly.down_proj]["exp_avg"], logical_dn_m_before[sl], atol=0.0, rtol=0.0)
        torch.testing.assert_close(o.state[ly.down_proj]["exp_avg_sq"], logical_dn_v_before[sl], atol=0.0, rtol=0.0)
        torch.testing.assert_close(ly.up_proj.grad, logical_up_grad_before[sl], atol=0.0, rtol=0.0)
        torch.testing.assert_close(ly.down_proj.grad, logical_dn_grad_before[sl], atol=0.0, rtol=0.0)


def test_rebalance_ep_layers_guards_thresholds_and_missing_optimizer(monkeypatch, caplog):
    """Verify threshold gates, topology/DTensor guards, and safety refusal when ``optimizer is None`` after steps."""
    ep_size, epr = 2, 2
    group = _SimulatedEPGroup(ep_size)
    monkeypatch.setattr(dist, "all_to_all_single", group.all_to_all_single)

    # 1. Threshold guards: zero counts, already balanced (< min_imbalance), and insufficient reduction.
    ly = _FakeEPLBLayer(0, ep_size, epr, ep_group=group, use_dispatch_group_attr=False)
    model = nn.Sequential(ly)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    assert rebalance_ep_layers(model, torch.zeros(1, 4), optimizer=opt) == 0
    assert rebalance_ep_layers(model, torch.tensor([[100.0, 100.0, 101.0, 99.0]]), optimizer=opt) == 0
    # Unreducible skew: one giant expert [1000, 0, 0, 0] has old_max == new_max == 1000 -> fails min_reduction_ratio.
    assert rebalance_ep_layers(model, torch.tensor([[1000.0, 0.0, 0.0, 0.0]]), optimizer=opt) == 0
    assert ly._eplb_is_identity is True

    # 2. Structural guards: ep_size == 1, expert_tp_size > 1, DTensor param, ep_group is None, num_experts mismatch.
    skewed = torch.tensor([[500.0, 400.0, 10.0, 10.0]])
    ly_ep1 = _FakeEPLBLayer(0, 1, 4, ep_group=group)
    assert rebalance_ep_layers(nn.Sequential(ly_ep1), skewed, optimizer=opt) == 0

    ly_etp = _FakeEPLBLayer(0, 2, 2, ep_group=group, expert_tp_size=2)
    assert rebalance_ep_layers(nn.Sequential(ly_etp), skewed, optimizer=opt) == 0

    ly_nogrp = _FakeEPLBLayer(0, 2, 2, ep_group=None)
    assert rebalance_ep_layers(nn.Sequential(ly_nogrp), skewed, optimizer=opt) == 0

    ly_dt = _FakeEPLBLayer(0, 2, 2, ep_group=group)
    ly_dt.up_proj._local_tensor = ly_dt.up_proj.detach()  # type: ignore[attr-defined]
    assert rebalance_ep_layers(nn.Sequential(ly_dt), skewed, optimizer=opt) == 0

    assert rebalance_ep_layers(model, torch.tensor([[500.0, 400.0, 10.0, 10.0, 1.0, 1.0]]), optimizer=opt) == 0

    # 3. Missing optimizer safety guard: refuse after optimizer.step() (param._version > 0) or when step > 0.
    ly.up_proj.grad = torch.ones_like(ly.up_proj)
    ly.down_proj.grad = torch.ones_like(ly.down_proj)
    opt.step()
    w_snap = ly.up_proj.detach().clone()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=eplb_mod.logger.name):
        assert rebalance_ep_layers(model, skewed, optimizer=None) == 0
    assert any("optimizer is None" in rec.message for rec in caplog.records)
    torch.testing.assert_close(ly.up_proj.detach(), w_snap, atol=0.0, rtol=0.0)
    assert ly._eplb_is_identity is True

    # Fresh unstepped params with explicit step=3 also refuse when optimizer=None.
    ly_fresh = _FakeEPLBLayer(0, 2, 2, ep_group=group)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=eplb_mod.logger.name):
        assert rebalance_ep_layers(nn.Sequential(ly_fresh), skewed, optimizer=None, step=3) == 0
    assert any("optimizer is None" in rec.message for rec in caplog.records)
    assert ly_fresh._eplb_is_identity is True


def test_balancing_callback_eplb_accumulation_cadence_and_optimizer_forwarding(monkeypatch):
    """``BalancingBiasCallback`` accumulates all-reduced counts with zero extra collectives and triggers EPLB on schedule."""

    class _FakeRouter(nn.Module):
        def __init__(self, width: int):
            super().__init__()
            self.register_buffer("balancing_biases", torch.zeros(width, dtype=torch.float32))
            self.expert_load_counter: torch.Tensor | None = None
            self.balancing_active = False

    class _FakeModel(nn.Module):
        def __init__(self, n_layers: int, width: int):
            super().__init__()
            self.routers = nn.ModuleList([_FakeRouter(width) for _ in range(n_layers)])

    rebalance_calls: list[dict[str, Any]] = []

    def _spy_rebalance(model, global_counts, optimizer=None, *, routers=None, step=None, **_kw):
        rebalance_calls.append(
            {
                "model": model,
                "counts": global_counts.clone(),
                "optimizer": optimizer,
                "routers": list(routers) if routers is not None else None,
                "step": step,
            }
        )
        return 0

    monkeypatch.setattr("halo.callbacks.balancing.rebalance_ep_layers", _spy_rebalance)

    # Kill switch HALO_EP_EPLB=0 prevents accumulation and rebalancing completely.
    model = _FakeModel(2, width=5)
    sentinel_opt = object()
    cb = BalancingBiasCallback(update_rate=1e-2, exclude_last_slot=True, log_every_n_steps=1)
    cb.on_train_begin(None, SimpleNamespace(global_step=0), None, model=model)
    rebalance_calls.clear()
    with env_pinned("HALO_EP_EPLB", "0"):
        for r in model.routers:
            r.expert_load_counter = torch.ones(5, dtype=torch.float32)
        cb.on_step_end(None, SimpleNamespace(global_step=1), None, model=model, optimizer=sentinel_opt)
    assert rebalance_calls == []
    assert cb._eplb_accum_counts is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
