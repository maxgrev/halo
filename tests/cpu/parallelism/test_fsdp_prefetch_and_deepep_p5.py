#!/usr/bin/env python
"""Unit tests for Wave 5A/5B: Hopper DeepEP V1 auto-selection & wide SMs, FSDP2 explicit & async prefetching,
ZeRO-2 unit sizing, async deferred FSDP2 ReduceScatter, untied lm_head sharding + Liger FLCE hook, and multi-layer
bucketed EP replicated grad sync with batched BF16 scatter & eager draining."""

from __future__ import annotations

import copy
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from accelerate.data_loader import DataLoaderShard, prepare_data_loader
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.tensor import DTensor
from torch.utils.data import DataLoader

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import grad_sync as grad_sync_mod
from halo.env import env_flag
from halo.models.gradient_checkpointing import (
    enable_scoped_gradient_checkpointing,
    estimate_fsdp_transient_overhead_bytes,
)
from halo.trainers.distributed_trainer import (
    ALL_ONES_MASK_VERSION_ATTR,
    DistributedTrainerMixin,
    _wrap_dataloader_stamp_all_ones_mask,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

# ---------------------------------------------------------------------------
# 1. DeepEP Hopper intranode Legacy V1 auto-selection + wide SMs
# ---------------------------------------------------------------------------


class _FakeDispatcher:
    def __init__(self, *, ep_size: int = 8, spans_domains: bool = False, hidden_dim: int = 2688):
        self.ep_size = ep_size
        self.spans_domains = spans_domains
        self.hidden_dim = hidden_dim
        self.num_experts = 128
        self.dispatch_group = object()
        self.ep_config = SimpleNamespace(expert_tp_size=1)


class _FakeLegacyBuffer:
    sms_calls: list[int] = []

    def __init__(self, group, **kwargs):
        self.group = group
        self.kwargs = kwargs

    @classmethod
    def set_num_sms(cls, n: int) -> None:
        cls.sms_calls.append(n)

    @staticmethod
    def get_dispatch_config(num_ranks: int):
        return SimpleNamespace(get_nvl_buffer_size_hint=lambda hidden_bytes, ranks: hidden_bytes * ranks * 64)

    get_combine_config = get_dispatch_config

    def destroy(self) -> None:
        pass


class _FakeElasticBuffer:
    def __init__(self, theoretical_sms: int = 14):
        self._theoretical_sms = theoretical_sms

    def get_theoretical_num_sms(self, num_experts: int, num_topk: int) -> int:
        return self._theoretical_sms


def _patch_hopper_env(monkeypatch, *, cuda: bool = True, capability=(9, 0), local_world: int = 8, has_v1: bool = True):
    monkeypatch.setattr(backends_mod.torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(backends_mod.torch.cuda, "get_device_capability", lambda *a, **kw: capability)
    monkeypatch.setattr(backends_mod, "get_local_world_size", lambda: local_world)
    ns = (
        SimpleNamespace(ElasticBuffer=_FakeElasticBuffer, Buffer=_FakeLegacyBuffer)
        if has_v1
        else SimpleNamespace(ElasticBuffer=_FakeElasticBuffer)
    )
    monkeypatch.setattr(backends_mod, "deep_ep", lambda: ns)


def test_hopper_intranode_auto_selects_legacy_v1(monkeypatch):
    _patch_hopper_env(monkeypatch)
    monkeypatch.delenv("HALO_DEEPEP_HOPPER_LEGACY_V1", raising=False)
    backend = backends_mod.build_ep_backend(_FakeDispatcher(ep_size=8, spans_domains=False), "auto")
    assert isinstance(backend, backends_mod._LegacyBackend)


def test_explicit_elastic_stays_elastic_on_hopper(monkeypatch):
    _patch_hopper_env(monkeypatch)
    monkeypatch.delenv("HALO_DEEPEP_HOPPER_LEGACY_V1", raising=False)
    backend = backends_mod.build_ep_backend(_FakeDispatcher(ep_size=8, spans_domains=False), "elastic")
    assert isinstance(backend, backends_mod._ElasticBackend)


def test_hopper_legacy_v1_kill_switch_falls_back_to_elastic(monkeypatch):
    _patch_hopper_env(monkeypatch)
    monkeypatch.setenv("HALO_DEEPEP_HOPPER_LEGACY_V1", "0")
    backend = backends_mod.build_ep_backend(_FakeDispatcher(ep_size=8, spans_domains=False), "auto")
    assert isinstance(backend, backends_mod._ElasticBackend)


@pytest.mark.parametrize(
    ("patch_kw", "disp_kw"),
    [
        ({"cuda": False}, {}),
        ({"capability": (10, 0)}, {}),
        ({"capability": (8, 0)}, {}),
        ({"has_v1": False}, {}),
        ({"local_world": 4}, {"ep_size": 8}),
        ({}, {"spans_domains": True}),
        ({}, {"ep_size": 3}),
    ],
    ids=["no_cuda", "blackwell", "ampere", "no_v1_buffer", "exceeds_local_world", "cross_node", "unsupported_ranks"],
)
def test_hopper_legacy_v1_fallbacks_to_elastic(monkeypatch, patch_kw, disp_kw):
    _patch_hopper_env(monkeypatch, **patch_kw)
    monkeypatch.delenv("HALO_DEEPEP_HOPPER_LEGACY_V1", raising=False)
    backend = backends_mod.build_ep_backend(_FakeDispatcher(**disp_kw), "auto")
    assert isinstance(backend, backends_mod._ElasticBackend)


def test_legacy_backend_sets_hopper_sms_default_and_override(monkeypatch):
    _patch_hopper_env(monkeypatch)
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", 0)
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    _FakeLegacyBuffer.sms_calls = []

    monkeypatch.delenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", raising=False)
    b1 = backends_mod._LegacyBackend(_FakeDispatcher(ep_size=8))
    b1.ensure(4096, 6, deterministic=False)
    assert _FakeLegacyBuffer.sms_calls == [64]

    # Odd override rounds down to even >= 2.
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", "35")
    b2 = backends_mod._LegacyBackend(_FakeDispatcher(ep_size=8))
    b2.ensure(4096, 6, deterministic=False)
    assert _FakeLegacyBuffer.sms_calls == [64, 34]

    # Zero disables the Hopper SM pin.
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", "0")
    b3 = backends_mod._LegacyBackend(_FakeDispatcher(ep_size=8))
    b3.ensure(4096, 6, deterministic=False)
    assert _FakeLegacyBuffer.sms_calls == [64, 34]


def test_elastic_backend_hopper_wide_sms_default_and_kill_switch(monkeypatch):
    _patch_hopper_env(monkeypatch)
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", 0)
    monkeypatch.delenv("HALO_DEEPEP_HOPPER_WIDE_SMS", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_HOPPER_WIDE_SMS_COUNT", raising=False)

    backend = backends_mod._ElasticBackend(_FakeDispatcher(ep_size=8, hidden_dim=2688))
    backend._arena = SimpleNamespace(buffer=_FakeElasticBuffer(theoretical_sms=14))
    assert backend._resolve_num_sms(6) == 48

    monkeypatch.setenv("HALO_DEEPEP_HOPPER_WIDE_SMS_COUNT", "32")
    assert backend._resolve_num_sms(6) == 32

    monkeypatch.setenv("HALO_DEEPEP_HOPPER_WIDE_SMS", "0")
    assert backend._resolve_num_sms(6) == 14


# ---------------------------------------------------------------------------
# 2. FSDP2 explicit forward/backward prefetching + ZeRO-2 unit size
# ---------------------------------------------------------------------------


@pytest.fixture
def single_rank_mesh(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def _tiny_qwen(num_layers: int = 6, *, tie_word_embeddings: bool = True) -> nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(
        TINY_DENSE_FAMILIES["qwen3"],
        overrides={
            "num_hidden_layers": num_layers,
            "vocab_size": 64,
            "tie_word_embeddings": tie_word_embeddings,
        },
    )


def test_layers_per_shard_group_cuda_default_and_override(monkeypatch):
    monkeypatch.delenv("HALO_FSDP_LAYERS_PER_UNIT", raising=False)
    assert fsdp_mod.LAYERS_PER_UNIT == 2
    assert fsdp_mod._CUDA_LAYERS_PER_UNIT == 16
    assert fsdp_mod.layers_per_shard_group(True, device_type="cuda") == 1
    assert fsdp_mod.layers_per_shard_group(False, device_type="cuda") == 16
    assert fsdp_mod.layers_per_shard_group(False, device_type="cpu") == 2

    monkeypatch.setattr(fsdp_mod.torch.cuda, "is_available", lambda: True)
    assert fsdp_mod.layers_per_shard_group(False) == 16
    monkeypatch.setattr(fsdp_mod.torch.cuda, "is_available", lambda: False)
    assert fsdp_mod.layers_per_shard_group(False) == 2

    monkeypatch.setenv("HALO_FSDP_LAYERS_PER_UNIT", "3")
    assert fsdp_mod.layers_per_shard_group(False, device_type="cpu") == 3
    assert fsdp_mod.layers_per_shard_group(False, device_type="cuda") == 3
    assert fsdp_mod.layers_per_shard_group(True, device_type="cuda") == 1


@pytest.mark.parametrize("reentrant", [False, True], ids=["nonreentrant", "reentrant"])
def test_fsdp2_explicit_prefetch_wiring_and_forward_backward(single_rank_mesh, monkeypatch, reentrant):
    monkeypatch.delenv("HALO_FSDP_EXPLICIT_PREFETCH", raising=False)
    model = _tiny_qwen(num_layers=6).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    fsdp_mod.apply_fsdp2_per_layer(
        model,
        single_rank_mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=fsdp_mod.IdentityParamSet(),
        layers_per_unit=2,
    )

    unit_roots = [model.model.layers[0], model.model.layers[2], model.model.layers[4]]
    states = [m._get_fsdp_state() for m in unit_roots]
    assert list(states[0]._states_to_forward_prefetch) == [states[1]]
    assert list(states[1]._states_to_forward_prefetch) == [states[2]]
    assert list(states[2]._states_to_forward_prefetch) == []
    assert list(states[0]._states_to_backward_prefetch) == []
    assert list(states[1]._states_to_backward_prefetch) == [states[0]]
    assert list(states[2]._states_to_backward_prefetch) == [states[1]]

    # Forward-only prefetch list suppresses iteration during backward recompute.
    monkeypatch.setattr(fsdp_mod, "is_bw", lambda: True)
    assert list(states[0]._states_to_forward_prefetch) == []
    monkeypatch.setattr(fsdp_mod, "is_bw", lambda: False)
    assert list(states[0]._states_to_forward_prefetch) == [states[1]]

    # Run a full forward + backward pass and verify all groups settle cleanly.
    ids = torch.randint(0, 64, (1, 8))
    loss = model(input_ids=ids).logits.float().square().mean()
    loss.backward()
    groups = fsdp_mod.fsdp2_param_groups(model)
    fsdp_mod.complete_fsdp2_post_backward(groups)
    fsdp_mod.reject_unfinished_fsdp2_backward(groups)
    assert all(group.is_sharded for group in groups)


def test_fsdp2_explicit_prefetch_kill_switch(single_rank_mesh, monkeypatch):
    monkeypatch.setenv("HALO_FSDP_EXPLICIT_PREFETCH", "0")
    model = _tiny_qwen(num_layers=6).train()
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    fsdp_mod.apply_fsdp2_per_layer(
        model,
        single_rank_mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=fsdp_mod.IdentityParamSet(),
        layers_per_unit=2,
    )
    for idx in (0, 2, 4):
        state = model.model.layers[idx]._get_fsdp_state()
        assert list(state._states_to_forward_prefetch) == []
        assert list(state._states_to_backward_prefetch) == []


def test_fsdp2_async_forward_prefetch_flag_and_unshard_behavior(single_rank_mesh, monkeypatch):
    monkeypatch.delenv("HALO_FSDP_EXPLICIT_PREFETCH", raising=False)
    monkeypatch.delenv("HALO_FSDP_ASYNC_PREFETCH", raising=False)
    model = _tiny_qwen(num_layers=4).train()
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    fsdp_mod.apply_fsdp2_per_layer(
        model,
        single_rank_mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=fsdp_mod.IdentityParamSet(),
        layers_per_unit=2,
    )
    unit0, unit1 = model.model.layers[0], model.model.layers[2]
    g0 = unit0._get_fsdp_state()._fsdp_param_group
    g1 = unit1._get_fsdp_state()._fsdp_param_group
    # On CPU, async forward prefetch is off by default.
    assert not getattr(g1, "_halo_async_forward_prefetch", False)
    assert g1.unshard_async_op is False

    # Trigger lazy_init via one forward/backward.
    ids = torch.randint(0, 64, (1, 6))
    model(input_ids=ids).logits.float().square().mean().backward()
    groups = fsdp_mod.fsdp2_param_groups(model)
    fsdp_mod.complete_fsdp2_post_backward(groups)
    assert g1.is_sharded

    # Spy on the underlying unshard before wrapping with _set_forward_prefetch(..., async_prefetch=True).
    seen_async_ops: list[bool] = []
    orig_unshard = g1.unshard

    def spy_unshard(async_op: bool = False):
        seen_async_ops.append(async_op)
        return orig_unshard(async_op)

    g1.unshard = spy_unshard
    fsdp_mod._set_forward_prefetch(unit0, [unit1], async_prefetch=True)
    assert getattr(g1, "_halo_async_forward_prefetch", False) is True
    assert g1.unshard_async_op is True
    assert not getattr(g0, "_halo_async_forward_prefetch", False)

    # Verify _prefetch_unshard(g1, "forward") calls underlying unshard with async_op=True.
    FSDPParamGroup._prefetch_unshard(g1, "forward")
    assert seen_async_ops == [True]
    assert g1._all_gather_result is not None
    g1.wait_for_unshard()
    assert g1.is_unsharded

    # Even if unshard(False) is called directly during FORWARD, wrapper promotes it to async_op=True.
    g1.reshard()
    seen_async_ops.clear()
    with g1.use_training_state(TrainingState.FORWARD):
        g1.unshard(False)
    assert seen_async_ops == [True]
    g1.wait_for_unshard()
    g1.reshard()

    # Wave 5C: IDLE outside backward also promotes to async_op=True (prefetched next unit is IDLE during prev forward).
    seen_async_ops.clear()
    g1.unshard(False)
    assert seen_async_ops == [True]
    g1.wait_for_unshard()
    g1.reshard()

    # Inside backward (is_bw() == True), explicit unshard(False) stays synchronous.
    seen_async_ops.clear()
    monkeypatch.setattr(fsdp_mod, "is_bw", lambda: True)
    g1.unshard(False)
    assert seen_async_ops == [False]
    g1.wait_for_unshard()
    g1.reshard()
    monkeypatch.setattr(fsdp_mod, "is_bw", lambda: False)

    # Verify embed_backbone forward-prefetches unit0.
    embed_state = model.model._get_fsdp_state()
    assert list(embed_state._states_to_forward_prefetch) == [unit0._get_fsdp_state()]


class _TrackingRSWork:
    def __init__(self) -> None:
        self.waited = False

    def wait(self) -> None:
        self.waited = True


def test_async_reduce_scatter_defers_wait_keeps_input_alive_and_matches_grads(single_rank_mesh, monkeypatch):
    ref_model = _tiny_qwen(num_layers=4, tie_word_embeddings=False).train()
    model = copy.deepcopy(ref_model).train()
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    fsdp_mod.apply_fsdp2_per_layer(
        model,
        single_rank_mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=fsdp_mod.IdentityParamSet(),
        layers_per_unit=2,
    )
    groups = fsdp_mod.fsdp2_param_groups(model)
    for group in groups:
        fsdp_mod._install_async_reduce_scatter(group)

    rs_records: list[tuple[bool, _TrackingRSWork, weakref.ref]] = []

    def fake_reduce_scatter(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
        output.copy_(input)
        work = _TrackingRSWork()
        rs_records.append((async_op, work, weakref.ref(input)))
        return work

    monkeypatch.setattr(fsdp_mod.dist, "reduce_scatter_tensor", fake_reduce_scatter)

    ids = torch.randint(0, 64, (1, 6), generator=torch.Generator().manual_seed(11))
    ref_model(input_ids=ids).logits.float().square().mean().backward()
    model(input_ids=ids).logits.float().square().mean().backward()
    fsdp_mod.complete_fsdp2_post_backward(groups)
    fsdp_mod.reject_unfinished_fsdp2_backward(groups)

    assert len(rs_records) == len(groups)
    assert all(async_op for async_op, _w, _r in rs_records)
    assert all(work.waited for _a, work, _r in rs_records)
    for (name, param), ref_param in zip(model.named_parameters(), ref_model.parameters(), strict=True):
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad.full_tensor(), ref_param.grad, msg=name)

    # Now test step-by-step deferral, rs_input lifetime, grad accumulation, post_accumulate hook, and finalize/complete.
    g0, g1 = (
        model.model.layers[0]._get_fsdp_state()._fsdp_param_group,
        model.model.layers[2]._get_fsdp_state()._fsdp_param_group,
    )
    comm_ctx = g0.comm_ctx
    assert comm_ctx is g1.comm_ctx
    rs_records.clear()

    # Record existing grads before testing accumulation on top of them.
    prev_g0_grads = [p.sharded_param.grad.full_tensor().clone() for p in g0.fsdp_params]
    hook_fired: list[int] = []
    hook_handle = g0.fsdp_params[0].sharded_param.register_post_accumulate_grad_hook(
        lambda p: hook_fired.append(id(p))
    )
    try:
        # Unshard g0 and g1 and populate deterministic unsharded grads.
        for g in (g0, g1):
            g.unshard()
            g.wait_for_unshard()
            for p in g.fsdp_params:
                p.unsharded_param.grad = torch.ones_like(p.unsharded_param)

        # Phase 10B default keeps max_pending=1 (saving ~4.8 GiB FP32 rs_input at 49k) while draining completed RS
        # non-blockingly and never flushing pending RS on a zero-grad group.
        monkeypatch.delenv("HALO_FSDP_MAX_PENDING_ASYNC_RS", raising=False)
        g0.post_backward()
        assert len(rs_records) == 1
        _async0, work0, input_ref0 = rs_records[0]
        assert not work0.waited, "g0's async RS must stay deferred until next group or finalize"
        assert len(comm_ctx._halo_pending_rs) == 1
        gc.collect()
        assert input_ref0() is not None, "rs_input must stay alive while async RS is pending"
        assert hook_fired == [], "post_accumulate hook must not fire before work.wait()"
        # Unflushed async RS must be flagged by reject_unfinished_fsdp2_backward.
        with pytest.raises(RuntimeError, match="unflushed async reduce-scatters"):
            fsdp_mod.reject_unfinished_fsdp2_backward(groups)

        # Calling g1.post_backward() with default max_pending=1 flushes g0 and queues g1.
        g1.post_backward()
        assert work0.waited, "g1.post_backward() must flush g0's pending async RS under default max_pending=1"
        assert hook_fired == [id(g0.fsdp_params[0].sharded_param)]
        for prev, p in zip(prev_g0_grads, g0.fsdp_params, strict=True):
            torch.testing.assert_close(p.sharded_param.grad.full_tensor(), prev + 1.0)
        assert len(rs_records) == 2
        _async1, work1, input_ref1 = rs_records[1]
        assert not work1.waited
        assert len(comm_ctx._halo_pending_rs) == 1
        gc.collect()
        assert input_ref0() is None, "flushed rs_input should be releasable"
        assert input_ref1() is not None

        # Even when all groups are sharded with no unsharded grads, complete_fsdp2_post_backward flushes g1.
        assert all(g.is_sharded for g in (g0, g1))
        fsdp_mod.complete_fsdp2_post_backward(groups)
        assert work1.waited
        assert comm_ctx._halo_pending_rs == []
        fsdp_mod.reject_unfinished_fsdp2_backward(groups)
        gc.collect()
        assert input_ref1() is None

        # With HALO_FSDP_MAX_PENDING_ASYNC_RS=2, g1.post_backward() queues alongside g0 without blocking.
        monkeypatch.setenv("HALO_FSDP_MAX_PENDING_ASYNC_RS", "2")
        hook_fired.clear()
        for g in (g0, g1):
            g.unshard()
            g.wait_for_unshard()
            g._training_state = TrainingState.PRE_BACKWARD
            for p in g.fsdp_params:
                p.unsharded_param.grad = torch.ones_like(p.unsharded_param)
        g0.post_backward()
        _async_c0, work_c0, input_ref_c0 = rs_records[-1]
        assert not work_c0.waited
        g1.post_backward()
        assert not work_c0.waited, "max_pending=2 keeps g0 in-flight while launching g1"
        _async_c1, work_c1, input_ref_c1 = rs_records[-1]
        assert not work_c1.waited
        assert len(comm_ctx._halo_pending_rs) == 2
        gc.collect()
        assert input_ref_c0() is not None and input_ref_c1() is not None
        fsdp_mod.complete_fsdp2_post_backward(groups)
        assert work_c0.waited and work_c1.waited
        assert comm_ctx._halo_pending_rs == []
        monkeypatch.delenv("HALO_FSDP_MAX_PENDING_ASYNC_RS", raising=False)

        # Verify finalize_backward() also flushes pending async RS directly.
        g0.unshard()
        g0.wait_for_unshard()
        for p in g0.fsdp_params:
            p.unsharded_param.grad = torch.full_like(p.unsharded_param, 2.0)
        g0._training_state = TrainingState.PRE_BACKWARD
        g0.post_backward()
        _async2, work2, _ref2 = rs_records[-1]
        assert not work2.waited
        g0.finalize_backward()
        assert work2.waited
        assert comm_ctx._halo_pending_rs == []

        # Verify unsupported fallback (reduce_grads=False) flushes and delegates cleanly.
        g0.unshard()
        g0.wait_for_unshard()
        for p in g0.fsdp_params:
            p.unsharded_param.grad = torch.ones_like(p.unsharded_param)
        g0.reduce_grads = False
        g0._training_state = TrainingState.PRE_BACKWARD
        count_before = len(rs_records)
        g0.post_backward()
        assert len(rs_records) == count_before
        assert g0.is_sharded
        assert fsdp_mod._holds_unsharded_grad(g0)
        g0.reduce_grads = True
        g0._training_state = TrainingState.IDLE
        fsdp_mod.complete_fsdp2_post_backward(groups)
        fsdp_mod.reject_unfinished_fsdp2_backward(groups)
    finally:
        hook_handle.remove()


def test_find_untied_lm_head_detects_untied_and_skips_tied_or_ignored():
    untied = _tiny_qwen(num_layers=2, tie_word_embeddings=False)
    reserved_untied = fsdp_mod._tied_parameters(untied)
    assert (
        fsdp_mod._find_untied_lm_head(untied, untied.model, reserved_untied, fsdp_mod.IdentityParamSet())
        is untied.lm_head
    )

    # Ignored lm_head weight is skipped.
    assert (
        fsdp_mod._find_untied_lm_head(
            untied, untied.model, reserved_untied, fsdp_mod.IdentityParamSet([untied.lm_head.weight])
        )
        is None
    )

    # Frozen lm_head is skipped.
    untied.lm_head.weight.requires_grad_(False)
    assert fsdp_mod._find_untied_lm_head(untied, untied.model, reserved_untied, fsdp_mod.IdentityParamSet()) is None

    # Tied embeddings are reserved for root and must not be sharded separately.
    tied = _tiny_qwen(num_layers=2, tie_word_embeddings=True)
    reserved_tied = fsdp_mod._tied_parameters(tied)
    assert fsdp_mod._find_untied_lm_head(tied, tied.model, reserved_tied, fsdp_mod.IdentityParamSet()) is None


def test_lm_head_backbone_hook_unshards_and_fires_post_backward_for_flce(single_rank_mesh):
    ref_model = _tiny_qwen(num_layers=4, tie_word_embeddings=False).train()
    model = copy.deepcopy(ref_model).train()
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)

    # Mirror the CUDA untied lm_head sharding layout on CPU single_rank_mesh.
    reserved = fsdp_mod._tied_parameters(model)
    ignored = fsdp_mod.IdentityParamSet()
    lm_head = fsdp_mod._find_untied_lm_head(model, model.model, reserved, ignored)
    assert lm_head is model.lm_head

    fsdp_mod.fully_shard(
        [model.model.layers[0], model.model.layers[1]],
        mesh=single_rank_mesh,
        mp_policy=policy,
        reshard_after_forward=False,
    )
    fsdp_mod._install_unit_hooks([model.model.layers[0], model.model.layers[1]])
    fsdp_mod.fully_shard(
        [model.model.layers[2], model.model.layers[3]],
        mesh=single_rank_mesh,
        mp_policy=policy,
        reshard_after_forward=False,
    )
    fsdp_mod._install_unit_hooks([model.model.layers[2], model.model.layers[3]])
    fsdp_mod.fully_shard(model.model, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)
    fsdp_mod.fully_shard(lm_head, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)
    fsdp_mod._set_forward_prefetch(model.model.layers[2], [lm_head], async_prefetch=False)
    fsdp_mod._install_lm_head_backbone_hook(model.model, lm_head)
    fsdp_mod.fully_shard(model, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)

    assert isinstance(lm_head, FSDPModule)
    lm_group = lm_head._get_fsdp_state()._fsdp_param_group
    u0_group = model.model.layers[0]._get_fsdp_state()._fsdp_param_group
    u1_group = model.model.layers[2]._get_fsdp_state()._fsdp_param_group
    assert lm_group is not None
    assert model._get_fsdp_state()._fsdp_param_group is None

    # Track post_backward firing order across lm_head and decoder units.
    pb_order: list[str] = []
    for name, grp in (("lm_head", lm_group), ("unit1", u1_group), ("unit0", u0_group)):
        orig_pb = grp.post_backward

        def _wrapped(orig=orig_pb, tag=name):
            def _fn(*unused):
                pb_order.append(tag)
                return orig(*unused)

            return _fn

        grp.post_backward = _wrapped()

    # Simulate Liger FLCE (skip_logits=True): run root pre-forward via model, access lm_head.weight directly without
    # calling model.lm_head(...).
    ids = torch.randint(0, 64, (1, 6), generator=torch.Generator().manual_seed(21))
    ref_hidden = ref_model.model(input_ids=ids).last_hidden_state
    ref_loss = F.linear(ref_hidden, ref_model.lm_head.weight).float().square().mean()
    ref_loss.backward()

    # Run through model's root forward by patching forward temporarily to an FLCE-style forward.
    orig_forward = model.forward

    def flce_like_forward(input_ids):
        out = model.model(input_ids=input_ids)
        assert lm_group.is_unsharded, "embed_backbone forward hook must unshard lm_head before FLCE reads weight"
        return F.linear(out.last_hidden_state, model.lm_head.weight).float().square().mean()

    model.forward = flce_like_forward
    try:
        loss = model(input_ids=ids)
        loss.backward()
    finally:
        model.forward = orig_forward

    groups = fsdp_mod.fsdp2_param_groups(model)
    fsdp_mod.complete_fsdp2_post_backward(groups)
    fsdp_mod.reject_unfinished_fsdp2_backward(groups)

    assert pb_order[0] == "lm_head", f"expected lm_head post_backward first, got {pb_order}"
    assert pb_order.index("lm_head") < pb_order.index("unit1") < pb_order.index("unit0")
    for (name, param), ref_param in zip(model.named_parameters(), ref_model.parameters(), strict=True):
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad.full_tensor(), ref_param.grad, msg=name)

    # Also verify _attach_post_backward_hook_to_output handles tuple, list, and bare tensor outputs.
    t = torch.randn(2, 4, requires_grad=True)
    out_tuple = fsdp_mod._attach_post_backward_hook_to_output(lm_group, (t, "meta"))
    assert isinstance(out_tuple, tuple) and out_tuple[1] == "meta" and out_tuple[0] is not t
    out_list = fsdp_mod._attach_post_backward_hook_to_output(lm_group, [t, "meta"])
    assert isinstance(out_list, list) and out_list[1] == "meta" and out_list[0] is not t
    out_tensor = fsdp_mod._attach_post_backward_hook_to_output(lm_group, t)
    assert torch.is_tensor(out_tensor) and out_tensor is not t


# ---------------------------------------------------------------------------
# 3. Bucketed EP replicated grad sync equivalence & straggler flush
# ---------------------------------------------------------------------------


class _DummyEPLayer(grad_sync_mod.EPGradSyncMixin, nn.Module):
    def __init__(self, ep_config, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.ep_config = ep_config
        self._grad_sync_hooks = []
        self.router = nn.Linear(8, 4, bias=False)
        self.shared_up = nn.Linear(8, 12, bias=False).to(torch.bfloat16)
        self.shared_down = nn.Linear(12, 8, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            self.router.weight.copy_(torch.randn(4, 8, generator=g))
            self.shared_up.weight.copy_(torch.randn(12, 8, generator=g).to(torch.bfloat16))
            self.shared_down.weight.copy_(torch.randn(8, 12, generator=g).to(torch.bfloat16))
        self._install_gradient_sync_hooks()

    def _live_router_module(self):
        return self.router

    def replicated_named_params(self):
        return [
            ("shared_up.weight", self.shared_up.weight),
            ("shared_down.weight", self.shared_down.weight),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.router(x).sum(dim=-1, keepdim=True)
        s = self.shared_down(self.shared_up(x.to(torch.bfloat16))).float()
        return x + 0.1 * r + s


class _FakeWork:
    def __init__(self):
        self.waited = False

    def wait(self) -> None:
        self.waited = True


def _run_bucketed_ep_layers(monkeypatch, *, num_layers: int, bucket_layers: int, divisor: int = 8):
    grad_sync_mod.flush_pending_dp_average_grads()
    monkeypatch.setenv("HALO_EP_ASYNC_DP_GRAD_SYNC", "1")
    monkeypatch.setenv("HALO_EP_GRAD_SYNC_BUCKET_LAYERS", str(bucket_layers))
    monkeypatch.setattr(grad_sync_mod, "should_sync_gradients", lambda: True)

    all_reduce_calls: list[int] = []

    def fake_all_reduce(buf, op=None, group=None, async_op=False):
        all_reduce_calls.append(buf.numel())
        # Simulate summing identical gradients across ``divisor`` ranks with a deterministic scale.
        buf.mul_(3.0)
        return _FakeWork() if async_op else None

    monkeypatch.setattr(grad_sync_mod.dist, "all_reduce", fake_all_reduce)

    ep_cfg = SimpleNamespace(
        uses_backward_grad_hooks=True,
        has_grad_sync_peers=True,
        stage_world_size=divisor,
        dp_scope_group=None,
        fp32_grad_reduce=True,
    )
    layers = nn.ModuleList([_DummyEPLayer(ep_cfg, seed=100 + i) for i in range(num_layers)])
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(7))
    h = x
    for layer in layers:
        h = layer(h)
    h.square().mean().backward()
    # Callback flushes at backward end; calling again must be an idempotent no-op.
    grad_sync_mod.flush_pending_dp_average_grads()

    grads = {name: p.grad.detach().clone() for name, p in layers.named_parameters()}
    return grads, all_reduce_calls


def test_bucketed_ep_grad_sync_matches_single_layer_and_reduces_launches(monkeypatch):
    grads_unbucketed, calls_1 = _run_bucketed_ep_layers(monkeypatch, num_layers=7, bucket_layers=1)
    grads_bucketed, calls_4 = _run_bucketed_ep_layers(monkeypatch, num_layers=7, bucket_layers=4)

    assert len(calls_1) == 7
    assert len(calls_4) == 2  # 4 layers + 3 remaining flushed at end of backward
    assert sum(calls_4) == sum(calls_1)
    assert set(grads_bucketed) == set(grads_unbucketed)
    for name in grads_unbucketed:
        assert torch.equal(grads_bucketed[name], grads_unbucketed[name]), f"grad mismatch on {name}"


def test_bucketed_ep_grad_sync_flushes_partial_straggler(monkeypatch):
    grad_sync_mod.flush_pending_dp_average_grads()
    monkeypatch.setenv("HALO_EP_ASYNC_DP_GRAD_SYNC", "1")
    monkeypatch.setenv("HALO_EP_GRAD_SYNC_BUCKET_LAYERS", "4")
    monkeypatch.setattr(grad_sync_mod, "should_sync_gradients", lambda: True)

    calls: list[int] = []

    def fake_all_reduce(buf, op=None, group=None, async_op=False):
        calls.append(buf.numel())
        buf.mul_(4.0)
        return _FakeWork() if async_op else None

    monkeypatch.setattr(grad_sync_mod.dist, "all_reduce", fake_all_reduce)

    ep_cfg = SimpleNamespace(
        uses_backward_grad_hooks=True,
        has_grad_sync_peers=True,
        stage_world_size=2,
        dp_scope_group=None,
        fp32_grad_reduce=True,
    )
    layer = _DummyEPLayer(ep_cfg, seed=42)
    # Only the router receives a gradient (shared expert untouched -> partial straggler).
    x = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(9))
    layer.router(x).square().mean().backward()
    grad_sync_mod.flush_pending_dp_average_grads()

    assert len(calls) == 1
    assert calls[0] == layer.router.weight.numel()
    assert layer.router.weight.grad is not None
    assert layer.shared_up.weight.grad is None
    assert layer.shared_down.weight.grad is None

    # Compare against expected 4.0 / 2 = 2.0x of raw unreduced gradient.
    raw_router = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        raw_router.weight.copy_(layer.router.weight)
    raw_router(x).square().mean().backward()
    assert torch.allclose(layer.router.weight.grad, raw_router.weight.grad * 2.0)


def test_scatter_reduced_buffer_handles_same_and_mixed_dtypes():
    p_f32_a = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p_f32_b = nn.Parameter(torch.zeros(2, 3, dtype=torch.float32))
    p_bf16 = nn.Parameter(torch.zeros(5, dtype=torch.bfloat16))
    p_f32_a.grad = torch.zeros_like(p_f32_a)
    p_f32_b.grad = torch.zeros_like(p_f32_b)
    p_bf16.grad = torch.zeros_like(p_bf16)

    flat = torch.arange(1, 16, dtype=torch.float32) * 2.0
    work = _FakeWork()
    grad_sync_mod._scatter_reduced_buffer(work, flat, [p_f32_a, p_bf16, p_f32_b], divisor=2)

    assert work.waited
    assert torch.equal(p_f32_a.grad, torch.arange(1, 5, dtype=torch.float32))
    assert torch.equal(p_bf16.grad, torch.arange(5, 10, dtype=torch.bfloat16))
    assert torch.equal(p_f32_b.grad, torch.arange(10, 16, dtype=torch.float32).view(2, 3))


def test_scatter_reduced_buffer_bf16_foreach_matches_per_tensor_copy(monkeypatch):
    g = torch.Generator().manual_seed(123)
    bf16_shapes = [(4, 6), (3, 5), (8,), (2, 7), (5, 5), (6, 3)]
    params: list[nn.Parameter] = [nn.Parameter(torch.zeros(7, dtype=torch.float32))]
    params += [nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16)) for shape in bf16_shapes]
    params.append(nn.Parameter(torch.zeros(4, dtype=torch.float16)))
    params.append(nn.Parameter(torch.zeros(3, 3, dtype=torch.float32)))
    for p in params:
        p.grad = torch.zeros_like(p)

    total_numel = sum(p.numel() for p in params)
    raw_flat = torch.randn(total_numel, dtype=torch.float32, generator=g)

    # Reference: naive per-tensor copy after division.
    ref_flat = raw_flat.clone()
    ref_flat.mul_(1.0 / 4.0)
    expected: list[torch.Tensor] = []
    offset = 0
    for p in params:
        n = p.numel()
        dst = torch.zeros_like(p)
        dst.copy_(ref_flat[offset : offset + n].view_as(dst))
        expected.append(dst)
        offset += n

    foreach_calls: list[tuple[int, torch.dtype]] = []
    real_foreach_copy = torch._foreach_copy_

    def spy_foreach_copy(dsts, srcs):
        foreach_calls.append((len(dsts), dsts[0].dtype))
        return real_foreach_copy(dsts, srcs)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach_copy)
    work = _FakeWork()
    grad_sync_mod._scatter_reduced_buffer(work, raw_flat.clone(), params, divisor=4)

    assert work.waited
    # Wave 5F.3: BF16 grads copy directly from FP32 flat_buf without a redundant flat_bf16 staging copy (1.53x faster).
    assert not any(dt == torch.bfloat16 for _, dt in foreach_calls)
    assert (2, torch.float32) in foreach_calls
    for idx, (p, exp) in enumerate(zip(params, expected, strict=True)):
        assert torch.equal(p.grad, exp), f"param {idx} ({p.dtype}) mismatch"


class _CompletableWork:
    def __init__(self, *, completed: bool = False) -> None:
        self.completed = completed
        self.waited = False

    def is_completed(self) -> bool:
        return self.completed

    def wait(self) -> None:
        self.waited = True


def test_launch_dp_grad_bucket_drains_completed_reductions_eagerly(monkeypatch):
    grad_sync_mod.flush_pending_dp_average_grads()
    works = [_CompletableWork(completed=True), _CompletableWork(completed=False), _CompletableWork(completed=False)]
    work_iter = iter(works)

    def fake_all_reduce(buf, op=None, group=None, async_op=False):
        buf.mul_(2.0)
        return next(work_iter)

    monkeypatch.setattr(grad_sync_mod.dist, "all_reduce", fake_all_reduce)

    p0 = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    p1 = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    p0.grad = torch.full((4,), 1.0, dtype=torch.bfloat16)
    p1.grad = torch.full((4,), 3.0, dtype=torch.bfloat16)
    p2.grad = torch.full((4,), 5.0, dtype=torch.bfloat16)

    grad_sync_mod._launch_dp_grad_bucket([p0], divisor=2, group=None, fp32=True)
    assert len(grad_sync_mod._PENDING_DP_GRAD_REDUCTIONS) == 1
    assert not works[0].waited

    # Launching bucket 2 drains completed bucket 1 immediately.
    grad_sync_mod._launch_dp_grad_bucket([p1], divisor=2, group=None, fp32=True)
    assert works[0].waited
    assert len(grad_sync_mod._PENDING_DP_GRAD_REDUCTIONS) == 1
    assert not works[1].waited

    # Launching bucket 3 does NOT drain incomplete bucket 2.
    grad_sync_mod._launch_dp_grad_bucket([p2], divisor=2, group=None, fp32=True)
    assert not works[1].waited
    assert not works[2].waited
    assert len(grad_sync_mod._PENDING_DP_GRAD_REDUCTIONS) == 2

    # Final flush drains remaining buckets.
    grad_sync_mod.flush_pending_dp_average_grads()
    assert works[1].waited and works[2].waited
    assert grad_sync_mod._PENDING_DP_GRAD_REDUCTIONS == []
    assert torch.equal(p0.grad, torch.full((4,), 1.0, dtype=torch.bfloat16))
    assert torch.equal(p1.grad, torch.full((4,), 3.0, dtype=torch.bfloat16))
    assert torch.equal(p2.grad, torch.full((4,), 5.0, dtype=torch.bfloat16))


def test_drain_completed_fsdp2_async_rs_frees_completed_only(single_rank_mesh, monkeypatch):
    """Wave 5C: ``drain_completed_fsdp2_async_rs`` finalizes completed entries and releases ``rs_input`` without
    blocking on incomplete entries."""
    model = _tiny_qwen(num_layers=4, tie_word_embeddings=False).train()
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    fsdp_mod.apply_fsdp2_per_layer(
        model,
        single_rank_mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=fsdp_mod.IdentityParamSet(),
        layers_per_unit=2,
    )
    groups = fsdp_mod.fsdp2_param_groups(model)
    for group in groups:
        fsdp_mod._install_async_reduce_scatter(group)

    ids = torch.randint(0, 64, (1, 6))
    model(input_ids=ids).logits.float().square().mean().backward()
    fsdp_mod.complete_fsdp2_post_backward(groups)

    g0 = model.model.layers[0]._get_fsdp_state()._fsdp_param_group
    comm_ctx = g0.comm_ctx
    g0.unshard()
    g0.wait_for_unshard()
    for p in g0.fsdp_params:
        p.unsharded_param.grad = torch.ones_like(p.unsharded_param)

    work_holder: list[_CompletableWork] = []
    ref_holder: list[weakref.ref] = []

    def fake_rs(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
        output.copy_(input)
        w = _CompletableWork(completed=False)
        work_holder.append(w)
        ref_holder.append(weakref.ref(input))
        return w

    monkeypatch.setattr(fsdp_mod.dist, "reduce_scatter_tensor", fake_rs)
    g0._training_state = TrainingState.PRE_BACKWARD
    g0.post_backward()

    # Incomplete work must NOT be drained.
    assert fsdp_mod.drain_completed_fsdp2_async_rs() == 0
    assert not work_holder[0].waited
    gc.collect()
    assert ref_holder[0]() is not None

    # Once completed, drain finalizes it and makes rs_input collectable.
    work_holder[0].completed = True
    assert fsdp_mod.drain_completed_fsdp2_async_rs() == 1
    assert work_holder[0].waited
    assert comm_ctx._halo_pending_rs == []
    gc.collect()
    assert ref_holder[0]() is None
    fsdp_mod.reject_unfinished_fsdp2_backward(groups)


def test_fsdp2_async_all_gather_streams_handles_idle_and_async_op():
    """Wave 5D: ``_enable_async_all_gather_streams`` returns dedicated AG streams even when ``async_op=True`` or
    ``training_state == TrainingState.IDLE``, and falls back cleanly before ``lazy_init``."""

    class _FakeCommCtx:
        def __init__(self, initialized: bool):
            self.fallback_calls: list[tuple[bool, Any]] = []
            if initialized:
                self.all_gather_copy_in_stream = "copy_in_s"
                self.all_gather_stream = "ag_s"

        def get_all_gather_streams(self, async_op: bool, training_state: Any):
            self.fallback_calls.append((async_op, training_state))
            return ("current_s", "current_s")

    # Pre-lazy_init: falls back cleanly to original method.
    uninit = _FakeCommCtx(initialized=False)
    fsdp_mod._enable_async_all_gather_streams(uninit)
    assert uninit.get_all_gather_streams(True, TrainingState.IDLE) == ("current_s", "current_s")
    assert len(uninit.fallback_calls) == 1

    # Once lazy_init populates streams on the same comm_ctx instance, IDLE/FORWARD/PRE_BACKWARD use dedicated streams.
    uninit.all_gather_copy_in_stream = "copy_in_s"
    uninit.all_gather_stream = "ag_s"
    assert uninit.get_all_gather_streams(True, TrainingState.IDLE) == ("copy_in_s", "ag_s")
    assert uninit.get_all_gather_streams(True, TrainingState.FORWARD) == ("copy_in_s", "ag_s")
    assert uninit.get_all_gather_streams(True, TrainingState.PRE_BACKWARD) == ("copy_in_s", "ag_s")
    assert uninit.get_all_gather_streams(False, TrainingState.IDLE) == ("copy_in_s", "ag_s")
    assert uninit.get_all_gather_streams(True, TrainingState.POST_BACKWARD) == ("current_s", "current_s")
    assert len(uninit.fallback_calls) == 2

    # Idempotent wrapping.
    fn_before = uninit.get_all_gather_streams
    fsdp_mod._enable_async_all_gather_streams(uninit)
    assert uninit.get_all_gather_streams is fn_before


def test_dp_grad_sync_resolve_reduce_op_avg_and_cpu_flush(monkeypatch):
    """Wave 5D: ``_resolve_dp_reduce_op`` selects ``ReduceOp.AVG`` on CUDA when ``group.size() == divisor``,
    falls back to ``SUM`` otherwise, and 5-tuple pending reductions flush cleanly."""
    gs_mod = grad_sync_mod

    class _FakeGroup:
        def __init__(self, sz: int):
            self._sz = sz

        def size(self) -> int:
            return self._sz

    monkeypatch.delenv("HALO_EP_DP_REDUCE_AVG", raising=False)
    assert gs_mod._resolve_dp_reduce_op(8, _FakeGroup(8), is_cuda=True) == (dist.ReduceOp.AVG, 1)
    assert gs_mod._resolve_dp_reduce_op(8, _FakeGroup(4), is_cuda=True) == (dist.ReduceOp.SUM, 8)
    assert gs_mod._resolve_dp_reduce_op(8, _FakeGroup(8), is_cuda=False) == (dist.ReduceOp.SUM, 8)
    assert gs_mod._resolve_dp_reduce_op(1, _FakeGroup(1), is_cuda=True) == (dist.ReduceOp.SUM, 1)
    monkeypatch.setenv("HALO_EP_DP_REDUCE_AVG", "0")
    assert gs_mod._resolve_dp_reduce_op(8, _FakeGroup(8), is_cuda=True) == (dist.ReduceOp.SUM, 8)

    # Verify CPU _launch_dp_grad_bucket + flush_pending_dp_average_grads with 5-tuple entries.
    monkeypatch.delenv("HALO_EP_DP_REDUCE_AVG", raising=False)
    p1 = nn.Parameter(torch.randn(4, 3))
    p2 = nn.Parameter(torch.randn(2, 5))
    p1.grad = torch.full_like(p1, 4.0)
    p2.grad = torch.full_like(p2, 8.0)

    seen_ops: list[Any] = []

    def _fake_all_reduce(buf, op=dist.ReduceOp.SUM, group=None, async_op=False):
        seen_ops.append(op)
        return _CompletableWork(completed=True)

    monkeypatch.setattr(gs_mod.dist, "all_reduce", _fake_all_reduce)
    gs_mod._launch_dp_grad_bucket([p1, p2], divisor=4, group=_FakeGroup(4), fp32=True)
    assert len(gs_mod._PENDING_DP_GRAD_REDUCTIONS) == 1
    assert len(gs_mod._PENDING_DP_GRAD_REDUCTIONS[0]) == 5
    gs_mod.flush_pending_dp_average_grads()
    assert gs_mod._PENDING_DP_GRAD_REDUCTIONS == []
    assert seen_ops == [dist.ReduceOp.SUM]
    torch.testing.assert_close(p1.grad, torch.full_like(p1, 1.0))
    torch.testing.assert_close(p2.grad, torch.full_like(p2, 2.0))


def test_wave5e_legacy_async_worst_tokens_and_shared_overlap_gating(monkeypatch):
    """Wave 5E: `_LegacyBackend` passes `num_worst_tokens = ep_size * cap` with `recv_counts=None` only when opted
    in, inside a capacity scope, and `cap <= 4096`; `ep_grad_sync_bucket_layers` defaults to 8; `_should_overlap_shared`
    gates off at 4096 and on at 49152."""
    monkeypatch.delenv("HALO_EP_GRAD_SYNC_BUCKET_LAYERS", raising=False)
    assert grad_sync_mod.ep_grad_sync_bucket_layers() == 8

    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_WORST_TOKENS", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS", raising=False)

    seen_calls: list[dict[str, Any]] = []

    class _FakeBuf:
        def get_dispatch_layout(self, topk_idx, num_experts):
            return ("npr", "nprd", "npe", "in_rank", None)

        def dispatch(self, x, **kwargs):
            seen_calls.append(kwargs)
            nwt = kwargs.get("num_worst_tokens", 0)
            recv_counts = [] if nwt > 0 else [2, 2]
            return (x, kwargs["topk_idx"], kwargs["topk_weights"], recv_counts, ("handle",), None)

    fake_group = object()
    disp = SimpleNamespace(ep_size=8, num_experts=16, dispatch_group=fake_group, spans_domains=False, hidden_dim=2688)
    backend = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    backend._arena = SimpleNamespace(buffer=_FakeBuf())  # type: ignore[assignment]
    backend._enable_async_worst_tokens = True

    x = torch.zeros(4, 16)
    ti = torch.zeros(4, 6, dtype=torch.long)
    tw = torch.ones(4, 6, dtype=torch.float32)

    prev_open = capacity_scope.open_forwards
    try:
        # Outside capacity scope: stays sync (num_worst_tokens=0).
        capacity_scope.open_forwards = 0
        _, _, _, _, rc0 = backend.dispatch_forward(x, ti, tw)
        assert rc0 == (2, 2)
        assert backend._allow_sync_free_counts is False
        assert seen_calls[-1].get("num_worst_tokens", 0) == 0

        # Inside capacity scope with cap=4096: engages num_worst_tokens=32768 and returns recv_counts=None.
        capacity_scope.open_forwards = 1
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 4096)
        _, _, _, _, rc1 = backend.dispatch_forward(x, ti, tw)
        assert rc1 is None
        assert backend._allow_sync_free_counts is True
        assert seen_calls[-1]["num_worst_tokens"] == 8 * 4096

        # Inside capacity scope with cap=49152 (> 4096): stays sync (num_worst_tokens=0) to preserve tight 49k HBM.
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 49152)
        _, _, _, _, rc2 = backend.dispatch_forward(x, ti, tw)
        assert rc2 == (2, 2)
        assert backend._allow_sync_free_counts is False
        assert seen_calls[-1].get("num_worst_tokens", 0) == 0
    finally:
        capacity_scope.open_forwards = prev_open
        capacity_scope.clear()

    # SharedMLP overlap gating: OFF at 4096, ON at 49152 on legacy V1.
    monkeypatch.delenv("HALO_NEMOTRON_SHARED_OVERLAP", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_SHARED_OVERLAP_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_SHARED_OVERLAP_MAX_TOKENS", raising=False)
    fake_layer = SimpleNamespace(
        dispatcher=SimpleNamespace(backend=SimpleNamespace(_is_legacy_v1=True)),
        _pre_dispatch_tokens=4096,
    )
    fake_cuda_t = SimpleNamespace(is_cuda=True)
    assert EPNemotronHMoELayer._should_overlap_shared(fake_layer, fake_cuda_t) is False  # type: ignore[arg-type]
    fake_layer._pre_dispatch_tokens = 49152
    assert EPNemotronHMoELayer._should_overlap_shared(fake_layer, fake_cuda_t) is True  # type: ignore[arg-type]


def test_wave5f_fsdp_first_unit_and_async_overlap_and_launch_dp(monkeypatch):
    """Wave 5F: `_layer_units` with `first_unit_layers=4` splits 52 layers into `[0..3],[4..19],[20..35],[36..51]`;
    `_LegacyBackend` exposes `supports_async_overlap=True` and passes `previous_event` + `async_finish=True`;
    `launch_pending_dp_average_grads` launches open buckets without blocking on `_PENDING_DP_GRAD_REDUCTIONS`."""
    layers = [nn.Linear(4, 4, bias=False) for _ in range(52)]
    splits = [[] for _ in layers]
    left_out = [fsdp_mod.IdentityParamSet() for _ in layers]
    units = fsdp_mod._layer_units(layers, splits, left_out, layers_per_unit=16, first_unit_layers=4)
    assert units == [list(range(0, 4)), list(range(4, 20)), list(range(20, 36)), list(range(36, 52))]

    # _LegacyBackend async overlap API
    seen: list[tuple[str, dict[str, Any]]] = []

    class _FakeEvt:
        pass

    class _FakeBuf:
        def combine(self, x, **kwargs):
            seen.append(("combine", kwargs))
            return (x, kwargs.get("topk_weights"), _FakeEvt())

        def dispatch(self, x, **kwargs):
            seen.append(("dispatch", kwargs))
            return (x, None, None, None, None, _FakeEvt())

    fake_deep_ep = SimpleNamespace(Buffer=SimpleNamespace(capture=lambda: "captured_evt"))
    monkeypatch.setattr(backends_mod, "deep_ep", lambda: fake_deep_ep)
    disp = SimpleNamespace(ep_size=8, num_experts=16, dispatch_group=object(), spans_domains=False, hidden_dim=2688)
    backend = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    backend._arena = SimpleNamespace(buffer=_FakeBuf())  # type: ignore[assignment]
    assert backend.supports_async_overlap is True
    assert backends_mod._ElasticBackend.supports_async_overlap is False

    x = torch.zeros(4, 8)
    w = torch.ones(4, 6)
    cx, evt1 = backend.combine_forward_async(x, w, "h")
    gx, evt2 = backend.combine_backward_async(x, "h")
    dx, dw, evt3 = backend.dispatch_backward_async(x, w, "h")
    assert cx is x and gx is x and dx is x and dw is w
    assert isinstance(evt1, _FakeEvt) and isinstance(evt2, _FakeEvt) and isinstance(evt3, _FakeEvt)
    assert all(kw["previous_event"] == "captured_evt" and kw["async_finish"] is True for _, kw in seen)

    # Non-blocking launch_pending_dp_average_grads launches open bucket without waiting
    p = nn.Parameter(torch.zeros(4))
    p.grad = torch.ones(4)
    waited: list[bool] = []

    class _FakeWork:
        def wait(self):
            waited.append(True)

        def is_completed(self):
            return False

    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op=None, group=None, async_op=False: _FakeWork())
    grad_sync_mod._READY_BUCKETS.clear()
    grad_sync_mod._PENDING_LAYERS.clear()
    grad_sync_mod._PENDING_DP_GRAD_REDUCTIONS.clear()
    try:
        grad_sync_mod._enqueue_completed_layer_params([p], divisor=2, group=object(), fp32=True)
        assert len(grad_sync_mod._READY_BUCKETS) == 1
        launched = grad_sync_mod.launch_pending_dp_average_grads()
        assert launched == 1
        assert grad_sync_mod._READY_BUCKETS == {}
        assert len(grad_sync_mod._PENDING_DP_GRAD_REDUCTIONS) == 1
        assert waited == []  # did NOT block waiting!
        grad_sync_mod.flush_pending_dp_average_grads()
        assert waited == [True]
    finally:
        grad_sync_mod._READY_BUCKETS.clear()
        grad_sync_mod._PENDING_LAYERS.clear()
        grad_sync_mod._PENDING_DP_GRAD_REDUCTIONS.clear()


# ---------------------------------------------------------------------------
# 4. Phase 7: Deferred lm_head ReduceScatter, root->unit0 prefetch, and
#    zero-sync DataLoaderShard attention_mask stamping
# ---------------------------------------------------------------------------


def test_defer_lm_head_post_backward_runs_after_decoder_units_and_grad_accum(single_rank_mesh, monkeypatch):
    """Phase 7 Fix A: deferring ``lm_head`` post-backward prevents its ``ReduceScatter`` from firing immediately
    after FLCE backward (before decoder units), while preserving exact gradients for both ``grad_accum=1`` and
    ``grad_accum=2``."""
    ref_model = _tiny_qwen(num_layers=4, tie_word_embeddings=False).train()
    model = copy.deepcopy(ref_model).train()
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)

    lm_head = model.lm_head
    fsdp_mod.fully_shard(
        [model.model.layers[0], model.model.layers[1]],
        mesh=single_rank_mesh,
        mp_policy=policy,
        reshard_after_forward=False,
    )
    fsdp_mod._install_unit_hooks([model.model.layers[0], model.model.layers[1]])
    fsdp_mod.fully_shard(
        [model.model.layers[2], model.model.layers[3]],
        mesh=single_rank_mesh,
        mp_policy=policy,
        reshard_after_forward=False,
    )
    fsdp_mod._install_unit_hooks([model.model.layers[2], model.model.layers[3]])
    fsdp_mod.fully_shard(model.model, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)
    fsdp_mod.fully_shard(lm_head, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)
    fsdp_mod._install_lm_head_backbone_hook(model.model, lm_head, defer_post_backward=True)
    fsdp_mod._defer_lm_head_post_backward(lm_head)
    fsdp_mod.fully_shard(model, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)

    groups = fsdp_mod.fsdp2_param_groups(model)
    for grp in groups:
        fsdp_mod._install_async_reduce_scatter(grp)

    lm_group = lm_head._get_fsdp_state()._fsdp_param_group
    u0_group = model.model.layers[0]._get_fsdp_state()._fsdp_param_group
    u1_group = model.model.layers[2]._get_fsdp_state()._fsdp_param_group
    assert lm_group is not None and getattr(lm_group, "_halo_defer_post_backward", False)

    pb_order: list[str] = []
    for name, grp in (("lm_head", lm_group), ("unit1", u1_group), ("unit0", u0_group)):
        orig_pb = grp.post_backward

        def _wrap(orig=orig_pb, tag=name):
            def _fn(*unused):
                pb_order.append(tag)
                return orig(*unused)

            return _fn

        grp.post_backward = _wrap()

    orig_forward = model.forward

    def flce_like_forward(input_ids):
        out = model.model(input_ids=input_ids)
        assert lm_group.is_unsharded
        return F.linear(out.last_hidden_state, model.lm_head.weight).float().square().mean()

    model.forward = flce_like_forward
    try:
        # 1-step forward/backward: lm_head post_backward must run AFTER unit1 and unit0.
        ids1 = torch.randint(0, 64, (1, 6), generator=torch.Generator().manual_seed(31))
        ref_h1 = ref_model.model(input_ids=ids1).last_hidden_state
        F.linear(ref_h1, ref_model.lm_head.weight).float().square().mean().backward()

        model(input_ids=ids1).backward()
        fsdp_mod.complete_fsdp2_post_backward(groups)
        fsdp_mod.reject_unfinished_fsdp2_backward(groups)

        assert pb_order.index("unit1") < pb_order.index("unit0") < pb_order.index("lm_head"), pb_order
        for (name, param), ref_param in zip(model.named_parameters(), ref_model.parameters(), strict=True):
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad.full_tensor(), ref_param.grad, msg=name)

        # 2-microstep grad accumulation (reduce_grads=False on microstep 0, True on microstep 1).
        model.zero_grad()
        ref_model.zero_grad()
        pb_order.clear()
        fsdp_mods = fsdp_mod.fsdp2_modules(model)
        ids_a = torch.randint(0, 64, (1, 6), generator=torch.Generator().manual_seed(41))
        ids_b = torch.randint(0, 64, (1, 6), generator=torch.Generator().manual_seed(42))

        for ids_step in (ids_a, ids_b):
            rh = ref_model.model(input_ids=ids_step).last_hidden_state
            (0.5 * F.linear(rh, ref_model.lm_head.weight).float().square().mean()).backward()

        for is_last, ids_step in ((False, ids_a), (True, ids_b)):
            for m in fsdp_mods:
                m.set_requires_gradient_sync(is_last, recurse=False)
                m.set_reshard_after_backward(is_last, recurse=False)
            (0.5 * model(input_ids=ids_step)).backward()
            fsdp_mod.complete_fsdp2_post_backward(groups)
            fsdp_mod.reject_unfinished_fsdp2_backward(groups)

        for (name, param), ref_param in zip(model.named_parameters(), ref_model.parameters(), strict=True):
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad.full_tensor(), ref_param.grad, msg=f"ga2:{name}")
    finally:
        model.forward = orig_forward


def test_fsdp2_root_prefetch_first_unit_and_kill_switch(single_rank_mesh, monkeypatch):
    """Phase 7 Fix B: root FSDP2 module forward-prefetches ``[embed_backbone, unit_roots[0]]`` via
    ``_ForwardOnlyPrefetchList`` (suppressing backward), respects ``HALO_FSDP_PREFETCH_FIRST_UNIT=0``, and
    ``_install_root_prefetch_hook_if_paramless`` triggers prefetch on a param-less root."""
    monkeypatch.delenv("HALO_FSDP_EXPLICIT_PREFETCH", raising=False)
    monkeypatch.delenv("HALO_FSDP_PREFETCH_FIRST_UNIT", raising=False)

    model = _tiny_qwen(num_layers=4, tie_word_embeddings=True).train()
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    fsdp_mod.apply_fsdp2_per_layer(
        model,
        single_rank_mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=fsdp_mod.IdentityParamSet(),
        layers_per_unit=2,
    )
    root_state = model._get_fsdp_state()
    embed_state = model.model._get_fsdp_state()
    u0_state = model.model.layers[0]._get_fsdp_state()
    assert isinstance(root_state._states_to_forward_prefetch, fsdp_mod._ForwardOnlyPrefetchList)
    assert list(root_state._states_to_forward_prefetch) == [embed_state, u0_state]

    monkeypatch.setattr(fsdp_mod, "is_bw", lambda: True)
    assert list(root_state._states_to_forward_prefetch) == []
    monkeypatch.setattr(fsdp_mod, "is_bw", lambda: False)
    assert list(root_state._states_to_forward_prefetch) == [embed_state, u0_state]

    # Kill-switch disables root prefetch.
    monkeypatch.setenv("HALO_FSDP_PREFETCH_FIRST_UNIT", "0")
    model_off = _tiny_qwen(num_layers=4, tie_word_embeddings=True).train()
    fsdp_mod.apply_fsdp2_per_layer(
        model_off,
        single_rank_mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=fsdp_mod.IdentityParamSet(),
        layers_per_unit=2,
    )
    assert list(model_off._get_fsdp_state()._states_to_forward_prefetch) == []

    # Param-less root (untied lm_head sharded separately) invokes _prefetch_unshard via the pre-forward hook.
    monkeypatch.delenv("HALO_FSDP_PREFETCH_FIRST_UNIT", raising=False)
    untied = _tiny_qwen(num_layers=4, tie_word_embeddings=False).train()
    fsdp_mod.fully_shard(
        [untied.model.layers[0], untied.model.layers[1]],
        mesh=single_rank_mesh,
        mp_policy=policy,
        reshard_after_forward=False,
    )
    fsdp_mod._install_unit_hooks([untied.model.layers[0], untied.model.layers[1]])
    fsdp_mod.fully_shard(
        [untied.model.layers[2], untied.model.layers[3]],
        mesh=single_rank_mesh,
        mp_policy=policy,
        reshard_after_forward=False,
    )
    fsdp_mod._install_unit_hooks([untied.model.layers[2], untied.model.layers[3]])
    fsdp_mod.fully_shard(untied.model, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)
    fsdp_mod.fully_shard(untied.lm_head, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)
    fsdp_mod.fully_shard(untied, mesh=single_rank_mesh, mp_policy=policy, reshard_after_forward=False)
    assert untied._get_fsdp_state()._fsdp_param_group is None

    fsdp_mod._set_forward_prefetch(untied, [untied.model, untied.model.layers[0]], async_prefetch=False)
    fsdp_mod._install_root_prefetch_hook_if_paramless(untied)
    assert getattr(untied._get_fsdp_state(), "_halo_root_prefetch_hook", False) is True

    ids = torch.randint(0, 64, (1, 6))
    untied(input_ids=ids).logits.float().square().mean().backward()
    groups = fsdp_mod.fsdp2_param_groups(untied)
    fsdp_mod.complete_fsdp2_post_backward(groups)
    fsdp_mod.reject_unfinished_fsdp2_backward(groups)
    assert all(g.is_sharded for g in groups)


def test_dataloader_shard_stamps_all_ones_attention_mask_before_device_transfer(monkeypatch):
    """Phase 7 Task 2: ``_wrap_dataloader_stamp_all_ones_mask`` checks 2D CPU ``attention_mask`` right before
    ``send_to_device`` on ``DataLoaderShard`` and stamps ``ALL_ONES_MASK_VERSION_ATTR`` on all-ones masks only,
    and ``DistributedTrainerMixin._prepare_inputs`` preserves the stamp across tensor copies."""
    monkeypatch.delenv("HALO_CPU_PRECHECK_ATTENTION_MASK", raising=False)

    rows = [
        {"input_ids": torch.tensor([1, 2, 3, 4]), "attention_mask": torch.ones(4, dtype=torch.long)},
        {"input_ids": torch.tensor([5, 6, 7, 8]), "attention_mask": torch.tensor([1, 1, 1, 0], dtype=torch.long)},
        {"input_ids": torch.tensor([9, 10, 11, 12]), "attention_mask": torch.ones(4, dtype=torch.bool)},
    ]
    base_loader = DataLoader(rows, batch_size=1, shuffle=False)
    shard_loader = prepare_data_loader(
        base_loader,
        device=torch.device("cpu"),
        num_processes=1,
        process_index=0,
        put_on_device=True,
    )
    assert isinstance(shard_loader, DataLoaderShard)
    wrapped = _wrap_dataloader_stamp_all_ones_mask(shard_loader)
    assert isinstance(wrapped, DataLoaderShard)
    assert _wrap_dataloader_stamp_all_ones_mask(wrapped) is wrapped
    assert wrapped.device == torch.device("cpu")

    batches = list(wrapped)
    assert wrapped.device == torch.device("cpu")
    assert len(batches) == 3
    m0, m1, m2 = (b["attention_mask"] for b in batches)
    assert getattr(m0, ALL_ONES_MASK_VERSION_ATTR, None) == m0._version
    assert not hasattr(m1, ALL_ONES_MASK_VERSION_ATTR)
    assert getattr(m2, ALL_ONES_MASK_VERSION_ATTR, None) == m2._version

    # Kill-switch HALO_CPU_PRECHECK_ATTENTION_MASK=0 suppresses stamping even on an already-wrapped loader.
    monkeypatch.setenv("HALO_CPU_PRECHECK_ATTENTION_MASK", "0")
    batches_off = list(wrapped)
    assert all(not hasattr(b["attention_mask"], ALL_ONES_MASK_VERSION_ATTR) for b in batches_off)

    # _prepare_inputs preserves an already-stamped mask even if super()._prepare_inputs clones it.
    monkeypatch.delenv("HALO_CPU_PRECHECK_ATTENTION_MASK", raising=False)

    class _BaseCloneTrainer:
        def _prepare_inputs(self, inputs):
            return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

    class _DummyTrainer(DistributedTrainerMixin, _BaseCloneTrainer):
        pass

    trainer = _DummyTrainer()
    # Simulate an already-stamped tensor (e.g. transferred to CUDA by DataLoaderShard) cloned by super().
    stamped = torch.ones((2, 4), dtype=torch.long)
    setattr(stamped, ALL_ONES_MASK_VERSION_ATTR, stamped._version)
    out = trainer._prepare_inputs({"attention_mask": stamped})
    out_mask = out["attention_mask"]
    assert out_mask is not stamped
    assert getattr(out_mask, ALL_ONES_MASK_VERSION_ATTR, None) == out_mask._version


def test_stage1_flag_defaults_byte_capped_fsdp_units_and_transient_overhead(monkeypatch):
    """Stage 1: ``HALO_FSDP_DEFER_LM_HEAD_RS`` and ``HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH`` default False;
    ``_layer_units(..., max_unit_bytes=4 GiB)`` caps 0.95 GiB/layer dense stacks at 4 layers/unit while leaving
    55 MiB/layer Nemotron MoE stacks at 16 layers/unit; ``estimate_fsdp_transient_overhead_bytes`` does not
    double-count ``local_bytes`` under ``SHARD_GRAD_OP``."""
    monkeypatch.delenv("HALO_FSDP_DEFER_LM_HEAD_RS", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_WORST_TOKENS", raising=False)
    monkeypatch.delenv("HALO_FSDP_MAX_UNIT_BYTES", raising=False)

    # 1. Verify HALO_FSDP_DEFER_LM_HEAD_RS defaults to False in fsdp.py.
    assert env_flag("HALO_FSDP_DEFER_LM_HEAD_RS", False) is False
    assert 'env_flag("HALO_FSDP_DEFER_LM_HEAD_RS", False)' in Path(fsdp_mod.__file__).read_text()

    # 2. Verify HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH defaults to False in _LegacyBackend.dispatch_forward_async.
    seen_dispatch_kwargs: list[dict[str, Any]] = []

    class _FakeLargeBuf:
        def get_dispatch_layout(self, topk_idx, num_experts):
            return ("npr", "nprd", "npe", "in_rank", None)

        def dispatch(self, x, **kwargs):
            seen_dispatch_kwargs.append(kwargs)
            return (x, kwargs["topk_idx"], kwargs["topk_weights"], [2, 2], ("handle",), "fake_evt")

    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(Buffer=SimpleNamespace(capture=lambda: "cap")))
    disp = SimpleNamespace(ep_size=8, num_experts=16, dispatch_group=object(), spans_domains=False, hidden_dim=2688)
    backend = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    backend._arena = SimpleNamespace(buffer=_FakeLargeBuf())  # type: ignore[assignment]
    x = torch.zeros(4, 16)
    ti = torch.zeros(4, 6, dtype=torch.long)
    tw = torch.ones(4, 6, dtype=torch.float32)

    _, _, _, _, rc_sync, evt_sync = backend.dispatch_forward_async(x, ti, tw)
    assert rc_sync == (2, 2) and evt_sync is None
    assert "async_finish" not in seen_dispatch_kwargs[-1]

    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_LARGE_DISPATCH", "1")
    _, _, _, _, rc_async, evt_async = backend.dispatch_forward_async(x, ti, tw)
    assert rc_async == (2, 2) and evt_async == "fake_evt"
    assert seen_dispatch_kwargs[-1].get("async_finish") is True

    # 3. Byte-capped _layer_units with meta tensors (zero RAM allocated).
    four_gib = 4 * (1024**3)

    def _meta_layers(n_layers: int, bytes_per_layer: int) -> list[nn.Module]:
        elems = bytes_per_layer // 2  # bfloat16 = 2 bytes/elem
        result: list[nn.Module] = []
        for _ in range(n_layers):
            m = nn.Module()
            m.weight = nn.Parameter(torch.empty((elems,), dtype=torch.bfloat16, device="meta"))
            result.append(m)
        return result

    # Muse-Glimmer (~0.95 GiB/layer): 52 layers -> 13 units of 4 layers each (~3.8 GiB/unit).
    dense_layers = _meta_layers(52, int(0.95 * (1024**3)))
    dense_units = fsdp_mod._layer_units(
        dense_layers,
        [[] for _ in dense_layers],
        [fsdp_mod.IdentityParamSet() for _ in dense_layers],
        layers_per_unit=16,
        first_unit_layers=4,
        max_unit_bytes=four_gib,
    )
    assert len(dense_units) == 13
    assert all(len(u) == 4 for u in dense_units)

    # Nemotron (~55 MiB/layer non-EP params): stays at first_unit=4 then 16 layers/unit (~0.88 GiB < 4 GiB).
    moe_layers = _meta_layers(52, 55 * (1024**2))
    moe_units = fsdp_mod._layer_units(
        moe_layers,
        [[] for _ in moe_layers],
        [fsdp_mod.IdentityParamSet() for _ in moe_layers],
        layers_per_unit=16,
        first_unit_layers=4,
        max_unit_bytes=four_gib,
    )
    assert moe_units == [list(range(0, 4)), list(range(4, 20)), list(range(20, 36)), list(range(36, 52))]

    # Single oversized layer (> max_unit_bytes) still stays in a 1-layer unit.
    huge_layers = _meta_layers(3, 5 * (1024**3))
    huge_units = fsdp_mod._layer_units(
        huge_layers,
        [[] for _ in huge_layers],
        [fsdp_mod.IdentityParamSet() for _ in huge_layers],
        layers_per_unit=16,
        max_unit_bytes=four_gib,
    )
    assert huge_units == [[0], [1], [2]]

    # 4. Fixed estimate_fsdp_transient_overhead_bytes under SHARD_GRAD_OP subtracts local_bytes.
    class _FakeDTensor(DTensor):
        @staticmethod
        def __new__(cls, full_numel: int, local_numel: int):
            t = torch.Tensor._make_subclass(cls, torch.empty((full_numel,), dtype=torch.bfloat16, device="meta"), False)
            t._local_tensor = torch.empty((local_numel,), dtype=torch.bfloat16, device="meta")
            return t

        def detach(self):
            return self

        def requires_grad_(self, mode: bool = True):
            return self

    class _FakeFSDP(FSDPModule, nn.Module):
        def __new__(cls, *args, **kwargs):
            return nn.Module.__new__(cls)

        def __init__(self, group):
            super().__init__()
            self._g = group

        def _get_fsdp_state(self):
            return SimpleNamespace(_fsdp_param_group=self._g)

    # 8 layers across 2 groups of 4 layers, 1M bf16 elems/layer -> full=16 MiB, local=2 MiB, max_unit=8 MiB.
    groups = [SimpleNamespace(reshard_after_forward=False), SimpleNamespace(reshard_after_forward=False)]
    stack = []
    for i in range(8):
        mod = _FakeFSDP(groups[i // 4])
        mod.w = nn.Parameter(_FakeDTensor(1024 * 1024, (1024 * 1024) // 8), requires_grad=False)
        stack.append(mod)
    full_bytes = 8 * 1024 * 1024 * 2
    local_bytes = full_bytes // 8
    max_unit_bytes = 4 * 1024 * 1024 * 2
    head_and_slack = min(4 * (1024**3), local_bytes)
    expected = (full_bytes - local_bytes) + 2 * max_unit_bytes + head_and_slack
    assert estimate_fsdp_transient_overhead_bytes(stack) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
