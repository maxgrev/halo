#!/usr/bin/env python
"""Unit tests for Wave 5A/5B: Hopper DeepEP V1 auto-selection & wide SMs, FSDP2 explicit & async prefetching,
ZeRO-2 unit sizing, async deferred FSDP2 ReduceScatter, untied lm_head sharding + Liger FLCE hook, and multi-layer
bucketed EP replicated grad sync with batched BF16 scatter & eager draining."""

from __future__ import annotations

import copy
import gc
import weakref
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import grad_sync as grad_sync_mod
from halo.models.gradient_checkpointing import (
    enable_scoped_gradient_checkpointing,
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
    monkeypatch.setattr(grad_sync_mod, "ep_grad_sync_bucket_layers", lambda: bucket_layers)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
