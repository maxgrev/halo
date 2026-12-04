#!/usr/bin/env python
"""Unit tests for Wave 5A Lane 1: Hopper DeepEP V1 auto-selection & wide SMs, FSDP2 explicit prefetching & ZeRO-2
unit sizing, and multi-layer bucketed EP replicated grad sync."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.moe_layer import grad_sync as grad_sync_mod
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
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
    assert _FakeLegacyBuffer.sms_calls == [48]

    # Odd override rounds down to even >= 2.
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", "35")
    b2 = backends_mod._LegacyBackend(_FakeDispatcher(ep_size=8))
    b2.ensure(4096, 6, deterministic=False)
    assert _FakeLegacyBuffer.sms_calls == [48, 34]

    # Zero disables the Hopper SM pin.
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setenv("HALO_DEEPEP_HOPPER_LEGACY_SMS", "0")
    b3 = backends_mod._LegacyBackend(_FakeDispatcher(ep_size=8))
    b3.ensure(4096, 6, deterministic=False)
    assert _FakeLegacyBuffer.sms_calls == [48, 34]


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


def _tiny_qwen(num_layers: int = 6) -> nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(
        TINY_DENSE_FAMILIES["qwen3"], overrides={"num_hidden_layers": num_layers, "vocab_size": 64}
    )


def test_layers_per_shard_group_cuda_default_and_override(monkeypatch):
    monkeypatch.delenv("HALO_FSDP_LAYERS_PER_UNIT", raising=False)
    assert fsdp_mod.LAYERS_PER_UNIT == 2
    assert fsdp_mod.layers_per_shard_group(True, device_type="cuda") == 1
    assert fsdp_mod.layers_per_shard_group(False, device_type="cuda") == 4
    assert fsdp_mod.layers_per_shard_group(False, device_type="cpu") == 2

    monkeypatch.setattr(fsdp_mod.torch.cuda, "is_available", lambda: True)
    assert fsdp_mod.layers_per_shard_group(False) == 4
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
