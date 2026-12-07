#!/usr/bin/env python
"""CPU unit tests for Track A+B host-idle gap elimination optimizations:
- O(1) idempotent ``model.train(True)`` fast path
- Live ``_parameters``-dict ``model.zero_grad()`` (including FSDP2 parameter swaps)
- Fast live ``clip_grad_norm_`` parameter walk, cached FSDP shard group, and active-bucket norm computation
- Version-checked CPU batch pre-stamping (all-ones mask, mask sum, unmasked label count, small ``cu_seq_lens_q``)
- Single-row ``_compensated_sum`` parity and Gloo-routed ``world_sums``
- CPU Gloo ``_agree_unsharded_grad_presence`` in FSDP2
- Cached ``_classify_deferred_params`` in ``GradientSyncMixin``
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.distributed import fsdp
from halo.models import gradient_checkpointing as gc_mod
from halo.trainers.distributed_trainer import (
    ALL_ONES_MASK_VERSION_ATTR,
    CPU_CU_SEQLENS_VERSION_ATTR,
    CPU_MASK_SUM_VERSION_ATTR,
    CPU_UNMASKED_COUNT_VERSION_ATTR,
    DistributedTrainerMixin,
    _all_cpu_tensors_pinned,
    _apply_batch_cpu_stamps,
    _extract_batch_cpu_stamps,
)
from halo.trainers.metrics.token_metrics import TokenMetricsMixin, count_attended_tokens
from halo.trainers.metrics.world_metrics import WorldMetrics, _compensated_sum, world_sums
from halo.trainers.parallelism import grad_clipping
from halo.trainers.sft import _record_loss_metrics


class _TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.drop = nn.Dropout(0.1)


class _TinyModel(nn.Module):
    def __init__(self, *, tie: bool = False):
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.blocks = nn.ModuleList([_TinyBlock(), _TinyBlock()])
        self.head = nn.Linear(4, 8, bias=False)
        if tie:
            self.head.weight = self.embed.weight


class _MinimalTrainer(DistributedTrainerMixin):
    def __init__(self, model: nn.Module, *, fsdp_wrapped: bool = False):
        self.model = model
        self._fsdp_wrapped = fsdp_wrapped
        self._param_id_caches = {}
        self._param_dicts_cache = {}
        self._device_mesh = None
        self._ep_config = None
        self._pp_stage_group = None
        self._pp_chain_group = None
        self._ep_layers_of = (model, [])
        self.optimizer = None

    def _top_level_model(self):
        return self.model


# ---------------------------------------------------------------------------
# 1. Fast model.train()
# ---------------------------------------------------------------------------


def test_fast_model_train_short_circuits_and_invalidates_on_eval():
    model = _TinyModel()
    train_calls = 0
    orig_train = model.train

    def counting_train(mode: bool = True):
        nonlocal train_calls
        train_calls += 1
        return orig_train(mode)

    model.train = counting_train
    trainer = _MinimalTrainer(model)
    trainer._install_fast_model_train()

    # First call performs full walk.
    model.train()
    assert train_calls == 1
    assert model.training and all(m.training for m in model.modules())

    # Repeated train(True) calls short-circuit without calling orig_train.
    model.train()
    model.train(True)
    assert train_calls == 1

    # eval() delegates to train(False), flipping all submodules and clearing clean flag.
    model.eval()
    assert train_calls == 2
    assert not model.training and not any(m.training for m in model.modules())

    # Next train(True) performs full walk again.
    model.train()
    assert train_calls == 3
    assert model.training and all(m.training for m in model.modules())

    # External mutation of model.training invalidates the fast path.
    model.training = False
    model.train()
    assert train_calls == 4
    assert model.training


def test_fast_model_train_respects_env_disable(monkeypatch):
    monkeypatch.setenv("HALO_FAST_MODEL_TRAIN", "0")
    model = _TinyModel()
    trainer = _MinimalTrainer(model)
    trainer._install_fast_model_train()
    assert not getattr(model, "_halo_fast_model_train_installed", False)


# ---------------------------------------------------------------------------
# 2. Fast model.zero_grad() (PEFT + FSDP2 live parameter swaps)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fsdp_wrapped", [False, True])
@pytest.mark.parametrize("set_to_none", [True, False])
def test_fast_zero_grad_works_for_full_ft_and_fsdp2_swaps(fsdp_wrapped, set_to_none):
    model = _TinyModel()
    trainer = _MinimalTrainer(model, fsdp_wrapped=fsdp_wrapped)
    trainer._install_fast_zero_grad()
    assert getattr(model, "_halo_fast_zero_grad_installed", False)

    for p in model.parameters():
        p.grad = torch.ones_like(p)

    # Simulate FSDP2 replacing module._parameters['weight'] with a fresh Parameter object.
    if fsdp_wrapped:
        swapped = nn.Parameter(torch.randn_like(model.blocks[0].proj.weight))
        swapped.grad = torch.ones_like(swapped)
        model.blocks[0].proj._parameters["weight"] = swapped

    model.zero_grad(set_to_none=set_to_none)
    for p in model.parameters():
        if set_to_none:
            assert p.grad is None
        else:
            assert p.grad is not None and torch.all(p.grad == 0)


# ---------------------------------------------------------------------------
# 3. Fast clip_grad_norm_ param walk, cached FSDP group, active buckets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [False, True])
def test_fast_trainable_clip_params_intercepts_generator_and_tracks_live_state(tie):
    model = _TinyModel(tie=tie)
    model.embed.weight.requires_grad_(False)
    trainer = _MinimalTrainer(model, fsdp_wrapped=True)

    # Pass an unstarted model.parameters() generator — must match exact trainable params.
    gen = model.parameters()
    got = trainer._fast_trainable_clip_params(gen)
    expected = [p for p in model.parameters() if p.requires_grad]
    assert [id(p) for p in got] == [id(p) for p in expected]

    # Toggling requires_grad and swapping an FSDP parameter object must be reflected live!
    model.embed.weight.requires_grad_(True)
    swapped = nn.Parameter(torch.randn_like(model.blocks[1].proj.weight))
    model.blocks[1].proj._parameters["weight"] = swapped

    got2 = trainer._fast_trainable_clip_params(model.parameters())
    expected2 = [p for p in model.parameters() if p.requires_grad]
    assert [id(p) for p in got2] == [id(p) for p in expected2]
    assert any(p is swapped for p in got2)

    # Explicit list of parameters falls through unchanged.
    subset = [model.blocks[0].proj.weight]
    assert trainer._fast_trainable_clip_params(subset) == subset


def test_cached_fsdp_full_group_avoids_repeated_parameter_walks():
    model = _TinyModel()
    trainer = _MinimalTrainer(model, fsdp_wrapped=True)
    walk_count = 0
    orig_params = model.parameters

    def counting_params(recurse: bool = True):
        nonlocal walk_count
        walk_count += 1
        return orig_params(recurse=recurse)

    model.parameters = counting_params
    g1 = trainer._cached_fsdp_full_group()
    g2 = trainer._cached_fsdp_full_group()
    assert g1 is g2 and walk_count == 1

    # Clearing param id caches invalidates the cached group.
    trainer._param_id_caches.clear()
    g3 = trainer._cached_fsdp_full_group()
    assert g3 is g1 and walk_count == 2


def test_compute_global_grad_norm_skips_inactive_buckets(monkeypatch):
    model = _TinyModel()
    for p in model.parameters():
        p.grad = torch.full_like(p, 2.0)
    trainer = _MinimalTrainer(model, fsdp_wrapped=False)
    monkeypatch.setattr("halo.trainers.parallelism.grad_clipping.current_device", lambda: torch.device("cpu"))

    calls = []
    orig_norm_sq = grad_clipping.local_grad_norm_sq

    def tracking_norm_sq(shards, *, device):
        calls.append(len(shards))
        return orig_norm_sq(shards, device=device)

    monkeypatch.setattr(grad_clipping, "local_grad_norm_sq", tracking_norm_sq)

    params = [p for p in model.parameters() if p.requires_grad]
    got = trainer._compute_global_grad_norm(params)
    want = torch.linalg.vector_norm(torch.stack([p.grad.norm(dtype=torch.float32) for p in params]))
    torch.testing.assert_close(got, want)
    # Only the single active 'other' bucket was evaluated (not 5 empty inactive buckets).
    assert len(calls) == 1 and calls[0] == len(params)


def test_grad_scale_deferring_optimizer_single_pass_verification():
    model = _TinyModel()
    params = list(model.parameters())
    for p in params:
        p.grad = torch.ones_like(p)

    class _FakeOpt:
        def __init__(self, groups):
            self.param_groups = groups

        def defer_grad_scale(self, scale):
            pass

    trainer = _MinimalTrainer(model)
    opt = _FakeOpt([{"params": params[:2]}, {"params": params[2:]}])
    trainer.optimizer = opt

    # Order differs from optimizer groups, all grads present -> qualifies.
    assert trainer._grad_scale_deferring_optimizer(list(reversed(params))) is opt
    # Missing grad on one param in both sets -> still qualifies.
    params[0].grad = None
    assert trainer._grad_scale_deferring_optimizer(params) is opt
    # Clipped subset missing a param with grad -> rejected.
    params[0].grad = torch.ones_like(params[0])
    assert trainer._grad_scale_deferring_optimizer(params[1:]) is None


# ---------------------------------------------------------------------------
# 4. Version-checked CPU batch pre-stamping + TokenMetrics + SFT metrics
# ---------------------------------------------------------------------------


def test_cpu_batch_pre_stamping_and_version_invalidation():
    input_ids = torch.arange(12).view(2, 6)
    all_ones_mask = torch.ones(2, 6, dtype=torch.long)
    padded_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    labels = torch.tensor([[-100, -100, 1, 2, 3, 4], [5, 6, -100, 7, 8, 9]], dtype=torch.long)
    cu = torch.tensor([0, 4, 10, 12], dtype=torch.int32)

    # All-ones batch
    batch = {"input_ids": input_ids, "attention_mask": all_ones_mask, "labels": labels, "cu_seq_lens_q": cu}
    stamps = _extract_batch_cpu_stamps(batch, include_metric_counts=True)
    _apply_batch_cpu_stamps(batch, stamps)

    assert getattr(all_ones_mask, ALL_ONES_MASK_VERSION_ATTR) == all_ones_mask._version
    assert getattr(all_ones_mask, CPU_MASK_SUM_VERSION_ATTR) == (all_ones_mask._version, 12)
    assert getattr(labels, CPU_UNMASKED_COUNT_VERSION_ATTR) == (labels._version, 9)
    assert getattr(cu, CPU_CU_SEQLENS_VERSION_ATTR)[0] == cu._version

    # count_attended_tokens returns pure Python int (no tensor sum).
    attended = count_attended_tokens(batch)
    assert type(attended) is int and attended == 12

    # In-place mutation invalidates the stamp cleanly.
    all_ones_mask[0, 0] = 0
    attended_after = count_attended_tokens(batch)
    assert isinstance(attended_after, torch.Tensor) and int(attended_after) == 11

    # Padded batch stamps mask_sum (int) without ALL_ONES_MASK_VERSION_ATTR.
    padded_batch = {"input_ids": input_ids, "attention_mask": padded_mask, "labels": labels}
    stamps_p = _extract_batch_cpu_stamps(padded_batch, include_metric_counts=True)
    _apply_batch_cpu_stamps(padded_batch, stamps_p)
    assert not hasattr(padded_mask, ALL_ONES_MASK_VERSION_ATTR)
    assert count_attended_tokens(padded_batch) == 10
    assert type(count_attended_tokens(padded_batch)) is int

    # _extract_output_token_count returns pure Python int and invalidates on mutation.
    tm = TokenMetricsMixin()
    out_toks = tm._extract_output_token_count(padded_batch)
    assert type(out_toks) is int and out_toks == 9
    tm._accumulate_unmasked_output_tokens(out_toks)
    tm._accumulate_unmasked_output_tokens(out_toks)
    assert tm._local_unmasked_token_accum == 18

    labels[0, 0] = 42
    out_toks_after = tm._extract_output_token_count(padded_batch)
    assert isinstance(out_toks_after, torch.Tensor) and int(out_toks_after) == 10

    # _extract_document_lengths uses stamped CPU cu_seq_lens_q and invalidates on mutation.
    lens = tm._extract_document_lengths(batch)
    assert lens.device.type == "cpu" and lens.tolist() == [4, 6, 2]
    cu[1] = 5
    lens_after = tm._extract_document_lengths(batch)
    assert lens_after.tolist() == [5, 5, 2]

    # _record_loss_metrics reads stamped CPU mask sum without calling mask.sum().
    wm = WorldMetrics()
    _record_loss_metrics(wm, SimpleNamespace(logits=None), padded_batch, None, None, training=True)
    flushed = wm.flush()
    assert flushed["attended_tokens"] == 10.0

    # _all_cpu_tensors_pinned returns False for unpinned CPU tensors.
    assert not _all_cpu_tensors_pinned(padded_batch)


# ---------------------------------------------------------------------------
# 5. WorldMetrics single-row _compensated_sum & world_sums Gloo routing
# ---------------------------------------------------------------------------


def test_compensated_sum_single_row_matches_neumaier_bit_for_bit():
    row = torch.tensor([[1.0, -0.0, 0.0, 1e16, -1e-16, math.inf, -math.inf, math.nan]], dtype=torch.float64)
    got = _compensated_sum(row)
    # Reference Neumaier loop for 1 row
    total = torch.zeros_like(row[0])
    comp = torch.zeros_like(row[0])
    stepped = total + row[0]
    comp = comp + torch.where(total.abs() >= row[0].abs(), (total - stepped) + row[0], (row[0] - stepped) + total)
    want = torch.where((comp != 0) & comp.isfinite(), stepped + comp, stepped)

    for a, b in zip(got.tolist(), want.tolist(), strict=True):
        if math.isnan(b):
            assert math.isnan(a)
        else:
            assert a == b
            assert math.copysign(1.0, a) == math.copysign(1.0, b)


def test_world_sums_routes_to_gloo_group_when_cuda_multi_rank():
    fake_gloo = object()
    called_groups = []
    called_devices = []

    def fake_all_reduce(tensor, group=None):
        called_groups.append(group)
        called_devices.append(tensor.device.type)
        tensor.mul_(2.0)

    with (
        patch("halo.trainers.metrics.world_metrics.is_multi_rank_run", return_value=True),
        patch("halo.trainers.metrics.world_metrics.collective_device", return_value=torch.device("cuda", 0)),
        patch("halo.trainers.metrics.world_metrics._world_gloo_group", return_value=fake_gloo),
        patch("halo.trainers.metrics.world_metrics.dist.all_reduce", side_effect=fake_all_reduce),
    ):
        res = world_sums([1024, 0.25])

    assert res == [2048.0, 0.5]
    assert called_groups == [fake_gloo]
    assert called_devices == ["cpu"]


# ---------------------------------------------------------------------------
# 6. FSDP2 _agree_unsharded_grad_presence with CPU Gloo group
# ---------------------------------------------------------------------------


def test_agree_unsharded_grad_presence_uses_gloo_group_on_cpu():
    p0 = nn.Parameter(torch.randn(4))
    p1 = nn.Parameter(torch.randn(4))
    p2 = nn.Parameter(torch.randn(4))
    p0.grad = torch.ones(4)
    # p1 has grad on peer rank (simulated by MAX all_reduce setting bit 1 = 1); p2 has no grad anywhere.

    def _make_fp(param):
        return SimpleNamespace(
            sharded_param=param,
            unsharded_param=param,
            unsharded_accumulated_grad=None,
            accumulate_unsharded_grad_if_needed=lambda: None,
            to_accumulated_grad_if_needed=lambda: None,
        )

    fake_group = SimpleNamespace(
        fsdp_params=[_make_fp(p0), _make_fp(p1), _make_fp(p2)],
        device=torch.device("cpu"),
        mesh_info=None,
    )
    fake_gloo = object()
    seen = []

    def fake_all_reduce(tensor, op=None, group=None):
        seen.append((tensor.device.type, tensor.dtype, group, tensor.tolist()))
        tensor[1] = 1  # peer rank had grad on p1

    with patch("halo.distributed.fsdp.dist.all_reduce", side_effect=fake_all_reduce):
        fsdp._agree_unsharded_grad_presence(fake_group, gloo_group=fake_gloo)

    assert len(seen) == 1
    assert seen[0] == ("cpu", torch.uint8, fake_gloo, [1, 0, 0])
    assert p0.grad is not None and torch.all(p0.grad == 1)
    assert p1.grad is not None and torch.all(p1.grad == 0)
    assert p2.grad is None


# ---------------------------------------------------------------------------
# 7. GradientSyncMixin._classify_deferred_params cache
# ---------------------------------------------------------------------------


def test_classify_deferred_params_caches_and_invalidates():
    model = _TinyModel()
    trainer = _MinimalTrainer(model)
    ep_cfg = SimpleNamespace(is_deferred_dp=False)
    calls = 0
    orig_named = model.named_parameters

    def counting_named(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_named(*args, **kwargs)

    model.named_parameters = counting_named
    r1 = trainer._classify_deferred_params(ep_cfg)
    r2 = trainer._classify_deferred_params(ep_cfg)
    assert r1 is r2 and calls == 1

    trainer._param_id_caches.clear()
    r3 = trainer._classify_deferred_params(ep_cfg)
    assert calls == 2 and len(r3[1]) == len(list(orig_named()))


def test_gc_layer0_fsdp_budget_sync_uses_cpu_gloo_on_cuda():
    fake_gloo = object()
    seen = []

    def fake_all_reduce(tensor, op=None, group=None):
        seen.append((tensor.device.type, tensor.dtype, group, tensor.tolist()))
        tensor[0] = 8192
        tensor[1] = 42_000_000_000

    with (
        patch.object(gc_mod, "_get_world_gloo_group", return_value=fake_gloo),
        patch("halo.models.gradient_checkpointing.dist.all_reduce", side_effect=fake_all_reduce),
    ):
        max_toks, max_alloc = gc_mod._sync_fsdp_budget_max(4096, 30_000_000_000, torch.device("cuda", 0))

    assert seen == [("cpu", torch.int64, fake_gloo, [4096, 30_000_000_000])]
    assert (max_toks, max_alloc) == (8192, 42_000_000_000)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
