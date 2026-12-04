"""Wave 5B tests for deferred EP expert gradient division and CPU attention_mask all-ones stamping."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import ALL_ONES_MASK_VERSION_ATTR, DistributedTrainerMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin


@pytest.fixture(autouse=True)
def _force_cpu_clip_device(monkeypatch):
    """Keep CPU mock models on CPU even when this suite executes on a CUDA host."""
    monkeypatch.setattr("halo.trainers.parallelism.grad_clipping.current_device", lambda: torch.device("cpu"))


class _MockEPModel(nn.Module):
    def __init__(self, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.expert_w1 = nn.Parameter(torch.randn(16, 8, generator=gen).bfloat16())
        self.expert_w2 = nn.Parameter(torch.randn(16, 8, generator=gen).bfloat16())
        self.dense_w = nn.Parameter(torch.randn(16, 8, generator=gen).bfloat16())
        self.router_w = nn.Parameter(torch.randn(8, 8, generator=gen).float())
        for p in self.parameters():
            p.grad = (torch.randn(p.shape, generator=gen) * 3.0).to(p.dtype)


class _MockEPTrainer(GradientClippingMixin, GradientSyncMixin):
    def __init__(self, model: _MockEPModel, optimizer, *, stage_world_size: int = 8, wrap_optimizer: bool = False):
        self.model = model
        self.optimizer = SimpleNamespace(optimizer=optimizer) if wrap_optimizer else optimizer
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self.state = SimpleNamespace(global_step=0)
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_chain_group = None
        self._ep_config = SimpleNamespace(
            sweep_reduces_across_replicas=False,
            runs_post_backward_sweep=True,
            expert_replica_group=None,
            stage_world_size=stage_world_size,
            expert_tp_size=1,
            fp32_grad_reduce=False,
            expert_tp_group=None,
            dispatch_ep_group=None,
        )
        self._expert_ids = {id(model.expert_w1), id(model.expert_w2)}
        self._install_ep_clip()

    def _ep_layers(self):
        return [object()]

    def _top_level_model(self):
        return self.model

    def _get_sharded_expert_param_ids(self) -> set[int]:
        return set(self._expert_ids)

    def _get_ep_param_ids(self) -> set[int]:
        return set(self._expert_ids)

    def _tp_sharded_plain_param_ids(self) -> set[int]:
        return set()


@pytest.mark.parametrize("max_grad_norm", [0.5, 0.0], ids=["clipped", "unclipped"])
@pytest.mark.parametrize("wrap_optimizer", [False, True], ids=["raw_opt", "accelerated_opt"])
def test_deferred_expert_divide_matches_eager_sweep_bit_exact(monkeypatch, max_grad_norm: float, wrap_optimizer: bool):
    """With ``HALO_EP_DEFER_EXPERT_DIVIDE=1`` (default), ``_run_deferred_grad_sweep`` skips ``mul_(1/8)``,
    ``_compute_global_grad_norm`` matches the divided norm bit for bit, and ``step()`` produces identical weights
    and moments to ``HALO_EP_DEFER_EXPERT_DIVIDE=0``."""
    # Reference path: HALO_EP_DEFER_EXPERT_DIVIDE=0 (eager mul_(1/8)).
    monkeypatch.setenv("HALO_EP_DEFER_EXPERT_DIVIDE", "0")
    ref_model = _MockEPModel(seed=42)
    ref_opt = AdamWBF16(list(ref_model.named_parameters()), lr=1e-2, weight_decay=0.01, use_triton=False)
    ref_trainer = _MockEPTrainer(ref_model, ref_opt, stage_world_size=8, wrap_optimizer=wrap_optimizer)
    ref_norm = ref_trainer.accelerator.clip_grad_norm_(ref_model.parameters(), max_grad_norm)
    ref_opt.step()

    # Deferred path: HALO_EP_DEFER_EXPERT_DIVIDE=1 (default).
    monkeypatch.delenv("HALO_EP_DEFER_EXPERT_DIVIDE", raising=False)
    def_model = _MockEPModel(seed=42)
    exp_grads_before = [def_model.expert_w1.grad.clone(), def_model.expert_w2.grad.clone()]
    def_opt = AdamWBF16(list(def_model.named_parameters()), lr=1e-2, weight_decay=0.01, use_triton=False)
    def_trainer = _MockEPTrainer(def_model, def_opt, stage_world_size=8, wrap_optimizer=wrap_optimizer)

    def_norm = def_trainer.accelerator.clip_grad_norm_(def_model.parameters(), max_grad_norm)

    # Expert grads were NOT divided in place during the sweep.
    assert torch.equal(def_model.expert_w1.grad, exp_grads_before[0])
    assert torch.equal(def_model.expert_w2.grad, exp_grads_before[1])
    assert def_opt._param_grad_scales == ({id(def_model.expert_w1), id(def_model.expert_w2)}, 0.125)
    # Global grad norm is bit-exact for power-of-2 divisor=8.
    assert torch.equal(def_norm, ref_norm)

    def_opt.step()
    assert def_opt._param_grad_scales is None

    for (_, got), (_, want) in zip(def_model.named_parameters(), ref_model.named_parameters(), strict=True):
        assert torch.equal(got.detach(), want.detach())
        assert torch.equal(def_opt.state[got]["exp_avg"], ref_opt.state[want]["exp_avg"])
        assert torch.equal(def_opt.state[got]["exp_avg_sq"], ref_opt.state[want]["exp_avg_sq"])


def test_plain_adamw_falls_back_to_eager_expert_divide(monkeypatch):
    """An optimizer without ``defer_param_grad_scale`` (e.g. ``torch.optim.AdamW``) divides expert grads in place."""
    monkeypatch.delenv("HALO_EP_DEFER_EXPERT_DIVIDE", raising=False)
    model = _MockEPModel(seed=7)
    before_w1 = model.expert_w1.grad.clone()
    before_w2 = model.expert_w2.grad.clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    trainer = _MockEPTrainer(model, opt, stage_world_size=8)

    trainer._run_deferred_grad_sweep()

    assert torch.equal(model.expert_w1.grad, before_w1.mul(0.125))
    assert torch.equal(model.expert_w2.grad, before_w2.mul(0.125))
    assert getattr(trainer, "_deferred_expert_divide", None) is None


def test_eager_clip_fallback_materializes_deferred_expert_divide(monkeypatch):
    """When ``_grad_scale_deferring_optimizer`` returns ``None`` (e.g. clipped params are a subset of optimizer
    params), ``_global_norm_clip`` materializes ``mul_(1/divisor)`` and clears the optimizer's pending pre-scale
    before calling ``scale_shards_to_max_norm_`` so nothing is unscaled or double-scaled."""
    monkeypatch.delenv("HALO_EP_DEFER_EXPERT_DIVIDE", raising=False)
    # Reference: eager divide + eager clip on subset [expert_w1, expert_w2, dense_w] (router_w excluded from clip).
    monkeypatch.setenv("HALO_EP_DEFER_EXPERT_DIVIDE", "0")
    ref_model = _MockEPModel(seed=11)
    ref_opt = AdamWBF16(list(ref_model.named_parameters()), lr=1e-2, use_triton=False)
    ref_trainer = _MockEPTrainer(ref_model, ref_opt, stage_world_size=8)
    ref_subset = [ref_model.expert_w1, ref_model.expert_w2, ref_model.dense_w]
    ref_norm = ref_trainer.accelerator.clip_grad_norm_(ref_subset, 0.5)
    ref_opt.step()

    # Deferred sweep + fallback eager clip because router_w has a grad in optimizer but is not in clipped subset.
    monkeypatch.delenv("HALO_EP_DEFER_EXPERT_DIVIDE", raising=False)
    def_model = _MockEPModel(seed=11)
    def_opt = AdamWBF16(list(def_model.named_parameters()), lr=1e-2, use_triton=False)
    def_trainer = _MockEPTrainer(def_model, def_opt, stage_world_size=8)
    def_subset = [def_model.expert_w1, def_model.expert_w2, def_model.dense_w]
    def_norm = def_trainer.accelerator.clip_grad_norm_(def_subset, 0.5)

    assert torch.equal(def_norm, ref_norm)
    assert def_opt._param_grad_scales is None, "materialization must clear deferred pre-scale to prevent double-scale"
    assert def_trainer._deferred_expert_divide is None
    def_opt.step()

    for (_, got), (_, want) in zip(def_model.named_parameters(), ref_model.named_parameters(), strict=True):
        assert torch.equal(got.detach(), want.detach())
        assert torch.equal(def_opt.state[got]["exp_avg"], ref_opt.state[want]["exp_avg"])
        assert torch.equal(def_opt.state[got]["exp_avg_sq"], ref_opt.state[want]["exp_avg_sq"])


class _DummyBaseTrainer:
    def _prepare_inputs(self, inputs):
        # Simulate moving to device by cloning tensors into a fresh dict.
        return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


class _PreparedTrainer(DistributedTrainerMixin, _DummyBaseTrainer):
    pass


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool], ids=["int64", "bool"])
def test_prepare_inputs_stamps_all_ones_cpu_attention_mask(monkeypatch, dtype: torch.dtype):
    """``DistributedTrainerMixin._prepare_inputs`` stamps ``ALL_ONES_MASK_VERSION_ATTR`` on all-ones 2D CPU masks
    and leaves masks with any zero unstamped."""
    monkeypatch.delenv("HALO_CPU_PRECHECK_ATTENTION_MASK", raising=False)
    trainer = _PreparedTrainer()

    all_ones = torch.ones((2, 16), dtype=dtype)
    prepared = trainer._prepare_inputs(
        {"input_ids": torch.zeros((2, 16), dtype=torch.long), "attention_mask": all_ones}
    )
    out_mask = prepared["attention_mask"]
    assert getattr(out_mask, ALL_ONES_MASK_VERSION_ATTR, None) == out_mask._version
    assert ALL_ONES_MASK_VERSION_ATTR == "_halo_all_ones_version"

    with_zero = torch.ones((2, 16), dtype=dtype)
    with_zero[1, -1] = 0
    prepared_zero = trainer._prepare_inputs({"attention_mask": with_zero})
    assert not hasattr(prepared_zero["attention_mask"], ALL_ONES_MASK_VERSION_ATTR)


def test_prepare_inputs_respects_cpu_precheck_env_flag(monkeypatch):
    """Setting ``HALO_CPU_PRECHECK_ATTENTION_MASK=0`` disables the CPU pre-check stamp."""
    monkeypatch.setenv("HALO_CPU_PRECHECK_ATTENTION_MASK", "0")
    trainer = _PreparedTrainer()
    prepared = trainer._prepare_inputs({"attention_mask": torch.ones((2, 8), dtype=torch.int64)})
    assert not hasattr(prepared["attention_mask"], ALL_ONES_MASK_VERSION_ATTR)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
