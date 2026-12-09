"""Wave 5B tests for deferred EP expert gradient division and CPU attention_mask all-ones stamping."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
