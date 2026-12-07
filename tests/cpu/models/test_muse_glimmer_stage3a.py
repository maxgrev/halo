"""CPU unit tests for Stage 3A Muse-Glimmer lossless optimizations:
1. AsyncPinnedOffloadController exact gradient parity, prefetch lookahead, host-budget cap, and pool reuse.
2. Dense budgeted GC integration assigning overflow layers to async offload instead of recompute.
3. Lazy frozen vision-tower CPU offload on text-only single-GPU steps + transparent restore on media steps.
4. Fused LoRA wgrad_stream toggle and CPU fallback parity.
"""

from __future__ import annotations

import copy
from unittest.mock import patch

import torch
import torch.nn as nn

from halo.kernels.fused_lora import (
    _get_lora_wgrad_stream,
    fused_lora_wgrad_stream_enabled,
)
from halo.models.activation_offload import (
    AsyncPinnedOffloadController,
    default_host_offload_budget_bytes,
    get_activation_offload_stats,
    reset_activation_offload_stats,
)
from halo.models.families.muse_glimmer import (
    _find_frozen_vision_submodules,
    _maybe_manage_frozen_vision_offload,
)
from halo.models.gradient_checkpointing import (
    _GC_HITS,
    install_dense_budgeted_gc,
    reset_checkpoint_scope_hits,
)


class _ToyMLPBlock(nn.Module):
    def __init__(self, d: int = 32, inter: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(d, inter, bias=False)
        self.fc2 = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.nn.functional.silu(self.fc1(x)))


def test_async_pinned_offload_exact_gradient_parity_and_prefetch():
    torch.manual_seed(0)
    reset_activation_offload_stats()

    layers_ref = nn.ModuleList([_ToyMLPBlock(32, 64) for _ in range(4)])
    layers_opt = copy.deepcopy(layers_ref)

    x_ref = torch.randn(4, 16, 32, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)

    # Reference run
    h_ref = x_ref
    for layer in layers_ref:
        h_ref = layer(h_ref)
    h_ref.pow(2).mean().backward()

    # Offloaded run (allow_cpu_for_test=True, min_tensor_bytes=1024 so intermediate activations offload)
    ctrl = AsyncPinnedOffloadController(
        device=torch.device("cpu"),
        host_budget_bytes=16 * 1024 * 1024,
        min_tensor_bytes=1024,
        prefetch_depth=2,
        allow_cpu_for_test=True,
    )
    h_opt = x_opt
    for idx, layer in enumerate(layers_opt):
        with ctrl.offload_layer(idx):
            h_opt = layer(h_opt)
    h_opt.register_hook(lambda g: (ctrl.trigger_initial_prefetch(), g)[1])
    h_opt.pow(2).mean().backward()

    assert torch.equal(h_ref.detach(), h_opt.detach())
    assert torch.allclose(x_ref.grad, x_opt.grad, atol=0.0, rtol=0.0)
    for p_ref, p_opt in zip(layers_ref.parameters(), layers_opt.parameters(), strict=True):
        assert torch.allclose(p_ref.grad, p_opt.grad, atol=0.0, rtol=0.0)

    stats = get_activation_offload_stats()
    assert stats["layers_offloaded"] == 4
    assert stats["tensors_offloaded"] >= 4
    assert stats["tensors_prefetched"] >= 4

    # Step 2 should reuse warmed pinned pool (pool_hits > 0)
    ctrl.reset_step()
    x2 = torch.randn(4, 16, 32, requires_grad=True)
    h2 = x2
    for idx, layer in enumerate(layers_opt):
        with ctrl.offload_layer(idx):
            h2 = layer(h2)
    h2.register_hook(lambda g: (ctrl.trigger_initial_prefetch(), g)[1])
    h2.sum().backward()
    stats2 = get_activation_offload_stats()
    assert stats2["pool_hits"] >= 4


def test_async_pinned_offload_skips_parameters_and_respects_host_budget():
    reset_activation_offload_stats()
    ctrl = AsyncPinnedOffloadController(
        device=torch.device("cpu"),
        host_budget_bytes=4096,  # tiny budget: allows at most one ~4 KiB tensor
        min_tensor_bytes=512,
        allow_cpu_for_test=True,
    )
    param = nn.Parameter(torch.randn(32, 32))
    assert not ctrl._is_eligible_tensor(param)

    layers = nn.ModuleList([_ToyMLPBlock(32, 64) for _ in range(3)])
    x = torch.randn(4, 16, 32, requires_grad=True)
    h = x
    for idx, layer in enumerate(layers):
        with ctrl.offload_layer(idx):
            h = layer(h)
    h.sum().backward()
    stats = get_activation_offload_stats()
    assert ctrl.used_host_bytes <= 4096
    assert stats["tensors_budget_skipped"] > 0


def test_dense_budget_gc_assigns_offload_range_when_overflowing():
    class _FakeDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.intermediate_size = 19968
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(5120, 4096, bias=False)
            self._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)

        def forward(self, hs):
            return hs + 1.0

    class _FakeModel(nn.Module):
        def __init__(self, n_layers: int = 8):
            super().__init__()
            self.layers = nn.ModuleList([_FakeDecoderLayer() for _ in range(n_layers)])

    model = _FakeModel(n_layers=8)
    wrapped = install_dense_budgeted_gc(model, reserve_gib=13.0)
    assert wrapped == 8
    reset_checkpoint_scope_hits()

    # Fake a 140.9 GiB GPU with 120 GiB already allocated so k_full < 8 and offload triggers.
    hs = torch.zeros((1, 4096, 5120), dtype=torch.bfloat16)
    with (
        patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True),
        patch("halo.models.gradient_checkpointing._device_total_vram_bytes", return_value=int(140.9 * (1024**3))),
        patch("torch.cuda.memory_allocated", return_value=int(120.0 * (1024**3))),
        patch(
            "halo.models.gradient_checkpointing.default_host_offload_budget_bytes",
            return_value=int(64.0 * (1024**3)),
        ),
    ):
        for layer in model.layers:
            hs = layer._gradient_checkpointing_func(layer.forward, hs)

    assert _GC_HITS["offload_direct_hits"] > 0
    assert _GC_HITS["direct_hits"] + _GC_HITS["offload_direct_hits"] == 8


def test_lazy_frozen_vision_offload_and_restore(monkeypatch):
    class _FakeVLM(nn.Module):
        def __init__(self, freeze_vision: bool = True):
            super().__init__()
            self.model = nn.Module()
            self.model.vision_tower = nn.Linear(16, 16, bias=False)
            self.model.vision_projection = nn.Linear(16, 16, bias=False)
            self.model.language_model = nn.Linear(16, 16, bias=False)
            self.lm_head = nn.Linear(16, 16, bias=False)
            if freeze_vision:
                for p in self.model.vision_tower.parameters():
                    p.requires_grad_(False)
                for p in self.model.vision_projection.parameters():
                    p.requires_grad_(False)

    # 1. Trainable vision tower must NOT be eligible for frozen offload.
    trainable_vlm = _FakeVLM(freeze_vision=False)
    assert _find_frozen_vision_submodules(trainable_vlm) == []

    # 2. Frozen vision tower IS discovered.
    frozen_vlm = _FakeVLM(freeze_vision=True)
    subs = _find_frozen_vision_submodules(frozen_vlm)
    assert len(subs) == 2

    # 3. CPU params don't trigger CUDA offload, and disabling env flag is a clean no-op.
    assert _maybe_manage_frozen_vision_offload(frozen_vlm, has_media=False) is False
    monkeypatch.setenv("HALO_MUSE_GLIMMER_OFFLOAD_FROZEN_VISION", "0")
    assert _maybe_manage_frozen_vision_offload(frozen_vlm, has_media=False) is False
    monkeypatch.delenv("HALO_MUSE_GLIMMER_OFFLOAD_FROZEN_VISION", raising=False)

    # 4. Simulate already-offloaded state -> media step restores to recorded device.
    restored_devices: list[torch.device] = []
    orig_to = nn.Module.to

    def _spy_to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device):
            restored_devices.append(args[0])
            return self
        return orig_to(self, *args, **kwargs)

    frozen_vlm._halo_vision_offloaded_device = torch.device("cuda", 0)
    frozen_vlm._halo_vision_offloaded_mods = subs
    assert _maybe_manage_frozen_vision_offload(frozen_vlm, has_media=False) is True
    with patch.object(nn.Module, "to", _spy_to):
        assert _maybe_manage_frozen_vision_offload(frozen_vlm, has_media=True) is False
    assert frozen_vlm._halo_vision_offloaded_device is None
    assert restored_devices == [torch.device("cuda", 0), torch.device("cuda", 0)]


def test_fused_lora_wgrad_stream_toggle_and_cpu_noop(monkeypatch):
    assert fused_lora_wgrad_stream_enabled() is True
    assert _get_lora_wgrad_stream(torch.device("cpu")) is None
    monkeypatch.setenv("HALO_FUSED_LORA_WGRAD_STREAM", "0")
    assert fused_lora_wgrad_stream_enabled() is False


def test_host_offload_budget_divides_by_local_world_size():
    with patch("halo.models.activation_offload.available_host_ram_bytes", return_value=int(320 * (1024**3))):
        b1 = default_host_offload_budget_bytes(local_world_size=1)
        b8 = default_host_offload_budget_bytes(local_world_size=8)
        assert b1 == int(160 * (1024**3))
        assert b8 == int(20 * (1024**3))

