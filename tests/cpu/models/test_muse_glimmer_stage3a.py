"""CPU unit tests for Stage 3A Muse-Glimmer lossless optimizations:
1. AsyncPinnedOffloadController exact gradient parity, prefetch lookahead, host-budget cap, and pool reuse.
2. Dense budgeted GC integration assigning overflow layers to async offload instead of recompute.
3. Lazy frozen vision-tower CPU offload on text-only single-GPU steps + transparent restore on media steps.
4. Fused LoRA wgrad_stream toggle and CPU fallback parity.
"""

from __future__ import annotations

import ast
import copy
import inspect
from unittest.mock import patch

import torch
import torch.nn as nn

from halo.kernels.fused_lora import (
    _get_lora_fwd_stream,
    _get_lora_wgrad_stream,
    _lora_wgrad_stream_max_m,
    _lora_wgrad_stream_min_m,
    fused_lora_fwd_stream_enabled,
    fused_lora_wgrad_stream_enabled,
)
from halo.models import activation_offload as activation_offload_mod
from halo.models.activation_offload import (
    AsyncPinnedOffloadController,
    available_host_ram_bytes,
    default_host_offload_budget_bytes,
    dense_activation_offload_enabled,
    dense_activation_offload_fsdp_enabled,
    get_activation_offload_stats,
    gu_only_min_tensor_bytes,
    reset_activation_offload_stats,
)
from halo.models.families.muse_glimmer import (
    _find_frozen_vision_submodules,
    _maybe_manage_frozen_vision_offload,
)
from halo.models.gradient_checkpointing import (
    _GC_HITS,
    _dense_gc_reserve_gib,
    _select_interleaved_offload_sets,
    _select_priority_layer_sets,
    compute_dense_layer_budget,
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


def test_dense_budget_gc_assigns_offload_range_when_overflowing(monkeypatch):
    # Async pinned-CPU activation offload is opt-in (defaults to False on single-GPU and FSDP2).
    monkeypatch.delenv("HALO_DENSE_ACTIVATION_OFFLOAD", raising=False)
    monkeypatch.delenv("HALO_DENSE_ACTIVATION_OFFLOAD_FSDP", raising=False)
    assert dense_activation_offload_enabled() is False
    assert dense_activation_offload_fsdp_enabled() is False
    monkeypatch.setenv("HALO_DENSE_ACTIVATION_OFFLOAD", "1")
    assert dense_activation_offload_enabled() is True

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
    assert fused_lora_fwd_stream_enabled() is True
    assert _lora_wgrad_stream_min_m() == 2048
    assert _lora_wgrad_stream_max_m() == 4096
    assert _dense_gc_reserve_gib() == 13.0
    assert _get_lora_wgrad_stream(torch.device("cpu")) is None
    assert _get_lora_fwd_stream(torch.device("cpu"), 4096) is None

    sentinel = object()
    cuda_dev = torch.device("cuda", 0)
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
        patch("halo.kernels.fused_lora._get_or_create_lora_side_stream", return_value=sentinel),
    ):
        assert _get_lora_wgrad_stream(cuda_dev, 1024) is None
        assert _get_lora_fwd_stream(cuda_dev, 1024) is None
        assert _get_lora_wgrad_stream(cuda_dev, 2048) is sentinel
        assert _get_lora_fwd_stream(cuda_dev, 4096) is sentinel
        assert _get_lora_wgrad_stream(cuda_dev, 8192) is None
        assert _get_lora_fwd_stream(cuda_dev, 8192) is None

        monkeypatch.setenv("HALO_FUSED_LORA_WGRAD_STREAM_MAX_M", "0")
        assert _lora_wgrad_stream_max_m() == 0
        assert _get_lora_wgrad_stream(cuda_dev, 8192) is sentinel
        assert _get_lora_fwd_stream(cuda_dev, 8192) is sentinel

    monkeypatch.setenv("HALO_FUSED_LORA_WGRAD_STREAM_MAX_M", "8192")
    assert _lora_wgrad_stream_max_m() == 8192
    monkeypatch.setenv("HALO_FUSED_LORA_WGRAD_STREAM_MIN_M", "4096")
    assert _lora_wgrad_stream_min_m() == 4096
    monkeypatch.setenv("HALO_FUSED_LORA_WGRAD_STREAM", "0")
    monkeypatch.setenv("HALO_FUSED_LORA_FWD_STREAM", "0")
    assert fused_lora_wgrad_stream_enabled() is False
    assert fused_lora_fwd_stream_enabled() is False


def test_dense_budget_gc_prioritizes_full_attention_layers(monkeypatch):
    monkeypatch.setenv("HALO_DENSE_ACTIVATION_OFFLOAD", "0")
    # 8 layers: indices 3 and 7 are full-attention (sliding_window=None); rest are sliding-window.
    full_sel, mlp_sel = _select_priority_layer_sets(num_layers=8, k_full=3, k_mlp=3, full_attn_indices=(3, 7))
    assert full_sel == frozenset({7, 3, 6})
    assert mlp_sel == frozenset({5, 4, 2})
    assert full_sel.isdisjoint(mlp_sel)

    # Full-direct >= num_layers assigns every layer full-direct.
    all_full, no_mlp = _select_priority_layer_sets(num_layers=8, k_full=8, k_mlp=0, full_attn_indices=(3, 7))
    assert all_full == frozenset(range(8))
    assert no_mlp == frozenset()

    # Verify end-to-end _DenseBudgetState detection on sliding_window vs None layers.
    class _FakeAttnLayer(nn.Module):
        def __init__(self, sliding_window: int | None):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.intermediate_size = 19968
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(6656, 4096, bias=False)
            self.self_attn.sliding_window = sliding_window
            self._supports_halo_ckpt_attn_only = True
            self._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)

        def forward(self, hs):
            return hs

    class _FakeHybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                [_FakeAttnLayer(None if (i + 1) % 4 == 0 else 4096) for i in range(8)]
            )

    model = _FakeHybridModel()
    assert install_dense_budgeted_gc(model, reserve_gib=11.0) == 8
    reset_checkpoint_scope_hits()
    hs = torch.zeros((1, 8192, 6656), dtype=torch.bfloat16)
    with (
        patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True),
        patch("halo.models.gradient_checkpointing._device_total_vram_bytes", return_value=int(139.8 * (1024**3))),
        patch("torch.cuda.memory_allocated", return_value=int(112.0 * (1024**3))),
        patch("halo.models.gradient_checkpointing.compute_dense_layer_budget", return_value=(2, 4, False)),
    ):
        for layer in model.layers:
            hs = layer._gradient_checkpointing_func(layer.forward, hs)
    # The 2 full-direct slots must go to full-attention layers 3 and 7 (_halo_ckpt_attn_only == False).
    assert model.layers[3]._halo_ckpt_attn_only is False
    assert model.layers[7]._halo_ckpt_attn_only is False
    assert _GC_HITS["direct_hits"] == 2
    assert _GC_HITS["selective_direct_hits"] == 4
    assert _GC_HITS["checkpoint_hits"] == 2


def test_host_offload_budget_divides_by_local_world_size():
    with patch("halo.models.activation_offload.available_host_ram_bytes", return_value=int(320 * (1024**3))):
        b1 = default_host_offload_budget_bytes(local_world_size=1)
        b8 = default_host_offload_budget_bytes(local_world_size=8)
        assert b1 == int(160 * (1024**3))
        assert b8 == int(20 * (1024**3))


def test_select_interleaved_offload_sets_and_muse_glimmer_52_layer_budgets(monkeypatch):
    monkeypatch.setenv("HALO_DENSE_ACTIVATION_OFFLOAD", "1")
    monkeypatch.delenv("HALO_DENSE_ACTIVATION_OFFLOAD_UPGRADE_ATTN", raising=False)

    # 1. Priority & interleaving invariants on an 8-layer hybrid stack.
    full_attn_8 = (3, 7)
    full_sel, mlp_sel, offload_sel = _select_interleaved_offload_sets(
        num_layers=8, k_full_hbm=2, k_mlp_hbm=3, n_offload=3, full_attn_indices=full_attn_8
    )
    assert full_sel == frozenset({3, 7})
    assert len(mlp_sel) == 3
    assert len(offload_sel) == 3
    assert full_sel.isdisjoint(mlp_sel)
    assert full_sel.isdisjoint(offload_sel)
    assert mlp_sel.isdisjoint(offload_sel)
    assert (full_sel | mlp_sel | offload_sel) == frozenset(range(8))
    # Offloaded layers must be interleaved, not a contiguous prefix {0, 1, 2}.
    assert offload_sel != frozenset({0, 1, 2})

    # 2. Muse-Glimmer 30B (52 layers) at 16k, 20k, and 32k tokens on 141 GiB H200 (alloc=58.5 GiB, host=120 GiB).
    num_layers = 52
    hidden, inter, q_dim = 6656, 19968, 4096
    total_vram = int(141.0 * (1024**3))
    alloc_now = int(58.5 * (1024**3))
    host_budget = int(120.0 * (1024**3))
    reserve_gib = 13.0
    full_attn_52 = tuple(i for i in range(num_layers) if (i + 1) % 4 == 0)

    def _max_contiguous_run(indices: frozenset[int]) -> int:
        ordered = sorted(indices)
        best = cur = 0
        prev = None
        for idx in ordered:
            cur = cur + 1 if prev is not None and idx == prev + 1 else 1
            best = max(best, cur)
            prev = idx
        return best

    for n_tok, max_allowed_ckpt in ((16384, 0), (20480, 0), (32768, 4)):
        est_offload = n_tok * (2 * inter + hidden) * 2
        prefetch_hbm = 2 * est_offload
        max_possible = min(num_layers, host_budget // est_offload)
        small_res = max_possible * 64 * 1024 * 1024
        k_full_hbm, k_mlp_hbm, _ = compute_dense_layer_budget(
            num_layers,
            n_tok,
            hidden,
            inter,
            q_dim,
            total_vram,
            alloc_now,
            reserve_gib=reserve_gib + (prefetch_hbm + small_res) / (1024**3),
            elem_bytes=2,
            fused_lora=True,
            supports_selective_attn_ckpt=True,
        )
        n_rem = num_layers - k_full_hbm - k_mlp_hbm
        n_offload = min(n_rem, host_budget // est_offload)
        full_s, mlp_s, off_s = _select_interleaved_offload_sets(
            num_layers, k_full_hbm, k_mlp_hbm, n_offload, full_attn_52
        )
        ckpt_count = num_layers - len(full_s) - len(mlp_s) - len(off_s)
        assert ckpt_count <= max_allowed_ckpt
        assert len(off_s) == n_offload and n_offload > 0
        assert full_s.isdisjoint(mlp_s) and full_s.isdisjoint(off_s) and mlp_s.isdisjoint(off_s)
        # Ensure offloaded layers are genuinely interleaved (never a giant 24-layer contiguous block).
        if len(mlp_s) >= 15:
            assert _max_contiguous_run(off_s) <= 4

    # 3. End-to-end 52-layer dispatch check: 4k/8k stay untouched (0 offload), 16k/20k achieve 0 ckpt.
    class _FakeMuseLayer(nn.Module):
        def __init__(self, sliding_window: int | None):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.intermediate_size = inter
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Module()
            self.self_attn.q_proj.out_features = q_dim
            self.self_attn.sliding_window = sliding_window
            self._supports_halo_ckpt_attn_only = True
            self._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)

        def forward(self, hs):
            return hs

    class _FakeMuseModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                [_FakeMuseLayer(None if (i + 1) % 4 == 0 else 4096) for i in range(num_layers)]
            )

    model = _FakeMuseModel()
    assert install_dense_budgeted_gc(model, reserve_gib=reserve_gib) == num_layers

    with (
        patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True),
        patch("halo.models.gradient_checkpointing._layer_uses_fused_lora", return_value=True),
        patch("halo.models.gradient_checkpointing._device_total_vram_bytes", return_value=total_vram),
        patch("torch.cuda.memory_allocated", return_value=alloc_now),
        patch("halo.models.gradient_checkpointing.default_host_offload_budget_bytes", return_value=host_budget),
    ):
        for n_tok in (4096, 8192):
            reset_checkpoint_scope_hits()
            hs = torch.empty((1, n_tok, hidden), dtype=torch.bfloat16)
            for layer in model.layers:
                hs = layer._gradient_checkpointing_func(layer.forward, hs)
            assert _GC_HITS["offload_direct_hits"] == 0
            assert _GC_HITS["checkpoint_hits"] == 0

        for n_tok in (16384, 20480, 32768):
            reset_checkpoint_scope_hits()
            hs = torch.empty((1, n_tok, hidden), dtype=torch.bfloat16)
            for layer in model.layers:
                hs = layer._gradient_checkpointing_func(layer.forward, hs)
            assert _GC_HITS["offload_direct_hits"] > 0
            assert _GC_HITS["offload_direct_hits"] <= 24
            if n_tok == 16384:
                assert _GC_HITS["direct_hits"] + _GC_HITS["selective_direct_hits"] >= 13
                assert (
                    _GC_HITS["direct_hits"] + _GC_HITS["selective_direct_hits"] + _GC_HITS["offload_direct_hits"]
                    > 28
                )
            elif n_tok == 20480:
                assert _GC_HITS["checkpoint_hits"] <= 28
            else:
                assert _GC_HITS["offload_direct_hits"] >= 6
                assert _GC_HITS["checkpoint_hits"] <= 42
            # Selective-MLP offload keeps attention checkpointed on all MLP-direct and offloaded layers.
            assert (
                sum(1 for layer in model.layers if layer._halo_ckpt_attn_only is True)
                == _GC_HITS["selective_direct_hits"] + _GC_HITS["offload_direct_hits"]
            )


def test_async_pinned_offload_interleaved_lookahead_prefetch_and_exact_parity():
    torch.manual_seed(7)
    reset_activation_offload_stats()

    layers_ref = nn.ModuleList([_ToyMLPBlock(32, 64) for _ in range(8)])
    layers_opt = copy.deepcopy(layers_ref)

    x_ref = torch.randn(4, 16, 32, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)

    h_ref = x_ref
    for layer in layers_ref:
        h_ref = layer(h_ref)
    h_ref.pow(2).mean().backward()

    ctrl = AsyncPinnedOffloadController(
        device=torch.device("cpu"),
        host_budget_bytes=32 * 1024 * 1024,
        min_tensor_bytes=1024,
        prefetch_depth=2,
        allow_cpu_for_test=True,
    )
    offload_layers = {0, 2, 4, 6}
    h_opt = x_opt
    for idx, layer in enumerate(layers_opt):
        if idx in offload_layers:
            with ctrl.offload_layer(idx):
                h_opt = layer(h_opt)
        else:
            h_opt = layer(h_opt)
    h_opt.register_hook(lambda g: (ctrl.trigger_initial_prefetch(), g)[1])
    h_opt.pow(2).mean().backward()

    assert torch.equal(h_ref.detach(), h_opt.detach())
    assert (x_ref.grad - x_opt.grad).abs().max().item() == 0.0
    for p_ref, p_opt in zip(layers_ref.parameters(), layers_opt.parameters(), strict=True):
        assert (p_ref.grad - p_opt.grad).abs().max().item() == 0.0

    stats = get_activation_offload_stats()
    assert stats["layers_offloaded"] == 4
    assert stats["tensors_offloaded"] >= 4
    assert stats["tensors_sync_fallback"] == 0
    assert stats["tensors_prefetched"] == stats["tensors_offloaded"]


def test_async_pinned_offload_set_min_tensor_bytes_filters_small_tensors():
    reset_activation_offload_stats()
    ctrl = AsyncPinnedOffloadController(
        device=torch.device("cpu"),
        host_budget_bytes=64 * 1024 * 1024,
        min_tensor_bytes=1024,
        allow_cpu_for_test=True,
    )
    # Raise threshold so small norms/LoRA intermediates stay in HBM while large x_mlp / gu tensors offload.
    ctrl.set_min_tensor_bytes(8 * 1024)
    assert ctrl.min_tensor_bytes == 8 * 1024

    small_lora = torch.randn(16, 32, dtype=torch.bfloat16)  # 1 KiB (< 8 KiB)
    x_mlp = torch.randn(16, 256, dtype=torch.bfloat16)  # 8 KiB (>= 8 KiB)
    gu = torch.randn(16, 1536, dtype=torch.bfloat16)  # 48 KiB (>= 8 KiB)
    assert not ctrl._is_eligible_tensor(small_lora)
    assert ctrl._is_eligible_tensor(x_mlp)
    assert ctrl._is_eligible_tensor(gu)

    # Run a forward/backward saving both small (hidden=32 -> 4 KiB) and large (inter=128 -> 16 KiB) tensors.
    w_small = nn.Linear(32, 128, bias=False)
    w_large = nn.Linear(128, 32, bias=False)
    x = torch.randn(2, 16, 32, requires_grad=True)  # 4 KiB (< 8 KiB)
    with ctrl.offload_layer(0):
        mid = torch.nn.functional.silu(w_small(x))  # 16 KiB (>= 8 KiB)
        out = w_large(mid)
    out.sum().backward()
    stats = get_activation_offload_stats()
    assert stats["tensors_offloaded"] >= 1
    assert ctrl.used_host_bytes >= mid.numel() * mid.element_size()
    assert ctrl.used_host_bytes % (mid.numel() * mid.element_size()) == 0


def test_dense_gc_reserve_gib_h200_recalibration_and_overrides(monkeypatch):
    monkeypatch.delenv("HALO_DENSE_GC_RESERVE_GIB", raising=False)
    h200_vram = int(139.8 * (1024**3))
    h100_vram = int(79.2 * (1024**3))

    # >= 135 GiB single-GPU / non-FSDP -> 9.5 GiB
    assert _dense_gc_reserve_gib(total_vram_bytes=h200_vram, is_fsdp=False) == 9.5
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.current_device", return_value=0),
        patch("halo.models.gradient_checkpointing._device_total_vram_bytes", return_value=h200_vram),
    ):
        assert _dense_gc_reserve_gib() == 9.5

    # < 135 GiB GPU -> stays 13.0 GiB
    assert _dense_gc_reserve_gib(total_vram_bytes=h100_vram, is_fsdp=False) == 13.0
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.current_device", return_value=0),
        patch("halo.models.gradient_checkpointing._device_total_vram_bytes", return_value=h100_vram),
    ):
        assert _dense_gc_reserve_gib() == 13.0

    # FSDP2 even on >= 135 GiB GPU -> stays 13.0 GiB
    assert _dense_gc_reserve_gib(total_vram_bytes=h200_vram, is_fsdp=True) == 13.0

    # Explicit env override wins everywhere
    monkeypatch.setenv("HALO_DENSE_GC_RESERVE_GIB", "11.25")
    assert _dense_gc_reserve_gib(total_vram_bytes=h200_vram, is_fsdp=False) == 11.25
    assert _dense_gc_reserve_gib(total_vram_bytes=h100_vram, is_fsdp=True) == 11.25
    monkeypatch.delenv("HALO_DENSE_GC_RESERVE_GIB", raising=False)

    # Verify 9.5 GiB reserve reduces checkpointed layers at 16384x1 and 32768x1 vs 13.0 GiB
    static_alloc = int(58.5 * (1024**3))
    for n_tok in (16384, 32768):
        kf_13, km_13, _ = compute_dense_layer_budget(
            52, n_tok, 6656, 19968, 4096, h200_vram, static_alloc, reserve_gib=13.0, fused_lora=True,
            supports_selective_attn_ckpt=True,
        )
        kf_95, km_95, _ = compute_dense_layer_budget(
            52, n_tok, 6656, 19968, 4096, h200_vram, static_alloc, reserve_gib=9.5, fused_lora=True,
            supports_selective_attn_ckpt=True,
        )
        assert (kf_95 + km_95) > (kf_13 + km_13)


def test_stage5_activation_offload_no_offload_tag_dedup_gu_threshold_and_zero_sync():
    reset_activation_offload_stats()

    # 1. _halo_no_offload and nn.Parameter are skipped; gu_only_min_tensor_bytes skips [N, H] and keeps [N, 2*I].
    muse_min_16k = gu_only_min_tensor_bytes(16384, 6656, 2)
    assert muse_min_16k == int(1.5 * 16384 * 6656 * 2)
    assert 16384 * 6656 * 2 < muse_min_16k < 16384 * (2 * 19968) * 2
    assert gu_only_min_tensor_bytes(64, 64, 2) == 64 * 1024 * 1024

    ctrl = AsyncPinnedOffloadController(
        device=torch.device("cpu"),
        host_budget_bytes=64 * 1024 * 1024,
        min_tensor_bytes=1024,
        allow_cpu_for_test=True,
    )
    frozen_w = torch.randn(64, 64)
    frozen_w._halo_no_offload = True
    assert not ctrl._is_eligible_tensor(frozen_w)
    assert not ctrl._is_eligible_tensor(nn.Parameter(torch.randn(64, 64)))

    # 2. Storage-ptr deduplication for aliasing views (gate = gu[:, :I], up = gu[:, I:]) + exact gradient parity.
    class _DualAliasFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gu: torch.Tensor):
            inter = gu.shape[-1] // 2
            gate = gu[:, :inter]
            up = gu[:, inter:]
            # Save two aliasing non-contiguous views into the same storage (and save gu itself too).
            ctx.save_for_backward(gate, up, gu)
            return gate * up

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            gate, up, gu = ctx.saved_tensors
            d_gate = grad_out * up
            d_up = grad_out * gate
            return torch.cat((d_gate, d_up), dim=-1) + 0.0 * gu

    torch.manual_seed(11)
    gu_ref = torch.randn(32, 128, requires_grad=True)  # 16 KiB
    gu_opt = gu_ref.detach().clone().requires_grad_(True)
    y_ref = _DualAliasFn.apply(gu_ref)
    y_ref.pow(2).sum().backward()

    reset_activation_offload_stats()
    with ctrl.offload_layer(0):
        y_opt = _DualAliasFn.apply(gu_opt)
    y_opt.register_hook(lambda g: (ctrl.trigger_initial_prefetch(), g)[1])
    y_opt.pow(2).sum().backward()

    assert torch.equal(y_ref.detach(), y_opt.detach())
    assert torch.equal(gu_ref.grad, gu_opt.grad)
    stats = get_activation_offload_stats()
    assert stats["tensors_offloaded"] == 1
    assert stats["tensors_deduped"] == 2
    assert ctrl.used_host_bytes == gu_opt.numel() * gu_opt.element_size()

    # 3. Zero .synchronize() calls anywhere in halo/models/activation_offload.py (AST check).
    src = inspect.getsource(activation_offload_mod)
    tree = ast.parse(src)
    sync_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "synchronize"
    ]
    assert sync_calls == []

    # 4. Linux cgroup RAM cap is preserved and caps MemAvailable.
    with (
        patch("halo.models.activation_offload._cgroup_available_ram_bytes", return_value=int(32 * (1024**3))),
        patch("builtins.open") as mock_open,
    ):
        mock_open.return_value.__enter__.return_value = ["MemAvailable:   268435456 kB\n"]
        avail = available_host_ram_bytes()
        assert avail == int(32 * (1024**3))
    with patch("halo.models.activation_offload.available_host_ram_bytes", return_value=int(32 * (1024**3))):
        # Below default min_avail_gib=40 GiB -> safely returns 0 to prevent container OOMKill.
        assert default_host_offload_budget_bytes() == 0



