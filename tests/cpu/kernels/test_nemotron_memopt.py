#!/usr/bin/env python
"""CPU unit tests for Wave 5A Lane 2:
- Programmatic CUDA allocator defragmentation (`halo.runtime.allocator.configure_cuda_allocator`)
- Memory-efficient Nemotron MoE FFN and shared MLP (`halo.kernels.nemotron_memopt`)
- Async offload layer budget & kill switches (`should_offload_layer`)
- High-tier Mamba direct-grad budget (`install_recompute_scopes`, `_resolve_ep_high_mamba_budget`)
"""

from __future__ import annotations

import functools
import inspect
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.balancing import _DISCARD_SLOT_BIAS, BalancingBiasCallback
from halo.distributed import fsdp as fsdp_mod
from halo.distributed.expert_parallel.families import nemotron_h as nemotron_ep_mod
from halo.distributed.expert_parallel.families.nemotron_h import _NemotronAsyncMoERoutedAndShared
from halo.distributed.expert_parallel.moe_layer.grad_sync import _scatter_reduced_buffer
from halo.env import env_pinned
from halo.kernels import moe_permute
from halo.kernels import nemotron_mamba_memopt as mm_mod
from halo.kernels import triton_launch as tl_mod
from halo.kernels.fused_linear_ce import _ce_triton_launch_cfg
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_mamba_memopt import (
    nemotron_mamba_memopt_enabled,
    resolve_mamba_memopt_mode,
    should_drop_mamba_scan,
)
from halo.kernels.nemotron_memopt import (
    _MemOptNemotronFFN,
    _MemOptNemotronFFNAndUnpermute,
    _MemOptNemotronSharedMLP,
    get_nemotron_memopt_hits,
    nemotron_memopt_ffn,
    nemotron_memopt_ffn_and_unpermute,
    nemotron_memopt_ffn_enabled,
    nemotron_memopt_shared_mlp,
    reset_nemotron_memopt_hits,
    should_offload_layer,
    should_recompute_shared_h_layer,
    should_recompute_up_layer,
)
from halo.kernels.nemotron_ssd import nemotron_gated_norm_bwd_v2_enabled, nemotron_ssd_bf16_states_enabled
from halo.models.families import nemotron_h as nemotron_h_mod
from halo.models.gradient_checkpointing import (
    enable_scoped_gradient_checkpointing,
    get_checkpoint_scope_hits,
    install_recompute_scopes,
    reset_checkpoint_scope_hits,
)
from halo.runtime import allocator as allocator_mod
from halo.runtime.allocator import configure_cuda_allocator
from halo.trainers.parallelism.ep_layers import _resolve_ep_high_gc_budget, _resolve_ep_high_mamba_budget
from tests.common.models import TINY_NEMOTRON_H_CONFIG


def _reference_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None = None) -> torch.Tensor:
    """CPU stand-in for CUDA-only ``F.grouped_mm``, enforcing matching dtypes and int32 offsets."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


class _FakeBlock(GradientCheckpointingLayer):
    def __init__(self, hidden: int, block_type: str):
        super().__init__()
        self.block_type = block_type
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 0.1 * self.proj(hidden_states)


class _FakeHybridModel(nn.Module):
    def __init__(self, block_types: list[str], hidden: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([_FakeBlock(hidden, bt) for bt in block_types])

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False
    ):
        kwargs = dict(gradient_checkpointing_kwargs or {})
        fn = functools.partial(checkpoint, **kwargs)
        for index, layer in enumerate(self.layers):
            layer.gradient_checkpointing = index % every_n_layers == 0
            layer._gradient_checkpointing_func = fn


@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 2e-2, 2e-2),
    ],
)
def test_memopt_shared_mlp_fwd_bwd_parity(dtype, atol, rtol):
    """_MemOptNemotronSharedMLP must match eager ``F.linear(F.relu(F.linear(x, up)).square(), down)`` on CPU."""
    torch.manual_seed(42)
    x_ref = torch.randn(2, 7, 16, dtype=dtype, requires_grad=True)
    up_ref = torch.randn(24, 16, dtype=dtype, requires_grad=True)
    down_ref = torch.randn(16, 24, dtype=dtype, requires_grad=True)

    x_opt = x_ref.detach().clone().requires_grad_(True)
    up_opt = up_ref.detach().clone().requires_grad_(True)
    down_opt = down_ref.detach().clone().requires_grad_(True)

    grad_out = torch.randn(2, 7, 16, dtype=dtype)

    y_ref = F.linear(F.relu(F.linear(x_ref, up_ref)).square(), down_ref)
    y_ref.backward(grad_out)

    reset_nemotron_memopt_hits()
    with env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"), env_pinned("HALO_NEMOTRON_KERNELS", "1"):
        y_opt = nemotron_memopt_shared_mlp(x_opt, up_opt, down_opt, offload=False, layer_key=3)
        y_opt.backward(grad_out)

    assert get_nemotron_memopt_hits()["shared_mlp_fwd"] == 1
    assert y_opt.dtype == dtype
    torch.testing.assert_close(y_opt, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(up_opt.grad, up_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(down_opt.grad, down_ref.grad, atol=atol, rtol=rtol)

    # Direct autograd Function invocation with offload=True on CPU cleanly stays on CPU (no CUDA offload).
    x_cpu = x_ref.detach().clone().requires_grad_(True)
    up_cpu = up_ref.detach().clone().requires_grad_(True)
    down_cpu = down_ref.detach().clone().requires_grad_(True)
    y_cpu = _MemOptNemotronSharedMLP.apply(x_cpu, up_cpu, down_cpu, True, 0)
    y_cpu.backward(grad_out)
    torch.testing.assert_close(y_cpu, y_opt, atol=0.0, rtol=0.0)
    torch.testing.assert_close(x_cpu.grad, x_opt.grad, atol=0.0, rtol=0.0)
    assert get_nemotron_memopt_hits()["shared_mlp_offload"] == 0


@pytest.mark.parametrize(
    ("param_dtype", "output_dtype", "atol", "rtol"),
    [
        (torch.float32, torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, torch.bfloat16, 2e-2, 2e-2),
        (torch.float32, torch.bfloat16, 2e-2, 2e-2),
    ],
)
def test_memopt_ffn_fwd_bwd_parity_and_dtype_restoration(monkeypatch, param_dtype, output_dtype, atol, rtol):
    """_MemOptNemotronFFN matches grouped_mm + relu2 + grouped_mm and restores input/param grad dtypes."""
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(7)

    # 3 experts receiving 4, 0, and 5 tokens (exercises empty expert span too).
    offs_i32 = torch.tensor([4, 4, 9], dtype=torch.int32)
    st_ref = torch.randn(9, 16, dtype=output_dtype, requires_grad=True)
    up_ref = torch.randn(3, 16, 24, dtype=param_dtype, requires_grad=True)
    down_ref = torch.randn(3, 24, 16, dtype=param_dtype, requires_grad=True)

    st_opt = st_ref.detach().clone().requires_grad_(True)
    up_opt = up_ref.detach().clone().requires_grad_(True)
    down_opt = down_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(9, 16, dtype=output_dtype)

    # Eager reference per expert.
    up_slices = []
    for g, (s, e) in enumerate([(0, 4), (4, 4), (4, 9)]):
        h = st_ref[s:e].to(output_dtype) @ up_ref[g].to(output_dtype)
        a = F.relu(h.float()).square().to(output_dtype)
        up_slices.append(a @ down_ref[g].to(output_dtype))
    y_ref = torch.cat(up_slices, dim=0)
    y_ref.backward(grad_out)

    reset_nemotron_memopt_hits()
    with env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"), env_pinned("HALO_NEMOTRON_KERNELS", "1"):
        y_opt = nemotron_memopt_ffn(st_opt, up_opt, down_opt, offs_i32, output_dtype, offload=True, layer_key=5)
        y_opt.backward(grad_out)

    assert get_nemotron_memopt_hits()["ffn_fwd"] == 1
    assert get_nemotron_memopt_hits()["ffn_offload"] == 0  # CPU never triggers CUDA offload
    assert y_opt.dtype == output_dtype
    assert st_opt.grad is not None and st_opt.grad.dtype == st_opt.dtype
    assert up_opt.grad is not None and up_opt.grad.dtype == up_opt.dtype
    assert down_opt.grad is not None and down_opt.grad.dtype == down_opt.dtype
    torch.testing.assert_close(y_opt, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(st_opt.grad, st_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(up_opt.grad, up_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(down_opt.grad, down_ref.grad, atol=atol, rtol=rtol)

    # Partial requires_grad: only down_proj trainable -> up stage skipped cleanly.
    st_frozen = st_ref.detach().clone()
    up_frozen = up_ref.detach().clone()
    down_only = down_ref.detach().clone().requires_grad_(True)
    y_partial = _MemOptNemotronFFN.apply(st_frozen, up_frozen, down_only, offs_i32, output_dtype, False, 0)
    y_partial.backward(grad_out)
    assert st_frozen.grad is None and up_frozen.grad is None
    assert down_only.grad is not None and down_only.grad.dtype == param_dtype
    torch.testing.assert_close(down_only.grad, down_opt.grad, atol=0.0, rtol=0.0)


def test_memopt_kill_switches_and_offload_budget(monkeypatch):
    """Verify HALO_NEMOTRON_ASYNC_OFFLOAD defaults to False, opt-in offload budget, and memopt kill switches."""
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)
    reset_nemotron_memopt_hits()

    # Multi-rank EP8 defaults to pure HBM (HALO_NEMOTRON_ASYNC_OFFLOAD defaults to False when unset).
    with (
        env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"),
        env_pinned("HALO_NEMOTRON_KERNELS", "1"),
        env_pinned("HALO_NEMOTRON_ASYNC_OFFLOAD", ""),
    ):
        assert nemotron_memopt_ffn_enabled() is True
        assert [should_offload_layer(k, 49152) for k in range(23)] == [False] * 23

    with (
        env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"),
        env_pinned("HALO_NEMOTRON_KERNELS", "1"),
        env_pinned("HALO_NEMOTRON_ASYNC_OFFLOAD", "1"),
        env_pinned("HALO_NEMOTRON_OFFLOAD_MIN_TOKENS", ""),
        env_pinned("HALO_NEMOTRON_OFFLOAD_MAX_LAYERS", ""),
    ):
        assert nemotron_memopt_ffn_enabled() is True

        # At or below default min_tokens (16384): no layer offloads.
        assert [should_offload_layer(k, 16384) for k in range(23)] == [False] * 23

        # Above 16384 (e.g. 49152): first 12 layers offload, remaining 11 stay on GPU.
        step1 = [should_offload_layer(100 + k, 49152) for k in range(23)]
        assert step1 == [True] * 12 + [False] * 11

        # Second step preserves identical layer selection.
        step2 = [should_offload_layer(100 + k, 49152) for k in range(23)]
        assert step2 == step1

        # Lowering HALO_NEMOTRON_OFFLOAD_MAX_LAYERS shrinks selection dynamically.
        with env_pinned("HALO_NEMOTRON_OFFLOAD_MAX_LAYERS", "4"):
            assert [should_offload_layer(100 + k, 49152) for k in range(23)] == [True] * 4 + [False] * 19

        with env_pinned("HALO_NEMOTRON_OFFLOAD_MAX_LAYERS", "0"):
            assert [should_offload_layer(100 + k, 49152) for k in range(23)] == [False] * 23

        # Kill switch HALO_NEMOTRON_ASYNC_OFFLOAD=0 disables offloading.
        with env_pinned("HALO_NEMOTRON_ASYNC_OFFLOAD", "0"):
            assert [should_offload_layer(100 + k, 49152) for k in range(23)] == [False] * 23

        # Kill switch HALO_NEMOTRON_MEMOPT_FFN=0 disables both memopt and offloading, keeping eager autograd working.
        with env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "0"):
            assert nemotron_memopt_ffn_enabled() is False
            assert should_offload_layer(100, 49152) is False
            reset_nemotron_memopt_hits()

            x = torch.randn(4, 8, requires_grad=True)
            up_w = torch.randn(12, 8, requires_grad=True)
            down_w = torch.randn(8, 12, requires_grad=True)
            y_s = nemotron_memopt_shared_mlp(x, up_w, down_w)
            y_s.sum().backward()
            assert x.grad is not None and up_w.grad is not None and down_w.grad is not None

            st = torch.randn(4, 8, requires_grad=True)
            up_e = torch.randn(2, 8, 12, requires_grad=True)
            down_e = torch.randn(2, 12, 8, requires_grad=True)
            offs = torch.tensor([2, 4], dtype=torch.int32)
            y_f = nemotron_memopt_ffn(st, up_e, down_e, offs, torch.float32)
            y_f.sum().backward()
            assert st.grad is not None and up_e.grad is not None and down_e.grad is not None
            assert get_nemotron_memopt_hits()["ffn_fwd"] == 0
            assert get_nemotron_memopt_hits()["shared_mlp_fwd"] == 0

        # Master kernel kill switch HALO_NEMOTRON_KERNELS=0 disables memopt too.
        with env_pinned("HALO_NEMOTRON_KERNELS", "0"):
            assert nemotron_memopt_ffn_enabled() is False
            assert should_offload_layer(100, 49152) is False


def test_configure_cuda_allocator_idempotence_overrides_and_fallbacks(monkeypatch):
    """Verify configure_cuda_allocator() idempotence, env overrides, kill switch, and graceful error handling."""
    monkeypatch.setattr(allocator_mod, "_CONFIGURED", False)

    # 1. Primary API: called once, idempotent on second call.
    primary_setter = MagicMock()
    with (
        env_pinned("HALO_CUDA_EXPANDABLE_SEGMENTS", "1"),
        env_pinned("PYTORCH_CUDA_ALLOC_CONF", ""),
        env_pinned("PYTORCH_ALLOC_CONF", ""),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch._C, "_accelerator_setAllocatorSettings", primary_setter, create=True),
    ):
        assert configure_cuda_allocator() is True
        assert configure_cuda_allocator() is True
        primary_setter.assert_called_once_with("expandable_segments:True")

    # 2. Respects existing PYTORCH_CUDA_ALLOC_CONF.
    monkeypatch.setattr(allocator_mod, "_CONFIGURED", False)
    primary_setter.reset_mock()
    with (
        env_pinned("HALO_CUDA_EXPANDABLE_SEGMENTS", "1"),
        env_pinned("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256"),
        env_pinned("PYTORCH_ALLOC_CONF", ""),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch._C, "_accelerator_setAllocatorSettings", primary_setter, create=True),
    ):
        assert configure_cuda_allocator() is False
        primary_setter.assert_not_called()

    # 3. Respects existing PYTORCH_ALLOC_CONF.
    monkeypatch.setattr(allocator_mod, "_CONFIGURED", False)
    with (
        env_pinned("HALO_CUDA_EXPANDABLE_SEGMENTS", "1"),
        env_pinned("PYTORCH_CUDA_ALLOC_CONF", ""),
        env_pinned("PYTORCH_ALLOC_CONF", "expandable_segments:False"),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch._C, "_accelerator_setAllocatorSettings", primary_setter, create=True),
    ):
        assert configure_cuda_allocator() is False
        primary_setter.assert_not_called()

    # 4. Respects HALO_CUDA_EXPANDABLE_SEGMENTS=0 kill switch.
    monkeypatch.setattr(allocator_mod, "_CONFIGURED", False)
    with (
        env_pinned("HALO_CUDA_EXPANDABLE_SEGMENTS", "0"),
        env_pinned("PYTORCH_CUDA_ALLOC_CONF", ""),
        env_pinned("PYTORCH_ALLOC_CONF", ""),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch._C, "_accelerator_setAllocatorSettings", primary_setter, create=True),
    ):
        assert configure_cuda_allocator() is False
        primary_setter.assert_not_called()

    # 5. Fallback to torch.cuda.memory._set_allocator_settings when _accelerator_setAllocatorSettings is absent.
    monkeypatch.setattr(allocator_mod, "_CONFIGURED", False)
    fallback_setter = MagicMock()
    with (
        env_pinned("HALO_CUDA_EXPANDABLE_SEGMENTS", "1"),
        env_pinned("PYTORCH_CUDA_ALLOC_CONF", ""),
        env_pinned("PYTORCH_ALLOC_CONF", ""),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch._C, "_accelerator_setAllocatorSettings", None, create=True),
        patch.object(torch.cuda.memory, "_set_allocator_settings", fallback_setter, create=True),
    ):
        assert configure_cuda_allocator() is True
        fallback_setter.assert_called_once_with("expandable_segments:True")

    # 6. RuntimeError (e.g. allocator already initialized) is caught non-fatally and does not latch _CONFIGURED.
    monkeypatch.setattr(allocator_mod, "_CONFIGURED", False)
    failing_setter = MagicMock(side_effect=RuntimeError("already initialized"))
    with (
        env_pinned("HALO_CUDA_EXPANDABLE_SEGMENTS", "1"),
        env_pinned("PYTORCH_CUDA_ALLOC_CONF", ""),
        env_pinned("PYTORCH_ALLOC_CONF", ""),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch._C, "_accelerator_setAllocatorSettings", failing_setter, create=True),
    ):
        assert configure_cuda_allocator() is False
        assert allocator_mod._CONFIGURED is False


def test_install_recompute_scopes_high_mamba_max_layers_and_reenable():
    """install_recompute_scopes(..., high_mamba_max_layers=12) selects exact first 12 Mamba layers + 29 non-heavy."""
    # Mirror Nemotron-H 52-layer composition: 23 mamba, 23 moe, 6 attention.
    block_types = []
    for i in range(23):
        block_types.append("mamba")
        block_types.append("moe")
        if i in (3, 7, 11, 15, 19, 22):
            block_types.append("attention")
    assert len(block_types) == 52

    model = _FakeHybridModel(block_types).train()
    enable_scoped_gradient_checkpointing(
        model,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        direct_max_tokens=8192,
        selective_max_tokens=16384,
        high_max_tokens=49152,
        high_max_layers=29,
        high_mamba_max_layers=12,
    )

    def _check_selection():
        mamba_high = [
            getattr(layer._gradient_checkpointing_func, "_high_max_tokens", 0)
            for layer in model.layers
            if layer.block_type == "mamba"
        ]
        non_heavy_high = [
            getattr(layer._gradient_checkpointing_func, "_high_max_tokens", 0)
            for layer in model.layers
            if layer.block_type != "mamba"
        ]
        assert mamba_high == [49152] * 12 + [0] * 11
        assert non_heavy_high == [49152] * 29

    _check_selection()

    # Re-enable (as TRL does) must preserve high_mamba_max_layers=12.
    model.gradient_checkpointing_enable({"use_reentrant": True})
    _check_selection()

    # Default high_mamba_max_layers=0 selects zero Mamba layers (full backward compatibility).
    install_recompute_scopes(
        model,
        direct_max_tokens=8192,
        selective_max_tokens=16384,
        high_max_tokens=49152,
        high_max_layers=10,
    )
    mamba_high_default = [
        getattr(layer._gradient_checkpointing_func, "_high_max_tokens", 0)
        for layer in model.layers
        if layer.block_type == "mamba"
    ]
    assert mamba_high_default == [0] * 23

    # Non-hybrid model (no Mamba layers) never enables high-tier even with high_mamba_max_layers=12.
    dense_model = _FakeHybridModel(["attention", "moe", "attention"]).train()
    dense_model.gradient_checkpointing_enable({"use_reentrant": True})
    install_recompute_scopes(
        dense_model,
        direct_max_tokens=8192,
        selective_max_tokens=16384,
        high_max_tokens=49152,
        high_max_layers=2,
        high_mamba_max_layers=12,
    )
    assert [getattr(layer._gradient_checkpointing_func, "_high_max_tokens", 0) for layer in dense_model.layers] == [
        0,
        0,
        0,
    ]


def test_ep_nemotron_memopt_min_tokens_gate():
    """EPNemotronHMoELayer only engages memopt FFN/shared MLP above HALO_NEMOTRON_MEMOPT_MIN_TOKENS (default 8192)."""
    from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer  # noqa: PLC0415

    stub = SimpleNamespace(
        _pre_dispatch_tokens=4096,
        _can_memopt_ffn=lambda: True,
    )
    should_use = EPNemotronHMoELayer._should_use_memopt_ffn

    with env_pinned("HALO_NEMOTRON_MEMOPT_MIN_TOKENS", ""):
        stub._pre_dispatch_tokens = 4096
        assert should_use(stub) is False
        stub._pre_dispatch_tokens = 8192
        assert should_use(stub) is False
        stub._pre_dispatch_tokens = 8193
        assert should_use(stub) is True
        stub._pre_dispatch_tokens = 49152
        assert should_use(stub) is True

    with env_pinned("HALO_NEMOTRON_MEMOPT_MIN_TOKENS", "0"):
        stub._pre_dispatch_tokens = 1
        assert should_use(stub) is True
        stub._pre_dispatch_tokens = 0
        assert should_use(stub) is False

    with env_pinned("HALO_NEMOTRON_MEMOPT_MIN_TOKENS", "16384"):
        stub._pre_dispatch_tokens = 16384
        assert should_use(stub) is False
        stub._pre_dispatch_tokens = 16385
        assert should_use(stub) is True

    stub._can_memopt_ffn = lambda: False
    with env_pinned("HALO_NEMOTRON_MEMOPT_MIN_TOKENS", "0"):
        stub._pre_dispatch_tokens = 49152
        assert should_use(stub) is False


def test_resolve_ep_high_budgets_h200_b200_and_kill_switches():
    """Verify H200 gets 29 non-heavy + 0 Mamba direct layers at 49k (tiered recompute_up), B200 gets 29 + 23, H100 gets 0."""
    ep8 = SimpleNamespace(ep_size=8)
    ep1 = SimpleNamespace(ep_size=1)
    zero2 = SimpleNamespace(is_pp_mode=False, fsdp_reshard_after_forward=False)
    zero3 = SimpleNamespace(is_pp_mode=False, fsdp_reshard_after_forward=True)
    pp = SimpleNamespace(is_pp_mode=True, fsdp_reshard_after_forward=False)
    h200 = SimpleNamespace(total_memory=140 * (1024**3))
    b200 = SimpleNamespace(total_memory=180 * (1024**3))
    h100 = SimpleNamespace(total_memory=80 * (1024**3))

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=h200),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_HIGH_GC_MAX_TOKENS", ""),
        env_pinned("HALO_EP_HIGH_GC_MAX_LAYERS", ""),
        env_pinned("HALO_EP_HIGH_MAMBA_MAX_LAYERS", ""),
    ):
        assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 16384) == (49152, 29)
        assert _resolve_ep_high_mamba_budget(ep8, zero2, 49152) == 23
        with env_pinned("HALO_NEMOTRON_MAMBA_MEMOPT", "0"):
            assert _resolve_ep_high_mamba_budget(ep8, zero2, 49152) == 0
        assert _resolve_ep_high_mamba_budget(ep1, zero2, 49152) == 0
        assert _resolve_ep_high_mamba_budget(ep8, zero3, 49152) == 0
        assert _resolve_ep_high_mamba_budget(ep8, pp, 49152) == 0
        assert _resolve_ep_high_mamba_budget(ep8, zero2, 0) == 0

        with env_pinned("HALO_EP_HIGH_MAMBA_MAX_LAYERS", "0"):
            assert _resolve_ep_high_mamba_budget(ep8, zero2, 49152) == 0

        with env_pinned("HALO_EP_HIGH_MAMBA_MAX_LAYERS", "6"):
            assert _resolve_ep_high_mamba_budget(ep8, zero2, 49152) == 6

        with env_pinned("HALO_EP_ADAPTIVE_GC", "0"):
            assert _resolve_ep_high_mamba_budget(ep8, zero2, 49152) == 0

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=b200),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_HIGH_GC_MAX_TOKENS", ""),
        env_pinned("HALO_EP_HIGH_GC_MAX_LAYERS", ""),
        env_pinned("HALO_EP_HIGH_MAMBA_MAX_LAYERS", ""),
    ):
        assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 24576) == (49152, 29)
        assert _resolve_ep_high_mamba_budget(ep8, zero2, 49152) == 23

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=h100),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_HIGH_MAMBA_MAX_LAYERS", ""),
    ):
        assert _resolve_ep_high_mamba_budget(ep8, zero2, 49152) == 0


def test_memopt_recompute_up_and_prealloc_shared_mlp_parity(monkeypatch):
    """Wave 5C: ``recompute_up=True`` drops ``up_out`` and matches ``recompute_up=False`` bit for bit;
    ``should_recompute_up_layer`` gates by token threshold, VRAM, and layer order; ``h_out`` prealloc matches."""
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(313)
    st0 = torch.randn(14, 16, dtype=torch.float32)
    up0 = torch.randn(3, 16, 24, dtype=torch.float32) * 0.2
    down0 = torch.randn(3, 24, 16, dtype=torch.float32) * 0.2
    offs = torch.tensor([5, 9, 14], dtype=torch.int32)
    grad_out = torch.randn(14, 16, dtype=torch.float32)

    st_a, up_a, down_a = (
        st0.clone().requires_grad_(True),
        up0.clone().requires_grad_(True),
        down0.clone().requires_grad_(True),
    )
    st_b, up_b, down_b = (
        st0.clone().requires_grad_(True),
        up0.clone().requires_grad_(True),
        down0.clone().requires_grad_(True),
    )

    reset_nemotron_memopt_hits()
    with env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"), env_pinned("HALO_NEMOTRON_KERNELS", "1"):
        y_a = nemotron_memopt_ffn(st_a, up_a, down_a, offs, torch.float32, recompute_up=False)
        y_a.backward(grad_out)

        y_b = nemotron_memopt_ffn(st_b, up_b, down_b, offs, torch.float32, recompute_up=True)
        # Verify up_out (shape [14, 24]) was NOT saved in ctx.saved_tensors.
        assert not any(t is not None and tuple(t.shape) == (14, 24) for t in y_b.grad_fn.saved_tensors)
        y_b.backward(grad_out)

    assert get_nemotron_memopt_hits()["ffn_recompute_up"] == 1
    torch.testing.assert_close(y_b, y_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(st_b.grad, st_a.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(up_b.grad, up_a.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(down_b.grad, down_a.grad, atol=0.0, rtol=0.0)

    # Pre-allocated h_out for _MemOptNemotronSharedMLP matches h_out=None bit-exact.
    x0 = torch.randn(2, 6, 16, dtype=torch.float32)
    wu0 = torch.randn(24, 16, dtype=torch.float32) * 0.2
    wd0 = torch.randn(16, 24, dtype=torch.float32) * 0.2
    go_s = torch.randn(2, 6, 16, dtype=torch.float32)

    xa, wua, wda = x0.clone().requires_grad_(True), wu0.clone().requires_grad_(True), wd0.clone().requires_grad_(True)
    xb, wub, wdb = x0.clone().requires_grad_(True), wu0.clone().requires_grad_(True), wd0.clone().requires_grad_(True)
    h_buf = torch.empty(2, 6, 24, dtype=torch.float32)
    with env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"), env_pinned("HALO_NEMOTRON_KERNELS", "1"):
        ys_a = nemotron_memopt_shared_mlp(xa, wua, wda)
        ys_a.backward(go_s)
        ys_b = nemotron_memopt_shared_mlp(xb, wub, wdb, h_out=h_buf)
        ys_b.backward(go_s)
    torch.testing.assert_close(ys_b, ys_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(xb.grad, xa.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(wub.grad, wua.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(wdb.grad, wda.grad, atol=0.0, rtol=0.0)

    # should_recompute_up_layer gates by token cap, VRAM (H100 -> 4, H200 <=32k -> 0 / >32k -> 4, B200 -> 0), and order.
    reset_nemotron_memopt_hits()
    h100 = SimpleNamespace(total_memory=80 * (1024**3))
    h200 = SimpleNamespace(total_memory=140 * (1024**3))
    b200 = SimpleNamespace(total_memory=180 * (1024**3))
    with (
        env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"),
        env_pinned("HALO_NEMOTRON_KERNELS", "1"),
        env_pinned("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_MIN_TOKENS", ""),
        env_pinned("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS", ""),
        patch("halo.kernels.nemotron_memopt.torch.cuda.is_available", return_value=True),
        patch("halo.kernels.nemotron_memopt.torch.cuda.current_device", return_value=0),
        patch("halo.kernels.nemotron_memopt.torch.cuda.get_device_properties", return_value=h100),
    ):
        assert [should_recompute_up_layer(k, 16384) for k in range(23)] == [False] * 23
        assert [should_recompute_up_layer(200 + k, 49152) for k in range(23)] == [True] * 4 + [False] * 19
        with env_pinned("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS", "5"):
            assert [should_recompute_up_layer(200 + k, 49152) for k in range(23)] == [True] * 5 + [False] * 18
        with env_pinned("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS", "0"):
            assert [should_recompute_up_layer(200 + k, 49152) for k in range(23)] == [False] * 23

    reset_nemotron_memopt_hits()
    with (
        env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"),
        env_pinned("HALO_NEMOTRON_KERNELS", "1"),
        env_pinned("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_MIN_TOKENS", ""),
        env_pinned("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS", ""),
        patch("halo.kernels.nemotron_memopt.torch.cuda.is_available", return_value=True),
        patch("halo.kernels.nemotron_memopt.torch.cuda.current_device", return_value=0),
        patch("halo.kernels.nemotron_memopt.torch.cuda.get_device_properties", return_value=h200),
    ):
        assert [should_recompute_up_layer(300 + k, 32768) for k in range(23)] == [False] * 23
        assert [should_recompute_up_layer(350 + k, 49152) for k in range(23)] == [False] * 23

    reset_nemotron_memopt_hits()
    with (
        env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"),
        env_pinned("HALO_NEMOTRON_KERNELS", "1"),
        env_pinned("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_MIN_TOKENS", ""),
        env_pinned("HALO_NEMOTRON_MEMOPT_RECOMPUTE_UP_LAYERS", ""),
        patch("halo.kernels.nemotron_memopt.torch.cuda.is_available", return_value=True),
        patch("halo.kernels.nemotron_memopt.torch.cuda.current_device", return_value=0),
        patch("halo.kernels.nemotron_memopt.torch.cuda.get_device_properties", return_value=b200),
    ):
        assert [should_recompute_up_layer(400 + k, 49152) for k in range(23)] == [False] * 23


def test_wave5d_shared_mlp_recompute_h_parity_and_budget():
    """Wave 5D: ``recompute_h=True`` on ``_MemOptNemotronSharedMLP`` drops ``h`` from saved tensors and matches
    standard memopt shared MLP bit-for-bit, with VRAM/token-gated ``should_recompute_shared_h_layer``."""
    torch.manual_seed(99)
    reset_nemotron_memopt_hits()
    x0 = torch.randn(2, 6, 16, dtype=torch.float32)
    wu0 = torch.randn(24, 16, dtype=torch.float32) * 0.2
    wd0 = torch.randn(16, 24, dtype=torch.float32) * 0.2
    go_s = torch.randn(2, 6, 16, dtype=torch.float32)

    xa, wua, wda = x0.clone().requires_grad_(True), wu0.clone().requires_grad_(True), wd0.clone().requires_grad_(True)
    xb, wub, wdb = x0.clone().requires_grad_(True), wu0.clone().requires_grad_(True), wd0.clone().requires_grad_(True)
    with env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"), env_pinned("HALO_NEMOTRON_KERNELS", "1"):
        ys_a = nemotron_memopt_shared_mlp(xa, wua, wda, recompute_h=False)
        ys_a.backward(go_s)
        ys_b = nemotron_memopt_shared_mlp(xb, wub, wdb, recompute_h=True)
        # h (shape [2, 6, 24]) must NOT be saved for backward.
        assert not any(t is not None and tuple(t.shape) == (2, 6, 24) for t in ys_b.grad_fn.saved_tensors)
        ys_b.backward(go_s)

    assert get_nemotron_memopt_hits()["shared_mlp_recompute_h"] == 1
    torch.testing.assert_close(ys_b, ys_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(xb.grad, xa.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(wub.grad, wua.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(wdb.grad, wda.grad, atol=0.0, rtol=0.0)

    reset_nemotron_memopt_hits()
    h200 = SimpleNamespace(total_memory=140 * (1024**3))
    b200 = SimpleNamespace(total_memory=180 * (1024**3))
    with (
        env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"),
        env_pinned("HALO_NEMOTRON_KERNELS", "1"),
        env_pinned("HALO_NEMOTRON_SHARED_RECOMPUTE_H_MIN_TOKENS", ""),
        env_pinned("HALO_NEMOTRON_SHARED_RECOMPUTE_H_LAYERS", ""),
        patch("halo.kernels.nemotron_memopt.torch.cuda.is_available", return_value=True),
        patch("halo.kernels.nemotron_memopt.torch.cuda.current_device", return_value=0),
        patch("halo.kernels.nemotron_memopt.torch.cuda.get_device_properties", return_value=h200),
    ):
        assert [should_recompute_shared_h_layer(k, 16384) for k in range(23)] == [False] * 23
        assert [should_recompute_shared_h_layer(400 + k, 49152) for k in range(23)] == [True] * 23
        with env_pinned("HALO_NEMOTRON_SHARED_RECOMPUTE_H_LAYERS", "10"):
            assert [should_recompute_shared_h_layer(400 + k, 49152) for k in range(23)] == [True] * 10 + [False] * 13

    reset_nemotron_memopt_hits()
    with (
        env_pinned("HALO_NEMOTRON_MEMOPT_FFN", "1"),
        env_pinned("HALO_NEMOTRON_KERNELS", "1"),
        env_pinned("HALO_NEMOTRON_SHARED_RECOMPUTE_H_MIN_TOKENS", ""),
        env_pinned("HALO_NEMOTRON_SHARED_RECOMPUTE_H_LAYERS", ""),
        patch("halo.kernels.nemotron_memopt.torch.cuda.is_available", return_value=True),
        patch("halo.kernels.nemotron_memopt.torch.cuda.current_device", return_value=0),
        patch("halo.kernels.nemotron_memopt.torch.cuda.get_device_properties", return_value=b200),
    ):
        assert [should_recompute_shared_h_layer(500 + k, 49152) for k in range(23)] == [False] * 23


def test_wave5e_memopt_ffn_and_unpermute_cpu_parity_and_allow_nonlocal_sort(monkeypatch):
    """Wave 5E: ``nemotron_memopt_ffn_and_unpermute`` drops ``expert_out`` while matching separate FFN + unpermute
    on CPU, and ``sort_routing_by_expert(..., allow_nonlocal=True)`` filters ``-1`` padding without host counts."""
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(123)
    T, H, M, E, top_k = 6, 16, 24, 3, 2
    # Include -1 non-local padding slots to exercise allow_nonlocal=True.
    experts = torch.tensor(
        [[0, -1], [1, 2], [-1, -1], [2, 0], [0, 1], [-1, 2]],
        dtype=torch.long,
    )
    raw_w = torch.sigmoid(torch.randn(T, top_k, dtype=torch.float32))
    weights0 = (2.5 * raw_w / raw_w.sum(dim=-1, keepdim=True)).contiguous()
    tokens0 = torch.randn(T, H, dtype=torch.float32) * 0.2
    up0 = torch.randn(E, H, M, dtype=torch.float32) * 0.1
    dn0 = torch.randn(E, M, H, dtype=torch.float32) * 0.1
    dy = torch.randn(T, H, dtype=torch.float32) * 0.2

    counts = tuple(int((experts == e).sum().item()) for e in range(E))
    ti_ref, sw_ref0, eid_ref, offs_ref, inv_ref = sort_routing_by_expert(experts, weights0, E, counts)
    ti_cap, sw_cap0, eid_cap, offs_cap, inv_cap = sort_routing_by_expert(
        experts, weights0, E, None, allow_nonlocal=True
    )
    assert torch.equal(ti_cap, ti_ref)
    assert torch.equal(eid_cap, eid_ref)
    assert torch.equal(offs_cap, offs_ref)
    assert torch.equal(inv_cap, inv_ref)
    torch.testing.assert_close(sw_cap0, sw_ref0, atol=0.0, rtol=0.0)

    # Compare separate nemotron_memopt_ffn + MoEWeightedUnpermute vs fused nemotron_memopt_ffn_and_unpermute.
    st_a = tokens0.index_select(0, ti_ref).detach().clone().requires_grad_(True)
    sw_a = sw_ref0.detach().clone().requires_grad_(True)
    up_a = up0.clone().requires_grad_(True)
    dn_a = dn0.clone().requires_grad_(True)
    eo_a = nemotron_memopt_ffn(st_a, up_a, dn_a, offs_ref, torch.float32)
    y_a = moe_permute.MoEWeightedUnpermute.apply(eo_a, sw_a, ti_ref, inv_ref)
    y_a.backward(dy)

    st_b = tokens0.index_select(0, ti_ref).detach().clone().requires_grad_(True)
    sw_b = sw_ref0.detach().clone().requires_grad_(True)
    up_b = up0.clone().requires_grad_(True)
    dn_b = dn0.clone().requires_grad_(True)
    reset_nemotron_memopt_hits()
    y_b = nemotron_memopt_ffn_and_unpermute(
        st_b, sw_b, up_b, dn_b, offs_ref, ti_ref, inv_ref, torch.float32, fixed_cap=False
    )
    assert y_b.grad_fn is not None and _MemOptNemotronFFNAndUnpermute.__name__ in type(y_b.grad_fn).__name__
    assert get_nemotron_memopt_hits()["ffn_unpermute_fwd"] == 1
    # Only sorted_tokens (1 tensor of shape (N, H)) is saved, NOT expert_out as well.
    assert sum(1 for t in y_b.grad_fn.saved_tensors if t is not None and tuple(t.shape) == tuple(st_b.shape)) == 1
    y_b.backward(dy)

    torch.testing.assert_close(y_b, y_a, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_b.grad, st_a.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sw_b.grad, sw_a.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(up_b.grad, up_a.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dn_b.grad, dn_a.grad, atol=1e-5, rtol=1e-5)


def test_wave5f_mamba_memopt_mode_resolution(monkeypatch):
    """Track A / Phase 9: tiered Mamba-2 memopt selects 'full' <=16k, 18 Mode-A + 5 Mode-B on >=135 GiB H200 @ 49k,
    all Mode-B on H100 @ 49k, all Mode-A on >=170 GiB B200 @ 49k, and ``should_drop_mamba_scan`` drops all 23 layers
    by default on H200 @ 49k (keep=0) while honoring ``HALO_NEMOTRON_MAMBA_KEEP_SCAN_LAYERS_49K`` and
    ``HALO_NEMOTRON_MAMBA_DROP_SCAN`` overrides."""
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_MEMOPT", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_MEMOPT_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_49K", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_DROP_SCAN", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_KEEP_SCAN_LAYERS_49K", raising=False)
    assert nemotron_mamba_memopt_enabled() is True

    dev = torch.device("cpu")
    assert resolve_mamba_memopt_mode(4096, 10, dev, vram_gib_override=140.0) == "full"
    assert resolve_mamba_memopt_mode(16384, 10, dev, vram_gib_override=140.0) == "full"
    # H200 (140 GiB) @ 49k: top 18 layers -> Mode A (recompute_conv_norm), bottom 5 -> Mode B.
    assert [resolve_mamba_memopt_mode(49152, r, dev, vram_gib_override=140.0) for r in range(23)] == (
        ["recompute_conv_norm"] * 18 + ["recompute_proj_conv_norm"] * 5
    )
    # HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_49K override tunes Mode A / Mode B split cleanly.
    with env_pinned("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS_49K", "23"):
        assert [resolve_mamba_memopt_mode(49152, r, dev, vram_gib_override=140.0) for r in range(23)] == [
            "recompute_conv_norm"
        ] * 23
    # H100 (80 GiB) @ 49k: all 23 Mode B.
    assert resolve_mamba_memopt_mode(49152, 0, dev, vram_gib_override=80.0) == "recompute_proj_conv_norm"
    # B200 (180 GiB) @ 49k: all 23 layers -> Mode A (recompute_conv_norm).
    assert resolve_mamba_memopt_mode(49152, 22, dev, vram_gib_override=180.0) == "recompute_conv_norm"
    # Env override to 5 restores Mode A on last 5 layers on H200.
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_FULL_PROJ_LAYERS", "5")
    assert resolve_mamba_memopt_mode(49152, 0, dev, vram_gib_override=140.0) == "recompute_conv_norm"
    assert resolve_mamba_memopt_mode(49152, 4, dev, vram_gib_override=140.0) == "recompute_conv_norm"
    assert resolve_mamba_memopt_mode(49152, 5, dev, vram_gib_override=140.0) == "recompute_proj_conv_norm"

    # should_drop_mamba_scan (rank_from_top=None backward compatibility): False in full or <=32k or B200; True on H200 >32k.
    assert should_drop_mamba_scan(49152, "full", dev, vram_gib_override=140.0) is False
    assert should_drop_mamba_scan(32768, "recompute_conv_norm", dev, vram_gib_override=140.0) is False
    assert should_drop_mamba_scan(49152, "recompute_conv_norm", dev, vram_gib_override=180.0) is False
    assert should_drop_mamba_scan(49152, "recompute_conv_norm", dev, vram_gib_override=140.0) is True
    assert should_drop_mamba_scan(49152, "recompute_proj_conv_norm", dev, vram_gib_override=140.0) is True

    # On 140 GiB H200 @ 49k with rank_from_top: default keep_scan_layers=0 drops all 23 layers.
    assert [
        should_drop_mamba_scan(49152, "recompute_conv_norm", dev, rank_from_top=r, vram_gib_override=140.0)
        for r in range(23)
    ] == [True] * 23

    # On <135 GiB H100 @ 49k: 0 keep layers (drops all 23).
    assert [
        should_drop_mamba_scan(49152, "recompute_proj_conv_norm", dev, rank_from_top=r, vram_gib_override=80.0)
        for r in range(23)
    ] == [True] * 23

    # HALO_NEMOTRON_MAMBA_KEEP_SCAN_LAYERS_49K tunes the keep count on >=135 GiB GPUs.
    with env_pinned("HALO_NEMOTRON_MAMBA_KEEP_SCAN_LAYERS_49K", "4"):
        assert [
            should_drop_mamba_scan(49152, "recompute_conv_norm", dev, rank_from_top=r, vram_gib_override=140.0)
            for r in range(23)
        ] == [False] * 4 + [True] * 19

    # Explicit HALO_NEMOTRON_MAMBA_DROP_SCAN override applies globally regardless of rank_from_top.
    with env_pinned("HALO_NEMOTRON_MAMBA_DROP_SCAN", "1"):
        assert should_drop_mamba_scan(49152, "recompute_conv_norm", dev, rank_from_top=0, vram_gib_override=140.0) is True
        assert should_drop_mamba_scan(49152, "recompute_conv_norm", dev, rank_from_top=0, vram_gib_override=180.0) is True
    with env_pinned("HALO_NEMOTRON_MAMBA_DROP_SCAN", "0"):
        assert (
            should_drop_mamba_scan(49152, "recompute_conv_norm", dev, rank_from_top=22, vram_gib_override=140.0) is False
        )
        assert (
            should_drop_mamba_scan(49152, "recompute_proj_conv_norm", dev, rank_from_top=22, vram_gib_override=80.0)
            is False
        )


def test_phase9_mamba_drop_scan_parity(monkeypatch):
    """Phase 9: Mamba ``drop_scan=True`` (Mode A-slim & Mode B-slim) matches ``drop_scan=False`` bit-for-bit on CPU
    for both ``_FusedMemOptMamba2`` and ``_FusedAddRMSNormMemOptMamba2`` with zero duplicate SSD state recomputes."""
    B, S, H = 2, 8, 8
    heads, head_dim, groups, state_size = 2, 4, 1, 4
    d_inner = heads * head_dim
    gn = groups * state_size
    conv_dim = d_inner + 2 * gn
    proj_dim = d_inner + conv_dim + heads
    group_size = d_inner // groups
    eps = 1e-5

    # Minimal differentiable CPU mocks for conv1d, ssd, and norm_gated so we test drop_scan control flow end-to-end.
    def _mock_conv_fwd(x_cl, w_2d, b, _seq, _init, _final, _silu):
        # Depthwise 1x1-style linear + bias over last dim: [B, C, S]
        y = x_cl * w_2d[:, 0].view(1, -1, 1)
        if b is not None:
            y = y + b.view(1, -1, 1)
        return y

    def _mock_conv_bwd(x_cl, w_2d, b, dy_cl, _seq, _init, _dfinal, dx_buf, _return_init, _silu):
        dx = dy_cl * w_2d[:, 0].view(1, -1, 1)
        dx_buf.copy_(dx)
        dw = (dy_cl * x_cl).sum(dim=(0, 2)).unsqueeze(1)
        db = dy_cl.sum(dim=(0, 2)) if b is not None else None
        return dx_buf, dw, db, None

    ssd_fwd_calls: list[int] = []
    ssd_bwd_saved_flags: list[bool] = []

    def _mock_ssd_fwd(h, dt, a_log, b_t, c_t, d_p, dt_bias, *_args, **_kwargs):
        ssd_fwd_calls.append(1)
        scale = (dt.unsqueeze(-1) + a_log.view(1, 1, heads, 1) * 0.1 + d_p.view(1, 1, heads, 1))
        bc_s = (b_t * c_t).sum(dim=-1, keepdim=True).expand(B, S, heads, 1)
        out = h * (scale + bc_s)
        dummy_state = out.detach() * 0.5
        return out, None, dt.detach(), a_log.detach(), dummy_state, bc_s.detach()

    def _mock_ssd_bwd(
        h, dt, a_log, b_t, c_t, d_p, dt_bias, _init, _seq, dout, _dfs, dx_out, dB_out, dC_out, **kwargs
    ):
        ssd_bwd_saved_flags.append(bool(kwargs.get("has_saved_states", False)))
        scale = (dt.unsqueeze(-1) + a_log.view(1, 1, heads, 1) * 0.1 + d_p.view(1, 1, heads, 1))
        bc_s = (b_t * c_t).sum(dim=-1, keepdim=True).expand(B, S, heads, 1)
        dx_out.copy_(dout * (scale + bc_s))
        d_scale = (dout * h).sum(dim=-1)
        d_bc = d_scale.sum(dim=-1, keepdim=True).unsqueeze(-1)
        dB_out.copy_(d_bc * c_t)
        dC_out.copy_(d_bc * b_t)
        d_alog = (d_scale * 0.1).sum(dim=(0, 1))
        d_d = d_scale.sum(dim=(0, 1))
        d_dt_b = d_scale.sum(dim=(0, 1)) if dt_bias is not None else None
        return d_scale, d_alog, d_d, d_dt_b, None

    def _mock_norm_fwd(scan_3d, gate, nw, out, rstd, _gs, _eps, store_rstd=True):
        u = scan_3d * torch.nn.functional.silu(gate) if gate is not None else scan_3d
        r = torch.rsqrt(u.float().pow(2).mean(dim=-1, keepdim=True) + _eps)
        out.copy_((u.float() * r * nw.float()).to(out.dtype))
        if store_rstd and rstd is not None:
            rstd.copy_(r.reshape(B * S, groups))

    def _mock_norm_bwd(scan_3d, nw, gate, rstd, dy, orig_shape, _gs, _cf, dg_out=None):
        with torch.enable_grad():
            s_req = scan_3d.detach().requires_grad_(True)
            w_req = nw.detach().requires_grad_(True)
            g_req = gate.detach().requires_grad_(True)
            u = s_req * torch.nn.functional.silu(g_req)
            r = torch.rsqrt(u.float().pow(2).mean(dim=-1, keepdim=True) + eps)
            y = (u.float() * r * w_req.float()).to(scan_3d.dtype)
            ds, dw, dg = torch.autograd.grad(y, (s_req, w_req, g_req), dy)
        if dg_out is not None:
            dg_out.copy_(dg)
        return ds, dw, dg_out

    monkeypatch.setattr(mm_mod, "_get_causal_conv1d_funcs", lambda: (_mock_conv_fwd, _mock_conv_bwd))
    monkeypatch.setattr(mm_mod, "_ssd_forward_core", _mock_ssd_fwd)
    monkeypatch.setattr(mm_mod, "_ssd_backward_core", _mock_ssd_bwd)
    monkeypatch.setattr(mm_mod, "launch_norm_gated_fwd", _mock_norm_fwd)
    monkeypatch.setattr(mm_mod, "_norm_gated_backward_core", _mock_norm_bwd)
    monkeypatch.setattr(mm_mod, "_read_ssd_forward_flags", lambda *_a: (True, False, False))

    torch.manual_seed(1234)
    x0 = torch.randn(B, S, H)
    w_in0 = torch.randn(proj_dim, H) * 0.2
    conv_w0 = torch.randn(conv_dim, 1, 1) * 0.2
    conv_b0 = torch.randn(conv_dim) * 0.1
    a_log0 = torch.randn(heads) * 0.1
    d_p0 = torch.randn(heads) * 0.1
    dt_b0 = torch.randn(heads) * 0.1
    norm_w0 = torch.randn(d_inner) * 0.2
    w_out0 = torch.randn(H, d_inner) * 0.2
    dy0 = torch.randn(B, S, H)

    for mode in ("recompute_conv_norm", "recompute_proj_conv_norm"):
        results = {}
        for drop_flag in ("0", "1"):
            ssd_fwd_calls.clear()
            ssd_bwd_saved_flags.clear()
            mm_mod.reset_nemotron_mamba_memopt_hits()
            tensors = [t.clone().requires_grad_(True) for t in (x0, w_in0, conv_w0, conv_b0, a_log0, d_p0, dt_b0, norm_w0, w_out0)]
            with env_pinned("HALO_NEMOTRON_MAMBA_DROP_SCAN", drop_flag):
                y = mm_mod._FusedMemOptMamba2.apply(
                    *tensors,
                    None,
                    heads,
                    head_dim,
                    groups,
                    state_size,
                    group_size,
                    eps,
                    (0.0, float("inf")),
                    mode,
                )
                y.backward(dy0)
            results[drop_flag] = (y.detach(), [t.grad.detach() for t in tensors])
            assert mm_mod.get_nemotron_mamba_memopt_hits()["drop_scan"] == (1 if drop_flag == "1" else 0)
            assert ssd_bwd_saved_flags == [drop_flag == "1"]
            assert len(ssd_fwd_calls) == (2 if drop_flag == "1" else 1)

        torch.testing.assert_close(results["1"][0], results["0"][0], atol=0.0, rtol=0.0)
        for idx, (g1, g0) in enumerate(zip(results["1"][1], results["0"][1], strict=True)):
            torch.testing.assert_close(g1, g0, atol=1e-5, rtol=1e-5, msg=f"drop_scan mismatch mode={mode} grad[{idx}]")


def test_wave5f1_triton_fast_launch_cache_and_const_stripping(monkeypatch):
    """Wave 5F.1: ``fast_launch`` caches compiled handles, strips Triton ``== 1`` constants, and respects kill switch."""
    tl_mod.clear_triton_fast_launch_cache()
    tl_mod.reset_triton_fast_launch_hits()

    assert tl_mod.int_spec_key(1) == 1
    assert tl_mod.int_spec_key(16) == 16
    assert tl_mod.int_spec_key(17) == 0
    assert tl_mod.int_spec_mask((1, 16, 7)) == (1 | (2 << 2) | (0 << 4))

    t0 = torch.empty(16, dtype=torch.float32)
    mask = tl_mod.tensor_spec_mask((t0,))
    assert mask in (0, 1)

    run_calls: list[tuple] = []
    compile_calls: list[tuple] = []

    class _FakeCompiled:
        def __init__(self, constants: dict, signature: dict | None = None):
            self.function = "fn_handle"
            self.packed_metadata = "packed_meta"
            self.src = SimpleNamespace(constants=constants, signature=signature)

        def _run(self, *args):
            run_calls.append(args)
            return "ran"

    class _FakeJIT:
        def __init__(self, constants: dict, signature: dict | None = None):
            self._constants = constants
            self._signature = signature
            self.params = [
                SimpleNamespace(name="x_ptr", do_not_specialize=False),
                SimpleNamespace(name="stride_seq_t", do_not_specialize=False),
                SimpleNamespace(name="T", do_not_specialize=True),
            ]

        def __getitem__(self, grid):
            def _launcher(*args, **kwargs):
                compile_calls.append((grid, args, kwargs))
                return _FakeCompiled(self._constants, self._signature)

            return _launcher

    monkeypatch.setattr(tl_mod, "_GET_RAW_STREAM", lambda dev_idx: 12345 + dev_idx)
    monkeypatch.delenv("HALO_TRITON_FAST_LAUNCH", raising=False)

    # Case 1: first call compiles & caches; second call with matching specialization key hits _run with all runtime_args.
    jit_const = _FakeJIT(constants={(1,): 1, (3,): 64})
    res1 = tl_mod.fast_launch(jit_const, ("k1", tl_mod.int_spec_mask((1,))), (4, 2), (t0, 1, 1), {"BLOCK": 64}, dev_idx=0)
    assert res1 is not None
    assert len(compile_calls) == 1 and len(run_calls) == 0
    assert tl_mod.get_triton_fast_launch_stats()["misses"] == 1
    assert tl_mod.get_triton_fast_launch_stats()["hits"] == 0

    res2 = tl_mod.fast_launch(jit_const, ("k1", tl_mod.int_spec_mask((1,))), (8, 2), (t0, 1, 99), {"BLOCK": 64}, dev_idx=0)
    assert res2 == "ran"
    assert len(compile_calls) == 1 and len(run_calls) == 1
    assert tl_mod.get_triton_fast_launch_hits() == 1
    # Triton 3.6's C launcher parses all non-constexpr runtime_args in Python, including == 1 specialized ints.
    assert run_calls[0][:9] == (8, 2, 1, 12345, "fn_handle", "packed_meta", None, None, None)
    assert run_calls[0][9:] == (t0, 1, 99)

    # Case 1b: different int_spec_mask (16 vs 1) compiles a distinct cached specialization entry.
    tl_mod.fast_launch(jit_const, ("k1", tl_mod.int_spec_mask((16,))), (4, 1), (t0, 16, 7), {"BLOCK": 64}, dev_idx=0)
    tl_mod.fast_launch(jit_const, ("k1", tl_mod.int_spec_mask((16,))), (4, 1), (t0, 16, 13), {"BLOCK": 64}, dev_idx=0)
    assert len(compile_calls) == 2 and len(run_calls) == 2
    assert run_calls[-1][9:] == (t0, 16, 13)

    # Case 2: kill switch HALO_TRITON_FAST_LAUNCH=0 bypasses cache.
    with env_pinned("HALO_TRITON_FAST_LAUNCH", "0"):
        tl_mod.fast_launch(jit_const, ("k1", tl_mod.int_spec_mask((1,))), (4, 2), (t0, 1, 1), {"BLOCK": 64}, dev_idx=0)
    assert len(compile_calls) == 3 and len(run_calls) == 2
    tl_mod.clear_triton_fast_launch_cache()


def test_wave5f1_fsdp_later_pre_forward_fast_check(monkeypatch):
    """Wave 5F.1: ``later_pre_forward`` skips ``_apply_to_tensors`` when inputs already match ``param_dtype``."""

    class _DummyGroup:
        def __init__(self):
            self.is_unsharded = True
            self.unshard_calls = 0

        def unshard(self):
            self.unshard_calls += 1

        def wait_for_unshard(self):
            pass

    class _DummyHandle:
        def remove(self):
            pass

    class _DummyMod(nn.Module):
        def __init__(self, state):
            super().__init__()
            self._state = state

        def _get_fsdp_state(self):
            return self._state

    group = _DummyGroup()
    state = SimpleNamespace(
        _fsdp_param_group=group,
        _pre_forward_hook_handle=_DummyHandle(),
        _mp_policy=SimpleNamespace(cast_forward_inputs=True, param_dtype=torch.bfloat16),
        _training_state=TrainingState.FORWARD,
        _pre_forward=lambda m, a, k: (a, k),
        _post_forward=lambda m, a, o: o,
    )
    first, second = _DummyMod(state), _DummyMod(state)
    fsdp_mod._install_unit_hooks([first, second])
    later_hook = next(iter(second._forward_pre_hooks.values()))

    apply_calls = 0
    orig_apply = fsdp_mod._apply_to_tensors

    def _counting_apply(fn, container):
        nonlocal apply_calls
        apply_calls += 1
        return orig_apply(fn, container)

    monkeypatch.setattr(fsdp_mod, "_apply_to_tensors", _counting_apply)

    # Matching BF16 + int64 + None + bool -> skips _apply_to_tensors completely.
    bf16_x = torch.randn(2, 4, dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.long)
    out_a, out_k = later_hook(
        second,
        (bf16_x,),
        {"attention_mask": None, "position_ids": pos, "use_cache": False, "_halo_prev_residual": bf16_x},
    )
    assert apply_calls == 0
    assert out_a[0].dtype == torch.bfloat16

    # Float32 tensor -> triggers _apply_to_tensors and casts to BF16.
    fp32_x = torch.randn(2, 4, dtype=torch.float32)
    out_a2, _ = later_hook(second, (fp32_x,), {"attention_mask": None})
    assert apply_calls == 2
    assert out_a2[0].dtype == torch.bfloat16

    # Nested container -> falls back to _apply_to_tensors and casts inner float32 tensor.
    out_a3, out_k3 = later_hook(second, (bf16_x,), {"nested": [fp32_x]})
    assert apply_calls == 4
    assert out_k3["nested"][0].dtype == torch.bfloat16


@pytest.mark.parametrize("exclude_last_slot", [False, True])
def test_wave5f1_balancing_callback_vectorized_parity(exclude_last_slot):
    """Wave 5F.1: vectorized ``BalancingBiasCallback`` matches scalar bias updates, live ``_run_counts``, and resume."""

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

    width = 9 if exclude_last_slot else 8
    model = _FakeModel(4, width)
    cb = BalancingBiasCallback(update_rate=1e-2, exclude_last_slot=exclude_last_slot, log_every_n_steps=1)
    cb.on_train_begin(None, SimpleNamespace(global_step=0), None, model=model)

    torch.manual_seed(99)
    step1_counts = [torch.randint(0, 50, (width,), dtype=torch.float32) for _ in range(4)]
    step2_counts = [torch.randint(0, 50, (width,), dtype=torch.float32) for _ in range(4)]

    expected_biases = [torch.zeros(width, dtype=torch.float32) for _ in range(4)]
    for step_idx, sc in enumerate((step1_counts, step2_counts), start=1):
        for r, c in zip(model.routers, sc, strict=True):
            r.expert_load_counter = c.clone()
        cb.on_step_end(None, SimpleNamespace(global_step=step_idx), None, model=model)
        for idx, c in enumerate(sc):
            real = c[:-1] if exclude_last_slot else c
            upd = 1e-2 * torch.sign(real.mean() - real)
            if exclude_last_slot:
                expected_biases[idx][:-1].add_(upd)
                expected_biases[idx][-1] = _DISCARD_SLOT_BIAS
            else:
                expected_biases[idx].add_(upd)
            torch.testing.assert_close(model.routers[idx].balancing_biases, expected_biases[idx], atol=0.0, rtol=0.0)
            assert float(model.routers[idx].expert_load_counter.sum()) == 0.0

    # Live _run_counts views stay exact int64 totals across steps.
    expected_totals = [(c1 + c2).round().to(torch.int64).tolist() for c1, c2 in zip(step1_counts, step2_counts, strict=True)]
    assert [t.tolist() for t in cb._run_counts] == expected_totals
    assert all(t.dtype == torch.int64 for t in cb._run_counts)
    rec = cb.run_counts_record(2, token_replicas=1)
    assert rec is not None and rec["counts"] == expected_totals

    # restore_run_counts resets _run_counts_tensor cleanly.
    cb.restore_run_counts(rec)
    assert cb._run_counts_tensor is None
    assert cb._run_counts == []


def test_wave5f11_real_nemotron_model_fused_mamba_memopt_and_direct_gc(monkeypatch, caplog):
    """Wave 5F.1.1: real NemotronHForCausalLM strips num_items_in_batch, enters fused Add+RMSNorm+MemOptMamba2
    on both linear_attention layers, and executes direct fast-call without double-counting _GC_HITS."""
    nemotron_h_mod.apply_nemotron_h_patches()
    torch.manual_seed(2026)

    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "num_hidden_layers": 4,
            "layers_block_type": ["mamba", "full_attention", "moe", "mamba"],
            "attn_implementation": "sdpa",
        }
    )
    model = NemotronHForCausalLM(cfg).train()
    enable_scoped_gradient_checkpointing(
        model,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        direct_max_tokens=4096,
    )

    mamba_layers = [blk for blk in model.model.layers if blk.block_type == "linear_attention"]
    assert len(mamba_layers) == 2

    # Real NemotronHMamba2Mixer must pass can_use_nemotron_mamba_memopt when causal_conv1d is available.
    with patch.object(mm_mod, "_get_causal_conv1d_funcs", return_value=(object(), object())):
        for blk in mamba_layers:
            assert mm_mod.can_use_nemotron_mamba_memopt(blk.mixer) is True

    # Spy on nemotron_add_rmsnorm_mamba_memopt_forward with a faithful CPU equivalent so backward runs too.
    fused_calls: list[dict] = []
    seen_layer_kwargs: list[dict] = []
    orig_attn_fwd = model.model.layers[1].mixer.forward

    def _spy_attn_fwd(*args, **kwargs):
        seen_layer_kwargs.append(dict(kwargs))
        return orig_attn_fwd(*args, **kwargs)

    def _spy_fused_mamba(mixer, prev_residual, hidden_states, norm_w, norm_eps, *, seq_idx=None, mode=None):
        fused_calls.append({"mixer": mixer, "has_prev_res": prev_residual is not None, "seq_idx": seq_idx})
        residual = hidden_states if prev_residual is None else prev_residual + hidden_states
        x_f = residual.float()
        x_norm = (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + norm_eps) * norm_w.float()).to(residual.dtype)
        delta = mixer(x_norm)
        return residual, delta

    ids = torch.randint(4, cfg.vocab_size, (2, 16))
    ones = torch.ones_like(ids)
    monkeypatch.setattr(nemotron_h_mod, "_LOGGED_MAMBA_MEMOPT_HIT", False)
    monkeypatch.setattr(nemotron_h_mod, "_LOGGED_MAMBA_MEMOPT_MISS", False)
    reset_checkpoint_scope_hits()

    with (
        caplog.at_level(logging.INFO, logger=nemotron_h_mod.logger.name),
        patch.object(mm_mod, "_get_causal_conv1d_funcs", return_value=(object(), object())),
        patch.object(nemotron_h_mod, "_is_fused_residual_eligible_tensor", return_value=True),
        patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True),
        patch.object(nemotron_h_mod, "_can_use_mamba_zero_cat", return_value=True),
        patch.object(nemotron_h_mod, "nemotron_add_rmsnorm_mamba_memopt_forward", side_effect=_spy_fused_mamba),
        patch.object(model.model.layers[1].mixer, "forward", side_effect=_spy_attn_fwd),
    ):
        out = model(
            input_ids=ids,
            attention_mask=ones,
            labels=ids,
            use_cache=False,
            num_items_in_batch=torch.tensor(32),
        )
        out.loss.backward()

    # 1. num_items_in_batch stripped from layer_kwargs.
    assert len(seen_layer_kwargs) == 1
    assert "num_items_in_batch" not in seen_layer_kwargs[0]
    assert "use_return_dict" not in seen_layer_kwargs[0]

    # 2. Both linear_attention layers entered nemotron_add_rmsnorm_mamba_memopt_forward (Layer 0 has_prev_res=False, Layer 3 True).
    assert len(fused_calls) == 2
    assert fused_calls[0]["mixer"] is mamba_layers[0].mixer and fused_calls[0]["has_prev_res"] is False
    assert fused_calls[1]["mixer"] is mamba_layers[1].mixer and fused_calls[1]["has_prev_res"] is True

    # 3. Direct fast-call bypassed forward_with_checkpointing and counted _GC_HITS["direct_hits"] == 4 (NOT 8!).
    hits = get_checkpoint_scope_hits()
    assert hits["direct_hits"] == 4, f"expected exact 4 direct_hits (1 per layer), got {hits}"
    assert hits["checkpoint_hits"] == 0
    assert all(blk.gradient_checkpointing is True for blk in model.model.layers)
    assert model.model.embeddings.weight.grad is not None
    assert mamba_layers[0].mixer.in_proj.weight.grad is not None

    # 4. One-time hit telemetry fired on rank 0 without miss warning.
    assert any("NemotronH fused Add+RMSNorm+MemOptMamba2 active" in rec.message for rec in caplog.records)
    assert not any("NemotronH fused Add+RMSNorm+MemOptMamba2 bypassed" in rec.message for rec in caplog.records)

    # 5. Miss telemetry fires once with failed gate name when fused flag is disabled.
    caplog.clear()
    monkeypatch.setattr(nemotron_h_mod, "_LOGGED_MAMBA_MEMOPT_MISS", False)
    with (
        caplog.at_level(logging.WARNING, logger=nemotron_h_mod.logger.name),
        env_pinned("HALO_NEMOTRON_FUSED_ADD_RMSNORM_MAMBA", "0"),
        patch.object(mm_mod, "_get_causal_conv1d_funcs", return_value=(object(), object())),
        patch.object(nemotron_h_mod, "_is_fused_residual_eligible_tensor", return_value=True),
        patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True),
        patch.object(nemotron_h_mod, "_can_use_mamba_zero_cat", return_value=True),
    ):
        model(input_ids=ids, attention_mask=ones, use_cache=False)
    miss_logs = [rec.message for rec in caplog.records if "NemotronH fused Add+RMSNorm+MemOptMamba2 bypassed" in rec.message]
    assert len(miss_logs) == 1
    assert "fused_flag" in miss_logs[0]


def test_wave5f2_ssd_bf16_states_and_gated_norm_v2_flags():
    """Wave 5F.2: verify BF16 SSD states and V2 gated norm default True with clean kill switches."""
    with (
        env_pinned("HALO_NEMOTRON_KERNELS", ""),
        env_pinned("HALO_NEMOTRON_SSD_BF16_STATES", ""),
        env_pinned("HALO_NEMOTRON_GATED_NORM_BWD_V2", ""),
        env_pinned("HALO_NEMOTRON_GATED_NORM", ""),
    ):
        assert nemotron_ssd_bf16_states_enabled() is True
        assert nemotron_gated_norm_bwd_v2_enabled() is True

    with env_pinned("HALO_NEMOTRON_SSD_BF16_STATES", "0"):
        assert nemotron_ssd_bf16_states_enabled() is False
    with env_pinned("HALO_NEMOTRON_GATED_NORM_BWD_V2", "0"):
        assert nemotron_gated_norm_bwd_v2_enabled() is False
    with env_pinned("HALO_NEMOTRON_KERNELS", "0"):
        assert nemotron_ssd_bf16_states_enabled() is False
        assert nemotron_gated_norm_bwd_v2_enabled() is False


def test_wave5f3_defaults_and_cpu_helpers():
    """Wave 5F.3: verify defer_dw_up defaults False, sorted_inv_map CPU parity, FLCE 16-warp cfg, and direct scatter."""
    bwd_src = inspect.getsource(_NemotronAsyncMoERoutedAndShared.backward)
    assert 'env_flag("HALO_NEMOTRON_ASYNC_MOE_DEFER_DW_UP", False)' in bwd_src

    assert _ce_triton_launch_cfg(131072) == (4096, 16)
    assert _ce_triton_launch_cfg(4096) == (4096, 8)
    assert _ce_triton_launch_cfg(512) == (512, 4)

    # CPU gather_reduce_rows accepts sorted_inv_map kwarg and matches unsorted exactly.
    src = torch.randn(5, 16)
    w = torch.rand(5)
    inv_map = torch.tensor([[0, 2, 5], [1, 5, 5], [5, 5, 5]], dtype=torch.long)
    out_unsorted = gather_reduce_rows(src, inv_map, w, sorted_inv_map=False)
    out_sorted = gather_reduce_rows(src, inv_map, w, sorted_inv_map=True)
    torch.testing.assert_close(out_sorted, out_unsorted, atol=0.0, rtol=0.0)

    # Direct FP32 -> BF16 scatter in _scatter_reduced_buffer matches tensor.to(bf16) bit-exact.
    p1 = torch.nn.Parameter(torch.empty(4, 8, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.empty(3, 8, dtype=torch.bfloat16))
    p1.grad = torch.zeros_like(p1)
    p2.grad = torch.zeros_like(p2)
    flat = torch.randn(p1.numel() + p2.numel(), dtype=torch.float32)
    _scatter_reduced_buffer(None, flat.clone(), [p1, p2], divisor=1)
    torch.testing.assert_close(p1.grad, flat[: p1.numel()].view_as(p1).to(torch.bfloat16), atol=0.0, rtol=0.0)
    torch.testing.assert_close(p2.grad, flat[p1.numel() :].view_as(p2).to(torch.bfloat16), atol=0.0, rtol=0.0)


def test_track_a_defer_wgrad_49k_window1_cadence_and_parity(monkeypatch):
    """Deferred expert wgrad defaults (max_tokens=16384, max_layers_large=15, window_layers_large=3), opt-in
    49k window_layers=1 override, and exact gradient parity vs ``HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD=0``."""
    for var in (
        "HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD",
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS",
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS",
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS_SMALL",
        "HALO_NEMOTRON_DEFER_WGRAD_MAX_LAYERS_LARGE",
        "HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW",
        "HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_SMALL",
        "HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_MID",
        "HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_LARGE",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Defaults: max_tokens=16384; when raised to 65536, max_layers_large=15 and window_layers_large=3.
    nemotron_ep_mod.reset_nemotron_deferred_wgrad_hits()
    dp_calls: list[int] = []
    monkeypatch.setattr(nemotron_ep_mod, "launch_pending_dp_average_grads", lambda: dp_calls.append(1))

    lks = [5000 + i for i in range(23)]
    for i, lk in enumerate(lks):
        assert nemotron_ep_mod._register_defer_wgrad_layer_forward(lk) == i

    assert [nemotron_ep_mod._should_defer_wgrad_layer(lk, 16384) for lk in reversed(lks)] == [True] * 23
    assert nemotron_ep_mod._should_defer_wgrad_layer(lks[0], 16385) is False
    assert nemotron_ep_mod._should_defer_wgrad_layer(lks[0], 49152) is False

    with env_pinned("HALO_NEMOTRON_DEFER_WGRAD_MAX_TOKENS", "65536"):
        assert [nemotron_ep_mod._should_defer_wgrad_layer(lk, 49152) for lk in reversed(lks)] == (
            [False] * 8 + [True] * 15
        )
        assert nemotron_ep_mod._should_defer_wgrad_layer(lks[0], 65536) is True
        assert nemotron_ep_mod._should_defer_wgrad_layer(lks[0], 65537) is False

    offs1 = torch.tensor([1], dtype=torch.int32)
    flushed_ranks_w3: list[int] = []
    for rank in reversed(range(23)):
        w_l = torch.nn.Parameter(torch.randn(1, 2, 2))
        nemotron_ep_mod._enqueue_deferred_wgrad(
            w_l,
            torch.ones((1, 2), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.float32),
            offs1,
            torch.float32,
            kind="down",
        )
        n_flushed = nemotron_ep_mod._maybe_flush_deferred_wgrad_window(layer_key=lks[rank], n_tokens=49152)
        if n_flushed > 0:
            flushed_ranks_w3.append(rank)
    assert flushed_ranks_w3 == [21, 18, 15, 12, 9, 6, 3]
    assert dp_calls == [], "mid-backward window flush must never launch DP collectives"
    assert nemotron_ep_mod.get_nemotron_deferred_wgrad_hits()["window_flushes"] == 7
    # Remaining 3 layers (ranks 2, 1, 0) stay queued until end-of-backward flush.
    assert nemotron_ep_mod.flush_deferred_expert_wgrads() == 3
    assert dp_calls == [1]
    assert nemotron_ep_mod._DEFERRED_WGRAD_QUEUED_BYTES == 0

    # Explicit window_layers_large=1 flushes every rank >= 1 immediately and holds rank 0 to end-of-backward.
    dp_calls.clear()
    flushed_ranks: list[int] = []
    with env_pinned("HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW_LARGE", "1"):
        for rank in reversed(range(23)):
            w_l = torch.nn.Parameter(torch.randn(1, 2, 2))
            nemotron_ep_mod._enqueue_deferred_wgrad(
                w_l,
                torch.ones((1, 2), dtype=torch.float32),
                torch.ones((1, 2), dtype=torch.float32),
                offs1,
                torch.float32,
                kind="down",
            )
            n_flushed = nemotron_ep_mod._maybe_flush_deferred_wgrad_window(layer_key=lks[rank], n_tokens=49152)
            if n_flushed > 0:
                assert n_flushed == 1
                flushed_ranks.append(rank)
    assert flushed_ranks == list(reversed(range(1, 23)))
    assert dp_calls == [], "mid-backward window flush must never launch DP collectives"
    assert nemotron_ep_mod.get_nemotron_deferred_wgrad_hits()["window_flushes"] == 29
    assert nemotron_ep_mod.flush_deferred_expert_wgrads() == 1
    assert dp_calls == [1]
    assert nemotron_ep_mod._DEFERRED_WGRAD_QUEUED_BYTES == 0

    # 2. End-to-end exact gradient parity: window_layers=1 deferred wgrad vs HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD=0.
    class _NoopEvt:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def current_stream_wait(self, release_handle: bool = False):
            pass

    class _SimpleCPUBackend:
        _is_legacy_v1 = False
        supports_async_overlap = True
        accepts_row_strided = False

        def __init__(self, num_local: int):
            self.num_local = num_local

        def dispatch_forward_async(self, x, topk_idx, topk_weights):
            counts = tuple(int((topk_idx == e).sum().item()) for e in range(self.num_local))
            return x.clone(), topk_idx.clone(), topk_weights.clone(), {"n": x.shape[0]}, counts, _NoopEvt()

        def combine_forward_async(self, x, topk_weights, handle):
            return x.clone(), _NoopEvt()

        def combine_backward_async(self, grad_out, handle):
            return grad_out.clone(), _NoopEvt()

        def dispatch_backward_async(self, grad_x, grad_w, handle):
            return grad_x.clone(), (grad_w.clone() if grad_w is not None else None), _NoopEvt()

    torch.manual_seed(2027)
    n_layers, num_local, n_tok, h_dim, m_dim, top_k = 3, 2, 8, 8, 12, 2
    x_init = torch.randn(n_tok, h_dim, dtype=torch.float32)
    grad_out = torch.randn(n_tok, h_dim, dtype=torch.float32)
    layer_specs = []
    for _ in range(n_layers):
        experts = torch.randint(0, num_local, (n_tok, top_k), dtype=torch.long)
        raw_w = torch.sigmoid(torch.randn(n_tok, top_k, dtype=torch.float32))
        weights = raw_w / raw_w.sum(dim=-1, keepdim=True)
        layer_specs.append(
            (
                experts,
                weights,
                torch.randn(num_local, h_dim, m_dim, dtype=torch.float32) * 0.1,
                torch.randn(num_local, m_dim, h_dim, dtype=torch.float32) * 0.1,
                torch.randn(m_dim, h_dim, dtype=torch.float32) * 0.1,
                torch.randn(h_dim, m_dim, dtype=torch.float32) * 0.1,
            )
        )

    def _run_stack(*, defer_enabled: bool):
        nemotron_ep_mod.reset_nemotron_deferred_wgrad_hits()
        x = x_init.clone().requires_grad_(True)
        params = [
            (
                w.clone().requires_grad_(True),
                nn.Parameter(up.clone()),
                nn.Parameter(dn.clone()),
                nn.Parameter(su.clone()),
                nn.Parameter(sd.clone()),
            )
            for _, w, up, dn, su, sd in layer_specs
        ]
        with (
            env_pinned("HALO_NEMOTRON_CROSS_LAYER_DEFER_WGRAD", "1" if defer_enabled else "0"),
            env_pinned("HALO_NEMOTRON_DEFER_WGRAD_FLUSH_WINDOW", "1"),
            nemotron_ep_mod.nemotron_deferred_wgrad_scope(),
        ):
            h = x
            for i, (experts, *_rest) in enumerate(layer_specs):
                w, up, dn, su, sd = params[i]
                h = nemotron_ep_mod._NemotronAsyncMoERoutedAndShared.apply(
                    h,
                    experts,
                    w,
                    up,
                    dn,
                    su,
                    sd,
                    _SimpleCPUBackend(num_local),
                    num_local,
                    torch.float32,
                    0,
                    False,
                    6000 + i,
                    False,
                    False,
                )
            h.backward(grad_out)
        return h.detach(), x.grad.detach(), params, nemotron_ep_mod.get_nemotron_deferred_wgrad_hits()

    out_off, dx_off, params_off, hits_off = _run_stack(defer_enabled=False)
    out_on, dx_on, params_on, hits_on = _run_stack(defer_enabled=True)

    assert hits_off["enqueued_down"] == 0 and hits_off["enqueued_up"] == 0 and hits_off["window_flushes"] == 0
    assert hits_on["enqueued_down"] == n_layers and hits_on["enqueued_up"] == n_layers
    assert hits_on["window_flushes"] == n_layers - 1  # ranks 2 and 1 flushed immediately; rank 0 held to tail
    assert hits_on["flushed"] == 2 * n_layers

    torch.testing.assert_close(out_on, out_off, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dx_on, dx_off, atol=0.0, rtol=0.0)
    for i in range(n_layers):
        for p_on, p_off in zip(params_on[i], params_off[i], strict=True):
            assert p_on.grad is not None and p_off.grad is not None
            torch.testing.assert_close(p_on.grad, p_off.grad, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
