#!/usr/bin/env python
"""The EP checkpoint scope EP's recompute replays from. A second dispatch invalidates the backward node's handle;
the pass counter is the signal, as non-reentrant enables grad on both passes."""

import copy
import functools
import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.distributed.expert_parallel.deepep.capacity import (
    _enter_hooked_forward,
    _leave_hooked_forward,
    capacity_scope,
    ep_dispatch_capacity,
)
from halo.env import env_pinned
from halo.models.gradient_checkpointing import (
    RecomputeScope,
    _is_attention_layer,
    _resolve_rank_uniform_tokens,
    active_recompute_scope,
    enable_scoped_gradient_checkpointing,
    get_checkpoint_scope_hits,
    install_recompute_scopes,
    reset_checkpoint_scope_hits,
    scoped_checkpoint_func,
)
from halo.trainers.parallelism.ep_layers import _resolve_ep_adaptive_gc_thresholds, _resolve_ep_high_gc_budget

LAYERS, TOKENS, HIDDEN = 6, 16, 8


class _Owner:
    """Slots are keyed by identity."""


def test_first_pass_is_not_recompute_second_is():
    scope = RecomputeScope()
    with scope:
        assert active_recompute_scope() is scope
        assert not scope.is_recompute
    with scope:
        assert scope.is_recompute
    assert active_recompute_scope() is None


def test_recompute_signal_is_independent_of_grad_mode():
    scope = RecomputeScope()
    with torch.enable_grad(), scope:
        assert not scope.is_recompute
    with torch.no_grad(), scope:
        assert scope.is_recompute


def test_named_slots_are_independent():
    owner, scope = _Owner(), RecomputeScope()
    with scope:
        scope.slot(owner, "dispatch")["v"] = 1
        scope.slot(owner, "combine")["v"] = 2
    with scope:
        assert scope.slot(owner, "dispatch")["v"] == 1
        assert scope.slot(owner, "combine")["v"] == 2


def test_concurrent_frames_do_not_share_slots():
    # The 1F1B case: microbatch 2's forward runs between microbatch 1's forward and its recompute.
    owner = _Owner()
    frame1, frame2 = RecomputeScope(), RecomputeScope()
    with frame1:
        frame1.slot(owner, "dispatch")["recv_x"] = "mb1"
    with frame2:
        frame2.slot(owner, "dispatch")["recv_x"] = "mb2"
    with frame1:
        assert frame1.slot(owner, "dispatch")["recv_x"] == "mb1"
    with frame2:
        assert frame2.slot(owner, "dispatch")["recv_x"] == "mb2"


def test_repeated_calls_in_one_pass_replay_in_call_order():
    owner, scope = _Owner(), RecomputeScope()
    with scope:
        scope.slot(owner, "dispatch")["v"] = "call-1"
        scope.slot(owner, "dispatch")["v"] = "call-2"
    with scope:
        assert scope.slot(owner, "dispatch")["v"] == "call-1"
        assert scope.slot(owner, "dispatch")["v"] == "call-2"


def test_recompute_beyond_the_forwards_calls_raises():
    owner, scope = _Owner(), RecomputeScope()
    with scope:
        scope.slot(owner, "dispatch")
    with scope:
        scope.slot(owner, "dispatch")
        with pytest.raises(RuntimeError, match="different path"):
            scope.slot(owner, "dispatch")


def test_nested_scopes_resolve_to_the_innermost():
    outer, inner = RecomputeScope(), RecomputeScope()
    with outer:
        assert active_recompute_scope() is outer
        with inner:
            assert active_recompute_scope() is inner
        assert active_recompute_scope() is outer


def test_scope_pops_even_when_the_body_raises():
    scope = RecomputeScope()
    with pytest.raises(ValueError, match="boom"), scope:
        raise ValueError("boom")
    assert active_recompute_scope() is None


def test_scoped_checkpoint_func_wraps_both_passes():
    seen = []

    def fake_checkpoint(function, *args, **kwargs):
        function(*args, **kwargs)
        return function(*args, **kwargs)

    def body():
        scope = active_recompute_scope()
        seen.append((id(scope), scope.is_recompute))

    scoped_checkpoint_func(fake_checkpoint)(body)
    assert [flag for _, flag in seen] == [False, True]
    assert seen[0][0] == seen[1][0], "the two passes must share one scope"


def test_scoped_checkpoint_func_is_idempotent():
    def fake_checkpoint(function, *args, **kwargs):
        return function(*args, **kwargs)

    once = scoped_checkpoint_func(fake_checkpoint)
    assert scoped_checkpoint_func(once) is once


def test_the_recompute_releases_its_slots():
    owner, scope = _Owner(), RecomputeScope()
    with scope:
        scope.slot(owner, "dispatch")["v"] = 1
    with scope:
        assert scope.slot(owner, "dispatch")["v"] == 1
    with scope, pytest.raises(RuntimeError, match="different path"):
        scope.slot(owner, "dispatch")


class _CachingLayer(nn.Module):
    """As the DeepEP dispatch keeps its receive buffer; records which caches are alive at its own backward."""

    def __init__(self, index: int, caches: list, alive_at_backward: list):
        super().__init__()
        self.index = index
        self.linear = nn.Linear(HIDDEN, HIDDEN)
        self._caches = caches
        self._alive_at_backward = alive_at_backward

    def forward(self, x):
        scope = active_recompute_scope()
        slot = scope.slot(self, "dispatch")
        if scope.is_recompute:
            received = slot["received"] + 0 * x
        else:
            cached = (x * 2).detach().clone()
            slot["received"] = cached
            self._caches.append((self.index, weakref.ref(cached)))
            received = cached + 0 * x
        out = self.linear(received)
        if scope.is_recompute:
            out.register_hook(functools.partial(self._record, self.index))
        return out

    def _record(self, index, grad):
        gc.collect()
        self._alive_at_backward.append((index, _alive(self._caches)))
        return grad


def _alive(caches: list) -> list[int]:
    return sorted(index for index, ref in caches if ref() is not None)


def test_a_reentrant_layers_cache_dies_with_its_recompute():
    """The reentrant checkpoint keeps every scope until the loss drops, so a cache held past its own backward stays
    through every other layer's."""
    caches, alive_at_backward = [], []
    layers = [_CachingLayer(index, caches, alive_at_backward) for index in range(LAYERS)]
    run = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))
    hidden = torch.randn(TOKENS, HIDDEN, requires_grad=True)
    for layer in layers:
        hidden = run(layer, hidden)
    loss = hidden.sum()
    assert _alive(caches) == list(range(LAYERS))
    loss.backward()
    gc.collect()
    assert alive_at_backward == [(index, list(range(index))) for index in reversed(range(LAYERS))]
    assert _alive(caches) == [], "a replay cache outlived the backward while the loss is still held"


def test_scoped_checkpoint_func_direct_max_tokens_metadata_and_cpu_fallback():
    seen = []

    def fake_checkpoint(function, *args, **kwargs):
        function(*args, **kwargs)
        return function(*args, **kwargs)

    def body(x):
        scope = active_recompute_scope()
        seen.append(None if scope is None else scope.is_recompute)
        return x * 2

    wrapped_zero = scoped_checkpoint_func(fake_checkpoint, direct_max_tokens=0)
    assert scoped_checkpoint_func(wrapped_zero, direct_max_tokens=0) is wrapped_zero

    wrapped_32 = scoped_checkpoint_func(wrapped_zero, direct_max_tokens=32)
    assert wrapped_32 is not wrapped_zero
    assert getattr(wrapped_32, "_direct_max_tokens", 0) == 32
    assert scoped_checkpoint_func(wrapped_32, direct_max_tokens=32) is wrapped_32

    # CPU tensors always take the 2-pass checkpoint path even when token count <= direct_max_tokens.
    x = torch.randn(1, 16, HIDDEN, requires_grad=True)
    wrapped_32(body, x)
    assert seen == [False, True]


def test_nemotron_gradient_checkpointing_layer_passes_hidden_tensor_to_scoped_func():
    """Verify _extract_hidden_tensor finds NemotronHBlock's hidden_states through transformers' GC wrapper."""
    from transformers import NemotronHConfig, NemotronHForCausalLM  # noqa: PLC0415

    from halo.models.gradient_checkpointing import (  # noqa: PLC0415
        _extract_hidden_tensor,
        enable_scoped_gradient_checkpointing,
    )
    from tests.common.models import TINY_NEMOTRON_H_CONFIG  # noqa: PLC0415

    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "num_hidden_layers": 2,
            "layers_block_type": ["mamba", "moe"],
        }
    )
    model = NemotronHForCausalLM(cfg).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})

    captured_shapes = []
    orig_gc = model.model.layers[0]._gradient_checkpointing_func

    def spy_gc(function, *args, **kwargs):
        hs = _extract_hidden_tensor(function, args, kwargs)
        captured_shapes.append(tuple(hs.shape) if hs is not None else None)
        return orig_gc(function, *args, **kwargs)

    model.model.layers[0]._gradient_checkpointing_func = spy_gc
    ids = torch.randint(4, cfg.vocab_size, (1, 24))
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    assert captured_shapes == [(1, 24, cfg.hidden_size)], f"Expected [(1, 24, H)], got {captured_shapes}"


class _FakeMamba2Mixer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _FakeSelfAttnMixer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _HybridCheckpointedBlock(GradientCheckpointingLayer):
    """Lightweight GradientCheckpointingLayer stub exercising real checkpointing, RecomputeScope, and both
    Mamba/Attention detection paths (``block_type`` and mixer class name)."""

    def __init__(
        self,
        hidden: int,
        *,
        block_type: str | None = None,
        use_mamba_mixer: bool = False,
        use_attn_mixer: bool = False,
    ):
        super().__init__()
        if block_type is not None:
            self.block_type = block_type
        if use_mamba_mixer:
            self.mixer = _FakeMamba2Mixer(hidden)
        elif use_attn_mixer:
            self.mixer = _FakeSelfAttnMixer(hidden)
        else:
            self.mixer = nn.Linear(hidden, hidden, bias=False)
        self.forward_calls = 0
        self.seen_scopes: list[bool | None] = []

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        scope = active_recompute_scope()
        self.seen_scopes.append(None if scope is None else scope.is_recompute)
        if scope is not None:
            slot = scope.slot(self, "state")
            if not scope.is_recompute:
                slot["tag"] = id(self)
            else:
                assert slot["tag"] == id(self)
        return hidden_states + 0.1 * self.mixer(hidden_states)


class _HybridModel(nn.Module):
    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False
    ):
        kwargs = dict(gradient_checkpointing_kwargs or {})
        fn = functools.partial(checkpoint, **kwargs)
        for index, layer in enumerate(self.layers):
            layer.gradient_checkpointing = index % every_n_layers == 0
            layer._gradient_checkpointing_func = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _clone_hybrid_model(model: _HybridModel) -> _HybridModel:
    cloned = copy.deepcopy(model)
    for layer in cloned.layers:
        layer.forward_calls = 0
        layer.seen_scopes = []
    return cloned


def test_scoped_checkpoint_func_selective_metadata_and_idempotency():
    def fake_checkpoint(function, *args, **kwargs):
        function(*args, **kwargs)
        return function(*args, **kwargs)

    w0 = scoped_checkpoint_func(fake_checkpoint, direct_max_tokens=8192, selective_max_tokens=0)
    assert scoped_checkpoint_func(w0, direct_max_tokens=8192, selective_max_tokens=0) is w0
    assert getattr(w0, "_selective_max_tokens", 0) == 0

    w1 = scoped_checkpoint_func(w0, direct_max_tokens=8192, selective_max_tokens=24576)
    assert w1 is not w0
    assert w1.__wrapped__ is fake_checkpoint
    assert getattr(w1, "_direct_max_tokens", 0) == 8192
    assert getattr(w1, "_selective_max_tokens", 0) == 24576
    assert scoped_checkpoint_func(w1, direct_max_tokens=8192, selective_max_tokens=24576) is w1


@pytest.mark.parametrize(
    ("seq_len", "expected_calls", "expected_hits"),
    [
        # <= 8192: all 4 layers (2 mamba, 1 moe, 1 attention) run direct-grad (1 forward pass).
        (
            8192,
            [1, 1, 1, 1],
            {"direct_hits": 4, "selective_direct_hits": 0, "high_direct_hits": 0, "checkpoint_hits": 0},
        ),
        # 8192 < seq <= 24576: MoE & Attention run direct-grad (1 pass), both Mamba variants stay checkpointed (2).
        (
            8193,
            [2, 1, 1, 2],
            {"direct_hits": 0, "selective_direct_hits": 2, "high_direct_hits": 0, "checkpoint_hits": 2},
        ),
        (
            16384,
            [2, 1, 1, 2],
            {"direct_hits": 0, "selective_direct_hits": 2, "high_direct_hits": 0, "checkpoint_hits": 2},
        ),
        (
            24576,
            [2, 1, 1, 2],
            {"direct_hits": 0, "selective_direct_hits": 2, "high_direct_hits": 0, "checkpoint_hits": 2},
        ),
        # > 24576: all 4 layers run full 2-pass checkpointing.
        (
            24577,
            [2, 2, 2, 2],
            {"direct_hits": 0, "selective_direct_hits": 0, "high_direct_hits": 0, "checkpoint_hits": 4},
        ),
    ],
)
def test_selective_gc_three_regimes_exact_grads_and_zero_scope_leak(seq_len, expected_calls, expected_hits):
    """Verify 8192 / 24576 boundaries across Mamba (block_type + mixer name), MoE, and Attention layers with
    exact 0.0 loss & grad parity against full checkpointing and zero RecomputeScope leakage."""
    torch.manual_seed(0)
    base = _HybridModel(
        [
            _HybridCheckpointedBlock(4, block_type="mamba"),
            _HybridCheckpointedBlock(4, block_type="moe"),
            _HybridCheckpointedBlock(4, block_type="attention"),
            _HybridCheckpointedBlock(4, use_mamba_mixer=True),
        ]
    ).train()

    ref = _clone_hybrid_model(base)
    sel = _clone_hybrid_model(base)

    enable_scoped_gradient_checkpointing(ref, gradient_checkpointing_kwargs={"use_reentrant": True})
    enable_scoped_gradient_checkpointing(
        sel,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        direct_max_tokens=8192,
        selective_max_tokens=24576,
    )

    x_base = torch.randn(1, seq_len, 4)
    x_ref = x_base.clone().requires_grad_(True)
    x_sel = x_base.clone().requires_grad_(True)

    loss_ref = ref(x_ref).pow(2).mean()
    loss_ref.backward()

    reset_checkpoint_scope_hits()
    with patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True):
        loss_sel = sel(x_sel).pow(2).mean()
        assert active_recompute_scope() is None
        loss_sel.backward()
        assert active_recompute_scope() is None

    assert [layer.forward_calls for layer in sel.layers] == expected_calls
    assert get_checkpoint_scope_hits() == expected_hits

    # Verify adjacent Mamba (checkpointed) and MoE/Attention (direct) never leak RecomputeScope state.
    for layer, calls in zip(sel.layers, expected_calls, strict=True):
        if calls == 1:
            assert layer.seen_scopes == [None]
        else:
            assert layer.seen_scopes == [False, True]

    torch.testing.assert_close(loss_sel, loss_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(x_sel.grad, x_ref.grad, atol=0.0, rtol=0.0)
    for p_sel, p_ref in zip(sel.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p_sel.grad, p_ref.grad, atol=0.0, rtol=0.0)

    # no_grad passes must not pollute training-forward counters.
    reset_checkpoint_scope_hits()
    with torch.no_grad(), patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True):
        sel(x_base)
    assert get_checkpoint_scope_hits() == {
        "direct_hits": 0,
        "selective_direct_hits": 0,
        "high_direct_hits": 0,
        "checkpoint_hits": 0,
    }


def test_selective_gc_on_real_nemotron_h_model_and_reenable():
    """Real NemotronHForCausalLM with mamba+moe+attention blocks: selective mode checkpoints only mamba,
    preserves selective thresholds across gradient_checkpointing_enable re-enable, and matches full GC."""
    from transformers import NemotronHConfig, NemotronHForCausalLM  # noqa: PLC0415

    from tests.common.models import TINY_NEMOTRON_H_CONFIG  # noqa: PLC0415

    torch.manual_seed(7)
    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "num_hidden_layers": 3,
            "layers_block_type": ["mamba", "moe", "attention"],
            "attn_implementation": "eager",
        }
    )
    ref = NemotronHForCausalLM(cfg).train()
    sel = copy.deepcopy(ref).train()

    enable_scoped_gradient_checkpointing(ref, gradient_checkpointing_kwargs={"use_reentrant": True})
    enable_scoped_gradient_checkpointing(
        sel,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        direct_max_tokens=16,
        selective_max_tokens=48,
    )

    # Simulate TRL's re-enable: thresholds must survive on every layer.
    sel.gradient_checkpointing_enable({"use_reentrant": True})
    assert [getattr(layer._gradient_checkpointing_func, "_direct_max_tokens", 0) for layer in sel.model.layers] == [
        16,
        16,
        16,
    ]
    assert [getattr(layer._gradient_checkpointing_func, "_selective_max_tokens", 0) for layer in sel.model.layers] == [
        0,
        48,
        48,
    ]

    ids = torch.randint(4, cfg.vocab_size, (1, 32))
    loss_ref = ref(input_ids=ids, labels=ids, use_cache=False).loss
    loss_ref.backward()

    reset_checkpoint_scope_hits()
    with patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True):
        loss_sel = sel(input_ids=ids, labels=ids, use_cache=False).loss
        loss_sel.backward()

    assert get_checkpoint_scope_hits() == {
        "direct_hits": 0,
        "selective_direct_hits": 2,
        "high_direct_hits": 0,
        "checkpoint_hits": 1,
    }
    assert active_recompute_scope() is None
    assert torch.allclose(loss_sel, loss_ref, atol=1e-6, rtol=0.0)
    for (name, p_sel), (_, p_ref) in zip(sel.named_parameters(), ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_sel.grad is None, name
        else:
            assert torch.allclose(p_sel.grad, p_ref.grad, atol=1e-5, rtol=1e-5), name


def test_selective_gc_does_not_bypass_non_hybrid_models():
    """Models with no heavy Mamba layers must not silently bypass checkpointing across all layers."""
    model = _HybridModel(
        [
            _HybridCheckpointedBlock(4, block_type="moe"),
            _HybridCheckpointedBlock(4, block_type="attention"),
        ]
    ).train()
    model.gradient_checkpointing_enable({"use_reentrant": True})
    assert install_recompute_scopes(model, direct_max_tokens=8192, selective_max_tokens=24576) == 2
    assert [getattr(layer._gradient_checkpointing_func, "_selective_max_tokens", 0) for layer in model.layers] == [
        0,
        0,
    ]


def test_resolve_ep_adaptive_gc_thresholds_env_and_topology_gates():
    ep8 = SimpleNamespace(ep_size=8)
    ep1 = SimpleNamespace(ep_size=1)
    zero2 = SimpleNamespace(is_pp_mode=False, fsdp_reshard_after_forward=False)
    zero3 = SimpleNamespace(is_pp_mode=False, fsdp_reshard_after_forward=True)
    pp = SimpleNamespace(is_pp_mode=True, fsdp_reshard_after_forward=False)
    b200 = SimpleNamespace(total_memory=180 * (1024**3))
    h200 = SimpleNamespace(total_memory=140 * (1024**3))
    h100 = SimpleNamespace(total_memory=80 * (1024**3))

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=h200),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_DIRECT_GC_MAX_TOKENS", ""),
        env_pinned("HALO_EP_SELECTIVE_GC_MAX_TOKENS", ""),
    ):
        assert _resolve_ep_adaptive_gc_thresholds(ep8, zero2) == (8192, 16384)
        assert _resolve_ep_adaptive_gc_thresholds(ep1, zero2) == (0, 0)
        assert _resolve_ep_adaptive_gc_thresholds(ep8, zero3) == (0, 0)
        assert _resolve_ep_adaptive_gc_thresholds(ep8, pp) == (0, 0)

        # HALO_EP_SELECTIVE_GC_MAX_TOKENS=0 cleanly disables selective mode while keeping direct mode.
        with env_pinned("HALO_EP_SELECTIVE_GC_MAX_TOKENS", "0"):
            assert _resolve_ep_adaptive_gc_thresholds(ep8, zero2) == (8192, 0)

        with env_pinned("HALO_EP_SELECTIVE_GC_MAX_TOKENS", "-1"):
            assert _resolve_ep_adaptive_gc_thresholds(ep8, zero2) == (8192, 0)

        # Disabling HALO_EP_DIRECT_GC_MAX_TOKENS disables selective mode too.
        with env_pinned("HALO_EP_DIRECT_GC_MAX_TOKENS", "0"):
            assert _resolve_ep_adaptive_gc_thresholds(ep8, zero2) == (0, 0)

        with env_pinned("HALO_EP_ADAPTIVE_GC", "0"):
            assert _resolve_ep_adaptive_gc_thresholds(ep8, zero2) == (0, 0)

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=b200),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_DIRECT_GC_MAX_TOKENS", ""),
        env_pinned("HALO_EP_SELECTIVE_GC_MAX_TOKENS", ""),
    ):
        assert _resolve_ep_adaptive_gc_thresholds(ep8, zero2) == (8192, 24576)

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=h100),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_DIRECT_GC_MAX_TOKENS", ""),
        env_pinned("HALO_EP_SELECTIVE_GC_MAX_TOKENS", ""),
    ):
        assert _resolve_ep_adaptive_gc_thresholds(ep8, zero2) == (0, 0)


def test_is_attention_layer_detection():
    assert _is_attention_layer(_HybridCheckpointedBlock(4, block_type="attention"))
    assert _is_attention_layer(_HybridCheckpointedBlock(4, use_attn_mixer=True))
    assert not _is_attention_layer(_HybridCheckpointedBlock(4, block_type="moe"))
    assert not _is_attention_layer(_HybridCheckpointedBlock(4, block_type="mamba"))
    assert not _is_attention_layer(_HybridCheckpointedBlock(4, use_mamba_mixer=True))

    # A heavy Mamba layer must never classify as attention even if it holds a self_attn attribute.
    mamba_with_attn = _HybridCheckpointedBlock(4, block_type="mamba")
    mamba_with_attn.self_attn = _FakeSelfAttnMixer(4)
    assert not _is_attention_layer(mamba_with_attn)

    # A non-heavy layer with self_attn naming "Attention" or "Attn" classifies as attention.
    self_attn_block = _HybridCheckpointedBlock(4, block_type="transformer")
    self_attn_block.self_attn = _FakeSelfAttnMixer(4)
    assert _is_attention_layer(self_attn_block)


def test_scoped_checkpoint_func_high_tier_metadata_and_idempotency():
    def fake_checkpoint(function, *args, **kwargs):
        function(*args, **kwargs)
        return function(*args, **kwargs)

    w0 = scoped_checkpoint_func(fake_checkpoint, direct_max_tokens=8192, selective_max_tokens=16384, high_max_tokens=0)
    assert scoped_checkpoint_func(w0, direct_max_tokens=8192, selective_max_tokens=16384, high_max_tokens=0) is w0
    assert getattr(w0, "_high_max_tokens", 0) == 0

    w1 = scoped_checkpoint_func(w0, direct_max_tokens=8192, selective_max_tokens=16384, high_max_tokens=49152)
    assert w1 is not w0
    assert w1.__wrapped__ is fake_checkpoint
    assert getattr(w1, "_direct_max_tokens", 0) == 8192
    assert getattr(w1, "_selective_max_tokens", 0) == 16384
    assert getattr(w1, "_high_max_tokens", 0) == 49152
    assert scoped_checkpoint_func(w1, direct_max_tokens=8192, selective_max_tokens=16384, high_max_tokens=49152) is w1


@pytest.mark.parametrize(
    ("seq_len", "expected_calls", "expected_hits"),
    [
        # Layers: [0:mamba, 1:moe, 2:moe, 3:attention, 4:mamba_mixer, 5:moe, 6:attn_mixer]
        # high_max_layers=3 prioritizes ALL attention layers (3, 6) + LAST MoE layer (5, back-loaded).
        # <= 8192: all 7 layers run direct-grad.
        (
            8192,
            [1, 1, 1, 1, 1, 1, 1],
            {"direct_hits": 7, "selective_direct_hits": 0, "high_direct_hits": 0, "checkpoint_hits": 0},
        ),
        # 8193..16384: all 5 non-heavy layers (1, 2, 3, 5, 6) direct-grad; 2 Mamba layers (0, 4) checkpointed.
        (
            8193,
            [2, 1, 1, 1, 2, 1, 1],
            {"direct_hits": 0, "selective_direct_hits": 5, "high_direct_hits": 0, "checkpoint_hits": 2},
        ),
        (
            16384,
            [2, 1, 1, 1, 2, 1, 1],
            {"direct_hits": 0, "selective_direct_hits": 5, "high_direct_hits": 0, "checkpoint_hits": 2},
        ),
        # 16385..49152: attention layers (3, 6) + LAST MoE (5) direct-grad; remaining MoE (1, 2) + Mamba (0, 4) GC'd.
        (
            16385,
            [2, 2, 2, 1, 2, 1, 1],
            {"direct_hits": 0, "selective_direct_hits": 0, "high_direct_hits": 3, "checkpoint_hits": 4},
        ),
        (
            49152,
            [2, 2, 2, 1, 2, 1, 1],
            {"direct_hits": 0, "selective_direct_hits": 0, "high_direct_hits": 3, "checkpoint_hits": 4},
        ),
        # > 49152: all 7 layers run full 2-pass checkpointing.
        (
            49153,
            [2, 2, 2, 2, 2, 2, 2],
            {"direct_hits": 0, "selective_direct_hits": 0, "high_direct_hits": 0, "checkpoint_hits": 7},
        ),
    ],
)
def test_high_tier_budgeted_gc_four_regimes_exact_grads_and_zero_scope_leak(seq_len, expected_calls, expected_hits):
    """Verify all 4 token regimes (<=8192, 8193..16384, 16385..49152 with Attn-first + MoE budget, >49152)
    with exact 0.0 loss/grad parity and zero RecomputeScope leakage."""
    torch.manual_seed(13)
    base = _HybridModel(
        [
            _HybridCheckpointedBlock(4, block_type="mamba"),
            _HybridCheckpointedBlock(4, block_type="moe"),
            _HybridCheckpointedBlock(4, block_type="moe"),
            _HybridCheckpointedBlock(4, block_type="attention"),
            _HybridCheckpointedBlock(4, use_mamba_mixer=True),
            _HybridCheckpointedBlock(4, block_type="moe"),
            _HybridCheckpointedBlock(4, use_attn_mixer=True),
        ]
    ).train()

    ref = _clone_hybrid_model(base)
    tiered = _clone_hybrid_model(base)

    enable_scoped_gradient_checkpointing(ref, gradient_checkpointing_kwargs={"use_reentrant": True})
    enable_scoped_gradient_checkpointing(
        tiered,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        direct_max_tokens=8192,
        selective_max_tokens=16384,
        high_max_tokens=49152,
        high_max_layers=3,
    )

    x_base = torch.randn(1, seq_len, 4)
    x_ref = x_base.clone().requires_grad_(True)
    x_tiered = x_base.clone().requires_grad_(True)

    loss_ref = ref(x_ref).pow(2).mean()
    loss_ref.backward()

    reset_checkpoint_scope_hits()
    with patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True):
        loss_tiered = tiered(x_tiered).pow(2).mean()
        assert active_recompute_scope() is None
        loss_tiered.backward()
        assert active_recompute_scope() is None

    assert [layer.forward_calls for layer in tiered.layers] == expected_calls
    assert get_checkpoint_scope_hits() == expected_hits

    for layer, calls in zip(tiered.layers, expected_calls, strict=True):
        if calls == 1:
            assert layer.seen_scopes == [None]
        else:
            assert layer.seen_scopes == [False, True]

    torch.testing.assert_close(loss_tiered, loss_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(x_tiered.grad, x_ref.grad, atol=0.0, rtol=0.0)
    for p_tiered, p_ref in zip(tiered.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p_tiered.grad, p_ref.grad, atol=0.0, rtol=0.0)


def test_high_tier_gc_preserved_across_reenable_on_nemotron_h():
    """TRL's gradient_checkpointing_enable() re-enable must preserve all 3 tiers and layer budget selection."""
    from transformers import NemotronHConfig, NemotronHForCausalLM  # noqa: PLC0415

    from tests.common.models import TINY_NEMOTRON_H_CONFIG  # noqa: PLC0415

    torch.manual_seed(17)
    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "num_hidden_layers": 4,
            "layers_block_type": ["mamba", "moe", "moe", "attention"],
            "attn_implementation": "eager",
        }
    )
    ref = NemotronHForCausalLM(cfg).train()
    tiered = copy.deepcopy(ref).train()

    enable_scoped_gradient_checkpointing(ref, gradient_checkpointing_kwargs={"use_reentrant": True})
    enable_scoped_gradient_checkpointing(
        tiered,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        direct_max_tokens=8,
        selective_max_tokens=16,
        high_max_tokens=48,
        high_max_layers=2,
    )

    # Simulate TRL's re-enable: direct, selective, and high-tier budgeted thresholds must survive.
    tiered.gradient_checkpointing_enable({"use_reentrant": True})
    assert [getattr(layer._gradient_checkpointing_func, "_direct_max_tokens", 0) for layer in tiered.model.layers] == [
        8,
        8,
        8,
        8,
    ]
    assert [
        getattr(layer._gradient_checkpointing_func, "_selective_max_tokens", 0) for layer in tiered.model.layers
    ] == [0, 16, 16, 16]
    # Budget=2 selects Attention (layer 3) + LAST MoE (layer 2, back-loaded), leaving MoE (layer 1) and Mamba (layer 0).
    assert [getattr(layer._gradient_checkpointing_func, "_high_max_tokens", 0) for layer in tiered.model.layers] == [
        0,
        0,
        48,
        48,
    ]

    ids = torch.randint(4, cfg.vocab_size, (1, 32))
    loss_ref = ref(input_ids=ids, labels=ids, use_cache=False).loss
    loss_ref.backward()

    reset_checkpoint_scope_hits()
    with patch("halo.models.gradient_checkpointing._is_direct_eligible_tensor", return_value=True):
        loss_tiered = tiered(input_ids=ids, labels=ids, use_cache=False).loss
        loss_tiered.backward()

    assert get_checkpoint_scope_hits() == {
        "direct_hits": 0,
        "selective_direct_hits": 0,
        "high_direct_hits": 2,
        "checkpoint_hits": 2,
    }
    assert active_recompute_scope() is None
    assert torch.allclose(loss_tiered, loss_ref, atol=1e-6, rtol=0.0)
    for (name, p_tiered), (_, p_ref) in zip(tiered.named_parameters(), ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_tiered.grad is None, name
        else:
            assert torch.allclose(p_tiered.grad, p_ref.grad, atol=1e-5, rtol=1e-5), name


def test_high_tier_gc_does_not_activate_on_non_hybrid_models():
    """Models without heavy Mamba layers must never activate selective or high-tier budgeted direct-grad."""
    model = _HybridModel(
        [
            _HybridCheckpointedBlock(4, block_type="moe"),
            _HybridCheckpointedBlock(4, block_type="attention"),
            _HybridCheckpointedBlock(4, block_type="moe"),
        ]
    ).train()
    model.gradient_checkpointing_enable({"use_reentrant": True})
    assert (
        install_recompute_scopes(
            model,
            direct_max_tokens=8192,
            selective_max_tokens=16384,
            high_max_tokens=49152,
            high_max_layers=2,
        )
        == 3
    )
    assert [getattr(layer._gradient_checkpointing_func, "_selective_max_tokens", 0) for layer in model.layers] == [
        0,
        0,
        0,
    ]
    assert [getattr(layer._gradient_checkpointing_func, "_high_max_tokens", 0) for layer in model.layers] == [0, 0, 0]


def test_resolve_ep_high_gc_budget_env_and_vram_gates():
    ep8 = SimpleNamespace(ep_size=8)
    ep1 = SimpleNamespace(ep_size=1)
    zero2 = SimpleNamespace(is_pp_mode=False, fsdp_reshard_after_forward=False)
    zero3 = SimpleNamespace(is_pp_mode=False, fsdp_reshard_after_forward=True)
    pp = SimpleNamespace(is_pp_mode=True, fsdp_reshard_after_forward=False)
    b200 = SimpleNamespace(total_memory=180 * (1024**3))
    h200 = SimpleNamespace(total_memory=140 * (1024**3))
    h100 = SimpleNamespace(total_memory=80 * (1024**3))

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=h200),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_HIGH_GC_MAX_TOKENS", ""),
        env_pinned("HALO_EP_HIGH_GC_MAX_LAYERS", ""),
    ):
        assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 16384) == (49152, 29)
        assert _resolve_ep_high_gc_budget(ep1, zero2, 8192, 16384) == (0, 0)
        assert _resolve_ep_high_gc_budget(ep8, zero3, 8192, 16384) == (0, 0)
        assert _resolve_ep_high_gc_budget(ep8, pp, 8192, 16384) == (0, 0)
        assert _resolve_ep_high_gc_budget(ep8, zero2, 0, 0) == (0, 0)

        with env_pinned("HALO_EP_HIGH_GC_MAX_TOKENS", "0"):
            assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 16384) == (0, 0)

        with env_pinned("HALO_EP_HIGH_GC_MAX_TOKENS", "16384"):
            assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 16384) == (0, 0)

        with env_pinned("HALO_EP_HIGH_GC_MAX_LAYERS", "0"):
            assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 16384) == (0, 0)

        with env_pinned("HALO_EP_ADAPTIVE_GC", "0"):
            assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 16384) == (0, 0)

        with (
            env_pinned("HALO_EP_HIGH_GC_MAX_TOKENS", "32768"),
            env_pinned("HALO_EP_HIGH_GC_MAX_LAYERS", "10"),
        ):
            assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 16384) == (32768, 10)

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=b200),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_HIGH_GC_MAX_TOKENS", ""),
        env_pinned("HALO_EP_HIGH_GC_MAX_LAYERS", ""),
    ):
        assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 24576) == (49152, 29)

    with (
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.is_available", return_value=True),
        patch("halo.trainers.parallelism.ep_layers.current_device", return_value=0),
        patch("halo.trainers.parallelism.ep_layers.torch.cuda.get_device_properties", return_value=h100),
        env_pinned("HALO_EP_ADAPTIVE_GC", "1"),
        env_pinned("HALO_EP_HIGH_GC_MAX_TOKENS", ""),
        env_pinned("HALO_EP_HIGH_GC_MAX_LAYERS", ""),
    ):
        assert _resolve_ep_high_gc_budget(ep8, zero2, 8192, 16384) == (0, 0)


def test_ep_rank_uniform_token_sync_shares_capacity_scope():
    """Uneven EP ranks (e.g. 15,000 vs 20,000 tokens) must resolve the same MAX capacity via capacity_scope once."""
    fake_group = object()
    top_k = 6
    all_reduce_calls: list[int] = []

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append(int(tensor.item()))
        # Simulate peer rank holding 20,000 tokens (> local 15,000)
        tensor.fill_(max(int(tensor.item()), 20000))

    capacity_scope.clear()
    capacity_scope.open_forwards = 0
    capacity_scope.nested_forward_ended = False

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=8),
        patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
    ):
        # Outside hooked forward (open_forwards == 0): zero dist calls, returns local tokens.
        assert _resolve_rank_uniform_tokens(15000, torch.device("cpu"), (fake_group, top_k)) == 15000
        assert all_reduce_calls == []

        # Inside hooked forward: Layer 0 all-reduces once -> 20,224; Layer 1..N & DeepEP hit capacity_scope cache!
        _enter_hooked_forward()
        try:
            expected = ep_dispatch_capacity(20000)
            assert expected == 20224
            r0 = _resolve_rank_uniform_tokens(15000, torch.device("cpu"), (fake_group, top_k))
            r1 = _resolve_rank_uniform_tokens(15000, torch.device("cpu"), (fake_group, top_k))
            assert r0 == expected and r1 == expected
            assert len(all_reduce_calls) == 1
            assert capacity_scope.lookup(id(fake_group), top_k) == expected
        finally:
            _leave_hooked_forward()
            capacity_scope.clear()

        # Without token_sync_spec: zero dist calls.
        assert _resolve_rank_uniform_tokens(15000, torch.device("cpu"), None) == 15000
        assert len(all_reduce_calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
