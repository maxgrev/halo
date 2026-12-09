"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward
replacement that keeps a transformers layer checkpointing."""

from __future__ import annotations

import functools
import inspect
import logging
import os
import threading
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, ep_dispatch_capacity
from halo.distributed.expert_parallel.deepep.settings import EP_CAPACITY_DEDUP
from halo.distributed.fsdp import _get_world_gloo_group
from halo.env import env_flag, env_float, env_int
from halo.kernels.fused_lora import (
    fused_lora_enabled,
    muse_glimmer_memopt_swiglu_enabled,
    set_lora_save_xdrop_active,
)
from halo.kernels.muse_glimmer import muse_glimmer_memopt_swiglu_dense_enabled
from halo.models.activation_offload import (
    AsyncPinnedOffloadController,
    activation_offload_min_bytes,
    default_host_offload_budget_bytes,
    dense_activation_offload_enabled,
    dense_activation_offload_fsdp_enabled,
    gu_only_min_tensor_bytes,
)

logger = logging.getLogger(__name__)

_local = threading.local()

_GC_HITS: dict[str, int] = {
    "direct_hits": 0,
    "selective_direct_hits": 0,
    "high_direct_hits": 0,
    "offload_direct_hits": 0,
    "checkpoint_hits": 0,
}


def get_checkpoint_scope_hits() -> dict[str, int]:
    """Snapshot of direct, selective-direct, high-tier-direct, and checkpointed layer dispatch counts."""
    return dict(_GC_HITS)


def reset_checkpoint_scope_hits() -> None:
    """Zero the checkpoint scope dispatch counters."""
    for key in _GC_HITS:
        _GC_HITS[key] = 0


def _stack() -> list[RecomputeScope]:
    """Per thread, as the recompute pass runs on an autograd engine thread."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


class RecomputeScope:
    """``slot(owner, name)`` hands out that owner's cache dict in call order within the pass: the first pass creates
    slots, the recompute re-reads them positionally. Keyed by checkpoint frame, as a 1F1B pipeline schedule keeps
    several microbatches in flight and the non-reentrant checkpoint runs both passes with grad enabled."""

    __slots__ = ("_slots", "_cursors", "_pass", "grad_enabled")

    def __init__(self):
        self._slots: dict[tuple[int, str], list[dict]] = {}
        self._cursors: dict[tuple[int, str], int] = {}
        self._pass = 0
        # Read before the checkpoint's internal no_grad, so this tells a training microbatch from a no_grad reference
        # or eval forward through the same checkpointed block.
        self.grad_enabled = torch.is_grad_enabled()

    @property
    def is_recompute(self) -> bool:
        return self._pass > 1

    def slot(self, owner: object, name: str) -> dict:
        key = (id(owner), name)
        index = self._cursors.get(key, 0)
        self._cursors[key] = index + 1
        slots = self._slots.setdefault(key, [])
        if index == len(slots):
            if self.is_recompute:
                raise RuntimeError(
                    f"{type(owner).__name__}: checkpoint recompute reached call {index + 1} of "
                    f"'{name}' but the original forward made only {len(slots)} — the recompute took "
                    f"a different path than the forward it must reproduce."
                )
            slots.append({})
        return slots[index]

    def __enter__(self) -> RecomputeScope:
        self._pass += 1
        self._cursors.clear()
        _stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _stack().pop()
        # The last pass that reads the slots; the reentrant checkpoint keeps this scope until the loss is dropped, and
        # with it every layer's replay cache, DeepEP receive buffers included.
        if self.is_recompute:
            self._slots.clear()
        return False


def current_graph_task() -> int:
    """``-1`` outside backward."""
    return torch._C._current_graph_task_id()


def in_backward_pass() -> bool:
    """A training forward reaching a layer here is a checkpoint recompute (the signal torch's FSDP2 uses)."""
    return current_graph_task() != -1


def active_recompute_scope() -> RecomputeScope | None:
    stack = _stack()
    return stack[-1] if stack else None


def counts_toward_expert_load() -> bool:
    """Inside a scope, the original pass of a grad-driven invocation; outside one, a grad-enabled pass, as a frozen
    reference forward would skew the balance. The scope's outer grad mode is read, as the reentrant checkpoint runs its
    original forward under ``no_grad``."""
    scope = active_recompute_scope()
    if scope is not None:
        return scope.grad_enabled and not scope.is_recompute
    return torch.is_grad_enabled()


def _extract_hidden_tensor(function: Callable, args: tuple, kwargs: dict) -> torch.Tensor | None:
    """First floating >=2D tensor from positional args, kwargs['hidden_states'], or partial keywords."""
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.ndim >= 2 and arg.is_floating_point():
            return arg
    cand = kwargs.get("hidden_states")
    if isinstance(cand, torch.Tensor) and cand.ndim >= 2 and cand.is_floating_point():
        return cand
    if isinstance(function, functools.partial) and function.keywords:
        cand = function.keywords.get("hidden_states")
        if isinstance(cand, torch.Tensor) and cand.ndim >= 2 and cand.is_floating_point():
            return cand
    return None


def _is_heavy_checkpoint_layer(module: nn.Module) -> bool:
    """True for activation-heavy Mamba-2 blocks whose ``in_proj`` + ``conv1d`` + SSD intermediates stay checkpointed
    in the selective token regime."""
    if getattr(module, "block_type", None) == "mamba":
        return True
    mixer = getattr(module, "mixer", None)
    return mixer is not None and "mamba" in type(mixer).__name__.lower()


def _is_attention_layer(module: nn.Module) -> bool:
    """True for non-heavy attention blocks prioritized first in the high-token budgeted direct tier."""
    if _is_heavy_checkpoint_layer(module):
        return False
    if getattr(module, "block_type", None) == "attention":
        return True
    for attr in ("mixer", "self_attn"):
        sub = getattr(module, attr, None)
        if sub is not None:
            name = type(sub).__name__.lower()
            if "attention" in name or "attn" in name:
                return True
    return False


def _is_direct_eligible_tensor(hs: torch.Tensor) -> bool:
    """Direct-grad bypass is gated to CUDA hidden states so CPU tests keep 2-pass checkpoint coverage."""
    return hs.is_cuda


def _resolve_rank_uniform_tokens(
    local_tokens: int,
    device: torch.device,
    token_sync_spec: tuple[object, int] | None,
) -> int:
    """Resolve a rank-uniform token count across an EP dispatch group by sharing DeepEP's ``capacity_scope``.

    When ``capacity_scope.open_forwards > 0`` (the hooked model forward is active on every rank) and ``dist`` is
    initialized with >1 rank in ``dispatch_group``, Layer 0 performs the exact ``MAX`` all-reduce and stores
    ``ep_dispatch_capacity(max_tokens)`` in ``capacity_scope``. All subsequent decoder layers and every MoE layer's
    ``_ElasticBackend._resolve_capacity`` hit that cached value (0 net extra collectives/syncs vs stock Halo) while
    guaranteeing every EP rank picks the identical GC tier even on uneven variable-length microbatches.
    """
    if token_sync_spec is None:
        return local_tokens
    dispatch_group, top_k = token_sync_spec
    if dispatch_group is None or top_k <= 0:
        return local_tokens
    if not dist.is_initialized():
        return local_tokens
    if not (EP_CAPACITY_DEDUP and capacity_scope.open_forwards > 0):
        return local_tokens
    if dist.get_world_size(dispatch_group) <= 1:
        return local_tokens
    gid = id(dispatch_group)
    cached = capacity_scope.lookup(gid, top_k, expected_local_tokens=local_tokens)
    if cached is not None:
        return cached
    cap = torch.empty((1,), device=device, dtype=torch.int64).fill_(int(local_tokens))
    dist.all_reduce(cap, op=dist.ReduceOp.MAX, group=dispatch_group)
    needed = ep_dispatch_capacity(int(cap.item()))
    capacity_scope.store(dispatch_group, gid, top_k, needed)
    return needed


def scoped_checkpoint_func(
    inner: Callable,
    *,
    direct_max_tokens: int = 0,
    selective_max_tokens: int = 0,
    high_max_tokens: int = 0,
    token_sync_spec: tuple[object, int] | None = None,
) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all.
    When ``direct_max_tokens > 0`` (all layers), ``selective_max_tokens > 0`` (non-heavy layers in hybrid models), or
    ``high_max_tokens > 0`` (layer-budgeted non-heavy subset in hybrid models) and a CUDA hidden-state tensor is within
    budget during forward, bypass recomputation and execute ``function`` directly with autograd enabled."""
    if getattr(inner, "_ep_scoped", False):
        if (
            getattr(inner, "_direct_max_tokens", 0) == direct_max_tokens
            and getattr(inner, "_selective_max_tokens", 0) == selective_max_tokens
            and getattr(inner, "_high_max_tokens", 0) == high_max_tokens
            and getattr(inner, "_token_sync_spec", None) == token_sync_spec
        ):
            return inner
        inner = inner.__wrapped__

    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        training_forward = torch.is_grad_enabled() and not in_backward_pass()
        if (direct_max_tokens > 0 or selective_max_tokens > 0 or high_max_tokens > 0) and training_forward:
            hs = _extract_hidden_tensor(function, args, kwargs)
            if hs is not None and _is_direct_eligible_tensor(hs) and hs.shape[-1] > 0:
                local_tokens = hs.numel() // hs.shape[-1]
                num_tokens = _resolve_rank_uniform_tokens(local_tokens, hs.device, token_sync_spec)
                if direct_max_tokens > 0 and num_tokens <= direct_max_tokens:
                    _GC_HITS["direct_hits"] += 1
                    return function(*args, **kwargs)
                if selective_max_tokens > 0 and num_tokens <= selective_max_tokens:
                    _GC_HITS["selective_direct_hits"] += 1
                    return function(*args, **kwargs)
                if high_max_tokens > 0 and num_tokens <= high_max_tokens:
                    _GC_HITS["high_direct_hits"] += 1
                    return function(*args, **kwargs)
        if training_forward:
            _GC_HITS["checkpoint_hits"] += 1
        scope = RecomputeScope()

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        return inner(in_scope, *args, **kwargs)

    scoped._ep_scoped = True
    scoped._direct_max_tokens = direct_max_tokens
    scoped._selective_max_tokens = selective_max_tokens
    scoped._high_max_tokens = high_max_tokens
    scoped._token_sync_spec = token_sync_spec
    return scoped


def install_recompute_scopes(
    model,
    *,
    direct_max_tokens: int = 0,
    selective_max_tokens: int = 0,
    high_max_tokens: int = 0,
    high_max_layers: int = 0,
    high_mamba_max_layers: int = 0,
    token_sync_spec: tuple[object, int] | None = None,
) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``. Returns the checkpoint functions now scoped,
    already-scoped ones included, so a caller re-enabling GC can tell scopes in place from no checkpoint function."""
    checkpointed = [
        module for module in model.modules() if getattr(module, "_gradient_checkpointing_func", None) is not None
    ]
    # Selective and high-tier budgeted checkpointing only apply to hybrid models that have heavy Mamba-2 layers to keep
    # checkpointed; pure-Transformer models have no heavy subset to separate and must not silently bypass GC.
    has_heavy = any(_is_heavy_checkpoint_layer(m) for m in checkpointed)
    apply_selective = selective_max_tokens > 0 and has_heavy
    apply_high = (
        has_heavy
        and high_max_tokens > max(direct_max_tokens, selective_max_tokens)
        and (high_max_layers > 0 or high_mamba_max_layers > 0)
    )
    high_selected: set[int] = set()
    if apply_high:
        if high_max_layers > 0:
            non_heavy = [m for m in checkpointed if not _is_heavy_checkpoint_layer(m)]
            attn_layers = [m for m in non_heavy if _is_attention_layer(m)]
            other_layers = [m for m in non_heavy if not _is_attention_layer(m)]
            # Back-load MoE direct layers so highest-index layers free activations first during backward
            # before any lower checkpointed MoE layer allocates recompute intermediates.
            high_selected.update(id(m) for m in (attn_layers + list(reversed(other_layers)))[:high_max_layers])
        if high_mamba_max_layers > 0:
            heavy_layers = [m for m in checkpointed if _is_heavy_checkpoint_layer(m)]
            high_selected.update(id(m) for m in heavy_layers[:high_mamba_max_layers])

    for module in checkpointed:
        inner = module._gradient_checkpointing_func
        is_heavy = _is_heavy_checkpoint_layer(module)
        layer_selective = selective_max_tokens if (apply_selective and not is_heavy) else 0
        layer_high = high_max_tokens if id(module) in high_selected else 0
        module._gradient_checkpointing_func = scoped_checkpoint_func(
            inner,
            direct_max_tokens=direct_max_tokens,
            selective_max_tokens=layer_selective,
            high_max_tokens=layer_high,
            token_sync_spec=token_sync_spec,
        )
    return len(checkpointed)


def _split_enable_kwargs(
    gradient_checkpointing_kwargs: dict | None, every_n_layers: int = 1, offload: bool = False
) -> tuple[dict | None, int, bool]:
    """Left in the checkpoint kwargs they would reach ``torch.utils.checkpoint`` and fail the first recompute (TRL's
    re-enable passes the args dict unchanged)."""
    kwargs = dict(gradient_checkpointing_kwargs or {})
    every_n_layers = kwargs.pop("every_n_layers", every_n_layers)
    offload = kwargs.pop("offload", offload)
    return kwargs or None, every_n_layers, offload


def _scoped_enable(
    model: nn.Module,
    enable: Callable,
    kwargs_name: str,
    *,
    direct_max_tokens: int = 0,
    selective_max_tokens: int = 0,
    high_max_tokens: int = 0,
    high_max_layers: int = 0,
    high_mamba_max_layers: int = 0,
    token_sync_spec: tuple[object, int] | None = None,
) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        result = enable(**{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
        install_recompute_scopes(
            model,
            direct_max_tokens=direct_max_tokens,
            selective_max_tokens=selective_max_tokens,
            high_max_tokens=high_max_tokens,
            high_max_layers=high_max_layers,
            high_mamba_max_layers=high_mamba_max_layers,
            token_sync_spec=token_sync_spec,
        )
        return result

    enable_with_scopes._ep_scoped = True
    enable_with_scopes._direct_max_tokens = direct_max_tokens
    enable_with_scopes._selective_max_tokens = selective_max_tokens
    enable_with_scopes._high_max_tokens = high_max_tokens
    enable_with_scopes._high_max_layers = high_max_layers
    enable_with_scopes._high_mamba_max_layers = high_mamba_max_layers
    enable_with_scopes._token_sync_spec = token_sync_spec
    return enable_with_scopes


def _rescope_on_reenable(
    model: nn.Module,
    *,
    direct_max_tokens: int = 0,
    selective_max_tokens: int = 0,
    high_max_tokens: int = 0,
    high_max_layers: int = 0,
    high_mamba_max_layers: int = 0,
    token_sync_spec: tuple[object, int] | None = None,
) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is None:
            continue
        if getattr(enable, "_ep_scoped", False):
            if (
                getattr(enable, "_direct_max_tokens", 0) == direct_max_tokens
                and getattr(enable, "_selective_max_tokens", 0) == selective_max_tokens
                and getattr(enable, "_high_max_tokens", 0) == high_max_tokens
                and getattr(enable, "_high_max_layers", 0) == high_max_layers
                and getattr(enable, "_high_mamba_max_layers", 0) == high_mamba_max_layers
                and getattr(enable, "_token_sync_spec", None) == token_sync_spec
            ):
                continue
            enable = enable.__wrapped__
        setattr(
            model,
            method,
            _scoped_enable(
                model,
                enable,
                kwargs_name,
                direct_max_tokens=direct_max_tokens,
                selective_max_tokens=selective_max_tokens,
                high_max_tokens=high_max_tokens,
                high_max_layers=high_max_layers,
                high_mamba_max_layers=high_mamba_max_layers,
                token_sync_spec=token_sync_spec,
            ),
        )


def enable_scoped_gradient_checkpointing(
    model: nn.Module,
    *,
    gradient_checkpointing_kwargs: dict,
    direct_max_tokens: int = 0,
    selective_max_tokens: int = 0,
    high_max_tokens: int = 0,
    high_max_layers: int = 0,
    high_mamba_max_layers: int = 0,
    token_sync_spec: tuple[object, int] | None = None,
) -> None:
    """An EP layer replays its DeepEP dispatch/combine from the scope, as a fresh all-to-all in the recompute would
    invalidate the handle the first pass's backward still holds."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__} has no "
            f"gradient_checkpointing_enable(): the EP path has already disabled HF Trainer's own GC "
            f"setup, so returning here would train with NO gradient checkpointing at the memory "
            f"profile of a run that asked for it. Disable gradient_checkpointing for this model."
        )

    kwargs, every_n_layers, offload = _split_enable_kwargs(gradient_checkpointing_kwargs)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=kwargs, every_n_layers=every_n_layers, offload=offload
    )
    scoped = install_recompute_scopes(
        model,
        direct_max_tokens=direct_max_tokens,
        selective_max_tokens=selective_max_tokens,
        high_max_tokens=high_max_tokens,
        high_max_layers=high_max_layers,
        high_mamba_max_layers=high_mamba_max_layers,
        token_sync_spec=token_sync_spec,
    )
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(
        model,
        direct_max_tokens=direct_max_tokens,
        selective_max_tokens=selective_max_tokens,
        high_max_tokens=high_max_tokens,
        high_max_layers=high_max_layers,
        high_mamba_max_layers=high_mamba_max_layers,
        token_sync_spec=token_sync_spec,
    )
    selective_layers = sum(
        1
        for module in model.modules()
        if getattr(getattr(module, "_gradient_checkpointing_func", None), "_selective_max_tokens", 0) > 0
    )
    high_layers = sum(
        1
        for module in model.modules()
        if getattr(getattr(module, "_gradient_checkpointing_func", None), "_high_max_tokens", 0) > 0
    )
    high_mamba_layers = sum(
        1
        for module in model.modules()
        if _is_heavy_checkpoint_layer(module)
        and getattr(getattr(module, "_gradient_checkpointing_func", None), "_high_max_tokens", 0) > 0
    )
    extras = ""
    if direct_max_tokens > 0:
        extras += f", direct_max_tokens={direct_max_tokens}"
    if selective_max_tokens > 0 and selective_layers > 0:
        extras += f", selective_max_tokens={selective_max_tokens} ({selective_layers}/{scoped} layers)"
    if high_max_tokens > 0 and high_layers > 0:
        mamba_note = f", {high_mamba_layers} mamba" if high_mamba_layers > 0 else ""
        extras += f", high_max_tokens={high_max_tokens} ({high_layers}/{scoped} layers{mamba_note})"
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules "
        f"(kwargs={kwargs}, every_n_layers={every_n_layers}{extras})"
    )


def patch_layer_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner.forward`` with ``forward``. transformers checkpoints a ``GradientCheckpointingLayer`` inside the
    wrapper its ``__init_subclass__`` puts around the class's ``forward``, and only while that wrapper is the class's
    outermost ``forward``. A bare replacement on such a layer therefore runs it unchecked with no error, so the
    replacement is wrapped the same way, and the wrapper it replaces passes through as an inner one."""
    owner.forward = forward
    if issubclass(owner, GradientCheckpointingLayer):
        GradientCheckpointingLayer.__init_subclass__.__func__(owner)


def _declares_non_reentrant(checkpoint_func: Callable) -> bool:
    """Read through :func:`scoped_checkpoint_func` to the ``partial`` transformers installs. A function that declares
    nothing counts as reentrant, as the input it then gets changes no gradient under a non-reentrant one."""
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


@functools.cache
def _first_forward_param(cls: type) -> str | None:
    params = inspect.signature(cls.forward).parameters
    it = iter(params)
    first = next(it, None)
    return next(it, None) if first == "self" else first


def _with_gradient_carrying_input(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A reentrant checkpoint's outputs carry a gradient only if a positional input does. transformers' input-grad hook
    gives that to the text embedding and to a tower declaring ``get_input_embeddings``; any other layer behind frozen
    modules, a tower block behind its patch embedding above all, would keep its trainable parameters at no gradient, and
    a frozen one would drop a gradient arriving in another argument. A hidden state passed by keyword moves to the
    positional slot it names, and a detached alias leaves the caller's tensor out of the graph. A layer with nothing
    trainable and no gradient arriving takes no new input."""
    if any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return args, kwargs
    if _declares_non_reentrant(layer._gradient_checkpointing_func):
        return args, kwargs
    if not args:
        first_parameter = _first_forward_param(type(layer))
        if isinstance(kwargs.get(first_parameter), torch.Tensor):
            args = (kwargs[first_parameter],)
            kwargs = {name: value for name, value in kwargs.items() if name != first_parameter}
            if args[0].requires_grad:
                return args, kwargs
    arriving = any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in tree_leaves((args, kwargs)))
    if not arriving and not any(param.requires_grad for param in layer.parameters()):
        return args, kwargs
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :]), kwargs
    raise ValueError(
        f"{type(layer).__name__} trains or takes a gradient under reentrant gradient checkpointing, and takes no "
        f"floating tensor as its first argument or positionally, so its checkpoint's outputs could carry no gradient. "
        f"Pass its hidden state positionally, or train it without gradient checkpointing."
    )


_stock_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_stock_layer_call)
def _call_with_gradient_carrying_input(self, *args, **kwargs):
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        args, kwargs = _with_gradient_carrying_input(self, args, kwargs)
    return _stock_layer_call(self, *args, **kwargs)


# At import, as every trainer imports this module and every transformers layer that checkpoints itself runs this call.
GradientCheckpointingLayer.__call__ = _call_with_gradient_carrying_input


_DENSE_VRAM_CACHE: dict[int, int] = {}


def _device_total_vram_bytes(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _DENSE_VRAM_CACHE.get(idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(idx).total_memory)
        _DENSE_VRAM_CACHE[idx] = total
    return total


_H200_SINGLE_GPU_VRAM_THRESHOLD_BYTES = int(135.0 * (1024**3))
_H200_SINGLE_GPU_DEFAULT_RESERVE_GIB = 9.5


def _dense_gc_reserve_gib(
    default: float = 13.0,
    *,
    total_vram_bytes: int | None = None,
    is_fsdp: bool = False,
    device: torch.device | None = None,
) -> float:
    """Single-GPU dense HBM-budgeted GC safety reserve (GiB), overridable via ``HALO_DENSE_GC_RESERVE_GIB``.

    On ``>= 135 GiB`` single-GPU / non-FSDP devices (e.g. H200 141 GiB), lowers the default reserve from ``13.0``
    to ``9.5`` GiB so ~2-4 more layers stay uncheckpointed while keeping safe HBM margin at 16k and 32k; retains
    ``13.0`` GiB on ``< 135 GiB`` GPUs, FSDP2, or multi-GPU setups.
    """
    effective_default = float(default)
    is_multi_gpu = dist.is_initialized() and dist.get_world_size() > 1
    if not is_fsdp and not is_multi_gpu and effective_default == 13.0:
        vram = total_vram_bytes
        if vram is None and torch.cuda.is_available():
            try:
                dev = (
                    torch.device(device)
                    if device is not None
                    else torch.device("cuda", torch.cuda.current_device())
                )
                vram = _device_total_vram_bytes(dev)
            except Exception:
                vram = None
        if vram is not None and int(vram) >= _H200_SINGLE_GPU_VRAM_THRESHOLD_BYTES:
            effective_default = _H200_SINGLE_GPU_DEFAULT_RESERVE_GIB
    return env_float("HALO_DENSE_GC_RESERVE_GIB", effective_default)


def estimate_dense_layer_activation_bytes(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    q_dim: int,
    elem_bytes: int = 2,
    *,
    fused_lora: bool = False,
    memopt_swiglu: bool | None = None,
) -> int:
    """Conservative per-layer activation footprint (bytes) for an uncheckpointed dense decoder layer."""
    if fused_lora:
        use_memopt = muse_glimmer_memopt_swiglu_enabled() if memopt_swiglu is None else bool(memopt_swiglu)
        if use_memopt:
            elems_per_token = 7 * hidden_size + 2 * intermediate_size + 5 * q_dim
        else:
            elems_per_token = 7 * hidden_size + (13 * intermediate_size) // 4 + 6 * q_dim
    else:
        use_memopt = bool(memopt_swiglu) if memopt_swiglu is not None else False
        if use_memopt:
            elems_per_token = 10 * hidden_size + (5 * intermediate_size) // 2 + 5 * q_dim
        else:
            elems_per_token = 12 * hidden_size + (7 * intermediate_size) // 2 + 6 * q_dim
    return max(1, int(num_tokens)) * max(1, elems_per_token) * max(2, int(elem_bytes))


def estimate_dense_mlp_only_activation_bytes(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    elem_bytes: int = 2,
    *,
    memopt_swiglu: bool = True,
    fused_lora: bool = False,
) -> int:
    """Conservative per-layer activation footprint (bytes) for MLP-direct + Attn-checkpointed execution."""
    if memopt_swiglu:
        inter_elems = (17 * intermediate_size) // 8 if fused_lora else (5 * intermediate_size) // 2
        elems_per_token = 5 * hidden_size + inter_elems
    else:
        elems_per_token = 5 * hidden_size + (7 * intermediate_size) // 2
    return max(1, int(num_tokens)) * max(1, elems_per_token) * max(2, int(elem_bytes))


def dense_budgeted_gc_fsdp_enabled() -> bool:
    """Dynamic toggle for HBM-budgeted direct layers on FSDP2-wrapped dense decoder stacks."""
    return env_flag("HALO_DENSE_BUDGETED_GC_FSDP", True)


def _stack_is_fsdp(stack: Sequence[nn.Module]) -> bool:
    """True when any layer in ``stack`` is an FSDP2 ``FSDPModule`` or carries sharded ``DTensor`` parameters."""
    for layer in stack:
        if isinstance(layer, FSDPModule):
            return True
        for param in layer.parameters():
            if isinstance(param, DTensor):
                return True
    return False


def estimate_fsdp_transient_overhead_bytes(stack: Sequence[nn.Module]) -> int:
    """Conservative FSDP2 transient shard/all-gather/reduce-scatter buffer overhead (bytes) for ``stack``.

    Accounts for the difference between Layer 0's ``memory_allocated()`` and peak backward HBM:
    - Under ``SHARD_GRAD_OP`` (``reshard_after_forward=False``), all layers remain unsharded across forward
      until post-backward, plus active-unit gradient and reduce-scatter buffers.
    - Under ``FULL_SHARD`` (``reshard_after_forward=True``), only a small rolling window of shard units
      (current + prefetch + reduce-scatter) plus local sharded grads and head buffers coexist in HBM.
    """
    if not stack or not _stack_is_fsdp(stack):
        return 0

    seen_params: set[int] = set()
    full_bytes = 0
    local_bytes = 0
    group_bytes: dict[int, int] = {}
    group_reshard: dict[int, bool] = {}

    for layer in stack:
        layer_full = 0
        for param in layer.parameters():
            pid = id(param)
            if pid in seen_params:
                continue
            seen_params.add(pid)
            eb = max(1, int(param.element_size()))
            p_full = int(param.numel()) * eb
            p_local = int(param._local_tensor.numel() if isinstance(param, DTensor) else param.numel()) * eb
            full_bytes += p_full
            local_bytes += p_local
            layer_full += p_full
        if isinstance(layer, FSDPModule):
            state = layer._get_fsdp_state()
            group = getattr(state, "_fsdp_param_group", None)
            if group is not None:
                gid = id(group)
                group_bytes[gid] = group_bytes.get(gid, 0) + layer_full
                group_reshard[gid] = bool(getattr(group, "reshard_after_forward", False))

    if full_bytes <= 0:
        return 0

    if group_bytes:
        max_unit_bytes = max(group_bytes.values())
        all_reshard_after_forward = all(group_reshard.values())
    else:
        max_unit_bytes = max(1, full_bytes // max(1, len(stack)))
        all_reshard_after_forward = False

    if all_reshard_after_forward:
        head_and_slack = min(4 * (1024**3), local_bytes)
        return int(min(full_bytes + 2 * max_unit_bytes, local_bytes + 6 * max_unit_bytes + head_and_slack))
    # Under SHARD_GRAD_OP, local_bytes is already included in alloc_now; account for the remaining unsharded
    # full weights plus 2 prefetch units and up to 4 GiB head/FLCE slack.
    head_and_slack = min(4 * (1024**3), local_bytes)
    return int(max(0, full_bytes - local_bytes) + 2 * max_unit_bytes + head_and_slack)


def compute_dense_direct_layer_count(
    num_layers: int,
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    q_dim: int,
    total_vram_bytes: int,
    allocated_bytes: int,
    *,
    reserve_gib: float = 14.0,
    elem_bytes: int = 2,
    fused_lora: bool = False,
    memopt_swiglu: bool | None = None,
    extra_overhead_bytes: int = 0,
) -> int:
    """Return how many decoder layers (0..``num_layers``) safely run without checkpoint recomputation.

    Accounts for the saved boundary ``hidden_states`` of all checkpointed layers, one active layer's
    backward/recompute workspace, and any ``extra_overhead_bytes`` (such as FSDP2 transient shard buffers)
    so long contexts (16k/32k/49k) and 8x-GPU FSDP2 runs stay OOM-free.
    """
    if num_layers <= 0 or num_tokens <= 0:
        return 0
    reserve_bytes = int(max(0.0, float(reserve_gib)) * (1024**3))
    overhead = max(0, int(extra_overhead_bytes))
    avail_bytes = max(0, int(total_vram_bytes) - int(allocated_bytes) - overhead - reserve_bytes)
    if avail_bytes <= 0:
        return 0
    eb = max(2, int(elem_bytes))
    per_layer = estimate_dense_layer_activation_bytes(
        num_tokens,
        hidden_size,
        intermediate_size,
        q_dim,
        elem_bytes=eb,
        fused_lora=fused_lora,
        memopt_swiglu=memopt_swiglu,
    )
    ckpt_input_bytes = max(1, int(num_tokens)) * max(1, int(hidden_size)) * eb
    fixed_bytes = int(num_layers) * ckpt_input_bytes + per_layer
    if avail_bytes <= fixed_bytes:
        return 0
    delta_per_direct = max(1, per_layer - ckpt_input_bytes)
    return min(int(num_layers), (avail_bytes - fixed_bytes) // delta_per_direct)


def compute_dense_layer_budget(
    num_layers: int,
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    q_dim: int,
    total_vram_bytes: int,
    allocated_bytes: int,
    *,
    reserve_gib: float = 13.0,
    elem_bytes: int = 2,
    fused_lora: bool = False,
    memopt_swiglu: bool | None = None,
    extra_overhead_bytes: int = 0,
    is_fsdp: bool = False,
    supports_selective_attn_ckpt: bool = False,
) -> tuple[int, int, bool]:
    """Compute ``(k_full_direct, k_mlp_direct, save_xdrop)`` for a dense decoder stack.

    Maximizes saved backward recompute FLOPs within VRAM budget:
    - When all layers fit full-direct on single-GPU, checks whether forward ``x_drop`` caching fits with
      10 GiB headroom (eliminating backward Philox recompute at 1k/2k/4k).
    - When not all layers fit full-direct and ``supports_selective_attn_ckpt`` is True (single-GPU or FSDP2),
      fills MLP-direct (Attn-checkpointed) layers first and upgrades leftover headroom to full-direct.
    """
    if num_layers <= 0 or num_tokens <= 0:
        return 0, 0, False
    if memopt_swiglu is not None:
        use_memopt = bool(memopt_swiglu)
    elif fused_lora:
        use_memopt = muse_glimmer_memopt_swiglu_enabled()
    elif supports_selective_attn_ckpt:
        use_memopt = muse_glimmer_memopt_swiglu_dense_enabled()
    else:
        use_memopt = False
    k_full_direct = compute_dense_direct_layer_count(
        num_layers,
        num_tokens,
        hidden_size,
        intermediate_size,
        q_dim,
        total_vram_bytes,
        allocated_bytes,
        reserve_gib=reserve_gib,
        elem_bytes=elem_bytes,
        fused_lora=fused_lora,
        memopt_swiglu=use_memopt,
        extra_overhead_bytes=extra_overhead_bytes,
    )
    eb = max(2, int(elem_bytes))
    per_layer = estimate_dense_layer_activation_bytes(
        num_tokens,
        hidden_size,
        intermediate_size,
        q_dim,
        elem_bytes=eb,
        fused_lora=fused_lora,
        memopt_swiglu=use_memopt,
    )
    if not is_fsdp and k_full_direct == num_layers:
        save_xdrop = False
        if fused_lora and env_flag("HALO_FUSED_LORA_SAVE_XDROP", True):
            xdrop_bytes = (
                int(num_layers)
                * int(num_tokens)
                * (5 * int(hidden_size) + int(q_dim) + int(intermediate_size))
                * eb
            )
            xdrop_margin_bytes = int(10.0 * (1024**3))
            save_xdrop = (
                int(allocated_bytes) + int(num_layers) * per_layer + xdrop_bytes + xdrop_margin_bytes
                <= int(total_vram_bytes)
            )
        return int(num_layers), 0, save_xdrop

    if (
        k_full_direct < num_layers
        and supports_selective_attn_ckpt
        and env_flag("HALO_MUSE_GLIMMER_SELECTIVE_ATTN_CKPT", True)
    ):
        reserve_bytes = int(max(0.0, float(reserve_gib)) * (1024**3))
        overhead = max(0, int(extra_overhead_bytes))
        avail_bytes = max(0, int(total_vram_bytes) - int(allocated_bytes) - overhead - reserve_bytes)
        ckpt_input_bytes = max(1, int(num_tokens)) * max(1, int(hidden_size)) * eb
        fixed_bytes = int(num_layers) * ckpt_input_bytes + per_layer
        if avail_bytes > fixed_bytes:
            rem_bytes = avail_bytes - fixed_bytes
            delta_full = max(1, per_layer - ckpt_input_bytes)
            mlp_only_bytes = estimate_dense_mlp_only_activation_bytes(
                num_tokens,
                hidden_size,
                intermediate_size,
                elem_bytes=eb,
                memopt_swiglu=use_memopt,
                fused_lora=fused_lora,
            )
            delta_mlp = max(1, mlp_only_bytes - ckpt_input_bytes)
            if delta_mlp < delta_full:
                n_mlp_cap = min(int(num_layers), rem_bytes // delta_mlp)
                leftover = rem_bytes - n_mlp_cap * delta_mlp
                delta_upgrade = max(1, delta_full - delta_mlp)
                n_upgrade = min(n_mlp_cap, leftover // delta_upgrade)
                return int(n_upgrade), int(n_mlp_cap - n_upgrade), False

    return int(k_full_direct), 0, False


def _layer_uses_fused_lora(layer: nn.Module) -> bool:
    """True when ``HALO_FUSED_LORA`` is enabled and the layer carries frozen-base PEFT LoRA projections."""
    if not fused_lora_enabled():
        return False
    for parent_attr, proj_attr in (("mlp", "gate_proj"), ("self_attn", "q_proj")):
        parent = getattr(layer, parent_attr, None)
        proj = getattr(parent, proj_attr, None) if parent is not None else None
        if (
            proj is not None
            and hasattr(proj, "base_layer")
            and hasattr(proj, "lora_A")
            and not getattr(proj, "merged", False)
            and not getattr(proj, "disable_adapters", False)
        ):
            base_weight = getattr(proj.base_layer, "weight", None)
            if isinstance(base_weight, torch.Tensor) and not base_weight.requires_grad:
                return True
    return False


def _infer_layer_dims(layer: nn.Module, hidden_size: int) -> tuple[int, int]:
    mlp = getattr(layer, "mlp", None)
    inter = getattr(mlp, "intermediate_size", None)
    if not isinstance(inter, int) or inter <= 0:
        gate_proj = getattr(mlp, "gate_proj", None)
        inter = getattr(gate_proj, "out_features", None)
    if not isinstance(inter, int) or inter <= 0:
        inter = hidden_size * 3

    attn = getattr(layer, "self_attn", None)
    q_proj = getattr(attn, "q_proj", None)
    q_dim = getattr(q_proj, "out_features", None)
    if not isinstance(q_dim, int) or q_dim <= 0:
        q_dim = hidden_size
    return int(inter), int(q_dim)


def _is_full_attention_layer(layer: nn.Module) -> bool:
    """True for layers whose self-attention uses full (non-sliding-window) quadratic attention."""
    attn = getattr(layer, "self_attn", None)
    return attn is not None and hasattr(attn, "sliding_window") and getattr(attn, "sliding_window", None) is None


def _select_priority_layer_sets(
    num_layers: int,
    k_full: int,
    k_mlp: int,
    full_attn_indices: Sequence[int],
) -> tuple[frozenset[int], frozenset[int]]:
    """Assign ``k_full`` full-direct and ``k_mlp`` MLP-direct layer indices, prioritizing full-attention layers
    first (eliminating O(T^2) attention recomputation) and back-loading remaining layers so highest indices free
    first during backward."""
    k_full = max(0, min(int(num_layers), int(k_full)))
    k_mlp = max(0, min(int(num_layers) - k_full, int(k_mlp)))
    if k_full >= num_layers:
        return frozenset(range(num_layers)), frozenset()

    full_attn_valid = [i for i in full_attn_indices if 0 <= i < num_layers]
    full_attn_set = set(full_attn_valid)
    full_order = list(reversed(full_attn_valid)) + [
        i for i in range(num_layers - 1, -1, -1) if i not in full_attn_set
    ]
    full_sel = set(full_order[:k_full])
    mlp_candidates = [i for i in range(num_layers - 1, -1, -1) if i not in full_sel]
    mlp_sel = set(mlp_candidates[:k_mlp])
    return frozenset(full_sel), frozenset(mlp_sel)


def _select_interleaved_offload_sets(
    num_layers: int,
    k_full_hbm: int,
    k_mlp_hbm: int,
    n_offload: int,
    full_attn_indices: Sequence[int],
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Assign ``k_full_hbm`` full-direct, ``k_mlp_hbm`` HBM MLP-direct, and ``n_offload`` interleaved
    offloaded-MLP layer indices so PCIe DMA overlaps evenly with HBM-resident compute layers."""
    k_full_clamped = max(0, min(int(num_layers), int(k_full_hbm)))
    if k_full_clamped >= num_layers:
        return frozenset(range(num_layers)), frozenset(), frozenset()

    full_attn_valid = [i for i in full_attn_indices if 0 <= i < num_layers]
    full_attn_set = set(full_attn_valid)
    full_order = list(reversed(full_attn_valid)) + [
        i for i in range(num_layers - 1, -1, -1) if i not in full_attn_set
    ]
    full_sel = set(full_order[:k_full_clamped])

    pool = [i for i in range(num_layers) if i not in full_sel]
    n_offload_clamped = min(len(pool), max(0, int(n_offload)))
    offload_mlp_sel: set[int] = set()
    if n_offload_clamped > 0:
        pool_len = len(pool)
        for j in range(n_offload_clamped):
            pos = min(pool_len - 1, int((j + 0.5) * pool_len / n_offload_clamped))
            offload_mlp_sel.add(pool[pos])
        if len(offload_mlp_sel) < n_offload_clamped:
            for idx in pool:
                if idx not in offload_mlp_sel:
                    offload_mlp_sel.add(idx)
                    if len(offload_mlp_sel) == n_offload_clamped:
                        break

    rem_pool = [i for i in pool if i not in offload_mlp_sel]
    k_mlp_clamped = max(0, min(len(rem_pool), int(k_mlp_hbm)))
    mlp_sel = set(list(reversed(rem_pool))[:k_mlp_clamped])
    return frozenset(full_sel), frozenset(mlp_sel), frozenset(offload_mlp_sel)


class _DenseBudgetState:
    __slots__ = (
        "num_layers",
        "direct_start_idx",
        "offload_start_idx",
        "mlp_direct_start_idx",
        "full_attn_indices",
        "full_direct_indices",
        "mlp_direct_indices",
        "offload_mlp_indices",
        "offload_trigger_layer",
        "budget_logged_tokens",
        "reserve_gib",
        "stack",
        "is_fsdp",
        "fsdp_checked_after_wrap",
        "fsdp_overhead_bytes",
        "supports_selective_attn_ckpt",
        "offload_controller",
        "offload_logged",
    )

    def __init__(self, stack: Sequence[nn.Module], reserve_gib: float):
        self.stack = tuple(stack)
        self.num_layers = len(self.stack)
        self.direct_start_idx = self.num_layers
        self.offload_start_idx = self.num_layers
        self.mlp_direct_start_idx = self.num_layers
        self.full_attn_indices = tuple(i for i, layer in enumerate(self.stack) if _is_full_attention_layer(layer))
        self.full_direct_indices: frozenset[int] = frozenset()
        self.mlp_direct_indices: frozenset[int] = frozenset()
        self.offload_mlp_indices: frozenset[int] = frozenset()
        self.offload_trigger_layer: int = max(0, self.num_layers - 1)
        self.budget_logged_tokens: int = -1
        self.reserve_gib = reserve_gib
        self.is_fsdp = _stack_is_fsdp(self.stack)
        self.fsdp_checked_after_wrap = self.is_fsdp
        self.fsdp_overhead_bytes = estimate_fsdp_transient_overhead_bytes(self.stack) if self.is_fsdp else 0
        self.supports_selective_attn_ckpt = bool(self.stack) and all(
            getattr(layer, "_supports_halo_ckpt_attn_only", False)
            or type(layer).__name__ == "MuseGlimmerTextDecoderLayer"
            for layer in self.stack
        )
        self.offload_controller: AsyncPinnedOffloadController | None = None
        self.offload_logged = False


def _sync_fsdp_budget_max(num_tokens: int, alloc_now: int, device: torch.device) -> tuple[int, int]:
    """COLLECTIVE (world). Synchronize Layer-0 ``[num_tokens, alloc_now]`` MAX across FSDP ranks over the cached
    CPU Gloo group on CUDA so this 2-int metadata sync never stalls the CUDA stream or blocks FSDP AllGathers."""
    gloo_pg = _get_world_gloo_group() if device.type == "cuda" else None
    if gloo_pg is not None:
        sync_vec = torch.tensor([num_tokens, alloc_now], device="cpu", dtype=torch.int64)
        dist.all_reduce(sync_vec, op=dist.ReduceOp.MAX, group=gloo_pg)
    else:
        sync_vec = torch.tensor([num_tokens, alloc_now], device=device, dtype=torch.int64)
        dist.all_reduce(sync_vec, op=dist.ReduceOp.MAX)
    return int(sync_vec[0].item()), int(sync_vec[1].item())


def _make_dense_budget_checkpoint_func(
    inner: Callable,
    *,
    layer: nn.Module,
    layer_idx: int,
    state: _DenseBudgetState,
) -> Callable:
    if getattr(inner, "_dense_budget_wrapped", False):
        inner = inner.__wrapped__

    @functools.wraps(inner)
    def budgeted(function: Callable, *args, **kwargs):
        training_forward = torch.is_grad_enabled() and not in_backward_pass()
        if training_forward and env_flag("HALO_DENSE_ADAPTIVE_GC", True):
            hs = _extract_hidden_tensor(function, args, kwargs)
            if hs is not None and _is_direct_eligible_tensor(hs) and hs.shape[-1] > 0:
                if layer_idx == 0:
                    if not state.fsdp_checked_after_wrap:
                        state.fsdp_checked_after_wrap = True
                        if _stack_is_fsdp(state.stack):
                            state.is_fsdp = True
                            state.fsdp_overhead_bytes = estimate_fsdp_transient_overhead_bytes(state.stack)
                    if state.is_fsdp and not dense_budgeted_gc_fsdp_enabled():
                        state.direct_start_idx = state.num_layers
                        state.offload_start_idx = state.num_layers
                        state.mlp_direct_start_idx = state.num_layers
                        state.full_direct_indices = frozenset()
                        state.mlp_direct_indices = frozenset()
                        state.offload_mlp_indices = frozenset()
                        state.offload_trigger_layer = max(0, state.num_layers - 1)
                        set_lora_save_xdrop_active(False)
                    else:
                        hidden_size = int(hs.shape[-1])
                        num_tokens = int(hs.numel() // hidden_size)
                        inter_size, q_dim = _infer_layer_dims(layer, hidden_size)
                        total_vram = _device_total_vram_bytes(hs.device)
                        alloc_now = int(torch.cuda.memory_allocated(hs.device))
                        if state.is_fsdp and dist.is_initialized() and dist.get_world_size() > 1:
                            num_tokens, alloc_now = _sync_fsdp_budget_max(num_tokens, alloc_now, hs.device)
                        max_override = env_int("HALO_DENSE_GC_MAX_DIRECT_LAYERS", -1)
                        effective_reserve = (
                            env_float("HALO_DENSE_GC_FSDP_RESERVE_GIB", max(14.0, float(state.reserve_gib)))
                            if state.is_fsdp
                            else state.reserve_gib
                        )
                        use_fused_lora = _layer_uses_fused_lora(layer)
                        k_full, k_mlp, save_xdrop = compute_dense_layer_budget(
                            state.num_layers,
                            num_tokens,
                            hidden_size,
                            inter_size,
                            q_dim,
                            total_vram,
                            alloc_now,
                            reserve_gib=effective_reserve,
                            elem_bytes=hs.element_size(),
                            fused_lora=use_fused_lora,
                            extra_overhead_bytes=state.fsdp_overhead_bytes if state.is_fsdp else 0,
                            is_fsdp=state.is_fsdp,
                            supports_selective_attn_ckpt=state.supports_selective_attn_ckpt,
                        )
                        if max_override >= 0:
                            k_full = min(k_full, max_override)
                            k_mlp = min(k_mlp, max(0, max_override - k_full))
                            if k_full < state.num_layers:
                                save_xdrop = False
                        if state.is_fsdp:
                            save_xdrop = False
                        set_lora_save_xdrop_active(save_xdrop)
                        state.direct_start_idx = state.num_layers - k_full
                        state.offload_start_idx = state.direct_start_idx
                        state.mlp_direct_start_idx = max(0, state.direct_start_idx - k_mlp)
                        state.full_direct_indices, state.mlp_direct_indices = _select_priority_layer_sets(
                            state.num_layers, k_full, k_mlp, state.full_attn_indices
                        )
                        state.offload_mlp_indices = frozenset()
                        state.offload_trigger_layer = max(0, state.num_layers - 1)

                        # When overflow layers would fall back to full checkpoint recomputation, stream ONLY
                        # those overflow layers' large selective-MLP activations to pinned host RAM, interleaved
                        # evenly with HBM-resident layers so PCIe DMA overlaps with compute across the stack.
                        has_ckpt_overflow = (k_full + k_mlp) < state.num_layers
                        upgrade_attn = (
                            k_full < state.num_layers
                            and (k_full + k_mlp) == state.num_layers
                            and env_flag("HALO_DENSE_ACTIVATION_OFFLOAD_UPGRADE_ATTN", False)
                        )
                        offload_allowed = (
                            k_full < state.num_layers
                            and (has_ckpt_overflow or upgrade_attn)
                            and max_override < 0
                            and dense_activation_offload_enabled()
                            and (not state.is_fsdp or dense_activation_offload_fsdp_enabled())
                            and total_vram >= int(75.0 * (1024**3))
                        )
                        if offload_allowed:
                            local_ws = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
                            if state.is_fsdp and dist.is_initialized():
                                local_ws = max(local_ws, dist.get_world_size())
                            host_budget = default_host_offload_budget_bytes(local_world_size=local_ws)
                            if host_budget > 0:
                                eb = hs.element_size()
                                gu_only_mode = state.supports_selective_attn_ckpt and use_fused_lora
                                if gu_only_mode:
                                    est_offload_bytes = max(1, num_tokens) * (2 * inter_size) * eb
                                    min_tensor_bytes = gu_only_min_tensor_bytes(num_tokens, hidden_size, eb)
                                else:
                                    est_offload_bytes = estimate_dense_layer_activation_bytes(
                                        num_tokens,
                                        hidden_size,
                                        inter_size,
                                        q_dim,
                                        elem_bytes=eb,
                                        fused_lora=use_fused_lora,
                                    )
                                    min_tensor_bytes = activation_offload_min_bytes()
                                prefetch_hbm_need = (4 if gu_only_mode else 3) * est_offload_bytes
                                max_possible_offload = min(
                                    state.num_layers, host_budget // max(1, est_offload_bytes)
                                )
                                avail_hbm = max(
                                    0,
                                    total_vram
                                    - alloc_now
                                    - (state.fsdp_overhead_bytes if state.is_fsdp else 0)
                                    - int(effective_reserve * (1024**3)),
                                )
                                k_full_hbm = 0
                                k_mlp_hbm = 0
                                n_offload = 0
                                if gu_only_mode and max_possible_offload > 0:
                                    use_memopt = muse_glimmer_memopt_swiglu_enabled()
                                    per_full = estimate_dense_layer_activation_bytes(
                                        num_tokens,
                                        hidden_size,
                                        inter_size,
                                        q_dim,
                                        elem_bytes=eb,
                                        fused_lora=True,
                                        memopt_swiglu=use_memopt,
                                    )
                                    per_mlp = estimate_dense_mlp_only_activation_bytes(
                                        num_tokens,
                                        hidden_size,
                                        inter_size,
                                        elem_bytes=eb,
                                        memopt_swiglu=use_memopt,
                                        fused_lora=True,
                                    )
                                    ckpt_input_bytes = max(1, num_tokens) * max(1, hidden_size) * eb
                                    fixed_bytes = state.num_layers * ckpt_input_bytes + per_full
                                    delta_full = max(1, per_full - ckpt_input_bytes)
                                    delta_mlp = max(1, per_mlp - ckpt_input_bytes)
                                    # Account for non-gu per-layer HBM residuals (rstd, h_norm, LoRA-A, d_drop slack)
                                    # and cap PCIe offload count while preserving an HBM-resident mlp_direct floor.
                                    residual_slack_bytes = int(0.18 * (1024**3))
                                    delta_offload_hbm = max(
                                        64 * 1024 * 1024,
                                        per_mlp - est_offload_bytes - ckpt_input_bytes + residual_slack_bytes,
                                    )
                                    max_offload_cap = max(
                                        0, env_int("HALO_DENSE_ACTIVATION_OFFLOAD_MAX_LAYERS", 24)
                                    )
                                    min_hbm_cfg = env_int("HALO_DENSE_ACTIVATION_OFFLOAD_MIN_HBM_LAYERS", -1)
                                    base_hbm_layers = k_full + k_mlp
                                    if base_hbm_layers <= 0:
                                        min_hbm_floor = 0
                                    elif min_hbm_cfg >= 0:
                                        min_hbm_floor = min(base_hbm_layers, min_hbm_cfg)
                                    else:
                                        min_hbm_floor = min(base_hbm_layers, max(4, base_hbm_layers // 2))
                                    upper_offload = (
                                        min(max_possible_offload, max_offload_cap)
                                        if max_offload_cap > 0
                                        else max_possible_offload
                                    )
                                    avail_after_fixed = avail_hbm - fixed_bytes - prefetch_hbm_need
                                    best_plan: tuple[tuple[int, int, int], int, int, int] | None = None
                                    if avail_after_fixed > 0:
                                        for cand_off in range(1, upper_offload + 1):
                                            rem_hbm = avail_after_fixed - cand_off * delta_offload_hbm
                                            if rem_hbm < 0:
                                                break
                                            n_hbm_cap = min(state.num_layers - cand_off, rem_hbm // delta_mlp)
                                            if n_hbm_cap < min_hbm_floor:
                                                continue
                                            leftover = rem_hbm - n_hbm_cap * delta_mlp
                                            delta_upgrade = max(1, delta_full - delta_mlp)
                                            cand_full = (
                                                min(n_hbm_cap, leftover // delta_upgrade)
                                                if delta_mlp < delta_full
                                                else 0
                                            )
                                            cand_mlp = n_hbm_cap - cand_full
                                            cand_total = cand_full + cand_mlp + cand_off
                                            if cand_total < (k_full + k_mlp) and not upgrade_attn:
                                                continue
                                            if cand_total == (k_full + k_mlp) and not upgrade_attn:
                                                continue
                                            # Maximize non-checkpointed layers, then minimize PCIe offload count.
                                            rank_key = (cand_total, -cand_off, cand_full)
                                            if best_plan is None or rank_key > best_plan[0]:
                                                best_plan = (rank_key, cand_full, cand_mlp, cand_off)
                                    if best_plan is not None:
                                        _, k_full_hbm, k_mlp_hbm, n_offload = best_plan
                                else:
                                    small_residual_bytes = max_possible_offload * 64 * 1024 * 1024
                                    if avail_hbm > prefetch_hbm_need + small_residual_bytes:
                                        k_full_hbm, k_mlp_hbm, _ = compute_dense_layer_budget(
                                            state.num_layers,
                                            num_tokens,
                                            hidden_size,
                                            inter_size,
                                            q_dim,
                                            total_vram,
                                            alloc_now,
                                            reserve_gib=effective_reserve
                                            + (prefetch_hbm_need + small_residual_bytes) / (1024**3),
                                            elem_bytes=eb,
                                            fused_lora=use_fused_lora,
                                            extra_overhead_bytes=state.fsdp_overhead_bytes if state.is_fsdp else 0,
                                            is_fsdp=state.is_fsdp,
                                            supports_selective_attn_ckpt=state.supports_selective_attn_ckpt,
                                        )
                                        n_rem = max(0, state.num_layers - k_full_hbm - k_mlp_hbm)
                                        n_offload = min(n_rem, host_budget // max(1, est_offload_bytes))
                                if n_offload > 0:
                                    if state.offload_controller is None:
                                        state.offload_controller = AsyncPinnedOffloadController(
                                            device=hs.device,
                                            host_budget_bytes=host_budget,
                                            min_tensor_bytes=min_tensor_bytes,
                                        )
                                    else:
                                        state.offload_controller.set_host_budget(host_budget)
                                        state.offload_controller.set_min_tensor_bytes(min_tensor_bytes)
                                    state.offload_controller.reset_step()
                                    (
                                        state.full_direct_indices,
                                        state.mlp_direct_indices,
                                        state.offload_mlp_indices,
                                    ) = _select_interleaved_offload_sets(
                                        state.num_layers,
                                        k_full_hbm,
                                        k_mlp_hbm,
                                        n_offload,
                                        state.full_attn_indices,
                                    )
                                    state.offload_trigger_layer = min(
                                        state.num_layers - 1, max(state.offload_mlp_indices) + 2
                                    )
                                    state.direct_start_idx = state.num_layers - len(state.full_direct_indices)
                                    state.offload_start_idx = max(
                                        0, state.direct_start_idx - len(state.offload_mlp_indices)
                                    )
                                    state.mlp_direct_start_idx = max(
                                        0, state.offload_start_idx - len(state.mlp_direct_indices)
                                    )
                                    if num_tokens != state.budget_logged_tokens:
                                        state.budget_logged_tokens = num_tokens
                                        state.offload_logged = True
                                        logger.info(
                                            "Dense interleaved activation_offload armed: num_layers=%d tokens=%d "
                                            "full_direct=%d mlp_direct=%d offload_mlp=%d ckpt=%d min_mb=%.0f "
                                            "host_budget=%.1fGiB",
                                            state.num_layers,
                                            num_tokens,
                                            len(state.full_direct_indices),
                                            len(state.mlp_direct_indices),
                                            len(state.offload_mlp_indices),
                                            state.num_layers
                                            - len(state.full_direct_indices)
                                            - len(state.mlp_direct_indices)
                                            - len(state.offload_mlp_indices),
                                            min_tensor_bytes / (1024 * 1024),
                                            host_budget / (1024**3),
                                        )
                        if not state.offload_mlp_indices and state.offload_controller is not None:
                            state.offload_controller.reset_step()
                        if not state.offload_mlp_indices and num_tokens != state.budget_logged_tokens:
                            state.budget_logged_tokens = num_tokens
                            full_attn_direct = sum(
                                1 for idx in state.full_attn_indices if idx in state.full_direct_indices
                            )
                            logger.info(
                                "Dense budgeted GC: num_layers=%d tokens=%d full_direct=%d (full_attn=%d) "
                                "mlp_direct=%d ckpt=%d save_xdrop=%s",
                                state.num_layers,
                                num_tokens,
                                len(state.full_direct_indices),
                                full_attn_direct,
                                len(state.mlp_direct_indices),
                                state.num_layers - len(state.full_direct_indices) - len(state.mlp_direct_indices),
                                save_xdrop,
                            )
                offload_active = bool(state.offload_mlp_indices) and state.offload_controller is not None
                if offload_active:
                    if layer_idx in state.offload_mlp_indices:
                        layer._halo_ckpt_attn_only = bool(state.supports_selective_attn_ckpt)
                        _GC_HITS["offload_direct_hits"] += 1
                        with state.offload_controller.offload_layer(layer_idx):
                            out = function(*args, **kwargs)
                    elif layer_idx in state.full_direct_indices:
                        layer._halo_ckpt_attn_only = False
                        _GC_HITS["direct_hits"] += 1
                        out = function(*args, **kwargs)
                    elif layer_idx in state.mlp_direct_indices:
                        layer._halo_ckpt_attn_only = True
                        _GC_HITS["selective_direct_hits"] += 1
                        out = function(*args, **kwargs)
                    else:
                        layer._halo_ckpt_attn_only = False
                        _GC_HITS["checkpoint_hits"] += 1
                        out = inner(function, *args, **kwargs)
                    if layer_idx == state.offload_trigger_layer:
                        first_t = (
                            out
                            if isinstance(out, torch.Tensor)
                            else (
                                out[0] if isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor) else None
                            )
                        )
                        if first_t is not None and first_t.requires_grad:
                            ctrl = state.offload_controller
                            first_t.register_hook(lambda grad, _c=ctrl: (_c.trigger_initial_prefetch(), grad)[1])
                    return out
                else:
                    if layer_idx in state.full_direct_indices:
                        layer._halo_ckpt_attn_only = False
                        _GC_HITS["direct_hits"] += 1
                        return function(*args, **kwargs)
                    if layer_idx in state.mlp_direct_indices:
                        layer._halo_ckpt_attn_only = True
                        _GC_HITS["selective_direct_hits"] += 1
                        return function(*args, **kwargs)
            elif layer_idx == 0:
                set_lora_save_xdrop_active(False)
        elif layer_idx == 0 and training_forward:
            set_lora_save_xdrop_active(False)
        if not in_backward_pass():
            layer._halo_ckpt_attn_only = False
        if training_forward:
            _GC_HITS["checkpoint_hits"] += 1
        return inner(function, *args, **kwargs)

    budgeted._dense_budget_wrapped = True
    return budgeted


def _rescope_dense_budget_on_reenable(model: nn.Module, *, reserve_gib: float) -> None:
    targets: list[nn.Module] = [model]
    inner_base = getattr(model, "base_model", None)
    if isinstance(inner_base, nn.Module) and inner_base is not model:
        targets.append(inner_base)
        inner_model = getattr(inner_base, "model", None)
        if isinstance(inner_model, nn.Module) and inner_model not in targets:
            targets.append(inner_model)
    for target in targets:
        for method, kwargs_name in (
            ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
            ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
        ):
            enable = getattr(target, method, None)
            if enable is None:
                continue
            if getattr(enable, "_dense_budget_reenable", False):
                continue

            @functools.wraps(enable)
            def wrapped_enable(
                checkpointing_kwargs=None,
                every_n_layers: int = 1,
                offload: bool = False,
                _orig=enable,
                _kw_name=kwargs_name,
                **named,
            ):
                checkpointing_kwargs = named.pop(_kw_name, checkpointing_kwargs)
                kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
                res = _orig(**{_kw_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
                install_dense_budgeted_gc(model, reserve_gib=reserve_gib, hook_reenable=False)
                return res

            wrapped_enable._dense_budget_reenable = True
            setattr(target, method, wrapped_enable)


def install_dense_budgeted_gc(
    model: nn.Module,
    *,
    reserve_gib: float = 14.0,
    hook_reenable: bool = True,
) -> int:
    """Wrap each ``nn.ModuleList`` stack of checkpointed dense layers with per-step HBM-budgeted direct execution.

    Grouping by ``nn.ModuleList`` keeps vision encoder stacks independent from text decoder stacks on multimodal
    composites (e.g., Muse-Glimmer's 50-layer vision tower vs 52-layer text decoder).
    """
    wrapped = 0
    seen: set[int] = set()
    for module in model.modules():
        if not isinstance(module, nn.ModuleList):
            continue
        stack = [
            child
            for child in module
            if getattr(child, "_gradient_checkpointing_func", None) is not None and id(child) not in seen
        ]
        if not stack:
            continue
        if _stack_is_fsdp(stack) and not dense_budgeted_gc_fsdp_enabled():
            continue
        state = _DenseBudgetState(stack, reserve_gib=reserve_gib)
        for idx, layer in enumerate(stack):
            layer._gradient_checkpointing_func = _make_dense_budget_checkpoint_func(
                layer._gradient_checkpointing_func,
                layer=layer,
                layer_idx=idx,
                state=state,
            )
            seen.add(id(layer))
            wrapped += 1
    if hook_reenable:
        _rescope_dense_budget_on_reenable(model, reserve_gib=reserve_gib)
    return wrapped
