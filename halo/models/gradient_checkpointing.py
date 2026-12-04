"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward
replacement that keeps a transformers layer checkpointing."""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, ep_dispatch_capacity
from halo.distributed.expert_parallel.deepep.settings import EP_CAPACITY_DEDUP

logger = logging.getLogger(__name__)

_local = threading.local()

_GC_HITS: dict[str, int] = {
    "direct_hits": 0,
    "selective_direct_hits": 0,
    "high_direct_hits": 0,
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
    cached = capacity_scope.lookup(gid, top_k)
    if cached is not None:
        return cached
    cap = torch.tensor([local_tokens], device=device, dtype=torch.int64)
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
