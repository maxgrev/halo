"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward
replacement that keeps a transformers layer checkpointing."""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.kernels.fused_lora import (
    fused_lora_enabled,
    muse_glimmer_memopt_swiglu_enabled,
    set_lora_save_xdrop_active,
)
from halo.kernels.muse_glimmer import muse_glimmer_memopt_swiglu_dense_enabled
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

_local = threading.local()
_FSDP_BUDGET_SYNC_FN: Callable[[int, int, torch.device], tuple[int, int]] | None = None

_GC_HITS: dict[str, int] = {
    "direct_hits": 0,
    "selective_direct_hits": 0,
    "checkpoint_hits": 0,
}


def register_fsdp_budget_sync(fn: Callable[[int, int, torch.device], tuple[int, int]] | None) -> None:
    """Register the multi-rank FSDP Layer-0 ``(num_tokens, alloc_now)`` MAX reducer from ``halo.distributed.fsdp``."""
    global _FSDP_BUDGET_SYNC_FN
    _FSDP_BUDGET_SYNC_FN = fn


def get_checkpoint_scope_hits() -> dict[str, int]:
    """Snapshot of direct, selective-direct, and checkpointed layer dispatch counts."""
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


def scoped_checkpoint_func(inner: Callable) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all."""
    if getattr(inner, "_ep_scoped", False):
        return inner

    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        scope = RecomputeScope()

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        return inner(in_scope, *args, **kwargs)

    scoped._ep_scoped = True
    return scoped


def install_recompute_scopes(model) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``. Returns the checkpoint functions now scoped,
    already-scoped ones included, so a caller re-enabling GC can tell scopes in place from no checkpoint function."""
    checkpointed = [
        module for module in model.modules() if getattr(module, "_gradient_checkpointing_func", None) is not None
    ]
    for module in checkpointed:
        module._gradient_checkpointing_func = scoped_checkpoint_func(module._gradient_checkpointing_func)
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


def _scoped_enable(model: nn.Module, enable: Callable, kwargs_name: str) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        result = enable(**{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
        install_recompute_scopes(model)
        return result

    enable_with_scopes._ep_scoped = True
    return enable_with_scopes


def _rescope_on_reenable(model: nn.Module) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is not None and not getattr(enable, "_ep_scoped", False):
            setattr(model, method, _scoped_enable(model, enable, kwargs_name))


def enable_scoped_gradient_checkpointing(model: nn.Module, *, gradient_checkpointing_kwargs: dict) -> None:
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
    scoped = install_recompute_scopes(model)
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(model)
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules (kwargs={kwargs}, every_n_layers={every_n_layers})"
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


_dense_vram_cache: dict[int, int] = {}
_DEFAULT_SINGLE_GPU_RESERVE_GIB = 13.0
_DEFAULT_FSDP_RESERVE_GIB = 14.0


def _is_fsdp_module(mod: object) -> bool:
    """Structural check for an FSDP2-wrapped module without importing ``torch.distributed`` in ``halo.models``."""
    return callable(getattr(mod, "_get_fsdp_state", None))


def _is_dtensor(t: object) -> bool:
    """Structural check for a sharded ``DTensor`` without importing ``torch.distributed`` in ``halo.models``."""
    return (
        type(t) is not torch.Tensor
        and type(t) is not nn.Parameter
        and (hasattr(t, "_local_tensor") or hasattr(t, "device_mesh"))
    )


def _extract_hidden_tensor(function: Callable, args: tuple, kwargs: dict) -> torch.Tensor | None:
    """First floating >=2D tensor from positional args, kwargs['hidden_states'], or partial keywords."""
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.ndim >= 2 and arg.is_floating_point():
            return arg
    cand = kwargs.get("hidden_states")
    if isinstance(cand, torch.Tensor) and cand.ndim >= 2 and arg_is_float(cand):
        return cand
    if isinstance(function, functools.partial) and function.keywords:
        cand = function.keywords.get("hidden_states")
        if isinstance(cand, torch.Tensor) and cand.ndim >= 2 and arg_is_float(cand):
            return cand
    return None


def arg_is_float(tensor: torch.Tensor) -> bool:
    return tensor.is_floating_point()


def _is_direct_eligible_tensor(hs: torch.Tensor) -> bool:
    """Direct-grad bypass is gated to CUDA hidden states so CPU tests keep 2-pass checkpoint coverage."""
    return hs.is_cuda


def _device_total_vram_bytes(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _dense_vram_cache.get(idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(idx).total_memory)
        _dense_vram_cache[idx] = total
    return total


def dense_adaptive_gc_enabled() -> bool:
    """Dynamic toggle for HBM-budgeted direct & selective attention-only checkpointing on dense decoder stacks."""
    return env_flag("HALO_DENSE_ADAPTIVE_GC", True)


def dense_budgeted_gc_fsdp_enabled() -> bool:
    """True when HBM-budgeted direct layers on FSDP2-wrapped dense decoder stacks are enabled."""
    return dense_adaptive_gc_enabled()


def _dense_gc_reserve_gib(default: float = _DEFAULT_SINGLE_GPU_RESERVE_GIB) -> float:
    """Single-GPU dense HBM-budgeted GC safety reserve (GiB)."""
    return float(default)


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


def _stack_is_fsdp(stack: Sequence[nn.Module]) -> bool:
    """True when any layer in ``stack`` is an FSDP2 module or carries sharded ``DTensor`` parameters."""
    for layer in stack:
        if _is_fsdp_module(layer):
            return True
        for param in layer.parameters():
            if _is_dtensor(param):
                return True
    return False


def estimate_fsdp_transient_overhead_bytes(stack: Sequence[nn.Module]) -> int:
    """Conservative FSDP2 transient shard/all-gather/reduce-scatter buffer overhead (bytes) for ``stack``."""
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
            p_local = int(param._local_tensor.numel() if hasattr(param, "_local_tensor") else param.numel()) * eb
            full_bytes += p_full
            local_bytes += p_local
            layer_full += p_full
        if _is_fsdp_module(layer):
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
    reserve_gib: float = _DEFAULT_FSDP_RESERVE_GIB,
    elem_bytes: int = 2,
    fused_lora: bool = False,
    memopt_swiglu: bool | None = None,
    extra_overhead_bytes: int = 0,
) -> int:
    """Return how many decoder layers (0..``num_layers``) safely run without checkpoint recomputation."""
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
    reserve_gib: float = _DEFAULT_SINGLE_GPU_RESERVE_GIB,
    elem_bytes: int = 2,
    fused_lora: bool = False,
    memopt_swiglu: bool | None = None,
    extra_overhead_bytes: int = 0,
    is_fsdp: bool = False,
    supports_selective_attn_ckpt: bool = False,
) -> tuple[int, int, bool]:
    """Compute ``(k_full_direct, k_mlp_direct, save_xdrop)`` for a dense decoder stack."""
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
        if fused_lora and fused_lora_enabled():
            xdrop_bytes = (
                int(num_layers) * int(num_tokens) * (5 * int(hidden_size) + int(q_dim) + int(intermediate_size)) * eb
            )
            xdrop_margin_bytes = int(10.0 * (1024**3))
            save_xdrop = int(allocated_bytes) + int(num_layers) * per_layer + xdrop_bytes + xdrop_margin_bytes <= int(
                total_vram_bytes
            )
        return int(num_layers), 0, save_xdrop

    if k_full_direct < num_layers and supports_selective_attn_ckpt and dense_adaptive_gc_enabled():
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
    full_order = list(reversed(full_attn_valid)) + [i for i in range(num_layers - 1, -1, -1) if i not in full_attn_set]
    full_sel = set(full_order[:k_full])
    mlp_candidates = [i for i in range(num_layers - 1, -1, -1) if i not in full_sel]
    mlp_sel = set(mlp_candidates[:k_mlp])
    return frozenset(full_sel), frozenset(mlp_sel)


class _DenseBudgetState:
    __slots__ = (
        "budget_logged_tokens",
        "direct_start_idx",
        "fsdp_checked_after_wrap",
        "fsdp_overhead_bytes",
        "full_attn_indices",
        "full_direct_indices",
        "is_fsdp",
        "mlp_direct_indices",
        "mlp_direct_start_idx",
        "num_layers",
        "reserve_gib",
        "stack",
        "supports_selective_attn_ckpt",
    )

    def __init__(self, stack: Sequence[nn.Module], reserve_gib: float):
        self.stack = tuple(stack)
        self.num_layers = len(self.stack)
        self.direct_start_idx = self.num_layers
        self.mlp_direct_start_idx = self.num_layers
        self.full_attn_indices = tuple(i for i, layer in enumerate(self.stack) if _is_full_attention_layer(layer))
        self.full_direct_indices: frozenset[int] = frozenset()
        self.mlp_direct_indices: frozenset[int] = frozenset()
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
        if training_forward and dense_adaptive_gc_enabled():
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
                        state.mlp_direct_start_idx = state.num_layers
                        state.full_direct_indices = frozenset()
                        state.mlp_direct_indices = frozenset()
                        set_lora_save_xdrop_active(False)
                    else:
                        hidden_size = int(hs.shape[-1])
                        num_tokens = int(hs.numel() // hidden_size)
                        inter_size, q_dim = _infer_layer_dims(layer, hidden_size)
                        total_vram = _device_total_vram_bytes(hs.device)
                        alloc_now = int(torch.cuda.memory_allocated(hs.device))
                        sync_fn = _FSDP_BUDGET_SYNC_FN
                        if state.is_fsdp and sync_fn is not None and is_multi_rank_run():
                            num_tokens, alloc_now = sync_fn(num_tokens, alloc_now, hs.device)
                        effective_reserve = (
                            max(_DEFAULT_FSDP_RESERVE_GIB, float(state.reserve_gib))
                            if state.is_fsdp
                            else float(state.reserve_gib)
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
                        if state.is_fsdp:
                            save_xdrop = False
                        set_lora_save_xdrop_active(save_xdrop)
                        state.direct_start_idx = state.num_layers - k_full
                        state.mlp_direct_start_idx = max(0, state.direct_start_idx - k_mlp)
                        state.full_direct_indices, state.mlp_direct_indices = _select_priority_layer_sets(
                            state.num_layers, k_full, k_mlp, state.full_attn_indices
                        )
                        if num_tokens != state.budget_logged_tokens:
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
            if enable is None or getattr(enable, "_dense_budget_reenable", False):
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
    reserve_gib: float = _DEFAULT_FSDP_RESERVE_GIB,
    hook_reenable: bool = True,
) -> int:
    """Wrap each ``nn.ModuleList`` stack of checkpointed dense layers with per-step HBM-budgeted direct execution."""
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
