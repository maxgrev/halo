"""Lossless Dynamic Expert Parallelism Load Balancing (EPLB).

Periodically re-assigns logical experts to physical EP slots via deterministic LPT cardinality-constrained bin
packing and migrates expert parameters (plus optimizer state tensors and gradients) in-place across the EP group via
``dist.all_to_all_single``. Routing biases, load counters, and checkpoints stay in canonical logical expert space,
while DeepEP dispatch translates logical IDs through ``_eplb_l2p_dev`` with zero extra collectives per step.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_PREWARMED_EP_GROUPS: set[int] = set()


def eplb_enabled() -> bool:
    """Master switch for lossless dynamic Expert Parallelism Load Balancing."""
    return env_flag("HALO_EP_EPLB", True)


def prewarm_eplb_comm(model: nn.Module) -> int:
    """Pre-initialize NCCL ``ep_group`` communicators for EPLB ``all_to_all_single`` before peak activation HBM."""
    if not eplb_enabled() or not torch.cuda.is_available() or not dist.is_initialized():
        return 0
    warmed = 0
    for mod in model.modules():
        if not getattr(mod, "_eplb_supported", False):
            continue
        if not _is_eligible_eplb_layer(mod):
            continue
        up = getattr(mod, "up_proj", None)
        if up is None or not up.is_cuda:
            continue
        ep_group = getattr(mod, "ep_group", None)
        ep_size = int(getattr(mod, "ep_size", 1))
        if ep_group is None or ep_size <= 1:
            continue
        gid = id(ep_group)
        if gid in _PREWARMED_EP_GROUPS:
            continue
        send = torch.zeros(ep_size, dtype=torch.bfloat16, device=up.device)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=ep_group)
        del send, recv
        _PREWARMED_EP_GROUPS.add(gid)
        warmed += 1
    return warmed


def compute_balanced_expert_permutation(
    loads: Sequence[float],
    ep_size: int,
    experts_per_rank: int,
) -> tuple[list[int], list[int]]:
    """Deterministic LPT cardinality-constrained greedy bin packing of experts onto EP ranks.

    Sorts logical experts ``0..num_experts-1`` by ``(-float(loads[e]), e)`` and assigns each to the rank ``r`` with
    fewer than ``experts_per_rank`` experts and minimal accumulated rank load (ties broken by smallest ``r``). Physical
    slots are assigned contiguously per rank as ``r * experts_per_rank + slot_idx``.

    Returns ``(logical_to_physical, physical_to_logical)`` inverse bijections of length ``ep_size * experts_per_rank``.
    """
    if ep_size <= 0:
        raise ValueError(f"ep_size must be > 0, got {ep_size}")
    if experts_per_rank <= 0:
        raise ValueError(f"experts_per_rank must be > 0, got {experts_per_rank}")
    num_experts = ep_size * experts_per_rank
    if len(loads) != num_experts:
        raise ValueError(f"len(loads)={len(loads)} must equal ep_size * experts_per_rank = {num_experts}")

    float_loads = [float(x) for x in loads]
    order = sorted(range(num_experts), key=lambda e: (-float_loads[e], e))

    rank_loads = [0.0] * ep_size
    rank_slots: list[list[int]] = [[] for _ in range(ep_size)]
    for logical_e in order:
        best_r = min(
            (r for r in range(ep_size) if len(rank_slots[r]) < experts_per_rank),
            key=lambda r: (rank_loads[r], r),
        )
        rank_slots[best_r].append(logical_e)
        rank_loads[best_r] += float_loads[logical_e]

    logical_to_physical = [0] * num_experts
    physical_to_logical = [0] * num_experts
    for r in range(ep_size):
        base = r * experts_per_rank
        for slot_idx, logical_e in enumerate(rank_slots[r]):
            phys = base + slot_idx
            logical_to_physical[logical_e] = phys
            physical_to_logical[phys] = logical_e

    return logical_to_physical, physical_to_logical


def rank_load_imbalance(
    loads: Sequence[float],
    logical_to_physical: Sequence[int],
    ep_size: int,
    experts_per_rank: int,
) -> tuple[float, float]:
    """Return ``(max_rank_load, mean_rank_load)`` across the ``ep_size`` physical EP ranks."""
    if ep_size <= 0:
        raise ValueError(f"ep_size must be > 0, got {ep_size}")
    if experts_per_rank <= 0:
        raise ValueError(f"experts_per_rank must be > 0, got {experts_per_rank}")
    num_experts = ep_size * experts_per_rank
    if len(loads) != num_experts or len(logical_to_physical) != num_experts:
        raise ValueError(
            f"Expected loads and logical_to_physical of length {num_experts}, "
            f"got {len(loads)} and {len(logical_to_physical)}"
        )

    rank_loads = [0.0] * ep_size
    for logical_e, load in enumerate(loads):
        phys = int(logical_to_physical[logical_e])
        rank_loads[phys // experts_per_rank] += float(load)

    max_rank_load = max(rank_loads)
    mean_rank_load = sum(rank_loads) / ep_size
    return max_rank_load, mean_rank_load


def migrate_expert_tensor_all_to_all(
    tensor: torch.Tensor,
    old_p2l: Sequence[int],
    new_l2p: Sequence[int],
    ep_group: dist.ProcessGroup | None,
    ep_rank: int,
    ep_size: int,
) -> None:
    """Migrate a ``[experts_per_rank, ...]`` expert tensor in-place from ``old_p2l`` to ``new_l2p`` across ``ep_group``.

    Writes in-place into ``tensor.data`` so ``id(tensor)`` and ``tensor.data_ptr()`` stay invariant (preserving
    optimizer parameter references and ``AdamWBF16`` launch-table caches).
    """
    if tensor.ndim < 1:
        raise ValueError(f"Expected tensor with ndim >= 1, got shape {tuple(tensor.shape)}")
    experts_per_rank = int(tensor.shape[0])
    num_experts = ep_size * experts_per_rank
    if len(old_p2l) != num_experts or len(new_l2p) != num_experts:
        raise ValueError(
            f"Permutation length mismatch: expected {num_experts} (ep_size={ep_size}, "
            f"experts_per_rank={experts_per_rank}), got old_p2l={len(old_p2l)}, new_l2p={len(new_l2p)}"
        )
    if not (0 <= ep_rank < ep_size):
        raise ValueError(f"ep_rank={ep_rank} out of range for ep_size={ep_size}")

    # Rank-uniform identity check: skip if every physical slot already holds its target logical expert.
    if all(int(new_l2p[int(old_p2l[p])]) == p for p in range(num_experts)):
        return

    with torch.no_grad():
        # Rank-uniform local-only check: if every expert stays on its own rank (including ep_size == 1),
        # permute locally without invoking a collective.
        all_local = ep_size == 1 or all(
            (int(new_l2p[int(old_p2l[p])]) // experts_per_rank) == (p // experts_per_rank) for p in range(num_experts)
        )
        if all_local:
            base = ep_rank * experts_per_rank
            src_slots = [0] * experts_per_rank
            for old_slot in range(experts_per_rank):
                logical_e = int(old_p2l[base + old_slot])
                new_slot = int(new_l2p[logical_e]) % experts_per_rank
                src_slots[new_slot] = old_slot
            idx = torch.tensor(src_slots, dtype=torch.long, device=tensor.device)
            reordered = tensor.data.index_select(0, idx)
            tensor.data.copy_(reordered)
            return

        if ep_group is None:
            raise ValueError("ep_group must not be None for cross-rank expert migration (ep_size > 1)")

        # Canonical send order: group this rank's old_slots by destination rank 0..ep_size-1 (ascending old_slot within
        # each destination). Receivers enumerate the exact same ascending old_slot order per source rank.
        send_slots_by_dst: list[list[int]] = [[] for _ in range(ep_size)]
        my_base = ep_rank * experts_per_rank
        for old_slot in range(experts_per_rank):
            logical_e = int(old_p2l[my_base + old_slot])
            new_phys = int(new_l2p[logical_e])
            dst_rank = new_phys // experts_per_rank
            send_slots_by_dst[dst_rank].append(old_slot)

        send_order: list[int] = []
        input_split_sizes: list[int] = []
        for dst in range(ep_size):
            slots = send_slots_by_dst[dst]
            send_order.extend(slots)
            input_split_sizes.append(len(slots))

        recv_target_slots: list[int] = []
        output_split_sizes: list[int] = []
        for src in range(ep_size):
            src_base = src * experts_per_rank
            src_recv_slots: list[int] = []
            for old_slot in range(experts_per_rank):
                logical_e = int(old_p2l[src_base + old_slot])
                new_phys = int(new_l2p[logical_e])
                if new_phys // experts_per_rank == ep_rank:
                    src_recv_slots.append(new_phys % experts_per_rank)
            recv_target_slots.extend(src_recv_slots)
            output_split_sizes.append(len(src_recv_slots))

        send_idx = torch.tensor(send_order, dtype=torch.long, device=tensor.device)
        send_buf = tensor.data.index_select(0, send_idx).contiguous()
        recv_buf = torch.empty_like(send_buf)

        dist.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=ep_group,
        )

        # Place each received slice into its exact local destination slot new_phys % experts_per_rank.
        inv_recv = [0] * experts_per_rank
        for recv_pos, new_slot in enumerate(recv_target_slots):
            inv_recv[new_slot] = recv_pos

        if inv_recv == list(range(experts_per_rank)):
            tensor.data.copy_(recv_buf)
        else:
            gather_idx = torch.tensor(inv_recv, dtype=torch.long, device=tensor.device)
            tensor.data.copy_(recv_buf.index_select(0, gather_idx))
        del send_buf, recv_buf


def _unwrap_optimizer(optimizer: torch.optim.Optimizer | None) -> torch.optim.Optimizer | None:
    """Unwrap accelerate's ``AcceleratedOptimizer`` (or nested wrappers) to reach the underlying ``state`` dict."""
    while optimizer is not None and hasattr(optimizer, "optimizer") and optimizer.optimizer is not optimizer:
        optimizer = optimizer.optimizer
    return optimizer


def _iter_optimizer_state_tensors(optimizer: torch.optim.Optimizer | None, param: nn.Parameter) -> list[torch.Tensor]:
    """Return all optimizer state tensors matching ``param.shape`` in deterministic key order."""
    if optimizer is None:
        return []
    out: list[torch.Tensor] = []
    for opt in (optimizer, getattr(optimizer, "scalar_optimizer", None)):
        if opt is None:
            continue
        state_map = getattr(opt, "state", None)
        if state_map is None:
            continue
        st = state_map.get(param)
        if not isinstance(st, dict) or not st:
            continue
        for key in sorted(st.keys(), key=str):
            val = st[key]
            if isinstance(val, torch.Tensor) and val.shape == param.shape:
                out.append(val)
    return out


def _resolve_ep_group(layer: nn.Module) -> dist.ProcessGroup | None:
    dispatcher = getattr(layer, "dispatcher", None)
    if dispatcher is not None:
        group = getattr(dispatcher, "dispatch_group", None)
        if group is not None:
            return group
        group = getattr(dispatcher, "ep_group", None)
        if group is not None:
            return group
    ep_cfg = getattr(layer, "ep_config", None)
    if ep_cfg is not None:
        return getattr(ep_cfg, "dispatch_ep_group", None)
    return None


def _is_eligible_eplb_layer(layer: nn.Module, expected_num_experts: int | None = None) -> bool:
    if not getattr(layer, "_eplb_supported", False):
        return False
    ep_size = int(getattr(layer, "ep_size", 1))
    expert_tp_size = int(getattr(layer, "expert_tp_size", 1))
    experts_per_rank = int(getattr(layer, "experts_per_rank", 0))
    num_experts = int(getattr(layer, "num_experts", 0))
    ep_rank = int(getattr(layer, "ep_rank", -1))
    if ep_size <= 1 or expert_tp_size != 1 or experts_per_rank <= 0:
        return False
    if num_experts != ep_size * experts_per_rank:
        return False
    if expected_num_experts is not None and num_experts != expected_num_experts:
        return False
    if not (0 <= ep_rank < ep_size):
        return False
    if _resolve_ep_group(layer) is None:
        return False
    if getattr(layer, "_expert_lora_attrs", None):
        return False
    if getattr(layer, "_lowp", None) is not None:
        return False
    ep_cfg = getattr(layer, "ep_config", None)
    if ep_cfg is not None and getattr(ep_cfg, "experts_fsdp_managed", False):
        return False
    up_proj = getattr(layer, "up_proj", None)
    down_proj = getattr(layer, "down_proj", None)
    for param in (up_proj, down_proj):
        if not isinstance(param, nn.Parameter):
            return False
        if hasattr(param, "_local_tensor"):
            return False
        if param.ndim < 1 or param.shape[0] != experts_per_rank:
            return False
    return True


def _has_nonzero_training_steps(layers: Sequence[nn.Module], step: int | None) -> bool:
    if step is not None and step > 0:
        return any(
            getattr(layer.up_proj, "requires_grad", False) or getattr(layer.down_proj, "requires_grad", False)
            for layer in layers
        )
    for layer in layers:
        for param in (layer.up_proj, layer.down_proj):
            if getattr(param, "requires_grad", False) and getattr(param, "_version", 0) > 0:
                return True
    return False


def _migrate_layer_tensors(
    layer: nn.Module,
    old_p2l: Sequence[int],
    new_l2p: Sequence[int],
    optimizer: torch.optim.Optimizer | None,
) -> bool:
    """Atomically validate and migrate ``up_proj``, ``down_proj``, their grads, and matching optimizer states."""
    ep_group = _resolve_ep_group(layer)
    ep_rank = int(layer.ep_rank)
    ep_size = int(layer.ep_size)
    params = (layer.up_proj, layer.down_proj)

    # Pre-collect all tensors to migrate and verify none is a DTensor before mutating anything.
    to_migrate: list[torch.Tensor] = []
    for param in params:
        to_migrate.append(param)
        if param.grad is not None and param.grad.shape == param.shape:
            if hasattr(param.grad, "_local_tensor"):
                return False
            to_migrate.append(param.grad)
        for state_t in _iter_optimizer_state_tensors(optimizer, param):
            if hasattr(state_t, "_local_tensor"):
                return False
            to_migrate.append(state_t)

    for tensor in to_migrate:
        migrate_expert_tensor_all_to_all(tensor, old_p2l, new_l2p, ep_group, ep_rank, ep_size)
    return True


def rebalance_ep_layers(
    model: nn.Module,
    global_counts: torch.Tensor,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    routers: Sequence[nn.Module] | None = None,
    min_imbalance: float = 1.06,
    min_reduction_ratio: float = 0.94,
    step: int | None = None,
) -> int:
    """Rebalance eligible EP MoE layers in-place using accumulated logical expert counts ``[num_layers, num_experts]``.

    Migrates ``up_proj``, ``down_proj``, any non-None ``.grad``, and all shape-matching optimizer state tensors
    (``exp_avg``, ``exp_avg_sq``, etc.) in-place so training remains mathematically lossless.
    """
    if global_counts.ndim != 2 or global_counts.shape[0] == 0 or global_counts.shape[1] == 0:
        return 0
    num_count_layers, count_num_experts = int(global_counts.shape[0]), int(global_counts.shape[1])

    if routers is not None:
        if len(routers) != num_count_layers:
            logger.warning(
                f"EPLB skipped: routers length ({len(routers)}) != global_counts.shape[0] ({num_count_layers})."
            )
            return 0
        paired = [
            (idx, mod) for idx, mod in enumerate(routers) if _is_eligible_eplb_layer(mod, expected_num_experts=count_num_experts)
        ]
    else:
        candidates = [m for m in model.modules() if getattr(m, "_eplb_supported", False)]
        if not candidates:
            return 0
        if len(candidates) != num_count_layers:
            logger.warning(
                f"EPLB skipped: found {len(candidates)} EPLB-supported layers != "
                f"global_counts.shape[0] ({num_count_layers})."
            )
            return 0
        paired = [
            (idx, mod)
            for idx, mod in enumerate(candidates)
            if _is_eligible_eplb_layer(mod, expected_num_experts=count_num_experts)
        ]

    if not paired:
        return 0

    opt = _unwrap_optimizer(optimizer)
    if opt is None and _has_nonzero_training_steps([mod for _, mod in paired], step):
        logger.warning(
            "EPLB skipped: optimizer is None while trainable expert parameters have non-zero training steps; "
            "refusing to migrate weights without migrating optimizer state."
        )
        return 0

    counts_cpu: list[list[float]] = global_counts.detach().to(dtype=torch.float32, device="cpu").tolist()

    rebalanced = 0
    old_ratios: list[float] = []
    new_ratios: list[float] = []
    emptied_cache = False

    for layer_idx, layer in paired:
        ep_size = int(layer.ep_size)
        experts_per_rank = int(layer.experts_per_rank)
        num_experts = int(layer.num_experts)
        loads = counts_cpu[layer_idx]

        old_p2l_attr = getattr(layer, "_eplb_physical_to_logical", None)
        old_p2l = list(range(num_experts)) if old_p2l_attr is None else [int(x) for x in old_p2l_attr]
        old_l2p = [0] * num_experts
        for phys, logical in enumerate(old_p2l):
            old_l2p[logical] = phys

        old_max, mean_rank = rank_load_imbalance(loads, old_l2p, ep_size, experts_per_rank)
        if mean_rank <= 0.0:
            continue
        old_ratio = old_max / mean_rank
        if old_ratio < min_imbalance:
            continue

        new_l2p, new_p2l = compute_balanced_expert_permutation(loads, ep_size, experts_per_rank)
        new_max, _ = rank_load_imbalance(loads, new_l2p, ep_size, experts_per_rank)
        if new_max > min_reduction_ratio * old_max:
            continue
        if new_p2l == old_p2l:
            continue

        if not emptied_cache and torch.cuda.is_available() and getattr(layer.up_proj, "is_cuda", False):
            torch.cuda.empty_cache()
            emptied_cache = True

        if not _migrate_layer_tensors(layer, old_p2l, new_l2p, opt):
            continue

        layer._eplb_physical_to_logical = new_p2l
        layer._eplb_l2p_dev = torch.tensor(new_l2p, dtype=torch.int64, device=layer.up_proj.device)
        layer._eplb_is_identity = new_l2p == list(range(num_experts))

        rebalanced += 1
        old_ratios.append(old_ratio)
        new_ratios.append(new_max / mean_rank)

    if rebalanced > 0 and is_global_main_process():
        old_avg = sum(old_ratios) / len(old_ratios)
        new_avg = sum(new_ratios) / len(new_ratios)
        logger.info(
            f"EPLB rebalanced {rebalanced}/{len(paired)} EP layers: "
            f"mean max/mean imbalance {old_avg:.3f}x -> {new_avg:.3f}x "
            f"(worst {max(old_ratios):.3f}x -> {max(new_ratios):.3f}x)"
        )

    return rebalanced


def restore_eplb_logical_order(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    """Migrate any EPLB-permuted EP layers back to canonical identity logical order ``0..num_experts-1``."""
    opt = _unwrap_optimizer(optimizer)
    restored = 0
    for layer in model.modules():
        if not getattr(layer, "_eplb_supported", False):
            continue
        if getattr(layer, "_eplb_is_identity", True):
            continue
        if not _is_eligible_eplb_layer(layer):
            continue
        num_experts = int(layer.num_experts)
        identity = list(range(num_experts))
        old_p2l_attr = getattr(layer, "_eplb_physical_to_logical", None)
        if old_p2l_attr is None:
            layer._eplb_physical_to_logical = identity
            layer._eplb_l2p_dev = None
            layer._eplb_is_identity = True
            continue
        old_p2l = [int(x) for x in old_p2l_attr]
        if not _migrate_layer_tensors(layer, old_p2l, identity, opt):
            continue
        layer._eplb_physical_to_logical = identity
        layer._eplb_l2p_dev = None
        layer._eplb_is_identity = True
        restored += 1

    if restored > 0 and is_global_main_process():
        logger.info(f"EPLB restored {restored} EP layers to canonical logical expert order.")
    return restored
