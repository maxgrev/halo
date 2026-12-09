"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import inspect
import math
import types
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.hardware import current_device
from halo.kernels.grad_norm import (
    fused_grad_norm_available,
    fused_grad_norm_enabled,
    fused_local_grad_norm_sq,
)
from halo.trainers.parallelism.ep_layers import require_ep_config


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    return bool(max_norm) and 0 < max_norm < math.inf


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    target_device = torch.device(device)
    if (
        target_device.type == "cuda"
        and all(s.is_cuda for s in shards)
        and fused_grad_norm_available()
        and fused_grad_norm_enabled()
    ):
        return fused_local_grad_norm_sq(shards, device=target_device)
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    return torch.nan_to_num(max_norm / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if shards:
        torch._foreach_mul_(shards, clip_coefficient(max_norm, total_norm))


def _deferred_expert_divide_divisor(trainer) -> float | None:
    """Return the active deferred expert divisor for the current optimizer step, or ``None``."""
    marker = getattr(trainer, "_deferred_expert_divide", None)
    state = getattr(trainer, "state", None)
    if marker is not None and state is not None and marker[0] is state and marker[1] == state.global_step:
        return marker[2]
    return None


def _materialize_deferred_expert_divide(trainer, params: list[nn.Parameter]) -> None:
    """Apply a deferred expert divide in place and clear the optimizer's pending pre-scale before eager clipping."""
    divisor = _deferred_expert_divide_divisor(trainer)
    if divisor is None:
        return
    expert_ids = trainer._get_sharded_expert_param_ids()
    inv_divisor = 1.0 / divisor
    target_params = trainer._top_level_model().parameters() if hasattr(trainer, "_top_level_model") else params
    for param in target_params:
        if id(param) in expert_ids and param.grad is not None:
            param.grad.mul_(inv_divisor)
    optimizer = getattr(trainer, "optimizer", None)
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if optimizer is not None and hasattr(optimizer, "clear_deferred_param_grad_scale"):
        optimizer.clear_deferred_param_grad_scale()
    trainer._deferred_expert_divide = None


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


class GradientClippingMixin:
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> None:
            # Before the norm, so the clip runs on fully-synced grads and matches on every rank.
            self._run_deferred_grad_sweep()
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))

        self.accelerator.clip_grad_norm_ = self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=False
        )

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        base_clip = self.accelerator.clip_grad_norm_

        def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
            self._sync_qlora_grads()
            return base_clip(parameters, max_norm, norm_type)

        self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_

    def _cached_param_dicts(self, model: nn.Module) -> tuple[tuple[dict[str, nn.Parameter | None], ...], bool]:
        """Cache the flat tuple of non-empty ``module._parameters`` dicts on ``model`` so clip passes read live
        ``Parameter`` objects (safe across FSDP2 ``unshard``/``reshard`` and ``requires_grad`` toggles) without
        recursively walking thousands of modules in Python."""
        cache = getattr(self, "_param_dicts_cache", None)
        if cache is None:
            cache = {}
            self._param_dicts_cache = cache
        key = (id(model), len(model._modules))
        cached = cache.get(key)
        if cached is not None:
            return cached
        param_dicts: list[dict[str, nn.Parameter | None]] = []
        seen: set[int] = set()
        has_dups = False
        for mod in model.modules():
            pdict = mod._parameters
            if not pdict:
                continue
            param_dicts.append(pdict)
            if not has_dups:
                for p in pdict.values():
                    if p is not None:
                        pid = id(p)
                        if pid in seen:
                            has_dups = True
                        else:
                            seen.add(pid)
        entry = (tuple(param_dicts), has_dups)
        cache.clear()
        cache[key] = entry
        return entry

    def _fast_trainable_clip_params(self, parameters) -> list[nn.Parameter]:
        """Resolve trainable parameters via the cached flat ``_parameters`` dict tuple when ``parameters`` is this
        trainer's model (or an unstarted ``model.parameters()`` generator), avoiding a full module-tree walk per step."""
        target_model: nn.Module | None = None
        gen_to_close = None
        own_model = getattr(self, "model", None)
        top_model = self._top_level_model() if hasattr(self, "_top_level_model") and own_model is not None else None
        if isinstance(parameters, nn.Module) and (parameters is own_model or parameters is top_model):
            target_model = parameters
        elif (
            isinstance(parameters, types.GeneratorType)
            and parameters.gi_code is nn.Module.parameters.__code__
            and parameters.gi_frame is not None
            and inspect.getgeneratorstate(parameters) == inspect.GEN_CREATED
        ):
            locals_map = parameters.gi_frame.f_locals
            gen_self = locals_map.get("self")
            if locals_map.get("recurse", True) and (gen_self is own_model or gen_self is top_model):
                target_model = gen_self
                gen_to_close = parameters

        if target_model is None:
            return trainable_clip_params(parameters)

        if gen_to_close is not None:
            gen_to_close.close()
        param_dicts, has_dups = self._cached_param_dicts(target_model)
        if not has_dups:
            return [p for pdict in param_dicts for p in pdict.values() if p is not None and p.requires_grad]
        seen: set[int] = set()
        out: list[nn.Parameter] = []
        for pdict in param_dicts:
            for p in pdict.values():
                if p is not None and p.requires_grad:
                    pid = id(p)
                    if pid not in seen:
                        seen.add(pid)
                        out.append(p)
        return out

    def _install_single_gpu_clip(self) -> None:
        """Replace accelerate's per-tensor ``clip_grad_norm_`` on single-GPU CUDA runs with the 1-launch fused Triton
        L2 norm reducer and (when supported by the optimizer, e.g. ``AdamWBF16``) deferred gradient scaling."""
        base_clip = self.accelerator.clip_grad_norm_

        def single_gpu_clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            if norm_type != 2:
                return base_clip(parameters, max_norm, norm_type)
            params = self._fast_trainable_clip_params(parameters)
            if not params:
                return torch.zeros((), device=current_device(), dtype=torch.float32)
            shards = local_grad_shards(params)
            if not shards:
                return torch.zeros((), device=params[0].device, dtype=torch.float32)
            device = shards[0].device
            local_sq = local_grad_norm_sq(shards, device=device)
            total_norm = local_sq.sqrt()
            if not is_clipping_enabled(max_norm):
                return total_norm
            deferred = self._grad_scale_deferring_optimizer(params)
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), total_norm))
            else:
                scale_shards_to_max_norm_(shards, float(max_norm), total_norm)
            return total_norm

        self.accelerator.clip_grad_norm_ = single_gpu_clip_grad_norm_

    def _install_dp_fsdp_clip(self) -> None:
        """Replace accelerate's per-tensor FSDP2 ``clip_grad_norm_`` with Halo's fused Triton L2 norm reducer and
        deferred optimizer gradient scaling."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Data-parallel FSDP2", lambda _params: None, defer_to_optimizer=True
        )

    def _global_norm_clip(self, path: str, sync: Callable[[list], None], *, defer_to_optimizer: bool):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            params = self._fast_trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                return torch.tensor(0.0, device=current_device())
            sync(params)
            global_norm = self._compute_global_grad_norm(params)
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), global_norm))
            else:
                _materialize_deferred_expert_divide(self, params)
                scale_shards_to_max_norm_(local_grad_shards(params), float(max_norm), global_norm)
            return global_norm

        return clip_grad_norm_

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
            return None
        groups = optimizer.param_groups
        group_counts = tuple(len(g["params"]) for g in groups)
        cached = getattr(optimizer, "_halo_group_param_ids_cache", None)
        if cached is None or cached[0] != group_counts:
            flat_params = tuple(p for g in groups for p in g["params"])
            id_set = frozenset(id(p) for p in flat_params)
            optimizer._halo_group_param_ids_cache = (group_counts, flat_params, id_set)
        else:
            _, flat_params, id_set = cached
        if (
            len(params) == len(flat_params)
            and {id(p) for p in params} == id_set
            and all(p.grad is not None for p in flat_params)
        ):
            return optimizer
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for p in flat_params if p.grad is not None}
        return optimizer if clipped == stepped else None

    def _cached_fsdp_full_group(self) -> dist.ProcessGroup | None:
        """Resolve and cache the FSDP shard group for ``fsdp_full`` norm all-reduce so every step avoids walking
        ``_top_level_model().parameters()``."""
        top_model = self._top_level_model()
        caches = getattr(self, "_param_id_caches", None)
        cache_key = ("fsdp_full_group", id(top_model), id(self._pp_stage_group))
        if isinstance(caches, dict) and cache_key in caches:
            return caches[cache_key]
        expert_ids = self._get_sharded_expert_param_ids()
        sharded = next(
            (p for p in top_model.parameters() if id(p) not in expert_ids and isinstance(p, DTensor)),
            None,
        )
        group = self._pp_stage_group if sharded is None else self._fsdp_shard_group(sharded.device_mesh)
        if isinstance(caches, dict):
            caches[cache_key] = group
        return group

    def _same_process_group(self, fsdp_group: dist.ProcessGroup | None, ep_group: dist.ProcessGroup | None) -> bool:
        """True when ``fsdp_group`` and ``ep_group`` provably span the exact same process group / rank set."""
        if fsdp_group is ep_group:
            return True
        world = getattr(getattr(dist, "group", None), "WORLD", None)
        if world is not None and (
            (fsdp_group is None and ep_group is world) or (ep_group is None and fsdp_group is world)
        ):
            return True
        caches = getattr(self, "_param_id_caches", None)
        cache_key = ("same_pg", id(fsdp_group), id(ep_group))
        if isinstance(caches, dict) and cache_key in caches:
            return bool(caches[cache_key])
        same = False
        if dist.is_initialized():
            try:
                world_ranks = tuple(range(dist.get_world_size()))
                r1 = world_ranks if fsdp_group is None else tuple(dist.get_process_group_ranks(fsdp_group))
                r2 = world_ranks if ep_group is None else tuple(dist.get_process_group_ranks(ep_group))
                same = r1 == r2
            except (TypeError, ValueError, RuntimeError):
                same = False
        if isinstance(caches, dict):
            caches[cache_key] = same
        return same

    def _compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        device = current_device()
        buckets = self._bucket_grad_shards(params)
        total_norm_sq: torch.Tensor | None = (
            local_grad_norm_sq(buckets["other"], device=device) if buckets["other"] else None
        )

        ep_cfg = self._ep_config
        fused_fsdp_ep = False
        if self._device_mesh is not None:
            mesh_sq = self._reduce_shard_norm_buckets(
                local_grad_norm_sq(buckets["tp1d"], device=device),
                local_grad_norm_sq(buckets["tp2d"], device=device),
                local_grad_norm_sq(buckets["dp"], device=device),
            )
            total_norm_sq = mesh_sq if total_norm_sq is None else total_norm_sq + mesh_sq
        elif self._fsdp_wrapped:
            fsdp_group = self._cached_fsdp_full_group()
            if (
                ep_cfg is not None
                and ep_cfg.expert_tp_size <= 1
                and ep_cfg.dispatch_ep_group is not None
                and self._same_process_group(fsdp_group, ep_cfg.dispatch_ep_group)
            ):
                fsdp_sq = local_grad_norm_sq(buckets["fsdp_full"], device=device)
                expert_norm_sq = local_grad_norm_sq(buckets["expert"], device=device)
                if (expert_divisor := _deferred_expert_divide_divisor(self)) is not None:
                    expert_norm_sq = expert_norm_sq * ((1.0 / expert_divisor) ** 2)
                combined_sq = fsdp_sq + expert_norm_sq
                dist.all_reduce(combined_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
                total_norm_sq = combined_sq if total_norm_sq is None else total_norm_sq + combined_sq
                fused_fsdp_ep = True
            else:
                fsdp_sq = local_grad_norm_sq(buckets["fsdp_full"], device=device)
                dist.all_reduce(fsdp_sq, op=dist.ReduceOp.SUM, group=fsdp_group)
                total_norm_sq = fsdp_sq if total_norm_sq is None else total_norm_sq + fsdp_sq

        # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
        if ep_cfg is not None and not fused_fsdp_ep:
            expert_norm_sq = local_grad_norm_sq(buckets["expert"], device=device)
            if ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)
            if ep_cfg.dispatch_ep_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
            if (expert_divisor := _deferred_expert_divide_divisor(self)) is not None:
                expert_norm_sq = expert_norm_sq * ((1.0 / expert_divisor) ** 2)
            total_norm_sq = expert_norm_sq if total_norm_sq is None else total_norm_sq + expert_norm_sq

        if total_norm_sq is None:
            total_norm_sq = torch.zeros((), device=device, dtype=torch.float32)

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Every bucket is declared so an empty one still joins its reduce: ``expert`` (EP/ETP-distributed shards),
        ``fsdp_full`` (EP-only / EP+CP FSDP2, no device mesh), the TP buckets, ``other`` (replicated)."""
        expert_ids = self._get_sharded_expert_param_ids()
        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        shards: dict[str, list[torch.Tensor]] = {
            name: [] for name in ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other")
        }
        device_mesh = self._device_mesh
        if not expert_ids and not tp_sharded_plain_ids and device_mesh is None:
            fsdp_full = shards["fsdp_full"]
            other = shards["other"]
            for param in params:
                grad = param.grad
                if grad is None:
                    continue
                if isinstance(grad, DTensor):
                    fsdp_full.append(grad._local_tensor)
                else:
                    other.append(grad)
            return shards
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            is_dtensor = isinstance(grad, DTensor)
            pid = id(param)
            tp_disjoint = pid in tp_sharded_plain_ids if tp_sharded_plain_ids else False
            if expert_ids and pid in expert_ids:
                bucket = "expert"
            elif is_dtensor and device_mesh is None:
                bucket = "fsdp_full"
            elif is_dtensor or tp_disjoint:
                bucket = self._sharded_grad_bucket(grad, tp_disjoint)
            else:
                bucket = "other"
            shards[bucket].append(grad._local_tensor if is_dtensor else grad)
        return shards

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False
