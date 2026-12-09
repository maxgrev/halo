"""Stage 2C Lane 3 CPU tests: FSDP2 overlapped pre-unshard, vision-tower isolation, and dense FSDP2 GC reserve."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.fsdp import (
    IdentityParamSet,
    _find_isolated_vision_modules,
    apply_fsdp2_per_layer,
    prefetch_fsdp2_root_for_next_step,
)
from halo.models import gradient_checkpointing as gc_mod
from halo.models.gradient_checkpointing import (
    _DenseBudgetState,
    _make_dense_budget_checkpoint_func,
    compute_dense_layer_budget,
    estimate_fsdp_transient_overhead_bytes,
)
from halo.trainers import distributed_trainer as trainer_mod
from halo.trainers.distributed_trainer import DistributedTrainerMixin


class _FakeDTensor(DTensor):
    @staticmethod
    def __new__(cls, full_numel: int, local_numel: int, dtype: torch.dtype = torch.bfloat16):
        t = torch.Tensor._make_subclass(cls, torch.empty((full_numel,), dtype=dtype, device="meta"), False)
        t._local_tensor = torch.empty((local_numel,), dtype=dtype, device="meta")
        return t

    def detach(self):
        return self

    def requires_grad_(self, mode: bool = True):
        return self


class _FakeFSDPModule(FSDPModule, nn.Module):
    def __new__(cls, *args, **kwargs):
        return nn.Module.__new__(cls)

    def __init__(self, group):
        super().__init__()
        self._g = group

    def _get_fsdp_state(self):
        return SimpleNamespace(_fsdp_param_group=self._g)


def test_prefetch_fsdp2_root_for_next_step_max_hops_walks_full_chain_and_skips_vision(monkeypatch):
    """``prefetch_fsdp2_root_for_next_step(..., max_hops=16)`` walks the full forward-prefetch chain
    (``model -> embed_backbone -> unit_0 -> ... -> lm_head``), skips isolated vision groups not on the chain, and is
    idempotent once ``_prefetch_unshard`` marks groups in flight."""
    prefetched: list[tuple[object, str]] = []

    def _fake_prefetch(group, mode):
        prefetched.append((group, mode))
        group._all_gather_result = object()

    monkeypatch.setattr(fsdp_mod.FSDPParamGroup, "_prefetch_unshard", staticmethod(_fake_prefetch))

    def _idle_group(name: str):
        return SimpleNamespace(
            name=name,
            post_forward_mesh_info=None,
            _training_state=fsdp_mod.TrainingState.IDLE,
            is_unsharded=False,
            _all_gather_result=None,
            device=SimpleNamespace(type="cuda"),
        )

    g_embed = _idle_group("embed_backbone")
    g_u0 = _idle_group("unit_0")
    g_u1 = _idle_group("unit_1")
    g_u2 = _idle_group("unit_2")
    g_lm = _idle_group("lm_head")
    g_vision = _idle_group("vision_tower")  # Not linked from forward-prefetch chain.

    s_lm = SimpleNamespace(_fsdp_param_group=g_lm, _states_to_forward_prefetch=[])
    s_u2 = SimpleNamespace(_fsdp_param_group=g_u2, _states_to_forward_prefetch=[s_lm])
    s_u1 = SimpleNamespace(_fsdp_param_group=g_u1, _states_to_forward_prefetch=[s_u2])
    s_u0 = SimpleNamespace(_fsdp_param_group=g_u0, _states_to_forward_prefetch=[s_u1])
    s_embed = SimpleNamespace(_fsdp_param_group=g_embed, _states_to_forward_prefetch=[s_u0])
    s_root = SimpleNamespace(_fsdp_param_group=None, _states_to_forward_prefetch=[s_embed, s_u0])
    fake_model = SimpleNamespace(_get_fsdp_state=lambda: s_root)

    # Full overlapped walk (max_hops=16) launches all 5 text-path groups and skips vision_tower.
    fsdp_mod.reset_fsdp_post_step_prefetch_hits()
    n_overlapped = prefetch_fsdp2_root_for_next_step(fake_model, max_hops=16)  # type: ignore[arg-type]
    assert n_overlapped == 5
    assert [g.name for g, _ in prefetched] == ["embed_backbone", "unit_0", "unit_1", "unit_2", "lm_head"]
    assert g_vision not in [g for g, _ in prefetched]
    assert fsdp_mod.get_fsdp_post_step_prefetch_hits() == 5

    # Idempotent fallback right after optimizer.step() launches 0 duplicate AllGathers.
    n_fallback = prefetch_fsdp2_root_for_next_step(fake_model)  # type: ignore[arg-type]
    assert n_fallback == 0


def test_find_isolated_vision_modules_handles_composite_and_root_layouts():
    """``_find_isolated_vision_modules`` finds vision/projector submodules on both Muse-Glimmer composite layouts
    (under ``model.model``) and root-level VLM layouts while excluding nested duplicates, ``embed_backbone`` /
    ``language_model`` / ``lm_head``, reserved params, and all-ignored modules."""

    # 1. Muse-Glimmer composite layout: model.model holds language_model + vision_tower/adapter/projection.
    class _MuseComposite(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.embed_tokens = nn.Embedding(16, 8)
            self.model.language_model.layers = nn.ModuleList([nn.Linear(8, 8)])
            self.model.vision_tower = nn.Linear(8, 8)
            self.model.vision_adapter = nn.Linear(8, 8)
            self.model.vision_projection = nn.Linear(8, 8)
            self.lm_head = nn.Linear(8, 16, bias=False)

    muse = _MuseComposite()
    found_muse = _find_isolated_vision_modules(
        muse,
        muse.model,
        muse.lm_head,
        IdentityParamSet(),
        IdentityParamSet(),
        underlying_model=muse.model.language_model,
    )
    assert found_muse == [muse.model.vision_tower, muse.model.vision_adapter, muse.model.vision_projection]

    # 2. Root-level VLM layout: vision_tower wraps nested vision_model, plus multi_modal_projector.
    class _RootVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(16, 8)
            self.model.layers = nn.ModuleList([nn.Linear(8, 8)])
            self.vision_tower = nn.Module()
            self.vision_tower.vision_model = nn.Linear(8, 8)
            self.vision_model = self.vision_tower.vision_model  # nested alias: must be deduplicated
            self.multi_modal_projector = nn.Linear(8, 8)
            self.mm_projector = nn.Linear(8, 8)
            self.lm_head = nn.Linear(8, 16, bias=False)

    vlm = _RootVLM()
    # Reserve mm_projector's weight and ignore nothing -> mm_projector must be excluded.
    reserved = IdentityParamSet([vlm.mm_projector.weight])
    found_vlm = _find_isolated_vision_modules(vlm, vlm.model, vlm.lm_head, reserved, IdentityParamSet())
    assert found_vlm == [vlm.vision_tower, vlm.multi_modal_projector]

    # All-ignored multi_modal_projector is excluded.
    ignored = IdentityParamSet(vlm.multi_modal_projector.parameters())
    found_vlm2 = _find_isolated_vision_modules(vlm, vlm.model, vlm.lm_head, reserved, ignored)
    assert found_vlm2 == [vlm.vision_tower]


def test_apply_fsdp2_per_layer_isolates_vision_tower_and_keeps_root_prefetch_clean(monkeypatch):
    """Under CUDA ZeRO-2 multimodal wrapping, ``apply_fsdp2_per_layer`` shards isolated vision modules BEFORE
    ``embed_backbone``/``model``, passes them to ``_agree_grad_presence_before_reducing``, and keeps root forward
    prefetch pointed strictly at ``[embed_backbone, unit_0]``."""

    class _MiniMuse(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(vision_config=SimpleNamespace(hidden_size=8))
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.embed_tokens = nn.Embedding(16, 8)
            self.model.language_model.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
            self.model.vision_tower = nn.Linear(8, 8)
            self.model.multi_modal_projector = nn.Linear(8, 8)
            self.lm_head = nn.Linear(8, 16, bias=False)

    sharded_calls: list[object] = []
    prefetch_edges: list[tuple[object, list[object]]] = []
    agreed_modules: list[object] = []

    def _fake_fully_shard_cls(mod_or_list, **_kwargs):
        sharded_calls.append(mod_or_list)
        targets = mod_or_list if isinstance(mod_or_list, list) else [mod_or_list]
        for m in targets:
            m._fake_fsdp_state = SimpleNamespace(_fsdp_param_group=SimpleNamespace())
            m._get_fsdp_state = lambda _m=m: _m._fake_fsdp_state
            m.__class__ = type(f"FSDP{type(m).__name__}", (_FakeFSDPModule, type(m)), {})

    monkeypatch.setattr(fsdp_mod, "fully_shard", _fake_fully_shard_cls)
    monkeypatch.setattr(fsdp_mod, "FSDPModule", _FakeFSDPModule)
    monkeypatch.setattr(fsdp_mod, "_install_unit_hooks", lambda _layers: None)
    monkeypatch.setattr(fsdp_mod, "_install_lm_head_backbone_hook", lambda *_a, **_kw: None)
    monkeypatch.setattr(fsdp_mod, "_install_root_prefetch_hook_if_paramless", lambda *_a, **_kw: None)
    monkeypatch.setattr(fsdp_mod, "_install_async_reduce_scatter", lambda *_a, **_kw: None)
    monkeypatch.setattr(fsdp_mod, "_install_isolated_vision_media_unshard_hook", lambda *_a, **_kw: None)
    monkeypatch.setattr(fsdp_mod, "fsdp2_param_groups", lambda _m: [])
    monkeypatch.setattr(
        fsdp_mod,
        "_set_forward_prefetch",
        lambda src, targets, **_kw: prefetch_edges.append((src, list(targets))),
    )
    monkeypatch.setattr(fsdp_mod, "_agree_grad_presence_before_reducing", lambda m: agreed_modules.append(m))

    fake_mesh = SimpleNamespace(device_type="cuda", size=lambda: 8, ndim=1)
    model = _MiniMuse()
    monkeypatch.delenv("HALO_MUSE_GLIMMER_OFFLOAD_FROZEN_VISION", raising=False)

    apply_fsdp2_per_layer(
        model,
        fake_mesh,  # type: ignore[arg-type]
        MixedPrecisionPolicy(),
        reshard_after_forward=False,
        ignored_params=IdentityParamSet(),
        layers_per_unit=2,
    )

    # Vision tower and projector were sharded BEFORE embed_backbone (model.model) and model root.
    idx_vision = sharded_calls.index(model.model.vision_tower)
    idx_proj = sharded_calls.index(model.model.multi_modal_projector)
    idx_embed = sharded_calls.index(model.model)
    idx_root = sharded_calls.index(model)
    assert idx_vision < idx_embed < idx_root
    assert idx_proj < idx_embed < idx_root

    # Root forward prefetch targets ONLY [embed_backbone, unit_0], never vision modules.
    root_prefetch = [targets for src, targets in prefetch_edges if src is model]
    assert len(root_prefetch) == 1
    assert root_prefetch[0] == [model.model, model.model.language_model.layers[0]]
    assert model.model.vision_tower not in root_prefetch[0]
    assert model.model.multi_modal_projector not in root_prefetch[0]

    # _agree_grad_presence_before_reducing covers isolated vision modules + embed_backbone + model.
    assert model.model.vision_tower in agreed_modules
    assert model.model.multi_modal_projector in agreed_modules
    assert model.model in agreed_modules
    assert model in agreed_modules

    # HALO_MUSE_GLIMMER_OFFLOAD_FROZEN_VISION=0 disables isolation cleanly.
    sharded_calls.clear()
    agreed_modules.clear()
    monkeypatch.setenv("HALO_MUSE_GLIMMER_OFFLOAD_FROZEN_VISION", "0")
    model2 = _MiniMuse()
    apply_fsdp2_per_layer(
        model2,
        fake_mesh,  # type: ignore[arg-type]
        MixedPrecisionPolicy(),
        reshard_after_forward=False,
        ignored_params=IdentityParamSet(),
        layers_per_unit=2,
    )
    assert model2.model.vision_tower not in sharded_calls
    assert model2.model.multi_modal_projector not in sharded_calls


def test_distributed_trainer_wires_overlapped_fsdp2_prefetch_and_cache_clear(monkeypatch):
    """``DistributedTrainer._register_fsdp2_post_step_prefetch_hook`` wires ``set_post_fsdp_step_hook`` with
    ``_FSDP_OVERLAPPED_PREFETCH_HOPS`` (default 3) when EP is active, keeps the post-step fallback, enforces
    step/eval/save guards, and ``save_model`` invalidates the cached top-level model references."""
    prefetch_calls: list[tuple[object, int | None]] = []
    monkeypatch.setattr(
        trainer_mod,
        "prefetch_fsdp2_root_for_next_step",
        lambda model, max_hops=None: prefetch_calls.append((model, max_hops)) or 1,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class _FakeOpt:
        def __init__(self):
            self.overlapped_hook = None
            self.post_hooks = []

        def set_post_fsdp_step_hook(self, hook):
            self.overlapped_hook = hook

        def register_step_post_hook(self, hook):
            self.post_hooks.append(hook)

    def _make_trainer(*, ep_config, global_step=2, max_steps=10, eval_strategy="no", save_strategy="no"):
        t = DistributedTrainerMixin.__new__(DistributedTrainerMixin)
        t.optimizer = _FakeOpt()
        t._fsdp_wrapped = True
        t._ep_config = ep_config
        t.parallelism_config = SimpleNamespace(fsdp_reshard_after_forward=False)
        t.model = SimpleNamespace(training=True)
        t.state = SimpleNamespace(global_step=global_step, max_steps=max_steps)
        t.args = SimpleNamespace(
            eval_strategy=eval_strategy,
            eval_steps=5,
            save_strategy=save_strategy,
            save_steps=4,
        )
        t._top_level_model = lambda: t.model
        return t

    # 1. EP active -> registers both overlapped hook (max_hops=3) and fallback post-step hook (deduped same step).
    t_ep = _make_trainer(ep_config=SimpleNamespace(ep_size=8))
    t_ep._register_fsdp2_post_step_prefetch_hook()
    assert t_ep.optimizer.overlapped_hook is not None
    assert len(t_ep.optimizer.post_hooks) == 1

    t_ep.optimizer.overlapped_hook()
    t_ep.optimizer.post_hooks[0](t_ep.optimizer, (), {})
    assert prefetch_calls == [(t_ep.model, 3)]

    # On a subsequent step where overlapped hook did not fire, fallback post-step hook still runs.
    t_ep.state.global_step = 3
    t_ep.optimizer.post_hooks[0](t_ep.optimizer, (), {})
    assert prefetch_calls == [(t_ep.model, 3), (t_ep.model, None)]

    # Guard checks: last step, eval step, save step, materializing, eval mode all suppress prefetch.
    prefetch_calls.clear()
    t_ep.state.global_step = 9  # next_step=10 == max_steps
    t_ep.optimizer.overlapped_hook()
    assert prefetch_calls == []

    t_ep.state.global_step = 4  # next_step=5 == eval_steps
    t_ep.args.eval_strategy = "steps"
    t_ep.optimizer.overlapped_hook()
    assert prefetch_calls == []

    t_ep.args.eval_strategy = "no"
    t_ep.state.global_step = 3  # next_step=4 == save_steps
    t_ep.args.save_strategy = "steps"
    t_ep.optimizer.overlapped_hook()
    assert prefetch_calls == []

    t_ep.args.save_strategy = "no"
    t_ep._materializing_optimizer_state = True
    t_ep.optimizer.overlapped_hook()
    assert prefetch_calls == []
    t_ep._materializing_optimizer_state = False

    t_ep.model.training = False
    t_ep.optimizer.overlapped_hook()
    assert prefetch_calls == []

    # 2. Non-EP model -> does NOT register overlapped hook, keeps post-step fallback.
    t_dense = _make_trainer(ep_config=None)
    t_dense._register_fsdp2_post_step_prefetch_hook()
    assert t_dense.optimizer.overlapped_hook is None
    assert len(t_dense.optimizer.post_hooks) == 1

    # 3. Module flag _FSDP_OVERLAP_PREFETCH_WITH_ADAMW=False -> skips overlapped hook.
    monkeypatch.setattr(trainer_mod, "_FSDP_OVERLAP_PREFETCH_WITH_ADAMW", False)
    t_off = _make_trainer(ep_config=SimpleNamespace(ep_size=8))
    t_off._register_fsdp2_post_step_prefetch_hook()
    assert t_off.optimizer.overlapped_hook is None
    assert len(t_off.optimizer.post_hooks) == 1

    # 4. CheckpointingMixin.save_model invalidates _cached_top_level_src / _cached_top_level_dst.
    from halo.trainers.loop import checkpointing as ckpt_mod  # noqa: PLC0415

    monkeypatch.setattr(ckpt_mod, "reshard_fsdp2_modules", lambda _m: None)
    monkeypatch.setattr(ckpt_mod, "fs_aware_makedirs", lambda _d: None)
    monkeypatch.setattr(ckpt_mod, "restore_config_fields", lambda _f: None)
    monkeypatch.setattr(ckpt_mod, "save_balancing_biases", lambda *_a, **_kw: None)
    saved_calls: list[tuple[str | None, bool]] = []
    t_ep.parallelism_config.is_pp_mode = False
    t_ep._cached_top_level_src = object()
    t_ep._cached_top_level_dst = object()
    t_ep._checkpoint_context = lambda: SimpleNamespace(tokenizer=None)
    t_ep._write_model_payload = lambda _ctx, out, internal: saved_calls.append((out, internal))
    t_ep._mark_model_save_collectives_done = lambda: None
    t_ep.save_model("/tmp/fake-ckpt", _internal_call=True)
    assert t_ep._cached_top_level_src is None
    assert t_ep._cached_top_level_dst is None
    assert saved_calls == [("/tmp/fake-ckpt", True)]


def test_fsdp2_budgeted_gc_overhead_and_muse_glimmer_30b_reserve_arithmetic(monkeypatch):
    """Verify updated ``estimate_fsdp_transient_overhead_bytes`` under ``SHARD_GRAD_OP``, exact Muse-Glimmer-30B
    8x H200 budgeted GC arithmetic at 4k/16k, and that ``HALO_DENSE_GC_FSDP_RESERVE_GIB`` only affects FSDP stacks."""
    gib = 1024**3

    # 1. estimate_fsdp_transient_overhead_bytes: SHARD_GRAD_OP accounts for +local_bytes and up to 6 GiB head/FLCE.
    groups_z2 = [SimpleNamespace(reshard_after_forward=False) for _ in range(13)]
    # 52 layers across 13 groups of 4 layers, ~1.0058 GiB/layer full (~52.3 GiB total), /8 local (~6.54 GiB).
    elems_per_layer = int(52.3 * gib // (52 * 2))
    stack_z2 = []
    for i in range(52):
        mod = _FakeFSDPModule(groups_z2[i // 4])
        mod.w = nn.Parameter(_FakeDTensor(elems_per_layer, elems_per_layer // 8), requires_grad=False)
        stack_z2.append(mod)

    full_bytes = 52 * elems_per_layer * 2
    local_bytes = 52 * (elems_per_layer // 8) * 2
    max_unit_bytes = 4 * elems_per_layer * 2
    expected_z2 = int(max(0, full_bytes - local_bytes) + 2 * max_unit_bytes + min(4 * gib, local_bytes))
    ov_z2 = estimate_fsdp_transient_overhead_bytes(stack_z2)
    assert ov_z2 == expected_z2
    assert 57.0 * gib <= ov_z2 <= 59.0 * gib

    # FULL_SHARD formula remains unchanged.
    groups_z3 = [SimpleNamespace(reshard_after_forward=True) for _ in range(52)]
    stack_z3 = []
    for i in range(52):
        mod = _FakeFSDPModule(groups_z3[i])
        mod.w = nn.Parameter(_FakeDTensor(elems_per_layer, elems_per_layer // 8), requires_grad=False)
        stack_z3.append(mod)
    unit_z3 = elems_per_layer * 2
    expected_z3 = int(min(full_bytes + 2 * unit_z3, local_bytes + 6 * unit_z3 + min(4 * gib, local_bytes)))
    assert estimate_fsdp_transient_overhead_bytes(stack_z3) == expected_z3

    # 2. Exact Muse-Glimmer-30B 8x H200 arithmetic (52 layers, H=6656, I=19968, Q=4096, 140.9 GiB VRAM).
    total_vram = int(140.9 * gib)
    k_full_4k_40, k_mlp_4k_40, save_xdrop_4k = compute_dense_layer_budget(
        52,
        4096,
        6656,
        19968,
        4096,
        total_vram,
        int(40.0 * gib),
        reserve_gib=14.0,
        extra_overhead_bytes=ov_z2,
        is_fsdp=True,
        supports_selective_attn_ckpt=True,
        memopt_swiglu=True,
    )
    assert k_full_4k_40 + k_mlp_4k_40 >= 30
    assert save_xdrop_4k is False

    k_full_4k_35, k_mlp_4k_35, _ = compute_dense_layer_budget(
        52,
        4096,
        6656,
        19968,
        4096,
        total_vram,
        int(35.0 * gib),
        reserve_gib=14.0,
        extra_overhead_bytes=ov_z2,
        is_fsdp=True,
        supports_selective_attn_ckpt=True,
        memopt_swiglu=True,
    )
    assert k_full_4k_35 + k_mlp_4k_35 >= 40

    # 16k context cleanly allocates direct layers while preserving HBM safety margin.
    k_full_16k_40, k_mlp_16k_40, _ = compute_dense_layer_budget(
        52,
        16384,
        6656,
        19968,
        4096,
        total_vram,
        int(40.0 * gib),
        reserve_gib=14.0,
        extra_overhead_bytes=ov_z2,
        is_fsdp=True,
        supports_selective_attn_ckpt=True,
        memopt_swiglu=True,
    )
    assert k_full_16k_40 == 0
    assert 0 <= k_mlp_16k_40 <= 12

    k_full_16k_30, k_mlp_16k_30, _ = compute_dense_layer_budget(
        52,
        16384,
        6656,
        19968,
        4096,
        total_vram,
        int(30.0 * gib),
        reserve_gib=14.0,
        extra_overhead_bytes=ov_z2,
        is_fsdp=True,
        supports_selective_attn_ckpt=True,
        memopt_swiglu=True,
    )
    assert k_full_16k_30 == 0
    assert 8 <= k_mlp_16k_30 <= 22

    # 3. _make_dense_budget_checkpoint_func enforces >=14.0 GiB reserve floor ONLY when is_fsdp=True.
    observed_reserves: list[float] = []

    def _recording_budget(*args, **kwargs):
        observed_reserves.append(float(kwargs["reserve_gib"]))
        return 0, 0, False

    monkeypatch.setattr(gc_mod, "compute_dense_layer_budget", _recording_budget)
    monkeypatch.setattr(gc_mod, "_is_direct_eligible_tensor", lambda _t: True)
    monkeypatch.setattr(gc_mod, "_device_total_vram_bytes", lambda _d: total_vram)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: int(35.0 * gib))

    layer = nn.Linear(8, 8)
    hs = torch.randn(1, 4, 8, requires_grad=True)

    # Single-GPU (is_fsdp=False): keeps state.reserve_gib (13.0) 100% unchanged!
    state_1gpu = _DenseBudgetState([layer], reserve_gib=13.0)
    state_1gpu.is_fsdp = False
    state_1gpu.fsdp_checked_after_wrap = True
    fn_1gpu = _make_dense_budget_checkpoint_func(
        lambda f, *a, **kw: f(*a, **kw), layer=layer, layer_idx=0, state=state_1gpu
    )
    fn_1gpu(lambda x: x, hs)
    assert observed_reserves[-1] == 13.0

    # FSDP2 (is_fsdp=True, state.reserve_gib=12.0): floors to 14.0, and preserves explicit higher reserve (22.5).
    state_fsdp = _DenseBudgetState([layer], reserve_gib=12.0)
    state_fsdp.is_fsdp = True
    state_fsdp.fsdp_checked_after_wrap = True
    fn_fsdp = _make_dense_budget_checkpoint_func(
        lambda f, *a, **kw: f(*a, **kw), layer=layer, layer_idx=0, state=state_fsdp
    )
    fn_fsdp(lambda x: x, hs)
    assert observed_reserves[-1] == 14.0

    state_fsdp_high = _DenseBudgetState([layer], reserve_gib=22.5)
    state_fsdp_high.is_fsdp = True
    state_fsdp_high.fsdp_checked_after_wrap = True
    fn_fsdp_high = _make_dense_budget_checkpoint_func(
        lambda f, *a, **kw: f(*a, **kw), layer=layer, layer_idx=0, state=state_fsdp_high
    )
    fn_fsdp_high(lambda x: x, hs)
    assert observed_reserves[-1] == 22.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
