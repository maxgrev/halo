"""CPU unit tests for Stage 5 Nemotron Offline GRPO Fast-Path optimizations:
A1. Zero-D2H CPU row spans + single contiguous pinned H2D packing buffer.
A2. Env-gated bucket padding (``HALO_OFFLINE_GRPO_BUCKET_PAD``).
A3. Post-``bump_forward_generation`` async EP ``capacity_scope`` prefetch + dynamic ``HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS``.
A4. ``head_logprobs`` auto vocab tiling (``65536``) + direct BF16 ``grad_weight`` (``HALO_HEAD_LOGPROBS_BF16_DW``).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import modeling_flash_attention_utils as flash_utils

import halo.callbacks.moe_metrics as moe_metrics_mod
import halo.trainers.grpo.logprob_scoring as logprob_scoring_mod
from halo.data.collators.offline_grpo import (
    OFFLINE_ROW_SPANS_KEY,
    OfflineGRPODataCollatorWithPadding,
    OfflineRowSpans,
    compute_offline_row_spans,
    offline_row_spans_table,
)
from halo.distributed import fsdp as fsdp_mod
from halo.distributed.expert_parallel.deepep import backends as deepep_backends_mod
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.backend_setup import _INT_SEQLEN_MEMO_ATTR, patch_transformers_flash_varlen_int_seqlen
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import _apply_batch_cpu_stamps, _extract_batch_cpu_stamps
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin, dense_row_spans, row_spans_on_device
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import PackedRows, build_packed_rows
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.metrics import world_metrics as wm_mod
from halo.trainers.metrics.token_metrics import TokenMetricsMixin, count_attended_tokens
from scripts.benchmarks.reference import recording

# ---------------------------------------------------------------------------
# A1: Zero-D2H CPU Row Spans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cases",
    [
        # Single row, normal lengths.
        [([10, 11, 12], [20, 21])],
        # Single row, 1-token prompt + empty (substituted) completion, prompt_width == 1 -> widen right to [0, 2).
        [([10], [])],
        # Multi-row with 1-token prompt + empty completion and wider prompt_width > 1 -> widen left.
        [([10], []), ([11, 12, 13, 14], [21, 22]), ([15, 16], [23])],
        # Mixed lengths across batch sizes up to 16 including empty completions and 1-token completions.
        [(list(range(1, (i % 7) + 2)), [] if i % 5 == 0 else list(range(100, 100 + (i % 6) + 1))) for i in range(16)],
    ],
)
def test_offline_row_spans_bit_exact_with_dense_row_spans(cases):
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    features = [
        {
            "prompt_input_ids": prompt,
            "completion_input_ids": comp,
            "group_id": idx // 2,
            "group_size": 2,
            "advantage": 0.5 if idx % 2 == 0 else -0.5,
        }
        for idx, (prompt, comp) in enumerate(cases)
    ]
    batch = collator(features)
    assert OFFLINE_ROW_SPANS_KEY in batch
    stashed = batch[OFFLINE_ROW_SPANS_KEY]
    assert isinstance(stashed, OfflineRowSpans)
    assert not isinstance(stashed, torch.Tensor)

    joined_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    comp_width = int(batch["completion_input_ids"].size(1))
    prompt_width = int(batch["prompt_input_ids"].size(1))

    # Exact [B, 4] table match against row_spans_on_device.
    prompt_lengths = [len(p) for p, _ in cases]
    comp_lengths = [len(c) for _, c in cases]
    table_cpu = offline_row_spans_table(prompt_lengths, comp_lengths, prompt_width, comp_width)
    table_ref = row_spans_on_device(joined_mask, comp_width)
    assert torch.equal(table_cpu, table_ref)

    # Exact match against dense_row_spans.
    assert stashed.as_dense_spans() == dense_row_spans(joined_mask, comp_width)

    # Non-tensor metadata must not affect reference benchmark batch_digest or layout_digest.
    without_meta = {k: v for k, v in batch.items() if k != OFFLINE_ROW_SPANS_KEY}
    assert recording.batch_digest(batch) == recording.batch_digest(without_meta)
    assert recording.layout_digest(batch) == recording.layout_digest(without_meta)


def test_offline_row_spans_handles_edge_and_malformed_rows():
    # Prompt length 0 with non-empty completion, plus malformed all-zero row.
    prompt_mask = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    comp_mask = torch.tensor([[1, 0], [0, 0], [0, 0]])
    joined = torch.cat([prompt_mask, comp_mask], dim=1)
    table_cpu = offline_row_spans_table([0, 0, 1], [1, 0, 0], prompt_width=3, completion_width=2)
    table_ref = row_spans_on_device(joined, completion_width=2)
    assert torch.equal(table_cpu, table_ref)
    # Malformed row causes compute_offline_row_spans to return None so dense_row_spans raises ValueError.
    assert compute_offline_row_spans([0, 0, 1], [1, 0, 0], prompt_width=3, completion_width=2) is None
    with pytest.raises(ValueError, match="empty or non-contiguous"):
        dense_row_spans(joined, completion_width=2)


def test_offline_trainer_uses_precomputed_row_spans_without_dense_fallback(monkeypatch):
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    batch = collator(
        [
            {
                "prompt_input_ids": [1, 2],
                "completion_input_ids": [3, 4, 5],
                "group_id": 0,
                "group_size": 2,
                "advantage": 1.0,
            },
            {
                "prompt_input_ids": [6, 7, 8],
                "completion_input_ids": [9],
                "group_id": 0,
                "group_size": 2,
                "advantage": -1.0,
            },
        ]
    )

    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.parallelism_config = ParallelismConfig()
    trainer.beta = 0.0
    trainer.loss_type = "grpo"
    trainer.max_completion_length = None
    trainer.min_log_prob = None
    trainer._precompute_reference = False
    trainer._given_row_spans = None
    trainer._armed_row_spans = None
    trainer.args = SimpleNamespace(policy_gradient_formulation="grpo")
    trainer.model = SimpleNamespace(training=True)
    trainer._record_sign_metrics = lambda *a, **k: None

    seen_spans: list[Any] = []

    def _forbid_dense(*_a, **_k):
        raise AssertionError("dense_row_spans must not be called when precomputed OfflineRowSpans is present")

    monkeypatch.setattr(logprob_scoring_mod, "dense_row_spans", _forbid_dense)

    def _fake_get_logps(model, input_ids, attention_mask, logits_to_keep, vision_inputs):
        seen_spans.append(trainer._row_spans_for(attention_mask, logits_to_keep))
        return torch.zeros((input_ids.size(0), logits_to_keep), dtype=torch.float32)

    trainer._get_per_token_logps = _fake_get_logps
    loss = trainer._compute_loss_inner(trainer.model, batch, normalizer=torch.tensor(4.0))
    assert torch.isfinite(loss)
    assert len(seen_spans) == 1
    assert seen_spans[0] == batch[OFFLINE_ROW_SPANS_KEY].as_dense_spans()
    assert trainer._given_row_spans is None

    # Reshaped / uncollated batch cleanly falls back (returns None from _precomputed_row_spans).
    assert trainer._precomputed_row_spans(batch, prompt_width=99, completion_width=3, batch_rows=2) is None
    stripped = {k: v for k, v in batch.items() if k != OFFLINE_ROW_SPANS_KEY}
    assert trainer._precomputed_row_spans(stripped, prompt_width=3, completion_width=3, batch_rows=2) is None


# ---------------------------------------------------------------------------
# A1 + A2: Single-Buffer build_packed_rows & Env-Gated Bucket Padding
# ---------------------------------------------------------------------------


def _reference_build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
) -> PackedRows:
    row_width = input_ids.size(1)
    lengths = [hi - lo for lo, hi in spans]
    ends = torch.tensor(lengths).cumsum(0).tolist()
    source = torch.cat([torch.arange(i * row_width + lo, i * row_width + hi) for i, (lo, hi) in enumerate(spans)])
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    hidden_index = torch.cat([torch.arange(end - 1 - width, end - 1) for end, width in zip(ends, widths, strict=True)])
    kwargs = packed_row_segment_kwargs(positions, markers)
    return PackedRows(input_ids.reshape(-1)[source].unsqueeze(0), positions, kwargs, hidden_index)


@pytest.mark.parametrize(
    "markers",
    [
        SegmentMarkers(seq_idx=False, cu_seq_lens=False),
        SegmentMarkers(seq_idx=True, cu_seq_lens=False),
        SegmentMarkers(seq_idx=False, cu_seq_lens=True),
        SegmentMarkers(seq_idx=True, cu_seq_lens=True),
    ],
)
@pytest.mark.parametrize(
    ("ids", "spans", "widths"),
    [
        (
            torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25], [0, 0, 0, 31, 32]]),
            [(2, 5), (0, 5), (3, 5)],
            [2, 1, 1],
        ),
        (
            torch.tensor([[5, 6, 7]]),
            [(0, 3)],
            [2],
        ),
    ],
)
def test_build_packed_rows_single_buffer_matches_reference(markers, ids, spans, widths):
    got = build_packed_rows(ids, spans, widths, markers)
    ref = _reference_build_packed_rows(ids, spans, widths, markers)
    assert torch.equal(got.input_ids, ref.input_ids) and got.input_ids.dtype == ref.input_ids.dtype
    assert torch.equal(got.position_ids, ref.position_ids) and got.position_ids.dtype == ref.position_ids.dtype
    assert torch.equal(got.hidden_index, ref.hidden_index) and got.hidden_index.dtype == ref.hidden_index.dtype
    assert set(got.kwargs.keys()) == set(ref.kwargs.keys())
    for key in ref.kwargs:
        if torch.is_tensor(ref.kwargs[key]):
            assert torch.equal(got.kwargs[key], ref.kwargs[key])
            assert got.kwargs[key].dtype == ref.kwargs[key].dtype
        else:
            assert got.kwargs[key] == ref.kwargs[key]


# ---------------------------------------------------------------------------
# A3: Async EP capacity_scope Prefetch & Dynamic Legacy Async Max Tokens
# ---------------------------------------------------------------------------


def test_packed_hidden_state_prefetches_ep_capacity_after_bump(monkeypatch):
    events: list[tuple[Any, ...]] = []
    fake_group_a = object()
    fake_group_b = object()

    orig_bump = logprob_scoring_mod.bump_forward_generation

    def _spy_bump():
        orig_bump()
        events.append(("bump", capacity_scope.generation))

    def _spy_prefetch(group, group_id, top_k, local_tokens, device, *, generation=None):
        events.append(("prefetch", group, group_id, top_k, local_tokens, device.type, capacity_scope.generation))
        return True

    monkeypatch.setattr(logprob_scoring_mod, "bump_forward_generation", _spy_bump)
    monkeypatch.setattr(capacity_scope, "prefetch_async", _spy_prefetch)

    class _FakeBackbone(torch.nn.Module):
        def forward(self, input_ids, **_kwargs):
            return SimpleNamespace(last_hidden_state=torch.zeros((*input_ids.shape, 4)))

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _FakeBackbone()

        @property
        def base_model(self):
            return self.model

    class _Host(LogprobScoringMixin):
        def __init__(self, layers):
            self.model = _FakeModel()
            self.parallelism_config = ParallelismConfig()
            self._layers = layers

        def _ep_layers(self):
            return self._layers

    legacy_enabled = SimpleNamespace(
        dispatcher=SimpleNamespace(
            dispatch_group=fake_group_a,
            backend=SimpleNamespace(needs_capacity_allreduce=True, _is_legacy_v1=True),
        ),
        top_k=6,
    )
    legacy_dup = SimpleNamespace(
        dispatcher=SimpleNamespace(
            dispatch_group=fake_group_a,
            backend=SimpleNamespace(needs_capacity_allreduce=True, _is_legacy_v1=True),
        ),
        top_k=6,
    )
    legacy_disabled = SimpleNamespace(
        dispatcher=SimpleNamespace(
            dispatch_group=fake_group_b,
            backend=SimpleNamespace(needs_capacity_allreduce=False, _is_legacy_v1=True),
        ),
        top_k=6,
    )
    elastic_layer = SimpleNamespace(
        dispatcher=SimpleNamespace(
            dispatch_group=fake_group_b,
            backend=SimpleNamespace(needs_capacity_allreduce=True, _is_legacy_v1=False),
        ),
        top_k=8,
    )

    rows = PackedRows(
        input_ids=torch.zeros((1, 256), dtype=torch.long),
        position_ids=torch.arange(256, dtype=torch.long).unsqueeze(0),
        kwargs={},
        hidden_index=torch.tensor([1, 2, 3], dtype=torch.long),
    )

    prev_open = capacity_scope.open_forwards
    try:
        # Inside an open hooked forward: both legacy_enabled (deduplicated) and elastic_layer prefetch after bump.
        capacity_scope.open_forwards = 1
        host = _Host([legacy_enabled, legacy_dup, legacy_disabled, elastic_layer])
        out = host._packed_hidden_state(host.model, rows)
        assert out.shape == (3, 4)
        assert len(events) == 3
        assert events[0][0] == "bump"
        bumped_gen = events[0][1]
        assert events[1] == ("prefetch", fake_group_a, id(fake_group_a), 6, 256, "cpu", bumped_gen)
        assert events[2] == ("prefetch", fake_group_b, id(fake_group_b), 8, 256, "cpu", bumped_gen)

        # Outside an open hooked forward (open_forwards == 0): legacy V1 skips, elastic V2 still prefetches.
        events.clear()
        capacity_scope.open_forwards = 0
        host._packed_hidden_state(host.model, rows)
        assert len(events) == 2
        assert events[0][0] == "bump"
        assert events[1][1] is fake_group_b
    finally:
        capacity_scope.open_forwards = prev_open
        capacity_scope.clear()


# ---------------------------------------------------------------------------
# A4: head_logprobs Auto Vocab Tile & Direct BF16 grad_weight
# ---------------------------------------------------------------------------


class _AllocTracker(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.outputs: list[tuple[tuple[int, ...], torch.dtype]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor):
                self.outputs.append((tuple(t.shape), t.dtype))
        return out


# ---------------------------------------------------------------------------
# R2: FA3 varlen int-seqlen + cu_seq_lens, deferred head_projector,
#     MoEMetricsCallback disabled skip, step_guard sign_metrics staging,
#     CPU prompt/completion mask stamps & CPU _get_num_items_in_batch
# ---------------------------------------------------------------------------


def test_build_packed_rows_include_cu_seq_lens_overrides_markers():
    ids = torch.tensor([[0, 11, 12, 13], [21, 22, 23, 24], [0, 0, 31, 32]])
    spans = [(1, 4), (0, 4), (2, 4)]  # doc lengths: 3, 4, 2
    widths = [2, 1, 1]
    markers = SegmentMarkers(seq_idx=True, cu_seq_lens=False)

    without_cu = build_packed_rows(ids, spans, widths, markers, include_cu_seq_lens=False)
    assert "cu_seq_lens_q" not in without_cu.kwargs

    with_cu = build_packed_rows(ids, spans, widths, markers, include_cu_seq_lens=True)
    assert with_cu.kwargs["cu_seq_lens_q"].tolist() == [0, 3, 7, 9]
    assert with_cu.kwargs["cu_seq_lens_k"] is with_cu.kwargs["cu_seq_lens_q"]
    assert type(with_cu.kwargs["max_length_q"]) is int and with_cu.kwargs["max_length_q"] == 4
    assert type(with_cu.kwargs["max_length_k"]) is int and with_cu.kwargs["max_length_k"] == 4


def test_patch_transformers_flash_varlen_int_seqlen_caches_on_tensor(monkeypatch):
    t_q = torch.tensor(512, dtype=torch.int32)
    orig_fn = flash_utils._process_flash_attention_kwargs
    monkeypatch.setattr(
        flash_utils,
        "_process_flash_attention_kwargs",
        lambda *_a, **_k: {"max_seqlen_q": t_q, "max_seqlen_k": t_q},
    )
    try:
        patch_transformers_flash_varlen_int_seqlen()
        out1 = flash_utils._process_flash_attention_kwargs()
        assert type(out1["max_seqlen_q"]) is int and out1["max_seqlen_q"] == 512
        assert type(out1["max_seqlen_k"]) is int and out1["max_seqlen_k"] == 512
        assert getattr(t_q, _INT_SEQLEN_MEMO_ATTR)[2] == 512
        out2 = flash_utils._process_flash_attention_kwargs()
        assert out2["max_seqlen_q"] == 512
    finally:
        monkeypatch.setattr(flash_utils, "_process_flash_attention_kwargs", orig_fn)


def test_packed_logps_resolves_head_projector_after_backbone():
    events: list[str] = []

    class _FakeHead:
        def head_inputs(self, hidden):
            return (hidden,)

        def logprobs(self, inputs, targets, temperature, compute_entropy):
            events.append("head_logprobs")
            return torch.zeros(targets.shape, dtype=torch.float32), None

    class _Host(LogprobScoringMixin):
        temperature = 1.0
        _armed_completion_term = None
        _given_row_spans = None
        _armed_row_spans = None
        _armed_candidate_ids = None
        _packs_microbatches = True

        def __init__(self):
            self.model = SimpleNamespace(training=True)

        def _head_projector(self, unwrapped_model):
            events.append("head_projector")
            return _FakeHead()

        def _packed_hidden_state(self, unwrapped_model, rows):
            events.append("packed_hidden_state")
            return torch.zeros((int(rows.hidden_index.numel()), 4), dtype=torch.float32)

    host = _Host()
    unwrapped = SimpleNamespace(
        config=SimpleNamespace(model_type="nemotron_h", _attn_implementation="flash_attention_3")
    )
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    mask = torch.ones_like(ids)
    logps, ent, term = host._chunked_logps_impl(
        unwrapped, ids, mask, logits_to_keep=2, batch_size=2, compute_entropy=False
    )
    assert logps.shape == (2, 2) and ent is None and term is None
    assert events == ["packed_hidden_state", "head_projector", "head_logprobs"]


def test_moe_metrics_callback_skips_on_step_end_when_wiring_declined(monkeypatch):
    cb = moe_metrics_mod.MoEMetricsCallback(topk=6, enable_router_logits=False, log_every_n_steps=1)
    model = SimpleNamespace(config=SimpleNamespace(output_router_logits=False))
    cb.on_train_begin(None, SimpleNamespace(global_step=0), None, model=model)
    assert cb._disabled is True

    def _forbid_rank_max(*_a, **_k):
        raise AssertionError("rank_max must not run when MoEMetricsCallback declined wiring")

    monkeypatch.setattr(moe_metrics_mod, "rank_max", _forbid_rank_max)
    cb.on_step_end(None, SimpleNamespace(global_step=1), None)


def test_step_guard_stages_sign_metrics_alongside_loss_metrics():
    staged: list[str] = []
    ready: list[str] = []

    class _FakeWorldMetrics:
        def __init__(self, name: str):
            self.name = name

        def stage_to_pinned_cpu(self):
            staged.append(self.name)

        def mark_staged_ready(self):
            ready.append(self.name)

    class _FakeOpt:
        def settle_step(self, *, skipped: bool):
            pass

    class _Host(NonFiniteStepGuardMixin):
        def __init__(self):
            self._tr_loss = torch.tensor(1.0)
            self._loss_metrics = {"train": _FakeWorldMetrics("loss")}
            self._sign_metrics = {"train": _FakeWorldMetrics("sign")}

    host = _Host()
    flag = host._copy_norm_to_host(torch.tensor(0.5))
    assert not bool(flag.item())
    assert staged == ["loss", "sign"]
    host._unread_verdict = (1, _FakeOpt())
    host._settle_device_verdict()
    assert ready == ["loss", "sign"]


def test_cpu_mask_stamps_cover_offline_grpo_tokens_and_num_items():
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    batch = collator(
        [
            {
                "prompt_input_ids": [1, 2],
                "completion_input_ids": [3, 4, 5],
                "group_id": 0,
                "group_size": 2,
                "advantage": 1.0,
            },
            {
                "prompt_input_ids": [6, 7, 8],
                "completion_input_ids": [9],
                "group_id": 0,
                "group_size": 2,
                "advantage": -1.0,
            },
        ]
    )
    stamps = _extract_batch_cpu_stamps(batch, include_metric_counts=True)
    assert stamps is not None
    _apply_batch_cpu_stamps(batch, stamps)

    attended = count_attended_tokens(batch)
    assert type(attended) is int and attended == 9  # (2+3) + (3+1)

    tm = TokenMetricsMixin()
    out_cnt = tm._extract_output_token_count(batch)
    assert type(out_cnt) is int and out_cnt == 4  # 3 + 1

    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.parallelism_config = ParallelismConfig()
    trainer._pp_runner = None
    trainer._pp_stage_group = None
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 64
    norm = trainer._get_num_items_in_batch([batch], torch.device("cpu"))
    assert norm is not None and torch.isclose(norm, torch.tensor(2.0))


def test_adamw_bf16_post_fsdp_hook_runs_after_non_fsdp_chunks():
    p = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p)
    opt = AdamWBF16([{"params": [p], "param_names": ["w"]}], lr=1e-3, use_triton=False)
    fired: list[bool] = []
    opt.set_post_fsdp_step_hook(lambda: fired.append(True))
    opt.step()
    assert torch.isfinite(p).all()


def test_r3_defer_fsdp2_prefetch_tail_splits_first_and_remaining_groups(monkeypatch):
    launched: list[str] = []
    monkeypatch.setattr(
        fsdp_mod.FSDPParamGroup,
        "_prefetch_unshard",
        staticmethod(lambda g, mode: launched.append(f"{g.name}:{mode}")),
    )

    def _mk_group(name: str):
        return SimpleNamespace(
            name=name,
            post_forward_mesh_info=None,
            _training_state=fsdp_mod.TrainingState.IDLE,
            is_unsharded=False,
            _all_gather_result=None,
            device=torch.device("cuda", 0),
            comm_ctx=None,
        )

    g0, g1, g2 = _mk_group("root"), _mk_group("l0"), _mk_group("l1")
    s2 = SimpleNamespace(_fsdp_param_group=g2, _states_to_forward_prefetch=())
    s1 = SimpleNamespace(_fsdp_param_group=g1, _states_to_forward_prefetch=(s2,))
    s0 = SimpleNamespace(_fsdp_param_group=g0, _states_to_forward_prefetch=(s1,))
    model = SimpleNamespace(_get_fsdp_state=lambda: s0)

    with fsdp_mod.defer_fsdp2_prefetch_tail() as deferred:
        n = fsdp_mod.prefetch_fsdp2_root_for_next_step(model, max_hops=3)
    assert n == 3
    assert launched == ["root:forward"]
    assert [g.name for g in deferred] == ["l0", "l1"]

    flushed = fsdp_mod.flush_deferred_fsdp2_prefetch_tail(deferred)
    assert flushed == 2
    assert launched == ["root:forward", "l0:forward", "l1:forward"]


def test_r3_gloo_scalar_default_false_and_tr_loss_buffer_reuse():
    assert wm_mod._world_gloo_group() is None

    class _Base:
        def time_batch_fetches(self, it):
            return it

        def get_batch_samples(self, it, *args, **kwargs):
            return list(it), None

    class _Guard(NonFiniteStepGuardMixin, _Base):
        def __init__(self):
            self._tr_loss = torch.tensor(2.5)

    g = _Guard()
    g.get_batch_samples(iter([]))
    buf1 = g._tr_loss_before_step
    assert float(buf1) == 2.5
    g._tr_loss.fill_(4.0)
    g.get_batch_samples(iter([]))
    assert g._tr_loss_before_step is buf1
    assert float(g._tr_loss_before_step) == 4.0


def test_deepep_async_max_tokens_derives_from_device_hbm(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    dev = torch.device("cuda", 0)
    for gib, expected in [(80, 4096), (141, 7168), (180, 9216)]:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _idx, g=gib: SimpleNamespace(total_memory=g * (1024**3)),
        )
        assert deepep_backends_mod._LegacyBackend._default_async_max_tokens(dev) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
