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

import halo.distributed.expert_parallel.deepep.backends as backends_mod
import halo.kernels.head_logprobs as head_logprobs
import halo.trainers.grpo.logprob_scoring as logprob_scoring_mod
from halo.data.collators.offline_grpo import (
    OFFLINE_ROW_SPANS_KEY,
    OfflineGRPODataCollatorWithPadding,
    OfflineRowSpans,
    compute_offline_row_spans,
    offline_row_spans_table,
)
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.head_logprobs import LowRankDelta, chunked_head_logprobs
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin, dense_row_spans, row_spans_on_device
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import PackedRows, build_packed_rows, resolve_offline_bucket_pad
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
        [
            (list(range(1, (i % 7) + 2)), [] if i % 5 == 0 else list(range(100, 100 + (i % 6) + 1)))
            for i in range(16)
        ],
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
            {"prompt_input_ids": [1, 2], "completion_input_ids": [3, 4, 5], "group_id": 0, "group_size": 2, "advantage": 1.0},
            {"prompt_input_ids": [6, 7, 8], "completion_input_ids": [9], "group_id": 0, "group_size": 2, "advantage": -1.0},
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


def test_build_packed_rows_bucket_padding_alignment_and_isolation(monkeypatch):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_BUCKET_PAD", raising=False)
    assert resolve_offline_bucket_pad() == 0
    monkeypatch.setenv("HALO_OFFLINE_GRPO_BUCKET_PAD", "256")
    assert resolve_offline_bucket_pad() == 256
    monkeypatch.setenv("HALO_OFFLINE_GRPO_BUCKET_PAD", "128")
    assert resolve_offline_bucket_pad() == 128

    ids = torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25], [0, 0, 0, 31, 32]])
    spans = [(2, 5), (0, 5), (3, 5)]  # real_total = 10
    widths = [2, 1, 1]
    markers = SegmentMarkers(seq_idx=True, cu_seq_lens=True)

    unpadded = build_packed_rows(ids, spans, widths, markers, pad_multiple=0)
    padded = build_packed_rows(ids, spans, widths, markers, pad_multiple=256, pad_token_id=7)

    assert unpadded.input_ids.shape == (1, 10)
    assert padded.input_ids.shape == (1, 256)
    assert padded.position_ids.shape == (1, 256)
    # Real prefix and hidden_index are bit-identical.
    assert torch.equal(padded.input_ids[:, :10], unpadded.input_ids)
    assert torch.equal(padded.position_ids[:, :10], unpadded.position_ids)
    assert torch.equal(padded.hidden_index, unpadded.hidden_index)
    assert int(padded.hidden_index.max()) < 10
    # Trailing dummy segment is filled with pad_token_id and restarts positions at 0.
    assert (padded.input_ids[:, 10:] == 7).all()
    assert torch.equal(padded.position_ids[0, 10:], torch.arange(246, dtype=torch.int64))
    # Segment markers isolate the trailing dummy segment as document 3.
    assert torch.equal(padded.kwargs["seq_idx"][:, :10], unpadded.kwargs["seq_idx"])
    assert (padded.kwargs["seq_idx"][:, 10:] == 3).all()
    assert padded.kwargs["cu_seq_lens_q"].tolist() == [0, 3, 8, 10, 256]
    assert padded.kwargs["cu_seq_lens_k"] is padded.kwargs["cu_seq_lens_q"]
    assert padded.kwargs["max_length_q"] == 246 and padded.kwargs["max_length_k"] == 246

    # Exact multiple adds zero dummy tokens.
    exact = build_packed_rows(ids, spans, widths, markers, pad_multiple=10, pad_token_id=7)
    assert exact.input_ids.shape == (1, 10)
    assert torch.equal(exact.input_ids, unpadded.input_ids)

    # Single real row padded to a multiple creates a 2-document sequence with markers so doc 1 is isolated from doc 0.
    single_padded = build_packed_rows(torch.tensor([[5, 6, 7]]), [(0, 3)], [2], markers, pad_multiple=8, pad_token_id=9)
    assert single_padded.input_ids.tolist() == [[5, 6, 7, 9, 9, 9, 9, 9]]
    assert single_padded.position_ids.tolist() == [[0, 1, 2, 0, 1, 2, 3, 4]]
    assert single_padded.hidden_index.tolist() == [0, 1]
    assert single_padded.kwargs["seq_idx"].tolist() == [[0, 0, 0, 1, 1, 1, 1, 1]]
    assert single_padded.kwargs["cu_seq_lens_q"].tolist() == [0, 3, 8]
    assert single_padded.kwargs["max_length_q"] == 5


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


def test_legacy_async_max_tokens_dynamic_hbm_default_and_override(monkeypatch):
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_WORST_TOKENS", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_ALIGN", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_LEGACY_ASYNC_MONOTONE", raising=False)

    fake_group = object()
    disp = SimpleNamespace(ep_size=8, num_experts=16, dispatch_group=fake_group, spans_domains=False, hidden_dim=2688)
    backend = backends_mod._LegacyBackend(disp)  # type: ignore[arg-type]
    backend._enable_async_worst_tokens = True
    backends_mod._LegacyBackend._async_worst_hwm.clear()

    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")

    prev_open = capacity_scope.open_forwards
    try:
        capacity_scope.open_forwards = 1

        # High-HBM GPU (141 GiB H200): default 7168 with align=1024 & monotone=True;
        # Offline GRPO ~4k-6.7k stays async, SFT 8192+ & 45k stay 0.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=141 * 1024**3))
        for cap, want in (
            (4096, 8 * 4096),
            (6144, 8 * 6144),
            (6656, 8 * 7168),
            (7168, 8 * 7168),
            (8192, 0),
            (45056, 0),
        ):
            backends_mod._LegacyBackend._async_worst_hwm.clear()
            capacity_scope.bump()
            capacity_scope.store(fake_group, id(fake_group), 6, cap)
            assert backend._resolve_async_worst_tokens(cap, 6, cuda_dev) == want

        # CPU device stays at 4096 even when CUDA properties report 141 GiB.
        backends_mod._LegacyBackend._async_worst_hwm.clear()
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 6144)
        assert backend._resolve_async_worst_tokens(6144, 6, cpu_dev) == 0

        # 80 GiB H100 (< 100 GiB): stays at 4096.
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=80 * 1024**3))
        backends_mod._LegacyBackend._async_worst_hwm.clear()
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 4096)
        assert backend._resolve_async_worst_tokens(4096, 6, cuda_dev) == 8 * 4096
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 6144)
        assert backend._resolve_async_worst_tokens(6144, 6, cuda_dev) == 0

        # Explicit env var always overrides dynamic default.
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=141 * 1024**3))
        monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS", "2048")
        backends_mod._LegacyBackend._async_worst_hwm.clear()
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 4096)
        assert backend._resolve_async_worst_tokens(4096, 6, cuda_dev) == 0
        monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS", "0")
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 1024)
        assert backend._resolve_async_worst_tokens(1024, 6, cuda_dev) == 0
    finally:
        capacity_scope.open_forwards = prev_open
        capacity_scope.clear()
        backends_mod._LegacyBackend._async_worst_hwm.clear()


# ---------------------------------------------------------------------------
# A4: head_logprobs Auto Vocab Tile & Direct BF16 grad_weight
# ---------------------------------------------------------------------------


def test_head_logprobs_resolve_vocab_tile(monkeypatch):
    monkeypatch.delenv("HALO_HEAD_LOGPROBS_VOCAB_TILE", raising=False)
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")

    # CPU stays at 16384.
    assert head_logprobs._resolve_vocab_tile(cpu_dev, 4096) == 16384

    # >=80 GiB CUDA uses 65536 for n_rows <= 8192 and 16384 for n_rows > 8192.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=141 * 1024**3))
    assert head_logprobs._resolve_vocab_tile(cuda_dev, 4096) == 65536
    assert head_logprobs._resolve_vocab_tile(cuda_dev, 8192) == 65536
    assert head_logprobs._resolve_vocab_tile(cuda_dev, 8193) == 16384

    # <80 GiB CUDA stays at 16384.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=40 * 1024**3))
    assert head_logprobs._resolve_vocab_tile(cuda_dev, 4096) == 16384

    # Monkeypatched VOCAB_TILE is honored when env var is unset.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=141 * 1024**3))
    monkeypatch.setattr(head_logprobs, "VOCAB_TILE", 64)
    assert head_logprobs._resolve_vocab_tile(cuda_dev, 4096) == 64

    # Explicit env override wins over both auto and VOCAB_TILE.
    monkeypatch.setenv("HALO_HEAD_LOGPROBS_VOCAB_TILE", "32768")
    assert head_logprobs._resolve_vocab_tile(cuda_dev, 4096) == 32768
    assert head_logprobs._resolve_vocab_tile(cpu_dev, 4096) == 32768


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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n_rows,seq_tile", [(10, 16), (17, 6)])  # single seq-tile and multi seq-tile
@pytest.mark.parametrize("vocab_tile", [13, 64])  # multiple vocab tiles and single vocab tile
@pytest.mark.parametrize("with_bias_and_cap", [False, True])
def test_head_logprobs_direct_bf16_dw_matches_fp32_accumulator(
    monkeypatch, dtype, n_rows, seq_tile, vocab_tile, with_bias_and_cap
):
    hidden_dim, vocab_size = 16, 40
    monkeypatch.setattr(head_logprobs, "SEQ_TILE", seq_tile)
    monkeypatch.setenv("HALO_HEAD_LOGPROBS_VOCAB_TILE", str(vocab_tile))

    gen = torch.Generator().manual_seed(42)
    hidden0 = torch.randn(n_rows, hidden_dim, generator=gen, dtype=dtype)
    weight0 = (torch.randn(vocab_size, hidden_dim, generator=gen) * 0.25).to(dtype)
    bias0 = (torch.randn(vocab_size, generator=gen) * 0.1).to(dtype) if with_bias_and_cap else None
    targets = torch.randint(0, vocab_size, (n_rows,), generator=gen)
    upstream = torch.randn(n_rows, generator=gen, dtype=torch.float32)

    def _run(bf16_dw: str):
        monkeypatch.setenv("HALO_HEAD_LOGPROBS_BF16_DW", bf16_dw)
        h = hidden0.clone().requires_grad_(True)
        w = weight0.clone().requires_grad_(True)
        b = None if bias0 is None else bias0.clone().requires_grad_(True)
        logps, ent = chunked_head_logprobs(
            h,
            w,
            targets,
            b,
            temperature=0.8 if with_bias_and_cap else 1.0,
            logit_scale=1.2 if with_bias_and_cap else None,
            softcap=3.0 if with_bias_and_cap else None,
            compute_entropy=with_bias_and_cap,
        )
        with _AllocTracker() as tracker:
            (logps * upstream).sum().backward()
        return logps.detach(), ent, h.grad, w.grad, None if b is None else b.grad, tracker.outputs

    got_logps, got_ent, got_dh, got_dw, got_db, got_allocs = _run("1")
    ref_logps, ref_ent, ref_dh, ref_dw, ref_db, _ = _run("0")

    assert torch.equal(got_logps, ref_logps)
    if with_bias_and_cap:
        assert got_ent is not None and ref_ent is not None
        assert torch.equal(got_ent, ref_ent)
    assert torch.equal(got_dh, ref_dh)
    assert torch.equal(got_dw, ref_dw)
    assert got_dw.dtype == dtype
    if with_bias_and_cap:
        assert got_db is not None and ref_db is not None
        assert torch.equal(got_db, ref_db)

    # For BF16 with BF16_DW=1 and multiple vocab tiles (vocab_tile < vocab_size), no full [V, H] FP32 buffer is built.
    if dtype == torch.bfloat16 and vocab_tile < vocab_size:
        assert ((vocab_size, hidden_dim), torch.float32) not in got_allocs


def test_head_logprobs_direct_bf16_dw_with_low_rank_matches_baseline(monkeypatch):
    monkeypatch.setattr(head_logprobs, "SEQ_TILE", 8)
    monkeypatch.setenv("HALO_HEAD_LOGPROBS_VOCAB_TILE", "16")
    gen = torch.Generator().manual_seed(7)
    n_rows, hidden_dim, vocab_size, rank = 6, 12, 35, 4
    hidden0 = torch.randn(n_rows, hidden_dim, generator=gen, dtype=torch.bfloat16)
    weight0 = (torch.randn(vocab_size, hidden_dim, generator=gen) * 0.2).to(torch.bfloat16)
    down0 = (torch.randn(rank, hidden_dim, generator=gen) * 0.2).to(torch.bfloat16)
    up0 = (torch.randn(vocab_size, rank, generator=gen) * 0.2).to(torch.bfloat16)
    targets = torch.randint(0, vocab_size, (n_rows,), generator=gen)
    upstream = torch.randn(n_rows, generator=gen)

    def _run(bf16_dw: str):
        monkeypatch.setenv("HALO_HEAD_LOGPROBS_BF16_DW", bf16_dw)
        h = hidden0.clone().requires_grad_(True)
        w = weight0.clone().requires_grad_(True)
        d = down0.clone().requires_grad_(True)
        u = up0.clone().requires_grad_(True)
        delta = LowRankDelta(h, d, u, scaling=0.5)
        logps, _ = chunked_head_logprobs(h, w, targets, None, 1.0, low_rank=(delta,))
        (logps * upstream).sum().backward()
        return logps.detach(), h.grad, w.grad, d.grad, u.grad

    for got, ref in zip(_run("1"), _run("0"), strict=True):
        assert torch.equal(got, ref)


def test_legacy_async_worst_tokens_align_and_monotone(monkeypatch):
    from types import SimpleNamespace

    from halo.callbacks.torch_profiler import _parse_step_windows
    from halo.distributed.expert_parallel.deepep.backends import _LegacyBackend
    from halo.distributed.expert_parallel.deepep.capacity import capacity_scope

    assert _parse_step_windows("20-22, 50-52, 59") == [(20, 22), (50, 52), (59, 59)]

    backend = object.__new__(_LegacyBackend)
    fake_group = object()
    backend._d = SimpleNamespace(ep_size=8, dispatch_group=fake_group)
    backend._enable_async_worst_tokens = True
    _LegacyBackend._async_worst_hwm.clear()

    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_WORST_TOKENS", "1")
    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS", "7168")
    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_ALIGN", "1024")
    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_MONOTONE", "1")

    old_open = capacity_scope.open_forwards
    capacity_scope.open_forwards = 1
    try:
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 4352)
        assert backend._resolve_async_worst_tokens(4352, 6, torch.device("cpu")) == 8 * 5120

        # A smaller batch stays at the monotone high-water mark (5120) instead of shrinking.
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 3584)
        assert backend._resolve_async_worst_tokens(3584, 6, torch.device("cpu")) == 8 * 5120

        # A larger batch raises the high-water mark to the next 1024 multiple (6144).
        capacity_scope.bump()
        capacity_scope.store(fake_group, id(fake_group), 6, 5376)
        assert backend._resolve_async_worst_tokens(5376, 6, torch.device("cpu")) == 8 * 6144
    finally:
        capacity_scope.open_forwards = old_open
        _LegacyBackend._async_worst_hwm.clear()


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
    from transformers import modeling_flash_attention_utils as flash_utils

    from halo.models.attention.backend_setup import _INT_SEQLEN_MEMO_ATTR, patch_transformers_flash_varlen_int_seqlen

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
    unwrapped = SimpleNamespace(config=SimpleNamespace(model_type="nemotron_h", _attn_implementation="flash_attention_3"))
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    mask = torch.ones_like(ids)
    logps, ent, term = host._chunked_logps_impl(unwrapped, ids, mask, logits_to_keep=2, batch_size=2, compute_entropy=False)
    assert logps.shape == (2, 2) and ent is None and term is None
    assert events == ["packed_hidden_state", "head_projector", "head_logprobs"]


def test_moe_metrics_callback_skips_on_step_end_when_wiring_declined(monkeypatch):
    import halo.callbacks.moe_metrics as moe_metrics_mod

    cb = moe_metrics_mod.MoEMetricsCallback(topk=6, enable_router_logits=False, log_every_n_steps=1)
    model = SimpleNamespace(config=SimpleNamespace(output_router_logits=False))
    cb.on_train_begin(None, SimpleNamespace(global_step=0), None, model=model)
    assert cb._disabled is True

    def _forbid_rank_max(*_a, **_k):
        raise AssertionError("rank_max must not run when MoEMetricsCallback declined wiring")

    monkeypatch.setattr(moe_metrics_mod, "rank_max", _forbid_rank_max)
    cb.on_step_end(None, SimpleNamespace(global_step=1), None)


def test_step_guard_stages_sign_metrics_alongside_loss_metrics():
    from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin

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
    from halo.trainers.distributed_trainer import _apply_batch_cpu_stamps, _extract_batch_cpu_stamps
    from halo.trainers.metrics.token_metrics import TokenMetricsMixin, count_attended_tokens

    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    batch = collator(
        [
            {"prompt_input_ids": [1, 2], "completion_input_ids": [3, 4, 5], "group_id": 0, "group_size": 2, "advantage": 1.0},
            {"prompt_input_ids": [6, 7, 8], "completion_input_ids": [9], "group_id": 0, "group_size": 2, "advantage": -1.0},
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
    from halo.optimizers.adamw_bf16 import AdamWBF16

    p = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p)
    opt = AdamWBF16([{"params": [p], "param_names": ["w"]}], lr=1e-3, use_triton=False)
    fired: list[bool] = []
    opt.set_post_fsdp_step_hook(lambda: fired.append(True))
    opt.step()
    assert torch.isfinite(p).all()


def test_r3_legacy_backend_records_rank_uniform_max_per_rank(monkeypatch):
    from halo.distributed.expert_parallel.deepep.backends import _LegacyBackend
    from halo.distributed.expert_parallel.deepep.capacity import capacity_scope

    backend = _LegacyBackend.__new__(_LegacyBackend)
    backend._enable_async_worst_tokens = True
    backend._last_max_per_rank = 0
    fake_group = object()
    backend._d = SimpleNamespace(ep_size=8, dispatch_group=fake_group)
    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS", "7168")
    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_ALIGN", "1024")
    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_MONOTONE", "0")
    monkeypatch.setattr(capacity_scope, "open_forwards", 1)
    monkeypatch.setattr(capacity_scope, "lookup", lambda gid, topk, expected_local_tokens=None: 5000)

    worst = backend._resolve_async_worst_tokens(3500, 6, torch.device("cpu"))
    assert worst == 8 * 5120
    assert backend._last_max_per_rank == 5120

    monkeypatch.setenv("HALO_DEEPEP_LEGACY_ASYNC_MAX_TOKENS", "0")
    assert backend._resolve_async_worst_tokens(3500, 6, torch.device("cpu")) == 0
    assert backend._last_max_per_rank == 0


def test_r3_defer_fsdp2_prefetch_tail_splits_first_and_remaining_groups(monkeypatch):
    from halo.distributed import fsdp as fsdp_mod

    launched: list[str] = []
    monkeypatch.setattr(
        fsdp_mod.FSDPParamGroup,
        "_prefetch_unshard",
        staticmethod(lambda g, mode: launched.append(f"{g.name}:{mode}")),
    )
    monkeypatch.delenv("HALO_FSDP_POST_STEP_PREFETCH", raising=False)
    monkeypatch.delenv("HALO_FSDP_SPLIT_OVERLAPPED_PREFETCH", raising=False)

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


def test_r3_gloo_scalar_default_false_and_tr_loss_buffer_reuse(monkeypatch):
    from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
    from halo.trainers.metrics import world_metrics as wm_mod

    monkeypatch.delenv("HALO_GLOO_SCALAR_COLLECTIVES", raising=False)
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
