#!/usr/bin/env python
"""CPU unit tests for zero-copy ``owned=True`` weight forwarding, 1-chunk-in-flight pipelined chunk transmission,
and reusable 2-slot packed chunk staging."""

from __future__ import annotations

import threading

import pytest
import torch
import torch.nn as nn

from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout.weight_push import (
    _HubForwarder,
    _send_dense_weights,
    _send_ep_expert_weights,
)
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.staging import PackedChunkStager, ReusablePackedChunkStager
from halo.weight_sync.transport.packed_broadcast import PACKED_NUM_BUFFERS, pack_tensors
from tests.common.ep_stubs import ReadyGatherMixin
from tests.common.weight_sync import Wire, offline_client, push


class _OwnedRecordingClient:
    """Records ``(name, tensor, owned)`` passed to ``update_named_param``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, torch.Tensor, bool]] = []

    def scope_co_load_groups(self, module_names) -> None:
        pass

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        self.calls.append((name, weights, owned))

    def finish_weight_update(self) -> None:
        pass

    def abort_weight_update(self) -> None:
        pass


class _LegacyClient:
    """Minimal stub matching legacy tests that omit ``owned`` from ``update_named_param``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, torch.Tensor]] = []

    def update_named_param(self, name: str, weights: torch.Tensor) -> None:
        self.calls.append((name, weights))


class _FakeEPLayer(ReadyGatherMixin):
    def __init__(self, payload: dict[str, torch.Tensor]) -> None:
        self._payload = payload

    def gather_expert_state_dict(self, device: str, merge_lora: bool = False, retain: bool = True) -> dict:
        return dict(self._payload) if retain else {}


def test_send_dense_weights_marks_fresh_tensors_owned_and_live_params_unowned(monkeypatch):
    """A freshly materialized or folded tensor is owned (zero-copy snapshot); an unfolded plain param is not."""
    model = nn.Module()
    model.live = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(4, 4))
    model.materialized = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(4, 4))

    fresh = torch.ones(4, 4, dtype=torch.float32)

    def fake_materialize(tensor):
        if tensor.data_ptr() == model.materialized.data_ptr():
            return fresh
        return tensor

    monkeypatch.setattr("halo.trainers.grpo.rollout.weight_push.materialize_dtensor", fake_materialize)
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DENSE_GATHER_AHEAD", "0")

    client = _OwnedRecordingClient()
    guard = DeferredRankFailure("test dense owned")
    forwarder = _HubForwarder(client, model, {}, None, guard)

    _send_dense_weights(model, {}, forwarder, {})
    guard.reject()

    by_name = {name: (tensor, owned) for name, tensor, owned in client.calls}
    assert by_name["live"][1] is False
    assert by_name["materialized"][0] is fresh
    assert by_name["materialized"][1] is True


def test_send_dense_weights_zero_copy_into_vllm_client(monkeypatch):
    """When ``materialize_dtensor`` produces a fresh contiguous tensor, the client buffers it without cloning."""
    model = nn.Module()
    model.w = nn.Parameter(torch.zeros(4, 4, dtype=torch.float32))
    fresh = torch.randn(4, 4, dtype=torch.float32)

    monkeypatch.setattr("halo.trainers.grpo.rollout.weight_push.materialize_dtensor", lambda _t: fresh)
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DENSE_GATHER_AHEAD", "0")

    client = Wire().attach(offline_client(VLLMWeightSyncClient))
    guard = DeferredRankFailure("test dense zero copy")
    forwarder = _HubForwarder(client, model, {}, None, guard)

    _send_dense_weights(model, {}, forwarder, {})
    guard.reject()

    assert len(client._param_buffer) == 1
    name, stored = client._param_buffer[0]
    assert name == "w"
    assert stored is fresh, "an owned contiguous tensor was copied instead of buffered zero-copy"


def test_send_ep_expert_weights_marks_gathered_tensors_owned():
    """Gathered EP expert tensors were freshly assembled and are forwarded with ``owned=True``."""
    tensor_a = torch.randn(2, 4, dtype=torch.bfloat16)
    tensor_b = torch.randn(2, 4, dtype=torch.bfloat16)
    layers = {
        "layers.0": _FakeEPLayer({"experts.gate_up_proj": tensor_a}),
        "layers.1": _FakeEPLayer({"experts.down_proj": tensor_b}),
    }
    client = _OwnedRecordingClient()
    guard = DeferredRankFailure("test ep owned")
    forwarder = _HubForwarder(client, nn.Linear(2, 2), {}, None, guard)

    _send_ep_expert_weights(layers, forwarder, guard)
    guard.reject()

    assert [(name, owned) for name, _, owned in client.calls] == [
        ("layers.0.experts.gate_up_proj", True),
        ("layers.1.experts.down_proj", True),
    ]
    assert client.calls[0][1] is tensor_a
    assert client.calls[1][1] is tensor_b


def test_hub_forwarder_supports_legacy_clients_without_owned_kwarg():
    """Legacy test doubles whose ``update_named_param(name, weights)`` omits ``owned`` keep working."""
    legacy = _LegacyClient()
    guard = DeferredRankFailure("test legacy")
    forwarder = _HubForwarder(legacy, nn.Linear(2, 2), {}, None, guard)
    tensor = torch.ones(4)

    forwarder.send("w", tensor, owned=True)
    guard.reject()

    assert len(legacy.calls) == 1
    assert legacy.calls[0][0] == "w" and legacy.calls[0][1] is tensor


def test_pipelined_chunks_overlap_transmit_with_next_chunk_buffering(monkeypatch):
    """Chunk 0 runs synchronously; Chunk 1 overlaps on the background thread while the main thread buffers Chunk 2."""
    monkeypatch.setattr("halo.weight_sync.clients.base.WEIGHT_SYNC_CHUNK_BYTES", 32)
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PIPELINE", "1")

    client = offline_client(VLLMWeightSyncClient)
    client._force_pipeline_chunks = True
    wire = Wire()
    wire.attach(client)

    chunk1_entered = threading.Event()
    release_chunk1 = threading.Event()
    chunk_threads: list[int] = []
    main_tid = threading.get_ident()
    orig_send = client._broadcast_chunk

    def gated_send(chunk, final: bool) -> None:
        idx = len(chunk_threads)
        chunk_threads.append(threading.get_ident())
        if idx == 1:
            chunk1_entered.set()
            assert release_chunk1.wait(timeout=5.0), "main thread never reached Chunk 2 while Chunk 1 was in flight"
        orig_send(chunk, final)

    client._broadcast_chunk = gated_send

    # Each tensor is 32 B (8 float32s), so every subsequent param flushes the previous one as a chunk.
    client.update_named_param("w0", torch.full((8,), 0.0), owned=True)
    # Buffers w1 -> flushes Chunk 0 ("w0") synchronously.
    client.update_named_param("w1", torch.full((8,), 1.0), owned=True)
    assert client._chunks_sent == 1
    assert chunk_threads == [main_tid], "Chunk 0 must run synchronously on the caller thread"

    # Buffers w2 -> submits Chunk 1 ("w1") asynchronously and returns immediately!
    client.update_named_param("w2", torch.full((8,), 2.0), owned=True)
    assert chunk1_entered.wait(timeout=5.0), "Chunk 1 never started on its background thread"
    assert chunk_threads[1] != main_tid, "Chunk 1 ran on the main thread instead of pipelining"

    # While Chunk 1 is still blocked in flight, we can release it after confirming overlap and push w3 + finish.
    release_chunk1.set()
    client.update_named_param("w3", torch.full((8,), 3.0), owned=True)
    client.finish_weight_update()

    assert [name for name, _ in wire.sent] == ["w0", "w1", "w2", "w3"]
    assert (wire.opened, wire.closed) == (1, 1)
    assert client._chunks_sent == 0


def test_pipelined_chunk_exception_propagates_and_marks_unusable(monkeypatch):
    """A failure in a pipelined chunk raises on the next flush/finish and keeps the engine paused."""
    monkeypatch.setattr("halo.weight_sync.clients.base.WEIGHT_SYNC_CHUNK_BYTES", 32)
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PIPELINE", "1")

    client = offline_client(VLLMWeightSyncClient)
    client._force_pipeline_chunks = True
    wire = Wire()
    wire.attach(client)
    resumed: list[bool] = []
    client._lift_pause = lambda timeout, context: resumed.append(True)

    calls = 0
    orig_send = client._broadcast_chunk

    def fail_on_second(chunk, final: bool) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ConnectionError("peer died during pipelined chunk 1")
        orig_send(chunk, final)

    client._broadcast_chunk = fail_on_second

    client.update_named_param("w0", torch.zeros(8), owned=True)
    client.update_named_param("w1", torch.ones(8), owned=True)  # Chunk 0 lands synchronously
    assert client._chunks_sent == 1
    client.update_named_param("w2", torch.full((8,), 2.0), owned=True)  # Chunk 1 submitted async

    with pytest.raises(ConnectionError, match="pipelined chunk 1"):
        client.finish_weight_update()

    client.abort_weight_update()
    assert client._unusable_reason is not None
    assert resumed == [], "engine was resumed after a mid-stream pipelined chunk failure"
    assert [name for name, _ in wire.sent] == ["w0"]


def test_abort_waits_for_inflight_pipelined_chunk_and_never_raises(monkeypatch):
    """``abort_weight_update()`` joins an in-flight chunk before releasing staging and suppresses its error."""
    monkeypatch.setattr("halo.weight_sync.clients.base.WEIGHT_SYNC_CHUNK_BYTES", 32)
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PIPELINE", "1")

    client = offline_client(VLLMWeightSyncClient)
    client._force_pipeline_chunks = True
    Wire().attach(client)

    in_flight = threading.Event()
    finished = threading.Event()
    orig_send = client._broadcast_chunk

    def slow_fail(chunk, final: bool) -> None:
        if chunk[0][0] == "w1":
            in_flight.set()
            try:
                raise RuntimeError("background transport error")
            finally:
                finished.set()
        orig_send(chunk, final)

    client._broadcast_chunk = slow_fail

    client.update_named_param("w0", torch.zeros(8), owned=True)
    client.update_named_param("w1", torch.ones(8), owned=True)  # Chunk 0
    client.update_named_param("w2", torch.full((8,), 2.0), owned=True)  # Chunk 1 in flight
    assert in_flight.wait(timeout=5.0)

    # Must not raise, must join background chunk, and must mark unusable because Chunk 0 landed.
    client.abort_weight_update()
    assert finished.is_set()
    assert client._pending_chunk_future is None
    assert client._unusable_reason is not None


def test_pipeline_can_be_disabled_via_env_flag(monkeypatch):
    monkeypatch.setattr("halo.weight_sync.clients.base.WEIGHT_SYNC_CHUNK_BYTES", 32)
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PIPELINE", "0")

    client = offline_client(VLLMWeightSyncClient)
    client._force_pipeline_chunks = True
    wire = Wire()
    wire.attach(client)

    main_tid = threading.get_ident()
    seen_tids: list[int] = []
    orig_send = client._broadcast_chunk

    def record(chunk, final: bool) -> None:
        seen_tids.append(threading.get_ident())
        orig_send(chunk, final)

    client._broadcast_chunk = record
    push(client, [(f"w{i}", torch.full((8,), float(i))) for i in range(4)])

    assert seen_tids == [main_tid] * len(seen_tids)
    assert [name for name, _ in wire.sent] == ["w0", "w1", "w2", "w3"]


def test_reusable_packed_stager_matches_pack_tensors_byte_for_byte(monkeypatch):
    """Reusable ring staging produces byte-identical wire buffers to ``pack_tensors`` across edge cases."""
    monkeypatch.setenv("HALO_WEIGHT_SYNC_REUSABLE_PACK", "1")
    buf_bytes = 64
    stager = ReusablePackedChunkStager(buffer_size_bytes=buf_bytes, force_reusable=True)

    # Mix of dtypes, non-contiguous tensor, exact boundary, multi-group, and an oversize tensor.
    chunks = [
        [
            ("a", torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).t()),  # 24 B, non-contiguous
            ("b", torch.linspace(-3.0, 3.0, 10, dtype=torch.float32)),  # 40 B -> total 64 B (exact fit)
        ],
        [
            ("c", torch.randint(-128, 127, (40,), dtype=torch.int8)),  # 40 B
            ("d", torch.randn(8, dtype=torch.float32)),  # 32 B -> 72 B > 64 B -> closes group 0
            ("e", torch.randn(6, dtype=torch.bfloat16)),  # 12 B -> group 1
        ],
        [
            ("oversize", torch.randn(32, dtype=torch.float32)),  # 128 B > 64 B -> fallback cat
            ("tail", torch.ones(4, dtype=torch.float8_e4m3fn)),  # 4 B -> group 1 in ring slot
        ],
        [
            ("g0", torch.randn(20, dtype=torch.float32)),  # 80 B (> 64 -> closes g0)
            ("g1", torch.randn(20, dtype=torch.float32)),  # 80 B (> 64 -> closes g1)
            ("g2", torch.randn(4, dtype=torch.bfloat16)),  # 8 B -> 3rd group (> PACKED_NUM_BUFFERS)
        ],
    ]

    for chunk in chunks:
        staged = stager.stage(chunk)
        expected = pack_tensors([t for _, t in chunk], buffer_size_bytes=buf_bytes)
        assert len(staged.wire) == len(expected)
        for got_buf, exp_buf in zip(staged.wire, expected, strict=True):
            assert got_buf.dtype == torch.uint8 and got_buf.is_contiguous()
            assert torch.equal(got_buf, exp_buf)

    stager.release()
    assert stager.staged_bytes == 0


def test_reusable_packed_stager_reuses_two_slot_ring_and_drops_on_release(monkeypatch):
    """Consecutive chunks alternate across the 2 pre-allocated slots without reallocating; ``release()`` frees them."""
    monkeypatch.setenv("HALO_WEIGHT_SYNC_REUSABLE_PACK", "1")
    monkeypatch.setattr("halo.weight_sync.staging.WEIGHT_SYNC_CHUNK_BYTES", 64)
    assert VLLMWeightSyncClient.CHUNK_STAGER is PackedChunkStager
    assert ReusablePackedChunkStager is PackedChunkStager

    stager = PackedChunkStager(buffer_size_bytes=64, force_reusable=True)
    ptrs: list[int] = []
    for i in range(4):
        chunk = [(f"w{i}", torch.full((8,), float(i + 1), dtype=torch.float32))]  # 32 B <= 64 B
        staged = stager.stage(chunk)
        assert len(staged.wire) == 1
        ptrs.append(staged.wire[0].data_ptr())
        assert torch.equal(staged.wire[0].view(torch.float32), torch.full((8,), float(i + 1)))

    assert PACKED_NUM_BUFFERS == 2
    assert ptrs[0] != ptrs[1], "consecutive chunks must use distinct ring slots"
    assert ptrs[2] == ptrs[0], "chunk 2 must reuse slot 0"
    assert ptrs[3] == ptrs[1], "chunk 3 must reuse slot 1"
    assert stager.staged_bytes == 2 * 64

    stager.release()
    assert stager.staged_bytes == 0


def test_reusable_packed_stager_env_disable_falls_back(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_REUSABLE_PACK", "0")
    stager = PackedChunkStager(buffer_size_bytes=64, force_reusable=True)
    chunk = [("w", torch.randn(8, dtype=torch.float32))]
    staged = stager.stage(chunk)
    assert all(slot is None for slot in stager._slots)
    assert torch.equal(staged.wire[0], pack_tensors([chunk[0][1]], buffer_size_bytes=64)[0])
    stager.release()
    assert stager.staged_bytes == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
