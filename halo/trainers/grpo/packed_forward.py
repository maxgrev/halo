"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from typing import NamedTuple

import torch

from halo.env import env_non_negative_int
from halo.models.segment_markers import SegmentMarkers

_PINNED_SLOTS = 4
_pinned_rings: dict[int, list[list[object]]] = {}
_pinned_cursors: dict[int, int] = {}


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document, which runs as the per-row path does); ``hidden_index`` the flat positions whose hidden states predict each
    row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


def resolve_offline_bucket_pad() -> int:
    """Bucket alignment multiple for packed Offline GRPO forwards (``HALO_OFFLINE_GRPO_BUCKET_PAD``, default ``0``
    disabled; opt-in e.g. ``256``). Keeps packed token counts aligned across steps when explicitly enabled."""
    pad_mult = env_non_negative_int("HALO_OFFLINE_GRPO_BUCKET_PAD", 0)
    return pad_mult if pad_mult > 1 else 0


def _acquire_pinned_slot(device: torch.device, min_numel: int) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Return a reusable page-locked int64 host buffer and completion event from a per-device ring so asynchronous
    H2D copies never race with the next micro-batch's host fill."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ring = _pinned_rings.get(idx)
    if ring is None:
        ring = [[None, None] for _ in range(_PINNED_SLOTS)]
        _pinned_rings[idx] = ring
        _pinned_cursors[idx] = 0
    cursor = _pinned_cursors[idx]
    slot = ring[cursor]
    _pinned_cursors[idx] = (cursor + 1) % _PINNED_SLOTS
    buf, evt = slot[0], slot[1]
    if evt is not None and not evt.query():
        evt.synchronize()
    if buf is None or buf.numel() < min_numel:
        cap = max(min_numel, 4096)
        if buf is not None:
            cap = max(cap, buf.numel() * 2)
        cap = ((cap + 4095) // 4096) * 4096
        buf = torch.empty((cap,), dtype=torch.int64, pin_memory=True)
        slot[0] = buf
    if evt is None:
        evt = torch.cuda.Event()
        slot[1] = evt
    return buf, evt


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
    *,
    pad_multiple: int = 0,
    pad_token_id: int = 0,
    include_cu_seq_lens: bool = False,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token.

    All host-built index vectors (source gather indices, ``position_ids``, ``hidden_index``, and optional ``seq_idx``
    / ``cu_seq_lens``) are packed into one contiguous pinned host buffer and copied in a single non-blocking H2D
    transfer. When ``pad_multiple > 1`` and the packed token count is not a multiple of ``pad_multiple``, one isolated
    trailing dummy document segment (excluded from ``hidden_index``) rounds the total length up to ``pad_multiple``."""
    device = input_ids.device
    row_width = int(input_ids.size(1))
    real_lengths = [hi - lo for lo, hi in spans]
    real_total = sum(real_lengths)
    pad_len = (pad_multiple - (real_total % pad_multiple)) % pad_multiple if pad_multiple > 1 and real_total > 0 else 0
    total_len = real_total + pad_len
    n_scored = sum(widths)

    if total_len == 0:
        return PackedRows(
            torch.empty((1, 0), dtype=input_ids.dtype, device=device),
            torch.empty((1, 0), dtype=torch.int64, device=device),
            {},
            torch.empty((0,), dtype=torch.int64, device=device),
        )

    doc_lengths = [*real_lengths, pad_len] if pad_len > 0 else real_lengths
    nonempty_doc_lengths = [length for length in doc_lengths if length > 0]
    multi_doc = len(nonempty_doc_lengths) > 1
    need_seq_idx = multi_doc and markers.seq_idx
    need_cu = multi_doc and (markers.cu_seq_lens or include_cu_seq_lens)
    n_cu = (len(nonempty_doc_lengths) + 1) if need_cu else 0

    n_i64 = real_total + total_len + n_scored
    n_i32 = (total_len if need_seq_idx else 0) + n_cu
    n_i32_slots = (n_i32 + 1) // 2
    total_i64 = n_i64 + n_i32_slots

    use_cuda_pinned = device.type == "cuda" and torch.cuda.is_available()
    ready_evt: torch.cuda.Event | None = None
    if use_cuda_pinned:
        pinned_buf, ready_evt = _acquire_pinned_slot(device, total_i64)
        host_view = pinned_buf.narrow(0, 0, total_i64)
    else:
        host_view = torch.empty((total_i64,), dtype=torch.int64)

    src_cpu = host_view.narrow(0, 0, real_total)
    pos_cpu = host_view.narrow(0, real_total, total_len)
    hid_cpu = host_view.narrow(0, real_total + total_len, n_scored)

    off = 0
    h_off = 0
    for i, ((lo, hi), width) in enumerate(zip(spans, widths, strict=True)):
        length = hi - lo
        if length > 0:
            base = i * row_width + lo
            torch.arange(base, base + length, dtype=torch.int64, out=src_cpu.narrow(0, off, length))
            torch.arange(0, length, dtype=torch.int64, out=pos_cpu.narrow(0, off, length))
            off += length
        if width > 0:
            torch.arange(off - 1 - width, off - 1, dtype=torch.int64, out=hid_cpu.narrow(0, h_off, width))
            h_off += width
    if pad_len > 0:
        torch.arange(0, pad_len, dtype=torch.int64, out=pos_cpu.narrow(0, real_total, pad_len))

    if n_i32 > 0:
        i32_cpu = host_view.narrow(0, n_i64, n_i32_slots).view(torch.int32)
        i32_off = 0
        if need_seq_idx:
            seq_cpu = i32_cpu.narrow(0, i32_off, total_len)
            seg_off = 0
            for doc_idx, length in enumerate(nonempty_doc_lengths):
                seq_cpu.narrow(0, seg_off, length).fill_(doc_idx)
                seg_off += length
            i32_off += total_len
        if need_cu:
            cu_cpu = i32_cpu.narrow(0, i32_off, n_cu)
            cu_cpu[0] = 0
            acc = 0
            for idx_c, length in enumerate(nonempty_doc_lengths, start=1):
                acc += length
                cu_cpu[idx_c] = acc

    if use_cuda_pinned:
        dev_buf = host_view.to(device, non_blocking=True)
        assert ready_evt is not None
        ready_evt.record(torch.cuda.current_stream(device))
    elif device.type != "cpu":
        dev_buf = host_view.to(device, non_blocking=True)
    else:
        dev_buf = host_view

    source_dev = dev_buf.narrow(0, 0, real_total)
    positions_dev = dev_buf.narrow(0, real_total, total_len).unsqueeze(0)
    hidden_index_dev = dev_buf.narrow(0, real_total + total_len, n_scored)

    kwargs: dict[str, torch.Tensor | int] = {}
    if n_i32 > 0:
        i32_dev = dev_buf.narrow(0, n_i64, n_i32_slots).view(torch.int32)
        i32_off = 0
        if need_seq_idx:
            kwargs["seq_idx"] = i32_dev.narrow(0, i32_off, total_len).unsqueeze(0)
            i32_off += total_len
        if need_cu:
            cu_dev = i32_dev.narrow(0, i32_off, n_cu)
            kwargs["cu_seq_lens_q"] = kwargs["cu_seq_lens_k"] = cu_dev
            kwargs["max_length_q"] = kwargs["max_length_k"] = max(nonempty_doc_lengths)

    flat_ids = input_ids.reshape(-1)
    if pad_len == 0:
        packed_ids = flat_ids.index_select(0, source_dev).unsqueeze(0)
    else:
        packed_ids = torch.empty((1, total_len), dtype=input_ids.dtype, device=device)
        torch.index_select(flat_ids, 0, source_dev, out=packed_ids[0, :real_total])
        packed_ids[0, real_total:].fill_(int(pad_token_id))

    return PackedRows(packed_ids, positions_dev, kwargs, hidden_index_dev)
