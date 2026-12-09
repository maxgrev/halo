"""Bit-exact parity tests for the C11 ByteLevel-BPE tokenizer (with and without NFC), Parquet reader, and BFD packer."""

from __future__ import annotations

import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers

from halo.data.preprocessed._fast_bpe_native import (
    _bytes_to_unicode_maps,
    fast_pack_bfd_arrow,
    fast_read_parquet_table,
    try_tokenize_arrow_text_column,
)

_QWEN3_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _build_synthetic_bpe(*, use_nfc: bool) -> tuple[Tokenizer, int]:
    b2c, _ = _bytes_to_unicode_maps()
    vocab: dict[str, int] = {b2c[b]: b for b in range(256)}
    merges: list[tuple[str, str]] = []

    def add_merge(raw_a: bytes, raw_b: bytes) -> None:
        sa = "".join(b2c[b] for b in raw_a)
        sb = "".join(b2c[b] for b in raw_b)
        sab = sa + sb
        if sab not in vocab:
            vocab[sab] = len(vocab)
        merges.append((sa, sb))

    # ASCII + UTF-8 multibyte merges (including precomposed 'é' = 0xC3 0xA9 and Hangul/CJK bytes)
    add_merge(b"t", b"h")
    add_merge(b"th", b"e")
    add_merge(b" ", b"the")
    add_merge(b"C", b"a")
    add_merge(b"Ca", b"f")
    add_merge(b"\xc3", b"\xa9")
    add_merge(b"Caf", b"\xc3\xa9")
    add_merge(b"'", b"s")
    add_merge(b"\xe2", b"\x80")
    add_merge(b"\xe2\x80", b"\x99")

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    if use_nfc:
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN3_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    eos_id = len(vocab)
    tok.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True, normalized=False),
            AddedToken("<|im_start|>", special=True, normalized=False),
            AddedToken("<|im_end|>", special=True, normalized=False),
        ]
    )
    return tok, eos_id


@pytest.mark.parametrize("use_nfc", [False, True])
@pytest.mark.parametrize(("add_eos", "cap"), [(True, None), (False, None), (True, 12), (False, 9)])
def test_native_bpe_matches_rust_tokenizers_across_nfc_and_special_cases(
    use_nfc: bool, add_eos: bool, cap: int | None
) -> None:
    tok, eos_id = _build_synthetic_bpe(use_nfc=use_nfc)
    corpus = [
        "",
        "The quick brown fox don't won't I'm 12345.",
        "Cafe\u0301 vs Caf\u00e9 — teacher\u2019s \u201cguide\u201d \u03b1 + \u03b2 \u2264 \u221e",
        "a\u0301\u0316 vs a\u0316\u0301 and e\u0327\u0301",
        "\u1100\u1161\u11a8 vs \uac00\u11a8 vs \uac01",
        "\uf900\ufa0e \u2126\u212a\u212b \u2000\u2001 🚀🔥 👨‍👩‍👧‍👦",
        "<|im_start|>user\nCafe\u0301 \uf900<|im_end|>\n<|endoftext|>",
        "   \t\r\n\n  \u00a0\u2003  ",
    ]
    col = pa.chunked_array([pa.array(corpus[:4], type=pa.string()), pa.array(corpus[4:], type=pa.string())])
    res = try_tokenize_arrow_text_column(
        col,
        tok,
        eos_id=eos_id,
        add_eos=add_eos,
        cap=cap,
        workers=2,
        include_attention_mask=True,
    )
    assert res is not None
    ds, kept = res

    expected: list[list[int]] = []
    for row in corpus:
        if not row:
            continue
        ids = tok.encode(row, add_special_tokens=False).ids
        if cap is not None and len(ids) > cap:
            ids = ids[:cap]
        if not ids and not add_eos:
            continue
        if add_eos:
            ids = [*ids, eos_id]
        expected.append(ids)

    assert kept == len(expected) == len(ds)
    assert ds["input_ids"] == expected
    assert ds["attention_mask"] == [[1] * len(ids) for ids in expected]


def test_fast_parquet_reader_roundtrips_snappy_strings(tmp_path) -> None:
    rng = random.Random(0)
    rows = [f"Row {i}: Café — α+β≤∞ " + rng.randbytes(450).hex() for i in range(1500)]
    expected = pa.table({"text": pa.array(rows, type=pa.string())})
    pq_file = tmp_path / "sample.parquet"
    pq.write_table(expected, pq_file, compression="snappy", use_dictionary=False, row_group_size=512)
    assert pq_file.stat().st_size >= 1_048_576

    got = fast_read_parquet_table(str(pq_file), threads=2)
    assert got is not None
    assert got.equals(expected)


def test_fast_pack_bfd_preserves_tokens_and_bounds() -> None:
    rows = [[i % 50 + 1] * ((i * 17) % 45 + 1) for i in range(150)]
    table = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
    packed = fast_pack_bfd_arrow(table, 32, overflow="split", batch_rows=64, num_proc=2)
    assert packed is not None
    ids = packed["input_ids"].to_pylist()
    seq_lens = packed["seq_lengths"].to_pylist()
    assert [sum(sl) for sl in seq_lens] == [len(r) for r in ids]
    assert all(0 < len(r) <= 32 for r in ids)
    assert sum(len(r) for r in ids) == sum(len(r) for r in rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
