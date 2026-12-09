"""Auto-verified C11 ByteLevel-BPE tokenizer, parallel Parquet reader, and exact BFD sequence packer.

Compiles a process-private shared library inside the launch's ``TMPDIR`` on first use and verifies each
tokenizer against ``tokenizer.backend_tokenizer`` before accepting output.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import mmap
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
from datasets import Dataset
from datasets.table import InMemoryTable

logger = logging.getLogger(__name__)

_CSRC_DIR = Path(__file__).resolve().parent / "_csrc"
_CSRC_FILES = ("bpe.h", "bpe_init.c", "bpe_exec.c", "pq_reader.c", "bfd_pack.c")
_COMPILE_UNITS = (
    ("bpe_init.c", "bpe_init.o", "-O1"),
    ("bpe_exec.c", "bpe_exec.o", "-O2"),
    ("pq_reader.c", "pq_reader.o", "-O2"),
    ("bfd_pack.c", "bfd_pack.o", "-O3"),
)

# Exact Rust regex-syntax Unicode White_Space property (25 code points).
_UNICODE_WS_RANGE = r"\x09-\x0d\x20\x85\xa0\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}"

# Default GPT-2 ByteLevel regex used when ByteLevel(use_regex=True) is the sole pre-tokenizer.
_GPT2_REGEX = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

# Exact canonical regexes supported by the pure-ASCII C11 fast-path pre-tokenizer.
# Rows containing any byte >= 0x80 always route to PCRE2-JIT; any other regex routes to PCRE2-JIT (mode 0).
_ASCII_PATTERNS: dict[str, int] = {
    # Mode 1: Llama-3 / cl100k-style 7-branch regex with 1-3 digit numbers
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": 1,
    # Mode 2: o200k / Muse-Glimmer / GPT-4o 7-branch regex
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+": 2,
    # Mode 3: GPT-2 default ByteLevel regex
    _GPT2_REGEX: 3,
    # Mode 4: Qwen2 / Qwen3 / single-digit Llama-3 regex
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": 4,
    # Mode 5: Nemotron-3.5 (o200k without contractions + single-digit \p{N})
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+": 5,
}

_compile_lock = threading.Lock()
_model_lock = threading.Lock()
_lib_state: dict[str, Any] = {
    "attempted": False,
    "lib": None,
    "tmpdir": None,
    "warmup_started": False,
    "warmup_thread": None,
}
# Process-private cache of compiled BpeModel pointers keyed by (realpath, st_size, st_mtime_ns); freed at exit.
_model_cache: dict[tuple[str, int, int], tuple[int, str, int]] = {}
_byte_tok_buffers: list[tuple[np.ndarray, np.ndarray]] = []


def _cleanup_resources() -> None:
    lib = _lib_state.get("lib")
    if lib is not None:
        with _model_lock:
            for model_ptr, _, _ in _model_cache.values():
                if model_ptr:
                    lib.bpe_free_model(model_ptr)
            _model_cache.clear()
    tmpdir = _lib_state.get("tmpdir")
    if tmpdir and os.path.isdir(tmpdir):
        shutil.rmtree(tmpdir, ignore_errors=True)
        _lib_state["tmpdir"] = None


def wait_for_warmup_threads() -> None:
    """Join any background warmup thread before ``os.fork()`` fallback so forked children cannot inherit locked mutexes."""
    t = _lib_state.get("warmup_thread")
    if t is not None and t.is_alive():
        t.join(timeout=30.0)


def warmup_native_lib_async() -> None:
    """Kick off background C11 compilation so it overlaps with tokenizer and Parquet loading."""
    warmup_native_model_async(None)


def _model_cache_key(tok_json_path: str | None) -> tuple[str, int, int] | None:
    if not tok_json_path or not os.path.isfile(tok_json_path):
        return None
    try:
        st = os.stat(tok_json_path)
    except OSError:
        return None
    return (os.path.realpath(tok_json_path), st.st_size, st.st_mtime_ns)


def warmup_native_model_async(tok_json_path: str | None) -> None:
    """Compile the native library and optionally pre-build ``BpeModel`` from ``tok_json_path`` in a background thread."""
    key = _model_cache_key(tok_json_path)
    if _lib_state["attempted"] and (key is None or key in _model_cache):
        return
    existing = _lib_state.get("warmup_thread")
    if existing is not None and existing.is_alive():
        return

    def _worker() -> None:
        lib = _get_native_lib()
        if lib is None or key is None or tok_json_path is None:
            return
        with _model_lock:
            if key in _model_cache:
                return
            built = _build_native_model_from_file(lib, tok_json_path)
            if built is not None:
                _model_cache[key] = built

    t = threading.Thread(target=_worker, name="halo-native-bpe-warmup", daemon=True)
    _lib_state["warmup_started"] = True
    _lib_state["warmup_thread"] = t
    t.start()


def _get_native_lib() -> ctypes.CDLL | None:
    if _lib_state["attempted"]:
        return _lib_state["lib"]
    with _compile_lock:
        if _lib_state["attempted"]:
            return _lib_state["lib"]
        try:
            cc = shutil.which("gcc") or shutil.which("cc")
            if cc is None:
                return None
            hasher = hashlib.sha256()
            for fname in _CSRC_FILES:
                src_file = _CSRC_DIR / fname
                if not src_file.is_file():
                    return None
                hasher.update(src_file.read_bytes())
            hasher.update(f"{cc}:{sys.platform}:{platform.machine()}".encode())
            src_hash = hasher.hexdigest()[:16]

            atexit.register(_cleanup_resources)
            tmpdir = tempfile.mkdtemp(prefix=f"halo_bpe_{src_hash}_")
            _lib_state["tmpdir"] = tmpdir
            is_darwin = sys.platform == "darwin"
            csrc_dir_str = str(_CSRC_DIR)

            procs: list[tuple[str, subprocess.Popen[str]]] = []
            obj_paths: list[str] = []
            for c_name, o_name, opt_flag in _COMPILE_UNITS:
                c_path = str(_CSRC_DIR / c_name)
                o_path = os.path.join(tmpdir, o_name)
                obj_paths.append(o_path)
                if is_darwin:
                    cmd = [
                        cc,
                        opt_flag,
                        "-Wno-unknown-pragmas",
                        "-fPIC",
                        "-I",
                        csrc_dir_str,
                        "-c",
                        c_path,
                        "-o",
                        o_path,
                    ]
                else:
                    cmd = [
                        cc,
                        opt_flag,
                        "-march=native",
                        "-fopenmp",
                        "-fPIC",
                        "-I",
                        csrc_dir_str,
                        "-c",
                        c_path,
                        "-o",
                        o_path,
                    ]
                procs.append(
                    (
                        c_name,
                        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True),
                    )
                )
            compile_ok = True
            for c_name, p in procs:
                _, err = p.communicate()
                if p.returncode != 0:
                    logger.debug("Native %s compile skipped (rc=%d): %s", c_name, p.returncode, err.strip())
                    compile_ok = False
            if not compile_ok:
                return None
            so_ext = "dylib" if is_darwin else "so"
            so_path = os.path.join(tmpdir, f"libfast_bpe_{src_hash}.{so_ext}")
            link_cmd = (
                [cc, "-shared", *obj_paths, "-o", so_path, "-ldl"]
                if is_darwin
                else [cc, "-shared", "-fopenmp", *obj_paths, "-o", so_path, "-ldl"]
            )
            link_proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
            if link_proc.returncode != 0:
                logger.debug("Native BPE/BFD link skipped (rc=%d): %s", link_proc.returncode, link_proc.stderr.strip())
                return None
            try:
                lib = ctypes.CDLL(so_path)
                _bind_signatures(lib)
                _lib_state["lib"] = lib
                return lib
            except OSError as exc:
                logger.debug("Native BPE/BFD dlopen failed: %s", exc)
                return None
        finally:
            _lib_state["attempted"] = True


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.bpe_free_buf.argtypes = [ctypes.c_void_p]
    lib.bpe_free_buf.restype = None

    lib.bpe_extract_meta_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.bpe_extract_meta_json.restype = ctypes.c_int

    lib.bpe_create_model_from_slices.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.bpe_create_model_from_slices.restype = ctypes.c_void_p

    lib.bpe_create_model.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.bpe_create_model.restype = ctypes.c_void_p
    lib.bpe_free_model.argtypes = [ctypes.c_void_p]
    lib.bpe_free_model.restype = None

    lib.bpe_encode_arrow_chunks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.bpe_encode_arrow_chunks.restype = ctypes.c_void_p
    lib.bpe_result_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32)]
    lib.bpe_result_stats.restype = None
    lib.bpe_copy_no_fallback.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    lib.bpe_copy_no_fallback.restype = None
    lib.bpe_copy_with_fallback.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.bpe_copy_with_fallback.restype = None
    lib.bpe_fill_ones_i8.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32]
    lib.bpe_fill_ones_i8.restype = None
    lib.bpe_free_result.argtypes = [ctypes.c_void_p]
    lib.bpe_free_result.restype = None

    lib.pq_read_plain_string_col.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.pq_read_plain_string_col.restype = ctypes.c_void_p
    lib.pq_col_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)]
    lib.pq_col_stats.restype = None
    lib.pq_col_materialize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.pq_col_materialize.restype = None
    lib.pq_col_free.argtypes = [ctypes.c_void_p]
    lib.pq_col_free.restype = None

    lib.bfd_plan_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bfd_plan_create.restype = ctypes.c_void_p
    lib.bfd_plan_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.bfd_plan_stats.restype = None
    lib.bfd_plan_materialize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.bfd_plan_materialize.restype = None
    lib.bfd_plan_free.argtypes = [ctypes.c_void_p]
    lib.bfd_plan_free.restype = None


def _bytes_to_unicode_maps() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2c = {b: chr(c) for b, c in zip(bs, cs, strict=True)}
    c2b = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    return b2c, c2b


def _get_byte_tok_buffers() -> tuple[np.ndarray, np.ndarray]:
    if _byte_tok_buffers:
        return _byte_tok_buffers[0]
    b2c, _ = _bytes_to_unicode_maps()
    parts = [b2c[b].encode("utf-8") for b in range(256)]
    flat = b"".join(parts)
    offs = np.empty(257, dtype=np.int32)
    offs[0] = 0
    pos = 0
    for i, p in enumerate(parts):
        pos += len(p)
        offs[i + 1] = pos
    pair = (np.frombuffer(flat, dtype=np.uint8), offs)
    _byte_tok_buffers.append(pair)
    return pair


def _rewrite_pcre2_pattern(pat: str) -> str | None:
    """Translate Rust regex ``\\s``/``\\S`` to exact Unicode White_Space ranges and prepend ``(*UTF)(*UCP)``."""
    out: list[str] = ["(*UTF)(*UCP)"]
    in_class = False
    class_start = -1
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "\\" and i + 1 < n:
            nxt = pat[i + 1]
            if nxt == "s":
                out.append(_UNICODE_WS_RANGE if in_class else f"[{_UNICODE_WS_RANGE}]")
                i += 2
                continue
            if nxt == "S":
                if in_class:
                    return None
                out.append(f"[^{_UNICODE_WS_RANGE}]")
                i += 2
                continue
            out.append(pat[i : i + 2])
            i += 2
            continue
        if not in_class and ch == "[":
            in_class = True
            class_start = i + 1
            if class_start < n and pat[class_start] == "^":
                class_start += 1
            out.append(ch)
            i += 1
            continue
        if in_class and ch == "]" and i > class_start:
            in_class = False
        out.append(ch)
        i += 1
    return "".join(out)


def _validate_meta_and_extract(tj: dict[str, Any]) -> tuple[str, str, int, int, int, list[bytes]] | None:
    normalizer = tj.get("normalizer")
    if normalizer is None:
        is_nfc = 0
    elif isinstance(normalizer, dict) and normalizer == {"type": "NFC"}:
        is_nfc = 1
    else:
        return None
    model = tj.get("model") or {}
    if (
        model.get("type") != "BPE"
        or model.get("byte_fallback")
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
    ):
        _lib_state["last_fallback_reason"] = f"model_unsupported:{model.get('type')}"
        return None
    pre = tj.get("pre_tokenizer") or {}
    pat: str | None = None
    if pre.get("type") == "Sequence":
        pts = pre.get("pretokenizers") or []
        if (
            len(pts) == 2
            and pts[0].get("type") == "Split"
            and pts[0].get("behavior") == "Isolated"
            and not pts[0].get("invert")
            and isinstance(pts[0].get("pattern"), dict)
            and "Regex" in pts[0]["pattern"]
            and pts[1].get("type") == "ByteLevel"
            and not pts[1].get("add_prefix_space")
            and not pts[1].get("use_regex")
        ):
            pat = pts[0]["pattern"]["Regex"]
    elif pre.get("type") == "ByteLevel" and not pre.get("add_prefix_space") and pre.get("use_regex", True):
        pat = _GPT2_REGEX
    if not pat:
        return None
    pcre_pat = _rewrite_pcre2_pattern(pat)
    if pcre_pat is None:
        return None
    added_tokens = tj.get("added_tokens") or []
    if is_nfc and any(
        isinstance(at, dict) and at.get("normalized") and not str(at.get("content", "")).isascii()
        for at in added_tokens
    ):
        return None
    ascii_mode = _ASCII_PATTERNS.get(pat, 0)
    ignore_merges = 1 if model.get("ignore_merges") else 0
    added_bytes = [at["content"].encode("utf-8") for at in added_tokens if isinstance(at, dict) and at.get("content")]
    return pat, pcre_pat, ascii_mode, ignore_merges, is_nfc, added_bytes


def _pack_added_bytes(added_bytes: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    added_flat = b"".join(added_bytes)
    added_offsets = np.empty(len(added_bytes) + 1, dtype=np.int32)
    added_offsets[0] = 0
    pos = 0
    for i, ab in enumerate(added_bytes):
        pos += len(ab)
        added_offsets[i + 1] = pos
    added_buf = np.frombuffer(added_flat, dtype=np.uint8) if added_flat else np.empty(1, dtype=np.uint8)
    return added_buf, added_offsets


def _build_native_model_from_bytes(lib: ctypes.CDLL, raw_bytes: bytes) -> tuple[int, str, int] | None:
    raw_np = np.frombuffer(raw_bytes, dtype=np.uint8)
    raw_ptr = raw_np.ctypes.data
    raw_len = len(raw_np)

    meta_ptr = ctypes.c_void_p(0)
    meta_len = ctypes.c_size_t(0)
    vocab_off = ctypes.c_size_t(0)
    vocab_len = ctypes.c_size_t(0)
    merges_off = ctypes.c_size_t(0)
    merges_len = ctypes.c_size_t(0)

    if lib.bpe_extract_meta_json(
        raw_ptr,
        raw_len,
        ctypes.byref(meta_ptr),
        ctypes.byref(meta_len),
        ctypes.byref(vocab_off),
        ctypes.byref(vocab_len),
        ctypes.byref(merges_off),
        ctypes.byref(merges_len),
    ):
        try:
            meta_bytes = ctypes.string_at(meta_ptr.value, meta_len.value)
        finally:
            lib.bpe_free_buf(meta_ptr.value)
        tj_meta = json.loads(meta_bytes)
        meta_spec = _validate_meta_and_extract(tj_meta)
        if meta_spec is None:
            return None
        pat, pcre_pat, ascii_mode, ignore_merges, is_nfc, added_bytes = meta_spec
        added_buf, added_offsets = _pack_added_bytes(added_bytes)
        byte_tok_flat, byte_tok_offs = _get_byte_tok_buffers()
        pat_bytes = pcre_pat.encode("utf-8")
        model_ptr = lib.bpe_create_model_from_slices(
            raw_ptr + vocab_off.value,
            vocab_len.value,
            raw_ptr + merges_off.value,
            merges_len.value,
            byte_tok_flat.ctypes.data,
            byte_tok_offs.ctypes.data,
            pat_bytes,
            len(pat_bytes),
            ascii_mode,
            ignore_merges,
            is_nfc,
            added_buf.ctypes.data,
            added_offsets.ctypes.data,
            len(added_bytes),
        )
        if model_ptr:
            return model_ptr, pat, ascii_mode

    tj = json.loads(raw_bytes)
    meta_spec = _validate_meta_and_extract(tj)
    if meta_spec is None:
        return None
    pat, pcre_pat, ascii_mode, _ignore_merges, is_nfc, added_bytes = meta_spec
    model = tj.get("model") or {}
    vocab: dict[str, int] = model.get("vocab") or {}
    merges = model.get("merges") or []
    b2c, _ = _bytes_to_unicode_maps()
    byte_to_id = np.empty(256, dtype=np.uint32)
    for b in range(256):
        tid = vocab.get(b2c[b])
        if tid is None or tid >= (1 << 31):
            return None
        byte_to_id[b] = tid

    n_merges = len(merges)
    merge_a = np.empty(n_merges, dtype=np.uint32)
    merge_b = np.empty(n_merges, dtype=np.uint32)
    merge_new = np.empty(n_merges, dtype=np.uint32)
    for r, m_entry in enumerate(merges):
        if isinstance(m_entry, str):
            a, b_tok = m_entry.split(" ", 1)
        else:
            a, b_tok = m_entry[0], m_entry[1]
        ia = vocab.get(a)
        ib = vocab.get(b_tok)
        inew = vocab.get(a + b_tok)
        if ia is None or ib is None or inew is None:
            return None
        merge_a[r] = ia
        merge_b[r] = ib
        merge_new[r] = inew

    added_buf, added_offsets = _pack_added_bytes(added_bytes)
    pat_bytes = pcre_pat.encode("utf-8")
    model_ptr = lib.bpe_create_model(
        byte_to_id.ctypes.data,
        merge_a.ctypes.data,
        merge_b.ctypes.data,
        merge_new.ctypes.data,
        n_merges,
        pat_bytes,
        len(pat_bytes),
        ascii_mode,
        is_nfc,
        added_buf.ctypes.data,
        added_offsets.ctypes.data,
        len(added_bytes),
    )
    if not model_ptr:
        return None
    return model_ptr, pat, ascii_mode


def _build_native_model_from_file(lib: ctypes.CDLL, tok_json_path: str) -> tuple[int, str, int] | None:
    try:
        with open(tok_json_path, "rb") as fh:
            raw_bytes = fh.read()
    except OSError:
        return None
    return _build_native_model_from_bytes(lib, raw_bytes)


def _build_native_model(
    lib: ctypes.CDLL,
    backend_tokenizer: tokenizers.Tokenizer,
    tokenizer_json_path: str | None = None,
) -> tuple[int, str, int] | None:
    if tokenizer_json_path and os.path.isfile(tokenizer_json_path):
        return _build_native_model_from_file(lib, tokenizer_json_path)
    return _build_native_model_from_bytes(lib, backend_tokenizer.to_str().encode("utf-8"))


def _pinned_threads(requested: int) -> int:
    threads = max(1, int(requested))
    if hasattr(os, "sched_getaffinity"):
        threads = min(threads, max(1, len(os.sched_getaffinity(0))))
    return threads


def fast_read_parquet_table(path: str, *, threads: int) -> pa.Table | None:
    """Parallel 16-core C11 + OpenMP Parquet reader for large files with Snappy/uncompressed PLAIN string columns.

    Falls back per-column (or wholly) to PyArrow on any unsupported type, dictionary encoding, codec, or null column.
    """
    try:
        file_size = os.path.getsize(path)
    except OSError:
        return None
    if file_size < 1_048_576:
        return None
    lib = _get_native_lib()
    if lib is None:
        return None

    pf = pq.ParquetFile(path)
    meta = pf.metadata
    schema = pf.schema_arrow
    pq_schema = pf.schema
    n_rgs = meta.num_row_groups
    if n_rgs == 0 or len(schema) == 0:
        return None

    n_threads = _pinned_threads(threads)
    fd = os.open(path, os.O_RDONLY)
    mm: mmap.mmap | None = None
    mm_np: np.ndarray | None = None
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        mm_np = np.frombuffer(mm, dtype=np.uint8)
        mm_ptr = mm_np.ctypes.data

        out_arrays: list[pa.Array | pa.ChunkedArray] = []
        used_native = False
        for col_idx, field in enumerate(schema):
            col_arr: pa.Array | pa.ChunkedArray | None = None
            is_str = pa.types.is_string(field.type)
            is_lstr = pa.types.is_large_string(field.type)
            if is_str or is_lstr:
                pq_col = pq_schema.column(col_idx)
                if pq_col.max_repetition_level == 0 and pq_col.max_definition_level <= 1:
                    rg_offs = np.empty(n_rgs, dtype=np.int64)
                    rg_csz = np.empty(n_rgs, dtype=np.int64)
                    rg_rows = np.empty(n_rgs, dtype=np.int64)
                    rg_codecs = np.empty(n_rgs, dtype=np.int32)
                    eligible = True
                    for rg in range(n_rgs):
                        cc = meta.row_group(rg).column(col_idx)
                        if cc.physical_type != "BYTE_ARRAY":
                            eligible = False
                            break
                        comp_name = (cc.compression or "").upper()
                        if comp_name == "UNCOMPRESSED":
                            codec_id = 0
                        elif comp_name == "SNAPPY":
                            codec_id = 1
                        else:
                            eligible = False
                            break
                        start_off = (
                            cc.dictionary_page_offset
                            if (cc.has_dictionary_page and cc.dictionary_page_offset is not None)
                            else cc.data_page_offset
                        )
                        rg_offs[rg] = start_off
                        rg_csz[rg] = cc.total_compressed_size
                        rg_rows[rg] = cc.num_values
                        rg_codecs[rg] = codec_id

                    if eligible:
                        err_c = ctypes.c_int32(0)
                        col_ptr = lib.pq_read_plain_string_col(
                            mm_ptr,
                            file_size,
                            rg_offs.ctypes.data,
                            rg_csz.ctypes.data,
                            rg_rows.ctypes.data,
                            rg_codecs.ctypes.data,
                            n_rgs,
                            int(pq_col.max_definition_level),
                            n_threads,
                            ctypes.byref(err_c),
                        )
                        if not col_ptr:
                            _lib_state["last_pq_err"] = f"{field.name}:err={err_c.value}"
                        if col_ptr:
                            try:
                                rows_c = ctypes.c_int32(0)
                                bytes_c = ctypes.c_int64(0)
                                lib.pq_col_stats(col_ptr, ctypes.byref(rows_c), ctypes.byref(bytes_c))
                                n_rows = rows_c.value
                                n_bytes = bytes_c.value
                                if not (is_str and n_bytes >= (1 << 31)):
                                    off_dtype = np.int32 if is_str else np.int64
                                    off_width = 4 if is_str else 8
                                    out_offsets = np.empty(n_rows + 1, dtype=off_dtype)
                                    out_data = np.empty(n_bytes, dtype=np.uint8)
                                    lib.pq_col_materialize(
                                        col_ptr,
                                        out_offsets.ctypes.data,
                                        off_width,
                                        out_data.ctypes.data,
                                        n_threads,
                                    )
                                    col_arr = pa.Array.from_buffers(
                                        field.type,
                                        n_rows,
                                        [None, pa.py_buffer(out_offsets), pa.py_buffer(out_data)],
                                        null_count=0,
                                    )
                                    used_native = True
                            finally:
                                lib.pq_col_free(col_ptr)

            if col_arr is None:
                col_arr = pf.read(columns=[field.name], use_threads=True).column(0)
            out_arrays.append(col_arr)

        if not used_native:
            return None
        return pa.Table.from_arrays(out_arrays, schema=schema)
    finally:
        mm_np = None
        if mm is not None:
            mm.close()
        os.close(fd)


def _encode_normalized_subset_c11(
    lib: ctypes.CDLL,
    model_ptr: int,
    norm_texts: list[str],
    *,
    cap: int,
    eos_id: int,
    add_eos: bool,
    threads: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Encode pre-normalized non-empty UTF-8 strings in C11; returns ``(offsets, tokens)`` when 1-to-1 with input."""
    norm_arr = pa.array(norm_texts, type=pa.large_string())
    bufs = norm_arr.buffers()
    val_buf, off_buf, data_buf = bufs[0], bufs[1], bufs[2]
    if off_buf is None:
        return None
    data_ptrs = np.array([data_buf.address if data_buf is not None else 0], dtype=np.uint64)
    off_ptrs = np.array([off_buf.address], dtype=np.uint64)
    off_widths = np.array([8], dtype=np.int32)
    val_ptrs = np.array([val_buf.address if val_buf is not None else 0], dtype=np.uint64)
    arr_offs = np.array([norm_arr.offset], dtype=np.int64)
    n_rows_arr = np.array([len(norm_arr)], dtype=np.int32)
    sub_fb = np.zeros(len(norm_arr), dtype=np.uint8)
    res_ptr = lib.bpe_encode_arrow_chunks(
        model_ptr,
        data_ptrs.ctypes.data,
        off_ptrs.ctypes.data,
        off_widths.ctypes.data,
        val_ptrs.ctypes.data,
        arr_offs.ctypes.data,
        n_rows_arr.ctypes.data,
        1,
        cap if cap > 0 else 0,
        eos_id if add_eos else 0,
        1 if add_eos else 0,
        1,
        threads,
        sub_fb.ctypes.data,
    )
    if not res_ptr:
        return None
    try:
        if np.any(sub_fb):
            return None
        toks_c = ctypes.c_int64(0)
        kept_c = ctypes.c_int32(0)
        lib.bpe_result_stats(res_ptr, ctypes.byref(toks_c), ctypes.byref(kept_c))
        if kept_c.value != len(norm_texts) or toks_c.value >= (1 << 31):
            return None
        sub_offsets = np.empty(len(norm_texts) + 1, dtype=np.int32)
        sub_tokens = np.empty(toks_c.value, dtype=np.int32)
        lib.bpe_copy_no_fallback(res_ptr, sub_offsets.ctypes.data, sub_tokens.ctypes.data, threads)
        return sub_offsets, sub_tokens
    finally:
        lib.bpe_free_result(res_ptr)


def _encode_arrow_chunks(
    lib: ctypes.CDLL,
    model_ptr: int,
    chunks: list[pa.Array],
    *,
    cap: int,
    eos_id: int,
    add_eos: bool,
    threads: int,
    hf_tok: tokenizers.Tokenizer,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    non_empty = [c for c in chunks if len(c) > 0]
    if not non_empty:
        return np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32), 0

    n_chunks = len(non_empty)
    data_ptrs = np.empty(n_chunks, dtype=np.uint64)
    off_ptrs = np.empty(n_chunks, dtype=np.uint64)
    off_widths = np.empty(n_chunks, dtype=np.int32)
    val_ptrs = np.empty(n_chunks, dtype=np.uint64)
    arr_offs = np.empty(n_chunks, dtype=np.int64)
    n_rows_arr = np.empty(n_chunks, dtype=np.int32)
    chunk_starts = np.empty(n_chunks + 1, dtype=np.int64)
    chunk_starts[0] = 0

    total_rows = 0
    for ci, arr in enumerate(non_empty):
        if pa.types.is_string(arr.type):
            off_widths[ci] = 4
        elif pa.types.is_large_string(arr.type):
            off_widths[ci] = 8
        else:
            return None
        bufs = arr.buffers()
        val_buf, off_buf, data_buf = bufs[0], bufs[1], bufs[2]
        if off_buf is None:
            return None
        val_ptrs[ci] = val_buf.address if val_buf is not None else 0
        off_ptrs[ci] = off_buf.address
        data_ptrs[ci] = data_buf.address if data_buf is not None else 0
        arr_offs[ci] = arr.offset
        nr = len(arr)
        n_rows_arr[ci] = nr
        total_rows += nr
        chunk_starts[ci + 1] = total_rows

    t_enc0 = time.perf_counter()
    fb_flags = np.zeros(total_rows, dtype=np.uint8)
    res_ptr = lib.bpe_encode_arrow_chunks(
        model_ptr,
        data_ptrs.ctypes.data,
        off_ptrs.ctypes.data,
        off_widths.ctypes.data,
        val_ptrs.ctypes.data,
        arr_offs.ctypes.data,
        n_rows_arr.ctypes.data,
        n_chunks,
        cap if cap > 0 else 0,
        eos_id if add_eos else 0,
        1 if add_eos else 0,
        0,
        threads,
        fb_flags.ctypes.data,
    )
    t_enc = time.perf_counter() - t_enc0
    if not res_ptr:
        return None

    try:
        total_toks_c = ctypes.c_int64(0)
        kept_rows_c = ctypes.c_int32(0)
        lib.bpe_result_stats(res_ptr, ctypes.byref(total_toks_c), ctypes.byref(kept_rows_c))

        fb_idx = np.flatnonzero(fb_flags).astype(np.int32, copy=False)
        if len(fb_idx) == 0:
            total_toks = total_toks_c.value
            kept_rows = kept_rows_c.value
            if total_toks >= (1 << 31):
                return None
            t_cp0 = time.perf_counter()
            out_offsets = np.empty(kept_rows + 1, dtype=np.int32)
            out_tokens = np.empty(total_toks, dtype=np.int32)
            lib.bpe_copy_no_fallback(res_ptr, out_offsets.ctypes.data, out_tokens.ctypes.data, threads)
            t_cp = time.perf_counter() - t_cp0
            if total_rows >= 1000:
                _lib_state["last_tok_timing"] = {
                    "t_encode": round(t_enc, 3),
                    "n_fb": 0,
                    "t_fb_hf": 0.0,
                    "t_copy": round(t_cp, 3),
                }
            return out_offsets, out_tokens, kept_rows

        t_fb0 = time.perf_counter()
        fb_texts: list[str] = []
        if n_chunks == 1:
            only = non_empty[0]
            fb_texts = [only[int(i)].as_py() for i in fb_idx]
        else:
            chunk_ids = np.searchsorted(chunk_starts, fb_idx, side="right") - 1
            for gi, ci in zip(fb_idx.tolist(), chunk_ids.tolist(), strict=True):
                fb_texts.append(non_empty[ci][gi - int(chunk_starts[ci])].as_py())

        fb_kinds = fb_flags[fb_idx]
        normalizer = hf_tok.normalizer
        fb_offsets: np.ndarray | None = None
        fb_tokens: np.ndarray | None = None
        fb_running = 0
        fb_kept_extra = 0

        # Fast path when every fallback row only requires Rust tokenizers' NFC normalizer before C11 BPE.
        if normalizer is not None and bool(np.all(fb_kinds == 2)):
            norm_texts = [normalizer.normalize_str(s) for s in fb_texts]
            if all(norm_texts):
                c11_sub = _encode_normalized_subset_c11(
                    lib,
                    model_ptr,
                    norm_texts,
                    cap=cap,
                    eos_id=eos_id,
                    add_eos=add_eos,
                    threads=threads,
                )
                if c11_sub is not None:
                    fb_offsets, fb_tokens = c11_sub
                    fb_running = len(fb_tokens)
                    fb_kept_extra = int(np.count_nonzero(np.diff(fb_offsets) > 0))

        if fb_offsets is None or fb_tokens is None:
            pos_nfc = [j for j, k in enumerate(fb_kinds.tolist()) if k == 2] if normalizer is not None else []
            pos_hf = [j for j, k in enumerate(fb_kinds.tolist()) if k != 2 or normalizer is None]
            per_fb_slices: list[np.ndarray | None] = [None] * len(fb_idx)

            if pos_nfc and normalizer is not None:
                norm_sub = [normalizer.normalize_str(fb_texts[j]) for j in pos_nfc]
                c11_sub = (
                    _encode_normalized_subset_c11(
                        lib,
                        model_ptr,
                        norm_sub,
                        cap=cap,
                        eos_id=eos_id,
                        add_eos=add_eos,
                        threads=threads,
                    )
                    if all(norm_sub)
                    else None
                )
                if c11_sub is not None:
                    sub_offs, sub_toks = c11_sub
                    for k_pos, j in enumerate(pos_nfc):
                        s0, s1 = int(sub_offs[k_pos]), int(sub_offs[k_pos + 1])
                        if s1 > s0:
                            per_fb_slices[j] = sub_toks[s0:s1]
                else:
                    pos_hf = list(range(len(fb_idx)))

            if pos_hf:
                hf_inputs = [fb_texts[j] for j in pos_hf]
                encode_fn = getattr(hf_tok, "encode_batch_fast", hf_tok.encode_batch)
                if len(hf_inputs) >= 16 and threads > 1:
                    n_w = min(threads, max(2, len(hf_inputs) // 8))
                    step = (len(hf_inputs) + n_w - 1) // n_w
                    slices = [hf_inputs[i : i + step] for i in range(0, len(hf_inputs), step)]
                    with ThreadPoolExecutor(max_workers=len(slices)) as pool:
                        parts = list(pool.map(lambda batch: encode_fn(batch, add_special_tokens=False), slices))
                    hf_encs = [enc for part in parts for enc in part]
                else:
                    hf_encs = encode_fn(hf_inputs, add_special_tokens=False)
                for j, enc in zip(pos_hf, hf_encs, strict=True):
                    ids = enc.ids
                    if cap > 0 and len(ids) > cap:
                        ids = ids[:cap]
                    if len(ids) == 0 and not add_eos:
                        continue
                    if add_eos:
                        ids = [*ids, eos_id]
                    per_fb_slices[j] = np.asarray(ids, dtype=np.int32)

            fb_tok_parts: list[np.ndarray] = []
            fb_offsets = np.empty(len(fb_idx) + 1, dtype=np.int32)
            fb_offsets[0] = 0
            fb_running = 0
            fb_kept_extra = 0
            for j, arr_ids in enumerate(per_fb_slices):
                if arr_ids is None or len(arr_ids) == 0:
                    fb_offsets[j + 1] = fb_running
                    continue
                fb_tok_parts.append(arr_ids)
                fb_running += len(arr_ids)
                fb_offsets[j + 1] = fb_running
                fb_kept_extra += 1
            fb_tokens = np.concatenate(fb_tok_parts) if fb_tok_parts else np.empty(0, dtype=np.int32)

        t_fb = time.perf_counter() - t_fb0
        total_toks = total_toks_c.value + fb_running
        if total_toks >= (1 << 31):
            return None
        max_kept = kept_rows_c.value + fb_kept_extra
        t_cp0 = time.perf_counter()
        out_offsets = np.empty(max_kept + 1, dtype=np.int32)
        out_tokens = np.empty(total_toks, dtype=np.int32)
        actual_kept_c = ctypes.c_int32(0)
        lib.bpe_copy_with_fallback(
            res_ptr,
            fb_flags.ctypes.data,
            fb_idx.ctypes.data,
            fb_offsets.ctypes.data,
            fb_tokens.ctypes.data,
            len(fb_idx),
            out_offsets.ctypes.data,
            out_tokens.ctypes.data,
            ctypes.byref(actual_kept_c),
            threads,
        )
        t_cp = time.perf_counter() - t_cp0
        if total_rows >= 1000:
            _lib_state["last_tok_timing"] = {
                "t_encode": round(t_enc, 3),
                "n_fb": int(len(fb_idx)),
                "t_fb_hf": round(t_fb, 3),
                "t_copy": round(t_cp, 3),
            }
        actual_kept = actual_kept_c.value
        return out_offsets[: actual_kept + 1], out_tokens[: out_offsets[actual_kept]], actual_kept
    finally:
        lib.bpe_free_result(res_ptr)


def _probe_equivalence(
    lib: ctypes.CDLL,
    model_ptr: int,
    hf_tok: tokenizers.Tokenizer,
    text_col: pa.ChunkedArray,
    *,
    cap: int,
    eos_id: int,
    add_eos: bool,
    threads: int,
) -> bool:
    """Verify bit-exact agreement on synthetic edge strings + up to 16 strided rows from ``text_col``."""
    synthetic = [
        "Hello, world! This is a test of BPE tokenization.",
        "aaaaaaaaaaaaaaaaa",
        "   \t\r\n\n  \u00a0\u2003  ",
        "Café naïve résumé — 日本語テスト 🚀🔥 1234567890",
        "Cafe\u0301 nai\u0308ve e\u0327\u0301 \u1100\u1161\u11a8 \uac00\u11a8 \uf900\ufa0e \u2126\u212a\u212b \u2000\u2001",
        "Teacher\u2019s \u201cguide\u201d \u2013 \u03b1 + \u03b2 \u2264 \u221e \u2192 \u20ac100\u2122",
        "don't won't I'm you're they've we'll it's",
        "https://example.com/a/b/c?x=1&y=2#frag --- === ___",
        "  FOO  Bar's  BAR'S  12345  \r\n/a\n  x",
        "a   b\t\t\n\r\n   ",
    ]
    n_total = len(text_col)
    sample_texts: list[str] = []
    if n_total > 0:
        n_pick = min(n_total, 16)
        indices = sorted({(i * n_total) // n_pick for i in range(n_pick)})
        for idx in indices:
            val = text_col[idx].as_py()
            if isinstance(val, str) and val:
                sample_texts.append(val)
    probe_texts = synthetic + sample_texts
    if not probe_texts:
        return True

    probe_arr = pa.array(probe_texts, type=pa.string())
    got = _encode_arrow_chunks(
        lib,
        model_ptr,
        [probe_arr],
        cap=cap,
        eos_id=eos_id,
        add_eos=add_eos,
        threads=min(threads, 4),
        hf_tok=hf_tok,
    )
    if got is None:
        return False
    offsets, tokens, kept = got

    encode_fn = getattr(hf_tok, "encode_batch_fast", hf_tok.encode_batch)
    ref_encs = encode_fn(probe_texts, add_special_tokens=False)
    ref_rows: list[list[int]] = []
    for enc in ref_encs:
        ids = enc.ids
        if cap > 0 and len(ids) > cap:
            ids = ids[:cap]
        if len(ids) == 0 and not add_eos:
            continue
        if add_eos:
            ids = [*ids, eos_id]
        ref_rows.append(ids)

    if kept != len(ref_rows):
        logger.debug("Native BPE probe row-count mismatch: %d vs %d", kept, len(ref_rows))
        return False
    for i, ref_ids in enumerate(ref_rows):
        s, e = int(offsets[i]), int(offsets[i + 1])
        if tokens[s:e].tolist() != ref_ids:
            logger.debug("Native BPE probe token mismatch on sample %d", i)
            return False
    return True


def try_tokenize_arrow_text_column(
    text_col: pa.ChunkedArray,
    backend_tokenizer: tokenizers.Tokenizer,
    *,
    eos_id: int | None,
    add_eos: bool,
    cap: int | None,
    workers: int,
    include_attention_mask: bool,
    tokenizer_json_path: str | None = None,
) -> tuple[Dataset, int] | None:
    """Fast-path ByteLevel-BPE encoder over an Arrow UTF-8 string column; returns ``(Dataset, kept_rows)`` or ``None``."""
    lib = _get_native_lib()
    if lib is None:
        _lib_state["last_fallback_reason"] = "compile_or_dlopen_failed"
        return None
    if add_eos and (eos_id is None or eos_id < 0 or eos_id >= (1 << 31)):
        _lib_state["last_fallback_reason"] = "bad_eos_id"
        return None
    if not (pa.types.is_string(text_col.type) or pa.types.is_large_string(text_col.type)):
        _lib_state["last_fallback_reason"] = f"col_type:{text_col.type}"
        return None

    owned_model = False
    cache_key = _model_cache_key(tokenizer_json_path)
    built: tuple[int, str, int] | None = None
    if cache_key is not None:
        with _model_lock:
            built = _model_cache.get(cache_key)
            if built is None and tokenizer_json_path is not None:
                built = _build_native_model_from_file(lib, tokenizer_json_path)
                if built is not None:
                    _model_cache[cache_key] = built
    if built is None:
        built = _build_native_model(lib, backend_tokenizer, tokenizer_json_path=tokenizer_json_path)
        owned_model = built is not None
    if built is None:
        _lib_state.setdefault("last_fallback_reason", "build_model_failed")
        return None

    model_ptr, pat, ascii_mode = built
    _lib_state["last_pattern"] = pat
    _lib_state["last_ascii_mode"] = ascii_mode
    _lib_state["last_fallback_reason"] = None

    threads = _pinned_threads(workers)
    cap_val = int(cap) if cap is not None else 0
    eos_val = int(eos_id) if add_eos and eos_id is not None else 0

    prev_trunc = backend_tokenizer.truncation
    prev_pad = backend_tokenizer.padding
    backend_tokenizer.no_truncation()
    backend_tokenizer.no_padding()
    try:
        if not _probe_equivalence(
            lib,
            model_ptr,
            backend_tokenizer,
            text_col,
            cap=cap_val,
            eos_id=eos_val,
            add_eos=add_eos,
            threads=threads,
        ):
            _lib_state["last_fallback_reason"] = "probe_mismatch"
            return None

        encoded = _encode_arrow_chunks(
            lib,
            model_ptr,
            list(text_col.chunks),
            cap=cap_val,
            eos_id=eos_val,
            add_eos=add_eos,
            threads=threads,
            hf_tok=backend_tokenizer,
        )
        if encoded is None:
            _lib_state["last_fallback_reason"] = "encode_chunks_failed"
            return None
        offsets_np, tokens_np, total_kept = encoded

        if total_kept == 0:
            out_cols: dict[str, pa.ChunkedArray] = {"input_ids": pa.chunked_array([], type=pa.list_(pa.int32()))}
            if include_attention_mask:
                out_cols["attention_mask"] = pa.chunked_array([], type=pa.list_(pa.int8()))
            return Dataset(InMemoryTable(pa.table(out_cols))), 0

        off_arr = pa.Array.from_buffers(pa.int32(), len(offsets_np), [None, pa.py_buffer(offsets_np)], null_count=0)
        tok_arr = pa.Array.from_buffers(pa.int32(), len(tokens_np), [None, pa.py_buffer(tokens_np)], null_count=0)
        id_arr = pa.ListArray.from_arrays(off_arr, tok_arr)
        out_cols = {"input_ids": pa.chunked_array([id_arr], type=pa.list_(pa.int32()))}
        if include_attention_mask:
            mask_np = np.empty(len(tokens_np), dtype=np.int8)
            lib.bpe_fill_ones_i8(mask_np.ctypes.data, len(tokens_np), threads)
            mask_vals = pa.Array.from_buffers(pa.int8(), len(mask_np), [None, pa.py_buffer(mask_np)], null_count=0)
            mask_arr = pa.ListArray.from_arrays(off_arr, mask_vals)
            out_cols["attention_mask"] = pa.chunked_array([mask_arr], type=pa.list_(pa.int8()))
        return Dataset(InMemoryTable(pa.table(out_cols))), total_kept
    finally:
        if prev_trunc is not None:
            backend_tokenizer.enable_truncation(**prev_trunc)
        if prev_pad is not None:
            backend_tokenizer.enable_padding(**prev_pad)
        if owned_model:
            lib.bpe_free_model(model_ptr)


def fast_pack_bfd_arrow(
    arrow_table: pa.Table,
    seq_length: int,
    *,
    overflow: str,
    batch_rows: int,
    num_proc: int,
) -> pa.Table | None:
    """Exact OpenMP BFD packer matching ``trl.data_utils._pack_bfd`` for single-column ``input_ids`` tables."""
    if arrow_table.column_names != ["input_ids"] or seq_length <= 0:
        return None
    lib = _get_native_lib()
    if lib is None:
        return None

    col_chunked = arrow_table.column("input_ids")
    col = col_chunked.chunk(0) if col_chunked.num_chunks == 1 else col_chunked.combine_chunks()
    if col.null_count or col.values.null_count:
        return None
    if pa.types.is_list(col.type):
        off_width = 4
        list_cls = pa.ListArray
        out_off_dtype = np.int32
        out_off_pa = pa.int32()
    elif pa.types.is_large_list(col.type):
        off_width = 8
        list_cls = pa.LargeListArray
        out_off_dtype = np.int64
        out_off_pa = pa.int64()
    else:
        return None

    val_type = col.type.value_type
    if val_type == pa.int32():
        elem_bytes = 4
        val_np_dtype = np.int32
    elif val_type == pa.int64():
        elem_bytes = 8
        val_np_dtype = np.int64
    else:
        return None

    bufs = col.buffers()
    off_buf = bufs[1]
    val_bufs = col.values.buffers()
    val_buf = val_bufs[1]
    if off_buf is None or val_buf is None:
        return None

    val_ptr = val_buf.address + col.values.offset * elem_bytes
    threads = _pinned_threads(num_proc)
    overflow_split = 1 if overflow == "split" else 0

    plan_ptr = lib.bfd_plan_create(
        off_buf.address,
        off_width,
        col.offset,
        len(col),
        batch_rows,
        seq_length,
        overflow_split,
        threads,
    )
    if not plan_ptr:
        return None

    try:
        bins_c = ctypes.c_int32(0)
        items_c = ctypes.c_int32(0)
        toks_c = ctypes.c_int64(0)
        lib.bfd_plan_stats(plan_ptr, ctypes.byref(bins_c), ctypes.byref(items_c), ctypes.byref(toks_c))
        n_bins = bins_c.value
        n_items = items_c.value
        n_toks = toks_c.value

        if off_width == 4 and n_toks >= (1 << 31):
            return None

        out_tok_offsets = np.empty(n_bins + 1, dtype=out_off_dtype)
        out_values = np.empty(n_toks, dtype=val_np_dtype)
        out_sl_offsets = np.empty(n_bins + 1, dtype=np.int32)
        out_sl_values = np.empty(n_items, dtype=np.int32)

        lib.bfd_plan_materialize(
            plan_ptr,
            val_ptr,
            elem_bytes,
            out_tok_offsets.ctypes.data,
            off_width,
            out_values.ctypes.data,
            out_sl_offsets.ctypes.data,
            out_sl_values.ctypes.data,
            threads,
        )

        tok_off_arr = pa.Array.from_buffers(
            out_off_pa, len(out_tok_offsets), [None, pa.py_buffer(out_tok_offsets)], null_count=0
        )
        tok_val_arr = pa.Array.from_buffers(val_type, len(out_values), [None, pa.py_buffer(out_values)], null_count=0)
        sl_off_arr = pa.Array.from_buffers(
            pa.int32(), len(out_sl_offsets), [None, pa.py_buffer(out_sl_offsets)], null_count=0
        )
        sl_val_arr = pa.Array.from_buffers(
            pa.int32(), len(out_sl_values), [None, pa.py_buffer(out_sl_values)], null_count=0
        )
        ids_arr = list_cls.from_arrays(tok_off_arr, tok_val_arr)
        sl_arr = pa.ListArray.from_arrays(sl_off_arr, sl_val_arr)
        return pa.Table.from_arrays([ids_arr, sl_arr], names=["input_ids", "seq_lengths"])
    finally:
        lib.bfd_plan_free(plan_ptr)
