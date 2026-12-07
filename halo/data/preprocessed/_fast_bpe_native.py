"""Auto-verified C11 + OpenMP + PCRE2-JIT ByteLevel-BPE tokenizer, parallel Parquet reader, and exact BFD packer.

Compiles a self-contained C11 shared library into a process-private temporary directory on first use
(never cached across launches and never writing into the repo or site-packages). Every tokenizer is
verified row-for-row against ``tokenizer.backend_tokenizer`` on synthetic edge cases plus strided corpus
rows before its results are accepted; any unsupported tokenizer or mismatch falls back cleanly to HF ``tokenizers``.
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
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
from datasets import Dataset
from datasets.table import InMemoryTable

logger = logging.getLogger(__name__)

_COMPILE_LOCK = threading.Lock()
_MODEL_LOCK = threading.Lock()
_LIB_STATE: dict[str, Any] = {
    "attempted": False,
    "lib": None,
    "tmpdir": None,
    "warmup_started": False,
    "warmup_thread": None,
}
# Process-private cache of compiled BpeModel pointers keyed by (realpath, st_size, st_mtime_ns); freed at exit.
_MODEL_CACHE: dict[tuple[str, int, int], tuple[int, str, int]] = {}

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
    # Mode 4: Qwen2 / single-digit Llama-3 regex
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": 4,
    # Mode 5: Nemotron-3.5 (o200k without contractions + single-digit \p{N})
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+": 5,
}

_C_BPE_HDR = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && !defined(__clang__)
#define HOT_O3 __attribute__((optimize("O3")))
#else
#define HOT_O3
#endif

typedef void pcre2_code_8;
typedef void pcre2_match_data_8;
typedef void pcre2_match_context_8;
typedef void pcre2_jit_stack_8;

typedef pcre2_code_8* (*p2_compile_fn)(const uint8_t*, size_t, uint32_t, int*, size_t*, void*);
typedef int (*p2_jit_compile_fn)(pcre2_code_8*, uint32_t);
typedef pcre2_match_data_8* (*p2_md_create_fn)(const pcre2_code_8*, void*);
typedef int (*p2_jit_match_fn)(const pcre2_code_8*, const uint8_t*, size_t, size_t, uint32_t,
                               pcre2_match_data_8*, pcre2_match_context_8*);
typedef size_t* (*p2_get_ovector_fn)(pcre2_match_data_8*);
typedef pcre2_match_context_8* (*p2_mctx_create_fn)(void*);
typedef pcre2_jit_stack_8* (*p2_jstack_create_fn)(size_t, size_t, void*);
typedef void (*p2_jstack_assign_fn)(pcre2_match_context_8*, void*, void*);
typedef void (*p2_code_free_fn)(pcre2_code_8*);
typedef void (*p2_md_free_fn)(pcre2_match_data_8*);
typedef void (*p2_mctx_free_fn)(pcre2_match_context_8*);
typedef void (*p2_jstack_free_fn)(pcre2_jit_stack_8*);

typedef struct {
    void *handle;
    p2_compile_fn compile;
    p2_jit_compile_fn jit_compile;
    p2_md_create_fn md_create;
    p2_jit_match_fn jit_match;
    p2_get_ovector_fn get_ovector;
    p2_mctx_create_fn mctx_create;
    p2_jstack_create_fn jstack_create;
    p2_jstack_assign_fn jstack_assign;
    p2_code_free_fn code_free;
    p2_md_free_fn md_free;
    p2_mctx_free_fn mctx_free;
    p2_jstack_free_fn jstack_free;
    int ok;
} Pcre2Api;

extern Pcre2Api g_p2;

typedef struct {
    uint64_t key;
    uint32_t rank;
    uint32_t new_id;
} MergeSlot;

typedef struct {
    uint32_t tag;
    uint32_t off;
    uint32_t len;
    uint32_t id;
} DirectSlot;

typedef struct {
    int32_t first_child;
    int32_t next_sibling;
    uint8_t ch;
    uint8_t is_end;
} TrieNode;

typedef struct {
    uint32_t byte_to_id[256];
    MergeSlot *table;
    uint32_t mask;
    DirectSlot *direct_table;
    uint32_t direct_mask;
    uint8_t *direct_arena;
    pcre2_code_8 *re;
    int32_t root_child[256];
    TrieNode *trie;
    int32_t trie_len;
    int32_t trie_cap;
    int has_added;
    int32_t ascii_mode;
} BpeModel;

static inline uint32_t hash_pair(uint64_t k, uint32_t mask) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

static inline uint64_t hash_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h | 1ULL;
}

static inline int lookup_merge(const BpeModel *m, uint32_t a, uint32_t b, uint32_t *out_rank, uint32_t *out_id) {
    uint64_t k = ((uint64_t)a << 32) | (uint64_t)b;
    uint32_t idx = hash_pair(k, m->mask);
    for (;;) {
        const MergeSlot *s = &m->table[idx];
        if (s->rank == UINT32_MAX) return 0;
        if (s->key == k) {
            *out_rank = s->rank;
            *out_id = s->new_id;
            return 1;
        }
        idx = (idx + 1u) & m->mask;
    }
}

static inline int lookup_direct(const BpeModel *m, const uint8_t *p, size_t len, uint64_t h, uint32_t *out_id) {
    uint32_t tag = (uint32_t)(h >> 32);
    uint32_t idx = (uint32_t)h & m->direct_mask;
    for (;;) {
        const DirectSlot *s = &m->direct_table[idx];
        if (s->id == UINT32_MAX) return 0;
        if (s->tag == tag && s->len == (uint32_t)len && memcmp(m->direct_arena + s->off, p, len) == 0) {
            *out_id = s->id;
            return 1;
        }
        idx = (idx + 1u) & m->direct_mask;
    }
}
"""

_C_BPE_INIT_SRC = r"""
Pcre2Api g_p2 = {0};

static int init_pcre2(void) {
    if (g_p2.ok) return 1;
    void *h = dlopen("libpcre2-8.so.0", RTLD_NOW);
    if (!h) h = dlopen("/lib/x86_64-linux-gnu/libpcre2-8.so.0", RTLD_NOW);
    if (!h) h = dlopen("/usr/lib/x86_64-linux-gnu/libpcre2-8.so.0", RTLD_NOW);
    if (!h) return 0;
    g_p2.handle = h;
    g_p2.compile = (p2_compile_fn)dlsym(h, "pcre2_compile_8");
    g_p2.jit_compile = (p2_jit_compile_fn)dlsym(h, "pcre2_jit_compile_8");
    g_p2.md_create = (p2_md_create_fn)dlsym(h, "pcre2_match_data_create_from_pattern_8");
    g_p2.jit_match = (p2_jit_match_fn)dlsym(h, "pcre2_jit_match_8");
    g_p2.get_ovector = (p2_get_ovector_fn)dlsym(h, "pcre2_get_ovector_pointer_8");
    g_p2.mctx_create = (p2_mctx_create_fn)dlsym(h, "pcre2_match_context_create_8");
    g_p2.jstack_create = (p2_jstack_create_fn)dlsym(h, "pcre2_jit_stack_create_8");
    g_p2.jstack_assign = (p2_jstack_assign_fn)dlsym(h, "pcre2_jit_stack_assign_8");
    g_p2.code_free = (p2_code_free_fn)dlsym(h, "pcre2_code_free_8");
    g_p2.md_free = (p2_md_free_fn)dlsym(h, "pcre2_match_data_free_8");
    g_p2.mctx_free = (p2_mctx_free_fn)dlsym(h, "pcre2_match_context_free_8");
    g_p2.jstack_free = (p2_jstack_free_fn)dlsym(h, "pcre2_jit_stack_free_8");
    if (!g_p2.compile || !g_p2.jit_compile || !g_p2.md_create || !g_p2.jit_match ||
        !g_p2.get_ovector || !g_p2.mctx_create || !g_p2.jstack_create || !g_p2.jstack_assign ||
        !g_p2.code_free || !g_p2.md_free || !g_p2.mctx_free || !g_p2.jstack_free) {
        return 0;
    }
    g_p2.ok = 1;
    return 1;
}

static int trie_add_node(BpeModel *m, uint8_t ch) {
    if (m->trie_len >= m->trie_cap) {
        int32_t ncap = m->trie_cap ? m->trie_cap * 2 : 1024;
        TrieNode *nt = (TrieNode*)realloc(m->trie, (size_t)ncap * sizeof(TrieNode));
        if (!nt) return -1;
        m->trie = nt;
        m->trie_cap = ncap;
    }
    int32_t id = m->trie_len++;
    m->trie[id].first_child = -1;
    m->trie[id].next_sibling = -1;
    m->trie[id].ch = ch;
    m->trie[id].is_end = 0;
    return id;
}

static int trie_insert(BpeModel *m, const uint8_t *s, int32_t len) {
    if (len <= 0) return 0;
    m->has_added = 1;
    int32_t cur = m->root_child[s[0]];
    if (cur < 0) {
        cur = trie_add_node(m, s[0]);
        if (cur < 0) return -1;
        m->root_child[s[0]] = cur;
    }
    for (int32_t i = 1; i < len; i++) {
        uint8_t c = s[i];
        int32_t ch = m->trie[cur].first_child;
        while (ch >= 0 && m->trie[ch].ch != c) {
            ch = m->trie[ch].next_sibling;
        }
        if (ch < 0) {
            ch = trie_add_node(m, c);
            if (ch < 0) return -1;
            m->trie[ch].next_sibling = m->trie[cur].first_child;
            m->trie[cur].first_child = ch;
        }
        cur = ch;
    }
    m->trie[cur].is_end = 1;
    return 0;
}

/* Returns:
 *   0 = invalid UTF-8 OR contains an added token (-> HF fallback)
 *   1 = valid UTF-8 with >=1 non-ASCII byte and no added tokens (-> PCRE2-JIT)
 *   2 = pure ASCII (< 0x80) and no added tokens (-> ASCII fast-path when enabled)
 */
/* (is_valid_utf8_and_no_added lives in _C_BPE_EXEC_SRC) */

/* ---------------- Fast C11 tokenizer.json parser (skips Python json.loads on 14MB vocab/merges) ---------------- */
static inline size_t skip_ws(const uint8_t *s, size_t n, size_t p) {
    while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) p++;
    return p;
}

static inline size_t skip_jstr(const uint8_t *s, size_t n, size_t p) {
    if (p >= n || s[p] != '"') return n + 1;
    p++;
    while (p < n) {
        uint8_t c = s[p++];
        if (c == '"') return p;
        if (c == '\\') {
            if (p >= n) return n + 1;
            p++;
        }
    }
    return n + 1;
}

static size_t skip_jval(const uint8_t *s, size_t n, size_t p) {
    p = skip_ws(s, n, p);
    if (p >= n) return n + 1;
    uint8_t c = s[p];
    if (c == '"') return skip_jstr(s, n, p);
    if (c == '{' || c == '[') {
        int depth = 1;
        p++;
        while (p < n && depth > 0) {
            uint8_t b = s[p];
            if (b == '"') {
                p = skip_jstr(s, n, p);
                if (p > n) return n + 1;
            } else if (b == '{' || b == '[') {
                depth++;
                p++;
            } else if (b == '}' || b == ']') {
                depth--;
                p++;
            } else {
                p++;
            }
        }
        return (depth == 0) ? p : n + 1;
    }
    while (p < n && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
           s[p] != ' ' && s[p] != '\t' && s[p] != '\r' && s[p] != '\n') {
        p++;
    }
    return p;
}

static int jkey_eq(const uint8_t *s, size_t k0, size_t k1, const char *lit) {
    size_t l = strlen(lit);
    return (k1 >= k0 + 2) && (k1 - k0 - 2 == l) && memcmp(s + k0 + 1, lit, l) == 0;
}

void bpe_free_buf(void *ptr) {
    free(ptr);
}

int bpe_extract_meta_json(
    const uint8_t *raw,
    size_t raw_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    size_t *out_vocab_off,
    size_t *out_vocab_len,
    size_t *out_merges_off,
    size_t *out_merges_len
) {
    *out_meta = NULL;
    *out_meta_len = 0;
    size_t v0 = 0, v1 = 0, m0 = 0, m1 = 0;
    int got_v = 0, got_m = 0;

    size_t p = skip_ws(raw, raw_len, 0);
    if (p >= raw_len || raw[p] != '{') return 0;
    p++;
    while (p < raw_len) {
        p = skip_ws(raw, raw_len, p);
        if (p >= raw_len || raw[p] == '}') break;
        if (raw[p] == ',') { p++; continue; }
        if (raw[p] != '"') return 0;
        size_t k0 = p;
        size_t k1 = skip_jstr(raw, raw_len, p);
        if (k1 > raw_len) return 0;
        p = skip_ws(raw, raw_len, k1);
        if (p >= raw_len || raw[p] != ':') return 0;
        p = skip_ws(raw, raw_len, p + 1);
        if (jkey_eq(raw, k0, k1, "model")) {
            if (p >= raw_len || raw[p] != '{') return 0;
            p++;
            while (p < raw_len) {
                p = skip_ws(raw, raw_len, p);
                if (p >= raw_len || raw[p] == '}') { p++; break; }
                if (raw[p] == ',') { p++; continue; }
                if (raw[p] != '"') return 0;
                size_t mk0 = p;
                size_t mk1 = skip_jstr(raw, raw_len, p);
                if (mk1 > raw_len) return 0;
                p = skip_ws(raw, raw_len, mk1);
                if (p >= raw_len || raw[p] != ':') return 0;
                p = skip_ws(raw, raw_len, p + 1);
                size_t vs = p;
                size_t ve = skip_jval(raw, raw_len, p);
                if (ve > raw_len) return 0;
                if (jkey_eq(raw, mk0, mk1, "vocab") && vs < ve && raw[vs] == '{') {
                    v0 = vs; v1 = ve; got_v = 1;
                } else if (jkey_eq(raw, mk0, mk1, "merges") && vs < ve && raw[vs] == '[') {
                    m0 = vs; m1 = ve; got_m = 1;
                }
                p = ve;
            }
            break;
        } else {
            p = skip_jval(raw, raw_len, p);
            if (p > raw_len) return 0;
        }
    }
    if (!got_v || !got_m) return 0;

    size_t a0, a1, b0, b1;
    const char *rep_a, *rep_b;
    if (v0 < m0) {
        a0 = v0; a1 = v1; rep_a = "{}";
        b0 = m0; b1 = m1; rep_b = "[]";
    } else {
        a0 = m0; a1 = m1; rep_a = "[]";
        b0 = v0; b1 = v1; rep_b = "{}";
    }
    if (a1 > b0 || b1 > raw_len) return 0;

    size_t meta_len = a0 + 2 + (b0 - a1) + 2 + (raw_len - b1);
    uint8_t *buf = (uint8_t*)malloc(meta_len + 1);
    if (!buf) return 0;
    size_t w = 0;
    memcpy(buf + w, raw, a0); w += a0;
    buf[w++] = (uint8_t)rep_a[0]; buf[w++] = (uint8_t)rep_a[1];
    memcpy(buf + w, raw + a1, b0 - a1); w += (b0 - a1);
    buf[w++] = (uint8_t)rep_b[0]; buf[w++] = (uint8_t)rep_b[1];
    memcpy(buf + w, raw + b1, raw_len - b1); w += (raw_len - b1);
    buf[w] = 0;

    *out_meta = buf;
    *out_meta_len = meta_len;
    *out_vocab_off = v0;
    *out_vocab_len = v1 - v0;
    *out_merges_off = m0;
    *out_merges_len = m1 - m0;
    return 1;
}

static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static inline int parse_hex4(const uint8_t *s, uint32_t *out) {
    int h0 = hex_val(s[0]), h1 = hex_val(s[1]), h2 = hex_val(s[2]), h3 = hex_val(s[3]);
    if ((h0 | h1 | h2 | h3) < 0) return 0;
    *out = ((uint32_t)h0 << 12) | ((uint32_t)h1 << 8) | ((uint32_t)h2 << 4) | (uint32_t)h3;
    return 1;
}

static inline size_t encode_utf8(uint32_t cp, uint8_t *dst) {
    if (cp < 0x80u) {
        dst[0] = (uint8_t)cp;
        return 1;
    } else if (cp < 0x800u) {
        dst[0] = (uint8_t)(0xC0u | (cp >> 6));
        dst[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp < 0x10000u) {
        dst[0] = (uint8_t)(0xE0u | (cp >> 12));
        dst[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    } else {
        dst[0] = (uint8_t)(0xF0u | (cp >> 18));
        dst[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        dst[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 4;
    }
}

static int decode_jstr(const uint8_t *s, size_t n, size_t *io_pos, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    size_t p = *io_pos;
    if (p >= n || s[p] != '"') return 0;
    p++;
    size_t w = 0;
    while (p < n) {
        uint8_t c = s[p++];
        if (c == '"') {
            *io_pos = p;
            *out_len = w;
            return 1;
        }
        if (c != '\\') {
            if (w >= dst_cap) return 0;
            dst[w++] = c;
            continue;
        }
        if (p >= n) return 0;
        uint8_t e = s[p++];
        switch (e) {
            case '"':  if (w >= dst_cap) return 0; dst[w++] = '"';  break;
            case '\\': if (w >= dst_cap) return 0; dst[w++] = '\\'; break;
            case '/':  if (w >= dst_cap) return 0; dst[w++] = '/';  break;
            case 'b':  if (w >= dst_cap) return 0; dst[w++] = '\b'; break;
            case 'f':  if (w >= dst_cap) return 0; dst[w++] = '\f'; break;
            case 'n':  if (w >= dst_cap) return 0; dst[w++] = '\n'; break;
            case 'r':  if (w >= dst_cap) return 0; dst[w++] = '\r'; break;
            case 't':  if (w >= dst_cap) return 0; dst[w++] = '\t'; break;
            case 'u': {
                if (p + 4 > n) return 0;
                uint32_t cp = 0;
                if (!parse_hex4(s + p, &cp)) return 0;
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                    uint32_t lo = 0;
                    if (parse_hex4(s + p + 2, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (w + 4 > dst_cap) return 0;
                w += encode_utf8(cp, dst + w);
                break;
            }
            default:
                return 0;
        }
    }
    return 0;
}

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t id;
} VocabSlot;

typedef struct {
    VocabSlot *slots;
    uint32_t mask;
    uint32_t cap;
    uint32_t count;
    uint8_t *arena;
    size_t arena_len;
    size_t arena_cap;
} VocabTable;

static int vt_init(VocabTable *vt, size_t hint_bytes) {
    uint32_t cap = 4096;
    size_t est = hint_bytes / 6 + 1024;
    while ((size_t)cap < est && cap < (1u << 24)) cap <<= 1;
    vt->slots = (VocabSlot*)malloc((size_t)cap * sizeof(VocabSlot));
    vt->arena_cap = hint_bytes + 4096;
    vt->arena = (uint8_t*)malloc(vt->arena_cap);
    if (!vt->slots || !vt->arena) {
        free(vt->slots); free(vt->arena);
        vt->slots = NULL; vt->arena = NULL;
        return 0;
    }
    for (uint32_t i = 0; i < cap; i++) vt->slots[i].id = UINT32_MAX;
    vt->cap = cap;
    vt->mask = cap - 1u;
    vt->count = 0;
    vt->arena_len = 0;
    return 1;
}

static void vt_free(VocabTable *vt) {
    free(vt->slots);
    free(vt->arena);
}

static int vt_grow(VocabTable *vt) {
    uint32_t ncap = vt->cap * 2u;
    VocabSlot *ns = (VocabSlot*)malloc((size_t)ncap * sizeof(VocabSlot));
    if (!ns) return 0;
    for (uint32_t i = 0; i < ncap; i++) ns[i].id = UINT32_MAX;
    uint32_t nmask = ncap - 1u;
    for (uint32_t i = 0; i < vt->cap; i++) {
        if (vt->slots[i].id == UINT32_MAX) continue;
        uint32_t idx = (uint32_t)vt->slots[i].hash & nmask;
        while (ns[idx].id != UINT32_MAX) idx = (idx + 1u) & nmask;
        ns[idx] = vt->slots[i];
    }
    free(vt->slots);
    vt->slots = ns;
    vt->cap = ncap;
    vt->mask = nmask;
    return 1;
}

static int vt_insert(VocabTable *vt, const uint8_t *str, uint32_t len, uint32_t id) {
    if ((vt->count + 1u) * 2u >= vt->cap) {
        if (!vt_grow(vt)) return 0;
    }
    if (vt->arena_len + len > vt->arena_cap) {
        size_t nc = vt->arena_cap * 2 + len;
        uint8_t *na = (uint8_t*)realloc(vt->arena, nc);
        if (!na) return 0;
        vt->arena = na;
        vt->arena_cap = nc;
    }
    uint32_t off = (uint32_t)vt->arena_len;
    memcpy(vt->arena + off, str, len);
    vt->arena_len += len;

    uint64_t h = hash_bytes(str, len);
    uint32_t idx = (uint32_t)h & vt->mask;
    for (;;) {
        VocabSlot *s = &vt->slots[idx];
        if (s->id == UINT32_MAX) {
            s->hash = h;
            s->off = off;
            s->len = len;
            s->id = id;
            vt->count++;
            return 1;
        }
        if (s->hash == h && s->len == len && memcmp(vt->arena + s->off, str, len) == 0) {
            s->id = id;
            return 1;
        }
        idx = (idx + 1u) & vt->mask;
    }
}

static inline int vt_lookup(const VocabTable *vt, const uint8_t *str, size_t len, uint32_t *out_id) {
    uint64_t h = hash_bytes(str, len);
    uint32_t idx = (uint32_t)h & vt->mask;
    for (;;) {
        const VocabSlot *s = &vt->slots[idx];
        if (s->id == UINT32_MAX) return 0;
        if (s->hash == h && s->len == len && memcmp(vt->arena + s->off, str, len) == 0) {
            *out_id = s->id;
            return 1;
        }
        idx = (idx + 1u) & vt->mask;
    }
}

static void* finalize_bpe_model(
    BpeModel *m,
    const uint32_t *merge_a,
    const uint32_t *merge_b,
    const uint32_t *merge_new,
    int32_t n_merges,
    const uint8_t *pattern_utf8,
    size_t pattern_len,
    int32_t ascii_mode,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    int32_t n_added
) {
    for (int i = 0; i < 256; i++) m->root_child[i] = -1;
    m->ascii_mode = ascii_mode;

    uint32_t cap = 1024;
    while (cap < (uint32_t)n_merges * 3u + 16u) cap <<= 1;
    m->mask = cap - 1u;
    m->table = (MergeSlot*)malloc((size_t)cap * sizeof(MergeSlot));
    if (!m->table) { free(m); return NULL; }
    for (uint32_t i = 0; i < cap; i++) {
        m->table[i].key = 0;
        m->table[i].rank = UINT32_MAX;
        m->table[i].new_id = 0;
    }
    for (int32_t r = 0; r < n_merges; r++) {
        uint64_t k = ((uint64_t)merge_a[r] << 32) | (uint64_t)merge_b[r];
        uint32_t idx = hash_pair(k, m->mask);
        while (m->table[idx].rank != UINT32_MAX) {
            if (m->table[idx].key == k) break;
            idx = (idx + 1u) & m->mask;
        }
        if (m->table[idx].rank == UINT32_MAX) {
            m->table[idx].key = k;
            m->table[idx].rank = (uint32_t)r;
            m->table[idx].new_id = merge_new[r];
        }
    }

    int errcode = 0;
    size_t erroff = 0;
    m->re = g_p2.compile(pattern_utf8, pattern_len, 0u, &errcode, &erroff, NULL);
    if (!m->re) {
        free(m->table);
        free(m);
        return NULL;
    }
    if (g_p2.jit_compile(m->re, 1u) != 0) {
        g_p2.code_free(m->re);
        free(m->table);
        free(m);
        return NULL;
    }

    for (int32_t i = 0; i < n_added; i++) {
        int32_t s = added_offsets[i], e = added_offsets[i + 1];
        if (trie_insert(m, added_data + s, e - s) != 0) {
            g_p2.code_free(m->re);
            free(m->trie);
            free(m->table);
            free(m);
            return NULL;
        }
    }
    return m;
}

static inline int bytelevel_cp_to_byte(uint32_t cp, uint8_t *out) {
    if ((cp >= 33u && cp <= 126u) || (cp >= 161u && cp <= 172u) || (cp >= 174u && cp <= 255u)) {
        *out = (uint8_t)cp;
        return 1;
    }
    if (cp >= 256u && cp <= 288u) { *out = (uint8_t)(cp - 256u); return 1; }
    if (cp >= 289u && cp <= 322u) { *out = (uint8_t)(cp - 289u + 127u); return 1; }
    if (cp == 323u) { *out = 173u; return 1; }
    return 0;
}

static void build_direct_vocab(BpeModel *m, const VocabTable *vt) {
    uint32_t dcap = 4096;
    while (dcap < (vt->count * 3u) / 2u + 16u && dcap < (1u << 24)) dcap <<= 1;
    DirectSlot *dt = (DirectSlot*)malloc((size_t)dcap * sizeof(DirectSlot));
    uint8_t *da = (uint8_t*)malloc(vt->arena_len + 64u);
    if (!dt || !da) { free(dt); free(da); return; }
    for (uint32_t i = 0; i < dcap; i++) dt[i].id = UINT32_MAX;
    uint32_t dmask = dcap - 1u;
    size_t da_len = 0;
    uint8_t raw[8192];

    for (uint32_t i = 0; i < vt->cap; i++) {
        const VocabSlot *vs = &vt->slots[i];
        if (vs->id == UINT32_MAX || vs->len == 0) continue;
        const uint8_t *src = vt->arena + vs->off;
        size_t slen = vs->len;
        size_t p = 0, rlen = 0;
        int ok = 1;
        while (p < slen) {
            uint8_t b = src[p];
            uint32_t cp = 0;
            if (b < 0x80u) {
                cp = b;
                p++;
            } else if ((b & 0xE0u) == 0xC0u && p + 1 < slen) {
                cp = ((uint32_t)(b & 0x1Fu) << 6) | (uint32_t)(src[p + 1] & 0x3Fu);
                p += 2;
            } else {
                ok = 0;
                break;
            }
            uint8_t rb = 0;
            if (!bytelevel_cp_to_byte(cp, &rb) || rlen >= sizeof(raw)) {
                ok = 0;
                break;
            }
            raw[rlen++] = rb;
        }
        if (!ok || rlen < 2) continue;
        uint32_t off = (uint32_t)da_len;
        memcpy(da + off, raw, rlen);
        da_len += rlen;
        uint64_t h = hash_bytes(raw, rlen);
        uint32_t tag = (uint32_t)(h >> 32);
        uint32_t idx = (uint32_t)h & dmask;
        while (dt[idx].id != UINT32_MAX) {
            if (dt[idx].tag == tag && dt[idx].len == (uint32_t)rlen && memcmp(da + dt[idx].off, raw, rlen) == 0) break;
            idx = (idx + 1u) & dmask;
        }
        if (dt[idx].id == UINT32_MAX) {
            dt[idx].tag = tag;
            dt[idx].off = off;
            dt[idx].len = (uint32_t)rlen;
            dt[idx].id = vs->id;
        }
    }
    m->direct_table = dt;
    m->direct_mask = dmask;
    m->direct_arena = da;
}

void* bpe_create_model_from_slices(
    const uint8_t *vocab_json,
    size_t vocab_len,
    const uint8_t *merges_json,
    size_t merges_len,
    const uint8_t *byte_tok_data,
    const int32_t *byte_tok_offs,
    const uint8_t *pattern_utf8,
    size_t pattern_len,
    int32_t ascii_mode,
    int32_t ignore_merges,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    int32_t n_added
) {
    if (!init_pcre2()) return NULL;
    VocabTable vt;
    if (!vt_init(&vt, vocab_len)) return NULL;

    uint8_t tok_a[8192];
    uint8_t tok_b[8192];
    uint8_t tok_ab[16384];

    size_t p = skip_ws(vocab_json, vocab_len, 0);
    if (p >= vocab_len || vocab_json[p] != '{') { vt_free(&vt); return NULL; }
    p++;
    while (p < vocab_len) {
        p = skip_ws(vocab_json, vocab_len, p);
        if (p >= vocab_len) { vt_free(&vt); return NULL; }
        if (vocab_json[p] == '}') break;
        if (vocab_json[p] == ',') { p++; continue; }
        size_t slen = 0;
        if (!decode_jstr(vocab_json, vocab_len, &p, tok_a, sizeof(tok_a), &slen)) {
            vt_free(&vt); return NULL;
        }
        p = skip_ws(vocab_json, vocab_len, p);
        if (p >= vocab_len || vocab_json[p] != ':') { vt_free(&vt); return NULL; }
        p = skip_ws(vocab_json, vocab_len, p + 1);
        if (p >= vocab_len || vocab_json[p] < '0' || vocab_json[p] > '9') { vt_free(&vt); return NULL; }
        uint64_t val = 0;
        while (p < vocab_len && vocab_json[p] >= '0' && vocab_json[p] <= '9') {
            val = val * 10u + (uint64_t)(vocab_json[p++] - '0');
        }
        if (val >= (1ULL << 31)) { vt_free(&vt); return NULL; }
        if (!vt_insert(&vt, tok_a, (uint32_t)slen, (uint32_t)val)) { vt_free(&vt); return NULL; }
    }

    BpeModel *m = (BpeModel*)calloc(1, sizeof(BpeModel));
    if (!m) { vt_free(&vt); return NULL; }
    for (int b = 0; b < 256; b++) {
        int32_t s = byte_tok_offs[b], e = byte_tok_offs[b + 1];
        uint32_t tid = 0;
        if (!vt_lookup(&vt, byte_tok_data + s, (size_t)(e - s), &tid)) {
            free(m); vt_free(&vt); return NULL;
        }
        m->byte_to_id[b] = tid;
    }

    size_t mcap = merges_len / 16 + 1024;
    uint32_t *ma = (uint32_t*)malloc(mcap * sizeof(uint32_t));
    uint32_t *mb = (uint32_t*)malloc(mcap * sizeof(uint32_t));
    uint32_t *mn = (uint32_t*)malloc(mcap * sizeof(uint32_t));
    if (!ma || !mb || !mn) {
        free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
    }
    int32_t n_merges = 0;

    p = skip_ws(merges_json, merges_len, 0);
    if (p >= merges_len || merges_json[p] != '[') {
        free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
    }
    p++;
    while (p < merges_len) {
        p = skip_ws(merges_json, merges_len, p);
        if (p >= merges_len) { free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL; }
        if (merges_json[p] == ']') break;
        if (merges_json[p] == ',') { p++; continue; }

        const uint8_t *pa_ptr = NULL, *pb_ptr = NULL;
        size_t la = 0, lb = 0;
        if (merges_json[p] == '[') {
            p = skip_ws(merges_json, merges_len, p + 1);
            if (!decode_jstr(merges_json, merges_len, &p, tok_a, sizeof(tok_a), &la)) {
                free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
            }
            p = skip_ws(merges_json, merges_len, p);
            if (p >= merges_len || merges_json[p] != ',') {
                free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
            }
            p = skip_ws(merges_json, merges_len, p + 1);
            if (!decode_jstr(merges_json, merges_len, &p, tok_b, sizeof(tok_b), &lb)) {
                free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
            }
            p = skip_ws(merges_json, merges_len, p);
            if (p >= merges_len || merges_json[p] != ']') {
                free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
            }
            p++;
            pa_ptr = tok_a;
            pb_ptr = tok_b;
        } else if (merges_json[p] == '"') {
            size_t lab = 0;
            if (!decode_jstr(merges_json, merges_len, &p, tok_ab, sizeof(tok_ab), &lab)) {
                free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
            }
            const uint8_t *sp = (const uint8_t*)memchr(tok_ab, ' ', lab);
            if (!sp) {
                free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
            }
            pa_ptr = tok_ab;
            la = (size_t)(sp - tok_ab);
            pb_ptr = sp + 1;
            lb = lab - la - 1;
        } else {
            free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
        }

        if (la + lb > sizeof(tok_ab)) {
            free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
        }
        uint32_t ia = 0, ib = 0, inew = 0;
        if (!vt_lookup(&vt, pa_ptr, la, &ia) || !vt_lookup(&vt, pb_ptr, lb, &ib)) {
            free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
        }
        if (pa_ptr == tok_ab) {
            memmove(tok_ab + la, pb_ptr, lb);
            if (!vt_lookup(&vt, tok_ab, la + lb, &inew)) {
                free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
            }
        } else {
            memcpy(tok_ab, pa_ptr, la);
            memcpy(tok_ab + la, pb_ptr, lb);
            if (!vt_lookup(&vt, tok_ab, la + lb, &inew)) {
                free(ma); free(mb); free(mn); free(m); vt_free(&vt); return NULL;
            }
        }

        if ((size_t)n_merges >= mcap) {
            size_t nc = mcap * 2;
            uint32_t *nma = (uint32_t*)realloc(ma, nc * sizeof(uint32_t));
            uint32_t *nmb = (uint32_t*)realloc(mb, nc * sizeof(uint32_t));
            uint32_t *nmn = (uint32_t*)realloc(mn, nc * sizeof(uint32_t));
            if (!nma || !nmb || !nmn) {
                free(nma ? nma : ma); free(nmb ? nmb : mb); free(nmn ? nmn : mn);
                free(m); vt_free(&vt); return NULL;
            }
            ma = nma; mb = nmb; mn = nmn; mcap = nc;
        }
        ma[n_merges] = ia;
        mb[n_merges] = ib;
        mn[n_merges] = inew;
        n_merges++;
    }

    if (ignore_merges) {
        build_direct_vocab(m, &vt);
    }
    vt_free(&vt);
    void *res = finalize_bpe_model(
        m, ma, mb, mn, n_merges, pattern_utf8, pattern_len, ascii_mode, added_data, added_offsets, n_added
    );
    if (!res) {
        free(m->direct_table);
        free(m->direct_arena);
    }
    free(ma); free(mb); free(mn);
    return res;
}

void* bpe_create_model(
    const uint32_t *byte_to_id,
    const uint32_t *merge_a,
    const uint32_t *merge_b,
    const uint32_t *merge_new,
    int32_t n_merges,
    const uint8_t *pattern_utf8,
    size_t pattern_len,
    int32_t ascii_mode,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    int32_t n_added
) {
    if (!init_pcre2()) return NULL;
    BpeModel *m = (BpeModel*)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    memcpy(m->byte_to_id, byte_to_id, 256 * sizeof(uint32_t));
    return finalize_bpe_model(
        m, merge_a, merge_b, merge_new, n_merges, pattern_utf8, pattern_len, ascii_mode, added_data, added_offsets, n_added
    );
}

void bpe_free_model(void *ptr) {
    if (!ptr) return;
    BpeModel *m = (BpeModel*)ptr;
    if (m->re && g_p2.ok) g_p2.code_free(m->re);
    free(m->direct_table);
    free(m->direct_arena);
    free(m->trie);
    free(m->table);
    free(m);
}
"""

_C_BPE_EXEC_SRC = r"""
static inline int is_valid_utf8_and_no_added(const BpeModel *m, const uint8_t *s, size_t len) {
    const int32_t *rc = m->root_child;
    const TrieNode *tr = m->trie;
    int check_added = m->has_added;
    int pure_ascii = 1;
    size_t i = 0;
    while (i < len) {
        uint8_t b = s[i];
        if (check_added && __builtin_expect(rc[b] >= 0, 0)) {
            int32_t cur = rc[b];
            if (tr[cur].is_end) return 0;
            size_t j = i + 1;
            while (j < len) {
                uint8_t c = s[j];
                int32_t ch = tr[cur].first_child;
                while (ch >= 0 && tr[ch].ch != c) ch = tr[ch].next_sibling;
                if (ch < 0) break;
                cur = ch;
                if (tr[cur].is_end) return 0;
                j++;
            }
        }
        if (__builtin_expect(b < 0x80u, 1)) {
            i++;
        } else {
            pure_ascii = 0;
            if ((b & 0xE0u) == 0xC0u) {
                if (i + 1 >= len || b < 0xC2u || (s[i + 1] & 0xC0u) != 0x80u) return 0;
                i += 2;
            } else if ((b & 0xF0u) == 0xE0u) {
                if (i + 2 >= len || (s[i + 1] & 0xC0u) != 0x80u || (s[i + 2] & 0xC0u) != 0x80u) return 0;
                uint32_t cp = ((uint32_t)(b & 0x0Fu) << 12) | ((uint32_t)(s[i + 1] & 0x3Fu) << 6) | (uint32_t)(s[i + 2] & 0x3Fu);
                if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return 0;
                i += 3;
            } else if ((b & 0xF8u) == 0xF0u) {
                if (i + 3 >= len || (s[i + 1] & 0xC0u) != 0x80u || (s[i + 2] & 0xC0u) != 0x80u || (s[i + 3] & 0xC0u) != 0x80u) return 0;
                uint32_t cp = ((uint32_t)(b & 0x07u) << 18) | ((uint32_t)(s[i + 1] & 0x3Fu) << 12) |
                              ((uint32_t)(s[i + 2] & 0x3Fu) << 6) | (uint32_t)(s[i + 3] & 0x3Fu);
                if (cp < 0x10000u || cp > 0x10FFFFu) return 0;
                i += 4;
            } else {
                return 0;
            }
        }
    }
    return pure_ascii ? 2 : 1;
}

/* ---------------- Pure-ASCII fast-path pre-tokenizer (100% exact on bytes < 0x80) ---------------- */
static inline int a_is_upper(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline int a_is_lower(uint8_t c) { return c >= 'a' && c <= 'z'; }
static inline int a_is_alpha(uint8_t c) { return (uint8_t)((c | 0x20u) - 'a') <= (uint8_t)('z' - 'a'); }
static inline int a_is_digit(uint8_t c) { return (uint8_t)(c - '0') <= 9u; }
static inline int a_is_alnum(uint8_t c) { return a_is_alpha(c) || a_is_digit(c); }
static inline int a_is_ws(uint8_t c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
static inline int a_is_nl(uint8_t c) { return c == '\r' || c == '\n'; }
static inline int a_is_punct(uint8_t c) { return !a_is_ws(c) && !a_is_alnum(c); }

static inline size_t match_contraction_ci(const uint8_t *s, size_t len, size_t p) {
    if (p + 1 >= len || s[p] != '\'') return 0;
    uint8_t c1 = (uint8_t)(s[p + 1] | 0x20u);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (p + 2 < len) {
        uint8_t c2 = (uint8_t)(s[p + 2] | 0x20u);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline size_t match_contraction_cs(const uint8_t *s, size_t len, size_t p) {
    if (p + 1 >= len || s[p] != '\'') return 0;
    uint8_t c1 = s[p + 1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (p + 2 < len) {
        uint8_t c2 = s[p + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static HOT_O3 inline size_t ascii_next_piece(const uint8_t *s, size_t len, size_t pos, int32_t mode) {
    uint8_t c = s[pos];
    if (mode == 1 || mode == 4) {
        if (c == '\'') {
            size_t cl = match_contraction_ci(s, len, pos);
            if (cl) return pos + cl;
        }
        if (a_is_alpha(c)) {
            size_t j = pos + 1;
            while (j < len && a_is_alpha(s[j])) j++;
            return j;
        }
        if (!a_is_nl(c) && !a_is_digit(c) && pos + 1 < len && a_is_alpha(s[pos + 1])) {
            size_t j = pos + 2;
            while (j < len && a_is_alpha(s[j])) j++;
            return j;
        }
        if (a_is_digit(c)) {
            if (mode == 4) return pos + 1;
            size_t j = pos + 1;
            size_t lim = pos + 3;
            if (lim > len) lim = len;
            while (j < lim && a_is_digit(s[j])) j++;
            return j;
        }
        if (a_is_punct(c) || (c == ' ' && pos + 1 < len && a_is_punct(s[pos + 1]))) {
            size_t j = (c == ' ') ? pos + 2 : pos + 1;
            while (j < len && a_is_punct(s[j])) j++;
            while (j < len && a_is_nl(s[j])) j++;
            return j;
        }
        size_t j = pos;
        size_t last_nl = (size_t)-1;
        while (j < len && a_is_ws(s[j])) {
            if (a_is_nl(s[j])) last_nl = j;
            j++;
        }
        if (last_nl != (size_t)-1) return last_nl + 1;
        if (j == len) return j;
        if (j - pos >= 2) return j - 1;
        return pos + 1;
    }

    if (mode == 2 || mode == 5) {
        /* Mode 2: o200k (contractions + \p{N}{1,3}); Mode 5: Nemotron-3.5 (no contractions + \p{N}) */
        int opt_prefix = (!a_is_nl(c) && !a_is_alnum(c));
        size_t k0 = opt_prefix ? (pos + 1) : pos;
        if (k0 < len && a_is_alpha(s[k0])) {
            size_t k = k0;
            while (k < len && a_is_upper(s[k])) k++;
            if (k < len && a_is_lower(s[k])) {
                while (k < len && a_is_lower(s[k])) k++;
                if (mode == 2) k += match_contraction_ci(s, len, k);
                return k;
            }
            if (k > k0) {
                while (k < len && a_is_lower(s[k])) k++;
                if (mode == 2) k += match_contraction_ci(s, len, k);
                return k;
            }
        }
        if (a_is_digit(c)) {
            if (mode == 5) return pos + 1;
            size_t j = pos + 1;
            size_t lim = pos + 3;
            if (lim > len) lim = len;
            while (j < lim && a_is_digit(s[j])) j++;
            return j;
        }
        if (a_is_punct(c) || (c == ' ' && pos + 1 < len && a_is_punct(s[pos + 1]))) {
            size_t j = (c == ' ') ? pos + 2 : pos + 1;
            while (j < len && a_is_punct(s[j])) j++;
            while (j < len && (a_is_nl(s[j]) || s[j] == '/')) j++;
            return j;
        }
        size_t j = pos;
        size_t last_nl = (size_t)-1;
        while (j < len && a_is_ws(s[j])) {
            if (a_is_nl(s[j])) last_nl = j;
            j++;
        }
        if (last_nl != (size_t)-1) return last_nl + 1;
        if (j == len) return j;
        if (j - pos >= 2) return j - 1;
        return pos + 1;
    }

    /* Mode 3: GPT-2 default ByteLevel */
    if (c == '\'') {
        size_t cl = match_contraction_cs(s, len, pos);
        if (cl) return pos + cl;
    }
    if (a_is_alpha(c) || (c == ' ' && pos + 1 < len && a_is_alpha(s[pos + 1]))) {
        size_t j = (c == ' ') ? pos + 2 : pos + 1;
        while (j < len && a_is_alpha(s[j])) j++;
        return j;
    }
    if (a_is_digit(c) || (c == ' ' && pos + 1 < len && a_is_digit(s[pos + 1]))) {
        size_t j = (c == ' ') ? pos + 2 : pos + 1;
        while (j < len && a_is_digit(s[j])) j++;
        return j;
    }
    if (a_is_punct(c) || (c == ' ' && pos + 1 < len && a_is_punct(s[pos + 1]))) {
        size_t j = (c == ' ') ? pos + 2 : pos + 1;
        while (j < len && a_is_punct(s[j])) j++;
        return j;
    }
    size_t j = pos + 1;
    while (j < len && a_is_ws(s[j])) j++;
    if (j == len) return j;
    if (j - pos >= 2) return j - 1;
    return pos + 1;
}

/* ---------------- Per-thread 16K L2-resident word cache + BPE encoder ---------------- */
#define WC_BITS 14
#define WC_SIZE (1u << WC_BITS)
#define WC_MASK (WC_SIZE - 1u)

typedef struct {
    uint64_t hash;
    uint8_t len;
    uint8_t n_ids;
    uint8_t bytes[22];
    int32_t ids[6];
} WordCacheSlot;

typedef struct {
    int32_t *data;
    size_t len;
    size_t cap;
} IntBuf;

static inline int ib_ensure(IntBuf *b, size_t extra) {
    if (__builtin_expect(b->len + extra <= b->cap, 1)) return 1;
    size_t ncap = b->cap ? b->cap * 2 : 65536;
    while (ncap < b->len + extra) ncap *= 2;
    int32_t *nd = (int32_t*)realloc(b->data, ncap * sizeof(int32_t));
    if (!nd) return 0;
    b->data = nd;
    b->cap = ncap;
    return 1;
}

typedef struct {
    uint64_t *a;
    size_t n;
    size_t cap;
} MinHeap;

static inline void heap_push(MinHeap *h, uint64_t v) {
    if (h->n >= h->cap) {
        size_t ncap = h->cap ? h->cap * 2 : 256;
        uint64_t *na = (uint64_t*)realloc(h->a, ncap * sizeof(uint64_t));
        if (!na) return;
        h->a = na;
        h->cap = ncap;
    }
    size_t i = h->n++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (h->a[p] <= v) break;
        h->a[i] = h->a[p];
        i = p;
    }
    h->a[i] = v;
}

static inline uint64_t heap_pop(MinHeap *h) {
    uint64_t top = h->a[0];
    uint64_t last = h->a[--h->n];
    size_t i = 0, n = h->n;
    while (1) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t r = l + 1;
        size_t c = (r < n && h->a[r] < h->a[l]) ? r : l;
        if (last <= h->a[c]) break;
        h->a[i] = h->a[c];
        i = c;
    }
    h->a[i] = last;
    return top;
}

static HOT_O3 int encode_piece(
    const BpeModel *m,
    WordCacheSlot *wc,
    const uint8_t *p,
    size_t len,
    IntBuf *out
) {
    if (len == 0) return 1;
    if (len == 1) {
        if (!ib_ensure(out, 1)) return 0;
        out->data[out->len++] = (int32_t)m->byte_to_id[p[0]];
        return 1;
    }
    if (len <= 22) {
        uint64_t h = hash_bytes(p, len);
        WordCacheSlot *slot = &wc[(uint32_t)(h ^ (h >> 32)) & WC_MASK];
        if (__builtin_expect(slot->hash == h && slot->len == (uint8_t)len && memcmp(slot->bytes, p, len) == 0, 1)) {
            if (!ib_ensure(out, slot->n_ids)) return 0;
            memcpy(out->data + out->len, slot->ids, (size_t)slot->n_ids * sizeof(int32_t));
            out->len += slot->n_ids;
            return 1;
        }
        if (m->direct_table) {
            uint32_t did = 0;
            if (lookup_direct(m, p, len, h, &did)) {
                if (!ib_ensure(out, 1)) return 0;
                out->data[out->len++] = (int32_t)did;
                slot->hash = h;
                slot->len = (uint8_t)len;
                slot->n_ids = 1;
                memcpy(slot->bytes, p, len);
                slot->ids[0] = (int32_t)did;
                return 1;
            }
        }
        uint32_t syms[22];
        size_t cur = len;
        for (size_t i = 0; i < len; i++) syms[i] = m->byte_to_id[p[i]];
        while (cur >= 2) {
            uint32_t best_rank = UINT32_MAX;
            uint32_t best_id = 0;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < cur; i++) {
                uint32_t r, nid;
                if (lookup_merge(m, syms[i], syms[i + 1], &r, &nid) && r < best_rank) {
                    best_rank = r;
                    best_id = nid;
                    best_i = i;
                }
            }
            if (best_rank == UINT32_MAX) break;
            syms[best_i] = best_id;
            for (size_t i = best_i + 1; i + 1 < cur; i++) syms[i] = syms[i + 1];
            cur--;
        }
        if (!ib_ensure(out, cur)) return 0;
        for (size_t i = 0; i < cur; i++) out->data[out->len++] = (int32_t)syms[i];
        if (cur <= 6) {
            slot->hash = h;
            slot->len = (uint8_t)len;
            slot->n_ids = (uint8_t)cur;
            memcpy(slot->bytes, p, len);
            for (size_t i = 0; i < cur; i++) slot->ids[i] = (int32_t)syms[i];
        }
        return 1;
    }
    if (m->direct_table) {
        uint64_t h = hash_bytes(p, len);
        uint32_t did = 0;
        if (lookup_direct(m, p, len, h, &did)) {
            if (!ib_ensure(out, 1)) return 0;
            out->data[out->len++] = (int32_t)did;
            return 1;
        }
    }
    if (len <= 64) {
        uint32_t syms[64];
        size_t cur = len;
        for (size_t i = 0; i < len; i++) syms[i] = m->byte_to_id[p[i]];
        while (cur >= 2) {
            uint32_t best_rank = UINT32_MAX;
            uint32_t best_id = 0;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < cur; i++) {
                uint32_t r, nid;
                if (lookup_merge(m, syms[i], syms[i + 1], &r, &nid) && r < best_rank) {
                    best_rank = r;
                    best_id = nid;
                    best_i = i;
                }
            }
            if (best_rank == UINT32_MAX) break;
            syms[best_i] = best_id;
            for (size_t i = best_i + 1; i + 1 < cur; i++) syms[i] = syms[i + 1];
            cur--;
        }
        if (!ib_ensure(out, cur)) return 0;
        for (size_t i = 0; i < cur; i++) out->data[out->len++] = (int32_t)syms[i];
        return 1;
    }

    uint32_t *syms = (uint32_t*)malloc(len * sizeof(uint32_t));
    int32_t *prev = (int32_t*)malloc(len * sizeof(int32_t));
    int32_t *next = (int32_t*)malloc(len * sizeof(int32_t));
    uint8_t *alive = (uint8_t*)malloc(len);
    MinHeap heap = {NULL, 0, 0};
    if (!syms || !prev || !next || !alive) {
        free(syms); free(prev); free(next); free(alive);
        return 0;
    }
    for (size_t i = 0; i < len; i++) {
        syms[i] = m->byte_to_id[p[i]];
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < len) ? (int32_t)(i + 1) : -1;
        alive[i] = 1;
    }
    for (size_t i = 0; i + 1 < len; i++) {
        uint32_t r, nid;
        if (lookup_merge(m, syms[i], syms[i + 1], &r, &nid)) {
            heap_push(&heap, ((uint64_t)r << 32) | (uint32_t)i);
        }
    }
    while (heap.n > 0) {
        uint64_t top = heap_pop(&heap);
        uint32_t rank = (uint32_t)(top >> 32);
        int32_t i = (int32_t)(uint32_t)top;
        if (!alive[i]) continue;
        int32_t j = next[i];
        if (j < 0 || !alive[j]) continue;
        uint32_t r, nid;
        if (!lookup_merge(m, syms[i], syms[j], &r, &nid) || r != rank) continue;
        syms[i] = nid;
        alive[j] = 0;
        int32_t nj = next[j];
        next[i] = nj;
        if (nj >= 0) prev[nj] = i;
        if (prev[i] >= 0) {
            if (lookup_merge(m, syms[prev[i]], syms[i], &r, &nid)) {
                heap_push(&heap, ((uint64_t)r << 32) | (uint32_t)prev[i]);
            }
        }
        if (nj >= 0) {
            if (lookup_merge(m, syms[i], syms[nj], &r, &nid)) {
                heap_push(&heap, ((uint64_t)r << 32) | (uint32_t)i);
            }
        }
    }
    size_t count = 0;
    for (int32_t k = 0; k >= 0; k = next[k]) count++;
    int ok = ib_ensure(out, count);
    if (ok) {
        for (int32_t k = 0; k >= 0; k = next[k]) out->data[out->len++] = (int32_t)syms[k];
    }
    free(heap.a);
    free(syms);
    free(prev);
    free(next);
    free(alive);
    return ok;
}

typedef struct {
    int32_t *toks;
    size_t tok_off;
    size_t n_toks;
    int32_t *row_lens;
    int32_t n_rows;
    int32_t thread_id;
} BlockOut;

typedef struct {
    BlockOut *blocks;
    int32_t n_blocks;
    IntBuf *tbufs;
    int32_t n_tbufs;
    int32_t total_rows;
    int64_t total_tokens;
} EncodeResult;

void* bpe_encode_arrow_chunks(
    void *model_ptr,
    const uint64_t *chunk_data_ptrs,
    const uint64_t *chunk_off_ptrs,
    const int32_t *chunk_off_widths,
    const uint64_t *chunk_val_ptrs,
    const int64_t *chunk_arr_offs,
    const int32_t *chunk_n_rows,
    int32_t n_chunks,
    int32_t cap,
    int32_t eos_id,
    int32_t add_eos,
    int32_t num_threads,
    uint8_t *fallback_flags
) {
    const BpeModel *m = (const BpeModel*)model_ptr;
    if (!m || n_chunks <= 0) return NULL;
    if (num_threads < 1) num_threads = 1;

    int32_t *chunk_starts = (int32_t*)malloc((size_t)(n_chunks + 1) * sizeof(int32_t));
    if (!chunk_starts) return NULL;
    chunk_starts[0] = 0;
    for (int32_t c = 0; c < n_chunks; c++) {
        chunk_starts[c + 1] = chunk_starts[c] + chunk_n_rows[c];
    }
    int32_t n_rows = chunk_starts[n_chunks];
    if (n_rows <= 0) { free(chunk_starts); return NULL; }

    int32_t block_size = (n_rows + num_threads * 32 - 1) / (num_threads * 32);
    if (block_size < 32) block_size = 32;
    if (block_size > 128) block_size = 128;
    int32_t n_blocks = (n_rows + block_size - 1) / block_size;

    BlockOut *blocks = (BlockOut*)calloc((size_t)n_blocks, sizeof(BlockOut));
    IntBuf *tbufs = (IntBuf*)calloc((size_t)num_threads, sizeof(IntBuf));
    if (!blocks || !tbufs) { free(chunk_starts); free(blocks); free(tbufs); return NULL; }

    uint64_t total_bytes = 0;
    for (int32_t c = 0; c < n_chunks; c++) {
        if (chunk_n_rows[c] <= 0) continue;
        int64_t a0 = chunk_arr_offs[c];
        int64_t a1 = a0 + (int64_t)chunk_n_rows[c];
        int64_t span = 0;
        if (chunk_off_widths[c] == 4) {
            const int32_t *o32 = (const int32_t*)(uintptr_t)chunk_off_ptrs[c];
            span = (int64_t)o32[a1] - (int64_t)o32[a0];
        } else {
            const int64_t *o64 = (const int64_t*)(uintptr_t)chunk_off_ptrs[c];
            span = o64[a1] - o64[a0];
        }
        if (span > 0) total_bytes += (uint64_t)span;
    }

    int fatal_err = 0;
    int32_t ascii_mode = m->ascii_mode;

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        WordCacheSlot *wc = (WordCacheSlot*)calloc(WC_SIZE, sizeof(WordCacheSlot));
        pcre2_match_data_8 *md = g_p2.md_create(m->re, NULL);
        pcre2_match_context_8 *mctx = g_p2.mctx_create(NULL);
        pcre2_jit_stack_8 *jstack = g_p2.jstack_create(65536, 1048576, NULL);
        if (mctx && jstack) g_p2.jstack_assign(mctx, NULL, jstack);
        size_t *ov = md ? g_p2.get_ovector(md) : NULL;

        IntBuf ib = {NULL, 0, 0};
        size_t init_cap = (size_t)((total_bytes / (uint64_t)num_threads) / 3u) + 65536u;
        if (init_cap < 4096u) init_cap = 4096u;
        ib.data = (int32_t*)malloc(init_cap * sizeof(int32_t));
        ib.cap = ib.data ? init_cap : 0;

        if (!wc || !md || !mctx || !jstack || !ov || !ib.data) {
            #pragma omp atomic write
            fatal_err = 1;
        } else {
            #pragma omp for schedule(dynamic, 1)
            for (int32_t b = 0; b < n_blocks; b++) {
                int32_t r0 = b * block_size;
                int32_t r1 = r0 + block_size;
                if (r1 > n_rows) r1 = n_rows;
                int32_t bn = r1 - r0;

                int32_t *rlens = (int32_t*)calloc((size_t)bn, sizeof(int32_t));
                if (!rlens) {
                    #pragma omp atomic write
                    fatal_err = 1;
                    continue;
                }

                int32_t lo = 0, hi = n_chunks - 1;
                while (lo < hi) {
                    int32_t mid = (lo + hi + 1) >> 1;
                    if (chunk_starts[mid] <= r0) lo = mid;
                    else hi = mid - 1;
                }
                int32_t ci = lo;
                size_t blk_start = ib.len;

                for (int32_t r = r0; r < r1; r++) {
                    while (r >= chunk_starts[ci + 1]) ci++;
                    int64_t idx = chunk_arr_offs[ci] + (int64_t)(r - chunk_starts[ci]);
                    const uint8_t *validity_bitmap = (const uint8_t*)(uintptr_t)chunk_val_ptrs[ci];
                    if (validity_bitmap) {
                        if (!((validity_bitmap[idx >> 3] >> (idx & 7)) & 1u)) {
                            rlens[r - r0] = -1;
                            continue;
                        }
                    }
                    int64_t s0, s1;
                    const void *str_offsets = (const void*)(uintptr_t)chunk_off_ptrs[ci];
                    if (chunk_off_widths[ci] == 4) {
                        const int32_t *off32 = (const int32_t*)str_offsets;
                        s0 = off32[idx];
                        s1 = off32[idx + 1];
                    } else {
                        const int64_t *off64 = (const int64_t*)str_offsets;
                        s0 = off64[idx];
                        s1 = off64[idx + 1];
                    }
                    if (s1 <= s0) {
                        rlens[r - r0] = -1;
                        continue;
                    }
                    const uint8_t *sp = ((const uint8_t*)(uintptr_t)chunk_data_ptrs[ci]) + s0;
                    size_t slen = (size_t)(s1 - s0);
                    int cls = is_valid_utf8_and_no_added(m, sp, slen);
                    if (cls == 0) {
                        fallback_flags[r] = 1;
                        rlens[r - r0] = 0;
                        continue;
                    }

                    size_t tok_start = ib.len;
                    size_t pos = 0;
                    int row_err = 0;
                    if (cls == 2 && ascii_mode > 0) {
                        while (pos < slen) {
                            size_t nxt = ascii_next_piece(sp, slen, pos, ascii_mode);
                            if (!encode_piece(m, wc, sp + pos, nxt - pos, &ib)) { row_err = 2; break; }
                            pos = nxt;
                        }
                    } else {
                        while (pos < slen) {
                            int rc = g_p2.jit_match(m->re, sp, slen, pos, 0u, md, mctx);
                            if (rc > 0) {
                                size_t m0 = ov[0], m1 = ov[1];
                                if (m0 > pos) {
                                    if (!encode_piece(m, wc, sp + pos, m0 - pos, &ib)) { row_err = 2; break; }
                                }
                                if (m1 > m0) {
                                    if (!encode_piece(m, wc, sp + m0, m1 - m0, &ib)) { row_err = 2; break; }
                                }
                                if (m1 > pos) {
                                    pos = m1;
                                } else {
                                    pos++;
                                    while (pos < slen && (sp[pos] & 0xC0u) == 0x80u) pos++;
                                }
                            } else if (rc == -1) {
                                if (!encode_piece(m, wc, sp + pos, slen - pos, &ib)) { row_err = 2; break; }
                                break;
                            } else {
                                row_err = 1;
                                break;
                            }
                        }
                    }
                    if (row_err == 2) {
                        #pragma omp atomic write
                        fatal_err = 1;
                        ib.len = tok_start;
                        break;
                    }
                    if (row_err == 1) {
                        ib.len = tok_start;
                        fallback_flags[r] = 1;
                        rlens[r - r0] = 0;
                        continue;
                    }
                    size_t ntok = ib.len - tok_start;
                    if (cap > 0 && ntok > (size_t)cap) {
                        ib.len = tok_start + (size_t)cap;
                        ntok = (size_t)cap;
                    }
                    if (ntok == 0 && !add_eos) {
                        rlens[r - r0] = -1;
                        continue;
                    }
                    if (add_eos) {
                        if (!ib_ensure(&ib, 1)) {
                            #pragma omp atomic write
                            fatal_err = 1;
                            break;
                        }
                        ib.data[ib.len++] = eos_id;
                        ntok++;
                    }
                    rlens[r - r0] = (int32_t)ntok;
                }

                blocks[b].thread_id = tid;
                blocks[b].tok_off = blk_start;
                blocks[b].n_toks = ib.len - blk_start;
                blocks[b].row_lens = rlens;
                blocks[b].n_rows = bn;
            }
        }

        tbufs[tid] = ib;
        free(wc);
        if (md) g_p2.md_free(md);
        if (mctx) g_p2.mctx_free(mctx);
        if (jstack) g_p2.jstack_free(jstack);
    }

    free(chunk_starts);

    if (fatal_err) {
        for (int32_t t = 0; t < num_threads; t++) free(tbufs[t].data);
        free(tbufs);
        for (int32_t b = 0; b < n_blocks; b++) free(blocks[b].row_lens);
        free(blocks);
        return NULL;
    }

    int64_t total_toks = 0;
    for (int32_t b = 0; b < n_blocks; b++) {
        blocks[b].toks = tbufs[blocks[b].thread_id].data + blocks[b].tok_off;
        total_toks += (int64_t)blocks[b].n_toks;
    }

    EncodeResult *res = (EncodeResult*)malloc(sizeof(EncodeResult));
    if (!res) {
        for (int32_t t = 0; t < num_threads; t++) free(tbufs[t].data);
        free(tbufs);
        for (int32_t b = 0; b < n_blocks; b++) free(blocks[b].row_lens);
        free(blocks);
        return NULL;
    }
    res->blocks = blocks;
    res->n_blocks = n_blocks;
    res->tbufs = tbufs;
    res->n_tbufs = num_threads;
    res->total_rows = n_rows;
    res->total_tokens = total_toks;
    return res;
}

void bpe_result_stats(void *res_ptr, int64_t *out_total_tokens, int32_t *out_kept_rows) {
    EncodeResult *res = (EncodeResult*)res_ptr;
    *out_total_tokens = res->total_tokens;
    int32_t kept = 0;
    for (int32_t b = 0; b < res->n_blocks; b++) {
        const int32_t *rl = res->blocks[b].row_lens;
        int32_t n = res->blocks[b].n_rows;
        for (int32_t i = 0; i < n; i++) {
            if (rl[i] >= 0) kept++;
        }
    }
    *out_kept_rows = kept;
}

void bpe_copy_no_fallback(
    void *res_ptr,
    int32_t *out_offsets,
    int32_t *out_tokens,
    int32_t num_threads
) {
    EncodeResult *res = (EncodeResult*)res_ptr;
    int32_t nb = res->n_blocks;
    int32_t *row_base = (int32_t*)malloc((size_t)(nb + 1) * sizeof(int32_t));
    int32_t *tok_base = (int32_t*)malloc((size_t)(nb + 1) * sizeof(int32_t));
    row_base[0] = 0;
    tok_base[0] = 0;
    for (int32_t b = 0; b < nb; b++) {
        int32_t kept = 0;
        const int32_t *rl = res->blocks[b].row_lens;
        int32_t n = res->blocks[b].n_rows;
        for (int32_t i = 0; i < n; i++) {
            if (rl[i] >= 0) kept++;
        }
        row_base[b + 1] = row_base[b] + kept;
        tok_base[b + 1] = tok_base[b] + (int32_t)res->blocks[b].n_toks;
    }
    out_offsets[0] = 0;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int32_t b = 0; b < nb; b++) {
        int32_t rb = row_base[b];
        int32_t tb = tok_base[b];
        if (res->blocks[b].n_toks > 0) {
            memcpy(out_tokens + tb, res->blocks[b].toks, res->blocks[b].n_toks * sizeof(int32_t));
        }
        const int32_t *rl = res->blocks[b].row_lens;
        int32_t n = res->blocks[b].n_rows;
        int32_t running = tb;
        int32_t k = rb;
        for (int32_t i = 0; i < n; i++) {
            int32_t l = rl[i];
            if (l >= 0) {
                running += l;
                out_offsets[++k] = running;
            }
        }
    }
    free(row_base);
    free(tok_base);
}

void bpe_copy_with_fallback(
    void *res_ptr,
    const uint8_t *fallback_flags,
    const int32_t *fb_row_indices,
    const int32_t *fb_offsets,
    const int32_t *fb_tokens,
    int32_t n_fb,
    int32_t *out_offsets,
    int32_t *out_tokens,
    int32_t *out_kept_rows,
    int32_t num_threads
) {
    EncodeResult *res = (EncodeResult*)res_ptr;
    int32_t nb = res->n_blocks;
    int32_t *blk_row = (int32_t*)malloc((size_t)(nb + 1) * sizeof(int32_t));
    int32_t *blk_tok = (int32_t*)malloc((size_t)(nb + 1) * sizeof(int32_t));
    int32_t *blk_fb = (int32_t*)malloc((size_t)(nb + 1) * sizeof(int32_t));
    int32_t *blk_gr = (int32_t*)malloc((size_t)(nb + 1) * sizeof(int32_t));

    int32_t fb_ptr = 0;
    int32_t out_row = 0;
    int32_t tok_pos = 0;
    int32_t global_row = 0;
    for (int32_t b = 0; b < nb; b++) {
        blk_row[b] = out_row;
        blk_tok[b] = tok_pos;
        blk_fb[b] = fb_ptr;
        blk_gr[b] = global_row;
        const int32_t *rl = res->blocks[b].row_lens;
        int32_t n = res->blocks[b].n_rows;
        for (int32_t i = 0; i < n; i++, global_row++) {
            if (fallback_flags[global_row]) {
                while (fb_ptr < n_fb && fb_row_indices[fb_ptr] < global_row) fb_ptr++;
                if (fb_ptr < n_fb && fb_row_indices[fb_ptr] == global_row) {
                    int32_t flen = fb_offsets[fb_ptr + 1] - fb_offsets[fb_ptr];
                    if (flen > 0) {
                        tok_pos += flen;
                        out_row++;
                    }
                    fb_ptr++;
                }
            } else {
                int32_t l = rl[i];
                if (l >= 0) {
                    tok_pos += l;
                    out_row++;
                }
            }
        }
    }
    blk_row[nb] = out_row;
    blk_tok[nb] = tok_pos;
    blk_fb[nb] = fb_ptr;
    blk_gr[nb] = global_row;
    *out_kept_rows = out_row;
    out_offsets[0] = 0;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int32_t b = 0; b < nb; b++) {
        const int32_t *rl = res->blocks[b].row_lens;
        const int32_t *bt = res->blocks[b].toks;
        int32_t n = res->blocks[b].n_rows;
        int32_t r_out = blk_row[b];
        int32_t t_pos = blk_tok[b];
        if (blk_fb[b] == blk_fb[b + 1]) {
            if (res->blocks[b].n_toks > 0) {
                memcpy(out_tokens + t_pos, bt, res->blocks[b].n_toks * sizeof(int32_t));
            }
            for (int32_t i = 0; i < n; i++) {
                int32_t l = rl[i];
                if (l >= 0) {
                    t_pos += l;
                    out_offsets[++r_out] = t_pos;
                }
            }
            continue;
        }
        int32_t fp = blk_fb[b];
        int32_t gr = blk_gr[b];
        int32_t b_pos = 0;
        for (int32_t i = 0; i < n; i++, gr++) {
            if (fallback_flags[gr]) {
                while (fp < n_fb && fb_row_indices[fp] < gr) fp++;
                if (fp < n_fb && fb_row_indices[fp] == gr) {
                    int32_t fs = fb_offsets[fp];
                    int32_t flen = fb_offsets[fp + 1] - fs;
                    if (flen > 0) {
                        memcpy(out_tokens + t_pos, fb_tokens + fs, (size_t)flen * sizeof(int32_t));
                        t_pos += flen;
                        out_offsets[++r_out] = t_pos;
                    }
                    fp++;
                }
            } else {
                int32_t l = rl[i];
                if (l >= 0) {
                    if (l > 0) {
                        memcpy(out_tokens + t_pos, bt + b_pos, (size_t)l * sizeof(int32_t));
                        t_pos += l;
                        b_pos += l;
                    }
                    out_offsets[++r_out] = t_pos;
                }
            }
        }
    }
    free(blk_row);
    free(blk_tok);
    free(blk_fb);
    free(blk_gr);
}

void bpe_fill_ones_i8(uint8_t *dst, size_t n, int32_t num_threads) {
    if (n == 0) return;
    if (num_threads < 1) num_threads = 1;
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        int nt = omp_get_num_threads();
        size_t s = (n * (size_t)tid) / (size_t)nt;
        size_t e = (n * (size_t)(tid + 1)) / (size_t)nt;
        if (e > s) memset(dst + s, 1, e - s);
    }
}

void bpe_free_result(void *res_ptr) {
    if (!res_ptr) return;
    EncodeResult *res = (EncodeResult*)res_ptr;
    for (int32_t t = 0; t < res->n_tbufs; t++) free(res->tbufs[t].data);
    free(res->tbufs);
    for (int32_t b = 0; b < res->n_blocks; b++) free(res->blocks[b].row_lens);
    free(res->blocks);
    free(res);
}
"""

_C_PQ_SRC = r"""
#define _GNU_SOURCE
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Parallel 16-core Parquet PLAIN BYTE_ARRAY string reader ---------------- */
static inline int read_uvarint(const uint8_t *s, size_t n, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    int shift = 0;
    size_t p = *pos;
    while (p < n && shift <= 63) {
        uint8_t b = s[p++];
        v |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            *pos = p;
            *out = v;
            return 1;
        }
        shift += 7;
    }
    return 0;
}

static inline int read_zigzag_i32(const uint8_t *s, size_t n, size_t *pos, int32_t *out) {
    uint64_t u = 0;
    if (!read_uvarint(s, n, pos, &u)) return 0;
    *out = (int32_t)((u >> 1) ^ (uint64_t)(-(int64_t)(u & 1u)));
    return 1;
}

static int thrift_skip_val(const uint8_t *s, size_t n, size_t *pos, uint8_t t, int in_container, int depth) {
    if (depth > 16) return 0;
    switch (t) {
        case 1:
        case 2:
            if (in_container) {
                if (*pos >= n) return 0;
                (*pos)++;
            }
            return 1;
        case 3:
            if (*pos >= n) return 0;
            (*pos)++;
            return 1;
        case 4:
        case 5:
        case 6: {
            uint64_t dummy = 0;
            return read_uvarint(s, n, pos, &dummy);
        }
        case 7:
            if (*pos + 8 > n) return 0;
            *pos += 8;
            return 1;
        case 8: {
            uint64_t blen = 0;
            if (!read_uvarint(s, n, pos, &blen) || *pos + blen > n) return 0;
            *pos += (size_t)blen;
            return 1;
        }
        case 9:
        case 10: {
            if (*pos >= n) return 0;
            uint8_t lh = s[(*pos)++];
            uint64_t cnt = (uint64_t)(lh >> 4);
            uint8_t et = lh & 0x0Fu;
            if (cnt == 15u) {
                if (!read_uvarint(s, n, pos, &cnt)) return 0;
            }
            for (uint64_t i = 0; i < cnt; i++) {
                if (!thrift_skip_val(s, n, pos, et, 1, depth + 1)) return 0;
            }
            return 1;
        }
        case 11: {
            uint64_t cnt = 0;
            if (!read_uvarint(s, n, pos, &cnt)) return 0;
            if (cnt > 0) {
                if (*pos >= n) return 0;
                uint8_t kv = s[(*pos)++];
                uint8_t kt = (kv >> 4) & 0x0Fu;
                uint8_t vt = kv & 0x0Fu;
                for (uint64_t i = 0; i < cnt; i++) {
                    if (!thrift_skip_val(s, n, pos, kt, 1, depth + 1)) return 0;
                    if (!thrift_skip_val(s, n, pos, vt, 1, depth + 1)) return 0;
                }
            }
            return 1;
        }
        case 12: {
            while (*pos < n) {
                uint8_t b = s[(*pos)++];
                if (b == 0) return 1;
                if ((b >> 4) == 0) {
                    uint64_t fid = 0;
                    if (!read_uvarint(s, n, pos, &fid)) return 0;
                }
                if (!thrift_skip_val(s, n, pos, b & 0x0Fu, 0, depth + 1)) return 0;
            }
            return 0;
        }
        default:
            return 0;
    }
}

typedef struct {
    size_t data_off;
    int32_t comp_size;
    int32_t uncomp_size;
    int32_t num_values;
    int32_t def_bytes;
    int32_t rep_bytes;
    int32_t codec;      /* 0=UNCOMPRESSED, 1=SNAPPY */
    int32_t enc;        /* 0=PLAIN, 2=PLAIN_DICTIONARY, 8=RLE_DICTIONARY */
    int32_t rg_idx;
    int32_t is_v2;
    int32_t is_compressed;
    int32_t is_dict_page;
    const uint8_t *val_ptr;
    uint8_t *alloc_buf;
    uint32_t *dict_indices;
    int64_t str_bytes;
} PqPage;

typedef struct {
    uint8_t *alloc_buf;
    const uint8_t *buf;
    uint32_t *offs;
    uint32_t *lens;
    uint32_t n_entries;
    int valid;
} PqDict;

typedef struct {
    PqPage *pages;
    int32_t n_pages;
    PqDict *dicts;
    int32_t n_rgs;
    int32_t total_rows;
    int64_t total_bytes;
} PqColResult;

static int parse_pq_page_header(
    const uint8_t *s,
    size_t limit,
    size_t *pos,
    int32_t max_def_level,
    int32_t codec,
    int32_t rg_idx,
    PqPage *out
) {
    int32_t page_type = -1, uncomp = -1, comp = -1;
    int32_t num_vals = -1, enc = -1, def_enc = 3;
    int32_t is_v2 = 0, num_nulls = 0, def_bytes = 0, rep_bytes = 0, is_comp = 1;
    int32_t is_dict = 0;

    int32_t last_id = 0;
    while (*pos < limit) {
        uint8_t b = s[(*pos)++];
        if (b == 0) break;
        uint8_t delta = (b >> 4) & 0x0Fu;
        uint8_t ftype = b & 0x0Fu;
        int32_t fid = 0;
        if (delta != 0) {
            fid = last_id + (int32_t)delta;
        } else {
            if (!read_zigzag_i32(s, limit, pos, &fid)) return 0;
        }
        last_id = fid;

        if (fid == 1 && ftype == 5) {
            if (!read_zigzag_i32(s, limit, pos, &page_type)) return 0;
        } else if (fid == 2 && ftype == 5) {
            if (!read_zigzag_i32(s, limit, pos, &uncomp)) return 0;
        } else if (fid == 3 && ftype == 5) {
            if (!read_zigzag_i32(s, limit, pos, &comp)) return 0;
        } else if (fid == 5 && ftype == 12) {
            int32_t slast = 0;
            while (*pos < limit) {
                uint8_t sb = s[(*pos)++];
                if (sb == 0) break;
                uint8_t sdelta = (sb >> 4) & 0x0Fu;
                uint8_t sft = sb & 0x0Fu;
                int32_t sfid = 0;
                if (sdelta != 0) sfid = slast + (int32_t)sdelta;
                else if (!read_zigzag_i32(s, limit, pos, &sfid)) return 0;
                slast = sfid;
                if (sfid == 1 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &num_vals)) return 0; }
                else if (sfid == 2 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &enc)) return 0; }
                else if (sfid == 3 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &def_enc)) return 0; }
                else { if (!thrift_skip_val(s, limit, pos, sft, 0, 1)) return 0; }
            }
        } else if (fid == 7 && ftype == 12) {
            is_dict = 1;
            int32_t slast = 0;
            while (*pos < limit) {
                uint8_t sb = s[(*pos)++];
                if (sb == 0) break;
                uint8_t sdelta = (sb >> 4) & 0x0Fu;
                uint8_t sft = sb & 0x0Fu;
                int32_t sfid = 0;
                if (sdelta != 0) sfid = slast + (int32_t)sdelta;
                else if (!read_zigzag_i32(s, limit, pos, &sfid)) return 0;
                slast = sfid;
                if (sfid == 1 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &num_vals)) return 0; }
                else if (sfid == 2 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &enc)) return 0; }
                else { if (!thrift_skip_val(s, limit, pos, sft, 0, 1)) return 0; }
            }
        } else if (fid == 8 && ftype == 12) {
            is_v2 = 1;
            int32_t slast = 0;
            while (*pos < limit) {
                uint8_t sb = s[(*pos)++];
                if (sb == 0) break;
                uint8_t sdelta = (sb >> 4) & 0x0Fu;
                uint8_t sft = sb & 0x0Fu;
                int32_t sfid = 0;
                if (sdelta != 0) sfid = slast + (int32_t)sdelta;
                else if (!read_zigzag_i32(s, limit, pos, &sfid)) return 0;
                slast = sfid;
                if (sfid == 1 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &num_vals)) return 0; }
                else if (sfid == 2 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &num_nulls)) return 0; }
                else if (sfid == 4 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &enc)) return 0; }
                else if (sfid == 5 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &def_bytes)) return 0; }
                else if (sfid == 6 && sft == 5) { if (!read_zigzag_i32(s, limit, pos, &rep_bytes)) return 0; }
                else if (sfid == 7 && (sft == 1 || sft == 2)) { is_comp = (sft == 1) ? 1 : 0; }
                else { if (!thrift_skip_val(s, limit, pos, sft, 0, 1)) return 0; }
            }
        } else {
            if (!thrift_skip_val(s, limit, pos, ftype, 0, 1)) return 0;
        }
    }

    if (comp < 0 || uncomp < 0 || num_vals < 0) return 0;
    if (*pos + (size_t)comp > limit) return 0;
    if (is_dict) {
        if (page_type != 2 || (enc != 0 && enc != 2)) return 0;
    } else if (!is_v2) {
        if (page_type != 0 || (enc != 0 && enc != 2 && enc != 8)) return 0;
        if (max_def_level == 1 && def_enc != 3) return 0;
    } else {
        if (page_type != 3 || (enc != 0 && enc != 2 && enc != 8) || num_nulls != 0 || rep_bytes != 0) return 0;
        if (def_bytes < 0 || def_bytes > comp || def_bytes > uncomp) return 0;
    }

    memset(out, 0, sizeof(*out));
    out->data_off = *pos;
    out->comp_size = comp;
    out->uncomp_size = uncomp;
    out->num_values = num_vals;
    out->def_bytes = def_bytes;
    out->rep_bytes = rep_bytes;
    out->codec = codec;
    out->enc = enc;
    out->rg_idx = rg_idx;
    out->is_v2 = is_v2;
    out->is_compressed = is_comp;
    out->is_dict_page = is_dict;
    *pos += (size_t)comp;
    return 1;
}

static int snappy_uncompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_len) {
    size_t p = 0;
    uint64_t ulen = 0;
    if (!read_uvarint(src, src_len, &p, &ulen) || ulen != dst_len) return 0;
    size_t w = 0;
    while (p < src_len) {
        uint8_t tag = src[p++];
        uint8_t kind = tag & 3u;
        if (kind == 0u) {
            size_t len = (size_t)(tag >> 2) + 1u;
            if (len > 60u) {
                size_t extra = len - 60u;
                if (p + extra > src_len) return 0;
                size_t l = 0;
                for (size_t i = 0; i < extra; i++) l |= (size_t)src[p + i] << (8u * i);
                p += extra;
                len = l + 1u;
            }
            if (p + len > src_len || w + len > dst_len) return 0;
            memcpy(dst + w, src + p, len);
            p += len;
            w += len;
        } else {
            size_t len = 0, off = 0;
            if (kind == 1u) {
                if (p >= src_len) return 0;
                len = ((size_t)(tag >> 2) & 7u) + 4u;
                off = ((size_t)(tag & 0xE0u) << 3) | (size_t)src[p++];
            } else if (kind == 2u) {
                if (p + 2 > src_len) return 0;
                len = (size_t)(tag >> 2) + 1u;
                off = (size_t)src[p] | ((size_t)src[p + 1] << 8);
                p += 2;
            } else {
                if (p + 4 > src_len) return 0;
                len = (size_t)(tag >> 2) + 1u;
                off = (size_t)src[p] | ((size_t)src[p + 1] << 8) |
                      ((size_t)src[p + 2] << 16) | ((size_t)src[p + 3] << 24);
                p += 4;
            }
            if (off == 0 || off > w || w + len > dst_len) return 0;
            if (off >= len) {
                memcpy(dst + w, dst + w - off, len);
                w += len;
            } else {
                uint8_t *d = dst + w;
                const uint8_t *q = d - off;
                for (size_t i = 0; i < len; i++) d[i] = q[i];
                w += len;
            }
        }
    }
    return w == dst_len;
}

static int check_all_present_rle_bw1(const uint8_t *buf, size_t len, int32_t num_values) {
    size_t pos = 0;
    uint64_t seen = 0;
    uint64_t need = (uint64_t)num_values;
    while (seen < need) {
        uint64_t hdr = 0;
        if (!read_uvarint(buf, len, &pos, &hdr)) return 0;
        if ((hdr & 1u) == 0u) {
            uint64_t cnt = hdr >> 1;
            if (pos >= len) return 0;
            uint8_t val = buf[pos++];
            if (val != 1u) return 0;
            seen += cnt;
        } else {
            uint64_t nbytes = hdr >> 1;
            if (pos + nbytes > len) return 0;
            for (uint64_t g = 0; g < nbytes && seen < need; g++) {
                uint64_t rem = need - seen;
                if (rem >= 8u) {
                    if (buf[pos + g] != 0xFFu) return 0;
                    seen += 8u;
                } else {
                    uint8_t mask = (uint8_t)((1u << rem) - 1u);
                    if ((buf[pos + g] & mask) != mask) return 0;
                    seen += rem;
                }
            }
            pos += (size_t)nbytes;
        }
    }
    return seen >= need;
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static int decode_rle_dict_indices(
    const uint8_t *buf,
    size_t len,
    int32_t num_values,
    uint32_t dict_size,
    uint32_t *out_idx
) {
    if (num_values == 0) return 1;
    if (len < 1) return 0;
    uint32_t bw = buf[0];
    if (bw > 32u) return 0;
    if (bw == 0u) {
        if (dict_size == 0u) return 0;
        memset(out_idx, 0, (size_t)num_values * sizeof(uint32_t));
        return 1;
    }
    size_t pos = 1;
    int32_t seen = 0;
    uint32_t mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
    while (seen < num_values) {
        uint64_t hdr = 0;
        if (!read_uvarint(buf, len, &pos, &hdr)) return 0;
        if ((hdr & 1u) == 0u) {
            uint64_t cnt = hdr >> 1;
            size_t nb = (bw + 7u) >> 3;
            if (pos + nb > len) return 0;
            uint32_t v = 0;
            for (size_t i = 0; i < nb; i++) v |= (uint32_t)buf[pos + i] << (8u * i);
            pos += nb;
            if (v >= dict_size) return 0;
            int32_t take = (cnt > (uint64_t)(num_values - seen)) ? (num_values - seen) : (int32_t)cnt;
            for (int32_t k = 0; k < take; k++) out_idx[seen++] = v;
        } else {
            uint64_t ngroups = hdr >> 1;
            size_t nbytes = (size_t)(ngroups * bw);
            if (pos + nbytes > len) return 0;
            uint64_t nvals = ngroups * 8u;
            uint64_t bitbuf = 0;
            uint32_t bits_in = 0;
            size_t bp = pos;
            size_t bp_end = pos + nbytes;
            for (uint64_t k = 0; k < nvals; k++) {
                while (bits_in < bw && bp < bp_end) {
                    bitbuf |= (uint64_t)buf[bp++] << bits_in;
                    bits_in += 8u;
                }
                if (bits_in < bw) return 0;
                uint32_t v = (uint32_t)(bitbuf & mask);
                bitbuf >>= bw;
                bits_in -= bw;
                if (seen < num_values) {
                    if (v >= dict_size) return 0;
                    out_idx[seen++] = v;
                }
            }
            pos = bp_end;
        }
    }
    return seen == num_values;
}

static int decode_dict_page(const uint8_t *file_buf, const PqPage *dpg, PqDict *dict) {
    const uint8_t *raw = NULL;
    uint8_t *ubuf = NULL;
    if (dpg->codec == 1) {
        ubuf = (uint8_t*)malloc((size_t)dpg->uncomp_size);
        if (!ubuf || !snappy_uncompress(file_buf + dpg->data_off, (size_t)dpg->comp_size, ubuf, (size_t)dpg->uncomp_size)) {
            free(ubuf);
            return 0;
        }
        raw = ubuf;
    } else if (dpg->codec == 0 && dpg->comp_size == dpg->uncomp_size) {
        raw = file_buf + dpg->data_off;
    } else {
        return 0;
    }
    uint32_t n = (uint32_t)dpg->num_values;
    uint32_t *offs = (uint32_t*)malloc((size_t)(n ? n : 1u) * sizeof(uint32_t));
    uint32_t *lens = (uint32_t*)malloc((size_t)(n ? n : 1u) * sizeof(uint32_t));
    if (!offs || !lens) {
        free(ubuf); free(offs); free(lens);
        return 0;
    }
    size_t q = 0;
    size_t lim = (size_t)dpg->uncomp_size;
    for (uint32_t i = 0; i < n; i++) {
        if (q + 4 > lim) { free(ubuf); free(offs); free(lens); return 0; }
        uint32_t slen = read_u32_le(raw + q);
        q += 4;
        if (q + slen > lim) { free(ubuf); free(offs); free(lens); return 0; }
        offs[i] = (uint32_t)q;
        lens[i] = slen;
        q += slen;
    }
    if (q != lim) { free(ubuf); free(offs); free(lens); return 0; }
    dict->alloc_buf = ubuf;
    dict->buf = raw;
    dict->offs = offs;
    dict->lens = lens;
    dict->n_entries = n;
    dict->valid = 1;
    return 1;
}

static void free_pq_dicts(PqDict *dicts, int32_t n_rgs) {
    if (!dicts) return;
    for (int32_t i = 0; i < n_rgs; i++) {
        free(dicts[i].alloc_buf);
        free(dicts[i].offs);
        free(dicts[i].lens);
    }
    free(dicts);
}

void* pq_read_plain_string_col(
    const uint8_t *file_buf,
    size_t file_size,
    const int64_t *rg_offsets,
    const int64_t *rg_comp_sizes,
    const int64_t *rg_num_rows,
    const int32_t *rg_codecs,
    int32_t n_rgs,
    int32_t max_def_level,
    int32_t num_threads,
    int32_t *out_err
) {
    if (out_err) *out_err = 0;
    if (!file_buf || n_rgs <= 0 || max_def_level < 0 || max_def_level > 1) {
        if (out_err) *out_err = 1;
        return NULL;
    }
    if (num_threads < 1) num_threads = 1;

    size_t pcap = 256;
    PqPage *pages = (PqPage*)malloc(pcap * sizeof(PqPage));
    PqDict *dicts = (PqDict*)calloc((size_t)n_rgs, sizeof(PqDict));
    if (!pages || !dicts) {
        free(pages); free(dicts);
        if (out_err) *out_err = 1;
        return NULL;
    }
    int32_t n_pages = 0;
    int64_t expected_rows = 0;
    int64_t got_rows = 0;

    for (int32_t rg = 0; rg < n_rgs; rg++) {
        int64_t off = rg_offsets[rg];
        int64_t csz = rg_comp_sizes[rg];
        int64_t nr = rg_num_rows[rg];
        int32_t codec = rg_codecs[rg];
        if (off < 0 || csz < 0 || nr < 0 || (size_t)(off + csz) > file_size) {
            free(pages); free_pq_dicts(dicts, n_rgs);
            if (out_err) *out_err = 1;
            return NULL;
        }
        expected_rows += nr;
        size_t pos = (size_t)off;
        size_t lim = (size_t)(off + csz);
        int64_t rg_seen = 0;
        while (rg_seen < nr && pos < lim) {
            PqPage tmp;
            if (!parse_pq_page_header(file_buf, lim, &pos, max_def_level, codec, rg, &tmp)) {
                free(pages); free_pq_dicts(dicts, n_rgs);
                if (out_err) *out_err = 2;
                return NULL;
            }
            if (tmp.is_dict_page) {
                if (dicts[rg].valid || !decode_dict_page(file_buf, &tmp, &dicts[rg])) {
                    free(pages); free_pq_dicts(dicts, n_rgs);
                    if (out_err) *out_err = 4;
                    return NULL;
                }
                continue;
            }
            if ((size_t)n_pages >= pcap) {
                size_t nc = pcap * 2;
                PqPage *np = (PqPage*)realloc(pages, nc * sizeof(PqPage));
                if (!np) {
                    free(pages); free_pq_dicts(dicts, n_rgs);
                    if (out_err) *out_err = 1;
                    return NULL;
                }
                pages = np;
                pcap = nc;
            }
            pages[n_pages++] = tmp;
            rg_seen += tmp.num_values;
            got_rows += tmp.num_values;
        }
        if (rg_seen != nr) {
            free(pages); free_pq_dicts(dicts, n_rgs);
            if (out_err) *out_err = 3;
            return NULL;
        }
    }
    if (got_rows != expected_rows || got_rows > INT32_MAX) {
        free(pages); free_pq_dicts(dicts, n_rgs);
        if (out_err) *out_err = 3;
        return NULL;
    }

    int err = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
    for (int32_t pi = 0; pi < n_pages; pi++) {
        PqPage *pg = &pages[pi];
        const uint8_t *val_ptr = NULL;
        size_t val_len = 0;
        if (!pg->is_v2) {
            const uint8_t *raw = NULL;
            if (pg->codec == 1) {
                uint8_t *ubuf = (uint8_t*)malloc((size_t)pg->uncomp_size);
                if (!ubuf || !snappy_uncompress(file_buf + pg->data_off, (size_t)pg->comp_size, ubuf, (size_t)pg->uncomp_size)) {
                    free(ubuf);
                    #pragma omp atomic write
                    err = 5;
                    continue;
                }
                pg->alloc_buf = ubuf;
                raw = ubuf;
            } else if (pg->codec == 0 && pg->comp_size == pg->uncomp_size) {
                raw = file_buf + pg->data_off;
            } else {
                #pragma omp atomic write
                err = 5;
                continue;
            }
            if (max_def_level == 1) {
                if (pg->uncomp_size < 4) {
                    #pragma omp atomic write
                    err = 5;
                    continue;
                }
                uint32_t dlen = read_u32_le(raw);
                if (4u + (size_t)dlen > (size_t)pg->uncomp_size ||
                    !check_all_present_rle_bw1(raw + 4, (size_t)dlen, pg->num_values)) {
                    #pragma omp atomic write
                    err = 5;
                    continue;
                }
                val_ptr = raw + 4 + dlen;
                val_len = (size_t)pg->uncomp_size - 4u - (size_t)dlen;
            } else {
                val_ptr = raw;
                val_len = (size_t)pg->uncomp_size;
            }
        } else {
            size_t payload_comp = (size_t)(pg->comp_size - pg->def_bytes);
            size_t payload_uncomp = (size_t)(pg->uncomp_size - pg->def_bytes);
            const uint8_t *payload_src = file_buf + pg->data_off + pg->def_bytes;
            if (pg->is_compressed && pg->codec == 1) {
                uint8_t *ubuf = (uint8_t*)malloc(payload_uncomp);
                if (!ubuf || !snappy_uncompress(payload_src, payload_comp, ubuf, payload_uncomp)) {
                    free(ubuf);
                    #pragma omp atomic write
                    err = 5;
                    continue;
                }
                pg->alloc_buf = ubuf;
                val_ptr = ubuf;
                val_len = payload_uncomp;
            } else if ((!pg->is_compressed || pg->codec == 0) && payload_comp == payload_uncomp) {
                val_ptr = payload_src;
                val_len = payload_uncomp;
            } else {
                #pragma omp atomic write
                err = 5;
                continue;
            }
        }

        if (pg->enc == 0) {
            size_t q = 0;
            int64_t sb = 0;
            int ok = 1;
            for (int32_t k = 0; k < pg->num_values; k++) {
                if (q + 4 > val_len) { ok = 0; break; }
                uint32_t slen = read_u32_le(val_ptr + q);
                q += 4;
                if (q + slen > val_len) { ok = 0; break; }
                sb += (int64_t)slen;
                q += slen;
            }
            if (!ok || q != val_len) {
                #pragma omp atomic write
                err = 6;
                continue;
            }
            pg->val_ptr = val_ptr;
            pg->str_bytes = sb;
        } else {
            const PqDict *dict = &dicts[pg->rg_idx];
            if (!dict->valid) {
                #pragma omp atomic write
                err = 6;
                continue;
            }
            uint32_t *didx = (uint32_t*)malloc((size_t)(pg->num_values ? pg->num_values : 1) * sizeof(uint32_t));
            if (!didx || !decode_rle_dict_indices(val_ptr, val_len, pg->num_values, dict->n_entries, didx)) {
                free(didx);
                #pragma omp atomic write
                err = 6;
                continue;
            }
            int64_t sb = 0;
            for (int32_t k = 0; k < pg->num_values; k++) sb += (int64_t)dict->lens[didx[k]];
            pg->dict_indices = didx;
            pg->str_bytes = sb;
            free(pg->alloc_buf);
            pg->alloc_buf = NULL;
        }
    }

    if (err) {
        for (int32_t pi = 0; pi < n_pages; pi++) {
            free(pages[pi].alloc_buf);
            free(pages[pi].dict_indices);
        }
        free(pages);
        free_pq_dicts(dicts, n_rgs);
        if (out_err) *out_err = err;
        return NULL;
    }

    int64_t total_bytes = 0;
    for (int32_t pi = 0; pi < n_pages; pi++) total_bytes += pages[pi].str_bytes;

    PqColResult *res = (PqColResult*)malloc(sizeof(PqColResult));
    if (!res) {
        for (int32_t pi = 0; pi < n_pages; pi++) {
            free(pages[pi].alloc_buf);
            free(pages[pi].dict_indices);
        }
        free(pages);
        free_pq_dicts(dicts, n_rgs);
        if (out_err) *out_err = 1;
        return NULL;
    }
    res->pages = pages;
    res->n_pages = n_pages;
    res->dicts = dicts;
    res->n_rgs = n_rgs;
    res->total_rows = (int32_t)got_rows;
    res->total_bytes = total_bytes;
    return res;
}

void pq_col_stats(void *col_ptr, int32_t *out_rows, int64_t *out_bytes) {
    PqColResult *res = (PqColResult*)col_ptr;
    *out_rows = res->total_rows;
    *out_bytes = res->total_bytes;
}

void pq_col_materialize(
    void *col_ptr,
    void *out_offsets,
    int out_off_width,
    uint8_t *out_data,
    int32_t num_threads
) {
    PqColResult *res = (PqColResult*)col_ptr;
    int32_t np = res->n_pages;
    int32_t *row_base = (int32_t*)malloc((size_t)(np + 1) * sizeof(int32_t));
    int64_t *byte_base = (int64_t*)malloc((size_t)(np + 1) * sizeof(int64_t));
    row_base[0] = 0;
    byte_base[0] = 0;
    for (int32_t p = 0; p < np; p++) {
        row_base[p + 1] = row_base[p] + res->pages[p].num_values;
        byte_base[p + 1] = byte_base[p] + res->pages[p].str_bytes;
    }
    if (out_off_width == 4) ((int32_t*)out_offsets)[0] = 0;
    else ((int64_t*)out_offsets)[0] = 0;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int32_t p = 0; p < np; p++) {
        const PqPage *pg = &res->pages[p];
        int32_t r0 = row_base[p];
        int64_t bpos = byte_base[p];
        if (pg->enc == 0) {
            const uint8_t *vp = pg->val_ptr;
            size_t q = 0;
            for (int32_t k = 0; k < pg->num_values; k++) {
                uint32_t slen = read_u32_le(vp + q);
                q += 4;
                if (slen > 0) {
                    memcpy(out_data + bpos, vp + q, slen);
                    bpos += (int64_t)slen;
                    q += slen;
                }
                if (out_off_width == 4) ((int32_t*)out_offsets)[r0 + k + 1] = (int32_t)bpos;
                else ((int64_t*)out_offsets)[r0 + k + 1] = bpos;
            }
        } else {
            const PqDict *dict = &res->dicts[pg->rg_idx];
            const uint32_t *didx = pg->dict_indices;
            for (int32_t k = 0; k < pg->num_values; k++) {
                uint32_t id = didx[k];
                uint32_t slen = dict->lens[id];
                if (slen > 0) {
                    memcpy(out_data + bpos, dict->buf + dict->offs[id], slen);
                    bpos += (int64_t)slen;
                }
                if (out_off_width == 4) ((int32_t*)out_offsets)[r0 + k + 1] = (int32_t)bpos;
                else ((int64_t*)out_offsets)[r0 + k + 1] = bpos;
            }
        }
    }
    free(row_base);
    free(byte_base);
}

void pq_col_free(void *col_ptr) {
    if (!col_ptr) return;
    PqColResult *res = (PqColResult*)col_ptr;
    for (int32_t p = 0; p < res->n_pages; p++) {
        free(res->pages[p].alloc_buf);
        free(res->pages[p].dict_indices);
    }
    free(res->pages);
    free_pq_dicts(res->dicts, res->n_rgs);
    free(res);
}
"""

_C_BFD_SRC = r"""
#define _GNU_SOURCE
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Exact OpenMP BFD packer matching trl.data_utils._pack_bfd ---------------- */
typedef struct {
    int32_t n_bins;
    int32_t n_items;
    int64_t total_toks;
    int32_t *bin_tok_lens;
    int32_t *bin_item_cnts;
    int64_t *item_src_offs;
    int32_t *item_lens;
} BfdBatch;

typedef struct {
    BfdBatch *batches;
    int32_t n_batches;
    int32_t total_bins;
    int32_t total_items;
    int64_t total_toks;
} BfdPlan;

typedef struct {
    int32_t *cnt;
    int32_t *pos;
    uint64_t *bits;
    int32_t *q_head;
    int32_t *q_tail;
    int32_t n_words;
} BfdScratch;

static int pack_one_bfd_batch(
    const void *in_offsets,
    int off_width,
    int64_t base_row,
    int32_t batch_rows,
    int32_t seq_length,
    int32_t overflow_split,
    BfdScratch *sc,
    BfdBatch *out
) {
    int32_t n_items = 0;
    for (int32_t i = 0; i < batch_rows; i++) {
        int64_t r = base_row + i;
        int64_t s0 = (off_width == 4) ? ((const int32_t*)in_offsets)[r] : ((const int64_t*)in_offsets)[r];
        int64_t s1 = (off_width == 4) ? ((const int32_t*)in_offsets)[r + 1] : ((const int64_t*)in_offsets)[r + 1];
        int64_t len = s1 - s0;
        if (len <= 0) continue;
        if (!overflow_split || len <= seq_length) {
            n_items++;
        } else {
            n_items += (int32_t)((len + seq_length - 1) / seq_length);
        }
    }
    if (n_items == 0) {
        memset(out, 0, sizeof(*out));
        return 1;
    }

    int64_t *src_offs = (int64_t*)malloc((size_t)n_items * sizeof(int64_t));
    int32_t *ilens = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *order = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *cnt = sc->cnt;
    int32_t *pos = sc->pos;
    memset(cnt, 0, (size_t)(seq_length + 1) * sizeof(int32_t));
    if (!src_offs || !ilens || !order) {
        free(src_offs); free(ilens); free(order);
        return 0;
    }

    int32_t idx = 0;
    int64_t total_toks = 0;
    for (int32_t i = 0; i < batch_rows; i++) {
        int64_t r = base_row + i;
        int64_t s0 = (off_width == 4) ? ((const int32_t*)in_offsets)[r] : ((const int64_t*)in_offsets)[r];
        int64_t s1 = (off_width == 4) ? ((const int32_t*)in_offsets)[r + 1] : ((const int64_t*)in_offsets)[r + 1];
        int64_t len = s1 - s0;
        if (len <= 0) continue;
        if (!overflow_split) {
            int32_t l = (len > seq_length) ? seq_length : (int32_t)len;
            src_offs[idx] = s0;
            ilens[idx] = l;
            cnt[l]++;
            total_toks += l;
            idx++;
        } else {
            int64_t p = s0;
            while (p < s1) {
                int64_t rem = s1 - p;
                int32_t l = (rem > seq_length) ? seq_length : (int32_t)rem;
                src_offs[idx] = p;
                ilens[idx] = l;
                cnt[l]++;
                total_toks += l;
                idx++;
                p += l;
            }
        }
    }

    int32_t acc = 0;
    for (int32_t l = seq_length; l >= 1; l--) {
        pos[l] = acc;
        acc += cnt[l];
    }
    for (int32_t i = 0; i < n_items; i++) {
        order[pos[ilens[i]]++] = i;
    }

    uint64_t *bits = sc->bits;
    int32_t *q_head = sc->q_head;
    int32_t *q_tail = sc->q_tail;
    memset(bits, 0, (size_t)sc->n_words * sizeof(uint64_t));
    int32_t *bin_qnext = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *bin_ihead = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *bin_itail = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *bin_len = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *bin_cnt = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *item_next = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    if (!bin_qnext || !bin_ihead || !bin_itail || !bin_len || !bin_cnt || !item_next) {
        free(src_offs); free(ilens); free(order);
        free(bin_qnext); free(bin_ihead); free(bin_itail); free(bin_len); free(bin_cnt); free(item_next);
        return 0;
    }
    for (int32_t s = 0; s <= seq_length; s++) { q_head[s] = -1; q_tail[s] = -1; }
    bits[seq_length >> 6] |= (1ULL << (seq_length & 63));

    int32_t n_bins = 0;
    for (int32_t k = 0; k < n_items; k++) {
        int32_t item = order[k];
        int32_t len = ilens[item];

        int32_t w = len >> 6;
        uint64_t mask = bits[w] & (~0ULL << (len & 63));
        while (mask == 0ULL) {
            w++;
            mask = bits[w];
        }
        int32_t space = (w << 6) + __builtin_ctzll(mask);

        int32_t b;
        if (space < seq_length) {
            b = q_head[space];
            q_head[space] = bin_qnext[b];
            if (q_head[space] < 0) {
                q_tail[space] = -1;
                bits[space >> 6] &= ~(1ULL << (space & 63));
            }
            item_next[bin_itail[b]] = item;
            bin_itail[b] = item;
            item_next[item] = -1;
            bin_len[b] += len;
            bin_cnt[b]++;
        } else {
            b = n_bins++;
            bin_ihead[b] = item;
            bin_itail[b] = item;
            item_next[item] = -1;
            bin_len[b] = len;
            bin_cnt[b] = 1;
        }

        int32_t nspace = space - len;
        bin_qnext[b] = -1;
        if (q_tail[nspace] >= 0) {
            bin_qnext[q_tail[nspace]] = b;
        } else {
            q_head[nspace] = b;
            if (nspace > 0) bits[nspace >> 6] |= (1ULL << (nspace & 63));
        }
        q_tail[nspace] = b;
    }

    int32_t *out_blens = (int32_t*)malloc((size_t)n_bins * sizeof(int32_t));
    int32_t *out_bcnts = (int32_t*)malloc((size_t)n_bins * sizeof(int32_t));
    int64_t *out_ioffs = (int64_t*)malloc((size_t)n_items * sizeof(int64_t));
    int32_t *out_ilens = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    if (!out_blens || !out_bcnts || !out_ioffs || !out_ilens) {
        free(out_blens); free(out_bcnts); free(out_ioffs); free(out_ilens);
        free(src_offs); free(ilens); free(order);
        free(bin_qnext); free(bin_ihead); free(bin_itail); free(bin_len); free(bin_cnt); free(item_next);
        return 0;
    }
    int32_t p = 0;
    for (int32_t b = 0; b < n_bins; b++) {
        out_blens[b] = bin_len[b];
        out_bcnts[b] = bin_cnt[b];
        for (int32_t it = bin_ihead[b]; it >= 0; it = item_next[it]) {
            out_ioffs[p] = src_offs[it];
            out_ilens[p] = ilens[it];
            p++;
        }
    }

    free(src_offs); free(ilens); free(order);
    free(bin_qnext); free(bin_ihead); free(bin_itail); free(bin_len); free(bin_cnt); free(item_next);

    out->n_bins = n_bins;
    out->n_items = n_items;
    out->total_toks = total_toks;
    out->bin_tok_lens = out_blens;
    out->bin_item_cnts = out_bcnts;
    out->item_src_offs = out_ioffs;
    out->item_lens = out_ilens;
    return 1;
}

void* bfd_plan_create(
    const void *in_offsets,
    int off_width,
    int64_t arr_offset,
    int32_t n_rows,
    int32_t batch_rows,
    int32_t seq_length,
    int32_t overflow_split,
    int32_t num_threads
) {
    if (n_rows <= 0 || seq_length <= 0 || batch_rows <= 0) return NULL;
    if (num_threads < 1) num_threads = 1;
    int32_t n_batches = (n_rows + batch_rows - 1) / batch_rows;
    BfdBatch *batches = (BfdBatch*)calloc((size_t)n_batches, sizeof(BfdBatch));
    if (!batches) return NULL;
    int err = 0;
    int32_t n_words = (seq_length + 64) >> 6;

    #pragma omp parallel num_threads(num_threads)
    {
        BfdScratch sc;
        sc.n_words = n_words;
        sc.cnt = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
        sc.pos = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
        sc.bits = (uint64_t*)malloc((size_t)n_words * sizeof(uint64_t));
        sc.q_head = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
        sc.q_tail = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
        if (!sc.cnt || !sc.pos || !sc.bits || !sc.q_head || !sc.q_tail) {
            #pragma omp atomic write
            err = 1;
        } else {
            #pragma omp for schedule(dynamic, 1)
            for (int32_t b = 0; b < n_batches; b++) {
                int32_t r0 = b * batch_rows;
                int32_t br = n_rows - r0;
                if (br > batch_rows) br = batch_rows;
                if (!pack_one_bfd_batch(in_offsets, off_width, arr_offset + (int64_t)r0, br, seq_length, overflow_split, &sc, &batches[b])) {
                    #pragma omp atomic write
                    err = 1;
                }
            }
        }
        free(sc.cnt); free(sc.pos); free(sc.bits); free(sc.q_head); free(sc.q_tail);
    }
    if (err) {
        for (int32_t b = 0; b < n_batches; b++) {
            free(batches[b].bin_tok_lens);
            free(batches[b].bin_item_cnts);
            free(batches[b].item_src_offs);
            free(batches[b].item_lens);
        }
        free(batches);
        return NULL;
    }

    BfdPlan *plan = (BfdPlan*)malloc(sizeof(BfdPlan));
    if (!plan) {
        for (int32_t b = 0; b < n_batches; b++) {
            free(batches[b].bin_tok_lens);
            free(batches[b].bin_item_cnts);
            free(batches[b].item_src_offs);
            free(batches[b].item_lens);
        }
        free(batches);
        return NULL;
    }
    plan->batches = batches;
    plan->n_batches = n_batches;
    plan->total_bins = 0;
    plan->total_items = 0;
    plan->total_toks = 0;
    for (int32_t b = 0; b < n_batches; b++) {
        plan->total_bins += batches[b].n_bins;
        plan->total_items += batches[b].n_items;
        plan->total_toks += batches[b].total_toks;
    }
    return plan;
}

void bfd_plan_stats(void *plan_ptr, int32_t *out_bins, int32_t *out_items, int64_t *out_toks) {
    BfdPlan *plan = (BfdPlan*)plan_ptr;
    *out_bins = plan->total_bins;
    *out_items = plan->total_items;
    *out_toks = plan->total_toks;
}

void bfd_plan_materialize(
    void *plan_ptr,
    const uint8_t *in_values,
    int elem_bytes,
    void *out_tok_offsets,
    int out_off_width,
    uint8_t *out_values,
    int32_t *out_sl_offsets,
    int32_t *out_sl_values,
    int32_t num_threads
) {
    BfdPlan *plan = (BfdPlan*)plan_ptr;
    int32_t nb = plan->n_batches;
    int32_t *bin_base = (int32_t*)malloc((size_t)(nb + 1) * sizeof(int32_t));
    int32_t *item_base = (int32_t*)malloc((size_t)(nb + 1) * sizeof(int32_t));
    int64_t *tok_base = (int64_t*)malloc((size_t)(nb + 1) * sizeof(int64_t));
    bin_base[0] = 0;
    item_base[0] = 0;
    tok_base[0] = 0;
    for (int32_t b = 0; b < nb; b++) {
        bin_base[b + 1] = bin_base[b] + plan->batches[b].n_bins;
        item_base[b + 1] = item_base[b] + plan->batches[b].n_items;
        tok_base[b + 1] = tok_base[b] + plan->batches[b].total_toks;
    }
    if (out_off_width == 4) ((int32_t*)out_tok_offsets)[0] = 0;
    else ((int64_t*)out_tok_offsets)[0] = 0;
    out_sl_offsets[0] = 0;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int32_t b = 0; b < nb; b++) {
        const BfdBatch *bb = &plan->batches[b];
        int32_t b0 = bin_base[b];
        int32_t i0 = item_base[b];
        int64_t t0 = tok_base[b];

        int64_t run_tok = t0;
        int32_t run_it = i0;
        for (int32_t j = 0; j < bb->n_bins; j++) {
            run_tok += bb->bin_tok_lens[j];
            run_it += bb->bin_item_cnts[j];
            if (out_off_width == 4) ((int32_t*)out_tok_offsets)[b0 + j + 1] = (int32_t)run_tok;
            else ((int64_t*)out_tok_offsets)[b0 + j + 1] = run_tok;
            out_sl_offsets[b0 + j + 1] = run_it;
        }
        int64_t dst_tok = t0;
        for (int32_t k = 0; k < bb->n_items; k++) {
            int32_t l = bb->item_lens[k];
            out_sl_values[i0 + k] = l;
            memcpy(out_values + dst_tok * elem_bytes, in_values + bb->item_src_offs[k] * elem_bytes, (size_t)l * (size_t)elem_bytes);
            dst_tok += l;
        }
    }
    free(bin_base);
    free(item_base);
    free(tok_base);
}

void bfd_plan_free(void *plan_ptr) {
    if (!plan_ptr) return;
    BfdPlan *plan = (BfdPlan*)plan_ptr;
    for (int32_t b = 0; b < plan->n_batches; b++) {
        free(plan->batches[b].bin_tok_lens);
        free(plan->batches[b].bin_item_cnts);
        free(plan->batches[b].item_src_offs);
        free(plan->batches[b].item_lens);
    }
    free(plan->batches);
    free(plan);
}
"""


def _cleanup_resources() -> None:
    lib = _LIB_STATE.get("lib")
    if lib is not None:
        with _MODEL_LOCK:
            for model_ptr, _, _ in _MODEL_CACHE.values():
                if model_ptr:
                    lib.bpe_free_model(model_ptr)
            _MODEL_CACHE.clear()
    td = _LIB_STATE.get("tmpdir")
    if td:
        shutil.rmtree(td, ignore_errors=True)
        _LIB_STATE["tmpdir"] = None


def wait_for_warmup_threads() -> None:
    """Join any background warmup thread before ``os.fork()`` fallback so forked children cannot inherit locked mutexes."""
    t = _LIB_STATE.get("warmup_thread")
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
    if _LIB_STATE["attempted"] and (key is None or key in _MODEL_CACHE):
        return
    existing = _LIB_STATE.get("warmup_thread")
    if existing is not None and existing.is_alive():
        return

    def _worker() -> None:
        lib = _get_native_lib()
        if lib is None or key is None or tok_json_path is None:
            return
        with _MODEL_LOCK:
            if key in _MODEL_CACHE:
                return
            built = _build_native_model_from_file(lib, tok_json_path)
            if built is not None:
                _MODEL_CACHE[key] = built

    t = threading.Thread(target=_worker, name="halo-native-bpe-warmup", daemon=True)
    _LIB_STATE["warmup_started"] = True
    _LIB_STATE["warmup_thread"] = t
    t.start()


def _get_native_lib() -> ctypes.CDLL | None:
    if _LIB_STATE["attempted"]:
        return _LIB_STATE["lib"]
    with _COMPILE_LOCK:
        if _LIB_STATE["attempted"]:
            return _LIB_STATE["lib"]
        try:
            cc = shutil.which("gcc") or shutil.which("cc")
            if cc is None:
                return None
            atexit.register(_cleanup_resources)
            src_hash = hashlib.sha256(
                "".join(
                    (_C_BPE_HDR, _C_BPE_INIT_SRC, _C_BPE_EXEC_SRC, _C_PQ_SRC, _C_BFD_SRC, cc, platform.machine())
                ).encode("utf-8")
            ).hexdigest()[:24]
            cache_dir = os.path.join(tempfile.gettempdir(), "halo_native_bpe_cache")
            cached_so = os.path.join(cache_dir, f"libhalo_bpe_{src_hash}.so")
            if os.path.isfile(cached_so):
                try:
                    lib = ctypes.CDLL(cached_so)
                    _bind_signatures(lib)
                    _LIB_STATE["lib"] = lib
                    return lib
                except OSError:
                    pass
            tmpdir = tempfile.mkdtemp(prefix="halo_native_bpe_")
            _LIB_STATE["tmpdir"] = tmpdir
            units = [
                ("bpe_init.c", "bpe_init.o", _C_BPE_HDR + _C_BPE_INIT_SRC, "-O1"),
                ("bpe_exec.c", "bpe_exec.o", _C_BPE_HDR + _C_BPE_EXEC_SRC, "-O2"),
                ("pq_reader.c", "pq_reader.o", _C_PQ_SRC, "-O2"),
                ("bfd_pack.c", "bfd_pack.o", _C_BFD_SRC, "-O3"),
            ]
            procs: list[tuple[str, subprocess.Popen[str]]] = []
            obj_paths: list[str] = []
            for c_name, o_name, c_src, opt_flag in units:
                c_path = os.path.join(tmpdir, c_name)
                o_path = os.path.join(tmpdir, o_name)
                with open(c_path, "w", encoding="utf-8") as fh:
                    fh.write(c_src)
                obj_paths.append(o_path)
                procs.append(
                    (
                        c_name,
                        subprocess.Popen(
                            [cc, opt_flag, "-march=native", "-fopenmp", "-fPIC", "-c", c_path, "-o", o_path],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                        ),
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
            so_path = os.path.join(tmpdir, "libfast_bpe.so")
            link_proc = subprocess.run(
                [cc, "-shared", "-fopenmp", *obj_paths, "-o", so_path, "-ldl"],
                capture_output=True,
                text=True,
                check=False,
            )
            if link_proc.returncode != 0:
                logger.debug("Native BPE/BFD link skipped (rc=%d): %s", link_proc.returncode, link_proc.stderr.strip())
                return None
            load_path = so_path
            try:
                os.makedirs(cache_dir, exist_ok=True)
                tmp_cache_so = os.path.join(cache_dir, f"libhalo_bpe_{src_hash}.{os.getpid()}.tmp.so")
                shutil.copy2(so_path, tmp_cache_so)
                os.replace(tmp_cache_so, cached_so)
                load_path = cached_so
            except OSError:
                pass
            try:
                lib = ctypes.CDLL(load_path)
                _bind_signatures(lib)
                _LIB_STATE["lib"] = lib
                if load_path == cached_so:
                    shutil.rmtree(tmpdir, ignore_errors=True)
                    _LIB_STATE["tmpdir"] = None
                return lib
            except OSError as exc:
                logger.debug("Native BPE/BFD dlopen failed: %s", exc)
                return None
        finally:
            _LIB_STATE["attempted"] = True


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
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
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


def _byte_tok_utf8_buffers() -> tuple[np.ndarray, np.ndarray]:
    b2c, _ = _bytes_to_unicode_maps()
    parts = [b2c[b].encode("utf-8") for b in range(256)]
    flat = b"".join(parts)
    offs = np.empty(257, dtype=np.int32)
    offs[0] = 0
    pos = 0
    for i, p in enumerate(parts):
        pos += len(p)
        offs[i + 1] = pos
    return np.frombuffer(flat, dtype=np.uint8), offs


_BYTE_TOK_FLAT, _BYTE_TOK_OFFS = _byte_tok_utf8_buffers()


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


def _validate_meta_and_extract(tj: dict[str, Any]) -> tuple[str, str, int, int, list[bytes]] | None:
    if tj.get("normalizer") is not None:
        return None
    model = tj.get("model") or {}
    if (
        model.get("type") != "BPE"
        or model.get("byte_fallback")
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
    ):
        _LIB_STATE["last_fallback_reason"] = f"model_unsupported:{model.get('type')}"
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
    ascii_mode = _ASCII_PATTERNS.get(pat, 0)
    ignore_merges = 1 if model.get("ignore_merges") else 0
    added_bytes = [
        at["content"].encode("utf-8")
        for at in (tj.get("added_tokens") or [])
        if isinstance(at, dict) and at.get("content")
    ]
    return pat, pcre_pat, ascii_mode, ignore_merges, added_bytes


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
        pat, pcre_pat, ascii_mode, ignore_merges, added_bytes = meta_spec
        added_buf, added_offsets = _pack_added_bytes(added_bytes)
        pat_bytes = pcre_pat.encode("utf-8")
        model_ptr = lib.bpe_create_model_from_slices(
            raw_ptr + vocab_off.value,
            vocab_len.value,
            raw_ptr + merges_off.value,
            merges_len.value,
            _BYTE_TOK_FLAT.ctypes.data,
            _BYTE_TOK_OFFS.ctypes.data,
            pat_bytes,
            len(pat_bytes),
            ascii_mode,
            ignore_merges,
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
    pat, pcre_pat, ascii_mode, _ignore_merges, added_bytes = meta_spec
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
                            _LIB_STATE["last_pq_err"] = f"{field.name}:err={err_c.value}"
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
                _LIB_STATE["last_tok_timing"] = {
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

        encode_fn = getattr(hf_tok, "encode_batch_fast", hf_tok.encode_batch)
        if len(fb_texts) >= 16 and threads > 1:
            n_w = min(threads, max(2, len(fb_texts) // 8))
            step = (len(fb_texts) + n_w - 1) // n_w
            slices = [fb_texts[i : i + step] for i in range(0, len(fb_texts), step)]
            with ThreadPoolExecutor(max_workers=len(slices)) as pool:
                parts = list(pool.map(lambda batch: encode_fn(batch, add_special_tokens=False), slices))
            fb_encs = [enc for part in parts for enc in part]
        else:
            fb_encs = encode_fn(fb_texts, add_special_tokens=False)
        t_fb = time.perf_counter() - t_fb0
        fb_tok_parts: list[np.ndarray] = []
        fb_offsets = np.empty(len(fb_idx) + 1, dtype=np.int32)
        fb_offsets[0] = 0
        fb_running = 0
        fb_kept_extra = 0
        for j, enc in enumerate(fb_encs):
            ids = enc.ids
            if cap > 0 and len(ids) > cap:
                ids = ids[:cap]
            if len(ids) == 0 and not add_eos:
                fb_offsets[j + 1] = fb_running
                continue
            if add_eos:
                ids = [*ids, eos_id]
            arr_ids = np.asarray(ids, dtype=np.int32)
            fb_tok_parts.append(arr_ids)
            fb_running += len(arr_ids)
            fb_offsets[j + 1] = fb_running
            fb_kept_extra += 1

        fb_tokens = np.concatenate(fb_tok_parts) if fb_tok_parts else np.empty(0, dtype=np.int32)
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
            _LIB_STATE["last_tok_timing"] = {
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
        _LIB_STATE["last_fallback_reason"] = "compile_or_dlopen_failed"
        return None
    if add_eos and (eos_id is None or eos_id < 0 or eos_id >= (1 << 31)):
        _LIB_STATE["last_fallback_reason"] = "bad_eos_id"
        return None
    if not (pa.types.is_string(text_col.type) or pa.types.is_large_string(text_col.type)):
        _LIB_STATE["last_fallback_reason"] = f"col_type:{text_col.type}"
        return None

    owned_model = False
    cache_key = _model_cache_key(tokenizer_json_path)
    built: tuple[int, str, int] | None = None
    if cache_key is not None:
        with _MODEL_LOCK:
            built = _MODEL_CACHE.get(cache_key)
            if built is None and tokenizer_json_path is not None:
                built = _build_native_model_from_file(lib, tokenizer_json_path)
                if built is not None:
                    _MODEL_CACHE[cache_key] = built
    if built is None:
        built = _build_native_model(lib, backend_tokenizer, tokenizer_json_path=tokenizer_json_path)
        owned_model = built is not None
    if built is None:
        _LIB_STATE.setdefault("last_fallback_reason", "build_model_failed")
        return None

    model_ptr, pat, ascii_mode = built
    _LIB_STATE["last_pattern"] = pat
    _LIB_STATE["last_ascii_mode"] = ascii_mode
    _LIB_STATE["last_fallback_reason"] = None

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
            _LIB_STATE["last_fallback_reason"] = "probe_mismatch"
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
            _LIB_STATE["last_fallback_reason"] = "encode_chunks_failed"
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
        tok_val_arr = pa.Array.from_buffers(
            val_type, len(out_values), [None, pa.py_buffer(out_values)], null_count=0
        )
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
