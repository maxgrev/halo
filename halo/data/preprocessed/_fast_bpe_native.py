"""Auto-verified C11 + OpenMP + PCRE2-JIT ByteLevel-BPE tokenizer and exact BFD packer.

Compiles a self-contained C11 shared library into a process-private temporary directory on first use
(never cached across launches and never writing into the repo or site-packages). Every tokenizer is
verified row-for-row against ``tokenizer.backend_tokenizer`` on a 256-row + edge-case equivalence probe
before its results are accepted; any unsupported tokenizer or mismatch falls back cleanly to HF ``tokenizers``.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any

import numpy as np
import pyarrow as pa
import tokenizers
from datasets import Dataset
from datasets.table import InMemoryTable

logger = logging.getLogger(__name__)

_COMPILE_LOCK = threading.Lock()
_LIB_STATE: dict[str, Any] = {"attempted": False, "lib": None, "tmpdir": None}

# Exact Rust regex-syntax Unicode White_Space property (25 code points).
_UNICODE_WS_RANGE = r"\x09-\x0d\x20\x85\xa0\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}"

# Default GPT-2 ByteLevel regex used when ByteLevel(use_regex=True) is the sole pre-tokenizer.
_GPT2_REGEX = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

_C_SOURCE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Minimal PCRE2-8 dynamic bindings (zero header deps) ---------------- */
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

static Pcre2Api g_p2 = {0};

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

/* ---------------- Open-addressed BPE merge hash table ---------------- */
typedef struct {
    uint64_t key;
    uint32_t rank;
    uint32_t new_id;
} MergeSlot;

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
    pcre2_code_8 *re;
    int32_t root_child[256];
    TrieNode *trie;
    int32_t trie_len;
    int32_t trie_cap;
    int has_added;
} BpeModel;

static inline uint32_t hash_pair(uint64_t k, uint32_t mask) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k & mask;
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

static inline int is_valid_utf8_and_no_added(const BpeModel *m, const uint8_t *s, size_t len) {
    const int32_t *rc = m->root_child;
    const TrieNode *tr = m->trie;
    int check_added = m->has_added;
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
        } else if ((b & 0xE0u) == 0xC0u) {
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
    return 1;
}

void* bpe_create_model(
    const uint32_t *byte_to_id,
    const uint32_t *merge_a,
    const uint32_t *merge_b,
    const uint32_t *merge_new,
    int32_t n_merges,
    const uint8_t *pattern_utf8,
    size_t pattern_len,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    int32_t n_added
) {
    if (!init_pcre2()) return NULL;
    BpeModel *m = (BpeModel*)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    memcpy(m->byte_to_id, byte_to_id, 256 * sizeof(uint32_t));
    for (int i = 0; i < 256; i++) m->root_child[i] = -1;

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

void bpe_free_model(void *ptr) {
    if (!ptr) return;
    BpeModel *m = (BpeModel*)ptr;
    if (m->re && g_p2.ok) g_p2.code_free(m->re);
    free(m->trie);
    free(m->table);
    free(m);
}

/* ---------------- Per-thread word cache + BPE encoder ---------------- */
#define WC_BITS 15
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

static inline uint64_t hash_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h | 1ULL;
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

static int encode_piece(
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
        if (slot->hash == h && slot->len == (uint8_t)len && memcmp(slot->bytes, p, len) == 0) {
            if (!ib_ensure(out, slot->n_ids)) return 0;
            memcpy(out->data + out->len, slot->ids, (size_t)slot->n_ids * sizeof(int32_t));
            out->len += slot->n_ids;
            return 1;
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

    /* Long piece (> 64 bytes): exact O(L log L) min-heap over doubly-linked list */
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
    size_t n_toks;
    int32_t *row_lens;
    int32_t n_rows;
} BlockOut;

/* Encode a contiguous Arrow string array (offset_width = 4 or 8) in parallel across OpenMP threads.
 * For any row that is null, empty, invalid UTF-8, hits an added token, or triggers a PCRE2 error:
 *   - null/empty rows get row_lens[r] = 0 (dropped if !add_eos, or just [eos] if add_eos? Note: Python drops empty strings BEFORE encoding!).
 *   - added-token / invalid UTF-8 rows get fallback_flags[r] = 1 and row_lens[r] = 0.
 * Caller receives flat (out_offsets, out_tokens, out_total_tokens) in *out_handle and copies into NumPy via bpe_copy_and_free_result.
 */
typedef struct {
    BlockOut *blocks;
    int32_t n_blocks;
    int32_t total_rows;
    int64_t total_tokens;
} EncodeResult;

void* bpe_encode_arrow_array(
    void *model_ptr,
    const uint8_t *str_data,
    const void *str_offsets,
    int offset_width,
    const uint8_t *validity_bitmap,
    int64_t arr_offset,
    int32_t n_rows,
    int32_t cap,        /* <= 0 means no truncation */
    int32_t eos_id,
    int32_t add_eos,
    int32_t num_threads,
    uint8_t *fallback_flags /* length n_rows, zero-initialized by caller */
) {
    const BpeModel *m = (const BpeModel*)model_ptr;
    if (!m || n_rows <= 0) return NULL;
    if (num_threads < 1) num_threads = 1;

    int32_t block_size = (n_rows + num_threads * 16 - 1) / (num_threads * 16);
    if (block_size < 32) block_size = 32;
    if (block_size > 512) block_size = 512;
    int32_t n_blocks = (n_rows + block_size - 1) / block_size;

    BlockOut *blocks = (BlockOut*)calloc((size_t)n_blocks, sizeof(BlockOut));
    if (!blocks) return NULL;

    int fatal_err = 0;

    #pragma omp parallel num_threads(num_threads)
    {
        WordCacheSlot *wc = (WordCacheSlot*)calloc(WC_SIZE, sizeof(WordCacheSlot));
        pcre2_match_data_8 *md = g_p2.md_create(m->re, NULL);
        pcre2_match_context_8 *mctx = g_p2.mctx_create(NULL);
        pcre2_jit_stack_8 *jstack = g_p2.jstack_create(65536, 1048576, NULL);
        if (mctx && jstack) g_p2.jstack_assign(mctx, NULL, jstack);
        size_t *ov = md ? g_p2.get_ovector(md) : NULL;

        if (!wc || !md || !mctx || !jstack || !ov) {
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
                IntBuf ib = {NULL, 0, 0};
                if (!rlens) {
                    #pragma omp atomic write
                    fatal_err = 1;
                    continue;
                }

                for (int32_t r = r0; r < r1; r++) {
                    int64_t idx = arr_offset + (int64_t)r;
                    if (validity_bitmap) {
                        if (!((validity_bitmap[idx >> 3] >> (idx & 7)) & 1u)) {
                            rlens[r - r0] = -1; /* dropped (null) */
                            continue;
                        }
                    }
                    int64_t s0, s1;
                    if (offset_width == 4) {
                        const int32_t *off32 = (const int32_t*)str_offsets;
                        s0 = off32[idx];
                        s1 = off32[idx + 1];
                    } else {
                        const int64_t *off64 = (const int64_t*)str_offsets;
                        s0 = off64[idx];
                        s1 = off64[idx + 1];
                    }
                    if (s1 <= s0) {
                        rlens[r - r0] = -1; /* dropped (empty string, matches HF filter) */
                        continue;
                    }
                    const uint8_t *sp = str_data + s0;
                    size_t slen = (size_t)(s1 - s0);
                    if (!is_valid_utf8_and_no_added(m, sp, slen)) {
                        fallback_flags[r] = 1;
                        rlens[r - r0] = 0;
                        continue;
                    }

                    size_t tok_start = ib.len;
                    size_t pos = 0;
                    int row_err = 0;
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

                blocks[b].toks = ib.data;
                blocks[b].n_toks = ib.len;
                blocks[b].row_lens = rlens;
                blocks[b].n_rows = bn;
            }
        }

        free(wc);
        if (md) g_p2.md_free(md);
        if (mctx) g_p2.mctx_free(mctx);
        if (jstack) g_p2.jstack_free(jstack);
    }

    if (fatal_err) {
        for (int32_t b = 0; b < n_blocks; b++) {
            free(blocks[b].toks);
            free(blocks[b].row_lens);
        }
        free(blocks);
        return NULL;
    }

    int64_t total_toks = 0;
    for (int32_t b = 0; b < n_blocks; b++) total_toks += (int64_t)blocks[b].n_toks;

    EncodeResult *res = (EncodeResult*)malloc(sizeof(EncodeResult));
    if (!res) {
        for (int32_t b = 0; b < n_blocks; b++) {
            free(blocks[b].toks);
            free(blocks[b].row_lens);
        }
        free(blocks);
        return NULL;
    }
    res->blocks = blocks;
    res->n_blocks = n_blocks;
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

/* Copy fast-encoded blocks (when zero fallbacks) straight into flat NumPy buffers in parallel. */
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

/* Copy blocks while splicing in Python-encoded fallback rows (rare < 0.2% case). */
void bpe_copy_with_fallback(
    void *res_ptr,
    const uint8_t *fallback_flags,
    const int32_t *fb_row_indices,
    const int32_t *fb_offsets,
    const int32_t *fb_tokens,
    int32_t n_fb,
    int32_t *out_offsets,
    int32_t *out_tokens,
    int32_t *out_kept_rows
) {
    EncodeResult *res = (EncodeResult*)res_ptr;
    int32_t fb_ptr = 0;
    int32_t out_row = 0;
    int32_t tok_pos = 0;
    out_offsets[0] = 0;

    int32_t global_row = 0;
    for (int32_t b = 0; b < res->n_blocks; b++) {
        const int32_t *rl = res->blocks[b].row_lens;
        const int32_t *bt = res->blocks[b].toks;
        int32_t n = res->blocks[b].n_rows;
        int32_t b_pos = 0;
        for (int32_t i = 0; i < n; i++, global_row++) {
            if (fallback_flags[global_row]) {
                while (fb_ptr < n_fb && fb_row_indices[fb_ptr] < global_row) fb_ptr++;
                if (fb_ptr < n_fb && fb_row_indices[fb_ptr] == global_row) {
                    int32_t fs = fb_offsets[fb_ptr];
                    int32_t fe = fb_offsets[fb_ptr + 1];
                    int32_t flen = fe - fs;
                    if (flen > 0) {
                        memcpy(out_tokens + tok_pos, fb_tokens + fs, (size_t)flen * sizeof(int32_t));
                        tok_pos += flen;
                        out_offsets[++out_row] = tok_pos;
                    }
                    fb_ptr++;
                }
            } else {
                int32_t l = rl[i];
                if (l >= 0) {
                    if (l > 0) {
                        memcpy(out_tokens + tok_pos, bt + b_pos, (size_t)l * sizeof(int32_t));
                        tok_pos += l;
                        b_pos += l;
                    }
                    out_offsets[++out_row] = tok_pos;
                }
            }
        }
    }
    *out_kept_rows = out_row;
}

void bpe_free_result(void *res_ptr) {
    if (!res_ptr) return;
    EncodeResult *res = (EncodeResult*)res_ptr;
    for (int32_t b = 0; b < res->n_blocks; b++) {
        free(res->blocks[b].toks);
        free(res->blocks[b].row_lens);
    }
    free(res->blocks);
    free(res);
}

/* ---------------- Exact OpenMP BFD packer matching trl.data_utils._pack_bfd ---------------- */
typedef struct {
    int32_t n_bins;
    int32_t n_items;
    int64_t total_toks;
    int32_t *bin_tok_lens;   /* length n_bins */
    int32_t *bin_item_cnts;  /* length n_bins */
    int64_t *item_src_offs;  /* length n_items (in bin order) */
    int32_t *item_lens;      /* length n_items (in bin order) */
} BfdBatch;

typedef struct {
    BfdBatch *batches;
    int32_t n_batches;
    int32_t total_bins;
    int32_t total_items;
    int64_t total_toks;
} BfdPlan;

static int pack_one_bfd_batch(
    const void *in_offsets,
    int off_width,
    int64_t base_row,
    int32_t batch_rows,
    int32_t seq_length,
    int32_t overflow_split,
    BfdBatch *out
) {
    /* Pass 1: count items */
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
    int32_t *cnt = (int32_t*)calloc((size_t)(seq_length + 1), sizeof(int32_t));
    int32_t *pos = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *order = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    if (!src_offs || !ilens || !cnt || !pos || !order) {
        free(src_offs); free(ilens); free(cnt); free(pos); free(order);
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

    /* Stable counting sort descending by length, ascending by index */
    int32_t acc = 0;
    for (int32_t l = seq_length; l >= 1; l--) {
        pos[l] = acc;
        acc += cnt[l];
    }
    for (int32_t i = 0; i < n_items; i++) {
        order[pos[ilens[i]]++] = i;
    }
    free(cnt);
    free(pos);

    /* Exact BFD with 64-bit bitset for min available space >= length + FIFO bin queues */
    int32_t n_words = (seq_length + 64) >> 6;
    uint64_t *bits = (uint64_t*)calloc((size_t)n_words, sizeof(uint64_t));
    int32_t *q_head = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *q_tail = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *bin_qnext = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *bin_ihead = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *bin_itail = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *bin_len = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *bin_cnt = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    int32_t *item_next = (int32_t*)malloc((size_t)n_items * sizeof(int32_t));
    if (!bits || !q_head || !q_tail || !bin_qnext || !bin_ihead || !bin_itail || !bin_len || !bin_cnt || !item_next) {
        free(src_offs); free(ilens); free(order); free(bits); free(q_head); free(q_tail);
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
        free(src_offs); free(ilens); free(order); free(bits); free(q_head); free(q_tail);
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

    free(src_offs); free(ilens); free(order); free(bits); free(q_head); free(q_tail);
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

    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
    for (int32_t b = 0; b < n_batches; b++) {
        int32_t r0 = b * batch_rows;
        int32_t br = n_rows - r0;
        if (br > batch_rows) br = batch_rows;
        if (!pack_one_bfd_batch(in_offsets, off_width, arr_offset + (int64_t)r0, br, seq_length, overflow_split, &batches[b])) {
            #pragma omp atomic write
            err = 1;
        }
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


def _cleanup_tmpdir() -> None:
    td = _LIB_STATE.get("tmpdir")
    if td:
        shutil.rmtree(td, ignore_errors=True)
        _LIB_STATE["tmpdir"] = None


def _get_native_lib() -> ctypes.CDLL | None:
    if _LIB_STATE["attempted"]:
        return _LIB_STATE["lib"]
    with _COMPILE_LOCK:
        if _LIB_STATE["attempted"]:
            return _LIB_STATE["lib"]
        _LIB_STATE["attempted"] = True
        cc = shutil.which("gcc") or shutil.which("cc")
        if cc is None:
            return None
        tmpdir = tempfile.mkdtemp(prefix="halo_native_bpe_")
        _LIB_STATE["tmpdir"] = tmpdir
        atexit.register(_cleanup_tmpdir)
        src_path = os.path.join(tmpdir, "fast_bpe.c")
        so_path = os.path.join(tmpdir, "libfast_bpe.so")
        with open(src_path, "w", encoding="utf-8") as fh:
            fh.write(_C_SOURCE)
        cmd = [cc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", src_path, "-o", so_path, "-ldl"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            logger.debug("Native BPE/BFD compile skipped (rc=%d): %s", proc.returncode, proc.stderr.strip())
            return None
        try:
            lib = ctypes.CDLL(so_path)
            _bind_signatures(lib)
            _LIB_STATE["lib"] = lib
            return lib
        except OSError as exc:
            logger.debug("Native BPE/BFD dlopen failed: %s", exc)
            return None


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.bpe_create_model.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.bpe_create_model.restype = ctypes.c_void_p
    lib.bpe_free_model.argtypes = [ctypes.c_void_p]
    lib.bpe_free_model.restype = None

    lib.bpe_encode_arrow_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.bpe_encode_arrow_array.restype = ctypes.c_void_p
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
    ]
    lib.bpe_copy_with_fallback.restype = None
    lib.bpe_free_result.argtypes = [ctypes.c_void_p]
    lib.bpe_free_result.restype = None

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


def _extract_bytelevel_spec(backend_json: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, list[bytes]] | None:
    tj = json.loads(backend_json)
    if tj.get("normalizer") is not None:
        return None
    model = tj.get("model") or {}
    if model.get("type") != "BPE" or model.get("byte_fallback") or model.get("unk_token") is not None:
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
    for r, m in enumerate(merges):
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        ia = vocab.get(a)
        ib = vocab.get(b)
        inew = vocab.get(a + b)
        if ia is None or ib is None or inew is None:
            return None
        merge_a[r] = ia
        merge_b[r] = ib
        merge_new[r] = inew

    added_bytes = [
        at["content"].encode("utf-8")
        for at in (tj.get("added_tokens") or [])
        if isinstance(at, dict) and at.get("content")
    ]
    return byte_to_id, merge_a, merge_b, merge_new, pcre_pat, added_bytes


def _pinned_threads(requested: int) -> int:
    threads = max(1, int(requested))
    if hasattr(os, "sched_getaffinity"):
        threads = min(threads, max(1, len(os.sched_getaffinity(0))))
    return threads


def _encode_single_arrow_chunk(
    lib: ctypes.CDLL,
    model_ptr: int,
    arr: pa.Array,
    *,
    cap: int,
    eos_id: int,
    add_eos: bool,
    threads: int,
    hf_tok: tokenizers.Tokenizer,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    n_rows = len(arr)
    if n_rows == 0:
        return np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32), 0
    if pa.types.is_string(arr.type):
        off_width = 4
    elif pa.types.is_large_string(arr.type):
        off_width = 8
    else:
        return None

    bufs = arr.buffers()
    val_buf, off_buf, data_buf = bufs[0], bufs[1], bufs[2]
    val_ptr = val_buf.address if val_buf is not None else 0
    off_ptr = off_buf.address if off_buf is not None else 0
    data_ptr = data_buf.address if data_buf is not None else 0
    if not off_ptr:
        return None

    fb_flags = np.zeros(n_rows, dtype=np.uint8)
    res_ptr = lib.bpe_encode_arrow_array(
        model_ptr,
        data_ptr,
        off_ptr,
        off_width,
        val_ptr,
        arr.offset,
        n_rows,
        cap if cap > 0 else 0,
        eos_id if add_eos else 0,
        1 if add_eos else 0,
        threads,
        fb_flags.ctypes.data,
    )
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
            out_offsets = np.empty(kept_rows + 1, dtype=np.int32)
            out_tokens = np.empty(total_toks, dtype=np.int32)
            lib.bpe_copy_no_fallback(res_ptr, out_offsets.ctypes.data, out_tokens.ctypes.data, threads)
            return out_offsets, out_tokens, kept_rows

        # Rare rows (~<0.2%) containing added tokens or non-standard UTF-8: encode via exact HF backend.
        fb_texts = [arr[int(i)].as_py() for i in fb_idx]
        encode_fn = getattr(hf_tok, "encode_batch_fast", hf_tok.encode_batch)
        fb_encs = encode_fn(fb_texts, add_special_tokens=False)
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
        )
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
) -> bool:
    """Verify bit-exact agreement on synthetic edge strings + up to 256 sample rows from ``text_col``."""
    synthetic = [
        "Hello, world! This is a test of BPE tokenization.",
        "aaaaaaaaaaaaaaaaa",
        "   \t\r\n\n  \u00a0\u2003  ",
        "Café naïve résumé — 日本語テスト 🚀🔥 1234567890",
        "don't won't I'm you're they've we'll it's",
        "https://example.com/a/b/c?x=1&y=2#frag --- === ___",
    ]
    sample_n = min(len(text_col), 256)
    sample_texts = [t for t in text_col.slice(0, sample_n).to_pylist() if isinstance(t, str) and t]
    probe_texts = synthetic + sample_texts
    if not probe_texts:
        return True

    probe_arr = pa.array(probe_texts, type=pa.string())
    got = _encode_single_arrow_chunk(
        lib, model_ptr, probe_arr, cap=cap, eos_id=eos_id, add_eos=add_eos, threads=1, hf_tok=hf_tok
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
) -> tuple[Dataset, int] | None:
    """Fast-path ByteLevel-BPE encoder over an Arrow UTF-8 string column; returns ``(Dataset, kept_rows)`` or ``None``."""
    lib = _get_native_lib()
    if lib is None:
        return None
    if add_eos and (eos_id is None or eos_id < 0 or eos_id >= (1 << 31)):
        return None
    if not (pa.types.is_string(text_col.type) or pa.types.is_large_string(text_col.type)):
        return None

    backend_json = backend_tokenizer.to_str()
    spec = _extract_bytelevel_spec(backend_json)
    if spec is None:
        return None
    byte_to_id, merge_a, merge_b, merge_new, pcre_pat, added_bytes = spec

    added_flat = b"".join(added_bytes)
    added_offsets = np.empty(len(added_bytes) + 1, dtype=np.int32)
    added_offsets[0] = 0
    pos = 0
    for i, ab in enumerate(added_bytes):
        pos += len(ab)
        added_offsets[i + 1] = pos
    added_buf = np.frombuffer(added_flat, dtype=np.uint8) if added_flat else np.empty(1, dtype=np.uint8)

    pat_bytes = pcre_pat.encode("utf-8")
    model_ptr = lib.bpe_create_model(
        byte_to_id.ctypes.data,
        merge_a.ctypes.data,
        merge_b.ctypes.data,
        merge_new.ctypes.data,
        len(merge_a),
        pat_bytes,
        len(pat_bytes),
        added_buf.ctypes.data,
        added_offsets.ctypes.data,
        len(added_bytes),
    )
    if not model_ptr:
        return None

    threads = _pinned_threads(workers)
    cap_val = int(cap) if cap is not None else 0
    eos_val = int(eos_id) if add_eos and eos_id is not None else 0

    # Temporarily disable truncation/padding on backend_tokenizer for probe and rare fallback rows.
    prev_trunc = backend_tokenizer.truncation
    prev_pad = backend_tokenizer.padding
    backend_tokenizer.no_truncation()
    backend_tokenizer.no_padding()
    try:
        if not _probe_equivalence(
            lib, model_ptr, backend_tokenizer, text_col, cap=cap_val, eos_id=eos_val, add_eos=add_eos
        ):
            return None

        id_chunks: list[pa.Array] = []
        mask_chunks: list[pa.Array] = []
        total_kept = 0
        for chunk in text_col.chunks:
            if len(chunk) == 0:
                continue
            encoded = _encode_single_arrow_chunk(
                lib,
                model_ptr,
                chunk,
                cap=cap_val,
                eos_id=eos_val,
                add_eos=add_eos,
                threads=threads,
                hf_tok=backend_tokenizer,
            )
            if encoded is None:
                return None
            offsets_np, tokens_np, kept = encoded
            if kept == 0:
                continue
            off_arr = pa.array(offsets_np, type=pa.int32())
            id_chunks.append(pa.ListArray.from_arrays(off_arr, pa.array(tokens_np, type=pa.int32())))
            if include_attention_mask:
                mask_chunks.append(
                    pa.ListArray.from_arrays(off_arr, pa.array(np.ones(len(tokens_np), dtype=np.int8), type=pa.int8()))
                )
            total_kept += kept

        out_cols: dict[str, pa.ChunkedArray] = {"input_ids": pa.chunked_array(id_chunks, type=pa.list_(pa.int32()))}
        if include_attention_mask:
            out_cols["attention_mask"] = pa.chunked_array(mask_chunks, type=pa.list_(pa.int8()))
        return Dataset(InMemoryTable(pa.table(out_cols))), total_kept
    finally:
        if prev_trunc is not None:
            backend_tokenizer.enable_truncation(**prev_trunc)
        if prev_pad is not None:
            backend_tokenizer.enable_padding(**prev_pad)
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

    col = arrow_table.column("input_ids").combine_chunks()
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

    # Account for child values slice offset if any.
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

        ids_arr = list_cls.from_arrays(pa.array(out_tok_offsets, type=out_off_pa), pa.array(out_values, type=val_type))
        sl_arr = pa.ListArray.from_arrays(pa.array(out_sl_offsets, type=pa.int32()), pa.array(out_sl_values, type=pa.int32()))
        return pa.Table.from_arrays([ids_arr, sl_arr], names=["input_ids", "seq_lengths"])
    finally:
        lib.bfd_plan_free(plan_ptr)
