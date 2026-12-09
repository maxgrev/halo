#ifndef HALO_FAST_BPE_H
#define HALO_FAST_BPE_H

#define _GNU_SOURCE
#include <dlfcn.h>
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_thread_num(void) { return 0; }
static inline int omp_get_num_threads(void) { return 1; }
#endif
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
    int32_t is_nfc;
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

#endif
