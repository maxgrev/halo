#include "bpe.h"

/* Code points with Canonical_Combining_Class == 0, NFC_Quick_Check == Yes, and never the 2nd element
 * of any canonical composition across all Unicode versions. Any string composed solely of these
 * code points is mathematically fixed under Unicode NFC.
 */
static inline int is_guaranteed_nfc_starter(uint32_t cp) {
    if (cp <= 0x02AFu) return 1;
    if (cp >= 0x2010u && cp <= 0x2027u) return 1;
    if (cp >= 0x2002u && cp <= 0x200Bu) return 1;
    if (cp >= 0x202Fu && cp <= 0x203Au) return 1;
    if (cp == 0x20ACu || cp == 0x2122u) return 1;
    if (cp >= 0x0391u && cp <= 0x03C9u) return 1;
    if ((cp >= 0x0400u && cp <= 0x0482u) || (cp >= 0x048Au && cp <= 0x04FFu)) return 1;
    if (cp >= 0x2190u && cp <= 0x22FFu) return 1;
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return 1;
    return 0;
}

/* Returns:
 *   0 = invalid UTF-8 OR contains an added token (-> HF encode_batch fallback)
 *   1 = valid UTF-8 with >=1 non-ASCII byte, no added tokens, and NFC-safe (-> PCRE2-JIT)
 *   2 = pure ASCII (< 0x80) and no added tokens (-> C11 ASCII fast path)
 *   3 = valid UTF-8, no added tokens, check_nfc=1, and has >=1 code point needing Rust NFC normalize_str
 */
static inline int classify_utf8_and_added(const BpeModel *m, const uint8_t *s, size_t len, int check_nfc) {
    const int32_t *rc = m->root_child;
    const TrieNode *tr = m->trie;
    int check_added = m->has_added;
    if (!check_added) {
        /* Fast 64-bit ASCII scan when no added tokens are present. */
        size_t k = 0;
        uint64_t acc = 0;
        while (k + 8 <= len) {
            uint64_t w;
            memcpy(&w, s + k, sizeof(w));
            if (w & 0x8080808080808080ULL) break;
            k += 8;
        }
        if (k + 8 > len) {
            while (k < len) {
                acc |= s[k++];
            }
            if ((acc & 0x80u) == 0u) return 2;
        }
    }
    int pure_ascii = 1;
    int needs_nfc = 0;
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
            uint32_t cp = 0;
            if ((b & 0xE0u) == 0xC0u) {
                if (i + 1 >= len || b < 0xC2u || (s[i + 1] & 0xC0u) != 0x80u) return 0;
                cp = ((uint32_t)(b & 0x1Fu) << 6) | (uint32_t)(s[i + 1] & 0x3Fu);
                i += 2;
            } else if ((b & 0xF0u) == 0xE0u) {
                if (i + 2 >= len || (s[i + 1] & 0xC0u) != 0x80u || (s[i + 2] & 0xC0u) != 0x80u) return 0;
                cp = ((uint32_t)(b & 0x0Fu) << 12) | ((uint32_t)(s[i + 1] & 0x3Fu) << 6) | (uint32_t)(s[i + 2] & 0x3Fu);
                if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return 0;
                i += 3;
            } else if ((b & 0xF8u) == 0xF0u) {
                if (i + 3 >= len || (s[i + 1] & 0xC0u) != 0x80u || (s[i + 2] & 0xC0u) != 0x80u || (s[i + 3] & 0xC0u) != 0x80u) return 0;
                cp = ((uint32_t)(b & 0x07u) << 18) | ((uint32_t)(s[i + 1] & 0x3Fu) << 12) |
                     ((uint32_t)(s[i + 2] & 0x3Fu) << 6) | (uint32_t)(s[i + 3] & 0x3Fu);
                if (cp < 0x10000u || cp > 0x10FFFFu) return 0;
                i += 4;
            } else {
                return 0;
            }
            if (check_nfc && !needs_nfc && !is_guaranteed_nfc_starter(cp)) {
                needs_nfc = 1;
            }
        }
    }
    if (pure_ascii) return 2;
    if (needs_nfc) return 3;
    return 1;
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
    int32_t already_normalized,
    int32_t num_threads,
    uint8_t *fallback_flags
) {
    const BpeModel *m = (const BpeModel*)model_ptr;
    if (!m || n_chunks <= 0) return NULL;
    if (num_threads < 1) num_threads = 1;
    int check_nfc = (m->is_nfc && !already_normalized) ? 1 : 0;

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
                    int cls = classify_utf8_and_added(m, sp, slen, check_nfc);
                    if (cls == 0) {
                        fallback_flags[r] = 1;
                        rlens[r - r0] = 0;
                        continue;
                    }
                    if (cls == 3) {
                        fallback_flags[r] = 2;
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
