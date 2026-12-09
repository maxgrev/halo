#include "bpe.h"

Pcre2Api g_p2 = {0};

static int init_pcre2(void) {
    if (g_p2.ok) return 1;
    void *h = dlopen("libpcre2-8.so.0", RTLD_NOW);
    if (!h) h = dlopen("/lib/x86_64-linux-gnu/libpcre2-8.so.0", RTLD_NOW);
    if (!h) h = dlopen("/usr/lib/x86_64-linux-gnu/libpcre2-8.so.0", RTLD_NOW);
    if (!h) h = dlopen("/opt/homebrew/lib/libpcre2-8.dylib", RTLD_NOW);
    if (!h) h = dlopen("/usr/local/lib/libpcre2-8.dylib", RTLD_NOW);
    if (!h) h = dlopen("libpcre2-8.dylib", RTLD_NOW);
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
    int32_t is_nfc,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    int32_t n_added
) {
    for (int i = 0; i < 256; i++) m->root_child[i] = -1;
    m->ascii_mode = ascii_mode;
    m->is_nfc = is_nfc;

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
    int32_t is_nfc,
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
        m, ma, mb, mn, n_merges, pattern_utf8, pattern_len, ascii_mode, is_nfc, added_data, added_offsets, n_added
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
    int32_t is_nfc,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    int32_t n_added
) {
    if (!init_pcre2()) return NULL;
    BpeModel *m = (BpeModel*)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    memcpy(m->byte_to_id, byte_to_id, 256 * sizeof(uint32_t));
    return finalize_bpe_model(
        m, merge_a, merge_b, merge_new, n_merges, pattern_utf8, pattern_len, ascii_mode, is_nfc, added_data, added_offsets, n_added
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
