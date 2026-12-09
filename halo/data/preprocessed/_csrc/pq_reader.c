#define _GNU_SOURCE
#ifdef _OPENMP
#include <omp.h>
#endif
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
