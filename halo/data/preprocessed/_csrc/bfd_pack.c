#define _GNU_SOURCE
#ifdef _OPENMP
#include <omp.h>
#endif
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
