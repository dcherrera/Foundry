/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_cuda_reference.c
 * @brief  CPU reference of the GPU decode kernels (see header).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot_cuda_reference.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { ROW_IDENTICAL = -128, DELTA_FALLBACK = 29, LOW = 1 << 16 };

/** Decoder state of one block. */
typedef struct {
    ingot_cuda_block v;
    uint32_t x[INGOT_CUDA_LANES];
    uint32_t wp;
    uint32_t status;
} block_state;

/** Matvec lane sums of one block. */
typedef struct {
    float acc[INGOT_CUDA_LANES];
    uint32_t group;
    uint64_t b, lo, hi;
    int64_t shift; /* output offset of a group-list launch (STORE) */
} row_sums;

uint32_t ingot_cuda_step_weights(uint32_t kind) {
    return kind == INGOT_CUDA_KIND_MATCH ? INGOT_CUDA_MATCH_GROUP : INGOT_CUDA_LANES;
}

static void block_begin(block_state *s, const ingot_cuda_params *p, uint64_t b) {
    memset(s, 0, sizeof(*s));
    s->v = ingot_cuda_block_at(p, b);
    memcpy(s->x, s->v.states, sizeof(s->x));
}

/* One symbol on a lane (an empty context decodes 0 and flags the block). */
static uint32_t lane_symbol(block_state *s, uint32_t lane, const uint8_t *table) {
    if (!table) {
        s->status |= INGOT_CUDA_BAD_TABLE;
        return 0;
    }
    return ingot_cuda_rans_step(&s->x[lane], table);
}

/* Renormalize a lane in stream order (the kernels' ballot order). */
static void lane_renorm(block_state *s, uint32_t lane) {
    if (s->x[lane] >= LOW)
        return;
    if (s->wp < s->v.word_count)
        s->x[lane] = s->x[lane] << 16 | s->v.words[s->wp];
    else
        s->status |= INGOT_CUDA_BAD_WORDS;
    s->wp++;
}

static uint32_t block_end(const block_state *s, uint64_t raw_bits_used) {
    uint32_t st = s->status;
    for (int l = 0; l < INGOT_CUDA_LANES; l++)
        st |= s->x[l] != LOW ? INGOT_CUDA_BAD_STATE : 0;
    st |= s->wp != s->v.word_count ? INGOT_CUDA_BAD_WORD_COUNT : 0;
    st |= (raw_bits_used + 7) / 8 != s->v.raw_bytes ? INGOT_CUDA_BAD_RAW : 0;
    return st;
}

/* The kernels' shuffle tree over the G lane sums (offsets G/2 .. 1); clears the sums. */
static float row_reduce(row_sums *rs) {
    for (uint32_t off = rs->group / 2; off >= 1; off /= 2)
        for (uint32_t l = 0; l < off; l++)
            rs->acc[l] += rs->acc[l + off];
    float sum = rs->acc[0];
    memset(rs->acc, 0, sizeof(rs->acc));
    return sum;
}

/* Store and/or accumulate weight i (flat position pos) of a block. */
static void emit(const ingot_cuda_params *p, row_sums *rs, uint64_t i, uint32_t w) {
    uint64_t pos = rs->lo + i;
    if (p->flags & INGOT_CUDA_STORE)
        ((uint16_t *)(uintptr_t)p->out)[(int64_t)pos + rs->shift] = (uint16_t)w;
    if (!(p->flags & INGOT_CUDA_MATVEC))
        return;
    const float *x = (const float *)(uintptr_t)p->x;
    uint32_t lane = (uint32_t)(i % rs->group);
    rs->acc[lane] = fmaf(ingot_cuda_bf16_f32(w), x[pos % p->cols], rs->acc[lane]);
    if ((pos + 1) % p->cols == 0 || pos + 1 == rs->hi)
        ingot_cuda_row_store(p, rs->b, rs->lo, rs->hi, pos / p->cols, row_reduce(rs));
}

static uint32_t decode_plain(const ingot_cuda_params *p, uint64_t b, int64_t shift) {
    row_sums rs = {{0}, INGOT_CUDA_LANES, b, 0, 0, shift};
    ingot_cuda_block_range(p, b, &rs.lo, &rs.hi);
    uint64_t n = rs.hi - rs.lo;
    block_state s;
    block_begin(&s, p, b);
    const uint8_t *table = ingot_cuda_table(p, (uint32_t)(b / p->blocks_per_group));
    for (uint64_t i = 0; i < n; i++) {
        uint32_t lane = (uint32_t)(i % INGOT_CUDA_LANES);
        uint32_t sym = lane_symbol(&s, lane, table);
        lane_renorm(&s, lane);
        uint32_t raw6 = ingot_cuda_raw_bits(s.v.raw, 6 * i, 6);
        emit(p, &rs, i, (raw6 & 0x20u) << 10 | sym << 5 | (raw6 & 0x1Fu));
    }
    return block_end(&s, 6 * n);
}

/* One delta weight given its base value and row scale; *bit advances over its raw bits. */
static uint32_t delta_weight(const ingot_cuda_params *p, block_state *s, uint32_t lane,
                             int32_t rs, uint32_t base, uint64_t *bit) {
    uint32_t e = (base >> 7) & 0xFFu;
    int32_t k = rs - 2 * ((int32_t)(e ? e : 1u) - 134);
    uint32_t cx = k > 12 ? DELTA_FALLBACK : (uint32_t)((k < -16 ? -16 : k) + 16);
    uint32_t sym = lane_symbol(s, lane, ingot_cuda_table(p, cx));
    lane_renorm(s, lane);
    if (cx == DELTA_FALLBACK) {
        uint32_t raw6 = ingot_cuda_raw_bits(s->v.raw, *bit, 6);
        *bit += 6;
        return (raw6 & 0x20u) << 10 | sym << 5 | (raw6 & 0x1Fu);
    }
    uint32_t nb = ingot_cuda_step_raw_bits(sym);
    int32_t ord = ingot_cuda_bf16_ordered(base) +
                  ingot_cuda_step_join(sym, ingot_cuda_raw_bits(s->v.raw, *bit, nb));
    *bit += nb;
    if (ord < -32768 || ord > 32767) {
        s->status |= INGOT_CUDA_BAD_DELTA;
        return base;
    }
    return ingot_cuda_bf16_from_ordered(ord);
}

static uint32_t decode_delta(const ingot_cuda_params *p, uint64_t b) {
    row_sums rs = {{0}, INGOT_CUDA_LANES, b, 0, 0, 0};
    ingot_cuda_block_range(p, b, &rs.lo, &rs.hi);
    block_state s;
    block_begin(&s, p, b);
    const int8_t *row_scale = (const int8_t *)(uintptr_t)p->row_scale;
    const uint16_t *base = (const uint16_t *)(uintptr_t)p->base;
    uint64_t bit = 0;
    for (uint64_t i = 0; i < rs.hi - rs.lo; i++) {
        uint64_t pos = rs.lo + i;
        int32_t scale = row_scale[pos / p->cols];
        uint32_t w = scale == ROW_IDENTICAL
                         ? base[pos]
                         : delta_weight(p, &s, (uint32_t)(i % INGOT_CUDA_LANES), scale, base[pos],
                                        &bit);
        emit(p, &rs, i, w);
    }
    return block_end(&s, bit);
}

static uint32_t decode_match(const ingot_cuda_params *p, uint64_t b, const uint8_t *cells,
                             const uint32_t *bases) {
    row_sums rs = {{0}, INGOT_CUDA_MATCH_GROUP, b, 0, 0, 0};
    ingot_cuda_block_range(p, b, &rs.lo, &rs.hi);
    uint64_t n = rs.hi - rs.lo;
    block_state s;
    block_begin(&s, p, b);
    for (uint64_t i = 0; i < n; i++) {
        uint64_t pos = rs.lo + i, r = pos / p->cols, c = pos % p->cols;
        uint32_t neg = 0, j = (uint32_t)(i % INGOT_CUDA_MATCH_GROUP);
        uint32_t z = ingot_cuda_match_context(p, p->source, cells, bases, p->axis ? c : r,
                                              p->axis ? r : c, &neg);
        uint32_t flip = lane_symbol(&s, 2 * j, ingot_cuda_table(p, z));
        lane_renorm(&s, 2 * j);
        uint32_t sym = lane_symbol(&s, 2 * j + 1, ingot_cuda_table(p, p->zcount + 2 * z + flip));
        lane_renorm(&s, 2 * j + 1);
        uint32_t low = ingot_cuda_raw_bits(s.v.raw, 5 * i, 5);
        emit(p, &rs, i, ((flip ^ neg) & 1u) << 15 | sym << 5 | low);
    }
    return block_end(&s, 5 * n);
}

/* Median of the row's scales: the element of rank n / 2 (the codec's sorted[n / 2]). */
static uint32_t scales_median(const uint16_t *d, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        uint32_t less = 0, same = 0;
        for (uint32_t j = 0; j < n; j++) {
            less += d[j] < d[i];
            same += d[j] == d[i];
        }
        if (less <= n / 2 && n / 2 < less + same)
            return d[i];
    }
    return 0;
}

/* Q8_0: per row, every block's scale (a step of its BF16 amax, or after the escape symbol a step
 * of the fp16 pattern), then per block pos, its sign bit and the other codes; symbol n on lane
 * n % 32, renormalized in stream order. Matvec: lane k sums d q_k x[32 b + k] with fmaf. */
static uint32_t decode_q8(const ingot_cuda_params *p, uint64_t b, uint16_t *d16) {
    row_sums rs = {{0}, INGOT_CUDA_LANES, b, 0, 0, 0};
    ingot_cuda_block_range(p, b, &rs.lo, &rs.hi);
    const uint32_t blocks = (uint32_t)(p->cols / INGOT_CUDA_Q8_BLOCK);
    const float *x = (const float *)(uintptr_t)p->x;
    block_state s;
    block_begin(&s, p, b);
    uint64_t n = 0, bit = 0;
    int32_t ref_amax = 0, ref_fp16 = 0;
    for (uint64_t r = rs.lo / p->cols; r < rs.hi / p->cols; r++) {
        for (uint32_t k = 0; k < blocks; k++, n++) {
            uint32_t lane = (uint32_t)(n % INGOT_CUDA_LANES);
            uint32_t sym = lane_symbol(&s, lane, ingot_cuda_table(p, INGOT_CUDA_Q8_CTX_SCALE + !!k));
            lane_renorm(&s, lane);
            int32_t v;
            if (sym == INGOT_CUDA_Q8_ESCAPE) {
                lane = (uint32_t)(++n % INGOT_CUDA_LANES);
                sym = lane_symbol(&s, lane, ingot_cuda_table(p, INGOT_CUDA_Q8_CTX_FP16));
                lane_renorm(&s, lane);
                uint32_t nb = ingot_cuda_step_raw_bits(sym);
                v = ref_fp16 + ingot_cuda_step_join(sym, ingot_cuda_raw_bits(s.v.raw, bit, nb));
                bit += nb;
                s.status |= v < -32768 || v > 32767 ? INGOT_CUDA_BAD_DELTA : 0;
                ref_fp16 = v < -32768 || v > 32767 ? 0 : v;
                d16[k] = (uint16_t)ingot_cuda_bf16_from_ordered(ref_fp16);
                continue;
            }
            uint32_t nb = ingot_cuda_step_raw_bits(sym);
            v = ref_amax + ingot_cuda_step_join(sym, ingot_cuda_raw_bits(s.v.raw, bit, nb));
            bit += nb;
            s.status |= v < 0 || v >= 0x7F80 ? INGOT_CUDA_BAD_DELTA : 0;
            ref_amax = v < 0 || v >= 0x7F80 ? 0 : v;
            d16[k] = (uint16_t)ingot_cuda_q8_scale((uint32_t)ref_amax);
            ref_fp16 = ingot_cuda_bf16_ordered(d16[k]);
        }
        const uint32_t median = scales_median(d16, blocks);
        for (uint32_t k = 0; k < blocks; k++) {
            uint32_t lane = (uint32_t)(n++ % INGOT_CUDA_LANES);
            uint32_t pos = lane_symbol(&s, lane, ingot_cuda_table(p, INGOT_CUDA_Q8_CTX_POS));
            lane_renorm(&s, lane);
            uint32_t neg = pos < 32 ? ingot_cuda_raw_bits(s.v.raw, bit, 1) : 0;
            bit += pos < 32;
            const uint8_t *table = ingot_cuda_table(
                p, INGOT_CUDA_Q8_CTX_CODE + ingot_cuda_q8_code_context(d16[k], median));
            int8_t q[INGOT_CUDA_Q8_BLOCK];
            for (uint32_t c = 0; c < INGOT_CUDA_Q8_BLOCK; c++) {
                if (c == pos) {
                    q[c] = (int8_t)(neg ? -127 : 127);
                    continue;
                }
                lane = (uint32_t)(n++ % INGOT_CUDA_LANES);
                q[c] = (int8_t)((int32_t)lane_symbol(&s, lane, table) - 128);
                lane_renorm(&s, lane);
            }
            const uint64_t row_block = r * blocks + k;
            if (p->flags & INGOT_CUDA_STORE) {
                uint8_t *o = (uint8_t *)(uintptr_t)p->out + row_block * INGOT_CUDA_Q8_BLOCK_BYTES;
                o[0] = (uint8_t)d16[k];
                o[1] = (uint8_t)(d16[k] >> 8);
                memcpy(o + 2, q, sizeof(q));
            }
            if (p->flags & INGOT_CUDA_MATVEC) {
                const float d = ingot_cuda_f16_f32(d16[k]);
                for (uint32_t c = 0; c < INGOT_CUDA_Q8_BLOCK; c++)
                    rs.acc[c] = fmaf(d * (float)q[c], x[k * INGOT_CUDA_Q8_BLOCK + c], rs.acc[c]);
            }
        }
        if (p->flags & INGOT_CUDA_MATVEC)
            ingot_cuda_row_store(p, b, rs.lo, rs.hi, r, row_reduce(&rs));
    }
    return block_end(&s, bit);
}

void ingot_cuda_reference_run(const ingot_cuda_params *p) {
    uint8_t cells[INGOT_CUDA_BUCKET_SETS * INGOT_CUDA_BUCKET_CELLS];
    uint32_t bases[INGOT_CUDA_BUCKET_SETS * 12];
    ingot_cuda_bucket_tables(cells, bases, 0, 1);
    uint32_t *status = (uint32_t *)(uintptr_t)p->status;
    uint16_t *d16 = p->kind == INGOT_CUDA_KIND_Q8
                        ? malloc((size_t)(p->cols / INGOT_CUDA_Q8_BLOCK + 1) * sizeof(uint16_t))
                        : NULL;
    for (uint64_t w = 0; w < p->launch_blocks; w++) {
        uint64_t b = 0;
        int64_t shift = 0;
        if (!ingot_cuda_launch_block(p, w, &b, &shift))
            continue;
        uint32_t st = p->kind == INGOT_CUDA_KIND_PLAIN   ? decode_plain(p, b, shift)
                      : p->kind == INGOT_CUDA_KIND_DELTA ? decode_delta(p, b)
                      : p->kind == INGOT_CUDA_KIND_Q8    ? (d16 ? decode_q8(p, b, d16)
                                                                : INGOT_CUDA_BAD_TABLE)
                                                         : decode_match(p, b, cells, bases);
        status[b] = st;
    }
    free(d16);
}

/* ---- Walk (ingot_cuda_walk.h): many match payloads, items taken by workers ------------------- */

/** One half-warp of the walk. */
typedef struct {
    int have;                         /* holds an item */
    const ingot_cuda_walk_tensor *wt;
    const ingot_cuda_params *p;
    uint64_t b, lo, hi, i;            /* block, its range, weights decoded */
    int whole_ready;                  /* whole-source waits of the block passed */
    uint64_t checked;                 /* last row unit found ready (+1; 0 none) */
    uint64_t waited;                  /* stalled passes while waiting */
    uint32_t status;
    block_state s;
} walk_worker;

static const ingot_cuda_walk_tensor *walk_tensor(const ingot_cuda_walk *w, uint32_t t) {
    return (const ingot_cuda_walk_tensor *)(uintptr_t)w->tensors + t;
}

static int walk_row_done(const ingot_cuda_walk *w, uint32_t t, uint64_t r) {
    const ingot_cuda_walk_tensor *s = walk_tensor(w, t);
    return ingot_cuda_walk_row_ready(s, (const uint32_t *)(uintptr_t)s->row_parts, r);
}

static int walk_whole_done(const ingot_cuda_walk *w, uint32_t t) {
    const ingot_cuda_walk_tensor *s = walk_tensor(w, t);
    return *(const uint32_t *)(uintptr_t)s->rows_done >= s->rows;
}

/* The block's whole-source waits: every in-batch source of a column-unit target, and the
 * column-read sources of a row-unit target. */
static int walk_whole_ready(const ingot_cuda_walk *w, const ingot_cuda_walk_tensor *wt) {
#ifdef INGOT_CUDA_RED_NOWAIT
    return 1; /* planted red: no waits */
#endif
    for (uint32_t s = 0; s < wt->source_count; s++) {
        uint32_t src = wt->src_wait[s];
        if (src == INGOT_CUDA_WALK_READY || !(wt->axis || (wt->col_sources >> s & 1)))
            continue;
        if (!walk_whole_done(w, src))
            return 0;
    }
    return 1;
}

/* Row unit u's partners (row-read sources in the batch) decoded. */
static int walk_unit_ready(const ingot_cuda_walk *w, const ingot_cuda_walk_tensor *wt,
                           const ingot_cuda_params *p, uint64_t u) {
#ifdef INGOT_CUDA_RED_NOWAIT
    return 1; /* planted red: no waits */
#endif
    uint32_t rec = ((const uint32_t *)(uintptr_t)p->unit_records)[u];
    uint32_t off = ((const uint32_t *)(uintptr_t)p->partner_offsets)[u];
    const unsigned long long *part = (const unsigned long long *)(uintptr_t)p->partners + off;
    for (uint32_t j = 0; j < ingot_cuda_unit_k(rec); j++) {
        uint32_t s = (uint32_t)(part[j] >> 48), src = wt->src_wait[s];
        if (src == INGOT_CUDA_WALK_READY || (wt->col_sources >> s & 1))
            continue;
        if (!walk_row_done(w, src, (uint32_t)part[j]))
            return 0;
    }
    return 1;
}

/* A row's part in this block is decoded: count it, and the row once all its parts are. */
static void walk_row_finish(const ingot_cuda_walk_tensor *wt, uint64_t r) {
    uint32_t *parts = (uint32_t *)(uintptr_t)wt->row_parts;
    if (++parts[r] == ingot_cuda_walk_row_parts(r, wt->cols, wt->block_weights))
        (*(uint32_t *)(uintptr_t)wt->rows_done)++;
}

/* Take the next item. @return 1 taken, 0 none left */
static int walk_take(const ingot_cuda_walk *w, walk_worker *k) {
    uint32_t *next = (uint32_t *)(uintptr_t)w->next;
    if (*next >= w->item_count)
        return 0;
    const uint32_t *item = (const uint32_t *)(uintptr_t)w->items + 2 * (*next)++;
    memset(k, 0, sizeof(*k));
    k->have = 1;
    k->wt = walk_tensor(w, item[0]);
    k->p = (const ingot_cuda_params *)(uintptr_t)k->wt->params;
    k->b = item[1];
    ingot_cuda_block_range(k->p, k->b, &k->lo, &k->hi);
    block_begin(&k->s, k->p, k->b);
    return 1;
}

/* Whether the worker's next step (16 weights) may run; force: a wait gave up. */
static int walk_ready(const ingot_cuda_walk *w, walk_worker *k) {
    if (!k->whole_ready && !(k->whole_ready = walk_whole_ready(w, k->wt)))
        return 0;
    if (k->p->axis)
        return 1;
    uint64_t end = k->i + INGOT_CUDA_MATCH_GROUP < k->hi - k->lo ? k->i + INGOT_CUDA_MATCH_GROUP
                                                                  : k->hi - k->lo;
    for (uint64_t i = k->i; i < end; i++) {
        uint64_t u = (k->lo + i) / k->p->cols;
        if (u + 1 == k->checked)
            continue;
        if (!walk_unit_ready(w, k->wt, k->p, u))
            return 0;
        k->checked = u + 1;
    }
    return 1;
}

/* One step: up to 16 weights, exactly decode_match's per-weight order; rows finished are
 * counted after the step (the kernel's fence, then the counter). */
static void walk_step(walk_worker *k, const uint8_t *cells, const uint32_t *bases) {
    const ingot_cuda_params *p = k->p;
    uint64_t n = k->hi - k->lo;
    uint64_t end = k->i + INGOT_CUDA_MATCH_GROUP < n ? k->i + INGOT_CUDA_MATCH_GROUP : n;
    for (uint64_t i = k->i; i < end; i++) {
        uint64_t pos = k->lo + i, r = pos / p->cols, c = pos % p->cols;
        uint32_t neg = 0, j = (uint32_t)(i % INGOT_CUDA_MATCH_GROUP);
        uint32_t z = ingot_cuda_match_context(p, p->source, cells, bases, p->axis ? c : r,
                                              p->axis ? r : c, &neg);
        uint32_t flip = lane_symbol(&k->s, 2 * j, ingot_cuda_table(p, z));
        lane_renorm(&k->s, 2 * j);
        uint32_t sym = lane_symbol(&k->s, 2 * j + 1, ingot_cuda_table(p, p->zcount + 2 * z + flip));
        lane_renorm(&k->s, 2 * j + 1);
        uint32_t low = ingot_cuda_raw_bits(k->s.v.raw, 5 * i, 5);
        ((uint16_t *)(uintptr_t)p->out)[pos] = (uint16_t)(((flip ^ neg) & 1u) << 15 | sym << 5 | low);
    }
    for (uint64_t i = k->i; i < end; i++) {
        uint64_t pos = k->lo + i;
        if ((pos + 1) % p->cols == 0 || pos + 1 == k->hi)
            walk_row_finish(k->wt, pos / p->cols);
    }
    k->i = end;
    if (k->i == n) {
        ((uint32_t *)(uintptr_t)p->status)[k->b] = block_end(&k->s, 5 * n) | k->status;
        k->have = 0;
    }
}

static uint64_t walk_rand(uint64_t *x) {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    return *x;
}

uint64_t ingot_cuda_reference_walk(const ingot_cuda_walk *w, uint32_t workers, uint64_t seed) {
    uint8_t cells[INGOT_CUDA_BUCKET_SETS * INGOT_CUDA_BUCKET_CELLS];
    uint32_t bases[INGOT_CUDA_BUCKET_SETS * 12];
    ingot_cuda_bucket_tables(cells, bases, 0, 1);
    walk_worker *k = calloc(workers ? workers : 1, sizeof(*k));
    uint64_t stalls = 0, x = seed | 1;
    if (!k || !workers) {
        free(k);
        return ~(uint64_t)0;
    }
    for (;;) {
        int busy = 0, moved = 0;
        for (uint32_t q = 0; q < workers; q++) {
            walk_worker *m = &k[q];
            if (!m->have && !walk_take(w, m))
                continue;
            busy = 1;
            if (seed && walk_rand(&x) % 2)
                continue; /* uneven speeds: this worker sits the pass out */
            if (!walk_ready(w, m))
                continue;
            walk_step(m, cells, bases);
            m->waited = 0;
            moved = 1;
        }
        if (!busy)
            break;
        if (moved)
            continue;
        /* nobody moved: either the coin kept everyone out, or every worker waits */
        int any_ready = 0;
        for (uint32_t q = 0; q < workers && !any_ready; q++)
            any_ready = k[q].have && walk_ready(w, &k[q]);
        if (any_ready)
            continue;
        stalls++;
        for (uint32_t q = 0; q < workers; q++)
            if (k[q].have && ++k[q].waited > w->wait_limit) {
                /* the watchdog: give the wait up, flag the block, decode on */
                k[q].status |= INGOT_CUDA_BAD_WAIT;
                k[q].whole_ready = 1;
                k[q].checked = (k[q].lo + k[q].i) / k[q].p->cols + 1;
                walk_step(&k[q], cells, bases);
                k[q].waited = 0;
            }
    }
    free(k);
    return stalls;
}
