/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_qsa_decode.c
 * @brief Gate for the QSA decode kernels (cuda_kernels/qsa_decode.cu) vs the CPU reference.
 *
 * Synthetic data at the real shapes (16 Q / 2 KV heads of 256, indexer 4 heads of 128,
 * compress 4, budget 512 blocks) at n = 100 (exact shortcut), 3k (both sides of the
 * shortcut edge, tails 0-3) and 40k, plus the tiny model's shapes at every position. Per
 * check position the test runs the real decode sequence through the fc_cuda launchers (KV
 * append, indexer key append per token, score, select, sparse attention + gated combine)
 * and compares with qsa_decode_ref.h:
 *   pooled keys   |d| <= 1e-5 * max|ref row| (+ one f16 step at the value when f16); the
 *                 printed "pool" is the worst |d| over that bound
 *   scores        |d| <= 1e-5 * max|ref|, the reference scoring the keys the device stored
 *   selection     identical sets, except blocks whose reference score is within 1e-3
 *                 (relative) of the budget-th score (the rank-512 tie rule); exact on the
 *                 planted-ties case (equal scores must go to the lower block index)
 *   attention     |d| <= 1e-4 * max|ref| over the rows the device selected, read as the
 *                 device reads them (Q4_0 body, fp16 sink + recent window; f16 / Q8_0 rows)
 *   KV bytes      f16 / Q8_0 / Q8W caches (fc_qsa_kv_append_ctx / _sw_ctx): every row
 *                 byte-identical to the host's rounding / Q8_0 quantization of the same values
 *                 (qsa_decode_ref.h); Q8W also its fp16 sink rows and window ring
 *   Q8W           the Q8_0 body under Q4's fp16 sink / window shadow (fc_qsa_attn_decode_sw_ctx)
 * Times per check (mean of 100 replays after 20 warm-up): the whole sequence, then score,
 * select and attention + combine alone (launch overhead included).
 *
 * Build + run (one K80 die, from foundry/): make USE_CUDA=1 test-qsa-decode
 *   [QSA_SPLIT_LEN=64] [QSA_SCORE_GRID=52] [QSA_CASE=<name substring>]
 * Exit 0 = every check passed, 1 = a check failed, 2 = setup error.
 *
 * @status Working.
 * @issues None
 * @todo None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cuda/fc_cuda.h"
#include "cuda/tests/qsa_decode_ref.h"

#define QSA_MAX_CHECKS 8
#define QSA_WMAX 256       /* FC_KVQ4_WMAX */
#define QSA_SINKMAX 8      /* FC_KVQ4_SINKMAX */
#define QSA_TIMING_REPS 100
#define QSA_TIMING_WARMUP 20
#define QSA_POOL_TOL 1e-5
#define QSA_SCORE_TOL 1e-5
#define QSA_TIE_REL 1e-3
#define QSA_ATTN_TOL 1e-4
#define QSA_PLANT_LO 100
#define QSA_PLANT_N 520
#define QSA_EPS 1e-6f

#define QSA_LAUNCH(call)                                                                  \
    do {                                                                                  \
        if ((call) != 0) {                                                                \
            fprintf(stderr, "%s:%d: %s refused\n", __FILE__, __LINE__, #call);            \
            exit(2);                                                                      \
        }                                                                                 \
    } while (0)

typedef struct {
    const char *name;
    int n_head, n_head_kv, head_dim;
    int n_idx_head, idx_dim, rope_dim, cr, budget_blocks;
    int q4, sink, win, idx_f16, planted;
    int n_tokens;
    int n_checks; /* 0: every position */
    int checks[QSA_MAX_CHECKS];
    int kvt;      /* q4 = 0: the cache format, FC_KV_FP32 / FC_KV_F16 / FC_KV_Q8 / FC_KV_Q8W
                     (sink / win its shadow) */
} QsaCase;

static const QsaCase qsa_cases[] = {
    { "real-n100", 16, 2, 256, 4, 128, 64, 4, 512, 1, 4, 128, 1, 0, 100, 1, { 99 }, FC_KV_FP32 },
    { "real-n3k", 16, 2, 256, 4, 128, 64, 4, 512, 1, 4, 128, 1, 0, 3000, 6,
      { 2049, 2050, 2051, 2052, 2054, 2999 }, FC_KV_FP32 },
    { "real-n40k", 16, 2, 256, 4, 128, 64, 4, 512, 1, 4, 128, 1, 0, 40000, 2, { 39997, 39999 },
      FC_KV_FP32 },
    { "real-n3k-fp32", 16, 2, 256, 4, 128, 64, 4, 512, 0, 0, 0, 0, 0, 3000, 3,
      { 2050, 2053, 2999 }, FC_KV_FP32 },
    { "real-n3k-planted-ties", 16, 2, 256, 4, 128, 64, 4, 512, 1, 4, 128, 1, 1, 3000, 1,
      { 2999 }, FC_KV_FP32 },
    { "tiny-q4", 4, 2, 32, 2, 32, 8, 4, 2, 1, 4, 8, 1, 0, 64, 0, { 0 }, FC_KV_FP32 },
    { "tiny-fp32", 4, 2, 32, 2, 32, 8, 4, 2, 0, 0, 0, 0, 0, 40, 0, { 0 }, FC_KV_FP32 },
    { "real-n3k-f16", 16, 2, 256, 4, 128, 64, 4, 512, 0, 0, 0, 1, 0, 3000, 3,
      { 2050, 2053, 2999 }, FC_KV_F16 },
    { "real-n3k-q8", 16, 2, 256, 4, 128, 64, 4, 512, 0, 0, 0, 1, 0, 3000, 3,
      { 2050, 2053, 2999 }, FC_KV_Q8 },
    { "real-n40k-q8", 16, 2, 256, 4, 128, 64, 4, 512, 0, 0, 0, 1, 0, 40000, 1, { 39999 },
      FC_KV_Q8 },
    { "tiny-f16", 4, 2, 32, 2, 32, 8, 4, 2, 0, 0, 0, 1, 0, 40, 0, { 0 }, FC_KV_F16 },
    { "tiny-q8", 4, 2, 32, 2, 32, 8, 4, 2, 0, 0, 0, 1, 0, 40, 0, { 0 }, FC_KV_Q8 },
    { "tiny-q8w", 4, 2, 32, 2, 32, 8, 4, 2, 0, 4, 8, 1, 0, 64, 0, { 0 }, FC_KV_Q8W },
    { "real-n3k-q8w", 16, 2, 256, 4, 128, 64, 4, 512, 0, 4, 128, 1, 0, 3000, 3,
      { 2050, 2053, 2999 }, FC_KV_Q8W },
};

/* Host data of one case. */
typedef struct {
    float *raw, *k, *v, *q, *z, *qi, *k_gamma, *q_gamma, *freq;
} QsaHost;

/* Device buffers of one case (every field an owned fc_buffer). */
typedef struct {
    fc_buffer *raw, *k_new, *v_new, *k_cache, *v_cache, *k_sink, *v_sink, *k_win, *v_win;
    fc_buffer *positions, *ring, *pool, *scores, *sel, *q, *z, *qi, *k_gamma, *q_gamma, *freq;
    fc_buffer *m, *l, *acc, *out;
} QsaDevice;

static uint64_t qsa_rng = 0x9e3779b97f4a7c15ull;

static float qsa_rand(void) {
    qsa_rng ^= qsa_rng << 13;
    qsa_rng ^= qsa_rng >> 7;
    qsa_rng ^= qsa_rng << 17;
    return (float)((qsa_rng >> 40) & 0xffffff) / (float)0x800000 - 1.0f;
}

static float *qsa_alloc(size_t n) {
    float *x = calloc(n, sizeof(*x));
    if (!x) {
        fprintf(stderr, "out of host memory\n");
        exit(2);
    }
    return x;
}

static float *qsa_fill(size_t n, float scale, float offset) {
    float *x = qsa_alloc(n);
    for (size_t i = 0; i < n; i++)
        x[i] = offset + scale * qsa_rand();
    return x;
}

/* Device copy of src, or zeros when src is NULL. */
static fc_buffer *qsa_upload(fc_cuda_ctx *ctx, const void *src, size_t bytes) {
    fc_buffer *b = fc_buffer_alloc_ctx(ctx, bytes);
    void *zeros = src ? NULL : calloc(1, bytes);
    if (!b || (!src && !zeros)) {
        fprintf(stderr, "allocation of %zu bytes failed\n", bytes);
        exit(2);
    }
    fc_buffer_from_cpu_n(b, src ? src : zeros, bytes);
    free(zeros);
    return b;
}

static int qsa_env_int(const char *name, int def) {
    const char *s = getenv(name);
    return s ? atoi(s) : def;
}

/* Planted ties: QSA_PLANT_N blocks whose raw keys all equal one vector aligned with
 * indexer head 0 at position p and zero on the rotary dims, so their pooled keys (and
 * scores) are identical and rank above every random block. */
static void qsa_plant(const QsaCase *c, QsaHost *h, int p) {
    const int dim = c->idx_dim;
    float *q0 = qsa_alloc((size_t)c->n_idx_head * dim);
    memcpy(q0, h->qi, (size_t)c->n_idx_head * dim * sizeof(*q0));
    qsa_ref_index_query(q0, c->n_idx_head, dim, c->rope_dim, h->q_gamma, h->freq, QSA_EPS, p);
    for (int b = QSA_PLANT_LO; b < QSA_PLANT_LO + QSA_PLANT_N; b++)
        for (int j = 0; j < c->cr; j++)
            for (int e = 0; e < dim; e++)
                h->raw[(size_t)(b * c->cr + j) * dim + e] =
                    e < c->rope_dim ? 0.0f : q0[e] / h->k_gamma[e];
    free(q0);
}

static void qsa_make_host(const QsaCase *c, QsaHost *h, float theta) {
    const size_t kv = (size_t)c->n_tokens * c->n_head_kv * c->head_dim;
    h->raw = qsa_fill((size_t)c->n_tokens * c->idx_dim, 1.0f, 0.0f);
    h->k = qsa_fill(kv, 1.0f, 0.0f);
    h->v = qsa_fill(kv, 1.0f, 0.0f);
    h->q = qsa_fill((size_t)c->n_head * c->head_dim, 3.0f, 0.0f);
    h->z = qsa_fill((size_t)c->n_head * c->head_dim, 2.0f, 0.0f);
    h->qi = qsa_fill((size_t)c->n_idx_head * c->idx_dim, 1.0f, 0.0f);
    h->k_gamma = qsa_fill((size_t)c->idx_dim, 0.25f, 1.0f);
    h->q_gamma = qsa_fill((size_t)c->idx_dim, 0.25f, 1.0f);
    h->freq = qsa_alloc((size_t)c->rope_dim / 2);
    for (int i = 0; i < c->rope_dim / 2; i++)
        h->freq[i] = powf(theta, -2.0f * (float)i / (float)c->rope_dim);
    if (c->planted)
        qsa_plant(c, h, c->checks[0]);
}

static void qsa_make_device(fc_cuda_ctx *ctx, const QsaCase *c, const QsaHost *h, QsaDevice *d,
                            int splits) {
    const int n = c->n_tokens, hd = c->head_dim, nkv = c->n_head_kv;
    const size_t kv = (size_t)n * nkv * hd;
    const size_t row = c->q4 ? (size_t)(hd / QSA_REF_Q4_BLK) * QSA_REF_Q4_BLK_BYTES
                             : fc_kv_row_bytes(c->kvt, hd);
    int *positions = malloc((size_t)n * sizeof(*positions));
    if (!positions)
        exit(2);
    for (int t = 0; t < n; t++)
        positions[t] = t;
    d->raw = qsa_upload(ctx, h->raw, (size_t)n * c->idx_dim * sizeof(float));
    d->k_new = qsa_upload(ctx, h->k, kv * sizeof(float));
    d->v_new = qsa_upload(ctx, h->v, kv * sizeof(float));
    d->k_cache = qsa_upload(ctx, NULL, (size_t)nkv * n * row);
    d->v_cache = qsa_upload(ctx, NULL, (size_t)nkv * n * row);
    d->k_sink = qsa_upload(ctx, NULL, (size_t)nkv * QSA_SINKMAX * hd * 2);
    d->v_sink = qsa_upload(ctx, NULL, (size_t)nkv * QSA_SINKMAX * hd * 2);
    d->k_win = qsa_upload(ctx, NULL, (size_t)nkv * QSA_WMAX * hd * 2);
    d->v_win = qsa_upload(ctx, NULL, (size_t)nkv * QSA_WMAX * hd * 2);
    d->positions = qsa_upload(ctx, positions, (size_t)n * sizeof(int));
    d->ring = qsa_upload(ctx, NULL, (size_t)c->cr * c->idx_dim * sizeof(float));
    d->pool = qsa_upload(ctx, NULL, (size_t)(n / c->cr + 1) * c->idx_dim * sizeof(float));
    d->scores = qsa_upload(ctx, NULL, (size_t)(n / c->cr + 1) * sizeof(float));
    d->sel = qsa_upload(ctx, NULL, (size_t)c->budget_blocks * sizeof(int));
    d->q = qsa_upload(ctx, h->q, (size_t)c->n_head * hd * sizeof(float));
    d->z = qsa_upload(ctx, h->z, (size_t)c->n_head * hd * sizeof(float));
    d->qi = qsa_upload(ctx, h->qi, (size_t)c->n_idx_head * c->idx_dim * sizeof(float));
    d->k_gamma = qsa_upload(ctx, h->k_gamma, (size_t)c->idx_dim * sizeof(float));
    d->q_gamma = qsa_upload(ctx, h->q_gamma, (size_t)c->idx_dim * sizeof(float));
    d->freq = qsa_upload(ctx, h->freq, (size_t)c->rope_dim / 2 * sizeof(float));
    d->m = qsa_upload(ctx, NULL, (size_t)c->n_head * splits * sizeof(float));
    d->l = qsa_upload(ctx, NULL, (size_t)c->n_head * splits * sizeof(float));
    d->acc = qsa_upload(ctx, NULL, (size_t)c->n_head * splits * hd * sizeof(float));
    d->out = qsa_upload(ctx, NULL, (size_t)c->n_head * hd * sizeof(float));
    free(positions);
}

static void qsa_free_device(QsaDevice *d) {
    fc_buffer **all = (fc_buffer **)d;
    for (size_t i = 0; i < sizeof(*d) / sizeof(*all); i++)
        fc_buffer_free(all[i]);
    memset(d, 0, sizeof(*d));
}

static void qsa_free_host(QsaHost *h) {
    free(h->raw);
    free(h->k);
    free(h->v);
    free(h->q);
    free(h->z);
    free(h->qi);
    free(h->k_gamma);
    free(h->q_gamma);
    free(h->freq);
    memset(h, 0, sizeof(*h));
}

static fc_buffer *qsa_view(fc_buffer *base, size_t off) {
    fc_buffer *v = fc_buffer_offset_view(base, off);
    if (!v) {
        fprintf(stderr, "view at %zu failed\n", off);
        exit(2);
    }
    return v;
}

/* Append KV rows [from, to] and the indexer keys of positions [from, to]. */
static void qsa_append(fc_cuda_ctx *ctx, const QsaCase *c, QsaDevice *d, int from, int to) {
    const int nkv = c->n_head_kv, hd = c->head_dim, npos = to - from + 1;
    const size_t off = (size_t)from * nkv * hd * sizeof(float);
    fc_buffer *k_new = qsa_view(d->k_new, off), *v_new = qsa_view(d->v_new, off);
    if (c->q4)
        fc_attn_kv_append_q4_ctx(ctx, k_new, v_new, d->k_cache, d->v_cache, d->k_sink,
                                 d->v_sink, d->k_win, d->v_win, nkv, hd, c->n_tokens, from,
                                 npos, c->sink, c->win);
    else if (c->kvt == FC_KV_Q8W)
        QSA_LAUNCH(fc_qsa_kv_append_sw_ctx(ctx, k_new, v_new, d->k_cache, d->v_cache, d->k_sink,
                                           d->v_sink, d->k_win, d->v_win, nkv, hd, c->n_tokens,
                                           from, npos, c->sink, c->win, c->kvt));
    else
        QSA_LAUNCH(fc_qsa_kv_append_ctx(ctx, k_new, v_new, d->k_cache, d->v_cache, nkv, hd,
                                        c->n_tokens, from, npos, c->kvt));
    fc_buffer_free_view(k_new);
    fc_buffer_free_view(v_new);
    for (int p = from; p <= to; p++) {
        fc_buffer *ki = qsa_view(d->raw, (size_t)p * c->idx_dim * sizeof(float));
        fc_buffer *pos = qsa_view(d->positions, (size_t)p * sizeof(int));
        QSA_LAUNCH(fc_qsa_idx_key_append_ctx(ctx, ki, d->ring, d->pool, c->idx_f16,
                                             d->k_gamma, d->freq, pos, c->idx_dim, c->rope_dim,
                                             c->cr, QSA_EPS));
        fc_buffer_free_view(ki);
        fc_buffer_free_view(pos);
    }
}

enum { QSA_STAGE_SCORE = 1, QSA_STAGE_SELECT = 2, QSA_STAGE_ATTN = 4, QSA_STAGE_ALL = 7 };

/* The per-token decode sequence at position p (the stages in the mask): score, select,
 * attention + gated combine. */
static void qsa_decode(fc_cuda_ctx *ctx, const QsaCase *c, QsaDevice *d, fc_buffer *pos,
                       int split_len, int score_grid, int stages) {
    const float scale = 1.0f / sqrtf((float)c->head_dim);
    if (stages & QSA_STAGE_SCORE)
        QSA_LAUNCH(fc_qsa_idx_score_ctx(ctx, d->qi, d->q_gamma, d->freq, d->pool, c->idx_f16,
                                        d->scores, pos, c->n_idx_head, c->idx_dim, c->rope_dim,
                                        c->cr, c->budget_blocks, QSA_EPS, score_grid));
    if (stages & QSA_STAGE_SELECT)
        QSA_LAUNCH(fc_qsa_select_topk_ctx(ctx, d->scores, d->sel, pos, c->cr,
                                          c->budget_blocks));
    if (!(stages & QSA_STAGE_ATTN))
        return;
    if (c->q4)
        QSA_LAUNCH(fc_qsa_attn_decode_q4_ctx(ctx, d->q, d->z, d->k_cache, d->v_cache, d->k_sink,
                                             d->v_sink, d->k_win, d->v_win, d->sel, pos, d->m,
                                             d->l, d->acc, d->out, c->n_head, c->n_head_kv,
                                             c->head_dim, c->n_tokens, c->cr, c->budget_blocks,
                                             split_len, c->sink, c->win, scale));
    else if (c->kvt == FC_KV_Q8W)
        QSA_LAUNCH(fc_qsa_attn_decode_sw_ctx(ctx, d->q, d->z, d->k_cache, d->v_cache, d->k_sink,
                                             d->v_sink, d->k_win, d->v_win, d->sel, pos, d->m,
                                             d->l, d->acc, d->out, c->n_head, c->n_head_kv,
                                             c->head_dim, c->n_tokens, c->cr, c->budget_blocks,
                                             split_len, c->sink, c->win, scale, c->kvt));
    else
        QSA_LAUNCH(fc_qsa_attn_decode_kvt_ctx(ctx, d->q, d->z, d->k_cache, d->v_cache, d->sel,
                                              pos, d->m, d->l, d->acc, d->out, c->n_head,
                                              c->n_head_kv, c->head_dim, c->n_tokens, c->cr,
                                              c->budget_blocks, split_len, scale, c->kvt));
}

/* Mean microseconds of the given stages over QSA_TIMING_REPS replays, after
 * QSA_TIMING_WARMUP untimed ones (the die leaves its idle clocks). */
static double qsa_time_stages(fc_cuda_ctx *ctx, const QsaCase *c, QsaDevice *d, fc_buffer *pos,
                              int split_len, int score_grid, int stages) {
    struct timespec t0, t1;
    for (int r = 0; r < QSA_TIMING_WARMUP; r++)
        qsa_decode(ctx, c, d, pos, split_len, score_grid, stages);
    fc_sync_ctx(ctx);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < QSA_TIMING_REPS; r++)
        qsa_decode(ctx, c, d, pos, split_len, score_grid, stages);
    fc_sync_ctx(ctx);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 +
                      (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
    return us / QSA_TIMING_REPS;
}

/* Spacing of binary16 values at |x| (the rounding step an f16 store can add). */
static double qsa_f16_step(float x) {
    const uint16_t h = (uint16_t)(qsa_ref_f32_to_f16(fabsf(x)) & 0x7fffu);
    if (h >= 0x7bffu)
        return 32.0;
    return (double)qsa_ref_f16_to_f32((uint16_t)(h + 1)) - (double)qsa_ref_f16_to_f32(h);
}

/* Pooled keys of every complete block vs the reference; dev gets the device keys as floats
 * (the scores are referenced against what the device stored). *worst is the largest error
 * over its bound: fp32 QSA_POOL_TOL * max|ref row|; f16 that plus one f16 step at the value,
 * since an fp32 difference within tolerance can still round to the neighbouring f16 value. */
static int qsa_check_pool(const QsaCase *c, const QsaHost *h, const QsaDevice *d, int n_blocks,
                          float *dev, double *worst) {
    const int dim = c->idx_dim;
    const size_t n = (size_t)n_blocks * dim;
    float *ref = qsa_alloc((size_t)dim);
    if (c->idx_f16) {
        uint16_t *bits = malloc(n * sizeof(*bits));
        if (!bits)
            exit(2);
        fc_buffer_to_cpu_n(d->pool, bits, n * sizeof(*bits));
        for (size_t i = 0; i < n; i++)
            dev[i] = qsa_ref_f16_to_f32(bits[i]);
        free(bits);
    } else {
        fc_buffer_to_cpu_n(d->pool, dev, n * sizeof(float));
    }
    int bad = 0;
    *worst = 0.0;
    for (int b = 0; b < n_blocks; b++) {
        qsa_ref_pool_key(h->raw, b, dim, c->rope_dim, c->cr, h->k_gamma, h->freq, 1e-6f,
                         c->idx_f16, ref);
        float rmax = 0.0f;
        for (int e = 0; e < dim; e++)
            rmax = fmaxf(rmax, fabsf(ref[e]));
        for (int e = 0; e < dim; e++) {
            const double bound = QSA_POOL_TOL * (rmax > 0 ? rmax : 1.0f) +
                                 (c->idx_f16 ? qsa_f16_step(ref[e]) : 0.0);
            const double diff = fabs((double)dev[(size_t)b * dim + e] - ref[e]);
            const double err = diff == diff ? diff / bound : INFINITY;
            if (err > *worst)
                *worst = err;
            if (err > 1.0)
                bad++;
        }
    }
    free(ref);
    return bad;
}

/* Scores and selection vs the reference. Fills ref order (best first) and the device's
 * selected blocks. Returns failures. */
static int qsa_check_select(const QsaCase *c, const QsaHost *h, const QsaDevice *d, int p,
                            int n_blocks, const float *dev_pool, int *dev_sel, int *n_diff,
                            double *score_err, double *margin) {
    const int dim = c->idx_dim, K = c->budget_blocks;
    float *qi = qsa_alloc((size_t)c->n_idx_head * dim);
    float *ref_s = qsa_alloc((size_t)n_blocks), *dev_s = qsa_alloc((size_t)n_blocks);
    int *order = malloc((size_t)n_blocks * sizeof(*order));
    char *in_ref = calloc((size_t)n_blocks, 1), *in_dev = calloc((size_t)n_blocks, 1);
    if (!order || !in_ref || !in_dev)
        exit(2);
    memcpy(qi, h->qi, (size_t)c->n_idx_head * dim * sizeof(*qi));
    qsa_ref_index_query(qi, c->n_idx_head, dim, c->rope_dim, h->q_gamma, h->freq, 1e-6f, p);
    float smax = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        ref_s[b] = qsa_ref_score(qi, dev_pool + (size_t)b * dim, c->n_idx_head, dim);
        smax = fmaxf(smax, fabsf(ref_s[b]));
    }
    fc_buffer_to_cpu_n(d->scores, dev_s, (size_t)n_blocks * sizeof(float));
    fc_buffer_to_cpu_n(d->sel, dev_sel, (size_t)K * sizeof(int));
    int bad = 0;
    *score_err = 0.0;
    for (int b = 0; b < n_blocks; b++) {
        const double err = fabs((double)dev_s[b] - ref_s[b]) / (smax > 0 ? smax : 1.0f);
        if (err > *score_err)
            *score_err = err;
    }
    if (*score_err > QSA_SCORE_TOL)
        bad++;
    for (int k = 0; k < K; k++) {
        const int b = dev_sel[k];
        if (b < 0 || b >= n_blocks || (k > 0 && b <= dev_sel[k - 1])) {
            fprintf(stderr, "  sel[%d] = %d out of order or range\n", k, b);
            bad++;
            break;
        }
        in_dev[b] = 1;
    }
    qsa_ref_rank(ref_s, n_blocks, order);
    const float thr = ref_s[order[K - 1]];
    *margin = (double)(thr - ref_s[order[K]]) / (thr != 0.0f ? fabsf(thr) : 1.0f);
    for (int k = 0; k < K; k++)
        in_ref[order[k]] = 1;
    *n_diff = 0;
    for (int b = 0; b < n_blocks; b++) {
        if (in_ref[b] == in_dev[b])
            continue;
        (*n_diff)++;
        const int tie = fabs((double)ref_s[b] - thr) <= QSA_TIE_REL * fabs((double)thr);
        if (c->planted || !tie) {
            fprintf(stderr, "  block %d: ref %s, device %s, score %.9g vs rank-%d %.9g\n", b,
                    in_ref[b] ? "in" : "out", in_dev[b] ? "in" : "out", ref_s[b], K, thr);
            bad++;
        }
    }
    if (c->planted && ref_s[order[K - 1]] != ref_s[order[K]]) {
        fprintf(stderr, "  planted ties do not straddle rank %d\n", K);
        bad++;
    }
    free(qi);
    free(ref_s);
    free(dev_s);
    free(order);
    free(in_ref);
    free(in_dev);
    return bad;
}

/* Value of K or V element (r, head g, e) as the device reads it at query position p. */
static float qsa_kv_value(const QsaCase *c, const float *src, const unsigned char *cache,
                          int r, int g, int e, int p) {
    const int hd = c->head_dim;
    const float x = src[((size_t)r * c->n_head_kv + g) * hd + e];
    if (!c->q4 && c->kvt == FC_KV_F16)
        return qsa_ref_round_f16(x);
    if (!c->q4 && c->kvt == FC_KV_Q8W && (r < c->sink || (c->win > 0 && r > p - c->win)))
        return qsa_ref_round_f16(x);
    if (!c->q4 && (c->kvt == FC_KV_Q8 || c->kvt == FC_KV_Q8W))
        return qsa_ref_q8_elem(cache + ((size_t)g * c->n_tokens + r) * fc_kv_row_bytes(c->kvt, hd),
                               e);
    if (!c->q4)
        return x;
    if (r < c->sink || (c->win > 0 && r > p - c->win))
        return qsa_ref_round_f16(x);
    const size_t row = (size_t)(hd / QSA_REF_Q4_BLK) * QSA_REF_Q4_BLK_BYTES;
    return qsa_ref_q4_elem(cache + ((size_t)g * c->n_tokens + r) * row, e);
}

/* Rows 0..p of the device's f16 / Q8_0 K and V caches against the host's rounding /
 * quantization of the same values. Returns the count of differing rows (printed). */
static int qsa_check_kv_bytes(const QsaCase *c, const QsaHost *h, const unsigned char *kc,
                              const unsigned char *vc, int p) {
    const int hd = c->head_dim, nkv = c->n_head_kv;
    const size_t row = fc_kv_row_bytes(c->kvt, hd);
    unsigned char want[1024 * 2];
    int bad = 0;
    for (int kv = 0; kv < 2; kv++)
        for (int g = 0; g < nkv; g++)
            for (int r = 0; r <= p; r++) {
                const float *x = (kv ? h->v : h->k) + ((size_t)r * nkv + g) * hd;
                if (c->kvt == FC_KV_Q8 || c->kvt == FC_KV_Q8W)
                    qsa_ref_q8_row(x, hd, want);
                else
                    for (int e = 0; e < hd; e++) {
                        const uint16_t b = qsa_ref_f32_to_f16(x[e]);
                        want[2 * e] = (unsigned char)(b & 0xffu);
                        want[2 * e + 1] = (unsigned char)(b >> 8);
                    }
                bad += memcmp(want, (kv ? vc : kc) + ((size_t)g * c->n_tokens + r) * row, row) != 0;
            }
    if (bad)
        printf("%-22s p=%-6d KV bytes: %d row(s) differ from the host's\n", c->name, p, bad);
    return bad;
}

/* Q8W: the fp16 sink rows (positions < sink) and the window ring (positions p - WMAX + 1 .. p,
 * slot r % WMAX) against the host's f16 rounding. Returns the count of differing rows. */
static int qsa_check_shadow(const QsaCase *c, const QsaHost *h, const QsaDevice *d, int p) {
    const int hd = c->head_dim, nkv = c->n_head_kv;
    const size_t sink_n = (size_t)nkv * QSA_SINKMAX * hd, win_n = (size_t)nkv * QSA_WMAX * hd;
    uint16_t *sk = malloc(sink_n * 2), *sv = malloc(sink_n * 2);
    uint16_t *wk = malloc(win_n * 2), *wv = malloc(win_n * 2);
    if (!sk || !sv || !wk || !wv)
        exit(2);
    fc_buffer_to_cpu_n(d->k_sink, sk, sink_n * 2);
    fc_buffer_to_cpu_n(d->v_sink, sv, sink_n * 2);
    fc_buffer_to_cpu_n(d->k_win, wk, win_n * 2);
    fc_buffer_to_cpu_n(d->v_win, wv, win_n * 2);
    int bad = 0;
    for (int kv = 0; kv < 2; kv++)
        for (int g = 0; g < nkv; g++)
            for (int r = 0; r <= p; r++) {
                const float *x = (kv ? h->v : h->k) + ((size_t)r * nkv + g) * hd;
                const uint16_t *s = r < c->sink ? (kv ? sv : sk) + ((size_t)g * QSA_SINKMAX + r) * hd
                                                : NULL;
                const uint16_t *w = (kv ? wv : wk) + ((size_t)g * QSA_WMAX + r % QSA_WMAX) * hd;
                int differ = 0;
                for (int e = 0; e < hd; e++) {
                    const uint16_t b = qsa_ref_f32_to_f16(x[e]);
                    differ |= r < c->sink && s[e] != b;
                    differ |= c->win > 0 && r > p - QSA_WMAX && w[e] != b;
                }
                bad += differ;
            }
    if (bad)
        printf("%-22s p=%-6d shadow: %d row(s) differ from the host's\n", c->name, p, bad);
    free(sk);
    free(sv);
    free(wk);
    free(wv);
    return bad;
}

/* Attention output vs the reference over the device-selected rows. */
static int qsa_check_attn(const QsaCase *c, const QsaHost *h, const QsaDevice *d, int p,
                          const int *dev_sel, double *attn_err) {
    const int hd = c->head_dim, nkv = c->n_head_kv, nh = c->n_head;
    const int max_rows = c->budget_blocks * c->cr + c->cr - 1;
    int *rows = malloc((size_t)(p + 1 > max_rows ? p + 1 : max_rows) * sizeof(*rows));
    if (!rows)
        exit(2);
    const int n_rows = qsa_ref_rows(p, c->cr, c->budget_blocks, dev_sel, rows);
    unsigned char *kc = NULL, *vc = NULL;
    if (c->q4 || c->kvt != FC_KV_FP32) {
        const size_t bytes = (size_t)nkv * c->n_tokens *
                             (c->q4 ? (size_t)(hd / QSA_REF_Q4_BLK) * QSA_REF_Q4_BLK_BYTES
                                    : fc_kv_row_bytes(c->kvt, hd));
        kc = malloc(bytes);
        vc = malloc(bytes);
        if (!kc || !vc)
            exit(2);
        fc_buffer_to_cpu_n(d->k_cache, kc, bytes);
        fc_buffer_to_cpu_n(d->v_cache, vc, bytes);
    }
    float *kr = qsa_alloc((size_t)n_rows * nkv * hd), *vr = qsa_alloc((size_t)n_rows * nkv * hd);
    for (int j = 0; j < n_rows; j++)
        for (int g = 0; g < nkv; g++)
            for (int e = 0; e < hd; e++) {
                kr[((size_t)j * nkv + g) * hd + e] = qsa_kv_value(c, h->k, kc, rows[j], g, e, p);
                vr[((size_t)j * nkv + g) * hd + e] = qsa_kv_value(c, h->v, vc, rows[j], g, e, p);
            }
    float *ref = qsa_alloc((size_t)nh * hd), *dev = qsa_alloc((size_t)nh * hd);
    float *w = qsa_alloc((size_t)n_rows);
    qsa_ref_attend(h->q, h->z, kr, vr, n_rows, nh, nkv, hd, w, ref);
    fc_buffer_to_cpu_n(d->out, dev, (size_t)nh * hd * sizeof(float));
    float rmax = 0.0f;
    for (int i = 0; i < nh * hd; i++)
        rmax = fmaxf(rmax, fabsf(ref[i]));
    *attn_err = 0.0;
    for (int i = 0; i < nh * hd; i++) {
        const double err = fabs((double)dev[i] - ref[i]) / (rmax > 0 ? rmax : 1.0f);
        if (err > *attn_err || err != err)
            *attn_err = err != err ? INFINITY : err;
    }
    /* f16 / Q8_0: the device's rows of positions 0..p, byte for byte (a wrong byte counts
     * as an infinite attention error) */
    if (!c->q4 && c->kvt != FC_KV_FP32 && qsa_check_kv_bytes(c, h, kc, vc, p) != 0)
        *attn_err = INFINITY;
    if (c->kvt == FC_KV_Q8W && qsa_check_shadow(c, h, d, p) != 0)
        *attn_err = INFINITY;
    free(rows);
    free(kc);
    free(vc);
    free(kr);
    free(vr);
    free(ref);
    free(dev);
    free(w);
    return *attn_err > QSA_ATTN_TOL;
}

static int qsa_run_case(fc_cuda_ctx *ctx, const QsaCase *c, int split_len, int score_grid) {
    QsaHost h;
    QsaDevice d;
    const int splits = fc_qsa_attn_splits(c->cr, c->budget_blocks, split_len);
    memset(&h, 0, sizeof(h));
    memset(&d, 0, sizeof(d));
    qsa_make_host(c, &h, 1e7f);
    qsa_make_device(ctx, c, &h, &d, splits);
    float *dev_pool = qsa_alloc((size_t)(c->n_tokens / c->cr + 1) * c->idx_dim);
    int *dev_sel = calloc((size_t)c->budget_blocks, sizeof(*dev_sel));
    if (!dev_sel)
        exit(2);
    const int n_checks = c->n_checks ? c->n_checks : c->n_tokens;
    int bad_case = 0, done = 0;
    for (int ci = 0; ci < n_checks; ci++) {
        const int p = c->n_checks ? c->checks[ci] : ci;
        const int n_blocks = (p + 1) / c->cr, dense = n_blocks <= c->budget_blocks;
        fc_buffer *pos = qsa_view(d.positions, (size_t)p * sizeof(int));
        qsa_append(ctx, c, &d, done, p);
        done = p + 1;
        qsa_decode(ctx, c, &d, pos, split_len, score_grid, QSA_STAGE_ALL);
        fc_sync_ctx(ctx);
        double pool_err = 0.0, score_err = 0.0, margin = 0.0, attn_err = 0.0;
        int n_diff = 0, bad = qsa_check_pool(c, &h, &d, n_blocks, dev_pool, &pool_err);
        if (!dense)
            bad += qsa_check_select(c, &h, &d, p, n_blocks, dev_pool, dev_sel, &n_diff,
                                    &score_err, &margin);
        bad += qsa_check_attn(c, &h, &d, p, dev_sel, &attn_err);
        double us[4] = { 0.0, 0.0, 0.0, 0.0 };
        static const int stage_sets[4] = { QSA_STAGE_ALL, QSA_STAGE_SCORE, QSA_STAGE_SELECT,
                                           QSA_STAGE_ATTN };
        for (int s = 0; c->n_checks && s < 4; s++)
            us[s] = qsa_time_stages(ctx, c, &d, pos, split_len, score_grid, stage_sets[s]);
        fc_buffer_free_view(pos);
        if (c->n_checks || bad)
            printf("%-22s p=%-6d %s pool %.3g score %.3g sel diff %d (margin %.3g) attn %.3g  "
                   "us all %.1f score %.1f select %.1f attn %.1f  %s\n",
                   c->name, p, dense ? "dense " : "select", pool_err, score_err, n_diff, margin,
                   attn_err, us[0], us[1], us[2], us[3], bad ? "FAIL" : "ok");
        bad_case += bad != 0;
    }
    if (!c->n_checks)
        printf("%-22s every position 0..%d: %d failing\n", c->name, c->n_tokens - 1, bad_case);
    free(dev_pool);
    free(dev_sel);
    qsa_free_device(&d);
    qsa_free_host(&h);
    return bad_case;
}

int main(void) {
    if (fc_init_on(0) != 0) {
        fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    fc_cuda_ctx *ctx = fc_default_ctx();
    if (!fc_qsa_decode_available_ctx(ctx) || !fc_attn_flash_q4_available_ctx(ctx) ||
        !fc_qsa_kv_available_ctx(ctx, FC_KV_F16) || !fc_qsa_kv_available_ctx(ctx, FC_KV_Q8) ||
        !fc_qsa_kv_available_ctx(ctx, FC_KV_Q8W)) {
        fprintf(stderr, "QSA decode, Q4 KV or f16 / Q8_0 / Q8W KV kernels missing from the PTX\n");
        return 2;
    }
    const int split_len = qsa_env_int("QSA_SPLIT_LEN", 64);
    const int score_grid = qsa_env_int("QSA_SCORE_GRID", 52);
    const char *only = getenv("QSA_CASE");
    if (fc_qsa_attn_splits(4, 1, split_len) < 0 || score_grid <= 0) {
        fprintf(stderr, "QSA_SPLIT_LEN must be a positive multiple of 16, QSA_SCORE_GRID > 0\n");
        return 2;
    }
    printf("split_len %d score_grid %d\n", split_len, score_grid);
    int bad = 0;
    for (size_t i = 0; i < sizeof(qsa_cases) / sizeof(qsa_cases[0]); i++)
        if (!only || strstr(qsa_cases[i].name, only))
            bad += qsa_run_case(ctx, &qsa_cases[i], split_len, score_grid);
    printf("%s: %d failing check(s)\n", bad ? "FAIL" : "PASS", bad);
    fc_free();
    return bad ? 1 : 0;
}
