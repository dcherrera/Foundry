/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_qsa_attn_rows.c
 * @brief fc_qsa_attn_decode_rows_ctx vs one fc_qsa_attn_decode_kvt_ctx per row, byte for byte
 *        (ONE K80 die).
 * @status complete
 * @issues none
 * @todo none
 *
 * n = 1..4 decode rows, each its own sequence: own f16 / Q8_0 K and V caches, q, gate z,
 * selection and position. Positions mix the dense shortcut (n_blocks <= budget), exactly the
 * budget and past it (a random ascending selection, plus the tail tokens). The rows launch must
 * give every row's gated output, and its split partials m / l / acc, the bytes of that row's own
 * one-row launch. Shape: one K80 die of Qwen4 at TP2 (8 q heads, 1 kv head, head_dim 256,
 * cr 4, budget 512 blocks, split 64). Then the time of n one-row launches vs one rows launch.
 * Red: QSA_ROWS_RED=1 hands rows 0 and 1 each other's selection in the rows launch (row 0 is
 * past the budget): the test must FAIL.
 *
 * Build: make USE_CUDA=1 test-qsa-attn-rows
 */

#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define QR_NH 8
#define QR_NKV 1
#define QR_HD 256
#define QR_CR 4
#define QR_BUDGET 512
#define QR_SPLIT 64
#define QR_CAP 8192
#define QR_ITERS 21

static uint32_t g_rng = 0x6a09e667u;

static uint32_t rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static float rndf(float lo, float hi) { return lo + (hi - lo) * (float)(rnd() >> 8) / 16777216.0f; }

static uint16_t f16_bits(float f)   /* |f| < 65504, round to nearest even; normal or 0 */
{
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int)((u >> 23) & 0xFF) - 127 + 15;
    if (exp <= 0)
        return (uint16_t)sign;
    uint32_t m = u & 0x7FFFFFu, h = ((uint32_t)exp << 10) | (m >> 13);
    const uint32_t rest = m & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u)))
        h++;
    return (uint16_t)(sign | h);
}

/* A cache of QR_CAP rows of kv_type: f16 values in [-1, 1), or Q8_0 blocks (scale, codes). */
static fc_buffer *cache_new(int kv_type)
{
    const size_t rb = fc_kv_row_bytes(kv_type, QR_HD), n = (size_t)QR_NKV * QR_CAP * rb;
    unsigned char *h = malloc(n);
    for (size_t r = 0; r < (size_t)QR_NKV * QR_CAP; r++) {
        unsigned char *row = h + r * rb;
        if (kv_type == FC_KV_F16) {
            for (int e = 0; e < QR_HD; e++) {
                const uint16_t b = f16_bits(rndf(-1.0f, 1.0f));
                memcpy(row + 2 * e, &b, 2);
            }
        } else {
            for (int blk = 0; blk < QR_HD / 32; blk++) {
                const uint16_t d = f16_bits(rndf(0.001f, 0.02f));
                memcpy(row + 34 * blk, &d, 2);
                for (int i = 0; i < 32; i++)
                    row[34 * blk + 2 + i] = (unsigned char)(rnd() & 0xFF);
            }
        }
    }
    fc_buffer *b = fc_buffer_alloc(n);
    if (b)
        fc_buffer_from_cpu_n(b, h, n);
    free(h);
    return b;
}

static fc_buffer *floats_new(size_t n, float lo, float hi)
{
    float *h = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        h[i] = rndf(lo, hi);
    fc_buffer *b = fc_buffer_alloc(n * sizeof(float));
    if (b)
        fc_buffer_from_cpu_n(b, h, n * sizeof(float));
    free(h);
    return b;
}

/* QR_BUDGET ascending block ids below n_blocks (when past the budget), else zeros. */
static fc_buffer *sel_new(int pos)
{
    const int nb = (pos + 1) / QR_CR;
    int *h = calloc(QR_BUDGET, sizeof(int));
    if (nb > QR_BUDGET) {
        int k = 0;
        for (int b = 0; b < nb && k < QR_BUDGET; b++)   /* keep b with the odds still needed */
            if ((int)(rnd() % (uint32_t)(nb - b)) < QR_BUDGET - k)
                h[k++] = b;
    }
    fc_buffer *s = fc_buffer_alloc(QR_BUDGET * sizeof(int));
    if (s)
        fc_buffer_from_cpu_n(s, h, QR_BUDGET * sizeof(int));
    free(h);
    return s;
}

static int same_bytes(fc_buffer *a, size_t a_off, fc_buffer *b, size_t b_off, size_t n,
                      const char *what, int row)
{
    unsigned char *x = malloc(a_off + n), *y = malloc(b_off + n);
    fc_buffer_to_cpu_n(a, x, a_off + n);
    fc_buffer_to_cpu_n(b, y, b_off + n);
    const int ok = memcmp(x + a_off, y + b_off, n) == 0;
    if (!ok)
        printf("    row %d: %s differs\n", row, what);
    free(x);
    free(y);
    return ok;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static int run_case(int n, int kv_type, const int *positions, int red)
{
    fc_cuda_ctx *c = fc_default_ctx();
    const int splits = fc_qsa_attn_splits(QR_CR, QR_BUDGET, QR_SPLIT);
    const size_t nq = (size_t)QR_NH * QR_HD, part = (size_t)QR_NH * splits;
    const float scale = 1.0f / sqrtf((float)QR_HD);
    fc_buffer *q[4], *z[4], *k[4], *v[4], *sel[4], *pos[4];
    for (int r = 0; r < n; r++) {
        q[r] = floats_new(nq, -1.0f, 1.0f);
        z[r] = floats_new(nq, -3.0f, 3.0f);
        k[r] = cache_new(kv_type);
        v[r] = cache_new(kv_type);
        sel[r] = sel_new(positions[r]);
        pos[r] = fc_buffer_alloc(sizeof(int));
        fc_buffer_from_cpu_n(pos[r], &positions[r], sizeof(int));
    }
    /* the rows launch's z / out are [n][nq]: copy each row's z into one buffer */
    fc_buffer *zr = fc_buffer_alloc((size_t)n * nq * sizeof(float));
    for (int r = 0; r < n; r++)
        fc_buffer_copy_d2d_ctx(c, zr, (size_t)r * nq * sizeof(float), z[r], 0, nq * sizeof(float));
    fc_buffer *out1 = fc_buffer_alloc(nq * sizeof(float));
    fc_buffer *m1 = fc_buffer_alloc(part * sizeof(float)), *l1 = fc_buffer_alloc(part * sizeof(float));
    fc_buffer *a1 = fc_buffer_alloc(part * QR_HD * sizeof(float));
    fc_buffer *outn = fc_buffer_alloc((size_t)n * nq * sizeof(float));
    fc_buffer *mn = fc_buffer_alloc((size_t)n * part * sizeof(float));
    fc_buffer *ln = fc_buffer_alloc((size_t)n * part * sizeof(float));
    fc_buffer *an = fc_buffer_alloc((size_t)n * part * QR_HD * sizeof(float));
    fc_buffer *rsel[4];
    for (int r = 0; r < n; r++)
        rsel[r] = red && n > 1 && r < 2 ? sel[1 - r] : sel[r];
    int ok = fc_qsa_attn_decode_rows_ctx(c, n, q, k, v, rsel, pos, mn, ln, an, zr, outn, QR_NH,
                                         QR_NKV, QR_HD, QR_CAP, QR_CR, QR_BUDGET, QR_SPLIT, scale,
                                         kv_type) == 0;
    if (!ok)
        printf("    rows launch refused\n");
    for (int r = 0; ok && r < n; r++) {
        ok = fc_qsa_attn_decode_kvt_ctx(c, q[r], z[r], k[r], v[r], sel[r], pos[r], m1, l1, a1,
                                        out1, QR_NH, QR_NKV, QR_HD, QR_CAP, QR_CR, QR_BUDGET,
                                        QR_SPLIT, scale, kv_type) == 0;
        fc_sync_ctx(c);
        ok = ok && same_bytes(out1, 0, outn, (size_t)r * nq * sizeof(float), nq * sizeof(float),
                              "gated output", r);
        ok = ok && same_bytes(m1, 0, mn, (size_t)r * part * sizeof(float), part * sizeof(float), "m", r);
        ok = ok && same_bytes(l1, 0, ln, (size_t)r * part * sizeof(float), part * sizeof(float), "l", r);
        ok = ok && same_bytes(a1, 0, an, (size_t)r * part * QR_HD * sizeof(float),
                              part * QR_HD * sizeof(float), "acc", r);
    }
    double t1[QR_ITERS], tn[QR_ITERS];
    for (int i = 0; ok && i < QR_ITERS; i++) {   /* host-timed, synced: launches included */
        double t0 = now_s();
        for (int r = 0; r < n; r++)
            fc_qsa_attn_decode_kvt_ctx(c, q[r], z[r], k[r], v[r], sel[r], pos[r], m1, l1, a1, out1,
                                       QR_NH, QR_NKV, QR_HD, QR_CAP, QR_CR, QR_BUDGET, QR_SPLIT,
                                       scale, kv_type);
        fc_sync_ctx(c);
        t1[i] = now_s() - t0;
        t0 = now_s();
        fc_qsa_attn_decode_rows_ctx(c, n, q, k, v, sel, pos, mn, ln, an, zr, outn, QR_NH, QR_NKV,
                                    QR_HD, QR_CAP, QR_CR, QR_BUDGET, QR_SPLIT, scale, kv_type);
        fc_sync_ctx(c);
        tn[i] = now_s() - t0;
    }
    if (ok) {
        qsort(t1, QR_ITERS, sizeof t1[0], cmp_d);
        qsort(tn, QR_ITERS, sizeof tn[0], cmp_d);
    }
    printf("case n %d kv %s pos", n, kv_type == FC_KV_F16 ? "f16" : "q8");
    for (int r = 0; r < n; r++)
        printf(" %d", positions[r]);
    printf(": %s | %d one-row launches %.1f us, rows launch %.1f us\n",
           ok ? "bit-identical" : "DIFFERS", n, ok ? 1e6 * t1[QR_ITERS / 2] : 0.0,
           ok ? 1e6 * tn[QR_ITERS / 2] : 0.0);
    for (int r = 0; r < n; r++) {
        fc_buffer *b[] = { q[r], z[r], k[r], v[r], sel[r], pos[r] };
        for (int i = 0; i < 6; i++)
            fc_buffer_free(b[i]);
    }
    fc_buffer *b[] = { zr, out1, m1, l1, a1, outn, mn, ln, an };
    for (int i = 0; i < 9; i++)
        fc_buffer_free(b[i]);
    return ok;
}

int main(void)
{
    if (fc_init() != 0 || !fc_qsa_attn_rows_available_ctx(fc_default_ctx(), FC_KV_F16)) {
        printf("test_qsa_attn_rows: rows kernels unavailable -- FAIL\n");
        return 1;
    }
    const char *e = getenv("QSA_ROWS_RED");
    const int red = e && e[0] == '1';
    static const int pos[4] = { 5000, 1500, 2047, 8000 };
    int fails = 0;
    for (int n = 1; n <= 4; n++)
        fails += !run_case(n, FC_KV_F16, pos, red);
    fails += !run_case(2, FC_KV_Q8, pos, red);
    fails += !run_case(4, FC_KV_Q8, pos, red);
    printf("test_qsa_attn_rows: %s%s\n", fails ? "FAIL" : "PASS", red ? " (red: rows 0 and 1 swap selections)" : "");
    return fails ? 1 : 0;
}
