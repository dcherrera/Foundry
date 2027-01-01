/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_matvec_q80_multi.c
 * @brief fc_matvec_q80_multi_ctx: several Q8_0 matvecs of one x in one launch (ONE K80 die).
 * @status complete
 * @issues none
 * @todo none
 *
 * Every part's output must be byte-identical to fc_matvec_q80_ctx on that part (and, on 2 token
 * rows, fc_matvec_q80_multi_nx_ctx's to fc_matvec_q80_nx_ctx at n = 2), at the Qwen4
 * decode shapes per tensor-parallel rank (cols 2048): GDN qkv / z / beta / alpha (4096, 2048,
 * 16, 16 rows), shared-expert gate / up (256, 256), QSA q / k / v / indexer k (4096, 128, 128,
 * 128), and a part count of 1. Also prints us per call: the parts launched one by one vs one
 * multi launch. Red: build with -DFC_Q80_MULTI_RED=1 (matvec_kquants.cu: a part's rows start
 * one block late), the bytes must differ.
 *
 * Build: make USE_CUDA=1 test-matvec-q80-multi
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t rng_state = 2463534242u;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* Repacked random GGUF Q8_0 rows: fp16 d in [2^-14, 2^-10), random qs. */
static fc_buffer *q80_weight(int rows, int cols, int *stride)
{
    const size_t n = (size_t)rows * (size_t)(cols / 32);
    uint8_t *raw = malloc(n * 34);
    const size_t rb = fc_repack_row_bytes(8, cols);
    uint8_t *rep = malloc((size_t)rows * rb);
    fc_buffer *w = NULL;
    for (size_t i = 0; raw && i < n; i++) {
        uint16_t d = (uint16_t)(0x0400 + rng() % 0x1000);
        memcpy(raw + 34 * i, &d, 2);
        for (int j = 0; j < 32; j++)
            raw[34 * i + 2 + j] = (uint8_t)rng();
    }
    if (raw && rep && fc_repack_weight(8, raw, rep, rows, cols) == 0)
        w = fc_buffer_from_ptr(rep, (size_t)rows * rb);
    *stride = (int)rb;
    free(raw);
    free(rep);
    return w;
}

static fc_buffer *f32_vec(size_t n)
{
    float *x = malloc(n * sizeof(float));
    fc_buffer *b = NULL;
    if (x) {
        for (size_t i = 0; i < n; i++)
            x[i] = ((float)(int)(rng() % 20001) - 10000.0f) * 1e-4f;
        b = fc_buffer_from_ptr(x, n * sizeof(float));
    }
    free(x);
    return b;
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* Parts of one shape set: weights, separate and multi outputs. */
typedef struct {
    int n, nx;   /* parts; token rows of x (1 or 2) */
    int rows[FC_MATVEC_Q80_MULTI], stride[FC_MATVEC_Q80_MULTI];
    fc_buffer *w[FC_MATVEC_Q80_MULTI], *one[FC_MATVEC_Q80_MULTI], *multi[FC_MATVEC_Q80_MULTI];
} parts;

static int parts_make(parts *p, const int *rows, int n, int nx, int cols)
{
    (void)cols;
    memset(p, 0, sizeof(*p));
    p->n = n;
    p->nx = nx;
    for (int i = 0; i < n; i++) {
        p->rows[i] = rows[i];
        p->w[i] = q80_weight(rows[i], cols, &p->stride[i]);
        p->one[i] = fc_buffer_alloc((size_t)nx * (size_t)rows[i] * sizeof(float));
        p->multi[i] = fc_buffer_alloc((size_t)nx * (size_t)rows[i] * sizeof(float));
        if (!p->w[i] || !p->one[i] || !p->multi[i])
            return -1;
    }
    return 0;
}

static void parts_free(parts *p)
{
    for (int i = 0; i < p->n; i++) {
        fc_buffer_free(p->w[i]);
        fc_buffer_free(p->one[i]);
        fc_buffer_free(p->multi[i]);
    }
}

static void run_one(fc_cuda_ctx *ctx, parts *p, fc_buffer *x, int cols)
{
    for (int i = 0; i < p->n; i++)
        if (p->nx == 1)
            fc_matvec_q80_ctx(ctx, p->w[i], x, p->one[i], p->rows[i], cols, p->stride[i]);
        else
            fc_matvec_q80_nx_ctx(ctx, p->w[i], x, p->one[i], p->rows[i], cols, p->stride[i], p->nx);
}

static int run_multi(fc_cuda_ctx *ctx, parts *p, fc_buffer *x, int cols)
{
    return p->nx == 1 ? fc_matvec_q80_multi_ctx(ctx, p->n, p->w, p->multi, p->rows, p->stride, x, cols)
                      : fc_matvec_q80_multi_nx_ctx(ctx, p->n, p->w, p->multi, p->rows, p->stride, x,
                                                   cols, p->nx);
}

/* 1 when every part's two outputs are the same bytes. */
static int parts_equal(parts *p)
{
    int same = 1;
    for (int i = 0; i < p->n; i++) {
        const size_t b = (size_t)p->nx * (size_t)p->rows[i] * sizeof(float);
        float *a = malloc(b), *c = malloc(b);
        if (!a || !c) {
            same = 0;
        } else {
            fc_buffer_to_cpu_n(p->one[i], a, b);
            fc_buffer_to_cpu_n(p->multi[i], c, b);
            if (memcmp(a, c, b) != 0) {
                printf("    part %d (%d rows) differs\n", i, p->rows[i]);
                same = 0;
            }
        }
        free(a);
        free(c);
    }
    return same;
}

static void check_set_nx(const char *name, const int *rows, int n, int nx)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    const int cols = 2048, iters = 200;
    parts p;
    fc_buffer *x = f32_vec((size_t)nx * (size_t)cols);
    const int ok = parts_make(&p, rows, n, nx, cols) == 0 && x;
    ASSERT_TRUE(ok);
    if (ok) {
        run_one(ctx, &p, x, cols);
        ASSERT_TRUE(run_multi(ctx, &p, x, cols) == 0);
        fc_sync_ctx(ctx);
        ASSERT_TRUE(parts_equal(&p));
        double t0 = now_us();
        for (int i = 0; i < iters; i++)
            run_one(ctx, &p, x, cols);
        fc_sync_ctx(ctx);
        double t1 = now_us();
        for (int i = 0; i < iters; i++)
            run_multi(ctx, &p, x, cols);
        fc_sync_ctx(ctx);
        double t2 = now_us();
        printf("    %s, %d row%s: parts one by one %.1f us, multi %.1f us\n", name, nx, nx > 1 ? "s" : "",
               (t1 - t0) / iters, (t2 - t1) / iters);
    }
    parts_free(&p);
    fc_buffer_free(x);
}

/* One token and two token rows (the batched step's 2-row groups). */
static void check_set(const char *name, const int *rows, int n)
{
    check_set_nx(name, rows, n, 1);
    check_set_nx(name, rows, n, 2);
}

static void test_gdn_proj(void)
{
    const int rows[] = { 4096, 2048, 16, 16 };
    check_set("gdn qkv/z/beta/alpha", rows, 4);
}

static void test_shexp(void)
{
    const int rows[] = { 256, 256 };
    check_set("shexp gate/up", rows, 2);
}

static void test_qsa(void)
{
    const int rows[] = { 4096, 128, 128, 128 };
    check_set("qsa q/k/v/idx_k", rows, 4);
}

static void test_one_part(void)
{
    const int rows[] = { 1000 };
    check_set("one part, 1000 rows", rows, 1);
}

static void test_refusals(void)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    fc_buffer *x = f32_vec(64);
    fc_buffer *w[FC_MATVEC_Q80_MULTI + 1] = { 0 }, *o[FC_MATVEC_Q80_MULTI + 1] = { 0 };
    int rows[FC_MATVEC_Q80_MULTI + 1] = { 0 }, st[FC_MATVEC_Q80_MULTI + 1] = { 0 };
    ASSERT_TRUE(fc_matvec_q80_multi_ctx(ctx, 0, w, o, rows, st, x, 64) == -1);
    ASSERT_TRUE(fc_matvec_q80_multi_ctx(ctx, FC_MATVEC_Q80_MULTI + 1, w, o, rows, st, x, 64) == -1);
    ASSERT_TRUE(fc_matvec_q80_multi_ctx(ctx, 1, w, o, rows, st, x, 64) == -1);   /* NULL part */
    ASSERT_TRUE(fc_matvec_q80_multi_nx_ctx(ctx, 1, w, o, rows, st, x, 64, 2) == -1);   /* NULL part */
    ASSERT_TRUE(fc_matvec_q80_multi_nx_ctx(ctx, 1, w, o, rows, st, x, 64, 3) == -1);   /* n != 2 */
    fc_buffer_free(x);
}

int main(void)
{
    printf("Q8_0 Multi-Part Matvec Tests\n");
    printf("============================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    RUN_TEST(gdn_proj);
    RUN_TEST(shexp);
    RUN_TEST(qsa);
    RUN_TEST(one_part);
    RUN_TEST(refusals);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
