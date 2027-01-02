/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_matvec_rows.c
 * @brief fc_matvec_{f32,f16,bf16}_wr_ctx (one warp per row) against a double reference, and timed against
 *        the block-per-row fc_matvec_{f32,f16,bf16}_ctx; the two-row _wr2_ctx bit for bit against two one-row
 *        launches, and timed against them.
 * @status complete
 * @issues none
 * @todo none
 *
 * Gates:
 *   - every type and shape (the TTS code predictor's 1024-column rows, the talker's 2048 and 6144, a
 *     row count that is not a multiple of 8, a padded row stride, a 3-group row) within
 *     ROWS_TOL * sum |w x| of the double sum in every row; the block-per-row kernel is held to the same;
 *   - the comparison can fail: the reference with one row moved by 1e-3 * sum |w x| fails that row;
 *   - refusals (a row that is not whole 16-byte groups, a stride that is not a multiple of 16 or under
 *     the row, short buffers, no rows) queue nothing and return -1;
 *   - each shape timed, both kernels: us per launch and GB/s of weights.
 *
 * Build: make USE_CUDA=1 test-matvec-rows
 * Run (one die): CUDA_VISIBLE_DEVICES=N ./cuda/tests/test_matvec_rows
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS_TOL 2e-5
#define REPS 50

typedef enum { T_F32, T_F16, T_BF16 } wtype;
static const char *const type_name[] = { "f32", "f16", "bf16" };

typedef struct {
    int rows, cols, pad;   /* pad: extra elements at the end of each row */
} shape;

static const shape shapes[] = {
    { 1024, 1024, 0 }, { 2048, 1024, 0 }, { 3072, 1024, 0 }, { 1024, 3072, 0 }, { 1001, 1024, 8 },
    { 2048, 2048, 0 }, { 6144, 2048, 0 }, { 2048, 6144, 0 }, { 37, 24, 8 },
};

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t next_u32(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* A random weight in the type's bits (normal numbers, |v| in [2^-5, 2^3)) and its exact value. */
static float rand_weight(wtype t, void *dst)
{
    const uint32_t s = next_u32() & 1u, m = next_u32();
    const int e = (int)(next_u32() % 8u) - 5;   /* unbiased exponent */
    if (t == T_F32) {
        uint32_t bits = s << 31 | (uint32_t)(e + 127) << 23 | (m & 0x7fffffu);
        memcpy(dst, &bits, 4);
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    if (t == T_BF16) {
        uint16_t bits = (uint16_t)(s << 15 | (uint32_t)(e + 127) << 7 | (m & 0x7fu));
        memcpy(dst, &bits, 2);
        uint32_t wide = (uint32_t)bits << 16;
        float f;
        memcpy(&f, &wide, 4);
        return f;
    }
    uint16_t bits = (uint16_t)(s << 15 | (uint32_t)(e + 15) << 10 | (m & 0x3ffu));
    memcpy(dst, &bits, 2);
    return (s ? -1.0f : 1.0f) * ldexpf(1.0f + (float)(m & 0x3ffu) / 1024.0f, e);
}

typedef int (*wr_fn)(fc_cuda_ctx *, fc_buffer *, fc_buffer *, fc_buffer *, int, int, int);
typedef void (*old_fn)(fc_cuda_ctx *, fc_buffer *, fc_buffer *, fc_buffer *, int, int, int);
static const wr_fn wr_of[] = { fc_matvec_f32_wr_ctx, fc_matvec_f16_wr_ctx, fc_matvec_bf16_wr_ctx };
static const old_fn old_of[] = { fc_matvec_f32_ctx, fc_matvec_f16_ctx, fc_matvec_bf16_ctx };

static fc_buffer *upload(const void *p, size_t bytes)
{
    fc_buffer *b = fc_buffer_alloc_ctx(fc_default_ctx(), bytes);
    if (b && p)
        fc_buffer_from_cpu(b, p);
    return b;
}

/* Rows of got farther than ROWS_TOL * scale[r] from want[r]; the worst ratio in *worst. */
static int bad_rows(const float *got, const double *want, const double *scale, int rows, double *worst)
{
    int bad = 0;
    *worst = 0.0;
    for (int r = 0; r < rows; r++) {
        const double d = fabs((double)got[r] - want[r]) / scale[r];
        if (d > *worst)
            *worst = d;
        bad += !(d <= ROWS_TOL);
    }
    return bad;
}

static double time_launch(int wr, wtype t, fc_buffer *dw, fc_buffer *dx, fc_buffer *dout, const shape *s,
                          int stride)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    fc_sync_ctx(ctx);
    double t0 = now_s();
    for (int i = 0; i < REPS; i++) {
        if (wr)
            wr_of[t](ctx, dw, dx, dout, s->rows, s->cols, stride);
        else
            old_of[t](ctx, dw, dx, dout, s->rows, s->cols, stride);
    }
    fc_sync_ctx(ctx);
    return (now_s() - t0) / REPS;
}

static const wr_fn wr2_of[] = { fc_matvec_f32_wr2_ctx, fc_matvec_f16_wr2_ctx, fc_matvec_bf16_wr2_ctx };

/* Two rows of x through the same weights (x, then x1): each output row bit for bit the one-row kernel's on that
 * row of x (got holds it for x), and timed against two one-row launches. */
static void pair_shape(wtype t, const shape *s, fc_buffer *dw, int stride, const float *x, const float *got)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    const size_t n = (size_t)s->cols, m = (size_t)s->rows;
    float *x2 = malloc(sizeof(float) * 2 * n), *got1 = malloc(sizeof(float) * m), *out2 = malloc(sizeof(float) * 2 * m);
    ASSERT_TRUE(x2 && got1 && out2);
    if (!x2 || !got1 || !out2)
        goto out;
    memcpy(x2, x, sizeof(float) * n);
    for (size_t c = 0; c < n; c++)
        x2[n + c] = (float)((double)next_u32() / 4294967296.0 * 2.0 - 1.0);
    fc_buffer *dx2 = upload(x2, sizeof(float) * 2 * n), *dx1 = upload(x2 + n, sizeof(float) * n);
    fc_buffer *dout2 = upload(NULL, sizeof(float) * 2 * m), *dout1 = upload(NULL, sizeof(float) * m);
    ASSERT_TRUE(dx2 && dx1 && dout2 && dout1);
    int rc = dx2 && dx1 && dout2 && dout1 ? wr_of[t](ctx, dw, dx1, dout1, s->rows, s->cols, stride) : -1;
    if (rc == 0)
        rc = wr2_of[t](ctx, dw, dx2, dout2, s->rows, s->cols, stride);
    ASSERT_INT_EQ(0, rc);
    if (rc == 0) {
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu(dout1, got1);
        fc_buffer_to_cpu(dout2, out2);
        const int same0 = memcmp(out2, got, sizeof(float) * m) == 0;
        const int same1 = memcmp(out2 + m, got1, sizeof(float) * m) == 0;
        ASSERT_TRUE(same0);
        ASSERT_TRUE(same1);
        fc_sync_ctx(ctx);
        double t0 = now_s();
        for (int i = 0; i < REPS; i++)
            wr2_of[t](ctx, dw, dx2, dout2, s->rows, s->cols, stride);
        fc_sync_ctx(ctx);
        const double t2 = (now_s() - t0) / REPS;
        t0 = now_s();
        for (int i = 0; i < REPS; i++) {
            wr_of[t](ctx, dw, dx2, dout2, s->rows, s->cols, stride);
            wr_of[t](ctx, dw, dx1, dout1, s->rows, s->cols, stride);
        }
        fc_sync_ctx(ctx);
        const double t11 = (now_s() - t0) / REPS;
        printf("    %-4s %5d x %-5d pad %d: two rows %s; one launch %7.1f us, two one-row launches %7.1f us, %.2fx\n",
               type_name[t], s->rows, s->cols, s->pad, same0 && same1 ? "bit for bit" : "DIFFER", t2 * 1e6, t11 * 1e6,
               t11 / t2);
    }
    fc_buffer_free(dx2);
    fc_buffer_free(dx1);
    fc_buffer_free(dout2);
    fc_buffer_free(dout1);
out:
    free(x2); free(got1); free(out2);
}

static void run_shape(wtype t, const shape *s)
{
    const int esize = t == T_F32 ? 4 : 2, stride = (s->cols + s->pad) * esize;
    unsigned char *w = calloc((size_t)s->rows, (size_t)stride);
    float *x = malloc(sizeof(float) * (size_t)s->cols), *got = malloc(sizeof(float) * (size_t)s->rows);
    float *wv = malloc(sizeof(float) * (size_t)s->cols);
    double *want = malloc(sizeof(double) * (size_t)s->rows), *scale = malloc(sizeof(double) * (size_t)s->rows);
    ASSERT_TRUE(w && x && got && wv && want && scale);
    if (!w || !x || !got || !wv || !want || !scale)
        goto out;
    for (int c = 0; c < s->cols; c++)
        x[c] = (float)((double)next_u32() / 4294967296.0 * 2.0 - 1.0);
    for (int r = 0; r < s->rows; r++) {
        double sum = 0.0, mag = 0.0;
        for (int c = 0; c < s->cols; c++) {
            wv[c] = rand_weight(t, w + (size_t)r * stride + (size_t)c * esize);
            sum += (double)wv[c] * x[c];
            mag += fabs((double)wv[c] * x[c]);
        }
        for (int c = s->cols; c < s->cols + s->pad; c++)   /* padding the kernel must not read */
            memset(w + (size_t)r * stride + (size_t)c * esize, 0x7f, (size_t)esize);
        want[r] = sum;
        scale[r] = mag > 0.0 ? mag : 1.0;
    }
    fc_buffer *dw = upload(w, (size_t)s->rows * stride), *dx = upload(x, sizeof(float) * (size_t)s->cols);
    fc_buffer *dout = upload(NULL, sizeof(float) * (size_t)s->rows);
    ASSERT_TRUE(dw && dx && dout);
    int rc = dw && dx && dout ? wr_of[t](fc_default_ctx(), dw, dx, dout, s->rows, s->cols, stride) : -1;
    ASSERT_INT_EQ(0, rc);
    if (rc == 0) {
        double worst, worst_old;
        fc_sync_ctx(fc_default_ctx());
        fc_buffer_to_cpu(dout, got);
        const int bad = bad_rows(got, want, scale, s->rows, &worst);
        ASSERT_INT_EQ(0, bad);
        const double keep = want[s->rows / 2];
        want[s->rows / 2] += 1e-3 * scale[s->rows / 2];   /* the comparison can fail */
        double ignore;
        ASSERT_INT_EQ(1, bad_rows(got, want, scale, s->rows, &ignore));
        want[s->rows / 2] = keep;
        if (fc_matvec_rows2_available_ctx(fc_default_ctx()))
            pair_shape(t, s, dw, stride, x, got);
        old_of[t](fc_default_ctx(), dw, dx, dout, s->rows, s->cols, stride);
        fc_sync_ctx(fc_default_ctx());
        fc_buffer_to_cpu(dout, got);
        ASSERT_INT_EQ(0, bad_rows(got, want, scale, s->rows, &worst_old));
        const double t_wr = time_launch(1, t, dw, dx, dout, s, stride);
        const double t_old = time_launch(0, t, dw, dx, dout, s, stride);
        const double bytes = (double)s->rows * s->cols * esize;
        printf("    %-4s %5d x %-5d pad %d: %d rows off, worst %.2e (block-per-row %.2e); warp-per-row %7.1f us "
               "%6.1f GB/s, block-per-row %7.1f us %6.1f GB/s, %.2fx\n", type_name[t], s->rows, s->cols, s->pad,
               bad, worst, worst_old, t_wr * 1e6, bytes / t_wr / 1e9, t_old * 1e6, bytes / t_old / 1e9,
               t_old / t_wr);
    }
    fc_buffer_free(dw);
    fc_buffer_free(dx);
    fc_buffer_free(dout);
out:
    free(w); free(x); free(got); free(wv); free(want); free(scale);
}

static void test_shapes(void)
{
    ASSERT_TRUE(fc_matvec_rows_available_ctx(fc_default_ctx()));
    ASSERT_TRUE(fc_matvec_rows2_available_ctx(fc_default_ctx()));
    if (!fc_matvec_rows_available_ctx(fc_default_ctx()))
        return;
    for (int t = T_F32; t <= T_BF16; t++)
        for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
            run_shape((wtype)t, &shapes[i]);
}

static void test_refusals(void)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    fc_buffer *dw = upload(NULL, (size_t)64 * 1024 * 2), *dx = upload(NULL, 1024 * 4), *dout = upload(NULL, 64 * 4);
    ASSERT_TRUE(dw && dx && dout);
    ASSERT_INT_EQ(-1, fc_matvec_f16_wr_ctx(ctx, dw, dx, dout, 64, 1020, 2048));    /* not whole 16-byte groups */
    ASSERT_INT_EQ(-1, fc_matvec_f32_wr_ctx(ctx, dw, dx, dout, 32, 510, 2048));     /* 2040 bytes */
    ASSERT_INT_EQ(-1, fc_matvec_f16_wr_ctx(ctx, dw, dx, dout, 64, 1024, 2056));    /* stride not 16 */
    ASSERT_INT_EQ(-1, fc_matvec_f16_wr_ctx(ctx, dw, dx, dout, 64, 1024, 2032));    /* stride under the row */
    ASSERT_INT_EQ(-1, fc_matvec_f16_wr_ctx(ctx, dw, dx, dout, 65, 1024, 2048));    /* w and out too short */
    ASSERT_INT_EQ(-1, fc_matvec_f32_wr_ctx(ctx, dw, dx, dout, 16, 2048, 8192));    /* x too short */
    ASSERT_INT_EQ(-1, fc_matvec_bf16_wr_ctx(ctx, dw, dx, dout, 0, 1024, 2048));
    ASSERT_INT_EQ(0, fc_matvec_bf16_wr_ctx(ctx, dw, dx, dout, 64, 1024, 2048));
    ASSERT_INT_EQ(-1, fc_matvec_bf16_wr2_ctx(ctx, dw, dx, dout, 32, 1024, 2048));   /* x holds one row, not two */
    ASSERT_INT_EQ(-1, fc_matvec_f16_wr2_ctx(ctx, dw, dx, dout, 64, 512, 1024));     /* out holds 64 rows, not 128 */
    ASSERT_INT_EQ(0, fc_matvec_f16_wr2_ctx(ctx, dw, dx, dout, 32, 512, 1024));
    fc_sync_ctx(ctx);
    fc_buffer_free(dw);
    fc_buffer_free(dx);
    fc_buffer_free(dout);
}

int main(void)
{
    printf("Warp-per-row Matvec Tests\n");
    printf("=========================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    fc_matvec_tree_set_ctx(fc_default_ctx(), 0);   /* the block-per-row kernels stay the comparison */
    RUN_TEST(shapes);
    RUN_TEST(refusals);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
