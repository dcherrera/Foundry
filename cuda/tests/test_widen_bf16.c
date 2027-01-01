/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_widen_bf16.c
 * @brief fc_widen_bf16_ctx: BF16 rows -> dense f32, bit-exact against the C reference (the 16 bits
 *        shifted into the high half) for every one of the 65,536 patterns, NaN payloads included, through the
 *        row-per-block kernel (fc_widen_bf16_rows) and the one-value one.
 * @status complete
 * @issues none
 * @todo none
 *
 * Gates:
 *   - every BF16 pattern in a 256 x 256 block read with a padded row stride (the padding holds a
 *     marker that must not reach the output), compared as bits; again with 255 columns (the one-value
 *     kernel); the row-per-block kernel must be loaded (red: FC_WIDEN_RED=1 in its PTX, halves swapped);
 *   - the comparison can fail: the reference with one bit flipped differs;
 *   - refusals (stride under cols * 2, odd stride, short buffers) queue nothing;
 *   - the widen of a 6144 x 2048 weight (the largest decoder projection) is timed.
 *
 * Build: make USE_CUDA=1 test-widen-bf16
 * Run (one die): CUDA_VISIBLE_DEVICES=N ./cuda/tests/test_widen_bf16
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 256
#define COLS 256
#define STRIDE 264   /* elements: 8 padding values a row */
#define PAD 0x7fc1u  /* a NaN marker in the padding */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static size_t mismatches(const uint32_t *got, const uint32_t *want, size_t n)
{
    size_t bad = 0;
    for (size_t i = 0; i < n; i++)
        bad += got[i] != want[i];
    return bad;
}

static fc_buffer *upload(const void *p, size_t bytes)
{
    fc_buffer *b = fc_buffer_alloc_ctx(fc_default_ctx(), bytes);
    if (b && p)
        fc_buffer_from_cpu(b, p);
    return b;
}

/* Every pattern through fc_widen_bf16_ctx with `cols` columns: 256 takes the row-per-block kernel, 255 the
 * one-value one (a row that is not whole groups of four). */
static void every_pattern(int cols)
{
    uint16_t *w = malloc((size_t)ROWS * STRIDE * 2);
    uint32_t *want = malloc((size_t)ROWS * COLS * 4), *got = calloc((size_t)ROWS * COLS, 4);
    ASSERT_TRUE(w && want && got);
    if (!w || !want || !got)
        goto out;
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < STRIDE; c++)
            w[(size_t)r * STRIDE + c] = c < cols ? (uint16_t)(r * COLS + c) : PAD;
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < cols; c++)
            want[(size_t)r * cols + c] = (uint32_t)w[(size_t)r * STRIDE + c] << 16;
    fc_buffer *dw = upload(w, (size_t)ROWS * STRIDE * 2), *dout = upload(NULL, (size_t)ROWS * COLS * 4);
    ASSERT_TRUE(dw && dout);
    ASSERT_TRUE(fc_widen_bf16_available_ctx(fc_default_ctx()));
    int rc = dw && dout ? fc_widen_bf16_ctx(fc_default_ctx(), dw, dout, ROWS, cols, STRIDE * 2) : -1;
    ASSERT_INT_EQ(0, rc);
    if (rc == 0) {
        fc_sync_ctx(fc_default_ctx());
        fc_buffer_to_cpu(dout, got);
        size_t bad = mismatches(got, want, (size_t)ROWS * cols);
        printf("    %d patterns (%d columns, the %s kernel): %zu differ\n", ROWS * cols, cols,
               cols % 4 ? "one-value" : "row-per-block", bad);
        ASSERT_TRUE(bad == 0);
        want[4097] ^= 1u << 16;   /* the comparison can fail */
        ASSERT_TRUE(mismatches(got, want, (size_t)ROWS * cols) == 1);
    }
    fc_buffer_free(dw);
    fc_buffer_free(dout);
out:
    free(w); free(want); free(got);
}

static void test_every_pattern(void)
{
    ASSERT_TRUE(fc_widen_bf16_rows_available_ctx(fc_default_ctx()));
    every_pattern(COLS);
    every_pattern(COLS - 1);
}

static void test_refusals(void)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    fc_buffer *dw = upload(NULL, (size_t)16 * 64 * 2), *dout = upload(NULL, (size_t)16 * 64 * 4);
    ASSERT_TRUE(dw && dout);
    ASSERT_INT_EQ(-1, fc_widen_bf16_ctx(ctx, dw, dout, 16, 64, 64 * 2 - 2));   /* stride under the row */
    ASSERT_INT_EQ(-1, fc_widen_bf16_ctx(ctx, dw, dout, 16, 63, 127));          /* odd stride */
    ASSERT_INT_EQ(-1, fc_widen_bf16_ctx(ctx, dw, dout, 17, 64, 128));          /* source too short */
    ASSERT_INT_EQ(-1, fc_widen_bf16_ctx(ctx, dw, dout, 16, 64, 256));          /* strided past it */
    ASSERT_INT_EQ(-1, fc_widen_bf16_ctx(ctx, dw, dout, 0, 64, 128));
    ASSERT_INT_EQ(0, fc_widen_bf16_ctx(ctx, dw, dout, 16, 64, 128));
    fc_sync_ctx(ctx);
    fc_buffer_free(dw);
    fc_buffer_free(dout);
}

static void test_timing(void)
{
    const int rows = 6144, cols = 2048;
    fc_cuda_ctx *ctx = fc_default_ctx();
    fc_buffer *dw = upload(NULL, (size_t)rows * cols * 2), *dout = upload(NULL, (size_t)rows * cols * 4);
    ASSERT_TRUE(dw && dout);
    if (!dw || !dout || fc_widen_bf16_ctx(ctx, dw, dout, rows, cols, cols * 2) != 0) {
        ASSERT_TRUE(0);
    } else {
        fc_sync_ctx(ctx);
        double t0 = now_s();
        for (int i = 0; i < 20; i++)
            fc_widen_bf16_ctx(ctx, dw, dout, rows, cols, cols * 2);
        fc_sync_ctx(ctx);
        double t = (now_s() - t0) / 20.0;
        printf("    widen %d x %d: %.3f ms, %.1f GB/s (2 B read + 4 B written per value)\n", rows, cols,
               t * 1e3, (double)rows * cols * 6.0 / t / 1e9);
    }
    fc_buffer_free(dw);
    fc_buffer_free(dout);
}

int main(void)
{
    printf("BF16 Widen Tests\n");
    printf("================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    RUN_TEST(every_pattern);
    RUN_TEST(refusals);
    RUN_TEST(timing);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
