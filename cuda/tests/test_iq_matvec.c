/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_iq_matvec.c
 * @brief The IngotQuant kernels (fc_cuda_iq.h) on ONE die against the host reference (fc_iq_ref.c): the dequant and
 *        the matvec bit for bit at N = 4..8 and superblocks of 256, 128, 64 and 32 (aligned and byte-load paths),
 *        then launch-to-launch GB/s of the packed bytes at model shapes.
 * @status complete
 * @issues none
 * @todo none
 *
 * The packer is checked first on the host (known codes decode to the formula's values). A PTX built with
 * -DFC_IQ_RED=1 (bit plane 0 ignored) must fail the bit-exact checks: cuda/tests/run_iq_matvec_gate.sh.
 *
 * Build: make USE_CUDA=1 test-iq-matvec
 */

#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"
#include "cuda/fc_iq_ref.h"

#include <math.h>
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

typedef struct {
    int rows, cols, sb, bits, stride;
    uint8_t *w;
    float table[256], g;
} iq_tensor;

/* Random codes: d a normal fp16 in [2^-12, 2^-6), ls 0..63, q < 2^bits; the table strictly increasing as the format's
 * (int8 levels, or int16 / 256 at N >= 7); stride = the packed row plus pad bytes. */
static int iq_random(iq_tensor *t, int rows, int cols, int sb, int bits, int pad)
{
    size_t sbb = fc_iq_ref_sb_bytes(sb, bits);
    t->rows = rows, t->cols = cols, t->sb = sb, t->bits = bits;
    t->stride = (int)((size_t)(cols / sb) * sbb) + pad;
    t->w = calloc((size_t)rows, (size_t)t->stride);
    if (!t->w)
        return -1;
    const int levels = 1 << bits;
    for (int k = 0; k < levels; k++)
        t->table[k] = bits <= 6 ? (float)(-127 + (254 * k) / (levels - 1)) : ldexpf((float)(-32512 + 254 * 256 * k / (levels - 1)), -8);
    t->g = ldexpf(1.0f + (float)(rng() % 1000) / 1000.0f, -3);
    uint8_t ls[8], q[256];
    for (int r = 0; r < rows; r++)
        for (int s = 0; s < cols / sb; s++) {
            uint16_t d = (uint16_t)(0x0c00 + rng() % 0x1800);
            for (int b = 0; b < sb / 32; b++)
                ls[b] = (uint8_t)(rng() % 64);
            for (int j = 0; j < sb; j++)
                q[j] = (uint8_t)(rng() % (uint32_t)levels);
            fc_iq_ref_pack_sb(d, ls, q, sb, bits, t->w + (size_t)r * t->stride + (size_t)s * sbb);
        }
    return 0;
}

/* The packer and the reference decode: one superblock of known codes gives the formula's weights. */
static void test_pack_layout(void)
{
    const int bits_list[] = { 4, 5, 6, 7, 8 };
    for (int bi = 0; bi < 5; bi++)
        for (int sb = 32; sb <= 256; sb *= 2) {
            const int bits = bits_list[bi];
            uint8_t ls[8], q[256], buf[2 + 6 + 256];
            for (int b = 0; b < sb / 32; b++)
                ls[b] = (uint8_t)(63 - 7 * b);
            for (int j = 0; j < sb; j++)
                q[j] = (uint8_t)((j * 37 + 11) % (1 << bits));
            const uint16_t d = 0x2e66; /* 0.0999755859375 */
            fc_iq_ref_pack_sb(d, ls, q, sb, bits, buf);
            float table[256], out[256];
            for (int k = 0; k < (1 << bits); k++)
                table[k] = (float)k - 3.5f;
            fc_iq_ref_dequant(buf, table, 0.5f, 1, sb, sb, bits, (int)fc_iq_ref_sb_bytes(sb, bits), out);
            int bad = 0;
            for (int j = 0; j < sb; j++) {
                const float want = 0.5f * ((0.0999755859375f * (float)ls[j / 32]) * table[q[j]]);
                bad += memcmp(&want, &out[j], sizeof(float)) != 0;
            }
            if (bad)
                printf("    N=%d sb=%d: %d weights decode wrong\n", bits, sb, bad);
            ASSERT_TRUE(bad == 0);
        }
    ASSERT_TRUE(fc_iq_ref_sb_bytes(256, 4) == 136 && fc_iq_ref_sb_bytes(256, 8) == 264 &&
                fc_iq_ref_sb_bytes(128, 5) == 85 && fc_iq_ref_sb_bytes(32, 4) == 19);
}

static fc_buffer *vec_up(const float *v, size_t n)
{
    return fc_buffer_from_ptr(v, n * sizeof(float));
}

/* Device dequant and matvec of t against the reference, bit for bit. */
static int exact(const iq_tensor *t)
{
    const size_t nw = (size_t)t->rows * (size_t)t->cols;
    float *x = malloc((size_t)t->cols * sizeof(float)), *ref = malloc(nw * sizeof(float));
    float *dev = malloc(nw * sizeof(float)), *y_ref = malloc((size_t)t->rows * sizeof(float));
    float *y_dev = malloc((size_t)t->rows * sizeof(float));
    int ok = x && ref && dev && y_ref && y_dev;
    for (int c = 0; ok && c < t->cols; c++)
        x[c] = ((float)(int)(rng() % 20001) - 10000.0f) * 1e-4f;
    fc_buffer *w = ok ? fc_buffer_from_ptr(t->w, (size_t)t->rows * (size_t)t->stride) : NULL;
    fc_buffer *tb = ok ? vec_up(t->table, (size_t)1 << t->bits) : NULL, *xb = ok ? vec_up(x, (size_t)t->cols) : NULL;
    fc_buffer *ob = ok ? fc_buffer_alloc(nw * sizeof(float)) : NULL;
    fc_buffer *yb = ok ? fc_buffer_alloc((size_t)t->rows * sizeof(float)) : NULL;
    fc_cuda_ctx *ctx = fc_default_ctx();
    ok = ok && w && tb && xb && ob && yb &&
         fc_iq_dequant_ctx(ctx, w, tb, t->g, ob, t->rows, t->cols, t->sb, t->bits, t->stride) == 0 &&
         fc_matvec_iq_ctx(ctx, w, tb, t->g, xb, yb, t->rows, t->cols, t->sb, t->bits, t->stride) == 0;
    if (ok) {
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu(ob, dev);
        fc_buffer_to_cpu(yb, y_dev);
        fc_iq_ref_dequant(t->w, t->table, t->g, t->rows, t->cols, t->sb, t->bits, t->stride, ref);
        fc_iq_ref_matvec(t->w, t->table, t->g, x, t->rows, t->cols, t->sb, t->bits, t->stride, y_ref);
        size_t bad_w = 0, bad_y = 0;
        for (size_t i = 0; i < nw; i++)
            bad_w += memcmp(&ref[i], &dev[i], sizeof(float)) != 0;
        for (int r = 0; r < t->rows; r++)
            bad_y += memcmp(&y_ref[r], &y_dev[r], sizeof(float)) != 0;
        if (bad_w || bad_y)
            printf("    N=%d sb=%d %dx%d stride %d: %zu weights, %zu outputs differ\n", t->bits, t->sb, t->rows,
                   t->cols, t->stride, bad_w, bad_y);
        ok = bad_w == 0 && bad_y == 0;
    } else {
        printf("    N=%d sb=%d %dx%d: launch refused\n", t->bits, t->sb, t->rows, t->cols);
    }
    fc_buffer_free(w);
    fc_buffer_free(tb);
    fc_buffer_free(xb);
    fc_buffer_free(ob);
    fc_buffer_free(yb);
    free(x);
    free(ref);
    free(dev);
    free(y_ref);
    free(y_dev);
    return ok;
}

static void test_kernels_loaded(void)
{
    ASSERT_TRUE(fc_iq_available_ctx(fc_default_ctx()));
}

static void test_bit_exact(void)
{
    const struct { int sb, cols, pad; } shapes[] = {
        { 256, 2048, 0 }, { 256, 4864, 0 }, { 256, 512, 1 }, /* pad 1: the byte-load path at sb = 256 */
        { 128, 896, 0 }, { 64, 192, 0 }, { 32, 96, 0 },
    };
    for (int bits = 4; bits <= 8; bits++)
        for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
            iq_tensor t;
            ASSERT_TRUE(iq_random(&t, 37, shapes[i].cols, shapes[i].sb, bits, shapes[i].pad) == 0);
            ASSERT_TRUE(exact(&t));
            free(t.w);
        }
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* Launch-to-launch time of the matvec at one shape: best of 5 runs of 200 back-to-back launches. */
static void bandwidth(const char *what, int rows, int cols, int sb, int bits)
{
    iq_tensor t;
    if (iq_random(&t, rows, cols, sb, bits, 0) != 0)
        return;
    float *x = calloc((size_t)cols, sizeof(float));
    fc_buffer *w = fc_buffer_from_ptr(t.w, (size_t)rows * (size_t)t.stride);
    fc_buffer *tb = vec_up(t.table, (size_t)1 << bits), *xb = x ? vec_up(x, (size_t)cols) : NULL;
    fc_buffer *yb = fc_buffer_alloc((size_t)rows * sizeof(float));
    fc_cuda_ctx *ctx = fc_default_ctx();
    double best = 1e30;
    int ok = w && tb && xb && yb;
    for (int rep = 0; ok && rep < 5; rep++) {
        for (int i = 0; i < 10; i++)
            fc_matvec_iq_ctx(ctx, w, tb, t.g, xb, yb, rows, cols, sb, bits, t.stride);
        fc_sync_ctx(ctx);
        double t0 = now_us();
        for (int i = 0; i < 200; i++)
            ok = ok && fc_matvec_iq_ctx(ctx, w, tb, t.g, xb, yb, rows, cols, sb, bits, t.stride) == 0;
        fc_sync_ctx(ctx);
        double us = (now_us() - t0) / 200;
        best = us < best ? us : best;
    }
    if (ok)
        printf("    %-28s N=%d sb=%3d %5dx%-5d %8.1f us  %6.1f GB/s packed  %6.1f Gweights/s\n", what, bits, sb, rows,
               cols, best, (double)rows * t.stride / (best * 1e3), (double)rows * cols / (best * 1e3));
    if (ok)
        printf("    gbs n%d_%dx%d %.1f\n", bits, rows, cols, (double)rows * t.stride / (best * 1e3));
    ASSERT_TRUE(ok);
    fc_buffer_free(w);
    fc_buffer_free(tb);
    fc_buffer_free(xb);
    fc_buffer_free(yb);
    free(x);
    free(t.w);
}

static void test_bandwidth(void)
{
    for (int bits = 4; bits <= 8; bits++)
        bandwidth("qwen3-1.7b ffn_up 6144x2048", 6144, 2048, 256, bits);
    for (int bits = 4; bits <= 8; bits++)
        bandwidth("qwen2.5-0.5b ffn_up 4864x896", 4864, 896, 128, bits);
    bandwidth("qwen3-1.7b lm head 151936x2048", 151936, 2048, 256, 6);
}

int main(void)
{
    printf("IngotQuant Kernel Tests\n");
    printf("=======================\n");
    RUN_TEST(pack_layout);
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    RUN_TEST(kernels_loaded);
    RUN_TEST(bit_exact);
    if (!getenv("FC_IQ_NO_BENCH"))
        RUN_TEST(bandwidth);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
