/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file test_matvec_tree.c
 * @brief The tree kernels (matvec_rows.cu _wt: one warp a row) against the block-per-row kernels they stand in
 *        for inside fc_matvec_{f32,f16,bf16}{,_nx}_ctx, bit for bit, and timed against them.
 * @status complete
 * @issues none
 * @todo none
 *
 * Gates:
 *   - the tree kernels are loaded;
 *   - every type, shape (a dense 1.7B decoder's q / kv / o / gate / down rows, a row count that is not a multiple
 *     of 8, padded row strides, a 256-column row) and column count 1-9: the outputs with the tree kernels on equal
 *     the block-per-row kernels' (FC tree off) bit for bit; x holds zeros, negative zeros and subnormals too;
 *   - the comparison can fail: one flipped bit is one differing output;
 *   - a row that is not a multiple of 256 columns keeps the block-per-row kernel (the same bits, trivially);
 *   - timings (us a launch, GB/s of weights) at the decoder's shapes and its LM head, one and four columns.
 *
 * Build: make USE_CUDA=1 test-matvec-tree
 * Run (one die): CUDA_VISIBLE_DEVICES=N ./cuda/tests/test_matvec_tree [quick]
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define REPS 20

typedef enum { T_F32, T_F16, T_BF16 } wtype;
static const char *const type_name[] = { "f32", "f16", "bf16" };

typedef struct {
    int rows, cols, pad;   /* pad: extra elements at the end of each row */
} shape;

static const shape shapes[] = {
    { 2048, 2048, 0 }, { 1024, 2048, 0 }, { 6144, 2048, 0 }, { 2048, 6144, 0 }, { 1001, 512, 8 },
    { 13, 256, 0 }, { 37, 768, 24 }, { 64, 1000, 0 },
};
static const int ncols[] = { 1, 2, 3, 4, 5, 8, 9 };

static uint64_t rng = 0x2545f4914f6cdd1dull;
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

/* A random weight in the type's bits: normal numbers, |v| in [2^-5, 2^3), one in 64 a zero. */
static void rand_weight(wtype t, void *dst)
{
    const uint32_t s = next_u32() & 1u, m = next_u32(), z = next_u32() % 64u == 0;
    const int e = (int)(next_u32() % 8u) - 5;
    if (t == T_F32) {
        uint32_t bits = z ? s << 31 : s << 31 | (uint32_t)(e + 127) << 23 | (m & 0x7fffffu);
        memcpy(dst, &bits, 4);
    } else if (t == T_BF16) {
        uint16_t bits = (uint16_t)(z ? s << 15 : s << 15 | (uint32_t)(e + 127) << 7 | (m & 0x7fu));
        memcpy(dst, &bits, 2);
    } else {
        uint16_t bits = (uint16_t)(z ? s << 15 : s << 15 | (uint32_t)(e + 15) << 10 | (m & 0x3ffu));
        memcpy(dst, &bits, 2);
    }
}

/* x in [-1, 1), with zeros, negative zeros and subnormals mixed in. */
static float rand_x(void)
{
    const uint32_t k = next_u32() % 97u;
    if (k == 0)
        return 0.0f;
    if (k == 1)
        return -0.0f;
    if (k == 2) {
        uint32_t bits = (next_u32() & 0x807fffffu) | 1u;   /* a subnormal */
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    return (float)((double)next_u32() / 4294967296.0 * 2.0 - 1.0);
}

typedef void (*one_fn)(fc_cuda_ctx *, fc_buffer *, fc_buffer *, fc_buffer *, int, int, int);
typedef void (*nx_fn)(fc_cuda_ctx *, fc_buffer *, fc_buffer *, fc_buffer *, int, int, int, int);
static const one_fn one_of[] = { fc_matvec_f32_ctx, fc_matvec_f16_ctx, fc_matvec_bf16_ctx };
static const nx_fn nx_of[] = { fc_matvec_f32_nx_ctx, fc_matvec_f16_nx_ctx, fc_matvec_bf16_nx_ctx };

static fc_buffer *upload(const void *p, size_t bytes)
{
    fc_buffer *b = fc_buffer_alloc_ctx(fc_default_ctx(), bytes);
    if (b && p)
        fc_buffer_from_cpu(b, p);
    return b;
}

/* The public call (one column: fc_matvec_<t>_ctx, else _nx) with the tree kernels on or off. */
static void run(int tree, wtype t, fc_buffer *dw, fc_buffer *dx, fc_buffer *dout, const shape *s, int stride, int n)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    fc_matvec_tree_set_ctx(ctx, tree);
    if (n == 1)
        one_of[t](ctx, dw, dx, dout, s->rows, s->cols, stride);
    else
        nx_of[t](ctx, dw, dx, dout, s->rows, s->cols, stride, n);
}

static double time_run(int tree, wtype t, fc_buffer *dw, fc_buffer *dx, fc_buffer *dout, const shape *s, int stride,
                       int n)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    run(tree, t, dw, dx, dout, s, stride, n);   /* warm */
    fc_sync_ctx(ctx);
    double t0 = now_s();
    for (int i = 0; i < REPS; i++)
        run(tree, t, dw, dx, dout, s, stride, n);
    fc_sync_ctx(ctx);
    return (now_s() - t0) / REPS;
}

/* Outputs that differ bitwise. */
static long differ(const float *a, const float *b, size_t n)
{
    long d = 0;
    for (size_t i = 0; i < n; i++)
        d += memcmp(a + i, b + i, 4) != 0;
    return d;
}

/* One shape, type and column set: bit equality for every n in ncols; timings when `timed`. */
static void run_shape(wtype t, const shape *s, int timed, int quick)
{
    const int esize = t == T_F32 ? 4 : 2, stride = (s->cols + s->pad) * esize, nmax = 9;
    unsigned char *w = malloc((size_t)s->rows * (size_t)stride);
    float *x = malloc(sizeof(float) * (size_t)s->cols * nmax);
    float *a = malloc(sizeof(float) * (size_t)s->rows * nmax), *b = malloc(sizeof(float) * (size_t)s->rows * nmax);
    ASSERT_TRUE(w && x && a && b);
    if (!w || !x || !a || !b)
        goto out;
    for (int r = 0; r < s->rows; r++) {
        for (int c = 0; c < s->cols; c++)
            rand_weight(t, w + (size_t)r * stride + (size_t)c * esize);
        memset(w + (size_t)r * stride + (size_t)s->cols * esize, 0x7f, (size_t)s->pad * esize);   /* unread */
    }
    for (size_t i = 0; i < (size_t)s->cols * nmax; i++)
        x[i] = rand_x();
    fc_buffer *dw = upload(w, (size_t)s->rows * stride), *dx = upload(x, sizeof(float) * (size_t)s->cols * nmax);
    fc_buffer *dout = upload(NULL, sizeof(float) * (size_t)s->rows * nmax);
    ASSERT_TRUE(dw && dx && dout);
    if (!dw || !dx || !dout)
        goto freed;
    long worst = 0;
    const int nn = quick ? 3 : (int)(sizeof(ncols) / sizeof(ncols[0]));
    for (int k = 0; k < nn; k++) {
        const int n = ncols[k];
        const size_t m = (size_t)s->rows * n;
        run(0, t, dw, dx, dout, s, stride, n);
        fc_sync_ctx(fc_default_ctx());
        fc_buffer_to_cpu_n(dout, a, m * sizeof(float));
        memset(b, 0xff, m * sizeof(float));
        fc_buffer_from_cpu_n(dout, b, m * sizeof(float));   /* a stale output can not pass */
        run(1, t, dw, dx, dout, s, stride, n);
        fc_sync_ctx(fc_default_ctx());
        fc_buffer_to_cpu_n(dout, b, m * sizeof(float));
        const long d = differ(a, b, m);
        ASSERT_INT_EQ(0, d);
        worst = d > worst ? d : worst;
        if (k == 0) {   /* the comparison can fail */
            uint32_t bits;
            memcpy(&bits, b + m / 2, 4);
            bits ^= 1u;
            memcpy(b + m / 2, &bits, 4);
            ASSERT_INT_EQ(1, differ(a, b, m));
        }
    }
    printf("    %-4s %6d x %-5d pad %2d, n 1..%d: %ld outputs differ\n", type_name[t], s->rows, s->cols, s->pad,
           ncols[nn - 1], worst);
    if (timed) {
        const double bytes = (double)s->rows * s->cols * esize;
        for (int n = 1; n <= 4; n += 3) {
            const double tb = time_run(0, t, dw, dx, dout, s, stride, n), tt = time_run(1, t, dw, dx, dout, s, stride, n);
            printf("time %-4s %6d x %-5d n %d: block-per-row %8.1f us %6.1f GB/s, tree %8.1f us %6.1f GB/s, %.2fx\n",
                   type_name[t], s->rows, s->cols, n, tb * 1e6, bytes / tb / 1e9, tt * 1e6, bytes / tt / 1e9, tb / tt);
            printf("@assay result %s_%dx%d_n%d_block_us=%.1f %s_%dx%d_n%d_tree_us=%.1f\n", type_name[t], s->rows,
                   s->cols, n, tb * 1e6, type_name[t], s->rows, s->cols, n, tt * 1e6);
        }
    }
freed:
    fc_buffer_free(dw);
    fc_buffer_free(dx);
    fc_buffer_free(dout);
out:
    free(w);
    free(x);
    free(a);
    free(b);
}

static int g_quick;

static void test_tree(void)
{
    ASSERT_TRUE(fc_matvec_tree_available_ctx(fc_default_ctx()));
    if (!fc_matvec_tree_available_ctx(fc_default_ctx()))
        return;
    for (int t = T_F32; t <= T_BF16; t++)
        for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
            run_shape((wtype)t, &shapes[i], t == T_BF16 && i < 4 && !g_quick, g_quick);
    if (!g_quick) {   /* the LM head of a 151,936-token vocabulary */
        const shape head = { 151936, 2048, 0 };
        run_shape(T_BF16, &head, 1, 1);
    }
    fc_matvec_tree_set_ctx(fc_default_ctx(), 1);
}

int main(int argc, char **argv)
{
    g_quick = argc > 1 && strcmp(argv[1], "quick") == 0;
    printf("Matvec Tree Kernel Tests\n");
    printf("========================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    RUN_TEST(tree);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
