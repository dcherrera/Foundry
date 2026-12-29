/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_metal_bf16.c — fm_matvec_bf16 and fm_gemm_bf16 against a
 * double-precision CPU reference over the same widened BF16 weights.
 *
 * Shapes are a dense decoder's (2048 / 6144 wide) and an audio encoder's
 * (1024 / 4096 / 4320 / 9 wide), plus edge shapes that are not multiples of
 * any tile (rows % 4, rows % 32, m / n / k % 64, k < 32). The bound is the
 * worst |gpu - ref| over the output RMS, <= 1e-5 (float32 accumulation of a
 * few thousand products) for the matvec, <= 2e-5 for the GEMM (MPS SGEMM's
 * single-accumulator order, see gemm_ok); every case prints what it measured.
 *
 * Weights sit at a non-zero offset inside their buffer, the way a tensor
 * sits inside a no-copy region, so the binding offset is exercised too.
 *
 * Exits 77 when no Metal device is present.
 */

#include "lib/test.h"
#include "metal/fm_metal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REL_TOL   1e-5
#define W_OFFSET  4096   /* bytes before the weight inside its buffer */
#define BAD_ERR   1e30     /* a setup failure or a NaN (INFINITY is undefined under -ffast-math) */

static uint32_t rng = 0x2545f491u;

static float urand(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return (float)((int32_t)rng) / 2147483648.0f;
}

static uint16_t to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);   /* round to nearest even */
}

static double from_bf16(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return (double)f;
}

static double gelu_d(double v)
{
    return 0.5 * v * (1.0 + erf(v / sqrt(2.0)));
}

/* A weight buffer with W_OFFSET bytes of junk first, then rows x cols BF16. */
static fm_buffer *make_weight(int rows, int cols, uint16_t **host)
{
    size_t bytes = W_OFFSET + (size_t)rows * (size_t)cols * 2;
    fm_buffer *b = fm_buffer_alloc(bytes);
    if (!b)
        return NULL;
    uint8_t *p = fm_buffer_data(b);
    memset(p, 0x7f, W_OFFSET);
    uint16_t *w = (uint16_t *)(p + W_OFFSET);
    for (size_t i = 0; i < (size_t)rows * (size_t)cols; i++)
        w[i] = to_bf16(urand() * 0.5f);
    *host = w;
    return b;
}

static fm_buffer *make_floats(size_t n, float scale, float **host)
{
    fm_buffer *b = fm_buffer_alloc(n * sizeof(float));
    if (!b)
        return NULL;
    float *p = fm_buffer_data(b);
    for (size_t i = 0; i < n; i++)
        p[i] = urand() * scale;
    *host = p;
    return b;
}

/* Worst |got - ref| over rms(ref). */
static double rel_err(const float *got, const double *ref, size_t n)
{
    double ss = 0.0, worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        ss += ref[i] * ref[i];
        double d = fabs((double)got[i] - ref[i]);
        worst = d > worst ? d : worst;
        if (!(d == d))   /* NaN */
            return BAD_ERR;
    }
    double rms = sqrt(ss / (double)n);
    return rms > 0.0 ? worst / rms : worst;
}

static double epilogue(double v, unsigned flags, const float *bias, int o, float prev)
{
    if (flags & FM_BF16_BIAS)
        v += bias[o];
    if (flags & FM_BF16_GELU)
        v = gelu_d(v);
    if (flags & FM_BF16_ACCUMULATE)
        v += prev;
    return v;
}

/* One matvec case; returns the measured error (BAD_ERR on a setup failure). */
static double matvec_case(int rows, int cols, unsigned flags)
{
    uint16_t *w;
    float *x, *bias, *out;
    fm_buffer *wb = make_weight(rows, cols, &w), *xb = make_floats((size_t)cols, 1.0f, &x);
    fm_buffer *bb = make_floats((size_t)rows, 0.25f, &bias), *ob = make_floats((size_t)rows, 1.0f, &out);
    double *ref = malloc((size_t)rows * sizeof(double)), err = BAD_ERR;
    if (wb && xb && bb && ob && ref) {
        for (int r = 0; r < rows; r++) {
            double s = 0.0;
            for (int c = 0; c < cols; c++)
                s += from_bf16(w[(size_t)r * cols + c]) * (double)x[c];
            ref[r] = epilogue(s, flags, bias, r, out[r]);
        }
        fm_matvec_bf16(fm_bufref_at(wb, W_OFFSET), fm_bufref_at(xb, 0), fm_bufref_at(bb, 0), fm_bufref_at(ob, 0),
                       rows, cols, flags);
        fm_sync();
        err = rel_err(out, ref, (size_t)rows);
    }
    printf("    matvec %5d x %5d flags %u: rel err %.3g\n", rows, cols, flags, err);
    free(ref);
    fm_buffer_free(wb);
    fm_buffer_free(xb);
    fm_buffer_free(bb);
    fm_buffer_free(ob);
    return err;
}

static double seq_err_last; /* the same case summed in float, in order (a CPU loop), vs the reference */

static double gemm_case(int m, int n, int k, unsigned flags)
{
    uint16_t *w;
    float *x, *bias, *y;
    fm_buffer *wb = make_weight(n, k, &w), *xb = make_floats((size_t)m * k, 1.0f, &x);
    fm_buffer *bb = make_floats((size_t)n, 0.25f, &bias), *yb = make_floats((size_t)m * n, 1.0f, &y);
    double *ref = malloc((size_t)m * n * sizeof(double)), *wd = malloc((size_t)n * k * sizeof(double)), err = BAD_ERR;
    float *seq = malloc((size_t)m * n * sizeof(float));
    seq_err_last = BAD_ERR;
    if (wb && xb && bb && yb && ref && wd && seq) {
        for (size_t i = 0; i < (size_t)n * k; i++)
            wd[i] = from_bf16(w[i]);
        for (int r = 0; r < m; r++)
            for (int o = 0; o < n; o++) {
                double s = 0.0;
                const float *xr = x + (size_t)r * k;
                const double *wr = wd + (size_t)o * k;
                for (int i = 0; i < k; i++)
                    s += wr[i] * (double)xr[i];
                ref[(size_t)r * n + o] = epilogue(s, flags, bias, o, y[(size_t)r * n + o]);
                float f = 0.0f;
                for (int i = 0; i < k; i++)
                    f += (float)wr[i] * xr[i];
                seq[(size_t)r * n + o] = (float)epilogue((double)f, flags, bias, o, y[(size_t)r * n + o]);
            }
        fm_gemm_bf16(fm_bufref_at(xb, 0), fm_bufref_at(wb, W_OFFSET), fm_bufref_at(bb, 0), fm_bufref_at(yb, 0), m, n,
                     k, flags);
        fm_sync();
        err = rel_err(y, ref, (size_t)m * n);
        seq_err_last = rel_err(seq, ref, (size_t)m * n);
    }
    printf("    gemm %4d x %5d x %5d flags %u: rel err %.3g (a float loop: %.3g)\n", m, n, k, flags, err,
           seq_err_last);
    free(ref);
    free(seq);
    free(wd);
    fm_buffer_free(wb);
    fm_buffer_free(xb);
    fm_buffer_free(bb);
    fm_buffer_free(yb);
    return err;
}

static void test_matvec_decoder_shapes(void)
{
    ASSERT_TRUE(matvec_case(2048, 2048, 0) <= REL_TOL);    /* q / o */
    ASSERT_TRUE(matvec_case(1024, 2048, 0) <= REL_TOL);    /* k / v */
    ASSERT_TRUE(matvec_case(6144, 2048, 0) <= REL_TOL);    /* gate / up */
    ASSERT_TRUE(matvec_case(2048, 6144, FM_BF16_ACCUMULATE) <= REL_TOL);   /* down + residual */
    ASSERT_TRUE(matvec_case(9497, 2048, 0) <= REL_TOL);    /* a slice of the head; rows % 32 != 0 */
}

static void test_matvec_flags_and_edges(void)
{
    ASSERT_TRUE(matvec_case(1024, 4096, FM_BF16_BIAS) <= REL_TOL);
    ASSERT_TRUE(matvec_case(1024, 1024, FM_BF16_BIAS | FM_BF16_GELU) <= REL_TOL);
    ASSERT_TRUE(matvec_case(37, 24, FM_BF16_BIAS | FM_BF16_ACCUMULATE) <= REL_TOL);   /* rows % 4, cols < 256 */
    ASSERT_TRUE(matvec_case(3, 8, 0) <= REL_TOL);
}

/* MPS SGEMM sums each output over k in one accumulator: measured on an M4, 4.8e-6 at k 1024 to 1.1e-5 at k 4096
 * (a CPU float loop, printed beside it for scale: 0.9e-6 to 1.8e-6). Bound 2e-5. */
#define GEMM_TOL 2e-5

static int gemm_ok(double err)
{
    return err <= GEMM_TOL;
}

static void test_gemm_encoder_shapes(void)
{
    ASSERT_TRUE(gemm_ok(gemm_case(104, 1024, 1024, FM_BF16_BIAS)));                  /* q / k / v / out */
    ASSERT_TRUE(gemm_ok(gemm_case(104, 4096, 1024, FM_BF16_BIAS | FM_BF16_GELU)));   /* fc1 */
    ASSERT_TRUE(gemm_ok(gemm_case(104, 1024, 4096, FM_BF16_BIAS)));                  /* fc2 */
    ASSERT_TRUE(gemm_ok(gemm_case(208, 480, 4320, FM_BF16_BIAS | FM_BF16_GELU)));    /* conv2 / conv3 */
    ASSERT_TRUE(gemm_ok(gemm_case(400, 480, 9, FM_BF16_BIAS | FM_BF16_GELU)));       /* conv1: k < 32 */
}

static void test_gemm_decoder_prefill_and_edges(void)
{
    ASSERT_TRUE(gemm_ok(gemm_case(130, 2048, 2048, FM_BF16_ACCUMULATE)));   /* o + residual */
    ASSERT_TRUE(gemm_ok(gemm_case(65, 6144, 2048, 0)));                     /* gate / up */
    ASSERT_TRUE(gemm_ok(gemm_case(65, 63, 33, FM_BF16_BIAS)));              /* every dim off the tiles */
    ASSERT_TRUE(gemm_ok(gemm_case(1, 1024, 7, 0)));
}

static void test_rejects_bad_shapes(void)
{
    /* cols % 8 != 0 must not dispatch: the output keeps its sentinel. */
    fm_buffer *w = fm_buffer_alloc(64), *x = fm_buffer_alloc(64), *o = fm_buffer_alloc(64);
    ASSERT_NOT_NULL(w);
    ASSERT_NOT_NULL(o);
    float *out = fm_buffer_data(o);
    out[0] = 12345.0f;
    fm_matvec_bf16(fm_bufref_at(w, 0), fm_bufref_at(x, 0), fm_bufref_at(x, 0), fm_bufref_at(o, 0), 1, 7, 0);
    fm_sync();
    ASSERT_TRUE(out[0] == 12345.0f);
    /* ACCUMULATE with GELU is refused by the GEMM: a run would leave GELU(0 + -3) = -0.004 there. */
    memset(fm_buffer_data(w), 0, 64);
    memset(fm_buffer_data(x), 0, 64);
    out[0] = -3.0f;
    fm_gemm_bf16(fm_bufref_at(x, 0), fm_bufref_at(w, 0), fm_bufref_at(x, 0), fm_bufref_at(o, 0), 1, 1, 8,
                 FM_BF16_ACCUMULATE | FM_BF16_GELU);
    fm_sync();
    ASSERT_TRUE(out[0] == -3.0f);
    fm_buffer_free(w);
    fm_buffer_free(x);
    fm_buffer_free(o);
}

int main(void)
{
    printf("\n  Metal BF16 matvec / GEMM tests\n  ==============================\n\n");
    if (fm_init() != 0 || !fm_available()) {
        fprintf(stderr, "  Metal unavailable — skipping.\n\n");
        return 77;
    }
    if (!fm_shaders_available()) {
        fprintf(stderr, "  shader library did not build\n");
        return 1;
    }
    RUN_TEST(matvec_decoder_shapes);
    RUN_TEST(matvec_flags_and_edges);
    RUN_TEST(gemm_encoder_shapes);
    RUN_TEST(gemm_decoder_prefill_and_edges);
    RUN_TEST(rejects_bad_shapes);
    fm_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
