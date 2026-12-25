/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_dit_ref.c — the DiT / VAE C references (cuda/fc_dit_ref.c) against plain double math
 * (host only, no GPU)
 *
 * The kernels are tested bit for bit against these references (test_dit_ops.c), so this test
 * is what says the references compute the right thing: modulate, gated add (tanh and plain),
 * SwiGLU, RoPE (both pair layouts, the 3-axis table), GroupNorm (+ SiLU), 2x upsample and
 * Q8_0 dequant, each within a float-rounding bound of a double computation; SiLU within
 * 1 float ulp of libm, and its fast host form (fc_ref_silu) bit-equal to it; binary16 ->
 * binary32 exact on all 65,536 codes.
 *
 * Red proof: build with -DFC_DIT_REF_RED=N, N = 1 (RoPE called with the other pair layout),
 * 2 (GroupNorm with 16 groups for 32), 3 (gated add without tanh), 4 (Q8_0 rows read one
 * column short), or -DFC_REF_SILU_RED=1 (fc_ref_silu through a float exp); each must fail.
 *
 * Build: make test-dit-ref (compiled -fno-fast-math -ffp-contract=off).
 */

#ifndef FC_DIT_REF_RED
#define FC_DIT_REF_RED 0
#endif

#include "lib/test.h"
#include "cuda/fc_dit_ref.h"
#include "cuda_kernels/dit_math.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 0x9E3779B9u;

static float frand(float lo, float hi)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return lo + (hi - lo) * (float)(rng_state >> 8) / 16777216.0f;
}

static float *rand_buf(size_t n, float lo, float hi)
{
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        p[i] = frand(lo, hi);
    return p;
}

/* |got - want| / (|want| + floor): relative error with an absolute floor. */
static double rel_err(double got, double want, double floor_abs)
{
    return fabs(got - want) / (fabs(want) + floor_abs);
}

static int32_t float_ordinal(float f)
{
    int32_t i;
    memcpy(&i, &f, sizeof i);
    return i < 0 ? (int32_t)0x80000000 - i : i;
}

static void test_modulate_and_gate(void)
{
    const int rows = 37, cols = 3840, ld = 3840 + 64;
    float *x = rand_buf((size_t)rows * ld, -4, 4), *y = rand_buf((size_t)rows * ld, -4, 4);
    float *sc = rand_buf(cols, -1, 1), *sh = rand_buf(cols, -1, 1), *g = rand_buf(cols, -3, 3);
    float *o = malloc(sizeof(float) * (size_t)rows * ld);
    fc_ref_modulate_nx(x, sc, sh, o, rows, cols, ld, ld);
    double worst = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            double want = (double)x[r * ld + c] * (1.0 + sc[c]) + sh[c];
            double mag = fabs((double)x[r * ld + c] * (1.0 + sc[c])) + fabs(sh[c]);
            double e = fabs(o[r * ld + c] - want) / (mag + 1e-30);
            worst = e > worst ? e : worst;
        }
    printf("    modulate: worst error %.3g of the terms\n", worst);
    ASSERT_TRUE(worst < 4e-7);

    memcpy(o, x, sizeof(float) * (size_t)rows * ld);
#if FC_DIT_REF_RED == 3
    fc_ref_gated_add_nx(o, g, y, rows, cols, ld, ld, 0);
#else
    fc_ref_gated_add_nx(o, g, y, rows, cols, ld, ld, 1);
#endif
    worst = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            double want = (double)x[r * ld + c] + tanh((double)g[c]) * y[r * ld + c];
            double mag = fabs(x[r * ld + c]) + fabs(tanh((double)g[c]) * y[r * ld + c]);
            double e = fabs(o[r * ld + c] - want) / (mag + 1e-30);
            worst = e > worst ? e : worst;
        }
    printf("    gated_add tanh: worst error %.3g of the terms\n", worst);
    ASSERT_TRUE(worst < 1e-6);
    free(x), free(y), free(sc), free(sh), free(g), free(o);
}

static void test_swiglu_and_silu(void)
{
    long n = 0, worst_ulp = 0;
    for (float x = -90.0f; x <= 90.0f; x = nextafterf(x, INFINITY)) {
        float want = (float)((double)x / (1.0 + exp(-(double)x)));
        long d = labs((long)float_ordinal(fc_dm_silu(x)) - float_ordinal(want));
        worst_ulp = d > worst_ulp ? d : worst_ulp;
        n++;
        for (int s = 0; s < 2039 && x <= 90.0f; s++)
            x = nextafterf(x, INFINITY);
    }
    printf("    silu: %ld points, worst %ld ulp vs libm\n", n, worst_ulp);
    ASSERT_TRUE(worst_ulp <= 1);

    /* fc_ref_silu == fc_dm_silu bit for bit: a sweep, uniform draws like the kernels' tests
     * feed (where 1 in 2^12 takes the slow path), and the edges */
    long m = 0, differ = 0;
    const float edges[] = { 0.0f, -0.0f, 1e-45f, -1e-45f, 1e-38f, -1e-38f, 88.7f, -88.7f,
                            -103.9f, -104.0f, -745.5f, 3e38f, -3e38f, INFINITY, -INFINITY };
    for (size_t i = 0; i < sizeof edges / sizeof edges[0]; i++, m++)
        differ += float_ordinal(fc_ref_silu(edges[i])) != float_ordinal(fc_dm_silu(edges[i]));
    for (float x = -120.0f; x <= 120.0f; x = nextafterf(x, INFINITY), m++) {
        differ += float_ordinal(fc_ref_silu(x)) != float_ordinal(fc_dm_silu(x));
        for (int s = 0; s < 4093 && x <= 120.0f; s++)
            x = nextafterf(x, INFINITY);
    }
    for (int i = 0; i < 1 << 20; i++, m++) {
        float x = frand(-10, 10);
        differ += float_ordinal(fc_ref_silu(x)) != float_ordinal(fc_dm_silu(x));
    }
    float nan_in = nanf("");
    differ += !isnan(fc_ref_silu(nan_in));
    printf("    fc_ref_silu vs fc_dm_silu: %ld points, %ld differ\n", m, differ);
    ASSERT_TRUE(differ == 0);

    const int rows = 9, cols = 10240, ld = 2 * cols;   /* a fused [rows][2F] gate|up buffer */
    float *ab = rand_buf((size_t)rows * ld, -8, 8), *o = malloc(sizeof(float) * rows * cols);
    fc_ref_swiglu_nx(ab, ab + cols, o, rows, cols, ld, cols);
    double worst = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            double a = ab[r * ld + c], b = ab[r * ld + cols + c];
            double e = rel_err(o[r * cols + c], a / (1 + exp(-a)) * b, 1e-3);
            worst = e > worst ? e : worst;
        }
    printf("    swiglu: worst rel %.3g\n", worst);
    ASSERT_TRUE(worst < 2e-7);
    free(ab), free(o);
}

/* 3-axis table at the DiT's split (32, 48, 48), theta 256, then both pair layouts. */
static void test_rope3(void)
{
    const int rows = 50, heads = 3, hd = 128, half = 64, ld = heads * hd;
    const int axes[3] = { 32, 48, 48 };
    int *pos = malloc(sizeof(int) * rows * 3);
    for (int r = 0; r < rows; r++) {
        pos[r * 3] = r < 20 ? r + 1 : 21;          /* caption rows, then image rows */
        pos[r * 3 + 1] = r < 20 ? 0 : (r - 20) / 6;
        pos[r * 3 + 2] = r < 20 ? 0 : (r - 20) % 6;
    }
    float *ct = malloc(sizeof(float) * rows * half), *st = malloc(sizeof(float) * rows * half);
    fc_ref_rope3_table(pos, rows, axes, 256.0, ct, st);
    double worst_tab = 0;
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < half; i++) {
            int a = i < 16 ? 0 : i < 40 ? 1 : 2, j = i < 16 ? i : i < 40 ? i - 16 : i - 40;
            double ang = pos[r * 3 + a] * pow(256.0, -2.0 * j / axes[a]);
            double e = fabs(ct[r * half + i] - cos(ang)) + fabs(st[r * half + i] - sin(ang));
            worst_tab = e > worst_tab ? e : worst_tab;
        }
    ASSERT_TRUE(worst_tab < 1.2e-7);
    for (int inter = 0; inter <= 1; inter++) {
        float *x = rand_buf((size_t)rows * ld, -2, 2), *x0 = malloc(sizeof(float) * rows * ld);
        memcpy(x0, x, sizeof(float) * rows * ld);
#if FC_DIT_REF_RED == 1
        fc_ref_rope3_apply(x, ct, st, rows, heads, hd, ld, !inter);
#else
        fc_ref_rope3_apply(x, ct, st, rows, heads, hd, ld, inter);
#endif
        double worst = 0;
        for (int r = 0; r < rows; r++)
            for (int h = 0; h < heads; h++)
                for (int i = 0; i < half; i++) {
                    int ia = inter ? 2 * i : i, ib = inter ? 2 * i + 1 : i + half;
                    const float *s = x0 + r * ld + h * hd;
                    double c = ct[r * half + i], sn = st[r * half + i];
                    double wa = s[ia] * c - s[ib] * sn, wb = s[ia] * sn + s[ib] * c;
                    double e = fabs(x[r * ld + h * hd + ia] - wa) +
                               fabs(x[r * ld + h * hd + ib] - wb);
                    worst = e > worst ? e : worst;
                }
        printf("    rope3 %s: worst abs %.3g\n", inter ? "interleaved" : "neox", worst);
        ASSERT_TRUE(worst < 2e-6);
        free(x), free(x0);
    }
    free(pos), free(ct), free(st);
}

/* GroupNorm at a VAE shape (512 channels, 32 groups) over a plane with an offset mean. */
static void test_group_norm(void)
{
    const int C = 512, HW = 48 * 40, G = 32, cpg = C / G;
    float *x = rand_buf((size_t)C * HW, -3, 5), *gm = rand_buf(C, 0.5f, 1.5f);
    float *bt = rand_buf(C, -0.5f, 0.5f), *y = malloc(sizeof(float) * (size_t)C * HW);
    for (int silu = 0; silu <= 1; silu++) {
#if FC_DIT_REF_RED == 2
        fc_ref_group_norm(x, gm, bt, y, C, HW, 16, 1e-6f, silu);
#else
        fc_ref_group_norm(x, gm, bt, y, C, HW, G, 1e-6f, silu);
#endif
        double worst = 0;
        for (int g = 0; g < G; g++) {
            double sum = 0, sq = 0;
            size_t n = (size_t)cpg * HW, base = (size_t)g * n;
            for (size_t i = 0; i < n; i++)
                sum += x[base + i];
            double mean = sum / n;
            for (size_t i = 0; i < n; i++)
                sq += (x[base + i] - mean) * (x[base + i] - mean);
            double inv = 1.0 / sqrt(sq / n + 1e-6);
            for (size_t i = 0; i < n; i++) {
                int c = (int)((base + i) / HW);
                double v = (x[base + i] - mean) * inv * gm[c] + bt[c];
                if (silu)
                    v = v / (1 + exp(-v));
                double e = fabs(y[base + i] - v);
                worst = e > worst ? e : worst;
            }
        }
        printf("    group_norm silu=%d: worst abs %.3g\n", silu, worst);
        ASSERT_TRUE(worst < 2e-5);
    }
    free(x), free(gm), free(bt), free(y);
}

static void test_upsample_and_q8(void)
{
    const int C = 3, H = 5, W = 7;
    float *x = rand_buf((size_t)C * H * W, -1, 1), *y = malloc(sizeof(float) * C * 4 * H * W);
    fc_ref_upsample2x_nearest(x, y, C, H, W);
    int bad = 0;
    for (int c = 0; c < C; c++)
        for (int oh = 0; oh < 2 * H; oh++)
            for (int ow = 0; ow < 2 * W; ow++)
                bad += y[(c * 2 * H + oh) * 2 * W + ow] != x[(c * H + oh / 2) * W + ow / 2];
    ASSERT_TRUE(bad == 0);
    free(x), free(y);

    const int rows = 5, cols = 96, nb = cols / 32;
    unsigned char *w = malloc((size_t)rows * nb * 34);
    float *o = malloc(sizeof(float) * rows * cols);
    for (size_t i = 0; i < (size_t)rows * nb * 34; i++)
        w[i] = (unsigned char)(frand(0, 256));
    for (int b = 0; b < rows * nb; b++)
        w[b * 34 + 1] &= 0x3B;   /* finite scales: exponent below 31 */
#if FC_DIT_REF_RED == 4
    fc_ref_q8_0_to_f32_rows(w, o, rows, cols - 1);
#else
    fc_ref_q8_0_to_f32_rows(w, o, rows, cols);
#endif
    bad = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            const unsigned char *blk = w + ((size_t)r * nb + c / 32) * 34;
            unsigned h = blk[0] | blk[1] << 8;
            int e = (h >> 10) & 31, m = h & 1023;
            double d = (e ? ldexp(1024 + m, e - 25) : ldexp(m, -24)) * ((h & 0x8000) ? -1 : 1);
            bad += o[r * cols + c] != (float)(d * (signed char)blk[2 + c % 32]);
        }
    ASSERT_TRUE(bad == 0);
    free(w), free(o);
}

static void test_half_to_float_exhaustive(void)
{
    int bad = 0;
    for (unsigned h = 0; h < 65536; h++) {
        int e = (h >> 10) & 31, m = h & 1023;
        float got = fc_dm_half_to_float((unsigned short)h);
        if (e == 31) {
            bad += m ? !isnan(got) : !(isinf(got) && (signbit(got) != 0) == ((h & 0x8000) != 0));
            continue;
        }
        double want = (e ? ldexp(1024 + m, e - 25) : ldexp(m, -24)) * ((h & 0x8000) ? -1 : 1);
        bad += got != (float)want || (signbit(got) != 0) != ((h & 0x8000) != 0);
    }
    ASSERT_TRUE(bad == 0);
}

int main(void)
{
    printf("DiT references vs double math\n");
    RUN_TEST(modulate_and_gate);
    RUN_TEST(swiglu_and_silu);
    RUN_TEST(rope3);
    RUN_TEST(group_norm);
    RUN_TEST(upsample_and_q8);
    RUN_TEST(half_to_float_exhaustive);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
