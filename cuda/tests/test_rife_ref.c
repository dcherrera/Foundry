/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_rife_ref.c — the frame-interpolation C references (cuda/fc_rife_ref.c) against
 * independent definitions, host only:
 *   resize   vs bilinear in double from the align_corners-off formula; identity size returns
 *            the input bit for bit; mul scales.
 *   warp     zero flow returns the input bit for bit; integer flow is a shifted copy with the
 *            border repeated; fractional flow vs grid_sample-style bilinear in double.
 *   col2im   GEMM columns of a random ConvTranspose 4x4 s2 p1 vs the transposed convolution
 *            summed directly in double (oy = 2 iy - 1 + ky, ox = 2 ix - 1 + kx).
 *   shuffle  vs the PixelShuffle(2) definition, other loop order, bit for bit.
 *   bias / resconv / LeakyReLU  vs the formulas in double (a product and a sum, rounded).
 *   sigmoid  within one float ulp of libm's double result over [-30, 30], 0 and 1 at the far
 *            ends, 0.5 at 0; blend vs the formula in double.
 * Red-proof: cuda/tests/rife_ref_mutants.sh. Build: make test-rife-ref.
 * Last line: "ok test_rife_ref" or "FAIL test_rife_ref (N failures)".
 */
#include "cuda/fc_rife_ref.h"
#include "cuda_kernels/rife_math.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail;
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            g_fail++;                                                                              \
            printf("FAIL: " __VA_ARGS__);                                                          \
            printf("\n");                                                                          \
        }                                                                                          \
    } while (0)

static uint32_t g_rng = 0x2545F491u;
static float frand(float lo, float hi)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return lo + (hi - lo) * (float)(g_rng >> 8) / 16777216.0f;
}

static float *rnd(size_t n, float lo, float hi)
{
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        p[i] = frand(lo, hi);
    return p;
}

/* bilinear sample of plane p (h x w) at (sy, sx), both inside [0, h-1] x [0, w-1], in double */
static double bilin(const float *p, int h, int w, double sy, double sx)
{
    int y0 = (int)floor(sy), x0 = (int)floor(sx);
    int y1 = y0 + 1 < h ? y0 + 1 : y0, x1 = x0 + 1 < w ? x0 + 1 : x0;
    double ay = sy - y0, ax = sx - x0;
    return (1 - ay) * ((1 - ax) * p[(size_t)y0 * w + x0] + ax * p[(size_t)y0 * w + x1]) +
           ay * ((1 - ax) * p[(size_t)y1 * w + x0] + ax * p[(size_t)y1 * w + x1]);
}

static void resize_case(int C, int hi, int wi, int ho, int wo, float mul)
{
    float *x = rnd((size_t)C * hi * wi, -1.0f, 1.0f),
          *y = malloc((size_t)C * ho * wo * sizeof(float));
    fc_ref_resize_bilinear(x, y, C, hi, wi, ho, wo, mul);
    double worst = 0.0;
    for (int c = 0; c < C; c++)
        for (int oy = 0; oy < ho; oy++)
            for (int ox = 0; ox < wo; ox++) {
                double sy = fmax(0.0, (oy + 0.5) * hi / ho - 0.5),
                       sx = fmax(0.0, (ox + 0.5) * wi / wo - 0.5);
                sy = fmin(sy, hi - 1), sx = fmin(sx, wi - 1);
                double want = bilin(x + (size_t)c * hi * wi, hi, wi, sy, sx) * mul;
                worst = fmax(worst, fabs(want - y[((size_t)c * ho + oy) * wo + ox]));
            }
    /* the source coordinate is a float: up to an ulp of max(hi, wi) off, times a slope of at most 2 */
    double tol = (4e-6 + 4.0 * 0x1p-23 * (hi > wi ? hi : wi)) * fabs(mul);
    CHECK(worst <= tol, "resize %dx%d -> %dx%d mul %g: max |delta| %g", hi, wi, ho, wo, mul, worst);
    free(x), free(y);
}

static void resize_tests(void)
{
    resize_case(3, 36, 64, 576, 1024, 16.0f);   /* a block-0 upsample (flow x 16) */
    resize_case(5, 576, 1024, 36, 64, 0.0625f); /* the block-0 downsample (flow / 16) */
    resize_case(2, 37, 50, 74, 100, 1.0f);
    resize_case(2, 72, 130, 41, 137, 1.0f); /* neither side a multiple */
    float *x = rnd(3 * 24 * 40, 0.25f, 1.0f), *y = malloc(3 * 24 * 40 * sizeof(float));
    fc_ref_resize_bilinear(x, y, 3, 24, 40, 24, 40, 1.0f);
    CHECK(!memcmp(x, y, 3 * 24 * 40 * sizeof(float)), "identity resize not bit-exact");
    free(x), free(y);
}

static void warp_tests(void)
{
    enum { C = 3, H = 48, W = 80 };
    size_t P = (size_t)H * W;
    float *x = rnd(C * P, 0.0f, 1.0f), *f = calloc(2 * P, sizeof(float)),
          *y = malloc(C * P * sizeof(float));
    fc_ref_warp_bilinear_border(x, f, y, C, H, W);
    CHECK(!memcmp(x, y, C * P * sizeof(float)), "zero-flow warp not bit-exact");
    for (size_t i = 0; i < P; i++)
        f[i] = 3.0f, f[P + i] = -2.0f; /* sample (j + 3, i - 2), border repeated */
    fc_ref_warp_bilinear_border(x, f, y, C, H, W);
    int bad = 0;
    for (int c = 0; c < C; c++)
        for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++) {
                int si = i - 2 < 0 ? 0 : i - 2, sj = j + 3 > W - 1 ? W - 1 : j + 3;
                bad +=
                    y[(size_t)c * P + (size_t)i * W + j] != x[(size_t)c * P + (size_t)si * W + sj];
            }
    CHECK(bad == 0, "integer-flow warp: %d pixels not the shifted copy", bad);
    for (size_t i = 0; i < 2 * P; i++)
        f[i] = frand(-20.0f, 20.0f);
    fc_ref_warp_bilinear_border(x, f, y, C, H, W);
    double worst = 0.0;
    for (int c = 0; c < C; c++)
        for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++) {
                size_t at = (size_t)i * W + j;
                double sx = fmin(fmax((double)((float)j + f[at]), 0.0), W - 1);
                double sy = fmin(fmax((double)((float)i + f[P + at]), 0.0), H - 1);
                worst = fmax(worst,
                             fabs(bilin(x + (size_t)c * P, H, W, sy, sx) - y[(size_t)c * P + at]));
            }
    CHECK(worst <= 2e-6, "fractional warp: max |delta| %g", worst);
    free(x), free(f), free(y);
}

static void col2im_case(int ci_n, int co_n, int H, int W)
{
    size_t np = (size_t)H * W, m = (size_t)co_n * 16;
    float *x = rnd(ci_n * np, -1.0f, 1.0f), *w = rnd(ci_n * m, -0.2f, 0.2f),
          *b = rnd(co_n, -0.5f, 0.5f);
    float *cols = calloc(m * np, sizeof(float)), *y = malloc((size_t)co_n * 4 * np * sizeof(float));
    for (size_t r = 0; r < m; r++) /* cols = W^T x, w [ci][co][4][4] */
        for (int ci = 0; ci < ci_n; ci++)
            for (size_t p = 0; p < np; p++)
                cols[r * np + p] += w[(size_t)ci * m + r] * x[ci * np + p];
    fc_ref_col2im_4x4s2(cols, b, y, co_n, H, W);
    double worst = 0.0;
    int oh = 2 * H, ow = 2 * W;
    for (int co = 0; co < co_n; co++)
        for (int oy = 0; oy < oh; oy++)
            for (int ox = 0; ox < ow; ox++) {
                double s = b[co], mag = fabs(b[co]);
                for (int ci = 0; ci < ci_n; ci++)
                    for (int ky = 0; ky < 4; ky++)
                        for (int kx = 0; kx < 4; kx++) {
                            int ty = oy + 1 - ky, tx = ox + 1 - kx; /* = 2 iy, 2 ix */
                            if (ty < 0 || tx < 0 || ty % 2 || tx % 2 || ty / 2 >= H || tx / 2 >= W)
                                continue;
                            double t = (double)w[((size_t)ci * co_n + co) * 16 + ky * 4 + kx] *
                                       x[ci * np + (size_t)(ty / 2) * W + tx / 2];
                            s += t, mag += fabs(t);
                        }
                double err = fabs(s - y[((size_t)co * oh + oy) * ow + ox]) / (mag + 1e-30);
                worst = fmax(worst, err);
            }
    CHECK(worst <= (ci_n + 8) * 6e-8, "col2im %d->%d at %dx%d: worst relative error %g", ci_n, co_n,
          H, W, worst);
    free(x), free(w), free(b), free(cols), free(y);
}

static void shuffle_tests(void)
{
    enum { C = 13, H = 9, W = 14 };
    float *x = rnd((size_t)4 * C * H * W, -1.0f, 1.0f),
          *y = malloc((size_t)4 * C * H * W * sizeof(float));
    fc_ref_pixel_shuffle2(x, y, C, H, W);
    int bad = 0;
    for (int k = 0; k < C; k++)
        for (int oy = 0; oy < 2 * H; oy++)
            for (int ox = 0; ox < 2 * W; ox++)
                bad += y[((size_t)k * 2 * H + oy) * 2 * W + ox] !=
                       x[((size_t)(4 * k + 2 * (oy % 2) + ox % 2) * H + oy / 2) * W + ox / 2];
    CHECK(bad == 0, "pixel shuffle: %d elements misplaced", bad);
    free(x), free(y);
}

static float leakyd(double v)
{
    return (float)(v < 0 ? (double)(float)v * (double)0.2f : v);
}

static void pointwise_tests(void)
{
    enum { C = 6, HW = 1000 };
    float *y = rnd(C * HW, -2.0f, 2.0f), *y0 = malloc(C * HW * sizeof(float)),
          *b = rnd(C, -1.0f, 1.0f);
    memcpy(y0, y, C * HW * sizeof(float));
    fc_ref_bias_leaky_chw(y, b, C, HW, 1);
    int bad = 0;
    for (int c = 0; c < C; c++)
        for (int i = 0; i < HW; i++)
            bad += y[c * HW + i] != leakyd((float)((double)y0[c * HW + i] + b[c]));
    CHECK(bad == 0, "bias + leaky: %d elements wrong", bad);
    memcpy(y, y0, C * HW * sizeof(float));
    fc_ref_bias_leaky_chw(y, NULL, C, HW, 0);
    CHECK(!memcmp(y, y0, C * HW * sizeof(float)), "no bias, no leaky: not a no-op");
    float *conv = rnd(C * HW, -2.0f, 2.0f), *x = rnd(C * HW, -2.0f, 2.0f),
          *beta = rnd(C, 0.1f, 1.5f);
    fc_ref_resconv_leaky(conv, x, beta, y, C, HW);
    bad = 0;
    for (int c = 0; c < C; c++)
        for (int i = 0; i < HW; i++) {
            float pr = (float)((double)conv[c * HW + i] * beta[c]);
            bad += y[c * HW + i] != leakyd((float)((double)pr + x[c * HW + i]));
        }
    CHECK(bad == 0, "resconv: %d elements wrong", bad);
    free(y), free(y0), free(b), free(conv), free(x), free(beta);
}

static void sigmoid_tests(void)
{
    int bad = 0;
    for (int i = -30000; i <= 30000; i++) {
        float xf = (float)i * 0.001f;
        double want = 1.0 / (1.0 + exp(-(double)xf));
        float got = fc_rife_sigmoid(xf), near = (float)want;
        bad += got != near && got != nextafterf(near, 2.0f) && got != nextafterf(near, -1.0f);
    }
    CHECK(bad == 0, "sigmoid: %d inputs more than one ulp from libm", bad);
    CHECK(fc_rife_sigmoid(0.0f) == 0.5f && fc_rife_sigmoid(-800.0f) == 0.0f &&
              fc_rife_sigmoid(800.0f) == 1.0f,
          "sigmoid at 0 / -800 / 800: %g %g %g", fc_rife_sigmoid(0.0f), fc_rife_sigmoid(-800.0f),
          fc_rife_sigmoid(800.0f));
    enum { C = 3, HW = 4096 };
    float *a = rnd(C * HW, 0.0f, 1.0f), *b = rnd(C * HW, 0.0f, 1.0f), *m = rnd(HW, -8.0f, 8.0f);
    float *o = malloc(C * HW * sizeof(float));
    fc_ref_sigmoid_blend(a, b, m, o, C, HW);
    double worst = 0.0;
    for (int c = 0; c < C; c++)
        for (int i = 0; i < HW; i++) {
            double s = 1.0 / (1.0 + exp(-(double)m[i]));
            worst = fmax(worst, fabs(a[c * HW + i] * s + b[c * HW + i] * (1 - s) - o[c * HW + i]));
        }
    CHECK(worst <= 3e-7, "blend: max |delta| %g", worst);
    free(a), free(b), free(m), free(o);
}

/* RGB8 <-> planes against their definitions: every byte k comes in as k / 255 and goes back out as k;
 * values round to the nearest level; out-of-range values clamp. */
static void rgb8_tests(void)
{
    unsigned char rgb[3 * 256], back[3 * 256];
    float x[3 * 256];
    for (int p = 0; p < 256; p++)
        for (int c = 0; c < 3; c++)
            rgb[3 * p + c] = (unsigned char)(p + 85 * c);   /* every byte in each channel, channels apart */
    fc_ref_rgb8_to_chw(rgb, x, 256);
    int bad = 0;
    for (int p = 0; p < 256; p++)
        for (int c = 0; c < 3; c++)
            bad += x[c * 256 + p] != (float)(unsigned char)(p + 85 * c) / 255.0f;
    CHECK(bad == 0, "rgb8 in: %d values not k / 255", bad);
    fc_ref_chw_to_rgb8(x, back, 256);
    CHECK(!memcmp(rgb, back, sizeof(rgb)), "rgb8 round trip not the identity");
    const float v[6] = { -1.0f, 0.0f, 1.0f, 2.0f, 1.6f / 255.0f, 254.4f / 255.0f };
    const unsigned char want[6] = { 0, 0, 255, 255, 2, 254 };
    float y[3 * 6];
    unsigned char o[3 * 6];
    for (int i = 0; i < 6; i++)
        y[i] = y[6 + i] = y[12 + i] = v[i];
    fc_ref_chw_to_rgb8(y, o, 6);
    bad = 0;
    for (int i = 0; i < 6; i++)
        bad += o[3 * i] != want[i];
    CHECK(bad == 0, "rgb8 out: %d clamps / roundings wrong", bad);
}

int main(void)
{
    resize_tests();
    warp_tests();
    col2im_case(16, 4, 18, 32); /* Head cnn3 */
    col2im_case(192, 52, 2, 4); /* block 0 lastconv at 1/16 of 64 x 128 */
    col2im_case(32, 52, 9, 13); /* block 4 lastconv, odd sides */
    shuffle_tests();
    pointwise_tests();
    sigmoid_tests();
    rgb8_tests();
    if (g_fail)
        printf("FAIL test_rife_ref (%d failures)\n", g_fail);
    else
        printf("ok test_rife_ref\n");
    return g_fail ? 1 : 0;
}
