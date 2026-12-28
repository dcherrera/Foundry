/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_rife_ops.c — the frame-interpolation kernels (cuda_kernels/rife_ops.cu) against their C
 * references, bit for bit, at a 1024x576 interpolation network's shapes on ONE K80 die; the
 * conv paths built on them against convolutions summed in double, within a named bound; and
 * each kernel's time (ms, GB/s) as @assay metric lines.
 *
 * Bit-exact: resize (block 0 and 3 upsamples x16 / x2 of 13 channels, the 28-channel block-0
 * downsample, odd sizes), border warp (3 and 4 channels, flow +-20 px), conv epilogue, ResConv
 * (192 ch at 9x16, 32 ch at 144x256), col2im (Head 4 ch at 288x512, lastconv 52 ch at 144x256),
 * pixel shuffle (13 ch to 576x1024), sigmoid blend (3 ch at 576x1024), fill, RGB8 <-> planes (a
 * 1024x576 frame both ways).
 * Bounded (cuBLAS sums in its own order): conv 3x3 = fc_im2col_3x3_ctx + fc_sgemm_nt_ctx +
 * fc_bias_leaky_chw_ctx and ConvTranspose 4x4 s2 = fc_sgemm_ctx + fc_col2im_4x4s2_ctx, each
 * element within (K + 4) * 2^-24 * (sum |w x| + |b|) of the double sum (K = the GEMM depth).
 *
 * Red proof: cuda/tests/run_rife_gate.sh rebuilds rife_ops.ptx with -DFC_RIFE_RED=1..13; each
 * build must end "gate=FAIL".
 *
 * Build: make USE_CUDA=1 cuda/tests/test_rife_ops (no fast-math, no FMA contraction).
 * Run:   CUDA_VISIBLE_DEVICES=<die> ./cuda/tests/test_rife_ops [quick]
 *        (quick: small shapes, for the red builds)
 * Last line: "RESULT gate=PASS|FAIL".
 */
#define _POSIX_C_SOURCE 200809L

#include "cuda/fc_cuda.h"
#include "cuda/fc_rife_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fail, g_timing;
static fc_cuda_ctx *g_ctx;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint32_t g_rng = 0x68E31DA4u;
static float frand(float lo, float hi)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return lo + (hi - lo) * (float)(g_rng >> 8) / 16777216.0f;
}

static float *host_rand(size_t n, float lo, float hi)
{
    float *p = malloc(n * sizeof(float));
    if (!p) {
        fprintf(stderr, "out of host memory (%zu floats)\n", n);
        exit(2);
    }
    for (size_t i = 0; i < n; i++)
        p[i] = frand(lo, hi);
    return p;
}

static fc_buffer *up(const float *src, size_t n)
{
    fc_buffer *b = fc_buffer_alloc_ctx(g_ctx, n * sizeof(float));
    if (!b) {
        fprintf(stderr, "device alloc of %zu floats failed\n", n);
        exit(2);
    }
    if (src)
        fc_buffer_from_cpu_n(b, src, n * sizeof(float));
    return b;
}

static float *down(fc_buffer *b, size_t n)
{
    float *h = malloc(n * sizeof(float));
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_at(b, h, 0, n * sizeof(float));
    return h;
}

/* GPU buffer vs host reference, bitwise; reports the first difference. */
static void expect_same(const char *what, fc_buffer *got, const float *want, size_t n)
{
    float *g = down(got, n);
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; i++)
        if (memcmp(&g[i], &want[i], sizeof(float)) && !bad++)
            first = i;
    if (bad) {
        printf("FAIL %-40s %zu / %zu differ, first [%zu] gpu %.9g ref %.9g\n", what, bad, n, first,
               g[first], want[first]);
        g_fail++;
    } else {
        printf("ok   %-40s %zu floats bit-identical\n", what, n);
    }
    free(g);
}

/* Time call over reps launches (after one warm-up); GB/s for bytes moved per launch. */
#define TIME_IT(name, bytes, call)                                                                 \
    do {                                                                                           \
        if (!g_timing)                                                                             \
            break;                                                                                 \
        const int reps_ = 20;                                                                      \
        call;                                                                                      \
        fc_sync_ctx(g_ctx);                                                                        \
        double t0_ = now_s();                                                                      \
        for (int r_ = 0; r_ < reps_; r_++)                                                         \
            call;                                                                                  \
        fc_sync_ctx(g_ctx);                                                                        \
        double ms_ = (now_s() - t0_) * 1e3 / reps_;                                                \
        printf("@assay metric step=0 %s_ms=%.4f\n", name, ms_);                                    \
        printf("@assay metric step=0 %s_gbs=%.2f\n", name, (double)(bytes) / ms_ / 1e6);           \
    } while (0)

static void test_resize(int C, int hi, int wi, int ho, int wo, float mul, const char *tag)
{
    size_t ni = (size_t)C * hi * wi, no = (size_t)C * ho * wo;
    float *x = host_rand(ni, -1, 1), *r = malloc(no * sizeof(float));
    fc_buffer *bx = up(x, ni), *by = up(NULL, no);
    char nm[80];
    fc_ref_resize_bilinear(x, r, C, hi, wi, ho, wo, mul);
    if (fc_resize_bilinear_ctx(g_ctx, bx, by, C, hi, wi, ho, wo, mul))
        g_fail++;
    snprintf(nm, sizeof nm, "resize %d x %dx%d -> %dx%d", C, hi, wi, ho, wo);
    expect_same(nm, by, r, no);
    snprintf(nm, sizeof nm, "resize_%s", tag);
    TIME_IT(nm, (ni + no) * 4, fc_resize_bilinear_ctx(g_ctx, bx, by, C, hi, wi, ho, wo, mul));
    if (fc_resize_bilinear_ctx(g_ctx, bx, bx, C, hi, wi, ho, wo, mul) != -1) {
        printf("FAIL resize: aliased y accepted\n");
        g_fail++;
    }
    fc_buffer_free(bx), fc_buffer_free(by), free(x), free(r);
}

static void test_warp(int C, int H, int W, const char *tag)
{
    size_t P = (size_t)H * W;
    float *x = host_rand(C * P, 0, 1), *f = host_rand(2 * P, -20, 20),
          *r = malloc(C * P * sizeof(float));
    fc_buffer *bx = up(x, C * P), *bf = up(f, 2 * P), *by = up(NULL, C * P);
    char nm[80];
    fc_ref_warp_bilinear_border(x, f, r, C, H, W);
    if (fc_warp_bilinear_border_ctx(g_ctx, bx, bf, by, C, H, W))
        g_fail++;
    snprintf(nm, sizeof nm, "warp %d x %dx%d", C, H, W);
    expect_same(nm, by, r, C * P);
    snprintf(nm, sizeof nm, "warp_%s", tag);
    TIME_IT(nm, (2 * C + 2) * P * 4, fc_warp_bilinear_border_ctx(g_ctx, bx, bf, by, C, H, W));
    fc_buffer_free(bx), fc_buffer_free(bf), fc_buffer_free(by), free(x), free(f), free(r);
}

static void test_pointwise(int C, int hw, const char *tag)
{
    size_t n = (size_t)C * hw;
    float *y = host_rand(n, -2, 2), *b = host_rand(C, -1, 1), *x = host_rand(n, -2, 2);
    float *beta = host_rand(C, 0.1f, 1.5f), *r = malloc(n * sizeof(float));
    fc_buffer *by = up(y, n), *bb = up(b, C), *bx = up(x, n), *bbeta = up(beta, C),
              *bo = up(NULL, n);
    char nm[80];
    for (int leaky = 0; leaky <= 1; leaky++) {
        memcpy(r, y, n * sizeof(float));
        fc_ref_bias_leaky_chw(r, leaky ? b : NULL, C, hw, leaky);
        fc_buffer_from_cpu_n(by, y, n * sizeof(float));
        if (fc_bias_leaky_chw_ctx(g_ctx, by, leaky ? bb : NULL, C, hw, leaky))
            g_fail++;
        snprintf(nm, sizeof nm, "bias%s %d x %d", leaky ? "+leaky" : " (none)", C, hw);
        expect_same(nm, by, r, n);
    }
    snprintf(nm, sizeof nm, "bias_leaky_%s", tag);
    TIME_IT(nm, 2 * n * 4, fc_bias_leaky_chw_ctx(g_ctx, by, bb, C, hw, 1));
    fc_ref_resconv_leaky(y, x, beta, r, C, hw);
    fc_buffer_from_cpu_n(by, y, n * sizeof(float));
    if (fc_resconv_leaky_ctx(g_ctx, by, bx, bbeta, bo, C, hw))
        g_fail++;
    snprintf(nm, sizeof nm, "resconv %d x %d", C, hw);
    expect_same(nm, bo, r, n);
    snprintf(nm, sizeof nm, "resconv_%s", tag);
    TIME_IT(nm, 3 * n * 4, fc_resconv_leaky_ctx(g_ctx, by, bx, bbeta, bo, C, hw));
    for (size_t i = 0; i < n; i++)
        r[i] = 0.375f;
    if (fc_fill_f32_ctx(g_ctx, bo, 0.375f, (int)n))
        g_fail++;
    snprintf(nm, sizeof nm, "fill %zu", n);
    expect_same(nm, bo, r, n);
    fc_buffer_free(by), fc_buffer_free(bb), fc_buffer_free(bx), fc_buffer_free(bbeta),
        fc_buffer_free(bo);
    free(y), free(b), free(x), free(beta), free(r);
}

static void test_col2im_shuffle(int C, int H, int W, const char *tag)
{
    size_t nc = (size_t)C * 16 * H * W, no = (size_t)C * 4 * H * W;
    float *cols = host_rand(nc, -1, 1), *b = host_rand(C, -1, 1), *r = malloc(no * sizeof(float));
    fc_buffer *bc = up(cols, nc), *bb = up(b, C), *by = up(NULL, no);
    char nm[80];
    fc_ref_col2im_4x4s2(cols, b, r, C, H, W);
    if (fc_col2im_4x4s2_ctx(g_ctx, bc, bb, by, C, H, W))
        g_fail++;
    snprintf(nm, sizeof nm, "col2im %d ch from %dx%d", C, H, W);
    expect_same(nm, by, r, no);
    snprintf(nm, sizeof nm, "col2im_%s", tag);
    TIME_IT(nm, (nc + no) * 4, fc_col2im_4x4s2_ctx(g_ctx, bc, bb, by, C, H, W));
    if (C % 4 == 0) { /* the 4C-channel output as PixelShuffle input */
        float *s = malloc(no * sizeof(float));
        fc_buffer *bs = up(NULL, no);
        fc_ref_pixel_shuffle2(r, s, C / 4, 2 * H, 2 * W);
        if (fc_pixel_shuffle2_ctx(g_ctx, by, bs, C / 4, 2 * H, 2 * W))
            g_fail++;
        snprintf(nm, sizeof nm, "pixel shuffle %d ch to %dx%d", C / 4, 4 * H, 4 * W);
        expect_same(nm, bs, s, no);
        snprintf(nm, sizeof nm, "pixel_shuffle_%s", tag);
        TIME_IT(nm, 2 * no * 4, fc_pixel_shuffle2_ctx(g_ctx, by, bs, C / 4, 2 * H, 2 * W));
        fc_buffer_free(bs), free(s);
    }
    fc_buffer_free(bc), fc_buffer_free(bb), fc_buffer_free(by), free(cols), free(b), free(r);
}

static void test_blend(int C, int hw, const char *tag)
{
    size_t n = (size_t)C * hw;
    float *a = host_rand(n, 0, 1), *b = host_rand(n, 0, 1), *m = host_rand(hw, -12, 12);
    float *r = malloc(n * sizeof(float));
    fc_buffer *ba = up(a, n), *bb = up(b, n), *bm = up(m, hw), *bo = up(NULL, n);
    char nm[80];
    fc_ref_sigmoid_blend(a, b, m, r, C, hw);
    if (fc_sigmoid_blend_ctx(g_ctx, ba, bb, bm, bo, C, hw))
        g_fail++;
    snprintf(nm, sizeof nm, "sigmoid blend %d x %d", C, hw);
    expect_same(nm, bo, r, n);
    snprintf(nm, sizeof nm, "blend_%s", tag);
    TIME_IT(nm, (3 * n + hw) * 4, fc_sigmoid_blend_ctx(g_ctx, ba, bb, bm, bo, C, hw));
    fc_buffer_free(ba), fc_buffer_free(bb), fc_buffer_free(bm), fc_buffer_free(bo);
    free(a), free(b), free(m), free(r);
}

/* RGB8 <-> fp32 planes, both ways bit for bit: random bytes, and floats around every level k / 255 (one ulp
 * either side, the half-way points) and outside 0 .. 1. */
static void test_rgb8(int hw, const char *tag)
{
    size_t n = (size_t)3 * hw;
    unsigned char *rgb = malloc(n), *want8 = malloc(n), *got8 = malloc(n);
    float *want = malloc(n * sizeof(float)), *x = host_rand(n, -0.1f, 1.1f);
    for (size_t i = 0; i < n; i++)
        rgb[i] = (unsigned char)frand(0, 256);
    rgb[0] = 0, rgb[n - 1] = 255;
    for (size_t i = 0; i + 4 <= n && i < 256 * 4; i += 4) {
        const float k = (float)(i / 4) / 255.0f, h = ((float)(i / 4) + 0.5f) / 255.0f;
        x[i] = k, x[i + 1] = nextafterf(k, 2.0f), x[i + 2] = nextafterf(k, -1.0f), x[i + 3] = h;
    }
    fc_buffer *b8 = fc_buffer_alloc_ctx(g_ctx, n), *bx = up(NULL, n), *bf = up(x, n);
    char nm[80];
    if (!b8) {
        fprintf(stderr, "device alloc of %zu bytes failed\n", n);
        exit(2);
    }
    fc_buffer_from_cpu_n(b8, rgb, n);
    fc_ref_rgb8_to_chw(rgb, want, hw);
    if (fc_rgb8_to_chw_ctx(g_ctx, b8, bx, hw))
        g_fail++;
    snprintf(nm, sizeof nm, "rgb8 to planes %d px", hw);
    expect_same(nm, bx, want, n);
    fc_ref_chw_to_rgb8(x, want8, hw);
    if (fc_chw_to_rgb8_ctx(g_ctx, bf, b8, hw))
        g_fail++;
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_at(b8, got8, 0, n);
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; i++)
        if (got8[i] != want8[i] && !bad++)
            first = i;
    snprintf(nm, sizeof nm, "planes to rgb8 %d px", hw);
    if (bad) {
        printf("FAIL %-40s %zu / %zu differ, first [%zu] gpu %u ref %u (x %.9g)\n", nm, bad, n, first,
               got8[first], want8[first], x[(first % 3) * (size_t)hw + first / 3]);
        g_fail++;
    } else {
        printf("ok   %-40s %zu bytes identical\n", nm, n);
    }
    snprintf(nm, sizeof nm, "rgb8_in_%s", tag);
    TIME_IT(nm, n * 5, fc_rgb8_to_chw_ctx(g_ctx, b8, bx, hw));
    snprintf(nm, sizeof nm, "rgb8_out_%s", tag);
    TIME_IT(nm, n * 5, fc_chw_to_rgb8_ctx(g_ctx, bf, b8, hw));
    fc_buffer_free(b8), fc_buffer_free(bx), fc_buffer_free(bf);
    free(rgb), free(want8), free(got8), free(want), free(x);
}

/* worst |gpu - double| / ((K + 4) 2^-24 (sum |terms| + |b|)) over the output; 1 = at the bound */
static double g_worst;
static void bound_check(const char *what, const float *g, const double *s, const double *mag,
                        size_t n, int K)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double lim = (K + 4) * 0x1p-24 * mag[i] + 1e-30;
        worst = fmax(worst, fabs(g[i] - s[i]) / lim);
    }
    g_worst = fmax(g_worst, worst);
    printf("%s %-40s worst %.3f of the bound (K %d)\n", worst <= 1.0 ? "ok  " : "FAIL", what, worst,
           K);
    g_fail += worst > 1.0;
}

static void test_conv(int ci, int co, int H, int W, int stride, int leaky, const char *tag)
{
    int ho = (H - 1) / stride + 1, wo = (W - 1) / stride + 1, K = ci * 9;
    size_t np = (size_t)ho * wo, nx = (size_t)ci * H * W;
    float *x = host_rand(nx, -1, 1), *w = host_rand((size_t)co * K, -0.1f, 0.1f),
          *b = host_rand(co, -0.5f, 0.5f);
    fc_buffer *bx = up(x, nx), *bw = up(w, (size_t)co * K), *bb = up(b, co);
    fc_buffer *bcol = up(NULL, np * K), *by = up(NULL, (size_t)co * np);
    fc_im2col_ex_shape sh = {{1, ci, H, W, (int)nx, H * W, W, 1, 0}, stride, 1, 1, 1, 1, 0, 0};
    char nm[80];
#define CONV_RUN()                                                                                 \
    (fc_im2col_3x3_ctx(g_ctx, bx, bcol, &sh) ||                                                    \
     fc_sgemm_nt_ctx(g_ctx, bw, bcol, by, co, (int)np, K) ||                                       \
     fc_bias_leaky_chw_ctx(g_ctx, by, bb, co, (int)np, leaky))
    if (CONV_RUN())
        g_fail++;
    float *g = down(by, (size_t)co * np);
    double *s = malloc((size_t)co * np * sizeof(double)),
           *mag = malloc((size_t)co * np * sizeof(double));
    for (int o = 0; o < co; o++)
        for (int oy = 0; oy < ho; oy++)
            for (int ox = 0; ox < wo; ox++) {
                double acc = b[o], m = fabs(b[o]);
                for (int c = 0; c < ci; c++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = oy * stride - 1 + ky, ix = ox * stride - 1 + kx;
                            if (iy < 0 || iy >= H || ix < 0 || ix >= W)
                                continue;
                            double t = (double)w[(size_t)o * K + c * 9 + ky * 3 + kx] *
                                       x[((size_t)c * H + iy) * W + ix];
                            acc += t, m += fabs(t);
                        }
                size_t at = (size_t)o * np + (size_t)oy * wo + ox;
                s[at] = leaky && acc < 0 ? acc * 0.2 : acc;
                mag[at] =
                    m; /* unscaled: a sign flip near 0 moves the result by up to 1.2x the sum's error */
            }
    snprintf(nm, sizeof nm, "conv %d->%d s%d at %dx%d", ci, co, stride, H, W);
    bound_check(nm, g, s, mag, (size_t)co * np, K);
    snprintf(nm, sizeof nm, "conv_%s", tag);
    TIME_IT(nm, (nx + np * K * 2 + (size_t)co * (K + np)) * 4, CONV_RUN());
#undef CONV_RUN
    fc_buffer_free(bx), fc_buffer_free(bw), fc_buffer_free(bb), fc_buffer_free(bcol),
        fc_buffer_free(by);
    free(x), free(w), free(b), free(g), free(s), free(mag);
}

static void test_convt(int ci, int co, int H, int W, const char *tag)
{
    size_t np = (size_t)H * W, m = (size_t)co * 16;
    float *x = host_rand(ci * np, -1, 1), *w = host_rand(ci * m, -0.1f, 0.1f),
          *b = host_rand(co, -0.5f, 0.5f);
    float *wt = malloc(m * ci * sizeof(float)); /* torch [ci][co*16] -> [co*16][ci] */
    for (size_t r = 0; r < m; r++)
        for (int c = 0; c < ci; c++)
            wt[r * ci + c] = w[(size_t)c * m + r];
    fc_buffer *bx = up(x, ci * np), *bw = up(wt, m * ci), *bb = up(b, co);
    fc_buffer *bc = up(NULL, m * np), *by = up(NULL, (size_t)co * 4 * np);
    char nm[80];
#define CONVT_RUN()                                                                                \
    (fc_sgemm_ctx(g_ctx, bw, bx, bc, (int)m, (int)np, ci, 1.0f, 0.0f),                             \
     fc_col2im_4x4s2_ctx(g_ctx, bc, bb, by, co, H, W))
    if (CONVT_RUN())
        g_fail++;
    size_t no = (size_t)co * 4 * np;
    float *g = down(by, no);
    double *s = malloc(no * sizeof(double)), *mag = malloc(no * sizeof(double));
    for (int o = 0; o < co; o++)
        for (int oy = 0; oy < 2 * H; oy++)
            for (int ox = 0; ox < 2 * W; ox++) {
                double acc = b[o], mg = fabs(b[o]);
                for (int c = 0; c < ci; c++)
                    for (int ky = 0; ky < 4; ky++) {
                        int ty = oy + 1 - ky; /* = 2 iy */
                        if (ty < 0 || ty % 2 || ty / 2 >= H)
                            continue;
                        for (int kx = 0; kx < 4; kx++) {
                            int tx = ox + 1 - kx;
                            if (tx < 0 || tx % 2 || tx / 2 >= W)
                                continue;
                            double t = (double)w[((size_t)c * co + o) * 16 + ky * 4 + kx] *
                                       x[c * np + (size_t)(ty / 2) * W + tx / 2];
                            acc += t, mg += fabs(t);
                        }
                    }
                size_t at = ((size_t)o * 2 * H + oy) * 2 * W + ox;
                s[at] = acc, mag[at] = mg;
            }
    snprintf(nm, sizeof nm, "convT %d->%d at %dx%d", ci, co, H, W);
    bound_check(nm, g, s, mag, no,
                ci + 4); /* a GEMM sum of ci products per tap, then 4 taps + bias */
    snprintf(nm, sizeof nm, "convt_%s", tag);
    TIME_IT(nm, (ci * np + m * ci + 2 * m * np + no) * 4, CONVT_RUN());
#undef CONVT_RUN
    fc_buffer_free(bx), fc_buffer_free(bw), fc_buffer_free(bb), fc_buffer_free(bc),
        fc_buffer_free(by);
    free(x), free(w), free(wt), free(b), free(g), free(s), free(mag);
}

int main(int argc, char **argv)
{
    int quick = argc > 1 && strcmp(argv[1], "quick") == 0;
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_rife_available_ctx(g_ctx) || !fc_encoder_available_ctx(g_ctx)) {
        printf("RESULT gate=FAIL (no device or RIFE / encoder module)\n");
        return 1;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (quick) { /* the red builds: each red is a local math change, any shape shows it */
        test_resize(3, 9, 16, 36, 64, 4.0f, "q_up");
        test_resize(3, 72, 130, 41, 137, 0.5f, "q_odd");
        test_warp(3, 48, 80, "q");
        test_pointwise(8, 4096, "q");
        test_col2im_shuffle(8, 12, 20, "q");
        test_blend(3, 4096, "q");
        test_rgb8(4096, "q");
    } else {
        g_timing = 1;
        test_resize(13, 36, 64, 576, 1024, 16.0f, "b0_up");
        test_resize(13, 288, 512, 576, 1024, 2.0f, "b3_up");
        test_resize(28, 576, 1024, 36, 64, 1.0f, "b0_down");
        test_resize(4, 576, 1024, 72, 128, 0.125f, "b1_flow_down");
        test_resize(3, 72, 130, 41, 137, 0.5f, "odd");
        test_warp(3, 576, 1024, "img");
        test_warp(4, 576, 1024, "feat");
        test_pointwise(16, 288 * 512, "head");
        test_pointwise(192, 9 * 16, "b0");
        test_pointwise(32, 144 * 256, "b4");
        test_col2im_shuffle(4, 288, 512, "head");
        test_col2im_shuffle(52, 144, 256, "b4");
        test_col2im_shuffle(52, 9, 16, "b0");
        test_blend(3, 576 * 1024, "out");
        test_rgb8(576 * 1024, "frame");
        test_conv(3, 16, 576, 1024, 2, 1, "head_cnn0");
        test_conv(28, 16, 576, 1024, 2, 1, "b4_conv0");
        test_conv(32, 32, 144, 256, 1, 0, "b4_convblock");
        test_conv(192, 192, 9, 16, 1, 0, "b0_convblock");
        test_convt(16, 4, 288, 512, "head_cnn3");
        test_convt(32, 52, 144, 256, "b4_lastconv");
        test_convt(192, 52, 9, 16, "b0_lastconv");
        printf("conv paths: worst %.3f of the bound\n", g_worst);
    }
    fc_cuda_ctx_free(g_ctx);
    printf("RESULT gate=%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
