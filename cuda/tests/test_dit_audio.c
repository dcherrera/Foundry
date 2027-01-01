/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_dit_audio.c — audio DiT / 1-D VAE kernels bit-exact against their C references
 * (cuda/fc_dit_audio_ref.c) at ACE-Step 1.5 shapes, on ONE K80 die
 *
 * Shapes: the Oobleck VAE decoder on a 384-frame latent tile (256 + 2 x 64 overlap): conv1
 * 64 -> 2048 k7; upsampling ConvTranspose1d x10 / x6 / x4 / x4 / x2 (k 2s, pad ceil(s/2)),
 * 2048 -> 1024 -> 512 -> 256 -> 128 -> 128; residual convs k7 dilation 1 / 3 / 9 up to 737,280
 * samples (in chunks); conv2 128 -> 2. The DiT: patchify 192 -> 2048 (k2 s2, T 6,001 odd and
 * 15,000), proj_out 2048 -> 64 (k2 s2); FSQ levels [8,8,8,5,5,5] for 3,000 codes with the
 * 6 -> 2048 projection; f16 weights of a 2048 x 6144 layer.
 * Every kernel output must equal its reference bit for bit (memcmp; NaN for NaN where the
 * input is a NaN). The cuBLAS GEMMs are not bit-exact: each sampled element must sit within
 * K * 2^-24 * sum_k |a_k b_k| of a double reference (the gamma_K bound); the worst fraction of
 * that bound is printed per shape, with the time of one call.
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_DA_RED=N (cuda_kernels/dit_audio.cu,
 * N = 1..7); each must fail at least one case here. The channel-first conv (fc_im2col_1d_cf + fc_sgemm_nn_ctx into
 * y [C_out][T]) must equal the time-major one (transposed x, fc_im2col_1d + fc_sgemm_nt_ctx) bit for bit.
 *
 * Build: make USE_CUDA=1 test-dit-audio (compiled -fno-fast-math -ffp-contract=off).
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"
#include "cuda/fc_dit_audio_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHUNK 16384   /* output rows per im2col / col2im chunk at the long VAE stages */

static fc_cuda_ctx *g_ctx;
static uint32_t g_rng = 0x1F123BB5u;

static uint32_t rnd_u32(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static float rnd(void)
{
    return (float)(rnd_u32() >> 8) / 8388608.0f - 1.0f;   /* [-1, 1) */
}

static float *rnd_array(size_t n, float scale)
{
    float *a = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        a[i] = scale * rnd();
    return a;
}

static fc_buffer *upload(const void *host, size_t bytes)
{
    fc_buffer *b = fc_buffer_alloc_ctx(g_ctx, bytes);
    if (b && host)
        fc_buffer_from_cpu(b, host);
    return b;
}

static float *download(fc_buffer *b, size_t n)
{
    float *h = malloc(n * sizeof(float));
    fc_buffer_to_cpu_n(b, h, n * sizeof(float));
    return h;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Bitwise compare; NaN matches NaN when nan_ok. Prints the first mismatch; returns the count. */
static size_t mismatches(const char *what, const float *gpu, const float *ref, size_t n,
                         int nan_ok)
{
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (nan_ok && isnan(gpu[i]) && isnan(ref[i]))
            continue;
        if (memcmp(&gpu[i], &ref[i], sizeof(float)) != 0) {
            if (bad == 0)
                printf("    %s: first mismatch at %zu: gpu %.9g ref %.9g\n", what, i,
                       (double)gpu[i], (double)ref[i]);
            bad++;
        }
    }
    if (bad)
        printf("    %s: %zu of %zu differ\n", what, bad, n);
    return bad;
}

/* ---- im2col_1d ---- */

static size_t im2col_case(const char *name, int T_in, int C, int K, int stride, int pad, int dil,
                          int t0, int n_rows)
{
    fc_conv1d_shape s = { T_in, C, K, stride, pad, dil, C };
    size_t width = (size_t)C * K;
    float *x = rnd_array((size_t)T_in * C, 2.0f), *ref = malloc((size_t)n_rows * width * 4);
    fc_ref_im2col_1d(x, ref, C, T_in, C, K, stride, pad, dil, t0, n_rows);
    fc_buffer *dx = upload(x, (size_t)T_in * C * 4), *dc = upload(NULL, (size_t)n_rows * width * 4);
    size_t bad = 1;
    if (dx && dc && fc_im2col_1d_ctx(g_ctx, dx, dc, &s, t0, n_rows) == 0) {
        float *got = download(dc, (size_t)n_rows * width);
        bad = mismatches(name, got, ref, (size_t)n_rows * width, 0);
        free(got);
    }
    fc_buffer_free(dx); fc_buffer_free(dc);
    free(x); free(ref);
    return bad;
}

static void test_im2col_1d(void)
{
    ASSERT_TRUE(im2col_case("vae conv1", 384, 64, 7, 1, 3, 1, 0, 384) == 0);
    ASSERT_TRUE(im2col_case("blk0 d9", 3840, 1024, 7, 1, 27, 9, 0, 1024) == 0);
    ASSERT_TRUE(im2col_case("blk0 d9 end", 3840, 1024, 7, 1, 27, 9, 3840 - 1024, 1024) == 0);
    ASSERT_TRUE(im2col_case("blk4 d3 start", 737280, 128, 7, 1, 9, 3, 0, CHUNK) == 0);
    ASSERT_TRUE(im2col_case("blk4 d1 mid", 737280, 128, 7, 1, 3, 1, 400000, CHUNK) == 0);
    ASSERT_TRUE(im2col_case("blk4 d9 end", 737280, 128, 7, 1, 27, 9, 737280 - CHUNK, CHUNK) == 0);
    ASSERT_TRUE(im2col_case("blk4 k1", 737280, 128, 1, 1, 0, 1, 1000, CHUNK) == 0);
    ASSERT_TRUE(im2col_case("patchify odd", 6001, 192, 2, 2, 0, 1, 0, 3001) == 0);
    ASSERT_TRUE(im2col_case("patchify 10min", 15000, 192, 2, 2, 0, 1, 0, 7500) == 0);
}

/* ---- im2col_1d_cf: a channel-first x ---- */

static size_t im2col_cf_case(const char *name, int T_in, int C, int K, int stride, int pad, int dil,
                             int t0, int n_cols)
{
    fc_conv1d_shape s = { T_in, C, K, stride, pad, dil, T_in };
    size_t n = (size_t)C * K * n_cols;
    float *x = rnd_array((size_t)T_in * C, 2.0f), *ref = malloc(n * 4);
    fc_ref_im2col_1d_cf(x, ref, T_in, T_in, C, K, stride, pad, dil, t0, n_cols);
    fc_buffer *dx = upload(x, (size_t)T_in * C * 4), *dc = upload(NULL, n * 4);
    size_t bad = 1;
    if (dx && dc && fc_im2col_1d_cf_ctx(g_ctx, dx, dc, &s, t0, n_cols) == 0) {
        float *got = download(dc, n);
        bad = mismatches(name, got, ref, n, 0);
        free(got);
    }
    fc_buffer_free(dx); fc_buffer_free(dc);
    free(x); free(ref);
    return bad;
}

static void test_im2col_1d_cf(void)
{
    ASSERT_TRUE(fc_im2col_1d_cf_available_ctx(g_ctx));
    ASSERT_TRUE(im2col_cf_case("cf vae conv1", 384, 64, 7, 1, 3, 1, 0, 384) == 0);
    ASSERT_TRUE(im2col_cf_case("cf blk0 d9", 3840, 1024, 7, 1, 27, 9, 0, 1024) == 0);
    ASSERT_TRUE(im2col_cf_case("cf blk0 d9 end", 3840, 1024, 7, 1, 27, 9, 3840 - 1024, 1024) == 0);
    ASSERT_TRUE(im2col_cf_case("cf blk4 d3 start", 737280, 128, 7, 1, 9, 3, 0, CHUNK) == 0);
    ASSERT_TRUE(im2col_cf_case("cf blk4 d9 end", 737280, 128, 7, 1, 27, 9, 737280 - CHUNK, CHUNK) == 0);
    ASSERT_TRUE(im2col_cf_case("cf blk4 k1", 737280, 128, 1, 1, 0, 1, 1000, CHUNK) == 0);
    ASSERT_TRUE(im2col_cf_case("cf patchify odd", 6001, 192, 2, 2, 0, 1, 0, 3001) == 0);
}

/* A stride-1 Conv1d both ways, in chunks of n output columns: time-major (x transposed, fc_im2col_1d, fc_sgemm_nt_ctx
 * into y [T][C_out]) and channel-first (fc_im2col_1d_cf, fc_sgemm_nn_ctx straight into y [C_out][T], ldc T). The
 * same dot products in the same order: bit for bit, or the count that differ. */
static size_t conv_cf_case(const char *name, int T, int C, int Co, int K, int dil, int n)
{
    const int pad = (K - 1) / 2 * dil;
    const size_t ck = (size_t)C * K;
    float *x = rnd_array((size_t)C * T, 1.0f), *w = rnd_array((size_t)Co * ck, 0.05f);
    float *xt = malloc((size_t)T * C * 4);
    for (int c = 0; c < C; c++)
        for (int t = 0; t < T; t++)
            xt[(size_t)t * C + c] = x[(size_t)c * T + t];
    fc_conv1d_shape sr = { T, C, K, 1, pad, dil, C }, sc = { T, C, K, 1, pad, dil, T };
    fc_buffer *dx = upload(x, (size_t)C * T * 4), *dxt = upload(xt, (size_t)T * C * 4);
    fc_buffer *dw = upload(w, (size_t)Co * ck * 4), *dcol = upload(NULL, (size_t)n * ck * 4);
    fc_buffer *dyr = upload(NULL, (size_t)T * Co * 4), *dyc = upload(NULL, (size_t)Co * T * 4);
    int rc = dx && dxt && dw && dcol && dyr && dyc ? 0 : -1;
    for (int t0 = 0; rc == 0 && t0 < T; t0 += n) {
        const int m = T - t0 < n ? T - t0 : n;
        fc_buffer *vr = fc_buffer_offset_view(dyr, (size_t)t0 * Co * 4);
        fc_buffer *vc = fc_buffer_offset_view(dyc, (size_t)t0 * 4);
        rc = !vr || !vc || fc_im2col_1d_ctx(g_ctx, dxt, dcol, &sr, t0, m) != 0 ||
             fc_sgemm_nt_ctx(g_ctx, dcol, dw, vr, m, Co, (int)ck) != 0 ||
             fc_im2col_1d_cf_ctx(g_ctx, dx, dcol, &sc, t0, m) != 0 ||
             fc_sgemm_nn_ctx(g_ctx, dw, (int)ck, dcol, m, vc, T, Co, m, (int)ck) != 0;
        fc_buffer_free_view(vr);
        fc_buffer_free_view(vc);
    }
    size_t bad = (size_t)Co * T;
    if (rc == 0) {
        float *yr = download(dyr, (size_t)T * Co), *yc = download(dyc, (size_t)Co * T);
        float *yrc = malloc((size_t)Co * T * 4);   /* the time-major result, channel-first */
        for (int t = 0; t < T; t++)
            for (int co = 0; co < Co; co++)
                yrc[(size_t)co * T + t] = yr[(size_t)t * Co + co];
        bad = mismatches(name, yc, yrc, (size_t)Co * T, 0);
        free(yr); free(yc); free(yrc);
    }
    fc_buffer_free(dx); fc_buffer_free(dxt); fc_buffer_free(dw); fc_buffer_free(dcol);
    fc_buffer_free(dyr); fc_buffer_free(dyc);
    free(x); free(w); free(xt);
    return bad;
}

static void test_conv_cf_same_bits(void)
{
    ASSERT_TRUE(conv_cf_case("conv latent 64 -> 2048 k7", 384, 64, 2048, 7, 1, 384) == 0);
    ASSERT_TRUE(conv_cf_case("conv blk0 1024 k7 d9", 3840, 1024, 1024, 7, 9, 2340) == 0);
    ASSERT_TRUE(conv_cf_case("conv blk3 256 k7 d3", 61440, 256, 256, 7, 3, 9362) == 0);
    ASSERT_TRUE(conv_cf_case("conv blk4 128 k7 d1", 65536, 128, 128, 7, 1, CHUNK) == 0);
    ASSERT_TRUE(conv_cf_case("conv blk4 128 k1", 65536, 128, 128, 1, 1, CHUNK) == 0);
    ASSERT_TRUE(conv_cf_case("conv out 128 -> 2 k7", 65536, 128, 2, 7, 1, CHUNK) == 0);
}

/* ---- col2im_1d ---- */

static size_t col2im_case(const char *name, int T_in, int C_out, int K, int stride, int pad,
                          int t0, int n_rows, int with_bias)
{
    int first, last;
    fc_col2im_1d_rows(t0, n_rows, T_in, K, stride, pad, &first, &last);
    int y_rows = last - first + 1;
    size_t yw = (size_t)C_out * K;
    float *y = rnd_array((size_t)y_rows * yw, 1.0f);
    float *bias = with_bias ? rnd_array((size_t)C_out, 0.5f) : NULL;
    int T_out = fc_conv_transpose1d_out_len(T_in, K, stride, pad);
    size_t out_n = (size_t)(t0 + n_rows) * C_out;   /* rows [0, t0 + n_rows); [t0, ..) compared */
    float *ref = malloc(out_n * 4);
    fc_ref_col2im_1d(y, bias, ref, (int)yw, C_out, T_in, C_out, K, stride, pad, t0, n_rows, first);
    fc_convt1d_shape s = { T_in, C_out, K, stride, pad, (int)yw, C_out };
    fc_buffer *dy = upload(y, (size_t)y_rows * yw * 4), *dout = upload(NULL, out_n * 4);
    fc_buffer *db = bias ? upload(bias, (size_t)C_out * 4) : NULL;
    size_t bad = 1;
    if (T_out >= t0 + n_rows && dy && dout &&
        fc_col2im_1d_ctx(g_ctx, dy, db, dout, &s, t0, n_rows, first, y_rows) == 0) {
        float *got = download(dout, out_n);
        bad = mismatches(name, got + (size_t)t0 * C_out, ref + (size_t)t0 * C_out,
                         (size_t)n_rows * C_out, 0);
        free(got);
    }
    fc_buffer_free(dy); fc_buffer_free(dout);
    if (db)
        fc_buffer_free(db);
    free(y); free(bias); free(ref);
    return bad;
}

static void test_col2im_1d(void)
{
    ASSERT_TRUE(col2im_case("blk0 x10", 384, 1024, 20, 10, 5, 0, 3840, 1) == 0);
    ASSERT_TRUE(col2im_case("blk1 x6", 3840, 512, 12, 6, 3, 0, 23040, 1) == 0);
    ASSERT_TRUE(col2im_case("blk2 x4", 23040, 256, 8, 4, 2, 50000, CHUNK, 1) == 0);
    ASSERT_TRUE(col2im_case("blk3 x4 mid", 92160, 128, 8, 4, 2, 100001, CHUNK, 1) == 0);
    ASSERT_TRUE(col2im_case("blk4 x2 end", 368640, 128, 4, 2, 1, 737280 - CHUNK, CHUNK, 1) == 0);
    ASSERT_TRUE(col2im_case("blk4 x2 start", 368640, 128, 4, 2, 1, 0, CHUNK, 0) == 0);
    ASSERT_TRUE(col2im_case("dit proj_out", 3000, 64, 2, 2, 0, 0, 6000, 1) == 0);
    ASSERT_TRUE(col2im_case("dit proj_out 10min", 7500, 64, 2, 2, 0, 0, 15000, 1) == 0);
}

/* ---- FSQ ---- */

static size_t fsq_case(const char *name, int N, int symmetric, const float *scale, int H,
                       int with_bias)
{
    const int levels[6] = { 8, 8, 8, 5, 5, 5 };
    fc_ref_fsq_params p = { 6, symmetric, { 8, 8, 8, 5, 5, 5 }, { 1, 1, 1, 1, 1, 1 } };
    if (scale)
        for (int d = 0; d < 6; d++)
            p.scale[d] = scale[d];
    int32_t *idx = malloc((size_t)N * 4);
    for (int i = 0; i < N; i++)
        idx[i] = (int32_t)(rnd_u32() % 64000u);
    idx[0] = 0;
    idx[1] = 63999;
    idx[2] = 64000;   /* out of range: a NaN row */
    idx[3] = -5;
    float *w = H ? rnd_array((size_t)H * 6, 0.5f) : NULL;
    float *b = H && with_bias ? rnd_array((size_t)H, 0.5f) : NULL;
    int cols = H ? H : 6, ld_out = cols + 1;
    float *ref = malloc((size_t)N * ld_out * 4);
    memset(ref, 0, (size_t)N * ld_out * 4);
    fc_ref_fsq_dequant(idx, N, w, b, ref, ld_out, H, &p);
    fc_buffer *di = upload(idx, (size_t)N * 4), *dout = upload(ref, (size_t)N * ld_out * 4);
    fc_buffer *dw = w ? upload(w, (size_t)H * 6 * 4) : NULL, *dbias = b ? upload(b, (size_t)H * 4) : NULL;
    size_t bad = 1;
    /* dout starts as the reference so the unwritten ld padding compares equal */
    if (fc_fsq_dequant_ctx(g_ctx, di, N, levels, 6, symmetric, scale, dw, dbias, dout, H,
                           ld_out) == 0) {
        float *got = download(dout, (size_t)N * ld_out);
        bad = mismatches(name, got, ref, (size_t)N * ld_out, 1);
        if (!isnan(got[2 * ld_out]) || !isnan(got[3 * ld_out]))
            bad++;
        free(got);
    }
    fc_buffer_free(di); fc_buffer_free(dout);
    if (dw)
        fc_buffer_free(dw);
    if (dbias)
        fc_buffer_free(dbias);
    free(idx); free(w); free(b); free(ref);
    return bad;
}

static void test_fsq_dequant(void)
{
    const float scale[6] = { 0.125f, 0.125f, 0.125f, 0.2f, 0.2f, 0.2f };
    ASSERT_TRUE(fsq_case("fsq values", 3000, 0, NULL, 0, 0) == 0);
    ASSERT_TRUE(fsq_case("fsq symmetric", 3000, 1, NULL, 0, 0) == 0);
    ASSERT_TRUE(fsq_case("fsq scaled", 1200, 0, scale, 0, 0) == 0);
    ASSERT_TRUE(fsq_case("fsq proj 2048", 3000, 0, NULL, 2048, 1) == 0);
    ASSERT_TRUE(fsq_case("fsq proj no bias", 1200, 0, NULL, 2048, 0) == 0);
}

/* ---- f16 -> f32 ---- */

static size_t f16_case(const char *name, const uint16_t *h, size_t n)
{
    float *ref = malloc(n * 4);
    fc_ref_f16_to_f32_n(h, ref, n);
    fc_buffer *dh = upload(h, n * 2), *df = upload(NULL, n * 4);
    size_t bad = 1;
    if (fc_f16_to_f32_ctx(g_ctx, dh, df, n) == 0) {
        float *got = download(df, n);
        bad = mismatches(name, got, ref, n, 1);
        free(got);
    }
    fc_buffer_free(dh); fc_buffer_free(df);
    free(ref);
    return bad;
}

static void test_f16_to_f32(void)
{
    uint16_t *all = malloc(65536 * 2);
    for (uint32_t i = 0; i < 65536; i++)
        all[i] = (uint16_t)i;
    ASSERT_TRUE(f16_case("f16 all patterns", all, 65536) == 0);
    ASSERT_TRUE(f16_case("f16 odd tail", all + 1000, 4097) == 0);   /* n not a multiple of 4 */
    size_t n = (size_t)2048 * 6144;
    uint16_t *wt = malloc(n * 2);
    for (size_t i = 0; i < n; i++) {
        uint16_t h = (uint16_t)rnd_u32();
        wt[i] = ((h >> 10) & 0x1F) == 31 ? (uint16_t)(h & 0x83FF) : h;   /* finite weights */
    }
    ASSERT_TRUE(f16_case("f16 mlp weight", wt, n) == 0);
    free(all); free(wt);
}

/* ---- cuBLAS GEMMs: error bound at the model's shapes, sampled rows ---- */

/* Worst |C - exact| / (K 2^-24 sum |a b|) over n_sample rows of row-major C[M][N] = A B^T
 * (trans_b 1, B [N][K]) or A B (trans_b 0, B [K][N]). */
static double bound_fraction(const float *A, const float *B, const float *C, int M, int N, int K,
                             int trans_b, int n_sample)
{
    double worst = 0.0, unit = (double)K * ldexp(1.0, -24);
    for (int si = 0; si < n_sample; si++) {
        int m = n_sample >= M ? si : (int)(((long long)si * 7919) % M);
        if (m >= M)
            break;
        for (int n = 0; n < N; n++) {
            double s = 0.0, mag = 0.0;
            for (int k = 0; k < K; k++) {
                double b = trans_b ? B[(size_t)n * K + k] : B[(size_t)k * N + n];
                double p = (double)A[(size_t)m * K + k] * b;
                s += p;
                mag += fabs(p);
            }
            double frac = mag > 0.0 ? fabs((double)C[(size_t)m * N + n] - s) / (unit * mag) : 0.0;
            if (frac > worst)
                worst = frac;
        }
    }
    return worst;
}

static double gemm_case(const char *name, int M, int N, int K, int trans_b, int n_sample)
{
    float *A = rnd_array((size_t)M * K, 1.0f), *B = rnd_array((size_t)N * K, 0.05f);
    fc_buffer *dA = upload(A, (size_t)M * K * 4), *dB = upload(B, (size_t)N * K * 4);
    fc_buffer *dC = upload(NULL, (size_t)M * N * 4);
    double frac = 1e9, ms = 0.0;
    int rc = trans_b ? fc_sgemm_nt_ctx(g_ctx, dA, dB, dC, M, N, K)
                     : fc_sgemm_nn_ctx(g_ctx, dA, K, dB, N, dC, N, M, N, K);
    if (rc == 0) {
        float *C = download(dC, (size_t)M * N);
        frac = bound_fraction(A, B, C, M, N, K, trans_b, n_sample);
        free(C);
        double t = now_s();
        if (trans_b)
            fc_sgemm_nt_ctx(g_ctx, dA, dB, dC, M, N, K);
        else
            fc_sgemm_nn_ctx(g_ctx, dA, K, dB, N, dC, N, M, N, K);
        fc_sync_ctx(g_ctx);
        ms = 1e3 * (now_s() - t);
    }
    printf("    sgemm_%s %-16s M %6d N %5d K %5d: worst %.4f of the gamma_K bound, %8.2f ms, "
           "%.0f GFLOP/s\n", trans_b ? "nt" : "nn", name, M, N, K, frac, ms,
           ms > 0 ? 2e-6 * M * (double)N * K / ms : 0.0);
    fc_buffer_free(dA); fc_buffer_free(dB); fc_buffer_free(dC);
    free(A); free(B);
    return frac;
}

static void test_gemms_bounded(void)
{
    /* DiT at a 4-minute song (3,000 tokens): attention projections and the SwiGLU MLP */
    ASSERT_TRUE(gemm_case("dit q/o", 3000, 2048, 2048, 1, 24) <= 1.0);
    ASSERT_TRUE(gemm_case("dit k/v", 3000, 1024, 2048, 1, 24) <= 1.0);
    ASSERT_TRUE(gemm_case("dit mlp up", 3000, 6144, 2048, 1, 16) <= 1.0);
    ASSERT_TRUE(gemm_case("dit mlp down", 3000, 2048, 6144, 1, 16) <= 1.0);
    ASSERT_TRUE(gemm_case("dit patchify", 3000, 2048, 384, 1, 32) <= 1.0);
    /* VAE convs as im2col x W^T (K = C k7) and ConvTranspose1d as X W */
    ASSERT_TRUE(gemm_case("vae conv1", 384, 2048, 448, 1, 64) <= 1.0);
    ASSERT_TRUE(gemm_case("vae blk0 res k7", 3840, 1024, 7168, 1, 8) <= 1.0);
    ASSERT_TRUE(gemm_case("vae blk4 res k7", CHUNK, 128, 896, 1, 64) <= 1.0);
    ASSERT_TRUE(gemm_case("vae blk4 res k1", CHUNK, 128, 128, 1, 64) <= 1.0);
    ASSERT_TRUE(gemm_case("vae blk0 up x10", 384, 20480, 2048, 0, 4) <= 1.0);
    ASSERT_TRUE(gemm_case("vae blk4 up x2", CHUNK, 512, 128, 0, 64) <= 1.0);
    ASSERT_TRUE(gemm_case("dit proj_out", 3000, 128, 2048, 0, 32) <= 1.0);
}

/* fc_sgemm_nn_ctx with row strides wider than the matrices (views of a fused buffer). */
static void test_sgemm_nn_strided(void)
{
    int M = 37, N = 50, K = 29, lda = 33, ldb = 64, ldc = 51;
    float *A = rnd_array((size_t)M * lda, 1.0f), *B = rnd_array((size_t)K * ldb, 0.5f);
    float *C = rnd_array((size_t)M * ldc, 1.0f);
    fc_buffer *dA = upload(A, (size_t)M * lda * 4), *dB = upload(B, (size_t)K * ldb * 4);
    fc_buffer *dC = upload(C, (size_t)M * ldc * 4);
    ASSERT_TRUE(fc_sgemm_nn_ctx(g_ctx, dA, lda, dB, ldb, dC, ldc, M, N, K) == 0);
    float *got = download(dC, (size_t)M * ldc);
    double worst = 0.0;
    int pad_ok = 1;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double s = 0.0, mag = 0.0;
            for (int k = 0; k < K; k++) {
                double p = (double)A[(size_t)m * lda + k] * (double)B[(size_t)k * ldb + n];
                s += p;
                mag += fabs(p);
            }
            double f = fabs((double)got[(size_t)m * ldc + n] - s) / ((double)K * ldexp(1.0, -24) * mag);
            if (f > worst)
                worst = f;
        }
        for (int n = N; n < ldc; n++)   /* columns past N untouched */
            if (memcmp(&got[(size_t)m * ldc + n], &C[(size_t)m * ldc + n], 4) != 0)
                pad_ok = 0;
    }
    ASSERT_TRUE(worst <= 1.0);
    ASSERT_TRUE(pad_ok);
    fc_buffer_free(dA); fc_buffer_free(dB); fc_buffer_free(dC);
    free(A); free(B); free(C); free(got);
}

/* One VAE stage chunk timed end to end (im2col + SGEMM, then col2im), for the stage estimate. */
static void test_time_vae_chunk(void)
{
    int T = 737280, C = 128, K = 7;
    fc_conv1d_shape s = { T, C, K, 1, 9, 3, C };
    float *x = rnd_array((size_t)T * C, 1.0f), *w = rnd_array((size_t)C * C * K, 0.05f);
    fc_buffer *dx = upload(x, (size_t)T * C * 4), *dw = upload(w, (size_t)C * C * K * 4);
    fc_buffer *dcol = upload(NULL, (size_t)CHUNK * C * K * 4), *dy = upload(NULL, (size_t)CHUNK * C * 4);
    double t = now_s();
    int rc = 0;
    for (int t0 = 0; t0 < T; t0 += CHUNK) {
        rc |= fc_im2col_1d_ctx(g_ctx, dx, dcol, &s, t0, CHUNK);
        rc |= fc_sgemm_nt_ctx(g_ctx, dcol, dw, dy, CHUNK, C, C * K);
    }
    fc_sync_ctx(g_ctx);
    double ms = 1e3 * (now_s() - t);
    printf("    blk4 k7 conv over a 384-frame tile (%d samples, %d chunks): %.1f ms, %.0f GFLOP/s\n",
           T, T / CHUNK, ms, 2e-6 * T * (double)C * C * K / ms);
    ASSERT_TRUE(rc == 0);
    fc_conv1d_shape sc = { T, C, K, 1, 9, 3, T };   /* the same conv channel-first, into y [C][T] */
    fc_buffer *dyc = upload(NULL, (size_t)T * C * 4);
    t = now_s();
    for (int t0 = 0; dyc && t0 < T; t0 += CHUNK) {
        fc_buffer *v = fc_buffer_offset_view(dyc, (size_t)t0 * 4);
        rc |= fc_im2col_1d_cf_ctx(g_ctx, dx, dcol, &sc, t0, CHUNK);
        rc |= fc_sgemm_nn_ctx(g_ctx, dw, C * K, dcol, CHUNK, v, T, C, CHUNK, C * K);
        fc_buffer_free_view(v);
    }
    fc_sync_ctx(g_ctx);
    ms = 1e3 * (now_s() - t);
    printf("    the same channel-first (im2col_1d_cf, sgemm_nn into y [C][T]): %.1f ms, %.0f GFLOP/s\n", ms,
           2e-6 * T * (double)C * C * K / ms);
    ASSERT_TRUE(dyc && rc == 0);
    fc_buffer_free(dyc);
    fc_buffer_free(dx); fc_buffer_free(dw); fc_buffer_free(dcol); fc_buffer_free(dy);
    free(x); free(w);
}

/* ---- refusals ---- */

static void test_refusals(void)
{
    fc_buffer *a = upload(NULL, 4096 * 4), *b = upload(NULL, 4096 * 4);
    fc_conv1d_shape cs = { 64, 8, 7, 1, 3, 0, 8 };   /* dil 0 */
    ASSERT_TRUE(fc_im2col_1d_ctx(g_ctx, a, b, &cs, 0, 8) == -1);
    cs.dil = 1;
    ASSERT_TRUE(fc_im2col_1d_ctx(g_ctx, a, b, &cs, 0, 100) == -1);   /* col too small */
    ASSERT_TRUE(fc_im2col_1d_cf_ctx(g_ctx, a, b, &cs, 0, 8) == -1);   /* ld_x 8 < T_in 64 */
    fc_convt1d_shape ts = { 16, 8, 4, 2, 1, 32, 8 };
    /* window rows 0..9 need input frames 0..5; Y holds 1..5 */
    ASSERT_TRUE(fc_col2im_1d_ctx(g_ctx, a, NULL, b, &ts, 0, 10, 1, 5) == -1);
    ASSERT_TRUE(fc_col2im_1d_ctx(g_ctx, a, NULL, b, &ts, 0, 10, 0, 6) == 0);
    const int lv[2] = { 8, 2 };
    ASSERT_TRUE(fc_fsq_dequant_ctx(g_ctx, a, 4, lv, 2, 0, NULL, NULL, NULL, b, 0, 2) == -1);
    ASSERT_TRUE(fc_fsq_dequant_ctx(g_ctx, a, 4, lv, 9, 1, NULL, NULL, NULL, b, 0, 9) == -1);
    ASSERT_TRUE(fc_f16_to_f32_ctx(g_ctx, a, b, 4097) == -1);   /* dst too small */
    ASSERT_TRUE(fc_sgemm_nn_ctx(g_ctx, a, 4, b, 8, b, 4, 4, 8, 8) == -1);   /* lda < K */
    fc_sync_ctx(g_ctx);
    fc_buffer_free(a); fc_buffer_free(b);
}

int main(void)
{
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_dit_audio_available_ctx(g_ctx)) {
        printf("test_dit_audio: dit_audio kernels not available on device 0 -- FAIL\n");
        return 1;
    }
    printf("test_dit_audio: kernels vs C references, bit for bit\n");
    RUN_TEST(im2col_1d);
    RUN_TEST(im2col_1d_cf);
    RUN_TEST(conv_cf_same_bits);
    RUN_TEST(col2im_1d);
    RUN_TEST(fsq_dequant);
    RUN_TEST(f16_to_f32);
    RUN_TEST(gemms_bounded);
    RUN_TEST(sgemm_nn_strided);
    RUN_TEST(time_vae_chunk);
    RUN_TEST(refusals);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed ? 1 : 0;
}
