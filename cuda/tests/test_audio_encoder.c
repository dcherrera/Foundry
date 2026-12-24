/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_audio_encoder.c — audio encoder kernels bit-exact against their C references
 * (cuda/fc_encoder_ref.c) at the encoder's shapes, on ONE K80 die
 *
 * Shapes are a Whisper-style audio encoder's: d 1024, 16 heads x 64, FFN 4096, 100-frame mel
 * chunks of 128 bins, a 3x3 stride-2 stem 1 -> 480 -> 480 -> 480 (128x100 -> 64x50 -> 32x25
 * -> 16x13), 13 tokens per chunk, windows of 104 tokens and a shorter last one.
 * Every kernel output must equal its reference bit for bit (memcmp). The cuBLAS linear
 * layers are not bit-exact: each element must sit within K * 2^-24 * sum_k |a_k w_k| of a
 * double reference (the gamma_K bound), and the worst measured fraction of that bound is
 * printed per shape. cublasSgemmEx with f16 operands is probed (status, error, time) and
 * reported; it is not a pass/fail case.
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_ENC_RED=N (cuda_kernels/audio_encoder.cu,
 * N = 1..5); each must fail at least one case here.
 *
 * Build: make USE_CUDA=1 test-audio-encoder (compiled -fno-fast-math -ffp-contract=off).
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"
#include "cuda/fc_encoder_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ENC_D 1024
#define ENC_HEADS 16
#define ENC_FFN 4096
#define ENC_STEM 480
#define ENC_TOKENS_PER_CHUNK 13
#define ENC_WINDOW 104

static fc_cuda_ctx *g_ctx;
static uint32_t g_rng = 0x2545F491u;

static float rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;   /* [-1, 1) */
}

static float *rnd_array(size_t n, float offset, float scale)
{
    float *a = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        a[i] = offset + scale * rnd();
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

/* Bitwise compare; prints the first mismatch. Returns the mismatch count. */
static size_t count_bit_mismatches(const char *what, const float *gpu, const float *ref,
                                   size_t n)
{
    size_t bad = 0;
    for (size_t i = 0; i < n; i++)
        if (memcmp(&gpu[i], &ref[i], sizeof(float)) != 0) {
            if (bad == 0)
                printf("    %s: first mismatch at %zu: gpu %.9g ref %.9g\n", what, i,
                       (double)gpu[i], (double)ref[i]);
            bad++;
        }
    if (bad)
        printf("    %s: %zu of %zu differ\n", what, bad, n);
    return bad;
}

/* ---- LayerNorm ---- */

static size_t layer_norm_case(int n, int rows, float offset, float scale, int in_place)
{
    float *x = rnd_array((size_t)n * rows, offset, scale);
    float *g = rnd_array((size_t)n, 1.0f, 0.5f), *b = rnd_array((size_t)n, 0.0f, 0.3f);
    float *ref = malloc((size_t)n * rows * sizeof(float));
    fc_ref_layer_norm_bias(x, g, b, ref, n, rows, 1e-5f);
    fc_buffer *dx = upload(x, (size_t)n * rows * 4), *dg = upload(g, (size_t)n * 4);
    fc_buffer *db = upload(b, (size_t)n * 4);
    fc_buffer *dy = in_place ? dx : upload(NULL, (size_t)n * rows * 4);
    int rc = rows == 1 ? fc_layer_norm_bias_ctx(g_ctx, dx, dg, db, dy, n, 1e-5f)
                       : fc_layer_norm_bias_nx_ctx(g_ctx, dx, dg, db, dy, n, rows, 1e-5f);
    float *got = download(dy, (size_t)n * rows);
    size_t bad = rc != 0 ? 1 : count_bit_mismatches("layer_norm", got, ref, (size_t)n * rows);
    if (!in_place)
        fc_buffer_free(dy);
    fc_buffer_free(dx); fc_buffer_free(dg); fc_buffer_free(db);
    free(x); free(g); free(b); free(ref); free(got);
    return bad;
}

static void test_layer_norm_bias(void)
{
    ASSERT_TRUE(layer_norm_case(ENC_D, 1, 0.0f, 1.0f, 0) == 0);
    ASSERT_TRUE(layer_norm_case(ENC_D, ENC_WINDOW, 3.0f, 5.0f, 0) == 0);
    ASSERT_TRUE(layer_norm_case(ENC_D, 37, -20.0f, 0.01f, 1) == 0);   /* in place, tiny spread */
    ASSERT_TRUE(layer_norm_case(1000, 3, 0.5f, 2.0f, 0) == 0);        /* n not a multiple of 256 */
    ASSERT_TRUE(layer_norm_case(100, 2, 0.0f, 1.0f, 0) == 0);         /* n < block */
}

/* ---- GELU and bias ---- */

static void test_gelu_erf(void)
{
    size_t n = (size_t)ENC_WINDOW * ENC_FFN;
    float *x = rnd_array(n, 0.0f, 8.0f);
    const float special[] = { 0.0f, -0.0f, 1e-30f, -1e-30f, 1e-8f, 40.0f, -40.0f, -5.0f,
                              2.8284271f, -2.8284271f, 3.0e38f, -3.0e38f };
    memcpy(x, special, sizeof special);
    float *ref = malloc(n * sizeof(float));
    fc_ref_gelu_erf(x, ref, n);
    fc_buffer *dx = upload(x, n * 4), *dy = upload(NULL, n * 4);
    ASSERT_TRUE(fc_gelu_erf_ctx(g_ctx, dx, dy, (int)n) == 0);
    float *got = download(dy, n);
    size_t bad = count_bit_mismatches("gelu_erf", got, ref, n);
    ASSERT_TRUE(fc_gelu_erf_ctx(g_ctx, dx, dx, (int)n) == 0);   /* in place */
    float *got2 = download(dx, n);
    bad += count_bit_mismatches("gelu_erf in place", got2, ref, n);
    fc_buffer_free(dx); fc_buffer_free(dy);
    free(x); free(ref); free(got); free(got2);
    ASSERT_TRUE(bad == 0);
}

static size_t bias_case(int rows, int cols, int bias_rows, int fused)
{
    size_t n = (size_t)rows * cols;
    float *x = rnd_array(n, 0.0f, 4.0f), *bias = rnd_array((size_t)bias_rows * cols, 0.0f, 1.0f);
    float *ref = malloc(n * sizeof(float));
    memcpy(ref, x, n * sizeof(float));
    if (fused)
        fc_ref_bias_gelu_erf_nx(ref, bias, rows, cols, bias_rows);
    else
        fc_ref_bias_add_nx(ref, bias, rows, cols, bias_rows);
    fc_buffer *dx = upload(x, n * 4), *db = upload(bias, (size_t)bias_rows * cols * 4);
    int rc = fused ? fc_bias_gelu_erf_nx_ctx(g_ctx, dx, db, rows, cols, bias_rows)
                   : fc_bias_add_nx_ctx(g_ctx, dx, db, rows, cols, bias_rows);
    float *got = download(dx, n);
    size_t bad = rc != 0 ? 1 : count_bit_mismatches(fused ? "bias_gelu" : "bias_add", got, ref, n);
    fc_buffer_free(dx); fc_buffer_free(db);
    free(x); free(bias); free(ref); free(got);
    return bad;
}

static void test_bias_add_nx(void)
{
    ASSERT_TRUE(bias_case(ENC_WINDOW, ENC_D, 1, 0) == 0);                    /* q/k/v/out bias */
    ASSERT_TRUE(bias_case(ENC_WINDOW, ENC_D, ENC_TOKENS_PER_CHUNK, 0) == 0); /* per-chunk PE */
    ASSERT_TRUE(bias_case(ENC_WINDOW, 2048, 1, 0) == 0);                     /* head proj2 */
}

static void test_bias_gelu_erf_nx(void)
{
    ASSERT_TRUE(bias_case(64 * 50, ENC_STEM, 1, 1) == 0);    /* conv1 output, one chunk */
    ASSERT_TRUE(bias_case(ENC_WINDOW, ENC_FFN, 1, 1) == 0);  /* fc1 */
    /* fused == bias add then gelu */
    int rows = 26, cols = 1024;
    size_t n = (size_t)rows * cols;
    float *x = rnd_array(n, 0.0f, 3.0f), *bias = rnd_array((size_t)cols, 0.0f, 1.0f);
    fc_buffer *d1 = upload(x, n * 4), *d2 = upload(x, n * 4), *db = upload(bias, (size_t)cols * 4);
    ASSERT_TRUE(fc_bias_gelu_erf_nx_ctx(g_ctx, d1, db, rows, cols, 1) == 0);
    ASSERT_TRUE(fc_bias_add_nx_ctx(g_ctx, d2, db, rows, cols, 1) == 0);
    ASSERT_TRUE(fc_gelu_erf_ctx(g_ctx, d2, d2, (int)n) == 0);
    float *a = download(d1, n), *b = download(d2, n);
    size_t bad = count_bit_mismatches("fused vs two launches", a, b, n);
    fc_buffer_free(d1); fc_buffer_free(d2); fc_buffer_free(db);
    free(x); free(bias); free(a); free(b);
    ASSERT_TRUE(bad == 0);
}

/* ---- im2col ---- */

static size_t im2col_case(const fc_im2col_shape *s)
{
    size_t last = (size_t)(s->B - 1) * s->sb + (size_t)(s->C - 1) * s->sc +
                  (size_t)(s->H - 1) * s->sh + (size_t)(s->W - 1) * s->sw;
    size_t n_in = last + 1;
    size_t n_col = (size_t)s->B * ((s->H - 1) / 2 + 1) * ((s->W - 1) / 2 + 1) * s->C * 9;
    float *x = rnd_array(n_in, 0.0f, 1.0f), *ref = malloc(n_col * sizeof(float));
    fc_ref_im2col_3x3s2(x, ref, s->B, s->C, s->H, s->W, s->sb, s->sc, s->sh, s->sw, s->order);
    fc_buffer *dx = upload(x, n_in * 4), *dc = upload(NULL, n_col * 4);
    int rc = fc_im2col_3x3s2_ctx(g_ctx, dx, dc, s);
    float *got = download(dc, n_col);
    size_t bad = rc != 0 ? 1 : count_bit_mismatches("im2col", got, ref, n_col);
    fc_buffer_free(dx); fc_buffer_free(dc);
    free(x); free(ref); free(got);
    return bad;
}

static void test_im2col_3x3s2(void)
{
    /* conv1: mel chunks [b][128][100], C = 1; rows (b, time, freq) */
    fc_im2col_shape c1 = { 2, 1, 128, 100, 128 * 100, 0, 100, 1, 1 };
    /* conv2: conv1's output rows (b, wo, ho) x 480 channels as the input */
    fc_im2col_shape c2 = { 2, ENC_STEM, 64, 50, 50 * 64 * ENC_STEM, 1, ENC_STEM, 64 * ENC_STEM, 1 };
    fc_im2col_shape c3 = { 1, ENC_STEM, 32, 25, 25 * 32 * ENC_STEM, 1, ENC_STEM, 32 * ENC_STEM, 1 };
    fc_im2col_shape odd = { 3, 2, 5, 3, 2 * 5 * 3, 15, 3, 1, 0 };   /* NCHW, rows (b, ho, wo) */
    ASSERT_TRUE(im2col_case(&c1) == 0);
    ASSERT_TRUE(im2col_case(&c2) == 0);
    ASSERT_TRUE(im2col_case(&c3) == 0);
    ASSERT_TRUE(im2col_case(&odd) == 0);
}

/* ---- windowed attention ---- */

static size_t attn_case(const int *cu, int n_win, float qk_scale)
{
    int T = cu[n_win], ld_qkv = 3 * ENC_D, ld_out = ENC_D;
    size_t n_qkv = (size_t)T * ld_qkv, n_out = (size_t)T * ld_out;
    float *qkv = rnd_array(n_qkv, 0.0f, qk_scale), *ref = calloc(n_out, sizeof(float));
    fc_ref_attn_window_bidir(qkv, qkv + ENC_D, qkv + 2 * ENC_D, ref, ld_qkv, ld_out, cu, n_win,
                             ENC_HEADS, 0.125f);
    float *zeros = calloc(n_out, sizeof(float));
    fc_buffer *dqkv = upload(qkv, n_qkv * 4), *dout = upload(zeros, n_out * 4);
    fc_buffer *dcu = upload(cu, (size_t)(n_win + 1) * sizeof(int));
    fc_buffer *dk = fc_buffer_offset_view(dqkv, ENC_D * 4), *dv = fc_buffer_offset_view(dqkv, 2 * ENC_D * 4);
    int rc = fc_attn_window_bidir_ctx(g_ctx, dqkv, dk, dv, dout, ld_qkv, ld_out, dcu, n_win,
                                      ENC_HEADS, 0.125f);
    float *got = download(dout, n_out);
    size_t bad = rc != 0 ? 1 : count_bit_mismatches("attn_window", got, ref, n_out);
    fc_buffer_free_view(dk); fc_buffer_free_view(dv);
    fc_buffer_free(dqkv); fc_buffer_free(dout); fc_buffer_free(dcu);
    free(qkv); free(ref); free(got); free(zeros);
    return bad;
}

static void test_attn_window_bidir(void)
{
    const int three[] = { 0, ENC_WINDOW, 2 * ENC_WINDOW, 2 * ENC_WINDOW + 37 };
    const int one_long[] = { 0, 200 };                /* more queries than threads */
    const int tiny[] = { 0, 1, 14, 14, 27 };          /* a one-token and an empty window */
    ASSERT_TRUE(attn_case(three, 3, 1.0f) == 0);
    ASSERT_TRUE(attn_case(three, 3, 4.0f) == 0);      /* peaked softmax: many rescales */
    ASSERT_TRUE(attn_case(one_long, 1, 2.0f) == 0);
    ASSERT_TRUE(attn_case(tiny, 4, 2.0f) == 0);
}

/* ---- cuBLAS linear layers: error bound at the encoder's shapes ---- */

static double gemm_bound_fraction(const float *A, const float *W, const float *C, int M, int N,
                                  int K)
{
    double worst = 0.0, unit = (double)K * ldexp(1.0, -24);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0.0, mag = 0.0;
            for (int k = 0; k < K; k++) {
                double p = (double)A[(size_t)m * K + k] * (double)W[(size_t)n * K + k];
                s += p;
                mag += fabs(p);
            }
            double frac = mag > 0.0 ? fabs((double)C[(size_t)m * N + n] - s) / (unit * mag) : 0.0;
            if (frac > worst)
                worst = frac;
        }
    return worst;
}

static double gemm_case(int M, int N, int K, const char *name)
{
    float *A = rnd_array((size_t)M * K, 0.0f, 1.0f), *W = rnd_array((size_t)N * K, 0.0f, 0.05f);
    fc_buffer *dA = upload(A, (size_t)M * K * 4), *dW = upload(W, (size_t)N * K * 4);
    fc_buffer *dC = upload(NULL, (size_t)M * N * 4);
    double frac = 1e9;
    if (fc_sgemm_nt_ctx(g_ctx, dA, dW, dC, M, N, K) == 0) {
        float *C = download(dC, (size_t)M * N);
        frac = gemm_bound_fraction(A, W, C, M, N, K);
        free(C);
    }
    printf("    sgemm_nt %-10s M %5d N %5d K %5d: worst %.4f of the gamma_K bound\n", name, M, N,
           K, frac);
    fc_buffer_free(dA); fc_buffer_free(dW); fc_buffer_free(dC);
    free(A); free(W);
    return frac;
}

static void test_linear_layers_bounded(void)
{
    ASSERT_TRUE(gemm_case(ENC_WINDOW, ENC_D, ENC_D, "q/k/v/out") <= 1.0);
    ASSERT_TRUE(gemm_case(ENC_WINDOW, ENC_FFN, ENC_D, "fc1") <= 1.0);
    ASSERT_TRUE(gemm_case(ENC_WINDOW, ENC_D, ENC_FFN, "fc2") <= 1.0);
    ASSERT_TRUE(gemm_case(ENC_WINDOW, 2048, ENC_D, "proj2") <= 1.0);
    ASSERT_TRUE(gemm_case(64 * 50, ENC_STEM, 9, "conv1") <= 1.0);
    ASSERT_TRUE(gemm_case(32 * 25, ENC_STEM, ENC_STEM * 9, "conv2") <= 1.0);
    ASSERT_TRUE(gemm_case(2 * ENC_TOKENS_PER_CHUNK, ENC_D, ENC_STEM * 16, "conv_out") <= 1.0);
}

/* ---- cublasSgemmEx with f16 operands: a probe, reported ---- */

static uint16_t f32_to_f16(float f)   /* round to nearest even; finite inputs in range */
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7FFFFFu;
    int exp = (int)((x >> 23) & 0xFF) - 127 + 15;
    if (exp <= 0) {   /* subnormal half */
        if (exp < -10)
            return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half = mant >> shift, rem = mant & ((1u << shift) - 1), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1)))
            half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = ((uint32_t)exp << 10) | (mant >> 13), rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1)))
        half++;
    return (uint16_t)(sign | half);
}

static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FFu;
    float v = e == 0 ? ldexpf((float)m, -24) : ldexpf((float)(m | 0x400u), (int)e - 25);
    uint32_t bits;
    memcpy(&bits, &v, 4);
    bits |= sign;
    memcpy(&v, &bits, 4);
    return v;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void probe_sgemm_ex(int a_type, int w_type, int M, int N, int K)
{
    float *A = rnd_array((size_t)M * K, 0.0f, 1.0f), *W = rnd_array((size_t)N * K, 0.0f, 0.05f);
    uint16_t *Ah = malloc((size_t)M * K * 2), *Wh = malloc((size_t)N * K * 2);
    for (size_t i = 0; i < (size_t)M * K; i++) {
        Ah[i] = f32_to_f16(A[i]);
        if (a_type == FC_GEMM_F16)
            A[i] = f16_to_f32(Ah[i]);   /* the reference sees what the GEMM sees */
    }
    for (size_t i = 0; i < (size_t)N * K; i++) {
        Wh[i] = f32_to_f16(W[i]);
        if (w_type == FC_GEMM_F16)
            W[i] = f16_to_f32(Wh[i]);
    }
    fc_buffer *dA = a_type == FC_GEMM_F16 ? upload(Ah, (size_t)M * K * 2) : upload(A, (size_t)M * K * 4);
    fc_buffer *dW = w_type == FC_GEMM_F16 ? upload(Wh, (size_t)N * K * 2) : upload(W, (size_t)N * K * 4);
    fc_buffer *dC = upload(NULL, (size_t)M * N * 4);
    int st = fc_sgemm_ex_nt_ctx(g_ctx, dA, a_type, dW, w_type, dC, M, N, K);
    if (st == 0) {
        float *C = download(dC, (size_t)M * N);
        double frac = gemm_bound_fraction(A, W, C, M, N, K);
        double t0 = now_s();
        for (int i = 0; i < 20; i++)
            fc_sgemm_ex_nt_ctx(g_ctx, dA, a_type, dW, w_type, dC, M, N, K);
        free(download(dC, 1));
        double t_ex = (now_s() - t0) / 20.0;
        printf("    sgemm_ex A %s W %s (M %d N %d K %d): status 0, worst %.4f of bound, %.3f ms\n",
               a_type == FC_GEMM_F16 ? "f16" : "f32", w_type == FC_GEMM_F16 ? "f16" : "f32",
               M, N, K, frac, t_ex * 1e3);
        free(C);
    } else {
        printf("    sgemm_ex A %s W %s: status %d (%s)\n", a_type == FC_GEMM_F16 ? "f16" : "f32",
               w_type == FC_GEMM_F16 ? "f16" : "f32", st,
               st < 0 ? "no cublasSgemmEx" : "refused by cuBLAS on this device");
    }
    fc_buffer_free(dA); fc_buffer_free(dW); fc_buffer_free(dC);
    free(A); free(W); free(Ah); free(Wh);
}

static void test_probe_sgemm_ex_f16(void)
{
    probe_sgemm_ex(FC_GEMM_F32, FC_GEMM_F32, ENC_WINDOW, ENC_FFN, ENC_D);
    probe_sgemm_ex(FC_GEMM_F16, FC_GEMM_F16, ENC_WINDOW, ENC_FFN, ENC_D);
    probe_sgemm_ex(FC_GEMM_F32, FC_GEMM_F16, ENC_WINDOW, ENC_FFN, ENC_D);
    float *A = rnd_array((size_t)ENC_WINDOW * ENC_D, 0.0f, 1.0f);
    float *W = rnd_array((size_t)ENC_FFN * ENC_D, 0.0f, 0.05f);
    fc_buffer *dA = upload(A, (size_t)ENC_WINDOW * ENC_D * 4), *dW = upload(W, (size_t)ENC_FFN * ENC_D * 4);
    fc_buffer *dC = upload(NULL, (size_t)ENC_WINDOW * ENC_FFN * 4);
    fc_sgemm_nt_ctx(g_ctx, dA, dW, dC, ENC_WINDOW, ENC_FFN, ENC_D);
    double t0 = now_s();
    for (int i = 0; i < 20; i++)
        fc_sgemm_nt_ctx(g_ctx, dA, dW, dC, ENC_WINDOW, ENC_FFN, ENC_D);
    free(download(dC, 1));
    printf("    sgemm_nt f32 (M %d N %d K %d): %.3f ms\n", ENC_WINDOW, ENC_FFN, ENC_D,
           (now_s() - t0) / 20.0 * 1e3);
    fc_buffer_free(dA); fc_buffer_free(dW); fc_buffer_free(dC);
    free(A); free(W);
}

/* ---- refusals ---- */

static void test_refusals(void)
{
    fc_buffer *a = upload(NULL, 1024 * 4), *b = upload(NULL, 1024 * 4);
    ASSERT_TRUE(fc_layer_norm_bias_nx_ctx(g_ctx, a, b, b, a, 1024, 2, 1e-5f) == -1); /* too small */
    ASSERT_TRUE(fc_gelu_erf_ctx(g_ctx, a, b, 0) == -1);
    ASSERT_TRUE(fc_bias_add_nx_ctx(g_ctx, a, b, 1, 1024, 0) == -1);
    fc_im2col_shape s = { 1, 1, 8, 8, 64, 0, 8, 1, 2 };
    ASSERT_TRUE(fc_im2col_3x3s2_ctx(g_ctx, a, b, &s) == -1);          /* bad order */
    ASSERT_TRUE(fc_attn_window_bidir_ctx(g_ctx, a, a, a, b, 512, 1024, b, 1, 16, 0.125f) == -1);
    fc_buffer_free(a); fc_buffer_free(b);
}

int main(void)
{
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_encoder_available_ctx(g_ctx)) {
        printf("test_audio_encoder: audio encoder kernels not available on device 0 -- FAIL\n");
        return 1;
    }
    printf("test_audio_encoder: kernels vs C references, bit for bit\n");
    RUN_TEST(layer_norm_bias);
    RUN_TEST(gelu_erf);
    RUN_TEST(bias_add_nx);
    RUN_TEST(bias_gelu_erf_nx);
    RUN_TEST(im2col_3x3s2);
    RUN_TEST(attn_window_bidir);
    RUN_TEST(linear_layers_bounded);
    RUN_TEST(probe_sgemm_ex_f16);
    RUN_TEST(refusals);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed ? 1 : 0;
}
