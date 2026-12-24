/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_encoder_ref.c — the audio encoder C references (cuda/fc_encoder_ref.c) compute the
 * right thing (host only, no GPU)
 *
 * test_audio_encoder.c proves the kernels equal these references bit for bit; this test
 * proves the references themselves against plain double-precision math: LayerNorm (two-pass
 * mean / variance), attention (exact two-pass softmax, block-diagonal windows), im2col
 * (col x W equals a direct 3x3 stride-2 pad-1 conv), and the bias period.
 *
 * Red proof: build with -DFC_REF_RED=1 (the reference attention reads keys from the whole
 * sequence instead of the window) or 2 (im2col taps offset by one row); each must fail.
 *
 * Build: make test-encoder-ref (compiled -fno-fast-math -ffp-contract=off).
 */

#include "lib/test.h"
#include "cuda/fc_encoder_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_rng = 0x6C8E9CF5u;

static float rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;
}

static void fill(float *a, size_t n, float offset, float scale)
{
    for (size_t i = 0; i < n; i++)
        a[i] = offset + scale * rnd();
}

static void test_layer_norm_matches_double(void)
{
    enum { N = 1024, ROWS = 7 };
    static float x[N * ROWS], y[N * ROWS], g[N], b[N];
    fill(x, N * ROWS, 3.0f, 5.0f);
    fill(g, N, 1.0f, 0.5f);
    fill(b, N, 0.0f, 0.3f);
    fc_ref_layer_norm_bias(x, g, b, y, N, ROWS, 1e-5f);
    double worst = 0.0;
    for (int r = 0; r < ROWS; r++) {
        const float *xr = x + r * N;
        double mean = 0.0, var = 0.0;
        for (int i = 0; i < N; i++)
            mean += xr[i];
        mean /= N;
        for (int i = 0; i < N; i++)
            var += (xr[i] - mean) * (xr[i] - mean);
        var /= N;
        for (int i = 0; i < N; i++) {
            double ref = (xr[i] - mean) / sqrt(var + 1e-5) * g[i] + b[i];
            double e = fabs(y[r * N + i] - ref);
            if (e > worst)
                worst = e;
        }
    }
    printf("    layer_norm: worst |ref - double| %.3g\n", worst);
    ASSERT_TRUE(worst < 2e-5);
}

static void test_gelu_and_bias_period(void)
{
    float x[26 * 4], bias[13 * 4], y[26 * 4];
    fill(x, 26 * 4, 0.0f, 3.0f);
    fill(bias, 13 * 4, 0.0f, 1.0f);
    memcpy(y, x, sizeof x);
    fc_ref_bias_add_nx(y, bias, 26, 4, 13);
    for (int r = 0; r < 26; r++)
        for (int c = 0; c < 4; c++)
            ASSERT_TRUE(y[r * 4 + c] == x[r * 4 + c] + bias[(r % 13) * 4 + c]);
    float g[3], in[3] = { 1.0f, -1.0f, 0.0f };
    fc_ref_gelu_erf(in, g, 3);
    ASSERT_TRUE(fabs(g[0] - 0.8413447460685429) < 1e-7);   /* 0.5 * (1 + erf(1/sqrt 2)) */
    ASSERT_TRUE(fabs(g[1] + 0.15865525393145707) < 1e-7);
    ASSERT_TRUE(g[2] == 0.0f);
}

/* Exact attention in double: two-pass softmax over the query's window only. */
static double attn_worst_error(const float *qkv, const float *out, const int *cu, int n_win,
                               int heads, int ld)
{
    double worst = 0.0;
    for (int w = 0; w < n_win; w++)
        for (int h = 0; h < heads; h++)
            for (int i = cu[w]; i < cu[w + 1]; i++) {
                double s[256], mx = -1e300, l = 0.0;
                for (int j = cu[w]; j < cu[w + 1]; j++) {
                    double d = 0.0;
                    for (int e = 0; e < 64; e++)
                        d += (double)qkv[(size_t)i * ld + h * 64 + e] *
                             qkv[(size_t)j * ld + heads * 64 + h * 64 + e];
                    s[j - cu[w]] = d * 0.125;
                    if (s[j - cu[w]] > mx)
                        mx = s[j - cu[w]];
                }
                for (int j = 0; j < cu[w + 1] - cu[w]; j++)
                    l += (s[j] = exp(s[j] - mx));
                for (int e = 0; e < 64; e++) {
                    double o = 0.0;
                    for (int j = cu[w]; j < cu[w + 1]; j++)
                        o += s[j - cu[w]] * qkv[(size_t)j * ld + 2 * heads * 64 + h * 64 + e];
                    double err = fabs(out[(size_t)i * heads * 64 + h * 64 + e] - o / l);
                    if (err > worst)
                        worst = err;
                }
            }
    return worst;
}

static void test_attention_matches_double(void)
{
    enum { HEADS = 2, LD = 3 * HEADS * 64 };
    const int cu[] = { 0, 104, 208, 245 };
    size_t T = 245;
    float *qkv = malloc(T * LD * sizeof(float)), *out = calloc(T * HEADS * 64, sizeof(float));
    fill(qkv, T * LD, 0.0f, 2.0f);
#if defined(FC_REF_RED) && FC_REF_RED == 1
    const int cu_all[] = { 0, 245, 245, 245 };   /* red: one window over everything */
    fc_ref_attn_window_bidir(qkv, qkv + HEADS * 64, qkv + 2 * HEADS * 64, out, LD, HEADS * 64,
                             cu_all, 3, HEADS, 0.125f);
#else
    fc_ref_attn_window_bidir(qkv, qkv + HEADS * 64, qkv + 2 * HEADS * 64, out, LD, HEADS * 64,
                             cu, 3, HEADS, 0.125f);
#endif
    double worst = attn_worst_error(qkv, out, cu, 3, HEADS, LD);
    printf("    attention: worst |ref - double| %.3g\n", worst);
    free(qkv);
    free(out);
    ASSERT_TRUE(worst < 1e-5);
}

static void test_im2col_is_the_conv(void)
{
    enum { B = 2, C = 3, H = 9, W = 6, CO = 4 };
    const int HO = (H - 1) / 2 + 1, WO = (W - 1) / 2 + 1, K = C * 9;
    static float x[B * C * H * W], wt[CO * C * 9], col[B * 5 * 3 * C * 9];
    fill(x, sizeof x / sizeof x[0], 0.0f, 1.0f);
    fill(wt, sizeof wt / sizeof wt[0], 0.0f, 1.0f);
    fc_ref_im2col_3x3s2(x, col, B, C, H, W, C * H * W, H * W, W, 1, 0);   /* NCHW */
    double worst = 0.0;
    for (int b = 0; b < B; b++)
        for (int ho = 0; ho < HO; ho++)
            for (int wo = 0; wo < WO; wo++)
                for (int co = 0; co < CO; co++) {
                    double direct = 0.0, via_col = 0.0;
                    for (int c = 0; c < C; c++)
                        for (int kh = 0; kh < 3; kh++)
                            for (int kw = 0; kw < 3; kw++) {
                                int h = 2 * ho - 1 + kh, w = 2 * wo - 1 + kw;
#if defined(FC_REF_RED) && FC_REF_RED == 2
                                h += 1;   /* red: the direct conv one row off */
#endif
                                if (h >= 0 && h < H && w >= 0 && w < W)
                                    direct += (double)wt[(co * C + c) * 9 + kh * 3 + kw] *
                                              x[((b * C + c) * H + h) * W + w];
                            }
                    size_t n = ((size_t)b * HO + ho) * WO + wo;
                    for (int k = 0; k < K; k++)
                        via_col += (double)col[n * K + k] * wt[co * K + k];
                    if (fabs(direct - via_col) > worst)
                        worst = fabs(direct - via_col);
                }
    printf("    im2col: worst |col x W - direct conv| %.3g\n", worst);
    ASSERT_TRUE(worst < 1e-12);
}

static void test_im2col_row_orders_agree(void)
{
    enum { B = 1, C = 2, H = 7, W = 5 };
    const int HO = 4, WO = 3, K = C * 9;
    static float x[B * C * H * W], c0[B * HO * WO * C * 9], c1[B * HO * WO * C * 9];
    fill(x, sizeof x / sizeof x[0], 0.0f, 1.0f);
    fc_ref_im2col_3x3s2(x, c0, B, C, H, W, C * H * W, H * W, W, 1, 0);
    fc_ref_im2col_3x3s2(x, c1, B, C, H, W, C * H * W, H * W, W, 1, 1);
    for (int ho = 0; ho < HO; ho++)
        for (int wo = 0; wo < WO; wo++)
            ASSERT_TRUE(memcmp(&c0[(size_t)(ho * WO + wo) * K], &c1[(size_t)(wo * HO + ho) * K],
                               K * sizeof(float)) == 0);
}

int main(void)
{
    printf("encoder references vs double math\n");
    RUN_TEST(layer_norm_matches_double);
    RUN_TEST(gelu_and_bias_period);
    RUN_TEST(attention_matches_double);
    RUN_TEST(im2col_is_the_conv);
    RUN_TEST(im2col_row_orders_agree);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
