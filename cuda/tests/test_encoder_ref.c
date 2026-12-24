/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_encoder_ref.c — the audio encoder C references (cuda/fc_encoder_ref.c) compute the
 * right thing (host only, no GPU)
 *
 * test_audio_encoder.c proves the kernels equal these references bit for bit; this test
 * proves the references themselves against plain double-precision math: LayerNorm (two-pass
 * mean / variance), attention (exact two-pass softmax, block-diagonal windows), im2col
 * (col x W equals a direct 3x3 stride-2 pad-1 conv), the bias period, and the general forms:
 * attention at head dim 128 / 512 with a key mask, GQA, cross and a sliding radius, im2col
 * at stride 1 / 2 with asymmetric padding and row chunks.
 *
 * Red proof: build with -DFC_REF_RED=1 (the reference attention reads keys from the whole
 * sequence instead of the window) or 2 (im2col taps offset by one row), 3 (the general attention one
 * radius wider) or 4 (the general im2col with the other top pad); each must fail.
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

/* Exact attention in double for the general shape (cuda/fc_attn_bidir.h): visible keys of
 * the window (radius, mask), two-pass softmax; a query with no visible key must be 0. */
static double attn_bidir_worst_error(const float *q, const float *k, const float *v,
                                     const float *out, const fc_attn_bidir_shape *s,
                                     const unsigned char *mask, const int *cu_q,
                                     const int *cu_k, int n_win)
{
    double worst = 0.0, *sc = malloc(sizeof(double) * (size_t)s->n_k);
    int D = s->head_dim, per = s->n_heads / s->n_kv_heads;
    for (int w = 0; w < n_win; w++) {
        int qs = cu_q ? cu_q[w] : 0, qe = cu_q ? cu_q[w + 1] : s->n_q;
        int k0 = cu_k ? cu_k[w] : 0, ke = cu_k ? cu_k[w + 1] : s->n_k;
        for (int h = 0; h < s->n_heads; h++)
            for (int i = qs; i < qe; i++) {
                double mx = -1e300, l = 0.0;
                for (int j = k0; j < ke; j++) {
                    int vis = (!mask || mask[j]) &&
                              (s->radius == 0 || abs((j - k0) - (i - qs)) <= s->radius);
                    sc[j] = -1e300;
                    if (!vis)
                        continue;
                    double d = 0.0;
                    for (int e = 0; e < D; e++)
                        d += (double)q[(size_t)i * s->ld_q + h * D + e] *
                             k[(size_t)j * s->ld_k + (h / per) * D + e];
                    sc[j] = d * s->scale;
                    mx = sc[j] > mx ? sc[j] : mx;
                }
                for (int j = k0; j < ke; j++)
                    l += sc[j] > -1e299 ? (sc[j] = exp(sc[j] - mx)) : (sc[j] = 0.0);
                for (int e = 0; e < D; e++) {
                    double o = 0.0;
                    for (int j = k0; j < ke; j++)
                        o += sc[j] * v[(size_t)j * s->ld_v + (h / per) * D + e];
                    o = l > 0 ? o / l : 0.0;
                    double err = fabs(out[(size_t)i * s->ld_out + h * D + e] - o);
                    worst = err > worst ? err : worst;
                }
            }
    }
    free(sc);
    return worst;
}

/* One general-attention case: random q / k / v, the reference, the double check. */
static double attn_bidir_case(fc_attn_bidir_shape s, const unsigned char *mask,
                              const int *cu_q, const int *cu_k, int n_win)
{
    float *q = malloc(sizeof(float) * (size_t)s.n_q * s.ld_q);
    float *k = malloc(sizeof(float) * (size_t)s.n_k * s.ld_k);
    float *v = malloc(sizeof(float) * (size_t)s.n_k * s.ld_v);
    float *o = calloc((size_t)s.n_q * s.ld_out, sizeof(float));
    fill(q, (size_t)s.n_q * s.ld_q, 0.0f, 1.5f);
    fill(k, (size_t)s.n_k * s.ld_k, 0.0f, 1.5f);
    fill(v, (size_t)s.n_k * s.ld_v, 0.0f, 2.0f);
    fc_attn_bidir_shape ran = s;
#if defined(FC_REF_RED) && FC_REF_RED == 3
    ran.radius = s.radius ? s.radius + 1 : 0;   /* red: radius one wider */
#endif
    fc_ref_attn_bidir(q, k, v, o, &ran, mask, cu_q, cu_k, n_win);
    double worst = attn_bidir_worst_error(q, k, v, o, &s, mask, cu_q, cu_k, n_win);
    free(q), free(k), free(v), free(o);
    return worst;
}

static void test_attn_bidir_general_matches_double(void)
{
    /* DiT: head dim 128, a key mask (pads), one window */
    unsigned char mask[300];
    for (int j = 0; j < 300; j++)
        mask[j] = (j % 7) != 3;
    fc_attn_bidir_shape dit = { 3, 3, 128, 150, 150, 3 * 128, 3 * 128, 3 * 128, 3 * 128, 0, 0,
                                0.08838834764f };
    double e1 = attn_bidir_case(dit, mask, NULL, NULL, 1);
    /* GQA 4 / 2, cross (37 queries over 53 cached keys) */
    fc_attn_bidir_shape cross = { 4, 2, 128, 37, 53, 4 * 128, 2 * 128 + 8, 2 * 128, 4 * 128, 0,
                                  0, 0.08838834764f };
    double e2 = attn_bidir_case(cross, NULL, NULL, NULL, 1);
    /* sliding radius 5 in two windows; window 2's queries all masked out -> 0 */
    const int cu[] = { 0, 40, 61 };
    unsigned char m2[61];
    for (int j = 0; j < 61; j++)
        m2[j] = j < 40;
    fc_attn_bidir_shape slide = { 2, 1, 128, 61, 61, 2 * 128, 128, 128, 2 * 128, 5, 40,
                                  0.08838834764f };
    double e3 = attn_bidir_case(slide, m2, cu, cu, 2);
    /* VAE mid: one head of 512 */
    fc_attn_bidir_shape vae = { 1, 1, 512, 70, 70, 512, 512, 512, 512, 0, 0, 0.04419417382f };
    double e4 = attn_bidir_case(vae, NULL, NULL, NULL, 1);
    printf("    attn_bidir: worst |ref - double| dit %.3g cross %.3g slide %.3g vae %.3g\n", e1,
           e2, e3, e4);
    ASSERT_TRUE(e1 < 1e-5 && e2 < 1e-5 && e3 < 1e-5 && e4 < 1e-5);
}

/* The general im2col: stride 1 pad 1, and the VAE downsample (stride 2, pad 0 top / left,
 * 1 bottom / right), each vs a direct conv; two row chunks == the whole grid. */
static void test_im2col_general(void)
{
    enum { C = 3, H = 8, W = 6, CO = 2 };
    const int K = C * 9;
    static float x[C * H * W], wt[CO * C * 9], col[H * W * C * 9], part[H * W * C * 9];
    fill(x, sizeof x / sizeof x[0], 0.0f, 1.0f);
    fill(wt, sizeof wt / sizeof wt[0], 0.0f, 1.0f);
    const int cfg[2][3] = { { 1, 1, 1 }, { 2, 0, 1 } };   /* stride, pad_t = pad_l, pad_b */
    double worst = 0.0;
    for (int ci = 0; ci < 2; ci++) {
        int st = cfg[ci][0], pt = cfg[ci][1], pb = cfg[ci][2];
        int ho_n = (H + pt + pb - 3) / st + 1, wo_n = (W + pt + pb - 3) / st + 1;
        int ran_pt = pt;
#if defined(FC_REF_RED) && FC_REF_RED == 4
        ran_pt = 1 - pt;   /* red: the other top pad */
#endif
        fc_ref_im2col_3x3(x, col, 1, C, H, W, C * H * W, H * W, W, 1, 0, st, ran_pt, pt, 0,
                          ho_n, wo_n);
        for (int ho = 0; ho < ho_n; ho++)
            for (int wo = 0; wo < wo_n; wo++)
                for (int co = 0; co < CO; co++) {
                    double direct = 0.0, via = 0.0;
                    for (int c = 0; c < C; c++)
                        for (int kh = 0; kh < 3; kh++)
                            for (int kw = 0; kw < 3; kw++) {
                                int h = st * ho - pt + kh, w = st * wo - pt + kw;
                                if (h >= 0 && h < H && w >= 0 && w < W)
                                    direct += (double)wt[(co * C + c) * 9 + kh * 3 + kw] *
                                              x[(c * H + h) * W + w];
                            }
                    for (int k = 0; k < K; k++)
                        via += (double)col[(size_t)(ho * wo_n + wo) * K + k] * wt[co * K + k];
                    worst = fabs(direct - via) > worst ? fabs(direct - via) : worst;
                }
        int split = ho_n / 2;
        fc_ref_im2col_3x3(x, part, 1, C, H, W, C * H * W, H * W, W, 1, 0, st, pt, pt, 0, split,
                          wo_n);
        fc_ref_im2col_3x3(x, part + (size_t)split * wo_n * K, 1, C, H, W, C * H * W, H * W, W,
                          1, 0, st, pt, pt, split, ho_n - split, wo_n);
        ASSERT_TRUE(memcmp(part, col, sizeof(float) * (size_t)ho_n * wo_n * K) == 0 ||
                    ran_pt != pt);
    }
    printf("    im2col general: worst |col x W - direct conv| %.3g\n", worst);
    ASSERT_TRUE(worst < 1e-12);
}

int main(void)
{
    printf("encoder references vs double math\n");
    RUN_TEST(layer_norm_matches_double);
    RUN_TEST(gelu_and_bias_period);
    RUN_TEST(attention_matches_double);
    RUN_TEST(im2col_is_the_conv);
    RUN_TEST(im2col_row_orders_agree);
    RUN_TEST(attn_bidir_general_matches_double);
    RUN_TEST(im2col_general);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
