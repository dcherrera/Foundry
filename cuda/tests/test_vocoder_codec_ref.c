/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_vocoder_codec_ref.c — the codec / speaker-encoder C references (cuda/fc_vocoder_ref_codec.c and the
 * SiLU / clamp activations) against plain double math (host only)
 *
 * RMSNorm (with small rows, where eps matters), NEOX RoPE at positions up to 400 (theta 10000, dim 64; the
 * inverse frequencies in float as a caller makes them), attention with a causal sliding-window bias (window 72,
 * 16 heads x 64, T 120) against double softmax attention; SiLU within 2 float ulps of double, clamp, row gather
 * (+ accumulate) and the channel affine exact.
 *
 * Red proof: build the references with -DFC_VOC_REF_RED=N: 1 (RMSNorm without eps), 2 (RoPE angle scaled),
 * 3 (attention weights in reversed key order); each must fail.
 * Build: make test-vocoder-codec-ref.
 */

#include "lib/test.h"
#include "cuda/fc_vocoder_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_rng = 0x2F6B1D53u;

static float rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;   /* [-1, 1) */
}

static int32_t float_ordinal(float f)
{
    int32_t i;
    memcpy(&i, &f, sizeof i);
    return i < 0 ? (int32_t)0x80000000 - i : i;
}

static void test_act_ref(void)
{
    int worst = 0;
    for (int i = 0; i <= 60000; i++) {
        float x = -30.0f + 60.0f * (float)i / 60000.0f, y;
        fc_ref_act(&x, &y, 1, FC_VA_SILU, 0.0f);
        float want = (float)((double)x / (1.0 + exp(-(double)x)));
        int u = abs(float_ordinal(y) - float_ordinal(want));
        worst = u > worst ? u : worst;
    }
    printf("    silu worst %d ulp\n", worst);
    ASSERT_TRUE(worst <= 2);
    float x[5] = { -3.0f, -1.0f, 0.25f, 1.0f, 7.0f }, y[5];
    fc_ref_act(x, y, 5, FC_VA_CLAMP, 1.0f);
    ASSERT_TRUE(y[0] == -1.0f && y[1] == -1.0f && y[2] == 0.25f && y[3] == 1.0f && y[4] == 1.0f);
}

static void test_rms_norm_ref(void)
{
    enum { R = 6, D = 512 };
    static float x[R * D], w[D], y[R * D];
    for (int i = 0; i < R * D; i++)
        x[i] = rnd() * (i < D ? 1e-3f : 2.0f);   /* row 0 small: eps (1e-5) matters */
    for (int i = 0; i < D; i++)
        w[i] = 1.0f + 0.5f * rnd();
    fc_ref_rms_norm(x, y, w, R, D, 1e-5f);
    double worst = 0;
    for (int r = 0; r < R; r++) {
        double ss = 0;
        for (int i = 0; i < D; i++)
            ss += (double)x[r * D + i] * x[r * D + i];
        double inv = 1.0 / sqrt(ss / D + 1e-5);
        for (int i = 0; i < D; i++) {
            double want = (double)w[i] * x[r * D + i] * inv;
            double e = fabs(y[r * D + i] - want) / (fabs(want) + 1e-30);
            worst = e > worst ? e : worst;
        }
    }
    printf("    rms_norm worst rel %.3g\n", worst);
    ASSERT_TRUE(worst < 1e-6);
    fc_ref_rms_norm(x, y, NULL, 1, D, 1e-5f);   /* no weight: x * inv */
    ASSERT_TRUE(y[0] != 0.0f);
}

static void test_rope_ref(void)
{
    enum { R = 400, H = 2, D = 64 };
    static float x[R * H * D], x0[R * H * D], inv[D / 2];
    for (int i = 0; i < D / 2; i++)
        inv[i] = 1.0f / powf(10000.0f, (float)(2 * i) / (float)D);
    for (int i = 0; i < R * H * D; i++)
        x0[i] = x[i] = rnd();
    fc_ref_rope_neox(x, inv, R, H, D, 0);
    double worst = 0;
    for (int r = 0; r < R; r++)
        for (int h = 0; h < H; h++)
            for (int i = 0; i < D / 2; i++) {
                double a = (double)(float)((float)r * inv[i]);
                const float *v0 = x0 + ((size_t)r * H + h) * D;
                const float *v = x + ((size_t)r * H + h) * D;
                double w1 = v0[i] * cos(a) - v0[i + D / 2] * sin(a), w2 = v0[i + D / 2] * cos(a) + v0[i] * sin(a);
                double e = fmax(fabs(v[i] - w1), fabs(v[i + D / 2] - w2));
                worst = e > worst ? e : worst;
            }
    printf("    rope worst abs %.3g\n", worst);
    ASSERT_TRUE(worst < 1e-6);
}

static void test_attn_ref(void)
{
    enum { T = 120, H = 16, D = 64, W = 72 };
    size_t ld = (size_t)H * D;
    float *q = malloc(sizeof(float) * T * ld), *k = malloc(sizeof(float) * T * ld), *v = malloc(sizeof(float) * T * ld);
    float *bias = malloc(sizeof(float) * H * T * T), *out = malloc(sizeof(float) * T * ld), sc[T];
    for (size_t i = 0; i < T * ld; i++) {
        q[i] = rnd();
        k[i] = rnd();
        v[i] = rnd();
    }
    for (int h = 0; h < H; h++)
        for (int i = 0; i < T; i++)
            for (int j = 0; j < T; j++)
                bias[((size_t)h * T + i) * T + j] = j <= i && j > i - W ? 0.0f : -1e30f;
    const float scale = 0.125f;
    fc_ref_attn_bias(q, k, v, bias, out, H, T, T, D, scale, sc);
    double worst = 0, p[T];
    for (int h = 0; h < H; h++)
        for (int i = 0; i < T; i++) {
            double mx = -1e300, sum = 0;
            for (int j = 0; j < T; j++) {
                double s = 0;
                for (int d = 0; d < D; d++)
                    s += (double)q[i * ld + h * D + d] * k[j * ld + h * D + d];
                p[j] = (j <= i && j > i - W) ? s * scale : -1e300;
                mx = p[j] > mx ? p[j] : mx;
            }
            for (int j = 0; j < T; j++)
                sum += (p[j] = p[j] > -1e299 ? exp(p[j] - mx) : 0.0);
            for (int d = 0; d < D; d++) {
                double o = 0;
                for (int j = 0; j < T; j++)
                    o += p[j] / sum * v[j * ld + h * D + d];
                double e = fabs(out[i * ld + h * D + d] - o);
                worst = e > worst ? e : worst;
            }
        }
    printf("    attn_bias (causal window %d) worst abs %.3g\n", W, worst);
    ASSERT_TRUE(worst < 2e-6);
    free(q); free(k); free(v); free(bias); free(out);
}

static void test_gather_affine_ref(void)
{
    const float table[4 * 3] = { 0, 1, 2, 10, 11, 12, 20, 21, 22, 30, 31, 32 };
    const int ids[3] = { 2, 0, 3 };
    float y[9], want[9] = { 20, 21, 22, 0, 1, 2, 30, 31, 32 };
    fc_ref_gather_rows(table, ids, y, 3, 3, 0);
    ASSERT_TRUE(memcmp(y, want, sizeof y) == 0);
    fc_ref_gather_rows(table, ids, y, 3, 3, 1);
    for (int i = 0; i < 9; i++)
        ASSERT_TRUE(y[i] == 2.0f * want[i]);
    const float x[2 * 2 * 3] = { 1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6 }, s[2] = { 2, -1 }, b[2] = { 0.5f, 1 };
    float ya[12];
    fc_ref_channel_affine(x, ya, s, b, 2, 2, 3);
    ASSERT_TRUE(ya[0] == 2.5f && ya[3] == -3.0f && ya[6] == -1.5f && ya[11] == 7.0f);
    fc_ref_channel_affine(x, ya, NULL, NULL, 2, 2, 3);
    ASSERT_TRUE(memcmp(ya, x, sizeof ya) == 0);
}

int main(void)
{
    printf("test_vocoder_codec_ref: C references vs double math\n");
    RUN_TEST(act_ref);
    RUN_TEST(rms_norm_ref);
    RUN_TEST(rope_ref);
    RUN_TEST(attn_ref);
    RUN_TEST(gather_affine_ref);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
