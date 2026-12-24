/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_vocoder_aux_ref.c — the vocoder table's remaining C references (cuda/fc_vocoder_ref_aux.c,
 * fc_ref_instance_norm_gb) against plain double math and hand-checked cases (host only)
 *
 * Activations within 1 float ulp of libm's double result (exp on [-80, 80], sin on [-100,
 * 100], the rest on [-30, 30]); axpbz, channel-first LayerNorm (PyTorch LayerNorm over C,
 * biased variance) and instance norm with given gamma / beta within float rounding of the
 * double formula; transpose, ReflectionPad1d and nearest upsampling against hand-written
 * outputs; a reverse-only LSTM equal to the reverse half of a bidirectional one.
 *
 * Red proof: build the references with -DFC_VOC_REF_RED=N: 5 (LayerNorm with the unbiased
 * variance), 6 (symmetric padding, edge repeated); each must fail.
 * Build: make test-vocoder-aux-ref.
 */

#include "lib/test.h"
#include "cuda/fc_vocoder_ref.h"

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
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;   /* [-1, 1) */
}

static int32_t float_ordinal(float f)
{
    int32_t i;
    memcpy(&i, &f, sizeof i);
    return i < 0 ? (int32_t)0x80000000 - i : i;
}

static double act_double(double x, int act, double param)
{
    switch (act) {
    case FC_VA_LEAKY_RELU: return x > 0.0 ? x : x * param;
    case FC_VA_RELU: return x > 0.0 ? x : 0.0;
    case FC_VA_TANH: return tanh(x);
    case FC_VA_SIGMOID: return 1.0 / (1.0 + exp(-x));
    case FC_VA_MISH: return x * tanh(log1p(exp(x)));
    case FC_VA_GELU_ERF: return 0.5 * x * erfc(-x / sqrt(2.0));   /* 1 + erf cancels */
    case FC_VA_GELU_TANH:
        return 0.5 * x * (1.0 + tanh(0.79788456080286535588 * (x + 0.044715 * x * x * x)));
    case FC_VA_EXP: return exp(x);
    case FC_VA_SIN: return sin(x);
    default: return x;
    }
}

static int worst_act_ulps(int act, float lo, float hi)
{
    int worst = 0;
    for (float x = lo; x <= hi; x += (hi - lo) / 20011.0f) {
        int d = abs(float_ordinal(fc_ref_act1(x, act, 0.2f)) -
                    float_ordinal((float)act_double((double)x, act, (double)0.2f)));
        if (d > worst)
            worst = d;
    }
    return worst;
}

static void test_act_ref(void)
{
    static const char *names[] = { "none", "leaky", "relu", "tanh", "sigmoid", "mish",
                                   "gelu_erf", "gelu_tanh", "exp", "sin" };
    for (int a = FC_VA_NONE; a <= FC_VA_SIN; a++) {
        float lo = a == FC_VA_EXP ? -80.0f : a == FC_VA_SIN ? -100.0f : -30.0f;
        /* GELU-tanh's 1 + tanh cancels in libm below about -3; its own test covers that. */
        if (a == FC_VA_GELU_TANH)
            lo = -3.0f;
        int w = worst_act_ulps(a, lo, -lo);
        printf("  act %-9s worst %d ulp\n", names[a], w);
        ASSERT_TRUE(w <= 1);
    }
    float x[4] = { -2.0f, 0.5f, 3.0f, -0.0f }, y[4];
    fc_ref_act(x, y, 4, FC_VA_LEAKY_RELU, 0.1f);
    ASSERT_TRUE(y[0] == -0.2f && y[1] == 0.5f && y[2] == 3.0f);
}

static void test_axpbz_ref(void)
{
    enum { N = 4096 };
    float x[N], z[N], y[N], y2[N];
    for (int i = 0; i < N; i++) {
        x[i] = 4.0f * rnd();
        z[i] = 4.0f * rnd();
    }
    fc_ref_axpbz(x, z, y, N, 1.5f, -0.75f);
    fc_ref_axpbz(x, NULL, y2, N, 2.0f, 1.0f);
    double worst = 0.0;
    for (int i = 0; i < N; i++) {
        double want = 1.5 * x[i] - 0.75 * z[i], scale = fabs(1.5 * x[i]) + fabs(0.75 * z[i]);
        double e = fabs(y[i] - want) / (scale + 1e-30);
        if (e > worst)
            worst = e;
        ASSERT_TRUE(y2[i] == 2.0f * x[i] + 1.0f);
    }
    fc_ref_axpbz(NULL, NULL, y2, N, 0.0f, -0.5f);
    ASSERT_TRUE(y2[0] == -0.5f && y2[N - 1] == -0.5f);
    printf("  axpbz worst %.3g (relative to |a x| + |b z|)\n", worst);
    ASSERT_TRUE(worst < 1.5e-7);
}

/* Double LayerNorm over C of each (b, t) column, and instance norm over T of each row. */
static void norm_double(const float *x, const float *g, const float *b, double *out, int B,
                        int C, int T, int over_c, int ld)
{
    int n = over_c ? C : T, lines = over_c ? B * T : B * C;
    for (int l = 0; l < lines; l++) {
        int bb = over_c ? l / T : l / C, c0 = over_c ? 0 : l % C, t0 = over_c ? l % T : 0;
        double s = 0.0, q = 0.0;
        for (int i = 0; i < n; i++)
            s += x[((size_t)bb * C + (over_c ? i : c0)) * T + (over_c ? t0 : i)];
        double mean = s / n;
        for (int i = 0; i < n; i++) {
            double d = x[((size_t)bb * C + (over_c ? i : c0)) * T + (over_c ? t0 : i)] - mean;
            q += d * d;
        }
        double inv = 1.0 / sqrt(q / n + 1e-5);
        for (int i = 0; i < n; i++) {
            int c = over_c ? i : c0, t = over_c ? t0 : i;
            size_t k = ((size_t)bb * C + c) * T + t;
            double gg = over_c ? g[c] : g[(size_t)bb * ld + c];
            double be = over_c ? b[c] : b[(size_t)bb * ld + c];
            out[k] = gg * (x[k] - mean) * inv + be;
        }
    }
}

static double worst_abs(const float *got, const double *want, size_t n)
{
    double w = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs(got[i] - want[i]);
        if (e > w || e != e)
            w = e != e ? INFINITY : e;
    }
    return w;
}

static void test_norms_ref(void)
{
    enum { B = 2, C = 96, T = 300 };
    size_t n = (size_t)B * C * T;
    float *x = malloc(n * 4), *y = malloc(n * 4), g[B * C], be[B * C];
    double *want = malloc(n * 8);
    for (size_t i = 0; i < n; i++)
        x[i] = 0.3f + 2.0f * rnd() + (float)(i % 7) * 0.1f;
    for (int i = 0; i < B * C; i++) {
        g[i] = 1.0f + 0.5f * rnd();
        be[i] = 0.5f * rnd();
    }
    fc_ref_layer_norm_cf(x, y, g, be, B, C, T, 1e-5f);
    norm_double(x, g, be, want, B, C, T, 1, 0);
    double wl = worst_abs(y, want, n);
    fc_ref_instance_norm_gb(x, y, B, C, T, g, be, C, 1e-5f);
    norm_double(x, g, be, want, B, C, T, 0, C);
    double wi = worst_abs(y, want, n);
    printf("  layer_norm_cf worst %.3g, instance_norm_gb worst %.3g (absolute, unit-scale)\n",
           wl, wi);
    ASSERT_TRUE(wl < 5e-6 && wi < 5e-6);
    free(x); free(y); free(want);
}

static void test_layout_ref(void)
{
    float x[10] = { 0, 1, 2, 3, 4, 10, 11, 12, 13, 14 }, y[24];
    /* ReflectionPad1d((2, 3)) of [0 1 2 3 4] = [2 1 0 1 2 3 4 3 2 1] */
    static const float pad_want[20] = { 2, 1, 0, 1, 2, 3, 4, 3, 2, 1,
                                        12, 11, 10, 11, 12, 13, 14, 13, 12, 11 };
    fc_ref_pad_reflect(x, y, 2, 5, 2, 3);
    ASSERT_TRUE(memcmp(y, pad_want, sizeof pad_want) == 0);
    /* [2][5] -> [5][2] */
    static const float tr_want[10] = { 0, 10, 1, 11, 2, 12, 3, 13, 4, 14 };
    fc_ref_transpose(x, y, 1, 2, 5);
    ASSERT_TRUE(memcmp(y, tr_want, sizeof tr_want) == 0);
    /* nearest x2 of [0 1 2] (rows of 3 from the first 6 values) */
    static const float up_want[12] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 10, 10 };
    fc_ref_upsample_nearest(x, y, 2, 3, 2);
    ASSERT_TRUE(memcmp(y, up_want, sizeof up_want) == 0);
}

/* A reverse-only run (ndir 1, reverse 1) must equal direction 1 of a bidirectional run. */
static void test_lstm_reverse_ref(void)
{
    enum { T = 40, H = 32, G = 4 * H };
    float *gx = malloc(2 * G * T * 4), *w = malloc(2 * G * H * 4), *b = malloc(2 * G * 4);
    float *y2 = malloc(2 * H * T * 4), *y1 = malloc(H * T * 4);
    for (int i = 0; i < 2 * G * T; i++)
        gx[i] = rnd();
    for (int i = 0; i < 2 * G * H; i++)
        w[i] = 0.2f * rnd();
    for (int i = 0; i < 2 * G; i++)
        b[i] = 0.1f * rnd();
    fc_lstm_shape bi = { T, H, 2, (long long)G * T, T, 1, T, 1, 0 };
    fc_lstm_shape rev = { T, H, 1, 0, T, 1, T, 1, 1 };
    fc_ref_lstm_seq(gx, w, b, y2, &bi);
    fc_ref_lstm_seq(gx + G * T, w + G * H, b + G, y1, &rev);
    ASSERT_TRUE(memcmp(y1, y2 + H * T, (size_t)H * T * 4) == 0);
    rev.reverse = 0;
    fc_ref_lstm_seq(gx + G * T, w + G * H, b + G, y1, &rev);
    ASSERT_TRUE(memcmp(y1, y2 + H * T, (size_t)H * T * 4) != 0);
    free(gx); free(w); free(b); free(y2); free(y1);
}

int main(void)
{
    printf("vocoder aux references vs double math\n");
    RUN_TEST(act_ref);
    RUN_TEST(axpbz_ref);
    RUN_TEST(norms_ref);
    RUN_TEST(layout_ref);
    RUN_TEST(lstm_reverse_ref);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
