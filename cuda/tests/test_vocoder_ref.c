/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_vocoder_ref.c — the vocoder kernels' C references (cuda/fc_vocoder_ref*.c) against
 * plain double implementations of the PyTorch semantics they stand for (host only)
 *
 * The GPU test proves kernel == reference bit for bit; this one proves the reference is the
 * right math. Each double implementation is written the way the model code states it, not
 * the way the kernel orders it: conv_transpose1d as a scatter, Kokoro's SineGen literally
 * (per-sample rad with a random initial phase, 1/up linear downsample, cumsum, upsample),
 * CosyVoice's SineGen as a per-sample cumsum, torch.stft / torch.istft through a full
 * complex DFT and an explicit overlap-add, and ESPnet's rel_shift through its pad / view
 * trick. Bounds are relative to the size of the sums (float vs double).
 *
 * Red proof: build the references with -DFC_VOC_REF_RED=N (cuda/fc_vocoder_ref*.c): 1 (conv
 * transpose taps on the wrong side), 2 (relative position read one row off), 3 (iSTFT
 * envelope from |w| instead of w^2), 4 (Kokoro sinegen interpolating at j / up); each must
 * fail. Build: make test-vocoder-ref.
 */

#include "lib/test.h"
#include "cuda/fc_vocoder_ref.h"
#include "cuda_kernels/vocoder_math.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VR_PI 3.14159265358979323846 /* M_PI is not in strict C11 (glibc hides it) */

static uint32_t g_rng = 0x9E3779B9u;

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

/* Worst |got - want| / (abs_scale[i] + floor) over n. */
static double worst_rel(const float *got, const double *want, const double *scale, size_t n,
                        double floor_)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs((double)got[i] - want[i]) / ((scale ? scale[i] : fabs(want[i])) + floor_);
        if (e > worst || e != e)
            worst = e != e ? INFINITY : e;
    }
    return worst;
}

/* ---- conv1d / conv_transpose1d ---- */

static double conv_case(const fc_voc_conv1d_shape *s, int transpose)
{
    int cin_g = s->Cin / s->groups, cout_g = s->Cout / s->groups;
    size_t nx = (size_t)s->B * s->Cin * s->T_in, ny = (size_t)s->B * s->Cout * s->T_out;
    size_t nw = (size_t)(transpose ? s->Cin * cout_g : s->Cout * cin_g) * s->K;
    float *x = rnd_array(nx, 0.0f, 1.0f), *w = rnd_array(nw, 0.0f, 0.3f);
    float *bias = rnd_array((size_t)s->Cout, 0.0f, 0.5f), *res = rnd_array(ny, 0.0f, 1.0f);
    float *y = malloc(ny * sizeof(float));
    double *want = calloc(ny, sizeof(double)), *mag = calloc(ny, sizeof(double));
    for (int b = 0; b < s->B; b++)
        for (int g = 0; g < s->groups; g++)
            for (int ci = 0; ci < cin_g; ci++)
                for (int col = 0; col < cout_g; col++)
                    for (int k = 0; k < s->K; k++) {
                        int cig = g * cin_g + ci, co = g * cout_g + col;
                        double wv = transpose ? w[((size_t)cig * cout_g + col) * s->K + k]
                                              : w[((size_t)co * cin_g + ci) * s->K + k];
                        for (int i = 0; i < s->T_in; i++) {
                            int t;
                            if (transpose) {   /* scatter: input s lands at s*stride - pad + k*dil */
                                t = i * s->stride - s->pad_left + k * s->dilation;
                            } else {
                                int num = i + s->pad_left - k * s->dilation;
                                if (num % s->stride != 0)
                                    continue;
                                t = num / s->stride;
                            }
                            if (t < 0 || t >= s->T_out)
                                continue;
                            size_t idx = ((size_t)b * s->Cout + co) * s->T_out + t;
                            double xv = x[((size_t)b * s->Cin + cig) * s->T_in + i];
                            want[idx] += wv * xv;
                            mag[idx] += fabs(wv * xv);
                        }
                    }
    for (size_t i = 0; i < ny; i++) {
        int co = (int)((i / (size_t)s->T_out) % (size_t)s->Cout);
        want[i] += (double)bias[co] + (double)res[i];
        mag[i] += fabs((double)bias[co]) + fabs((double)res[i]);
    }
    if (transpose)
        fc_ref_conv_transpose1d(x, w, bias, res, y, s);
    else
        fc_ref_conv1d(x, w, bias, res, y, s);
    double e = worst_rel(y, want, mag, ny, 1e-30);
    free(x); free(w); free(bias); free(res); free(y); free(want); free(mag);
    return e;
}

static void test_conv1d_ref(void)
{
    /* B, Cin, Cout, T_in, T_out, K, stride, dil, groups, pad_left */
    const fc_voc_conv1d_shape cases[] = {
        { 1, 64, 48, 200, 200, 7, 1, 3, 1, 9 },       /* dilated resblock conv, same padding */
        { 2, 22, 32, 301, 50, 12, 6, 1, 1, 3 },       /* Kokoro noise conv, stride 6 */
        { 1, 32, 32, 90, 90, 31, 1, 1, 32, 15 },      /* depthwise FSMN memory */
        { 1, 16, 24, 40, 40, 3, 1, 1, 1, 2 },         /* causal k3 (pad left 2 only) */
    };
    double worst = 0.0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++)
        worst = fmax(worst, conv_case(&cases[i], 0));
    printf("  conv1d: worst %.3g of sum |w x|\n", worst);
    ASSERT_TRUE(worst <= 4e-6);
}

static void test_conv_transpose1d_ref(void)
{
    const fc_voc_conv1d_shape cases[] = {
        { 1, 64, 32, 30, 300, 20, 10, 1, 1, 5 },      /* Kokoro generator ups[0] */
        { 1, 32, 16, 50, 300, 12, 6, 1, 1, 3 },       /* ups[1] */
        { 1, 24, 24, 40, 80, 3, 2, 1, 24, 1 },        /* depthwise x2 upsample, output_padding 1 */
        { 2, 16, 8, 21, 105, 11, 5, 1, 1, 3 },        /* HiFT k11 s5 */
    };
    double worst = 0.0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++)
        worst = fmax(worst, conv_case(&cases[i], 1));
    printf("  conv_transpose1d: worst %.3g of sum |w x|\n", worst);
    ASSERT_TRUE(worst <= 4e-6);
}

/* ---- instance norm + AdaIN, snake, Mish, cfg ---- */

static void test_instance_norm_adain_ref(void)
{
    int B = 2, C = 24, T = 777;
    float *x = rnd_array((size_t)B * C * T, 2.0f, 3.0f), *y = malloc((size_t)B * C * T * 4);
    float *in_w = rnd_array((size_t)C, 1.0f, 0.2f), *in_b = rnd_array((size_t)C, 0.0f, 0.2f);
    float *style = rnd_array((size_t)B * 2 * C, 0.0f, 0.5f), *alpha = rnd_array((size_t)C, 1.0f, 0.5f);
    fc_ref_instance_norm_adain(x, y, B, C, T, in_w, in_b, style, 2 * C, 1e-5f,
                               FC_VOC_ACT_SNAKE, alpha, 0.0f);
    double worst = 0.0;
    for (int b = 0; b < B; b++)
        for (int c = 0; c < C; c++) {
            const float *xr = x + ((size_t)b * C + c) * T;
            double mean = 0.0, var = 0.0;
            for (int t = 0; t < T; t++) mean += xr[t];
            mean /= T;
            for (int t = 0; t < T; t++) var += (xr[t] - mean) * (xr[t] - mean);
            var /= T;
            double g = 1.0 + style[b * 2 * C + c], be = style[b * 2 * C + C + c], a = alpha[c];
            for (int t = 0; t < T; t++) {
                double tn = (xr[t] - mean) / sqrt(var + 1e-5) * in_w[c] + in_b[c];
                double v = g * tn + be;
                double want = v + sin(a * v) * sin(a * v) / a;
                double e = fabs(y[((size_t)b * C + c) * T + t] - want) / (fabs(want) + 1.0);
                worst = fmax(worst, e);
            }
        }
    printf("  instance_norm_adain + snake: worst %.3g\n", worst);
    ASSERT_TRUE(worst <= 2e-6);
    free(x); free(y); free(in_w); free(in_b); free(style); free(alpha);
}

static void test_snake_mish_cfg_ref(void)
{
    /* snake_beta on a time-major [T][C] view with ld > C, logscale */
    int C = 40, T = 300, ld = 48;
    float *x = rnd_array((size_t)T * ld, 0.0f, 4.0f), *y = malloc((size_t)T * ld * 4);
    float *al = rnd_array((size_t)C, 0.0f, 0.7f), *be = rnd_array((size_t)C, 0.0f, 0.7f);
    memcpy(y, x, (size_t)T * ld * 4);
    fc_snake_shape s = { 1, C, T, 0, 1, ld, 1, 1e-9f };
    fc_ref_snake(x, y, al, be, &s);
    double worst = 0.0;
    for (int t = 0; t < T; t++)
        for (int c = 0; c < ld; c++) {
            double xv = x[(size_t)t * ld + c], want = xv;
            if (c < C) {
                double a = exp(al[c]), b = exp(be[c]);
                want = xv + sin(a * xv) * sin(a * xv) / (b + 1e-9);
            }
            worst = fmax(worst, fabs(y[(size_t)t * ld + c] - want) / (fabs(want) + 1.0));
        }
    printf("  snake_beta: worst %.3g (padding columns untouched)\n", worst);
    ASSERT_TRUE(worst <= 1e-6);
    float m_in[5] = { -3.0f, -0.5f, 0.0f, 0.7f, 25.0f }, m_out[5];
    fc_ref_mish(m_in, m_out, 5);
    for (int i = 0; i < 5; i++)
        ASSERT_TRUE(fabs(m_out[i] - m_in[i] * tanh(log1p(exp(m_in[i])))) <= 1e-6);
    float c[2] = { 1.5f, -2.0f }, u[2] = { 0.5f, 1.0f }, o[2], xs[2] = { 1.0f, 1.0f };
    fc_ref_cfg_combine(c, u, o, NULL, 2, 0.7f, 0.0f, FC_CFG_LERP);
    ASSERT_TRUE(fabs(o[0] - (1.7 * 1.5 - 0.7 * 0.5)) < 1e-6 && fabs(o[1] - (1.7 * -2.0 - 0.7)) < 1e-6);
    fc_ref_cfg_combine(c, u, o, NULL, 2, 0.5f, 0.0f, FC_CFG_DELTA);
    ASSERT_TRUE(fabs(o[0] - 2.0) < 1e-6 && fabs(o[1] - (-3.5)) < 1e-6);
    fc_ref_cfg_combine(c, u, NULL, xs, 2, 0.5f, 0.1f, FC_CFG_DELTA);
    ASSERT_TRUE(fabs(xs[0] - 1.2) < 1e-6 && fabs(xs[1] - 0.65) < 1e-6);
    free(x); free(y); free(al); free(be);
}

/* ---- LSTM ---- */

static double sigm(double v) { return 1.0 / (1.0 + exp(-v)); }

static void test_lstm_ref(void)
{
    int T = 60, H = 256, G = 4 * H;
    float *gx = rnd_array((size_t)2 * G * T, 0.0f, 1.0f);
    float *w = rnd_array((size_t)2 * G * H, 0.0f, 0.06f), *bh = rnd_array((size_t)2 * G, 0.0f, 0.1f);
    float *y = malloc((size_t)2 * H * T * sizeof(float));
    fc_lstm_shape s = { T, H, 2, (long long)G * T, T, 1, T, 1, 0 };   /* gx, y channel-first */
    fc_ref_lstm_seq(gx, w, bh, y, &s);
    double *h = malloc((size_t)H * 8), *c = malloc((size_t)H * 8), *g = malloc((size_t)G * 8);
    double worst = 0.0;
    for (int d = 0; d < 2; d++) {
        memset(h, 0, (size_t)H * 8);
        memset(c, 0, (size_t)H * 8);
        for (int step = 0; step < T; step++) {
            int t = d ? T - 1 - step : step;
            for (int r = 0; r < G; r++) {
                double acc = gx[(size_t)d * G * T + (size_t)r * T + t] + bh[d * G + r];
                for (int k = 0; k < H; k++)
                    acc += (double)w[((size_t)d * G + r) * H + k] * h[k];
                g[r] = acc;
            }
            for (int j = 0; j < H; j++) {
                c[j] = sigm(g[H + j]) * c[j] + sigm(g[j]) * tanh(g[2 * H + j]);
                h[j] = sigm(g[3 * H + j]) * tanh(c[j]);
                worst = fmax(worst, fabs(y[(size_t)(d * H + j) * T + t] - h[j]));
            }
        }
    }
    printf("  lstm (H 256, T 60, both directions): worst |dh| %.3g\n", worst);
    ASSERT_TRUE(worst <= 2e-5);
    free(gx); free(w); free(bh); free(y); free(h); free(c); free(g);
}

/* ---- harmonic source ---- */

/* f0 frames: voiced 80-300 Hz with an unvoiced run (0 Hz) in the middle. */
static float *sinegen_f0(int L_f)
{
    float *f0 = malloc((size_t)L_f * sizeof(float));
    for (int i = 0; i < L_f; i++)
        f0[i] = i >= L_f / 3 && i < L_f / 3 + 3 ? 0.0f : 190.0f + 110.0f * rnd();
    return f0;
}

/* Linear interpolation at src (align_corners = false, clamped at 0), PyTorch's taps. */
static double interp_at(const double *a, int n, double src)
{
    if (src < 0.0)
        src = 0.0;
    int i0 = (int)src;
    double lam = src - i0;
    int i1 = i0 < n - 1 ? i0 + 1 : i0;
    return (1.0 - lam) * a[i0] + lam * a[i1];
}

/* out(j) from the harmonics' phases in turns: the shared tail of both SineGens. */
static double merge_sample(const double *turns, const float *phase0, const float *noise,
                           const float *mw, float f0v, long j, long L, const fc_sinegen_params *p)
{
    int uv = f0v > p->voiced_threshold;
    double acc = p->merge_b;
    for (int h = 0; h < p->n_harm; h++) {
        double s = sin(2.0 * VR_PI * (turns[h] + (phase0 ? phase0[h] : 0.0))) * p->sine_amp;
        double namp = uv ? p->noise_std : p->sine_amp / 3.0;
        acc += mw[h] * (s * uv + namp * noise[(size_t)h * L + j]);
    }
    return tanh(acc);
}

static void test_sinegen_kokoro_ref(void)
{
    fc_sinegen_params p = { 24, 300, 9, FC_SINEGEN_KOKORO, 24000.0f, 0.1f, 0.003f, 10.0f, 0.05f };
    long L = (long)p.L_f * p.up;
    float *f0 = sinegen_f0(p.L_f), *noise = rnd_array((size_t)p.n_harm * L, 0.0f, 1.0f);
    float *mw = rnd_array((size_t)p.n_harm, 0.0f, 0.5f), *out = malloc((size_t)L * 4);
    fc_ref_sinegen(f0, NULL, noise, mw, out, &p);
    /* Kokoro's _f02sine literally: per-sample rad, a random initial phase on sample 0,
     * linear downsample by 1/up, cumsum, times up, linear upsample. */
    double *rad = malloc((size_t)L * 8), *down = malloc((size_t)p.L_f * 8);
    double *phase = malloc((size_t)p.n_harm * L * 8), turns[16];
    for (int h = 0; h < p.n_harm; h++) {
        for (long j = 0; j < L; j++) {
            double v = (double)f0[j / p.up] * (h + 1) / p.sr;
            rad[j] = v - floor(v);
        }
        if (h > 0)
            rad[0] += 0.5 + 0.5 * rnd();   /* rand_ini: must not matter */
        double cum = 0.0;
        for (int i = 0; i < p.L_f; i++) {
            cum += interp_at(rad, (int)L, (i + 0.5) * p.up - 0.5);
            down[i] = cum * p.up;
        }
        for (long j = 0; j < L; j++)
            phase[(size_t)h * L + j] = interp_at(down, p.L_f, (j + 0.5) / p.up - 0.5);
    }
    double worst = 0.0;
    for (long j = 0; j < L; j++) {
        for (int h = 0; h < p.n_harm; h++)
            turns[h] = phase[(size_t)h * L + j];
        double want = merge_sample(turns, NULL, noise, mw, f0[j / p.up], j, L, &p);
        worst = fmax(worst, fabs(out[j] - want));
    }
    printf("  sinegen kokoro (%ld samples): worst %.3g\n", L, worst);
    ASSERT_TRUE(worst <= 2e-6);
    free(f0); free(noise); free(mw); free(out); free(rad); free(down); free(phase);
}

static void test_sinegen_hift_ref(void)
{
    fc_sinegen_params p = { 30, 480, 9, FC_SINEGEN_HIFT, 24000.0f, 0.1f, 0.003f, 10.0f, -0.02f };
    long L = (long)p.L_f * p.up;
    float *f0 = sinegen_f0(p.L_f), *noise = rnd_array((size_t)p.n_harm * L, 0.0f, 1.0f);
    float *mw = rnd_array((size_t)p.n_harm, 0.0f, 0.5f), *out = malloc((size_t)L * 4);
    float *ph0 = rnd_array((size_t)p.n_harm, 0.0f, 0.5f);   /* turns in [-0.5, 0.5) */
    ph0[0] = 0.0f;
    fc_ref_sinegen(f0, ph0, noise, mw, out, &p);
    double cum[16] = { 0 }, turns[16], worst = 0.0;
    for (long j = 0; j < L; j++) {   /* CosyVoice: 2 pi (cumsum(f0 (h+1) / sr) % 1) */
        for (int h = 0; h < p.n_harm; h++) {
            cum[h] += (double)f0[j / p.up] * (h + 1) / p.sr;
            turns[h] = cum[h] - floor(cum[h]);
        }
        double want = merge_sample(turns, ph0, noise, mw, f0[j / p.up], j, L, &p);
        worst = fmax(worst, fabs(out[j] - want));
    }
    printf("  sinegen hift (%ld samples): worst %.3g\n", L, worst);
    ASSERT_TRUE(worst <= 2e-6);
    free(f0); free(noise); free(mw); free(out); free(ph0);
}

/* ---- STFT / iSTFT ---- */

static double stft_case(int n, int hop, int L, double *phase_worst)
{
    int nb = n / 2 + 1, F = L / hop + 1, pad = n / 2;
    float *x = rnd_array((size_t)L, 0.0f, 1.0f), *w = malloc((size_t)n * 4);
    float *ri = malloc((size_t)2 * nb * F * 4), *mp = malloc((size_t)2 * nb * F * 4);
    fc_ref_hann_periodic(w, n);
    fc_stft_shape s = { 1, L, n, hop, FC_STFT_RE_IM };
    fc_ref_stft_small(x, w, ri, &s);
    s.out_mode = FC_STFT_MAG_PHASE;
    fc_ref_stft_small(x, w, mp, &s);
    double worst = 0.0;
    *phase_worst = 0.0;
    for (int f = 0; f < F; f++)
        for (int k = 0; k < nb; k++) {
            double re = 0.0, im = 0.0, mag_sum = 0.0;
            for (int i = 0; i < n; i++) {
                int q = f * hop + i - pad;
                q = q < 0 ? -q : q >= L ? 2 * (L - 1) - q : q;   /* reflect */
                double wx = (0.5 - 0.5 * cos(2.0 * VR_PI * i / n)) * x[q];
                re += wx * cos(2.0 * VR_PI * k * i / n);
                im -= wx * sin(2.0 * VR_PI * k * i / n);
                mag_sum += fabs(wx);
            }
            worst = fmax(worst, fabs(ri[(size_t)k * F + f] - re) / (mag_sum + 1e-30));
            worst = fmax(worst, fabs(ri[(size_t)(nb + k) * F + f] - im) / (mag_sum + 1e-30));
            double mag = hypot(re, im);
            worst = fmax(worst, fabs(mp[(size_t)k * F + f] - mag) / (mag_sum + 1e-30));
            if (mag > 1e-2 * mag_sum) {
                double d = fabs(mp[(size_t)(nb + k) * F + f] - atan2(im, re));
                *phase_worst = fmax(*phase_worst, fmin(d, 2.0 * VR_PI - d));
            }
        }
    free(x); free(w); free(ri); free(mp);
    return worst;
}

static void test_stft_ref(void)
{
    double pw1, pw2;
    double w1 = stft_case(20, 5, 600, &pw1), w2 = stft_case(16, 4, 480, &pw2);
    float w[20];
    fc_ref_hann_periodic(w, 20);
    double hw = 0.0;
    for (int i = 0; i < 20; i++)
        hw = fmax(hw, fabs(w[i] - (0.5 - 0.5 * cos(2.0 * VR_PI * i / 20))));
    printf("  stft: worst %.3g / %.3g of sum |w x|, phase %.3g / %.3g rad, hann %.3g\n", w1, w2,
           pw1, pw2, hw);
    ASSERT_TRUE(w1 <= 1e-7 && w2 <= 1e-7 && pw1 <= 1e-5 && pw2 <= 1e-5 && hw <= 6e-8);
    ASSERT_TRUE(w[0] == 0.0f && w[10] == 1.0f && w[5] == 0.5f);
}

static double istft_case(int n, int hop, int F, float mag_max, float clamp)
{
    int nb = n / 2 + 1, pad = n / 2, L = hop * (F - 1), Lp = hop * (F - 1) + n;
    float *x = rnd_array((size_t)2 * nb * F, 0.0f, 2.0f), *w = malloc((size_t)n * 4);
    float *out = malloc((size_t)L * 4);
    fc_ref_hann_periodic(w, n);
    fc_istft_shape s = { 1, F, n, hop, mag_max, clamp };
    fc_ref_istft_small(x, w, out, &s);
    double *ybuf = calloc((size_t)Lp, 8), *env = calloc((size_t)Lp, 8);
    for (int f = 0; f < F; f++) {
        double re[64], im[64];
        for (int k = 0; k < nb; k++) {
            double m = fmin(exp(x[(size_t)k * F + f]), (double)mag_max);
            double ph = sin(x[(size_t)(nb + k) * F + f]);
            re[k] = m * cos(ph);
            im[k] = (k == 0 || k == n / 2) ? 0.0 : m * sin(ph);   /* irfft drops these */
        }
        for (int k = nb; k < n; k++) {   /* Hermitian half */
            re[k] = re[n - k];
            im[k] = -im[n - k];
        }
        for (int i = 0; i < n; i++) {
            double acc = 0.0;
            for (int k = 0; k < n; k++)
                acc += re[k] * cos(2.0 * VR_PI * k * i / n) - im[k] * sin(2.0 * VR_PI * k * i / n);
            double wv = 0.5 - 0.5 * cos(2.0 * VR_PI * i / n);
            ybuf[f * hop + i] += acc / n * wv;
            env[f * hop + i] += wv * wv;
        }
    }
    double worst = 0.0;
    for (int t = 0; t < L; t++) {
        double want = ybuf[t + pad] / env[t + pad];
        if (clamp > 0.0f)
            want = fmax(-clamp, fmin(clamp, want));
        worst = fmax(worst, fabs(out[t] - want) / (fabs(want) + 1.0));
    }
    free(x); free(w); free(out); free(ybuf); free(env);
    return worst;
}

static void test_istft_ref(void)
{
    double w1 = istft_case(20, 5, 160, INFINITY, 0.0f);   /* Kokoro */
    double w2 = istft_case(16, 4, 200, 100.0f, 0.99f);    /* HiFT: clip + clamp */
    printf("  istft: worst %.3g (kokoro) / %.3g (hift)\n", w1, w2);
    ASSERT_TRUE(w1 <= 1e-6 && w2 <= 1e-6);
}

/* ---- relative-position attention ---- */

static void test_attn_relpos_ref(void)
{
    int T = 37, H = 2, D = 64, ld = H * D, P = 2 * T - 1;
    float *q = rnd_array((size_t)T * ld, 0.0f, 1.0f), *k = rnd_array((size_t)T * ld, 0.0f, 1.0f);
    float *v = rnd_array((size_t)T * ld, 0.0f, 1.0f), *p = rnd_array((size_t)P * ld, 0.0f, 1.0f);
    float *bu = rnd_array((size_t)ld, 0.0f, 0.3f), *bv = rnd_array((size_t)ld, 0.0f, 0.3f);
    float *out = malloc((size_t)T * ld * 4);
    fc_attn_relpos_shape s = { T, H, ld, ld, ld, 0.125f };
    fc_ref_attn_relpos(q, k, v, p, bu, bv, out, &s);
    double *raw = malloc((size_t)T * P * 8), *padded = malloc((size_t)T * (P + 1) * 8);
    double *sc = malloc((size_t)T * 8), worst = 0.0;
    for (int h = 0; h < H; h++) {
        for (int i = 0; i < T; i++)
            for (int m = 0; m < P; m++) {
                double acc = 0.0;
                for (int d = 0; d < D; d++)
                    acc += ((double)q[i * ld + h * D + d] + bv[h * D + d]) * p[m * ld + h * D + d];
                raw[(size_t)i * P + m] = acc;
            }
        /* ESPnet rel_shift: cat a zero column, view [P+1][T], drop row 0, view [T][P], keep
         * the first T columns. */
        for (int i = 0; i < T; i++) {
            padded[(size_t)i * (P + 1)] = 0.0;
            memcpy(padded + (size_t)i * (P + 1) + 1, raw + (size_t)i * P, (size_t)P * 8);
        }
        const double *shifted = padded + T;   /* row 0 of the [P+1][T] view dropped */
        for (int i = 0; i < T; i++) {
            double mx = -INFINITY, l = 0.0;
            for (int j = 0; j < T; j++) {
                double ac = 0.0;
                for (int d = 0; d < D; d++)
                    ac += ((double)q[i * ld + h * D + d] + bu[h * D + d]) * k[j * ld + h * D + d];
                sc[j] = (ac + shifted[(size_t)i * P + j]) * 0.125;
                mx = fmax(mx, sc[j]);
            }
            for (int j = 0; j < T; j++)
                l += exp(sc[j] - mx);
            for (int d = 0; d < D; d++) {
                double o = 0.0;
                for (int j = 0; j < T; j++)
                    o += exp(sc[j] - mx) / l * v[j * ld + h * D + d];
                worst = fmax(worst, fabs(out[i * ld + h * D + d] - o));
            }
        }
    }
    printf("  attn_relpos (ESPnet rel_shift): worst %.3g\n", worst);
    ASSERT_TRUE(worst <= 1e-5);
    free(q); free(k); free(v); free(p); free(bu); free(bv); free(out);
    free(raw); free(padded); free(sc);
}

int main(void)
{
    printf("vocoder references vs double math\n");
    RUN_TEST(conv1d_ref);
    RUN_TEST(conv_transpose1d_ref);
    RUN_TEST(instance_norm_adain_ref);
    RUN_TEST(snake_mish_cfg_ref);
    RUN_TEST(lstm_ref);
    RUN_TEST(sinegen_kokoro_ref);
    RUN_TEST(sinegen_hift_ref);
    RUN_TEST(stft_ref);
    RUN_TEST(istft_ref);
    RUN_TEST(attn_relpos_ref);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
