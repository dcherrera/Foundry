/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_vocoder_ref_seq.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the vocoder's sequence and transform kernels:
 * LSTM, harmonic source, small STFT / iSTFT and relative-position attention, bit for bit
 * (fc_vocoder_ref.h)
 *
 * Each loop walks its kernel's order: the LSTM's lane partials and shuffle tree, the
 * sinegen's frame scan, the DFT's tap order, the overlap-add's frame order and the
 * attention's key order with the same online softmax.
 */
#if defined(__FAST_MATH__)
#error "fc_vocoder_ref_seq.c needs -fno-fast-math (the kernels round every operation IEEE)"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#ifndef FC_VOC_REF_RED
#define FC_VOC_REF_RED 0   /* red mutations for cuda/tests/test_vocoder_ref.c */
#endif

#include "cuda/fc_vocoder_ref.h"
#include "cuda_kernels/vocoder_math.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FC_REF_AR_HEAD_DIM 64   /* vocoder_attn_relpos.cuh FC_AR_HEAD_DIM */
#define FC_REF_SG_FRAC_BITS 40  /* vocoder_sinegen.cuh FC_SG_FRAC_BITS */
#define FC_REF_ISTFT_MAX_BINS 33   /* n_fft <= 64, even (vocoder_stft.cuh) */

/* ---- LSTM ---- */

/* One gate row's dot with h: 32 lane partials, then the shfl-down tree into lane 0. */
static float lstm_row_dot(const float *wr, const float *h, int H)
{
    float p[32];
    for (int l = 0; l < 32; l++) {
        float acc = 0.0f;
        for (int i = l; i < H; i += 32)
            acc = fmaf(wr[i], h[i], acc);
        p[l] = acc;
    }
    for (int off = 16; off > 0; off >>= 1)
        for (int l = 0; l < off; l++)
            p[l] = p[l] + p[l + off];
    return p[0];
}

void fc_ref_lstm_seq(const float *gx, const float *w_hh, const float *b_hh, float *y,
                     const fc_lstm_shape *s)
{
    int H = s->H, G = 4 * s->H;
    float *h = calloc((size_t)H, sizeof(float)), *c = calloc((size_t)H, sizeof(float));
    float *gates = malloc((size_t)G * sizeof(float));
    for (int d = 0; d < s->ndir; d++) {
        const float *w = w_hh + (size_t)d * G * H;
        const float *bh = b_hh ? b_hh + (size_t)d * G : NULL;
        memset(h, 0, (size_t)H * sizeof(float));
        memset(c, 0, (size_t)H * sizeof(float));
        for (int step = 0; step < s->T; step++) {
            int t = d == 0 && !s->reverse ? step : s->T - 1 - step;
            for (int r = 0; r < G; r++) {
                float pre = lstm_row_dot(w + (size_t)r * H, h, H);
                if (bh)
                    pre = pre + bh[r];
                gates[r] = pre + gx[d * s->gx_ds + r * s->gx_rs + t * s->gx_ts];
            }
            for (int j = 0; j < H; j++) {
                float ig = fc_vm_sigmoidf(gates[j]), fg = fc_vm_sigmoidf(gates[H + j]);
                float gg = fc_vm_tanhf(gates[2 * H + j]), og = fc_vm_sigmoidf(gates[3 * H + j]);
                c[j] = fmaf(fg, c[j], ig * gg);
                h[j] = og * fc_vm_tanhf(c[j]);
                y[(size_t)(d * H + j) * s->y_rs + (size_t)t * s->y_ts] = h[j];
            }
        }
    }
    free(h); free(c); free(gates);
}

/* ---- Harmonic source ---- */

/* Kokoro: per-harmonic frame cumsum of frac((h+1) f0 / sr), C[h][i]. */
static void sinegen_kokoro_scan(const float *f0, double *cum, const fc_sinegen_params *p)
{
    for (int h = 0; h < p->n_harm; h++) {
        double acc = 0.0;
        for (int i = 0; i < p->L_f; i++) {
            double v = (double)f0[i] * (double)(h + 1) / (double)p->sr;
            acc = acc + (v - floor(v));
            cum[(size_t)h * p->L_f + i] = acc;
        }
    }
}

/* HiFT: fixed-point increments and the inclusive sample count before each frame. */
static void sinegen_hift_scan(const float *f0, uint64_t *inc, uint64_t *base,
                              const fc_sinegen_params *p)
{
    uint64_t acc = 0;
    for (int i = 0; i < p->L_f; i++) {
        double v = (double)f0[i] / (double)p->sr;
        inc[i] = v > 0.0 ? (uint64_t)floor(v * 1099511627776.0 + 0.5) : 0;   /* 2^40 */
        base[i] = acc;
        acc = acc + (uint64_t)p->up * inc[i];
    }
}

/* Phase of harmonic h at sample j, in turns. */
static double sinegen_phase(int h, long j, const double *cum, const uint64_t *inc,
                            const uint64_t *base, const fc_sinegen_params *p)
{
    int i = (int)(j / p->up);
    if (p->mode == FC_SINEGEN_HIFT) {
        uint64_t sum = base[i] + (uint64_t)(j - (long)i * p->up + 1) * inc[i];
        uint64_t mask = ((uint64_t)1 << FC_REF_SG_FRAC_BITS) - 1;
        return (double)(((uint64_t)(h + 1) * sum) & mask) / 1099511627776.0;
    }
#if FC_VOC_REF_RED == 4
    double src = (double)j / (double)p->up;
#else
    double src = ((double)j + 0.5) / (double)p->up - 0.5;
#endif
    if (src < 0.0)
        src = 0.0;
    int i0 = (int)floor(src);
    if (i0 > p->L_f - 1)
        i0 = p->L_f - 1;
    double lam = src - (double)i0;
    int i1 = i0 + 1 < p->L_f ? i0 + 1 : p->L_f - 1;
    const double *ch = cum + (size_t)h * p->L_f;
    return (double)p->up * ((1.0 - lam) * ch[i0] + lam * ch[i1]);
}

void fc_ref_sinegen(const float *f0, const float *phase0, const float *noise,
                    const float *merge_w, float *out, const fc_sinegen_params *p)
{
    long L = (long)p->L_f * p->up;
    double *cum = malloc((size_t)p->n_harm * p->L_f * sizeof(double));
    uint64_t *inc = malloc((size_t)p->L_f * sizeof(uint64_t));
    uint64_t *base = malloc((size_t)p->L_f * sizeof(uint64_t));
    if (p->mode == FC_SINEGEN_HIFT)
        sinegen_hift_scan(f0, inc, base, p);
    else
        sinegen_kokoro_scan(f0, cum, p);
    float namp_unvoiced = p->sine_amp / 3.0f;
    for (long j = 0; j < L; j++) {
        float fv = f0[j / p->up];
        float uv = fv > p->voiced_threshold ? 1.0f : 0.0f;
        float namp = fv > p->voiced_threshold ? p->noise_std : namp_unvoiced;
        float acc = 0.0f;
        for (int h = 0; h < p->n_harm; h++) {
            double turns = sinegen_phase(h, j, cum, inc, base, p);
            if (phase0)
                turns = turns + (double)phase0[h];
            double sd, cd;
            fc_vm_sincos_turns(turns, &sd, &cd);
            float v = ((float)sd * p->sine_amp) * uv;
            if (noise)
                v = v + namp * noise[(size_t)h * L + j];
            acc = fmaf(merge_w[h], v, acc);
        }
        out[j] = fc_vm_tanhf(acc + p->merge_b);
    }
    free(cum); free(inc); free(base);
}

/* ---- STFT / iSTFT ---- */

void fc_ref_hann_periodic(float *w, int n)
{
    for (int i = 0; i < n; i++) {
        double c, s;
        fc_vm_twiddle(i, n, &c, &s);
        w[i] = (float)fma(-0.5, c, 0.5);
    }
}

void fc_ref_stft_small(const float *x, const float *window, float *out, const fc_stft_shape *s)
{
    int n = s->n_fft, nb = n / 2 + 1, F = s->L / s->hop + 1, pad = n / 2;
    for (int b = 0; b < s->B; b++) {
        const float *xb = x + (size_t)b * s->L;
        float *ob = out + (size_t)b * 2 * nb * F;
        for (int k = 0; k < nb; k++)
            for (int f = 0; f < F; f++) {
                double re = 0.0, im = 0.0;
                for (int nn = 0; nn < n; nn++) {
                    int q = f * s->hop + nn - pad;
                    q = q < 0 ? -q : q >= s->L ? 2 * (s->L - 1) - q : q;
                    double wx = (double)window[nn] * (double)xb[q];
                    double c, sn;
                    fc_vm_twiddle(k * nn, n, &c, &sn);
                    re = fma(wx, c, re);
                    if (k != 0 && 2 * k != n)
                        im = fma(wx, -sn, im);
                }
                float a, bv;
                if (s->out_mode == FC_STFT_MAG_PHASE) {
                    a = (float)sqrt(fma(re, re, im * im));
                    bv = (float)fc_vm_atan2(im, re);
                } else {
                    a = (float)re;
                    bv = (float)im;
                }
                ob[(size_t)k * F + f] = a;
                ob[(size_t)(nb + k) * F + f] = bv;
            }
    }
}

/* Windowed irfft of frame f of batch b into yw[n] (double). */
static void istft_frame(const float *xb, const float *window, int f, const fc_istft_shape *s,
                        double *yw)
{
    int n = s->n_fft, nb = n / 2 + 1, F = s->F;
    double re[FC_REF_ISTFT_MAX_BINS], im[FC_REF_ISTFT_MAX_BINS];
    for (int k = 0; k < nb; k++) {
        double m = fc_em_exp((double)xb[(size_t)k * F + f]);
        if (m > (double)s->mag_max)
            m = (double)s->mag_max;
        double sp, cp;
        fc_vm_sincos(fc_vm_sin((double)xb[(size_t)(nb + k) * F + f]), &sp, &cp);
        re[k] = m * cp;
        im[k] = m * sp;
    }
    for (int nn = 0; nn < n; nn++) {
        double acc = re[0] + ((nn & 1) ? -re[nb - 1] : re[nb - 1]);
        for (int k = 1; k < nb - 1; k++) {
            double c, sn;
            fc_vm_twiddle(k * nn, n, &c, &sn);
            acc = fma(2.0 * re[k], c, acc);
            acc = fma(-2.0 * im[k], sn, acc);
        }
        yw[nn] = (acc / (double)n) * (double)window[nn];
    }
}

void fc_ref_istft_small(const float *x, const float *window, float *out,
                        const fc_istft_shape *s)
{
    int n = s->n_fft, nb = n / 2 + 1, F = s->F, pad = n / 2, L = s->hop * (F - 1);
    double *yw = malloc((size_t)F * n * sizeof(double));
    for (int b = 0; b < s->B; b++) {
        const float *xb = x + (size_t)b * 2 * nb * F;
        for (int f = 0; f < F; f++)
            istft_frame(xb, window, f, s, yw + (size_t)f * n);
        for (int t = 0; t < L; t++) {
            int p = t + pad;
            int f_hi = p / s->hop < F - 1 ? p / s->hop : F - 1;
            int f_lo = p - n + 1 <= 0 ? 0 : (p - n + 1 + s->hop - 1) / s->hop;
            double num = 0.0, env = 0.0;
            for (int f = f_lo; f <= f_hi; f++) {
                int nn = p - f * s->hop;
                num = num + yw[(size_t)f * n + nn];
#if FC_VOC_REF_RED == 3
                env = env + fabs((double)window[nn]);
#else
                env = fma((double)window[nn], (double)window[nn], env);
#endif
            }
            float o = env > 1e-11 ? (float)(num / env) : 0.0f;
            if (s->out_clamp > 0.0f)
                o = o > s->out_clamp ? s->out_clamp : o < -s->out_clamp ? -s->out_clamp : o;
            out[(size_t)b * L + t] = o;
        }
    }
    free(yw);
}

/* ---- Relative-position attention ---- */

static void relpos_query(const float *q, const float *k, const float *v, const float *p,
                         const float *bu, const float *bv, float *o, int i, int hoff,
                         const fc_attn_relpos_shape *s)
{
    float qu[FC_REF_AR_HEAD_DIM], qv[FC_REF_AR_HEAD_DIM], acc[FC_REF_AR_HEAD_DIM];
    for (int d = 0; d < FC_REF_AR_HEAD_DIM; d++) {
        float qd = q[(size_t)i * s->ld_qkv + hoff + d];
        qu[d] = qd + bu[d];
        qv[d] = qd + bv[d];
    }
    float m = 0.0f, l = 0.0f;
    for (int j = 0; j < s->T; j++) {
        const float *kr = k + (size_t)j * s->ld_qkv + hoff;
        const float *vr = v + (size_t)j * s->ld_qkv + hoff;
#if FC_VOC_REF_RED == 2
        const float *pr = p + (size_t)(s->T - 2 - i + j + (j == 0 && i == s->T - 1)) * s->ld_p + hoff;
#else
        const float *pr = p + (size_t)(s->T - 1 - i + j) * s->ld_p + hoff;
#endif
        float ac = 0.0f, bd = 0.0f;
        for (int d = 0; d < FC_REF_AR_HEAD_DIM; d++)
            ac = fmaf(qu[d], kr[d], ac);
        for (int d = 0; d < FC_REF_AR_HEAD_DIM; d++)
            bd = fmaf(qv[d], pr[d], bd);
        float sc = (ac + bd) * s->scale;
        if (j == 0) {
            m = sc;
            l = 1.0f;
            for (int d = 0; d < FC_REF_AR_HEAD_DIM; d++)
                acc[d] = vr[d];
        } else if (sc > m) {
            float c = fc_em_expf(m - sc);
            l = l * c + 1.0f;
            for (int d = 0; d < FC_REF_AR_HEAD_DIM; d++)
                acc[d] = fmaf(acc[d], c, vr[d]);
            m = sc;
        } else {
            float pe = fc_em_expf(sc - m);
            l = l + pe;
            for (int d = 0; d < FC_REF_AR_HEAD_DIM; d++)
                acc[d] = fmaf(pe, vr[d], acc[d]);
        }
    }
    for (int d = 0; d < FC_REF_AR_HEAD_DIM; d++)
        o[(size_t)i * s->ld_out + hoff + d] = acc[d] / l;
}

void fc_ref_attn_relpos(const float *q, const float *k, const float *v, const float *p,
                        const float *bias_u, const float *bias_v, float *out,
                        const fc_attn_relpos_shape *s)
{
    for (int h = 0; h < s->n_heads; h++)
        for (int i = 0; i < s->T; i++)
            relpos_query(q, k, v, p, bias_u + h * FC_REF_AR_HEAD_DIM,
                         bias_v + h * FC_REF_AR_HEAD_DIM, out, i, h * FC_REF_AR_HEAD_DIM, s);
}
