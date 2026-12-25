/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_vocoder_ref.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the vocoder convolutions, instance norm + AdaIN and
 * elementwise kernels, bit for bit (fc_vocoder_ref.h)
 *
 * Each loop walks its kernel's order: ci then k for the convolutions (every tap, padding
 * taps as fmaf with 0, which never changes a sum that starts at +0), the 256 strided
 * partials and the halving tree for the instance norm, and one IEEE rounding per float
 * operation everywhere (fmaf only where the kernel uses __fmaf_rn).
 */
#if defined(__FAST_MATH__)
#error "fc_vocoder_ref.c needs -fno-fast-math (the kernels round every operation IEEE)"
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
#include <string.h>

#define FC_REF_IN_THREADS 256   /* vocoder_instance_norm.cuh FC_VIN_THREADS */

static float conv_epilogue(float acc, const float *bias, const float *res, int co,
                           size_t idx)
{
    float v = bias ? acc + bias[co] : acc;
    return res ? v + res[idx] : v;
}

void fc_ref_conv1d(const float *x, const float *w, const float *bias, const float *res,
                   float *y, const fc_voc_conv1d_shape *s)
{
    int cin_g = s->Cin / s->groups, cout_g = s->Cout / s->groups;
    for (int b = 0; b < s->B; b++)
        for (int co = 0; co < s->Cout; co++) {
            int g = co / cout_g;
            const float *wr = w + (size_t)co * cin_g * s->K;
            for (int t = 0; t < s->T_out; t++) {
                float acc = 0.0f;
                for (int ci = 0; ci < cin_g; ci++) {
                    const float *xr = x + ((size_t)b * s->Cin + (size_t)g * cin_g + ci) * s->T_in;
                    for (int k = 0; k < s->K; k++) {
                        int i = t * s->stride - s->pad_left + k * s->dilation;
                        float xv = i >= 0 && i < s->T_in ? xr[i] : 0.0f;
                        acc = fmaf(wr[(size_t)ci * s->K + k], xv, acc);
                    }
                }
                size_t idx = ((size_t)b * s->Cout + co) * s->T_out + t;
                y[idx] = conv_epilogue(acc, bias, res, co, idx);
            }
        }
}

void fc_ref_conv_transpose1d(const float *x, const float *w, const float *bias,
                             const float *res, float *y, const fc_voc_conv1d_shape *s)
{
    int cin_g = s->Cin / s->groups, cout_g = s->Cout / s->groups;
    for (int b = 0; b < s->B; b++)
        for (int co = 0; co < s->Cout; co++) {
            int g = co / cout_g, col = co - g * cout_g;
            for (int t = 0; t < s->T_out; t++) {
                float acc = 0.0f;
                for (int ci = 0; ci < cin_g; ci++) {
                    int cig = g * cin_g + ci;
                    const float *xr = x + ((size_t)b * s->Cin + cig) * s->T_in;
                    const float *wr = w + ((size_t)cig * cout_g + col) * s->K;
                    for (int k = 0; k < s->K; k++) {
#if FC_VOC_REF_RED == 1
                        int num = t + s->pad_left + k * s->dilation;
#else
                        int num = t + s->pad_left - k * s->dilation;
#endif
                        if (num < 0 || num % s->stride != 0 || num / s->stride >= s->T_in)
                            continue;
                        acc = fmaf(wr[k], xr[num / s->stride], acc);
                    }
                }
                size_t idx = ((size_t)b * s->Cout + co) * s->T_out + t;
                y[idx] = conv_epilogue(acc, bias, res, co, idx);
            }
        }
}

/* The kernel's block sum: partials in red[], halving s = 128 .. 1. */
static float ref_block_sum(float *red)
{
    for (int s = FC_REF_IN_THREADS / 2; s > 0; s >>= 1)
        for (int t = 0; t < s; t++)
            red[t] = red[t] + red[t + s];
    return red[0];
}

/* Mean and 1/sqrt(var + eps) of one row, two passes. */
static void ref_row_stats(const float *xr, int n, float eps, float *mean_out, float *inv_out)
{
    float red[FC_REF_IN_THREADS];
    for (int t = 0; t < FC_REF_IN_THREADS; t++) {
        float s = 0.0f;
        for (int i = t; i < n; i += FC_REF_IN_THREADS)
            s = s + xr[i];
        red[t] = s;
    }
    float mean = ref_block_sum(red) / (float)n;
    for (int t = 0; t < FC_REF_IN_THREADS; t++) {
        float q = 0.0f;
        for (int i = t; i < n; i += FC_REF_IN_THREADS) {
            float d = xr[i] - mean;
            q = fmaf(d, d, q);
        }
        red[t] = q;
    }
    float var = ref_block_sum(red) / (float)n;
    *mean_out = mean;
    *inv_out = 1.0f / sqrtf(var + eps);
}

float fc_ref_snake1(float x, float a, float inv)
{
    float s = (float)fc_vm_sin((double)(a * x));
    return x + inv * (s * s);
}

static float ref_act(float v, int act, float alpha, float slope)
{
    if (act == FC_VOC_ACT_SNAKE)
        return fc_ref_snake1(v, alpha, 1.0f / alpha);
    if (act == FC_VOC_ACT_LEAKY)
        return v > 0.0f ? v : v * slope;
    return v;
}

void fc_ref_instance_norm_adain(const float *x, float *y, int B, int C, int T,
                                const float *in_w, const float *in_b, const float *style,
                                int style_ld, float eps, int act, const float *act_alpha,
                                float act_slope)
{
    for (int b = 0; b < B; b++)
        for (int c = 0; c < C; c++) {
            const float *xr = x + ((size_t)b * C + c) * T;
            float *yr = y + ((size_t)b * C + c) * T;
            float mean, inv;
            ref_row_stats(xr, T, eps, &mean, &inv);
            float g1 = 0.0f, beta = 0.0f;
            if (style) {
                g1 = 1.0f + style[(size_t)b * style_ld + c];
                beta = style[(size_t)b * style_ld + C + c];
            }
            float alpha = act == FC_VOC_ACT_SNAKE ? act_alpha[c] : 0.0f;
            for (int t = 0; t < T; t++) {
                float tn = (xr[t] - mean) * inv;
                if (in_w)
                    tn = fmaf(tn, in_w[c], in_b[c]);
                if (style)
                    tn = fmaf(g1, tn, beta);
                yr[t] = ref_act(tn, act, alpha, act_slope);
            }
        }
}

void fc_ref_instance_norm_gb(const float *x, float *y, int B, int C, int T, const float *gamma,
                             const float *beta, int ld, float eps)
{
    for (int b = 0; b < B; b++)
        for (int c = 0; c < C; c++) {
            const float *xr = x + ((size_t)b * C + c) * T;
            float *yr = y + ((size_t)b * C + c) * T;
            float mean, inv;
            ref_row_stats(xr, T, eps, &mean, &inv);
            float g = gamma ? gamma[(size_t)b * ld + c] : 1.0f;
            float be = beta ? beta[(size_t)b * ld + c] : 0.0f;
            for (int t = 0; t < T; t++)
                yr[t] = fmaf(g, (xr[t] - mean) * inv, be);
        }
}

void fc_ref_snake(const float *x, float *y, const float *alpha, const float *beta,
                  const fc_snake_shape *s)
{
    for (int c = 0; c < s->C; c++) {
        float a = s->logscale ? fc_em_expf(alpha[c]) : alpha[c];
        float bb = !beta ? a : s->logscale ? fc_em_expf(beta[c]) : beta[c];
        float inv = 1.0f / (bb + s->eps);
        for (int b = 0; b < s->B; b++)
            for (int t = 0; t < s->T; t++) {
                size_t i = (size_t)(b * s->sb + c * s->sc + t * s->st);
                y[i] = fc_ref_snake1(x[i], a, inv);
            }
    }
}

void fc_ref_leaky_relu(const float *x, float *y, size_t n, float slope)
{
    for (size_t i = 0; i < n; i++)
        y[i] = x[i] > 0.0f ? x[i] : x[i] * slope;
}

void fc_ref_mish(const float *x, float *y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        y[i] = fc_vm_mishf(x[i]);
}

void fc_ref_cfg_combine(const float *c, const float *u, float *out, float *x, size_t n,
                        float w, float dt, int form)
{
    float g = 1.0f + w;
    for (size_t i = 0; i < n; i++) {
        float v = form == FC_CFG_LERP ? g * c[i] - w * u[i] : c[i] + w * (c[i] - u[i]);
        if (x)
            x[i] = x[i] + dt * v;
        else
            out[i] = v;
    }
}
