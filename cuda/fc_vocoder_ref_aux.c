/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_vocoder_ref_aux.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the vocoder table's remaining kernels
 * (cuda_kernels/vocoder_aux.cuh), bit for bit (fc_vocoder_ref.h): generic activation, axpbz,
 * channel-first LayerNorm, transpose, reflect pad, nearest upsample. (The instance norm with
 * given gamma / beta shares the row statistics in fc_vocoder_ref.c.)
 */
#if defined(__FAST_MATH__)
#error "fc_vocoder_ref_aux.c needs -fno-fast-math (the kernels round every operation IEEE)"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#ifndef FC_VOC_REF_RED
#define FC_VOC_REF_RED 0   /* red mutations for cuda/tests/test_vocoder_aux_ref.c */
#endif

#include "cuda/fc_vocoder_ref.h"
#include "cuda_kernels/vocoder_math.h"

#include <math.h>
#include <string.h>

float fc_ref_act1(float v, int act, float param)
{
    switch (act) {
    case FC_VA_LEAKY_RELU: return v > 0.0f ? v : v * param;
    case FC_VA_RELU: return v > 0.0f ? v : 0.0f;
    case FC_VA_TANH: return fc_vm_tanhf(v);
    case FC_VA_SIGMOID: return fc_vm_sigmoidf(v);
    case FC_VA_MISH: return fc_vm_mishf(v);
    case FC_VA_GELU_ERF: return fc_em_gelu_erf(v);
    case FC_VA_GELU_TANH: return fc_vm_gelu_tanhf(v);
    case FC_VA_EXP: return fc_em_expf(v);
    case FC_VA_SIN: return (float)fc_vm_sin((double)v);
    case FC_VA_SILU: return v * fc_vm_sigmoidf(v);
    case FC_VA_CLAMP: return v > param ? param : v < -param ? -param : v;
    default: return v;
    }
}

void fc_ref_act(const float *x, float *y, size_t n, int act, float param)
{
    for (size_t i = 0; i < n; i++)
        y[i] = fc_ref_act1(x[i], act, param);
}

void fc_ref_axpbz(const float *x, const float *z, float *y, size_t n, float a, float b)
{
    for (size_t i = 0; i < n; i++)
        y[i] = !x ? b : a * x[i] + (z ? b * z[i] : b);
}

void fc_ref_layer_norm_cf(const float *x, float *y, const float *gamma, const float *beta,
                          int B, int C, int T, float eps)
{
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            const float *xc = x + (size_t)b * C * T + t;
            float *yc = y + (size_t)b * C * T + t;
            float s = 0.0f, q = 0.0f;
            for (int c = 0; c < C; c++)
                s = s + xc[(size_t)c * T];
            float mean = s / (float)C;
            for (int c = 0; c < C; c++) {
                float d = xc[(size_t)c * T] - mean;
                q = fmaf(d, d, q);
            }
#if FC_VOC_REF_RED == 5
            float inv = 1.0f / sqrtf(q / (float)(C - 1) + eps);   /* red: unbiased variance */
#else
            float inv = 1.0f / sqrtf(q / (float)C + eps);
#endif
            for (int c = 0; c < C; c++) {
                float tn = (xc[(size_t)c * T] - mean) * inv;
                yc[(size_t)c * T] = fmaf(gamma ? gamma[c] : 1.0f, tn, beta ? beta[c] : 0.0f);
            }
        }
}

void fc_ref_transpose(const float *x, float *y, int batch, int rows, int cols)
{
    for (int b = 0; b < batch; b++)
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                y[((size_t)b * cols + c) * rows + r] = x[((size_t)b * rows + r) * cols + c];
}

void fc_ref_pad_reflect(const float *x, float *y, int rows, int T, int left, int right)
{
    int to = T + left + right;
    for (int r = 0; r < rows; r++)
        for (int o = 0; o < to; o++) {
            int j = o - left;
#if FC_VOC_REF_RED == 6
            j = j < 0 ? -j - 1 : j >= T ? 2 * T - 1 - j : j;   /* red: symmetric (edge repeated) */
#else
            j = j < 0 ? -j : j >= T ? 2 * (T - 1) - j : j;
#endif
            y[(size_t)r * to + o] = x[(size_t)r * T + j];
        }
}

void fc_ref_upsample_nearest(const float *x, float *y, int rows, int T, int factor)
{
    for (int r = 0; r < rows; r++)
        for (size_t j = 0; j < (size_t)T * factor; j++)
            y[(size_t)r * T * factor + j] = x[(size_t)r * T + j / (size_t)factor];
}
