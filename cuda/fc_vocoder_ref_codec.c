/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_vocoder_ref_codec.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of a codec transformer / speaker encoder's kernels (cuda_kernels/vocoder_codec.cuh),
 * bit for bit (fc_vocoder_ref.h): RMSNorm, NEOX RoPE, row gather, channel affine, attention with a bias. The
 * kernels' thread partials and halving trees are replayed here in the same order.
 */
#if defined(__FAST_MATH__)
#error "fc_vocoder_ref_codec.c needs -fno-fast-math (the kernels round every operation IEEE)"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#ifndef FC_VOC_REF_RED
#define FC_VOC_REF_RED 0   /* red mutations for cuda/tests/test_vocoder_codec_ref.c */
#endif

#include "cuda/fc_vocoder_ref.h"
#include "cuda_kernels/vocoder_math.h"

#include <math.h>
#include <string.h>

#define VCD_T 128             /* FC_VCD_THREADS */
#define VCD_EXP_FLOOR (-100.0f)

/* The kernel's halving tree over VCD_T partials (part is overwritten). */
static float tree_sum(float *part)
{
    for (int h = VCD_T / 2; h > 0; h >>= 1)
        for (int t = 0; t < h; t++)
            part[t] = part[t] + part[t + h];
    return part[0];
}

void fc_ref_rms_norm(const float *x, float *y, const float *w, int rows, int dim, float eps)
{
    float part[VCD_T];
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float *yr = y + (size_t)r * dim;
        for (int t = 0; t < VCD_T; t++) {
            float s = 0.0f;
            for (int i = t; i < dim; i += VCD_T)
                s = fmaf(xr[i], xr[i], s);
            part[t] = s;
        }
        float s = tree_sum(part);
#if FC_VOC_REF_RED == 1
        float inv = 1.0f / sqrtf(s / (float)dim);   /* red: eps dropped */
#else
        float inv = 1.0f / sqrtf(s / (float)dim + eps);
#endif
        for (int i = 0; i < dim; i++) {
            float v = xr[i] * inv;
            yr[i] = w ? w[i] * v : v;
        }
    }
}

void fc_ref_rope_neox(float *x, const float *inv_freq, int rows, int heads, int dim, int pos0)
{
    int half = dim / 2;
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < half; i++) {
#if FC_VOC_REF_RED == 2
            float a = (float)(pos0 + r) * inv_freq[i] * 1.0001f;   /* red: angle scaled */
#else
            float a = (float)(pos0 + r) * inv_freq[i];
#endif
            double sd, cd;
            fc_vm_sincos((double)a, &sd, &cd);
            float c = (float)cd, s = (float)sd;
            for (int h = 0; h < heads; h++) {
                float *v = x + ((size_t)r * heads + h) * dim;
                float x1 = v[i], x2 = v[i + half];
                v[i] = x1 * c - x2 * s;
                v[i + half] = x2 * c + x1 * s;
            }
        }
}

void fc_ref_gather_rows(const float *table, const int *ids, float *y, int rows, int dim, int accumulate)
{
    for (int r = 0; r < rows; r++)
        for (int d = 0; d < dim; d++) {
            float v = table[(size_t)ids[r] * dim + d];
            y[(size_t)r * dim + d] = accumulate ? y[(size_t)r * dim + d] + v : v;
        }
}

void fc_ref_channel_affine(const float *x, float *y, const float *scale, const float *shift, int B, int C,
                           int T)
{
    for (int b = 0; b < B; b++)
        for (int c = 0; c < C; c++) {
            float sc = scale ? scale[c] : 1.0f, sh = shift ? shift[c] : 0.0f;
            size_t base = ((size_t)b * C + c) * T;
            for (int t = 0; t < T; t++)
                y[base + t] = x[base + t] * sc + sh;
        }
}

void fc_ref_attn_bias(const float *q, const float *k, const float *v, const float *bias, float *out, int heads,
                      int t_q, int t_k, int dim, float scale, float *scratch)
{
    size_t ld = (size_t)heads * dim;
    float part[VCD_T];
    for (int h = 0; h < heads; h++)
        for (int i = 0; i < t_q; i++) {
            const float *qr = q + (size_t)i * ld + (size_t)h * dim;
            float mx = -3.402823466e38f;
            for (int j = 0; j < t_k; j++) {
                const float *kr = k + (size_t)j * ld + (size_t)h * dim;
                float acc = 0.0f;
                for (int d = 0; d < dim; d++)
                    acc = fmaf(qr[d], kr[d], acc);
                acc = acc * scale;
                if (bias)
                    acc = acc + bias[((size_t)h * t_q + i) * t_k + j];
                scratch[j] = acc;
                mx = acc > mx ? acc : mx;
            }
            for (int t = 0; t < VCD_T; t++) {
                float s = 0.0f;
                for (int j = t; j < t_k; j += VCD_T) {
                    float d = scratch[j] - mx;
                    float e = d < VCD_EXP_FLOOR ? 0.0f : fc_em_expf(d);
                    scratch[j] = e;
                    s = s + e;
                }
                part[t] = s;
            }
            float sum = tree_sum(part);
            for (int d = 0; d < dim; d++) {
                float acc = 0.0f;
                for (int j = 0; j < t_k; j++) {
#if FC_VOC_REF_RED == 3
                    float w = scratch[t_k - 1 - j] / sum;   /* red: weights in reversed key order */
#else
                    float w = scratch[j] / sum;
#endif
                    acc = fmaf(w, v[(size_t)j * ld + (size_t)h * dim + d], acc);
                }
                out[(size_t)i * ld + (size_t)h * dim + d] = acc;
            }
        }
}
