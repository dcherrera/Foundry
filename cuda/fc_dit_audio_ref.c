/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_dit_audio_ref.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the audio DiT / 1-D VAE kernels, bit for bit
 *
 * Each loop walks the kernel's own order (col2im taps ascending, then the bias; the FSQ
 * projection as an fmaf chain over the code dims). See fc_dit_audio_ref.h.
 */
#if defined(__FAST_MATH__)
#error "fc_dit_audio_ref.c needs -fno-fast-math (the kernels round every operation IEEE)"
#endif
#pragma STDC FP_CONTRACT OFF

#ifndef FC_REF_RED
#define FC_REF_RED 0
#endif

#include "cuda/fc_dit_audio_ref.h"

#include <math.h>
#include <string.h>

void fc_ref_im2col_1d(const float *x, float *col, int ld_x, int T_in, int C, int K, int stride,
                      int pad, int dil, int t0, int n_rows)
{
    size_t width = (size_t)C * K;
    for (int r = 0; r < n_rows; r++) {
        long long tbase = (long long)(t0 + r) * stride - pad;
        for (int c = 0; c < C; c++)
            for (int kk = 0; kk < K; kk++) {
#if FC_REF_RED == 1
                long long t = tbase + kk;   /* red: dilation dropped */
#else
                long long t = tbase + (long long)kk * dil;
#endif
                col[(size_t)r * width + (size_t)c * K + kk] =
                    (t >= 0 && t < T_in) ? x[(size_t)t * ld_x + c] : 0.0f;
            }
    }
}

void fc_ref_im2col_1d_cf(const float *x, float *col, int ld_x, int T_in, int C, int K, int stride,
                         int pad, int dil, int t0, int n_cols)
{
    for (int c = 0; c < C; c++)
        for (int kk = 0; kk < K; kk++)
            for (int j = 0; j < n_cols; j++) {
                long long t = (long long)(t0 + j) * stride - pad + (long long)kk * dil;
                col[((size_t)c * K + kk) * n_cols + j] = (t >= 0 && t < T_in) ? x[(size_t)c * ld_x + t] : 0.0f;
            }
}

void fc_ref_col2im_1d(const float *y, const float *bias, float *out, int ld_y, int ld_out,
                      int T_in, int C_out, int K, int stride, int pad, int t0, int n_rows,
                      int y_t0)
{
    for (int r = 0; r < n_rows; r++) {
        int t = t0 + r;
        for (int co = 0; co < C_out; co++) {
            float acc = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                int num = t + pad - kk;
                if (num < 0 || num % stride != 0)
                    continue;
                int ti = num / stride;
                if (ti >= T_in)
                    continue;
                acc = acc + y[(size_t)(ti - y_t0) * ld_y + (size_t)co * K + kk];
            }
            if (bias)
                acc = acc + bias[co];
            out[(size_t)t * ld_out + co] = acc;
        }
    }
}

void fc_ref_fsq_dequant(const int32_t *idx, int N, const float *w, const float *bias,
                        float *out, int ld_out, int H, const fc_ref_fsq_params *p)
{
    long long total = 1;
    for (int d = 0; d < p->n_dim; d++)
        total *= p->levels[d];
    int cols = w ? H : p->n_dim;
    for (int n = 0; n < N; n++) {
        long long i = idx[n], basis = 1;
        float vals[FC_REF_FSQ_MAX_DIM];
        int bad = i < 0 || i >= total;
        for (int d = 0; d < p->n_dim; d++) {
            int L = p->levels[d];
            int l = (int)((i / basis) % L);
            float v;
            if (p->symmetric) {
                float c = 2.0f / (float)(L - 1);
                v = (float)l * c - 1.0f;
            } else {
                int hw = L / 2;
                v = (float)(l - hw) / (float)hw;
            }
            vals[d] = v * p->scale[d];
            basis *= L;
        }
        for (int j = 0; j < cols; j++) {
            float r;
            if (bad) {
                r = NAN;
            } else if (!w) {
                r = vals[j];
            } else {
                float acc = 0.0f;
                for (int d = 0; d < p->n_dim; d++)
                    acc = fmaf(w[(size_t)j * p->n_dim + d], vals[d], acc);
                r = bias ? acc + bias[j] : acc;
            }
            out[(size_t)n * ld_out + j] = r;
        }
    }
}

float fc_ref_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int e = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu, bits;
    if (e == 0) {
        if (mant == 0) {
            bits = sign;
        } else {   /* subnormal: normalise into binary32 */
            int s = 0;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                s++;
            }
            mant &= 0x3FFu;
#if FC_REF_RED == 3
            s--;   /* red: subnormal exponent off by one */
#endif
            bits = sign | ((uint32_t)(127 - 15 + 1 - s) << 23) | (mant << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((uint32_t)(e + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

void fc_ref_f16_to_f32_n(const uint16_t *src, float *dst, size_t n)
{
    for (size_t i = 0; i < n; i++)
        dst[i] = fc_ref_f16_to_f32(src[i]);
}
