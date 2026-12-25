/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_dit_ref.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the diffusion-transformer / VAE kernels, bit for bit
 *
 * Each loop below walks its kernel's own order: per-thread partial sums and the halving tree
 * of GroupNorm over the same fixed chunks, one rounding per float operation where the kernel
 * spells one intrinsic, fmaf where it uses __fmaf_rn. See fc_dit_ref.h.
 */
#if defined(__FAST_MATH__)
#error "fc_dit_ref.c needs -fno-fast-math (the kernels round every operation IEEE)"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "cuda/fc_dit_ref.h"
#include "cuda_kernels/dit_math.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FC_REF_GN_THREADS 256                    /* dit_group_norm.cuh FC_GN_THREADS */
#define FC_REF_GN_CHUNK (FC_REF_GN_THREADS * 16) /* dit_group_norm.cuh FC_GN_CHUNK */

#ifndef FC_REF_SILU_RED
#define FC_REF_SILU_RED 0
#endif

float fc_ref_silu(float xf)
{
    double x = (double)xf;
#if FC_REF_SILU_RED
    double d = x / (1.0 + (double)expf(-xf));   /* red: a float exp, outside the margin */
#else
    double d = x / (1.0 + exp(-x));
#endif
    double m = fabs(d) * 0x1p-36;
    float lo = (float)(d - m), hi = (float)(d + m);
    if (lo == hi)
        return (float)d;
    return fc_dm_silu(xf);
}

void fc_ref_modulate_nx(const float *x, const float *scale, const float *shift, float *y,
                        int rows, int cols, int ld_x, int ld_y)
{
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            float v = x[(size_t)r * ld_x + c] * (1.0f + scale[c]);
            if (shift)
                v = v + shift[c];
            y[(size_t)r * ld_y + c] = v;
        }
}

void fc_ref_gated_add_nx(float *x, const float *gate, const float *y, int rows, int cols,
                         int ld_x, int ld_y, int use_tanh)
{
    for (int c = 0; c < cols; c++) {
        float g = use_tanh ? fc_em_tanhf(gate[c]) : gate[c];
        for (int r = 0; r < rows; r++) {
            float *xp = x + (size_t)r * ld_x + c;
            *xp = *xp + g * y[(size_t)r * ld_y + c];
        }
    }
}

void fc_ref_swiglu_nx(const float *a, const float *b, float *out, int rows, int cols,
                      int ld_ab, int ld_out)
{
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            out[(size_t)r * ld_out + c] =
                fc_ref_silu(a[(size_t)r * ld_ab + c]) * b[(size_t)r * ld_ab + c];
}

void fc_ref_upsample2x_nearest(const float *x, float *y, int C, int H, int W)
{
    size_t ow_n = (size_t)W * 2;
    for (int c = 0; c < C; c++)
        for (int oh = 0; oh < 2 * H; oh++)
            for (size_t ow = 0; ow < ow_n; ow++)
                y[((size_t)c * 2 * H + oh) * ow_n + ow] =
                    x[((size_t)c * H + oh / 2) * W + ow / 2];
}

void fc_ref_q8_0_to_f32_rows(const unsigned char *w, float *out, int rows, int cols)
{
    size_t row_bytes = (size_t)(cols / 32) * 34;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            const unsigned char *blk = w + (size_t)r * row_bytes + (size_t)(c / 32) * 34;
            float d = fc_dm_half_to_float((unsigned short)(blk[0] | (blk[1] << 8)));
            out[(size_t)r * cols + c] = d * (float)(signed char)blk[2 + (c & 31)];
        }
}

void fc_ref_rope3_apply(float *x, const float *cos_t, const float *sin_t, int rows,
                        int n_heads, int head_dim, int ld_x, int interleaved)
{
    int half = head_dim / 2;
    for (int r = 0; r < rows; r++)
        for (int h = 0; h < n_heads; h++) {
            float *xh = x + (size_t)r * ld_x + (size_t)h * head_dim;
            for (int i = 0; i < half; i++) {
                int ia = interleaved ? 2 * i : i, ib = interleaved ? 2 * i + 1 : i + half;
                float c = cos_t[(size_t)r * half + i], s = sin_t[(size_t)r * half + i];
                float a = xh[ia], b = xh[ib];
                xh[ia] = a * c - b * s;
                xh[ib] = a * s + b * c;
            }
        }
}

void fc_ref_rope3_table(const int *pos, int rows, const int axes_dim[3], double theta,
                        float *cos_t, float *sin_t)
{
    int half = (axes_dim[0] + axes_dim[1] + axes_dim[2]) / 2;
    for (int r = 0; r < rows; r++) {
        int i = 0;
        for (int a = 0; a < 3; a++)
            for (int j = 0; j < axes_dim[a] / 2; j++, i++) {
                double freq = pow(theta, -2.0 * j / axes_dim[a]);
                double ang = (double)pos[r * 3 + a] * freq;
                cos_t[(size_t)r * half + i] = (float)cos(ang);
                sin_t[(size_t)r * half + i] = (float)sin(ang);
            }
    }
}

/* The kernel's block sum: partials in red[], halving s = 128 .. 1. */
static float ref_gn_block_sum(float *red)
{
    for (int s = FC_REF_GN_THREADS / 2; s > 0; s >>= 1)
        for (int t = 0; t < s; t++)
            red[t] = red[t] + red[t + s];
    return red[0];
}

/* One chunk's sum (mean == NULL) or sum of squared deviations from *mean. */
static float ref_gn_chunk(const float *xg, int start, int end, const float *mean)
{
    float red[FC_REF_GN_THREADS];
    for (int t = 0; t < FC_REF_GN_THREADS; t++) {
        float acc = 0.0f;
        for (int i = start + t; i < end; i += FC_REF_GN_THREADS) {
            if (!mean) {
                acc = acc + xg[i];
            } else {
                float d = xg[i] - *mean;
                acc = fmaf(d, d, acc);
            }
        }
        red[t] = acc;
    }
    return ref_gn_block_sum(red);
}

/* fc_group_norm_partial then fc_group_norm_stats for one group: the group's average. */
static float ref_gn_average(const float *xg, int n_g, const float *mean, float *part)
{
    int n_chunks = (n_g + FC_REF_GN_CHUNK - 1) / FC_REF_GN_CHUNK;
    for (int k = 0; k < n_chunks; k++) {
        int start = k * FC_REF_GN_CHUNK;
        int end = start + FC_REF_GN_CHUNK < n_g ? start + FC_REF_GN_CHUNK : n_g;
        part[k] = ref_gn_chunk(xg, start, end, mean);
    }
    float red[FC_REF_GN_THREADS];
    for (int t = 0; t < FC_REF_GN_THREADS; t++) {
        float acc = 0.0f;
        for (int i = t; i < n_chunks; i += FC_REF_GN_THREADS)
            acc = acc + part[i];
        red[t] = acc;
    }
    return ref_gn_block_sum(red) / (float)n_g;
}

void fc_ref_group_norm(const float *x, const float *gamma, const float *beta, float *y,
                       int C, int HW, int G, float eps, int silu)
{
    int cpg = C / G, n_g = cpg * HW;
    float *part = malloc(sizeof(float) * (size_t)((n_g + FC_REF_GN_CHUNK - 1) / FC_REF_GN_CHUNK));
    if (!part)
        abort();
    for (int g = 0; g < G; g++) {
        const float *xg = x + (size_t)g * n_g;
        float mean = ref_gn_average(xg, n_g, NULL, part);
        float var = ref_gn_average(xg, n_g, &mean, part);
        float inv = 1.0f / sqrtf(var + eps);
        for (int c = g * cpg; c < (g + 1) * cpg; c++)
            for (int i = 0; i < HW; i++) {
                size_t idx = (size_t)c * HW + i;
                float tn = (x[idx] - mean) * inv;
                float v = fmaf(tn, gamma[c], beta[c]);
                y[idx] = silu ? fc_ref_silu(v) : v;
            }
    }
    free(part);
}
