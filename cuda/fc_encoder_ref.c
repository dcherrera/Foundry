/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_encoder_ref.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the audio encoder kernels, bit for bit
 *
 * Each loop below walks the kernel's own order: per-thread partial sums and the halving
 * tree for LayerNorm, key order with the same online softmax for attention, and fmaf where
 * the kernel uses __fmaf_rn. See fc_encoder_ref.h.
 */
#if defined(__FAST_MATH__)
#error "fc_encoder_ref.c needs -fno-fast-math (the kernels round every operation IEEE)"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "cuda/fc_encoder_ref.h"
#include "cuda_kernels/encoder_math.h"

#include <math.h>
#include <string.h>

#define FC_REF_LN_THREADS 256    /* encoder_layer_norm.cuh FC_LN_THREADS */
#define FC_REF_AW_CHUNK 64       /* encoder_attn_window.cuh FC_AW_CHUNK */
#define FC_REF_AW_MAX_DIM 512    /* the largest head dim it instantiates */
#define FC_REF_AW_MAX_LANES (FC_REF_AW_MAX_DIM / FC_REF_AW_CHUNK)

/* The kernel's block sum: partials in red[], halving s = 128 .. 1. */
static float ref_block_sum(float *red)
{
    for (int s = FC_REF_LN_THREADS / 2; s > 0; s >>= 1)
        for (int t = 0; t < s; t++)
            red[t] = red[t] + red[t + s];
    return red[0];
}

static void ref_layer_norm_row(const float *xr, const float *g, const float *b, float *yr,
                               int n, float eps)
{
    float red[FC_REF_LN_THREADS];
    for (int t = 0; t < FC_REF_LN_THREADS; t++) {
        float s = 0.0f;
        for (int i = t; i < n; i += FC_REF_LN_THREADS)
            s = s + xr[i];
        red[t] = s;
    }
    float mean = ref_block_sum(red) / (float)n;
    for (int t = 0; t < FC_REF_LN_THREADS; t++) {
        float q = 0.0f;
        for (int i = t; i < n; i += FC_REF_LN_THREADS) {
            float d = xr[i] - mean;
            q = fmaf(d, d, q);
        }
        red[t] = q;
    }
    float var = ref_block_sum(red) / (float)n;
    float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; i++) {
        float tn = (xr[i] - mean) * inv;
        yr[i] = fmaf(tn, g[i], b[i]);
    }
}

void fc_ref_layer_norm_bias(const float *x, const float *g, const float *b, float *y,
                            int n, int rows, float eps)
{
    for (int r = 0; r < rows; r++)
        ref_layer_norm_row(x + (size_t)r * n, g, b, y + (size_t)r * n, n, eps);
}

void fc_ref_gelu_erf(const float *x, float *y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        y[i] = fc_em_gelu_erf(x[i]);
}

void fc_ref_bias_add_nx(float *x, const float *bias, int rows, int cols, int bias_rows)
{
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            x[(size_t)r * cols + c] += bias[(size_t)(r % bias_rows) * cols + c];
}

void fc_ref_bias_gelu_erf_nx(float *x, const float *bias, int rows, int cols, int bias_rows)
{
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            size_t i = (size_t)r * cols + c;
            x[i] = fc_em_gelu_erf(x[i] + bias[(size_t)(r % bias_rows) * cols + c]);
        }
}

void fc_ref_im2col_3x3(const float *x, float *col, int B, int C, int H, int W, int sb, int sc,
                       int sh, int sw, int order, int stride, int pad_t, int pad_l, int ho0,
                       int n_ho, int wo_n)
{
    size_t K = (size_t)C * 9, n = 0;
    for (int b = 0; b < B; b++)
        for (int o1 = 0; o1 < (order == 0 ? n_ho : wo_n); o1++)
            for (int o2 = 0; o2 < (order == 0 ? wo_n : n_ho); o2++, n++) {
                int ho = ho0 + (order == 0 ? o1 : o2), wo = order == 0 ? o2 : o1;
                for (int c = 0; c < C; c++)
                    for (int kh = 0; kh < 3; kh++)
                        for (int kw = 0; kw < 3; kw++) {
                            int h = stride * ho - pad_t + kh, w = stride * wo - pad_l + kw;
                            float v = 0.0f;
                            if (h >= 0 && h < H && w >= 0 && w < W)
                                v = x[(size_t)b * sb + (size_t)c * sc + (size_t)h * sh +
                                      (size_t)w * sw];
                            col[n * K + (size_t)c * 9 + kh * 3 + kw] = v;
                        }
            }
}

void fc_ref_im2col_3x3s2(const float *x, float *col, int B, int C, int H, int W,
                         int sb, int sc, int sh, int sw, int order)
{
    fc_ref_im2col_3x3(x, col, B, C, H, W, sb, sc, sh, sw, order, 2, 1, 1, 0, (H - 1) / 2 + 1,
                      (W - 1) / 2 + 1);
}

/* The kernel's score: lane partials (fma chains over 64 dims each), butterfly-summed as lane
 * 0 sees it (xor 1, then 2, then 4), then times scale. */
static float ref_attn_score(const float *qr, const float *kr, int D, float scale)
{
    float part[FC_REF_AW_MAX_LANES];
    int G = D / FC_REF_AW_CHUNK;
    for (int g = 0; g < G; g++) {
        float s = 0.0f;
        for (int d = 0; d < FC_REF_AW_CHUNK; d++)
            s = fmaf(qr[g * FC_REF_AW_CHUNK + d], kr[g * FC_REF_AW_CHUNK + d], s);
        part[g] = s;
    }
    for (int off = 1; off < G; off <<= 1) {
        float next[FC_REF_AW_MAX_LANES];
        for (int g = 0; g < G; g++)
            next[g] = part[g] + part[g ^ off];
        memcpy(part, next, sizeof(float) * (size_t)G);
    }
    return part[0] * scale;
}

/* One query of one head over keys [lo, hi) (mask applied), the kernel's online softmax. */
static void ref_attn_query(const float *qr, const float *k, const float *v, float *o,
                           int ld_k, int ld_v, int koff, int lo, int hi,
                           const unsigned char *kmask, int D, float scale)
{
    float acc[FC_REF_AW_MAX_DIM], m = 0.0f, l = 0.0f;
    int seen = 0;
    for (int j = lo; j < hi; j++) {
        if (kmask && !kmask[j])
            continue;
        const float *vr = v + (size_t)j * ld_v + koff;
        float s = ref_attn_score(qr, k + (size_t)j * ld_k + koff, D, scale);
        if (!seen) {
            seen = 1;
            m = s;
            l = 1.0f;
            memcpy(acc, vr, sizeof(float) * (size_t)D);
        } else if (s > m) {
            float c = fc_em_expf(m - s);
            l = l * c + 1.0f;
            for (int d = 0; d < D; d++)
                acc[d] = fmaf(acc[d], c, vr[d]);
            m = s;
        } else {
            float p = fc_em_expf(s - m);
            l = l + p;
            for (int d = 0; d < D; d++)
                acc[d] = fmaf(p, vr[d], acc[d]);
        }
    }
    for (int d = 0; d < D; d++)
        o[d] = seen ? acc[d] / l : 0.0f;
}

void fc_ref_attn_bidir(const float *q, const float *k, const float *v, float *out,
                       const fc_attn_bidir_shape *s, const unsigned char *kmask,
                       const int *cu_q, const int *cu_k, int n_win)
{
    int D = s->head_dim, per_kv = s->n_heads / s->n_kv_heads;
    for (int w = 0; w < n_win; w++) {
        int qs = cu_q ? cu_q[w] : 0, qe = cu_q ? cu_q[w + 1] : s->n_q;
        int k0 = cu_k ? cu_k[w] : 0, ke = cu_k ? cu_k[w + 1] : s->n_k;
        for (int h = 0; h < s->n_heads; h++) {
            int koff = (h / per_kv) * D;
            for (int qi = qs; qi < qe; qi++) {
                int lo = k0, hi = ke;
                if (s->radius > 0) {
                    lo = k0 + (qi - qs) - s->radius > k0 ? k0 + (qi - qs) - s->radius : k0;
                    hi = k0 + (qi - qs) + s->radius + 1 < ke ? k0 + (qi - qs) + s->radius + 1
                                                             : ke;
                }
                ref_attn_query(q + (size_t)qi * s->ld_q + (size_t)h * D, k, v,
                               out + (size_t)qi * s->ld_out + (size_t)h * D, s->ld_k, s->ld_v,
                               koff, lo, hi, kmask, D, s->scale);
            }
        }
    }
}

void fc_ref_attn_window_bidir(const float *q, const float *k, const float *v, float *out,
                              int ld_qkv, int ld_out, const int *cu_seqlens, int n_win,
                              int n_heads, float scale)
{
    fc_attn_bidir_shape s = { n_heads, n_heads, FC_REF_AW_CHUNK, 0, 0, ld_qkv, ld_qkv, ld_qkv,
                              ld_out, 0, 0, scale };
    fc_ref_attn_bidir(q, k, v, out, &s, NULL, cu_seqlens, cu_seqlens, n_win);
}
