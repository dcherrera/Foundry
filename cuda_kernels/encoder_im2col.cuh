/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   encoder_im2col.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  im2col for a 3x3 conv2d, stride 1 or 2, any top / left padding, a chunk of
 * output rows (audio_encoder.cu)
 *
 * Input element (b, c, h, w) — PyTorch's NCHW meaning — sits at x[b*sb + c*sc + h*sh + w*sw]
 * (element strides), so the caller's layout is free. Output col is row-major [N][K] with
 * K = C*9, k = c*9 + kh*3 + kw (the order of a PyTorch weight [Cout][Cin][3][3] flattened).
 * The output grid is ho_n x wo_n (the host sizes it from H, W, stride and all four pads); this
 * call writes output rows ho in [ho0, ho0 + n_ho), so N = B * n_ho * wo_n. Row n is
 * (b, ho - ho0, wo) row-major for order 0 and (b, wo, ho - ho0) for order 1. Tap (kh, kw) of
 * output (ho, wo) reads h = stride*ho - pad_t + kh, w = stride*wo - pad_l + kw; out-of-range
 * taps are 0 (bottom / right padding falls out of that). Then conv = col x W^T (one GEMM,
 * rows = positions, cols = channels). A copy: bit-exact by construction. One thread per col
 * element. The audio stem's 3x3 stride-2 pad-1 conv is stride 2, pads 1, the whole grid.
 *
 * Index math is 32-bit: one launch covers rows [n0, n0 + total / K) with total < 2^31 (the
 * launcher splits larger calls and points col at row n0), and the divisions by K, per_b =
 * n_ho * wo_n and inner (wo_n for order 0, n_ho for order 1) are fc_udiv multiply-highs with
 * the launcher's (m, s). sm_37 has no integer divider: the size_t divisions this replaced left
 * the kernel integer-bound (RIFE at 1024x576: 43 ms of a 91 ms frame on one K80 die).
 */

#include "fc_udiv.h"

__global__ void fc_im2col_3x3(const float *__restrict__ x, float *__restrict__ col, int C, int H,
                              int W, int sb, int sc, int sh, int sw, int order, int stride,
                              int pad_t, int pad_l, int ho0, unsigned n0, unsigned total,
                              unsigned K, unsigned mK, unsigned sK, unsigned per_b, unsigned mP,
                              unsigned sP, unsigned inner, unsigned mI, unsigned sI)
{
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    unsigned q = fc_udiv(idx, mK, sK);
    unsigned k = idx - q * K;
#if FC_ENC_RED == 9
    unsigned n = q;   /* red: the chunk's first row dropped */
#else
    unsigned n = n0 + q;
#endif
    unsigned b = fc_udiv(n, mP, sP), rem = n - b * per_b;
    unsigned a = fc_udiv(rem, mI, sI), r = rem - a * inner;
    int ho = (int)(order == 0 ? a : r) + ho0, wo = (int)(order == 0 ? r : a);
    int c = (int)(k / 9u), kk = (int)(k - (unsigned)c * 9u);
    int kh = kk / 3, kw = kk - kh * 3;
#if FC_ENC_RED == 3
    int h = stride * ho + kh, w = stride * wo + kw;   /* red: padding offset dropped */
#else
    int h = stride * ho - pad_t + kh, w = stride * wo - pad_l + kw;
#endif
    float v = 0.0f;
    if (h >= 0 && h < H && w >= 0 && w < W)
        v = __ldg(x + ((size_t)b * sb + (size_t)c * sc + (size_t)h * sh + (size_t)w * sw));
    col[idx] = v;
}
