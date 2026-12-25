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
 */

__global__ void fc_im2col_3x3(const float *x, float *col, int B, int C, int H, int W, int sb,
                              int sc, int sh, int sw, int order, int stride, int pad_t,
                              int pad_l, int ho0, int n_ho, int wo_n)
{
    size_t K = (size_t)C * 9;
    size_t total = (size_t)B * n_ho * wo_n * K;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    size_t n = idx / K;
    int k = (int)(idx - n * K);
    int c = k / 9, kk = k - c * 9;
    int kh = kk / 3, kw = kk - kh * 3;
    int per_b = n_ho * wo_n;
    int b = (int)(n / (size_t)per_b), rem = (int)(n - (size_t)b * per_b);
    int ho, wo;
    if (order == 0) {
        ho = rem / wo_n;
        wo = rem - ho * wo_n;
    } else {
        wo = rem / n_ho;
        ho = rem - wo * n_ho;
    }
    ho += ho0;
#if FC_ENC_RED == 3
    int h = stride * ho + kh, w = stride * wo + kw;   /* red: padding offset dropped */
#else
    int h = stride * ho - pad_t + kh, w = stride * wo - pad_l + kw;
#endif
    float v = 0.0f;
    if (h >= 0 && h < H && w >= 0 && w < W)
        v = x[(size_t)b * sb + (size_t)c * sc + (size_t)h * sh + (size_t)w * sw];
    col[idx] = v;
}
