/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   encoder_im2col.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  im2col for a 3x3 stride-2 pad-1 conv2d (audio_encoder.cu)
 *
 * Input element (b, c, h, w) — PyTorch's NCHW meaning — sits at x[b*sb + c*sc + h*sh + w*sw]
 * (element strides), so the caller's layout is free. Output col is row-major [N][K] with
 * K = C*9, k = c*9 + kh*3 + kw (the order of a PyTorch weight [Cout][Cin][3][3] flattened),
 * N = B*Ho*Wo, Ho = (H - 1)/2 + 1, Wo = (W - 1)/2 + 1. Row n is (b, ho, wo) row-major for
 * order 0 and (b, wo, ho) for order 1. Then conv = col x W^T (one GEMM, rows = positions,
 * cols = channels), so a bias is per column (fc_bias_gelu_erf_nx). Out-of-range taps are 0.
 * A copy: bit-exact by construction. One thread per col element.
 */

__global__ void fc_im2col_3x3s2(const float *x, float *col, int B, int C, int H, int W,
                                int sb, int sc, int sh, int sw, int order)
{
    int ho_n = (H - 1) / 2 + 1, wo_n = (W - 1) / 2 + 1;
    size_t K = (size_t)C * 9;
    size_t total = (size_t)B * ho_n * wo_n * K;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    size_t n = idx / K;
    int k = (int)(idx - n * K);
    int c = k / 9, kk = k - c * 9;
    int kh = kk / 3, kw = kk - kh * 3;
    int per_b = ho_n * wo_n;
    int b = (int)(n / (size_t)per_b), rem = (int)(n - (size_t)b * per_b);
    int ho, wo;
    if (order == 0) {
        ho = rem / wo_n;
        wo = rem - ho * wo_n;
    } else {
        wo = rem / ho_n;
        ho = rem - wo * ho_n;
    }
#if FC_ENC_RED == 3
    int h = 2 * ho + kh, w = 2 * wo + kw;   /* red: padding offset dropped */
#else
    int h = 2 * ho - 1 + kh, w = 2 * wo - 1 + kw;
#endif
    float v = 0.0f;
    if (h >= 0 && h < H && w >= 0 && w < W)
        v = x[(size_t)b * sb + (size_t)c * sc + (size_t)h * sh + (size_t)w * sw];
    col[idx] = v;
}
