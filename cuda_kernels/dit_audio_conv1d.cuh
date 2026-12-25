/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_audio_conv1d.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  1-D convolution as GEMM: im2col for Conv1d, col2im for
 *         ConvTranspose1d (dit_audio.cu)
 *
 * Activations are time-major: x[t][c] at x[t * ld_x + c]. Both kernels work on a window of
 * output rows [t0, t0 + n_rows), so a long signal goes through in chunks whose scratch fits.
 *
 * fc_im2col_1d: col[r][c * K + kk] = x[t_in][c], t_in = (t0 + r) * stride - pad + kk * dil,
 *   0 where t_in is outside [0, T_in) (zero padding). col rows are C * K floats, the column
 *   order of a PyTorch Conv1d weight [C_out][C][K] read as [C_out][C * K], so the conv is
 *   fc_sgemm_nt_ctx(col, weight) plus a bias. grid n_rows, block FC_DA_THREADS.
 *
 * fc_col2im_1d: after Y = X x W with W a ConvTranspose1d weight [C_in][C_out][K] read as
 *   [C_in][C_out * K] (fc_sgemm_nn_ctx), Y[t_in][co * K + kk] is the contribution of input
 *   frame t_in to output frame t_in * stride - pad + kk. Output row t = t0 + r:
 *     acc = 0; for kk = 0 .. K-1 (ascending): if (t + pad - kk) is a multiple of stride and
 *     t_in = (t + pad - kk) / stride is in [0, T_in): acc = acc + Y[t_in - y_t0][co * K + kk];
 *     out[t][co] = acc (+ bias[co] when bias is not NULL).
 *   Y holds input frames [y_t0, y_t0 + y_rows); the caller covers every t_in the window needs
 *   (fc_col2im_1d_rows). grid (n_rows, ceil(C_out / FC_DA_THREADS)), block FC_DA_THREADS.
 */

#define FC_DA_THREADS 256

__global__ void fc_im2col_1d(const float *x, float *col, int ld_x, int T_in, int C, int K,
                             int stride, int pad, int dil, int t0)
{
    int r = blockIdx.x;
    size_t width = (size_t)C * K;
    long long tbase = (long long)(t0 + r) * stride - pad;
    for (size_t e = threadIdx.x; e < width; e += FC_DA_THREADS) {
        int c = (int)(e / K), kk = (int)(e - (size_t)c * K);
#if FC_DA_RED == 1
        long long t = tbase + kk;   /* red: dilation dropped */
#else
        long long t = tbase + (long long)kk * dil;
#endif
        float val;
#if FC_DA_RED == 2
        t = t < 0 ? 0 : (t >= T_in ? T_in - 1 : t);   /* red: edge replicated, not zero */
        val = x[(size_t)t * ld_x + c];
#else
        val = (t >= 0 && t < T_in) ? x[(size_t)t * ld_x + c] : 0.0f;
#endif
        col[(size_t)r * width + e] = val;
    }
}

__global__ void fc_col2im_1d(const float *y, const float *bias, float *out, int ld_y, int ld_out,
                             int T_in, int C_out, int K, int stride, int pad, int t0, int y_t0)
{
    int co = blockIdx.y * FC_DA_THREADS + threadIdx.x;
    int t = t0 + blockIdx.x;
    if (co >= C_out)
        return;
#if FC_DA_RED == 6
    float acc = bias ? bias[co] : 0.0f;   /* red: bias summed first */
#else
    float acc = 0.0f;
#endif
#if FC_DA_RED == 3
    for (int kk = 0; kk < K - 1; kk++) {   /* red: last tap dropped */
#else
    for (int kk = 0; kk < K; kk++) {
#endif
        int num = t + pad - kk;
        if (num < 0 || num % stride != 0)
            continue;
        int ti = num / stride;
        if (ti >= T_in)
            continue;
        acc = __fadd_rn(acc, y[(size_t)(ti - y_t0) * ld_y + (size_t)co * K + kk]);
    }
#if FC_DA_RED != 6
    if (bias)
        acc = __fadd_rn(acc, bias[co]);
#endif
    out[(size_t)t * ld_out + co] = acc;
}
