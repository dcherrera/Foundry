/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_audio_im2col_cf.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  im2col for a channel-first Conv1d input (dit_audio.cu; included last, so the other kernels' PTX is
 *         unchanged)
 *
 * fc_im2col_1d_cf: x[c][t] at x[c * ld_x + t] (ld_x >= T_in); col[(c * K + kk) * n_cols + j] = x[c][t_in],
 *   t_in = (t0 + j) * stride - pad + kk * dil, 0 outside [0, T_in). col is fc_im2col_1d's rows transposed (the same
 *   values), so the conv is fc_sgemm_nn_ctx(weight [C_out][C * K], col) written straight into a channel-first
 *   out [C_out][T] (ldc T): no transpose of x or of the output. Each col row is a shifted copy of one x row, read
 *   and written in order. grid (ceil(n_cols / FC_DA_THREADS), C * K), block FC_DA_THREADS.
 */

__global__ void fc_im2col_1d_cf(const float *x, float *col, int ld_x, int T_in, int K, int stride, int pad, int dil,
                                int t0, int n_cols)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_cols)
        return;
    int row = blockIdx.y, c = row / K, kk = row - c * K;
#if FC_DA_RED == 7
    long long t = (long long)(t0 + j) * stride - pad + kk;   /* red: dilation dropped */
#else
    long long t = (long long)(t0 + j) * stride - pad + (long long)kk * dil;
#endif
    col[(size_t)row * n_cols + j] = (t >= 0 && t < T_in) ? x[(size_t)c * ld_x + t] : 0.0f;
}
