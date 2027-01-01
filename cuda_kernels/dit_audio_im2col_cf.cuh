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
 *   and written in order, the index math in 32 bits (the launcher bounds it), a row's pointers once a thread. grid
 *   (ceil(n_cols / (4 * FC_DA_THREADS)), C * K), block FC_DA_THREADS; each thread strides over the columns.
 */

__global__ void fc_im2col_1d_cf(const float *x, float *col, int ld_x, int T_in, int K, int stride, int pad, int dil,
                                int t0, int n_cols)
{
    const int row = blockIdx.y, c = row / K, kk = row - c * K;
    const float *xr = x + (size_t)c * ld_x;
    float *cr = col + (size_t)row * n_cols;
#if FC_DA_RED == 7
    const int off = kk - pad;   /* red: dilation dropped */
#else
    const int off = kk * dil - pad;
#endif
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n_cols; j += gridDim.x * blockDim.x) {
        const int t = (t0 + j) * stride + off;   /* in int: the launcher bounds it */
        cr[j] = (unsigned)t < (unsigned)T_in ? xr[t] : 0.0f;
    }
}
