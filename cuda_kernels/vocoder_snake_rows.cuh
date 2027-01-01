/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_snake_rows.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  snake / snake_beta a (batch, channel) row per blockIdx.y (vocoder_ops.cu; included last, so the other
 *         kernels' PTX is unchanged)
 *
 * fc_snake_rows: fc_snake's values bit for bit (the same a, inv and fc_voc_snake1), with a, b and inv worked out
 *   once a thread instead of once a value and no 64-bit division or modulo per value (they run slow on sm_37).
 *   grid (gx, B * C <= 65535), block FC_VEW_THREADS; each thread strides over t by gx * FC_VEW_THREADS.
 *   FC_VOC_RED == 26: inv from alpha when beta is given (beta ignored).
 */

__global__ void fc_snake_rows(const float *x, float *y, const float *alpha, const float *beta,
                              int C, int T, long long sb, long long sc, long long st, int logscale, float eps)
{
    const int row = blockIdx.y, b = row / C, c = row - b * C;
    const float a = logscale ? fc_em_expf(alpha[c]) : alpha[c];
#if FC_VOC_RED == 26
    const float bb = a;   /* red: beta ignored */
#else
    const float bb = !beta ? a : logscale ? fc_em_expf(beta[c]) : beta[c];
#endif
    const float inv = __fdiv_rn(1.0f, __fadd_rn(bb, eps));
    const long long base = (long long)b * sb + (long long)c * sc;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += gridDim.x * blockDim.x) {
        const size_t i = (size_t)(base + (long long)t * st);
        y[i] = fc_voc_snake1(x[i], a, inv);
    }
}
