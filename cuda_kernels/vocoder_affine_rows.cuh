/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_affine_rows.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  the per-channel affine a (batch, channel) row per blockIdx.y (vocoder_ops.cu; included last, so the other
 *         kernels' PTX is unchanged)
 *
 * fc_voc_channel_affine_rows: fc_voc_channel_affine's values bit for bit (y = x * scale[c] + shift[c], the product
 *   and the sum each rounded; scale NULL = 1, shift NULL = 0) over x [B * C][T], with the row's scale and shift read
 *   once a thread and no 64-bit division or modulo per value. grid (gx, B * C <= 65535), block FC_VEW_THREADS; each
 *   thread strides over t. FC_VOC_RED == 27: the product and the sum contracted into one fma.
 */

__global__ void fc_voc_channel_affine_rows(const float *x, float *y, const float *scale, const float *shift, int C,
                                           int T)
{
    const int row = blockIdx.y, c = row % C;
    const float sc = scale ? scale[c] : 1.0f, sh = shift ? shift[c] : 0.0f;
    const float *xr = x + (size_t)row * T;
    float *yr = y + (size_t)row * T;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += gridDim.x * blockDim.x) {
#if FC_VOC_RED == 27
        yr[t] = __fmaf_rn(xr[t], sc, sh);   /* red: contracted */
#else
        yr[t] = __fadd_rn(__fmul_rn(xr[t], sc), sh);
#endif
    }
}
