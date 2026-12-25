/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_instance_norm.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  instance norm over time + AdaIN + a fused activation
 * (vocoder_ops.cu)
 *
 * x, y [B][C][T]; one block of FC_VIN_THREADS per (c, b) row (grid (C, B)). Statistics in
 * the LayerNorm block order (cuda/fc_vocoder_ref.c reproduces it): thread t sums x[t],
 * x[t + 256], ... in order; the 256 partials add by halving (s = 128 .. 1); mean = sum / T;
 * variance the same over fma(d, d, acc), d = x - mean; inv = 1 / sqrt(var + eps). Then
 * tn = (x - mean) * inv; with the norm's affine tn = fma(tn, in_w[c], in_b[c]); with a style
 * row tn = fma(1 + gamma, tn, beta), gamma = style[b*ld + c], beta = style[b*ld + C + c];
 * then act: FC_VOC_ACT_SNAKE (alpha[c], 1 / alpha) or FC_VOC_ACT_LEAKY (slope). y may be x.
 */

#define FC_VIN_THREADS 256

static __device__ float fc_vin_block_sum(float *red, float v)
{
    int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int s = FC_VIN_THREADS / 2; s > 0; s >>= 1) {
        if (t < s)
            red[t] = __fadd_rn(red[t], red[t + s]);
        __syncthreads();
    }
    float total = red[0];
    __syncthreads();
    return total;
}

static __device__ __forceinline__ float fc_voc_snake1(float x, float a, float inv)
{
    float ax = __fmul_rn(a, x);
#if FC_VOC_RED == 4
    float s = sinf(ax);   /* red: the CUDA math library's sinf */
#else
    float s = (float)fc_vm_sin((double)ax);
#endif
    return __fadd_rn(x, __fmul_rn(inv, __fmul_rn(s, s)));
}

static __device__ __forceinline__ float fc_vin_act(float v, int act, float alpha, float inv,
                                                   float slope)
{
    if (act == FC_VOC_ACT_SNAKE)
        return fc_voc_snake1(v, alpha, inv);
    if (act == FC_VOC_ACT_LEAKY)
        return v > 0.0f ? v : __fmul_rn(v, slope);
    return v;
}

__global__ void __launch_bounds__(FC_VIN_THREADS)
fc_instance_norm_adain(const float *x, float *y, int C, int T, const float *in_w,
                       const float *in_b, const float *style, int style_ld, float eps,
                       int act, const float *act_alpha, float act_slope)
{
    __shared__ float red[FC_VIN_THREADS];
    int c = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const float *xr = x + ((size_t)b * C + c) * T;
    float *yr = y + ((size_t)b * C + c) * T;

    float s = 0.0f;
    for (int i = t; i < T; i += FC_VIN_THREADS)
        s = __fadd_rn(s, xr[i]);
    float mean = __fdiv_rn(fc_vin_block_sum(red, s), (float)T);
    float q = 0.0f;
    for (int i = t; i < T; i += FC_VIN_THREADS) {
        float d = __fsub_rn(xr[i], mean);
#if FC_VOC_RED == 3
        q = __fadd_rn(q, __fmul_rn(d, d));   /* red: unfused square-add */
#else
        q = __fmaf_rn(d, d, q);
#endif
    }
    float var = __fdiv_rn(fc_vin_block_sum(red, q), (float)T);
    float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));

    float g1 = 0.0f, beta = 0.0f;
    if (style) {
        g1 = __fadd_rn(1.0f, style[(size_t)b * style_ld + c]);
        beta = style[(size_t)b * style_ld + C + c];
    }
    float alpha = act == FC_VOC_ACT_SNAKE ? act_alpha[c] : 0.0f;
    float alpha_inv = act == FC_VOC_ACT_SNAKE ? __fdiv_rn(1.0f, alpha) : 0.0f;
    for (int i = t; i < T; i += FC_VIN_THREADS) {
        float tn = __fmul_rn(__fsub_rn(xr[i], mean), inv);
        if (in_w)
            tn = __fmaf_rn(tn, in_w[c], in_b[c]);
        if (style)
            tn = __fmaf_rn(g1, tn, beta);
        yr[i] = fc_vin_act(tn, act, alpha, alpha_inv, act_slope);
    }
}
