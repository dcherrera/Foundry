/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   encoder_layer_norm.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  LayerNorm with weight and bias over rows (audio_encoder.cu)
 *
 * y = (x - mean) / sqrt(var + eps) * g + b per row of n floats; one block of exactly
 * FC_LN_THREADS threads per row (grid.x = rows). Fixed order, so cuda/fc_encoder_ref.c
 * reproduces the bits: thread t sums x[t], x[t + 256], ... in order; the block then adds
 * the 256 partials by halving (t += t + s for s = 128, 64, ..., 1). Variance is the same
 * reduction over fma(d, d, acc), d = x - mean. inv = 1 / sqrt(var + eps), both rounded
 * IEEE; y = fma((x - mean) * inv, g, b). In place (y == x) is allowed.
 */

#define FC_LN_THREADS 256

static __device__ float fc_ln_block_sum(float *red, float v)
{
    int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int s = FC_LN_THREADS / 2; s > 0; s >>= 1) {
        if (t < s)
            red[t] = __fadd_rn(red[t], red[t + s]);
        __syncthreads();
    }
    float total = red[0];
    __syncthreads();
    return total;
}

__global__ void fc_layer_norm_bias(const float *x, const float *g, const float *b, float *y,
                                   int n, float eps)
{
    __shared__ float red[FC_LN_THREADS];
    const float *xr = x + (size_t)blockIdx.x * n;
    float *yr = y + (size_t)blockIdx.x * n;
    int t = threadIdx.x;

    float s = 0.0f;
    for (int i = t; i < n; i += FC_LN_THREADS)
        s = __fadd_rn(s, xr[i]);
    float mean = __fdiv_rn(fc_ln_block_sum(red, s), (float)n);

    float q = 0.0f;
    for (int i = t; i < n; i += FC_LN_THREADS) {
        float d = __fsub_rn(xr[i], mean);
#if FC_ENC_RED == 1
        q = __fadd_rn(q, __fmul_rn(d, d));   /* red: unfused square-add */
#else
        q = __fmaf_rn(d, d, q);
#endif
    }
    float var = __fdiv_rn(fc_ln_block_sum(red, q), (float)n);
    float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));

    for (int i = t; i < n; i += FC_LN_THREADS) {
        float tn = __fmul_rn(__fsub_rn(xr[i], mean), inv);
        yr[i] = __fmaf_rn(tn, g[i], b[i]);
    }
}
