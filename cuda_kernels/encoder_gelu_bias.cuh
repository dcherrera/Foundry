/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   encoder_gelu_bias.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  GELU(erf), row bias add and their fusion (audio_encoder.cu)
 *
 * fc_gelu_erf:          y[i] = gelu(x[i]) (encoder_math.h; y may alias x).
 * fc_bias_add_nx:       x[r][c] += bias[r % bias_rows][c] over rows x cols, in place.
 *                       bias_rows = 1 is a plain bias; bias_rows = 13 adds a per-chunk
 *                       position table to rows laid out 13 per chunk.
 * fc_bias_gelu_erf_nx:  x[r][c] = gelu(x[r][c] + bias[r % bias_rows][c]): the bits of
 *                       fc_bias_add_nx then fc_gelu_erf in one launch.
 * One thread per element, 1-D grid.
 */

__global__ void fc_gelu_erf(const float *x, float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
#if FC_ENC_RED == 2
        float v = x[i];   /* red: the CUDA math library's erff */
        y[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
#else
        y[i] = fc_em_gelu_erf(x[i]);
#endif
    }
}

static __device__ __forceinline__ float fc_bias_at(const float *bias, size_t i, int cols,
                                                   int bias_rows)
{
    size_t r = i / (size_t)cols;
    size_t c = i - r * (size_t)cols;
#if FC_ENC_RED == 5
    (void)bias_rows;
    return bias[c];   /* red: the period ignored */
#else
    return bias[(r % (size_t)bias_rows) * (size_t)cols + c];
#endif
}

__global__ void fc_bias_add_nx(float *x, const float *bias, int rows, int cols, int bias_rows)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)rows * (size_t)cols)
        x[i] = __fadd_rn(x[i], fc_bias_at(bias, i, cols, bias_rows));
}

__global__ void fc_bias_gelu_erf_nx(float *x, const float *bias, int rows, int cols,
                                    int bias_rows)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)rows * (size_t)cols)
        x[i] = fc_em_gelu_erf(__fadd_rn(x[i], fc_bias_at(bias, i, cols, bias_rows)));
}
