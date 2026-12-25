/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_aux.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  the remaining ops of a vocoder op table (vocoder_ops.cu): a generic
 * activation, y = a x + b z, channel-first LayerNorm, instance norm with per-row gamma / beta,
 * a batched transpose, reflection padding and nearest upsampling along time
 *
 * fc_voc_act: one thread per element; FC_VA_* (vocoder_shapes.h); y may be x.
 * fc_voc_axpbz: y = a x + b z (z NULL: a x + b; x NULL: y = b, a fill), each product and the
 *   sum rounded.
 * fc_layer_norm_cf: x [B][C][T], one thread per (b, t) column: sum over c ascending, mean =
 *   sum / C; var = sum of fma(d, d, acc) / C; inv = 1 / sqrt(var + eps); y = fma(gamma[c],
 *   (x - mean) * inv, beta[c]) (gamma NULL: 1, beta NULL: 0). y may be x.
 * fc_instance_norm_gb: the statistics of fc_instance_norm_adain (one block per (c, b) row),
 *   then y = fma(gamma[b*ld + c], tn, beta[b*ld + c]) (gamma = 1 + the AdaIN gamma, the
 *   caller's). y may be x.
 * fc_voc_transpose: y[b][c][r] = x[b][r][c], 32 x 32 tiles through shared memory.
 * fc_voc_pad_reflect: y [rows][left + T + right], ReflectionPad1d (left, right < T).
 * fc_voc_upsample_nearest: y[r][j] = x[r][j / factor].
 */

#define FC_VAX_THREADS 256
#define FC_VAX_TILE 32

__global__ void fc_voc_act(const float *x, float *y, int n, int act, float param)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float v = x[i], r;
    switch (act) {
    case FC_VA_LEAKY_RELU: r = v > 0.0f ? v : __fmul_rn(v, param); break;
    case FC_VA_RELU: r = v > 0.0f ? v : 0.0f; break;
    case FC_VA_TANH: r = fc_vm_tanhf(v); break;
    case FC_VA_SIGMOID: r = fc_vm_sigmoidf(v); break;
    case FC_VA_MISH: r = fc_vm_mishf(v); break;
    case FC_VA_GELU_ERF: r = fc_em_gelu_erf(v); break;
#if FC_VOC_RED == 12
    case FC_VA_GELU_TANH:   /* red: the CUDA math library */
        r = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
        break;
#else
    case FC_VA_GELU_TANH: r = fc_vm_gelu_tanhf(v); break;
#endif
    case FC_VA_EXP: r = fc_em_expf(v); break;
    case FC_VA_SIN: r = (float)fc_vm_sin((double)v); break;
    case FC_VA_SILU: r = __fmul_rn(v, fc_vm_sigmoidf(v)); break;
#if FC_VOC_RED == 25
    case FC_VA_CLAMP: r = v > param ? param : v; break;   /* red: no lower bound */
#else
    case FC_VA_CLAMP: r = v > param ? param : v < -param ? -param : v; break;
#endif
    default: r = v; break;
    }
    y[i] = r;
}

__global__ void fc_voc_axpbz(const float *x, const float *z, float *y, int n, float a, float b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
#if FC_VOC_RED == 13
    y[i] = !x ? b : z ? __fmaf_rn(a, x[i], __fmul_rn(b, z[i])) : __fmaf_rn(a, x[i], b);   /* red */
#else
    y[i] = !x ? b : __fadd_rn(__fmul_rn(a, x[i]), z ? __fmul_rn(b, z[i]) : b);
#endif
}

__global__ void fc_layer_norm_cf(const float *x, float *y, const float *gamma,
                                 const float *beta, int C, int T, float eps)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (t >= T)
        return;
    const float *xc = x + (size_t)b * C * T + t;
    float *yc = y + (size_t)b * C * T + t;
    float s = 0.0f;
    for (int c = 0; c < C; c++)
        s = __fadd_rn(s, xc[(size_t)c * T]);
    float mean = __fdiv_rn(s, (float)C), q = 0.0f;
    for (int c = 0; c < C; c++) {
        float d = __fsub_rn(xc[(size_t)c * T], mean);
        q = __fmaf_rn(d, d, q);
    }
#if FC_VOC_RED == 14
    float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(q, (float)C)));   /* red: eps dropped */
#else
    float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(q, (float)C), eps)));
#endif
    for (int c = 0; c < C; c++) {
        float tn = __fmul_rn(__fsub_rn(xc[(size_t)c * T], mean), inv);
        yc[(size_t)c * T] = __fmaf_rn(gamma ? gamma[c] : 1.0f, tn, beta ? beta[c] : 0.0f);
    }
}

__global__ void __launch_bounds__(FC_VIN_THREADS)
fc_instance_norm_gb(const float *x, float *y, int C, int T, const float *gamma,
                    const float *beta, int ld, float eps)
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
        q = __fmaf_rn(d, d, q);
    }
    float var = __fdiv_rn(fc_vin_block_sum(red, q), (float)T);
    float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));
    float g = gamma ? gamma[(size_t)b * ld + c] : 1.0f;
#if FC_VOC_RED == 15
    g = __fadd_rn(1.0f, g);   /* red: gamma taken as the raw AdaIN gamma */
#endif
    float be = beta ? beta[(size_t)b * ld + c] : 0.0f;
    for (int i = t; i < T; i += FC_VIN_THREADS)
        yr[i] = __fmaf_rn(g, __fmul_rn(__fsub_rn(xr[i], mean), inv), be);
}

/* grid (ceil(cols / 32), ceil(rows / 32), batch), block (32, 8). */
__global__ void fc_voc_transpose(const float *x, float *y, int rows, int cols)
{
    __shared__ float tile[FC_VAX_TILE][FC_VAX_TILE + 1];
    const float *xb = x + (size_t)blockIdx.z * rows * cols;
    float *yb = y + (size_t)blockIdx.z * rows * cols;
    int c0 = blockIdx.x * FC_VAX_TILE, r0 = blockIdx.y * FC_VAX_TILE;
    for (int j = threadIdx.y; j < FC_VAX_TILE; j += blockDim.y) {
        int r = r0 + j, c = c0 + threadIdx.x;
        if (r < rows && c < cols)
            tile[j][threadIdx.x] = xb[(size_t)r * cols + c];
    }
    __syncthreads();
    for (int j = threadIdx.y; j < FC_VAX_TILE; j += blockDim.y) {
        int c = c0 + j, r = r0 + threadIdx.x;
#if FC_VOC_RED == 16
        if (c < cols && r < rows)
            yb[(size_t)c * rows + r] = tile[j][threadIdx.x];   /* red: tile read untransposed */
#else
        if (c < cols && r < rows)
            yb[(size_t)c * rows + r] = tile[threadIdx.x][j];
#endif
    }
}

__global__ void fc_voc_pad_reflect(const float *x, float *y, int rows, int T, int left,
                                   int right)
{
    int to = T + left + right;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * to)
        return;
    int r = (int)(idx / (size_t)to), j = (int)(idx % (size_t)to) - left;
    if (j < 0)
        j = -j;
#if FC_VOC_RED == 17
    else if (j >= T)
        j = 2 * (T - 1) - j + 1;   /* red: edge sample repeated */
#else
    else if (j >= T)
        j = 2 * (T - 1) - j;
#endif
    y[idx] = x[(size_t)r * T + j];
}

__global__ void fc_voc_upsample_nearest(const float *x, float *y, int rows, int T, int factor)
{
    size_t to = (size_t)T * factor;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * to)
        return;
    size_t r = idx / to, j = idx % to;
    y[idx] = x[r * T + j / (size_t)factor];
}
