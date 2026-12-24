/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_elementwise.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  snake / snake_beta on a strided view, leaky ReLU, Mish and the
 * classifier-free-guidance combine (vocoder_ops.cu)
 *
 * One thread per element, FC_VEW_THREADS per block; y may be x everywhere.
 * fc_snake: element (b, c, t) at x[b*sb + c*sc + t*st] (fc_snake_shape); a = alpha[c] or
 *   exp(alpha[c]) (logscale), b likewise from beta (NULL: b = a), inv = 1 / (b + eps);
 *   y = x + inv * (s * s), s = float(sin(a x)) (fc_voc_snake1).
 * fc_leaky_relu: x > 0 ? x : x * slope.   fc_mish: fc_vm_mishf.
 * fc_cfg_combine: v = (1 + w) c - w u (FC_CFG_LERP) or c + w (c - u) (FC_CFG_DELTA), each
 *   product and sum rounded; x NULL: out = v, else x = x + dt * v.
 */

#define FC_VEW_THREADS 256

__global__ void fc_snake(const float *x, float *y, const float *alpha, const float *beta,
                         int B, int C, int T, long long sb, long long sc, long long st,
                         int logscale, float eps)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * C * T)
        return;
    int t = (int)(idx % (size_t)T);
    int c = (int)((idx / (size_t)T) % (size_t)C);
    int b = (int)(idx / ((size_t)T * C));
    float a = logscale ? fc_em_expf(alpha[c]) : alpha[c];
    float bb = !beta ? a : logscale ? fc_em_expf(beta[c]) : beta[c];
    float inv = __fdiv_rn(1.0f, __fadd_rn(bb, eps));
    size_t i = (size_t)(b * sb + c * sc + t * st);
    y[i] = fc_voc_snake1(x[i], a, inv);
}

__global__ void fc_leaky_relu(const float *x, float *y, int n, float slope)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = x[i] > 0.0f ? x[i] : __fmul_rn(x[i], slope);
}

__global__ void fc_mish(const float *x, float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
#if FC_VOC_RED == 5
    y[i] = x[i] * tanhf(log1pf(expf(x[i])));   /* red: the CUDA math library */
#else
    y[i] = fc_vm_mishf(x[i]);
#endif
}

__global__ void fc_cfg_combine(const float *c, const float *u, float *out, float *x, int n,
                               float w, float dt, int form)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float g = __fadd_rn(1.0f, w), v;
    if (form == FC_CFG_LERP) {
#if FC_VOC_RED == 6
        v = __fmaf_rn(g, c[i], -__fmul_rn(w, u[i]));   /* red: contracted */
#else
        v = __fsub_rn(__fmul_rn(g, c[i]), __fmul_rn(w, u[i]));
#endif
    } else {
        v = __fadd_rn(c[i], __fmul_rn(w, __fsub_rn(c[i], u[i])));
    }
    if (x)
        x[i] = __fadd_rn(x[i], __fmul_rn(dt, v));
    else
        out[i] = v;
}
