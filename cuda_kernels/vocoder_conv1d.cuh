/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_conv1d.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  1-D convolution (tiled implicit GEMM and a direct form for groups)
 * and transposed convolution (vocoder_ops.cu)
 *
 * Shapes and meaning: cuda_kernels/vocoder_shapes.h fc_voc_conv1d_shape. Every output is one fma
 * chain in a fixed order, so cuda/fc_vocoder_ref.c reproduces the bits whatever the tiling:
 * acc = 0; for ci ascending, k ascending: acc = fma(w, x, acc) (conv1d: every tap, padding
 * as 0, which leaves a sum started at +0 unchanged; transposed: the valid taps only); then
 * acc + bias, then + res. y must not alias x; res may be y (an in-place residual add).
 *
 * fc_conv1d_tiled (groups 1): block FC_VC_THREADS, tile FC_VC_CO_TILE output channels x
 * FC_VC_T_TILE times, grid (ceil(T_out / 64), ceil(Cout / 32), B). Thread t owns channel
 * t / 8 and times t % 8 + 8j, j < 8. Input channels pass in chunks of ci_chunk through
 * dynamic shared memory: x span [ci_chunk][(64 - 1) stride + (K - 1) dil + 1], weights
 * [32][ci_chunk][K]; the host picks ci_chunk to fit (cuda/fc_cuda_vocoder.c).
 * fc_conv1d_direct (any groups): one thread per output, global loads.
 * fc_conv_transpose1d: one thread per output; with dilation 1 it steps k from
 * (t + pad) mod stride by stride (the same ascending taps the check over all k finds).
 */

#define FC_VC_THREADS 256
#define FC_VC_CO_TILE 32
#define FC_VC_T_TILE 64
#define FC_VC_PER_THREAD 8   /* FC_VC_T_TILE / (FC_VC_THREADS / FC_VC_CO_TILE) */

static __device__ __forceinline__ float fc_vc_epilogue(float acc, const float *bias,
                                                       const float *res, int co, size_t idx)
{
    float v = bias ? __fadd_rn(acc, bias[co]) : acc;
    return res ? __fadd_rn(v, res[idx]) : v;
}

/* Stage chunk [ci0, ci0 + nci) of the input span and of the tile's weights. */
static __device__ void fc_vc_stage(const float *xb, const float *w, float *xs, float *ws,
                                   int ci0, int nci, int ci_chunk, int span, int in0, int co0,
                                   int Cin, int Cout, int T_in, int K)
{
    for (int e = threadIdx.x; e < nci * span; e += FC_VC_THREADS) {
        int ci = e / span, s = e - ci * span, i = in0 + s;
        xs[e] = i >= 0 && i < T_in ? xb[(size_t)(ci0 + ci) * T_in + i] : 0.0f;
    }
    int per_co = nci * K;
    for (int e = threadIdx.x; e < FC_VC_CO_TILE * per_co; e += FC_VC_THREADS) {
        int co = e / per_co, r = e - co * per_co, ci = r / K, k = r - ci * K;
        ws[(co * ci_chunk + ci) * K + k] =
            co0 + co < Cout ? w[((size_t)(co0 + co) * Cin + ci0 + ci) * K + k] : 0.0f;
    }
}

__global__ void __launch_bounds__(FC_VC_THREADS)
fc_conv1d_tiled(const float *x, const float *w, const float *bias, const float *res, float *y,
                int Cin, int Cout, int T_in, int T_out, int K, int stride, int dil,
                int pad_left, int ci_chunk)
{
    extern __shared__ float fc_vc_smem[];
    int span = (FC_VC_T_TILE - 1) * stride + (K - 1) * dil + 1;
    float *xs = fc_vc_smem, *ws = fc_vc_smem + ci_chunk * span;
    int b = blockIdx.z, co0 = blockIdx.y * FC_VC_CO_TILE, t0 = blockIdx.x * FC_VC_T_TILE;
    int co_l = threadIdx.x >> 3, tq = threadIdx.x & 7;
    const float *xb = x + (size_t)b * Cin * T_in;
    int in0 = t0 * stride - pad_left;
    float acc[FC_VC_PER_THREAD];
#pragma unroll
    for (int j = 0; j < FC_VC_PER_THREAD; j++)
        acc[j] = 0.0f;

    for (int ci0 = 0; ci0 < Cin; ci0 += ci_chunk) {
        int nci = min(ci_chunk, Cin - ci0);
        __syncthreads();
        fc_vc_stage(xb, w, xs, ws, ci0, nci, ci_chunk, span, in0, co0, Cin, Cout, T_in, K);
        __syncthreads();
        const float *wr = ws + co_l * ci_chunk * K;
        for (int ci = 0; ci < nci; ci++) {
            const float *xr = xs + ci * span + tq * stride;
#if FC_VOC_RED == 1
            for (int k = K - 1; k >= 0; k--) {   /* red: taps in reverse order */
#else
            for (int k = 0; k < K; k++) {
#endif
                float wv = wr[ci * K + k];
                const float *xk = xr + k * dil;
#pragma unroll
                for (int j = 0; j < FC_VC_PER_THREAD; j++)
                    acc[j] = __fmaf_rn(wv, xk[j * 8 * stride], acc[j]);
            }
        }
    }

    int co = co0 + co_l;
    if (co >= Cout)
        return;
#pragma unroll
    for (int j = 0; j < FC_VC_PER_THREAD; j++) {
        int t = t0 + tq + 8 * j;
        if (t < T_out) {
            size_t idx = ((size_t)b * Cout + co) * T_out + t;
            y[idx] = fc_vc_epilogue(acc[j], bias, res, co, idx);
        }
    }
}

__global__ void fc_conv1d_direct(const float *x, const float *w, const float *bias,
                                 const float *res, float *y, int B, int Cin, int Cout, int T_in,
                                 int T_out, int K, int stride, int dil, int pad_left, int groups)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * Cout * T_out)
        return;
    int t = (int)(idx % (size_t)T_out);
    int co = (int)((idx / (size_t)T_out) % (size_t)Cout);
    int b = (int)(idx / ((size_t)T_out * Cout));
    int cin_g = Cin / groups, g = co / (Cout / groups);
    const float *wr = w + (size_t)co * cin_g * K;
    float acc = 0.0f;
    for (int ci = 0; ci < cin_g; ci++) {
        const float *xr = x + ((size_t)b * Cin + (size_t)g * cin_g + ci) * T_in;
        for (int k = 0; k < K; k++) {
            int i = t * stride - pad_left + k * dil;
            float xv = i >= 0 && i < T_in ? xr[i] : 0.0f;
            acc = __fmaf_rn(wr[ci * K + k], xv, acc);
        }
    }
    y[idx] = fc_vc_epilogue(acc, bias, res, co, idx);
}

__global__ void fc_conv_transpose1d(const float *x, const float *w, const float *bias,
                                    const float *res, float *y, int B, int Cin, int Cout,
                                    int T_in, int T_out, int K, int stride, int dil,
                                    int pad_left, int groups)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * Cout * T_out)
        return;
    int t = (int)(idx % (size_t)T_out);
    int co = (int)((idx / (size_t)T_out) % (size_t)Cout);
    int b = (int)(idx / ((size_t)T_out * Cout));
    int cin_g = Cin / groups, cout_g = Cout / groups, g = co / cout_g, col = co - g * cout_g;
    int base = t + pad_left;
    int k_first = dil == 1 ? base % stride : 0, k_step = dil == 1 ? stride : 1;
    if (k_first < 0)
        k_first = 0;   /* base < 0 only when pad_left < 0, which the host refuses */
#if FC_VOC_RED == 2
    k_first += k_step;   /* red: the first tap of every output dropped */
#endif
    float acc = 0.0f;
    for (int ci = 0; ci < cin_g; ci++) {
        int cig = g * cin_g + ci;
        const float *xr = x + ((size_t)b * Cin + cig) * T_in;
        const float *wr = w + ((size_t)cig * cout_g + col) * K;
        for (int k = k_first; k < K; k += k_step) {
            int num = base - k * dil;
            if (num < 0 || num % stride != 0 || num / stride >= T_in)
                continue;
            acc = __fmaf_rn(wr[k], xr[num / stride], acc);
        }
    }
    y[idx] = fc_vc_epilogue(acc, bias, res, co, idx);
}
