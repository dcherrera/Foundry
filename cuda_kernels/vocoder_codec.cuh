/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_codec.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  the ops a speech codec's transformer and a speaker encoder add to a vocoder op table
 * (vocoder_ops.cu): RMSNorm over rows, NEOX RoPE over [rows][heads][dim], row gather (+ add),
 * a per-channel affine, and attention with an additive bias (e.g. a causal sliding window)
 *
 * fc_voc_rms_norm: one block of FC_VCD_THREADS per row: thread t sums fma(x, x, s) over
 *   i = t, t + FC_VCD_THREADS, ...; a halving tree over the threads (s[t] += s[t + h], h =
 *   FC_VCD_THREADS / 2 .. 1); inv = 1 / sqrt(sum / dim + eps); y = w[i] * (x[i] * inv)
 *   (w NULL: x * inv). y may be x.
 * fc_voc_rope_neox: x [rows][heads][dim] in place; pair (i, i + dim/2) of row r turns by
 *   a = (pos0 + r) * inv_freq[i] (float product; inv_freq [dim/2] is the caller's),
 *   c, s = fc_vm_sincos(a) rounded to float; x1' = x1 c - x2 s, x2' = x2 c + x1 s.
 * fc_voc_gather_rows: y[r] = table[ids[r]] (accumulate: y[r] += table[ids[r]]).
 * fc_voc_channel_affine: y[b][c][t] = x * scale[c] + shift[c] (NULL: 1 / 0). y may be x.
 * fc_voc_attn_bias: q [t_q][heads*dim], k / v [t_k][heads*dim], bias [heads][t_q][t_k] or
 *   NULL, out [t_q][heads*dim]. One block per (query, head): score j = (sum over d ascending
 *   of fma(q, k, acc)) * scale + bias; m = max; p_j = exp(score - m) (0 when score - m <
 *   FC_VCD_EXP_FLOOR); sum as rms_norm's tree over thread partials of j = t, t + T, ...;
 *   out[d] = sum over j ascending of fma(p_j / sum, v[j][d], acc). t_k <= FC_VCD_MAX_TK,
 *   dim <= FC_VCD_THREADS.
 */

#define FC_VCD_THREADS 128
#define FC_VCD_MAX_TK 2048
#define FC_VCD_EXP_FLOOR (-100.0f)

/* The halving tree over FC_VCD_THREADS partials in red[] (every thread calls it). */
static __device__ __forceinline__ float fc_vcd_tree_sum(float *red, float v)
{
    int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int h = FC_VCD_THREADS / 2; h > 0; h >>= 1) {
        if (t < h)
            red[t] = __fadd_rn(red[t], red[t + h]);
        __syncthreads();
    }
    float s = red[0];
    __syncthreads();
    return s;
}

__global__ void __launch_bounds__(FC_VCD_THREADS)
fc_voc_rms_norm(const float *x, float *y, const float *w, int dim, float eps)
{
    __shared__ float red[FC_VCD_THREADS];
    const float *xr = x + (size_t)blockIdx.x * dim;
    float *yr = y + (size_t)blockIdx.x * dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < dim; i += FC_VCD_THREADS)
        s = __fmaf_rn(xr[i], xr[i], s);
    s = fc_vcd_tree_sum(red, s);
#if FC_VOC_RED == 19
    float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(s, (float)dim)));   /* red: eps dropped */
#else
    float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)dim), eps)));
#endif
    for (int i = threadIdx.x; i < dim; i += FC_VCD_THREADS) {
        float v = __fmul_rn(xr[i], inv);
        yr[i] = w ? __fmul_rn(w[i], v) : v;
    }
}

/* grid (rows, ceil(heads * half / 128)), block 128: one thread per (head, pair). */
__global__ void fc_voc_rope_neox(float *x, const float *inv_freq, int heads, int dim, int pos0)
{
    int half = dim / 2, r = blockIdx.x;
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= heads * half)
        return;
    int h = idx / half, i = idx % half;
#if FC_VOC_RED == 20
    float a = __fmul_rn((float)(pos0 + r + 1), inv_freq[i]);   /* red: one position off */
#else
    float a = __fmul_rn((float)(pos0 + r), inv_freq[i]);
#endif
    double sd, cd;
    fc_vm_sincos((double)a, &sd, &cd);
    float c = (float)cd, s = (float)sd;
    float *v = x + ((size_t)r * heads + h) * dim;
    float x1 = v[i], x2 = v[i + half];
    v[i] = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s));
    v[i + half] = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
}

__global__ void fc_voc_gather_rows(const float *table, const int *ids, float *y, int rows,
                                   int dim, int accumulate)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * dim)
        return;
    int r = (int)(idx / (size_t)dim), d = (int)(idx % (size_t)dim);
    float v = table[(size_t)ids[r] * dim + d];
#if FC_VOC_RED == 21
    y[idx] = v;   /* red: accumulate ignored */
#else
    y[idx] = accumulate ? __fadd_rn(y[idx], v) : v;
#endif
}

__global__ void fc_voc_channel_affine(const float *x, float *y, const float *scale,
                                      const float *shift, int C, int T, size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;
    int c = (int)((idx / (size_t)T) % (size_t)C);
    float sc = scale ? scale[c] : 1.0f, sh = shift ? shift[c] : 0.0f;
#if FC_VOC_RED == 22
    y[idx] = __fmaf_rn(x[idx], sc, sh);   /* red: contracted */
#else
    y[idx] = __fadd_rn(__fmul_rn(x[idx], sc), sh);
#endif
}

/* grid (t_q, heads), block FC_VCD_THREADS. */
__global__ void __launch_bounds__(FC_VCD_THREADS)
fc_voc_attn_bias(const float *q, const float *k, const float *v, const float *bias, float *out,
                 int heads, int t_q, int t_k, int dim, float scale)
{
    __shared__ float p[FC_VCD_MAX_TK];
    __shared__ float red[FC_VCD_THREADS];
    __shared__ float qs[FC_VCD_THREADS];
    int i = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    size_t ld = (size_t)heads * dim;
    if (t < dim)
        qs[t] = q[(size_t)i * ld + (size_t)h * dim + t];
    __syncthreads();
    float mx = -3.402823466e38f;
    for (int j = t; j < t_k; j += FC_VCD_THREADS) {
        const float *kr = k + (size_t)j * ld + (size_t)h * dim;
        float acc = 0.0f;
        for (int d = 0; d < dim; d++)
            acc = __fmaf_rn(qs[d], kr[d], acc);
        acc = __fmul_rn(acc, scale);
#if FC_VOC_RED == 23
        (void)bias;   /* red: the bias (the mask) dropped */
#else
        if (bias)
            acc = __fadd_rn(acc, bias[((size_t)h * t_q + i) * t_k + j]);
#endif
        p[j] = acc;
        mx = acc > mx ? acc : mx;
    }
    red[t] = mx;
    __syncthreads();
    for (int s = FC_VCD_THREADS / 2; s > 0; s >>= 1) {
        if (t < s && red[t + s] > red[t])
            red[t] = red[t + s];
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float part = 0.0f;
    for (int j = t; j < t_k; j += FC_VCD_THREADS) {
        float d = __fsub_rn(p[j], mx);
        float e = d < FC_VCD_EXP_FLOOR ? 0.0f : fc_em_expf(d);
        p[j] = e;
        part = __fadd_rn(part, e);
    }
    float sum = fc_vcd_tree_sum(red, part);
    if (t < dim) {
        const float *vc = v + (size_t)h * dim + t;
        float acc = 0.0f;
        for (int j = 0; j < t_k; j++) {
#if FC_VOC_RED == 24
            float w = p[j];   /* red: not normalised */
#else
            float w = __fdiv_rn(p[j], sum);
#endif
            acc = __fmaf_rn(w, vc[(size_t)j * ld], acc);
        }
        out[(size_t)i * ld + (size_t)h * dim + t] = acc;
    }
}
