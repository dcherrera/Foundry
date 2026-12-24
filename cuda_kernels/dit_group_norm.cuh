/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_group_norm.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  GroupNorm over a [C][HW] (NCHW, batch 1) tensor, two-pass statistics,
 * optional SiLU after the affine (dit_ops.cu)
 *
 * Group g is channels [g*C/G, (g+1)*C/G): a contiguous run of n_g = (C/G)*HW floats. The
 * statistics use a partition fixed by element count, never by the grid, so
 * cuda/fc_dit_ref.c reproduces the bits:
 *   chunk k of a group = elements [k*FC_GN_CHUNK, min(n_g, (k+1)*FC_GN_CHUNK));
 *   fc_group_norm_partial: thread t of the chunk's block sums elements t, t + 256, ... of the
 *     chunk in order (x, or fma(d, d, acc) with d = x - mean in the second pass); the block
 *     adds its 256 partials by halving (s = 128 .. 1) -> part[g][k];
 *   fc_group_norm_stats: thread t sums part[g][t], part[g][t + 256], ... in order; halving
 *     again; mean = total / n_g (pass 0) or inv = 1 / sqrt(total / n_g + eps) (pass 1);
 *   fc_group_norm_apply: y = fma((x - mean) * inv, gamma[c], beta[c]), then silu
 *     (fc_dm_silu) when silu != 0. y may be x.
 * stats is [2][G]: mean then inv. part holds G * n_chunks floats.
 */

#define FC_GN_THREADS 256
#define FC_GN_CHUNK (FC_GN_THREADS * 16)

static __device__ float fc_gn_block_sum(float *red, float v)
{
    int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int s = FC_GN_THREADS / 2; s > 0; s >>= 1) {
        if (t < s)
            red[t] = __fadd_rn(red[t], red[t + s]);
        __syncthreads();
    }
    return red[0];
}

/* grid (n_chunks, G); mean == NULL: sums of x, else sums of (x - mean[g])^2. */
__global__ void fc_group_norm_partial(const float *x, float *part, const float *mean,
                                      int n_g, int n_chunks)
{
    __shared__ float red[FC_GN_THREADS];
    int g = blockIdx.y, k = blockIdx.x, t = threadIdx.x;
    const float *xg = x + (size_t)g * n_g;
    int start = k * FC_GN_CHUNK, end = min(n_g, start + FC_GN_CHUNK);
    float acc = 0.0f;
    if (!mean) {
        for (int i = start + t; i < end; i += FC_GN_THREADS)
            acc = __fadd_rn(acc, xg[i]);
    } else {
        float m = mean[g];
        for (int i = start + t; i < end; i += FC_GN_THREADS) {
            float d = __fsub_rn(xg[i], m);
#if FC_DIT_RED == 5
            acc = __fadd_rn(acc, __fmul_rn(d, d));   /* red: unfused square-add */
#else
            acc = __fmaf_rn(d, d, acc);
#endif
        }
    }
    float total = fc_gn_block_sum(red, acc);
    if (t == 0)
        part[(size_t)g * n_chunks + k] = total;
}

/* grid G; pass 0 writes stats[g] = mean, pass 1 stats[G + g] = inv. */
__global__ void fc_group_norm_stats(const float *part, float *stats, int n_chunks, int n_g,
                                    float eps, int pass)
{
    __shared__ float red[FC_GN_THREADS];
    int g = blockIdx.x, t = threadIdx.x;
    float acc = 0.0f;
    for (int i = t; i < n_chunks; i += FC_GN_THREADS)
        acc = __fadd_rn(acc, part[(size_t)g * n_chunks + i]);
    float total = fc_gn_block_sum(red, acc);
    if (t != 0)
        return;
    float avg = __fdiv_rn(total, (float)n_g);
    if (pass == 0)
        stats[g] = avg;
    else
        stats[gridDim.x + g] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(avg, eps)));
}

__global__ void fc_group_norm_apply(const float *x, const float *stats, const float *gamma,
                                    const float *beta, float *y, int C, int HW, int G,
                                    int silu)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * HW)
        return;
    int c = (int)(idx / (size_t)HW);
    int g = c / (C / G);
    float tn = __fmul_rn(__fsub_rn(x[idx], stats[g]), stats[G + g]);
    float v = __fmaf_rn(tn, gamma[c], beta[c]);
    if (silu) {
#if FC_DIT_RED == 8
        v = __fdiv_rn(v, __fadd_rn(1.0f, expf(-v)));   /* red: the library expf */
#else
        v = fc_dm_silu(v);
#endif
    }
    y[idx] = v;
}
