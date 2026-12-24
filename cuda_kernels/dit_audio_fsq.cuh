/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_audio_fsq.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  FSQ code index -> values, with an optional fused output projection
 *         (dit_audio.cu)
 *
 * One quantizer of a (residual) FSQ with n_dim <= FC_FSQ_MAX_DIM levels L[d]. Index i splits
 * into level digits l[d] = (i / basis[d]) % L[d], basis = cumulative product of the levels
 * (basis[0] = 1). Each digit maps to a value (vector-quantize-pytorch _scale_and_shift_inverse):
 *   symmetric 0: hw = L / 2 (integer); v = (float)(l - hw) / (float)hw
 *   symmetric 1: v = l * (2 / (float)(L - 1)) - 1      (two roundings: the product, the minus)
 * then v = v * scale[d] (the residual level's scale; 1 for the first).
 * Without w: out[n][d] = v[d]. With w ([H][n_dim], a Linear weight): out[n][j] = acc + bias[j]
 * (bias optional), acc = fma chain over d = 0 .. n_dim-1 of w[j][d] * v[d] from 0.
 * An index outside [0, prod L) writes NaN over its row. grid N, block FC_DA_THREADS.
 */

#define FC_FSQ_MAX_DIM 8

typedef struct {
    int n_dim;
    int symmetric;
    int levels[FC_FSQ_MAX_DIM];
    float scale[FC_FSQ_MAX_DIM];
} fc_fsq_params;

__global__ void fc_fsq_dequant(const int *idx, const float *w, const float *bias, float *out,
                               int ld_out, int H, fc_fsq_params p)
{
    __shared__ float vals[FC_FSQ_MAX_DIM];
    __shared__ int bad;
    int n = blockIdx.x;
    if (threadIdx.x == 0) {
        long long i = idx[n], basis = 1, total = 1;
        for (int d = 0; d < p.n_dim; d++)
            total *= p.levels[d];
        bad = i < 0 || i >= total;
        for (int d = 0; d < p.n_dim; d++) {
            int L = p.levels[d];
            int l = (int)((i / basis) % L);
            float v;
#if FC_DA_RED == 4
            if (1) {   /* red: always the symmetric map */
#else
            if (p.symmetric) {
#endif
                float c = __fdiv_rn(2.0f, (float)(L - 1));
                v = __fsub_rn(__fmul_rn((float)l, c), 1.0f);
            } else {
                int hw = L / 2;
                v = __fdiv_rn((float)(l - hw), (float)hw);
            }
            vals[d] = __fmul_rn(v, p.scale[d]);
            basis *= L;
        }
    }
    __syncthreads();
    int cols = w ? H : p.n_dim;
    for (int j = threadIdx.x; j < cols; j += FC_DA_THREADS) {
        float r;
        if (bad) {
            r = __int_as_float(0x7FC00000);
        } else if (!w) {
            r = vals[j];
        } else {
            float acc = 0.0f;
            for (int d = 0; d < p.n_dim; d++)
                acc = __fmaf_rn(w[(size_t)j * p.n_dim + d], vals[d], acc);
            r = bias ? __fadd_rn(acc, bias[j]) : acc;
        }
        out[(size_t)n * ld_out + j] = r;
    }
}
