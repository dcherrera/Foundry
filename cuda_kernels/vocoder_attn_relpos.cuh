/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_attn_relpos.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  conformer relative-position attention (ESPnet
 * RelPositionMultiHeadedAttention after rel_shift) (vocoder_ops.cu)
 *
 * Meaning: cuda_kernels/vocoder_shapes.h fc_attn_relpos_shape. grid (ceil(T / 64), n_heads),
 * block FC_AR_THREADS = 64 queries. Keys pass in tiles of FC_AR_TILE through shared memory
 * with the positional rows the tile needs: query i and key j read row T-1-i+j, so a tile
 * of 16 keys over 64 queries needs 79 consecutive rows (ps[63 - (i - i0) + (j - j0)]).
 * q + bias_u stays in registers, q + bias_v in shared memory. Per query, in key order
 * (cuda/fc_vocoder_ref_seq.c does the same): ac = fma chain over d of (q + u) k, bd of
 * (q + v) p; s = (ac + bd) * scale; the first key sets m = s, l = 1, acc = v; a later key
 * with s > m rescales by c = exp(m - s): l = l c + 1, acc = fma(acc, c, v), m = s; else
 * e = exp(s - m), l += e, acc = fma(e, v, acc). out = acc / l. exp is fc_em_expf.
 */

#define FC_AR_HEAD_DIM 64
#define FC_AR_THREADS 64
#define FC_AR_TILE 16
#define FC_AR_PROWS (FC_AR_THREADS + FC_AR_TILE - 1)

__global__ void __launch_bounds__(FC_AR_THREADS)
fc_attn_relpos(const float *q, const float *k, const float *v, const float *p,
               const float *bias_u, const float *bias_v, float *out, int T, int ld_qkv,
               int ld_p, int ld_out, float scale)
{
    __shared__ float ks[FC_AR_TILE][FC_AR_HEAD_DIM];
    __shared__ float vs[FC_AR_TILE][FC_AR_HEAD_DIM];
    __shared__ float ps[FC_AR_PROWS][FC_AR_HEAD_DIM];
    __shared__ float qv[FC_AR_THREADS][FC_AR_HEAD_DIM + 1];
    int i0 = blockIdx.x * FC_AR_THREADS, hoff = blockIdx.y * FC_AR_HEAD_DIM, t = threadIdx.x;
    int qi = i0 + t;
    bool active = qi < T;
    float qu[FC_AR_HEAD_DIM], acc[FC_AR_HEAD_DIM];
#pragma unroll
    for (int d = 0; d < FC_AR_HEAD_DIM; d++) {
        float qd = active ? q[(size_t)qi * ld_qkv + hoff + d] : 0.0f;
        qu[d] = __fadd_rn(qd, bias_u[hoff + d]);
        qv[t][d] = __fadd_rn(qd, bias_v[hoff + d]);
        acc[d] = 0.0f;
    }
    float m = 0.0f, l = 0.0f;
    int n_p = 2 * T - 1;

    for (int j0 = 0; j0 < T; j0 += FC_AR_TILE) {
        int nk = min(FC_AR_TILE, T - j0);
        int pbase = T - 1 - (i0 + FC_AR_THREADS - 1) + j0;   /* row of ps[0] */
        __syncthreads();
        for (int e = t; e < nk * FC_AR_HEAD_DIM; e += FC_AR_THREADS) {
            int r = e / FC_AR_HEAD_DIM, d = e - r * FC_AR_HEAD_DIM;
            ks[r][d] = k[(size_t)(j0 + r) * ld_qkv + hoff + d];
            vs[r][d] = v[(size_t)(j0 + r) * ld_qkv + hoff + d];
        }
        for (int e = t; e < FC_AR_PROWS * FC_AR_HEAD_DIM; e += FC_AR_THREADS) {
            int r = e / FC_AR_HEAD_DIM, d = e - r * FC_AR_HEAD_DIM, row = pbase + r;
            ps[r][d] = row >= 0 && row < n_p ? p[(size_t)row * ld_p + hoff + d] : 0.0f;
        }
        __syncthreads();
        if (!active)
            continue;
        for (int jj = 0; jj < nk; jj++) {
#if FC_VOC_RED == 11
            int pr = (FC_AR_THREADS - t + jj) % FC_AR_PROWS;   /* red: one row off */
#else
            int pr = FC_AR_THREADS - 1 - t + jj;
#endif
            float ac = 0.0f, bd = 0.0f;
#pragma unroll
            for (int d = 0; d < FC_AR_HEAD_DIM; d++)
                ac = __fmaf_rn(qu[d], ks[jj][d], ac);
#pragma unroll
            for (int d = 0; d < FC_AR_HEAD_DIM; d++)
                bd = __fmaf_rn(qv[t][d], ps[pr][d], bd);
            float s = __fmul_rn(__fadd_rn(ac, bd), scale);
            if (j0 + jj == 0) {
                m = s;
                l = 1.0f;
#pragma unroll
                for (int d = 0; d < FC_AR_HEAD_DIM; d++)
                    acc[d] = vs[jj][d];
            } else if (s > m) {
                float c = fc_em_expf(__fsub_rn(m, s));
                l = __fadd_rn(__fmul_rn(l, c), 1.0f);
#pragma unroll
                for (int d = 0; d < FC_AR_HEAD_DIM; d++)
                    acc[d] = __fmaf_rn(acc[d], c, vs[jj][d]);
                m = s;
            } else {
                float e = fc_em_expf(__fsub_rn(s, m));
                l = __fadd_rn(l, e);
#pragma unroll
                for (int d = 0; d < FC_AR_HEAD_DIM; d++)
                    acc[d] = __fmaf_rn(e, vs[jj][d], acc[d]);
            }
        }
    }
    if (active) {
#pragma unroll
        for (int d = 0; d < FC_AR_HEAD_DIM; d++)
            out[(size_t)qi * ld_out + hoff + d] = __fdiv_rn(acc[d], l);
    }
}
