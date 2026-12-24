/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   encoder_attn_window.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  non-causal attention inside windows (audio_encoder.cu)
 *
 * Window w covers rows [cu[w], cu[w+1]) of q, k, v (cu = cu_seqlens, device ints, n_win+1);
 * each query attends every key of its own window, no mask, no cross-window terms (the
 * block-diagonal attention of an audio encoder: windows of 104 tokens and a shorter last
 * one). Head h uses columns [h*64, h*64 + 64) of each row; rows have stride ld_qkv (q, k, v
 * may be views of one fused [T][3*D] buffer) and ld_out. Head dim is FC_AW_HEAD_DIM.
 *
 * grid (n_win, n_heads), block FC_AW_THREADS; thread t takes queries cu[w] + t, + 128, ...
 * K and V pass through shared memory in tiles of FC_AW_TILE rows. Per query, in key order
 * (cuda/fc_encoder_ref.c does the same): s = fma-chain dot over d = 0..63, times scale;
 * the first key sets m = s, l = 1, acc = v; a later key with s > m rescales by
 * c = exp(m - s): l = l*c + 1, acc = fma(acc, c, v), m = s; otherwise p = exp(s - m),
 * l += p, acc = fma(p, v, acc). out = acc / l. exp is encoder_math.h's fc_em_expf.
 */

#define FC_AW_HEAD_DIM 64
#define FC_AW_THREADS 128
#define FC_AW_TILE 32

static __device__ __forceinline__ float fc_aw_exp(float x)
{
#if FC_ENC_RED == 4
    return expf(x);   /* red: the CUDA math library's expf */
#else
    return fc_em_expf(x);
#endif
}

__global__ void fc_attn_window_bidir(const float *q, const float *k, const float *v,
                                     float *out, int ld_qkv, int ld_out,
                                     const int *cu_seqlens, float scale)
{
    __shared__ float ks[FC_AW_TILE][FC_AW_HEAD_DIM];
    __shared__ float vs[FC_AW_TILE][FC_AW_HEAD_DIM];
    int start = cu_seqlens[blockIdx.x], end = cu_seqlens[blockIdx.x + 1];
    int hoff = blockIdx.y * FC_AW_HEAD_DIM;
    int t = threadIdx.x;

    for (int qbase = start; qbase < end; qbase += FC_AW_THREADS) {
        int qi = qbase + t;
        bool active = qi < end;
        float qr[FC_AW_HEAD_DIM], acc[FC_AW_HEAD_DIM];
        float m = 0.0f, l = 0.0f;
#pragma unroll
        for (int d = 0; d < FC_AW_HEAD_DIM; d++) {
            qr[d] = active ? q[(size_t)qi * ld_qkv + hoff + d] : 0.0f;
            acc[d] = 0.0f;
        }
        for (int kt = start; kt < end; kt += FC_AW_TILE) {
            int nk = min(FC_AW_TILE, end - kt);
            __syncthreads();
            for (int e = t; e < nk * FC_AW_HEAD_DIM; e += FC_AW_THREADS) {
                int r = e / FC_AW_HEAD_DIM, d = e - r * FC_AW_HEAD_DIM;
                ks[r][d] = k[(size_t)(kt + r) * ld_qkv + hoff + d];
                vs[r][d] = v[(size_t)(kt + r) * ld_qkv + hoff + d];
            }
            __syncthreads();
            if (!active)
                continue;
            for (int jj = 0; jj < nk; jj++) {
                float s = 0.0f;
#pragma unroll
                for (int d = 0; d < FC_AW_HEAD_DIM; d++)
                    s = __fmaf_rn(qr[d], ks[jj][d], s);
                s = __fmul_rn(s, scale);
                if (kt + jj == start) {
                    m = s;
                    l = 1.0f;
#pragma unroll
                    for (int d = 0; d < FC_AW_HEAD_DIM; d++)
                        acc[d] = vs[jj][d];
                } else if (s > m) {
                    float c = fc_aw_exp(__fsub_rn(m, s));
                    l = __fadd_rn(__fmul_rn(l, c), 1.0f);
#pragma unroll
                    for (int d = 0; d < FC_AW_HEAD_DIM; d++)
                        acc[d] = __fmaf_rn(acc[d], c, vs[jj][d]);
                    m = s;
                } else {
                    float p = fc_aw_exp(__fsub_rn(s, m));
                    l = __fadd_rn(l, p);
#pragma unroll
                    for (int d = 0; d < FC_AW_HEAD_DIM; d++)
                        acc[d] = __fmaf_rn(p, vs[jj][d], acc[d]);
                }
            }
        }
        if (active) {
#pragma unroll
            for (int d = 0; d < FC_AW_HEAD_DIM; d++)
                out[(size_t)qi * ld_out + hoff + d] = __fdiv_rn(acc[d], l);
        }
    }
}
