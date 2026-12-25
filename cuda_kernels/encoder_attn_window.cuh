/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   encoder_attn_window.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  bidirectional (non-causal) attention: windows (varlen), GQA, optional sliding
 * radius and key mask, cross-attention (n_q != n_k), head dim 64 / 128 / 512
 * (audio_encoder.cu). The call shape is cuda/fc_attn_bidir.h.
 *
 * One kernel body, a template over the head dim D. Each query is G = D / 64 threads ("lanes");
 * lane g owns dims [64g, 64g + 64) of q and of the accumulator. Block = FC_AW_THREADS threads
 * = FC_AW_THREADS / G queries; grid (n_win * tiles_per_win, n_heads); a block takes query
 * tiles qt, qt + tiles_per_win, ... of its window. K and V of the block's key range pass
 * through shared memory in tiles of FC_AW_TILE_FLOATS / D rows; with a radius the range is
 * the window's keys within R of the block's first / last query, so far tiles are never loaded.
 *
 * Per query, over its visible keys in increasing order (cuda/fc_encoder_ref.c does the same):
 * lane g's s_g = fma-chain over its 64 dims; s = butterfly sum of the G lane partials
 * (xor 1, 2, 4: ((s0+s1)+(s2+s3))+... — every lane gets the same bits, a + b == b + a);
 * s *= scale; the first visible key sets m = s, l = 1, acc = v; a later key with s > m
 * rescales by c = exp(m - s): l = l*c + 1, acc = fma(acc, c, v), m = s; otherwise
 * p = exp(s - m), l += p, acc = fma(p, v, acc). out = acc / l (0 when no key was visible).
 * exp is encoder_math.h's fc_em_expf. D = 64 (G = 1) is the original windowed kernel's order.
 */

#define FC_AW_CHUNK 64          /* head dims per lane */
#define FC_AW_THREADS 128
#define FC_AW_TILE_FLOATS 2048  /* K floats (and V floats) per shared tile */

static __device__ __forceinline__ float fc_aw_exp(float x)
{
#if FC_ENC_RED == 4
    return expf(x);   /* red: the CUDA math library's expf */
#else
    return fc_em_expf(x);
#endif
}

template <int D>
static __device__ __forceinline__ void fc_aw_body(
    const float *q, const float *k, const float *v, float *out, int ld_q, int ld_k, int ld_v,
    int ld_out, int n_q, int n_k, const int *cu_q, const int *cu_k, int tiles_per_win,
    int heads_per_kv, int radius, const unsigned char *kmask, float scale)
{
    const int G = D / FC_AW_CHUNK, QPB = FC_AW_THREADS / G, TROWS = FC_AW_TILE_FLOATS / D;
    __shared__ float ks[TROWS * D];
    __shared__ float vs[TROWS * D];
    __shared__ unsigned char ms[TROWS];
    int w = blockIdx.x / tiles_per_win, qt0 = blockIdx.x - w * tiles_per_win;
    int qs = cu_q ? cu_q[w] : 0, qe = cu_q ? cu_q[w + 1] : n_q;
    int kw0 = cu_k ? cu_k[w] : 0, kwe = cu_k ? cu_k[w + 1] : n_k;
    int t = threadIdx.x, lane = t % G;
    int h = blockIdx.y;
    int qoff = h * D + lane * FC_AW_CHUNK, koff = (h / heads_per_kv) * D;

    for (int qbase = qs + qt0 * QPB; qbase < qe; qbase += tiles_per_win * QPB) {
        int qi = qbase + t / G;
        bool active = qi < qe;
        int klo = kw0, khi = kwe, my_lo = kw0, my_hi = kwe;
        if (radius > 0) {
            int last = min(qe, qbase + QPB) - 1;
            klo = max(kw0, kw0 + (qbase - qs) - radius);
            khi = min(kwe, kw0 + (last - qs) + radius + 1);
#if FC_ENC_RED == 7
            khi = max(klo, khi - 1);   /* red: the block's key range one short */
#endif
            my_lo = max(kw0, kw0 + (qi - qs) - radius);
            my_hi = min(kwe, kw0 + (qi - qs) + radius + 1);
        }
        float qr[FC_AW_CHUNK], acc[FC_AW_CHUNK];
        float m = 0.0f, l = 0.0f;
        bool seen = false;
#pragma unroll
        for (int d = 0; d < FC_AW_CHUNK; d++) {
            qr[d] = active ? q[(size_t)qi * ld_q + qoff + d] : 0.0f;
            acc[d] = 0.0f;
        }
        for (int kt = klo; kt < khi; kt += TROWS) {
            int nk = min(TROWS, khi - kt);
            __syncthreads();
            for (int e = t; e < nk * D; e += FC_AW_THREADS) {
                int r = e / D, d = e - r * D;
                ks[r * D + d] = k[(size_t)(kt + r) * ld_k + koff + d];
                vs[r * D + d] = v[(size_t)(kt + r) * ld_v + koff + d];
            }
            for (int r = t; r < nk; r += FC_AW_THREADS)
#if FC_ENC_RED == 6
                ms[r] = 1;   /* red: the key mask ignored */
#else
                ms[r] = kmask ? kmask[kt + r] : (unsigned char)1;
#endif
            __syncthreads();
            if (!active)
                continue;
            for (int jj = 0; jj < nk; jj++) {
                int j = kt + jj;
                if (j < my_lo || j >= my_hi || !ms[jj])
                    continue;   /* uniform across a query's lanes */
                const float *kr = ks + jj * D + lane * FC_AW_CHUNK;
                const float *vr = vs + jj * D + lane * FC_AW_CHUNK;
                float s = 0.0f;
#pragma unroll
                for (int d = 0; d < FC_AW_CHUNK; d++)
                    s = __fmaf_rn(qr[d], kr[d], s);
#if FC_ENC_RED == 8
#pragma unroll
                for (int off = 1; off < G / 2; off <<= 1)   /* red: last butterfly level dropped */
#else
#pragma unroll
                for (int off = 1; off < G; off <<= 1)
#endif
                    s = __fadd_rn(s, __shfl_xor(s, off));
                s = __fmul_rn(s, scale);
                if (!seen) {
                    seen = true;
                    m = s;
                    l = 1.0f;
#pragma unroll
                    for (int d = 0; d < FC_AW_CHUNK; d++)
                        acc[d] = vr[d];
                } else if (s > m) {
                    float c = fc_aw_exp(__fsub_rn(m, s));
                    l = __fadd_rn(__fmul_rn(l, c), 1.0f);
#pragma unroll
                    for (int d = 0; d < FC_AW_CHUNK; d++)
                        acc[d] = __fmaf_rn(acc[d], c, vr[d]);
                    m = s;
                } else {
                    float p = fc_aw_exp(__fsub_rn(s, m));
                    l = __fadd_rn(l, p);
#pragma unroll
                    for (int d = 0; d < FC_AW_CHUNK; d++)
                        acc[d] = __fmaf_rn(p, vr[d], acc[d]);
                }
            }
        }
        if (active) {
#pragma unroll
            for (int d = 0; d < FC_AW_CHUNK; d++)
                out[(size_t)qi * ld_out + qoff + d] = seen ? __fdiv_rn(acc[d], l) : 0.0f;
        }
    }
}

#define FC_AW_KERNEL(D)                                                                    \
    __global__ void __launch_bounds__(FC_AW_THREADS) fc_attn_bidir_d##D(                   \
        const float *q, const float *k, const float *v, float *out, int ld_q, int ld_k,    \
        int ld_v, int ld_out, int n_q, int n_k, const int *cu_q, const int *cu_k,          \
        int tiles_per_win, int heads_per_kv, int radius, const unsigned char *kmask,       \
        float scale)                                                                       \
    {                                                                                      \
        fc_aw_body<D>(q, k, v, out, ld_q, ld_k, ld_v, ld_out, n_q, n_k, cu_q, cu_k,         \
                      tiles_per_win, heads_per_kv, radius, kmask, scale);                  \
    }

extern "C" {
FC_AW_KERNEL(64)
FC_AW_KERNEL(128)
FC_AW_KERNEL(512)
} /* extern "C" */
