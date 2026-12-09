/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   hyper_conn.cu
 * @brief  Hyper-connection residual: gated stream mixer and combine, two launches per mixer.
 * @status None
 * @issues None
 * @todo   None
 *
 * The residual is hc streams of n_embd (X, [hc][e], fp32). One mixer is
 *     Xn  = groupRMS(X) * gamma              per-stream RMS norm, then the hc*e gamma
 *     lo  = silu((D Xn) / hc)                D: [lr][hc*e]
 *     inj = (J Xn) / hc                      J: [hc][hc*e], raw: the combine applies 2*sigmoid
 *     m   = mean_s(sigmoid(U lo)_s * Xn_s)   U: [hc*e][lr]
 * and combine(X, y, inj) is X_s += 2 * sigmoid(inj_s) * y. The head mixer has no J.
 *
 * Launches (the K80 is launch-bound, so the count per mixer is the design goal):
 *   decode (one token), 2 launches:
 *   1. fc_hc_down_*   the PREVIOUS block's combine (optional, y != NULL), groupRMS, the
 *      [D;J] matvec, the 1/hc scale and silu. Every block rebuilds the whole Xn of its token
 *      in shared memory (the norm needs all of it; X is 32 KB and stays in L2) and publishes
 *      its slice of Xn and of the combined X for launch 2 and the next layer.
 *   2. fc_hc_up_mix_* U matvec, sigmoid, times Xn, mean over streams: one warp per output
 *      column, all hc rows of that column. The _nt4 form shares each weight load across 4
 *      tokens.
 *   batches (prefill), 3 launches: fc_hc_norm (combine + groupRMS, one block per token),
 *   fc_hc_down_nx_* ([D;J] over tiles of 8 tokens, Xn staged through shared memory, so each
 *   weight is read once per tile instead of once per token), then launch 2.
 * Batch invariance: every path gives a token the same bits. Xn comes from the same block
 * code with the same 256 threads; a [D;J] or U row is summed by the same lanes over the same
 * chunks in the same order (a stage of the batched kernel is a whole number of 32-chunk
 * rounds) and reduced by the same warp tree.
 * fc_hc_combine is the standalone combine, for a residual update that cannot wait for the
 * next mixer (the PLE layer adds to X between a combine and the next mixer).
 *
 * Weights are GGUF rows, not repacked: BF16 (what the files ship), F32 or Q8_0. fp32
 * accumulate; sigmoid is 1 / (1 + expf(-x)), the CPU reference's form. A Q8_0 row is read in
 * F32's chunks of 4 weights, each weight d * code rounded once (the host's dequantization), so
 * a Q8_0 mixer gives the same bits as its F32 widening at a quarter of the bytes.
 *
 * Target sm_37: __shfl_down (no _sync forms), dynamic shared memory, no local arrays (the
 * stream/token/chunk loops are unrolled to compile-time bounds and predicated).
 */

#define FC_HC_MAX_STREAMS 4
#define FC_HC_TILE_TOKENS 4       /* fc_hc_up_mix_*_nt4 */
#define FC_HC_DOWN_TILE 8         /* fc_hc_down_nx_*: tokens per block */
#define FC_HC_STAGE 1024          /* fc_hc_down_nx_*: Xn floats per token per stage */

#define FC_HC_WT_F32 0
#define FC_HC_WT_BF16 1
#define FC_HC_WT_Q80 2

/* Weights per vector chunk: 8 BF16 or 4 F32 (one 16-byte load), or 4 Q8_0 (F32's chunks: two
 * 16-bit code loads and the block's fp16 scale). */
#define FC_HC_CHUNK(WT) ((WT) == FC_HC_WT_BF16 ? 8 : 4)
#define FC_HC_Q8_BLOCK 32
#define FC_HC_Q8_BYTES 34   /* fp16 scale + 32 int8 codes, GGUF block_q8_0 */
/* Chunks a lane has in flight per round of the row loop (scheduling only: a lane's chunks
 * are summed in the same order whatever it is). */
#ifndef FC_HC_INFLIGHT
#define FC_HC_INFLIGHT 4
#endif
/* Norm register path: elements per thread per stream (n_embd <= this * threads). */
#define FC_HC_NORM_PT 8

/* Mutation builds for the red proof (rule 8); 0, the default, is the production kernel.
 * 1 drops gamma on the last stream (the norm), 2 drops the last stream from the mean
 * (launch 2), 3 uses sigmoid instead of 2 * sigmoid for the combine weight (both combines),
 * 4 reads every Q8_0 chunk with the scale of the row's first block, 5 swaps the first two
 * weights of every chunk fc_hc_widen_q80 writes (the wide path alone). */
#ifndef FC_HC_RED
#define FC_HC_RED 0
#endif

/* Dynamic shared memory, declared float4 so the 4-wide reads from it are aligned. */
extern __shared__ float4 fc_hc_smem[];

__device__ __forceinline__ float fc_hc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fc_hc_combine_weight(float inj) {
#if FC_HC_RED == 3
    return fc_hc_sigmoid(inj);
#else
    return 2.0f * fc_hc_sigmoid(inj);
#endif
}

/* Lane 0 ends with the warp's sum. */
__device__ __forceinline__ float fc_hc_warp_sum(float v) {
    v += __shfl_down(v, 16);
    v += __shfl_down(v, 8);
    v += __shfl_down(v, 4);
    v += __shfl_down(v, 2);
    v += __shfl_down(v, 1);
    return v;
}

/* fp16 bits -> fp32, exact (subnormals included). */
__device__ __forceinline__ float fc_hc_f16(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

/* The fp16 scale of the Q8_0 block holding weight i (rows are 2-byte aligned). */
__device__ __forceinline__ unsigned short fc_hc_q8_scale(const unsigned char *row, int i) {
#if FC_HC_RED == 4
    i = 0;
#endif
    return __ldg((const unsigned short *)(row + (size_t)(i / FC_HC_Q8_BLOCK) * FC_HC_Q8_BYTES));
}

/* Weight i of a Q8_0 row: d * code in one fp32 rounding, as the host dequantizes it. */
__device__ __forceinline__ float fc_hc_q8_weight(unsigned short d16, int code) {
    return __fmul_rn(fc_hc_f16(d16), (float)code);
}

template <int WT>
__device__ __forceinline__ float fc_hc_weight(const unsigned char *row, int i) {
    if (WT == FC_HC_WT_F32)
        return __ldg((const float *)row + i);
    if (WT == FC_HC_WT_Q80)
        return fc_hc_q8_weight(fc_hc_q8_scale(row, i),
                               (signed char)__ldg(row + (size_t)(i / FC_HC_Q8_BLOCK) *
                                                            FC_HC_Q8_BYTES + 2 +
                                                  i % FC_HC_Q8_BLOCK));
    return __uint_as_float((unsigned)__ldg((const unsigned short *)row + i) << 16);
}

/* Chunk c of a row: its 16 bytes (F32 / BF16; the row is 16-byte aligned when the host sets
 * vec), or for Q8_0 its 4 codes in x and the block's fp16 scale in y. */
template <int WT>
__device__ __forceinline__ uint4 fc_hc_chunk_load(const unsigned char *row, int c) {
    if (WT == FC_HC_WT_Q80) {
        const int i = c * 4;
        const unsigned short *q = (const unsigned short *)(row + (size_t)(i / FC_HC_Q8_BLOCK) *
                                                                     FC_HC_Q8_BYTES + 2 +
                                                           i % FC_HC_Q8_BLOCK);
        return make_uint4((unsigned)__ldg(q) | ((unsigned)__ldg(q + 1) << 16),
                          (unsigned)fc_hc_q8_scale(row, i), 0u, 0u);
    }
    return __ldg((const uint4 *)row + c);
}

/* Byte offset of weight k0 (a whole number of Q8_0 blocks) within a row. */
template <int WT>
__device__ __forceinline__ size_t fc_hc_row_offset(int k0) {
    if (WT == FC_HC_WT_Q80)
        return (size_t)(k0 / FC_HC_Q8_BLOCK) * FC_HC_Q8_BYTES;
    return (size_t)k0 * (WT == FC_HC_WT_BF16 ? 2 : 4);
}

/* The weights of a loaded chunk. */
template <int WT>
__device__ __forceinline__ void fc_hc_chunk_unpack(uint4 b, float *w) {
    if (WT == FC_HC_WT_Q80) {
        const unsigned short d16 = (unsigned short)b.y;
        #pragma unroll
        for (int k = 0; k < 4; k++)
            w[k] = fc_hc_q8_weight(d16, (signed char)(b.x >> (8 * k)));
        return;
    }
    if (WT == FC_HC_WT_F32) {
        w[0] = __uint_as_float(b.x);
        w[1] = __uint_as_float(b.y);
        w[2] = __uint_as_float(b.z);
        w[3] = __uint_as_float(b.w);
        return;
    }
    w[0] = __uint_as_float(b.x << 16);
    w[1] = __uint_as_float(b.x & 0xffff0000u);
    w[2] = __uint_as_float(b.y << 16);
    w[3] = __uint_as_float(b.y & 0xffff0000u);
    w[4] = __uint_as_float(b.z << 16);
    w[5] = __uint_as_float(b.z & 0xffff0000u);
    w[6] = __uint_as_float(b.w << 16);
    w[7] = __uint_as_float(b.w & 0xffff0000u);
}

/* d[t] += chunk c of the row (w) times chunk c of vector t (v + t * vstride, shared). */
template <int WT, int NT>
__device__ __forceinline__ void fc_hc_chunk_fma(const float *w, const float *v, int vstride,
                                                int c, int nt, float *d) {
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t < nt) {
            const float4 *x = (const float4 *)(v + t * vstride + c * FC_HC_CHUNK(WT));
            #pragma unroll
            for (int h = 0; h < FC_HC_CHUNK(WT) / 4; h++) {
                const float4 xv = x[h];
                d[t] = __fmaf_rn(w[4 * h], xv.x, d[t]);
                d[t] = __fmaf_rn(w[4 * h + 1], xv.y, d[t]);
                d[t] = __fmaf_rn(w[4 * h + 2], xv.z, d[t]);
                d[t] = __fmaf_rn(w[4 * h + 3], xv.w, d[t]);
            }
        }
    }
}

/* d[t] += the scalar tail of the row, columns [tail, cols), lane-strided. */
template <int WT, int NT>
__device__ __forceinline__ void fc_hc_row_tail(const unsigned char *row, const float *v,
                                               int vstride, int tail, int cols, int nt,
                                               float *d) {
    for (int i = tail + (threadIdx.x & 31); i < cols; i += 32) {
        const float w = fc_hc_weight<WT>(row, i);
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < nt)
                d[t] = __fmaf_rn(w, v[t * vstride + i], d[t]);
        }
    }
}

/* Does this lane's first round of fc_hc_row_partial take FC_HC_INFLIGHT chunks (so a caller
 * may load them early and pass them as pre)? */
template <int WT>
__device__ __forceinline__ int fc_hc_first_round_full(int cols, int vec) {
    return vec && (threadIdx.x & 31) + 32 * (FC_HC_INFLIGHT - 1) < cols / FC_HC_CHUNK(WT);
}

/* Per-lane partial dots of one weight row against NT vectors in shared memory
 * (v + t * vstride). Chunks go to lanes round-robin (lane l: chunks l, l + 32, ...) in
 * increasing order, FC_HC_INFLIGHT loads issued before their FMAs; then a scalar tail.
 * A lane's chain order depends only on cols and vec: never on NT, and not on a caller
 * splitting the row into pieces of whole 32-chunk rounds. With use_pre (only when
 * fc_hc_first_round_full), the first round's chunks are pre[], loaded by the caller. */
template <int WT, int NT>
__device__ __forceinline__ void fc_hc_row_partial(const unsigned char *row, const float *v,
                                                  int vstride, int cols, int vec, int nt,
                                                  float *d, const uint4 *pre, int use_pre) {
    const int lane = threadIdx.x & 31;
    int tail = 0;
    if (vec) {
        const int nc = cols / FC_HC_CHUNK(WT);
        int c = lane;
        if (use_pre) {
            #pragma unroll
            for (int u = 0; u < FC_HC_INFLIGHT; u++) {
                float w[FC_HC_CHUNK(WT)];
                fc_hc_chunk_unpack<WT>(pre[u], w);
                fc_hc_chunk_fma<WT, NT>(w, v, vstride, c + 32 * u, nt, d);
            }
            c += 32 * FC_HC_INFLIGHT;
        }
        for (; c + 32 * (FC_HC_INFLIGHT - 1) < nc; c += 32 * FC_HC_INFLIGHT) {
            uint4 b[FC_HC_INFLIGHT];
            #pragma unroll
            for (int u = 0; u < FC_HC_INFLIGHT; u++)
                b[u] = fc_hc_chunk_load<WT>(row, c + 32 * u);
            #pragma unroll
            for (int u = 0; u < FC_HC_INFLIGHT; u++) {
                float w[FC_HC_CHUNK(WT)];
                fc_hc_chunk_unpack<WT>(b[u], w);
                fc_hc_chunk_fma<WT, NT>(w, v, vstride, c + 32 * u, nt, d);
            }
        }
        for (; c < nc; c += 32) {
            float w[FC_HC_CHUNK(WT)];
            fc_hc_chunk_unpack<WT>(fc_hc_chunk_load<WT>(row, c), w);
            fc_hc_chunk_fma<WT, NT>(w, v, vstride, c, nt, d);
        }
        tail = nc * FC_HC_CHUNK(WT);
    }
    fc_hc_row_tail<WT, NT>(row, v, vstride, tail, cols, nt, d);
}

/* After each warp's per-stream sums of squares are in red: inv[s] = 1 / rms of stream s. */
__device__ __forceinline__ void fc_hc_stream_inv(const float *red, float *inv, int nwarps,
                                                 int e, int hc, float eps) {
    __syncthreads();
    if ((int)threadIdx.x < hc) {
        float ss = 0.0f;
        for (int w = 0; w < nwarps; w++)
            ss += red[threadIdx.x * nwarps + w];
        inv[threadIdx.x] = 1.0f / sqrtf(ss / (float)e + eps);
    }
    __syncthreads();
}

__device__ __forceinline__ float fc_hc_gamma(const float *gamma, int k, int s, int hc) {
    float g = __ldg(gamma + k);
#if FC_HC_RED == 1
    if (s == hc - 1)
        g = 1.0f;
#endif
    return g;
}

/* Combine (optional) into xs, per-stream sum of squares, then xs = xs * inv_s * gamma.
 * Publishes this block's slice [k0, k1) of the combined X and of Xn. Shared: xs [hc*e],
 * red [4 * warps + 4]. When n_embd <= FC_HC_NORM_PT * threads, X, y and gamma are loaded
 * into registers in one round (the K80 pays a memory latency per round, and the [D;J]
 * rows wait on this); otherwise two strided passes. Both paths sum a thread's squares in
 * increasing i and round every value the same way, so they give the same bits. */
__device__ __forceinline__ void fc_hc_build_xn(const float *xt, const float *yt,
                                               const float *inj_prev, float *xout,
                                               const float *gamma, float *xnt, float *xs,
                                               float *red, int e, int hc, float eps, int k0,
                                               int k1) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const int nt = blockDim.x;
    float *inv = red + FC_HC_MAX_STREAMS * nwarps;
    if (e <= FC_HC_NORM_PT * nt) {
        float v[FC_HC_MAX_STREAMS][FC_HC_NORM_PT], g[FC_HC_MAX_STREAMS][FC_HC_NORM_PT];
        float yv[FC_HC_NORM_PT];
        #pragma unroll
        for (int j = 0; j < FC_HC_NORM_PT; j++) {
            const int i = tid + j * nt;
            yv[j] = yt && i < e ? __ldg(yt + i) : 0.0f;
            #pragma unroll
            for (int s = 0; s < FC_HC_MAX_STREAMS; s++) {
                const int ok = s < hc && i < e;
                v[s][j] = ok ? __ldg(xt + s * e + i) : 0.0f;
                g[s][j] = ok ? fc_hc_gamma(gamma, s * e + i, s, hc) : 0.0f;
            }
        }
        #pragma unroll
        for (int s = 0; s < FC_HC_MAX_STREAMS; s++) {
            if (s >= hc)
                break;
            const float wc = yt ? fc_hc_combine_weight(__ldg(inj_prev + s)) : 0.0f;
            float ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < FC_HC_NORM_PT; j++) {
                const int i = tid + j * nt, k = s * e + i;
                if (i < e) {
                    if (yt) {
                        v[s][j] = __fadd_rn(v[s][j], __fmul_rn(wc, yv[j]));
                        if (xout && k >= k0 && k < k1)
                            xout[k] = v[s][j];
                    }
                    ss = __fmaf_rn(v[s][j], v[s][j], ss);
                }
            }
            ss = fc_hc_warp_sum(ss);
            if (lane == 0)
                red[s * nwarps + warp] = ss;
        }
        fc_hc_stream_inv(red, inv, nwarps, e, hc, eps);
        #pragma unroll
        for (int s = 0; s < FC_HC_MAX_STREAMS; s++) {
            if (s >= hc)
                break;
            const float is = inv[s];
            #pragma unroll
            for (int j = 0; j < FC_HC_NORM_PT; j++) {
                const int i = tid + j * nt, k = s * e + i;
                if (i < e) {
                    const float xn = __fmul_rn(__fmul_rn(v[s][j], is), g[s][j]);
                    xs[k] = xn;
                    if (k >= k0 && k < k1)
                        xnt[k] = xn;
                }
            }
        }
        __syncthreads();
        return;
    }
    for (int s = 0; s < hc; s++) {
        const float wc = yt ? fc_hc_combine_weight(inj_prev[s]) : 0.0f;
        float ss = 0.0f;
        #pragma unroll 4
        for (int i = tid; i < e; i += nt) {
            const int k = s * e + i;
            float v = xt[k];
            if (yt) {
                v = __fadd_rn(v, __fmul_rn(wc, yt[i]));
                if (xout && k >= k0 && k < k1)
                    xout[k] = v;
            }
            xs[k] = v;
            ss = __fmaf_rn(v, v, ss);
        }
        ss = fc_hc_warp_sum(ss);
        if (lane == 0)
            red[s * nwarps + warp] = ss;
    }
    fc_hc_stream_inv(red, inv, nwarps, e, hc, eps);
    for (int s = 0; s < hc; s++) {
        const float is = inv[s];
        #pragma unroll 4
        for (int i = tid; i < e; i += nt) {
            const int k = s * e + i;
            const float xn = __fmul_rn(__fmul_rn(xs[k], is), fc_hc_gamma(gamma, k, s, hc));
            xs[k] = xn;
            if (k >= k0 && k < k1)
                xnt[k] = xn;
        }
    }
    __syncthreads();
}

/* Row r of the stacked [D;J]: a D row below lr, a J row above. */
__device__ __forceinline__ const unsigned char *fc_hc_down_row(const unsigned char *w_down,
                                                               const unsigned char *w_inj,
                                                               int row_stride, int r, int lr) {
    return r < lr ? w_down + (size_t)r * row_stride : w_inj + (size_t)(r - lr) * row_stride;
}

/* Lane 0 of the warp that summed [D;J] row r of token tok stores it: silu into lo for a
 * D row, the raw logit into inj for a J row; both scaled by 1/hc. */
__device__ __forceinline__ void fc_hc_store_row(float sum, int r, int tok, int lr, int hc,
                                                float *lo, float *inj) {
    const float v = sum * (1.0f / (float)hc);
    if (r < lr)
        lo[(size_t)tok * lr + r] = v * fc_hc_sigmoid(v);
    else
        inj[(size_t)tok * hc + (r - lr)] = v;
}

/* Launch 1 (decode). grid (row blocks, n tokens); one warp per [D;J] row. Shared: hc*e +
 * 4*warps + 4 floats. X_out may be NULL; y == NULL skips the combine. Each warp issues its
 * first row's first round of weight loads before the norm, so the weight stream is in
 * flight while the block builds Xn. */
template <int WT>
__device__ __forceinline__ void fc_hc_down_body(const float *X, const float *y,
                                                const float *inj_prev, float *X_out,
                                                const float *gamma, const unsigned char *w_down,
                                                const unsigned char *w_inj, int row_stride,
                                                float *lo, float *inj, float *Xn, int e, int hc,
                                                int lr, float eps, int vec) {
    float *xs = (float *)fc_hc_smem;
    const int tok = blockIdx.y, hcd = hc * e;
    const int slice = (hcd + gridDim.x - 1) / gridDim.x;
    const int k0 = blockIdx.x * slice, k1 = min(hcd, k0 + slice);
    const int nwarps = blockDim.x >> 5, rows = lr + (w_inj ? hc : 0);
    const int r0 = blockIdx.x * nwarps + (threadIdx.x >> 5);
    const int pre_ok = r0 < rows && fc_hc_first_round_full<WT>(hcd, vec);
    uint4 pre[FC_HC_INFLIGHT];
    #pragma unroll
    for (int u = 0; u < FC_HC_INFLIGHT; u++) {
        pre[u] = make_uint4(0u, 0u, 0u, 0u);
        if (pre_ok)
            pre[u] = fc_hc_chunk_load<WT>(fc_hc_down_row(w_down, w_inj, row_stride, r0, lr),
                                          (threadIdx.x & 31) + 32 * u);
    }
    fc_hc_build_xn(X + (size_t)tok * hcd, y ? y + (size_t)tok * e : NULL,
                   inj_prev ? inj_prev + (size_t)tok * hc : NULL,
                   X_out ? X_out + (size_t)tok * hcd : NULL, gamma, Xn + (size_t)tok * hcd, xs,
                   xs + hcd, e, hc, eps, k0, k1);
    for (int r = r0; r < rows; r += gridDim.x * nwarps) {
        float d[1] = { 0.0f };
        fc_hc_row_partial<WT, 1>(fc_hc_down_row(w_down, w_inj, row_stride, r, lr), xs, 0, hcd,
                                 vec, 1, d, pre, pre_ok && r == r0);
        const float sum = fc_hc_warp_sum(d[0]);
        if ((threadIdx.x & 31) == 0)
            fc_hc_store_row(sum, r, tok, lr, hc, lo, inj);
    }
}

/* Batched launch 1a: combine + groupRMS for token blockIdx.x, all of it. Shared as launch 1. */
extern "C" __global__ void fc_hc_norm(const float *X, const float *y, const float *inj_prev,
                                      float *X_out, const float *gamma, float *Xn, int e,
                                      int hc, float eps) {
    float *xs = (float *)fc_hc_smem;
    const int tok = blockIdx.x, hcd = hc * e;
    fc_hc_build_xn(X + (size_t)tok * hcd, y ? y + (size_t)tok * e : NULL,
                   inj_prev ? inj_prev + (size_t)tok * hc : NULL,
                   X_out ? X_out + (size_t)tok * hcd : NULL, gamma, Xn + (size_t)tok * hcd, xs,
                   xs + hcd, e, hc, eps, 0, hcd);
}

/* Batched launch 1b. grid (row blocks, tiles of FC_HC_DOWN_TILE tokens); one warp per
 * [D;J] row. Xn arrives in stages of FC_HC_STAGE floats per token (shared: tile * stage
 * floats); hc*e is a multiple of the stage and the rows take 16-byte loads (host checks). */
template <int WT>
__device__ __forceinline__ void fc_hc_down_nx_body(const float *Xn, const unsigned char *w_down,
                                                   const unsigned char *w_inj, int row_stride,
                                                   float *lo, float *inj, int e, int hc, int lr,
                                                   int n) {
    float *sx = (float *)fc_hc_smem;
    const int t0 = blockIdx.y * FC_HC_DOWN_TILE, nt = min(FC_HC_DOWN_TILE, n - t0);
    const int hcd = hc * e, rows = lr + (w_inj ? hc : 0);
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const unsigned char *wrow = fc_hc_down_row(w_down, w_inj, row_stride, r, lr);
    float d[FC_HC_DOWN_TILE];
    #pragma unroll
    for (int t = 0; t < FC_HC_DOWN_TILE; t++)
        d[t] = 0.0f;
    for (int k0 = 0; k0 < hcd; k0 += FC_HC_STAGE) {
        __syncthreads();
        for (int k = threadIdx.x; k < nt * FC_HC_STAGE; k += blockDim.x) {
            const int t = k / FC_HC_STAGE, j = k % FC_HC_STAGE;
            sx[k] = Xn[(size_t)(t0 + t) * hcd + k0 + j];
        }
        __syncthreads();
        if (r < rows)
            fc_hc_row_partial<WT, FC_HC_DOWN_TILE>(wrow + fc_hc_row_offset<WT>(k0), sx, FC_HC_STAGE,
                                                   FC_HC_STAGE, 1, nt, d, NULL, 0);
    }
    if (r >= rows)
        return;
    #pragma unroll
    for (int t = 0; t < FC_HC_DOWN_TILE; t++) {
        const float sum = fc_hc_warp_sum(d[t]);
        if (t < nt && (threadIdx.x & 31) == 0)
            fc_hc_store_row(sum, r, t0 + t, lr, hc, lo, inj);
    }
}

/* Launch 2. grid (column blocks, token tiles of NT); one warp per output column i. Shared:
 * NT * lr floats. A column's Xn values, and its U chunks when every lane has at most one
 * per row (BF16 rank <= 256), are loaded before lo is staged, so the warp waits on one
 * memory round instead of hc + 2. */
template <int WT, int NT>
__device__ __forceinline__ void fc_hc_up_mix_body(const float *lo, const float *Xn,
                                                  const unsigned char *w_up, int row_stride,
                                                  float *m, int e, int hc, int lr, int n,
                                                  int vec) {
    float *sl = (float *)fc_hc_smem;
    const int t0 = blockIdx.y * NT, nt = min(NT, n - t0), hcd = hc * e;
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), col = i < e;
    const int lane = threadIdx.x & 31, nc = lr / FC_HC_CHUNK(WT), one = vec && nc <= 32;
    uint4 wb[FC_HC_MAX_STREAMS];
    float xv[FC_HC_MAX_STREAMS][NT];
    #pragma unroll
    for (int s = 0; s < FC_HC_MAX_STREAMS; s++) {
        wb[s] = make_uint4(0u, 0u, 0u, 0u);
        if (one && col && s < hc && lane < nc)
            wb[s] = fc_hc_chunk_load<WT>(w_up + (size_t)(s * e + i) * row_stride, lane);
        #pragma unroll
        for (int t = 0; t < NT; t++)
            xv[s][t] = col && s < hc && t < nt ? __ldg(Xn + (size_t)(t0 + t) * hcd + s * e + i)
                                               : 0.0f;
    }
    for (int k = threadIdx.x; k < nt * lr; k += blockDim.x)
        sl[k] = lo[(size_t)t0 * lr + k];
    __syncthreads();
    if (!col)
        return;
    float g[FC_HC_MAX_STREAMS][NT];
    #pragma unroll
    for (int s = 0; s < FC_HC_MAX_STREAMS; s++) {
        #pragma unroll
        for (int t = 0; t < NT; t++)
            g[s][t] = 0.0f;
        if (s >= hc)
            continue;
        const unsigned char *row = w_up + (size_t)(s * e + i) * row_stride;
        if (one) {
            /* fc_hc_row_partial's order for nc <= 32: chunk lane, then the tail */
            if (lane < nc) {
                float w[FC_HC_CHUNK(WT)];
                fc_hc_chunk_unpack<WT>(wb[s], w);
                fc_hc_chunk_fma<WT, NT>(w, sl, lr, lane, nt, g[s]);
            }
            fc_hc_row_tail<WT, NT>(row, sl, lr, nc * FC_HC_CHUNK(WT), lr, nt, g[s]);
        } else {
            fc_hc_row_partial<WT, NT>(row, sl, lr, lr, vec, nt, g[s], NULL, 0);
        }
    }
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++)
        acc[t] = 0.0f;
#if FC_HC_RED == 2
    const int hc_mean = hc - 1;
#else
    const int hc_mean = hc;
#endif
    #pragma unroll
    for (int s = 0; s < FC_HC_MAX_STREAMS; s++) {
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const float gs = fc_hc_warp_sum(g[s][t]);
            if (s < hc_mean && t < nt)
                acc[t] += xv[s][t] * fc_hc_sigmoid(gs);
        }
    }
    if ((threadIdx.x & 31) != 0)
        return;
    const float inv_hc = 1.0f / (float)hc;
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t < nt)
            m[(size_t)(t0 + t) * e + i] = acc[t] * inv_hc;
    }
}

#define FC_HC_DOWN_ENTRY(NAME, WT)                                                          \
    extern "C" __global__ void NAME(const float *X, const float *y, const float *inj_prev,  \
                                    float *X_out, const float *gamma,                       \
                                    const unsigned char *w_down,                            \
                                    const unsigned char *w_inj, int row_stride, float *lo,  \
                                    float *inj, float *Xn, int e, int hc, int lr,           \
                                    float eps, int vec) {                                   \
        fc_hc_down_body<WT>(X, y, inj_prev, X_out, gamma, w_down, w_inj, row_stride, lo,    \
                            inj, Xn, e, hc, lr, eps, vec);                                  \
    }

#define FC_HC_DOWN_NX_ENTRY(NAME, WT)                                                       \
    extern "C" __global__ void NAME(const float *Xn, const unsigned char *w_down,           \
                                    const unsigned char *w_inj, int row_stride, float *lo,  \
                                    float *inj, int e, int hc, int lr, int n) {             \
        fc_hc_down_nx_body<WT>(Xn, w_down, w_inj, row_stride, lo, inj, e, hc, lr, n);       \
    }

#define FC_HC_UP_ENTRY(NAME, WT, NT)                                                        \
    extern "C" __global__ void NAME(const float *lo, const float *Xn,                       \
                                    const unsigned char *w_up, int row_stride, float *m,    \
                                    int e, int hc, int lr, int n, int vec) {                \
        fc_hc_up_mix_body<WT, NT>(lo, Xn, w_up, row_stride, m, e, hc, lr, n, vec);          \
    }

FC_HC_DOWN_ENTRY(fc_hc_down_bf16, FC_HC_WT_BF16)
FC_HC_DOWN_ENTRY(fc_hc_down_f32, FC_HC_WT_F32)
FC_HC_DOWN_NX_ENTRY(fc_hc_down_nx_bf16, FC_HC_WT_BF16)
FC_HC_DOWN_NX_ENTRY(fc_hc_down_nx_f32, FC_HC_WT_F32)
FC_HC_UP_ENTRY(fc_hc_up_mix_bf16, FC_HC_WT_BF16, 1)
FC_HC_UP_ENTRY(fc_hc_up_mix_bf16_nt4, FC_HC_WT_BF16, FC_HC_TILE_TOKENS)
FC_HC_UP_ENTRY(fc_hc_up_mix_f32, FC_HC_WT_F32, 1)
FC_HC_UP_ENTRY(fc_hc_up_mix_f32_nt4, FC_HC_WT_F32, FC_HC_TILE_TOKENS)
FC_HC_DOWN_ENTRY(fc_hc_down_q80, FC_HC_WT_Q80)
FC_HC_DOWN_NX_ENTRY(fc_hc_down_nx_q80, FC_HC_WT_Q80)
FC_HC_UP_ENTRY(fc_hc_up_mix_q80, FC_HC_WT_Q80, 1)
FC_HC_UP_ENTRY(fc_hc_up_mix_q80_nt4, FC_HC_WT_Q80, FC_HC_TILE_TOKENS)

/* X[t][s][i] += 2 * sigmoid(inj[t][s]) * y[t][i], one thread per element of X. */
extern "C" __global__ void fc_hc_combine(float *X, const float *y, const float *inj, int e,
                                         int hc, int n) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long hcd = (long long)hc * e;
    if (k >= hcd * n)
        return;
    const int t = (int)(k / hcd), s = (int)((k % hcd) / e), i = (int)(k % e);
    const float wc = fc_hc_combine_weight(inj[(size_t)t * hc + s]);
    X[k] = __fadd_rn(X[k], __fmul_rn(wc, y[(size_t)t * e + i]));
}

/* Q8_0 rows -> F32 rows (cols floats each, dst rows packed), one thread per 4-weight chunk,
 * through the Q8_0 kernels' own chunk load and unpack: the F32 kernels then give a Q8_0
 * mixer's bits. A batch widens once per call and reads F32 per token tile. */
extern "C" __global__ void fc_hc_widen_q80(const unsigned char *src, int src_stride,
                                           float *dst, int cols, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (r >= rows || 4 * c >= cols)
        return;
    float w[4];
    fc_hc_chunk_unpack<FC_HC_WT_Q80>(
        fc_hc_chunk_load<FC_HC_WT_Q80>(src + (size_t)r * src_stride, c), w);
#if FC_HC_RED == 5
    ((float4 *)(dst + (size_t)r * cols))[c] = make_float4(w[1], w[0], w[2], w[3]);
#else
    ((float4 *)(dst + (size_t)r * cols))[c] = make_float4(w[0], w[1], w[2], w[3]);
#endif
}
