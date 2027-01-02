/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qsa_decode.cu
 * @brief  Sparse attention with a block indexer (QSA), decode: pooled-key write, indexer
 *         score, top-k block select, sparse GQA attention over the gathered rows.
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * Target: sm_37 (K80, Kepler). Compile: nvcc -ptx -arch=sm_37 qsa_decode.cu
 *
 * Math, per decode token at position p (n = p + 1 tokens, cr = compress ratio):
 *   - raw indexer key ki (idx_dim, no norm, no RoPE) from a projection outside this file;
 *   - block b = tokens cr*b .. cr*b+cr-1; when p completes it:
 *       pool[b] = RoPE(rms_norm(mean_j ki[cr*b+j]) * k_gamma, pos = cr*b);
 *   - n_blocks = n / cr; while n_blocks <= budget_blocks every token is selected (exact
 *     shortcut: dense causal attention over [0, p], no scoring);
 *   - else qi_h = RoPE(rms_norm(qi_h) * q_gamma, p) for h < n_idx_head and
 *       score[b] = sum_h relu(qi_h . pool[b]) / sqrt(idx_dim),  b < n_blocks;
 *     the budget_blocks highest-scoring blocks (equal scores: lower index first) plus the
 *     tail tokens cr*n_blocks .. p are attended;
 *   - GQA over the selected rows, fp32 softmax; the gated merge is attention.cu's
 *     fc_attn_flash_decode_combine_gated.
 * RoPE is NeoX rotate-half over dims [0, rope_dim) of a head; the angle of pair i at
 * position t is (float)t * rope_freq[i], with the rope_freq table supplied by the caller so
 * device and host angles round identically.
 *
 * Indexer state, per layer (the interface a prefill path must share):
 *   raw_ring  [cr][idx_dim]        slot p % cr holds the raw key of p until its block completes
 *   pool      [n_blocks][idx_dim]  written once per block
 * Both are binary16 when idx_f16 = 1 (the oracle keeps its indexer cache, raw and pooled keys,
 * in the K-cache type, f16), else fp32. With idx_f16 a raw key is rounded to f16 as it lands,
 * the current token's included, so the block mean is over f16 values, as the oracle pools the
 * raw keys it reads back from its cache.
 *   scores    fp32 [n_blocks]      scratch
 *   sel       int  [budget_blocks] selected block ids, ascending
 * Every kernel reads the position from a device int (pos[0] = p) and uses a fixed grid, so
 * the whole sequence is position-invariant and can live in a captured CUDA graph.
 *
 * Launches per layer and token (4, 5 with the merge):
 *   fc_qsa_idx_key_append  grid 1,                block idx_dim (multiple of 32, <= 256)
 *   fc_qsa_idx_score       grid any (grid-stride), block 32 * n_warps, n_warps >= n_idx_head
 *   fc_qsa_select_topk     grid 1,                block FC_QSA_SELECT_THREADS
 *   fc_qsa_attn_decode_q4  grid (splits, n_head_kv), block head_dim (multiple of 32, <= 256,
 *     >= 16 * G);
 *     (or fc_qsa_attn_decode / _f16 / _q8 on an fp32 / f16 / Q8_0 cache, kv_format.cuh,
 *     written by fc_qsa_kv_append_kvt for f16 and Q8_0; _q8w on a Q8_0 body with Q4's fp16
 *     sink / window shadow, both written by fc_qsa_kv_append_kvt for FC_KV_Q8W)
 *     splits * split_len >= budget_blocks * cr + cr - 1, split_len a multiple of 16;
 *     dynamic shared = 4 * (G*hd + 32*G + 3*G + 16 + 16*ceil(row_bytes/4)) bytes, G = n_head /
 *     n_head_kv, row_bytes = hd/32*18 on Q4 and 0 on fp32 (q group, scores + probs, m/l/corr,
 *     the tile's row ids, the staged V tile);
 *     partials m/l [n_head][splits], acc [n_head][splits][head_dim]
 *   fc_attn_flash_decode_combine_gated (attention.cu) with n_splits = splits.
 * Host launchers: fc_qsa_*_ctx in cuda/fc_cuda.c (the attention launcher queues the combine).
 *
 * Kepler notes: a shuffle from an inactive source lane returns 0 on sm_37, so every
 * shuffle and ballot below runs on a full, uniform warp. Shared atomics are lock-based on
 * sm_3x and serialize on a hot bin; the select histogram aggregates per warp first.
 *
 * Red-proof mutations (each must fail the gate test; never set in a real build):
 *   FC_QSA_RED_POOL_POS   pooled key roped at p instead of the block's first position
 *   FC_QSA_RED_NO_RELU    indexer heads summed without relu
 *   FC_QSA_RED_TIE_HIGH   equal scores at the budget edge keep the higher block index
 *   FC_QSA_RED_DROP_TAIL  the 0-3 tail tokens are not attended
 *   FC_QSA_RED_NO_SHADOW  Q4 attention ignores the fp16 sink/window shadow
 *   FC_QSA_RED_KV16_TRUNC f16 KV rows stored truncated instead of rounded to nearest
 *   FC_QSA_RED_KV8_BLOCK  a Q8_0 KV block quantized from its neighbour's values
 */
#include <cuda_fp16.h>

#include "kv_format.cuh"
#include "kvq4_format.cuh"
#include "megak_shared.cuh"

#define FC_QSA_FULL_MASK      0xffffffffu
#define FC_QSA_MAX_IDX_HEADS  8
#define FC_QSA_MAX_IDX_DIM    256
#define FC_QSA_IDX_LANE_ELEMS (FC_QSA_MAX_IDX_DIM / 32)
#define FC_QSA_SCORE_UNROLL   2
#define FC_QSA_SELECT_THREADS 1024
#define FC_QSA_RADIX_BINS     256
#define FC_QSA_TILE_KEYS      16
#define FC_QSA_DOT_LANES      16
#define FC_QSA_MAX_GROUPS     8
/* Rounds of 32-bit V words a tile stages per thread: 16 rows of head_dim * 18 / 32 bytes over
 * head_dim threads is 2.25 words each. */
#define FC_QSA_VSTAGE_ROUNDS  3
/* KV format of the attention template: FC_KV_FP32 / FC_KV_F16 / FC_KV_Q8 (kv_format.cuh), the
 * 4-bit cache with its fp16 shadow (kvq4_format.cuh), or FC_KV_Q8W: the Q8_0 body with the same
 * shadow. */
#define FC_QSA_KT_Q4          3
#define FC_QSA_SHADOWED(KT)   ((KT) == FC_QSA_KT_Q4 || (KT) == FC_KV_Q8W)

__device__ __forceinline__ float fc_qsa_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(FC_QSA_FULL_MASK, v, off);
    return v;
}

/* Rotate pair (a, b) of a NeoX half-split by angle; the products are pinned (no FMA
 * contraction) so the result rounds like the host reference. */
__device__ __forceinline__ void fc_qsa_rope_pair(float a, float b, float ang, float *out_a,
                                                 float *out_b) {
    const float c = cosf(ang), s = sinf(ang);
    *out_a = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
    *out_b = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
}

/* Order-preserving map of a score to an unsigned key (larger score = larger key). -0 is
 * folded onto +0 so the two compare equal, as floats do. */
__device__ __forceinline__ unsigned fc_qsa_score_key(float s) {
    const unsigned u = __float_as_uint(s == 0.0f ? 0.0f : s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* Block-wide exclusive prefix sum of v over all threads (every thread must call it).
 * Returns the exclusive sum; *total gets the block total. warp_tot: 32 ints of shared. */
__device__ int fc_qsa_block_excl_scan(int v, int *warp_tot, int *total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    int x = v;
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(FC_QSA_FULL_MASK, x, off);
        if (lane >= off)
            x += y;
    }
    if (lane == 31)
        warp_tot[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int t = lane < n_warps ? warp_tot[lane] : 0;
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(FC_QSA_FULL_MASK, t, off);
            if (lane >= off)
                t += y;
        }
        if (lane < n_warps)
            warp_tot[lane] = t;
    }
    __syncthreads();
    const int excl = x - v + (warp > 0 ? warp_tot[warp - 1] : 0);
    *total = warp_tot[n_warps - 1];
    __syncthreads();
    return excl;
}

/* Block-wide sum (every thread must call it). red: 32 floats of shared. */
__device__ float fc_qsa_block_sum(float v, float *red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    v = fc_qsa_warp_sum(v);
    if (lane == 0)
        red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < n_warps; w++)
        t += red[w];
    __syncthreads();
    return t;
}

/* Token index of the j-th attended row: identity on the dense shortcut, otherwise the
 * selected blocks' tokens in ascending block order followed by the tail. */
__device__ __forceinline__ int fc_qsa_row_of(int j, int dense, const int *sel, int n_sel_tok,
                                             int tail0, int cr) {
    if (dense)
        return j;
    if (j < n_sel_tok)
        return __ldg(&sel[j / cr]) * cr + j % cr;
    return tail0 + (j - n_sel_tok);
}

/* K or V element e of token row r from the Q4 or Q8W cache with its fp16 shadow, or from an
 * fp32 / f16 / Q8 cache. Rows are [max_seq][row_bytes] per head. */
template <int KT>
__device__ __forceinline__ float fc_qsa_kv_elem(const void *cache, const __half *sink_buf,
                                                const __half *win_buf, int r, int e, int hd,
                                                int cur_pos, int sink, int win) {
    if (!FC_QSA_SHADOWED(KT))
        return fc_kv_elem<KT>(cache, (size_t)r, e, hd);
#ifndef FC_QSA_RED_NO_SHADOW
    if (r < sink)
        return __half2float(sink_buf[(size_t)r * hd + e]);
    if (win > 0 && r > cur_pos - win)
        return __half2float(win_buf[(size_t)(r % FC_KVQ4_WMAX) * hd + e]);
#endif
    if (KT == FC_KV_Q8W)
        return fc_kv_elem<FC_KV_Q8W>(cache, (size_t)r, e, hd);
    return fc_kvq4_dequant_elem((const unsigned char *)cache +
                                    (size_t)r * fc_kvq4_row_bytes(hd), e);
}

/* The lane-owned K elements of token row r: lane + 16*i for i < chunk, into kreg (the fp16
 * shadow, the Q4 body through the hoisted chunk decode, or an fp32 / f16 / Q8 cache). */
template <int KT>
__device__ __forceinline__ void fc_qsa_k_lane_chunk(const void *k_head, const __half *sink_buf,
                                                    const __half *win_buf, int r, int lane,
                                                    int chunk, int hd, int cur_pos, int sink,
                                                    int win, float *kreg) {
    const bool Q4 = KT == FC_QSA_KT_Q4, SH = FC_QSA_SHADOWED(KT);
    if (!SH) {
#pragma unroll
        for (int i = 0; i < FC_KVQ4_LANE_CHUNK_MAX; i++)
            if (i < chunk)
                kreg[i] = fc_kv_elem<KT>(k_head, (size_t)r, lane + i * FC_QSA_DOT_LANES, hd);
        return;
    }
    const __half *shadow = NULL;
#ifndef FC_QSA_RED_NO_SHADOW
    if (r < sink)
        shadow = sink_buf + (size_t)r * hd;
    else if (win > 0 && r > cur_pos - win)
        shadow = win_buf + (size_t)(r % FC_KVQ4_WMAX) * hd;
#endif
    if (Q4 && !shadow) {
        fc_kvq4_dequant_lane_chunk((const unsigned char *)k_head +
                                       (size_t)r * fc_kvq4_row_bytes(hd), lane, chunk, kreg);
        return;
    }
    if (!shadow) {   /* Q8W body */
#pragma unroll
        for (int i = 0; i < FC_KVQ4_LANE_CHUNK_MAX; i++)
            if (i < chunk)
                kreg[i] = fc_kv_elem<FC_KV_Q8W>(k_head, (size_t)r, lane + i * FC_QSA_DOT_LANES, hd);
        return;
    }
#pragma unroll
    for (int i = 0; i < FC_KVQ4_LANE_CHUNK_MAX; i++)
        if (i < chunk)
            kreg[i] = __half2float(shadow[lane + i * FC_QSA_DOT_LANES]);
}

/* Shared body of the sparse decode attention (see the file header for the contract). One
 * block per (split, kv head): it walks its slice of the attended-row list in tiles of 16
 * keys. Each tile's K is decoded straight into registers by the 16-lane dot lanes; a Q4
 * tile's V is staged in shared as raw words (gathered per row, loads issued before the q.k
 * work) and decoded per element in the PV loop, thread tid owning output dim tid. An empty
 * split leaves m = -inf, l = 0, acc = 0, which the combine weights to zero. */
/* PIN (the rows launch): the PV update in explicit roundings, the form nvcc contracts the one-row
 * kernels' source to (their PTX): at a tile's first key acc = fma(corr, acc, v * p), then
 * acc = fma(v, p, acc). Inlined into another kernel, the plain source may contract the other way
 * (fma(p, v, corr * acc)): a different rounding. */
template <int KT, bool PIN = false>
__device__ void fc_qsa_attn_decode_body(const float *q, const void *k_cache,
                                        const void *v_cache, const __half *k_sink,
                                        const __half *v_sink, const __half *k_win,
                                        const __half *v_win, const int *sel, const int *pos,
                                        float *m_out, float *l_out, float *acc_out,
                                        int kv_groups, int head_dim, int max_seq, int cr,
                                        int budget_blocks, int split_len, int sink, int win,
                                        float scale) {
    const int p = pos[0], n_blocks = (p + 1) / cr, dense = n_blocks <= budget_blocks;
    const int tail0 = n_blocks * cr, n_sel_tok = budget_blocks * cr;
#ifdef FC_QSA_RED_DROP_TAIL
    const int n_rows = dense ? p + 1 : n_sel_tok;
#else
    const int n_rows = dense ? p + 1 : n_sel_tok + (p + 1 - tail0);
#endif
    const int split = blockIdx.x, n_splits = gridDim.x, kvh = blockIdx.y, tid = threadIdx.x;
    const int G = kv_groups, hd = head_dim;
    const int j_lo = split * split_len;
    const int j_hi = min(n_rows, j_lo + split_len);
    const bool Q4 = KT == FC_QSA_KT_Q4, SH = FC_QSA_SHADOWED(KT);
    const int row_bytes = Q4 ? fc_kvq4_row_bytes(hd) : 0;
    const int row_words = row_bytes / 4;
    const int vstage = Q4 && (row_bytes & 3) == 0;

    extern __shared__ float sh[];
    float *q_s = sh;
    float *score_s = q_s + G * hd;
    float *p_s = score_s + G * FC_QSA_TILE_KEYS;
    float *m_s = p_s + G * FC_QSA_TILE_KEYS;
    float *l_s = m_s + G;
    float *corr_s = l_s + G;
    int *row_s = (int *)(corr_s + G);
    unsigned int *v_sh = (unsigned int *)(row_s + FC_QSA_TILE_KEYS);

    const float *q_base = q + (size_t)kvh * G * hd;
    for (int g = 0; g < G; g++)
        q_s[g * hd + tid] = q_base[(size_t)g * hd + tid];
    if (tid < G) {
        m_s[tid] = -__int_as_float(0x7f800000);
        l_s[tid] = 0.0f;
    }
    __syncthreads();

    /* Register accumulators indexed only by unrolled compile-time g: a runtime-bounded
     * loop would put them in local memory (ptxas then shows a stack frame, not a spill). */
    float acc[FC_QSA_MAX_GROUPS];
#pragma unroll
    for (int g = 0; g < FC_QSA_MAX_GROUPS; g++)
        acc[g] = 0.0f;

    const size_t head_rows = (size_t)kvh * max_seq;
    const size_t row_size = Q4 ? (size_t)row_bytes : (size_t)fc_kv_row_bytes(KT, hd);
    const void *k_head = (const char *)k_cache + head_rows * row_size;
    const void *v_head = (const char *)v_cache + head_rows * row_size;
    const __half *k_sink_h = SH ? k_sink + (size_t)kvh * FC_KVQ4_SINKMAX * hd : NULL;
    const __half *v_sink_h = SH ? v_sink + (size_t)kvh * FC_KVQ4_SINKMAX * hd : NULL;
    const __half *k_win_h = SH ? k_win + (size_t)kvh * FC_KVQ4_WMAX * hd : NULL;
    const __half *v_win_h = SH ? v_win + (size_t)kvh * FC_KVQ4_WMAX * hd : NULL;
    const int ky = tid / FC_QSA_DOT_LANES, lane = tid % FC_QSA_DOT_LANES;
    const int keys_per_pass = blockDim.x / FC_QSA_DOT_LANES, chunk = hd / FC_QSA_DOT_LANES;
    /* Element tid of a staged Q4 row: its block's scale and its code byte / nibble. */
    const int vlocal = tid & (FC_KVQ4_BLK - 1), vhalf = FC_KVQ4_BLK / 2;
    const int vbyte = 2 + (vlocal < vhalf ? vlocal : vlocal - vhalf);
    const int vshift = vlocal < vhalf ? 0 : 4;
    const int vqoff = (tid / FC_KVQ4_BLK) * FC_KVQ4_BLK_BYTES;

    for (int j0 = j_lo; j0 < j_hi; j0 += FC_QSA_TILE_KEYS) {
        const int tk = min(FC_QSA_TILE_KEYS, j_hi - j0);
        if (tid < tk)
            row_s[tid] = fc_qsa_row_of(j0 + tid, dense, sel, n_sel_tok, tail0, cr);
        __syncthreads();

        /* The tile's V words, gathered per row; in flight across the q.k work. */
        unsigned int vw[FC_QSA_VSTAGE_ROUNDS];
#pragma unroll
        for (int rd = 0; rd < FC_QSA_VSTAGE_ROUNDS; rd++) {
            const int w = tid + rd * blockDim.x, j = w / (row_words > 0 ? row_words : 1);
            vw[rd] = 0u;
            if (vstage && w < tk * row_words)
                vw[rd] = ((const unsigned int *)((const unsigned char *)v_head +
                                                 (size_t)row_s[j] * row_bytes))[w - j * row_words];
        }

        /* q.k: 16 lanes per key, every lane of the warp iterating the same passes so the
         * width-16 shuffle never reads an inactive lane. */
        for (int k0 = 0; k0 < FC_QSA_TILE_KEYS; k0 += keys_per_pass) {
            const int kk = k0 + ky;
            float kreg[FC_KVQ4_LANE_CHUNK_MAX];
            float part[FC_QSA_MAX_GROUPS];
#pragma unroll
            for (int g = 0; g < FC_QSA_MAX_GROUPS; g++)
                part[g] = 0.0f;
            if (kk < tk) {
                fc_qsa_k_lane_chunk<KT>(k_head, k_sink_h, k_win_h, row_s[kk], lane, chunk, hd,
                                        p, sink, win, kreg);
#pragma unroll
                for (int i = 0; i < FC_KVQ4_LANE_CHUNK_MAX; i++) {
                    if (i < chunk) {
                        const int e = lane + i * FC_QSA_DOT_LANES;
#pragma unroll
                        for (int g = 0; g < FC_QSA_MAX_GROUPS; g++)
                            if (g < G)
                                part[g] += q_s[g * hd + e] * kreg[i];
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < FC_QSA_MAX_GROUPS; g++) {
                if (g < G) {
                    float s = part[g];
                    for (int off = FC_QSA_DOT_LANES / 2; off > 0; off >>= 1)
                        s += __shfl_down_sync(FC_QSA_FULL_MASK, s, (unsigned)off,
                                              FC_QSA_DOT_LANES);
                    if (lane == 0 && kk < tk)
                        score_s[g * FC_QSA_TILE_KEYS + kk] = s * scale;
                }
            }
        }
#pragma unroll
        for (int rd = 0; rd < FC_QSA_VSTAGE_ROUNDS; rd++) {
            const int w = tid + rd * blockDim.x;
            if (vstage && w < tk * row_words)
                v_sh[w] = vw[rd];
        }
        __syncthreads();

        /* Online softmax update, one thread per (group head g, key j): 16 lanes per head,
         * the tile sum reduced across them. m_old is read before the reduction, which is
         * warp-synchronous, so lane 0's write cannot race the other lanes' read. */
        if (tid < G * FC_QSA_TILE_KEYS) {
            const int g = tid / FC_QSA_TILE_KEYS, j = tid % FC_QSA_TILE_KEYS;
            const float *sc = score_s + g * FC_QSA_TILE_KEYS;
            const float m_old = m_s[g];
            float m_new = m_old;
            for (int jj = 0; jj < tk; jj++)
                m_new = fmaxf(m_new, sc[jj]);
            const float pj = j < tk ? expf(sc[j] - m_new) : 0.0f;
            p_s[j * G + g] = pj;
            float sum = pj;
            for (int off = FC_QSA_TILE_KEYS / 2; off > 0; off >>= 1)
                sum += __shfl_xor_sync(FC_QSA_FULL_MASK, sum, off, FC_QSA_TILE_KEYS);
            if (j == 0) {
                const float corr = expf(m_old - m_new);
                l_s[g] = l_s[g] * corr + sum;
                m_s[g] = m_new;
                corr_s[g] = corr;
            }
        }
        __syncthreads();

        for (int j = 0; j < tk; j++) {
            const int r = row_s[j];
            float vv;
            if (vstage && !fc_kvq4_is_fp16(r, p, sink, win)) {
                /* Inline: through a generic-pointer helper ptxas loses the shared space. */
                const unsigned char *bp = (const unsigned char *)v_sh + j * row_bytes + vqoff;
                const unsigned short d_bits = (unsigned short)(bp[0] | (bp[1] << 8));
                const float d = __half2float(__ushort_as_half(d_bits));
                vv = (float)(((bp[vbyte] >> vshift) & 0xF) - 8) * d;
            } else {
                vv = fc_qsa_kv_elem<KT>(v_head, v_sink_h, v_win_h, r, tid, hd, p, sink, win);
            }
            const float *pj_s = p_s + j * G;
#pragma unroll
            for (int g = 0; g < FC_QSA_MAX_GROUPS; g++) {
                if (g < G && PIN) {
                    acc[g] = j == 0 ? __fmaf_rn(corr_s[g], acc[g], __fmul_rn(vv, pj_s[g]))
                                    : __fmaf_rn(vv, pj_s[g], acc[g]);
                } else if (g < G) {
                    if (j == 0)
                        acc[g] *= corr_s[g];
                    acc[g] += pj_s[g] * vv;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < FC_QSA_MAX_GROUPS; g++) {
        if (g < G) {
            const size_t po = ((size_t)kvh * G + g) * n_splits + split;
            acc_out[po * hd + tid] = acc[g];
            if (tid == 0) {
                m_out[po] = m_s[g];
                l_out[po] = l_s[g];
            }
        }
    }
}

/* Radix-select pass: histogram the digit at `shift` of every key matching (prefix, mask).
 * Lanes of a warp holding the same digit are counted with one atomic (ballot loop), which
 * keeps the lock-based Kepler shared atomics off a hot bin. */
__device__ void fc_qsa_radix_histogram(const float *scores, int n_blocks, unsigned prefix,
                                       unsigned mask, int shift, unsigned *hist) {
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < FC_QSA_RADIX_BINS; i += blockDim.x)
        hist[i] = 0;
    __syncthreads();
    for (int base = 0; base < n_blocks; base += blockDim.x) {
        const int b = base + threadIdx.x;
        const unsigned key = b < n_blocks ? fc_qsa_score_key(scores[b]) : 0u;
        const int cand = b < n_blocks && (key & mask) == prefix;
        const unsigned digit = (key >> shift) & (FC_QSA_RADIX_BINS - 1);
        unsigned pending = __ballot_sync(FC_QSA_FULL_MASK, cand);
        while (pending) {
            const int leader = __ffs(pending) - 1;
            const unsigned lead_digit = __shfl_sync(FC_QSA_FULL_MASK, digit, leader);
            const unsigned same =
                __ballot_sync(FC_QSA_FULL_MASK, cand && digit == lead_digit) & pending;
            if (lane == leader)
                atomicAdd(&hist[lead_digit], (unsigned)__popc(same));
            pending &= ~same;
        }
    }
    __syncthreads();
}

/* Warp 0: the digit at `shift` holding the keep-th largest candidate. Each lane sums 8 bins
 * from the top, a lane scan finds the lane whose bins cross keep, and that lane walks its
 * bins; it updates the prefix, mask, the count still to keep within the digit (keep) and the
 * digit's population (eq). Every lane reads keep before the scan, so the one write cannot
 * race a read. */
__device__ void fc_qsa_radix_pick(const unsigned *hist, int shift, unsigned *prefix,
                                  unsigned *mask, unsigned *keep, unsigned *eq) {
    const int lane = threadIdx.x & 31, per_lane = FC_QSA_RADIX_BINS / 32;
    const int top = FC_QSA_RADIX_BINS - 1 - lane * per_lane;
    const unsigned want = *keep;
    unsigned cnt = 0;
    for (int i = 0; i < per_lane; i++)
        cnt += hist[top - i];
    unsigned incl = cnt;
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned y = __shfl_up_sync(FC_QSA_FULL_MASK, incl, off);
        if (lane >= off)
            incl += y;
    }
    const unsigned excl = incl - cnt;
    if (excl < want && want <= incl) {
        unsigned above = excl;
        int d = top;
        while (above + hist[d] < want)
            above += hist[d--];
        *keep = want - above;
        *eq = hist[d];
        *prefix |= (unsigned)d << shift;
        *mask |= (unsigned)(FC_QSA_RADIX_BINS - 1) << shift;
    }
}

/* Up to FC_QSA_ROWS_MAX decode rows of different sequences in one launch (by value: a graph
 * records it). Row r's partials sit at m / l + r * n_head * splits and acc + r * n_head * splits
 * * head_dim, so the combine takes all rows as n * n_head heads. */
#define FC_QSA_ROWS_MAX 4
typedef struct {
    const float *q[FC_QSA_ROWS_MAX];
    const void *k[FC_QSA_ROWS_MAX], *v[FC_QSA_ROWS_MAX];
    const int *sel[FC_QSA_ROWS_MAX], *pos[FC_QSA_ROWS_MAX];
} fc_qsa_rows;

/* fc_qsa_attn_decode_f16 / _q8 for row blockIdx.z of rows: grid (splits, n_head_kv, n). Each
 * row runs the one-row kernel's body on its own pointers (the PV update pinned to the one-row
 * kernels' contraction), so its partials have their bits. */
template <int KT>
__device__ __forceinline__ void fc_qsa_attn_rows_body(const fc_qsa_rows &rows, float *m_out,
                                                      float *l_out, float *acc_out,
                                                      int kv_groups, int head_dim, int max_seq,
                                                      int cr, int budget_blocks, int split_len,
                                                      float scale) {
    const int r = blockIdx.z;
    const size_t per = (size_t)gridDim.y * kv_groups * gridDim.x;   /* n_head * splits */
    fc_qsa_attn_decode_body<KT, true>(rows.q[r], rows.k[r], rows.v[r], NULL, NULL, NULL, NULL,
                                rows.sel[r], rows.pos[r], m_out + r * per, l_out + r * per,
                                acc_out + r * per * head_dim, kv_groups, head_dim, max_seq, cr,
                                budget_blocks, split_len, 0, 0, scale);
}

extern "C" {

/*
 * Raw indexer key of token p into the ring; when p completes its block, the pooled key.
 *
 * ki:       fp32 [idx_dim] raw key of p (no norm, no RoPE)
 * raw_ring: [cr][idx_dim]; slot j holds token cr*(p/cr)+j until its block completes
 * pool:     [n_blocks][idx_dim]; row p/cr written when (p+1) % cr == 0
 *           (raw_ring and pool are __half when idx_f16, else fp32)
 * k_gamma:  fp32 [idx_dim] key-norm weight (the (1+w) fold already applied)
 * rope_freq: fp32 [rope_dim/2]
 * Grid 1, block idx_dim threads (multiple of 32, <= FC_QSA_MAX_IDX_DIM).
 */
/* FC_MK_REG(fc_qsa_idx_key_append, SYNC, const float *ki, void *raw_ring, void *pool,
 *           int idx_f16, const float *k_gamma, const float *rope_freq, const int *pos,
 *           int idx_dim, int rope_dim, int cr, float eps) */
__global__ void fc_qsa_idx_key_append(const float *ki, void *raw_ring, void *pool,
                                      int idx_f16, const float *k_gamma,
                                      const float *rope_freq, const int *pos, int idx_dim,
                                      int rope_dim, int cr, float eps) {
    __shared__ float s_v[FC_QSA_MAX_IDX_DIM];
    __shared__ float s_red[32];
    const int tid = threadIdx.x, p = pos[0];
    const __half kh = __float2half_rn(ki[tid]);
    if ((p + 1) % cr != 0) {
        const int slot = (p % cr) * idx_dim + tid;
        if (idx_f16)
            ((__half *)raw_ring)[slot] = kh;
        else
            ((float *)raw_ring)[slot] = ki[tid];
        return;
    }
    /* Mean in token order, matching the reference's sequential sum. */
    float sum = 0.0f;
    for (int j = 0; j < cr - 1; j++)
        sum = __fadd_rn(sum, idx_f16 ? __half2float(((const __half *)raw_ring)[j * idx_dim + tid])
                                     : ((const float *)raw_ring)[j * idx_dim + tid]);
    sum = __fadd_rn(sum, idx_f16 ? __half2float(kh) : ki[tid]);
    const float v = sum / (float)cr;
    const float ss = fc_qsa_block_sum(__fmul_rn(v, v), s_red);
    const float inv = 1.0f / sqrtf(ss / (float)idx_dim + eps);
    s_v[tid] = __fmul_rn(__fmul_rn(v, inv), k_gamma[tid]);
    __syncthreads();
    const int b = p / cr, half = rope_dim / 2;
#ifdef FC_QSA_RED_POOL_POS
    const int rope_pos = p;
#else
    const int rope_pos = b * cr;
#endif
    float out = s_v[tid];
    if (tid < rope_dim) {
        const int i = tid < half ? tid : tid - half;
        float ra, rb;
        fc_qsa_rope_pair(s_v[i], s_v[i + half], (float)rope_pos * rope_freq[i], &ra, &rb);
        out = tid < half ? ra : rb;
    }
    const size_t dst = (size_t)b * idx_dim + tid;
    if (idx_f16)
        ((__half *)pool)[dst] = __float2half_rn(out);
    else
        ((float *)pool)[dst] = out;
}

/*
 * Indexer scores of every complete block for the query at p. Exits at once on the exact
 * shortcut (n_blocks <= budget_blocks).
 *
 * qi:      fp32 [n_idx_head][idx_dim] raw indexer query of p (normed and roped here)
 * q_gamma: fp32 [idx_dim]
 * pool:    as fc_qsa_idx_key_append; scores: fp32 [n_blocks] (written)
 * Any grid (blocks stride over the keys, one warp per key), block 32 * n_warps threads with
 * n_warps >= n_idx_head; idx_dim a multiple of 32, <= FC_QSA_MAX_IDX_DIM.
 */
/* FC_MK_REG(fc_qsa_idx_score, SYNC, const float *qi, const float *q_gamma,
 *           const float *rope_freq, const void *pool, int idx_f16, float *scores,
 *           const int *pos, int n_idx_head, int idx_dim, int rope_dim, int cr,
 *           int budget_blocks, float eps) */
__global__ void fc_qsa_idx_score(const float *qi, const float *q_gamma,
                                 const float *rope_freq, const void *pool, int idx_f16,
                                 float *scores, const int *pos, int n_idx_head, int idx_dim,
                                 int rope_dim, int cr, int budget_blocks, float eps) {
    FC_MK_SHARED(float, q_s, FC_QSA_MAX_IDX_HEADS * FC_QSA_MAX_IDX_DIM, 0);
    const int p = pos[0], n_blocks = (p + 1) / cr;
    if (n_blocks <= budget_blocks)
        return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5, per_lane = idx_dim / 32, half = rope_dim / 2;

    if (warp < n_idx_head) {
        float x[FC_QSA_IDX_LANE_ELEMS];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < FC_QSA_IDX_LANE_ELEMS; i++) {
            x[i] = i < per_lane ? qi[warp * idx_dim + lane + 32 * i] : 0.0f;
            ss += x[i] * x[i];
        }
        ss = fc_qsa_warp_sum(ss);
        const float inv = 1.0f / sqrtf(ss / (float)idx_dim + eps);
#pragma unroll
        for (int i = 0; i < FC_QSA_IDX_LANE_ELEMS; i++) {
            const int e = lane + 32 * i;
            if (i < per_lane)
                q_s[warp * idx_dim + e] = __fmul_rn(__fmul_rn(x[i], inv), q_gamma[e]);
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < n_idx_head * half; t += blockDim.x) {
        const int h = t / half, i = t % half;
        float *qh = q_s + h * idx_dim;
        fc_qsa_rope_pair(qh[i], qh[i + half], (float)p * rope_freq[i], &qh[i], &qh[i + half]);
    }
    __syncthreads();

    const float norm = sqrtf((float)idx_dim);
    const int stride = gridDim.x * n_warps * FC_QSA_SCORE_UNROLL;
    /* FC_QSA_SCORE_UNROLL keys per warp per pass, all loads issued before the dots. */
    for (int b0 = (blockIdx.x * n_warps + warp) * FC_QSA_SCORE_UNROLL; b0 < n_blocks;
         b0 += stride) {
        float k[FC_QSA_SCORE_UNROLL][FC_QSA_IDX_LANE_ELEMS];
#pragma unroll
        for (int u = 0; u < FC_QSA_SCORE_UNROLL; u++) {
#pragma unroll
            for (int i = 0; i < FC_QSA_IDX_LANE_ELEMS; i++) {
                const size_t src = (size_t)(b0 + u) * idx_dim + lane + 32 * i;
                k[u][i] = i >= per_lane || b0 + u >= n_blocks ? 0.0f
                          : idx_f16 ? __half2float(((const __half *)pool)[src])
                                    : ((const float *)pool)[src];
            }
        }
#pragma unroll
        for (int u = 0; u < FC_QSA_SCORE_UNROLL; u++) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < FC_QSA_MAX_IDX_HEADS; h++) {
                if (h < n_idx_head) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < FC_QSA_IDX_LANE_ELEMS; i++)
                        if (i < per_lane)
                            d += q_s[h * idx_dim + lane + 32 * i] * k[u][i];
                    d = fc_qsa_warp_sum(d);
#ifdef FC_QSA_RED_NO_RELU
                    s += d;
#else
                    s += d > 0.0f ? d : 0.0f;
#endif
                }
            }
            if (lane == 0 && b0 + u < n_blocks)
                scores[b0 + u] = s / norm;
        }
    }
}

/*
 * The budget_blocks highest scores among n_blocks, ties to the lower block index, written
 * to sel in ascending block order. Exact radix select over the order-preserving keys
 * (4 passes of 8 bits find the budget-th key T and how many keys equal to T to keep), then
 * one ordered pass that keeps every key above T and the first keys equal to T. Exits at
 * once on the exact shortcut. Grid 1, block FC_QSA_SELECT_THREADS.
 */
__global__ void __launch_bounds__(FC_QSA_SELECT_THREADS)
fc_qsa_select_topk(const float *scores, int *sel, const int *pos, int cr, int budget_blocks) {
    __shared__ unsigned hist[FC_QSA_RADIX_BINS];
    __shared__ unsigned s_prefix, s_mask, s_keep, s_eq;
    __shared__ int warp_tot[32];
    const int p = pos[0], n_blocks = (p + 1) / cr;
    if (n_blocks <= budget_blocks)
        return;
    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_keep = (unsigned)budget_blocks;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        fc_qsa_radix_histogram(scores, n_blocks, s_prefix, s_mask, shift, hist);
        if (threadIdx.x < 32)
            fc_qsa_radix_pick(hist, shift, &s_prefix, &s_mask, &s_keep, &s_eq);
        __syncthreads();
    }
    const unsigned thr = s_prefix;
    const int keep_eq = (int)s_keep;
#ifdef FC_QSA_RED_TIE_HIGH
    const int skip_eq = (int)s_eq - keep_eq;
#endif
    int n_eq = 0, n_sel = 0;
    for (int base = 0; base < n_blocks && n_sel < budget_blocks; base += blockDim.x) {
        const int b = base + threadIdx.x;
        const unsigned key = b < n_blocks ? fc_qsa_score_key(scores[b]) : 0u;
        const int gt = b < n_blocks && key > thr, eq = b < n_blocks && key == thr;
        int eq_total = 0, sel_total = 0;
        const int eq_rank = n_eq + fc_qsa_block_excl_scan(eq, warp_tot, &eq_total);
#ifdef FC_QSA_RED_TIE_HIGH
        const int take = gt || (eq && eq_rank >= skip_eq);
#else
        const int take = gt || (eq && eq_rank < keep_eq);
#endif
        const int slot = n_sel + fc_qsa_block_excl_scan(take, warp_tot, &sel_total);
        if (take)
            sel[slot] = b;
        n_eq += eq_total;
        n_sel += sel_total;
    }
}

/*
 * Sparse GQA decode attention over the selected rows of a Q4_0 KV cache with its fp16
 * sink / recent-window shadow (kvq4_format.cuh; caches as fc_attn_kv_append_q4 writes
 * them). q: fp32 [n_head][head_dim] (normed + roped); sel from fc_qsa_select_topk.
 * Writes split partials for fc_attn_flash_decode_combine_gated; see the file header.
 */
__global__ void fc_qsa_attn_decode_q4(const float *q, const unsigned char *k_cache,
                                      const unsigned char *v_cache, const __half *k_sink,
                                      const __half *v_sink, const __half *k_win,
                                      const __half *v_win, const int *sel, const int *pos,
                                      float *m_out, float *l_out, float *acc_out,
                                      int kv_groups, int head_dim, int max_seq, int cr,
                                      int budget_blocks, int split_len, int sink, int win,
                                      float scale) {
    fc_qsa_attn_decode_body<FC_QSA_KT_Q4>(q, k_cache, v_cache, k_sink, v_sink, k_win, v_win, sel,
                                  pos, m_out, l_out, acc_out, kv_groups, head_dim, max_seq,
                                  cr, budget_blocks, split_len, sink, win, scale);
}

/* As fc_qsa_attn_decode_q4 with a Q8_0 body (FC_KV_Q8W: kv_format.cuh rows) under the same fp16
 * sink / window shadow (caches as fc_qsa_kv_append_kvt writes them for FC_KV_Q8W). */
__global__ void fc_qsa_attn_decode_q8w(const float *q, const void *k_cache, const void *v_cache,
                                       const __half *k_sink, const __half *v_sink,
                                       const __half *k_win, const __half *v_win, const int *sel,
                                       const int *pos, float *m_out, float *l_out,
                                       float *acc_out, int kv_groups, int head_dim, int max_seq,
                                       int cr, int budget_blocks, int split_len, int sink,
                                       int win, float scale) {
    fc_qsa_attn_decode_body<FC_KV_Q8W>(q, k_cache, v_cache, k_sink, v_sink, k_win, v_win, sel,
                                       pos, m_out, l_out, acc_out, kv_groups, head_dim, max_seq,
                                       cr, budget_blocks, split_len, sink, win, scale);
}

/* As fc_qsa_attn_decode_q4 over an fp32 cache [n_head_kv][max_seq][head_dim]. */
__global__ void fc_qsa_attn_decode(const float *q, const float *k_cache, const float *v_cache,
                                   const int *sel, const int *pos, float *m_out, float *l_out,
                                   float *acc_out, int kv_groups, int head_dim, int max_seq,
                                   int cr, int budget_blocks, int split_len, float scale) {
    fc_qsa_attn_decode_body<FC_KV_FP32>(q, k_cache, v_cache, NULL, NULL, NULL, NULL, sel, pos,
                                        m_out, l_out, acc_out, kv_groups, head_dim, max_seq, cr,
                                        budget_blocks, split_len, 0, 0, scale);
}

/* As fc_qsa_attn_decode over an f16 cache (kv_format.cuh, FC_KV_F16). */
/* FC_MK_REG(fc_qsa_attn_decode_f16, SYNC HEAVY, const float *q, const void *k_cache,
 *           const void *v_cache, const int *sel, const int *pos, float *m_out, float *l_out,
 *           float *acc_out, int kv_groups, int head_dim, int max_seq, int cr,
 *           int budget_blocks, int split_len, float scale) */
__global__ void fc_qsa_attn_decode_f16(const float *q, const void *k_cache, const void *v_cache,
                                       const int *sel, const int *pos, float *m_out,
                                       float *l_out, float *acc_out, int kv_groups, int head_dim,
                                       int max_seq, int cr, int budget_blocks, int split_len,
                                       float scale) {
    fc_qsa_attn_decode_body<FC_KV_F16>(q, k_cache, v_cache, NULL, NULL, NULL, NULL, sel, pos,
                                       m_out, l_out, acc_out, kv_groups, head_dim, max_seq, cr,
                                       budget_blocks, split_len, 0, 0, scale);
}

/* As fc_qsa_attn_decode over a Q8_0 cache (kv_format.cuh, FC_KV_Q8). */
__global__ void fc_qsa_attn_decode_q8(const float *q, const void *k_cache, const void *v_cache,
                                      const int *sel, const int *pos, float *m_out,
                                      float *l_out, float *acc_out, int kv_groups, int head_dim,
                                      int max_seq, int cr, int budget_blocks, int split_len,
                                      float scale) {
    fc_qsa_attn_decode_body<FC_KV_Q8>(q, k_cache, v_cache, NULL, NULL, NULL, NULL, sel, pos,
                                      m_out, l_out, acc_out, kv_groups, head_dim, max_seq, cr,
                                      budget_blocks, split_len, 0, 0, scale);
}

/*
 * Append n K/V rows to an f16, Q8_0 or Q8W cache (kv_format.cuh). k_new, v_new: fp32
 * [n][n_head_kv][head_dim] (post q/k norm + RoPE; V as projected); row t lands at position
 * pos0 + t of caches [n_head_kv][max_seq][row_bytes]. Grid (n, n_head_kv, 2: K then V), block
 * head_dim threads (a multiple of 32, <= 1024), dynamic shared head_dim floats. Q8: warp w
 * quantizes block w of the row. Q8W also writes the fp16 shadow as fc_attn_kv_append_q4 does:
 * the sink rows [n_head_kv][FC_KVQ4_SINKMAX][head_dim] for positions < sink, and the window ring
 * [n_head_kv][FC_KVQ4_WMAX][head_dim] at slot pos % WMAX when win > 0.
 */
static __device__ __forceinline__ void kv_append_kvt_body(const float *k_new, const float *v_new,
                                                          void *k_cache, void *v_cache,
                                                          __half *k_sink, __half *v_sink,
                                                          __half *k_win, __half *v_win,
                                                          int n_head_kv, int head_dim, int max_seq,
                                                          int pos0, int sink, int win,
                                                          int kv_type) {
    extern __shared__ float row[];
    const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
    const float *src = (blockIdx.z ? v_new : k_new) + ((size_t)t * n_head_kv + h) * head_dim;
    const size_t r = (size_t)h * max_seq + (size_t)(pos0 + t);
    unsigned char *dst = (unsigned char *)(blockIdx.z ? v_cache : k_cache) +
                         r * (size_t)fc_kv_row_bytes(kv_type, head_dim);
    const float x = src[e];
    if (kv_type == FC_KV_Q8W) {
        const int p = pos0 + t;
        if (p < sink)
            (blockIdx.z ? v_sink : k_sink)[((size_t)h * FC_KVQ4_SINKMAX + p) * head_dim + e] =
                __float2half_rn(x);
        if (win > 0)
            (blockIdx.z ? v_win : k_win)[((size_t)h * FC_KVQ4_WMAX + p % FC_KVQ4_WMAX) * head_dim +
                                         e] = __float2half_rn(x);
    }
    if (kv_type == FC_KV_F16) {
#ifdef FC_QSA_RED_KV16_TRUNC
        ((__half *)dst)[e] = __float2half_rz(x);
#else
        ((__half *)dst)[e] = __float2half_rn(x);
#endif
        return;
    }
    row[e] = x;
    __syncthreads();
    const int b = e / FC_KVQ8_BLK;
#ifdef FC_QSA_RED_KV8_BLOCK
    const int bq = b > 0 ? b - 1 : b;   /* a block quantized with its neighbour's values */
#else
    const int bq = b;
#endif
    fc_kvq8_quant_block(row + bq * FC_KVQ8_BLK, dst + (size_t)b * FC_KVQ8_BLK_BYTES,
                        e & (FC_KVQ8_BLK - 1));
}

__global__ void fc_qsa_kv_append_kvt(const float *k_new, const float *v_new, void *k_cache,
                                     void *v_cache, __half *k_sink, __half *v_sink,
                                     __half *k_win, __half *v_win, int n_head_kv, int head_dim,
                                     int max_seq, int pos0, int sink, int win, int kv_type) {
    kv_append_kvt_body(k_new, v_new, k_cache, v_cache, k_sink, v_sink, k_win, v_win, n_head_kv,
                       head_dim, max_seq, pos0, sink, win, kv_type);
}

/* fc_qsa_kv_append_kvt with the first row's position in device int pos[0] (CUDA-graph capture).
 * Same body and launch shape, so the same bytes as the host-position kernel at pos0 = pos[0]. */
/* FC_MK_REG(fc_qsa_kv_append_kvt_dpos, SYNC, const float *k_new, const float *v_new,
 *           void *k_cache, void *v_cache, __half *k_sink, __half *v_sink, __half *k_win,
 *           __half *v_win, int n_head_kv, int head_dim, int max_seq, const int *pos, int sink,
 *           int win, int kv_type) */
__global__ void fc_qsa_kv_append_kvt_dpos(const float *k_new, const float *v_new, void *k_cache,
                                          void *v_cache, __half *k_sink, __half *v_sink,
                                          __half *k_win, __half *v_win, int n_head_kv,
                                          int head_dim, int max_seq, const int *pos, int sink,
                                          int win, int kv_type) {
    kv_append_kvt_body(k_new, v_new, k_cache, v_cache, k_sink, v_sink, k_win, v_win, n_head_kv,
                       head_dim, max_seq, pos[0], sink, win, kv_type);
}

/* The rows launches (fc_qsa_attn_decode_rows_ctx); not megakernel ops. */
#ifndef FC_MEGAK_PRELUDE_CUH
__global__ void fc_qsa_attn_decode_f16_rows(fc_qsa_rows rows, float *m_out, float *l_out,
                                            float *acc_out, int kv_groups, int head_dim,
                                            int max_seq, int cr, int budget_blocks,
                                            int split_len, float scale) {
    fc_qsa_attn_rows_body<FC_KV_F16>(rows, m_out, l_out, acc_out, kv_groups, head_dim, max_seq,
                                     cr, budget_blocks, split_len, scale);
}

__global__ void fc_qsa_attn_decode_q8_rows(fc_qsa_rows rows, float *m_out, float *l_out,
                                           float *acc_out, int kv_groups, int head_dim,
                                           int max_seq, int cr, int budget_blocks,
                                           int split_len, float scale) {
    fc_qsa_attn_rows_body<FC_KV_Q8>(rows, m_out, l_out, acc_out, kv_groups, head_dim, max_seq,
                                    cr, budget_blocks, split_len, scale);
}
#endif

} /* extern "C" */
