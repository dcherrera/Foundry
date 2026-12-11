/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qsa_prefill.cu
 * @brief  Qwen4 sparse attention (QSA) for a prefill chunk: block indexer, per-query top-k
 *         block selection, sparse causal GQA attention.
 *
 * Target: sm_37 (K80, Kepler). Compile: nvcc -ptx -arch=sm_37 qsa_prefill.cu
 *
 * The math (one query at position p, compress C, budget kb blocks):
 *   pooled key of block b (tokens bC..bC+C-1), written once when the block completes:
 *       kb_b = c(RoPE(k_norm(sum_j c(raw[bC+j]) * (1/C)), bC)),  c = rounding to the cache type
 *   indexer query: qi_h = RoPE(q_norm(qi_h), p), h < H
 *   score[b] = (sum_h relu(qi_h . kb_b)) / sqrt(D), b < nb = (p+1)/C
 *   selection: the kb highest-scoring blocks (ties: lower block index wins) plus the tail
 *       tokens nb*C..p; while nb <= kb every block is selected (dense causal attention)
 *   attention: GQA softmax(q K^T * scale) V over the selected tokens only.
 * RoPE is NeoX rotate-half over dims [0, rope_dim); the angle of pair i at position t is
 * (float)t * rope_freq[i], a caller table, so every path rounds the angle identically.
 * Every query row of a chunk has its own selection, so a chunk gives the same result as
 * one token at a time. Blocks may straddle chunks: the raw keys of the last p % C tokens
 * live in a C-slot ring (slot = position % C) between chunks.
 *
 * Indexer state per layer, shared with the decode kernels (qsa_decode.cu): raw-key ring
 * [C][D] (slot = position % C) and pooled keys [blocks][D], both f16 when idx_f16 (the
 * default: llama.cpp caches [raw key | pooled key] rows in the attention K type) else fp32.
 * Raw keys are rounded to the cache type as they land and the mean reads them back
 * rounded, as llama.cpp does; the arithmetic in between is fp32.
 *
 * Exactness vs an fp32 CPU reference with the same cache roundings: the indexer path
 * (pool, norm, score) uses the reference's summation order and explicit _rn ops (no FMA
 * contraction), so given the same inputs the scores are bit-identical and the selection is
 * identical, ties included; RoPE differs only by the device cosf/sinf. Attention uses the
 * online-softmax tile order of fc_attn_flash_prefill (attention.cu): ~1e-6 relative drift.
 *
 * PTX symbols (FC_PTX_QSA_PREFILL): fc_qsa_pf_pool, fc_qsa_pf_qprep, fc_qsa_pf_score,
 * fc_qsa_pf_topk, fc_qsa_pf_attn (+ _f16 / _q8 over those KV formats, kv_format.cuh; _q4 over
 * the 4-bit cache with its fp16 sink / window shadow, kvq4_format.cuh; _q8w over the Q8_0 body
 * with the same shadow). Host drivers: fc_qsa_pf_*_ctx in cuda/fc_cuda.c.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <cuda_fp16.h>

#include "kv_format.cuh"
#include "kvq4_format.cuh"

/* Score tile: TQ query rows x TB blocks per CTA, one (row, block) per thread. */
#define FC_QSA_SCORE_TQ      8
#define FC_QSA_SCORE_TB      32
#define FC_QSA_MAX_IDX_HEADS 8

#define FC_QSA_TOPK_THREADS  256

/* Attention tiling, same shape as fc_attn_flash_prefill (attention.cu). */
#define FC_QSA_TILE_KEYS     16
#define FC_QSA_DOT_LANES     16
#define FC_QSA_MAX_GROUPS    8
#define FC_QSA_K_STRIDE(hd)  ((hd) + 16)

extern "C" {

/* A raw key as the cache holds it (see the file header). */
__device__ __forceinline__ float fc_qsa_pf_raw_round(float v, int idx_f16) {
    return idx_f16 ? __half2float(__float2half_rn(v)) : v;
}

/* Element i of an indexer-cache array (raw-key ring or pooled keys). */
__device__ __forceinline__ void fc_qsa_pf_idx_store(void *a, size_t i, int idx_f16, float v) {
    if (idx_f16)
        ((__half *)a)[i] = __float2half_rn(v);
    else
        ((float *)a)[i] = v;
}

__device__ __forceinline__ float fc_qsa_pf_idx_load(const void *a, size_t i, int idx_f16) {
    return idx_f16 ? __half2float(((const __half *)a)[i]) : ((const float *)a)[i];
}

/* NeoX rotate-half of pair (i, i + rope_dim/2) at position pos, in place in shared x.
 * The ops are the CPU reference's, unfused: a*c - b*s and a*s + b*c. */
__device__ __forceinline__ void fc_qsa_pf_rope_pair(float *x, int i, int rope_dim,
                                                    const float *rope_freq, int pos) {
    const int half = rope_dim / 2;
    const float ang = __fmul_rn((float)pos, rope_freq[i]);
    const float c = cosf(ang), s = sinf(ang), a = x[i], b = x[i + half];
    x[i] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
    x[i + half] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
}

/* RMS norm times gamma, then RoPE, of the d floats in shared x; d threads, one per element.
 * The sum of squares is one thread's sequential sum (the reference order). inv_s is one
 * shared float. Ends with x holding the result and a barrier. */
__device__ __forceinline__ void fc_qsa_pf_norm_rope(float *x, float *inv_s, const float *gamma,
                                                    int d, int rope_dim,
                                                    const float *rope_freq, float eps,
                                                    int pos) {
    const int e = threadIdx.x;
    if (e == 0) {
        float ss = 0.0f;
        for (int i = 0; i < d; i++)
            ss = __fadd_rn(ss, __fmul_rn(x[i], x[i]));
        *inv_s = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)d), eps)));
    }
    __syncthreads();
    x[e] = __fmul_rn(__fmul_rn(x[e], *inv_s), gamma[e]);
    __syncthreads();
    if (e < rope_dim / 2)
        fc_qsa_pf_rope_pair(x, e, rope_dim, rope_freq, pos);
    __syncthreads();
}

/*
 * Pooled keys for every block that completes in the chunk, and the raw-key ring update.
 *
 * raw:       [npos][D] raw indexer keys of positions pos0 .. pos0+npos-1
 * tail:      [C][D] ring of raw keys, slot = position % C (read, then updated in place)
 * pool:      [cap][D] pooled keys; blocks pos0/C .. (pos0+npos)/C - 1 are written
 *            (tail and pool f16 when idx_f16, else fp32)
 * gamma:     [D] indexer k_norm weight
 * rope_freq: [rope_dim/2]
 *
 * Grid max(1, (pos0+npos)/C - pos0/C), block D threads, shared (D + 1) floats.
 * Only CTA 0's block can start before pos0, so CTA 0 alone reads the ring and, after a
 * barrier, writes the raw keys of the new partial block into it.
 */
__global__ void fc_qsa_pf_pool(const float *raw, void *tail, void *pool, int idx_f16,
                               const float *gamma, const float *rope_freq, int D, int C,
                               int rope_dim, float eps, int pos0, int npos) {
    extern __shared__ float sh[];
    float *row = sh, *inv_s = sh + D;
    const int e = threadIdx.x, end = pos0 + npos;
    const int b = pos0 / C + (int)blockIdx.x;
    const int nblk = end / C - pos0 / C;

    if ((int)blockIdx.x < nblk) {
        float acc = 0.0f;
        for (int j = 0; j < C; j++) {
            const int p = b * C + j;
            const float r = p >= pos0
                                ? fc_qsa_pf_raw_round(raw[(size_t)(p - pos0) * D + e], idx_f16)
                                : fc_qsa_pf_idx_load(tail, (size_t)(p % C) * D + e, idx_f16);
            acc = __fadd_rn(acc, r);
        }
        row[e] = __fmul_rn(acc, __fdiv_rn(1.0f, (float)C));
        __syncthreads();
        fc_qsa_pf_norm_rope(row, inv_s, gamma, D, rope_dim, rope_freq, eps, b * C);
        fc_qsa_pf_idx_store(pool, (size_t)b * D + e, idx_f16, row[e]);
    }
    if (blockIdx.x == 0) {
        __syncthreads();
        const int first = end / C * C > pos0 ? end / C * C : pos0;
        for (int p = first; p < end; p++)
            fc_qsa_pf_idx_store(tail, (size_t)(p % C) * D + e, idx_f16,
                                raw[(size_t)(p - pos0) * D + e]);
    }
}

/*
 * Indexer queries, in place: qi[t][h] = RoPE(q_norm(qi[t][h]), pos0 + t).
 *
 * qi: [npos][H][D]. Grid (npos, H), block D threads, shared (D + 1) floats.
 */
__global__ void fc_qsa_pf_qprep(float *qi, const float *gamma, const float *rope_freq, int D,
                                int rope_dim, float eps, int pos0) {
    extern __shared__ float sh[];
    const int t = blockIdx.x, e = threadIdx.x;
    float *x = qi + ((size_t)t * gridDim.y + blockIdx.y) * D;
    sh[e] = x[e];
    __syncthreads();
    fc_qsa_pf_norm_rope(sh, sh + D, gamma, D, rope_dim, rope_freq, eps, pos0 + t);
    x[e] = sh[e];
}

/*
 * Score matrix for chunk rows row0 .. row0+nrows-1 (row r is at position pos0+row0+r):
 *   scores[r][b] = (sum_h relu(qi[row0+r][h] . pool[b])) / sqrt(D), b < (pos+1)/C.
 * Entries past a row's causal bound are not written.
 *
 * qi:     [*][H][D] prepped indexer queries (fc_qsa_pf_qprep), chunk-row indexed
 * pool:   [cap][D] pooled keys (f16 when idx_f16)
 * scores: [nrows][ld]
 *
 * Grid (ceil(nb_last/TB), ceil(nrows/TQ)), block TQ*TB, shared (TQ*H*D + TB*(D+1)) floats.
 * A warp is one row: its q reads broadcast, its key reads hit 32 banks (row stride D+1).
 */
__global__ void fc_qsa_pf_score(const float *qi, const void *pool, int idx_f16,
                                float *scores, int H, int D, int C, int pos0, int row0,
                                int nrows, int ld) {
    extern __shared__ float sh[];
    const int hd = H * D, kst = D + 1;
    float *q_s = sh, *k_s = sh + FC_QSA_SCORE_TQ * hd;
    const int tid = threadIdx.x;
    const int r_base = blockIdx.y * FC_QSA_SCORE_TQ, b_base = blockIdx.x * FC_QSA_SCORE_TB;
    const int r_last = min(r_base + FC_QSA_SCORE_TQ, nrows) - 1;
    const int nb_cta = (pos0 + row0 + r_last + 1) / C;
    if (b_base >= nb_cta)
        return;

    for (int i = tid; i < FC_QSA_SCORE_TQ * hd; i += blockDim.x) {
        const int rr = r_base + i / hd;
        q_s[i] = rr < nrows ? qi[(size_t)(row0 + rr) * hd + i % hd] : 0.0f;
    }
    for (int i = tid; i < FC_QSA_SCORE_TB * D; i += blockDim.x) {
        const int b = b_base + i / D;
        k_s[(i / D) * kst + i % D] =
            b < nb_cta ? fc_qsa_pf_idx_load(pool, (size_t)b * D + i % D, idx_f16) : 0.0f;
    }
    __syncthreads();

    const int tq = tid / FC_QSA_SCORE_TB, tb = tid % FC_QSA_SCORE_TB;
    const int r = r_base + tq, b = b_base + tb;
    if (r >= nrows || b >= (pos0 + row0 + r + 1) / C)
        return;
    /* Register array: every loop over it is unrolled to the compile-time cap. */
    float dot[FC_QSA_MAX_IDX_HEADS];
#pragma unroll
    for (int h = 0; h < FC_QSA_MAX_IDX_HEADS; h++)
        dot[h] = 0.0f;
    const float *qr = q_s + tq * hd, *kr = k_s + tb * kst;
    for (int e = 0; e < D; e++) {
        const float kv = kr[e];
#pragma unroll
        for (int h = 0; h < FC_QSA_MAX_IDX_HEADS; h++)
            if (h < H)
                dot[h] = __fadd_rn(dot[h], __fmul_rn(qr[h * D + e], kv));
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < FC_QSA_MAX_IDX_HEADS; h++)
        if (h < H)
            s = __fadd_rn(s, dot[h] > 0.0f ? dot[h] : 0.0f);
    scores[(size_t)r * ld + b] = __fdiv_rn(s, __fsqrt_rn((float)D));
}

/* Order-preserving key of a float: larger float -> larger unsigned; -0 folds onto +0 so
 * the two compare equal, as floats do (the same map as qsa_decode.cu). */
__device__ __forceinline__ unsigned int fc_qsa_pf_key(float f) {
    const unsigned int u = __float_as_uint(f == 0.0f ? 0.0f : f);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

/* Exclusive prefix over the block's warps of one count per warp. */
__device__ __forceinline__ int fc_qsa_pf_warp_prefix(int *warp_s, int v) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0)
        warp_s[warp] = v;
    __syncthreads();
    int before = 0;
    for (int w = 0; w < warp; w++)
        before += warp_s[w];
    __syncthreads();
    return before;
}

/*
 * Row-wise top-kb blocks. Row r (position pos0+row0+r) has nb = (pos+1)/C scores in
 * scores[r][0..nb). Writes sel[r][0..min(kb, nb)) = the selected block ids, ascending:
 * all of them when nb <= kb, else the kb best under (score desc, block id asc).
 *
 * Radix select (4 passes of 8 bits over the order-preserving keys) finds the kb-th best
 * key T and how many of the ties at T are taken; then each warp compacts its contiguous
 * slice of the row in order (ballot + popc), taking ties lowest index first.
 *
 * Grid (nrows), block FC_QSA_TOPK_THREADS.
 */
__global__ void fc_qsa_pf_topk(const float *scores, int *sel, int ld, int kb, int C, int pos0,
                               int row0) {
    __shared__ int hist[256];
    __shared__ int warp_s[FC_QSA_TOPK_THREADS / 32];
    __shared__ unsigned int prefix_s;
    __shared__ int need_s;
    const int r = blockIdx.x, tid = threadIdx.x;
    const int nb = (pos0 + row0 + r + 1) / C;
    const float *row = scores + (size_t)r * ld;
    int *out = sel + (size_t)r * kb;

    if (nb <= kb) {
        for (int b = tid; b < nb; b += blockDim.x)
            out[b] = b;
        return;
    }
    if (tid == 0) {
        prefix_s = 0;
        need_s = kb;
    }
    unsigned int mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned int prefix = prefix_s;
        for (int b = tid; b < nb; b += blockDim.x) {
            const unsigned int u = fc_qsa_pf_key(row[b]);
            if ((u & mask) == prefix)
                atomicAdd(&hist[(u >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, d = 255;
            for (; d > 0 && cum + hist[d] < need_s; d--)
                cum += hist[d];
            need_s -= cum;
            prefix_s = prefix | ((unsigned int)d << shift);
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned int thr = prefix_s;
    const int ties = need_s;   /* elements equal to thr that are taken, lowest index first */

    const int lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    const int span = (nb + nwarp - 1) / nwarp;
    const int lo = warp * span, hi = min(lo + span, nb);
    int n_gt = 0, n_eq = 0;
    for (int b0 = lo; b0 < hi; b0 += 32) {
        const int b = b0 + lane;
        const unsigned int u = b < hi ? fc_qsa_pf_key(row[b]) : 0u;
        n_gt += __popc(__ballot_sync(0xffffffffu, b < hi && u > thr));
        n_eq += __popc(__ballot_sync(0xffffffffu, b < hi && u == thr));
    }
    int eq_rank = fc_qsa_pf_warp_prefix(warp_s, n_eq);
    const int eq_before = eq_rank;
    const int n_take = n_gt + max(0, min(n_eq, ties - eq_before));
    int pos = fc_qsa_pf_warp_prefix(warp_s, n_take);
    const unsigned int lt = (1u << lane) - 1u;
    for (int b0 = lo; b0 < hi; b0 += 32) {
        const int b = b0 + lane;
        const unsigned int u = b < hi ? fc_qsa_pf_key(row[b]) : 0u;
        const unsigned int eqm = __ballot_sync(0xffffffffu, b < hi && u == thr);
        const int take = b < hi && (u > thr || (u == thr && eq_rank + __popc(eqm & lt) < ties));
        const unsigned int tm = __ballot_sync(0xffffffffu, take);
        if (take && pos + __popc(tm & lt) < kb)   /* never past the row, whatever thr is */
            out[pos + __popc(tm & lt)] = b;
        pos += __popc(tm);
        eq_rank += __popc(eqm);
    }
}

/* Cache position of key j of a query with nb complete blocks (row selection sr). */
__device__ __forceinline__ int fc_qsa_pf_key_pos(const int *sr, int j, int nb, int kb, int C) {
    if (nb <= kb)
        return j;
    return j < kb * C ? sr[j / C] * C + j % C : nb * C + (j - kb * C);
}

/*
 * Sparse causal GQA attention for chunk rows row0 .. row0+gridDim.x-1 (row t at position
 * p = pos0 + row0 + t' with t' the grid row): softmax(q K^T * scale) V over the row's
 * selection, i.e. the tokens of sel[t'] (kb blocks) plus the tail nb*C..p, or every token
 * 0..p while nb <= kb. Keys are visited in ascending position order.
 *
 * q:       [*][n_head][hd] (post q_norm + RoPE), chunk-row indexed
 * k_cache: [n_head_kv][max_seq][row] fp32, or f16 / Q8_0 rows (kv_format.cuh) in the _f16 /
 *          _q8 kernels; v_cache the same; every position <= p live
 * sel:     [nrows][kb] ascending block ids (fc_qsa_pf_topk)
 * out:     [*][n_head][hd] pre-gate attention output, chunk-row indexed
 *
 * Grid (nrows, n_head_kv), block hd threads (multiple of 16), dynamic shared =
 * (G*hd + TILE*(hd+16) + 2*G*TILE + 3*G) floats + TILE ints.
 * The tile loop is fc_attn_flash_prefill's (attention.cu) with a gathered key list, and it
 * scores the 16 keys of a tile in hd/16-key passes, so it is exact for any hd (that kernel
 * scores hd/16 keys a tile and so needs hd >= 256).
 */
} /* extern "C" */

/* KV format of the attention template beyond kv_format.cuh's: the 4-bit body with its fp16
 * sink / recent-window shadow (kvq4_format.cuh). */
#define FC_QSA_PF_KT_Q4 3
#define FC_QSA_PF_SHADOWED(KT) ((KT) == FC_QSA_PF_KT_Q4 || (KT) == FC_KV_Q8W)

/* Element e of key / value row s for a query at position p: an fp32 / f16 / Q8_0 row, or for
 * Q4 / Q8W the fp16 shadow (sink, or the recent window: slot s % WMAX) else the Q4 / Q8_0 body. */
template <int KT>
__device__ __forceinline__ float fc_qsa_pf_kv(const void *head, const __half *sink_h,
                                              const __half *win_h, int s, int e, int head_dim,
                                              int p, int sink, int win) {
    if (!FC_QSA_PF_SHADOWED(KT))
        return fc_kv_elem<KT>(head, (size_t)s, e, head_dim);
#ifndef FC_QSA_RED_NO_SHADOW
    if (s < sink)
        return __half2float(sink_h[(size_t)s * head_dim + e]);
    if (win > 0 && s > p - win)
        return __half2float(win_h[(size_t)(s % FC_KVQ4_WMAX) * head_dim + e]);
#endif
    if (KT == FC_KV_Q8W)
        return fc_kv_elem<FC_KV_Q8W>(head, (size_t)s, e, head_dim);
    return fc_kvq4_dequant_elem((const unsigned char *)head + (size_t)s * fc_kvq4_row_bytes(head_dim),
                                e);
}

template <int KT>
__device__ void fc_qsa_pf_attn_body(const float *q, const void *k_cache, const void *v_cache,
                                    const __half *k_sink, const __half *v_sink,
                                    const __half *k_win, const __half *v_win,
                                    const int *sel, float *out, int kv_groups, int head_dim,
                                    int max_seq, int C, int kb, int pos0, int row0,
                                    float scale, int sink, int win) {
    const int t = row0 + blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
    const int G = kv_groups;
    const int p = pos0 + t, nb = (p + 1) / C;
    const int n_keys = nb <= kb ? p + 1 : kb * C + (p + 1 - nb * C);
    const int *sr = sel + (size_t)blockIdx.x * kb;

    const int kstride = FC_QSA_K_STRIDE(head_dim);
    extern __shared__ float sh[];
    float *q_s = sh;
    float *k_s = q_s + (size_t)G * head_dim;
    float *score_s = k_s + (size_t)FC_QSA_TILE_KEYS * kstride;
    float *p_s = score_s + G * FC_QSA_TILE_KEYS;
    float *m_s = p_s + G * FC_QSA_TILE_KEYS;
    float *l_s = m_s + G;
    float *corr_s = l_s + G;
    int *pos_s = (int *)(corr_s + G);

    const size_t n_head = (size_t)gridDim.y * G;
    const float *q_base = q + ((size_t)t * n_head + (size_t)kvh * G) * head_dim;
    for (int g = 0; g < G; g++)
        q_s[(size_t)g * head_dim + tid] = q_base[(size_t)g * head_dim + tid];
    if (tid < G) {
        m_s[tid] = -__int_as_float(0x7f800000);
        l_s[tid] = 0.0f;
    }
    __syncthreads();

    /* Compile-time width keeps acc[]/part[] in registers (see fc_attn_flash_prefill). */
    float acc[FC_QSA_MAX_GROUPS];
#pragma unroll
    for (int g = 0; g < FC_QSA_MAX_GROUPS; g++)
        acc[g] = 0.0f;

    const size_t row_bytes = KT == FC_QSA_PF_KT_Q4 ? (size_t)fc_kvq4_row_bytes(head_dim)
                                                   : (size_t)fc_kv_row_bytes(KT, head_dim);
    const size_t head_bytes = (size_t)kvh * max_seq * row_bytes;
    const void *k_head = (const char *)k_cache + head_bytes;
    const void *v_head = (const char *)v_cache + head_bytes;
    const int q4 = FC_QSA_PF_SHADOWED(KT);   /* the shadow pointers */
    const __half *k_sink_h = q4 ? k_sink + (size_t)kvh * FC_KVQ4_SINKMAX * head_dim : NULL;
    const __half *v_sink_h = q4 ? v_sink + (size_t)kvh * FC_KVQ4_SINKMAX * head_dim : NULL;
    const __half *k_win_h = q4 ? k_win + (size_t)kvh * FC_KVQ4_WMAX * head_dim : NULL;
    const __half *v_win_h = q4 ? v_win + (size_t)kvh * FC_KVQ4_WMAX * head_dim : NULL;
    const int ky = tid / FC_QSA_DOT_LANES, lane = tid % FC_QSA_DOT_LANES;
    const int chunk = head_dim / FC_QSA_DOT_LANES;
    /* Keys scored per pass: a tile takes one pass at head_dim 256, more when hd < 256. */
    const int keys_per_pass = blockDim.x / FC_QSA_DOT_LANES;

    for (int j0 = 0; j0 < n_keys; j0 += FC_QSA_TILE_KEYS) {
        const int tk = min(n_keys - j0, FC_QSA_TILE_KEYS);
        if (tid < tk)
            pos_s[tid] = fc_qsa_pf_key_pos(sr, j0 + tid, nb, kb, C);
        __syncthreads();
        for (int key = 0; key < tk; key++)
            for (int e = tid; e < head_dim; e += blockDim.x)
                k_s[(size_t)key * kstride + e] = fc_qsa_pf_kv<KT>(k_head, k_sink_h, k_win_h,
                                                                  pos_s[key], e, head_dim, p,
                                                                  sink, win);
        __syncthreads();

        for (int k0 = 0; k0 < FC_QSA_TILE_KEYS; k0 += keys_per_pass) {
            const int kk = k0 + ky;
            float part[FC_QSA_MAX_GROUPS];
#pragma unroll
            for (int g = 0; g < FC_QSA_MAX_GROUPS; g++)
                part[g] = 0.0f;
            if (kk < tk) {
                const float *kv = k_s + (size_t)kk * kstride;
                for (int i = 0; i < chunk; i++) {
                    const int e = lane + i * FC_QSA_DOT_LANES;
                    const float kve = kv[e];
#pragma unroll
                    for (int g = 0; g < FC_QSA_MAX_GROUPS; g++)
                        if (g < G)
                            part[g] += q_s[(size_t)g * head_dim + e] * kve;
                }
            }
#pragma unroll
            for (int g = 0; g < FC_QSA_MAX_GROUPS; g++) {
                if (g < G) {
                    float pp = part[g];
                    for (int off = FC_QSA_DOT_LANES / 2; off > 0; off >>= 1)
                        pp += __shfl_down_sync(0xffffffffu, pp, (unsigned)off,
                                               FC_QSA_DOT_LANES);
                    if (lane == 0 && kk < tk)
                        score_s[g * FC_QSA_TILE_KEYS + kk] = pp * scale;
                }
            }
        }
        __syncthreads();

        if (tid < G) {
            const float *sc = score_s + tid * FC_QSA_TILE_KEYS;
            float m_new = m_s[tid];
            for (int j = 0; j < tk; j++)
                m_new = fmaxf(m_new, sc[j]);
            const float corr = expf(m_s[tid] - m_new);
            float sum = 0.0f;
            for (int j = 0; j < tk; j++) {
                const float pj = expf(sc[j] - m_new);
                p_s[(size_t)j * G + tid] = pj;
                sum += pj;
            }
            l_s[tid] = l_s[tid] * corr + sum;
            m_s[tid] = m_new;
            corr_s[tid] = corr;
        }
        __syncthreads();

        for (int j = 0; j < tk; j++) {
            const float vv = fc_qsa_pf_kv<KT>(v_head, v_sink_h, v_win_h, pos_s[j], tid, head_dim,
                                              p, sink, win);
            const float *pj_s = p_s + (size_t)j * G;
#pragma unroll
            for (int g = 0; g < FC_QSA_MAX_GROUPS; g++) {
                if (g < G) {
                    if (j == 0)
                        acc[g] *= corr_s[g];
                    acc[g] += pj_s[g] * vv;
                }
            }
        }
        __syncthreads();
    }

    float *out_base = out + ((size_t)t * n_head + (size_t)kvh * G) * head_dim;
#pragma unroll
    for (int g = 0; g < FC_QSA_MAX_GROUPS; g++)
        if (g < G)
            out_base[(size_t)g * head_dim + tid] = acc[g] / l_s[g];
}

extern "C" {

__global__ void fc_qsa_pf_attn(const float *q, const float *k_cache, const float *v_cache,
                               const int *sel, float *out, int kv_groups, int head_dim,
                               int max_seq, int C, int kb, int pos0, int row0, float scale) {
    fc_qsa_pf_attn_body<FC_KV_FP32>(q, k_cache, v_cache, NULL, NULL, NULL, NULL, sel, out,
                                    kv_groups, head_dim, max_seq, C, kb, pos0, row0, scale, 0, 0);
}

/* fc_qsa_pf_attn over f16 caches (FC_KV_F16). */
__global__ void fc_qsa_pf_attn_f16(const float *q, const void *k_cache, const void *v_cache,
                                   const int *sel, float *out, int kv_groups, int head_dim,
                                   int max_seq, int C, int kb, int pos0, int row0, float scale) {
    fc_qsa_pf_attn_body<FC_KV_F16>(q, k_cache, v_cache, NULL, NULL, NULL, NULL, sel, out,
                                   kv_groups, head_dim, max_seq, C, kb, pos0, row0, scale, 0, 0);
}

/* fc_qsa_pf_attn over Q8_0 caches (FC_KV_Q8). */
__global__ void fc_qsa_pf_attn_q8(const float *q, const void *k_cache, const void *v_cache,
                                  const int *sel, float *out, int kv_groups, int head_dim,
                                  int max_seq, int C, int kb, int pos0, int row0, float scale) {
    fc_qsa_pf_attn_body<FC_KV_Q8>(q, k_cache, v_cache, NULL, NULL, NULL, NULL, sel, out,
                                  kv_groups, head_dim, max_seq, C, kb, pos0, row0, scale, 0, 0);
}

/*
 * fc_qsa_pf_attn over a Q4_0 cache with its fp16 sink / recent-window shadow (kvq4_format.cuh;
 * caches as fc_attn_kv_append_q4 writes them, sink / win the live shadow sizes): key s of the
 * query at p reads the shadow when s < sink or s > p - win, else the Q4 body, as the decode
 * kernel does. Every row of the chunk is appended before any row reads, so the window ring
 * (WMAX slots) holds every row's window only for chunks of at most WMAX - win rows: the host
 * caps the chunk (fc_qsa_prefill_chunk_ctx refuses a longer one).
 */
__global__ void fc_qsa_pf_attn_q4(const float *q, const void *k_cache, const void *v_cache,
                                  const __half *k_sink, const __half *v_sink,
                                  const __half *k_win, const __half *v_win, const int *sel,
                                  float *out, int kv_groups, int head_dim, int max_seq, int C,
                                  int kb, int pos0, int row0, float scale, int sink, int win) {
    fc_qsa_pf_attn_body<FC_QSA_PF_KT_Q4>(q, k_cache, v_cache, k_sink, v_sink, k_win, v_win, sel,
                                         out, kv_groups, head_dim, max_seq, C, kb, pos0, row0,
                                         scale, sink, win);
}

/* fc_qsa_pf_attn_q4 with a Q8_0 body (FC_KV_Q8W; caches as fc_qsa_kv_append_kvt writes them). */
__global__ void fc_qsa_pf_attn_q8w(const float *q, const void *k_cache, const void *v_cache,
                                   const __half *k_sink, const __half *v_sink,
                                   const __half *k_win, const __half *v_win, const int *sel,
                                   float *out, int kv_groups, int head_dim, int max_seq, int C,
                                   int kb, int pos0, int row0, float scale, int sink, int win) {
    fc_qsa_pf_attn_body<FC_KV_Q8W>(q, k_cache, v_cache, k_sink, v_sink, k_win, v_win, sel, out,
                                   kv_groups, head_dim, max_seq, C, kb, pos0, row0, scale, sink,
                                   win);
}

} /* extern "C" */
