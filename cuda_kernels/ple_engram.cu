/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ple_engram.cu
 * @brief  Qwen4 PLE ("engram") kernels: sharded Q8_0 row gather, owner-select combine,
 *         the PLE gate/norm and the dilated causal conv with its ring state.
 *
 * Target: sm_37 (K80). PTX symbols (FC_PTX_PLE_ENGRAM in ../cuda/fc_cuda_ptx.h):
 *   fc_ple_gather_q80  one engram shard: dequantize the rows it owns of each token's
 *                      n_heads row ids into a partial [n][n_heads * head_dim] + owner mask
 *   fc_ple_gather_q80r the same from an Ingot row access table (Ingot's ingot_q80r.h): each owned row
 *                      decoded from its group (a warp per row, the stream in shared memory;
 *                      _rows: a thread per row, for batches), then dequantized as
 *                      fc_ple_gather_q80 does
 *   fc_q80r_check      rows of a row access shard decoded and compared with their raw bytes
 *   fc_q80r_ckpt_build every group of a row access shard decoded once, its decoder state kept
 *                      at every `every`-th row (checkpoints): fc_ple_gather_q80r then starts a
 *                      row's decode at the checkpoint before it, not at its group's first row
 *                      (the same chain from the same state: the same bytes)
 *   fc_ple_combine     owner select across shards (exactly one owner per head, else *err)
 *   fc_ple_mix         per (stream, token): K/X group RMS, gate sigmoid(signed-sqrt(K.Q)),
 *                      Gv = gate * V, N = groupRMS(Gv) * gamma; with fuse = 1 (n == 1)
 *                      also the conv, the residual update and the ring write
 *   fc_ple_conv        per channel over n tokens: C = silu(dilated conv), X += Gv + C,
 *                      ring update (n > 1, after fc_ple_mix with fuse = 0)
 *
 * Math (one token, hc streams of n_embd, hcd = hc * n_embd):
 *   K = groupRMS(Wk E) * gk, V = Wv E, Qs = groupRMS(X) * gq
 *   a_s = (K_s . Qs_s) / sqrt(n_embd), a_s = sign(a_s) sqrt(max(|a_s|, 1e-6))
 *   Gv_s = sigmoid(a_s) V, N = groupRMS(Gv) * gc
 *   C[c] = silu(w[c,3] N_t[c] + w[c,0] N_{t-9}[c] + w[c,1] N_{t-6}[c] + w[c,2] N_{t-3}[c])
 *   X += Gv + C
 * Wk E and Wv E are not here: the caller stacks [ple_key ; ple_value] into one Q8_0
 * weight and runs the fc_matvec_q80 family once, so kv[t] = [K (hcd) | V (n_embd)].
 *
 * Ring: ring[9][hcd] holds N by absolute token index, slot = token % 9, zeros at start.
 * ring_pos = tokens already pushed % 9 = the slot the next token writes; back b tokens
 * is slot (ring_pos + 9 - b) % 9. Entries never move, so a decode step reads 3 slots
 * and writes 1.
 *
 * FC_PLE_POISON (test-only red proofs, never set in a shipped build): 1 gather reads
 * the next lane's quant, 2 combine always takes shard 0, 3 gate drops the sign,
 * 4 conv reads N_{t-8} for N_{t-9}.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include <cuda_fp16.h>

#include "../third_party/ingot/ingot/cuda/ingot_q80r.h"

#ifndef FC_PLE_POISON
#define FC_PLE_POISON 0
#endif
#ifndef FC_Q80R_CK_RED   /* test-only red: 1 the checkpoints drop the amax reference */
#define FC_Q80R_CK_RED 0
#endif

#define FC_PLE_MAX_SHARDS 8
#define FC_PLE_HIST       9     /* (conv kernel 4 - 1) * dilation 3 */
#define FC_PLE_Q80_BLOCK  34    /* GGUF Q8_0: f16 d, 32 x s8 */

extern "C" {

/* Up to FC_PLE_MAX_SHARDS partials and their owner masks, passed by value. */
struct fc_ple_parts {
    const float *part[FC_PLE_MAX_SHARDS];
    const unsigned long long *mask[FC_PLE_MAX_SHARDS];
};

__device__ __forceinline__ float fc_ple_silu(float x) {
    return x / (1.0f + expf(-x));
}

/* Block-wide sum of v (blockDim.x a multiple of 32, <= 1024); every thread gets it. */
__device__ __forceinline__ float fc_ple_block_sum(float v, float *sh) {
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();   /* sh may still be read by the previous call */
    if (lane == 0)
        sh[warp] = v;
    __syncthreads();
    v = (int)threadIdx.x < (int)(blockDim.x >> 5) ? sh[threadIdx.x] : 0.0f;
    if (warp == 0)
        for (int o = 16; o > 0; o >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0)
        sh[32] = v;
    __syncthreads();
    return sh[32];
}

/*
 * One engram shard's gather. The shard holds table rows [row_begin, row_end) as raw
 * GGUF Q8_0 rows of head_dim (a multiple of 32), shard row r = table row r - row_begin.
 * Grid (n), block 32 * n_heads: warp h takes head h of token blockIdx.x, lane l value l
 * of each 32-block. Heads the shard does not own are written as zeros, so a partial
 * never carries stale data; mask[t] bit h = owned.
 */
/* FC_MK_REG(fc_ple_gather_q80, SYNC, const unsigned char *table,
 *           const unsigned long long *rows, float *out, unsigned long long *mask, int n_heads,
 *           int head_dim, unsigned long long row_begin, unsigned long long row_end) */
__global__ void fc_ple_gather_q80(const unsigned char *table, const unsigned long long *rows,
                                  float *out, unsigned long long *mask, int n_heads,
                                  int head_dim, unsigned long long row_begin,
                                  unsigned long long row_end) {
    const int t = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned long long row = rows[(size_t)t * n_heads + h];
    const bool own = row >= row_begin && row < row_end;
    float *dst = out + ((size_t)t * n_heads + h) * head_dim;
    const int nblk = head_dim >> 5;
    if (own) {
        const unsigned long long r = row - row_begin;
        const int q = FC_PLE_POISON == 1 ? (lane + 1) & 31 : lane;
        const unsigned char *src = table + r * (unsigned long long)(nblk * FC_PLE_Q80_BLOCK);
        for (int b = 0; b < nblk; b++) {
            const unsigned char *blk = src + b * FC_PLE_Q80_BLOCK;
            const float d = __half2float(__ushort_as_half(*(const unsigned short *)blk));
            dst[b * 32 + lane] = d * (float)(signed char)blk[2 + q];
        }
    } else {
        for (int b = 0; b < nblk; b++)
            dst[b * 32 + lane] = 0.0f;
    }
    if (threadIdx.x == 0) {
        unsigned long long m = 0;
        for (int k = 0; k < n_heads; k++) {
            const unsigned long long rk = rows[(size_t)t * n_heads + k];
            if (rk >= row_begin && rk < row_end)
                m |= 1ull << k;
        }
        mask[t] = m;
    }
}

/* The table part of a row access image into shared memory (whole block, then a barrier). */
__device__ __forceinline__ void fc_q80r_load_tables(unsigned int *tab, const unsigned int *img) {
    for (int i = threadIdx.x; i < Q80R_TABLES / 4; i += blockDim.x)
        tab[i] = __ldg(img + i);
    __syncthreads();
}

/* Rows first..last of a group as q80r_row decodes them, from the state it carries between rows
 * (the stream s, the amax / fp16 references); row `target` (-1: none) written to out as nblk
 * Q8_0 blocks, d16 scratch for nblk scales. Returns the corrupt flag of these rows (reads past
 * the stream's end are in s->bad). q80r_row is this from row 0 and the stream's first state. */
__device__ __forceinline__ int fc_q80r_rows(const unsigned char *tab, const unsigned short *scale_of,
                                            q80r_stream *s, int *ref_amax, int *ref_fp16,
                                            int first, int last, int target, int nblk,
                                            unsigned int *d16, unsigned char *out) {
    int bad = 0;
    for (int i = first; i <= last; i++) {
        for (int b = 0; b < nblk; b++) {
            unsigned int sym = q80r_sym(s, tab, b != 0);
            if (sym == Q80R_ESCAPE) {
                unsigned int s2 = q80r_sym(s, tab, 2);
                int ord = *ref_fp16 + q80r_join(s2, q80r_raw(s, q80r_raw_bits(s2)));
                bad |= ord < -32768 || ord > 32767;
                *ref_fp16 = ord;
                d16[b] = q80r_from_ordered(ord) & 0xFFFFu;
            } else {
                int a = *ref_amax + q80r_join(sym, q80r_raw(s, q80r_raw_bits(sym)));
                bad |= a < 0 || a >= Q80R_SCALES;
                a = a < 0 || a >= Q80R_SCALES ? 0 : a;
                *ref_amax = a;
                d16[b] = __ldg(scale_of + a);
                *ref_fp16 = q80r_ordered(d16[b]);
            }
        }
        unsigned int median = q80r_median(d16, nblk);
        for (int b = 0; b < nblk; b++) {
            unsigned int ctx = 4 + q80r_code_context(d16[b], median);
            unsigned int pos = q80r_sym(s, tab, 3);
            unsigned int neg = pos < 32 ? q80r_raw(s, 1) : 0;
            unsigned char *blk = out + b * 34;
            if (i == target) {
                blk[0] = (unsigned char)d16[b];
                blk[1] = (unsigned char)(d16[b] >> 8);
            }
            for (unsigned int j = 0; j < 32; j++) {
                int code = j == pos ? (neg ? -127 : 127) : (int)q80r_sym(s, tab, ctx) - 128;
                if (i == target)
                    blk[2 + j] = (unsigned char)(signed char)code;
            }
        }
    }
    return bad;
}

/* A group's first decoder state: its stream [w, end), the state words first. */
__device__ __forceinline__ void fc_q80r_open(q80r_stream *s, const unsigned short *w,
                                             const unsigned short *end) {
    s->bad = end - w < 2;
    s->x = s->bad ? 65536u : (unsigned int)w[0] | (unsigned int)w[1] << 16;
    s->w = w + 2;
    s->end = end;
}

/*
 * fc_ple_gather_q80 from an Ingot row access shard: area = the shard's block area (u64
 * offsets[blocks + 1] relative to the first block, then the blocks; the shard starts at a coded
 * block, row_begin a multiple of rows_per_block), image = ingot_q8_row_image. Grid
 * ceil(n * n_heads / FC_Q80R_WARPS), block 32 * FC_Q80R_WARPS: warp k of a block takes one
 * (token, head). Its lanes copy the row's group stream to shared memory (a longer one is read
 * where it is), lane 0 decodes the group up to the row (rANS is one serial chain: a warp of its
 * own keeps rows from serializing each other), then each lane writes d * code for its value of
 * every 32-block, as fc_ple_gather_q80. A corrupt stream sets *err (if err). With checkpoints
 * (ckpt, every > 0: fc_q80r_ckpt_build) the decode starts at row (target / every) * every from
 * its kept state and only the stream from there on is copied: at most every rows decode.
 */
#define FC_Q80R_WARPS 4
#define FC_Q80R_STREAM_WORDS 2048   /* 4 KB per warp; a 16-row group is ~1,000 words */

__global__ void fc_ple_gather_q80r(const unsigned char *area, unsigned long long blocks,
                                   const unsigned char *image, const unsigned long long *rows,
                                   float *out, unsigned long long *mask, int *err, int n,
                                   int n_heads, int head_dim, unsigned long long row_begin,
                                   unsigned long long row_end,
                                   unsigned long long rows_per_block, unsigned int group_rows,
                                   const uint4 *ckpt, unsigned int every) {
    __shared__ unsigned int tab[Q80R_TABLES / 4];
    __shared__ unsigned short stream[FC_Q80R_WARPS][FC_Q80R_STREAM_WORDS];
    __shared__ unsigned int d16[FC_Q80R_WARPS][Q80R_MAX_BLK];
    __shared__ unsigned char row_out[FC_Q80R_WARPS][34 * Q80R_MAX_BLK];
    fc_q80r_load_tables(tab, (const unsigned int *)image);
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * FC_Q80R_WARPS + wp, nblk = head_dim >> 5;
    const bool live = i < n * n_heads;
    const unsigned long long row = live ? rows[i] : 0;
    const bool own = live && row >= row_begin && row < row_end;
    int target = 0, first = 0;
    long long len = 0;
    uint4 ck = make_uint4(0u, 0u, 0u, 0u);
    const unsigned short *w = 0, *end = 0;
    if (own) {
        const unsigned long long r = row - row_begin;
        w = q80r_locate(area, blocks, r, rows_per_block, group_rows, &target, &end);
        const unsigned int per = every ? (group_rows - 1) / every : 0;
        const unsigned int c = every ? (unsigned int)target / every : 0;
        if (c > 0) {   /* the checkpoint before the row: its state, and the stream from there */
            ck = __ldg(ckpt + (r / group_rows) * per + (c - 1));
            first = (int)(c * every);
            w += ck.y;
        }
        len = end - w;
        if (len <= FC_Q80R_STREAM_WORDS)
            for (int k = lane; k < len; k += 32)
                stream[wp][k] = __ldg(w + k);
    }
    __syncthreads();
    if (own && lane == 0) {
        const unsigned short *scale_of = (const unsigned short *)(image + Q80R_TABLES);
        const unsigned short *p = len <= FC_Q80R_STREAM_WORDS ? stream[wp] : w;
        q80r_stream s;
        int ref_amax = 0, ref_fp16 = 0;
        if (first) {
            s.x = ck.x;
            s.w = p;
            s.end = p + len;
            s.bad = 0;
            ref_amax = (int)ck.z;
            ref_fp16 = (int)ck.w;
        } else {
            fc_q80r_open(&s, p, p + len);
        }
        const int bad = fc_q80r_rows((const unsigned char *)tab, scale_of, &s, &ref_amax,
                                     &ref_fp16, first, target, target, nblk, d16[wp],
                                     row_out[wp]) |
                        s.bad;
        if (bad && err)
            atomicExch(err, 1);
    }
    __syncthreads();
    if (!live)
        return;
    float *dst = out + (size_t)i * head_dim;
    for (int b = 0; b < nblk; b++) {
        float v = 0.0f;
        if (own) {
            const unsigned char *blk = row_out[wp] + b * FC_PLE_Q80_BLOCK;
            const float d = __half2float(__ushort_as_half(
                (unsigned short)(blk[0] | (unsigned short)blk[1] << 8)));
            v = d * (float)(signed char)blk[2 + lane];
        }
        dst[b * 32 + lane] = v;
    }
    const int t = i / n_heads, h = i % n_heads;
    if (h == 0 && lane == 0) {
        unsigned long long m = 0;
        for (int k = 0; k < n_heads; k++) {
            const unsigned long long rk = rows[(size_t)t * n_heads + k];
            if (rk >= row_begin && rk < row_end)
                m |= 1ull << k;
        }
        mask[t] = m;
    }
}

/*
 * fc_ple_gather_q80r for a batch: a thread per (token, head) (grid ceil(n * n_heads / 128),
 * block 128). Rows decode as serial chains either way; with many rows the warp-per-row kernel
 * leaves 31 lanes of 32 idle, this one keeps them busy (throughput, not latency).
 */
__global__ void fc_ple_gather_q80r_rows(const unsigned char *area, unsigned long long blocks,
                                        const unsigned char *image,
                                        const unsigned long long *rows, float *out,
                                        unsigned long long *mask, int *err, int n, int n_heads,
                                        int head_dim, unsigned long long row_begin,
                                        unsigned long long row_end,
                                        unsigned long long rows_per_block,
                                        unsigned int group_rows) {
    __shared__ unsigned int tab[Q80R_TABLES / 4];
    __shared__ unsigned int d16[128][Q80R_MAX_BLK];
    fc_q80r_load_tables(tab, (const unsigned int *)image);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n_heads)
        return;
    const int t = i / n_heads, h = i % n_heads, nblk = head_dim >> 5;
    const unsigned long long row = rows[i];
    float *dst = out + (size_t)i * head_dim;
    if (row >= row_begin && row < row_end) {
        unsigned char buf[34 * Q80R_MAX_BLK];
        int target = 0;
        const unsigned short *end = 0;
        const unsigned short *w = q80r_locate(area, blocks, row - row_begin, rows_per_block,
                                              group_rows, &target, &end);
        const unsigned short *scale_of = (const unsigned short *)(image + Q80R_TABLES);
        if (q80r_row((const unsigned char *)tab, scale_of, w, end, target, nblk, d16[threadIdx.x],
                     buf) && err)
            atomicExch(err, 1);
        for (int b = 0; b < nblk; b++) {
            const unsigned char *blk = buf + b * FC_PLE_Q80_BLOCK;
            const float d = __half2float(__ushort_as_half(
                (unsigned short)(blk[0] | (unsigned short)blk[1] << 8)));
            for (int j = 0; j < 32; j++)
                dst[b * 32 + j] = d * (float)(signed char)blk[2 + j];
        }
    } else {
        for (int j = 0; j < head_dim; j++)
            dst[j] = 0.0f;
    }
    if (h == 0) {
        unsigned long long m = 0;
        for (int k = 0; k < n_heads; k++) {
            const unsigned long long rk = rows[(size_t)t * n_heads + k];
            if (rk >= row_begin && rk < row_end)
                m |= 1ull << k;
        }
        mask[t] = m;
    }
}

/*
 * Rows [r0, r0 + n) of a row access shard (local rows) decoded with the gather's code and
 * compared byte for byte with raw (their Q8_0 bytes, row r0 first): each differing or corrupt
 * row adds 1 to *bad and lowers *first_bad to its local index. Grid ceil(n / 128), block 128
 * (a thread per row: throughput, not latency).
 */
__global__ void fc_q80r_check(const unsigned char *area, unsigned long long blocks,
                              const unsigned char *image, const unsigned char *raw,
                              unsigned long long r0, unsigned long long n,
                              unsigned long long rows_per_block, unsigned int group_rows,
                              int nblk, unsigned long long *bad, unsigned long long *first_bad) {
    __shared__ unsigned int tab[Q80R_TABLES / 4];
    __shared__ unsigned int d16[128][Q80R_MAX_BLK];
    fc_q80r_load_tables(tab, (const unsigned int *)image);
    const unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    unsigned char buf[34 * Q80R_MAX_BLK];
    int target = 0;
    const unsigned short *end = 0;
    const unsigned short *w = q80r_locate(area, blocks, r0 + k, rows_per_block, group_rows,
                                          &target, &end);
    int differ = q80r_row((const unsigned char *)tab, (const unsigned short *)(image + Q80R_TABLES),
                          w, end, target, nblk, d16[threadIdx.x], buf);
    const unsigned char *ref = raw + k * (unsigned long long)(34 * nblk);
    for (int j = 0; j < 34 * nblk; j++)
        differ |= buf[j] != ref[j];
    if (differ) {
        atomicAdd(bad, 1ull);
        atomicMin(first_bad, r0 + k);
    }
}

/*
 * Checkpoints of a row access shard of n_rows local rows (rows_per_block a multiple of
 * group_rows): group g's decoder state before its rows every, 2 every, .. (per = (group_rows - 1)
 * / every of them) as ckpt[g * per + c - 1] = (x, words from the group's start, amax reference,
 * fp16 reference); rows a short last group lacks stay zero (never read). A thread per group
 * (grid ceil(groups / 128), block 128); a corrupt stream sets *err (if err).
 */
__global__ void fc_q80r_ckpt_build(const unsigned char *area, unsigned long long blocks,
                                   const unsigned char *image, unsigned long long n_rows,
                                   unsigned long long rows_per_block, unsigned int group_rows,
                                   unsigned int every, int nblk, uint4 *ckpt, int *err) {
    __shared__ unsigned int tab[Q80R_TABLES / 4];
    __shared__ unsigned int d16[128][Q80R_MAX_BLK];
    fc_q80r_load_tables(tab, (const unsigned int *)image);
    const unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long r0 = g * group_rows;
    if (r0 >= n_rows)
        return;
    const unsigned int per = (group_rows - 1) / every;
    const unsigned long long left = n_rows - r0;
    const unsigned int here = left < group_rows ? (unsigned int)left : group_rows;
    int target = 0;
    const unsigned short *end = 0;
    const unsigned short *w = q80r_locate(area, blocks, r0, rows_per_block, group_rows, &target,
                                          &end);
    const unsigned short *scale_of = (const unsigned short *)(image + Q80R_TABLES);
    q80r_stream s;
    fc_q80r_open(&s, w, end);
    int ref_amax = 0, ref_fp16 = 0, bad = 0;
    for (unsigned int c = 1; c <= per; c++) {
        const unsigned int at = c * every;
        if (at >= here)
            break;
        bad |= fc_q80r_rows((const unsigned char *)tab, scale_of, &s, &ref_amax, &ref_fp16,
                            (int)(at - every), (int)at - 1, -1, nblk, d16[threadIdx.x], 0);
        ckpt[g * per + c - 1] = make_uint4(s.x, (unsigned int)(s.w - w),
                                           FC_Q80R_CK_RED ? 0u : (unsigned int)ref_amax,
                                           (unsigned int)ref_fp16);
    }
    if ((bad | s.bad) && err)
        atomicExch(err, 1);
}

/*
 * E[t] = for each head, the slice of the one shard whose mask owns it. Not a sum: a
 * head with zero or two owners is a sharding bug, flagged in *err (left set) and
 * written as zeros. Grid (n), block 256.
 */
/* FC_MK_REG(fc_ple_combine, SYNC, struct fc_ple_parts parts, int n_shards, float *out,
 *           int *err, int n_heads, int head_dim) */
__global__ void fc_ple_combine(struct fc_ple_parts parts, int n_shards, float *out, int *err,
                               int n_heads, int head_dim) {
    const int t = blockIdx.x, e = n_heads * head_dim;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const int h = i / head_dim;
        const float *src = FC_PLE_POISON == 2 ? parts.part[0] : 0;
        int n_own = FC_PLE_POISON == 2 ? 1 : 0;
        /* constant shard indices only: a runtime index into the by-value struct copies
         * it to local memory (a 128-byte stack frame on sm_37) */
        #pragma unroll
        for (int s = 0; s < FC_PLE_MAX_SHARDS; s++)
            if (FC_PLE_POISON != 2 && s < n_shards && (parts.mask[s][t] >> h & 1ull)) {
                src = parts.part[s];
                n_own++;
            }
        if (n_own != 1) {
            out[(size_t)t * e + i] = 0.0f;
            if (i % head_dim == 0)
                atomicExch(err, 1);
            continue;
        }
        out[(size_t)t * e + i] = src[(size_t)t * e + i];
    }
}

/* Gate of stream s from K_s and X_s: sigmoid(signed-sqrt(groupRMS dot / sqrt(e))). */
__device__ float fc_ple_gate_one(const float *K, const float *X, const float *gk,
                                 const float *gq, int e, float eps, float *sh) {
    float ssk = 0.0f, ssx = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        ssk += K[i] * K[i];
        ssx += X[i] * X[i];
    }
    const float ik = 1.0f / sqrtf(fc_ple_block_sum(ssk, sh) / (float)e + eps);
    const float ix = 1.0f / sqrtf(fc_ple_block_sum(ssx, sh) / (float)e + eps);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x)
        dot += (K[i] * ik * gk[i]) * (X[i] * ix * gq[i]);
    const float a = fc_ple_block_sum(dot, sh) / sqrtf((float)e);
    const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
    const float sgn = FC_PLE_POISON == 3 ? 1.0f : (float)((a > 0.0f) - (a < 0.0f));
    return 1.0f / (1.0f + expf(-sgn * mag));
}

/*
 * Grid (hc, n), block 256 (a multiple of 32). Block (s, t): gate[t][s] and N[t][s] from
 * kv[t] = [K | V] (stride kv_stride floats) and X[t]. With fuse (n == 1 only) the block
 * also finishes its stream: C from the ring, X += Gv + C, ring[ring_pos] = N.
 * conv_w is f32 [hcd][4] (the GGUF BF16 taps widened once at upload; row c = taps of c).
 */
__device__ __forceinline__ void fc_ple_mix_run(const float *kv, int kv_stride, float *X,
                                               const float *gk, const float *gq, const float *gc,
                                               const float *conv_w, float *ring, int ring_pos,
                                               float *gate, float *N, int hc, int e, float eps,
                                               int fuse) {
    __shared__ float sh[33];
    const int s = blockIdx.x, t = blockIdx.y, hcd = hc * e;
    const float *K = kv + (size_t)t * kv_stride + (size_t)s * e;
    const float *V = kv + (size_t)t * kv_stride + hcd;
    float *Xs = X + (size_t)t * hcd + (size_t)s * e;
    const size_t g0 = (size_t)s * e;
    const float sg = fc_ple_gate_one(K, Xs, gk + g0, gq + g0, e, eps, sh);
    float ssg = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const float gv = sg * V[i];
        ssg += gv * gv;
    }
    const float ig = 1.0f / sqrtf(fc_ple_block_sum(ssg, sh) / (float)e + eps);
    if (threadIdx.x == 0)
        gate[(size_t)t * hc + s] = sg;
    const int b9 = ring_pos, b6 = (ring_pos + 3) % FC_PLE_HIST, b3 = (ring_pos + 6) % FC_PLE_HIST;
    const int b9p = FC_PLE_POISON == 4 ? (ring_pos + 1) % FC_PLE_HIST : b9;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const size_t c = g0 + i;
        const float gv = sg * V[i];
        const float nv = gv * ig * gc[c];
        if (!fuse) {
            N[(size_t)t * hcd + c] = nv;
            continue;
        }
        const float *w = conv_w + c * 4;
        float acc = w[3] * nv;
        acc += w[0] * ring[(size_t)b9p * hcd + c];
        acc += w[1] * ring[(size_t)b6 * hcd + c];
        acc += w[2] * ring[(size_t)b3 * hcd + c];
        Xs[i] += gv + fc_ple_silu(acc);
        ring[(size_t)b9 * hcd + c] = nv;
    }
}

/* FC_MK_REG(fc_ple_mix, SYNC, const float *kv, int kv_stride, float *X, const float *gk,
 *           const float *gq, const float *gc, const float *conv_w, float *ring, int ring_pos,
 *           float *gate, float *N, int hc, int e, float eps, int fuse) */
__global__ void fc_ple_mix(const float *kv, int kv_stride, float *X, const float *gk,
                           const float *gq, const float *gc, const float *conv_w, float *ring,
                           int ring_pos, float *gate, float *N, int hc, int e, float eps,
                           int fuse) {
    fc_ple_mix_run(kv, kv_stride, X, gk, gq, gc, conv_w, ring, ring_pos, gate, N, hc, e, eps, fuse);
}

/* fc_ple_mix fused (one token), its ring slot pos[0] % FC_PLE_HIST read on the device: a decode
 * step whose position is a device value takes no host argument, so a captured segment can cover
 * the PLE layer.
 * FC_MK_REG(fc_ple_mix_dpos, SYNC, const float *kv, int kv_stride, float *X, const float *gk,
 *           const float *gq, const float *gc, const float *conv_w, float *ring, const int *pos,
 *           float *gate, float *N, int hc, int e, float eps) */
__global__ void fc_ple_mix_dpos(const float *kv, int kv_stride, float *X, const float *gk,
                                const float *gq, const float *gc, const float *conv_w, float *ring,
                                const int *pos, float *gate, float *N, int hc, int e, float eps) {
    fc_ple_mix_run(kv, kv_stride, X, gk, gq, gc, conv_w, ring, pos[0] % FC_PLE_HIST, gate, N, hc, e,
                   eps, 1);
}

/*
 * Grid ceil(hcd / 256), block 256: thread c walks the n tokens in order through a
 * 9-deep shift register seeded from the ring (constant indices, so it stays in
 * registers), then writes the last min(n, 9) N values back to their absolute slots.
 */
__global__ void fc_ple_conv(const float *kv, int kv_stride, float *X, const float *conv_w,
                            float *ring, int ring_pos, const float *gate, const float *N,
                            int n, int hc, int e) {
    const int hcd = hc * e;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hcd)
        return;
    const int s = c / e, i = c % e;
    const float w0 = conv_w[(size_t)c * 4], w1 = conv_w[(size_t)c * 4 + 1];
    const float w2 = conv_w[(size_t)c * 4 + 2], w3 = conv_w[(size_t)c * 4 + 3];
    float h[FC_PLE_HIST];
    #pragma unroll
    for (int k = 0; k < FC_PLE_HIST; k++)
        h[k] = ring[(size_t)((ring_pos + k) % FC_PLE_HIST) * hcd + c];
    for (int t = 0; t < n; t++) {
        const float nv = N[(size_t)t * hcd + c];
        float acc = w3 * nv;
        acc += w0 * (FC_PLE_POISON == 4 ? h[1] : h[0]);
        acc += w1 * h[3];
        acc += w2 * h[6];
        const float gv = gate[(size_t)t * hc + s] * kv[(size_t)t * kv_stride + hcd + i];
        X[(size_t)t * hcd + c] += gv + fc_ple_silu(acc);
        #pragma unroll
        for (int k = 0; k < FC_PLE_HIST - 1; k++)
            h[k] = h[k + 1];
        h[FC_PLE_HIST - 1] = nv;
    }
    #pragma unroll
    for (int j = 0; j < FC_PLE_HIST; j++)
        if (j < n)
            ring[(size_t)((ring_pos + n - 1 - j) % FC_PLE_HIST) * hcd + c] = h[FC_PLE_HIST - 1 - j];
}

} /* extern "C" */
