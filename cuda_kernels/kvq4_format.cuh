/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kvq4_format.cuh
 * @brief  Q4_0 KV-cache byte format: block layout, fp16 sink/window shadow, quantize, dequantize
 *         (per element and per 16-lane dot chunk).
 *
 * Shared by every kernel that reads or writes the 4-bit KV cache (attention.cu, qsa_decode.cu).
 * Written from a behaviour specification; no ggml or llama.cpp source was consulted.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_KVQ4_FORMAT_CUH
#define FOUNDRY_KVQ4_FORMAT_CUH

/* ============================================================
 * 4-bit KV cache (Q4_0 blocks)
 *
 * A K or V row of head_dim floats is stored as head_dim/32 blocks of 18 bytes:
 *   bytes 0-1   scale d, binary16 bit pattern, little-endian
 *   bytes 2-17  16 code bytes; byte 2+j holds element j in its low nibble and
 *               element j+16 in its high nibble
 * A code c in 0..15 decodes to (c - 8) * d. The host (Pantheon pn_kvq4_*)
 * reads and writes the same bytes, so the layout is an interface.
 * ============================================================ */
#include <cuda_fp16.h>

#define FC_KVQ4_BLK       32
#define FC_KVQ4_BLK_BYTES 18

/* fp16 sink + recent-window exemption: the attention sink (first `sink`
 * positions) and the last `win` tokens are kept at fp16 in small side buffers
 * instead of q4, so greedy argmax stops flipping on near-ties. The q4 body
 * still holds every position; recent rows are read from the fp16 window ring
 * while recent and from q4 once they age out (no rolling). Buffers are sized to
 * these maxima (must match host PN_KVQ4_WMAX / PN_KVQ4_SINKMAX).
 *
 * THE RING LAPS AT FC_KVQ4_WMAX, NOT AT `win`. The reader's window is only
 * `win` wide, but a BATCHED prefill call appends ALL n rows before ANY query
 * row reads, so a ring lapped at `win` lets row t's own window keys be
 * overwritten by rows t+1..n-1 of the same call — row t then attends to K/V
 * from positions AFTER it, a causality violation (see fc_attn_flash_prefill_q4
 * for the guard and Pantheon results/q4_win_ring_hazard.md for the history).
 * Lapping at WMAX instead keeps live every key a batch of up to
 * (WMAX - win) rows can still need, and costs nothing: the buffers were
 * always WMAX rows per head — only `win` of them were ever being used. */
#define FC_KVQ4_WMAX    256
#define FC_KVQ4_SINKMAX 8

/* Predicate: key position s read from the fp16 shadow (sink or recent window)
 * for a query at cur_pos. Matches host pn_kvq4_is_fp16 exactly. */
__device__ __forceinline__ int fc_kvq4_is_fp16(int s, int cur_pos, int sink,
                                               int win) {
    return (s < sink) || (win > 0 && s > cur_pos - win);
}

/* Bytes in one Q4_0 row of head_dim elements (host mirror: FC_ATTN_KVQ4_ROW_BYTES). */
__device__ __forceinline__ int fc_kvq4_row_bytes(int head_dim) {
    return (head_dim / FC_KVQ4_BLK) * FC_KVQ4_BLK_BYTES;
}

/* Max head_dim the append kernels stage in shared memory (CUDA's block-size
 * ceiling; every dispatcher launches block = head_dim threads). */
#define FC_KVQ4_MAX_HEAD_DIM 1024

/* Quantize one 32-element block x32 (shared memory, already synced) into the
 * 18 bytes at blk_ptr. Called by all 32 lanes of a warp with the same block;
 * lane 0 writes the scale, lanes 0..15 one code byte each, so every byte of the
 * block is written exactly once.
 *
 * Each lane folds the block maximum itself instead of reducing across the warp:
 * on sm_37 a shuffle from an inactive source lane returns 0, which corrupted the
 * high nibbles in a cooperative version. The serial fold also matches the host
 * quantizer's order bit for bit. The scale is stored negative (d = amax / -8).
 * The order convert -> +8 -> clamp is part of the output for out-of-range
 * products (NaN scale, reciprocal overflow); keep it. */
__device__ __forceinline__ void fc_kvq4_quant_block(const float *x32,
                                                    unsigned char *blk_ptr,
                                                    int lane) {
    float amax = 0.0f;
    for (int j = 0; j < FC_KVQ4_BLK; j++)
        amax = fmaxf(amax, fabsf(x32[j]));

    const float d = amax / -8.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;

    if (lane == 0) {
        /* One 16-bit store. Every block starts at an even offset (18-byte
         * stride), so the scale is 2-byte aligned. Do not split it into two
         * byte stores: ptxas 11.4 (sm_37) compiles st.u8 of the f16 register
         * as a value conversion (F2I.U32.F16.TRUNC) and writes 0 as the low
         * byte of every (negative) scale. */
        *(__half *)blk_ptr = __float2half(d);
    }
    if (lane < FC_KVQ4_BLK / 2) {
        int q_lo = (int)rintf(x32[lane] * id) + 8;
        int q_hi = (int)rintf(x32[lane + FC_KVQ4_BLK / 2] * id) + 8;
        if (q_lo < 0)
            q_lo = 0;
        else if (q_lo > 15)
            q_lo = 15;
        if (q_hi < 0)
            q_hi = 0;
        else if (q_hi > 15)
            q_hi = 15;
        blk_ptr[2 + lane] = (unsigned char)(q_lo | (q_hi << 4));
    }
}

/* Decode element e of a Q4_0 row. The scale is read as two byte loads. */
__device__ __forceinline__ float fc_kvq4_dequant_elem(const unsigned char *row, int e) {
    const unsigned char *blk = row + (e / FC_KVQ4_BLK) * FC_KVQ4_BLK_BYTES;
    const unsigned short d_bits = (unsigned short)(blk[0] | (blk[1] << 8));
    const float d = __half2float(__ushort_as_half(d_bits));
    const int local = e & (FC_KVQ4_BLK - 1);
    const int half_blk = FC_KVQ4_BLK / 2;
    const int code_off = local < half_blk ? local : local - half_blk;
    const int shift = local < half_blk ? 0 : 4;
    const int code = (blk[2 + code_off] >> shift) & 0xF;
    return (float)(code - 8) * d;
}

/* Compile-time bound on the elements one 16-lane dot lane owns (head_dim / 16); 16 covers
 * head_dim 256. */
#define FC_KVQ4_LANE_CHUNK_MAX 16

/* Decode the elements a QK-dot lane owns, lane + 16*i for i < chunk, into
 * kreg[i]. Element lane + 16*i sits in block i/2 at code byte 2 + lane: the low
 * nibble for even i, the high nibble for odd i. So one scale and one code byte
 * per block serve two kreg entries. kreg[chunk..] is left untouched.
 *
 * Unrolled over the compile-time bound so every kreg index is a constant; a
 * runtime index would demote kreg to local memory. Requires lane < 16 and
 * chunk <= FC_KVQ4_LANE_CHUNK_MAX. Bit-equal to fc_kvq4_dequant_elem. */
__device__ __forceinline__ void fc_kvq4_dequant_lane_chunk(
        const unsigned char *row, int lane, int chunk, float *kreg) {
#pragma unroll
    for (int b = 0; b < FC_KVQ4_LANE_CHUNK_MAX / 2; b++) {
        if (2 * b < chunk) {
            const unsigned char *bp = row + (size_t)b * FC_KVQ4_BLK_BYTES;
            const unsigned short d_bits = (unsigned short)(bp[0] | (bp[1] << 8));
            const float d = __half2float(__ushort_as_half(d_bits));
            const unsigned int codes = bp[2 + lane];
            kreg[2 * b] = (float)((int)(codes & 0xF) - 8) * d;
            if (2 * b + 1 < chunk)
                kreg[2 * b + 1] = (float)((int)((codes >> 4) & 0xF) - 8) * d;
        }
    }
}

#endif /* FOUNDRY_KVQ4_FORMAT_CUH */
