/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kv_format.cuh
 * @brief  KV-cache row formats fp32 / f16 / Q8_0: row size, element decode, Q8_0 block quantize.
 *
 * Shared by the QSA kernels that read or write a KV cache in one of these formats
 * (qsa_decode.cu: the append and the decode attention; qsa_prefill.cu: the prefill attention).
 * The 4-bit cache with its fp16 shadow is kvq4_format.cuh.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_KV_FORMAT_CUH
#define FOUNDRY_KV_FORMAT_CUH

/* ============================================================
 * A K or V row of head_dim values, per format (the host reads and writes the same bytes, so
 * the layout is an interface; FC_KV_* in cuda/fc_cuda.h):
 *   FC_KV_FP32  head_dim floats
 *   FC_KV_F16   head_dim binary16, round to nearest even on store
 *   FC_KV_Q8    head_dim/32 blocks of 34 bytes: binary16 scale d (bytes 0-1, little-endian),
 *               then 32 int8 codes; element j of the block decodes to code[j] * d. The
 *               quantizer is Q8_0's: amax = max |x|, d = amax / 127, id = d ? 1 / d : 0,
 *               code = roundf(x * id) (half away from zero), d stored rounded to binary16.
 *               code * d is exact in fp32 (8-bit times 11-bit significands), so a host that
 *               quantizes the same way and dequantizes in fp32 holds the same values.
 * Caches are [n_head_kv][max_seq][row_bytes].
 * Red-proof mutation (must fail the gate tests; never set in a real build):
 *   FC_KV_RED_Q8_UNSIGNED  a Q8_0 code decoded without its sign
 * ============================================================ */
#include <cuda_fp16.h>

#define FC_KV_FP32 0
#define FC_KV_F16  1
#define FC_KV_Q8   2
#define FC_KV_Q8W  4   /* Q8_0 body + the fp16 sink / window shadow of kvq4_format.cuh */

#define FC_KVQ8_BLK       32
#define FC_KVQ8_BLK_BYTES 34

/* Bytes of one row of head_dim values (head_dim % 32 == 0 for Q8). */
__device__ __forceinline__ int fc_kv_row_bytes(int kv_type, int head_dim) {
    return kv_type == FC_KV_Q8 || kv_type == FC_KV_Q8W ? (head_dim / FC_KVQ8_BLK) * FC_KVQ8_BLK_BYTES
           : kv_type == FC_KV_F16 ? head_dim * 2 : head_dim * 4;
}

/* Element e of row r of one head's rows (head = the head's first row). */
template <int KT>
__device__ __forceinline__ float fc_kv_elem(const void *head, size_t r, int e, int head_dim) {
    if (KT == FC_KV_F16)
        return __half2float(((const __half *)head)[r * (size_t)head_dim + e]);
    if (KT == FC_KV_Q8 || KT == FC_KV_Q8W) {   /* Q8W: its body */
        const unsigned char *blk = (const unsigned char *)head +
                                   r * (size_t)((head_dim / FC_KVQ8_BLK) * FC_KVQ8_BLK_BYTES) +
                                   (size_t)(e / FC_KVQ8_BLK) * FC_KVQ8_BLK_BYTES;
        const unsigned short d_bits = (unsigned short)(blk[0] | (blk[1] << 8));
        const float d = __half2float(__ushort_as_half(d_bits));
#ifdef FC_KV_RED_Q8_UNSIGNED   /* red proof: the code read without its sign */
        return (float)blk[2 + (e & (FC_KVQ8_BLK - 1))] * d;
#else
        return (float)(signed char)blk[2 + (e & (FC_KVQ8_BLK - 1))] * d;
#endif
    }
    return __ldg((const float *)head + r * (size_t)head_dim + e);
}

/* Quantize the 32 values x32 (shared, synced) into the 34 bytes at blk. Called by the 32
 * lanes of a warp with the same block: lane 0 writes the scale, lane j code j. Every lane
 * folds the maximum itself, in index order (no shuffles: see kvq4_format.cuh). The scale is
 * one 16-bit store (blocks start at even offsets); the rounding steps are pinned so they do
 * not depend on contraction. */
__device__ __forceinline__ void fc_kvq8_quant_block(const float *x32, unsigned char *blk,
                                                    int lane) {
    float amax = 0.0f;
    for (int j = 0; j < FC_KVQ8_BLK; j++)
        amax = fmaxf(amax, fabsf(x32[j]));
    const float d = __fdiv_rn(amax, 127.0f);
    const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    if (lane == 0)
        *(__half *)blk = __float2half_rn(d);
    blk[2 + lane] = (unsigned char)(signed char)(int)roundf(__fmul_rn(x32[lane], id));
}

#endif /* FOUNDRY_KV_FORMAT_CUH */
