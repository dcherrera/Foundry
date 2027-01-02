/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * elementwise.cu — CUDA elementwise kernels for Foundry
 *
 * Target: sm_37 (K80, Kepler)
 * Compile: nvcc -ptx -arch=sm_37 elementwise.cu -o elementwise.ptx
 *
 * Constraints:
 *   - No FP16 math (sm_37 has no native half support)
 *   - Use __shfl_down() not __shfl_down_sync() (sync is sm_70+)
 *   - Max 1024 threads per block, 48 KB shared memory per SM
 */

/* A peer wait past its bound: trap (the launch fails). The megakernel build stops the wait
 * and sets its abort word instead (megak_prelude.cuh). */
#ifndef FC_XCHG_TIMEOUT
#define FC_XCHG_TIMEOUT() asm volatile("trap;")
#endif

extern "C" {

/* FC_MK_REG(fc_add, NOSYNC, const float *a, const float *b, float *out, int n) */
/* out[i] = a[i] + b[i] */
__global__ void fc_add(const float *a, const float *b, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

/* FC_MK_REG(fc_mul, NOSYNC, const float *a, const float *b, float *out, int n) */
/* out[i] = a[i] * b[i] */
__global__ void fc_mul(const float *a, const float *b, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] * b[idx];
    }
}

/* out[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i])) */
__global__ void fc_silu(const float *x, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        out[idx] = v / (1.0f + expf(-v));
    }
}

/* BF16 rows -> dense f32: out[r * cols + c] = the f32 whose high half is w[r * stride + c]
 * (stride in elements). Exact: the bit pattern is shifted, never rounded or canonicalized
 * (NaN payloads kept). For a GEMM over a BF16 weight (sm_37 cuBLAS has no BF16 input). */
__global__ void fc_widen_bf16(const unsigned short *w, unsigned int *out, int rows, int cols,
                              int stride) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)rows * cols) {
        long long r = idx / cols, c = idx - r * cols;
        out[idx] = (unsigned int)w[r * stride + c] << 16;
    }
}

/* Strided 2-D copy in 16-byte units: row r's width16 units from src + r * src_pitch16
 * to dst + r * dst_pitch16 (grid.y = rows). Runs on the die that owns dst; src may be
 * a peer die's memory (unified addressing, peer access enabled), so a cross-die copy
 * is a PULL by the reader's SMs. A CUDA graph captures it as a kernel node that stays
 * on this die, unlike a memcpy node, which the graph issues from its launching die. */
/* FC_MK_REG(fc_copy_2d, NOSYNC, const uint4 *src, uint4 *dst, int width16, int src_pitch16,
 *           int dst_pitch16) */
__global__ void fc_copy_2d(const uint4 *src, uint4 *dst, int width16, int src_pitch16,
                           int dst_pitch16) {
    const uint4 *s = src + (size_t)blockIdx.y * src_pitch16;
    uint4 *d = dst + (size_t)blockIdx.y * dst_pitch16;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width16;
         i += gridDim.x * blockDim.x)
        d[i] = s[i];
}

/* One die's half of a two-die exchange (tensor-parallel gather), one launch per die and
 * exchange, ordered by device counters instead of cross-die events. sync = this die's
 * {sig, cnt, ticket} words for the exchange slot (its own memory); peer_sig = the
 * partner's sig (peer memory). Every block takes target = cnt + 1 and publishes
 * sig = target at entry (stream order: the source is complete; every block writes the
 * same value, so no block's scheduling can hold the partner back). blockIdx.z 0
 * copies the own rows (own -> dst + own_off16); z 1 waits until the partner's sig
 * reaches target, then pulls its rows (peer -> dst + peer_off16). The last block to
 * finish sets cnt = target. Both dies launch once per exchange, so the counters advance
 * in lockstep and a captured graph replays without baked values. The partner publishes
 * its next sig for this slot only after this launch's pull of its source (its stream
 * order), so a source may be rewritten once the next exchange's wait has passed. A wait
 * longer than ~2^31 clocks traps (the launch fails; nothing is silently wrong). */
/* FC_MK_REG(fc_xchg_2d, SYNC, const uint4 *own, const uint4 *peer, uint4 *dst, int width16,
 *           int src_pitch16, int dst_pitch16, int own_off16, int peer_off16,
 *           unsigned int *sync, const unsigned int *peer_sig) */
__global__ void fc_xchg_2d(const uint4 *own, const uint4 *peer, uint4 *dst, int width16,
                           int src_pitch16, int dst_pitch16, int own_off16, int peer_off16,
                           unsigned int *sync, const unsigned int *peer_sig) {
    volatile unsigned int *vs = sync;
    const unsigned int target = vs[1] + 1u;
    const int pull = blockIdx.z;
    if (threadIdx.x == 0) {
        vs[0] = target;
        __threadfence_system();
    }
    if (pull) {
        if (threadIdx.x == 0) {
            const volatile unsigned int *ps = peer_sig;
            long long t0 = clock64();
            while ((int)(*ps - target) < 0)
                if (clock64() - t0 > (1LL << 31))
                    FC_XCHG_TIMEOUT();
            __threadfence();
        }
        __syncthreads();
    }
    const uint4 *s = (pull ? peer : own) + (size_t)blockIdx.y * src_pitch16;
    uint4 *d = dst + (pull ? peer_off16 : own_off16) + (size_t)blockIdx.y * dst_pitch16;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width16;
         i += gridDim.x * blockDim.x)
        d[i] = s[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        unsigned int nb = gridDim.x * gridDim.y * gridDim.z;
        if (atomicAdd(&sync[2], 1u) == nb - 1u) {
            vs[2] = 0u;
            vs[1] = target;
        }
    }
}

} /* extern "C" */

/* fc_xchg_post_2d (handshake posted into the waiter's memory); not a megakernel op. */
#ifndef FC_MEGAK_PRELUDE_CUH
#include "xchg_post.cuh"
#endif

extern "C" {

/* The same, a row per blockIdx.y and four values a thread: w's rows stride8 uint2 apart, out's groups (cols / 4) uint4
 * a row. No division per value (fc_widen_bf16's 64-bit one runs slow on sm_37). The launcher takes it when the
 * shapes allow (cols % 4, stride % 8 bytes, w 8- and out 16-byte aligned, rows <= 65535). FC_WIDEN_RED (build flag,
 * gate only): 1 = the two halves of each word swapped. */
__global__ void fc_widen_bf16_rows(const uint2 *w, uint4 *out, int groups, int stride8) {
    const uint2 *src = w + (size_t)blockIdx.y * (size_t)stride8;
    uint4 *dst = out + (size_t)blockIdx.y * (size_t)groups;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x) {
        const uint2 v = src[g];
#if defined(FC_WIDEN_RED) && FC_WIDEN_RED == 1
        dst[g] = make_uint4(v.x & 0xffff0000u, v.x << 16, v.y & 0xffff0000u, v.y << 16);
#else
        dst[g] = make_uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u);
#endif
    }
}

} /* extern "C" */
