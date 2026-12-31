/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   hyper_conn_pair.cuh
 * @brief  Launch 2 of a mixer (U, sigmoid, times Xn, mean) split by output columns over the
 *         two dies of a board, the partner's columns pulled in the same launch.
 * @status None
 * @issues None
 * @todo   None
 *
 * Included at the end of hyper_conn.cu (the same PTX module). Each die of a tensor-parallel
 * pair runs launch 1 whole (the [D;J] launch also writes Xn and the combined X, which both dies
 * need), then this launch on its own half of m's columns: the U body of fc_hc_up_mix_* on
 * columns [c0, c0 + half), through pointers offset by c0, so every column is summed by the same
 * lanes in the same order as the full grid and has the same bits. The last block to finish
 * (a ticket) then posts the call count to the partner's sync word (a peer write: this die's
 * columns are complete), waits on its own sync word for the partner's post (a local read, so
 * the wait costs no round trip over the link), pulls the partner's columns [pc0, pc0 + half)
 * of every token from the partner's m and counts the call. A launch ends with the whole of m
 * on its die, so the next kernels need no other exchange. sync = this die's {posted by the
 * partner, calls done, ticket} words for the slot, peer_sync the partner's; both dies launch
 * once per slot use, so the counts advance in lockstep and a captured graph replays without
 * baked values. This die's columns are next rewritten by a later launch, which its stream
 * issues only after an exchange the partner reaches after this pull. A wait longer than ~2^31
 * clocks traps (the launch fails).
 *
 * FC_HC_RED 10 (red proof): the last block skips the wait and the pull, so the partner's
 * columns of m keep whatever they held.
 */

#ifndef FC_XCHG_TIMEOUT
#define FC_XCHG_TIMEOUT() asm volatile("trap;")
#endif

/* The post, the wait and the pull; every thread of every block calls it after the U body. */
__device__ __forceinline__ void fc_hc_pair_tail(float *m, const float *peer_m, int e, int pc0,
                                                int half, int n, unsigned int *sync,
                                                unsigned int *peer_sync) {
    __shared__ int last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();   /* this block's columns, before its ticket */
        last = atomicAdd(&sync[2], 1u) == gridDim.x * gridDim.y - 1u;
    }
    __syncthreads();
    if (!last)
        return;
    volatile unsigned int *vs = sync;
    const unsigned int target = vs[1] + 1u;
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned int *)peer_sync = target;
#if FC_HC_RED != 10
        const long long t0 = clock64();
        while ((int)(vs[0] - target) < 0)
            if (clock64() - t0 > (1LL << 31))
                FC_XCHG_TIMEOUT();
        __threadfence();
#endif
    }
    __syncthreads();
#if FC_HC_RED != 10
    const int q = half >> 2;   /* float4 per token */
    for (int k = threadIdx.x; k < n * q; k += blockDim.x) {
        const size_t at = (size_t)(k / q) * e + pc0 + 4 * (k % q);
        *(float4 *)(m + at) = *(const float4 *)(peer_m + at);
    }
    __syncthreads();
#endif
    if (threadIdx.x == 0) {
        __threadfence();
        vs[2] = 0u;
        vs[1] = target;
    }
}

/* grid (half / warps column blocks, token tiles of NT). half and pc0 multiples of 4; half a
 * multiple of the warps per block. */
#define FC_HC_UP_PAIR_ENTRY(NAME, WT, NT)                                                   \
    extern "C" __global__ void NAME(const float *lo, const float *Xn,                       \
                                    const unsigned char *w_up, int row_stride, float *m,    \
                                    int e, int hc, int lr, int n, int vec, int c0,          \
                                    int half, const float *peer_m, int pc0,                 \
                                    unsigned int *sync, unsigned int *peer_sync) {          \
        fc_hc_up_mix_body<WT, NT>(lo, Xn + c0, w_up + (size_t)c0 * row_stride, row_stride,  \
                                  m + c0, e, hc, lr, n, vec);                               \
        fc_hc_pair_tail(m, peer_m, e, pc0, half, n, sync, peer_sync);                       \
    }

FC_HC_UP_PAIR_ENTRY(fc_hc_up_pair_q8l, FC_HC_WT_Q8L, 1)
FC_HC_UP_PAIR_ENTRY(fc_hc_up_pair_q8l_nt4, FC_HC_WT_Q8L, FC_HC_TILE_TOKENS)
