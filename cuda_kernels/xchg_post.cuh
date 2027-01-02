/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   xchg_post.cuh
 * @brief  fc_xchg_2d with the handshake posted into the waiter's memory: the wait is a local
 *         read, not a poll over the link. Mode 0 pulls the partner's rows, mode 1 pushes.
 * @status None
 * @issues None
 * @todo   None
 *
 * Included at the end of elementwise.cu (the same PTX module); not a megakernel op. One die's
 * half of a two-die exchange, one launch per die and exchange, as fc_xchg_2d, with the same
 * {sig, cnt, ticket} words and one more: word 3 of the slot is the partner's post (its
 * target), written by the partner over the link. target = cnt + 1.
 *   mode 0 (post, pull): block 0 posts target into the partner's word 3 at entry (stream order:
 *     this die's source is complete); z 0 copies the own rows, z 1 waits on its own word 3
 *     (a local read) and pulls the partner's rows. The partner's source is next rewritten only
 *     after a later exchange, as fc_xchg_2d.
 *   mode 1 (push): z 0 copies the own rows to dst, z 1 writes them into the partner's dst at
 *     the same offset (peer writes, no round trip); every block fences them (system) before
 *     its ticket, and the last block posts target into the partner's word 3, then waits on its
 *     own word 3 until the partner's rows have landed. The caller guarantees the partner does
 *     not read its dst for this slot between its previous exchange (any slot) and this one.
 * The last block sets cnt = target. Both dies launch once per exchange, so the counts advance
 * in lockstep and a captured graph replays without baked values. A wait longer than ~2^31
 * clocks traps (the launch fails). Block 0 is the first to be scheduled, so the post never
 * waits behind a spinning block of the same launch (the host keeps the grid small).
 *
 * FC_XCHG_RED 1 (red proof): the wait is skipped (mode 0 pulls at once, mode 1 ends without
 * the partner's rows).
 */

#ifndef FC_XCHG_RED
#define FC_XCHG_RED 0
#endif

__device__ __forceinline__ void fc_xchg_post_wait(volatile unsigned int *vs, unsigned int target) {
#if FC_XCHG_RED != 1
    const long long t0 = clock64();
    while ((int)(vs[3] - target) < 0)
        if (clock64() - t0 > (1LL << 31))
            FC_XCHG_TIMEOUT();
    __threadfence();
#endif
}

extern "C" __global__ void fc_xchg_post_2d(const uint4 *own, const uint4 *peer, uint4 *dst,
                                           uint4 *peer_dst, int width16, int src_pitch16,
                                           int dst_pitch16, int own_off16, int peer_off16,
                                           unsigned int *sync, unsigned int *peer_sync,
                                           int push) {
    volatile unsigned int *vs = sync;
    const unsigned int target = vs[1] + 1u;
    const int z = blockIdx.z;
    const int first = blockIdx.x == 0 && blockIdx.y == 0 && z == 0;
    if (!push) {
        if (first && threadIdx.x == 0) {
            __threadfence_system();
            *(volatile unsigned int *)(peer_sync + 3) = target;
        }
        if (z) {
            if (threadIdx.x == 0)
                fc_xchg_post_wait(vs, target);
            __syncthreads();
        }
    }
    const uint4 *s = (z && !push ? peer : own) + (size_t)blockIdx.y * src_pitch16;
    uint4 *d = (z && push ? peer_dst + own_off16 : dst + (z ? peer_off16 : own_off16)) +
               (size_t)blockIdx.y * dst_pitch16;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width16; i += gridDim.x * blockDim.x)
        d[i] = s[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        if (push)
            __threadfence_system();   /* this block's peer writes, before its ticket */
        else
            __threadfence();
        const unsigned int nb = gridDim.x * gridDim.y * gridDim.z;
        const int last = atomicAdd(&sync[2], 1u) == nb - 1u;
        if (last && push) {
            __threadfence_system();
            *(volatile unsigned int *)(peer_sync + 3) = target;
            fc_xchg_post_wait(vs, target);
        }
        if (last) {
            vs[2] = 0u;
            vs[1] = target;
        }
    }
}
