/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * xboard.cu — a tensor-parallel row gather over dies on several boards (fc_xboard.h)
 *
 * Target: sm_37 (K80, Kepler). One block per rank per call.
 *
 * Dies on one board reach each other over the board's switch (peer writes). Dies on different boards may not:
 * a peer copy between boards can report success and deliver wrong bytes, so every byte between boards goes
 * through mapped, page-locked host memory. Each call on rank `me`:
 *   1. waits until its partner (the other die of its board, if any) has started this call, then copies its own
 *      runs into its dst, the partner's dst (peer write) and, when the group spans boards, its host slot;
 *   2. posts its host flag (after a system fence: the slot lands first);
 *   3. waits for the host flags of the remote ranks it reads (read_mask), copies their slots into its dst and
 *      the partner's; each remote rank is read by exactly one die of each other board;
 *   4. tells the partner it is done (peer write to the partner's counter) and waits for the partner's word.
 * Counters live on the device and count calls, so a captured graph replays without host values. Host slots
 * alternate by call parity: a slot is rewritten two calls later, after every reader has posted the call between.
 * A wait past its bound traps (the launch fails; the caller resets the group), as fc_xchg_2d.
 */

#ifndef FC_XCHG_TIMEOUT
#define FC_XCHG_TIMEOUT() asm volatile("trap;")
#endif

#define FC_XB_MAX_RANK 8
#define FC_XB_FLAG_STRIDE 32   /* unsigned per host flag: one 128-byte line each */

extern "C" {

/* Per-call arguments (fc_xboard.c fills it; the layout is part of the host ABI). Sizes in 16-byte units.
 * sync (this rank's, per site): [0] calls done, [1] the partner's "done" word, [2] the partner's "started" word.
 * peer_sync: the partner's (written over the peer link), or NULL without a partner. */
struct fc_xb_args {
    const uint4 *own;
    uint4 *dst, *peer_dst;
    volatile uint4 *hslot;            /* this site's host slots [2][n_rank][part16] (NULL: one board) */
    volatile unsigned int *hflag;     /* this site's host flags [n_rank][FC_XB_FLAG_STRIDE] */
    unsigned int *sync, *peer_sync;
    int me, n_rank, height, src_pitch16, dst_pitch16, part16;
    unsigned int read_mask;
    int w16[FC_XB_MAX_RANK], off16[FC_XB_MAX_RANK];
};

/* FC_XB_RED_NOWAIT=1: a test-only red build (never shipped): the waits are skipped, so rows must go wrong. */
#ifndef FC_XB_RED_NOWAIT
#define FC_XB_RED_NOWAIT 0
#endif

__device__ static void fc_xb_wait(const volatile unsigned int *w, unsigned int target) {
    if (threadIdx.x == 0 && !FC_XB_RED_NOWAIT) {
        long long t0 = clock64();
        while ((int)(*w - target) < 0)
            if (clock64() - t0 > (1LL << 31))
                FC_XCHG_TIMEOUT();
        __threadfence_system();
    }
    __syncthreads();
}

/* Every thread's stores so far are visible system-wide before thread 0 stores v to *w. */
__device__ static void fc_xb_post(volatile unsigned int *w, unsigned int v) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0)
        *w = v;
}

/* Rank r's runs (height rows of w16[r]) from src (row pitch sp16) to dst at off16[r] (and peer, if any). */
__device__ static void fc_xb_place(const fc_xb_args &a, int r, const volatile uint4 *src, int sp16, uint4 *dst,
                                   uint4 *peer, volatile uint4 *slot) {
    const int w = a.w16[r], n = w * a.height;
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        const int h = k / w, i = k - h * w;
        const uint4 v = const_cast<const uint4 &>(src[(size_t)h * sp16 + i]);
        const size_t o = (size_t)a.off16[r] + (size_t)h * a.dst_pitch16 + i;
        dst[o] = v;
        if (peer)
            peer[o] = v;
        if (slot)
            const_cast<uint4 &>(slot[k]) = v;
    }
}

/* FC_MK_REG is not used: the megakernel does not run cross-board exchanges. */
__global__ void fc_xb_gather(fc_xb_args a) {
    volatile unsigned int *vs = a.sync;
    const unsigned int target = vs[0] + 1u;
    const unsigned int p = target & 1u;
    const size_t slot_stride = (size_t)a.part16;
    volatile uint4 *slots = a.hslot ? a.hslot + (size_t)p * a.n_rank * slot_stride : NULL;
    __syncthreads();
    if (a.peer_sync) {   /* the partner may read its dst until it starts this call */
        if (threadIdx.x == 0)
            ((volatile unsigned int *)a.peer_sync)[2] = target;
        fc_xb_wait(vs + 2, target);
    }
    fc_xb_place(a, a.me, a.own, a.src_pitch16, a.dst, a.peer_dst,
                slots ? slots + (size_t)a.me * slot_stride : NULL);
    if (slots)
        fc_xb_post(a.hflag + a.me * FC_XB_FLAG_STRIDE, target);
    for (int r = 0; r < a.n_rank; r++)
        if (a.read_mask >> r & 1u)
            fc_xb_wait(a.hflag + r * FC_XB_FLAG_STRIDE, target);
    for (int r = 0; r < a.n_rank; r++)
        if (a.read_mask >> r & 1u)
            fc_xb_place(a, r, slots + (size_t)r * slot_stride, a.w16[r], a.dst, a.peer_dst, NULL);
    if (a.peer_sync) {
        fc_xb_post((volatile unsigned int *)a.peer_sync + 1, target);
        fc_xb_wait(vs + 1, target);
    }
    __syncthreads();
    if (threadIdx.x == 0)
        vs[0] = target;
}

} /* extern "C" */
