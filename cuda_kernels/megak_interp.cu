/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   megak_interp.cu
 * @brief  Decode megakernel: one persistent kernel per die walks a recorded op table.
 * @status None
 * @issues Bodies with __syncthreads must be launched with FC_MK_THREADS threads (the host
 *         refuses to record them otherwise).
 * @todo   None
 *
 * The host records a chain of launches (cuda/fc_megak.c) into an op table: body id, grid,
 * block threads, dynamic shared bytes and the packed arguments. One launch of this kernel
 * replays the chain: every physical block walks the table; for op i it runs virtual blocks
 * vb = blockIdx.x, blockIdx.x + gridDim.x, ... < gx * gy * gz through the op's body, then
 * waits at a software grid barrier if the op is flagged. Each output is computed by the
 * same body, with the same block coordinates and thread layout as the launched kernel, so
 * the result is the launched chain's bit for bit; only which physical block runs which
 * virtual block changes.
 *
 * The grid must be fully resident (the host checks the occupancy before every launch), or
 * the barrier would wait for blocks that never start. Every wait is bounded: past the clock
 * budget a block sets the abort word and every block leaves the table, so a broken table or
 * a missing arrival ends the launch with abort set, never a hang or a trap (a trap kills the
 * context and every session on it). The host reads the word after the launch.
 */

#define FC_MK_BODIES_ONLY 1
#include "megak_body.cuh"
#include "megak_abi.h"
#include "elementwise.cu"
#include "matvec_kquants.cu"

/* ---------------------------------------------------------------------------------------
 * Arguments and the op descriptor (read-only for the whole launch, so __ldg is coherent)
 * ------------------------------------------------------------------------------------- */

__device__ __forceinline__ unsigned long long fc_mk_u64(const unsigned char *a, unsigned off) {
    return __ldg((const unsigned long long *)(a + off));
}
__device__ __forceinline__ int fc_mk_i32(const unsigned char *a, unsigned off) {
    return __ldg((const int *)(a + off));
}
#define FC_MK_PTR(T, a, off) ((T)fc_mk_u64((a), (off)))

__device__ __forceinline__ fc_mk_op fc_mk_load_op(const fc_mk_op *p) {
    const uint4 lo = __ldg((const uint4 *)p);
    const uint4 hi = __ldg((const uint4 *)p + 1);
    fc_mk_op op;
    op.body = lo.x;
    op.flags = lo.y;
    op.gx = lo.z;
    op.gy = lo.w;
    op.gz = hi.x;
    op.bd = hi.y;
    op.shm = hi.z;
    op.arg = hi.w;
    return op;
}

/* Virtual block vb of the op as launched block coordinates (x fastest, as the hardware). */
__device__ __forceinline__ fc_vb fc_mk_vb(const fc_mk_op &op, unsigned vb) {
    fc_vb v;
    v.x = vb % op.gx;
    v.y = (vb / op.gx) % op.gy;
    v.z = vb / (op.gx * op.gy);
    v.gx = op.gx;
    v.gy = op.gy;
    v.gz = op.gz;
    v.bd = op.bd;
    return v;
}

/* ---------------------------------------------------------------------------------------
 * Grid barrier
 * ------------------------------------------------------------------------------------- */

/* Spin until *w reaches target (wrap-safe), the abort word is set, or the budget runs out.
 * 1 = reached. */
__device__ __forceinline__ int fc_mk_wait(const volatile unsigned *w, unsigned target,
                                          const volatile int *abort_word, long long budget) {
    const long long t0 = clock64();
    while ((int)(*w - target) < 0) {
        if (*abort_word || clock64() - t0 > budget)
            return 0;
    }
    return 1;
}

/* Barrier `target` (an epoch) over `expect` arrivals; op is the op index for the abort word.
 * Returns 1 when the launch must stop (a wait failed here or anywhere). Every thread of the
 * block calls it; the result is uniform over the block. */
template <int BAR>
__device__ __forceinline__ int fc_mk_barrier(fc_mk_sync *s, unsigned target, unsigned expect,
                                             long long budget, int op) {
    volatile fc_mk_sync *vs = s;
    int bad = 0;
    __syncthreads();
    if (BAR == FC_MK_BAR_COUNTER) {
        if (threadIdx.x == 0) {
            __threadfence();
            if (atomicAdd(&s->arrive, 1u) == expect - 1u) {
                atomicExch(&s->arrive, 0u);
                __threadfence();
                vs->gen = target;
            } else if (!fc_mk_wait(&vs->gen, target, &vs->abort, budget)) {
                bad = 1;
            }
            __threadfence();
        }
    } else {
        if (threadIdx.x == 0) {
            __threadfence();
            vs->flag[blockIdx.x] = target;
        }
        if (blockIdx.x == 0) {
            for (unsigned t = threadIdx.x; t < expect; t += blockDim.x)
                if (!fc_mk_wait(&vs->flag[t], target, &vs->abort, budget))
                    bad = 1;
            bad = __syncthreads_or(bad);
            if (threadIdx.x == 0 && !bad) {
                __threadfence();
                vs->release = target;
            }
        } else if (threadIdx.x == 0) {
            if (!fc_mk_wait(&vs->release, target, &vs->abort, budget))
                bad = 1;
            __threadfence();
        }
    }
    if (threadIdx.x == 0 && bad)
        atomicCAS(&s->abort, 0, op + 1);
    return __syncthreads_or(bad);
}

/* ---------------------------------------------------------------------------------------
 * The interpreter
 * ------------------------------------------------------------------------------------- */

/* Run op's virtual blocks of this physical block through BODY (a statement using v). SYNC:
 * the body has __syncthreads, so every thread runs it (block size checked at record), and a
 * block barrier separates consecutive virtual blocks' use of shared memory. Otherwise only
 * the op's bd threads run it. */
#define FC_MK_VB_LOOP(SYNC, BODY)                                                          \
    for (unsigned vb = blockIdx.x; vb < nvb; vb += gridDim.x) {                            \
        const fc_vb v = fc_mk_vb(op, vb);                                                  \
        if (SYNC) {                                                                        \
            __syncthreads();                                                               \
            BODY;                                                                          \
        } else if (threadIdx.x < v.bd) {                                                   \
            BODY;                                                                          \
        }                                                                                  \
    }

/* ops: n_ops descriptors; args: the packed arguments; base: the epoch before this launch's
 * first barrier; extra: arrivals expected beyond the grid (0; the timeout red sets 1);
 * budget: clocks a wait may spin before it aborts. */
template <int BAR>
__device__ __forceinline__ void fc_mk_run(const fc_mk_op *ops, int n_ops,
                                          const unsigned char *args, fc_mk_sync *s,
                                          unsigned base, unsigned extra, long long budget) {
    unsigned epoch = base;
    for (int i = 0; i < n_ops; i++) {
        const fc_mk_op op = fc_mk_load_op(ops + i);
        const unsigned char *a = args + op.arg;
        const unsigned nvb = op.gx * op.gy * op.gz;
        switch (op.body) {
        case FC_MK_BODY_ADD: {
            const float *x = FC_MK_PTR(const float *, a, 0);
            const float *y = FC_MK_PTR(const float *, a, 8);
            float *o = FC_MK_PTR(float *, a, 16);
            const int n = fc_mk_i32(a, 24);
            FC_MK_VB_LOOP(0, fc_add_body(x, y, o, n, v));
            break;
        }
        case FC_MK_BODY_MATVEC_Q80: {
            const unsigned char *w = FC_MK_PTR(const unsigned char *, a, 0);
            const float *x = FC_MK_PTR(const float *, a, 8);
            float *o = FC_MK_PTR(float *, a, 16);
            const int rows = fc_mk_i32(a, 24), cols = fc_mk_i32(a, 28);
            const int row_stride = fc_mk_i32(a, 32);
            FC_MK_VB_LOOP(1, (fc_q80_body_vb<1, FC_KQ_SINGLE_CHUNK>(w, x, o, rows, cols,
                                                                   row_stride, 0, 1, v.x)));
            break;
        }
        default:
            if (threadIdx.x == 0)
                atomicCAS(&s->abort, 0, i + 1);
            return;
        }
        if (op.flags & FC_MK_OP_BARRIER) {
            epoch++;
            if (fc_mk_barrier<BAR>(s, epoch, gridDim.x + extra, budget, i))
                return;
        }
    }
}

#define FC_MK_ENTRY(NAME, BAR)                                                             \
    extern "C" __global__ void __launch_bounds__(FC_MK_THREADS)                            \
    NAME(const fc_mk_op *ops, int n_ops, const unsigned char *args, fc_mk_sync *s,         \
         unsigned base, unsigned extra, long long budget) {                                \
        fc_mk_run<BAR>(ops, n_ops, args, s, base, extra, budget);                          \
    }

FC_MK_ENTRY(fc_megak_run_counter, FC_MK_BAR_COUNTER)
FC_MK_ENTRY(fc_megak_run_flags, FC_MK_BAR_FLAGS)
