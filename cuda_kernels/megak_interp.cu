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
 * The host records a chain of launches (cuda/fc_megak.c) into an op table of records: body
 * id, grid, block threads, dynamic shared bytes and the packed arguments. One launch of this kernel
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

/* ---------------------------------------------------------------------------------------
 * The kernel files, as device functions (megak_prelude.cuh). The expert kernels are the
 * half-scale Q8_0 layout's (the moe_q80h module's); the other moe_expert_group kernels do
 * not depend on the layout.
 * ------------------------------------------------------------------------------------- */

#include "megak_prelude.cuh"
#include "elementwise.cu"
#include "normalization.cu"
#include "rope.cu"
#include "matvec_kquants.cu"
#include "matvec_q3k.cu"
#include "ssm_gated_delta.cu"
#include "hyper_conn.cu"
#include "moe_routing.cu"
#define FC_Q80_SB_HALF 1
#include "moe_expert_group.cu"
#include "qsa_decode.cu"
#include "attention.cu"
#include "fused_layer.cu"
#include "ple_engram.cu"
#undef blockIdx
#undef gridDim
#undef blockDim
#undef __syncthreads
#undef __ldg
#undef __restrict__
#pragma pop_macro("__launch_bounds__")
#pragma pop_macro("__global__")

/* ---------------------------------------------------------------------------------------
 * Op records. The table is read-only for the whole launch. Record i + 1 is fetched into
 * shared memory while op i runs and waits at its barrier, so an op starts with no dependent
 * global load; its header and arguments are read from shared.
 * ------------------------------------------------------------------------------------- */

#define FC_MK_REC_VECS (FC_MK_REC_MAX / 16)

/* Threads 0 .. size/16 - 1 copy the record at rec (size bytes) into dst. */
__device__ __forceinline__ void fc_mk_fetch(uint4 *dst, const unsigned char *rec, unsigned size) {
    if (threadIdx.x < size / 16)
        dst[threadIdx.x] = __ldg((const uint4 *)rec + threadIdx.x);
}

/* Argument at byte offset off of a record's packed arguments (in shared memory). */
template <typename T>
__device__ __forceinline__ T fc_mk_arg(const unsigned char *a, unsigned off) {
    return *(const T *)(a + off);
}
/* Offset of the parameter after one of type A at offset o, when it has type B
 * (cuLaunchKernel's layout: each parameter at its natural alignment). */
template <typename A, typename B>
__host__ __device__ constexpr unsigned fc_mk_next(unsigned o) {
    return (o + (unsigned)sizeof(A) + (unsigned)alignof(B) - 1u) & ~((unsigned)alignof(B) - 1u);
}

/* A recorded device-to-device copy (cuMemcpyDtoDAsync on the recording stream): n bytes,
 * 16 at a time when both ends and n allow it, grid-strided over the op's virtual blocks.
 * FC_MK_REG(megak_interp:fc_mk_copy, NOSYNC, const unsigned char *src, unsigned char *dst,
 *           unsigned long long n) */
__device__ __forceinline__ void fc_mk_copy(const unsigned char *src, unsigned char *dst,
                                           unsigned long long n) {
    const unsigned long long t = (unsigned long long)fc_mk_bi[threadIdx.x].x * fc_mk_bdm.x +
                                 threadIdx.x;
    const unsigned long long step = (unsigned long long)fc_mk_gd.x * fc_mk_bdm.x;
    if ((((unsigned long long)src | (unsigned long long)dst | n) & 15) == 0) {
        const uint4 *s = (const uint4 *)src;
        uint4 *d = (uint4 *)dst;
        for (unsigned long long i = t; i < n / 16; i += step)
            d[i] = s[i];
    } else {
        for (unsigned long long i = t; i < n; i += step)
            dst[i] = src[i];
    }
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

/* Run the op's virtual blocks of this physical block through CALL (a kernel compiled by
 * megak_prelude.cuh, which reads its block coordinates from fc_mk_bi). Only the op's first
 * bd threads run it. SYNC: the kernel has __syncthreads, so a block barrier separates
 * consecutive virtual blocks' use of shared memory. */
#define FC_MK_VB_LOOP(SYNC, CALL)                                                          \
    for (unsigned fc_mk_v = blockIdx.x; fc_mk_v < fc_mk_nvb; fc_mk_v += gridDim.x) {       \
        const unsigned fc_mk_gx = fc_mk_o.gx, fc_mk_gy = fc_mk_o.gy;                       \
        fc_mk_bi[threadIdx.x] = make_uint3(fc_mk_v % fc_mk_gx, (fc_mk_v / fc_mk_gx) % fc_mk_gy, \
                                           fc_mk_v / (fc_mk_gx * fc_mk_gy));              \
        if (SYNC)                                                                          \
            __syncthreads();                                                               \
        if (threadIdx.x < fc_mk_o.bd)                                                      \
            CALL;                                                                          \
    }

/* tab: n_ops records (the first rec0 bytes long); base: the epoch before this launch's first
 * barrier, or FC_MK_BASE_DEVICE: the last released epoch in s (gen / release), read by every
 * block at entry (no barrier can release before every block has arrived, so all read the same);
 * extra: arrivals expected beyond the grid (0; the timeout red sets 1); budget: clocks a wait may
 * spin before it aborts. */
template <int BAR>
__device__ __forceinline__ void fc_mk_run(const unsigned char *tab, int n_ops, unsigned rec0,
                                          fc_mk_sync *s, unsigned base, unsigned extra,
                                          long long budget) {
    __shared__ uint4 rec[2][FC_MK_REC_VECS];
    __shared__ unsigned fc_mk_base;
    if (threadIdx.x == 0) {
        fc_mk_abort_ptr = &s->abort;
        const volatile fc_mk_sync *vs = s;
        fc_mk_base = base != FC_MK_BASE_DEVICE ? base
                     : BAR == FC_MK_BAR_COUNTER ? vs->gen : vs->release;
    }
    fc_mk_fetch(rec[0], tab, rec0);
    __syncthreads();
    unsigned epoch = fc_mk_base;
    for (int i = 0; i < n_ops; i++) {
        const fc_mk_op fc_mk_o = *(const fc_mk_op *)rec[i & 1];
        const unsigned char *fc_mk_a = (const unsigned char *)rec[i & 1] + sizeof(fc_mk_op);
        const unsigned fc_mk_nvb = fc_mk_o.gx * fc_mk_o.gy * fc_mk_o.gz;
        if (threadIdx.x == 0) {
            fc_mk_gd = make_uint3(fc_mk_o.gx, fc_mk_o.gy, fc_mk_o.gz);
            fc_mk_bdm = make_uint3(fc_mk_o.bd, 1u, 1u);
            fc_mk_opi = i;
        }
        /* fetch the largest record size: the host pads the table so this stays inside it */
        tab += fc_mk_o.size;
        if (i + 1 < n_ops)
            fc_mk_fetch(rec[(i + 1) & 1], tab, FC_MK_REC_MAX);
        __syncthreads();
        switch (fc_mk_o.body) {
#include "megak_cases.cuh"
        default:
            if (threadIdx.x == 0)
                atomicCAS(&s->abort, 0, i + 1);
            return;
        }
        if (fc_mk_o.flags & FC_MK_OP_BARRIER) {
            epoch++;
            if (fc_mk_barrier<BAR>(s, epoch, gridDim.x + extra, budget, i))
                return;
        } else {
            __syncthreads();   /* record i + 1 staged; record i's slot free for i + 2 */
        }
    }
}


/* Resident blocks per SM the register budget is set for (ptxas caps registers at
 * 128K / (256 x this)): 5 = 102 registers, grid 65. */
#ifndef FC_MK_MIN_BLOCKS
#define FC_MK_MIN_BLOCKS 5
#endif

#define FC_MK_ENTRY(NAME, BAR)                                                             \
    extern "C" __global__ void __launch_bounds__(FC_MK_THREADS, FC_MK_MIN_BLOCKS)           \
    NAME(const unsigned char *tab, int n_ops, unsigned rec0, fc_mk_sync *s, unsigned base,  \
         unsigned extra, long long budget) {                                               \
        fc_mk_run<BAR>(tab, n_ops, rec0, s, base, extra, budget);                          \
    }

FC_MK_ENTRY(fc_megak_run_counter, FC_MK_BAR_COUNTER)
FC_MK_ENTRY(fc_megak_run_flags, FC_MK_BAR_FLAGS)
