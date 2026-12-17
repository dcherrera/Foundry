/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   megak_prelude.cuh
 * @brief  Compiles the kernel files as device functions for the decode megakernel.
 * @status None
 * @issues None
 * @todo   None
 *
 * megak_interp.cu includes this, then the kernel files, then megak_postlude.cuh. In between:
 *   - __global__ means an inline device function, so each kernel is called by the
 *     interpreter with its own arguments (same source, same thread layout);
 *   - blockIdx, gridDim and blockDim read the virtual block the interpreter is running
 *     (per-thread slots in shared memory) instead of the hardware registers, and blockDim.x
 *     is the op's launched block size;
 *   - __syncthreads() synchronises the op's threads: the whole block when the op was
 *     launched with FC_MK_THREADS threads, else a named barrier over its first bd threads
 *     (the rest skip the op);
 *   - __ldg and const __restrict__ give plain loads. The read-only cache is not coherent
 *     with stores inside one launch, and a persistent kernel reads buffers that earlier ops
 *     of the same launch wrote. (FC_MK_KEEP_LDG keeps them: the stale-read red only.)
 * Nothing here is seen by the launched modules: their PTX is unchanged.
 */
#ifndef FC_MEGAK_PRELUDE_CUH
#define FC_MEGAK_PRELUDE_CUH

/* Headers the kernel files include, first, so they compile outside the macros below. */
#include <cuda_fp16.h>
#include <stdint.h>

#define FC_MK_BODIES_ONLY 1
#include "megak_abi.h"

/* The op's virtual block, per thread, and its grid and block size (megak_interp.cu sets
 * them before every virtual block / op). */
__shared__ uint3 fc_mk_bi[FC_MK_THREADS];
__shared__ uint3 fc_mk_gd;
__shared__ uint3 fc_mk_bdm;

/* The pool FC_MK_SHARED arrays live in (megak_shared.cuh): the largest one body uses. */
#define FC_MK_POOL_BYTES 8192
__shared__ __align__(16) unsigned char fc_mk_pool[FC_MK_POOL_BYTES];

/* Synchronise the op's bd threads. bd is a multiple of 32 (the host refuses other sizes
 * for a SYNC body). */
__device__ __forceinline__ void fc_mk_bsync() {
    const unsigned bd = fc_mk_bdm.x;
    if (bd == FC_MK_THREADS)
        (__syncthreads)();
    else
        asm volatile("bar.sync 1, %0;" ::"r"(bd) : "memory");
}

/* The running op and the launch's abort word (megak_interp.cu sets both), for bodies that
 * bound a wait: fc_xchg_2d's peer wait sets the abort word and stops waiting instead of
 * trapping (a trap kills the context and every session on it). */
__shared__ int fc_mk_opi;
__shared__ int *fc_mk_abort_ptr;
#define FC_XCHG_TIMEOUT()                              \
    {                                                  \
        atomicCAS(fc_mk_abort_ptr, 0, 1 + fc_mk_opi); \
        break;                                         \
    }

#pragma push_macro("__global__")
#pragma push_macro("__launch_bounds__")
#undef __global__
#undef __launch_bounds__
#define __global__ __device__ __forceinline__
#define __launch_bounds__(...)
#define blockIdx (fc_mk_bi[threadIdx.x])
#define gridDim (fc_mk_gd)
#define blockDim (fc_mk_bdm)
#define __syncthreads() fc_mk_bsync()
#ifndef FC_MK_KEEP_LDG
#define __ldg(p) (*(p))
#define __restrict__
#endif

#endif /* FC_MEGAK_PRELUDE_CUH */
