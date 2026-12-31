/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_kernels.cu
 * @brief Device side of the GPU health memory tests: fill, check, moving-inversion step.
 * @status complete
 * @issues The moving-inversion step's order is per thread (ascending or descending over the words a
 *   thread owns), not one global sweep; see below.
 * @todo none
 *
 * All three are grid-stride loops over 32-bit words of one chunk. The expected word is recomputed
 * from gh_pattern.h, never read from a second copy. A mismatch appends {global word index lo, hi,
 * expected, got} to the record buffer (first `cap` kept, the count keeps going).
 *
 * Built to PTX by the Makefile (nvcc, sm_37) and embedded as gh_kernels_ptx.h, which is checked in
 * so the tool builds where there is no nvcc.
 *
 * Order: thousands of threads run at once, so a strict address-order sweep would be one thread.
 * Each word is still read, checked and inverted in place, which is what finds a cell that flips on
 * a neighbour's write.
 */

#include "gh_pattern.h"

__device__ __forceinline__ void gh_record(gh_u32 *cnt, gh_u32 *rec, gh_u32 cap, gh_u64 i,
                                          gh_u32 want, gh_u32 got)
{
    gh_u32 k = atomicAdd(cnt, 1u);
    if (k < cap) {
        rec[4 * k + 0] = (gh_u32)i;
        rec[4 * k + 1] = (gh_u32)(i >> 32);
        rec[4 * k + 2] = want;
        rec[4 * k + 3] = got;
    }
}

extern "C" __global__ void gh_fill(gh_u32 *p, gh_u64 n, gh_u32 mode, gh_u32 a, gh_u32 b,
                                   gh_u64 base)
{
    gh_u64 stride = (gh_u64)gridDim.x * blockDim.x;
    for (gh_u64 i = (gh_u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = gh_pattern(mode, a, b, base + i);
}

extern "C" __global__ void gh_check(const gh_u32 *p, gh_u64 n, gh_u32 mode, gh_u32 a, gh_u32 b,
                                    gh_u64 base, gh_u32 *cnt, gh_u32 *rec, gh_u32 cap)
{
    gh_u64 stride = (gh_u64)gridDim.x * blockDim.x;
    for (gh_u64 i = (gh_u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        gh_u32 want = gh_pattern(mode, a, b, base + i);
        gh_u32 got = p[i];
        if (got != want)
            gh_record(cnt, rec, cap, base + i, want, got);
    }
}

/* Moving-inversion step: each word must hold pattern(mode, a, b); check it, then write
 * pattern(mode, a, b ^ inv). down != 0 walks each thread's words from the top. */
extern "C" __global__ void gh_mi_step(gh_u32 *p, gh_u64 n, gh_u32 mode, gh_u32 a, gh_u32 b,
                                      gh_u32 inv, gh_u32 down, gh_u64 base, gh_u32 *cnt,
                                      gh_u32 *rec, gh_u32 cap)
{
    gh_u64 stride = (gh_u64)gridDim.x * blockDim.x;
    gh_u64 t = (gh_u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n)
        return;
    gh_u64 count = (n - 1 - t) / stride + 1;
    for (gh_u64 k = 0; k < count; k++) {
        gh_u64 i = t + (down ? count - 1 - k : k) * stride;
        gh_u32 want = gh_pattern(mode, a, b, base + i);
        gh_u32 got = p[i];
        if (got != want)
            gh_record(cnt, rec, cap, base + i, want, got);
        p[i] = gh_pattern(mode, a, b ^ inv, base + i);
    }
}
