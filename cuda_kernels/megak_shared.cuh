/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   megak_shared.cuh
 * @brief  FC_MK_SHARED: a kernel's large static shared array, pooled in the megakernel.
 * @status None
 * @issues None
 * @todo   None
 *
 * FC_MK_SHARED(T, name, n, off) declares `T name[n]` in shared memory. A launched kernel gets
 * the static array it always had (its PTX is unchanged). In the decode megakernel every body
 * is inlined into one function, where separate static arrays add up and cut occupancy; there
 * the array is bytes [off, off + n * sizeof(T)) of one pool all bodies share (one body runs
 * at a time in a block, and a block barrier separates two bodies' use of it).
 */
#ifndef FC_MEGAK_SHARED_CUH
#define FC_MEGAK_SHARED_CUH

#ifdef FC_MK_BODIES_ONLY
#define FC_MK_SHARED(T, name, n, off)                                                      \
    static_assert((off) % 16 == 0 && (off) + (n) * sizeof(T) <= FC_MK_POOL_BYTES,          \
                  "FC_MK_SHARED outside the megakernel's pool");                           \
    T *const name = (T *)(fc_mk_pool + (off))
#else
#define FC_MK_SHARED(T, name, n, off) __shared__ T name[n]
#endif

#endif /* FC_MEGAK_SHARED_CUH */
