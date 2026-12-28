/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_udiv.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  unsigned 32-bit division by a launch-constant divisor as a multiply-high, add and
 * shift, shared by the kernels (encoder_im2col.cuh) and their launchers / host tests
 *
 * sm_37 has no integer divider: a 32-bit divide is a ~20-instruction sequence and a 64-bit one
 * a call several times that, which made the one-thread-per-element im2col integer-bound. The
 * host computes (m, s) once per divisor d (fc_udiv_init); the kernel then takes
 * q = (umulhi(n, m) + n) >> s. Exact for every d in [1, 2^31) and n in [0, 2^31)
 * (cuda/tests/test_udiv.c checks it against the C division).
 *
 * s = ceil(log2 d), m = floor(2^32 (2^s - d) / d) + 1, which fits 32 bits (2^s < 2d) and is 1
 * for a power of two. n < 2^31 keeps umulhi(n, m) + n inside 32 bits.
 */
#ifndef FC_UDIV_H
#define FC_UDIV_H

#if defined(__CUDACC__) || defined(__CUDA__)
#define FC_UDIV_FN static __host__ __device__ __forceinline__
#else
#define FC_UDIV_FN static inline
#endif

#define FC_UDIV_MAX 0x7fffffffu   /* largest divisor and dividend */

FC_UDIV_FN void fc_udiv_init(unsigned d, unsigned *m, unsigned *s)
{
    unsigned l = 0;
    while ((1ull << l) < d)
        l++;
    *s = l;
    *m = (unsigned)((((1ull << l) - d) << 32) / d + 1);
#if defined(FC_UDIV_RED) && FC_UDIV_RED == 1
    *m -= 1;   /* red: the multiplier one short */
#endif
}

FC_UDIV_FN unsigned fc_udiv(unsigned n, unsigned m, unsigned s)
{
#if defined(__CUDA_ARCH__)
    unsigned t = __umulhi(n, m);
#else
    unsigned t = (unsigned)(((unsigned long long)n * m) >> 32);
#endif
    return (t + n) >> s;
}

#endif /* FC_UDIV_H */
