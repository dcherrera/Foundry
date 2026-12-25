/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   encoder_math.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  deterministic exp, erf, erfc, GELU(erf) and tanh, shared by the audio encoder
 * kernels (audio_encoder.cu), the DiT kernels (dit_ops.cu) and their C references
 * (cuda/fc_encoder_ref.c, cuda/fc_dit_ref.c)
 *
 * Library expf/erff differ between the CUDA math library and libm, so a kernel that calls
 * them cannot be bit-exact against a C reference. These functions use only IEEE add, mul,
 * fma, div and floor in a fixed order: the device build spells each operation with a
 * round-to-nearest intrinsic (no contraction), and the host build must be compiled with
 * -fno-fast-math -ffp-contract=off (cuda/fc_encoder_ref.c refuses a fast-math build). Both
 * sides then give the same bits.
 *
 * Math is double (the K80 runs fp64 at a third of fp32); each float result is rounded once.
 *   fc_em_exp(x)    double exp: x = k ln2 + r, |r| <= ln2/2, Taylor to r^13, times 2^k.
 *   fc_em_erf(z)    |z| < 2: Maclaurin series, 40 terms; else 1 - erfc(z).
 *   fc_em_erfc(z)   z >= 2: continued fraction (FC_EM_ERFC_DEPTH levels) times exp(-z^2).
 *   fc_em_gelu_erf(x)  0.5 x (1 + erf(x / sqrt 2)), through erfc for x/sqrt 2 <= -2 so the
 *                      tail keeps its relative precision.
 *   fc_em_tanh(x)   double tanh: expm1 series (FC_EM_EXPM1_TERMS terms) below |x| = 0.5,
 *                   exp above.
 * Accuracy against libm double (cuda/tests/test_encoder_math.c): exp, erf and tanh within a few
 * double ulps; gelu and tanhf round to the nearest float or one float ulp from it.
 */
#ifndef FC_ENCODER_MATH_H
#define FC_ENCODER_MATH_H

#if defined(__CUDACC__) || defined(__CUDA__)
#define FC_EM_FN static __device__ __forceinline__
#define FC_EM_DADD(a, b) __dadd_rn((a), (b))
#define FC_EM_DSUB(a, b) __dsub_rn((a), (b))
#define FC_EM_DMUL(a, b) __dmul_rn((a), (b))
#define FC_EM_DDIV(a, b) __ddiv_rn((a), (b))
#define FC_EM_DFMA(a, b, c) __fma_rn((a), (b), (c))
#define FC_EM_DFLOOR(a) floor(a)
#define FC_EM_BITS_TO_DOUBLE(u) __longlong_as_double((long long)(u))
#else
#include <math.h>
#include <stdint.h>
#include <string.h>
#define FC_EM_FN static inline
#define FC_EM_DADD(a, b) ((a) + (b))
#define FC_EM_DSUB(a, b) ((a) - (b))
#define FC_EM_DMUL(a, b) ((a) * (b))
#define FC_EM_DDIV(a, b) ((a) / (b))
#define FC_EM_DFMA(a, b, c) fma((a), (b), (c))
#define FC_EM_DFLOOR(a) floor(a)
static inline double fc_em_bits_to_double(uint64_t u) { double d; memcpy(&d, &u, sizeof d); return d; }
#define FC_EM_BITS_TO_DOUBLE(u) fc_em_bits_to_double((uint64_t)(u))
#endif

#define FC_EM_LOG2E 1.4426950408889634074
#define FC_EM_LN2_HI 6.93147180369123816490e-01   /* ln 2 high bits (exact times small k) */
#define FC_EM_LN2_LO 1.90821492927058770002e-10   /* ln 2 - FC_EM_LN2_HI */
#define FC_EM_TWO_OVER_SQRT_PI 1.1283791670955125739
#define FC_EM_INV_SQRT_PI 0.56418958354775628695
#define FC_EM_SQRT1_2 0.70710678118654752440
#ifndef FC_EM_ERF_TERMS
#define FC_EM_ERF_TERMS 40
#endif
#ifndef FC_EM_ERFC_DEPTH
#define FC_EM_ERFC_DEPTH 60
#endif
#ifndef FC_EM_EXPM1_TERMS
#define FC_EM_EXPM1_TERMS 20
#endif

/* 2^k as a double for -1022 <= k <= 1023. */
FC_EM_FN double fc_em_pow2i(int k)
{
    return FC_EM_BITS_TO_DOUBLE((unsigned long long)(k + 1023) << 52);
}

/* exp(x) in double: 0 below -745, +inf above 709.78. */
FC_EM_FN double fc_em_exp(double x)
{
    if (x < -745.0)
        return 0.0;
    if (x > 709.78)
        return FC_EM_DMUL(fc_em_pow2i(1023), 2.0);
    double kd = FC_EM_DFLOOR(FC_EM_DFMA(x, FC_EM_LOG2E, 0.5));
    double r = FC_EM_DFMA(-kd, FC_EM_LN2_HI, x);
    r = FC_EM_DFMA(-kd, FC_EM_LN2_LO, r);
    /* Horner over 1/n!, n = 13 .. 0 */
    double p = 1.0 / 6227020800.0;
    p = FC_EM_DFMA(p, r, 1.0 / 479001600.0);
    p = FC_EM_DFMA(p, r, 1.0 / 39916800.0);
    p = FC_EM_DFMA(p, r, 1.0 / 3628800.0);
    p = FC_EM_DFMA(p, r, 1.0 / 362880.0);
    p = FC_EM_DFMA(p, r, 1.0 / 40320.0);
    p = FC_EM_DFMA(p, r, 1.0 / 5040.0);
    p = FC_EM_DFMA(p, r, 1.0 / 720.0);
    p = FC_EM_DFMA(p, r, 1.0 / 120.0);
    p = FC_EM_DFMA(p, r, 1.0 / 24.0);
    p = FC_EM_DFMA(p, r, 1.0 / 6.0);
    p = FC_EM_DFMA(p, r, 0.5);
    p = FC_EM_DFMA(p, r, 1.0);
    p = FC_EM_DFMA(p, r, 1.0);
    int k = (int)kd;
    if (k < -1020)   /* subnormal result: two exact-or-once-rounded scalings */
        return FC_EM_DMUL(FC_EM_DMUL(p, fc_em_pow2i(k + 1000)), fc_em_pow2i(-1000));
    return FC_EM_DMUL(p, fc_em_pow2i(k));
}

/* erf(z) for |z| < 2: (2/sqrt pi) sum_n (-z^2)^n z / (n! (2n+1)), fixed term count. */
FC_EM_FN double fc_em_erf_series(double z)
{
    double z2 = FC_EM_DMUL(z, z);
    double term = z;   /* z (-z^2)^n / n! */
    double sum = z;
    for (int n = 1; n < FC_EM_ERF_TERMS; n++) {
        term = FC_EM_DDIV(FC_EM_DMUL(term, -z2), (double)n);
        sum = FC_EM_DADD(sum, FC_EM_DDIV(term, (double)(2 * n + 1)));
    }
    return FC_EM_DMUL(sum, FC_EM_TWO_OVER_SQRT_PI);
}

/* erfc(z) for z >= 2: exp(-z^2)/sqrt(pi) / (z + (1/2)/(z + 1/(z + (3/2)/(z + ...)))). */
FC_EM_FN double fc_em_erfc_cf(double z)
{
    double f = z;
    for (int k = FC_EM_ERFC_DEPTH; k >= 1; k--)
        f = FC_EM_DADD(z, FC_EM_DDIV(0.5 * (double)k, f));
    double e = fc_em_exp(-FC_EM_DMUL(z, z));
    return FC_EM_DDIV(FC_EM_DMUL(e, FC_EM_INV_SQRT_PI), f);
}

FC_EM_FN double fc_em_erfc(double z)
{
    if (z >= 2.0)
        return fc_em_erfc_cf(z);
    if (z <= -2.0)
        return FC_EM_DSUB(2.0, fc_em_erfc_cf(-z));
    return FC_EM_DSUB(1.0, fc_em_erf_series(z));
}

FC_EM_FN double fc_em_erf(double z)
{
    if (z >= 2.0)
        return FC_EM_DSUB(1.0, fc_em_erfc_cf(z));
    if (z <= -2.0)
        return FC_EM_DSUB(fc_em_erfc_cf(-z), 1.0);
    return fc_em_erf_series(z);
}

/* GELU with the exact (erf) form, rounded once to float. */
FC_EM_FN float fc_em_gelu_erf(float xf)
{
    double x = (double)xf;
    double u = FC_EM_DMUL(x, FC_EM_SQRT1_2);
    double half_x = FC_EM_DMUL(x, 0.5);
    if (u <= -2.0)
        return (float)FC_EM_DMUL(half_x, fc_em_erfc_cf(-u));
    return (float)FC_EM_DMUL(half_x, FC_EM_DADD(1.0, fc_em_erf(u)));
}

/* exp of a float, rounded once to float (softmax weights). */
FC_EM_FN float fc_em_expf(float x)
{
    return (float)fc_em_exp((double)x);
}

/* expm1(y) for |y| <= 1: Horner over 1/n!, n = FC_EM_EXPM1_TERMS .. 1 (constants folded by
 * the compiler, IEEE on both sides; the loop unrolls to immediates on the device). */
FC_EM_FN double fc_em_expm1_small(double y)
{
    const double inv_fact[21] = {
        1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0,
        1.0 / 40320.0, 1.0 / 362880.0, 1.0 / 3628800.0, 1.0 / 39916800.0, 1.0 / 479001600.0,
        1.0 / 6227020800.0, 1.0 / 87178291200.0, 1.0 / 1307674368000.0,
        1.0 / 20922789888000.0, 1.0 / 355687428096000.0, 1.0 / 6402373705728000.0,
        1.0 / 121645100408832000.0, 1.0 / 2432902008176640000.0,
    };
    double p = inv_fact[FC_EM_EXPM1_TERMS];
#if defined(__CUDACC__) || defined(__CUDA__)
#pragma unroll
#endif
    for (int n = FC_EM_EXPM1_TERMS - 1; n >= 1; n--)
        p = FC_EM_DFMA(p, y, inv_fact[n]);
    return FC_EM_DMUL(p, y);
}

/* tanh in double: |x| < 0.5 through e / (e + 2), e = expm1(2|x|) (no cancellation near 0);
 * else (1 - e) / (1 + e), e = exp(-2|x|); |x| >= 20 is +-1 (tanh(20) rounds to 1). */
FC_EM_FN double fc_em_tanh(double x)
{
    double ax = x < 0.0 ? -x : x;
    double r;
    if (ax >= 20.0) {
        r = 1.0;
    } else if (ax < 0.5) {
        double e = fc_em_expm1_small(FC_EM_DMUL(2.0, ax));
        r = FC_EM_DDIV(e, FC_EM_DADD(e, 2.0));
    } else {
        double e = fc_em_exp(FC_EM_DMUL(-2.0, ax));
        r = FC_EM_DDIV(FC_EM_DSUB(1.0, e), FC_EM_DADD(1.0, e));
    }
    return x < 0.0 ? -r : r;
}

/* tanh of a float, rounded once to float (DiT gates). */
FC_EM_FN float fc_em_tanhf(float x)
{
    return (float)fc_em_tanh((double)x);
}

#endif /* FC_ENCODER_MATH_H */
