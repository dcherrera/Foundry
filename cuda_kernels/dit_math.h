/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_math.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  deterministic SiLU and f16 -> f32 for the diffusion-transformer kernels
 * (dit_ops.cu) and their C references (cuda/fc_dit_ref.c)
 *
 * Built on encoder_math.h (its exp, tanh and IEEE-op macros), for the same reason: the CUDA
 * math library and libm differ, so a kernel that calls expf cannot be bit-exact against a C
 * reference. The host build needs -fno-fast-math -ffp-contract=off.
 *
 *   fc_dm_silu(x)         x / (1 + exp(-x)) in double, rounded once to float.
 *   fc_dm_half_to_float   IEEE binary16 -> binary32 with integer ops (exact, subnormals kept).
 * SiLU accuracy against libm (cuda/tests/test_dit_ref.c): at most 1 float ulp from libm's
 * double result rounded to float.
 */
#ifndef FC_DIT_MATH_H
#define FC_DIT_MATH_H

#include "encoder_math.h"

FC_EM_FN float fc_dm_silu(float xf)
{
    double x = (double)xf;
    return (float)FC_EM_DDIV(x, FC_EM_DADD(1.0, fc_em_exp(-x)));
}

/* Integer-only binary16 -> binary32 (the same bits as cvt.f32.f16). */
FC_EM_FN float fc_dm_half_to_float(unsigned short h)
{
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    int e = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FFu;
    unsigned int bits;
    if (e == 0) {
        if (mant == 0) {
            bits = sign;
        } else {   /* subnormal: normalise into binary32 */
            while (!(mant & 0x400u)) {
                mant <<= 1;
                e--;
            }
            e++;
            mant &= ~0x400u;
            bits = sign | ((unsigned int)(e + 127 - 15) << 23) | (mant << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((unsigned int)(e + 127 - 15) << 23) | (mant << 13);
    }
#if defined(__CUDACC__) || defined(__CUDA__)
    return __uint_as_float(bits);
#else
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
#endif
}

#endif /* FC_DIT_MATH_H */
