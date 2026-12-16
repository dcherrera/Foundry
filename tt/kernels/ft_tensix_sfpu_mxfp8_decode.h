/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tensix_sfpu_mxfp8_decode.h
 * @brief The SFPU half of the MXFP8 software decode (Inkling p150 plan 0.4, spec §5.4): the native Fp8_e4m3
 *   unpack flushes e4m3 subnormals (plan 0.2), so the e4m3 bytes come in as BFP8_B DATUMS instead. Dst tile 0
 *   holds the codes (a BFP8_B tile under exponent 127: byte b reads as +-m/64, m = b & 0x7f = 8E + M), Dst tile 1
 *   the scale tile (BFP8_B, datums 1.0, the ue8m0 byte u of tile row r in that row's four exponent slots:
 *   2^(u-127) on every datum); afterwards Dst tile 0 holds e4m3(b) x 2^(u-127), the release value.
 *
 * Per 32 datums (one SFPU row), every step exact:
 *   a = |x|; y = a + 2^17 (one pure add: the ulp of 2^17 is 2^-6, so bits(y) = bits(2^17) + m);
 *   s = bits(y) << 20 (bits(2^17) << 20 wraps to 0: s = m << 20, the e4m3 exponent E in the fp32 exponent field,
 *   M in its top mantissa bits); normal (E >= 1): v = s with exponent field + 120 (2^(E-127) 1.M ->
 *   2^(E-7) 1.M); subnormal (E = 0, by the integer exponent of s): v = (s with exponent field + 121) - 2^-6
 *   = 2^-6 (1 + M/8) - 2^-6 = M 2^-9; then the sign of x, then x the scale (a power of two: exact). A zero
 *   leaves as +0 (the pure multiply adds +0), which the bf16 packer would write anyway.
 *   A special unpack of code 0x80 (+-inf or NaN, as BFP4_B's -0 code reads -inf) lands in the subnormal path at
 *   s = 0 (the low 12 bits of inf / NaN are 0) and decodes to +-0, which is its value.
 * Multiplies and adds are explicit pure SFPMADs (c = +0, or b = 1): IEEE RNE on the card (plan 1.2).
 * Red builds: FT_MXFP8_DECODE_RED_REBIAS (both rebiases + 1: every value x 2), FT_MXFP8_DECODE_RED_SUBNORMAL
 * (no subnormal path: E = 0 takes the normal formula, 2^-7 (1 + M/8)). FT_MXFP8_DECODE_RAW: no decode (the
 * unpack fact: Dst tile 0 as unpacked).
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 0.4).
 * @issues None
 * @todo None
 */
#ifndef FT_TENSIX_SFPU_MXFP8_DECODE_H
#define FT_TENSIX_SFPU_MXFP8_DECODE_H

#ifdef FT_TRISC_MATH

#include <stdint.h>

#include "ft_tensix_math_eltwise_sfpu.h"
#include "ft_tensix_sfpu.h"

#define FT_MXFP8_K_ZERO 0x00000000u
#define FT_MXFP8_K_ONE 0x3F800000u
#define FT_MXFP8_K_MAGIC 0x48000000u   /* 2^17 */
#define FT_MXFP8_K_MINUS_2M6 0xBC800000u /* -2^-6 */
#ifdef FT_MXFP8_DECODE_RED_REBIAS
#define FT_MXFP8_REBIAS_NORMAL 121u
#define FT_MXFP8_REBIAS_SUBNORMAL 122u
#define FT_MXFP8_K_MINUS_HIDDEN 0xBD000000u /* -2^-5 */
#else
#define FT_MXFP8_REBIAS_NORMAL 120u
#define FT_MXFP8_REBIAS_SUBNORMAL 121u
#define FT_MXFP8_K_MINUS_HIDDEN FT_MXFP8_K_MINUS_2M6
#endif
#define FT_MXFP8_SCALE_REGISTER 32 /* Dst tile 1 */

static FT_BH_INLINE ft_sfpu_vector ft_mxfp8_k(uint32_t bits)
{
    return ft_sfpu_uint_constant(bits);
}

/** One face: 8 SFPU rows of codes x scales -> values. */
static FT_BH_INLINE void ft_sfpu_mxfp8_decode_face(void)
{
    int row;

#pragma GCC unroll 0
    for (row = 0; row < 8; row++) {
#ifndef FT_MXFP8_DECODE_RAW
        const ft_sfpu_vector x = FT_SFPU_DST_LOAD_FLOAT(0);
        const ft_sfpu_vector a = FT_SFPU_SET_SIGN_IMMEDIATE(x, 0);
        const ft_sfpu_vector y = __builtin_rvtt_sfpmad(a, ft_mxfp8_k(FT_MXFP8_K_ONE), ft_mxfp8_k(FT_MXFP8_K_MAGIC), 0);
        const ft_sfpu_vector s = __builtin_rvtt_sfpshft_i(FT_SFPU_INSTRUCTION_BUFFER, y, 20u, 0, 0, FT_SFPU_SHIFT_LOGICAL);
        ft_sfpu_vector v = FT_SFPU_ADD_EXPONENT(s, FT_MXFP8_REBIAS_NORMAL);

#ifndef FT_MXFP8_DECODE_RED_SUBNORMAL
        FT_SFPU_IF(FT_SFPU_COMPARE_INT_IMMEDIATE(ft_sfpu_extract_exponent_biased(s), FT_SFPU_COMPARE_LT, 1))
        {
            const ft_sfpu_vector h = FT_SFPU_ADD_EXPONENT(s, FT_MXFP8_REBIAS_SUBNORMAL);

            FT_SFPU_ASSIGN(v, __builtin_rvtt_sfpmad(h, ft_mxfp8_k(FT_MXFP8_K_ONE), ft_mxfp8_k(FT_MXFP8_K_MINUS_HIDDEN),
                                                    0));
        }
        FT_SFPU_ENDIF
#endif
        v = ft_sfpu_copy_sign(v, x);
        FT_SFPU_DST_STORE_FLOAT(0, __builtin_rvtt_sfpmad(v, FT_SFPU_DST_LOAD_FLOAT(FT_MXFP8_SCALE_REGISTER),
                                                         ft_mxfp8_k(FT_MXFP8_K_ZERO), 0));
#endif
        ft_sfpu_dst_advance(1);
    }
}

static FT_BH_INLINE void ft_tensix_math_mxfp8_decode_tile_init(void)
{
    ft_tensix_math_sfpu_generic_init();
}

/** Dst tile 0 (codes) x Dst tile 1 (scales) -> Dst tile 0 (values). */
static FT_BH_INLINE void ft_tensix_math_mxfp8_decode_tile(void)
{
    ft_tensix_math_sfpu_start(0);
    FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_RC(ft_sfpu_mxfp8_decode_face());
    ft_tensix_math_sfpu_done();
}

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_MXFP8_DECODE_H */
