/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tensix_sfpu_inkling_swiglu.h
 * @brief The SFPU half of the NVFP4 gate/up EPILOGUE (Inkling p150 plan 1.2, resident_matmul_moe_protocol.h
 *   "NVFP4 gate/up EPILOGUE"): Dst tile 2j holds the fp32 gate g, tile 2j + 1 the fp32 up u of one column
 *   pair; afterwards tile 2j holds, in fp32,
 *       act = 4 tanh(g'/4) * sigmoid(g') * 25 tanh(u'/25),   g' = T g, u' = T u
 *   (Pantheon inkling2_forward.c moe(): situ_beta 4, situ_linear 25, sigmoid on the raw gate).
 *
 * HOST-MODELABLE (David 12-16, spec §12): every arithmetic step is a PURE multiply (SFPMAD with c = +0) or a PURE
 * add (SFPMAD with b = 1), each written as its own explicit SFPMAD, so no compiler fusion applies. Measured on the
 * card (j-20261216-6562, probe kinds): the load, a pure multiply and a pure add are IEEE fp32 round-to-nearest-even
 * bit for bit, but an SFPMAD with both a product and an addend is NOT IEEE-fused (14,893 of 16,384 match fmaf, 12,392
 * two roundings), so "a * b + c" below is always the two instructions. The rest is exact bit work (sign, exponent
 * field, integer subtract, compare, select).
 * No SFPARECIP: the reciprocal seed is the integer trick 0x7EF311C7 - x, then four Newton steps. The host
 * mirror, op for op, is tests/ft_tt_inkling_swiglu_model.h; the card gate is bit-for-bit against it on the
 * card's own fp32 sums, with SFPMAD's rounding measured on the card first (FT_TT_NVFP4_PROBE_MAD).
 *
 * The steps (M = SFPMAD):
 *   exp(a):  a clamped to [-80, 80]; t = M(a, log2e, 1.5*2^23) (round to an integer j); i = bits(t) - bits(1.5*2^23);
 *            j = M(t, 1, -1.5*2^23); f = M(j, -ln2_hi, a); f = M(j, -ln2_lo, f); p = Horner degree 6 in f (M);
 *            result = p with exponent field + i.
 *   1 / x (x >= 1): r = 0x7EF311C7 - bits(x); 4 x { e = M(-x, r, 2); r = M(r, e, 0) }.
 *   c tanh(x / c): y = M(x, 1/c, 0); |y| < 1/4: odd Taylor to y^9, c * (y * p); else M(1 / (exp(2y) + 1), -2c, c).
 *   sigmoid(g) = 1 / (exp(-g) + 1).   act = M(M(a, s, 0), b, 0).
 *
 * Needs the SFPU addrmods (generic init) first; no constant registers.
 *
 * @status New 2026-12-16 (plan 1.2); host-modelable 2026-12-16.
 * @issues None
 * @todo None
 */
#ifndef FT_TENSIX_SFPU_INKLING_SWIGLU_H
#define FT_TENSIX_SFPU_INKLING_SWIGLU_H

#ifdef FT_TRISC_MATH

#include <stdint.h>

#include "ft_tensix_math_eltwise_sfpu.h"
#include "ft_tensix_sfpu.h"
#include "ft_tt_inkling_swiglu_constants.h"

static FT_BH_INLINE ft_sfpu_vector ft_inksw_k(uint32_t bits)
{
    return ft_sfpu_uint_constant(bits);
}

/** a * b + c as a pure multiply, then a pure add (two SFPMADs, each IEEE RNE on the card). */
static FT_BH_INLINE ft_sfpu_vector ft_inksw_mad(ft_sfpu_vector a, ft_sfpu_vector b, ft_sfpu_vector c)
{
    const ft_sfpu_vector product = __builtin_rvtt_sfpmad(a, b, ft_inksw_k(0u), 0);

    return __builtin_rvtt_sfpmad(product, ft_inksw_k(FT_INKSW_K_ONE), c, 0);
}

/** a + c, one SFPMAD with b = 1. */
static FT_BH_INLINE ft_sfpu_vector ft_inksw_add(ft_sfpu_vector a, ft_sfpu_vector c)
{
    return __builtin_rvtt_sfpmad(a, ft_inksw_k(FT_INKSW_K_ONE), c, 0);
}

/** a * b, one SFPMAD with c = +0. */
static FT_BH_INLINE ft_sfpu_vector ft_inksw_mul(ft_sfpu_vector a, ft_sfpu_vector b)
{
    return __builtin_rvtt_sfpmad(a, b, ft_inksw_k(0u), 0);
}

/** x clamped to [-80, 80]: exp stays normal both ways. */
static FT_BH_INLINE ft_sfpu_vector ft_inksw_clamp(ft_sfpu_vector x)
{
    ft_sfpu_vector negated = ft_sfpu_float_neg(x);

    FT_SFPU_IF(FT_SFPU_COMPARE_FLOAT_IMMEDIATE(x, FT_SFPU_COMPARE_LT, -FT_INKSW_EXP_LIMIT))
    {
        FT_SFPU_ASSIGN(x, ft_inksw_k(FT_INKSW_K_EXP_LIMIT | 0x80000000u));
    }
    FT_SFPU_ENDIF
    FT_SFPU_IF(FT_SFPU_COMPARE_FLOAT_IMMEDIATE(negated, FT_SFPU_COMPARE_LT, -FT_INKSW_EXP_LIMIT))
    {
        FT_SFPU_ASSIGN(x, ft_inksw_k(FT_INKSW_K_EXP_LIMIT));
    }
    FT_SFPU_ENDIF
    return x;
}

static FT_BH_INLINE ft_sfpu_vector ft_inksw_exp(ft_sfpu_vector a)
{
    ft_sfpu_vector x = ft_inksw_clamp(a);
    ft_sfpu_vector t = ft_inksw_mad(x, ft_inksw_k(FT_INKSW_K_LOG2E), ft_inksw_k(FT_INKSW_K_MAGIC));
    ft_sfpu_vector i = ft_sfpu_int_sub(t, ft_inksw_k(FT_INKSW_K_MAGIC));
    ft_sfpu_vector j = ft_inksw_add(t, ft_inksw_k(FT_INKSW_K_MAGIC | 0x80000000u));
    ft_sfpu_vector f = ft_inksw_mad(j, ft_inksw_k(FT_INKSW_K_LN2_HI | 0x80000000u), x);
    ft_sfpu_vector p;

    FT_SFPU_ASSIGN(f, ft_inksw_mad(j, ft_inksw_k(FT_INKSW_K_LN2_LO | 0x80000000u), f));
    p = ft_inksw_mad(ft_inksw_k(FT_INKSW_K_EXP_C6), f, ft_inksw_k(FT_INKSW_K_EXP_C5));
    FT_SFPU_ASSIGN(p, ft_inksw_mad(p, f, ft_inksw_k(FT_INKSW_K_EXP_C4)));
    FT_SFPU_ASSIGN(p, ft_inksw_mad(p, f, ft_inksw_k(FT_INKSW_K_EXP_C3)));
    FT_SFPU_ASSIGN(p, ft_inksw_mad(p, f, ft_inksw_k(FT_INKSW_K_EXP_C2)));
    FT_SFPU_ASSIGN(p, ft_inksw_mad(p, f, ft_inksw_k(FT_INKSW_K_ONE)));
    FT_SFPU_ASSIGN(p, ft_inksw_mad(p, f, ft_inksw_k(FT_INKSW_K_ONE)));
    return ft_sfpu_set_exponent(p, ft_sfpu_int_add(ft_sfpu_extract_exponent_biased(p), i));
}

/** 1 / x for x >= 1 (every caller passes exp() + 1). */
static FT_BH_INLINE ft_sfpu_vector ft_inksw_reciprocal(ft_sfpu_vector x)
{
    const ft_sfpu_vector two = ft_inksw_k(FT_INKSW_K_TWO);
    const ft_sfpu_vector negated = ft_sfpu_float_neg(x);
    ft_sfpu_vector r = ft_sfpu_int_sub(ft_inksw_k(FT_INKSW_K_RECIP_SEED), x);
    int step;

#pragma GCC unroll 4
    for (step = 0; step < 4; step++) {
        ft_sfpu_vector e = ft_inksw_mad(negated, r, two);

        FT_SFPU_ASSIGN(r, ft_inksw_mul(r, e));
    }
    return r;
}

/** c * tanh(x / c), constants as bits: inverse_cap = 1 / c, cap = c, minus_two_cap = -2c. */
static FT_BH_INLINE ft_sfpu_vector ft_inksw_capped_tanh(ft_sfpu_vector x, uint32_t inverse_cap, uint32_t cap,
                                                        uint32_t minus_two_cap)
{
    const ft_sfpu_vector one = ft_inksw_k(FT_INKSW_K_ONE);
    ft_sfpu_vector y = ft_inksw_mul(x, ft_inksw_k(inverse_cap));
    ft_sfpu_vector e = ft_inksw_exp(ft_inksw_mul(y, ft_inksw_k(FT_INKSW_K_TWO)));
    ft_sfpu_vector r = ft_inksw_reciprocal(ft_inksw_add(e, one));
    ft_sfpu_vector result = ft_inksw_mad(r, ft_inksw_k(minus_two_cap), ft_inksw_k(cap));
    ft_sfpu_vector magnitude = FT_SFPU_SET_SIGN_IMMEDIATE(y, 0);

    FT_SFPU_IF(FT_SFPU_COMPARE_FLOAT_IMMEDIATE(magnitude, FT_SFPU_COMPARE_LT, FT_INKSW_TAYLOR_BELOW))
    {
        ft_sfpu_vector y2 = ft_inksw_mul(y, y);
        ft_sfpu_vector p = ft_inksw_mad(y2, ft_inksw_k(FT_INKSW_K_TANH_C9), ft_inksw_k(FT_INKSW_K_TANH_C7));

        FT_SFPU_ASSIGN(p, ft_inksw_mad(p, y2, ft_inksw_k(FT_INKSW_K_TANH_C5)));
        FT_SFPU_ASSIGN(p, ft_inksw_mad(p, y2, ft_inksw_k(FT_INKSW_K_TANH_C3)));
        FT_SFPU_ASSIGN(p, ft_inksw_mad(p, y2, one));
        FT_SFPU_ASSIGN(result, ft_inksw_mul(ft_inksw_mul(y, p), ft_inksw_k(cap)));
    }
    FT_SFPU_ENDIF

    return result;
}

/** act for one SFPU row: g at register 0, u at register 32 (the next tile), result to 0. Under `probe` the
 *  row gets one raw SFPMAD instead (the rounding probe, read through a Float32 output), chosen by the T word's
 *  low two bits (T is unused there): 0 g * u + g, 1 g * 1 + 0 (the load), 2 g * u + 0, 3 g * 1 + u. */
static FT_BH_INLINE void ft_sfpu_inksw_face(uint32_t t_bits, uint32_t probe)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        const ft_sfpu_vector zero = ft_inksw_k(0u), one = ft_inksw_k(FT_INKSW_K_ONE);
        ft_sfpu_vector graw = FT_SFPU_DST_LOAD_FLOAT(0);
        ft_sfpu_vector uraw = FT_SFPU_DST_LOAD_FLOAT(32);

        if (probe) {
            const uint32_t kind = t_bits & 3u;

            /* The raw hardware SFPMAD, one instruction (kind 0 is the combined case the sequence avoids). */
            FT_SFPU_DST_STORE_FLOAT(0, __builtin_rvtt_sfpmad(graw, (kind & 1u) ? one : uraw,
                                                             kind == 0u ? graw : (kind == 3u ? uraw : zero), 0));
        } else {
            ft_sfpu_vector g = ft_inksw_mul(graw, ft_inksw_k(t_bits));
            ft_sfpu_vector u = ft_inksw_mul(uraw, ft_inksw_k(t_bits));
            ft_sfpu_vector a = ft_inksw_capped_tanh(g, FT_INKSW_K_QUARTER, FT_INKSW_K_FOUR, FT_INKSW_K_MINUS_EIGHT);
            ft_sfpu_vector s = ft_inksw_reciprocal(ft_inksw_add(ft_inksw_exp(ft_sfpu_float_neg(g)), one));
            ft_sfpu_vector b =
                ft_inksw_capped_tanh(u, FT_INKSW_K_ONE_25TH, FT_INKSW_K_TWENTY_FIVE, FT_INKSW_K_MINUS_FIFTY);

            FT_SFPU_DST_STORE_FLOAT(0, ft_inksw_mul(ft_inksw_mul(a, s), b));
        }
        ft_sfpu_dst_advance(1);
    }
}

/** act into Dst tile `gate_tile` from tiles gate_tile and gate_tile + 1, T = fp32 bits `t_bits`. */
static FT_BH_INLINE void ft_tensix_math_inkling_swiglu_tile(uint32_t gate_tile, uint32_t t_bits, uint32_t probe)
{
    ft_tensix_math_sfpu_start(gate_tile);
    FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_RC(ft_sfpu_inksw_face(t_bits, probe));
    ft_tensix_math_sfpu_done();
}

static FT_BH_INLINE void ft_tensix_math_inkling_swiglu_init(void)
{
    ft_tensix_math_sfpu_generic_init();
}

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_INKLING_SWIGLU_H */
