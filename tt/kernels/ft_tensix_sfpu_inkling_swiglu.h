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
 * c tanh(x / c): y = x * (1 / c); |y| < 1/4 an odd Taylor polynomial to y^9 (truncation < 1e-8 relative),
 * else c - 2c / (1 + exp(2y)) (exp and reciprocal fp32-accurate, ft_tensix_sfpu_math.h; the cancellation
 * there costs <= ~1e-6 relative at |y| = 1/4). sigmoid(g') = 1 / (1 + exp(-g')). Overflowing exps give the
 * limits (+-c, 0 or 1). All of it is well under the bf16 output's half ulp (2^-9); the card gate measures it
 * against the exact function of the card's own fp32 g, u (tests/test_inkling_moe_nvfp4.c, stage epilogue).
 *
 * Needs ft_sfpu_reciprocal_init_constants() (P0 = 2.0) and the SFPU addrmods (generic init) first.
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 1.2).
 * @issues None
 * @todo None
 */
#ifndef FT_TENSIX_SFPU_INKLING_SWIGLU_H
#define FT_TENSIX_SFPU_INKLING_SWIGLU_H

#ifdef FT_TRISC_MATH

#include <stdint.h>

#include "ft_tensix_math_eltwise_sfpu.h"
#include "ft_tensix_sfpu.h"
#include "ft_tensix_sfpu_math.h"

/* tanh y = y (1 + y^2 (-1/3 + y^2 (2/15 + y^2 (-17/315 + y^2 62/2835)))). */
#define FT_INKSW_TANH_C3 (-0.33333333f)
#define FT_INKSW_TANH_C5 0.13333333f
#define FT_INKSW_TANH_C7 (-0.053968254f)
#define FT_INKSW_TANH_C9 0.021869488f

/** c * tanh(x / c) for one SFPU row. */
static FT_BH_INLINE ft_sfpu_vector ft_sfpu_inksw_capped_tanh(ft_sfpu_vector x, float inverse_cap, float cap)
{
    ft_sfpu_vector y = ft_sfpu_float_mul(x, ft_sfpu_float_constant(inverse_cap));
    ft_sfpu_vector e = ft_sfpu_exp_fp32_accurate(ft_sfpu_float_add(y, y));
    ft_sfpu_vector r = ft_sfpu_reciprocal(ft_sfpu_float_add(e, ft_sfpu_float_constant(1.0f)));
    ft_sfpu_vector result =
        ft_sfpu_float_sub(ft_sfpu_float_constant(cap), ft_sfpu_float_mul(r, ft_sfpu_float_constant(2.0f * cap)));
    ft_sfpu_vector magnitude = FT_SFPU_SET_SIGN_IMMEDIATE(y, 0);

    FT_SFPU_IF(FT_SFPU_COMPARE_FLOAT_IMMEDIATE(magnitude, FT_SFPU_COMPARE_LT, 0.25f))
    {
        ft_sfpu_vector y2 = ft_sfpu_float_mul(y, y);
        ft_sfpu_vector p = ft_sfpu_float_add(ft_sfpu_float_mul(y2, ft_sfpu_float_constant(FT_INKSW_TANH_C9)),
                                             ft_sfpu_float_constant(FT_INKSW_TANH_C7));

        FT_SFPU_ASSIGN(p, ft_sfpu_float_add(ft_sfpu_float_mul(p, y2), ft_sfpu_float_constant(FT_INKSW_TANH_C5)));
        FT_SFPU_ASSIGN(p, ft_sfpu_float_add(ft_sfpu_float_mul(p, y2), ft_sfpu_float_constant(FT_INKSW_TANH_C3)));
        FT_SFPU_ASSIGN(p, ft_sfpu_float_add(ft_sfpu_float_mul(p, y2), ft_sfpu_float_constant(1.0f)));
        FT_SFPU_ASSIGN(result, ft_sfpu_float_mul(ft_sfpu_float_mul(y, p), ft_sfpu_float_constant(cap)));
    }
    FT_SFPU_ENDIF

    return result;
}

/** One face of the pair at the SFPU base: g at register 0, u at register 32 (the next tile), act -> 0. */
static FT_BH_INLINE void ft_sfpu_inksw_face(uint32_t t_bits)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        ft_sfpu_vector t = ft_sfpu_uint_constant(t_bits);
        ft_sfpu_vector g = ft_sfpu_float_mul(FT_SFPU_DST_LOAD_FLOAT(0), t);
        ft_sfpu_vector u = ft_sfpu_float_mul(FT_SFPU_DST_LOAD_FLOAT(32), t);
        ft_sfpu_vector gate = ft_sfpu_float_mul(ft_sfpu_inksw_capped_tanh(g, 0.25f, 4.0f), ft_sfpu_sigmoid(g));

        FT_SFPU_DST_STORE_FLOAT(0, ft_sfpu_float_mul(gate, ft_sfpu_inksw_capped_tanh(u, 0.04f, 25.0f)));
        ft_sfpu_dst_advance(1);
    }
}

/** act into Dst tile `gate_tile` from tiles gate_tile and gate_tile + 1, T = fp32 bits `t_bits`. */
static FT_BH_INLINE void ft_tensix_math_inkling_swiglu_tile(uint32_t gate_tile, uint32_t t_bits)
{
    ft_tensix_math_sfpu_start(gate_tile);
    FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_RC(ft_sfpu_inksw_face(t_bits));
    ft_tensix_math_sfpu_done();
}

static FT_BH_INLINE void ft_tensix_math_inkling_swiglu_init(void)
{
    ft_tensix_math_sfpu_generic_init();
    ft_sfpu_reciprocal_init_constants();
}

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_INKLING_SWIGLU_H */
