/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tensix_sfpu_inkling_ctrl.h
 * @brief The SFPU half of Inkling's loop-controller gates: one face of Dst tile 0 = tanh(a) * b, or b - tanh(a) * b,
 *   a in tile 0 and b in tile 1 (SFPU-view register 32), in fp32. The tanh is ft_tensix_sfpu_inkling_swiglu.h's
 *   (cap 1): pure multiplies and pure adds, IEEE on the card, so the host can model it op for op. Then
 *   p = M(t, b, 0) and, for one_minus, y = M(M(p, -1, 0), 1, b) = b - p. The packer rounds to bf16.
 * @status New 2026-12-18 (Inkling 2's loop controllers on the card).
 * @issues None
 * @todo None
 */
#ifndef FT_TENSIX_SFPU_INKLING_CTRL_H
#define FT_TENSIX_SFPU_INKLING_CTRL_H

#ifdef FT_TRISC_MATH

#include "ft_tensix_sfpu_inkling_swiglu.h"

#define FT_INKCTRL_K_MINUS_TWO 0xC0000000u
#define FT_INKCTRL_K_MINUS_ONE 0xBF800000u

/* `iterations` 8: the whole face; 2: its rows 0-3 (the row-0 form, as ft_sfpu_calculate_silu_row0). */
static FT_BH_INLINE void ft_sfpu_calculate_tanh_mul(int one_minus, int iterations)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < iterations; iteration++) {
        const ft_sfpu_vector a = FT_SFPU_DST_LOAD_FLOAT(0), b = FT_SFPU_DST_LOAD_FLOAT(32);
        const ft_sfpu_vector t = ft_inksw_capped_tanh(a, FT_INKSW_K_ONE, FT_INKSW_K_ONE, FT_INKCTRL_K_MINUS_TWO);
        ft_sfpu_vector y = ft_inksw_mul(t, b);

        if (one_minus)
            y = ft_inksw_mad(y, ft_inksw_k(FT_INKCTRL_K_MINUS_ONE), b);
        FT_SFPU_DST_STORE_FLOAT(0, y);
        ft_sfpu_dst_advance(1);
    }
}

/** Dst tile 0 = tanh(tile 0) x tile 1, or tile 1 - that. Generic SFPU init first. */
static FT_BH_INLINE void ft_tensix_math_tanh_mul_tile(int one_minus)
{
    ft_tensix_math_sfpu_start(0);
    FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_RC(ft_sfpu_calculate_tanh_mul(one_minus, 8));
    ft_tensix_math_sfpu_done();
}

/** The same on rows 0-3 of the two top faces only (a decode strip's live row 0, the eltwise kVecEltwiseRow0 rule):
 *  row 0 gets exactly the whole-tile form's values; rows 4-31 keep tile 0's copy of a. */
static FT_BH_INLINE void ft_tensix_math_tanh_mul_tile_row0(int one_minus)
{
    ft_tensix_math_sfpu_start(0);
    FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_R(ft_sfpu_calculate_tanh_mul(one_minus, 2));
    ft_tensix_math_sfpu_done();
}

/** RED (kVecEltwiseRedRow0Face1, must DIFFER): the row-0 form on face 0 alone; row 0's columns 16-31 keep a. */
static FT_BH_INLINE void ft_tensix_math_tanh_mul_tile_row0_red_face1(int one_minus)
{
    int face;

    ft_tensix_math_sfpu_start(0);
    ft_sfpu_calculate_tanh_mul(one_minus, 2);
#pragma GCC unroll 0
    for (face = 0; face < 4; face++)
        ft_tensix_math_sfpu_increment_dst_face_address();
    ft_tensix_math_sfpu_done();
}

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_INKLING_CTRL_H */
