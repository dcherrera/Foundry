/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tensix_sfpu_ikattn.h
 * @brief The SFPU half of the ikattn running state (resident_ikattn_compute.c): fp32 arithmetic on Dst tiles 0-3,
 *   and the hi / lo split that carries an fp32 value between flash-decode steps as two bf16 tiles.
 * @status New 2026-12-19 (Inkling p150 build 10: the attention's running state off bf16); 2026-12-23 the scores and P
 *   leave Dst split too (ft_sfpu_ikx_split, _add_split, _exp_split).
 * @issues None
 * @todo None
 *
 * THE CARRY. The compute kernel's buffers are bf16 (it has no 32-bit unpack). A running value x leaves Dst as
 * hi = bf16_rne(x) and lo = x - hi (exact in fp32: hi is x with its low 16 bits rounded off); the packer then rounds
 * lo to bf16, so hi + lo carries x to a relative 2^-17 instead of bf16's 2^-9. Back in Dst, hi + lo is one IEEE add.
 *
 * Every step is a pure multiply or a pure add (ft_tensix_sfpu_inkling_swiglu.h: IEEE fp32 RNE on the card, measured;
 * an SFPMAD with both a product and an addend is not), the exp and the reciprocal are that header's (host-modelable;
 * the reciprocal needs x >= 1, which the running sum and 1 + exp(-g) always are), and the bf16 rounding is integer
 * bit work (ft_sfpu_calculate_mul_rne's: the FPU, the packer and SFPSTOCHRND round ties away from zero).
 *
 * Tile t is SFPU-view register 32t. Each body is one face (8 registers); the wrappers run four faces from tile 0.
 * Needs the generic SFPU init (addrmods) first; no constant registers.
 */
#ifndef FT_TENSIX_SFPU_IKATTN_H
#define FT_TENSIX_SFPU_IKATTN_H

#ifdef FT_TRISC_MATH

#include "ft_tensix_math_eltwise_sfpu.h"
#include "ft_tensix_sfpu.h"
#include "ft_tensix_sfpu_inkling_swiglu.h"

/** x rounded to bf16 nearest-even (finite x), as an fp32 with its low 16 bits zero. */
static FT_BH_INLINE ft_sfpu_vector ft_ikx_rne(ft_sfpu_vector x)
{
    const ft_sfpu_vector high = FT_SFPU_SHIFT_RIGHT_LOGICAL(x, 16);
    const ft_sfpu_vector lsb =
        ft_sfpu_int_sub(high, FT_SFPU_SHIFT_LEFT_LOGICAL(FT_SFPU_SHIFT_RIGHT_LOGICAL(high, 1), 1));
    const ft_sfpu_vector biased = ft_sfpu_int_add(ft_sfpu_int_add(x, ft_sfpu_uint_constant(0x7fffu)), lsb);

    return FT_SFPU_SHIFT_LEFT_LOGICAL(FT_SFPU_SHIFT_RIGHT_LOGICAL(biased, 16), 16);
}

/** x into tiles `hi` (bf16_rne(x)) and `lo` (x - hi). */
#define FT_IKX_STORE_SPLIT(hi, lo, x)                                                                \
    do {                                                                                             \
        const ft_sfpu_vector ft_ikx_h = ft_ikx_rne(x);                                               \
        FT_SFPU_DST_STORE_FLOAT(32 * (hi), ft_ikx_h);                                                \
        FT_SFPU_DST_STORE_FLOAT(32 * (lo), ft_inksw_add((x), ft_sfpu_float_neg(ft_ikx_h)));          \
    } while (0)

/** Tile 0 += tile 1. */
static FT_BH_INLINE void ft_sfpu_ikx_add_1_to_0(void)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        FT_SFPU_DST_STORE_FLOAT(0, ft_inksw_add(FT_SFPU_DST_LOAD_FLOAT(0), FT_SFPU_DST_LOAD_FLOAT(32)));
        ft_sfpu_dst_advance(1);
    }
}

/** Tile 2 += tile 1. */
static FT_BH_INLINE void ft_sfpu_ikx_add_1_to_2(void)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        FT_SFPU_DST_STORE_FLOAT(64, ft_inksw_add(FT_SFPU_DST_LOAD_FLOAT(64), FT_SFPU_DST_LOAD_FLOAT(32)));
        ft_sfpu_dst_advance(1);
    }
}

/** Tile 0 split into tiles 0 / 1 (the scores, hi / lo). */
static FT_BH_INLINE void ft_sfpu_ikx_split(void)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        const ft_sfpu_vector x = FT_SFPU_DST_LOAD_FLOAT(0);

        FT_IKX_STORE_SPLIT(0, 1, x);
        ft_sfpu_dst_advance(1);
    }
}

/** x = tile 0 + tile 1 (the scores and a mask tile), split into tiles 0 / 1. */
static FT_BH_INLINE void ft_sfpu_ikx_add_split(void)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        const ft_sfpu_vector x = ft_inksw_add(FT_SFPU_DST_LOAD_FLOAT(0), FT_SFPU_DST_LOAD_FLOAT(32));

        FT_IKX_STORE_SPLIT(0, 1, x);
        ft_sfpu_dst_advance(1);
    }
}

/** P = exp((tile 1 - tile 0) + tile 2) (the score's hi, the running max column-broadcast, the score's lo), split into
 *  tiles 0 / 1. */
static FT_BH_INLINE void ft_sfpu_ikx_exp_split(void)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        const ft_sfpu_vector d = ft_inksw_add(
            ft_inksw_add(FT_SFPU_DST_LOAD_FLOAT(32), ft_sfpu_float_neg(FT_SFPU_DST_LOAD_FLOAT(0))),
            FT_SFPU_DST_LOAD_FLOAT(64));
        const ft_sfpu_vector x = ft_inksw_exp(d);

        FT_IKX_STORE_SPLIT(0, 1, x);
        ft_sfpu_dst_advance(1);
    }
}

/** c = exp(tile 0 - tile 1) (the old and the new running max, column-broadcast), split into tiles 0 / 1. */
static FT_BH_INLINE void ft_sfpu_ikx_rescale_split(void)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        const ft_sfpu_vector c =
            ft_inksw_exp(ft_inksw_add(FT_SFPU_DST_LOAD_FLOAT(0), ft_sfpu_float_neg(FT_SFPU_DST_LOAD_FLOAT(32))));

        FT_IKX_STORE_SPLIT(0, 1, c);
        ft_sfpu_dst_advance(1);
    }
}

/** x = tile 0 * tile 2 + tile 3 (the running value, c, this block's P . V), split into tiles 0 / 1. */
static FT_BH_INLINE void ft_sfpu_ikx_merge_split(void)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        const ft_sfpu_vector x = ft_inksw_add(ft_inksw_mul(FT_SFPU_DST_LOAD_FLOAT(0), FT_SFPU_DST_LOAD_FLOAT(64)),
                                              FT_SFPU_DST_LOAD_FLOAT(96));

        FT_IKX_STORE_SPLIT(0, 1, x);
        ft_sfpu_dst_advance(1);
    }
}

/** Tile 0 = bf16_rne(tile 0 / tile 2) [x sigmoid(tile 1) when `gated`]: the output, the gate's input, the sum. */
static FT_BH_INLINE void ft_sfpu_ikx_normalise(int gated)
{
    int iteration;

#pragma GCC unroll 0
    for (iteration = 0; iteration < 8; iteration++) {
        if (gated) { /* sigmoid first, parked in tile 1: the exp's registers are free again before y */
            const ft_sfpu_vector e = ft_inksw_exp(ft_sfpu_float_neg(FT_SFPU_DST_LOAD_FLOAT(32)));

            FT_SFPU_DST_STORE_FLOAT(32, ft_inksw_reciprocal(ft_inksw_add(e, ft_inksw_k(FT_INKSW_K_ONE))));
        }
        {
            ft_sfpu_vector y = ft_inksw_mul(FT_SFPU_DST_LOAD_FLOAT(0), ft_inksw_reciprocal(FT_SFPU_DST_LOAD_FLOAT(64)));

            if (gated)
                FT_SFPU_ASSIGN(y, ft_inksw_mul(y, FT_SFPU_DST_LOAD_FLOAT(32)));
            FT_SFPU_DST_STORE_FLOAT(0, ft_ikx_rne(y));
        }
        ft_sfpu_dst_advance(1);
    }
}

#define FT_IKX_TILES(body)                                                                           \
    do {                                                                                             \
        ft_tensix_math_sfpu_start(0);                                                                \
        FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_RC(body);                                              \
        ft_tensix_math_sfpu_done();                                                                  \
    } while (0)

static FT_BH_INLINE void ft_tensix_math_ikx_init(void)
{
    ft_tensix_math_sfpu_generic_init();
}

static FT_BH_INLINE void ft_tensix_math_ikx_add_1_to_0(void)
{
    FT_IKX_TILES(ft_sfpu_ikx_add_1_to_0());
}

static FT_BH_INLINE void ft_tensix_math_ikx_add_1_to_2(void)
{
    FT_IKX_TILES(ft_sfpu_ikx_add_1_to_2());
}

static FT_BH_INLINE void ft_tensix_math_ikx_split(void)
{
    FT_IKX_TILES(ft_sfpu_ikx_split());
}

static FT_BH_INLINE void ft_tensix_math_ikx_add_split(void)
{
    FT_IKX_TILES(ft_sfpu_ikx_add_split());
}

static FT_BH_INLINE void ft_tensix_math_ikx_exp_split(void)
{
    FT_IKX_TILES(ft_sfpu_ikx_exp_split());
}

static FT_BH_INLINE void ft_tensix_math_ikx_rescale_split(void)
{
    FT_IKX_TILES(ft_sfpu_ikx_rescale_split());
}

static FT_BH_INLINE void ft_tensix_math_ikx_merge_split(void)
{
    FT_IKX_TILES(ft_sfpu_ikx_merge_split());
}

static FT_BH_INLINE void ft_tensix_math_ikx_normalise(int gated)
{
    FT_IKX_TILES(ft_sfpu_ikx_normalise(gated));
}

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_IKATTN_H */
