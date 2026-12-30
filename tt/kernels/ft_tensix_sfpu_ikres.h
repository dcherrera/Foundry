/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tensix_sfpu_ikres.h
 * @brief The SFPU half of the Inkling residual-stream program (resident_ikres_compute.c): fp32 arithmetic on Dst tiles
 *   0-3, the stream's three-piece split, the depth mix's per-row statistics.
 * @status New 2026-12-24 (Inkling p150: the residual stream on the card).
 * @issues None
 * @todo None
 *
 * Every step is one pure IEEE fp32 multiply or add (ft_tensix_sfpu_inkling_swiglu.h: RNE on the card, measured; an
 * SFPMAD with both a product and an addend is not), so the conv and the residual adds are the host's fp32 bit for bit
 * (denormals flushed, as every SFPU result). The bf16 rounding is ft_ikx_rne (integer bit work). The rsqrt is
 * ft_tensix_sfpu_math.h's (seed, refinement, Newton): not host-exact, used only in the depth mix.
 * Tile t is SFPU-view register 32t; each body is one face (8 registers), the wrappers run four faces.
 */
#ifndef FT_TENSIX_SFPU_IKRES_H
#define FT_TENSIX_SFPU_IKRES_H

#ifdef FT_TRISC_MATH

#include "ft_tensix_math_eltwise_sfpu.h"
#include "ft_tensix_sfpu.h"
#include "ft_tensix_sfpu_ikattn.h"
#include "ft_tensix_sfpu_inkling_swiglu.h"
#include "ft_tensix_sfpu_math.h"

#define FT_IKR_FACE(stmt)                                                                            \
    do {                                                                                             \
        int ft_ikr_i;                                                                                \
        _Pragma("GCC unroll 0") for (ft_ikr_i = 0; ft_ikr_i < 8; ft_ikr_i++)                          \
        {                                                                                            \
            stmt;                                                                                    \
            ft_sfpu_dst_advance(1);                                                                  \
        }                                                                                            \
    } while (0)

#define FT_IKR_LD(t) FT_SFPU_DST_LOAD_FLOAT(32 * (t))
#define FT_IKR_ST(t, v) FT_SFPU_DST_STORE_FLOAT(32 * (t), (v))

/** Tile 1 = (tile 1 + tile 2) + tile 3: a three-piece value (or constant) back to fp32, exactly. */
static FT_BH_INLINE void ft_sfpu_ikr_sum3(void)
{
    FT_IKR_FACE(FT_IKR_ST(1, ft_inksw_add(ft_inksw_add(FT_IKR_LD(1), FT_IKR_LD(2)), FT_IKR_LD(3))));
}

/** Tile 1 = tile 1 + tile 2 (a hi / lo pair back to fp32). */
static FT_BH_INLINE void ft_sfpu_ikr_sum2(void)
{
    FT_IKR_FACE(FT_IKR_ST(1, ft_inksw_add(FT_IKR_LD(1), FT_IKR_LD(2))));
}

/** Tile 2 = tile 2 + tile 3. */
static FT_BH_INLINE void ft_sfpu_ikr_sum_2_3(void)
{
    FT_IKR_FACE(FT_IKR_ST(2, ft_inksw_add(FT_IKR_LD(2), FT_IKR_LD(3))));
}

/** Tile 2 split into tiles 2 / 3 (hi = bf16_rne(x), lo = x - hi, as ft_sfpu_ikx_split). */
static FT_BH_INLINE void ft_sfpu_ikr_split_2_3(void)
{
    FT_IKR_FACE({
        const ft_sfpu_vector x = FT_IKR_LD(2);

        FT_IKX_STORE_SPLIT(2, 3, x);
    });
}

/** Tile 0 = tile 0 + tile 1. */
static FT_BH_INLINE void ft_sfpu_ikr_add(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_inksw_add(FT_IKR_LD(0), FT_IKR_LD(1))));
}

/** Tile 0 = tile 0 * tile 1. */
static FT_BH_INLINE void ft_sfpu_ikr_mul(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_inksw_mul(FT_IKR_LD(0), FT_IKR_LD(1))));
}

/** Tile 0 = tile 0 + tile 1 * tile 2 (the product rounded, then the add: two IEEE steps). */
static FT_BH_INLINE void ft_sfpu_ikr_mac(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_inksw_add(FT_IKR_LD(0), ft_inksw_mul(FT_IKR_LD(1), FT_IKR_LD(2)))));
}

/** Tile 0 = tile 0 + (tile 2 + tile 3) * tile 1: the depth mix's O += c x, c a hi / lo pair (16 bits) and x one bf16
 *  piece, so the product is exact and the add one IEEE add. */
static FT_BH_INLINE void ft_sfpu_ikr_mac23(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_inksw_add(FT_IKR_LD(0), ft_inksw_mul(ft_inksw_add(FT_IKR_LD(2), FT_IKR_LD(3)),
                                                                     FT_IKR_LD(1)))));
}

/** Tile 0 = tile 0 + (tile 1 + tile 2)^2 (a hi / lo value squared and summed). */
static FT_BH_INLINE void ft_sfpu_ikr_sqacc(void)
{
    FT_IKR_FACE({
        const ft_sfpu_vector v = ft_inksw_add(FT_IKR_LD(1), FT_IKR_LD(2));

        FT_IKR_ST(0, ft_inksw_add(FT_IKR_LD(0), ft_inksw_mul(v, v)));
    });
}

/** Tile 0 = 1 / sqrt(tile 0). Needs ft_sfpu_sqrt_init_constants. */
static FT_BH_INLINE void ft_sfpu_ikr_rsqrt(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_sfpu_reciprocal_sqrt(FT_IKR_LD(0))));
}

/** Tile 0 = (tile 1 * tile 2) / tile 0 (tile 0 >= 1: the softmax sum), split into tiles 0 / 1. */
static FT_BH_INLINE void ft_sfpu_ikr_coef_split(void)
{
    FT_IKR_FACE({
        const ft_sfpu_vector c =
            ft_inksw_mul(ft_inksw_mul(FT_IKR_LD(1), FT_IKR_LD(2)), ft_inksw_reciprocal(FT_IKR_LD(0)));

        FT_IKX_STORE_SPLIT(0, 1, c);
    });
}

/** Tile 0 = (tile 1 * tile 2) / tile 0 (tile 0 >= 1: the softmax sum): the mix32 coefficient, split after. */
static FT_BH_INLINE void ft_sfpu_ikr_coef(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_inksw_mul(ft_inksw_mul(FT_IKR_LD(1), FT_IKR_LD(2)), ft_inksw_reciprocal(FT_IKR_LD(0)))));
}

/** Tile 0 = bf16_rne(tile 0) (exact in bf16: the packer's rounding never applies). */
static FT_BH_INLINE void ft_sfpu_ikr_rne(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_ikx_rne(FT_IKR_LD(0))));
}

/** Tile 0 into its three pieces: tile 0 h = bf16(x), tile 1 m = bf16(x - h), tile 2 l = x - h - m (each exact). */
static FT_BH_INLINE void ft_sfpu_ikr_split3(void)
{
    FT_IKR_FACE({
        const ft_sfpu_vector x = FT_IKR_LD(0);
        const ft_sfpu_vector h = ft_ikx_rne(x);
        const ft_sfpu_vector r = ft_inksw_add(x, ft_sfpu_float_neg(h));
        const ft_sfpu_vector m = ft_ikx_rne(r);

        FT_IKR_ST(0, h);
        FT_IKR_ST(1, m);
        FT_IKR_ST(2, ft_inksw_add(r, ft_sfpu_float_neg(m)));
    });
}

/** Tile 2 = tile 2 + tile 3: a row's h + m, its 16-bit value, exactly. */
static FT_BH_INLINE void ft_sfpu_ikr_x23(void)
{
    FT_IKR_FACE(FT_IKR_ST(2, ft_inksw_add(FT_IKR_LD(2), FT_IKR_LD(3))));
}

/** Tile 1 = tile 1 + tile 3 x tile 2 (a bf16 query piece times a 16-bit row value: exact; then one IEEE add). */
static FT_BH_INLINE void ft_sfpu_ikr_dacc(void)
{
    FT_IKR_FACE(FT_IKR_ST(1, ft_inksw_add(FT_IKR_LD(1), ft_inksw_mul(FT_IKR_LD(3), FT_IKR_LD(2)))));
}

/** Tile 1 = tile 1 + tile 2 x tile 2 (a row value squared, one IEEE multiply, then one IEEE add). */
static FT_BH_INLINE void ft_sfpu_ikr_gacc(void)
{
    FT_IKR_FACE({
        const ft_sfpu_vector x = FT_IKR_LD(2);

        FT_IKR_ST(1, ft_inksw_add(FT_IKR_LD(1), ft_inksw_mul(x, x)));
    });
}

/* CTL (resident_ikres_protocol.h): the loop controller's gates. The tanh is ft_tensix_sfpu_inkling_ctrl.h's (cap 1:
 * inverse cap 1, cap 1, -2 cap); the product rounded, then one IEEE add (x - p as x + (-p): exact negation). */
#define FT_IKC_K_MINUS_TWO 0xC0000000u
#define FT_IKC_TANH(v) ft_inksw_capped_tanh((v), FT_INKSW_K_ONE, FT_INKSW_K_ONE, FT_IKC_K_MINUS_TWO)

/** Tile 0 = tile 0 - tanh(tile 2) * tile 1 (the forget gate on x: tiles 0 and 1 hold x). */
static FT_BH_INLINE void ft_sfpu_ikc_forget(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_inksw_add(FT_IKR_LD(0),
                                          ft_sfpu_float_neg(ft_inksw_mul(FT_IKC_TANH(FT_IKR_LD(2)), FT_IKR_LD(1))))));
}

/** Tile 0 = tile 0 + tanh(tile 2) * tile 1 (the gain gate on the message, in tile 1). */
static FT_BH_INLINE void ft_sfpu_ikc_gain(void)
{
    FT_IKR_FACE(FT_IKR_ST(0, ft_inksw_add(FT_IKR_LD(0), ft_inksw_mul(FT_IKC_TANH(FT_IKR_LD(2)), FT_IKR_LD(1)))));
}

#define FT_IKR_TILES(body)                                                                           \
    do {                                                                                             \
        ft_tensix_math_sfpu_start(0);                                                                \
        FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_RC(body);                                              \
        ft_tensix_math_sfpu_done();                                                                  \
    } while (0)

/* noinline: each body once in the MATH image, however many call sites (the slab is 14 KB). */
static __attribute__((noinline)) void ft_tensix_math_ikr_sum3(void) { FT_IKR_TILES(ft_sfpu_ikr_sum3()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_sum2(void) { FT_IKR_TILES(ft_sfpu_ikr_sum2()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_add(void) { FT_IKR_TILES(ft_sfpu_ikr_add()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_sum_2_3(void) { FT_IKR_TILES(ft_sfpu_ikr_sum_2_3()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_split_2_3(void) { FT_IKR_TILES(ft_sfpu_ikr_split_2_3()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_mul(void) { FT_IKR_TILES(ft_sfpu_ikr_mul()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_mac(void) { FT_IKR_TILES(ft_sfpu_ikr_mac()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_mac23(void) { FT_IKR_TILES(ft_sfpu_ikr_mac23()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_sqacc(void) { FT_IKR_TILES(ft_sfpu_ikr_sqacc()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_rsqrt(void)
{
    ft_sfpu_sqrt_init_constants();
    FT_IKR_TILES(ft_sfpu_ikr_rsqrt());
}
static __attribute__((noinline)) void ft_tensix_math_ikr_coef_split(void) { FT_IKR_TILES(ft_sfpu_ikr_coef_split()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_coef(void) { FT_IKR_TILES(ft_sfpu_ikr_coef()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_rne(void) { FT_IKR_TILES(ft_sfpu_ikr_rne()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_split3(void) { FT_IKR_TILES(ft_sfpu_ikr_split3()); }
static __attribute__((noinline)) void ft_tensix_math_ikc_forget(void) { FT_IKR_TILES(ft_sfpu_ikc_forget()); }
static __attribute__((noinline)) void ft_tensix_math_ikc_gain(void) { FT_IKR_TILES(ft_sfpu_ikc_gain()); }


/**
 * THE DOT'S REDUCE: tile 1's 1024 partial sums to one total, then tile 0 += total x tile 3 / 32 (tile 3 is 32 at one
 * element and 0 elsewhere, ROW_j . ROW_r^T: the total lands there exactly, every other element of tile 0 unchanged).
 * The order (tests/ft_tt_ikres_model.h ft_ikr_dot_card mirrors it): each lane sums its 32 registers in Dst order
 * (face 0-3, register 0-7) from register 0's value; SFPTRANSP of four copies, so register i holds lane row i in every
 * row, summed ((0 + 1) + 2) + 3; then in each row of eight lanes t + ror1(t), u + ror2(u), u + ror4(u) (SFPSHFT2
 * SHFLROR1: lane c takes lane c - 1 mod 8). The total placed is lane c = column / 2 of the target's (face 0) column.
 * Each add one IEEE add (SFPADD); the / 32 a power of two. The placement may issue as one SFPMAD: its product is exact
 * and its addend +0 at the target (each element placed once), so it is exact there and leaves the rest unchanged. The
 * sum is unrolled: this SFPI cannot carry a vector through a loop it keeps.
 */
static __attribute__((noinline)) void ft_tensix_math_ikr_reduce_place(void)
{
    ft_sfpu_vector s, t, u;
    int i;

    /* seeded with register 0 */
    ft_tensix_math_sfpu_start(0);
    s = FT_IKR_LD(1);
    ft_sfpu_dst_advance(1);
    _Pragma("GCC unroll 32") for (i = 1; i < 32; i++)
    {
        s = ft_sfpu_float_add(s, FT_IKR_LD(1));
        ft_sfpu_dst_advance(1);
        if ((i & 7) == 7)
            ft_tensix_math_sfpu_increment_dst_face_address();
    }
    ft_tensix_math_sfpu_done();
    {
        __auto_type tr = __builtin_rvtt_sfptransp(s, s, s, s);

        t = ft_sfpu_float_add(ft_sfpu_float_add(ft_sfpu_float_add(__builtin_rvtt_sfpselect4(tr, 0), __builtin_rvtt_sfpselect4(tr, 1)),
                                      __builtin_rvtt_sfpselect4(tr, 2)),
                         __builtin_rvtt_sfpselect4(tr, 3));
    }
    u = ft_sfpu_float_add(t, __builtin_rvtt_sfpshft2_subvec_shfl1(t, FT_SFPU_SHFT2_MOD1_SUBVEC_SHFLROR1));
    t = __builtin_rvtt_sfpshft2_subvec_shfl1(u, FT_SFPU_SHFT2_MOD1_SUBVEC_SHFLROR1);
    u = ft_sfpu_float_add(u, __builtin_rvtt_sfpshft2_subvec_shfl1(t, FT_SFPU_SHFT2_MOD1_SUBVEC_SHFLROR1));
    t = __builtin_rvtt_sfpshft2_subvec_shfl1(u, FT_SFPU_SHFT2_MOD1_SUBVEC_SHFLROR1);
    t = __builtin_rvtt_sfpshft2_subvec_shfl1(t, FT_SFPU_SHFT2_MOD1_SUBVEC_SHFLROR1);
    t = __builtin_rvtt_sfpshft2_subvec_shfl1(t, FT_SFPU_SHFT2_MOD1_SUBVEC_SHFLROR1);
    u = ft_sfpu_float_add(u, __builtin_rvtt_sfpshft2_subvec_shfl1(t, FT_SFPU_SHFT2_MOD1_SUBVEC_SHFLROR1));
    u = ft_sfpu_float_mul(u, ft_inksw_k(0x3D000000u)); /* 2^-5 */
    ft_tensix_math_sfpu_start(0);
    FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_RC(
        FT_IKR_FACE(FT_IKR_ST(0, ft_sfpu_float_add(FT_IKR_LD(0), ft_sfpu_float_mul(u, FT_IKR_LD(3))))));
    ft_tensix_math_sfpu_done();
}
static __attribute__((noinline)) void ft_tensix_math_ikr_x23(void) { FT_IKR_TILES(ft_sfpu_ikr_x23()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_dacc(void) { FT_IKR_TILES(ft_sfpu_ikr_dacc()); }
static __attribute__((noinline)) void ft_tensix_math_ikr_gacc(void) { FT_IKR_TILES(ft_sfpu_ikr_gacc()); }

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_IKRES_H */
