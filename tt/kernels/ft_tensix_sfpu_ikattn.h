/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tensix_sfpu_ikattn.h
 * @brief The SFPU half of the ikattn running state (resident_ikattn_compute.c): fp32 arithmetic on Dst tiles 0-3,
 *   the three-piece split that carries an fp32 value between flash-decode steps as three bf16 tiles, and the residue
 *   reduce of the spread sums (resident_ikattn_protocol.h §5).
 * @status New 2026-12-19 (Inkling p150 build 10: the attention's running state off bf16); 2026-12-23 the scores and P
 *   leave Dst split too; 2026-12-24 three pieces (exact fp32) and the residue reduce. The hi / lo split and its exp
 *   stay for ikres (ft_tensix_sfpu_ikres.h).
 * @issues None
 * @todo None
 *
 * THE CARRY. The compute kernel's buffers are bf16 (it has no 32-bit unpack). A running value x leaves Dst as three
 * pieces h = bf16_rne(x), m = bf16_rne(x - h), l = x - h - m (ft_sfpu_ikx_split3: each exact, l fits bf16), so the
 * carry is fp32 bit for bit; back in Dst, (h + m) + l is two exact IEEE adds.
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

/* One face's body: `stmt` for each of its 8 registers. */
#define FT_IKX_FACE(stmt)                                                                            \
    do {                                                                                             \
        int ft_ikx_i;                                                                                \
        _Pragma("GCC unroll 0") for (ft_ikx_i = 0; ft_ikx_i < 8; ft_ikx_i++)                          \
        {                                                                                            \
            stmt;                                                                                    \
            ft_sfpu_dst_advance(1);                                                                  \
        }                                                                                            \
    } while (0)

#define FT_IKX_LD(t) FT_SFPU_DST_LOAD_FLOAT(32 * (t))
#define FT_IKX_ST(t, v) FT_SFPU_DST_STORE_FLOAT(32 * (t), (v))

/** Tile 0 += tile 1. */
static FT_BH_INLINE void ft_sfpu_ikx_add_1_to_0(void)
{
    FT_IKX_FACE(FT_IKX_ST(0, ft_inksw_add(FT_IKX_LD(0), FT_IKX_LD(1))));
}

/** Tile 0 split into tiles 0 / 1 (hi / lo; ikres's scores). */
static FT_BH_INLINE void ft_sfpu_ikx_split(void)
{
    FT_IKX_FACE({
        const ft_sfpu_vector x = FT_IKX_LD(0);

        FT_IKX_STORE_SPLIT(0, 1, x);
    });
}

/** P = exp((tile 1 - tile 0) + tile 2) split into tiles 0 / 1 (ikres's softmax). */
static FT_BH_INLINE void ft_sfpu_ikx_exp_split(void)
{
    FT_IKX_FACE({
        const ft_sfpu_vector d =
            ft_inksw_add(ft_inksw_add(FT_IKX_LD(1), ft_sfpu_float_neg(FT_IKX_LD(0))), FT_IKX_LD(2));
        const ft_sfpu_vector x = ft_inksw_exp(d);

        FT_IKX_STORE_SPLIT(0, 1, x);
    });
}

/** Tile 0 = (tile 0 + tile 1) + tile 2: a value's three pieces back to fp32 (exact). */
static FT_BH_INLINE void ft_sfpu_ikx_sum3(void)
{
    FT_IKX_FACE(FT_IKX_ST(0, ft_inksw_add(ft_inksw_add(FT_IKX_LD(0), FT_IKX_LD(1)), FT_IKX_LD(2))));
}

/** Tile 1 = (tile 1 + tile 2) + tile 3. */
static FT_BH_INLINE void ft_sfpu_ikx_sum3_1(void)
{
    FT_IKX_FACE(FT_IKX_ST(1, ft_inksw_add(ft_inksw_add(FT_IKX_LD(1), FT_IKX_LD(2)), FT_IKX_LD(3))));
}

/** Tile 1 += tile 2. */
static FT_BH_INLINE void ft_sfpu_ikx_add_2_to_1(void)
{
    FT_IKX_FACE(FT_IKX_ST(1, ft_inksw_add(FT_IKX_LD(1), FT_IKX_LD(2))));
}

/** Tile 0 into its three pieces: tile 0 h = bf16(x), tile 1 m = bf16(x - h), tile 2 l = x - h - m (each exact). */
static FT_BH_INLINE void ft_sfpu_ikx_split3(void)
{
    FT_IKX_FACE({
        const ft_sfpu_vector x = FT_IKX_LD(0);
        const ft_sfpu_vector h = ft_ikx_rne(x);
        const ft_sfpu_vector r = ft_inksw_add(x, ft_sfpu_float_neg(h));
        const ft_sfpu_vector m = ft_ikx_rne(r);

        FT_IKX_ST(0, h);
        FT_IKX_ST(1, m);
        FT_IKX_ST(2, ft_inksw_add(r, ft_sfpu_float_neg(m)));
    });
}

/** Tile 0 = exp(((tile 1 - tile 0) + tile 2) + tile 3): the score's pieces and the running max, column-broadcast. */
static FT_BH_INLINE void ft_sfpu_ikx_exp3(void)
{
    FT_IKX_FACE({
        const ft_sfpu_vector d = ft_inksw_add(
            ft_inksw_add(ft_inksw_add(FT_IKX_LD(1), ft_sfpu_float_neg(FT_IKX_LD(0))), FT_IKX_LD(2)), FT_IKX_LD(3));

        FT_IKX_ST(0, ft_inksw_exp(d));
    });
}

/** Tile 0 = exp(tile 0 - tile 1): c from the old and the new max, column-broadcast. */
static FT_BH_INLINE void ft_sfpu_ikx_rescale(void)
{
    FT_IKX_FACE(FT_IKX_ST(0, ft_inksw_exp(ft_inksw_add(FT_IKX_LD(0), ft_sfpu_float_neg(FT_IKX_LD(1))))));
}

/** Tile 0 = exp(tile 0 + tile 1) x tile 2: the sink's first sum on its residue-0 row. */
static FT_BH_INLINE void ft_sfpu_ikx_seed_sum(void)
{
    FT_IKX_FACE(FT_IKX_ST(0, ft_inksw_mul(ft_inksw_exp(ft_inksw_add(FT_IKX_LD(0), FT_IKX_LD(1))), FT_IKX_LD(2))));
}

/** Tile 0 *= tile 1 (P x the residue mask: 0 or 1, exact). */
static FT_BH_INLINE void ft_sfpu_ikx_mul_1(void)
{
    FT_IKX_FACE(FT_IKX_ST(0, ft_inksw_mul(FT_IKX_LD(0), FT_IKX_LD(1))));
}

/** Tile 0 = tile 0 x tile 1 + tile 3 (the carried value, c, this block's sum): one multiply, then one add. */
static FT_BH_INLINE void ft_sfpu_ikx_merge(void)
{
    FT_IKX_FACE(FT_IKX_ST(0, ft_inksw_add(ft_inksw_mul(FT_IKX_LD(0), FT_IKX_LD(1)), FT_IKX_LD(3))));
}

/** Tile 0 = tile 0 x reciprocal(tile 1) (O / l; l >= 1). */
static FT_BH_INLINE void ft_sfpu_ikx_divide(void)
{
    FT_IKX_FACE(FT_IKX_ST(0, ft_inksw_mul(FT_IKX_LD(0), ft_inksw_reciprocal(FT_IKX_LD(1)))));
}

/** Tile 0 = bf16_rne(tile 0 [x sigmoid(tile 1)]): the output's one rounding. */
static FT_BH_INLINE void ft_sfpu_ikx_finish(int gated)
{
    FT_IKX_FACE({
        ft_sfpu_vector y = FT_IKX_LD(0);

        if (gated) {
            const ft_sfpu_vector e = ft_inksw_exp(ft_sfpu_float_neg(FT_IKX_LD(1)));

            FT_SFPU_ASSIGN(y, ft_inksw_mul(y, ft_inksw_reciprocal(ft_inksw_add(e, ft_inksw_k(FT_INKSW_K_ONE)))));
        }
        FT_IKX_ST(0, ft_ikx_rne(y));
    });
}

/**
 * THE RESIDUE REDUCE (§5), tile `t` in place, one face a call: each half of a face's 16 rows holds one head's 16
 * residues; every row ends with their sum. Per column parity e (the even, then the odd registers): the four register
 * groups summed in order (rows 4g + r: lane row r), SFPTRANSP of four copies, the lane rows summed ((0 + 1) + 2) + 3
 * (every lane row then holds the total), stored back into the four registers. Each add one IEEE add. No loop carries
 * a vector (this SFPI cannot), so the body is straight-line.
 */
#define FT_IKX_REDUCE16_PARITY(t, e)                                                                 \
    do {                                                                                             \
        ft_sfpu_vector s = FT_SFPU_DST_LOAD_FLOAT(32 * (t) + (e));                                   \
        s = ft_inksw_add(s, FT_SFPU_DST_LOAD_FLOAT(32 * (t) + 2 + (e)));                             \
        s = ft_inksw_add(s, FT_SFPU_DST_LOAD_FLOAT(32 * (t) + 4 + (e)));                             \
        s = ft_inksw_add(s, FT_SFPU_DST_LOAD_FLOAT(32 * (t) + 6 + (e)));                             \
        {                                                                                            \
            __auto_type ft_ikx_tr = __builtin_rvtt_sfptransp(s, s, s, s);                            \
            const ft_sfpu_vector u = ft_inksw_add(                                                   \
                ft_inksw_add(ft_inksw_add(__builtin_rvtt_sfpselect4(ft_ikx_tr, 0),                   \
                                          __builtin_rvtt_sfpselect4(ft_ikx_tr, 1)),                  \
                             __builtin_rvtt_sfpselect4(ft_ikx_tr, 2)),                               \
                __builtin_rvtt_sfpselect4(ft_ikx_tr, 3));                                            \
            FT_SFPU_DST_STORE_FLOAT(32 * (t) + (e), u);                                              \
            FT_SFPU_DST_STORE_FLOAT(32 * (t) + 2 + (e), u);                                          \
            FT_SFPU_DST_STORE_FLOAT(32 * (t) + 4 + (e), u);                                          \
            FT_SFPU_DST_STORE_FLOAT(32 * (t) + 6 + (e), u);                                          \
        }                                                                                            \
    } while (0)

static FT_BH_INLINE void ft_sfpu_ikx_reduce16_0(void)
{
    FT_IKX_REDUCE16_PARITY(0, 0);
    FT_IKX_REDUCE16_PARITY(0, 1);
}

static FT_BH_INLINE void ft_sfpu_ikx_reduce16_1(void)
{
    FT_IKX_REDUCE16_PARITY(1, 0);
    FT_IKX_REDUCE16_PARITY(1, 1);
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

/* noinline: each body once in the MATH image, however many call sites. */
static __attribute__((noinline)) void ft_tensix_math_ikx_add_1_to_0(void) { FT_IKX_TILES(ft_sfpu_ikx_add_1_to_0()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_split(void) { FT_IKX_TILES(ft_sfpu_ikx_split()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_exp_split(void) { FT_IKX_TILES(ft_sfpu_ikx_exp_split()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_sum3(void) { FT_IKX_TILES(ft_sfpu_ikx_sum3()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_sum3_1(void) { FT_IKX_TILES(ft_sfpu_ikx_sum3_1()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_add_2_to_1(void) { FT_IKX_TILES(ft_sfpu_ikx_add_2_to_1()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_split3(void) { FT_IKX_TILES(ft_sfpu_ikx_split3()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_exp3(void) { FT_IKX_TILES(ft_sfpu_ikx_exp3()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_rescale(void) { FT_IKX_TILES(ft_sfpu_ikx_rescale()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_seed_sum(void) { FT_IKX_TILES(ft_sfpu_ikx_seed_sum()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_mul_1(void) { FT_IKX_TILES(ft_sfpu_ikx_mul_1()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_merge(void) { FT_IKX_TILES(ft_sfpu_ikx_merge()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_divide(void) { FT_IKX_TILES(ft_sfpu_ikx_divide()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_finish(int gated) { FT_IKX_TILES(ft_sfpu_ikx_finish(gated)); }
static __attribute__((noinline)) void ft_tensix_math_ikx_reduce16_0(void) { FT_IKX_TILES(ft_sfpu_ikx_reduce16_0()); }
static __attribute__((noinline)) void ft_tensix_math_ikx_reduce16_1(void) { FT_IKX_TILES(ft_sfpu_ikx_reduce16_1()); }

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_IKATTN_H */
