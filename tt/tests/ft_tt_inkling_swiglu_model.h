/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_inkling_swiglu_model.h
 * @brief Host model of the Inkling gate/up epilogue's SFPU sequence (kernels/ft_tensix_sfpu_inkling_swiglu.h),
 *   op for op on fp32 bit patterns: the same SFPMADs in the same order, the same exact bit steps, the same
 *   constants (kernels/ft_tt_inkling_swiglu_constants.h). The card gate (tests/test_inkling_moe_nvfp4.c, stage
 *   epilogue) requires the card's act == this model's act BIT FOR BIT on the card's own fp32 sums.
 *
 * SFPMAD's rounding is a parameter, measured on the card (probe mode): one rounding (fused) or two (the product
 * rounded, then the add), both to nearest even; denormal inputs read as zero and denormal results flush to a
 * signed zero (the SFPU has no denormals). Needs IEEE host arithmetic: no -ffast-math, FLT_EVAL_METHOD 0.
 *
 * @status New 2026-12-16 (Inkling p150 plan 1.2, host-modelable epilogue; David 12-16 option (a)).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_INKLING_SWIGLU_MODEL_H
#define FT_TT_INKLING_SWIGLU_MODEL_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../kernels/ft_tt_inkling_swiglu_constants.h"

typedef enum {
    FT_INKSW_MAD_FUSED = 0,         /**< a * b + c rounded once */
    FT_INKSW_MAD_TWO_ROUNDINGS = 1, /**< (a * b) rounded, then + c rounded */
    FT_INKSW_MAD_MODES = 2
} ft_inksw_mad_mode;

static inline float ft_inksw_model_float(uint32_t bits)
{
    float f;

    memcpy(&f, &bits, 4);
    return f;
}

static inline uint32_t ft_inksw_model_bits(float f)
{
    uint32_t u;

    memcpy(&u, &f, 4);
    return u;
}

/** Denormal -> signed zero (DAZ on inputs, FTZ on results). */
static inline uint32_t ft_inksw_model_flush(uint32_t bits)
{
    return (bits & 0x7F800000u) == 0u ? (bits & 0x80000000u) : bits;
}

static inline uint32_t ft_inksw_model_mad(uint32_t a, uint32_t b, uint32_t c, ft_inksw_mad_mode mode)
{
    const float fa = ft_inksw_model_float(ft_inksw_model_flush(a));
    const float fb = ft_inksw_model_float(ft_inksw_model_flush(b));
    const float fc = ft_inksw_model_float(ft_inksw_model_flush(c));
    float r;

    if (mode == FT_INKSW_MAD_FUSED) {
        r = fmaf(fa, fb, fc);
    } else {
        volatile float product = fa * fb; /* one rounding, kept out of any contraction */

        r = ft_inksw_model_float(ft_inksw_model_flush(ft_inksw_model_bits(product))) + fc;
    }
    return ft_inksw_model_flush(ft_inksw_model_bits(r));
}

static inline uint32_t ft_inksw_model_lt(uint32_t a, float limit)
{
    return ft_inksw_model_float(ft_inksw_model_flush(a)) < limit;
}

static inline uint32_t ft_inksw_model_exp(uint32_t a, ft_inksw_mad_mode m)
{
    uint32_t x = a, t, i, j, f, p, e;

    if (ft_inksw_model_lt(x, -FT_INKSW_EXP_LIMIT))
        x = FT_INKSW_K_EXP_LIMIT | 0x80000000u;
    if (ft_inksw_model_lt(a ^ 0x80000000u, -FT_INKSW_EXP_LIMIT))
        x = FT_INKSW_K_EXP_LIMIT;
    t = ft_inksw_model_mad(x, FT_INKSW_K_LOG2E, FT_INKSW_K_MAGIC, m);
    i = t - FT_INKSW_K_MAGIC;
    j = ft_inksw_model_mad(t, FT_INKSW_K_ONE, FT_INKSW_K_MAGIC | 0x80000000u, m);
    f = ft_inksw_model_mad(j, FT_INKSW_K_LN2_HI | 0x80000000u, x, m);
    f = ft_inksw_model_mad(j, FT_INKSW_K_LN2_LO | 0x80000000u, f, m);
    p = ft_inksw_model_mad(FT_INKSW_K_EXP_C6, f, FT_INKSW_K_EXP_C5, m);
    p = ft_inksw_model_mad(p, f, FT_INKSW_K_EXP_C4, m);
    p = ft_inksw_model_mad(p, f, FT_INKSW_K_EXP_C3, m);
    p = ft_inksw_model_mad(p, f, FT_INKSW_K_EXP_C2, m);
    p = ft_inksw_model_mad(p, f, FT_INKSW_K_ONE, m);
    p = ft_inksw_model_mad(p, f, FT_INKSW_K_ONE, m);
    e = ((p >> 23) & 0xFFu) + i; /* SFPEXEXP (biased) + SFPIADD */
    return (p & 0x807FFFFFu) | ((e & 0xFFu) << 23); /* SFPSETEXP */
}

static inline uint32_t ft_inksw_model_reciprocal(uint32_t x, ft_inksw_mad_mode m)
{
    const uint32_t negated = x ^ 0x80000000u;
    uint32_t r = FT_INKSW_K_RECIP_SEED - x;

    for (int step = 0; step < 4; step++) {
        const uint32_t e = ft_inksw_model_mad(negated, r, FT_INKSW_K_TWO, m);

        r = ft_inksw_model_mad(r, e, 0u, m);
    }
    return r;
}

static inline uint32_t ft_inksw_model_capped_tanh(uint32_t x, uint32_t inverse_cap, uint32_t cap,
                                                  uint32_t minus_two_cap, ft_inksw_mad_mode m)
{
    const uint32_t y = ft_inksw_model_mad(x, inverse_cap, 0u, m);
    const uint32_t e = ft_inksw_model_exp(ft_inksw_model_mad(y, FT_INKSW_K_TWO, 0u, m), m);
    const uint32_t r = ft_inksw_model_reciprocal(ft_inksw_model_mad(e, FT_INKSW_K_ONE, FT_INKSW_K_ONE, m), m);
    uint32_t result = ft_inksw_model_mad(r, minus_two_cap, cap, m);

    if (ft_inksw_model_lt(y & 0x7FFFFFFFu, FT_INKSW_TAYLOR_BELOW)) {
        const uint32_t y2 = ft_inksw_model_mad(y, y, 0u, m);
        uint32_t p = ft_inksw_model_mad(y2, FT_INKSW_K_TANH_C9, FT_INKSW_K_TANH_C7, m);

        p = ft_inksw_model_mad(p, y2, FT_INKSW_K_TANH_C5, m);
        p = ft_inksw_model_mad(p, y2, FT_INKSW_K_TANH_C3, m);
        p = ft_inksw_model_mad(p, y2, FT_INKSW_K_ONE, m);
        result = ft_inksw_model_mad(ft_inksw_model_mad(y, p, 0u, m), cap, 0u, m);
    }
    return result;
}

/** The epilogue's act for raw fp32 sums g, u and T (all bits), as the SFPU computes it. */
static inline uint32_t ft_inksw_model_act(uint32_t graw, uint32_t uraw, uint32_t t, ft_inksw_mad_mode m)
{
    const uint32_t g = ft_inksw_model_mad(graw, t, 0u, m);
    const uint32_t u = ft_inksw_model_mad(uraw, t, 0u, m);
    const uint32_t a = ft_inksw_model_capped_tanh(g, FT_INKSW_K_QUARTER, FT_INKSW_K_FOUR, FT_INKSW_K_MINUS_EIGHT, m);
    const uint32_t s = ft_inksw_model_reciprocal(
        ft_inksw_model_mad(ft_inksw_model_exp(g ^ 0x80000000u, m), FT_INKSW_K_ONE, FT_INKSW_K_ONE, m), m);
    const uint32_t b =
        ft_inksw_model_capped_tanh(u, FT_INKSW_K_ONE_25TH, FT_INKSW_K_TWENTY_FIVE, FT_INKSW_K_MINUS_FIFTY, m);

    return ft_inksw_model_mad(ft_inksw_model_mad(a, s, 0u, m), b, 0u, m);
}

/** The probe row of kind `kind` (resident_matmul_moe_protocol.h FT_TT_NVFP4_PROBE_MAD), one SFPMAD. */
static inline uint32_t ft_inksw_model_probe(uint32_t graw, uint32_t uraw, uint32_t kind, ft_inksw_mad_mode m)
{
    return ft_inksw_model_mad(graw, (kind & 1u) ? FT_INKSW_K_ONE : uraw,
                              kind == 0u ? graw : (kind == 3u ? uraw : 0u), m);
}

#endif /* FT_TT_INKLING_SWIGLU_MODEL_H */
