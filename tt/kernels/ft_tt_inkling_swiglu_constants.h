/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_inkling_swiglu_constants.h
 * @brief The fp32 constants (as bit patterns) of the Inkling gate/up epilogue, shared verbatim by the SFPU
 *   sequence (kernels/ft_tensix_sfpu_inkling_swiglu.h) and its host model (tests/ft_tt_inkling_swiglu_model.h),
 *   so both load the same bits. Plain integers: no float type, safe in any build.
 *
 * @status New 2026-12-16 (Inkling p150 plan 1.2, host-modelable epilogue).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_INKLING_SWIGLU_CONSTANTS_H
#define FT_TT_INKLING_SWIGLU_CONSTANTS_H

#define FT_INKSW_K_ONE 0x3F800000u
#define FT_INKSW_K_TWO 0x40000000u
/* exp: log2(e); 1.5 * 2^23 (adding it rounds to an integer); ln2 split hi (8 bits clear) + lo; 1/k!. */
#define FT_INKSW_K_LOG2E 0x3FB8AA3Bu
#define FT_INKSW_K_MAGIC 0x4B400000u
#define FT_INKSW_K_LN2_HI 0x3F317200u
#define FT_INKSW_K_LN2_LO 0x35BFBE8Eu
#define FT_INKSW_K_EXP_C2 0x3F000000u
#define FT_INKSW_K_EXP_C3 0x3E2AAAABu
#define FT_INKSW_K_EXP_C4 0x3D2AAAABu
#define FT_INKSW_K_EXP_C5 0x3C088889u
#define FT_INKSW_K_EXP_C6 0x3AB60B61u
/* exp's input clamp, +-80 (the bits, and the float literal the SFPU compare immediate takes). */
#define FT_INKSW_K_EXP_LIMIT 0x42A00000u
#define FT_INKSW_EXP_LIMIT 80.0f
/* 1 / x seed: 0x7EF311C7 - bits(x). */
#define FT_INKSW_K_RECIP_SEED 0x7EF311C7u
/* tanh y = y (1 + y^2 (C3 + y^2 (C5 + y^2 (C7 + y^2 C9)))) below |y| 1/4. */
#define FT_INKSW_TAYLOR_BELOW 0.25f
#define FT_INKSW_K_TAYLOR_BELOW 0x3E800000u
#define FT_INKSW_K_TANH_C3 0xBEAAAAABu
#define FT_INKSW_K_TANH_C5 0x3E088889u
#define FT_INKSW_K_TANH_C7 0xBD5D0DD1u
#define FT_INKSW_K_TANH_C9 0x3CB327A4u
/* The caps: gate 4 (1/4, -8), up 25 (1/25 rounded, -50). */
#define FT_INKSW_K_QUARTER 0x3E800000u
#define FT_INKSW_K_FOUR 0x40800000u
#define FT_INKSW_K_MINUS_EIGHT 0xC1000000u
#define FT_INKSW_K_ONE_25TH 0x3D23D70Au
#define FT_INKSW_K_TWENTY_FIVE 0x41C80000u
#define FT_INKSW_K_MINUS_FIFTY 0xC2480000u

#endif /* FT_TT_INKLING_SWIGLU_CONSTANTS_H */
