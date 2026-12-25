/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_fpu_mm_probe.h
 * @brief Host half of the MVMUL inner-sum probe (kernels/fpu_mm_probe_compute.c): crafted bf16 operands whose
 *   16-term sums need 8-40 bits below the block's largest product, and candidate rules for how MVMUL forms those sums
 *   (exact or at B bits, truncated or nearest-even, the four fidelity phases apart or whole) and adds them to Dst. Pure
 *   host code (tests/test_fpu_mm_probe_model.c proves the rules are told apart; test_fpu_mm_probe_card.c runs it).
 *
 * @status Added 2026-12-24 (Inkling p150 build 17: does ikattn's FPU keep fp32 sums).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_FPU_MM_PROBE_H
#define FT_TT_FPU_MM_PROBE_H

#include <stdint.h>

#define FT_TT_FPU_MM_PROBE_ELEMENTS 1024u
/** 0 one block, 7-bit in0 (one SrcB phase); 1 one block, 8-bit in0 (two); 2 two blocks; 3 no dominant term; 4 / 5
 *  one nonzero full bf16 x bf16 product a 16-term sum (in both blocks / in block 0). */
#define FT_TT_FPU_MM_PROBE_PAIRS 6u
/** 0 in0 . in1 onto a clear Dst; 1 in1 + in0 . in1 (in1 copied into Dst first). */
#define FT_TT_FPU_MM_PROBE_OUTPUTS 2u

/** How a rule forms one 16-term sum. */
typedef enum ft_tt_fpu_mm_sum {
    FT_TT_FPU_MM_EXACT = 0, /* every product exact, the 32 terms and Dst's start in one fp32 rounding */
    FT_TT_FPU_MM_BLOCK = 1, /* each 16-term sum exact, then Dst = fp32(Dst + sum) */
    FT_TT_FPU_MM_TRUNC = 2, /* each product truncated to the grid B bits below the sum's largest, then as BLOCK */
    FT_TT_FPU_MM_RNE = 3    /* each product rounded nearest-even to that grid, then as BLOCK */
} ft_tt_fpu_mm_sum;

typedef struct ft_tt_fpu_mm_rule {
    ft_tt_fpu_mm_sum sum;
    unsigned bits;   /* B, for TRUNC / RNE */
    unsigned phases; /* 1: each fidelity phase's partial products a sum of their own (phase order 0..3) */
} ft_tt_fpu_mm_rule;

/**
 * Pair `pair`'s operands as bf16 words in tile (face) order: in0 feeds SrcB, in1 SrcA; the card computes in0 . in1.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
void ft_tt_fpu_mm_probe_inputs(unsigned pair, uint16_t *in0, uint16_t *in1);

/**
 * The rule's fp32 word for output `out` (0 or 1) of pair `pair` at tile element (row, column).
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
uint32_t ft_tt_fpu_mm_probe_predict(const ft_tt_fpu_mm_rule *rule, unsigned pair, unsigned out, unsigned row,
                                    unsigned column);

/**
 * How many of output tile `tile`'s 1024 fp32 words (face order) the rule predicts exactly.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
unsigned ft_tt_fpu_mm_probe_score(const ft_tt_fpu_mm_rule *rule, unsigned pair, unsigned out, const uint32_t *tile);

/** Index of tile element (row, column) in face order. */
unsigned ft_tt_fpu_mm_probe_index(unsigned row, unsigned column);

#endif /* FT_TT_FPU_MM_PROBE_H */
