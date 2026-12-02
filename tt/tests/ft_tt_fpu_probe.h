/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_fpu_probe.h
 * @brief Host half of the FPU precision probe (kernels/fpu_probe_compute.c): the crafted Float32
 *   inputs, and a classifier that scores each output tile against candidate rules for what the
 *   unpack, the FPU add / multiply and the pack keep. Pure host code (tests/test_fpu_probe_model.c
 *   proves every candidate is told apart; tests/test_fpu_probe_card.c runs it on the card).
 *
 * @status Added 2026-11-27 (GDN state round bias diagnosis).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_FPU_PROBE_H
#define FT_TT_FPU_PROBE_H

#include <stdint.h>

/** Elements in one 32x32 Float32 tile. */
#define FT_TT_FPU_PROBE_TILE_ELEMENTS 1024u
/** Input tile pairs: 0 Tf32-exact operands, 1 A with low bits, 2 A with an odd Tf32 mantissa. */
#define FT_TT_FPU_PROBE_PAIRS 3u
/** Output tiles a pair, in fpu_probe_compute.c's order. */
#define FT_TT_FPU_PROBE_OUTPUTS 5u

/** The outputs, in the kernel's order. */
typedef enum ft_tt_fpu_probe_output {
    FT_TT_FPU_PROBE_ADD = 0,
    FT_TT_FPU_PROBE_MUL_AB = 1,
    FT_TT_FPU_PROBE_MUL_BA = 2,
    FT_TT_FPU_PROBE_COPY_A = 3,
    FT_TT_FPU_PROBE_ADD_BIASED = 4
} ft_tt_fpu_probe_output;

/** A candidate rule: the output word for inputs a, b (fp32 bits). */
typedef uint32_t (*ft_tt_fpu_probe_rule_fn)(uint32_t a, uint32_t b);

typedef struct ft_tt_fpu_probe_rule {
    const char *name;
    ft_tt_fpu_probe_output output;
    ft_tt_fpu_probe_rule_fn predict;
} ft_tt_fpu_probe_rule;

/**
 * The candidate rules, every output's together.
 *
 * @param out_count  receives the number of rules
 * @return           the table (static storage)
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
const ft_tt_fpu_probe_rule *ft_tt_fpu_probe_rules(unsigned *out_count);

/**
 * Fill pair `pair`'s A and B tiles (fp32 bits, FT_TT_FPU_PROBE_TILE_ELEMENTS each).
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
void ft_tt_fpu_probe_inputs(unsigned pair, uint32_t *a, uint32_t *b);

/**
 * How many elements of output tile `out` (pair `pair`) a rule predicts exactly. ADD_BIASED is
 * scored against the card's own ADD tile, passed as `add_tile`.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
unsigned ft_tt_fpu_probe_score(const ft_tt_fpu_probe_rule *rule, unsigned pair, const uint32_t *out,
                               const uint32_t *add_tile);

#endif /* FT_TT_FPU_PROBE_H */
