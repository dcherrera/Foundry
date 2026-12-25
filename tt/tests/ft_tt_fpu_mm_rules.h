/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_fpu_mm_rules.h
 * @brief The MVMUL probe's candidate rule list, shared by its model and card tests (ft_tt_fpu_mm_probe.h).
 * @status Added 2026-12-24 (Inkling p150 build 17).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_FPU_MM_RULES_H
#define FT_TT_FPU_MM_RULES_H

#include "ft_tt_fpu_mm_probe.h"

#include <stdio.h>

#define FT_TT_FPU_MM_MIN_BITS 8u
#define FT_TT_FPU_MM_MAX_BITS 40u
/* EXACT, BLOCK x 2 phase modes, (TRUNC, RNE) x B x 2 phase modes */
#define FT_TT_FPU_MM_RULES (1u + 2u + 2u * (FT_TT_FPU_MM_MAX_BITS - FT_TT_FPU_MM_MIN_BITS + 1u) * 2u)

static inline unsigned ft_tt_fpu_mm_rules(ft_tt_fpu_mm_rule *rules)
{
    unsigned n = 0, p, b, s;

    rules[n++] = (ft_tt_fpu_mm_rule){FT_TT_FPU_MM_EXACT, 0u, 0u};
    for (p = 0; p < 2u; p++)
        rules[n++] = (ft_tt_fpu_mm_rule){FT_TT_FPU_MM_BLOCK, 0u, p};
    for (s = FT_TT_FPU_MM_TRUNC; s <= FT_TT_FPU_MM_RNE; s++)
        for (p = 0; p < 2u; p++)
            for (b = FT_TT_FPU_MM_MIN_BITS; b <= FT_TT_FPU_MM_MAX_BITS; b++)
                rules[n++] = (ft_tt_fpu_mm_rule){(ft_tt_fpu_mm_sum)s, b, p};
    return n;
}

static inline void ft_tt_fpu_mm_rule_name(const ft_tt_fpu_mm_rule *rule, char *name, size_t size)
{
    static const char *const sums[4] = {"exact (one rounding)", "16-term sums exact", "truncated at", "nearest at"};

    if (rule->sum == FT_TT_FPU_MM_TRUNC || rule->sum == FT_TT_FPU_MM_RNE)
        (void)snprintf(name, size, "%s %u bits%s", sums[rule->sum], rule->bits, rule->phases ? ", phases apart" : "");
    else
        (void)snprintf(name, size, "%s%s", sums[rule->sum], rule->phases ? ", phases apart" : "");
}

#endif /* FT_TT_FPU_MM_RULES_H */
