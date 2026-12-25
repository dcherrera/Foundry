/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_fpu_mm_probe_model.c
 * @brief The MVMUL probe's inputs tell its rules apart (no card): no two candidate rules predict the same words over
 *   every pair and output, unless both lie past fp32's reach (B > 26 bits of the same kind, or such a B and the exact
 *   16-term sum). FT_TT_FPU_MM_PROBE_RED leaves one term a sum, so every rule agrees and this must fail.
 * @status Added 2026-12-24 (Inkling p150 build 17).
 * @issues None
 * @todo None
 */
#include "ft_tt_fpu_mm_rules.h"
#include "ft_tt_test_report.h"

#include <stdlib.h>
#include <string.h>

#define WORDS (FT_TT_FPU_MM_PROBE_PAIRS * FT_TT_FPU_MM_PROBE_OUTPUTS * FT_TT_FPU_MM_PROBE_ELEMENTS)

static uint32_t g_pred[FT_TT_FPU_MM_RULES][WORDS];

/* both rules past fp32's reach: their words may agree */
static int allowed_tie(const ft_tt_fpu_mm_rule *a, const ft_tt_fpu_mm_rule *b)
{
    const int wa = a->sum >= FT_TT_FPU_MM_TRUNC, wb = b->sum >= FT_TT_FPU_MM_TRUNC;

    if (a->phases != b->phases)
        return 0;
    if (wa && wb)
        return a->bits > 26u && b->bits > 26u;
    if (wa && b->sum == FT_TT_FPU_MM_BLOCK)
        return a->bits > 26u;
    if (wb && a->sum == FT_TT_FPU_MM_BLOCK)
        return b->bits > 26u;
    return 0;
}

int main(void)
{
    static ft_tt_fpu_mm_rule rules[FT_TT_FPU_MM_RULES];
    const unsigned n = ft_tt_fpu_mm_rules(rules);
    unsigned a, b, ties = 0;

    ft_tt_test_step("MVMUL probe model: %u candidate rules over %u pairs x %u outputs", n, FT_TT_FPU_MM_PROBE_PAIRS,
                    FT_TT_FPU_MM_PROBE_OUTPUTS);
    for (a = 0; a < n; a++)
        for (unsigned p = 0; p < FT_TT_FPU_MM_PROBE_PAIRS; p++)
            for (unsigned o = 0; o < FT_TT_FPU_MM_PROBE_OUTPUTS; o++)
                for (unsigned r = 0; r < 32u; r++)
                    for (unsigned c = 0; c < 32u; c++)
                        g_pred[a][(p * FT_TT_FPU_MM_PROBE_OUTPUTS + o) * FT_TT_FPU_MM_PROBE_ELEMENTS +
                                  ft_tt_fpu_mm_probe_index(r, c)] = ft_tt_fpu_mm_probe_predict(&rules[a], p, o, r, c);
    for (a = 0; a < n; a++)
        for (b = a + 1u; b < n; b++)
            if (memcmp(g_pred[a], g_pred[b], sizeof g_pred[a]) == 0 && !allowed_tie(&rules[a], &rules[b])) {
                char na[64], nb[64];

                ft_tt_fpu_mm_rule_name(&rules[a], na, sizeof na);
                ft_tt_fpu_mm_rule_name(&rules[b], nb, sizeof nb);
                if (ties++ < 8u)
                    printf("  tie: %s == %s\n", na, nb);
            }
    ft_tt_test_check_fmt("no two rules within fp32's reach predict the same words", ties == 0u, "%u ties", ties);
    return ft_tt_test_finish();
}
