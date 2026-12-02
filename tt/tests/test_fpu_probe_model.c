/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_fpu_probe_model.c
 * @brief Off-hardware acceptance of the FPU precision probe's host half (ft_tt_fpu_probe.h): the
 *   crafted inputs tell every candidate rule apart. Outputs synthesized under each rule score all
 *   3,072 elements for that rule and fewer for every other rule of the same output; the biased add
 *   scores only against add + 0x1000. Build with -DFT_TT_FPU_PROBE_RED (degenerate inputs) to see
 *   the rules collapse.
 *
 * @status Added 2026-11-27 (GDN state round bias diagnosis).
 * @issues None
 * @todo None
 */
#include <stdint.h>
#include <stdio.h>

#include "ft_tt_fpu_probe.h"
#include "ft_tt_test_report.h"

#define TOTAL (FT_TT_FPU_PROBE_PAIRS * FT_TT_FPU_PROBE_TILE_ELEMENTS)

static uint32_t g_out[FT_TT_FPU_PROBE_PAIRS][FT_TT_FPU_PROBE_TILE_ELEMENTS];
static uint32_t g_add[FT_TT_FPU_PROBE_PAIRS][FT_TT_FPU_PROBE_TILE_ELEMENTS];

static void synthesize(const ft_tt_fpu_probe_rule *rule)
{
    uint32_t a[FT_TT_FPU_PROBE_TILE_ELEMENTS], b[FT_TT_FPU_PROBE_TILE_ELEMENTS];

    for (unsigned pair = 0; pair < FT_TT_FPU_PROBE_PAIRS; pair++) {
        ft_tt_fpu_probe_inputs(pair, a, b);
        for (unsigned i = 0; i < FT_TT_FPU_PROBE_TILE_ELEMENTS; i++)
            g_out[pair][i] = rule->predict(a[i], b[i]);
    }
}

static unsigned score_all(const ft_tt_fpu_probe_rule *rule)
{
    unsigned hits = 0;

    for (unsigned pair = 0; pair < FT_TT_FPU_PROBE_PAIRS; pair++)
        hits += ft_tt_fpu_probe_score(rule, pair, g_out[pair], g_add[pair]);
    return hits;
}

static void test_rules_are_told_apart(void)
{
    unsigned count;
    const ft_tt_fpu_probe_rule *rules = ft_tt_fpu_probe_rules(&count);

    ft_tt_test_step("every candidate rule is told apart by the inputs");
    for (unsigned x = 0; x < count; x++) {
        if (rules[x].output == FT_TT_FPU_PROBE_ADD_BIASED)
            continue;
        synthesize(&rules[x]);
        ft_tt_test_check_fmt(rules[x].name, score_all(&rules[x]) == TOTAL, "%u of %u",
                             score_all(&rules[x]), TOTAL);
        for (unsigned y = 0; y < count; y++) {
            char what[160];
            unsigned hits;

            if (y == x || rules[y].output != rules[x].output)
                continue;
            hits = score_all(&rules[y]);
            snprintf(what, sizeof(what), "  '%s' output is not '%s'", rules[x].name, rules[y].name);
            ft_tt_test_check_fmt(what, hits < TOTAL, "%u of %u", hits, TOTAL);
        }
    }
}

static void test_biased_add(void)
{
    unsigned count;
    const ft_tt_fpu_probe_rule *rules = ft_tt_fpu_probe_rules(&count);
    const ft_tt_fpu_probe_rule *biased = NULL, *add = NULL;

    for (unsigned r = 0; r < count; r++) {
        if (rules[r].output == FT_TT_FPU_PROBE_ADD_BIASED)
            biased = &rules[r];
        if (rules[r].output == FT_TT_FPU_PROBE_ADD && add == NULL)
            add = &rules[r];
    }
    ft_tt_test_step("the biased add is scored against the card's own add + 0x1000");
    ft_tt_test_check("the table has a biased-add rule", biased != NULL && add != NULL, "");
    if (biased == NULL || add == NULL)
        return;
    synthesize(add);
    for (unsigned pair = 0; pair < FT_TT_FPU_PROBE_PAIRS; pair++)
        for (unsigned i = 0; i < FT_TT_FPU_PROBE_TILE_ELEMENTS; i++) {
            g_add[pair][i] = g_out[pair][i];
            g_out[pair][i] += 0x1000u;
        }
    ft_tt_test_check_fmt("add + 0x1000 scores every element", score_all(biased) == TOTAL, "%u",
                         score_all(biased));
    for (unsigned pair = 0; pair < FT_TT_FPU_PROBE_PAIRS; pair++)
        for (unsigned i = 0; i < FT_TT_FPU_PROBE_TILE_ELEMENTS; i++)
            g_out[pair][i] = g_add[pair][i];
    ft_tt_test_check_fmt("an unbiased copy scores none", score_all(biased) == 0u, "%u",
                         score_all(biased));
}

int main(void)
{
    ft_tt_test_step("FPU precision probe — host half (off-hardware)");
    test_rules_are_told_apart();
    test_biased_add();
    return ft_tt_test_finish();
}
