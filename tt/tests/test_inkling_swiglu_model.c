/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_inkling_swiglu_model.c
 * @brief Off-hardware check of tests/ft_tt_inkling_swiglu_model.h: the modelled SFPU act against the exact act in
 *   double over the epilogue's input range, in both SFPMAD rounding modes (each within a few fp32 ulp, far under
 *   the bf16 output's half ulp); the two modes differ somewhere (so the card probe can tell them apart); a red (a
 *   Taylor coefficient off by one ulp) changes the answer.
 *
 *   cc -std=c99 -O2 -I.. test_inkling_swiglu_model.c -lm -o build/test_inkling_swiglu_model
 *
 * @status New 2026-12-16 (Inkling p150 plan 1.2).
 * @issues None
 * @todo None
 */
#include <math.h>
#include <stdio.h>

#include "ft_tt_inkling_swiglu_model.h"

static int checks, failures;

static void check(int ok, const char *what)
{
    checks++;
    failures += !ok;
    printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}

static uint32_t g_state = 99u;

static float uniform(void)
{
    g_state = g_state * 1664525u + 1013904223u;
    return (float)(g_state >> 8) / (float)(1u << 24);
}

static double exact_act(float g, float u)
{
    return 4.0 * tanh((double)g / 4.0) * (1.0 / (1.0 + exp(-(double)g))) * 25.0 * tanh((double)u / 25.0);
}

int main(void)
{
    double worst[FT_INKSW_MAD_MODES] = { 0.0, 0.0 };
    size_t differ = 0u, probe_differ = 0u;

    printf("== model act vs exact (|g'|, |u'| up to 60, T = 1) ==\n");
    for (int n = 0; n < 200000; n++) {
        const float span = (n % 4 == 0) ? 0.5f : (n % 4 == 1 ? 6.0f : (n % 4 == 2 ? 30.0f : 60.0f));
        const float g = (uniform() * 2.0f - 1.0f) * span, u = (uniform() * 2.0f - 1.0f) * span;
        const double want = exact_act(g, u);
        uint32_t got[FT_INKSW_MAD_MODES];

        for (int m = 0; m < FT_INKSW_MAD_MODES; m++) {
            const double scale = fmax(fabs(want), 1e-30);

            got[m] = ft_inksw_model_act(ft_inksw_model_bits(g), ft_inksw_model_bits(u), FT_INKSW_K_ONE,
                                        (ft_inksw_mad_mode)m);
            worst[m] = fmax(worst[m], fabs((double)ft_inksw_model_float(got[m]) - want) / scale);
        }
        differ += got[0] != got[1];
        probe_differ += ft_inksw_model_probe(ft_inksw_model_bits(g), ft_inksw_model_bits(u), 0u, FT_INKSW_MAD_FUSED) !=
                        ft_inksw_model_probe(ft_inksw_model_bits(g), ft_inksw_model_bits(u), 0u, FT_INKSW_MAD_TWO_ROUNDINGS);
    }
    printf("        worst relative error: fused %.3g, two roundings %.3g; act differs between modes on %zu, "
           "the probe on %zu of 200000\n", worst[0], worst[1], differ, probe_differ);
    check(worst[0] < 4e-6 && worst[1] < 4e-6, "both modes within 4e-6 relative of the exact act (bf16 half ulp 2e-3)");
    check(probe_differ > 1000u, "the probe g * u + g tells the two roundings apart");

    printf("== T scales the inputs ==\n");
    {
        const uint32_t t = ft_inksw_model_bits(1e-3f);
        const uint32_t a = ft_inksw_model_act(ft_inksw_model_bits(2000.0f), ft_inksw_model_bits(-1500.0f), t,
                                              FT_INKSW_MAD_FUSED);

        check(fabs((double)ft_inksw_model_float(a) - exact_act(2.0f, -1.5f)) < 1e-5,
              "T 1e-3 on (2000, -1500) == act(2, -1.5)");
    }
    printf("== saturation and signs ==\n");
    check(ft_inksw_model_float(ft_inksw_model_act(ft_inksw_model_bits(-200.0f), ft_inksw_model_bits(5.0f),
                                                  FT_INKSW_K_ONE, FT_INKSW_MAD_FUSED)) <= 0.0f &&
              fabs((double)ft_inksw_model_float(ft_inksw_model_act(ft_inksw_model_bits(-200.0f),
                                                                    ft_inksw_model_bits(5.0f), FT_INKSW_K_ONE,
                                                                    FT_INKSW_MAD_FUSED))) < 1e-30,
          "g' = -200: sigmoid ~ 0 (clamped exp stays normal), act ~ -0");
    check(fabs((double)ft_inksw_model_float(ft_inksw_model_act(ft_inksw_model_bits(200.0f), ft_inksw_model_bits(200.0f),
                                                               FT_INKSW_K_ONE, FT_INKSW_MAD_FUSED)) - 100.0) < 1e-4,
          "g' = u' = 200: 4 * 1 * 25");
    printf("== red: a Taylor coefficient one ulp off changes the answer ==\n");
    {
        size_t changed = 0u;

        for (int n = 0; n < 2000; n++) {
            const float g = (uniform() * 2.0f - 1.0f) * 0.9f, u = (uniform() * 2.0f - 1.0f) * 5.0f;
            const uint32_t y = ft_inksw_model_mad(ft_inksw_model_bits(u), FT_INKSW_K_ONE_25TH, 0u, FT_INKSW_MAD_FUSED);
            const uint32_t y2 = ft_inksw_model_mad(y, y, 0u, FT_INKSW_MAD_FUSED);
            const uint32_t good = ft_inksw_model_mad(y2, FT_INKSW_K_TANH_C9, FT_INKSW_K_TANH_C7, FT_INKSW_MAD_FUSED);
            const uint32_t bad = ft_inksw_model_mad(y2, FT_INKSW_K_TANH_C9, FT_INKSW_K_TANH_C7 + 1u, FT_INKSW_MAD_FUSED);

            (void)g;
            changed += good != bad;
        }
        check(changed > 0u, "C7 + 1 ulp changes an intermediate (the model is sensitive at the bit level)");
    }
    printf("\n%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
