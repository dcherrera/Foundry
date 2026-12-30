/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ikres_ctl_cases.h
 * @brief U8, test_ikres_card.c's build-19 cases (included there, after the MIX cases; its harness and statics): the
 *   MIX outputs to the pool (kIrFlagPool) and the loop controller's gates with the FFN norm (kIrModeCtl).
 *   POOL: the strips are the plain MIX's bytes, the pool pieces are the outputs (bf16 of each == the strip) and
 *   near the fp32 mix (ft_ikr_mix_x FT_IKR_X_ALL). CTL at three and two pieces: >= 99.9% of outputs equal the kernel's
 *   order (ft_tt_ikres_steps_model.h ft_iks_ctl) and within 2^-8 of fp64; the red (the gain gate dropped) <= 50%.
 * @status New 2026-12-30 (build 19, plan 5.3e/f-6d).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_IKRES_CTL_CASES_H
#define FT_TT_IKRES_CTL_CASES_H

#define CTL_POOL_OUT 1u /* the outputs' pool vectors 1.. (the cases' rows are 5..15) */

/* MIX with and without kIrFlagPool on the same rows (g_mix32 picks the form). */
static void pool_case(const ft_tt_hardware_session *s, const char *label, uint32_t nr, uint32_t nq)
{
    ft_tt_op_ikres_common c = common(0u);
    ft_tt_op_operand q = operand(BANK_Q, Q_BASE), out = operand(BANK_POOL, OUT_BASE);
    uint32_t words[FT_TT_OP_IKRES_WORDS], rows[8];
    static uint16_t plain[4u * T * TILE_ELEMENTS], pooled[4u * T * TILE_ELEMENTS];
    static float f32[4u * E], got[E];
    const float *rp[8];
    double worst = 0.0;
    size_t same_bf = 0;
    const size_t bytes = (size_t)nq * T * TILE_BYTES;
    char text[200];
    int rc;

    for (uint32_t r = 0; r < nr; r++)
        rows[r] = 5u + (r * 3u) % 11u, rp[r] = g_vec[rows[r]];
    for (uint32_t j = 0; j < 4u * E; j++)
        g_q[j] = j < nq * E ? 0.8f * uni() : 0.0f;
    ft_ikr_mix_x(rp, (int)nr, g_q, (int)nq, (int)E, NULL, 1e-6f, FT_IKR_X_ALL, f32);
    ft_tt_op_ikres_build_queries(g_q, nq, T, g_q_tiles);
    rc = dev_write(s, BANK_Q, Q_BASE, g_q_tiles, sizeof(g_q_tiles)) |
         ft_tt_op_ikres_mix_words(&c, rows, nr, nq, &q, NULL, &out, T * TILE_BYTES, words);
    if (rc == FT_TT_OK)
        rc = run(s, words);
    if (rc == FT_TT_OK)
        rc = dev_read(s, BANK_POOL, OUT_BASE, plain, bytes);
    if (rc == FT_TT_OK)
        rc = ft_tt_op_ikres_mix_pool_words(&c, rows, nr, nq, &q, &out, T * TILE_BYTES, CTL_POOL_OUT, words);
    if (rc == FT_TT_OK)
        rc = run(s, words);
    if (rc == FT_TT_OK)
        rc = dev_read(s, BANK_POOL, OUT_BASE, pooled, bytes);
    snprintf(text, sizeof text, "%s: the strips are the plain MIX's bytes", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && memcmp(plain, pooled, bytes) == 0, "rc=%d", rc);
    for (uint32_t j = 0; j < nq && rc == FT_TT_OK; j++) {
        rc = get_vector(s, CTL_POOL_OUT + j, got);
        for (uint32_t i = 0; i < E; i++) {
            const uint16_t h = pooled[(size_t)j * T * TILE_ELEMENTS + (i / TILE_DIM) * TILE_ELEMENTS +
                                      ft_tt_tile_face_index(0, i % TILE_DIM)];

            same_bf += ft_bf16_from_float(got[i]) == h;
            worst = fmax(worst, fabs((double)got[i] - f32[j * E + i]) / (1.0 + fabs((double)f32[j * E + i])));
        }
    }
    snprintf(text, sizeof text, "%s: bf16 of every pooled value == its strip value", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && same_bf == (size_t)nq * E, "%zu of %u, rc=%d", same_bf, nq * E, rc);
    snprintf(text, sizeof text, "%s: the pooled values within %s of the fp32 mix", label, g_mix32 ? "2^-16" : "2^-12");
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && worst <= (g_mix32 ? 1.0 / 65536.0 : 1.0 / 4096.0), "max %.3g", worst);
}

/* forget then gain as one two-strip operand at V_BASE (bank 4). */
static int put_gates(const ft_tt_hardware_session *s, const float *f, const float *g)
{
    static uint16_t two[2u * T * TILE_ELEMENTS];

    strip_bf16(f, two);
    strip_bf16(g, two + (size_t)T * TILE_ELEMENTS);
    return dev_write(s, BANK_HIST, V_BASE, two, sizeof(two));
}

/* CTL on pool vectors 2 (x) and 3 (msg): g_mix32 picks three pieces or two. */
static void ctl_case(const ft_tt_hardware_session *s, const char *label, uint32_t red)
{
    const float eps = 1e-6f;
    ft_tt_op_ikres_common c = common(red);
    ft_tt_op_operand gates = operand(BANK_HIST, V_BASE), g = operand(BANK_Q, G_BASE), out = operand(BANK_POOL, OUT_BASE);
    const ft_iks_config cfg = {{FT_IKS_EXACT, 24}, 0u, FT_IKS_KIND_F32, 1};
    uint32_t words[FT_TT_OP_IKRES_WORDS];
    static float f[E], gn[E], model[E], got[E];
    double ss = 0.0, worst = 0.0, cv[E];
    size_t same = 0;
    char text[200];
    int rc;

    for (uint32_t i = 0; i < E; i++) {
        g_vec[2][i] = (i % 7u ? 3.0f : 40.0f) * uni(); /* the stream's scales, a few large */
        g_vec[3][i] = 2.0f * uni();
        f[i] = bf(4.0f * uni() + (i % 5u ? 0.0f : 3.0f)); /* tanh near 1 on a fifth: x's term nearly cancels */
        gn[i] = bf(3.0f * uni());
        g_gamma[i] = 1.0f + 0.3f * uni();
    }
    ft_iks_ctl(&cfg, g_vec[2], g_vec[3], f, gn, (int)E, g_mix32 ? 3 : 2, g_gamma, eps, (red & kIrRedCtlGain) != 0, model);
    for (uint32_t i = 0; i < E; i++) {
        cv[i] = (1.0 - tanh((double)f[i])) * (double)g_vec[2][i] + tanh((double)gn[i]) * (double)g_vec[3][i];
        ss += cv[i] * cv[i];
    }
    ft_tt_op_ikres_build_gamma(g_gamma, T, g_g_tiles);
    rc = ft_tt_op_ikres_ctl_words(&c, 2u, 3u, &gates, &g, &out, words);
    if (!g_model_only && rc == FT_TT_OK)
        rc = put_vector(s, 2u) | put_vector(s, 3u) | put_gates(s, f, gn) |
             dev_write(s, BANK_Q, G_BASE, g_g_tiles, sizeof(g_g_tiles));
    if (!g_model_only && rc == FT_TT_OK)
        rc = run(s, words);
    if (!g_model_only && rc == FT_TT_OK)
        rc = dev_read(s, BANK_POOL, OUT_BASE, g_strip, sizeof(g_strip));
    for (uint32_t i = 0; i < E; i++) { /* model only: the model in the card's place (its distance to fp64) */
        const double ref = cv[i] / sqrt(ss / E + (double)eps) * (double)g_gamma[i];

        got[i] = g_model_only ? model[i]
                              : ft_float_from_bf16(g_strip[(i / TILE_DIM) * TILE_ELEMENTS +
                                                           ft_tt_tile_face_index(0, i % TILE_DIM)]);
        same += got[i] == model[i];
        worst = fmax(worst, fabs((double)got[i] - ref) / (1.0 + fabs(ref)));
    }
    if (red) {
        snprintf(text, sizeof text, "%s: the red's outputs != the green model's on most (<= 50%% equal)", label);
        {
            static float green[E];

            ft_iks_ctl(&cfg, g_vec[2], g_vec[3], f, gn, (int)E, g_mix32 ? 3 : 2, g_gamma, eps, 0, green);
            same = 0;
            for (uint32_t i = 0; i < E; i++)
                same += got[i] == green[i];
        }
        ft_tt_test_check_fmt(text, rc == FT_TT_OK && same <= E / 2u, "%.1f%%, rc=%d", 100.0 * (double)same / E, rc);
        return;
    }
    snprintf(text, sizeof text, "%s: >= 99.9%% of outputs equal the kernel's order (ft_iks_ctl)", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && same >= (size_t)(0.999 * E), "%.3f%%, rc=%d", 100.0 * (double)same / E,
                         rc);
    snprintf(text, sizeof text, "%s: within 2^-8 of fp64 (relative to 1 + |x|)", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && worst <= 1.0 / 256.0, "max %.3g", worst);
}

static void ctl_cases(const ft_tt_hardware_session *s)
{
    for (g_mix32 = 0u; g_mix32 < 2u; g_mix32++) {
        ft_tt_test_step(g_mix32 ? "U8: MIX32 to the pool, CTL at three pieces" : "U8: MIX to the pool, CTL at h + m");
        if (!g_model_only) {
            pool_case(s, g_mix32 ? "POOL MIX32 7 rows, 1 query" : "POOL MIX 7 rows, 1 query", 7u, 1u);
            pool_case(s, g_mix32 ? "POOL MIX32 6 rows, 4 queries" : "POOL MIX 6 rows, 4 queries", 6u, 4u);
        }
        ctl_case(s, g_mix32 ? "CTL32" : "CTL", 0u);
        if (!g_model_only)
            ctl_case(s, g_mix32 ? "CTL32 red: the gain gate dropped" : "CTL red: the gain gate dropped",
                     kIrRedCtlGain);
    }
    if (!g_model_only) /* CTL's CB blocks are CONV's (j-20261230-11566: a CONV after CTL hung on CB_W's end) */
        conv_case(s, "CONV after CTL (one block size a CB)", 1, 0u);
    g_mix32 = 0u;
}

/* PRICE: CTL at both forms (after timing()'s cases). */
static void ctl_timing(const ft_tt_hardware_session *s)
{
    ft_tt_op_ikres_common c = common(0u);
    ft_tt_op_operand gates = operand(BANK_HIST, V_BASE), g = operand(BANK_Q, G_BASE), out = operand(BANK_POOL, OUT_BASE);
    uint32_t words[2][FT_TT_OP_IKRES_WORDS];
    int rc = ft_tt_op_ikres_ctl_words(&c, 2u, 3u, &gates, &g, &out, words[0]);

    c.mix32 = 1u;
    rc |= ft_tt_op_ikres_ctl_words(&c, 2u, 3u, &gates, &g, &out, words[1]);
    for (unsigned k = 0; k < 2u && rc == FT_TT_OK; k++) {
        double t0;

        rc = run(s, words[k]);
        t0 = now_ms();
        for (unsigned r = 0; r < 20u && rc == FT_TT_OK; r++)
            rc = run(s, words[k]);
        printf("      PRICE %-30s %.4f ms\n", k ? "CTL32 (three pieces)" : "CTL (h + m)", (now_ms() - t0) / 20.0);
    }
    ft_tt_test_check_fmt("CTL timing runs", rc == FT_TT_OK, "rc=%d", rc);
}

#endif /* FT_TT_IKRES_CTL_CASES_H */
