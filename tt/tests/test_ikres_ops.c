/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ikres_ops.c
 * @brief Off-hardware: the ikres host half (ft_tt_op_ikres.h) against its device half (resident_ikres_protocol.h): the
 *   words decode to what was encoded, a refused shape is refused, a pool vector round-trips exactly, the queries and
 *   gamma land where the reader reads them, the circular buffers fit the arena at Inkling's width.
 * @status New 2026-12-24.
 * @issues None
 * @todo None
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../convert/ft_float_convert.h"
#include "../ft_tt_op_ikres.h"
#include "../ft_tt_op_l1_layout.h"
#include "../ft_tt_tilize.h"
#include "../kernels/resident_ikres_protocol.h"
#include "ft_tt_test_report.h"

#define T 72u
#define E (T * 32u)

static uint16_t g_tiles[3u * T * 1024u];
static float g_x[2u * E], g_y[E];
static unsigned char g_cb[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];

int main(void)
{
    ft_tt_op_ikres_common c;
    ft_tt_op_operand a = {3, 4, 0x1000u, 2048u}, b = {5, 6, 0x2000u, 2048u}, h = {7, 8, 0x3000u, 2048u};
    uint32_t w[FT_TT_OP_IKRES_WORDS], rows[7] = {9, 1, 2, 3, 4, 5, 255};
    const uint32_t order[3] = {2, 0, 1}, bad[3] = {0, 0, 1};
    ft_tt_launch_cb_entry placed[FT_TT_OP_IKRES_CB_COUNT];
    ft_tt_op_ikres_residency r = {T};
    fir_shape s;
    uint64_t mask = 0;
    size_t wrong = 0;

    ft_tt_test_step("ikres words, layouts and circular buffers");
    memset(&c, 0, sizeof(c));
    c.strip_tiles = T;
    c.constants = a;
    c.pool = b;
    c.self_x = 11, c.self_y = 12;
    ft_tt_test_check("CONV words encode", ft_tt_op_ikres_conv_words(&c, 3, 4, 1, &a, &b, &h, order, w) == FT_TT_OK, "");
    s = fir_decode(w);
    ft_tt_test_check_fmt("CONV decodes", s.mode == kIrModeConv && s.flags == kIrFlagResidual && s.strip_tiles == T &&
                                             s.dense_tiles == 3u && s.self_x == 11u && s.self_y == 12u &&
                                             fir_shape_is_valid(&s) && (w[kIrRows] & 0xFFu) == 3u &&
                                             ((w[kIrRows] >> 8) & 0xFFu) == 4u && (w[kIrOrder] & 0xFFu) == 2u,
                         "mode %u flags %u", s.mode, s.flags);
    ft_tt_test_check("a repeated history row is refused", ft_tt_op_ikres_conv_words(&c, 3, 4, 1, &a, &b, &h, bad, w) == FT_TT_EINVAL, "");
    {
        /* the counter form names the byte form's rows at every step; every other word is the byte form's */
        uint32_t wb[FT_TT_OP_IKRES_WORDS], step, k, same = 0u, rows_ok = 0u;

        for (step = 0u; step < 7u; step++) {
            const uint32_t ord[3] = { step % 3u, (step + 1u) % 3u, (step + 2u) % 3u };

            if (ft_tt_op_ikres_conv_words(&c, 3, 4, 1, &a, &b, &h, ord, wb) != FT_TT_OK ||
                ft_tt_op_ikres_conv_words_at(&c, 3, 4, 1, &a, &b, &h, step + 3000000u, w) != FT_TT_OK)
                break;
            for (k = 0u; k < 3u; k++)
                rows_ok += fir_order_row(w[kIrOrder], k) == fir_order_row(wb[kIrOrder], k) &&
                           fir_order_row(wb[kIrOrder], k) == ord[k];
            wb[kIrOrder] = w[kIrOrder];
            same += memcmp(w, wb, sizeof(wb)) == 0;
        }
        ft_tt_test_check_fmt("CONV counter form names the byte form's rows", rows_ok == 21u && same == 7u,
                             "rows %u of 21, words %u of 7", rows_ok, same);
        ft_tt_test_check("CONV counter form moves by one a step",
                         ft_tt_op_ikres_conv_words_at(&c, 3, 4, 1, &a, &b, &h, 41u, wb) == FT_TT_OK &&
                             ft_tt_op_ikres_conv_words_at(&c, 3, 4, 1, &a, &b, &h, 42u, w) == FT_TT_OK &&
                             w[kIrOrder] == wb[kIrOrder] + 1u, "");
        ft_tt_test_check("a step past 2^31 is refused",
                         ft_tt_op_ikres_conv_words_at(&c, 3, 4, 1, &a, &b, &h, FIR_ORDER_COUNTER, w) == FT_TT_EINVAL, "");
    }
    ft_tt_test_check("MIX words encode", ft_tt_op_ikres_mix_words(&c, rows, 7, 3, &a, &h, &b, T * 2048u, w) == FT_TT_OK, "");
    s = fir_decode(w);
    ft_tt_test_check_fmt("MIX decodes", s.mode == kIrModeMix && s.flags == kIrFlagNorm && s.nq == 3u && s.nr == 7u &&
                                            fir_shape_is_valid(&s) && fir_row(w, 0) == 9u && fir_row(w, 4) == 4u &&
                                            fir_row(w, 6) == 255u,
                         "nq %u nr %u", s.nq, s.nr);
    c.mix32 = 1u;
    ft_tt_test_check("MIX32 words encode", ft_tt_op_ikres_mix_words(&c, rows, 7, 3, &a, &h, &b, T * 2048u, w) == FT_TT_OK, "");
    s = fir_decode(w);
    ft_tt_test_check_fmt("MIX32 decodes with its flag", s.flags == (kIrFlagNorm | kIrFlagMix32) && fir_shape_is_valid(&s),
                         "flags %u", s.flags);
    c.mix32 = 2u;
    ft_tt_test_check("mix32 = 2 is refused", ft_tt_op_ikres_mix_words(&c, rows, 7, 3, &a, &h, &b, T * 2048u, w) == FT_TT_EINVAL, "");
    c.mix32 = 0u;
    ft_tt_test_check("a CONV with the mix32 flag is invalid",
                     (ft_tt_op_ikres_conv_words(&c, 3, 4, 1, &a, &b, &h, order, w), w[kIrMode] |= (uint32_t)kIrFlagMix32 << 8,
                      s = fir_decode(w), !fir_shape_is_valid(&s)), "");
    ft_tt_test_check("nine rows are refused", ft_tt_op_ikres_mix_words(&c, rows, 9, 1, &a, NULL, &b, 0, w) == FT_TT_EINVAL, "");
    ft_tt_test_check("outputs closer than a strip are refused", ft_tt_op_ikres_mix_words(&c, rows, 2, 2, &a, NULL, &b, 2048u, w) == FT_TT_EINVAL, "");
    ft_tt_test_check("MIX to the pool encodes",
                     ft_tt_op_ikres_mix_pool_words(&c, rows, 6, 4, &a, &b, T * 2048u, 20u, w) == FT_TT_OK, "");
    s = fir_decode(w);
    ft_tt_test_check_fmt("MIX to the pool decodes (flag, no norm, outputs from 20)",
                         s.mode == kIrModeMix && s.flags == kIrFlagPool && s.pool_out == 20u && s.nq == 4u &&
                             fir_shape_is_valid(&s) && s.self_x == 11u,
                         "flags %u pool %u", s.flags, s.pool_out);
    ft_tt_test_check("a pool output among the rows is refused",
                     ft_tt_op_ikres_mix_pool_words(&c, rows, 6, 4, &a, &b, T * 2048u, 2u, w) == FT_TT_EINVAL, "");
    ft_tt_test_check("a MIX with both the norm and the pool is invalid",
                     (ft_tt_op_ikres_mix_pool_words(&c, rows, 6, 1, &a, &b, T * 2048u, 20u, w),
                      w[kIrMode] |= (uint32_t)kIrFlagNorm << 8, s = fir_decode(w), !fir_shape_is_valid(&s)), "");
    ft_tt_test_check("CTL words encode", ft_tt_op_ikres_ctl_words(&c, 30u, 31u, &a, &h, &b, w) == FT_TT_OK, "");
    s = fir_decode(w);
    ft_tt_test_check_fmt("CTL decodes (x 30, msg 31, gates, gamma, out)",
                         s.mode == kIrModeCtl && s.flags == 0u && fir_shape_is_valid(&s) && (w[kIrRows] & 0xFFu) == 30u &&
                             ((w[kIrRows] >> 8) & 0xFFu) == 31u && w[kIrABase] == a.address &&
                             w[kIrBBase] == h.address && w[kIrCBase] == b.address,
                         "mode %u flags %u", s.mode, s.flags);
    c.mix32 = 1u;
    {
        const int encoded = ft_tt_op_ikres_ctl_words(&c, 30u, 31u, &a, &h, &b, w) == FT_TT_OK;

        s = fir_decode(w);
        ft_tt_test_check_fmt("CTL at three pieces carries the mix32 flag",
                             encoded && s.flags == kIrFlagMix32 && fir_shape_is_valid(&s), "flags %u", s.flags);
    }
    c.mix32 = 0u;
    ft_tt_test_check("a CTL with the norm flag is invalid",
                     (ft_tt_op_ikres_ctl_words(&c, 30u, 31u, &a, &h, &b, w), w[kIrMode] |= (uint32_t)kIrFlagNorm << 8,
                      s = fir_decode(w), !fir_shape_is_valid(&s)), "");
    for (uint32_t i = 0; i < 2u * E; i++)
        g_x[i] = ldexpf((float)((i * 2654435761u) % 1000003u) / 1000003.0f - 0.5f, (int)(i % 40u) - 20);
    ft_tt_op_ikres_build_vector(g_x, T, g_tiles);
    ft_tt_op_ikres_read_vector(g_tiles, T, g_y);
    for (uint32_t i = 0; i < E; i++)
        wrong += memcmp(&g_x[i], &g_y[i], sizeof(float)) != 0;
    ft_tt_test_check_fmt("a pool vector round-trips exactly", wrong == 0u, "%zu of %u differ", wrong, E);
    ft_tt_test_check("value 1000 is dense tile 0 row 31 column 8", g_tiles[ft_tt_tile_face_index(31, 8)] == ft_bf16_from_float(g_x[1000]), "");
    ft_tt_op_ikres_build_queries(g_x, 2, T, g_tiles);
    { /* query 1 is the second dense three-piece vector: tiles 9-17 at E = 2304 (dt = 3); its value 33 is dense tile 0
       * row 1 column 1 of each piece, the three pieces summing to it exactly */
        const size_t q1 = 9u * 1024u, at = ft_tt_tile_face_index(1, 1);
        const float sum = (ft_float_from_bf16(g_tiles[q1 + at]) + ft_float_from_bf16(g_tiles[q1 + 3u * 1024u + at])) +
                          ft_float_from_bf16(g_tiles[q1 + 6u * 1024u + at]);

        ft_tt_test_check("query 1's value 33 is its dense tile 0 row 1 column 1, its pieces summing to it exactly",
                         g_tiles[q1 + at] == ft_bf16_from_float(g_x[E + 33u]) && memcmp(&sum, &g_x[E + 33u], sizeof(float)) == 0,
                         "");
    }
    ft_tt_test_check_fmt("the circular buffers fit the arena",
                         ft_tt_op_ikres_place_cbs(&r, placed, g_cb, sizeof(g_cb), &mask) == FT_TT_OK &&
                             ft_tt_op_ikres_l1_bytes(&r) <= (size_t)(FT_TT_OP_CB_ARENA_END - FT_TT_OP_CB_ARENA_BASE),
                         "%zu bytes of %u", ft_tt_op_ikres_l1_bytes(&r),
                         (unsigned)(FT_TT_OP_CB_ARENA_END - FT_TT_OP_CB_ARENA_BASE));
    return ft_tt_test_finish();
}
