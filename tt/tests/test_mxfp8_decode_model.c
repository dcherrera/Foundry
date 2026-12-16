/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_mxfp8_decode_model.c
 * @brief Inkling p150 plan 0.4, no card: the MXFP8 software decode, checked on the host before the card.
 *   - the bench's definition == the codec (ft_mxfp8_value) on every non-NaN byte x every scale 100..140;
 *   - the SFPU sequence modelled bit for bit (ft_tt_mxfp8_decode_model) == the definition on the same set, with
 *     code 0x80 unpacked as -0, as -inf (BFP4_B's -0 code reads -inf, spec §14) and as NaN;
 *   - each red build's model == its predicted values and DIFFERS from the definition;
 *   - the bench expectation of the GATE set == ft_mxfp8_expand_tiles() (the face-row -> scale mapping).
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 0.4).
 * @issues None
 * @todo None
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../convert/ft_mxfp8.h"
#include "ft_tt_mxfp8_decode.h"
#include "ft_tt_test_report.h"

#define TILES 64u

static uint32_t bits_of(float f)
{
    uint32_t b;

    memcpy(&b, &f, sizeof(b));
    return b;
}

/** What the BFP8_B unpack under exponent 127 gives for `byte` (code 0x80 as `special`). */
static float unpacked(uint8_t byte, float special)
{
    const float m = (float)(byte & 0x7Fu) / 64.0f;

    if (byte == 0x80u)
        return special;
    return (byte & 0x80u) ? -m : m;
}

int main(void)
{
    const float specials[3] = { -0.0f, -INFINITY, NAN };
    const ft_tt_mxfp8_decode_red reds[2] = { FT_TT_MXFP8_DECODE_RED_REBIAS, FT_TT_MXFP8_DECODE_RED_SUBNORMAL };
    size_t codec_bad = 0, model_bad[3] = { 0, 0, 0 }, red_bad[2] = { 0, 0 }, red_same[2] = { 0, 0 }, checked = 0;
    uint8_t *data = malloc((size_t)TILES * FT_TT_MXFP8_DECODE_DATA_BYTES);
    uint8_t *scales = malloc((size_t)TILES * FT_TT_MXFP8_DECODE_SCALE_BYTES);
    uint32_t *want = malloc((size_t)TILES * FT_TT_MXFP8_DECODE_TILE_VALUES * 4u);
    uint16_t *bf = malloc((size_t)TILES * FT_TT_MXFP8_DECODE_TILE_VALUES * 2u);
    uint16_t *codec = malloc((size_t)TILES * FT_TT_MXFP8_DECODE_TILE_VALUES * 2u);
    size_t bad;

    if (!data || !scales || !want || !bf || !codec)
        return 1;
    for (uint32_t u = 100u; u <= 140u; u++)
        for (uint32_t b = 0; b < 256u; b++) {
            const uint32_t def = ft_tt_mxfp8_decode_value((uint8_t)b, (uint8_t)u, FT_TT_MXFP8_DECODE_RED_NONE);
            uint32_t codec_bits;

            if ((b & 0x7Fu) == 0x7Fu)
                continue;
            checked++;
            codec_bits = bits_of(ft_mxfp8_value((uint8_t)b, (uint8_t)u));
            codec_bad += ((codec_bits & 0x7FFFFFFFu) == 0u ? 0u : codec_bits) != def;
            for (uint32_t s = 0; s < 3u; s++)
                model_bad[s] += ft_tt_mxfp8_decode_model(unpacked((uint8_t)b, specials[s]), (uint8_t)u,
                                                         FT_TT_MXFP8_DECODE_RED_NONE) != def;
            for (uint32_t r = 0; r < 2u; r++) {
                const uint32_t predicted = ft_tt_mxfp8_decode_value((uint8_t)b, (uint8_t)u, reds[r]);
                const uint32_t model = ft_tt_mxfp8_decode_model(unpacked((uint8_t)b, -INFINITY), (uint8_t)u, reds[r]);

                red_bad[r] += model != predicted;
                red_same[r] += model == def;
            }
        }
    ft_tt_test_check_fmt("definition == ft_mxfp8_value on every non-NaN byte x scale 100..140", codec_bad == 0u,
                         "%zu of %zu differ", codec_bad, checked);
    ft_tt_test_check_fmt("SFPU model == definition (0x80 unpacked -0)", model_bad[0] == 0u, "%zu differ", model_bad[0]);
    ft_tt_test_check_fmt("SFPU model == definition (0x80 unpacked -inf)", model_bad[1] == 0u, "%zu differ",
                         model_bad[1]);
    ft_tt_test_check_fmt("SFPU model == definition (0x80 unpacked NaN)", model_bad[2] == 0u, "%zu differ", model_bad[2]);
    ft_tt_test_check_fmt("RED rebias: model == predicted (x 2) and DIFFERS from the definition",
                         red_bad[0] == 0u && red_same[0] < checked, "%zu off prediction, %zu of %zu equal", red_bad[0],
                         red_same[0], checked);
    ft_tt_test_check_fmt("RED subnormal path off: model == predicted and DIFFERS from the definition",
                         red_bad[1] == 0u && red_same[1] < checked, "%zu off prediction, %zu of %zu equal", red_bad[1],
                         red_same[1], checked);

    ft_tt_mxfp8_decode_input(TILES, data, scales);
    ft_tt_mxfp8_decode_expect(data, scales, TILES, FT_TT_MXFP8_DECODE_RED_NONE, want);
    ft_tt_mxfp8_decode_to_bf16(want, TILES, bf);
    bad = (size_t)-1;
    if (ft_mxfp8_expand_tiles(data, scales, TILES, codec) == FT_MXFP8_OK) {
        bad = 0;
        for (size_t i = 0; i < (size_t)TILES * FT_TT_MXFP8_DECODE_TILE_VALUES; i++)
            bad += ((codec[i] & 0x7FFFu) == 0u ? 0u : codec[i]) != bf[i];
    }
    ft_tt_test_check_fmt("bench expectation of the GATE set == ft_mxfp8_expand_tiles (bf16, zeros +0)", bad == 0u,
                         "%zu differ", bad);
    free(data);
    free(scales);
    free(want);
    free(bf);
    free(codec);
    return ft_tt_test_finish();
}
