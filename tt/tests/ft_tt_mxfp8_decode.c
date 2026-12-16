/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_mxfp8_decode.c
 * @brief Host half of the MXFP8 software decode bench (see ft_tt_mxfp8_decode.h).
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 0.4).
 * @issues None
 * @todo None
 */

#include "ft_tt_mxfp8_decode.h"

#include <math.h>
#include <string.h>

static uint32_t bits_of(float f)
{
    uint32_t b;

    memcpy(&b, &f, sizeof(b));
    return b;
}

static float float_of(uint32_t b)
{
    float f;

    memcpy(&f, &b, sizeof(f));
    return f;
}

/** Zeros of either sign as +0: the card's convention for these values. */
static uint32_t plus_zero(uint32_t bits)
{
    return (bits & 0x7FFFFFFFu) == 0u ? 0u : bits;
}

void ft_tt_mxfp8_decode_input(uint32_t tiles, uint8_t *data, uint8_t *scales)
{
    uint32_t state = 0x2545F491u;

    for (size_t i = 0; i < (size_t)tiles * FT_TT_MXFP8_DECODE_DATA_BYTES; i++) {
        uint8_t byte;

        do {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            byte = (uint8_t)(state >> 24);
        } while ((byte & 0x7Fu) == 0x7Fu);
        data[i] = byte;
    }
    for (size_t r = 0; r < (size_t)tiles * FT_TT_MXFP8_DECODE_SCALE_BYTES; r++)
        scales[r] = (uint8_t)(100u + r % 41u);
}

uint32_t ft_tt_mxfp8_decode_value(uint8_t byte, uint8_t scale, ft_tt_mxfp8_decode_red red)
{
    const uint32_t e = (byte >> 3) & 15u, m = byte & 7u;
    const int u = (int)scale + (red == FT_TT_MXFP8_DECODE_RED_U_PLUS_1 ? 1 : 0);
    double v;

    if (e == 0u)
        v = red == FT_TT_MXFP8_DECODE_RED_SUBNORMAL ? ldexp(1.0 + m / 8.0, -7) : ldexp((double)m, -9);
    else
        v = ldexp(1.0 + m / 8.0, (int)e - 7);
    if (red == FT_TT_MXFP8_DECODE_RED_REBIAS)
        v *= 2.0;
    v = ldexp(v, u - 127);
    if (byte & 0x80u)
        v = -v;
    return plus_zero(bits_of((float)v));
}

uint32_t ft_tt_mxfp8_decode_model(float unpacked, uint8_t scale, ft_tt_mxfp8_decode_red red)
{
    const uint32_t rebias = red == FT_TT_MXFP8_DECODE_RED_REBIAS ? 121u : 120u;
    const uint32_t minus_hidden = red == FT_TT_MXFP8_DECODE_RED_REBIAS ? 0xBD000000u : 0xBC800000u;
    const float a = float_of(bits_of(unpacked) & 0x7FFFFFFFu);
    const float y = a * 1.0f + 131072.0f;                 /* one pure add, RNE */
    const uint32_t s = bits_of(y) << 20;
    float v = float_of(s + (rebias << 23));                /* SFPDIVP2: the exponent field + rebias */
    float scale_value;

    if (((s >> 23) & 0xFFu) < 1u && red != FT_TT_MXFP8_DECODE_RED_SUBNORMAL)
        v = float_of(s + ((rebias + 1u) << 23)) * 1.0f + float_of(minus_hidden);
    v = float_of((bits_of(v) & 0x7FFFFFFFu) | (bits_of(unpacked) & 0x80000000u));
    scale_value = float_of((uint32_t)(scale + (red == FT_TT_MXFP8_DECODE_RED_U_PLUS_1 ? 1u : 0u)) << 23);
    return bits_of(v * scale_value + 0.0f);
}

/** Face-order position i of a tile -> its tile row. */
static uint32_t face_row(uint32_t i)
{
    const uint32_t face = i / 256u, row = (i % 256u) / 16u;

    return (face >= 2u ? 16u : 0u) + row;
}

void ft_tt_mxfp8_decode_expect(const uint8_t *data, const uint8_t *scales, uint32_t count,
                               ft_tt_mxfp8_decode_red red, uint32_t *out)
{
    for (size_t t = 0; t < count; t++)
        for (uint32_t i = 0; i < FT_TT_MXFP8_DECODE_TILE_VALUES; i++)
            out[t * FT_TT_MXFP8_DECODE_TILE_VALUES + i] =
                ft_tt_mxfp8_decode_value(data[t * FT_TT_MXFP8_DECODE_DATA_BYTES + i],
                                         scales[t * FT_TT_MXFP8_DECODE_SCALE_BYTES + face_row(i)], red);
}

void ft_tt_mxfp8_decode_to_bf16(const uint32_t *values, uint32_t count, uint16_t *out)
{
    for (size_t i = 0; i < (size_t)count * FT_TT_MXFP8_DECODE_TILE_VALUES; i++)
        out[i] = (uint16_t)(values[i] >> 16);
}

size_t ft_tt_mxfp8_decode_mismatches32(const uint32_t *a, const uint32_t *b, uint32_t count)
{
    size_t bad = 0;

    for (size_t i = 0; i < (size_t)count * FT_TT_MXFP8_DECODE_TILE_VALUES; i++)
        bad += a[i] != b[i];
    return bad;
}

size_t ft_tt_mxfp8_decode_mismatches16(const uint16_t *a, const uint16_t *b, uint32_t count)
{
    size_t bad = 0;

    for (size_t i = 0; i < (size_t)count * FT_TT_MXFP8_DECODE_TILE_VALUES; i++)
        bad += a[i] != b[i];
    return bad;
}
