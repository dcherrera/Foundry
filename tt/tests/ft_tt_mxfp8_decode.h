/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_mxfp8_decode.h
 * @brief Host half of the MXFP8 software decode bench (Inkling-2-Mini on p150, plan 0.4): the input tiles, the
 *   value every on-card decode of them must write (from the byte definition, independent of ft_mxfp8_value(); the
 *   model test checks the two agree), and a bit-level model of the SFPU sequence (ft_tensix_sfpu_mxfp8_decode.h).
 *
 * Input (bench layout, not the artifact's per-column grouping): `tiles` x 1024 B of e4m3 datums (face order),
 * then `tiles` x 32 B of ue8m0 scales (tile row r at byte r).
 *   GATE  datums from a fixed xorshift stream over every byte but the NaNs (0x7f, 0xff); the scale of tile row
 *         R = 32 t + r is 100 + R % 41 (100..140: every value in range, the release's 113..118 included)
 * Expectations (fp32 bits, face order), under `red`:
 *   NONE       e4m3(b) x 2^(u-127), zeros as +0 (the decode's zeros leave through a pure multiply)
 *   REBIAS     the FT_MXFP8_DECODE_RED_REBIAS build: every value x 2
 *   SUBNORMAL  the FT_MXFP8_DECODE_RED_SUBNORMAL build: E = 0 takes the normal formula, 2^-7 (1 + M/8)
 *   U_PLUS_1   a comparator red: the value under u + 1 (the card must DIFFER from it)
 * Every value has <= 4 significant bits and is a bf16 normal, so its bf16 is the top half of its fp32.
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 0.4).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_MXFP8_DECODE_H
#define FT_TT_MXFP8_DECODE_H

#include <stddef.h>
#include <stdint.h>

#define FT_TT_MXFP8_DECODE_TILE_VALUES 1024u
#define FT_TT_MXFP8_DECODE_DATA_BYTES 1024u
#define FT_TT_MXFP8_DECODE_SCALE_BYTES 32u
#define FT_TT_MXFP8_DECODE_IN_BYTES 1088u /* one BFP8_B page on the card */

typedef enum ft_tt_mxfp8_decode_red {
    FT_TT_MXFP8_DECODE_RED_NONE = 0,
    FT_TT_MXFP8_DECODE_RED_REBIAS = 1,
    FT_TT_MXFP8_DECODE_RED_SUBNORMAL = 2,
    FT_TT_MXFP8_DECODE_RED_U_PLUS_1 = 3
} ft_tt_mxfp8_decode_red;

/** The GATE set: `tiles` data tiles into `data` (tiles x 1024 B), their scales into `scales` (tiles x 32 B). */
void ft_tt_mxfp8_decode_input(uint32_t tiles, uint8_t *data, uint8_t *scales);

/** The definition: e4m3(byte) x 2^(scale - 127) under `red`, as fp32 bits (zeros +0). */
uint32_t ft_tt_mxfp8_decode_value(uint8_t byte, uint8_t scale, ft_tt_mxfp8_decode_red red);

/** The SFPU sequence modelled bit for bit; `unpacked` is what the BFP8_B unpack gives for the byte (+-m/64, or a
 *  special for 0x80). Same output convention as ft_tt_mxfp8_decode_value(). */
uint32_t ft_tt_mxfp8_decode_model(float unpacked, uint8_t scale, ft_tt_mxfp8_decode_red red);

/** The fp32 bits every on-card decode of `count` input tiles must write, under `red`, face order. */
void ft_tt_mxfp8_decode_expect(const uint8_t *data, const uint8_t *scales, uint32_t count,
                               ft_tt_mxfp8_decode_red red, uint32_t *out);

/** fp32 bits -> the bf16 the packer writes (the top half: every expected value is exact in bf16). */
void ft_tt_mxfp8_decode_to_bf16(const uint32_t *values, uint32_t count, uint16_t *out);

/** Values of `count` tiles that differ bit for bit (fp32 or bf16 arrays). */
size_t ft_tt_mxfp8_decode_mismatches32(const uint32_t *a, const uint32_t *b, uint32_t count);
size_t ft_tt_mxfp8_decode_mismatches16(const uint16_t *a, const uint16_t *b, uint32_t count);

#endif /* FT_TT_MXFP8_DECODE_H */
