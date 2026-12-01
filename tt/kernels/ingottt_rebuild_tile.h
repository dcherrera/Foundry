/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ingottt_rebuild_tile.h
 * @brief The card side of IngotTT E2 (convert/ft_tt_ingottt.h): rebuild one Bfp8_b tile's 64
 *   exponent bytes from its 16 B of 2-bit offsets and its base byte, on any Tensix RISC-V, into
 *   the tile's exponent slot of an L1 page. Four word loads, sixteen word stores, no table:
 *   word w = ((offsets[w / 4] >> 2 * (w % 4)) & 0x03030303) + base * 0x01010101.
 *   A base of 0 is an escape: the caller copies the strip's raw 64 B instead.
 *
 * @status New 2026-12-01 (IngotTT P2 probe). Byte-compared on the card against the host codec by
 *   tests/test_ingottt_probe.c.
 * @issues None
 * @todo None
 */
#ifndef INGOTTT_REBUILD_TILE_H
#define INGOTTT_REBUILD_TILE_H

#include <stdint.h>

#define INGOTTT_TILE_BYTES 1088u
#define INGOTTT_EXPONENT_BYTES 64u
#define INGOTTT_DATUM_BYTES 1024u
#define INGOTTT_OFFSET_BYTES 16u

/** Rebuild from `offsets` (4 words) and a nonzero `base` into `out` (16 words). `red` (a
 *  compile-time 0 or 1) drops the top offset bit of one lane: the build the byte gate must reject. */
static inline __attribute__((always_inline)) void ingottt_rebuild_exponents(const volatile uint32_t *offsets,
                                                                            uint32_t base, volatile uint32_t *out,
                                                                            uint32_t red)
{
    const uint32_t mask = red ? 0x01030303u : 0x03030303u;
    uint32_t base4 = base | base << 8; /* shifts, not a multiply: images link -nostdlib */

    base4 |= base4 << 16;
#pragma GCC unroll 4
    for (uint32_t q = 0; q < 4u; q++) {
        const uint32_t r = offsets[q];

        out[4u * q + 0u] = (r & mask) + base4;
        out[4u * q + 1u] = ((r >> 2) & mask) + base4;
        out[4u * q + 2u] = ((r >> 4) & mask) + base4;
        out[4u * q + 3u] = ((r >> 6) & mask) + base4;
    }
}

/** 64 B word copy (an escape). */
static inline __attribute__((always_inline)) void ingottt_copy_exponents(const volatile uint32_t *raw,
                                                                         volatile uint32_t *out)
{
#pragma GCC unroll 16
    for (uint32_t w = 0; w < 16u; w++)
        out[w] = raw[w];
}

#endif
