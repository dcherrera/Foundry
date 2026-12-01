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
 *  compile-time 0 or 1) drops the top offset bit of one lane: the build the byte gate must reject.
 *  Plain (not volatile) accesses, so the compiler can hoist the four loads ahead of the stores;
 *  the caller ends its rebuild loop with ingottt_rebuild_fence() before anything (a NoC command,
 *  a counter) publishes the result. */
static inline __attribute__((always_inline)) void ingottt_rebuild_exponents(const uint32_t *offsets, uint32_t base,
                                                                            uint32_t *out, uint32_t red)
{
    const uint32_t mask = red ? 0x01030303u : 0x03030303u;
    const uint32_t r0 = offsets[0], r1 = offsets[1], r2 = offsets[2], r3 = offsets[3];
    uint32_t base4 = base | base << 8; /* shifts, not a multiply: images link -nostdlib */

    base4 |= base4 << 16;
    out[0] = (r0 & mask) + base4;
    out[1] = ((r0 >> 2) & mask) + base4;
    out[2] = ((r0 >> 4) & mask) + base4;
    out[3] = ((r0 >> 6) & mask) + base4;
    out[4] = (r1 & mask) + base4;
    out[5] = ((r1 >> 2) & mask) + base4;
    out[6] = ((r1 >> 4) & mask) + base4;
    out[7] = ((r1 >> 6) & mask) + base4;
    out[8] = (r2 & mask) + base4;
    out[9] = ((r2 >> 2) & mask) + base4;
    out[10] = ((r2 >> 4) & mask) + base4;
    out[11] = ((r2 >> 6) & mask) + base4;
    out[12] = (r3 & mask) + base4;
    out[13] = ((r3 >> 2) & mask) + base4;
    out[14] = ((r3 >> 4) & mask) + base4;
    out[15] = ((r3 >> 6) & mask) + base4;
}

/** 64 B word copy (an escape). */
static inline __attribute__((always_inline)) void ingottt_copy_exponents(const uint32_t *raw, uint32_t *out)
{
#pragma GCC unroll 16
    for (uint32_t w = 0; w < 16u; w++)
        out[w] = raw[w];
}

/** Compiler fence: every rebuilt word is stored before what follows (a NoC command, a counter). */
static inline __attribute__((always_inline)) void ingottt_rebuild_fence(void)
{
    __asm__ volatile("" ::: "memory");
}

#endif
