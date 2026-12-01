/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ingottt_probe_compute.c
 * @brief IngotTT P2 probe, the TRISCs as exponent rebuilders: the E2 rebuild
 *   (ingottt_rebuild_tile.h) of one column strip already in L1, on each compute RISC-V, L1 -> L1.
 *   No Tensix instruction is issued, so this is the TRISCs' RISC-V throughput alone (the TRISC
 *   rebuild is the spec's fallback if the data movers fall short).
 *
 * Runtime args (each TRISC its own page block): 0 tile rows (Kt; 0 = idle)  1 repeats  2 strip
 *   3 pages  4 page slots (tiles)  5 status
 * Status words: as ingottt_probe_dataflow.c (0 magic, 1 start, 2 end, 3 tiles).
 * Compile-time arg 0: 1 builds the RED rebuild.
 *
 * @status New 2026-12-01 (IngotTT P2).
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_compute.h"
#include "ft_tensix_kernel_args.h"
#include "ingottt_rebuild_tile.h"

#define PROBE_STATUS_MAGIC 0x54544950u
#define PROBE_RED (ft_tensix_compile_time_arg(0) == 1u ? 1u : 0u)

void kernel_main(void)
{
    const uint32_t kt = ft_tensix_runtime_arg(0);
    const uint32_t repeats = ft_tensix_runtime_arg(1);
    const uint32_t strip = ft_tensix_runtime_arg(2);
    const uint32_t pages = ft_tensix_runtime_arg(3);
    const uint32_t slots = ft_tensix_runtime_arg(4);
    volatile uint32_t *status = (volatile uint32_t *)(unsigned long)ft_tensix_runtime_arg(5);
    const uint32_t records = (kt + 3u) / 4u * 64u;
    const volatile uint8_t *bases = (const volatile uint8_t *)(unsigned long)(strip + records);
    const uint32_t escapes = strip + records + ((kt + 63u) & ~63u);
    uint32_t slot = 0;

    if (kt == 0u || slots == 0u) {
        status[3] = 0u;
        status[0] = PROBE_STATUS_MAGIC;
        return;
    }
    status[1] = ft_bh_wall_clock_low();
    for (uint32_t r = 0; r < repeats; r++) {
        uint32_t ordinal = 0;

        for (uint32_t t = 0; t < kt; t++) {
            volatile uint32_t *out = (volatile uint32_t *)(unsigned long)(pages + slot * INGOTTT_EXPONENT_BYTES);
            const uint32_t base = bases[t];

            if (base != 0u)
                ingottt_rebuild_exponents((const volatile uint32_t *)(unsigned long)(strip + t * INGOTTT_OFFSET_BYTES),
                                          base, out, PROBE_RED);
            else
                ingottt_copy_exponents((const volatile uint32_t *)(unsigned long)(escapes +
                                                                               ordinal++ * INGOTTT_EXPONENT_BYTES),
                                       out);
            slot = slot + 1u == slots ? 0u : slot + 1u;
        }
    }
    status[2] = ft_bh_wall_clock_low();
    status[3] = repeats * kt;
    status[0] = PROBE_STATUS_MAGIC;
}
