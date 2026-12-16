/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file mxfp8_decode_reader.c
 * @brief Reader of the MXFP8 software decode (Inkling p150 plan 0.4, ft_tensix_sfpu_mxfp8_decode.h): one MXFP8
 *   tile (1024 B of e4m3 datums, 32 B of ue8m0 scales, convert/ft_mxfp8.h) becomes TWO BFP8_B tiles:
 *   - cb_codes: exponents preset to 127 once per CB slot, the 1024 e4m3 bytes read into the datums (one NoC read):
 *     the unpacker reads byte b as +-(b & 0x7f)/64;
 *   - cb_scales: datums preset to 1.0 (magnitude 64) once per CB slot; the tile's 32 scale bytes (tile row r's at
 *     byte r) copied by this core into the exponent slots of row r (face rows: r and 16 + r for r < 16, 32 + r - 16
 *     and 48 + r - 16 for r >= 16): 2^(u-127) on every datum of the row.
 *   A block of `depth` tiles: one NoC read of its depth x 32 scale bytes into the staging area, one per tile of
 *   datums, one barrier, then the copies. `l1_fed` = 1 reads only until every slot holds a tile, then pushes the
 *   slots as they are (tile t is input tile t % slots). Wall clock at entry into status word 0.
 *
 * Compile-time args: 0 cb_codes  1 cb_scales
 * Runtime args: 0 tiles  1 x  2 y  3 data base  4 scale base  5 depth  6 status L1 address (64 B; the staging
 *   area follows it)  7 l1_fed
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 0.4).
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_dataflow.h"

#define MXFP8_DATA_BYTES 1024u
#define MXFP8_SCALE_BYTES 32u
#define BFP8_EXPONENT_BYTES 64u
#define BFP8_TILE_BYTES 1088u
#define EXPONENT_127_WORD 0x7F7F7F7Fu
#define DATUM_ONE_WORD 0x40404040u /* four BFP8_B datums, sign 0, magnitude 64 = 1.0 */
#define STAGING_OFFSET 64u

/** Fill the constant part of every slot of CB `cb_index` with `word`, at byte `offset` for `bytes`. */
static void preset_slots(uint32_t cb_index, uint32_t offset, uint32_t bytes, uint32_t word)
{
    const ft_tensix_cb_interface *cb = ft_tensix_cb(cb_index);
    const uint32_t base = cb->fifo_limit - cb->fifo_size;

    for (uint32_t slot = 0; slot < cb->fifo_num_pages; slot++) {
        volatile uint32_t *p = (volatile uint32_t *)(unsigned long)(base + slot * cb->fifo_page_size + offset);

        for (uint32_t w = 0; w < bytes / 4u; w++)
            p[w] = word;
    }
}

/** Tile row r's scale byte into its four exponent slots: words of rows 0-15 to slots 0-15 and 16-31, rows 16-31
 *  to slots 32-47 and 48-63. */
static void place_scales(volatile const uint32_t *scales, volatile uint32_t *exponents)
{
    for (uint32_t w = 0; w < 4u; w++) {
        const uint32_t top = scales[w], bottom = scales[4u + w];

        exponents[w] = top;
        exponents[4u + w] = top;
        exponents[8u + w] = bottom;
        exponents[12u + w] = bottom;
    }
}

void kernel_main(void)
{
    const uint32_t cb_codes = ft_tensix_compile_time_arg(0);
    const uint32_t cb_scales = ft_tensix_compile_time_arg(1);
    const uint32_t tiles = ft_tensix_runtime_arg(0);
    const uint32_t x = ft_tensix_runtime_arg(1);
    const uint32_t y = ft_tensix_runtime_arg(2);
    const uint32_t data_base = ft_tensix_runtime_arg(3);
    const uint32_t scale_base = ft_tensix_runtime_arg(4);
    const uint32_t depth = ft_tensix_runtime_arg(5);
    const uint32_t status_address = ft_tensix_runtime_arg(6);
    volatile uint32_t *status = (volatile uint32_t *)(unsigned long)status_address;
    const uint32_t staging = status_address + STAGING_OFFSET;
    const uint32_t l1_fed = ft_tensix_runtime_arg(7);
    const uint32_t slots = ft_tensix_cb(cb_codes)->fifo_num_pages;

    preset_slots(cb_codes, 0u, BFP8_EXPONENT_BYTES, EXPONENT_127_WORD);
    preset_slots(cb_scales, BFP8_EXPONENT_BYTES, MXFP8_DATA_BYTES, DATUM_ONE_WORD);
    status[0] = ft_bh_wall_clock_low();
    for (uint32_t t = 0; t < tiles; t += depth) {
        ft_tensix_cb_reserve_back(cb_codes, depth);
        ft_tensix_cb_reserve_back(cb_scales, depth);
        if (!l1_fed || t < slots) {
            const uint32_t codes = ft_tensix_cb_write_pointer(cb_codes);
            const uint32_t scales = ft_tensix_cb_write_pointer(cb_scales);

            ft_tensix_noc_read(ft_tensix_noc_address(x, y, scale_base + t * MXFP8_SCALE_BYTES), staging,
                               depth * MXFP8_SCALE_BYTES);
            for (uint32_t i = 0; i < depth; i++)
                ft_tensix_noc_read(ft_tensix_noc_address(x, y, data_base + (t + i) * MXFP8_DATA_BYTES),
                                   codes + i * BFP8_TILE_BYTES + BFP8_EXPONENT_BYTES, MXFP8_DATA_BYTES);
            ft_tensix_noc_read_barrier();
            for (uint32_t i = 0; i < depth; i++)
                place_scales((volatile const uint32_t *)(unsigned long)(staging + i * MXFP8_SCALE_BYTES),
                             (volatile uint32_t *)(unsigned long)(scales + i * BFP8_TILE_BYTES));
            ft_bh_l1_cache_invalidate(); /* the stores land before the pages are pushed */
        }
        ft_tensix_cb_push_back(cb_codes, depth);
        ft_tensix_cb_push_back(cb_scales, depth);
    }
}
