/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ikattn_ops.c
 * @brief Off-hardware: the ikattn words the host encodes are the ones the kernels decode
 *   (kernels/resident_ikattn_protocol.h compiled here), the refusals, the CB placement, and the
 *   bias table (row of a distance, the window mask, bias_row0), the fused gate's flag and extension words.
 * @status New 2026-12-18; the gate 2026-12-19.
 * @issues None
 * @todo None
 */
#include <stdbool.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../convert/ft_float_convert.h"
#include "../ft_tt_device.h"
#include "../ft_tt_op_ikattn.h"
#include "../ft_tt_op_l1_layout.h"
#include "ft_tt_test_report.h"

#define FTQ_L1_PTR
#include "../kernels/resident_ikattn_protocol.h"

static void operand(ft_tt_op_operand *o, uint16_t x, uint16_t y, uint32_t address)
{
    o->x = x;
    o->y = y;
    o->address = address;
    o->tile_bytes = FT_TT_OP_TILE_BYTES_BF16;
}

static ft_tt_op_ikattn_request request(void)
{
    ft_tt_op_ikattn_request r;

    memset(&r, 0, sizeof(r));
    r.q_rows = 3u;
    r.q_first = 15u;
    r.dim_tiles = 4u;
    r.block_tiles = 8u;
    r.kv_positions = 1000u;
    r.capacity_tiles = 128u;
    r.query_row = 7u;
    r.bias_row0 = 3097u;
    operand(&r.query, 1u, 2u, 0x1000u);
    r.aux_address = 0x2000u;
    operand(&r.keys, 3u, 4u, 0x3000u);
    operand(&r.values, 5u, 6u, 0x4000u);
    operand(&r.constants, 7u, 8u, 0x5000u);
    operand(&r.output, 9u, 10u, 0x6000u);
    return r;
}

static void test_words(void)
{
    ft_tt_op_ikattn_request r = request();
    uint32_t words[FT_TT_OP_IKATTN_WORDS];
    fik_shape shape;

    ft_tt_test_step("the words round-trip through the kernels' decode");
    ft_tt_test_check("a valid request encodes", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_OK, "");
    shape = fik_decode(words);
    ft_tt_test_check_fmt("q_rows, query_row, q_first", shape.base.q_rows == 3u && shape.base.query_row == 7u &&
                             shape.q_first == 15u && shape.base.flags == 0u,
                         "%u %u %u %u", shape.base.q_rows, shape.base.query_row, shape.q_first, shape.base.flags);
    ft_tt_test_check_fmt("dim and block tiles", shape.base.dim_tiles == 4u && shape.base.block_tiles == 8u, "%u %u",
                         shape.base.dim_tiles, shape.base.block_tiles);
    ft_tt_test_check_fmt("live length, capacity, bias row", shape.base.kv_positions == 1000u &&
                             shape.base.capacity_tiles == 128u && shape.bias_row0 == 3097u,
                         "%u %u %u", shape.base.kv_positions, shape.base.capacity_tiles, shape.bias_row0);
    ft_tt_test_check_fmt("padded window (32 live tiles -> 32)", shape.base.padded_tiles == 32u && shape.base.blocks == 4u,
                         "%u %u", shape.base.padded_tiles, shape.base.blocks);
    ft_tt_test_check("the device accepts it", fik_shape_is_valid(&shape), "");
    ft_tt_test_check("operand words", words[kIkAuxBase] == 0x2000u && words[kIkQCoord] == ((2u << 16) | 1u) &&
                                          words[kIkQBase] == 0x1000u && words[kIkKCoord] == ((4u << 16) | 3u) &&
                                          words[kIkVBase] == 0x4000u && words[kIkConstBase] == 0x5000u &&
                                          words[kIkOutCoord] == ((10u << 16) | 9u) && words[kIkOutBase] == 0x6000u,
                     "");

    ft_tt_test_step("refusals");
    r = request();
    r.q_first = 30u;
    ft_tt_test_check("a group past head 31", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_EINVAL, "");
    r = request();
    r.kv_positions = 4097u;
    ft_tt_test_check("a padded window past the region", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_EINVAL, "");
    r = request();
    r.aux_address = 0u;
    ft_tt_test_check("no aux operand", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_EINVAL, "");
    r = request();
    r.keys.tile_bytes = FT_TT_OP_TILE_BYTES_BFP8_B;
    ft_tt_test_check("a block-float cache (bf16 only)", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_EINVAL, "");
    words[kIkHeads] |= 2u << 24;
    shape = fik_decode(words);
    ft_tt_test_check("the device refuses an unknown flag", !fik_shape_is_valid(&shape), "");
}

static void test_gate(void)
{
    ft_tt_op_ikattn_request r = request();
    ft_tt_op_operand gate;
    uint32_t words[FT_TT_OP_IKATTN_WORDS], ext[FT_TT_OP_IKATTN_WORDS];
    fik_shape shape;

    ft_tt_test_step("the fused gate");
    ft_tt_test_check("ungated words decode ungated", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_OK &&
                                                       (shape = fik_decode(words), !shape.gated), "");
    r.gated = 1u;
    ft_tt_test_check("gated words decode gated and valid", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_OK &&
                                                             (shape = fik_decode(words), shape.gated) &&
                                                             fik_shape_is_valid(&shape) && shape.q_first == 15u &&
                                                             shape.base.q_rows == 3u,
                     "");
    operand(&gate, 17u, 12u, 0x7000u);
    memset(ext, 0, sizeof(ext));
    ext[kIkxFlags] = (uint32_t)kIkFlagGlobal;
    ft_tt_test_check("the gate's coordinate and base, the PRE flags kept",
                     ft_tt_op_ikattn_gate_extension(&gate, ext) == FT_TT_OK && fik_gate_x(ext[kIkxFlags]) == 17u &&
                         fik_gate_y(ext[kIkxFlags]) == 12u && ext[kIkxGateBase] == 0x7000u &&
                         (ext[kIkxFlags] & 0xFFFFu) == (uint32_t)kIkFlagGlobal,
                     "");
    gate.x = 256u;
    ft_tt_test_check("a coordinate past 255 refused", ft_tt_op_ikattn_gate_extension(&gate, ext) == FT_TT_EINVAL, "");
}

static void test_cbs(void)
{
    ft_tt_op_ikattn_residency residency = { 3u, 4u, 8u, FT_TT_OP_TILE_BYTES_BF16 };
    ft_tt_launch_cb_entry entries[FT_TT_OP_IKATTN_CB_COUNT];
    static unsigned char buffer[64u * 16u];
    uint64_t mask = 0u;

    ft_tt_test_step("the circular buffers");
    ft_tt_test_check("Inkling's residency places", ft_tt_op_ikattn_place_cbs(&residency, entries, buffer,
                                                                               sizeof(buffer), &mask) == FT_TT_OK, "");
    ft_tt_test_check_fmt("twenty buffers, the new four at 15, 17, 18, 19",
                         (mask & ((1ull << 15) | (1ull << 17) | (1ull << 18) | (1ull << 19))) ==
                             ((1ull << 15) | (1ull << 17) | (1ull << 18) | (1ull << 19)),
                         "mask 0x%llx", (unsigned long long)mask);
    ft_tt_test_check_fmt("block 8 fits the arena", ft_tt_op_ikattn_l1_bytes(&residency) <=
                                                         (size_t)(FT_TT_OP_CB_ARENA_END - FT_TT_OP_CB_ARENA_BASE),
                         "%zu", ft_tt_op_ikattn_l1_bytes(&residency));
    printf("      max block_tiles at Inkling's shape: %u (%zu bytes at block 8)\n", ft_tt_op_ikattn_max_block_tiles(3u, 4u),
           ft_tt_op_ikattn_l1_bytes(&residency));
}

static void test_kv_layout(void)
{
    ft_tt_kv_cache_layout layout;

    ft_tt_test_step("the hi / lo K / V layout");
    ft_tt_test_check("8 heads of 128 at 1024 positions", ft_tt_op_ikattn_kv_layout_init(8u, 128u, 1024u, &layout) ==
                                                              FT_TT_OK, "");
    ft_tt_test_check_fmt("a position tile is 4 hi tiles then 4 lo tiles",
                         ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 0u, 1u, 0u) == 2048u &&
                             ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 0u, 1u, 1u) == 5u * 2048u &&
                             ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 32u, 0u, 0u) == 8u * 2048u &&
                             ft_tt_op_ikattn_kv_tile_offset(&layout, 1u, 0u, 0u, 0u) == 32u * 8u * 2048u,
                         "%llu %llu", (unsigned long long)ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 0u, 1u, 1u),
                         (unsigned long long)ft_tt_op_ikattn_kv_tile_offset(&layout, 1u, 0u, 0u, 0u));
}

static void test_table(void)
{
    static float rel[1024u * 16u];
    static uint16_t table[2200u * FT_TT_OP_IKATTN_BIAS_ROW_VALUES];
    const uint16_t mask = ft_bf16_from_float(FT_TT_OP_ATTENTION_MASK_VALUE);
    uint32_t row0;
    bool ok = true;

    const uint32_t R = FT_TT_OP_IKATTN_BIAS_ROW_VALUES, L = FT_TT_OP_IKATTN_BIAS_HALF_VALUES;
    uint16_t hi, lo;
    size_t lo_nonzero = 0u, hilo_bad = 0u;

    for (uint32_t i = 0; i < 1024u * 16u; i++)
        rel[i] = (float)i * 0.25f + (float)i * 1.0e-4f; /* not bf16: every weight has a lo */
    ft_tt_test_step("the bias table");
    ft_tt_op_ikattn_build_table(rel, 1024u, 1024u, 2000, 2200u, table);
    /* row w is distance 2000 - w */
    ft_tt_op_ikattn_hilo(rel[5u * 16u + 3u], &hi, &lo);
    ok &= table[(2000u - 5u) * R + 3u] == hi && table[(2000u - 5u) * R + L + 3u] == lo && lo != 0u;
    ok &= table[(2000u - 5u) * R + 16u] == 0u && table[(2000u - 5u) * R + L + 16u] == 0u;
    ft_tt_op_ikattn_hilo(rel[1023u * 16u + 15u], &hi, &lo);
    ok &= table[(2000u - 1023u) * R + 15u] == hi && table[(2000u - 1023u) * R + L + 15u] == lo;
    ok &= table[(2000u - 1024u) * R + 16u] == mask && table[(2000u - 1024u) * R + 0u] == 0u &&
          table[(2000u - 1024u) * R + L + 0u] == 0u && table[(2000u - 1024u) * R + L + 16u] == 0u;
    ok &= table[2100u * R + 0u] == 0u && table[2100u * R + 16u] == 0u; /* negative distance */
    ft_tt_test_check("distance rows (hi and lo halves), the window's mask, negative distances empty", ok, "");
    for (uint32_t d = 0; d < 1024u; d++)
        for (uint32_t k = 0; k < 16u; k++) {
            const float x = rel[d * 16u + k];
            const uint16_t *row = table + (size_t)(2000u - d) * R;
            const double sum = (double)ft_float_from_bf16(row[k]) + (double)ft_float_from_bf16(row[L + k]);

            lo_nonzero += row[L + k] != 0u;
            hilo_bad += fabs(sum - (double)x) > fabs((double)x) * 1.0e-5; /* 2^-17 = 7.6e-6 */
        }
    ft_tt_test_check_fmt("hi + lo carries each weight to 2^-17", hilo_bad == 0u && lo_nonzero > 15000u,
                         "%zu off, %zu lo nonzero", hilo_bad, lo_nonzero);
    ft_tt_op_ikattn_build_table(rel, 1024u, 0u, 2000, 2200u, table);
    ft_tt_test_check("no window: distance 1500 is zero, unmasked",
                     table[(2000u - 1500u) * R + 16u] == 0u && table[(2000u - 1500u) * R + 1u] == 0u, "");
    row0 = ft_tt_op_ikattn_bias_row0(2000, 1499u, 0u);
    ft_tt_test_check_fmt("bias_row0: cache position j reads distance pos - first - j", row0 == 501u &&
                             2000 - (int64_t)(row0 + 1499u) == 0,
                         "%u", row0);
}

int main(void)
{
    test_words();
    test_gate();
    test_cbs();
    test_kv_layout();
    test_table();
    return ft_tt_test_finish();
}
