/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ikattn_ops.c
 * @brief Off-hardware: the ikattn words the host encodes are the ones the kernels decode
 *   (kernels/resident_ikattn_protocol.h compiled here), the refusals, the CB placement, and the
 *   bias table (row of a distance, the window mask, bias_row0), the fused gate's flag and extension words.
 * @status New 2026-12-18; the gate 2026-12-19; three pieces and the spread layout 2026-12-24.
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
    words[kIkHeads] |= 32u << 24;
    shape = fik_decode(words);
    ft_tt_test_check("the device refuses an unknown flag", !fik_shape_is_valid(&shape), "");
    r = request();
    r.flags = 32u;
    ft_tt_test_check("the host refuses an unknown flag", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_EINVAL, "");
    r.flags = FT_TT_OP_IKATTN_FLAG_GATE;
    ft_tt_test_check("the gate is not a request flag", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_EINVAL, "");
}

/* The live blocks (kIkFlagLive), the batch and once flags, their reds: what the kernels decode. */
static void test_flags(void)
{
    ft_tt_op_ikattn_request r = request();
    uint32_t words[FT_TT_OP_IKATTN_WORDS];
    fik_shape shape;
    int rc;

    ft_tt_test_step("the flags: live blocks, batch, once");
    r.block_tiles = 4u;
    r.kv_positions = 41u; /* 2 live tiles; the padded window is 8 tiles, 2 blocks of 4 */
    ft_tt_test_check("no flags: the padded window's blocks", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_OK &&
                                                              (shape = fik_decode(words), shape.base.blocks == 2u &&
                                                               !shape.live && !shape.batch && !shape.once),
                     "");
    r.flags = FT_TT_OP_IKATTN_FLAG_LIVE;
    rc = ft_tt_op_ikattn_parameters(&r, words);
    shape = fik_decode(words);
    ft_tt_test_check_fmt("live: one block (the trailing all-dead block skipped), the padded window unchanged",
                         rc == FT_TT_OK && shape.live && shape.base.blocks == 1u && shape.base.padded_tiles == 8u &&
                             fik_shape_is_valid(&shape),
                         "blocks %u padded %u", shape.base.blocks, shape.base.padded_tiles);
    r.kv_positions = 301u; /* 10 live tiles: 3 blocks of 4, the window 16 tiles */
    rc = ft_tt_op_ikattn_parameters(&r, words);
    shape = fik_decode(words);
    ft_tt_test_check_fmt("live at 301 positions: 3 blocks of the window's 4 (an odd count)",
                         rc == FT_TT_OK && shape.base.blocks == 3u && shape.base.padded_tiles == 16u,
                         "blocks %u padded %u", shape.base.blocks, shape.base.padded_tiles);
    r.reds = FT_TT_OP_IKATTN_RED_LIVE;
    ft_tt_test_check("red live at 301: the window's 4 blocks, the red one block late",
                     ft_tt_op_ikattn_parameters(&r, words) == FT_TT_OK &&
                         (shape = fik_decode(words), shape.base.blocks == 3u && shape.block0 == 1u), "");
    r.kv_positions = 256u; /* 8 live tiles, 2 blocks: no block past them in the window, so no red offset */
    ft_tt_test_check("red live with every block live: no offset", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_OK &&
                                                                  (shape = fik_decode(words), shape.block0 == 0u), "");
    r.reds = 8u;
    ft_tt_test_check("the host refuses an unknown red", ft_tt_op_ikattn_parameters(&r, words) == FT_TT_EINVAL, "");
    r.reds = 0u;
    r.flags = FT_TT_OP_IKATTN_FLAG_BATCH | FT_TT_OP_IKATTN_FLAG_ONCE;
    r.gated = 1u;
    ft_tt_test_check("batch and once decode beside the gate, valid, the window's blocks (256 positions: 2)",
                     ft_tt_op_ikattn_parameters(&r, words) == FT_TT_OK &&
                         (shape = fik_decode(words), shape.batch && shape.once && shape.gated &&
                          !shape.live && shape.reds == 0u && shape.base.blocks == 2u && fik_shape_is_valid(&shape)),
                     "");
    r.reds = FT_TT_OP_IKATTN_RED_ONCE;
    ft_tt_test_check("the once red decodes, the block and dim tiles unchanged",
                     ft_tt_op_ikattn_parameters(&r, words) == FT_TT_OK &&
                         (shape = fik_decode(words), shape.red_once && shape.base.dim_tiles == 4u &&
                          shape.base.block_tiles == 4u && fik_shape_is_valid(&shape)),
                     "");
    words[kIkTiles] |= 8u << 16;
    shape = fik_decode(words);
    ft_tt_test_check("the device refuses an unknown red", !fik_shape_is_valid(&shape), "");
}

/* §4c: the roles flag and block, what the kernels read of them; the sync words' place. */
static void test_roles(void)
{
    ft_tt_op_ikattn_request r = request();
    ft_tt_op_ikattn_roles roles;
    uint32_t words[3u * FT_TT_OP_IKATTN_WORDS];
    fik_shape shape;
    int rc;

    ft_tt_test_step("the roles (§4c)");
    memset(words, 0, sizeof(words));
    r.flags = FT_TT_OP_IKATTN_FLAG_ROLES;
    r.reds = FT_TT_OP_IKATTN_RED_ROLES;
    rc = ft_tt_op_ikattn_parameters(&r, words);
    shape = fik_decode(words);
    ft_tt_test_check("the roles flag and its red decode, valid", rc == FT_TT_OK && shape.roles && shape.red_roles &&
                                                                  fik_shape_is_valid(&shape), "");
    memset(&roles, 0, sizeof(roles));
    roles.role = FT_TT_OP_IKATTN_ROLE_V, roles.ticket = 77u;
    roles.k_x = 1, roles.k_y = 2, roles.v_x = 3, roles.v_y = 4, roles.q_x = 5, roles.q_y = 6;
    rc = ft_tt_op_ikattn_roles_extension(&roles, words + 2u * FT_TT_OP_IKATTN_WORDS);
    ft_tt_test_check_fmt("the block: role, ticket, the K / V / Q coordinates as the kernels read them",
                         rc == FT_TT_OK && fik_pre_role(&shape, words) == (uint32_t)kIkRoleV &&
                             words[2u * kIkWords + kIkyTicket] == 77u &&
                             fta_coord_x(words[2u * kIkWords + kIkyKCoord]) == 1u &&
                             fta_coord_y(words[2u * kIkWords + kIkyKCoord]) == 2u &&
                             fta_coord_x(words[2u * kIkWords + kIkyVCoord]) == 3u &&
                             fta_coord_y(words[2u * kIkWords + kIkyQCoord]) == 6u,
                         "role %u", fik_pre_role(&shape, words));
    r.flags = 0u, r.reds = 0u;
    (void)ft_tt_op_ikattn_parameters(&r, words);
    shape = fik_decode(words);
    ft_tt_test_check("without the flag every member is ROLE_ALL", fik_pre_role(&shape, words) == (uint32_t)kIkRoleAll,
                     "");
    roles.role = FT_TT_OP_IKATTN_ROLE_ALL;
    ft_tt_test_check("ROLE_ALL needs no block: refused",
                     ft_tt_op_ikattn_roles_extension(&roles, words) == FT_TT_EINVAL, "");
    roles.role = 4u;
    ft_tt_test_check("a role past Q refused", ft_tt_op_ikattn_roles_extension(&roles, words) == FT_TT_EINVAL, "");
    roles.role = FT_TT_OP_IKATTN_ROLE_K, roles.ticket = 0u;
    ft_tt_test_check("a zero ticket refused", ft_tt_op_ikattn_roles_extension(&roles, words) == FT_TT_EINVAL, "");
    ft_tt_test_check("four sync words, the host's and the kernel's size agree",
                     FT_TT_OP_IKATTN_PRE_SYNC_BYTES == (unsigned)kIkPreSyncBytes, "");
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
    ft_tt_op_ikattn_residency residency = { 3u, 4u, 4u, FT_TT_OP_TILE_BYTES_BF16 };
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
    ft_tt_test_check_fmt("block 4 fits the arena", ft_tt_op_ikattn_l1_bytes(&residency) <=
                                                         (size_t)(FT_TT_OP_CB_ARENA_END - FT_TT_OP_CB_ARENA_BASE),
                         "%zu", ft_tt_op_ikattn_l1_bytes(&residency));
    printf("      max block_tiles at Inkling's shape: %u (%zu bytes at block 4)\n", ft_tt_op_ikattn_max_block_tiles(3u, 4u),
           ft_tt_op_ikattn_l1_bytes(&residency));
}

static void test_kv_layout(void)
{
    ft_tt_kv_cache_layout layout;

    ft_tt_test_step("the three-piece K / V layout");
    ft_tt_test_check("8 heads of 128 at 1024 positions", ft_tt_op_ikattn_kv_layout_init(8u, 128u, 1024u, &layout) ==
                                                              FT_TT_OK, "");
    ft_tt_test_check_fmt("a position tile is 4 piece-0 tiles, 4 piece-1, then 4 piece-2",
                         ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 0u, 1u, 0u) == 2048u &&
                             ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 0u, 1u, 1u) == 5u * 2048u &&
                             ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 0u, 1u, 2u) == 9u * 2048u &&
                             ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 32u, 0u, 0u) == 12u * 2048u &&
                             ft_tt_op_ikattn_kv_tile_offset(&layout, 1u, 0u, 0u, 0u) == 32u * 12u * 2048u,
                         "%llu %llu", (unsigned long long)ft_tt_op_ikattn_kv_tile_offset(&layout, 0u, 0u, 1u, 2u),
                         (unsigned long long)ft_tt_op_ikattn_kv_tile_offset(&layout, 1u, 0u, 0u, 0u));
}

static void test_spread(void)
{
    ft_tt_test_step("the spread layout and the seed pages (§5)");
    ft_tt_test_check("1 / 2 heads one tile, 3 / 4 two, 32 sixteen",
                     fik_spread_tiles(1u) == 1u && fik_spread_tiles(2u) == 1u && fik_spread_tiles(3u) == 2u &&
                         fik_spread_tiles(4u) == 2u && fik_spread_tiles(32u) == 16u, "");
    ft_tt_test_check("head h in tile h / 2 at row 16 (h % 2)",
                     fik_head_tile(2u) == 1u && fik_head_row(2u) == 0u && fik_head_tile(3u) == 1u &&
                         fik_head_row(3u) == 16u, "");
    ft_tt_test_check_fmt("Inkling's group: CB_Q 3 x 2 x 4 + 4 = 28 pages, seed 12 = the host's",
                         fik_q_pages(3u, 4u) == 28u && fik_seed_pages(3u) == 12u &&
                             FT_TT_OP_IKATTN_SEED_PAGES(3u) == fik_seed_pages(3u), "%u %u", fik_q_pages(3u, 4u),
                         fik_seed_pages(3u));
    ft_tt_test_check("seed indices distinct and inside the CB (T = 2)",
                     fik_seed_ones(2u) == 2u && fik_seed_zero(2u) == 3u && fik_seed_residue(2u) == 4u &&
                         fik_seed_row0(2u) == 5u && fik_seed_sink(2u, 0u, 0u) == 6u && fik_seed_sink(2u, 1u, 1u) == 9u &&
                         fik_seed_select(2u, 0u) == 10u && fik_seed_select(2u, 1u) == 11u, "");
}

static void test_table(void)
{
    static float rel[1024u * 16u];
    static uint16_t table[2200u * FT_TT_OP_IKATTN_BIAS_ROW_VALUES];
    const uint16_t mask = ft_bf16_from_float(FT_TT_OP_ATTENTION_MASK_VALUE);
    uint32_t row0;
    bool ok = true;
    const uint32_t R = FT_TT_OP_IKATTN_BIAS_ROW_VALUES, L = FT_TT_OP_IKATTN_BIAS_PIECE_VALUES;
    uint16_t p[3];
    size_t p2_nonzero = 0u, sum_bad = 0u;

    for (uint32_t i = 0; i < 1024u * 16u; i++)
        rel[i] = (float)i * 0.25f + (float)i * 1.0e-4f; /* not bf16: every weight has a piece 1 */
    ft_tt_test_step("the bias table");
    ft_tt_test_check("a row is 192 bytes, three 64-byte pieces", FT_TT_OP_IKATTN_BIAS_ROW_BYTES == 192u &&
                                                                    (uint32_t)kIkBiasRowBytes == 192u &&
                                                                    (uint32_t)kIkBiasPieceBytes == 2u * L, "");
    ft_tt_op_ikattn_build_table(rel, 1024u, 1024u, 2000, 2200u, table);
    /* row w is distance 2000 - w */
    ft_tt_op_ikattn_split3(rel[5u * 16u + 3u], p);
    ok &= table[(2000u - 5u) * R + 3u] == p[0] && table[(2000u - 5u) * R + L + 3u] == p[1] &&
          table[(2000u - 5u) * R + 2u * L + 3u] == p[2] && p[1] != 0u;
    ok &= table[(2000u - 5u) * R + 16u] == 0u && table[(2000u - 5u) * R + L + 16u] == 0u;
    ok &= table[(2000u - 1024u) * R + 16u] == mask && table[(2000u - 1024u) * R + 0u] == 0u &&
          table[(2000u - 1024u) * R + L + 0u] == 0u && table[(2000u - 1024u) * R + 2u * L + 16u] == 0u;
    ok &= table[2100u * R + 0u] == 0u && table[2100u * R + 16u] == 0u; /* negative distance */
    ft_tt_test_check("distance rows (three pieces), the window's mask in piece 0, negative distances empty", ok, "");
    for (uint32_t d = 0; d < 1024u; d++)
        for (uint32_t k = 0; k < 16u; k++) {
            const float x = rel[d * 16u + k];
            const uint16_t *row = table + (size_t)(2000u - d) * R;
            const float sum = (ft_float_from_bf16(row[k]) + ft_float_from_bf16(row[L + k])) +
                              ft_float_from_bf16(row[2u * L + k]);

            p2_nonzero += row[2u * L + k] != 0u;
            sum_bad += sum != x;
        }
    ft_tt_test_check_fmt("the three pieces sum to each weight exactly", sum_bad == 0u && p2_nonzero > 1000u,
                         "%zu off, %zu piece 2 nonzero", sum_bad, p2_nonzero);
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
    test_flags();
    test_gate();
    test_roles();
    test_cbs();
    test_kv_layout();
    test_spread();
    test_table();
    return ft_tt_test_finish();
}
