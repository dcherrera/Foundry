/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_mxfp8_decode_card.c
 * @brief Inkling-2-Mini on p150, plan 0.4 (gate as 0.3's G1), on the card: the MXFP8 software decode on one core
 *   (kernels/mxfp8_decode_{reader,compute}.c + nvfp4_decode_writer.c), 4,096 MXFP8 tiles -> bf16 tiles.
 *   - FACT (mxdec_raw, Float32 out, no decode): what the BFP8_B unpack under exponent 127 gives for every byte
 *     (+-m/64 expected; code 0x80 reported).
 *   - GATE DRAM-fed: every bf16 tile IDENTICAL to the definition (ft_tt_mxfp8_decode.h, == ft_mxfp8_expand_tiles by
 *     the model test), every e4m3 subnormal included. RED in the same run: against the u + 1 expectation DIFFERS.
 *   - GATE Float32 (mxdec_f32): the decode packed Float32 == the definition bit for bit.
 *   - GATE L1-fed: tile t IDENTICAL to the definition of input tile t % slots.
 *   - RED BUILDS: rebias + 1 (x 2) and the subnormal path off DIFFER from the definition and EQUAL their predicted
 *     values.
 *   - PRICE: us a tile on the device wall clock (reader entry -> writer end): DRAM-fed at depth 4 / 8, L1-fed, output
 *     dropped (the decoded tile's consumer is the same core's matmul); the floor (unpack + copy + pack, no decode:
 *     mxdec_floor) beside it. Every arm best and worst of MXDEC_REPEATS launches, and the block twice.
 *
 * Environment: FT_TT_TENSIX_INDEX (default 75), FT_TT_FIRMWARE_DIR (one program directory), FT_TT_PROGRAM_DIR
 * (holds mxdec, mxdec_f32, mxdec_raw, mxdec_floor, mxdec_rebias, mxdec_subred), MXDEC_REPEATS (default 5).
 * Built by Makefile.mxfp8dec; programs and the core probes by run_mxfp8_decode_bench.sh.
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 0.4).
 * @issues None
 * @todo None
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ft_tt_op_dispatch.h"
#include "../ft_tt_op_l1_layout.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_mxfp8_decode.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_test_report.h"

#define TILES 4096u
#define F32_TILES 64u
#define GATE_DEPTH 4u
#define TIMEOUT_MS 20000u
#define DRAM_IN_BANK 2u
#define DRAM_OUT_BANK 4u
#define DRAM_BASE 0x00200000u
#define DRAM_SCALE_BASE (DRAM_BASE + 0x00800000u)
#define TICKS_PER_US 1350.0 /* AICLK default; the wall clock measured 1,346.7 ticks/us (qwen36 §12 P1) */
#define BF16_TILE 2048u
#define F32_TILE 4096u
#define STATUS_BYTES 512u /* status words, then the reader's scale staging (8 x 32 B) */

typedef struct bench_context {
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    uint16_t x, y;
    ft_tt_noc_coord dram[8];
    uint32_t repeats;
    uint8_t *data, *scales;
} bench_context;

typedef struct arm {
    uint32_t depth, l1_fed, drop, out_bytes;
} arm;

static int noc_io(const bench_context *c, ft_tt_noc_coord at, uint32_t address, void *buf, size_t bytes, int write)
{
    for (size_t off = 0; off < bytes; off += 0x10000u) {
        size_t chunk = bytes - off < 0x10000u ? bytes - off : 0x10000u;
        int rc = write ? c->session.noc.write(c->session.noc.user, (uint16_t)at.x, (uint16_t)at.y,
                                              (uint32_t)(address + off), (const unsigned char *)buf + off, chunk)
                       : c->session.noc.read(c->session.noc.user, (uint16_t)at.x, (uint16_t)at.y,
                                             (uint32_t)(address + off), (unsigned char *)buf + off, chunk);

        if (rc != FT_TT_OK)
            return rc;
    }
    return FT_TT_OK;
}

static int load_program(const char *name, ft_tt_program_directory *out)
{
    char path[512];
    const char *root = getenv("FT_TT_PROGRAM_DIR");

    snprintf(path, sizeof(path), "%s/%s", root && *root ? root : ".", name);
    return ft_tt_program_directory_load(path, 0x1Fu, out);
}

/** One launch: `tiles` MXFP8 tiles from DRAM bank 2, decoded tiles to bank 4 unless dropped. */
static int decode_launch(bench_context *c, const ft_tt_kernel_program *program, uint32_t tiles, arm a,
                         uint32_t *ticks)
{
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    ft_tt_launch_cb_entry placed[4];
    ft_tt_op_cb_request requests[4] = {{1, FT_TT_MXFP8_DECODE_IN_BYTES, (uint16_t)(2u * a.depth)},
                                       {2, FT_TT_MXFP8_DECODE_IN_BYTES, (uint16_t)(2u * a.depth)},
                                       {16, a.out_bytes, 4u},
                                       {24, STATUS_BYTES, 1u}};
    uint32_t reader[8], writer[6], compute[1] = {tiles}, status[2] = {0, 0};
    ft_tt_launch_config config;
    ft_tt_op_args args[5];
    ft_tt_noc_coord at = {c->x, c->y};
    int rc = ft_tt_op_program_load(&c->session.noc, c->x, c->y, program, NULL, &config);

    if (rc == FT_TT_OK)
        rc = ft_tt_op_cb_place(requests, 4u, placed, cb_buffer, sizeof(cb_buffer), &config.local_cb_mask);
    if (rc != FT_TT_OK)
        return rc;
    config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    config.brisc_noc_id = 0u;
    reader[0] = tiles;
    reader[1] = c->dram[DRAM_IN_BANK].x;
    reader[2] = c->dram[DRAM_IN_BANK].y;
    reader[3] = DRAM_BASE;
    reader[4] = DRAM_SCALE_BASE;
    reader[5] = a.depth;
    reader[6] = placed[3].address;
    reader[7] = a.l1_fed;
    writer[0] = tiles;
    writer[1] = c->dram[DRAM_OUT_BANK].x;
    writer[2] = c->dram[DRAM_OUT_BANK].y;
    writer[3] = DRAM_BASE;
    writer[4] = placed[3].address;
    writer[5] = a.drop;
    args[0] = (ft_tt_op_args){FT_TT_PROC_DM0, reader, 8u};
    args[1] = (ft_tt_op_args){FT_TT_PROC_DM1, writer, 6u};
    args[2] = (ft_tt_op_args){FT_TT_PROC_MATH0, compute, 1u};
    args[3] = (ft_tt_op_args){FT_TT_PROC_MATH1, compute, 1u};
    args[4] = (ft_tt_op_args){FT_TT_PROC_MATH2, compute, 1u};
    rc = ft_tt_op_launch(&c->session.noc, c->x, c->y, &config, cb_buffer, sizeof(cb_buffer), args, 5u, TIMEOUT_MS,
                         NULL);
    if (rc == FT_TT_OK)
        rc = noc_io(c, at, placed[3].address, status, sizeof(status), 0);
    *ticks = status[1] - status[0];
    return rc;
}

/** Decode `count` tiles already in DRAM with `program_name`, read the output back into `out`. */
static int decode_run(bench_context *c, const char *program_name, uint32_t count, arm a, void *out)
{
    ft_tt_program_directory program;
    const size_t bytes = (size_t)count * a.out_bytes;
    uint32_t ticks;
    int rc = load_program(program_name, &program);

    if (rc != FT_TT_OK)
        return rc;
    memset(out, 0xA5, bytes);
    rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, out, bytes, 1);
    if (rc == FT_TT_OK)
        rc = decode_launch(c, &program.program, count, a, &ticks);
    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, out, bytes, 0);
    ft_tt_program_directory_release(&program);
    return rc;
}

static uint32_t face_row(uint32_t i)
{
    return (i / 256u >= 2u ? 16u : 0u) + (i % 256u) / 16u;
}

/** FACT: the raw BFP8_B unpack of every byte (Float32 out, no decode), against +-m/64. */
static void stage_raw(bench_context *c)
{
    const arm a = {GATE_DEPTH, 0u, 0u, F32_TILE};
    uint32_t *card = malloc((size_t)F32_TILES * F32_TILE), seen80 = 0u, bad = 0u, first_bad_byte = 0u;
    uint32_t first_bad_bits = 0u, count80 = 0u;
    int rc;

    if (!card)
        return;
    rc = decode_run(c, "mxdec_raw", F32_TILES, a, card);
    ft_tt_test_check_fmt("raw unpack runs (facts follow)", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    for (uint32_t i = 0; rc == FT_TT_OK && i < F32_TILES * FT_TT_MXFP8_DECODE_TILE_VALUES; i++) {
        const uint8_t byte = c->data[i];
        const float m = (float)(byte & 0x7Fu) / 64.0f;
        const float want = (byte & 0x80u) ? -m : m;
        uint32_t want_bits;

        memcpy(&want_bits, &want, 4);
        if (byte == 0x80u) {
            seen80 = card[i];
            count80++;
        } else if (card[i] != want_bits && bad++ == 0u) {
            first_bad_byte = byte;
            first_bad_bits = card[i];
        }
    }
    if (rc == FT_TT_OK) {
        ft_tt_test_step("FACT BFP8_B unpack under exponent 127: %u of %u non-0x80 datums differ from +-m/64%s (first: "
                        "byte 0x%02x read 0x%08x)", bad, F32_TILES * FT_TT_MXFP8_DECODE_TILE_VALUES - count80,
                        bad ? "" : " — exact", first_bad_byte, first_bad_bits);
        ft_tt_test_step("FACT code 0x80 (%u datums) unpacks as 0x%08x", count80, seen80);
    }
    free(card);
}

static void stage_gates(bench_context *c, uint32_t *want32, uint32_t *red32, uint16_t *want, uint16_t *red,
                        uint16_t *got)
{
    const arm dram = {GATE_DEPTH, 0u, 0u, BF16_TILE}, l1 = {GATE_DEPTH, 1u, 0u, BF16_TILE};
    const arm f32 = {GATE_DEPTH, 0u, 0u, F32_TILE};
    const uint32_t slots = 2u * GATE_DEPTH;
    uint32_t *card32 = malloc((size_t)F32_TILES * F32_TILE);
    size_t bad, red_bad;
    int rc;

    if (!card32)
        return;
    ft_tt_mxfp8_decode_expect(c->data, c->scales, TILES, FT_TT_MXFP8_DECODE_RED_NONE, want32);
    ft_tt_mxfp8_decode_to_bf16(want32, TILES, want);
    rc = decode_run(c, "mxdec", TILES, dram, got);
    bad = ft_tt_mxfp8_decode_mismatches16(got, want, TILES);
    ft_tt_mxfp8_decode_expect(c->data, c->scales, TILES, FT_TT_MXFP8_DECODE_RED_U_PLUS_1, red32);
    ft_tt_mxfp8_decode_to_bf16(red32, TILES, red);
    red_bad = ft_tt_mxfp8_decode_mismatches16(got, red, TILES);
    ft_tt_test_check_fmt("GATE DRAM-fed: bf16 tiles IDENTICAL to the definition", rc == FT_TT_OK && bad == 0u,
                         "%zu of %u values differ (%s)", bad, TILES * FT_TT_MXFP8_DECODE_TILE_VALUES,
                         ft_tt_error_string(rc));
    ft_tt_test_check_fmt("RED: the same output against the u + 1 expectation DIFFERS", rc == FT_TT_OK && red_bad > 0u,
                         "%zu differ", red_bad);
    if (rc == FT_TT_OK && bad) {
        uint32_t subnormal_bad = 0u, shown = 0u;

        for (uint32_t i = 0; i < TILES * FT_TT_MXFP8_DECODE_TILE_VALUES; i++) {
            const uint8_t byte = c->data[i];

            if (got[i] == want[i])
                continue;
            subnormal_bad += ((byte >> 3) & 15u) == 0u;
            if (shown++ < 6u)
                ft_tt_test_step("FACT differs: byte 0x%02x scale %u card 0x%04x definition 0x%04x", byte,
                                c->scales[(i / FT_TT_MXFP8_DECODE_TILE_VALUES) * 32u +
                                          face_row(i % FT_TT_MXFP8_DECODE_TILE_VALUES)],
                                got[i], want[i]);
        }
        ft_tt_test_step("FACT %u of the differing values have an e4m3 subnormal byte (E = 0)", subnormal_bad);
    }

    rc = decode_run(c, "mxdec_f32", F32_TILES, f32, card32);
    bad = ft_tt_mxfp8_decode_mismatches32(card32, want32, F32_TILES);
    ft_tt_test_check_fmt("GATE Float32: the decode packed Float32 == the definition bit for bit",
                         rc == FT_TT_OK && bad == 0u, "%zu of %u differ (%s)", bad,
                         F32_TILES * FT_TT_MXFP8_DECODE_TILE_VALUES, ft_tt_error_string(rc));

    rc = decode_run(c, "mxdec", TILES, l1, got);
    for (uint32_t t = 0; t < TILES; t++)
        memcpy(red + (size_t)t * FT_TT_MXFP8_DECODE_TILE_VALUES,
               want + (size_t)(t % slots) * FT_TT_MXFP8_DECODE_TILE_VALUES, BF16_TILE);
    bad = ft_tt_mxfp8_decode_mismatches16(got, red, TILES);
    ft_tt_test_check_fmt("GATE L1-fed: tile t IDENTICAL to the definition of input tile t % slots",
                         rc == FT_TT_OK && bad == 0u, "%zu differ, %u slots (%s)", bad, slots, ft_tt_error_string(rc));

    {
        static const struct {
            const char *program, *what;
            ft_tt_mxfp8_decode_red red;
        } builds[2] = {{"mxdec_rebias", "rebias + 1 (x 2)", FT_TT_MXFP8_DECODE_RED_REBIAS},
                       {"mxdec_subred", "subnormal path off", FT_TT_MXFP8_DECODE_RED_SUBNORMAL}};

        for (uint32_t b = 0; b < 2u; b++) {
            rc = decode_run(c, builds[b].program, TILES, dram, got);
            bad = ft_tt_mxfp8_decode_mismatches16(got, want, TILES);
            ft_tt_mxfp8_decode_expect(c->data, c->scales, TILES, builds[b].red, red32);
            ft_tt_mxfp8_decode_to_bf16(red32, TILES, red);
            red_bad = ft_tt_mxfp8_decode_mismatches16(got, red, TILES);
            ft_tt_test_check_fmt("RED BUILD: DIFFERS from the definition", rc == FT_TT_OK && bad > 0u,
                                 "%s: %zu differ (%s)", builds[b].what, bad, ft_tt_error_string(rc));
            ft_tt_test_check_fmt("RED BUILD: ... and equals its predicted values", rc == FT_TT_OK && red_bad == 0u,
                                 "%s: %zu differ", builds[b].what, red_bad);
        }
    }
    free(card32);
}

/** Best and worst us a tile of `repeats` launches of `program_name` under `a`. */
static void price(bench_context *c, const char *program_name, const char *label, arm a)
{
    ft_tt_program_directory program;
    double best = 1e30, worst = 0.0;
    int rc = load_program(program_name, &program);

    if (rc != FT_TT_OK) {
        ft_tt_test_check_fmt("price program loads", 0, "%s: %s", program_name, ft_tt_error_string(rc));
        return;
    }
    for (uint32_t r = 0; rc == FT_TT_OK && r < c->repeats; r++) {
        uint32_t ticks = 0u;
        double us;

        rc = decode_launch(c, &program.program, TILES, a, &ticks);
        us = (double)ticks / TICKS_PER_US / TILES;
        best = us < best ? us : best;
        worst = us > worst ? us : worst;
    }
    if (rc == FT_TT_OK)
        ft_tt_test_step("PRICE %-34s %.4f us a tile (worst %.4f over %u launches)", label, best, worst, c->repeats);
    else
        ft_tt_test_check_fmt("price launches", 0, "%s: %s", label, ft_tt_error_string(rc));
    ft_tt_program_directory_release(&program);
}

int main(void)
{
    bench_context c;
    uint32_t index = 75u;
    const char *repeats = getenv("MXDEC_REPEATS");
    uint32_t *want32 = malloc((size_t)TILES * F32_TILE), *red32 = malloc((size_t)TILES * F32_TILE);
    uint16_t *want = malloc((size_t)TILES * BF16_TILE), *red = malloc((size_t)TILES * BF16_TILE);
    uint16_t *got = malloc((size_t)TILES * F32_TILE);
    int rc;

    memset(&c, 0, sizeof(c));
    c.repeats = repeats && *repeats ? (uint32_t)strtoul(repeats, NULL, 10) : 5u;
    c.data = malloc((size_t)TILES * FT_TT_MXFP8_DECODE_DATA_BYTES);
    c.scales = malloc((size_t)TILES * FT_TT_MXFP8_DECODE_SCALE_BYTES);
    if (!want32 || !red32 || !want || !red || !got || !c.data || !c.scales)
        return 1;
    ft_tt_test_step("MXFP8 software decode on one core (Inkling p150 plan 0.4), %u tiles", TILES);
    rc = ft_tt_hardware_session_open(&c.session);
    ft_tt_test_check_fmt("card opens", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        return ft_tt_test_finish();
    (void)ft_tt_tensix_index_from_environment(&index);
    rc = ft_tt_hardware_session_tensix(&c.session, index, &c.x, &c.y);
    if (rc == FT_TT_OK)
        rc = ft_tt_hardware_session_claim_cores(&c.session, &index, 1u, "inkling p150 mxfp8 decode bench", NULL, NULL);
    for (uint32_t bank = 0; bank < 8u && rc == FT_TT_OK; bank++)
        rc = ft_tt_coord_dram_bank(&c.session.grid, bank, FT_TT_COORD_TRANSLATED, &c.dram[bank]);
    if (rc == FT_TT_OK)
        rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &c.firmware);
    if (rc == FT_TT_OK)
        rc = ft_tt_core_boot_firmware(&c.session.noc, c.x, c.y, &c.firmware, NULL);
    ft_tt_test_check_fmt("Tensix claimed, firmware up", rc == FT_TT_OK, "index %u at (%u,%u): %s", index, c.x, c.y,
                         ft_tt_error_string(rc));
    if (rc != FT_TT_OK) {
        ft_tt_hardware_session_close(&c.session);
        return ft_tt_test_finish();
    }
    ft_tt_mxfp8_decode_input(TILES, c.data, c.scales);
    rc = noc_io(&c, c.dram[DRAM_IN_BANK], DRAM_BASE, c.data, (size_t)TILES * FT_TT_MXFP8_DECODE_DATA_BYTES, 1);
    if (rc == FT_TT_OK)
        rc = noc_io(&c, c.dram[DRAM_IN_BANK], DRAM_SCALE_BASE, c.scales,
                    (size_t)TILES * FT_TT_MXFP8_DECODE_SCALE_BYTES, 1);
    ft_tt_test_check_fmt("inputs staged in DRAM", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc == FT_TT_OK) {
        stage_raw(&c);
        stage_gates(&c, want32, red32, want, red, (uint16_t *)got);
        for (uint32_t pass = 0; pass < 2u; pass++) {
            ft_tt_test_step("PRICE pass %u", pass + 1u);
            price(&c, "mxdec", "decode DRAM-fed, depth 4, written", (arm){4u, 0u, 0u, BF16_TILE});
            price(&c, "mxdec", "decode DRAM-fed, depth 4, dropped", (arm){4u, 0u, 1u, BF16_TILE});
            price(&c, "mxdec", "decode DRAM-fed, depth 8, dropped", (arm){8u, 0u, 1u, BF16_TILE});
            price(&c, "mxdec", "decode L1-fed, depth 4, dropped", (arm){4u, 1u, 1u, BF16_TILE});
            price(&c, "mxdec_floor", "floor (no decode) L1-fed, dropped", (arm){4u, 1u, 1u, BF16_TILE});
        }
    }
    ft_tt_hardware_session_close(&c.session);
    free(want32);
    free(red32);
    free(want);
    free(red);
    free(got);
    free(c.data);
    free(c.scales);
    return ft_tt_test_finish();
}
