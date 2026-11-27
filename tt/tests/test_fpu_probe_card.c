/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * test_fpu_probe_card.c — the FPU precision probe on the card: how many mantissa bits the Float32
 * unpack, the fp32-Dst add and multiply, and the pack keep, at the GDN family's settings (HiFi4,
 * fp32 Dst). One core, one launch: three crafted A/B tile pairs in (ft_tt_fpu_probe.h), five
 * output tiles a pair out (kernels/fpu_probe_compute.c), each scored against every candidate rule.
 *
 * Checks: the launch completes; the biased add equals the card's own add + 0x1000 in every element
 * (the SFPU round bias works on fp32 Dst through the pack); every output has exactly one candidate
 * rule that matches all 3,072 elements. The rule table is the finding.
 *
 * Usage:  test_fpu_probe_card <fpu_probe program directory> [raw.bin]
 *         raw.bin receives, per pair, A, B and the 5 output tiles as fp32 words (7 x 4096 B a pair).
 *         FT_TT_TENSIX_INDEX picks the core (default 0). At every exit after the load the core is
 *         parked and its firmware booted again, so it is left firmware idle.
 *
 * Build:  make -f Makefile.fpu_probe PHASE1B=1 card
 */

#define _POSIX_C_SOURCE 200809L

#include "ft_tt_fpu_probe.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_phase2_l1_layout.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_test_report.h"

#include <stdio.h>
#include <string.h>

#define RUN_TIMEOUT_MS 5000u

#define FLOAT32_TILE_BYTES    4096u
#define FLOAT32_TILE_ELEMENTS (FLOAT32_TILE_BYTES / 4u)

#define CB_IN0 0u
#define CB_IN1 1u
#define CB_OUT 16u
#define CB_PAGE_COUNT 2u
#define CB_BYTES      (CB_PAGE_COUNT * FLOAT32_TILE_BYTES)
#define CB_IN0_ADDRESS 0x00030000u
#define CB_IN1_ADDRESS 0x00032000u
#define CB_OUT_ADDRESS 0x00034000u

#define SOURCE0_ADDRESS     0x00040000u
#define SOURCE1_ADDRESS     0x00044000u
#define DESTINATION_ADDRESS 0x00048000u

#define PAIRS     FT_TT_FPU_PROBE_PAIRS
#define OUT_TILES (FT_TT_FPU_PROBE_PAIRS * FT_TT_FPU_PROBE_OUTPUTS)

#define CB_CONFIG_BYTES (FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4u)

/** The L1 map, derived from where the firmware images landed rather than chosen. A
 *  file-scope object because every helper below needs it and threading one more
 *  parameter through all of them would say less than this comment does. Written once,
 *  in main(), before anything reads it. */
static ft_tt_phase2_l1_layout g_layout;

/**
 * Boot the firmware and DERIVE the L1 map from where its images landed.
 *
 * The map's base used to be the literal 0x14000. It is now the higher of "the top of the
 * five firmware images the loader just placed" and "the end of the regions the stock memory map
 * reserves above MEM_MAP_END", which is exactly what ft_tt_image_placement_l1_floor()
 * was written to compute and had no caller for.
 */
static int boot_and_derive_layout(const ft_tt_noc_access *noc, uint16_t x, uint16_t y,
                                  const ft_tt_firmware_set *firmware)
{
    ft_tt_image_placement placements[FT_TT_PROC_COUNT];
    int rc = ft_tt_core_boot_firmware(noc, x, y, firmware, placements);

    if (rc != FT_TT_OK)
        return rc;
    return ft_tt_phase2_l1_layout_derive(placements, FT_TT_PROC_COUNT, &g_layout);
}

/** Write the three CBs' config into L1 and hand back the launch message's mask. */
static int write_cb_config(const ft_tt_noc_access *noc, uint16_t x, uint16_t y, uint64_t *out_mask)
{
    static const uint32_t addresses[3] = {CB_IN0_ADDRESS, CB_IN1_ADDRESS, CB_OUT_ADDRESS};
    static const unsigned indices[3] = {CB_IN0, CB_IN1, CB_OUT};
    static uint8_t buffer[CB_CONFIG_BYTES];
    ft_tt_launch_cb_entry entries[3];
    unsigned entry;
    int rc;

    for (entry = 0; entry < 3u; entry++) {
        entries[entry].index = indices[entry];
        entries[entry].address = addresses[entry];
        entries[entry].size_bytes = CB_BYTES;
        entries[entry].page_size_bytes = FLOAT32_TILE_BYTES;
        entries[entry].page_count = CB_PAGE_COUNT;
    }
    rc = ft_tt_launch_encode_cb_config(entries, 3u, buffer, sizeof(buffer), out_mask);
    if (rc != FT_TT_OK)
        return rc;
    return noc->write(noc->user, x, y, g_layout.cb_config_address, buffer, sizeof(buffer));
}

static void build_config(const ft_tt_image_placement placements[FT_TT_PROC_COUNT], uint64_t cb_mask,
                         ft_tt_launch_config *out_config)
{
    unsigned processor;

    memset(out_config, 0, sizeof(*out_config));
    out_config->kernel_config_base = g_layout.kernel_config_base;
    out_config->enables = 0x1fu;
    out_config->local_cb_config_address = g_layout.cb_config_address;
    out_config->local_cb_mask = cb_mask;
    out_config->brisc_noc_id = 0u;

    for (processor = 0; processor < FT_TT_PROC_COUNT; processor++) {
        out_config->kernel_text_address[processor] = placements[processor].entry_address;
        out_config->kernel_text_bytes[processor] = placements[processor].text_bytes;
        out_config->runtime_args_address[processor] = ft_tt_phase2_runtime_args_address(&g_layout, processor);
    }
}

/** Reader: PAIRS tiles of A and B; writer: OUT_TILES tiles; TRISCs: PAIRS. */
static int plant_runtime_args(const ft_tt_noc_access *noc, uint16_t x, uint16_t y,
                              const ft_tt_launch_config *config)
{
    uint32_t reader_arguments[7] = {PAIRS, x, y, SOURCE0_ADDRESS, x, y, SOURCE1_ADDRESS};
    uint32_t writer_arguments[4] = {OUT_TILES, x, y, DESTINATION_ADDRESS};
    uint32_t pairs = PAIRS;
    unsigned processor;
    int rc;

    rc = ft_tt_launch_plant_runtime_args(noc, x, y, config->runtime_args_address[FT_TT_PROC_DM0],
                                         reader_arguments, 7u);
    if (rc == FT_TT_OK)
        rc = ft_tt_launch_plant_runtime_args(noc, x, y,
                                             config->runtime_args_address[FT_TT_PROC_DM1],
                                             writer_arguments, 4u);
    for (processor = FT_TT_PROC_MATH0; processor < FT_TT_PROC_COUNT && rc == FT_TT_OK; processor++)
        rc = ft_tt_launch_plant_runtime_args(noc, x, y, config->runtime_args_address[processor],
                                             &pairs, 1u);
    return rc;
}

static uint32_t g_in0[FT_TT_FPU_PROBE_TILE_ELEMENTS], g_in1[FT_TT_FPU_PROBE_TILE_ELEMENTS];
static uint32_t g_out[OUT_TILES][FT_TT_FPU_PROBE_TILE_ELEMENTS];

/** The crafted inputs into L1, the destination wiped. */
static int stage_buffers(const ft_tt_noc_access *noc, uint16_t x, uint16_t y)
{
    static uint32_t zero[FT_TT_FPU_PROBE_TILE_ELEMENTS];
    unsigned tile;
    int rc = FT_TT_OK;

    for (tile = 0; tile < PAIRS && rc == FT_TT_OK; tile++) {
        ft_tt_fpu_probe_inputs(tile, g_in0, g_in1);
        rc = noc->write(noc->user, x, y, SOURCE0_ADDRESS + tile * FLOAT32_TILE_BYTES, g_in0,
                        sizeof(g_in0));
        if (rc == FT_TT_OK)
            rc = noc->write(noc->user, x, y, SOURCE1_ADDRESS + tile * FLOAT32_TILE_BYTES, g_in1,
                            sizeof(g_in1));
    }
    for (tile = 0; tile < OUT_TILES && rc == FT_TT_OK; tile++)
        rc = noc->write(noc->user, x, y, DESTINATION_ADDRESS + tile * FLOAT32_TILE_BYTES, zero,
                        sizeof(zero));
    return rc;
}

/** Boot, load, run once, read every output tile, park. */
static int run_probe(ft_tt_hardware_session *session, uint16_t x, uint16_t y, const char *directory)
{
    ft_tt_firmware_set firmware;
    ft_tt_program_directory program;
    ft_tt_image_placement placements[FT_TT_PROC_COUNT];
    ft_tt_launch_config config;
    uint64_t cb_mask = 0;
    unsigned tile;
    int rc;

    rc = ft_tt_firmware_set_load(directory, &firmware);
    if (rc != FT_TT_OK)
        return rc;
    rc = ft_tt_program_directory_load(directory, 0x1fu, &program);
    if (rc != FT_TT_OK) {
        ft_tt_firmware_set_release(&firmware);
        return rc;
    }
    rc = boot_and_derive_layout(&session->noc, x, y, &firmware);
    if (rc == FT_TT_OK)
        rc = ft_tt_core_load_program(&session->noc, x, y, &program.program, placements);
    if (rc == FT_TT_OK)
        rc = write_cb_config(&session->noc, x, y, &cb_mask);
    if (rc == FT_TT_OK) {
        build_config(placements, cb_mask, &config);
        rc = plant_runtime_args(&session->noc, x, y, &config);
    }
    if (rc == FT_TT_OK)
        rc = stage_buffers(&session->noc, x, y);
    if (rc == FT_TT_OK)
        rc = ft_tt_launch_write_launch_message(&session->noc, x, y, &config);
    if (rc == FT_TT_OK)
        rc = ft_tt_launch_send_go(&session->noc, x, y);
    if (rc == FT_TT_OK)
        rc = ft_tt_launch_wait_done(&session->noc, x, y, RUN_TIMEOUT_MS, NULL);
    for (tile = 0; tile < OUT_TILES && rc == FT_TT_OK; tile++)
        rc = session->noc.read(session->noc.user, x, y, DESTINATION_ADDRESS + tile * FLOAT32_TILE_BYTES,
                               g_out[tile], FLOAT32_TILE_BYTES);
    /* Leave the core as Pantheon expects it: parked, then the firmware booted again, so it reads
     * "firmware idle" rather than "held in reset" (which only a rung-1 recovery clears). */
    (void)ft_tt_core_park(&session->noc, x, y);
    if (ft_tt_core_boot_firmware(&session->noc, x, y, &firmware, placements) != FT_TT_OK && rc == FT_TT_OK)
        rc = FT_TT_EIO;
    ft_tt_program_directory_release(&program);
    ft_tt_firmware_set_release(&firmware);
    return rc;
}

/** Score every rule over the three pairs; one fully matching rule per output is the finding. */
static void report_rules(void)
{
    unsigned count, out;
    const ft_tt_fpu_probe_rule *rules = ft_tt_fpu_probe_rules(&count);
    const unsigned total = PAIRS * FT_TT_FPU_PROBE_TILE_ELEMENTS;

    for (out = 0; out < FT_TT_FPU_PROBE_OUTPUTS; out++) {
        unsigned full = 0, r;

        for (r = 0; r < count; r++) {
            unsigned hits = 0, pair;

            if ((unsigned)rules[r].output != out)
                continue;
            for (pair = 0; pair < PAIRS; pair++)
                hits += ft_tt_fpu_probe_score(&rules[r], pair,
                                              g_out[pair * FT_TT_FPU_PROBE_OUTPUTS + out],
                                              g_out[pair * FT_TT_FPU_PROBE_OUTPUTS +
                                                    FT_TT_FPU_PROBE_ADD]);
            printf("  output %u  %-40s %4u of %u%s\n", out, rules[r].name, hits, total,
                   hits == total ? "  <- MATCH" : "");
            full += hits == total;
        }
        if (out == FT_TT_FPU_PROBE_ADD_BIASED)
            ft_tt_test_check_fmt("the SFPU round bias: biased add == add + 0x1000 everywhere",
                                 full == 1u, "%u", full);
        else
            ft_tt_test_check_fmt("exactly one candidate rule matches this output", full == 1u,
                                 "output %u: %u", out, full);
    }
}

/** Per pair: A, B, then the 5 outputs, fp32 words. */
static int write_raw(const char *path)
{
    FILE *out = fopen(path, "wb");
    unsigned pair, ok = 1;

    if (out == NULL)
        return -1;
    for (pair = 0; pair < PAIRS && ok; pair++) {
        ft_tt_fpu_probe_inputs(pair, g_in0, g_in1);
        ok = fwrite(g_in0, sizeof(g_in0), 1, out) == 1 && fwrite(g_in1, sizeof(g_in1), 1, out) == 1 &&
             fwrite(g_out[pair * FT_TT_FPU_PROBE_OUTPUTS], sizeof(g_out[0]), FT_TT_FPU_PROBE_OUTPUTS,
                    out) == FT_TT_FPU_PROBE_OUTPUTS;
    }
    return (fclose(out) == 0 && ok) ? 0 : -1;
}

int main(int argc, char **argv)
{
    ft_tt_hardware_session session;
    uint16_t x = 0, y = 0;
    int rc;

    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s <fpu_probe program directory> [raw.bin]\n", argv[0]);
        return 2;
    }
    rc = ft_tt_hardware_session_open(&session);
    if (rc != FT_TT_OK) {
        fprintf(stderr, "test_fpu_probe_card: no card session (rc %d)\n", rc);
        return 1;
    }
    rc = ft_tt_hardware_session_tensix_from_environment(&session, &x, &y, NULL);
    if (rc != FT_TT_OK) {
        ft_tt_hardware_session_close(&session);
        return 1;
    }
    ft_tt_test_step("FPU precision probe on Tensix (%u,%u): Float32, fp32 Dst, HiFi4", x, y);
    rc = run_probe(&session, x, y, argv[1]);
    ft_tt_test_check_fmt("the probe ran and every output tile was read", rc == FT_TT_OK, "rc=%d", rc);
    if (rc == FT_TT_OK)
        report_rules();
    if (rc == FT_TT_OK && argc == 3)
        ft_tt_test_check_fmt("the raw tiles were written", write_raw(argv[2]) == 0, "%s", argv[2]);
    ft_tt_hardware_session_close(&session);
    return ft_tt_test_finish();
}
