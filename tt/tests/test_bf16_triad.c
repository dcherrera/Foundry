/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_bf16_triad.c
 * @brief On the card, one core: `rtriad_bf16`, the resident matmul triad with Float16_b (2,048 B) weight pages,
 *   isolated from any engine. Its first descriptor never completed under Pantheon; this finds where it stops.
 *
 * ARMS, each on a fresh triad, in order; the first that does not complete ends the run (a stuck core is not
 * reused):
 *   CONTROL   `rtriad_bfp8` on Bfp8_b weights, the same shape and words: the harness itself works
 *   REFERENCE the one-shot `matmul` (Float16_b) on the BF16 weights, two output blocks
 *   PROBE 1   `rtriad_bf16`, word 13 NoRead | NoCompute | NoWrite: the queue and the CB handshakes only
 *   PROBE 2   NoCompute | NoWrite: the reader's DRAM reads
 *   PROBE 3   NoWrite: reads + compute
 *   FULL      two descriptors (blocks 0, 1), then the same two again (repeat)
 *   RED       descriptor 0's B base one tile on: must MISS the bar
 * GATES: every arm completes and retires when asked; FULL within 2 bf16 ulps (+ 1e-3 of the block's max |y|) of
 *   the one-shot on every output and byte-identical to its own repeat; RED past that bar. Byte identity with the
 *   one-shot is reported, not gated (the one-shot is built without the resident DST sync).
 *
 * Shape: Mt 1, Kt 72 (Inkling's hidden 2,304), Nt 16, depth 8, NB 8, N-major, pipelined reader.
 *
 * Usage (detached, the core idle; programs exploded from the blob under <prog>):
 *   FT_TT_FIRMWARE_DIR=<prog>/rtriad_bfp8 FT_TT_TENSIX_INDEX=75 \
 *     ./build-bf16/test_bf16_triad <prog>/rtriad_bfp8 <prog>/rtriad_bf16 <prog>/matmul
 *
 * @status New 2026-12-17.
 * @issues None
 * @todo   None
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../convert/ft_bfp.h"
#include "../kernels/resident_matmul_block_protocol.h"
#include "../kernels/resident_matmul_multicast_protocol.h"
#include "ft_tt_group.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_op_dispatch.h"
#include "ft_tt_op_l1_layout.h"
#include "ft_tt_op_matmul.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_queue.h"
#include "ft_tt_test_report.h"
#include "ft_tt_watchdog.h"

#define KT 72u
#define NT 16u
#define DEPTH 8u
#define COLUMN_BLOCK 8u
#define BLOCKS 2u
#define TILE_VALUES 1024u
#define BF16_TILE 2048u
#define BFP8_TILE 1088u
#define BLOCK_BYTES (NT * BF16_TILE)
#define C_BYTES (BLOCKS * BLOCK_BYTES)
#define B16_BYTES (KT * NT * BF16_TILE)
#define B8_BYTES (KT * NT * BFP8_TILE)

#define BANK_A 0u
#define BANK_B8 1u
#define BANK_B16 2u
#define BANK_C 3u
#define DRAM_BASE 0x00200000u

#define CB_IN0 0u
#define CB_IN1 1u
#define CB_OUT 16u
#define QUEUE_CAPACITY 64u
#define TIMEOUT_MS 20000u
#define IDLE_SPIN_LIMIT 400000000u
#define CB_SPIN_LIMIT 400000000u
#define POISON 0x5Au
/* Word 13 probe bits, mirrors of kernels/resident_queue_protocol.h (a kernel header; it does not build on the host). */
#define PROBE_NO_READ (1u << 12)
#define PROBE_NO_COMPUTE (1u << 13)
#define PROBE_NO_WRITE (1u << 14)
#define TRIAD_MASK                                                                    \
    ((1u << FT_TT_PROC_DM0) | (1u << FT_TT_PROC_DM1) | (1u << FT_TT_PROC_MATH0) |     \
     (1u << FT_TT_PROC_MATH1) | (1u << FT_TT_PROC_MATH2))

typedef struct {
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    ft_tt_noc_coord dram[8];
    uint32_t index;
    ft_tt_launch_core_placement placement[1];
    ft_tt_queue queue[1];
    ft_tt_core_group group;
    ft_tt_program_directory bfp8, bf16, oneshot;
    ft_tt_launch_config config;
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    uint16_t *a, *b16;
    unsigned char *b8, *observed, *reference, *first;
    bool stuck; /* a triad did not retire: nothing more runs on this core */
} bf16_test;

static uint32_t g_random = 1u;

static float random_value(void)
{
    g_random = g_random * 1664525u + 1013904223u;
    return ((float)(g_random >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
}

static uint16_t bf16_of(float value)
{
    uint32_t u;

    memcpy(&u, &value, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static float float_of(uint16_t bits)
{
    uint32_t u = (uint32_t)bits << 16;
    float value;

    memcpy(&value, &u, 4);
    return value;
}

static int dram_io(bf16_test *t, uint32_t bank, uint32_t address, void *bytes, size_t count, bool write)
{
    size_t offset = 0;

    while (offset < count) {
        size_t chunk = count - offset > 0x10000u ? 0x10000u : count - offset;
        int rc = write ? t->session.noc.write(t->session.noc.user, (uint16_t)t->dram[bank].x,
                                              (uint16_t)t->dram[bank].y, (uint64_t)address + offset,
                                              (unsigned char *)bytes + offset, chunk)
                       : t->session.noc.read(t->session.noc.user, (uint16_t)t->dram[bank].x,
                                             (uint16_t)t->dram[bank].y, (uint64_t)address + offset,
                                             (unsigned char *)bytes + offset, chunk);
        if (rc != FT_TT_OK)
            return rc;
        offset += chunk;
    }
    return FT_TT_OK;
}

/** A (Kt bf16 tiles), the weight as BF16 tiles and the same values packed Bfp8_b (the control), uploaded. */
static int upload_operands(bf16_test *t)
{
    const size_t tiles = (size_t)KT * NT;
    float *values = malloc(tiles * TILE_VALUES * sizeof(float));
    int rc = values ? FT_TT_OK : FT_TT_ENOMEM;

    g_random = 0x16bf0001u;
    for (size_t i = 0; i < (size_t)KT * TILE_VALUES; i++)
        t->a[i] = bf16_of(random_value());
    for (size_t i = 0; values && i < tiles * TILE_VALUES; i++) {
        values[i] = random_value() * 0.02f * (float)(1u << ((i / 16u) % 4u));
        t->b16[i] = bf16_of(values[i]);
    }
    if (rc == FT_TT_OK && ft_bfp_pack_tiles(FT_BFP_BFP8_B, values, tiles, t->b8) != FT_BFP_OK)
        rc = FT_TT_ERROR;
    free(values);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_A, DRAM_BASE, t->a, (size_t)KT * BF16_TILE, true);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_B16, DRAM_BASE, t->b16, B16_BYTES, true);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_B8, DRAM_BASE, t->b8, B8_BYTES, true);
    return rc;
}

static int poison_output(bf16_test *t)
{
    memset(t->observed, POISON, C_BYTES);
    return dram_io(t, BANK_C, DRAM_BASE, t->observed, C_BYTES, true);
}

/** Two chunks of depth x NB weight pages at the program's page size, as the engine places them. */
static int place_cbs(bf16_test *t, uint32_t weight_page)
{
    ft_tt_op_cb_request requests[3] = {
        { CB_IN0, BF16_TILE, DEPTH * 2u },
        { CB_IN1, weight_page, DEPTH * COLUMN_BLOCK * 2u },
        { CB_OUT, BF16_TILE, 2u },
    };
    ft_tt_launch_cb_entry placed[3];

    t->config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    t->config.brisc_noc_id = 0u;
    return ft_tt_op_cb_place(requests, 3u, placed, t->cb_buffer, sizeof(t->cb_buffer), &t->config.local_cb_mask);
}

/** Load, stage and kick one triad: SOLO cooperative tail, ten queue args on every processor. */
static int start_triad(bf16_test *t, const ft_tt_program_directory *program, uint32_t weight_page)
{
    static const unsigned processors[5] = { FT_TT_PROC_DM0, FT_TT_PROC_DM1, FT_TT_PROC_MATH0, FT_TT_PROC_MATH1,
                                            FT_TT_PROC_MATH2 };
    const ft_tt_launch_core_placement *core = &t->placement[0];
    uint32_t args[5][kArgCoopCount];
    ft_tt_op_args blocks[5];
    int rc;

    memset(args, 0, sizeof(args));
    rc = ft_tt_op_program_load(&t->session.noc, core->x, core->y, &program->program, NULL, &t->config);
    if (rc == FT_TT_OK)
        rc = place_cbs(t, weight_page);
    if (rc == FT_TT_OK)
        rc = ft_tt_queue_init(&t->session.noc, core->x, core->y, FT_TT_OP_QUEUE_BASE, QUEUE_CAPACITY,
                              ft_tt_queue_make_nonce(), &t->queue[0]);
    for (unsigned p = 0; p < 5u && rc == FT_TT_OK; p++) {
        ft_tt_queue_kernel_binding binding;

        rc = ft_tt_group_kernel_binding(&t->group, 0u, processors[p], FT_TT_PROC_DM1, IDLE_SPIN_LIMIT,
                                        CB_SPIN_LIMIT, &binding);
        if (rc == FT_TT_OK)
            rc = ft_tt_queue_kernel_args(&t->queue[0], &binding, args[p]);
        blocks[p].processor = processors[p];
        blocks[p].values = args[p];
        blocks[p].count = p == 0u ? kArgCoopCount : FT_TT_QUEUE_KERNEL_ARG_COUNT;
    }
    args[0][kArgCoopRole] = FT_TT_RESIDENT_COOP_ROLE_SOLO;
    if (rc == FT_TT_OK)
        rc = poison_output(t);
    if (rc == FT_TT_OK)
        rc = ft_tt_op_stage(&t->session.noc, core->x, core->y, &t->config, t->cb_buffer, sizeof(t->cb_buffer),
                            blocks, 5u);
    if (rc == FT_TT_OK)
        rc = ft_tt_launch_send_go(&t->session.noc, core->x, core->y);
    return rc;
}

/** Descriptor words for output block `block`: the weight in `bank` (`b_offset` bytes on), word 13 `flags`. */
static void descriptor_words(const bf16_test *t, uint32_t bank, uint32_t b_offset, uint32_t block, uint32_t flags,
                             uint32_t words[FT_TT_QUEUE_MATMUL_WORDS])
{
    memset(words, 0, FT_TT_QUEUE_MATMUL_WORDS * sizeof(uint32_t));
    words[FT_TT_QUEUE_MATMUL_TILE_ROWS] = 1u;
    words[FT_TT_QUEUE_MATMUL_TILE_INNER] = KT;
    words[FT_TT_QUEUE_MATMUL_TILE_COLS] = NT;
    words[FT_TT_QUEUE_MATMUL_A_X] = t->dram[BANK_A].x;
    words[FT_TT_QUEUE_MATMUL_A_Y] = t->dram[BANK_A].y;
    words[FT_TT_QUEUE_MATMUL_A_BASE] = DRAM_BASE;
    words[FT_TT_QUEUE_MATMUL_B_X] = t->dram[bank].x;
    words[FT_TT_QUEUE_MATMUL_B_Y] = t->dram[bank].y;
    words[FT_TT_QUEUE_MATMUL_B_BASE] = DRAM_BASE + b_offset;
    words[FT_TT_QUEUE_MATMUL_C_X] = t->dram[BANK_C].x;
    words[FT_TT_QUEUE_MATMUL_C_Y] = t->dram[BANK_C].y;
    words[FT_TT_QUEUE_MATMUL_C_BASE] = DRAM_BASE + block * BLOCK_BYTES;
    words[FT_TT_QUEUE_MATMUL_DEPTH] = DEPTH;
    words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] = 1u | (1u << 8) | flags;
    words[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] = ftmm_block_word(1u, COLUMN_BLOCK);
}

/**
 * One arm: a fresh triad of `program`, `count` descriptors (descriptor k writes block k; descriptor 0's B base
 * `red_offset` bytes on), wait, retire, read the output. False when it did not complete or retire (t->stuck).
 */
static bool run_arm(bf16_test *t, const char *name, const ft_tt_program_directory *program, uint32_t weight_page,
                    uint32_t bank, uint32_t count, uint32_t flags, uint32_t red_offset)
{
    uint32_t completed = 0u, error = 0u, unstopped = 0u;
    bool done;
    int rc = start_triad(t, program, weight_page);

    for (uint32_t k = 0; k < count && rc == FT_TT_OK; k++) {
        uint32_t words[FT_TT_QUEUE_MATMUL_WORDS];
        ft_tt_queue_descriptor descriptor;
        uint32_t address = 0u;

        descriptor_words(t, bank, k == 0u ? red_offset : 0u, k, flags, words);
        rc = ft_tt_queue_write_matmul_parameters(&t->session.noc, &t->queue[0], k, words, &address);
        memset(&descriptor, 0, sizeof(descriptor));
        descriptor.opcode = FT_TT_QUEUE_OP_MATMUL;
        descriptor.a0 = address;
        if (rc == FT_TT_OK)
            rc = ft_tt_queue_enqueue(&t->session.noc, &t->queue[0], &descriptor, 1u);
    }
    done = rc == FT_TT_OK &&
           ft_tt_queue_wait_completed(&t->session.noc, &t->queue[0], count, TIMEOUT_MS, &completed) == FT_TT_OK;
    (void)ft_tt_queue_read_field(&t->session.noc, &t->queue[0], FT_TT_QUEUE_FIELD_ERROR, &error);
    ft_tt_test_check_fmt(name, done && error == 0u, "rc=%d completed %u of %u, error %u", rc, completed, count,
                         error);
    {
        ft_tt_core_group solo = t->group;

        solo.cores.count = 1u;
        rc = ft_tt_watchdog_shutdown(&t->session.noc, &solo, TIMEOUT_MS, &unstopped);
        ft_tt_test_check_fmt("  ... and the triad retires when asked", rc == FT_TT_OK && unstopped == 0u,
                             "rc=%d unstopped=%u", rc, unstopped);
    }
    if (!done || error != 0u || rc != FT_TT_OK || unstopped != 0u) {
        t->stuck = true;
        return false;
    }
    return dram_io(t, BANK_C, DRAM_BASE, t->observed, C_BYTES, false) == FT_TT_OK;
}

/** The one-shot Float16_b matmul on the BF16 weight into block `block`. */
static int run_oneshot(bf16_test *t, uint32_t block)
{
    ft_tt_op_matmul_request request;

    memset(&request, 0, sizeof(request));
    request.tile_rows = 1u;
    request.tile_inner = KT;
    request.tile_cols = NT;
    request.prefetch_tiles = DEPTH;
    request.weight_n_major = 1u;
    request.activation =
        (ft_tt_op_operand){ (uint16_t)t->dram[BANK_A].x, (uint16_t)t->dram[BANK_A].y, DRAM_BASE, BF16_TILE };
    request.weight =
        (ft_tt_op_operand){ (uint16_t)t->dram[BANK_B16].x, (uint16_t)t->dram[BANK_B16].y, DRAM_BASE, BF16_TILE };
    request.output = (ft_tt_op_operand){ (uint16_t)t->dram[BANK_C].x, (uint16_t)t->dram[BANK_C].y,
                                         DRAM_BASE + block * BLOCK_BYTES, BF16_TILE };
    return ft_tt_op_matmul_run(&t->session.noc, t->placement[0].x, t->placement[0].y, &t->oneshot.program,
                               &request, TIMEOUT_MS);
}

static size_t poison_bytes(const unsigned char *a, size_t count)
{
    size_t n = 0;

    for (size_t i = 0; i < count; i++)
        n += a[i] == POISON;
    return n;
}

/** Outputs of `got` past 2 bf16 ulps of `want` + 1e-3 of the block's max |want|; *worst = the largest ratio. */
static size_t past_bar(const unsigned char *got, const unsigned char *want, double *worst)
{
    size_t n = 0;

    *worst = 0.0;
    for (uint32_t b = 0; b < BLOCKS; b++) {
        const uint16_t *g = (const uint16_t *)(got + b * BLOCK_BYTES), *w = (const uint16_t *)(want + b * BLOCK_BYTES);
        const size_t values = BLOCK_BYTES / 2u;
        double ymax = 0.0;

        for (size_t i = 0; i < values; i++)
            ymax = fmax(ymax, fabs((double)float_of(w[i])));
        for (size_t i = 0; i < values; i++) {
            const double ref = float_of(w[i]), d = fabs((double)float_of(g[i]) - ref);
            int e;
            double bar;

            frexp(ref == 0.0 ? ldexp(1.0, -126) : fabs(ref), &e);
            bar = 2.0 * ldexp(1.0, e - 8) + 1e-3 * ymax;
            n += !(d <= bar);
            *worst = fmax(*worst, isfinite(d) ? d / bar : INFINITY);
        }
    }
    return n;
}

/** Claim the core, load the three program directories, boot the firmware. */
static int open_card(bf16_test *t, char **argv)
{
    int rc = ft_tt_hardware_session_open(&t->session);

    if (rc != FT_TT_OK)
        return rc;
    (void)ft_tt_tensix_index_from_environment(&t->index);
    rc = ft_tt_hardware_session_claim_cores(&t->session, &t->index, 1u, "bf16 triad", NULL, NULL);
    for (uint32_t bank = 0; bank < 8u && rc == FT_TT_OK; bank++)
        rc = ft_tt_coord_dram_bank(&t->session.grid, bank, FT_TT_COORD_TRANSLATED, &t->dram[bank]);
    if (rc == FT_TT_OK)
        rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &t->firmware);
    if (rc == FT_TT_OK)
        rc = ft_tt_program_directory_load(argv[1], TRIAD_MASK, &t->bfp8);
    if (rc == FT_TT_OK)
        rc = ft_tt_program_directory_load(argv[2], TRIAD_MASK, &t->bf16);
    if (rc == FT_TT_OK)
        rc = ft_tt_program_directory_load(argv[3], TRIAD_MASK, &t->oneshot);
    if (rc == FT_TT_OK) {
        memset(&t->group, 0, sizeof(t->group));
        t->group.first_tensix_index = t->index;
        t->group.tensix_index_count = 1u;
        t->group.queues = t->queue;
        t->group.resident_processor_mask = TRIAD_MASK;
        rc = ft_tt_launch_core_set_init(&t->group.cores, t->placement, 1u);
        if (rc == FT_TT_OK)
            rc = ft_tt_launch_core_set_add_tensix(&t->group.cores, &t->session.grid, t->index, NULL);
    }
    if (rc == FT_TT_OK)
        rc = ft_tt_core_boot_firmware(&t->session.noc, t->placement[0].x, t->placement[0].y, &t->firmware, NULL);
    return rc;
}

static void run_all(bf16_test *t)
{
    const uint32_t all_off = PROBE_NO_READ | PROBE_NO_COMPUTE | PROBE_NO_WRITE;
    double worst = 0.0;
    size_t past;
    int rc;

    ft_tt_test_step("operands: Kt %u, Nt %u, depth %u, NB %u", KT, NT, DEPTH, COLUMN_BLOCK);
    rc = upload_operands(t);
    ft_tt_test_check_fmt("operands uploaded", rc == FT_TT_OK, "rc=%d", rc);
    if (rc != FT_TT_OK)
        return;

    ft_tt_test_step("CONTROL: rtriad_bfp8 on the Bfp8_b weight");
    if (!run_arm(t, "CONTROL rtriad_bfp8, 2 descriptors, completes", &t->bfp8, BFP8_TILE, BANK_B8, BLOCKS, 0u, 0u))
        return;
    ft_tt_test_check_fmt("CONTROL overwrote the poison", poison_bytes(t->observed, C_BYTES) * 100u < C_BYTES,
                         "%zu poison bytes", poison_bytes(t->observed, C_BYTES));

    ft_tt_test_step("REFERENCE: one-shot matmul (Float16_b) on the BF16 weight");
    rc = poison_output(t);
    for (uint32_t b = 0; b < BLOCKS && rc == FT_TT_OK; b++)
        rc = run_oneshot(t, b);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_C, DRAM_BASE, t->reference, C_BYTES, false);
    ft_tt_test_check_fmt("REFERENCE completes and overwrote the poison",
                         rc == FT_TT_OK && poison_bytes(t->reference, C_BYTES) * 100u < C_BYTES, "rc=%d", rc);
    if (rc != FT_TT_OK)
        return;

    ft_tt_test_step("PROBES: rtriad_bf16, one descriptor each");
    if (!run_arm(t, "PROBE 1 (no read, no compute, no write) completes", &t->bf16, BF16_TILE, BANK_B16, 1u, all_off,
                 0u))
        return;
    if (!run_arm(t, "PROBE 2 (reads only) completes", &t->bf16, BF16_TILE, BANK_B16, 1u,
                 PROBE_NO_COMPUTE | PROBE_NO_WRITE, 0u))
        return;
    if (!run_arm(t, "PROBE 3 (reads + compute, no write) completes", &t->bf16, BF16_TILE, BANK_B16, 1u,
                 PROBE_NO_WRITE, 0u))
        return;

    ft_tt_test_step("FULL: rtriad_bf16, 2 descriptors, twice");
    if (!run_arm(t, "FULL completes", &t->bf16, BF16_TILE, BANK_B16, BLOCKS, 0u, 0u))
        return;
    memcpy(t->first, t->observed, C_BYTES);
    past = past_bar(t->observed, t->reference, &worst);
    ft_tt_test_check_fmt("GATE: FULL within 2 bf16 ulps of the one-shot", past == 0u,
                         "%zu of %u outputs past the bar, worst %.3f of it", past, C_BYTES / 2u, worst);
    {
        size_t differ = 0;

        for (size_t i = 0; i < C_BYTES; i++)
            differ += t->observed[i] != t->reference[i];
        printf("info: FULL vs one-shot: %zu of %u bytes differ%s\n", differ, C_BYTES,
               differ == 0u ? " (BYTE-IDENTICAL)" : "");
    }
    if (!run_arm(t, "FULL repeat completes", &t->bf16, BF16_TILE, BANK_B16, BLOCKS, 0u, 0u))
        return;
    ft_tt_test_check("GATE: FULL repeat byte-identical", memcmp(t->observed, t->first, C_BYTES) == 0,
                     "the two FULL runs differ");

    ft_tt_test_step("RED: descriptor 0's B base one tile on");
    if (!run_arm(t, "RED completes", &t->bf16, BF16_TILE, BANK_B16, BLOCKS, 0u, BF16_TILE))
        return;
    past = past_bar(t->observed, t->reference, &worst);
    ft_tt_test_check_fmt("RED: past the bar (must be)", past > 0u, "%zu outputs past the bar", past);
}

int main(int argc, char **argv)
{
    static bf16_test t;
    int rc;

    if (argc < 4) {
        fprintf(stderr, "usage: %s <rtriad_bfp8-dir> <rtriad_bf16-dir> <matmul-dir>\n", argv[0]);
        return 2;
    }
    t.index = 75u;
    t.a = malloc((size_t)KT * BF16_TILE);
    t.b16 = malloc(B16_BYTES);
    t.b8 = malloc(B8_BYTES);
    t.observed = malloc(C_BYTES);
    t.reference = malloc(C_BYTES);
    t.first = malloc(C_BYTES);
    if (!t.a || !t.b16 || !t.b8 || !t.observed || !t.reference || !t.first)
        return 1;

    rc = open_card(&t, argv);
    ft_tt_test_check_fmt("core claimed, programs loaded, firmware up", rc == FT_TT_OK, "index %u: %s", t.index,
                         ft_tt_error_string(rc));
    if (rc == FT_TT_OK)
        run_all(&t);
    if (t.stuck)
        printf("STOPPED: an arm did not complete or retire; core %u needs the recovery ladder\n", t.index);
    ft_tt_hardware_session_close(&t.session);
    return ft_tt_test_finish();
}
