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
 *   ENGINE SHAPES  Nt 96; + three CB_IN1 chunks; + the 128-page A ring and word-13 bit 18 (the engine's
 *             defaults), each FULL vs the one-shot at that Nt: the first that does not complete names the knob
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
#include "../convert/ft_tt_weight_convert.h"
#include <fcntl.h>
#include <unistd.h>

#define KT 72u
#define NT_MAX 96u
#define DEPTH 8u
#define COLUMN_BLOCK 8u
#define BLOCKS 2u
#define TILE_VALUES 1024u
#define BF16_TILE 2048u
#define BFP8_TILE 1088u

/* The arm's shape: output columns a descriptor, CB_IN1 chunks, CB_IN0 pages, extra word-13 bits. The probes
 * and the first FULL run use the small one; the ENGINE SHAPES arms grow it toward the engine's (Nt 96, three
 * chunks, the 128-page A ring with bit 18). */
static struct {
    uint32_t nt, deep, a_pages, flags, base;
} g_shape = { 16u, 2u, DEPTH * 2u, 0u, 0x00200000u };
#define NT (g_shape.nt)
#define BLOCK_BYTES (NT * BF16_TILE)
#define C_BYTES (BLOCKS * BLOCK_BYTES)
#define C_BYTES_MAX (BLOCKS * NT_MAX * BF16_TILE)
#define B16_BYTES (KT * NT_MAX * BF16_TILE)
#define B8_BYTES (KT * NT_MAX * BFP8_TILE)
#define A_REUSE (1u << 18) /* word 13: kernels/resident_queue_protocol.h kMatmulAReuse */
#define SHAPE_NO_PIPE (1u << 31) /* the harness's own: send word 13 without bit 8 (the unpipelined reader) */
#define SHAPE_A_ROW0 (1u << 29) /* the harness's own: A holds row 0 only (rows 1-31 zero), as the engine stages it */
#define SHAPE_REAL_B (1u << 28) /* the harness's own: B = a real weight from the FTTW at B16_FTTW (B16_NAME) */
#define SHAPE_OWN (SHAPE_NO_PIPE | SHAPE_A_ROW0 | SHAPE_REAL_B)

#define BANK_A 0u
#define BANK_B8 (getenv("B16_B8BANK") ? (uint32_t)strtoul(getenv("B16_B8BANK"), NULL, 0) : 1u) /* the bfp8 control weight */
#define BANK_B16 (getenv("B16_BBANK") ? (uint32_t)strtoul(getenv("B16_BBANK"), NULL, 0) : 2u) /* the BF16 weight's bank */
#define BANK_C (getenv("B16_CBANK") ? (uint32_t)strtoul(getenv("B16_CBANK"), NULL, 0) : 3u) /* the output bank (the engine's result strip: 1) */
#define DRAM_BASE (g_shape.base) /* every buffer's byte offset in its bank: so no two buffers may share a bank */

#define CB_IN0 0u
#define CB_IN1 1u
#define CB_OUT 16u
/* The queue's ring and the CB-wait spin bound: the harness's defaults, or the engine's (B16_QCAP, B16_CBSPIN). */
#define QUEUE_CAPACITY (getenv("B16_QCAP") ? (uint32_t)strtoul(getenv("B16_QCAP"), NULL, 0) : 64u)
#define TIMEOUT_MS 20000u
#define IDLE_SPIN_LIMIT 400000000u
#define CB_SPIN_LIMIT (getenv("B16_CBSPIN") ? (uint32_t)strtoul(getenv("B16_CBSPIN"), NULL, 0) : 400000000u)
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
    const size_t tiles = (size_t)KT * NT_MAX;
    float *values = malloc(tiles * TILE_VALUES * sizeof(float));
    int rc = values ? FT_TT_OK : FT_TT_ENOMEM;

    g_random = 0x16bf0001u;
    for (size_t i = 0; i < (size_t)KT * TILE_VALUES; i++)
        t->a[i] = bf16_of(random_value());
    for (size_t i = 0; (g_shape.flags & SHAPE_A_ROW0) && i < (size_t)KT * TILE_VALUES; i++)
        if (!((i % TILE_VALUES) < 16u || ((i % TILE_VALUES) >= 256u && (i % TILE_VALUES) < 272u)))
            t->a[i] = 0u; /* row 0 = face 0 row 0 + face 1 row 0 */
    for (size_t i = 0; values && i < tiles * TILE_VALUES; i++) {
        values[i] = random_value() * 0.02f * (float)(1u << ((i / 16u) % 4u));
        t->b16[i] = bf16_of(values[i]);
    }
    if (rc == FT_TT_OK && ft_bfp_pack_tiles(FT_BFP_BFP8_B, values, tiles, t->b8) != FT_BFP_OK)
        rc = FT_TT_ERROR;
    if (rc == FT_TT_OK && (g_shape.flags & SHAPE_REAL_B)) { /* a real BF16 weight's first Kt x NT_MAX tiles, N-major */
        const char *path = getenv("B16_FTTW"), *name = getenv("B16_NAME") ? getenv("B16_NAME") : "blk.0.attn_q.weight";
        const int fd = path ? open(path, O_RDONLY) : -1;
        ft_tt_artifact_header header;
        ft_tt_artifact_entry entry_store, *entry = NULL;

        if (fd >= 0 && pread(fd, &header, sizeof(header), 0) == (ssize_t)sizeof(header) &&
            header.magic == FT_TT_ARTIFACT_MAGIC)
            for (uint32_t e = 0; !entry && e < header.tensor_count; e++)
                if (pread(fd, &entry_store, sizeof(entry_store),
                          (off_t)(header.directory_offset + (uint64_t)e * FT_TT_ARTIFACT_ENTRY_BYTES)) ==
                        (ssize_t)sizeof(entry_store) &&
                    strncmp(entry_store.name, name, sizeof(entry_store.name)) == 0)
                    entry = &entry_store;
        if (!entry || entry->tile_rows != KT || entry->tile_cols < NT_MAX || entry->byte_count < (uint64_t)B16_BYTES ||
            pread(fd, t->b16, B16_BYTES, (off_t)entry->data_offset) != (ssize_t)B16_BYTES) {
            fprintf(stderr, "real B: %s %s not usable (needs Kt %u, Nt >= %u)\n", path ? path : "(B16_FTTW unset)", name,
                    KT, NT_MAX);
            rc = FT_TT_EINVAL;
        } else {
            printf("info: real B from %s, %s (Kt %u Nt %u)\n", path, name, entry->tile_rows, entry->tile_cols);
        }
        if (fd >= 0)
            close(fd);
    }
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
        { CB_IN0, BF16_TILE, g_shape.a_pages },
        { CB_IN1, weight_page, DEPTH * COLUMN_BLOCK * g_shape.deep },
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
    words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] = 1u | ((g_shape.flags & SHAPE_NO_PIPE) ? 0u : (1u << 8)) | flags |
                                          (g_shape.flags & ~SHAPE_OWN);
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
        rc = ft_tt_coord_dram_port(&t->session.grid, bank, getenv("B16_PORT") ? (uint32_t)atoi(getenv("B16_PORT")) : 0u,
                                   FT_TT_COORD_TRANSLATED, &t->dram[bank]); /* B16_PORT: every bank through that port */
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

/* The CPU, with the standard tile: four 16 x 16 faces in order, a B tile's rows = K and columns = N, output row 0
 * in faces 0 and 1. Row 0 of block 0 (the activation's row 0 against every column) vs t->observed. */
static void cpu_row0_check(const bf16_test *t, const char *label)
{
    int by_col[32] = { 0 };
    size_t misses = 0;
    double ymax = 0.0, *want = calloc(NT * 32u, sizeof(double));
    const uint16_t *c = (const uint16_t *)t->observed;
    char what[160];

    for (uint32_t nt = 0; want && nt < NT; nt++)
        for (uint32_t nn = 0; nn < 32u; nn++) {
            double sum = 0.0;

            for (uint32_t kt = 0; kt < KT; kt++)
                for (uint32_t kk = 0; kk < 32u; kk++) {
                    const uint16_t a = t->a[(size_t)kt * TILE_VALUES + (kk / 16u) * 256u + kk % 16u];
                    const uint16_t b = t->b16[((size_t)nt * KT + kt) * TILE_VALUES +
                                              ((kk / 16u) * 2u + nn / 16u) * 256u + (kk % 16u) * 16u + nn % 16u];

                    sum += (double)float_of(a) * (double)float_of(b);
                }
            want[nt * 32u + nn] = sum;
            ymax = fmax(ymax, fabs(sum));
        }
    for (uint32_t nt = 0; want && nt < NT; nt++)
        for (uint32_t nn = 0; nn < 32u; nn++) {
            const double got = float_of(c[(size_t)nt * TILE_VALUES + (nn / 16u) * 256u + nn % 16u]);
            const double ref = want[nt * 32u + nn];
            int e;

            frexp(ref == 0.0 ? ldexp(1.0, -126) : fabs(ref), &e);
            if (!(fabs(got - ref) <= 2.0 * ldexp(1.0, e - 8) + 1e-3 * ymax)) {
                misses++;
                by_col[nn]++;
            }
        }
    printf("info: %s row 0 vs the CPU (standard tile): misses by column in tile:", label);
    for (int col = 0; col < 32; col++)
        printf(" %d", by_col[col]);
    printf("\n");
    snprintf(what, sizeof(what), "GATE: %s row 0 within 2 bf16 ulps of the CPU (standard face order)", label);
    ft_tt_test_check_fmt(what, want && misses == 0u, "%zu of %u outputs past the bar", misses, NT * 32u);
    free(want);
}

static void run_all(bf16_test *t)
{
    const uint32_t all_off = PROBE_NO_READ | PROBE_NO_COMPUTE | PROBE_NO_WRITE;
    double worst = 0.0;
    size_t past;
    int rc;

    /* DRAM CHECK (host only): a 64 KiB pattern written to each bank at 0x200000 and read back; mismatching bytes by
     * their place in a 2 KiB tile (face 0..3). */
    {
        static unsigned char pattern[65536], back[65536];
        const uint32_t saved = g_shape.base;

        for (size_t i = 0; i < sizeof(pattern); i++)
            pattern[i] = (unsigned char)((i * 131u + 7u) ^ (i >> 9));
        g_shape.base = 0x00200000u;
        for (uint32_t bank = 0; bank < 8u; bank++) {
            long bad[4] = { 0, 0, 0, 0 };

            memset(back, 0, sizeof(back));
            if (dram_io(t, bank, DRAM_BASE, pattern, sizeof(pattern), true) != FT_TT_OK ||
                dram_io(t, bank, DRAM_BASE, back, sizeof(back), false) != FT_TT_OK) {
                printf("info: DRAM CHECK bank %u: the access failed\n", bank);
                continue;
            }
            for (size_t i = 0; i < sizeof(pattern); i++)
                bad[(i % 2048u) / 512u] += pattern[i] != back[i];
            printf("info: DRAM CHECK bank %u (%u,%u): host write + read, bad bytes by face %ld %ld %ld %ld\n", bank,
                   (unsigned)t->dram[bank].x, (unsigned)t->dram[bank].y, bad[0], bad[1], bad[2], bad[3]);
        }
        g_shape.base = saved;
    }

    /* B16_FIRST: rtriad_bf16 as the FIRST program after the firmware boot (the engine's order: nothing ran on the
     * core before it), in the engine's shape, against the CPU. */
    if (getenv("B16_FIRST")) {
        g_shape.nt = 96u, g_shape.deep = 2u, g_shape.a_pages = 128u, g_shape.base = 0u;
        g_shape.flags = SHAPE_NO_PIPE | SHAPE_A_ROW0 | (getenv("B16_FTTW") ? SHAPE_REAL_B : 0u);
        ft_tt_test_step("FIRST: rtriad_bf16 before any other program on the core");
        rc = upload_operands(t);
        if (rc != FT_TT_OK || !run_arm(t, "FIRST completes", &t->bf16, BF16_TILE, BANK_B16, BLOCKS, 0u, 0u))
            return;
        cpu_row0_check(t, "FIRST");
        g_shape.nt = 16u, g_shape.deep = 2u, g_shape.a_pages = DEPTH * 2u, g_shape.flags = 0u;
        g_shape.base = 0x00200000u;
    }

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
    cpu_row0_check(t, "FULL");
    { /* which faces of the output tiles the card left as poison (unwritten), over both blocks */
        long poison[4] = { 0, 0, 0, 0 };

        for (size_t i = 0; i < C_BYTES; i++)
            poison[(i % 2048u) / 512u] += t->observed[i] == POISON;
        printf("info: FULL output in bank %u, poison bytes by face: %ld %ld %ld %ld (of %u each)\n", BANK_C, poison[0],
               poison[1], poison[2], poison[3], C_BYTES / 4u);
    }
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

    /* ENGINE SHAPES: the engine's knobs added one at a time; the first arm that does not complete names the
     * knob (and ends the run: the core is not reused). Each against the one-shot at the same Nt. */
    {
        static const struct {
            uint32_t nt, deep, a_pages, flags, base;
            const char *name;
        } shapes[] = {
            { 96u, 2u, DEPTH * 2u, SHAPE_NO_PIPE, 0x00200000u, "Nt 96, the unpipelined reader (word 13 = 1, the engine's word)" },
            { 96u, 2u, DEPTH * 2u, 0u, 0x00200000u, "Nt 96" },
            { 96u, 3u, DEPTH * 3u, 0u, 0x00200000u, "Nt 96, three CB_IN1 chunks" },
            { 96u, 3u, 128u, A_REUSE, 0x00200000u, "Nt 96, three chunks, the 128-page A ring + bit 18" },
            { 96u, 2u, DEPTH * 2u, SHAPE_NO_PIPE, 0u, "the engine's word with every buffer at address 0 of its bank" },
            { 96u, 2u, 128u, SHAPE_NO_PIPE, 0u, "the engine's word and CBs: a 128-page CB_IN0, unpipelined, no bit 18" },
            { 96u, 2u, 128u, SHAPE_NO_PIPE | SHAPE_A_ROW0, 0u, "as 6, A holding row 0 only (the engine's staging)" },
            { 96u, 2u, 128u, SHAPE_NO_PIPE | SHAPE_A_ROW0 | SHAPE_REAL_B, 0u, "as 7, B = the real weight (B16_FTTW)" },
        };

        for (size_t v = 0; v < sizeof(shapes) / sizeof(shapes[0]); v++) {
            char what[160];

            const bool upload = shapes[v].base != g_shape.base || ((shapes[v].flags ^ g_shape.flags) & (SHAPE_A_ROW0 | SHAPE_REAL_B)) != 0u;

            g_shape.nt = shapes[v].nt, g_shape.deep = shapes[v].deep;
            g_shape.a_pages = shapes[v].a_pages, g_shape.flags = shapes[v].flags;
            if (upload) { /* new operands: another offset, or A as the engine stages it */
                g_shape.base = shapes[v].base;
                if (upload_operands(t) != FT_TT_OK)
                    return;
            }
            ft_tt_test_step("ENGINE SHAPE %zu: %s", v + 1u, shapes[v].name);
            rc = poison_output(t);
            for (uint32_t b = 0; b < BLOCKS && rc == FT_TT_OK; b++)
                rc = run_oneshot(t, b);
            if (rc == FT_TT_OK)
                rc = dram_io(t, BANK_C, DRAM_BASE, t->reference, C_BYTES, false);
            ft_tt_test_check_fmt("  reference (one-shot at this Nt) completes", rc == FT_TT_OK, "rc=%d", rc);
            if (rc != FT_TT_OK)
                return;
            snprintf(what, sizeof(what), "ENGINE SHAPE %zu completes", v + 1u);
            if (!run_arm(t, what, &t->bf16, BF16_TILE, BANK_B16, BLOCKS, 0u, 0u))
                return;
            past = past_bar(t->observed, t->reference, &worst);
            ft_tt_test_check_fmt("  GATE: within 2 bf16 ulps of the one-shot", past == 0u,
                                 "%zu outputs past the bar, worst %.3f of it", past, worst);
            snprintf(what, sizeof(what), "ENGINE SHAPE %zu", v + 1u);
            cpu_row0_check(t, what);
            if (v + 1u == sizeof(shapes) / sizeof(shapes[0]) && getenv("B16_L1_DUMP")) {
                /* the core's CB config + five runtime-arg blocks (L1 0x14000 .. +0x400 + 5 x 0x80), to diff with the engine's */
                static unsigned char cfg[0x12000]; /* config, runtime args and the five text slabs: 0x14000 .. 0x26000 */
                FILE *dump = fopen(getenv("B16_L1_DUMP"), "wb");

                if (dump && t->session.noc.read(t->session.noc.user, (uint16_t)t->placement[0].x, (uint16_t)t->placement[0].y,
                                                FT_TT_OP_KERNEL_CONFIG_BASE, cfg, sizeof(cfg)) == FT_TT_OK)
                    fwrite(cfg, 1, sizeof(cfg), dump);
                if (dump && t->session.noc.read(t->session.noc.user, (uint16_t)t->placement[0].x, (uint16_t)t->placement[0].y,
                                                FT_TT_OP_QUEUE_BASE, cfg, 0x10000u) == FT_TT_OK)
                    fwrite(cfg, 1, 0x10000u, dump); /* then the queue: control block and parameter slots */
                if (dump)
                    fclose(dump);
            }
        }
    }
}

int main(int argc, char **argv)
{
    static bf16_test t;
    int rc;

    if (argc < 4) {
        fprintf(stderr, "usage: %s <rtriad_bfp8-dir> <rtriad_bf16-dir> <matmul-dir>\n", argv[0]);
        return 2;
    }
    /* Every buffer is at DRAM_BASE in its bank, so two in one bank overwrite each other: B16_BBANK=3 put the
     * weights under the output and failed on a good bank. Refused, not run. */
    {
        const uint32_t bank[4] = {BANK_A, BANK_B8, BANK_B16, BANK_C};
        static const char *const name[4] = {"A (0)", "B8 (B16_B8BANK)", "B16 (B16_BBANK)", "C (B16_CBANK)"};

        for (int i = 0; i < 4; i++)
            for (int j = i + 1; j < 4; j++)
                if (bank[i] == bank[j]) {
                    fprintf(stderr, "%s and %s are both in DRAM bank %u at the same address: give each its own bank\n",
                            name[i], name[j], bank[i]);
                    return 2;
                }
    }
    t.index = 75u;
    t.a = malloc((size_t)KT * BF16_TILE);
    t.b16 = malloc(B16_BYTES);
    t.b8 = malloc(B8_BYTES);
    t.observed = malloc(C_BYTES_MAX);
    t.reference = malloc(C_BYTES_MAX);
    t.first = malloc(C_BYTES_MAX);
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
