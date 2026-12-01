/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ingottt_probe.c
 * @brief IngotTT P2 on the card: does streaming IngotTT E2 weights (convert/ft_tt_ingottt.h) into
 *   Bfp8_b super pages, exponent heads rebuilt on a data mover, keep up with today's plain Bfp8_b
 *   read? The go / no-go for on-card decode.
 *
 * DATA: a synthetic N-major Bfp8_b tensor (Kt x Nt tiles, random weights through ft_bfp_pack_tiles)
 *   encoded by the real encoder (ft_tt_ingottt_encode_tensor); each core's DRAM region holds that
 *   IngotTT payload, the plain tiles (control) and a verify output.
 * GATE: the super read + reader rebuild (kernels/ingottt_probe_dataflow.c mode 3) writes back every
 *   tile BYTE-IDENTICAL to the plain tiles; the TRISC rebuild of strip 0 gives the same exponent
 *   heads. RED: the program built with the red rebuild must DIFFER, both ways.
 * PRICE (one core): rebuild tiles/us L1 -> L1 on BRISC, NCRISC, the TRISCs.
 * PRICE (1 core, then each BX_COUNTS member count at once, core i from bank i % 8): control vs super
 *   with no rebuild, the reader rebuilding inline, the writer (NCRISC) rebuilding, and split. Every
 *   arm streams the decode reader's block: BX_BLOCK columns (default 9) of depth tiles, two blocks in
 *   flight (resident_matmul_reader.c's pipelined N-major read).
 *   P2 passes at a member count when a rebuild arm's aggregate tiles/us >= control's.
 *
 * Environment: FT_TT_TENSIX_INDEX (default 75), BX_CORES ("75,76,..."; the multi-core arms use its
 * first N for each N in BX_COUNTS, default "16,48"), FT_TT_FIRMWARE_DIR, FT_TT_PROGRAM_DIR (holds
 * itt_probe, itt_probe_red), BX_DEPTH (default 4), BX_BLOCK (default 9), BX_STAGES (default
 * "gate,l1,stream,multi").
 * Built by Makefile.ingotttprobe; run by run_ingottt_probe.sh.
 *
 * @status New 2026-12-01 (IngotTT P2).
 * @issues None
 * @todo None
 */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../convert/ft_bfp.h"
#include "../convert/ft_tt_ingottt.h"
#include "../ft_tt_launch.h"
#include "../ft_tt_op_dispatch.h"
#include "../ft_tt_op_l1_layout.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_test_report.h"

#define TILE_VALUES 1024u
#define TILE_BYTES FT_TT_INGOTTT_TILE_BYTES
#define TIMEOUT_MS 60000u
#define STATUS_MAGIC 0x54544950u
#define DRAM_BASE 0x00200000u
#define KT 160u              /* Qwen3.8's K = 5120: 160 tiles a column strip */
#define NT 18u               /* two groups of the decode reader's 9-column block */
#define STREAM_TILES (KT * NT) /* 2880 tiles, 3.1 MB of Bfp8_b a core */
#define RING 4u
#define ESCAPE_FIRST 5u        /* escape tiles: ESCAPE_FIRST, + ESCAPE_STRIDE, ... */
#define ESCAPE_STRIDE 97u
#define L1_SLOTS 16u          /* exponent heads per processor for the L1 arms */
#define MAX_CORES 64u
#define MOVER_ARGS 20u

enum { MODE_L1 = 0, MODE_CONTROL = 1, MODE_SUPER = 2, MODE_VERIFY = 3, MODE_CONSUMER = 4, MODE_IDLE = 5 };

typedef struct probe_core {
    uint32_t index;
    uint16_t x, y;
    ft_tt_noc_coord bank;
    uint32_t region;
} probe_core;

typedef struct probe_context {
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    probe_core cores[MAX_CORES];
    uint32_t core_count, depth, nb;
    ft_tt_noc_coord dram[8];
    double ticks_per_us;
    unsigned char *tiles;   /* plain Bfp8_b, N-major */
    unsigned char *payload; /* the IngotTT payload */
    size_t payload_bytes;
    ft_tt_ingottt_view view;
} probe_context;

typedef struct probe_plan {
    ft_tt_launch_cb_entry entries[5];
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    uint64_t cb_mask;
    uint32_t strips, slot_bytes, pages, index, heads, status;
} probe_plan;

typedef struct probe_arm {
    uint32_t mode[2], rebuild, repeats;
    uint32_t trisc; /* 1: each TRISC rebuilds strip 0 from the L1 ring */
} probe_arm;

typedef struct probe_rate {
    double tiles_per_us[5];
    uint32_t error[2], escapes[2];
} probe_rate;

/* ================================================================ host helpers */

static uint64_t random_state = 0x9E3779B97F4A7C15ull;

static float random_weight(void)
{
    double sum = 0.0;

    for (int i = 0; i < 4; i++) {
        random_state ^= random_state >> 12;
        random_state ^= random_state << 25;
        random_state ^= random_state >> 27;
        sum += (double)(random_state * 0x2545F4914F6CDD1Dull >> 11) / (double)(1ull << 53) * 2.0 - 1.0;
    }
    return (float)(sum * 0.02);
}

static double now_us(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec * 1e-3;
}

static int noc_write(const probe_context *c, uint32_t x, uint32_t y, uint32_t address, const void *src, size_t bytes)
{
    for (size_t off = 0; off < bytes; off += 0x10000u) {
        size_t chunk = bytes - off < 0x10000u ? bytes - off : 0x10000u;
        int rc = c->session.noc.write(c->session.noc.user, (uint16_t)x, (uint16_t)y, (uint32_t)(address + off),
                                      (const unsigned char *)src + off, chunk);

        if (rc != FT_TT_OK)
            return rc;
    }
    return FT_TT_OK;
}

static int noc_read(const probe_context *c, uint32_t x, uint32_t y, uint32_t address, void *dst, size_t bytes)
{
    for (size_t off = 0; off < bytes; off += 0x10000u) {
        size_t chunk = bytes - off < 0x10000u ? bytes - off : 0x10000u;
        int rc = c->session.noc.read(c->session.noc.user, (uint16_t)x, (uint16_t)y, (uint32_t)(address + off),
                                     (unsigned char *)dst + off, chunk);

        if (rc != FT_TT_OK)
            return rc;
    }
    return FT_TT_OK;
}

static int load_program(const char *name, ft_tt_program_directory *out)
{
    char path[512];
    const char *root = getenv("FT_TT_PROGRAM_DIR");
    int n = snprintf(path, sizeof(path), "%s/%s", root && *root ? root : ".", name);

    if (n < 0 || (size_t)n >= sizeof(path))
        return FT_TT_EINVAL;
    return ft_tt_program_directory_load(path, 0x1Fu, out);
}

/* A core's DRAM region: the IngotTT payload, the plain tiles, the verify output (64 KiB aligned). */
static uint32_t payload_offset(void) { return 0u; }
static uint32_t plain_offset(const probe_context *c) { return ((uint32_t)c->payload_bytes + 0xFFFFu) & ~0xFFFFu; }
static uint32_t verify_offset(const probe_context *c) { return plain_offset(c) + STREAM_TILES * TILE_BYTES; }
static uint32_t region_bytes(const probe_context *c)
{
    return (verify_offset(c) + STREAM_TILES * TILE_BYTES + 0xFFFFu) & ~0xFFFFu;
}

static uint64_t strip_start(const probe_context *c, uint32_t column)
{
    uint64_t v;

    memcpy(&v, c->payload + c->view.header.index_offset + 8u * column, 8u);
    return v;
}

static int probe_plan_place(probe_plan *plan, uint32_t depth, uint32_t nb)
{
    ft_tt_op_cb_request requests[5];
    int rc;

    plan->slot_bytes = (uint32_t)((ft_tt_ingottt_strip_bytes(KT, KT) + 63u) & ~63u);
    requests[0] = (ft_tt_op_cb_request){0, plan->slot_bytes, 2u * nb};
    requests[1] = (ft_tt_op_cb_request){1, TILE_BYTES, RING * depth * nb};
    requests[2] = (ft_tt_op_cb_request){2, 64u, ((NT + 1u) * 8u + 63u) / 64u};
    requests[3] = (ft_tt_op_cb_request){3, 64u, 5u * L1_SLOTS};
    requests[4] = (ft_tt_op_cb_request){4, 64u, 6u}; /* 5 status blocks + the counters */
    rc = ft_tt_op_cb_place(requests, 5u, plan->entries, plan->cb_buffer, sizeof(plan->cb_buffer), &plan->cb_mask);
    plan->strips = plan->entries[0].address;
    plan->pages = plan->entries[1].address;
    plan->index = plan->entries[2].address;
    plan->heads = plan->entries[3].address;
    plan->status = plan->entries[4].address;
    return rc;
}

/* ================================================================ launch */

static void mover_args(const probe_context *c, const probe_core *core, const probe_plan *plan, const probe_arm *arm,
                       unsigned p, uint32_t a[MOVER_ARGS])
{
    const uint32_t base = DRAM_BASE + core->region;
    const uint32_t mode = arm->mode[p];

    memset(a, 0, MOVER_ARGS * sizeof(*a));
    a[0] = mode;
    a[1] = KT;
    a[2] = mode == MODE_L1 ? 1u : NT;
    a[3] = arm->repeats;
    a[4] = plan->strips;
    a[5] = mode == MODE_L1 ? plan->heads + p * L1_SLOTS * 64u : plan->pages;
    a[6] = mode == MODE_L1 ? L1_SLOTS / c->depth : RING;
    a[7] = core->bank.x;
    a[8] = core->bank.y;
    a[9] = base + payload_offset();
    a[10] = base + plain_offset(c);
    a[11] = base + verify_offset(c);
    a[12] = plan->status + p * 64u;
    a[13] = c->depth;
    a[14] = arm->rebuild;
    a[15] = plan->status + 5u * 64u;
    a[16] = plan->slot_bytes;
    a[17] = plan->index;
    a[18] = (uint32_t)c->view.header.datum_offset;
    a[19] = mode == MODE_L1 ? 1u : c->nb;
}

/** Stage one core's arms (no GO): program, poisoned status, the strip index and strip 0 in L1. */
static int stage_core(probe_context *c, const probe_core *core, const ft_tt_kernel_program *program,
                      probe_plan *plan, const probe_arm *arm)
{
    static const unsigned processors[5] = {FT_TT_PROC_DM0, FT_TT_PROC_DM1, FT_TT_PROC_MATH0, FT_TT_PROC_MATH1,
                                           FT_TT_PROC_MATH2};
    uint32_t mover[2][MOVER_ARGS], trisc[3][6], poison[96];
    ft_tt_launch_config config;
    ft_tt_op_args args[5];
    const uint64_t strip0 = strip_start(c, 0u);
    int rc = ft_tt_op_program_load(&c->session.noc, core->x, core->y, program, NULL, &config);

    if (rc != FT_TT_OK)
        return rc;
    config.local_cb_mask = plan->cb_mask;
    config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    config.brisc_noc_id = 0u;
    for (unsigned i = 0; i < 96u; i++)
        poison[i] = i >= 80u ? 0u : 0x7B1B1B1Bu; /* status poisoned, counters zeroed */
    rc = noc_write(c, core->x, core->y, plan->status, poison, sizeof(poison));
    if (rc == FT_TT_OK)
        rc = noc_write(c, core->x, core->y, plan->index, c->payload + c->view.header.index_offset, (NT + 1u) * 8u);
    if (rc == FT_TT_OK)
        rc = noc_write(c, core->x, core->y, plan->strips, c->payload + strip0,
                       (size_t)(strip_start(c, 1u) - strip0));
    for (unsigned p = 0; p < 2u; p++) {
        mover_args(c, core, plan, arm, p, mover[p]);
        args[p] = (ft_tt_op_args){processors[p], mover[p], MOVER_ARGS};
    }
    for (unsigned t = 0; t < 3u; t++) {
        trisc[t][0] = arm->trisc ? KT : 0u;
        trisc[t][1] = arm->repeats;
        trisc[t][2] = plan->strips;
        trisc[t][3] = plan->heads + (2u + t) * L1_SLOTS * 64u;
        trisc[t][4] = L1_SLOTS;
        trisc[t][5] = plan->status + (2u + t) * 64u;
        args[2u + t] = (ft_tt_op_args){processors[2u + t], trisc[t], 6u};
    }
    if (rc == FT_TT_OK)
        rc = ft_tt_op_stage(&c->session.noc, core->x, core->y, &config, plan->cb_buffer, sizeof(plan->cb_buffer),
                            args, 5u);
    return rc;
}

static double status_rate(const probe_context *c, const uint32_t s[6])
{
    uint32_t ticks = s[2] - s[1];

    if (s[0] != STATUS_MAGIC || s[3] == 0u || ticks == 0u)
        return 0.0;
    return (double)s[3] / ((double)ticks / c->ticks_per_us);
}

/** Stage `count` cores, GO them all, wait them all, read every status block. */
static int launch_cores(probe_context *c, const probe_core *cores, uint32_t count, const ft_tt_kernel_program *program,
                        const probe_arm *arm, probe_rate *rates, probe_plan *plan_out)
{
    probe_plan plan;
    uint32_t started = 0;
    int rc = probe_plan_place(&plan, c->depth, c->nb);

    for (uint32_t i = 0; i < count && rc == FT_TT_OK; i++)
        rc = stage_core(c, &cores[i], program, &plan, arm);
    for (; started < count && rc == FT_TT_OK; started++)
        rc = ft_tt_launch_send_go(&c->session.noc, cores[started].x, cores[started].y);
    /* Wait out every core that got GO, even after a failure: the kernels' waits are bounded. */
    for (uint32_t i = 0; i < started; i++) {
        int wait = ft_tt_launch_wait_done(&c->session.noc, cores[i].x, cores[i].y, TIMEOUT_MS, NULL);

        rc = rc == FT_TT_OK ? wait : rc;
    }
    for (uint32_t i = 0; i < count && rc == FT_TT_OK; i++) {
        uint32_t s[5][16];

        rc = noc_read(c, cores[i].x, cores[i].y, plan.status, s, sizeof(s));
        for (unsigned p = 0; p < 5u && rc == FT_TT_OK; p++)
            rates[i].tiles_per_us[p] = status_rate(c, s[p]);
        rates[i].error[0] = s[0][4];
        rates[i].error[1] = s[1][4];
        rates[i].escapes[0] = s[0][5];
        rates[i].escapes[1] = s[1][5];
    }
    if (plan_out)
        *plan_out = plan;
    return rc;
}

/* ================================================================ data */

static int build_data(probe_context *c)
{
    float *values = malloc((size_t)STREAM_TILES * TILE_VALUES * sizeof(float));
    char *buffer = NULL;
    size_t bytes = 0;
    ft_tt_ingottt_tensor_stats stats;
    FILE *memory;
    int rc = FT_TT_ENOMEM;

    c->tiles = malloc((size_t)STREAM_TILES * TILE_BYTES);
    memory = open_memstream(&buffer, &bytes);
    if (values && c->tiles && memory) {
        for (size_t i = 0; i < (size_t)STREAM_TILES * TILE_VALUES; i++)
            values[i] = random_weight();
        /* ~1% of tiles get one 16-value row scaled by 2^6 (exponent span > 3), so the card streams escapes too */
        for (size_t t = ESCAPE_FIRST; t < STREAM_TILES; t += ESCAPE_STRIDE)
            for (size_t j = 0; j < 16u; j++)
                values[t * TILE_VALUES + j] *= 64.0f;
        ft_bfp_pack_tiles(FT_BFP_BFP8_B, values, STREAM_TILES, c->tiles);
        rc = ft_tt_ingottt_encode_tensor(c->tiles, KT, NT, memory, &stats) == FT_TT_INGOTTT_OK ? FT_TT_OK
                                                                                              : FT_TT_EINVAL;
    }
    if (memory)
        fclose(memory);
    c->payload = (unsigned char *)buffer;
    c->payload_bytes = bytes;
    if (rc == FT_TT_OK && ft_tt_ingottt_view_open(c->payload, bytes, KT, NT, &c->view) != FT_TT_INGOTTT_OK)
        rc = FT_TT_EINVAL;
    ft_tt_test_check_fmt("synthetic Bfp8_b tensor encodes to IngotTT E2, with escapes",
                         rc == FT_TT_OK && c->view.header.escapes > 0u,
                         "%u x %u tiles, %llu escapes (%.2f%%), %zu -> %zu B", KT, NT,
                         (unsigned long long)c->view.header.escapes,
                         100.0 * (double)c->view.header.escapes / STREAM_TILES, (size_t)STREAM_TILES * TILE_BYTES,
                         bytes);
    free(values);
    return rc;
}

static int upload_data(probe_context *c, const probe_core *core)
{
    const uint32_t base = DRAM_BASE + core->region;
    unsigned char *poison = malloc((size_t)STREAM_TILES * TILE_BYTES);
    int rc = poison ? FT_TT_OK : FT_TT_ENOMEM;

    if (rc == FT_TT_OK) {
        memset(poison, 0xA5, (size_t)STREAM_TILES * TILE_BYTES);
        rc = noc_write(c, core->bank.x, core->bank.y, base + payload_offset(), c->payload, c->payload_bytes);
        rc |= noc_write(c, core->bank.x, core->bank.y, base + plain_offset(c), c->tiles,
                        (size_t)STREAM_TILES * TILE_BYTES);
        rc |= noc_write(c, core->bank.x, core->bank.y, base + verify_offset(c), poison,
                        (size_t)STREAM_TILES * TILE_BYTES);
    }
    free(poison);
    return rc;
}

/* ================================================================ stages */

/** Mode 3 on BRISC: super read -> rebuild -> plain tiles in DRAM; returns differing tiles or UINT32_MAX. */
static uint32_t verify_once(probe_context *c, const char *program_name)
{
    const probe_core *core = &c->cores[0];
    ft_tt_program_directory program;
    unsigned char *back = malloc((size_t)STREAM_TILES * TILE_BYTES);
    probe_arm arm = {{MODE_VERIFY, MODE_IDLE}, 1u, 1u, 0u};
    probe_rate rate;
    uint32_t differ = UINT32_MAX;
    int rc = load_program(program_name, &program);

    if (rc == FT_TT_OK && back) {
        rc = upload_data(c, core);
        if (rc == FT_TT_OK)
            rc = launch_cores(c, core, 1u, &program.program, &arm, &rate, NULL);
        if (rc == FT_TT_OK)
            rc = noc_read(c, core->bank.x, core->bank.y, DRAM_BASE + core->region + verify_offset(c), back,
                          (size_t)STREAM_TILES * TILE_BYTES);
        /* every escape of the tensor must have gone through the card's escape path */
        if (rc == FT_TT_OK && rate.error[0] == 0u && rate.escapes[0] == c->view.header.escapes) {
            differ = 0;
            for (uint32_t t = 0; t < STREAM_TILES; t++)
                differ += memcmp(back + (size_t)t * TILE_BYTES, c->tiles + (size_t)t * TILE_BYTES, TILE_BYTES) != 0;
        }
        ft_tt_program_directory_release(&program);
    }
    ft_tt_test_step("verify %s: rc %d error %u escapes %u differ %u", program_name, rc,
                    rc == FT_TT_OK ? rate.error[0] : 0u, rc == FT_TT_OK ? rate.escapes[0] : 0u, differ);
    free(back);
    return differ;
}

/** TRISC L1 rebuild of strip 0: each TRISC's heads must equal the last L1_SLOTS tiles' exponents. */
static uint32_t trisc_differing(probe_context *c, const char *program_name)
{
    const probe_core *core = &c->cores[0];
    ft_tt_program_directory program;
    probe_arm arm = {{MODE_IDLE, MODE_IDLE}, 0u, 1u, 1u};
    probe_plan plan;
    probe_rate rate;
    uint32_t differ = UINT32_MAX;
    int rc = load_program(program_name, &program);

    if (rc != FT_TT_OK)
        return differ;
    rc = launch_cores(c, core, 1u, &program.program, &arm, &rate, &plan);
    if (rc == FT_TT_OK) {
        differ = 0;
        for (unsigned t = 0; t < 3u; t++)
            for (unsigned s = 0; s < L1_SLOTS; s++) {
                /* slot s last held tile KT - L1_SLOTS + s (KT is a multiple of L1_SLOTS) */
                const uint32_t tile = KT - L1_SLOTS + s;
                unsigned char head[64];

                noc_read(c, core->x, core->y, plan.heads + ((2u + t) * L1_SLOTS + s) * 64u, head, 64u);
                differ += memcmp(head, c->tiles + (size_t)tile * TILE_BYTES, 64u) != 0;
            }
    }
    ft_tt_program_directory_release(&program);
    return differ;
}

static void stage_gate(probe_context *c)
{
    uint32_t real = verify_once(c, "itt_probe"), red = verify_once(c, "itt_probe_red");
    uint32_t trisc = trisc_differing(c, "itt_probe"), trisc_red = trisc_differing(c, "itt_probe_red");

    ft_tt_test_check_fmt("GATE: super read + reader rebuild IDENTICAL to the Bfp8_b tiles", real == 0u,
                         "%u of %u tiles differ", real, STREAM_TILES);
    ft_tt_test_check_fmt("RED: the red rebuild build DIFFERS", red != UINT32_MAX && red > 0u, "%u of %u tiles differ",
                         red, STREAM_TILES);
    ft_tt_test_check_fmt("GATE: TRISC L1 rebuild IDENTICAL", trisc == 0u, "%u of %u heads differ", trisc,
                         3u * L1_SLOTS);
    ft_tt_test_check_fmt("RED: TRISC red rebuild DIFFERS", trisc_red != UINT32_MAX && trisc_red > 0u,
                         "%u of %u heads differ", trisc_red, 3u * L1_SLOTS);
}

static void stage_l1(probe_context *c)
{
    static const struct {
        const char *label;
        uint32_t brisc, ncrisc, trisc;
    } arms[] = {{"BRISC", 1, 0, 0}, {"NCRISC", 0, 1, 0}, {"BRISC+NCRISC", 1, 1, 0}, {"3 TRISCs", 0, 0, 1}};
    ft_tt_program_directory program;

    if (load_program("itt_probe", &program) != FT_TT_OK)
        return;
    for (size_t i = 0; i < sizeof(arms) / sizeof(arms[0]); i++) {
        probe_arm arm = {{arms[i].brisc ? MODE_L1 : MODE_IDLE, arms[i].ncrisc ? MODE_L1 : MODE_IDLE}, 0u, 200u,
                         arms[i].trisc};
        probe_rate r;

        if (launch_cores(c, c->cores, 1u, &program.program, &arm, &r, NULL) != FT_TT_OK)
            continue;
        ft_tt_test_step("PRICE rebuild L1->L1 %-13s tiles/us  BRISC %.2f NCRISC %.2f TRISC %.2f %.2f %.2f",
                        arms[i].label, r.tiles_per_us[0], r.tiles_per_us[1], r.tiles_per_us[2], r.tiles_per_us[3],
                        r.tiles_per_us[4]);
    }
    ft_tt_program_directory_release(&program);
}

/** One stream arm on `count` cores; returns the aggregate tiles/us (0 on failure). */
static double stream_arm(probe_context *c, const ft_tt_kernel_program *program, uint32_t count, const char *label,
                         uint32_t brisc, uint32_t ncrisc, uint32_t rebuild)
{
    probe_arm arm = {{brisc, ncrisc}, rebuild, 40u, 0u};
    probe_rate *r = calloc(count, sizeof(*r));
    double sum = 0.0, lo = 1e30;
    uint32_t errors = 0;
    int rc = r ? launch_cores(c, c->cores, count, program, &arm, r, NULL) : FT_TT_ENOMEM;

    for (uint32_t i = 0; i < count && rc == FT_TT_OK; i++) {
        sum += r[i].tiles_per_us[0];
        lo = r[i].tiles_per_us[0] < lo ? r[i].tiles_per_us[0] : lo;
        errors += r[i].error[0] + r[i].error[1];
    }
    if (rc != FT_TT_OK || errors)
        ft_tt_test_check_fmt("stream arm ran clean", 0, "%u cores %s: %s, %u errors", count, label,
                             ft_tt_error_string(rc), errors);
    else
        ft_tt_test_step("PRICE %2u cores %-30s reader tiles/us mean %.3f min %.3f  agg %.1f tiles/us (%.1f GB/s "
                        "of Bfp8_b)", count, label, sum / count, lo, sum, sum * TILE_BYTES / 1e3);
    free(r);
    return rc == FT_TT_OK && !errors ? sum : 0.0;
}

static void stream_arms(probe_context *c, uint32_t count)
{
    ft_tt_program_directory program;
    double control, none, reader, writer, split, best;

    if (load_program("itt_probe", &program) != FT_TT_OK)
        return;
    control = stream_arm(c, &program.program, count, "control (nb x depth x 1088 B)", MODE_CONTROL, MODE_IDLE, 0u);
    none = stream_arm(c, &program.program, count, "super, no rebuild", MODE_SUPER, MODE_IDLE, 0u);
    reader = stream_arm(c, &program.program, count, "super, reader rebuilds", MODE_SUPER, MODE_IDLE, 1u);
    writer = stream_arm(c, &program.program, count, "super, writer rebuilds", MODE_SUPER, MODE_CONSUMER, 2u);
    split = stream_arm(c, &program.program, count, "super, split reader/writer", MODE_SUPER, MODE_CONSUMER, 3u);
    best = reader > writer ? reader : writer;
    best = split > best ? split : best;
    ft_tt_test_step("P2 %u members (depth %u, block %u): control %.1f | super %.1f (%.3fx) | reader %.3fx writer %.3fx "
                    "split %.3fx", count, c->depth, c->nb, control, none, control > 0 ? none / control : 0.0, control > 0 ? reader / control : 0.0,
                    control > 0 ? writer / control : 0.0, control > 0 ? split / control : 0.0);
    ft_tt_test_check_fmt("P2: best rebuild arm keeps up with today's read", control > 0.0 && best >= control,
                         "%u members, depth %u, block %u: best %.1f vs control %.1f tiles/us (%.3fx)", count, c->depth,
                         c->nb, best, control,
                         control > 0 ? best / control : 0.0);
    ft_tt_program_directory_release(&program);
}

/* ================================================================ main */

static void calibrate_clock(probe_context *c)
{
    ft_tt_program_directory program;
    probe_plan plan;
    probe_arm arm = {{MODE_L1, MODE_IDLE}, 0u, 2000u, 0u};
    probe_rate r;
    uint32_t s[16];
    double started, elapsed;

    c->ticks_per_us = 1350.0;
    if (load_program("itt_probe", &program) != FT_TT_OK)
        return;
    started = now_us();
    if (launch_cores(c, c->cores, 1u, &program.program, &arm, &r, &plan) == FT_TT_OK &&
        noc_read(c, c->cores[0].x, c->cores[0].y, plan.status, s, sizeof(s)) == FT_TT_OK && s[0] == STATUS_MAGIC) {
        elapsed = now_us() - started;
        c->ticks_per_us = (double)(s[2] - s[1]) / elapsed;
        ft_tt_test_step("clock: %u ticks in %.0f us host time = %.1f ticks/us (under-estimate by the launch share)",
                        s[2] - s[1], elapsed, c->ticks_per_us);
    }
    ft_tt_program_directory_release(&program);
}

static uint32_t parse_list(const char *list, uint32_t *out, uint32_t cap)
{
    uint32_t n = 0;

    while (list && *list && n < cap) {
        char *end = NULL;
        unsigned long v = strtoul(list, &end, 10);

        if (end == list)
            break;
        out[n++] = (uint32_t)v;
        list = *end == ',' ? end + 1 : end;
    }
    return n;
}

static int open_cores(probe_context *c, const uint32_t *indices, uint32_t count)
{
    int rc = ft_tt_hardware_session_claim_cores(&c->session, indices, count, "IngotTT P2 probe", NULL, NULL);

    for (uint32_t i = 0; i < count && rc == FT_TT_OK; i++) {
        probe_core *core = &c->cores[i];

        core->index = indices[i];
        core->bank = c->dram[i % 8u];
        core->region = (i / 8u) * region_bytes(c);
        rc = ft_tt_hardware_session_tensix(&c->session, indices[i], &core->x, &core->y);
        if (rc == FT_TT_OK)
            rc = ft_tt_core_boot_firmware(&c->session.noc, core->x, core->y, &c->firmware, NULL);
    }
    c->core_count = rc == FT_TT_OK ? count : 0u;
    return rc;
}

int main(void)
{
    probe_context c;
    const char *stages = getenv("BX_STAGES");
    uint32_t indices[MAX_CORES], counts[8], count = 0, n_counts, index = 75u;
    int rc;

    memset(&c, 0, sizeof(c));
    c.depth = getenv("BX_DEPTH") ? (uint32_t)atoi(getenv("BX_DEPTH")) : 4u;
    c.nb = getenv("BX_BLOCK") ? (uint32_t)atoi(getenv("BX_BLOCK")) : 9u;
    if (!stages || !*stages)
        stages = "gate,l1,stream,multi";
    n_counts = parse_list(getenv("BX_COUNTS") ? getenv("BX_COUNTS") : "16,48", counts, 8u);
    if (c.depth == 0u || KT % c.depth || L1_SLOTS % c.depth || c.nb == 0u || c.nb > 16u || NT % c.nb) {
        ft_tt_test_check_fmt("depth divides Kt and the L1 slots, block divides Nt", 0, "depth %u block %u", c.depth,
                             c.nb);
        return ft_tt_test_finish();
    }
    if (build_data(&c) != FT_TT_OK)
        return ft_tt_test_finish();
    rc = ft_tt_hardware_session_open(&c.session);
    ft_tt_test_check_fmt("card opens", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        return ft_tt_test_finish();
    (void)ft_tt_tensix_index_from_environment(&index);
    count = parse_list(getenv("BX_CORES"), indices, MAX_CORES);
    if (count == 0u || !strstr(stages, "multi")) {
        indices[0] = index;
        count = 1u;
    }
    for (uint32_t bank = 0; bank < 8u && rc == FT_TT_OK; bank++)
        rc = ft_tt_coord_dram_bank(&c.session.grid, bank, FT_TT_COORD_TRANSLATED, &c.dram[bank]);
    if (rc == FT_TT_OK)
        rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &c.firmware);
    if (rc == FT_TT_OK)
        rc = open_cores(&c, indices, count);
    ft_tt_test_check_fmt("cores claimed, firmware up", rc == FT_TT_OK, "%u cores, first index %u: %s", count,
                         indices[0], ft_tt_error_string(rc));
    if (rc == FT_TT_OK) {
        for (uint32_t i = 0; i < c.core_count && rc == FT_TT_OK; i++)
            rc = upload_data(&c, &c.cores[i]);
        calibrate_clock(&c);
        if (strstr(stages, "gate"))
            stage_gate(&c);
        if (strstr(stages, "l1"))
            stage_l1(&c);
        if (strstr(stages, "stream"))
            stream_arms(&c, 1u);
        for (uint32_t k = 0; k < n_counts && strstr(stages, "multi"); k++)
            if (counts[k] > 1u && counts[k] <= c.core_count)
                stream_arms(&c, counts[k]);
            else
                ft_tt_test_step("multi %u members skipped: %u cores claimed", counts[k], c.core_count);
    }
    free(c.tiles);
    free(c.payload);
    ft_tt_hardware_session_close(&c.session);
    return ft_tt_test_finish();
}
