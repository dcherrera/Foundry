/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ikres_card.c
 * @brief ON-CARD acceptance for the Inkling residual-stream program (`ikres`, ft_tt_op_ikres.h) at Inkling 2's width
 *   (E = 2304): the conv with and without its residual add and the add are the host's fp32 BIT FOR BIT
 *   (tests/ft_tt_ikres_model.h, the CPU reference's order), the history row x overwrote is x's bytes and the other two
 *   are unchanged; the depth mix (1-7 rows, 1-4 queries, with and without its norm) against the fp64 definition and
 *   the model; the reds (x's tap dropped; the rows' lo pieces zeroed) must fail; the ms a descriptor. Then the same
 *   mixes at three pieces throughout (kIrFlagMix32, U7): against the fp32 mix (ft_ikr_mix_x FT_IKR_X_ALL) and the
 *   kernel's own order (ft_tt_ikres_steps_model.h FT_IKS_KIND_F32). Then U8 (ft_tt_ikres_ctl_cases.h): the MIX outputs
 *   to the pool and the loop controller's gates with the FFN norm (CTL).
 *
 * Environment: FT_TT_TENSIX_INDEX (the core), FT_TT_FIRMWARE_DIR (the program directory's fw_*.elf).
 * Usage: FT_TT_FIRMWARE_DIR=<prog>/ikres FT_TT_TENSIX_INDEX=76 ./build-ikres-card/test_ikres_card <prog>/ikres
 *   FT_TT_IKRES_MODEL_ONLY=1: the model against fp64 alone, no card. FT_TT_IKRES_PRICE_ONLY=1: the pool seeded
 *   and the PRICE lines alone (a NOP descriptor's first: the host's round trip), no checks (timing probes).
 *   FT_TT_IKRES_CONST_RESIDENT=1: every descriptor with the constants resident in L1 (kIrTilesConstResident);
 *   FT_TT_IKRES_RED_STALE_MASK=1 with it: the MIX mask never rewritten (its checks must fail).
 *   FT_TT_IKRES_DUMP=<file>: the card's MIX outputs to <file> (the MIX inputs are seeded alone, so a model-only run
 *   regenerates them). FT_TT_IKRES_RANK=<file> (model only): every step-model variant (tests/ft_tt_ikres_steps_model.h)
 *   against that dump, the share of outputs each reproduces (FT_TT_IKRES_OLD=1: a build-14 kernel's dump).
 *   FT_TT_IKRES_DUMP32=<file>: the kIrFlagMix32 MIX outputs (FT_TT_IKRES_DUMP keeps the hi / lo kernel's alone, so a
 *   dump compares byte for byte with an earlier kernel's).
 *
 * @status New 2026-12-24.
 * @issues None
 * @todo None
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../convert/ft_float_convert.h"
#include "../ft_tt_coord.h"
#include "../ft_tt_op_dispatch.h"
#include "../ft_tt_op_ikres.h"
#include "../ft_tt_op_l1_layout.h"
#include "../ft_tt_queue.h"
#include "../ft_tt_tilize.h"
#include "../ft_tt_watchdog.h"
#include "../kernels/resident_ikres_protocol.h"
#include "ft_tt_attention_reference.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_ikres_model.h"
#include "ft_tt_ikres_steps_model.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_test_report.h"

#define TILE_DIM       32u
#define TILE_BYTES     2048u
#define TILE_ELEMENTS  1024u
#define QUEUE_CAPACITY 64u
#define RUN_TIMEOUT_MS 20000u

#define T       72u          /* strip tiles: E = 2304 */
#define E       (T * TILE_DIM)
#define DT      3u           /* dense tiles */
#define VT      (3u * DT)    /* tiles a pool vector */
#define NVEC    16u

/* Banks 2..5 (bank 1 is avoided on this card), at bases no engine uses during a test job. */
#define BANK_POOL  2u
#define BANK_CONST 3u
#define BANK_HIST  4u
#define BANK_Q     5u
#define DRAM_BANK_COUNT 6u
#define POOL_BASE  0x02000000u
#define OUT_BASE   0x02200000u /* bank 2: four output strips */
#define CONST_BASE 0x02000000u /* bank 3 */
#define TAPS_BASE  0x02100000u /* bank 3 */
#define HIST_BASE  0x02000000u /* bank 4 */
#define X_BASE     0x02100000u /* bank 4 */
#define V_BASE     0x02200000u /* bank 4 */
#define Q_BASE     0x02000000u /* bank 5 */
#define G_BASE     0x02200000u /* bank 5 */

#define IDLE_SPIN_LIMIT 400000000u
#define CB_SPIN_LIMIT   400000000u
#define TRIAD_MASK                                                                \
    ((1u << FT_TT_PROC_DM0) | (1u << FT_TT_PROC_DM1) | (1u << FT_TT_PROC_MATH0) | \
     (1u << FT_TT_PROC_MATH1) | (1u << FT_TT_PROC_MATH2))

static ft_tt_noc_coord g_dram[DRAM_BANK_COUNT];
static ft_tt_launch_core_placement g_placement_storage[1];
static ft_tt_core_group g_group;
static ft_tt_program_directory g_program;
static ft_tt_launch_config g_config;
static ft_tt_queue g_queue;
static ft_tt_launch_cb_entry g_cb_placed[FT_TT_OP_MAX_CB];
static unsigned char g_cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
static uint32_t g_done;
static uint16_t g_self_x, g_self_y;
static bool g_model_only;
/* FT_TT_IKRES_CONST_RESIDENT=1: every descriptor with the constants resident (kIrTilesConstResident), so every check
 * proves that form; FT_TT_IKRES_RED_STALE_MASK=1 with it: the mask never rewritten (the MIX checks must fail). */
static uint32_t g_const_resident, g_red_extra;
static uint32_t g_mix32; /* the MIX cases at three pieces throughout (kIrFlagMix32) */
static size_t g_f32_same, g_f32_total; /* the non-red cases' outputs equal to the fp32 mix's, pooled */
static FILE *g_dump, *g_dump32, *g_rank;

static float g_vec[NVEC][E];
static uint16_t g_vec_tiles[VT * TILE_ELEMENTS];
static uint16_t g_const[64u * TILE_ELEMENTS];
static uint16_t g_taps_tiles[12u * DT * TILE_ELEMENTS];
static uint16_t g_q_tiles[3u * 4u * ((T + 31u) / 32u) * TILE_ELEMENTS]; /* four queries' dense pieces */
static uint16_t g_g_tiles[3u * T * TILE_ELEMENTS];
static uint16_t g_strip[T * TILE_ELEMENTS];
static uint16_t g_dense[DT * TILE_ELEMENTS];
static float g_taps[E * 4u], g_hist[3][E], g_x[E], g_q[4u * E], g_gamma[E];

static unsigned g_seed = 777u;

static float uni(void)
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)((g_seed >> 8) & 0xFFFFFFu) / 16777216.0f * 2.0f - 1.0f;
}

static float bf(float v)
{
    return ft_float_from_bf16(ft_bf16_from_float(v));
}

static double now_ms(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static int dev_write(const ft_tt_hardware_session *s, uint32_t bank, uint32_t address, const void *src, size_t bytes)
{
    const unsigned char *c = src;

    for (size_t off = 0; off < bytes;) {
        const size_t n = bytes - off > 0x10000u ? 0x10000u : bytes - off;
        const int rc = s->noc.write(s->noc.user, (uint16_t)g_dram[bank].x, (uint16_t)g_dram[bank].y,
                                    (uint64_t)address + off, c + off, n);

        if (rc != FT_TT_OK)
            return rc;
        off += n;
    }
    return FT_TT_OK;
}

static int dev_read(const ft_tt_hardware_session *s, uint32_t bank, uint32_t address, void *dst, size_t bytes)
{
    unsigned char *c = dst;

    for (size_t off = 0; off < bytes;) {
        const size_t n = bytes - off > 0x10000u ? 0x10000u : bytes - off;
        const int rc = s->noc.read(s->noc.user, (uint16_t)g_dram[bank].x, (uint16_t)g_dram[bank].y,
                                   (uint64_t)address + off, c + off, n);

        if (rc != FT_TT_OK)
            return rc;
        off += n;
    }
    return FT_TT_OK;
}

static ft_tt_op_operand operand(uint32_t bank, uint32_t address)
{
    ft_tt_op_operand o;

    o.x = (uint16_t)g_dram[bank].x;
    o.y = (uint16_t)g_dram[bank].y;
    o.address = address;
    o.tile_bytes = TILE_BYTES;
    return o;
}

static ft_tt_op_ikres_common common(uint32_t red)
{
    ft_tt_op_ikres_common c;

    c.strip_tiles = T;
    c.constants = operand(BANK_CONST, CONST_BASE);
    c.pool = operand(BANK_POOL, POOL_BASE);
    c.self_x = g_self_x;
    c.self_y = g_self_y;
    c.red = red | g_red_extra;
    c.mix32 = g_mix32;
    c.const_resident = g_const_resident;
    return c;
}

/* ===== the residency (test_ikattn_card.c's) ============================================= */

static int start_residency(const ft_tt_hardware_session *session, uint16_t x, uint16_t y)
{
    static const unsigned processors[5] = {FT_TT_PROC_DM0, FT_TT_PROC_DM1, FT_TT_PROC_MATH0, FT_TT_PROC_MATH1,
                                           FT_TT_PROC_MATH2};
    ft_tt_op_ikres_residency residency = {T};
    uint32_t args[5][FT_TT_QUEUE_KERNEL_ARG_COUNT];
    ft_tt_op_args blocks[5];
    uint64_t mask = 0;
    int rc = FT_TT_OK;

    for (unsigned i = 0; i < g_program.program.image_count && rc == FT_TT_OK; i++) {
        const ft_tt_kernel_image *image = &g_program.program.images[i];

        rc = ft_tt_launch_load_image(&session->noc, x, y, image->processor, FT_TT_IMAGE_KERNEL, image->elf_data,
                                     image->elf_size, NULL);
    }
    if (rc == FT_TT_OK)
        rc = ft_tt_op_program_load(&session->noc, x, y, &g_program.program, NULL, &g_config);
    if (rc == FT_TT_OK)
        rc = ft_tt_op_ikres_place_cbs(&residency, g_cb_placed, g_cb_buffer, sizeof(g_cb_buffer), &mask);
    ft_tt_test_check_fmt("the residency's L1 fits the arena",
                         rc == FT_TT_OK && ft_tt_op_ikres_l1_bytes(&residency) <
                                               (size_t)(FT_TT_OP_CB_ARENA_END - FT_TT_OP_CB_ARENA_BASE),
                         "%zu bytes, rc=%d", ft_tt_op_ikres_l1_bytes(&residency), rc);
    if (rc != FT_TT_OK)
        return rc;
    g_config.local_cb_mask = mask;
    g_config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    g_config.brisc_noc_id = 0u;
    rc = ft_tt_queue_init(&session->noc, x, y, FT_TT_OP_QUEUE_BASE, QUEUE_CAPACITY, ft_tt_queue_make_nonce(), &g_queue);
    for (unsigned i = 0; i < 5u && rc == FT_TT_OK; i++) {
        ft_tt_queue_kernel_binding binding;

        memset(&binding, 0, sizeof(binding));
        binding.idle_spin_limit = IDLE_SPIN_LIMIT;
        binding.cb_wait_spin_limit = CB_SPIN_LIMIT;
        binding.status_address = FT_TT_QUEUE_STATUS_ADDRESS(g_queue.control_address, processors[i]);
        rc = ft_tt_queue_kernel_args(&g_queue, &binding, args[i]);
        blocks[i].processor = processors[i];
        blocks[i].values = args[i];
        blocks[i].count = FT_TT_QUEUE_KERNEL_ARG_COUNT;
    }
    if (rc == FT_TT_OK)
        rc = ft_tt_op_stage(&session->noc, x, y, &g_config, g_cb_buffer, sizeof(g_cb_buffer), blocks, 5u);
    return rc != FT_TT_OK ? rc : ft_tt_launch_send_go(&session->noc, x, y);
}

/* After a descriptor did not complete: every processor's status slot (state = the kernels' IKR_MARK progress), once;
 * every later run is refused (the core is stuck). */
static bool g_stuck;

static void dump_status(const ft_tt_hardware_session *session)
{
    static const char *const name[5] = {"BRISC (reader)", "NCRISC (writer)", "TRISC0 (unpack)", "TRISC1 (math)",
                                        "TRISC2 (pack)"};
    static const unsigned proc[5] = {FT_TT_PROC_DM0, FT_TT_PROC_DM1, FT_TT_PROC_MATH0, FT_TT_PROC_MATH1,
                                     FT_TT_PROC_MATH2};

    for (unsigned i = 0; i < 5u; i++) {
        uint32_t f[FT_TT_QUEUE_STATUS_WORDS];

        if (ft_tt_queue_read_status(&session->noc, &g_queue, proc[i], f) == FT_TT_OK)
            printf("      STATUS %-16s state 0x%08X cursor %u heartbeat %u error %u opcode %u spins %u\n", name[i],
                   f[FT_TT_QUEUE_STATUS_STATE], f[FT_TT_QUEUE_STATUS_CURSOR], f[FT_TT_QUEUE_STATUS_HEARTBEAT],
                   f[FT_TT_QUEUE_STATUS_ERROR], f[FT_TT_QUEUE_STATUS_LAST_OPCODE], f[FT_TT_QUEUE_STATUS_SPINS]);
    }
}

static int run_opcode(const ft_tt_hardware_session *session, const uint32_t words[FT_TT_OP_IKRES_WORDS],
                      uint32_t opcode)
{
    ft_tt_queue_descriptor d;
    uint32_t parameter_address = 0u, completed = 0u;
    int rc;

    if (g_stuck)
        return FT_TT_EIO;
    rc = ft_tt_queue_write_op_parameters(&session->noc, &g_queue, g_done % 32u, words, &parameter_address);

    if (rc != FT_TT_OK)
        return rc;
    memset(&d, 0, sizeof(d));
    d.opcode = opcode;
    d.a0 = parameter_address;
    rc = ft_tt_queue_enqueue(&session->noc, &g_queue, &d, 1u);
    if (rc != FT_TT_OK)
        return rc;
    g_done++;
    rc = ft_tt_queue_wait_completed(&session->noc, &g_queue, g_done, RUN_TIMEOUT_MS, &completed);
    if (rc != FT_TT_OK) {
        printf("      descriptor %u (mode %u) did not complete: rc %d, %u completed\n", g_done, words[0] & 0xFFu, rc,
               completed);
        dump_status(session);
        g_stuck = true;
    }
    return rc;
}

static int run(const ft_tt_hardware_session *session, const uint32_t words[FT_TT_OP_IKRES_WORDS])
{
    return run_opcode(session, words, FT_TT_QUEUE_OP_ATTENTION);
}

static int put_vector(const ft_tt_hardware_session *s, uint32_t v)
{
    ft_tt_op_ikres_build_vector(g_vec[v], T, g_vec_tiles);
    return dev_write(s, BANK_POOL, POOL_BASE + v * VT * TILE_BYTES, g_vec_tiles, sizeof(g_vec_tiles));
}

static int get_vector(const ft_tt_hardware_session *s, uint32_t v, float *out)
{
    const int rc = dev_read(s, BANK_POOL, POOL_BASE + v * VT * TILE_BYTES, g_vec_tiles, sizeof(g_vec_tiles));

    ft_tt_op_ikres_read_vector(g_vec_tiles, T, out);
    return rc;
}

/* x and the history rows as their layouts: x a row-0 strip, the history dense bf16. */
static void dense_bf16(const float *x, uint16_t *out)
{
    memset(out, 0, DT * TILE_ELEMENTS * sizeof(uint16_t));
    for (uint32_t c = 0; c < E; c++)
        out[(c / TILE_ELEMENTS) * TILE_ELEMENTS + ft_tt_tile_face_index((c % TILE_ELEMENTS) / TILE_DIM, c % TILE_DIM)] =
            ft_bf16_from_float(x[c]);
}

static void strip_bf16(const float *x, uint16_t *out)
{
    memset(out, 0, T * TILE_ELEMENTS * sizeof(uint16_t));
    for (uint32_t c = 0; c < E; c++)
        out[(c / TILE_DIM) * TILE_ELEMENTS + ft_tt_tile_face_index(0, c % TILE_DIM)] = ft_bf16_from_float(x[c]);
}

/* ===== CONV / ADD: bit for bit ========================================================== */

static void conv_case(const ft_tt_hardware_session *s, const char *label, int residual, uint32_t red)
{
    const uint32_t order[3] = {1u, 2u, 0u}; /* oldest first: physical rows 1, 2, 0 */
    const float scale = 1.0f / sqrtf(5.0f);
    ft_tt_op_ikres_common c = common(red);
    ft_tt_op_operand x = operand(BANK_HIST, X_BASE), taps = operand(BANK_CONST, TAPS_BASE),
                     hist = operand(BANK_HIST, HIST_BASE);
    uint32_t words[FT_TT_OP_IKRES_WORDS];
    static float got[E];
    size_t diff = 0, hist_bad = 0;
    char text[160];
    int rc;

    for (uint32_t i = 0; i < E; i++) {
        g_x[i] = bf(2.0f * uni());
        for (uint32_t k = 0; k < 3u; k++)
            g_hist[k][i] = bf(2.0f * uni());
        for (uint32_t k = 0; k < 4u; k++)
            g_taps[i * 4u + k] = 0.4f * uni();
        g_vec[0][i] = 30.0f * uni();
    }
    ft_tt_op_ikres_build_taps(g_taps, T, g_taps_tiles);
    strip_bf16(g_x, g_strip);
    rc = put_vector(s, 0) | dev_write(s, BANK_CONST, TAPS_BASE, g_taps_tiles, sizeof(g_taps_tiles)) |
         dev_write(s, BANK_HIST, X_BASE, g_strip, sizeof(g_strip));
    for (uint32_t k = 0; k < 3u; k++) { /* physical row order[k] holds the k-th oldest */
        dense_bf16(g_hist[k], g_dense);
        rc |= dev_write(s, BANK_HIST, HIST_BASE + order[k] * DT * TILE_BYTES, g_dense, sizeof(g_dense));
    }
    rc |= ft_tt_op_ikres_conv_words(&c, 0u, 1u, residual, &x, &taps, &hist, order, words);
    if (rc == FT_TT_OK)
        rc = run(s, words);
    if (rc == FT_TT_OK)
        rc = get_vector(s, 1u, got);
    for (uint32_t i = 0; i < E; i++) {
        const float h[3] = {g_hist[0][i], g_hist[1][i], g_hist[2][i]};
        const float want = ft_ikr_conv(g_x[i], h, &g_taps[i * 4u], scale, residual ? &g_vec[0][i] : NULL);

        diff += memcmp(&want, &got[i], sizeof(float)) != 0;
    }
    for (uint32_t k = 0; k < 3u && rc == FT_TT_OK; k++) { /* the oldest row now x; the others as written */
        rc = dev_read(s, BANK_HIST, HIST_BASE + order[k] * DT * TILE_BYTES, g_dense, sizeof(g_dense));
        for (uint32_t i = 0; i < E; i++) {
            const uint16_t b = g_dense[(i / TILE_ELEMENTS) * TILE_ELEMENTS +
                                       ft_tt_tile_face_index((i % TILE_ELEMENTS) / TILE_DIM, i % TILE_DIM)];

            hist_bad += b != ft_bf16_from_float(k == 0u ? g_x[i] : g_hist[k][i]);
        }
    }
    if (red) {
        snprintf(text, sizeof text, "%s: the red differs from the host on most values", label);
        ft_tt_test_check_fmt(text, rc == FT_TT_OK && diff > E / 2u, "%zu of %u differ, rc=%d", diff, E, rc);
        return;
    }
    snprintf(text, sizeof text, "%s: every value equals the host's fp32 bit for bit", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && diff == 0u, "%zu of %u differ, rc=%d", diff, E, rc);
    snprintf(text, sizeof text, "%s: x over the oldest history row, the others unchanged", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && hist_bad == 0u, "%zu bad, rc=%d", hist_bad, rc);
}

static void add_case(const ft_tt_hardware_session *s)
{
    ft_tt_op_ikres_common c = common(0u);
    ft_tt_op_operand v = operand(BANK_HIST, V_BASE);
    uint32_t words[FT_TT_OP_IKRES_WORDS];
    static float got[E];
    size_t diff = 0;
    int rc;

    for (uint32_t i = 0; i < E; i++)
        g_vec[2][i] = 25.0f * uni(), g_vec[3][i] = 3.0f * uni();
    rc = put_vector(s, 2); /* g_vec_tiles: vector 2's, then v's */
    ft_tt_op_ikres_build_vector(g_vec[3], T, g_vec_tiles);
    rc |= dev_write(s, BANK_HIST, V_BASE, g_vec_tiles, sizeof(g_vec_tiles)) |
          ft_tt_op_ikres_add_words(&c, 2u, 4u, &v, words);
    if (rc == FT_TT_OK)
        rc = run(s, words);
    if (rc == FT_TT_OK)
        rc = get_vector(s, 4u, got);
    for (uint32_t i = 0; i < E; i++) {
        const float want = g_vec[2][i] + g_vec[3][i];

        diff += memcmp(&want, &got[i], sizeof(float)) != 0;
    }
    ft_tt_test_check_fmt("ADD: cur + v equals the host's fp32 bit for bit", rc == FT_TT_OK && diff == 0u,
                         "%zu of %u differ, rc=%d", diff, E, rc);
}

/* ===== MIX ============================================================================== */

/* fp64: sum_r softmax_r(rms(x_r) . q_j / sqrt(E)) rms(x_r) [then rms-normed x gamma]. */
static void mix_reference(const uint32_t *rows, uint32_t nr, uint32_t nq, const float *gamma, float eps, float *out)
{
    static double st[8][E];

    for (uint32_t r = 0; r < nr; r++) {
        double ss = 0.0;

        for (uint32_t i = 0; i < E; i++)
            ss += (double)g_vec[rows[r]][i] * g_vec[rows[r]][i];
        for (uint32_t i = 0; i < E; i++)
            st[r][i] = g_vec[rows[r]][i] / sqrt(ss / E + 1e-6);
    }
    for (uint32_t j = 0; j < nq; j++) {
        double s[8], mx = -1e300, l = 0.0, o2 = 0.0;
        static double o[E];

        for (uint32_t r = 0; r < nr; r++) {
            s[r] = 0.0;
            for (uint32_t i = 0; i < E; i++)
                s[r] += st[r][i] * g_q[j * E + i];
            s[r] /= sqrt((double)E);
            mx = fmax(mx, s[r]);
        }
        for (uint32_t r = 0; r < nr; r++)
            l += (s[r] = exp(s[r] - mx));
        for (uint32_t i = 0; i < E; i++) {
            o[i] = 0.0;
            for (uint32_t r = 0; r < nr; r++)
                o[i] += s[r] / l * st[r][i];
            o2 += o[i] * o[i];
        }
        for (uint32_t i = 0; i < E; i++)
            out[j * E + i] = (float)(gamma ? o[i] / sqrt(o2 / E + eps) * gamma[i] : o[i]);
    }
}

/* ===== the localiser: step-model variants against a card dump ========================== */

/** The step model's kernel form: FT_TT_IKRES_OLD=1 (or FT_TT_IKRES_KIND=old) build 14's, FT_TT_IKRES_KIND=new build
 *  15's first (the dump of j-20261224-10222), else this kernel's (the SFPU dots). */
static int steps_kind(void)
{
    const char *k = getenv("FT_TT_IKRES_KIND");

    if (getenv("FT_TT_IKRES_OLD") || (k && strcmp(k, "old") == 0))
        return FT_IKS_KIND_OLD;
    return k && strcmp(k, "new") == 0 ? FT_IKS_KIND_NEW : FT_IKS_KIND_DOT;
}

static void rank_case(const char *label, const float *const *rp, uint32_t nr, uint32_t nq, const float *gamma,
                      float eps, const float *card)
{
    static const ft_iks_rule rules[] = {{FT_IKS_GRID, 11}, {FT_IKS_GRID, 12}, {FT_IKS_GRID, 13}, {FT_IKS_GRID, 14},
                                        {FT_IKS_GRID, 16}, {FT_IKS_GRID_TRUNC, 12}, {FT_IKS_SEQ, 11},
                                        {FT_IKS_SEQ, 12}};
    static const char *const rule_name[] = {"grid11", "grid12", "grid13", "grid14", "grid16", "trunc12", "seq11",
                                            "seq12"};
    static const unsigned steps[] = {FT_IKS_S1, FT_IKS_S6, FT_IKS_S7, FT_IKS_S9, FT_IKS_ALL};
    static const char *const step_name[] = {"s1", "s6", "s7", "s9", "all"};
    static float v[4u * E];
    const int kind = steps_kind();

    printf("      RANK %s (%s kernel)\n", label, kind == FT_IKS_KIND_DOT ? "build-15b" : kind == FT_IKS_KIND_NEW ? "build-15a" : "build-14");
    for (int rs = 0; rs < 2; rs++) {
        const ft_iks_config cfg = {{FT_IKS_EXACT, 24}, 0u, kind, rs};
        size_t same = 0;

        ft_iks_mix(&cfg, rp, (int)nr, g_q, (int)nq, (int)E, gamma, eps, v);
        for (uint32_t j = 0; j < nq * E; j++)
            same += v[j] == card[j];
        printf("        exact, %-11s %6.2f%%\n", rs ? "sfpu rsqrt" : "libm rsqrt", 100.0 * (double)same / (nq * E));
    }
    for (size_t k = 0; k < sizeof(rules) / sizeof(rules[0]); k++) {
        printf("        %-8s", rule_name[k]);
        for (size_t st = 0; st < sizeof(steps) / sizeof(steps[0]); st++) {
            const ft_iks_config cfg = {rules[k], steps[st], kind, 1};
            size_t same = 0;

            ft_iks_mix(&cfg, rp, (int)nr, g_q, (int)nq, (int)E, gamma, eps, v);
            for (uint32_t j = 0; j < nq * E; j++)
                same += v[j] == card[j];
            printf("  %s %6.2f%%", step_name[st], 100.0 * (double)same / (nq * E));
        }
        printf("\n");
    }
}

static void mix_case(const ft_tt_hardware_session *s, const char *label, uint32_t nr, uint32_t nq, int norm,
                     uint32_t red)
{
    const float eps = 1e-6f;
    ft_tt_op_ikres_common c = common(red);
    ft_tt_op_operand q = operand(BANK_Q, Q_BASE), g = operand(BANK_Q, G_BASE), out = operand(BANK_POOL, OUT_BASE);
    uint32_t words[FT_TT_OP_IKRES_WORDS], rows[8];
    static float ref[4u * E], mod[4u * E], got[4u * E], f32[4u * E];
    const float *rp[8];
    double err = 0.0, err_model = 0.0, mean_ref = 0.0, mean_model = 0.0;
    size_t same = 0, same_steps = 0, same_f32 = 0;
    FILE *dump = g_mix32 ? g_dump32 : g_dump;
    char text[200];
    int rc = FT_TT_OK;

    for (uint32_t r = 0; r < nr; r++) {
        rows[r] = 5u + (r * 3u) % 11u; /* scattered pool vectors */
        rp[r] = g_vec[rows[r]];
    }
    for (uint32_t j = 0; j < 4u * E; j++)
        g_q[j] = 0.0f;
    for (uint32_t j = 0; j < nq * E; j++)
        g_q[j] = 0.8f * uni();
    for (uint32_t i = 0; i < E; i++)
        g_gamma[i] = 1.0f + 0.3f * uni();
    mix_reference(rows, nr, nq, norm ? g_gamma : NULL, eps, ref);
    /* the model: the hi / lo card's, or (mix32) the fp32 mix; f32: the fp32 mix's bf16 outputs either way */
    ft_ikr_mix_x(rp, (int)nr, g_q, (int)nq, (int)E, norm ? g_gamma : NULL, eps, FT_IKR_X_ALL, f32);
    ft_ikr_mix(rp, (int)nr, g_q, (int)nq, (int)E, norm ? g_gamma : NULL, eps, mod);
    for (uint32_t j = 0; j < nq * E; j++)
        f32[j] = bf(f32[j]), mod[j] = g_mix32 ? f32[j] : bf(mod[j]);
    if (!g_model_only) {
        ft_tt_op_ikres_build_queries(g_q, nq, T, g_q_tiles);
        ft_tt_op_ikres_build_gamma(g_gamma, T, g_g_tiles);
        rc = dev_write(s, BANK_Q, Q_BASE, g_q_tiles, sizeof(g_q_tiles)) |
             dev_write(s, BANK_Q, G_BASE, g_g_tiles, sizeof(g_g_tiles)) |
             ft_tt_op_ikres_mix_words(&c, rows, nr, nq, &q, norm ? &g : NULL, &out, T * TILE_BYTES, words);
        if (rc == FT_TT_OK)
            rc = run(s, words);
        for (uint32_t j = 0; j < nq && rc == FT_TT_OK; j++) {
            rc = dev_read(s, BANK_POOL, OUT_BASE + j * T * TILE_BYTES, g_strip, sizeof(g_strip));
            for (uint32_t i = 0; i < E; i++)
                got[j * E + i] = ft_float_from_bf16(g_strip[(i / TILE_DIM) * TILE_ELEMENTS +
                                                            ft_tt_tile_face_index(0, i % TILE_DIM)]);
        }
    } else if (g_rank && !red) {
        uint32_t head[3];

        if (fread(head, sizeof(head), 1, g_rank) != 1 || head[0] != nr || head[1] != nq || head[2] != (uint32_t)norm ||
            fread(got, sizeof(float), nq * E, g_rank) != nq * E) {
            ft_tt_test_check_fmt("the dump holds this case", false, "%s", label);
            return;
        }
    } else if (red & kIrRedNoL) { /* the red's kernel order: the steps on rows at hi / lo */
        static float lo_rows[8][E];
        const float *lp[8];
        const ft_iks_config cfg = {{FT_IKS_EXACT, 24}, 0u, FT_IKS_KIND_F32, 1};

        for (uint32_t r = 0; r < nr; r++) {
            for (uint32_t i = 0; i < E; i++)
                lo_rows[r][i] = ft_ikm_add(ft_ikm_bf(rp[r][i]), ft_ikm_lo(rp[r][i]));
            lp[r] = lo_rows[r];
        }
        ft_iks_mix(&cfg, lp, (int)nr, g_q, (int)nq, (int)E, norm ? g_gamma : NULL, eps, got);
    } else {
        memcpy(got, mod, nq * E * sizeof(float));
    }
    if (dump && !red && rc == FT_TT_OK) {
        const uint32_t head[3] = {nr, nq, (uint32_t)norm};

        (void)fwrite(head, sizeof(head), 1, dump);
        (void)fwrite(got, sizeof(float), nq * E, dump);
    }
    if (g_rank && !red && !g_mix32)
        rank_case(label, rp, nr, nq, norm ? g_gamma : NULL, eps, got);
    { /* against the card's own steps, exact sums (tests/ft_tt_ikres_steps_model.h, this kernel's kind) */
        static float st[4u * E];
        const ft_iks_config cfg = {{FT_IKS_EXACT, 24}, 0u, g_mix32 ? FT_IKS_KIND_F32 : steps_kind(), 1};

        ft_iks_mix(&cfg, rp, (int)nr, g_q, (int)nq, (int)E, norm ? g_gamma : NULL, eps, st);
        same_steps = 0;
        for (uint32_t j = 0; j < nq * E; j++)
            same_steps += got[j] == st[j];
    }
    for (uint32_t j = 0; j < nq * E; j++) {
        const double a = fabs((double)got[j] - ref[j]) / (1.0 + fabs((double)ref[j]));

        err = fmax(err, a);
        err_model = fmax(err_model, fabs((double)mod[j] - ref[j]) / (1.0 + fabs((double)ref[j])));
        mean_ref += fabs((double)got[j] - ref[j]);
        mean_model += fabs((double)mod[j] - ref[j]);
        same += got[j] == mod[j];
        same_f32 += got[j] == f32[j];
    }
    mean_ref /= nq * E, mean_model /= nq * E;
    if (red & kIrRedNoL) {
        snprintf(text, sizeof text, "%s: the red equals the fp32 mix on < 99.9%% of outputs", label);
        ft_tt_test_check_fmt(text, rc == FT_TT_OK && same_f32 < (size_t)(0.999 * nq * E), "%.3f%%, rc=%d",
                             100.0 * (double)same_f32 / (nq * E), rc);
        return;
    }
    if (red & kIrRedMask) {
        snprintf(text, sizeof text, "%s: the red is past 2^-8 of fp64", label);
        ft_tt_test_check_fmt(text, rc == FT_TT_OK && err > 1.0 / 256.0, "max %.3g, rc=%d", err, rc);
        return;
    }
    if (red) {
        snprintf(text, sizeof text, "%s: the red equals the step model on <= 80%% of outputs", label);
        ft_tt_test_check_fmt(text, rc == FT_TT_OK && same_steps <= (size_t)(0.8 * nq * E),
                             "%.1f%% (mean-abs %.3g vs the model's %.3g), rc=%d", 100.0 * (double)same_steps / (nq * E),
                             mean_ref, mean_model, rc);
        return;
    }
    snprintf(text, sizeof text, "%s: within 2^-8 of fp64 (relative to 1 + |x|), mean-abs <= 2x the model's", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && err <= 1.0 / 256.0 && mean_ref <= 2.0 * mean_model + 1e-7,
                         "max %.3g (model %.3g), mean-abs %.3g (model %.3g), rc=%d", err, err_model, mean_ref,
                         mean_model, rc);
    printf("      %-36s %5.1f%% of outputs equal the model's bf16, %6.2f%% the fp32 mix's\n", label,
           100.0 * (double)same / (nq * E), 100.0 * (double)same_f32 / (nq * E));
    snprintf(text, sizeof text, "%s: >= 99%% of outputs equal the step model's (exact sums)", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && same_steps >= (size_t)(0.99 * nq * E), "%.2f%%",
                         100.0 * (double)same_steps / (nq * E));
    if (!g_mix32)
        return;
    g_f32_same += same_f32, g_f32_total += nq * E;
    snprintf(text, sizeof text, "%s: >= 99.9%% of outputs equal the fp32 mix's (ft_ikr_mix_x, all points)", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK && same_f32 >= (size_t)(0.999 * nq * E), "%.3f%%",
                         100.0 * (double)same_f32 / (nq * E));
}

static void timing(const ft_tt_hardware_session *s)
{
    const uint32_t order[3] = {0u, 1u, 2u}, rows[7] = {5u, 6u, 7u, 8u, 9u, 10u, 11u};
    ft_tt_op_ikres_common c = common(0u);
    ft_tt_op_operand x = operand(BANK_HIST, X_BASE), taps = operand(BANK_CONST, TAPS_BASE),
                     hist = operand(BANK_HIST, HIST_BASE), q = operand(BANK_Q, Q_BASE), g = operand(BANK_Q, G_BASE),
                     out = operand(BANK_POOL, OUT_BASE);
    struct {
        const char *name;
        uint32_t words[FT_TT_OP_IKRES_WORDS];
    } cases[7];
    int rc;

    cases[0].name = "CONV + residual";
    cases[1].name = "MIX 7 rows x 3 queries";
    cases[2].name = "MIX 7 rows x 1 query + norm";
    cases[3].name = "MIX 6 rows x 4 queries";
    rc = ft_tt_op_ikres_conv_words(&c, 0u, 1u, 1, &x, &taps, &hist, order, cases[0].words) |
         ft_tt_op_ikres_mix_words(&c, rows, 7u, 3u, &q, NULL, &out, T * TILE_BYTES, cases[1].words) |
         ft_tt_op_ikres_mix_words(&c, rows, 7u, 1u, &q, &g, &out, T * TILE_BYTES, cases[2].words) |
         ft_tt_op_ikres_mix_words(&c, rows, 6u, 4u, &q, NULL, &out, T * TILE_BYTES, cases[3].words);
    c.mix32 = 1u;
    cases[4].name = "MIX32 7 rows x 3 queries";
    cases[5].name = "MIX32 7 rows x 1 query + norm";
    cases[6].name = "MIX32 6 rows x 4 queries";
    rc |= ft_tt_op_ikres_mix_words(&c, rows, 7u, 3u, &q, NULL, &out, T * TILE_BYTES, cases[4].words) |
          ft_tt_op_ikres_mix_words(&c, rows, 7u, 1u, &q, &g, &out, T * TILE_BYTES, cases[5].words) |
          ft_tt_op_ikres_mix_words(&c, rows, 6u, 4u, &q, NULL, &out, T * TILE_BYTES, cases[6].words);
    ft_tt_test_step("timing — ms a descriptor (one core, host wall: enqueue + wait)");
    if (rc == FT_TT_OK) { /* the host's round trip alone: a NOP descriptor */
        double t0;

        rc = run_opcode(s, cases[0].words, FT_TT_QUEUE_OP_NOP);
        t0 = now_ms();
        for (unsigned r = 0; r < 20u && rc == FT_TT_OK; r++)
            rc = run_opcode(s, cases[0].words, FT_TT_QUEUE_OP_NOP);
        printf("      PRICE %-30s %.4f ms\n", "NOP", (now_ms() - t0) / 20.0);
    }
    for (unsigned k = 0; k < 7u && rc == FT_TT_OK; k++) {
        double t0;

        rc = run(s, cases[k].words);
        t0 = now_ms();
        for (unsigned r = 0; r < 20u && rc == FT_TT_OK; r++)
            rc = run(s, cases[k].words);
        printf("      PRICE %-30s %.4f ms\n", cases[k].name, (now_ms() - t0) / 20.0);
    }
    ft_tt_test_check_fmt("timing runs", rc == FT_TT_OK, "rc=%d", rc);
}

#include "ft_tt_ikres_ctl_cases.h"

static void run_all(const ft_tt_hardware_session *s)
{
    if (!g_model_only) {
        ft_tt_test_step("CONV / ADD: the host's fp32, bit for bit");
        conv_case(s, "CONV + residual", 1, 0u);
        conv_case(s, "CONV", 0, 0u);
        conv_case(s, "CONV red: x's tap dropped", 1, kIrRedNoTap3);
        add_case(s);
    }
    for (g_mix32 = 0u; g_mix32 < 2u; g_mix32++) {
        ft_tt_test_step(g_mix32 ? "MIX at three pieces (kIrFlagMix32, U7): against fp64, the fp32 mix and its steps"
                                : "MIX: against fp64 and the model (tests/ft_tt_ikres_model.h)");
        g_seed = 4242u; /* the MIX inputs alone: a model-only run (FT_TT_IKRES_RANK) regenerates the card's */
        for (uint32_t v = 0; v < NVEC; v++) { /* pool vectors at the stream's scales */
            const float sc = 0.5f + 10.0f * (float)(v % 5u);

            for (uint32_t i = 0; i < E; i++)
                g_vec[v][i] = sc * uni();
            if (!g_model_only)
                (void)put_vector(s, v);
        }
        mix_case(s, "MIX 7 rows, 3 queries", 7u, 3u, 0, 0u);
        mix_case(s, "MIX 1 row, 1 query (after 7: stale rows)", 1u, 1u, 0, 0u);
        mix_case(s, "MIX 4 rows, 4 queries", 4u, 4u, 0, 0u);
        mix_case(s, "MIX 6 rows, 1 query + norm", 6u, 1u, 1, 0u);
        mix_case(s, "MIX 2 rows, 1 query + norm", 2u, 1u, 1, 0u);
        if (g_mix32) {
            ft_tt_test_check_fmt("MIX32: >= 99.95% of the cases' outputs equal the fp32 mix's, pooled",
                                 g_f32_same >= (size_t)(0.9995 * (double)g_f32_total), "%.3f%% of %zu",
                                 100.0 * (double)g_f32_same / (double)(g_f32_total ? g_f32_total : 1u), g_f32_total);
            mix_case(s, "MIX32 red: the rows' l zeroed", 4u, 4u, 0, kIrRedNoL);
        }
        if (!g_model_only) {
            mix_case(s, "MIX red: the rows' lo zeroed", 6u, 1u, 1, kIrRedNoLo);
            mix_case(s, "MIX red: no mask (stale rows mixed in)", 2u, 1u, 0, kIrRedMask);
        }
        if (g_rank)
            break; /* a rank dump holds the hi / lo kernel's cases */
    }
    g_mix32 = 0u;
    if (!g_rank)
        ctl_cases(s);
}

int main(int argc, char **argv)
{
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    uint16_t x = 0, y = 0;
    uint32_t tensix_index = 0, unstopped = 0u;
    int rc;

    ft_tt_test_step("ikres — the Inkling residual stream ON THE CARD, E = %u", E);
    if (getenv("FT_TT_IKRES_DUMP"))
        g_dump = fopen(getenv("FT_TT_IKRES_DUMP"), "wb");
    if (getenv("FT_TT_IKRES_DUMP32"))
        g_dump32 = fopen(getenv("FT_TT_IKRES_DUMP32"), "wb");
    if (getenv("FT_TT_IKRES_RANK")) {
        g_rank = fopen(getenv("FT_TT_IKRES_RANK"), "rb");
        if (!g_rank)
            return 1;
    }
    g_const_resident = getenv("FT_TT_IKRES_CONST_RESIDENT") && strcmp(getenv("FT_TT_IKRES_CONST_RESIDENT"), "0") ? 1u : 0u;
    g_red_extra = getenv("FT_TT_IKRES_RED_STALE_MASK") ? (uint32_t)kIrRedStaleMask : 0u;
    if (getenv("FT_TT_IKRES_MODEL_ONLY") || g_rank) {
        g_model_only = true;
        memset(&session, 0, sizeof(session));
        run_all(&session);
        return ft_tt_test_finish();
    }
    rc = ft_tt_hardware_session_open(&session);
    if (rc != FT_TT_OK)
        return 1;
    rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &firmware);
    if (rc != FT_TT_OK) {
        ft_tt_hardware_session_close(&session);
        return 1;
    }
    rc = ft_tt_hardware_session_tensix_from_environment(&session, &x, &y, &tensix_index);
    g_self_x = x, g_self_y = y;
    for (uint32_t b = 0; rc == FT_TT_OK && b < DRAM_BANK_COUNT; b++)
        rc = ft_tt_coord_dram_bank(&session.grid, b, FT_TT_COORD_TRANSLATED, &g_dram[b]);
    if (rc != FT_TT_OK || argc < 2)
        goto release;
    rc = ft_tt_program_directory_load(argv[1], TRIAD_MASK, &g_program);
    if (rc != FT_TT_OK) {
        ft_tt_test_check_fmt("the ikres program loads", false, "rc=%d", rc);
        goto release;
    }
    rc = ft_tt_launch_core_set_init(&g_group.cores, g_placement_storage, 1u);
    if (rc == FT_TT_OK)
        rc = ft_tt_launch_core_set_add_tensix(&g_group.cores, &session.grid, tensix_index, NULL);
    if (rc != FT_TT_OK)
        goto release_program;
    g_group.id = 0u;
    g_group.first_tensix_index = tensix_index;
    g_group.tensix_index_count = 1u;
    g_group.queues = &g_queue;
    g_group.resident_processor_mask = TRIAD_MASK;
    rc = ft_tt_core_boot_firmware(&session.noc, x, y, &firmware, NULL);
    ft_tt_test_check_fmt("firmware boots on the target core", rc == FT_TT_OK, "index %u rc=%d", tensix_index, rc);
    ft_tt_op_ikres_build_constants(T, 1e-6f, 1e-6f, 1.0f / sqrtf(5.0f), g_const);
    if (rc == FT_TT_OK)
        rc = dev_write(&session, BANK_CONST, CONST_BASE, g_const,
                       (size_t)ft_tt_op_ikres_const_tiles() * TILE_BYTES);
    if (rc == FT_TT_OK)
        rc = start_residency(&session, x, y);
    ft_tt_test_check_fmt("the ikres triad goes resident", rc == FT_TT_OK, "rc=%d", rc);
    if (rc != FT_TT_OK)
        goto release_program;

    if (getenv("FT_TT_IKRES_PRICE_ONLY")) { /* the prices alone (timing probes): the pool seeded, no checks */
        for (uint32_t v = 0; v < NVEC && rc == FT_TT_OK; v++) {
            for (uint32_t i = 0; i < E; i++)
                g_vec[v][i] = (0.5f + (float)(v % 5u)) * uni();
            rc = put_vector(&session, v);
        }
    } else {
        run_all(&session);
    }
    timing(&session);
    ctl_timing(&session);

    rc = ft_tt_watchdog_shutdown(&session.noc, &g_group, RUN_TIMEOUT_MS, &unstopped);
    ft_tt_test_check_fmt("every processor retires by ASKING, and none is parked", rc == FT_TT_OK && unstopped == 0u,
                         "rc=%d unstopped=0x%X", rc, unstopped);
release_program:
    ft_tt_program_directory_release(&g_program);
release:
    ft_tt_firmware_set_release(&firmware);
    ft_tt_hardware_session_close(&session);
    if (g_dump)
        (void)fclose(g_dump);
    if (g_dump32)
        (void)fclose(g_dump32);
    return ft_tt_test_finish();
}
