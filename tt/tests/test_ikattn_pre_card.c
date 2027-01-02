/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ikattn_pre_card.c
 * @brief ON-CARD acceptance for the `ikattn_pre` program (ft_tt_op_ikattn.h PRE mode): the group's pre-ops in the
 *   reader. Over a sequence of positions from 0 (the history ring from empty), on a global layer (dynamic taps,
 *   tau) and a sliding-window one, the card's K / V cache rows, three pieces, are compared BYTE FOR BYTE with the host
 *   model (kernels/ft_tt_inkling_preop.h, itself bit-exact against the CPU reference: test_inkling_preop), the
 *   history ring likewise, and the attention output against a fp64 reference over the model's fp32 q, r, K, V and
 *   against the three-piece model (tests/ft_tt_ikattn_h3_model.h: the reader's scale fold and splits put the card
 *   on it), the hi / lo kernel's and the bf16-point models. A red: the host model with one conv weight off must disagree with the
 *   card's rows.
 * Usage: FT_TT_FIRMWARE_DIR=<prog>/ikattn_pre FT_TT_TENSIX_INDEX=76 ./build-ikattn-card/test_ikattn_pre_card
 *   <prog>/ikattn_pre
 *   Timing probes (build 28): FT_TT_IKATTN_ROWS=<1..3> the group's first heads on the core (the live split runs 1; the
 *   checks then fail by construction), FT_TT_ATTN_BLOCK_TILES=<n>, FT_TT_IKATTN_PRICE_POS="<pos> ..." the positions
 *   priced (default 5; a NOP's price first: the host's round trip), FT_TT_IKATTN_DUMP=<file> every step's outputs
 *   (fp32, the group's rows) for a byte compare between two programs, FT_TT_IKATTN_FLAGS=<n> every descriptor's
 *   request flags (FT_TT_OP_IKATTN_FLAG_LIVE 2 | _BATCH 4 | _ONCE 8): flags 14's dump must equal flags 0's byte for
 *   byte; FT_TT_IKATTN_REDS=<n> the test-only reds (FT_TT_OP_IKATTN_RED_*: 1 live, 2 once).
 * @status New 2026-12-18; hi / lo 2026-12-23; three pieces and the h3 model 2026-12-24.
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
#include "../ft_tt_op_attention.h"
#include "../ft_tt_op_dispatch.h"
#include "../ft_tt_op_ikattn.h"
#include "../ft_tt_op_l1_layout.h"
#include "../ft_tt_op_memory.h"
#include "../ft_tt_queue.h"
#include "../ft_tt_tilize.h"
#include "../ft_tt_watchdog.h"
#include "ft_tt_attention_reference.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_ikattn_h3_model.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_test_report.h"

#define TILE_DIM       FT_TT_OP_TILE_DIM
#define TILE_BYTES     FT_TT_OP_TILE_BYTES_BF16
#define TILE_ELEMENTS  (TILE_DIM * TILE_DIM)
#define QUEUE_CAPACITY 64u
#define RUN_TIMEOUT_MS 60000u
#define POISON_BYTE    0x5A

#define Q_HEADS   24u
#define KV_HEADS  8u
#define HEAD_DIM  128u
#define DIM_TILES (HEAD_DIM / TILE_DIM)
#define GROUP     (Q_HEADS / KV_HEADS)
#define REL       FT_TT_OP_IKATTN_REL_DIM
#define AUX_TILES (1u + Q_HEADS * REL / TILE_DIM)
/** NOT group 0: a Q or aux offset that ignored the group would read head 0 and still look
 *  plausible. Group 5 = heads 15..17, whose relative queries straddle two aux tiles. */
#define TEST_GROUP 5u
#define MAX_KV       1024u /* >= the padded read window (2 x block 8 x 32) */
#define MAX_KV_TILES (MAX_KV / TILE_DIM)
#define TABLE_ROWS   (MAX_KV + 2048u)

#define BLOCK_TILES_DEFAULT 4u
#define BLOCK_TILES_ENVIRONMENT "FT_TT_ATTN_BLOCK_TILES"

/* Banks 2..5 (bank 1 is avoided on this card), at a base no engine uses during a test job. */
#define DRAM_BANK_Q     2u
#define DRAM_BANK_K     3u
#define DRAM_BANK_V     4u
#define DRAM_BANK_OUT   5u
#define DRAM_BANK_CONST 2u
#define DRAM_BANK_COUNT 6u
#define DRAM_BASE       0x02000000u
#define DRAM_AUX_BASE   0x02100000u
#define DRAM_CONST_BASE 0x02400000u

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
static ft_tt_kv_cache_layout g_cache;
static uint32_t g_descriptors_done;
static uint32_t g_block_tiles = BLOCK_TILES_DEFAULT;
static uint32_t g_rows = GROUP; /* FT_TT_IKATTN_ROWS: heads on the core (q_first = the group's first) */
static FILE *g_dump;            /* FT_TT_IKATTN_DUMP */
static uint32_t g_flags, g_reds; /* FT_TT_IKATTN_FLAGS, FT_TT_IKATTN_REDS */

static float g_rel_bias[2048u * REL];
static uint16_t g_table[TABLE_ROWS * FT_TT_OP_IKATTN_BIAS_ROW_VALUES];
static float g_expected[GROUP * HEAD_DIM];
static float g_actual[GROUP * HEAD_DIM];
static uint16_t g_output_tiles[Q_HEADS * DIM_TILES * TILE_ELEMENTS];
static uint16_t g_region_tiles[MAX_KV_TILES * 3u * DIM_TILES * TILE_ELEMENTS];
static uint16_t g_constants[FT_TT_OP_ATTENTION_CONST_TILES * TILE_ELEMENTS];

static int device_write(const ft_tt_noc_access *noc, ft_tt_noc_coord where, uint32_t address,
                        const void *source, size_t bytes)
{
    const unsigned char *cursor = source;

    for (size_t offset = 0; offset < bytes;) {
        const size_t chunk = bytes - offset > 0x10000u ? 0x10000u : bytes - offset;
        const int rc = noc->write(noc->user, (uint16_t)where.x, (uint16_t)where.y,
                                  (uint64_t)address + offset, cursor + offset, chunk);

        if (rc != FT_TT_OK)
            return rc;
        offset += chunk;
    }
    return FT_TT_OK;
}

static int device_read(const ft_tt_noc_access *noc, ft_tt_noc_coord where, uint32_t address,
                       void *destination, size_t bytes)
{
    unsigned char *cursor = destination;

    for (size_t offset = 0; offset < bytes;) {
        const size_t chunk = bytes - offset > 0x10000u ? 0x10000u : bytes - offset;
        const int rc = noc->read(noc->user, (uint16_t)where.x, (uint16_t)where.y,
                                 (uint64_t)address + offset, cursor + offset, chunk);

        if (rc != FT_TT_OK)
            return rc;
        offset += chunk;
    }
    return FT_TT_OK;
}

static double now_milliseconds(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static float bf(float v)
{
    return ft_float_from_bf16(ft_bf16_from_float(v));
}

/** Row-major [rows x cols] fp32 -> a face-ordered bf16 tile grid. */
static void to_tiles(const float *matrix, uint32_t rows, uint32_t cols, uint16_t *out)
{
    for (uint32_t row = 0; row < rows; row++)
        for (uint32_t col = 0; col < cols; col++)
            out[((size_t)(row / TILE_DIM) * (cols / TILE_DIM) + col / TILE_DIM) * TILE_ELEMENTS +
                ft_tt_tile_face_index(row % TILE_DIM, col % TILE_DIM)] =
                ft_bf16_from_float(matrix[(size_t)row * cols + col]);
}

static void row_from_tiles(const uint16_t *tiles, uint32_t first_tile, uint32_t tile_count,
                           uint32_t row, float *out)
{
    for (uint32_t tile = 0; tile < tile_count; tile++)
        for (uint32_t col = 0; col < TILE_DIM; col++)
            out[tile * TILE_DIM + col] = ft_float_from_bf16(
                tiles[(size_t)(first_tile + tile) * TILE_ELEMENTS + ft_tt_tile_face_index(row, col)]);
}



#include "../kernels/ft_tt_inkling_preop.h"

#define KD (KV_HEADS * HEAD_DIM)
#define QD (Q_HEADS * HEAD_DIM)
#define CONV FT_TT_OP_IKATTN_CONV
/* the raw strip: q, k, v, r, the sink, the two tap tiles */
#define RAW_Q 0u
#define RAW_K (QD / TILE_DIM)
#define RAW_V (RAW_K + KD / TILE_DIM)
#define RAW_R (RAW_V + KD / TILE_DIM)
#define RAW_SINK (RAW_R + Q_HEADS * REL / TILE_DIM)
#define RAW_TK (RAW_SINK + 1u)
#define RAW_TV (RAW_TK + 1u)
#define RAW_TILES (RAW_TV + 1u)
#define DRAM_HIST_BASE  0x02200000u
#define STEPS 6u

static float g_kconv[KD * CONV], g_vconv[KD * CONV], g_qclip[QD], g_relclip[Q_HEADS * REL];
static float g_raw[TILE_DIM * RAW_TILES * TILE_DIM];
static uint16_t g_raw_tiles[RAW_TILES * TILE_ELEMENTS];
static float g_ring[2][CONV - 1][HEAD_DIM]; /* the model's ring for the test group: k, v */
static uint16_t g_model_k[MAX_KV][HEAD_DIM], g_model_v[MAX_KV][HEAD_DIM];       /* piece 0 */
static uint16_t g_model_kp[2][MAX_KV][HEAD_DIM], g_model_vp[2][MAX_KV][HEAD_DIM]; /* pieces 1, 2 */
static float g_model_kf[MAX_KV][HEAD_DIM], g_model_vf[MAX_KV][HEAD_DIM];        /* fp32 */
static float g_h3[GROUP * HEAD_DIM], g_points[GROUP * HEAD_DIM], g_hl[GROUP * HEAD_DIM];
static float g_model_q[GROUP][HEAD_DIM], g_model_r[GROUP][REL], g_model_sink[GROUP];
static unsigned char g_pre_blob[1u << 17];
static uint16_t g_kv_back[MAX_KV_TILES * 3u * DIM_TILES * TILE_ELEMENTS];

/* ================================================================
 * The residency
 * ================================================================ */

static int load_images(const ft_tt_noc_access *noc, uint16_t x, uint16_t y)
{
    for (unsigned i = 0; i < g_program.program.image_count; i++) {
        const ft_tt_kernel_image *image = &g_program.program.images[i];
        const int rc = ft_tt_launch_load_image(noc, x, y, image->processor, FT_TT_IMAGE_KERNEL,
                                               image->elf_data, image->elf_size, NULL);

        if (rc != FT_TT_OK)
            return rc;
    }
    return FT_TT_OK;
}

static int start_triad(const ft_tt_noc_access *noc, uint16_t x, uint16_t y)
{
    static const unsigned processors[5] = { FT_TT_PROC_DM0, FT_TT_PROC_DM1, FT_TT_PROC_MATH0,
                                            FT_TT_PROC_MATH1, FT_TT_PROC_MATH2 };
    uint32_t args[5][FT_TT_QUEUE_KERNEL_ARG_COUNT];
    ft_tt_op_args blocks[5];
    int rc;

    for (unsigned i = 0; i < 5u; i++) {
        ft_tt_queue_kernel_binding binding;

        memset(&binding, 0, sizeof(binding));
        binding.idle_spin_limit = IDLE_SPIN_LIMIT;
        binding.cb_wait_spin_limit = CB_SPIN_LIMIT;
        binding.status_address = FT_TT_QUEUE_STATUS_ADDRESS(g_queue.control_address, processors[i]);
        rc = ft_tt_queue_kernel_args(&g_queue, &binding, args[i]);
        if (rc != FT_TT_OK)
            return rc;
        blocks[i].processor = processors[i];
        blocks[i].values = args[i];
        blocks[i].count = FT_TT_QUEUE_KERNEL_ARG_COUNT;
    }
    rc = ft_tt_op_stage(noc, x, y, &g_config, g_cb_buffer, sizeof(g_cb_buffer), blocks, 5u);
    return rc != FT_TT_OK ? rc : ft_tt_launch_send_go(noc, x, y);
}

static int start_residency(const ft_tt_hardware_session *session, uint16_t x, uint16_t y)
{
    ft_tt_op_ikattn_residency residency;
    uint64_t mask = 0;
    int rc;

    residency.q_rows = g_rows;
    residency.dim_tiles = DIM_TILES;
    residency.block_tiles = g_block_tiles;
    residency.tile_bytes = TILE_BYTES;
    rc = load_images(&session->noc, x, y);
    if (rc == FT_TT_OK)
        rc = ft_tt_op_program_load(&session->noc, x, y, &g_program.program, NULL, &g_config);
    if (rc == FT_TT_OK)
        rc = ft_tt_op_ikattn_place_cbs(&residency, g_cb_placed, g_cb_buffer, sizeof(g_cb_buffer), &mask);
    if (rc != FT_TT_OK)
        return rc;
    ft_tt_test_check_fmt("the residency's L1 fits the arena",
                         ft_tt_op_ikattn_l1_bytes(&residency) <
                             (size_t)(FT_TT_OP_CB_ARENA_END - FT_TT_OP_CB_ARENA_BASE),
                         "%zu bytes", ft_tt_op_ikattn_l1_bytes(&residency));
    g_config.local_cb_mask = mask;
    g_config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    g_config.brisc_noc_id = 0u;
    rc = ft_tt_queue_init(&session->noc, x, y, FT_TT_OP_QUEUE_BASE, QUEUE_CAPACITY,
                          ft_tt_queue_make_nonce(), &g_queue);
    if (rc == FT_TT_OK) { /* the PRE split's sync words zero before the boot (resident_ikattn_protocol.h §4b) */
        const uint32_t zero[FT_TT_OP_IKATTN_PRE_SYNC_BYTES / 4u] = {0u};
        const uint32_t sync = ft_tt_op_ikattn_pre_sync_address(g_cb_placed);

        rc = sync ? session->noc.write(session->noc.user, x, y, sync, zero, sizeof(zero)) : FT_TT_EINVAL;
    }
    return rc != FT_TT_OK ? rc : start_triad(&session->noc, x, y);
}

static void operand(ft_tt_op_operand *o, uint32_t bank, uint32_t address)
{
    o->x = (uint16_t)g_dram[bank].x;
    o->y = (uint16_t)g_dram[bank].y;
    o->address = address;
    o->tile_bytes = TILE_BYTES;
}



/* one PRE descriptor for the test group at `pos`, its extension in the next parameter slot */
static int run_pre(const ft_tt_hardware_session *session, uint32_t pos, int global, float tau, int64_t d_at_row0,
                   uint32_t pre_offset)
{
    ft_tt_op_ikattn_request r;
    ft_tt_op_ikattn_pre pre;
    uint32_t words[FT_TT_OP_IKATTN_WORDS], ext[FT_TT_OP_IKATTN_WORDS];
    ft_tt_queue_descriptor descriptor;
    uint32_t parameter_address = 0u, completed = 0u, slot = (2u * g_descriptors_done) % 32u;
    int rc;

    memset(&r, 0, sizeof(r));
    r.q_rows = g_rows;
    r.q_first = TEST_GROUP * GROUP;
    r.flags = g_flags;
    r.reds = g_reds;
    r.dim_tiles = DIM_TILES;
    r.block_tiles = g_block_tiles;
    r.kv_positions = pos + 1u;
    r.capacity_tiles = g_cache.capacity_tiles;
    r.query_row = 0u;
    r.bias_row0 = ft_tt_op_ikattn_bias_row0(d_at_row0, pos, 0u);
    operand(&r.query, DRAM_BANK_Q, DRAM_BASE); /* the raw strip */
    r.aux_address = DRAM_AUX_BASE;              /* unused in PRE mode */
    operand(&r.keys, DRAM_BANK_K, DRAM_BASE);
    operand(&r.values, DRAM_BANK_V, DRAM_BASE);
    operand(&r.constants, DRAM_BANK_CONST, DRAM_CONST_BASE);
    operand(&r.output, DRAM_BANK_OUT, DRAM_BASE + TEST_GROUP * GROUP * DIM_TILES * TILE_BYTES);
    memset(&pre, 0, sizeof(pre));
    pre.k_tile = RAW_K, pre.v_tile = RAW_V, pre.r_tile = RAW_R, pre.sink_tile = RAW_SINK;
    pre.tk_tile = RAW_TK, pre.tv_tile = RAW_TV, pre.group = TEST_GROUP;
    operand(&pre.history, DRAM_BANK_OUT, DRAM_HIST_BASE);
    pre.pre_offset = pre_offset, pre.kd = KD, pre.qd = QD, pre.tau = tau, pre.position = pos;
    pre.global = (uint32_t)global;
    rc = ft_tt_op_ikattn_parameters(&r, words);
    if (rc == FT_TT_OK)
        rc = ft_tt_op_ikattn_pre_extension(&pre, ext);
    if (rc == FT_TT_OK)
        rc = ft_tt_queue_write_op_parameters(&session->noc, &g_queue, slot, words, &parameter_address);
    if (rc == FT_TT_OK)
        rc = ft_tt_queue_write_op_parameters(&session->noc, &g_queue, slot + 1u, ext, NULL);
    if (rc != FT_TT_OK)
        return rc;
    memset(&descriptor, 0, sizeof(descriptor));
    descriptor.opcode = FT_TT_QUEUE_OP_ATTENTION;
    descriptor.a0 = parameter_address;
    rc = ft_tt_queue_enqueue(&session->noc, &g_queue, &descriptor, 1u);
    if (rc != FT_TT_OK)
        return rc;
    g_descriptors_done++;
    return ft_tt_queue_wait_completed(&session->noc, &g_queue, g_descriptors_done, RUN_TIMEOUT_MS, &completed);
}

/* the host model of one position for the test group (ft_tt_inkling_preop.h), `red`: one conv weight off */
static void model_step(uint32_t pos, int global, float tau, float qk_clip, float rel_clip, float eps, int red)
{
    const uint32_t g = TEST_GROUP;
    float kp[HEAD_DIM], vp[HEAD_DIM], ko[HEAD_DIM], vo[HEAD_DIM], tk[CONV], tv[CONV], kw[HEAD_DIM * CONV];
    const float *hk[CONV - 1], *hv[CONV - 1];

    for (uint32_t c = 0; c < HEAD_DIM; c++) {
        kp[c] = bf(g_raw[RAW_K * TILE_DIM + g * HEAD_DIM + c]);
        vp[c] = bf(g_raw[RAW_V * TILE_DIM + g * HEAD_DIM + c]);
    }
    for (uint32_t l = 0; l < CONV; l++) {
        tk[l] = bf(g_raw[RAW_TK * TILE_DIM + g * CONV + l]);
        tv[l] = bf(g_raw[RAW_TV * TILE_DIM + g * CONV + l]);
    }
    memcpy(kw, g_kconv + g * HEAD_DIM * CONV, sizeof(kw));
    if (red)
        kw[5] += 0.01f;
    for (uint32_t k = 0; k < CONV - 1u; k++) {
        const int present = pos + k >= CONV - 1u;
        hk[k] = present ? g_ring[0][(pos + k) % (CONV - 1u)] : NULL;
        hv[k] = present ? g_ring[1][(pos + k) % (CONV - 1u)] : NULL;
    }
    ftp_conv(kp, kw, hk, CONV, HEAD_DIM, global ? tk : NULL, ko);
    ftp_clip(ko, NULL, HEAD_DIM, qk_clip);
    ftp_conv(vp, g_vconv + g * HEAD_DIM * CONV, hv, CONV, HEAD_DIM, global ? tv : NULL, vo);
    ftp_rmsnorm(vo, HEAD_DIM, eps);
    for (uint32_t c = 0; c < HEAD_DIM; c++) {
        {
            uint16_t pk[3], pv[3];

            ft_tt_op_ikattn_split3(ko[c], pk);
            ft_tt_op_ikattn_split3(vo[c], pv);
            g_model_k[pos][c] = pk[0], g_model_kp[0][pos][c] = pk[1], g_model_kp[1][pos][c] = pk[2];
            g_model_v[pos][c] = pv[0], g_model_vp[0][pos][c] = pv[1], g_model_vp[1][pos][c] = pv[2];
        }
        g_model_kf[pos][c] = ko[c];
        g_model_vf[pos][c] = vo[c];
    }
    if (!red) {
        memcpy(g_ring[0][pos % (CONV - 1u)], kp, sizeof(kp));
        memcpy(g_ring[1][pos % (CONV - 1u)], vp, sizeof(vp));
    }
    for (uint32_t h = 0; h < GROUP; h++) {
        const uint32_t head = TEST_GROUP * GROUP + h;
        for (uint32_t i = 0; i < HEAD_DIM; i++)
            g_model_q[h][i] = bf(g_raw[RAW_Q * TILE_DIM + head * HEAD_DIM + i]);
        for (uint32_t i = 0; i < REL; i++)
            g_model_r[h][i] = bf(g_raw[RAW_R * TILE_DIM + head * REL + i]);
        ftp_clip(g_model_q[h], g_qclip + head * HEAD_DIM, HEAD_DIM, qk_clip);
        ftp_clip(g_model_r[h], g_relclip + head * REL, REL, rel_clip);
        if (global) {
            for (uint32_t i = 0; i < HEAD_DIM; i++)
                g_model_q[h][i] *= tau;
            for (uint32_t i = 0; i < REL; i++)
                g_model_r[h][i] *= tau;
        }
        g_model_sink[h] = bf(g_raw[RAW_SINK * TILE_DIM + head]);
    }
}

/* The group's attention over the model's fp32 q / r / cache rows 0..pos (no window inside 6 positions): which 0 the
 * fp64 definition, 1 the card's three-piece arithmetic (ft_tt_ikattn_h3_model.h), 2 the bf16 points, 3 the
 * 2026-12-23 hi / lo kernel's. */
static void model_attention(uint32_t pos, const float *rel_bias, uint32_t rel_rows, int which, float *out)
{
    for (uint32_t h = 0; h < GROUP; h++) {
        ft_ikm_head m;

        memset(&m, 0, sizeof(m));
        m.q = g_model_q[h], m.r = g_model_r[h], m.k = &g_model_kf[0][0], m.v = &g_model_vf[0][0];
        m.rel_bias = rel_bias, m.sink = g_model_sink[h], m.n = pos + 1u, m.hd = HEAD_DIM, m.pos = pos;
        m.rel_rows = rel_rows, m.bias = true, m.sink_on = true;
        if (which == 0)
            ft_ikm_reference(&m, out + h * HEAD_DIM);
        else if (which == 1)
            ft_ikm_h3(&m, g_block_tiles * TILE_DIM, out + h * HEAD_DIM);
        else if (which == 3)
            ft_ikm_hilo(&m, g_block_tiles * TILE_DIM, false, out + h * HEAD_DIM);
        else
            ft_ikm_points16(&m, g_block_tiles * TILE_DIM, out + h * HEAD_DIM);
    }
}

static double mean_abs(const float *a, const float *b, size_t n)
{
    double total = 0.0;

    for (size_t i = 0; i < n; i++)
        total += fabs((double)a[i] - (double)b[i]);
    return total / (double)n;
}

static void run_sequence(const ft_tt_hardware_session *session, const char *label, int global, uint32_t window)
{
    const float qk_clip = 8.0f, rel_clip = 4.0f, eps = 1e-6f, tau = global ? 1.37f : 1.0f;
    const int64_t d_at_row0 = MAX_KV;
    const size_t region_bytes = (size_t)g_cache.capacity_tiles * g_cache.dim_tiles * TILE_BYTES;
    const uint32_t pre_offset = (uint32_t)(((size_t)FT_TT_OP_ATTENTION_CONST_TILES * TILE_BYTES +
                                            (size_t)TABLE_ROWS * FT_TT_OP_IKATTN_BIAS_ROW_BYTES + 63u) & ~(size_t)63u);
    size_t rows_bad = 0, ring_bad = 0, red_rows_bad = 0, compared = 0, same = 0, outputs = 0;
    double worst_pcc = 1.0, worst_abs = 0.0, near_h3 = 0.0, near16 = 0.0, near_hl = 0.0, models_apart = 0.0;
    char text[200];
    int rc;

    ft_tt_test_step("PRE %s: %u positions from 0", label, STEPS);
    ft_tt_attention_seed(global ? 91u : 92u);
    for (uint32_t i = 0; i < KD * CONV; i++)
        g_kconv[i] = ft_tt_attention_random(), g_vconv[i] = ft_tt_attention_random();
    for (uint32_t i = 0; i < QD; i++)
        g_qclip[i] = 1.0f + 0.5f * ft_tt_attention_random();
    for (uint32_t i = 0; i < Q_HEADS * REL; i++)
        g_relclip[i] = 1.0f + 0.5f * ft_tt_attention_random();
    for (uint32_t i = 0; i < 2048u * REL; i++)
        g_rel_bias[i] = ft_tt_attention_random();
    memset(g_ring, 0, sizeof(g_ring));
    ft_tt_op_ikattn_build_table(g_rel_bias, 1024u, window, d_at_row0, TABLE_ROWS, g_table);
    ft_tt_op_ikattn_build_pre(qk_clip, rel_clip, eps, g_kconv, g_vconv, g_qclip, g_relclip, KD, QD, Q_HEADS,
                              g_pre_blob);
    rc = device_write(&session->noc, g_dram[DRAM_BANK_CONST], DRAM_CONST_BASE + FT_TT_OP_ATTENTION_CONST_TILES * TILE_BYTES,
                      g_table, sizeof(g_table));
    if (rc == FT_TT_OK)
        rc = device_write(&session->noc, g_dram[DRAM_BANK_CONST], DRAM_CONST_BASE + pre_offset, g_pre_blob,
                          ft_tt_op_ikattn_pre_bytes(KD, QD, Q_HEADS));
    /* a stale cache and ring: the kernel must not read before position 0 nor past the live end */
    memset(g_region_tiles, 0x3C, region_bytes);
    if (rc == FT_TT_OK)
        rc = device_write(&session->noc, g_dram[DRAM_BANK_K], DRAM_BASE, g_region_tiles, region_bytes);
    if (rc == FT_TT_OK)
        rc = device_write(&session->noc, g_dram[DRAM_BANK_V], DRAM_BASE, g_region_tiles, region_bytes);
    if (rc == FT_TT_OK)
        rc = device_write(&session->noc, g_dram[DRAM_BANK_OUT], DRAM_HIST_BASE, g_region_tiles, 6u * HEAD_DIM * 4u);
    ft_tt_test_check_fmt("the layer's constants and a stale cache upload", rc == FT_TT_OK, "rc=%d", rc);
    for (uint32_t pos = 0; pos < STEPS && rc == FT_TT_OK; pos++) {
        float ring_back[6 * HEAD_DIM];

        for (uint32_t i = 0; i < TILE_DIM * RAW_TILES * TILE_DIM; i++)
            g_raw[i] = bf(3.0f * ft_tt_attention_random());
        to_tiles(g_raw, TILE_DIM, RAW_TILES * TILE_DIM, g_raw_tiles);
        rc = device_write(&session->noc, g_dram[DRAM_BANK_Q], DRAM_BASE, g_raw_tiles, sizeof(g_raw_tiles));
        if (rc == FT_TT_OK)
            rc = run_pre(session, pos, global, tau, d_at_row0, pre_offset);
        snprintf(text, sizeof text, "%s position %u runs", label, pos);
        ft_tt_test_check_fmt(text, rc == FT_TT_OK, "rc=%d", rc);
        if (rc != FT_TT_OK)
            break;
        compared++;
        model_step(pos, global, tau, qk_clip, rel_clip, eps, 1);
        memcpy(g_model_k[MAX_KV - 1], g_model_k[pos], sizeof(g_model_k[0])); /* the red rows, aside */
        model_step(pos, global, tau, qk_clip, rel_clip, eps, 0);
        /* the card's K / V rows at pos, from its cache */
        for (int which = 0; which < 2; which++) {
            uint16_t row[HEAD_DIM], lo[2][HEAD_DIM];
            (void)device_read(&session->noc, g_dram[which ? DRAM_BANK_V : DRAM_BANK_K], DRAM_BASE, g_kv_back,
                              (size_t)((pos / 32u + 1u) * 3u * DIM_TILES * TILE_BYTES));
            for (uint32_t e = 0; e < HEAD_DIM; e++) {
                const size_t face = ft_tt_tile_face_index(pos % TILE_DIM, e % TILE_DIM);

                row[e] = g_kv_back[ft_tt_op_ikattn_kv_tile_offset(&g_cache, 0u, pos, e / TILE_DIM, 0u) / 2u + face];
                for (uint32_t q = 0; q < 2u; q++)
                    lo[q][e] =
                        g_kv_back[ft_tt_op_ikattn_kv_tile_offset(&g_cache, 0u, pos, e / TILE_DIM, 1u + q) / 2u + face];
            }
            rows_bad += memcmp(row, which ? g_model_v[pos] : g_model_k[pos], sizeof(row)) != 0;
            for (uint32_t q = 0; q < 2u; q++)
                rows_bad += memcmp(lo[q], which ? g_model_vp[q][pos] : g_model_kp[q][pos], sizeof(lo[q])) != 0;
            if (!which)
                red_rows_bad += memcmp(row, g_model_k[MAX_KV - 1], sizeof(row)) != 0;
        }
        (void)device_read(&session->noc, g_dram[DRAM_BANK_OUT], DRAM_HIST_BASE, ring_back, sizeof(ring_back));
        ring_bad += memcmp(ring_back + (pos % 3u) * HEAD_DIM, g_ring[0][pos % 3u], HEAD_DIM * 4u) != 0;
        ring_bad += memcmp(ring_back + (3u + pos % 3u) * HEAD_DIM, g_ring[1][pos % 3u], HEAD_DIM * 4u) != 0;
        (void)device_read(&session->noc, g_dram[DRAM_BANK_OUT], DRAM_BASE, g_output_tiles, sizeof(g_output_tiles));
        for (uint32_t h = 0; h < GROUP; h++)
            row_from_tiles(g_output_tiles, TEST_GROUP * GROUP * DIM_TILES + h * DIM_TILES, DIM_TILES, 0u,
                           g_actual + h * HEAD_DIM);
        if (g_dump)
            (void)fwrite(g_actual, sizeof(float), GROUP * HEAD_DIM, g_dump);
        model_attention(pos, g_rel_bias, 1024u, 0, g_expected);
        model_attention(pos, g_rel_bias, 1024u, 1, g_h3);
        model_attention(pos, g_rel_bias, 1024u, 2, g_points);
        model_attention(pos, g_rel_bias, 1024u, 3, g_hl);
        {
            const double pcc = ft_tt_attention_pcc(g_expected, g_actual, GROUP * HEAD_DIM);
            const double mab = ft_tt_attention_max_abs(g_expected, g_actual, GROUP * HEAD_DIM);
            if (pcc < worst_pcc)
                worst_pcc = pcc;
            if (mab > worst_abs)
                worst_abs = mab;
            near_h3 += mean_abs(g_h3, g_actual, GROUP * HEAD_DIM);
            near16 += mean_abs(g_points, g_actual, GROUP * HEAD_DIM);
            near_hl += mean_abs(g_hl, g_actual, GROUP * HEAD_DIM);
            models_apart += mean_abs(g_hl, g_h3, GROUP * HEAD_DIM);
            for (uint32_t i = 0; i < GROUP * HEAD_DIM; i++)
                same += ft_inksw_model_bits(g_h3[i]) == ft_inksw_model_bits(g_actual[i]);
            outputs += GROUP * HEAD_DIM;
        }
    }
    snprintf(text, sizeof text, "%s: the card's K / V rows, three pieces, equal the host model's, byte for byte", label);
    ft_tt_test_check_fmt(text, compared == STEPS && rows_bad == 0u, "%zu of %zu rows differ", rows_bad, 6u * compared);
    snprintf(text, sizeof text, "%s: the history ring equals the model's", label);
    ft_tt_test_check_fmt(text, compared == STEPS && ring_bad == 0u, "%zu of %zu rows differ", ring_bad, 2u * compared);
    snprintf(text, sizeof text, "%s: red, the model with one conv weight off disagrees", label);
    ft_tt_test_check_fmt(text, red_rows_bad > 0u, "%zu of %u K rows differ", red_rows_bad, STEPS);
    snprintf(text, sizeof text, "%s: attention PCC >= 0.99999, max-abs < 0.003 vs fp64 over the model's values", label);
    ft_tt_test_check_fmt(text, compared == STEPS && worst_pcc >= 0.99999 && worst_abs < 0.003,
                         "worst pcc %.9f max-abs %.6f", worst_pcc, worst_abs);
    snprintf(text, sizeof text, "%s: the card is the three-piece arithmetic (>= 10x nearer it than the bf16 points)",
             label);
    ft_tt_test_check_fmt(text, compared == STEPS && near_h3 * 10.0 <= near16, "mean-abs %.3g vs %.3g",
                         near_h3 / (double)STEPS, near16 / (double)STEPS);
    /* U6b: where the two models agree exactly "nearer" is undefined, so it is skipped */
    if (models_apart > 0.0) {
        snprintf(text, sizeof text, "%s: the card is nearer the three-piece model than the hi / lo kernel's", label);
        ft_tt_test_check_fmt(text, compared == STEPS && near_h3 < near_hl, "mean-abs %.3g vs %.3g",
                             near_h3 / (double)STEPS, near_hl / (double)STEPS);
    } else {
        printf("      %s: the three-piece and hi / lo models agree exactly; nearer is undefined here\n", label);
    }
    snprintf(text, sizeof text, "%s: >= 95%% of the outputs equal the three-piece model's bit for bit", label);
    ft_tt_test_check_fmt(text, compared == STEPS && (double)same >= 0.95 * (double)outputs, "%zu of %zu", same,
                         outputs);
    printf("      %-30s worst pcc %.9f max-abs %.6f | vs h3 %.3g (%zu/%zu same), hi/lo %.3g, bf16 points %.3g\n",
           label, worst_pcc, worst_abs, near_h3 / (double)STEPS, same, outputs, near_hl / (double)STEPS,
           near16 / (double)STEPS);
}

/* One NOP descriptor: the host's round trip alone. */
static int run_nop(const ft_tt_hardware_session *session)
{
    ft_tt_queue_descriptor descriptor;
    uint32_t completed = 0u;
    int rc;

    memset(&descriptor, 0, sizeof(descriptor));
    descriptor.opcode = FT_TT_QUEUE_OP_NOP;
    rc = ft_tt_queue_enqueue(&session->noc, &g_queue, &descriptor, 1u);
    if (rc != FT_TT_OK)
        return rc;
    g_descriptors_done++;
    return ft_tt_queue_wait_completed(&session->noc, &g_queue, g_descriptors_done, RUN_TIMEOUT_MS, &completed);
}

static void stage_timing(const ft_tt_hardware_session *session)
{
    const uint32_t pre_offset = (uint32_t)(((size_t)FT_TT_OP_ATTENTION_CONST_TILES * TILE_BYTES +
                                            (size_t)TABLE_ROWS * FT_TT_OP_IKATTN_BIAS_ROW_BYTES + 63u) & ~(size_t)63u);
    const char *list = getenv("FT_TT_IKATTN_PRICE_POS");
    double t0, ms;
    int rc = FT_TT_OK;

    ft_tt_test_step("timing — ms per PRE descriptor (one group, one core, global), %u heads", g_rows);
    t0 = now_milliseconds();
    for (unsigned r = 0; rc == FT_TT_OK && r < 20u; r++)
        rc = run_nop(session);
    printf("      PRICE NOP: %.4f ms a descriptor (host wall, enqueue + wait)\n", (now_milliseconds() - t0) / 20.0);
    for (const char *at = list && *list ? list : "5"; rc == FT_TT_OK && *at;) {
        char *end;
        const unsigned long pos = strtoul(at, &end, 10);

        if (end == at || pos + 1u >= MAX_KV)
            break;
        t0 = now_milliseconds();
        for (unsigned r = 0; rc == FT_TT_OK && r < 20u; r++)
            rc = run_pre(session, (uint32_t)pos, 1, 1.37f, (int64_t)MAX_KV, pre_offset);
        ms = (now_milliseconds() - t0) / 20.0;
        printf("      PRICE pre kv=%lu: %.4f ms a descriptor (host wall, enqueue + wait), block_tiles %u, %u heads\n",
               pos + 1u, ms, g_block_tiles, g_rows);
        at = end;
        while (*at == ' ')
            at++;
    }
    ft_tt_test_check_fmt("timing runs", rc == FT_TT_OK, "rc=%d", rc);
}

int main(int argc, char **argv)
{
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    uint16_t x = 0, y = 0;
    uint32_t tensix_index = 0, unstopped = 0u;
    int rc;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <ikattn_pre-program-dir>\n", argv[0]);
        return 2;
    }
    if (getenv(BLOCK_TILES_ENVIRONMENT))
        g_block_tiles = (uint32_t)strtoul(getenv(BLOCK_TILES_ENVIRONMENT), NULL, 10);
    if (getenv("FT_TT_IKATTN_FLAGS"))
        g_flags = (uint32_t)strtoul(getenv("FT_TT_IKATTN_FLAGS"), NULL, 10);
    if (getenv("FT_TT_IKATTN_REDS"))
        g_reds = (uint32_t)strtoul(getenv("FT_TT_IKATTN_REDS"), NULL, 10);
    if (getenv("FT_TT_IKATTN_ROWS"))
        g_rows = (uint32_t)strtoul(getenv("FT_TT_IKATTN_ROWS"), NULL, 10);
    if (g_block_tiles == 0u || g_block_tiles > 7u || g_rows == 0u || g_rows > GROUP)
        return 2;
    if (getenv("FT_TT_IKATTN_DUMP")) {
        g_dump = fopen(getenv("FT_TT_IKATTN_DUMP"), "wb");
        if (!g_dump)
            return 2;
    }
    ft_tt_test_step("ikattn_pre — the pre-ops in the reader ON THE CARD, block_tiles=%u", g_block_tiles);
    rc = ft_tt_op_ikattn_kv_layout_init(1u, HEAD_DIM, MAX_KV, &g_cache);
    if (rc == FT_TT_OK)
        rc = ft_tt_op_attention_build_constants(HEAD_DIM, TILE_BYTES, g_constants, sizeof(g_constants));
    if (rc != FT_TT_OK)
        return 1;
    rc = ft_tt_hardware_session_open(&session);
    if (rc != FT_TT_OK)
        return 1;
    rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &firmware);
    if (rc != FT_TT_OK) {
        ft_tt_hardware_session_close(&session);
        return 1;
    }
    rc = ft_tt_hardware_session_tensix_from_environment(&session, &x, &y, &tensix_index);
    for (uint32_t b = 0; rc == FT_TT_OK && b < DRAM_BANK_COUNT; b++)
        rc = ft_tt_coord_dram_bank(&session.grid, b, FT_TT_COORD_TRANSLATED, &g_dram[b]);
    if (rc != FT_TT_OK)
        goto release;
    rc = ft_tt_program_directory_load(argv[1], TRIAD_MASK, &g_program);
    if (rc != FT_TT_OK) {
        ft_tt_test_check_fmt("the ikattn_pre program loads", false, "rc=%d", rc);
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
    if (rc == FT_TT_OK)
        rc = device_write(&session.noc, g_dram[DRAM_BANK_CONST], DRAM_CONST_BASE, g_constants, sizeof(g_constants));
    if (rc == FT_TT_OK)
        rc = start_residency(&session, x, y);
    ft_tt_test_check_fmt("the ikattn_pre triad goes resident", rc == FT_TT_OK, "rc=%d", rc);
    if (rc != FT_TT_OK)
        goto release_program;
    run_sequence(&session, "global layer", 1, 0u);
    run_sequence(&session, "sliding-window layer", 0, 1024u);
    stage_timing(&session);
    rc = ft_tt_watchdog_shutdown(&session.noc, &g_group, RUN_TIMEOUT_MS, &unstopped);
    ft_tt_test_check_fmt("every processor retires by ASKING, and none is parked",
                         rc == FT_TT_OK && unstopped == 0u, "rc=%d unstopped=0x%X", rc, unstopped);
release_program:
    ft_tt_program_directory_release(&g_program);
release:
    if (g_dump)
        (void)fclose(g_dump);
    ft_tt_firmware_set_release(&firmware);
    ft_tt_hardware_session_close(&session);
    return ft_tt_test_finish();
}
