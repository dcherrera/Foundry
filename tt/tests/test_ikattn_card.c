/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ikattn_card.c
 * @brief ON-CARD acceptance for the biased, sinked flash-decode attention (`ikattn`,
 *   ft_tt_op_ikattn.h) at Inkling 2's shape (24 Q heads, 8 KV heads, head_dim 128, relative
 *   dim 16): PCC and max-abs against a CPU fp32 reference from the definition, over the values
 *   the card sees (bf16), with the bias, the sink, a sliding window, stale cache past the live
 *   end and a late outlier; then the two controls that prove the gate can fail (the card
 *   against the reference WITHOUT the bias, and WITHOUT the sink: both must disagree by far
 *   more than the card's own error), a byte check of the other groups' output tiles, and the
 *   ms per descriptor.
 *
 * Environment: FT_TT_TENSIX_INDEX (the core), FT_TT_FIRMWARE_DIR (the program directory's
 *   fw_*.elf), FT_TT_ATTN_BLOCK_TILES (default 8).
 * Usage: FT_TT_FIRMWARE_DIR=<prog>/ikattn FT_TT_TENSIX_INDEX=76 ./build-ikattn/test_ikattn_card
 *   <prog>/ikattn
 *
 * @status New 2026-12-18.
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
#define MAX_KV       4096u
#define MAX_KV_TILES (MAX_KV / TILE_DIM)
#define TABLE_ROWS   (MAX_KV + 2048u)

#define BLOCK_TILES_DEFAULT 8u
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

static float g_query[Q_HEADS * HEAD_DIM];
static float g_rel[Q_HEADS * REL];
static float g_sink[Q_HEADS];
static float g_keys[MAX_KV * HEAD_DIM];
static float g_values[MAX_KV * HEAD_DIM];
static float g_rel_bias[2048u * REL];
static uint16_t g_table[TABLE_ROWS * FT_TT_OP_IKATTN_BIAS_ROW_VALUES];
static float g_expected[GROUP * HEAD_DIM];
static float g_actual[GROUP * HEAD_DIM];
static float g_control[GROUP * HEAD_DIM];
static uint16_t g_query_tiles[Q_HEADS * DIM_TILES * TILE_ELEMENTS];
static uint16_t g_aux_tiles[AUX_TILES * TILE_ELEMENTS];
static uint16_t g_output_tiles[Q_HEADS * DIM_TILES * TILE_ELEMENTS];
static uint16_t g_region_tiles[MAX_KV_TILES * DIM_TILES * TILE_ELEMENTS];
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

static void build_kv_region(const float *rows, uint32_t positions, uint16_t *out)
{
    memset(out, 0, (size_t)g_cache.capacity_tiles * g_cache.dim_tiles * TILE_ELEMENTS * sizeof(out[0]));
    for (uint32_t p = 0; p < positions; p++)
        for (uint32_t e = 0; e < HEAD_DIM; e++)
            out[ft_tt_kv_cache_tile_offset(&g_cache, 0u, p, e / TILE_DIM) / sizeof(out[0]) +
                ft_tt_tile_face_index(ft_tt_op_memory_position_row(p), e % TILE_DIM)] =
                ft_bf16_from_float(rows[(size_t)p * HEAD_DIM + e]);
}

/* ================================================================
 * The reference: the definition, over the card's bf16 values
 * ================================================================ */

typedef struct {
    uint32_t kv;        /* live positions */
    uint32_t pos;       /* the query's absolute position (cache position j is absolute j) */
    uint32_t window;    /* 0 none */
    uint32_t rel_rows;  /* bias rows */
    int64_t d_at_row0;
    bool bias, sink;    /* the controls drop one */
} problem;

/** One head's output, fp64 accumulation. */
static void reference(const problem *p, float *out)
{
    const float scale = bf((float)(1.0 / sqrt((double)HEAD_DIM)));
    static double s[MAX_KV];

    for (uint32_t h = 0; h < GROUP; h++) {
        const uint32_t head = TEST_GROUP * GROUP + h;
        double mx = p->sink ? (double)bf(g_sink[head]) : -HUGE_VAL, total;

        for (uint32_t j = 0; j < p->kv; j++) {
            const int64_t d = (int64_t)p->pos - (int64_t)j;
            double dot = 0.0;

            for (uint32_t e = 0; e < HEAD_DIM; e++)
                dot += (double)bf(g_query[head * HEAD_DIM + e] * scale) * (double)g_keys[(size_t)j * HEAD_DIM + e];
            if (p->window && d >= (int64_t)p->window) {
                s[j] = -HUGE_VAL;
                continue;
            }
            if (p->bias && d >= 0 && d < (int64_t)p->rel_rows)
                for (uint32_t k = 0; k < REL; k++)
                    dot += (double)bf(g_rel[head * REL + k]) * (double)bf(g_rel_bias[(size_t)d * REL + k]);
            s[j] = dot;
            if (dot > mx)
                mx = dot;
        }
        total = p->sink ? exp((double)bf(g_sink[head]) - mx) : 0.0;
        for (uint32_t j = 0; j < p->kv; j++)
            total += s[j] == -HUGE_VAL ? 0.0 : exp(s[j] - mx);
        for (uint32_t e = 0; e < HEAD_DIM; e++) {
            double acc = 0.0;

            for (uint32_t j = 0; j < p->kv; j++)
                if (s[j] != -HUGE_VAL)
                    acc += exp(s[j] - mx) * (double)g_values[(size_t)j * HEAD_DIM + e];
            out[h * HEAD_DIM + e] = (float)(acc / total);
        }
    }
}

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

    residency.q_rows = GROUP;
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
    return rc != FT_TT_OK ? rc : start_triad(&session->noc, x, y);
}

static void operand(ft_tt_op_operand *o, uint32_t bank, uint32_t address)
{
    o->x = (uint16_t)g_dram[bank].x;
    o->y = (uint16_t)g_dram[bank].y;
    o->address = address;
    o->tile_bytes = TILE_BYTES;
}

static int run_one(const ft_tt_hardware_session *session, const problem *p)
{
    ft_tt_op_ikattn_request r;
    uint32_t words[FT_TT_OP_IKATTN_WORDS];
    ft_tt_queue_descriptor descriptor;
    uint32_t parameter_address = 0u, completed = 0u;
    int rc;

    memset(&r, 0, sizeof(r));
    r.q_rows = GROUP;
    r.q_first = TEST_GROUP * GROUP;
    r.dim_tiles = DIM_TILES;
    r.block_tiles = g_block_tiles;
    r.kv_positions = p->kv;
    r.capacity_tiles = g_cache.capacity_tiles;
    r.query_row = ft_tt_op_memory_position_row(p->pos);
    r.bias_row0 = ft_tt_op_ikattn_bias_row0(p->d_at_row0, p->pos, 0u);
    operand(&r.query, DRAM_BANK_Q, DRAM_BASE + TEST_GROUP * GROUP * DIM_TILES * TILE_BYTES);
    r.aux_address = DRAM_AUX_BASE;
    operand(&r.keys, DRAM_BANK_K, DRAM_BASE);
    operand(&r.values, DRAM_BANK_V, DRAM_BASE);
    operand(&r.constants, DRAM_BANK_CONST, DRAM_CONST_BASE);
    operand(&r.output, DRAM_BANK_OUT, DRAM_BASE + TEST_GROUP * GROUP * DIM_TILES * TILE_BYTES);
    rc = ft_tt_op_ikattn_parameters(&r, words);
    if (rc == FT_TT_OK)
        rc = ft_tt_queue_write_op_parameters(&session->noc, &g_queue, g_descriptors_done % 32u, words,
                                             &parameter_address);
    if (rc != FT_TT_OK)
        return rc;
    memset(&descriptor, 0, sizeof(descriptor));
    descriptor.opcode = FT_TT_QUEUE_OP_ATTENTION;
    descriptor.a0 = parameter_address;
    rc = ft_tt_queue_enqueue(&session->noc, &g_queue, &descriptor, 1u);
    if (rc != FT_TT_OK)
        return rc;
    g_descriptors_done++;
    return ft_tt_queue_wait_completed(&session->noc, &g_queue, g_descriptors_done, RUN_TIMEOUT_MS,
                                      &completed);
}

/** Random q, r, sinks, K, V (stale `dead` past the live end), a late outlier key, the bias
 *  table, all uploaded; the output poisoned. */
static int upload(const ft_tt_hardware_session *session, const problem *p, uint64_t seed, float dead,
                  float outlier, float sink_level)
{
    const uint32_t padded = ft_tt_op_attention_padded_tiles(p->kv, g_block_tiles) * TILE_DIM;
    const size_t region_bytes = (size_t)g_cache.capacity_tiles * g_cache.dim_tiles * TILE_BYTES;
    static float activation[TILE_DIM * Q_HEADS * HEAD_DIM];
    static float aux[TILE_DIM * AUX_TILES * TILE_DIM];
    const uint32_t width = Q_HEADS * HEAD_DIM, row = ft_tt_op_memory_position_row(p->pos);
    int rc;

    ft_tt_attention_seed(seed);
    for (uint32_t i = 0; i < Q_HEADS * HEAD_DIM; i++)
        g_query[i] = bf(4.0f * ft_tt_attention_random());
    for (uint32_t i = 0; i < Q_HEADS * REL; i++)
        g_rel[i] = bf(ft_tt_attention_random());
    for (uint32_t i = 0; i < Q_HEADS; i++)
        g_sink[i] = bf(sink_level + ft_tt_attention_random());
    for (uint32_t i = 0; i < 2048u * REL; i++)
        g_rel_bias[i] = ft_tt_attention_random();
    for (uint32_t i = 0; i < padded * HEAD_DIM; i++) {
        const bool is_dead = i / HEAD_DIM >= p->kv;

        g_keys[i] = bf(is_dead ? dead : ft_tt_attention_random());
        g_values[i] = bf(is_dead ? dead : ft_tt_attention_random());
    }
    if (outlier != 0.0f && p->kv > TILE_DIM)
        for (uint32_t e = 0; e < HEAD_DIM; e++)
            g_keys[(size_t)(p->kv - 1u) * HEAD_DIM + e] = bf(outlier);

    for (uint32_t i = 0; i < TILE_DIM * width; i++)
        activation[i] = bf(ft_tt_attention_random());
    memcpy(activation + (size_t)row * width, g_query, width * sizeof(float));
    to_tiles(activation, TILE_DIM, width, g_query_tiles);
    rc = device_write(&session->noc, g_dram[DRAM_BANK_Q], DRAM_BASE, g_query_tiles, sizeof(g_query_tiles));

    /* aux: row 0 = the sinks (tile 0), then the relative queries; rows 1..31 noise */
    for (uint32_t i = 0; i < TILE_DIM * AUX_TILES * TILE_DIM; i++)
        aux[i] = bf(ft_tt_attention_random());
    for (uint32_t i = 0; i < TILE_DIM; i++)
        aux[i] = i < Q_HEADS ? g_sink[i] : 7.0f;
    for (uint32_t i = 0; i < Q_HEADS * REL; i++)
        aux[TILE_DIM + i] = g_rel[i];
    to_tiles(aux, TILE_DIM, AUX_TILES * TILE_DIM, g_aux_tiles);
    if (rc == FT_TT_OK)
        rc = device_write(&session->noc, g_dram[DRAM_BANK_Q], DRAM_AUX_BASE, g_aux_tiles, sizeof(g_aux_tiles));

    ft_tt_op_ikattn_build_table(g_rel_bias, p->rel_rows, p->window, p->d_at_row0, TABLE_ROWS, g_table);
    if (rc == FT_TT_OK)
        rc = device_write(&session->noc, g_dram[DRAM_BANK_CONST],
                          DRAM_CONST_BASE + FT_TT_OP_ATTENTION_CONST_TILES * TILE_BYTES, g_table,
                          sizeof(g_table));
    if (rc == FT_TT_OK) {
        build_kv_region(g_keys, padded, g_region_tiles);
        rc = device_write(&session->noc, g_dram[DRAM_BANK_K], DRAM_BASE, g_region_tiles, region_bytes);
    }
    if (rc == FT_TT_OK) {
        build_kv_region(g_values, padded, g_region_tiles);
        rc = device_write(&session->noc, g_dram[DRAM_BANK_V], DRAM_BASE, g_region_tiles, region_bytes);
    }
    memset(g_output_tiles, POISON_BYTE, sizeof(g_output_tiles));
    if (rc == FT_TT_OK)
        rc = device_write(&session->noc, g_dram[DRAM_BANK_OUT], DRAM_BASE, g_output_tiles,
                          sizeof(g_output_tiles));
    return rc;
}

static double g_worst_max_abs;

/** Upload, run, score; and the two controls on the same output. */
static void run_and_score(const ft_tt_hardware_session *session, const char *label, problem p,
                          uint64_t seed, float dead, float outlier, float sink_level)
{
    const uint32_t first_tile = TEST_GROUP * GROUP * DIM_TILES;
    size_t disturbed = 0;
    double pcc, max_abs, no_bias, no_sink;
    char text[200];
    int rc = upload(session, &p, seed, dead, outlier, sink_level);

    if (rc == FT_TT_OK)
        rc = run_one(session, &p);
    snprintf(text, sizeof text, "%s: runs", label);
    ft_tt_test_check_fmt(text, rc == FT_TT_OK, "rc=%d", rc);
    if (rc != FT_TT_OK)
        return;
    rc = device_read(&session->noc, g_dram[DRAM_BANK_OUT], DRAM_BASE, g_output_tiles, sizeof(g_output_tiles));
    if (rc != FT_TT_OK) {
        ft_tt_test_check_fmt("the output reads back", false, "rc=%d", rc);
        return;
    }
    for (size_t t = 0; t < Q_HEADS * DIM_TILES; t++) {
        const unsigned char *bytes = (const unsigned char *)(g_output_tiles + t * TILE_ELEMENTS);

        if (t >= first_tile && t < first_tile + GROUP * DIM_TILES)
            continue;
        for (size_t b = 0; b < TILE_BYTES; b++)
            disturbed += bytes[b] != POISON_BYTE;
    }
    snprintf(text, sizeof text, "%s: the other groups' tiles are byte-untouched", label);
    ft_tt_test_check_fmt(text, disturbed == 0u, "%zu bytes disturbed", disturbed);
    for (uint32_t h = 0; h < GROUP; h++)
        row_from_tiles(g_output_tiles, first_tile + h * DIM_TILES, DIM_TILES,
                       ft_tt_op_memory_position_row(p.pos), g_actual + h * HEAD_DIM);

    reference(&p, g_expected);
    pcc = ft_tt_attention_pcc(g_expected, g_actual, GROUP * HEAD_DIM);
    max_abs = ft_tt_attention_max_abs(g_expected, g_actual, GROUP * HEAD_DIM);
    if (max_abs > g_worst_max_abs)
        g_worst_max_abs = max_abs;
    snprintf(text, sizeof text, "%s: PCC >= 0.999 vs the CPU fp64 reference", label);
    ft_tt_test_check_fmt(text, pcc >= 0.999, "pcc %.9f max-abs %.6f", pcc, max_abs);
    snprintf(text, sizeof text, "%s: max-abs < 0.03", label);
    ft_tt_test_check_fmt(text, max_abs < 0.03, "max-abs %.6f", max_abs);
    snprintf(text, sizeof text, "%s: no non-finite output", label);
    ft_tt_test_check_fmt(text, ft_tt_attention_non_finite(g_actual, GROUP * HEAD_DIM) == 0u, "%zu",
                         ft_tt_attention_non_finite(g_actual, GROUP * HEAD_DIM));

    /* The controls: the gate must be able to fail. Dropping the bias or the sink from the
     * reference has to move it far more than the card's own error. */
    p.bias = false;
    reference(&p, g_control);
    no_bias = ft_tt_attention_max_abs(g_control, g_actual, GROUP * HEAD_DIM);
    p.bias = true;
    p.sink = false;
    reference(&p, g_control);
    no_sink = ft_tt_attention_max_abs(g_control, g_actual, GROUP * HEAD_DIM);
    snprintf(text, sizeof text, "%s: control, the reference without the bias disagrees (>= 5x)", label);
    ft_tt_test_check_fmt(text, no_bias >= 5.0 * max_abs && no_bias > 0.02, "max-abs %.6f vs %.6f", no_bias,
                         max_abs);
    snprintf(text, sizeof text, "%s: control, the reference without the sink disagrees (>= 5x)", label);
    ft_tt_test_check_fmt(text, no_sink >= 5.0 * max_abs && no_sink > 0.02, "max-abs %.6f vs %.6f", no_sink,
                         max_abs);
    printf("      %-44s pcc %.9f max-abs %.6f (no bias %.4f, no sink %.4f)\n", label, pcc, max_abs,
           no_bias, no_sink);
}

static problem shape(uint32_t kv, uint32_t window, uint32_t rel_rows)
{
    problem p;

    p.kv = kv;
    p.pos = kv - 1u;
    p.window = window;
    p.rel_rows = rel_rows;
    p.d_at_row0 = (int64_t)MAX_KV;
    p.bias = true;
    p.sink = true;
    return p;
}

static void stage_timing(const ft_tt_hardware_session *session)
{
    static const uint32_t lengths[] = { 64u, 1024u, 2048u, 4096u };

    ft_tt_test_step("timing — ms per descriptor (one group, one core)");
    for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++) {
        problem p = shape(lengths[i], 0u, 1024u);
        double t0, ms;
        int rc = upload(session, &p, 77u + i, 0.0f, 0.0f, 0.0f);

        for (unsigned w = 0; rc == FT_TT_OK && w < 2u; w++)
            rc = run_one(session, &p);
        t0 = now_milliseconds();
        for (unsigned r = 0; rc == FT_TT_OK && r < 20u; r++)
            rc = run_one(session, &p);
        ms = (now_milliseconds() - t0) / 20.0;
        ft_tt_test_check_fmt("timing runs", rc == FT_TT_OK, "rc=%d", rc);
        printf("      PRICE kv=%u: %.4f ms a descriptor (host wall, enqueue + wait), block_tiles %u\n",
               lengths[i], ms, g_block_tiles);
    }
}

int main(int argc, char **argv)
{
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    uint16_t x = 0, y = 0;
    uint32_t tensix_index = 0, unstopped = 0u;
    int rc;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <ikattn-program-dir>\n", argv[0]);
        return 2;
    }
    if (getenv(BLOCK_TILES_ENVIRONMENT)) {
        const unsigned long v = strtoul(getenv(BLOCK_TILES_ENVIRONMENT), NULL, 0);

        if (v == 0u || v > 64u)
            return 2;
        g_block_tiles = (uint32_t)v;
    }
    ft_tt_test_step("ikattn — biased, sinked flash decode ON THE CARD, block_tiles=%u", g_block_tiles);
    rc = ft_tt_kv_cache_layout_init(1u, HEAD_DIM, MAX_KV, TILE_BYTES, &g_cache);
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
        ft_tt_test_check_fmt("the ikattn program loads", false, "rc=%d", rc);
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
    ft_tt_test_check_fmt("the ikattn triad goes resident", rc == FT_TT_OK, "rc=%d", rc);
    if (rc != FT_TT_OK)
        goto release_program;

    ft_tt_test_step("shapes, each against the CPU reference (bias, sink, window, stale cache)");
    run_and_score(&session, "kv=256, global (bias to 1024)", shape(256u, 0u, 1024u), 11u, 0.0f, 0.0f, 4.0f);
    run_and_score(&session, "kv=1000, a partial last tile", shape(1000u, 0u, 1024u), 12u, 0.0f, 0.0f, 8.0f);
    run_and_score(&session, "kv=33, stale cache past the end", shape(33u, 0u, 1024u), 13u, 50.0f, 0.0f, 3.0f);
    run_and_score(&session, "kv=1, one position, the sink", shape(1u, 0u, 1024u), 14u, 0.0f, 0.0f, 1.0f);
    run_and_score(&session, "kv=2000, sliding window 1024", shape(2000u, 1024u, 1024u), 15u, 0.0f, 0.0f, 8.0f);
    run_and_score(&session, "kv=1500, global, bias past 1024 is 0", shape(1500u, 0u, 1024u), 16u, 0.0f, 0.0f, 8.0f);
    run_and_score(&session, "kv=700, a late outlier key", shape(700u, 0u, 1024u), 17u, 0.0f, 3.0f, 8.0f);
    printf("      worst max-abs %.6f\n", g_worst_max_abs);
    stage_timing(&session);

    rc = ft_tt_watchdog_shutdown(&session.noc, &g_group, RUN_TIMEOUT_MS, &unstopped);
    ft_tt_test_check_fmt("every processor retires by ASKING, and none is parked",
                         rc == FT_TT_OK && unstopped == 0u, "rc=%d unstopped=0x%X", rc, unstopped);
release_program:
    ft_tt_program_directory_release(&g_program);
release:
    ft_tt_firmware_set_release(&firmware);
    ft_tt_hardware_session_close(&session);
    return ft_tt_test_finish();
}
