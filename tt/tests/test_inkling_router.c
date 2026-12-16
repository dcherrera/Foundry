/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_inkling_router.c
 * @brief Inkling-2-Mini on p150, plan 1.5 on the card: the MoE ROUTER program (`rtriad_router`) in
 *   SIGMOID mode (flag word bit 31): sigmoid(l) + fp32 bias top-8 of 128, lowest index on a tie,
 *   w = s / max(sum s, 1e-20) x 8 in rank order, T2 folded into the weight, T13 published in the
 *   slot (kernels/ft_moe_route.h SIGMOID MODE, resident_matmul_moe_protocol.h SIGMOID ROUTING).
 *
 * Router: Inkling's shape, B = [2304 x 128] bf16 (random, bf16-exact), N-major, Kt 72, Nt 4, no shared
 * expert, the side block (fp32 bias[128], T2[128], T13[128]) right after the B tiles. A row 0 activation
 * (bf16-exact, rms-scaled), rows 1-31 zero.
 *
 * Gates (the routing FUNCTION, card vs the host running the same header on the card's own logits):
 *   - 3 rounds: the 96 B slot (8 indices, 8 folded weights, 8 T13) and the scale strip's row 0
 *     BIT-IDENTICAL to the host; rows 1-31 of the strip untouched; logits vs a double reference
 *     (sanity) and the card's set == the reference's top-8 of sigmoid + bias;
 *   - planted ties: columns 5 and 9 bit-equal with equal biases, both selected, 5 before 9;
 *   - the bias decides: bias +1 on experts 100..107 selects exactly them;
 *   - ROWS mode in sigmoid mode (128 rows): the union list and every scale tile == the host;
 *   - the same router in SOFTMAX mode (flag off) == the host's softmax route (the Qwen path).
 * Reds (each must DIFFER from the green slot and EQUAL the host's red): tie_flip, bias_off, unnorm,
 *   rank_permute; T2 fold: the folded weights differ from the unfolded ones.
 *
 * Usage (run_inkling_router.sh builds the program):
 *   FT_TT_FIRMWARE_DIR=<prog>/rtriad_router FT_TT_TENSIX_INDEX=76 ./build-inkmoe/test_inkling_router <prog>/rtriad_router
 *
 * @status New 2026-12-16 (Inkling p150 plan 1.5).
 * @issues None
 * @todo None
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../kernels/ft_moe_route.h"
#include "../kernels/resident_matmul_moe_protocol.h"
#include "../kernels/resident_matmul_multicast_protocol.h"
#include "ft_tt_group.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_op_dispatch.h"
#include "ft_tt_op_l1_layout.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_queue.h"
#include "ft_tt_test_report.h"
#include "ft_tt_tilize.h"
#include "ft_tt_watchdog.h"

#define HIDDEN 2304u
#define EXPERTS 128u
#define KT (HIDDEN / 32u)
#define NT (EXPERTS / 32u)
#define TOPK 8u
#define EXPERT_TILES 36u /* the SwiGLU output strip of one expert: 1152 / 32 */
#define ROWS_EXPERT_TILES 16u /* rows mode's limit (FT_TT_MOE_EXPERT_TILES_MAX) */
#define SCALE_TILES (TOPK * EXPERT_TILES)
#define SLOT_WORDS (FT_TT_MOE_SLOT_T13_0 + TOPK)
#define DEPTH 24u
#define BF16_TILE 2048u
#define FP32_TILE 4096u
#define SIDE_BYTES (3u * EXPERTS * 4u)
#define ROUTE_SCALE 0x41000000u /* 8.0f */

#define BANK_A 0u
#define BANK_B 1u
#define BANK_C 2u
#define BANK_SLOT 3u
#define BANK_SCALE 4u
#define DRAM_BASE 0x00200000u

#define CB_IN0 0u
#define CB_IN1 1u
#define CB_OUT 16u
#define CB_SCRATCH 31u
#define QUEUE_CAPACITY 64u
#define TIMEOUT_MS 20000u
#define SPIN_LIMIT 400000000u
#define TRIAD_MASK                                                                    \
    ((1u << FT_TT_PROC_DM0) | (1u << FT_TT_PROC_DM1) | (1u << FT_TT_PROC_MATH0) |     \
     (1u << FT_TT_PROC_MATH1) | (1u << FT_TT_PROC_MATH2))

#define ROWS_BANDS 4u
#define ROWS_MAX (ROWS_BANDS * 32u)
#define ROUTED_TILES (ROWS_BANDS * FT_TT_MOE_SCALE_LIST_TILES)
#define POISON16 0x5A5Au

typedef struct {
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    ft_tt_noc_coord dram[8];
    uint32_t index;
    ft_tt_launch_core_placement placement[1];
    ft_tt_queue queue[1];
    ft_tt_core_group group;
    ft_tt_program_directory router;
    ft_tt_launch_config config;
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    uint32_t scratch;
    float *w;           /* [HIDDEN x EXPERTS] row-major K x N, bf16-exact */
    uint16_t *b_tiles;  /* N-major bf16 tiles, then the side block */
    uint16_t *a_tiles;
    uint32_t side[3u * EXPERTS]; /* bias, T2, T13 (fp32 bits) */
    float x[HIDDEN];
    unsigned char logits_tiles[NT * FP32_TILE];
    unsigned char scale[SCALE_TILES * BF16_TILE];
    uint32_t slot[SLOT_WORDS];
    float *x_rows;
    unsigned char *logits_rows;
    unsigned char *scale_rows;
    uint32_t list[FT_TT_MOE_SLOT_COPY_BYTES / 4u];
} router_test;

static uint32_t g_random = 7u;

static float uniform(void)
{
    g_random = g_random * 1664525u + 1013904223u;
    return (float)(g_random >> 8) / (float)(1u << 24);
}

static uint32_t bits_of(float f)
{
    uint32_t u;

    memcpy(&u, &f, 4);
    return u;
}

static float float_of(uint32_t u)
{
    float f;

    memcpy(&f, &u, 4);
    return f;
}

static float bf16_exact(float f)
{
    return float_of(ftmr_bf16(bits_of(f)) << 16);
}

static int dram_io(router_test *t, uint32_t bank, uint32_t address, void *bytes, size_t count, bool write)
{
    for (size_t offset = 0; offset < count;) {
        size_t chunk = count - offset > 0x10000u ? 0x10000u : count - offset;
        int rc = write ? t->session.noc.write(t->session.noc.user, (uint16_t)t->dram[bank].x, (uint16_t)t->dram[bank].y,
                                              (uint64_t)address + offset, (unsigned char *)bytes + offset, chunk)
                       : t->session.noc.read(t->session.noc.user, (uint16_t)t->dram[bank].x, (uint16_t)t->dram[bank].y,
                                             (uint64_t)address + offset, (unsigned char *)bytes + offset, chunk);
        if (rc != FT_TT_OK)
            return rc;
        offset += chunk;
    }
    return FT_TT_OK;
}

/** A random router (std ~ 1 / sqrt(HIDDEN), so logits ~ N(0, 1)) and side block: bias ~ U(-0.05, 0.05)
 *  (Inkling's are this size), T2 / T13 ~ 1e-4 x U(0.4, 3) (the release's range, scale census). */
static void make_router(router_test *t)
{
    g_random = 0x1A000000u;
    for (size_t i = 0; i < (size_t)HIDDEN * EXPERTS; i++)
        t->w[i] = bf16_exact((uniform() + uniform() + uniform() - 1.5f) * (2.0f / sqrtf((float)HIDDEN)));
    for (uint32_t e = 0; e < EXPERTS; e++) {
        t->side[e] = bits_of((uniform() - 0.5f) * 0.1f);
        t->side[EXPERTS + e] = bits_of(1e-4f * (0.4f + 2.6f * uniform()));
        t->side[2u * EXPERTS + e] = bits_of(1e-4f * (0.4f + 2.6f * uniform()));
    }
}

/** W -> N-major bf16 tiles, then the side block, into bank B. */
static int upload_router(router_test *t)
{
    uint16_t *row_major = malloc((size_t)HIDDEN * EXPERTS * 2u);
    uint16_t *k_major = malloc((size_t)HIDDEN * EXPERTS * 2u);
    int rc = FT_TT_ENOMEM;

    if (row_major && k_major) {
        for (size_t i = 0; i < (size_t)HIDDEN * EXPERTS; i++)
            row_major[i] = (uint16_t)(bits_of(t->w[i]) >> 16);
        rc = ft_tt_tilize_matrix(row_major, 2u, HIDDEN, EXPERTS, k_major);
        for (uint32_t kt = 0; rc == FT_TT_OK && kt < KT; kt++)
            for (uint32_t nt = 0; nt < NT; nt++)
                memcpy(t->b_tiles + ((size_t)nt * KT + kt) * 1024u, k_major + ((size_t)kt * NT + nt) * 1024u,
                       BF16_TILE);
        memcpy((unsigned char *)t->b_tiles + ftmoe_route_side_offset(KT, NT), t->side, SIDE_BYTES);
        if (rc == FT_TT_OK)
            rc = dram_io(t, BANK_B, DRAM_BASE, t->b_tiles, ftmoe_route_side_offset(KT, NT) + SIDE_BYTES, true);
    }
    free(row_major);
    free(k_major);
    return rc;
}

static void fill_row(float *x, uint32_t seed)
{
    double ss = 0.0;

    g_random = seed;
    for (uint32_t k = 0; k < HIDDEN; k++) {
        x[k] = (uniform() + uniform() + uniform() - 1.5f) * 2.0f;
        ss += (double)x[k] * x[k];
    }
    for (uint32_t k = 0; k < HIDDEN; k++)
        x[k] = bf16_exact(x[k] / (float)sqrt(ss / HIDDEN));
}

static int upload_activation(router_test *t, uint32_t seed)
{
    static uint16_t row_major[32u * HIDDEN];

    fill_row(t->x, seed);
    memset(row_major, 0, sizeof(row_major));
    for (uint32_t k = 0; k < HIDDEN; k++)
        row_major[k] = (uint16_t)(bits_of(t->x[k]) >> 16);
    if (ft_tt_tilize_matrix(row_major, 2u, 32u, HIDDEN, t->a_tiles) != FT_TT_OK)
        return FT_TT_ERROR;
    return dram_io(t, BANK_A, DRAM_BASE, t->a_tiles, (size_t)KT * BF16_TILE, true);
}

static int upload_rows(router_test *t, uint32_t seed)
{
    uint16_t *row_major = calloc((size_t)ROWS_MAX * HIDDEN, 2u);
    int rc = FT_TT_OK;

    if (!row_major)
        return FT_TT_ENOMEM;
    for (uint32_t r = 0; r < ROWS_MAX; r++) {
        float *x = t->x_rows + (size_t)r * HIDDEN;

        fill_row(x, seed + r);
        for (uint32_t k = 0; k < HIDDEN; k++)
            row_major[(size_t)r * HIDDEN + k] = (uint16_t)(bits_of(x[k]) >> 16);
    }
    for (uint32_t b = 0; b < ROWS_BANDS && rc == FT_TT_OK; b++)
        rc = ft_tt_tilize_matrix(row_major + (size_t)b * 32u * HIDDEN, 2u, 32u, HIDDEN,
                                 t->a_tiles + (size_t)b * KT * 1024u);
    free(row_major);
    return rc == FT_TT_OK ? dram_io(t, BANK_A, DRAM_BASE, t->a_tiles, (size_t)ROWS_BANDS * KT * BF16_TILE, true) : rc;
}

static int place_cbs(router_test *t)
{
    ft_tt_op_cb_request requests[4] = {
        { CB_IN0, BF16_TILE, DEPTH * 2u },
        { CB_IN1, BF16_TILE, DEPTH * 2u },
        { CB_OUT, FP32_TILE, 2u },
        { CB_SCRATCH, FT_TT_MOE_ROUTER_SCRATCH_BYTES, 1u },
    };
    ft_tt_launch_cb_entry placed[4];
    int rc = ft_tt_op_cb_place(requests, 4u, placed, t->cb_buffer, sizeof(t->cb_buffer), &t->config.local_cb_mask);

    t->scratch = placed[3].address;
    t->config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    t->config.brisc_noc_id = 0u;
    return rc;
}

/** One router descriptor: `sigmoid` selects the mode, `red` the writer's red bits, ROWS mode over
 *  `bands` tile rows when `rows`. Reads back logits, slot (or list) and strip. */
static int run_router(router_test *t, bool sigmoid, uint32_t red, uint32_t bands, bool rows, uint64_t *microseconds)
{
    static const unsigned processors[5] = { FT_TT_PROC_DM0, FT_TT_PROC_DM1, FT_TT_PROC_MATH0, FT_TT_PROC_MATH1,
                                            FT_TT_PROC_MATH2 };
    const ft_tt_launch_core_placement *core = &t->placement[0];
    uint32_t args[5][32];
    ft_tt_op_args blocks[5];
    uint32_t words[FT_TT_QUEUE_MATMUL_WORDS], address = 0u, completed = 0u;
    ft_tt_queue_descriptor descriptor;
    struct timespec t0, t1;
    int rc;

    memset(args, 0, sizeof(args));
    memset(t->scale, 0, sizeof(t->scale));
    memset(t->slot, 0xA5, sizeof(t->slot));
    rc = ft_tt_op_program_load(&t->session.noc, core->x, core->y, &t->router.program, NULL, &t->config);
    if (rc == FT_TT_OK)
        rc = place_cbs(t);
    if (rc == FT_TT_OK)
        rc = ft_tt_queue_init(&t->session.noc, core->x, core->y, FT_TT_OP_QUEUE_BASE, QUEUE_CAPACITY,
                              ft_tt_queue_make_nonce(), &t->queue[0]);
    for (unsigned p = 0; p < 5u && rc == FT_TT_OK; p++) {
        ft_tt_queue_kernel_binding binding;

        rc = ft_tt_group_kernel_binding(&t->group, 0u, processors[p], FT_TT_PROC_DM1, SPIN_LIMIT, SPIN_LIMIT,
                                        &binding);
        if (rc == FT_TT_OK)
            rc = ft_tt_queue_kernel_args(&t->queue[0], &binding, args[p]);
        blocks[p].processor = processors[p];
        blocks[p].values = args[p];
        blocks[p].count = p == 0u ? kArgCoopCount : (p == 1u ? kArgRouteCount : FT_TT_QUEUE_KERNEL_ARG_COUNT);
    }
    args[0][kArgCoopRole] = FT_TT_RESIDENT_COOP_ROLE_SOLO;
    args[1][kArgRouteLogits] = EXPERTS;
    args[1][kArgRouteShexpColumn] = 0xFFFFFFFFu;
    args[1][kArgRouteK] = TOPK;
    args[1][kArgRouteSlotX] = t->dram[BANK_SLOT].x;
    args[1][kArgRouteSlotY] = t->dram[BANK_SLOT].y;
    args[1][kArgRouteSlotAddress] = DRAM_BASE;
    args[1][kArgRouteScaleX] = t->dram[BANK_SCALE].x;
    args[1][kArgRouteScaleY] = t->dram[BANK_SCALE].y;
    args[1][kArgRouteScaleAddress] = DRAM_BASE;
    args[1][kArgRouteExpertTiles] = rows ? ROWS_EXPERT_TILES : EXPERT_TILES;
    args[1][kArgRouteShexpTiles] = 0u;
    args[1][kArgRouteScratch] = t->scratch;
    args[1][kArgRouteRed] = red;
    args[1][kArgRouteScale] = ROUTE_SCALE;
    if (rc == FT_TT_OK && !rows)
        rc = dram_io(t, BANK_SCALE, DRAM_BASE, t->scale, sizeof(t->scale), true);
    if (rc == FT_TT_OK && !rows)
        rc = dram_io(t, BANK_SLOT, DRAM_BASE, t->slot, sizeof(t->slot), true);
    if (rc == FT_TT_OK && rows) {
        memset(t->scale_rows, 0x5A, (size_t)ROUTED_TILES * BF16_TILE);
        memset(t->list, 0xA5, sizeof(t->list));
        rc = dram_io(t, BANK_SCALE, DRAM_BASE, t->scale_rows, (size_t)ROUTED_TILES * BF16_TILE, true);
        if (rc == FT_TT_OK)
            rc = dram_io(t, BANK_SLOT, DRAM_BASE, t->list, sizeof(t->list), true);
    }
    if (rc == FT_TT_OK)
        rc = ft_tt_op_stage(&t->session.noc, core->x, core->y, &t->config, t->cb_buffer, sizeof(t->cb_buffer),
                            blocks, 5u);
    if (rc == FT_TT_OK)
        rc = ft_tt_launch_send_go(&t->session.noc, core->x, core->y);
    if (rc != FT_TT_OK)
        return rc;

    memset(words, 0, sizeof(words));
    words[FT_TT_QUEUE_MATMUL_TILE_ROWS] = bands;
    words[FT_TT_QUEUE_MATMUL_TILE_INNER] = KT;
    words[FT_TT_QUEUE_MATMUL_TILE_COLS] = NT;
    words[FT_TT_QUEUE_MATMUL_A_X] = t->dram[BANK_A].x;
    words[FT_TT_QUEUE_MATMUL_A_Y] = t->dram[BANK_A].y;
    words[FT_TT_QUEUE_MATMUL_A_BASE] = DRAM_BASE;
    words[FT_TT_QUEUE_MATMUL_B_X] = t->dram[BANK_B].x;
    words[FT_TT_QUEUE_MATMUL_B_Y] = t->dram[BANK_B].y;
    words[FT_TT_QUEUE_MATMUL_B_BASE] = DRAM_BASE;
    words[FT_TT_QUEUE_MATMUL_C_X] = t->dram[BANK_C].x;
    words[FT_TT_QUEUE_MATMUL_C_Y] = t->dram[BANK_C].y;
    words[FT_TT_QUEUE_MATMUL_C_BASE] = DRAM_BASE;
    words[FT_TT_QUEUE_MATMUL_DEPTH] = DEPTH;
    words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] = 1u | (1u << 8) | (rows ? FT_TT_MOE_FLAG_ROUTE_ROWS : 0u) |
                                          (sigmoid ? FT_TT_MOE_FLAG_ROUTE_SIGMOID : 0u);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rc = ft_tt_queue_write_matmul_parameters(&t->session.noc, &t->queue[0], 0u, words, &address);
    memset(&descriptor, 0, sizeof(descriptor));
    descriptor.opcode = FT_TT_QUEUE_OP_MATMUL;
    descriptor.a0 = address;
    if (rc == FT_TT_OK)
        rc = ft_tt_queue_enqueue(&t->session.noc, &t->queue[0], &descriptor, 1u);
    if (rc == FT_TT_OK)
        rc = ft_tt_queue_wait_completed(&t->session.noc, &t->queue[0], 1u, TIMEOUT_MS, &completed);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    *microseconds = (uint64_t)((t1.tv_sec - t0.tv_sec) * 1000000 + (t1.tv_nsec - t0.tv_nsec) / 1000);
    ft_tt_test_check_fmt("router descriptor completes", rc == FT_TT_OK, "rc=%d completed=%u", rc, completed);
    {
        ft_tt_core_group solo = t->group;
        uint32_t unstopped = 0u;
        int stop = ft_tt_watchdog_shutdown(&t->session.noc, &solo, TIMEOUT_MS, &unstopped);

        ft_tt_test_check_fmt("the triad retires when asked", stop == FT_TT_OK && unstopped == 0u, "rc=%d unstopped=%u",
                             stop, unstopped);
    }
    if (rows) {
        if (rc == FT_TT_OK)
            rc = dram_io(t, BANK_C, DRAM_BASE, t->logits_rows, (size_t)bands * NT * FP32_TILE, false);
        if (rc == FT_TT_OK)
            rc = dram_io(t, BANK_SLOT, DRAM_BASE, t->list, sizeof(t->list), false);
        if (rc == FT_TT_OK)
            rc = dram_io(t, BANK_SCALE, DRAM_BASE, t->scale_rows, (size_t)ROUTED_TILES * BF16_TILE, false);
        return rc;
    }
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_C, DRAM_BASE, t->logits_tiles, sizeof(t->logits_tiles), false);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_SLOT, DRAM_BASE, t->slot, sizeof(t->slot), false);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_SCALE, DRAM_BASE, t->scale, sizeof(t->scale), false);
    return rc;
}

static uint32_t card_logit(const router_test *t, uint32_t c)
{
    uint32_t bits;
    const uint32_t j = c % 32u;

    memcpy(&bits, t->logits_tiles + (c / 32u) * FP32_TILE + (j < 16u ? j * 4u : 1024u + (j - 16u) * 4u), 4);
    return bits;
}

static uint32_t card_logit_row(const router_test *t, uint32_t r, uint32_t c)
{
    const uint32_t j = r % 32u, col = c % 32u;
    const size_t tile = (size_t)(r / 32u) * NT + c / 32u;
    const size_t at = (j / 16u) * 2048u + (j % 16u) * 64u + (col / 16u) * 1024u + (col % 16u) * 4u;
    uint32_t bits;

    memcpy(&bits, t->logits_rows + tile * FP32_TILE + at, 4);
    return bits;
}

/** The host's routing over logits `logit(c)`: the writer's sequence, from the same header. */
static void host_rank(const router_test *t, bool sigmoid, uint32_t red, const uint32_t *logits, uint32_t *index,
                      uint32_t *weight, uint32_t *count)
{
    ftmr_top top;

    ftmr_init(&top, TOPK);
    for (uint32_t c = 0; c < EXPERTS; c++) {
        if (sigmoid)
            ftmr_sigmoid_offer(&top, c, logits[c], t->side[c], red);
        else
            ftmr_offer(&top, c, logits[c], red);
    }
    if (!sigmoid) {
        ftmr_weights(&top, red, index, weight);
    } else {
        ftmr_sigmoid_weights(&top, red, ROUTE_SCALE, index, weight);
        for (uint32_t r = 0; r < top.count; r++)
            weight[r] = ft_det_mul(weight[r], t->side[EXPERTS + index[r]]);
    }
    *count = top.count;
}

/** The expected decode slot (96 B in sigmoid mode, 64 B else; the rest still the 0xA5 poison). */
static void host_slot(const router_test *t, bool sigmoid, uint32_t red, uint32_t slot[SLOT_WORDS])
{
    uint32_t logits[EXPERTS], index[TOPK], weight[TOPK], count;

    for (uint32_t c = 0; c < EXPERTS; c++)
        logits[c] = card_logit(t, c);
    host_rank(t, sigmoid, red, logits, index, weight, &count);
    memset(slot, 0xA5, SLOT_WORDS * sizeof(uint32_t));
    for (uint32_t r = 0; r < (sigmoid ? SLOT_WORDS : 16u); r++)
        slot[r] = 0u;
    for (uint32_t r = 0; r < count; r++) {
        slot[r] = index[r];
        slot[FT_TT_MOE_SLOT_WEIGHT0 + r] = weight[r];
        if (sigmoid)
            slot[FT_TT_MOE_SLOT_T13_0 + r] = t->side[2u * EXPERTS + index[r]];
    }
}

/** Row 0 of every scale tile == bf16(weight of its rank), rows 1-31 still zero. */
static size_t strip_mismatches(const router_test *t, const uint32_t slot[SLOT_WORDS])
{
    size_t bad = 0u;

    for (uint32_t tile = 0; tile < SCALE_TILES; tile++) {
        const uint16_t *v = (const uint16_t *)(t->scale + (size_t)tile * BF16_TILE);
        const uint32_t want = ftmr_bf16(slot[FT_TT_MOE_SLOT_WEIGHT0 + tile / EXPERT_TILES]);

        for (uint32_t i = 0; i < 1024u; i++) {
            const uint32_t face = i / 256u, within = i % 256u;

            bad += (within < 16u && face < 2u) ? v[i] != want : v[i] != 0u;
        }
    }
    return bad;
}

/** The double reference's top-8 of sigmoid(l) + bias over the true logits, with every key. */
static void reference_top(const router_test *t, int top[TOPK], double key[EXPERTS], double *dmax)
{
    *dmax = 0.0;
    for (uint32_t c = 0; c < EXPERTS; c++) {
        double l = 0.0, d;

        for (uint32_t k = 0; k < HIDDEN; k++)
            l += (double)t->x[k] * t->w[(size_t)k * EXPERTS + c];
        d = fabs((double)float_of(card_logit(t, c)) - l);
        *dmax = d > *dmax ? d : *dmax;
        key[c] = 1.0 / (1.0 + exp(-l)) + float_of(t->side[c]);
    }
    for (uint32_t r = 0; r < TOPK; r++) {
        int at = -1;

        for (uint32_t c = 0; c < EXPERTS; c++) {
            int taken = 0;

            for (uint32_t q = 0; q < r; q++)
                taken |= top[q] == (int)c;
            if (!taken && (at < 0 || key[c] > key[at]))
                at = (int)c;
        }
        top[r] = at;
    }
}

static void stage_rounds(router_test *t)
{
    uint64_t us = 0, total = 0, total_softmax = 0;

    for (uint32_t round = 0; round < 3u; round++) {
        uint32_t want[SLOT_WORDS];
        int ref[TOPK], missing = 0, near_tie = 1;
        double dmax, key[EXPERTS], worst_gap = 0.0;

        ft_tt_test_step("round %u (sigmoid mode)", round);
        if (upload_activation(t, 0x5E000000u + round) != FT_TT_OK || run_router(t, true, 0u, 1u, false, &us) != FT_TT_OK)
            return;
        total += us;
        reference_top(t, ref, key, &dmax);
        /* A SANITY check, not the gate (the gate is bit-identity to the host above): the card's fp32
         * logits are off the double ones by up to dmax, and sigmoid' <= 1/4, so a swap is allowed only
         * between experts whose double keys are within dmax / 2. */
        for (uint32_t r = 0; r < TOPK; r++) {
            int found = 0;

            for (uint32_t q = 0; q < TOPK; q++)
                found |= t->slot[q] == (uint32_t)ref[r];
            if (found)
                continue;
            missing++;
            for (uint32_t q = 0; q < TOPK; q++) {
                int in_ref = 0;

                for (uint32_t s = 0; s < TOPK; s++)
                    in_ref |= ref[s] == (int)t->slot[q];
                if (!in_ref) {
                    const double gap = fabs(key[ref[r]] - key[t->slot[q]]);

                    worst_gap = gap > worst_gap ? gap : worst_gap;
                    near_tie &= gap <= 0.5 * dmax;
                }
            }
        }
        ft_tt_test_check_fmt("logits: card fp32 vs the double reference (sanity < 1e-2)", dmax < 1e-2, "max |d| %.3g",
                             dmax);
        ft_tt_test_check_fmt("the card's top-8 SET == the double reference's, up to swaps inside the logit error",
                             missing == 0 || near_tie, "%d swapped, worst key gap %.3g (bound %.3g)", missing,
                             worst_gap, 0.5 * dmax);
        host_slot(t, true, 0u, want);
        ft_tt_test_check_fmt("GATE: slot (8 indices, 8 weights x T2, 8 T13) BIT-IDENTICAL to ft_moe_route.h on the "
                             "card's logits", memcmp(want, t->slot, sizeof(want)) == 0, "w0 card %08x host %08x",
                             t->slot[8], want[8]);
        ft_tt_test_check_fmt("GATE: scale strip row 0 == bf16(w x T2) of its rank, rows 1-31 untouched",
                             strip_mismatches(t, want) == 0u, "%zu values wrong", strip_mismatches(t, want));
        {
            double sum = 0.0;

            for (uint32_t r = 0; r < TOPK; r++)
                sum += (double)float_of(t->slot[FT_TT_MOE_SLOT_WEIGHT0 + r]) /
                       (double)float_of(t->side[EXPERTS + t->slot[r]]);
            ft_tt_test_check_fmt("weights / T2 sum to the route scale 8", fabs(sum - 8.0) < 1e-4, "sum %.7f", sum);
        }
        if (run_router(t, false, 0u, 1u, false, &us) != FT_TT_OK)
            return;
        total_softmax += us;
        host_slot(t, false, 0u, want);
        ft_tt_test_check_fmt("SOFTMAX mode (flag off) on the same program: slot BIT-IDENTICAL to the host's softmax "
                             "route", memcmp(want, t->slot, sizeof(want)) == 0, "w0 card %08x host %08x", t->slot[8],
                             want[8]);
    }
    printf("PRICE: router descriptor (Mt=1 Kt=%u Nt=%u + route + %u B slot + %u-tile strip) sigmoid %.1f us, "
           "softmax %.1f us host wall, mean of 3\n",
           KT, NT, SLOT_WORDS * 4u, SCALE_TILES, (double)total / 3.0, (double)total_softmax / 3.0);
}

static void stage_planted(router_test *t)
{
    uint32_t green[SLOT_WORDS], want[SLOT_WORDS];
    const uint32_t saved_bias5 = t->side[5], saved_bias9 = t->side[9];
    uint64_t us;

    ft_tt_test_step("planted tie: columns 5 and 9 equal, equal biases, far above the rest");
    if (upload_activation(t, 0x7E000000u) != FT_TT_OK)
        return;
    for (uint32_t k = 0; k < HIDDEN; k++) {
        t->w[(size_t)k * EXPERTS + 5u] = bf16_exact(t->x[k] * 0.0078125f);
        t->w[(size_t)k * EXPERTS + 9u] = bf16_exact(t->x[k] * 0.0078125f);
    }
    t->side[5] = t->side[9] = bits_of(0.25f);
    if (upload_router(t) != FT_TT_OK || run_router(t, true, 0u, 1u, false, &us) != FT_TT_OK)
        return;
    memcpy(green, t->slot, sizeof(green));
    {
        int at5 = -1, at9 = -1;

        for (int r = 0; r < (int)TOPK; r++) {
            at5 = green[r] == 5u ? r : at5;
            at9 = green[r] == 9u ? r : at9;
        }
        ft_tt_test_check_fmt("tie: logits 5 and 9 bit-equal on the card", card_logit(t, 5u) == card_logit(t, 9u),
                             "%08x %08x", card_logit(t, 5u), card_logit(t, 9u));
        ft_tt_test_check_fmt("tie: both selected, 5 ranked before 9 (lowest index wins)",
                             at5 >= 0 && at9 >= 0 && at5 < at9, "rank of 5 = %d, of 9 = %d", at5, at9);
    }
    host_slot(t, true, 0u, want);
    ft_tt_test_check_fmt("tie round: slot BIT-IDENTICAL to the host", memcmp(want, green, sizeof(want)) == 0, "%s", "-");

    static const struct {
        uint32_t red;
        const char *name;
    } reds[4] = { { FTMR_RED_TIE_FLIP, "moe_tie_flip" },
                  { FTMR_RED_BIAS_OFF, "moe_bias_off" },
                  { FTMR_RED_UNNORM, "moe_weights_unnorm" },
                  { FTMR_RED_RANK_PERMUTE, "moe_rank_permute" } };
    for (uint32_t i = 0; i < 4u; i++) {
        if (run_router(t, true, reds[i].red, 1u, false, &us) != FT_TT_OK)
            return;
        host_slot(t, true, reds[i].red, want);
        ft_tt_test_check_fmt("RED: slot DIFFERS from the green slot", memcmp(t->slot, green, sizeof(green)) != 0, "%s",
                             reds[i].name);
        ft_tt_test_check_fmt("...and equals the host's red (the red is the one intended)",
                             memcmp(want, t->slot, sizeof(want)) == 0 && strip_mismatches(t, want) == 0u, "%s",
                             reds[i].name);
    }
    {
        size_t unfolded_equal = 0u;
        uint32_t index[TOPK], weight[TOPK];
        ftmr_top top;

        ftmr_init(&top, TOPK);
        for (uint32_t c = 0; c < EXPERTS; c++)
            ftmr_sigmoid_offer(&top, c, card_logit(t, c), t->side[c], 0u);
        ftmr_sigmoid_weights(&top, 0u, ROUTE_SCALE, index, weight);
        for (uint32_t r = 0; r < TOPK; r++)
            unfolded_equal += weight[r] == green[FT_TT_MOE_SLOT_WEIGHT0 + r];
        ft_tt_test_check_fmt("RED t2_fold: the unfolded weights DIFFER from the card's (T2 is in the slot)",
                             unfolded_equal == 0u, "%zu of 8 equal", unfolded_equal);
    }
    /* The bias decides: +2 on experts 100..107 outranks every unbiased key (all < 1.05). */
    for (uint32_t e = 100u; e < 108u; e++)
        t->side[e] = bits_of(2.0f);
    if (upload_router(t) != FT_TT_OK || run_router(t, true, 0u, 1u, false, &us) != FT_TT_OK)
        return;
    {
        int exact = 1;

        for (uint32_t r = 0; r < TOPK; r++)
            exact &= t->slot[r] >= 100u && t->slot[r] < 108u;
        host_slot(t, true, 0u, want);
        ft_tt_test_check_fmt("bias +2 on 100..107: exactly those 8 selected, slot == host",
                             exact && memcmp(want, t->slot, sizeof(want)) == 0, "experts %u %u %u ..", t->slot[0],
                             t->slot[1], t->slot[2]);
    }
    if (run_router(t, true, FTMR_RED_BIAS_OFF, 1u, false, &us) != FT_TT_OK)
        return;
    {
        int any_outside = 0;

        for (uint32_t r = 0; r < TOPK; r++)
            any_outside |= t->slot[r] < 100u || t->slot[r] >= 108u;
        ft_tt_test_check_fmt("RED bias_off: the set is NOT 100..107", any_outside, "experts %u %u %u ..", t->slot[0],
                             t->slot[1], t->slot[2]);
    }
    for (uint32_t e = 100u; e < 108u; e++)
        t->side[e] = bits_of(0.0f);
    t->side[5] = saved_bias5;
    t->side[9] = saved_bias9;
}

/** Host rows mode over the card's logits (sigmoid mode, `red`): list + every scale tile. */
static size_t rows_mismatches(const router_test *t, uint32_t red, uint32_t *out_n, size_t *list_bad)
{
    static ftmr_row rows[ROWS_MAX];
    uint32_t bitmap[FTMR_EXPERTS_MAX / 32u] = { 0u }, list[FTMR_EXPERTS_MAX], n, count;
    size_t bad = 0u;

    for (uint32_t r = 0; r < ROWS_MAX; r++) {
        uint32_t logits[EXPERTS];

        for (uint32_t c = 0; c < EXPERTS; c++)
            logits[c] = card_logit_row(t, r, c);
        host_rank(t, true, red, logits, rows[r].index, rows[r].weight, &count);
        ftmr_union_add(bitmap, &rows[r], TOPK);
    }
    n = ftmr_union_list(bitmap, EXPERTS, list);
    *out_n = n;
    *list_bad = t->list[FT_TT_MOE_LIST_COUNT_ENTRY] != n;
    for (uint32_t s = 0; s < n; s++)
        *list_bad += t->list[s] != list[s];
    for (uint32_t b = 0; b < ROWS_BANDS; b++)
        for (uint32_t s = 0; s < EXPERTS; s++)
            for (uint32_t c = 0; c < ROWS_EXPERT_TILES; c++) {
                const unsigned char *tile =
                    t->scale_rows + ((size_t)b * FT_TT_MOE_SCALE_LIST_TILES + s * ROWS_EXPERT_TILES + c) * BF16_TILE;

                for (uint32_t j = 0; j < 32u; j++)
                    for (uint32_t col = 0; col < 32u; col++) {
                        const uint16_t want =
                            s < n ? (uint16_t)ftmr_bf16(ftmr_row_weight(&rows[b * 32u + j], TOPK, list[s])) : POISON16;
                        uint16_t v;

                        memcpy(&v, tile + (((j / 16u) * 2u + col / 16u) * 256u + (j % 16u) * 16u + col % 16u) * 2u, 2);
                        bad += v != want;
                    }
            }
    return bad;
}

static void stage_rows(router_test *t)
{
    uint64_t us = 0;
    uint32_t n = 0;
    size_t bad, list_bad = 0;

    ft_tt_test_step("ROWS mode, sigmoid: %u rows routed, union list + scale tiles", ROWS_MAX);
    if (upload_rows(t, 0x5F000000u) != FT_TT_OK || run_router(t, true, 0u, ROWS_BANDS, true, &us) != FT_TT_OK)
        return;
    bad = rows_mismatches(t, 0u, &n, &list_bad);
    ft_tt_test_check_fmt("GATE: the list (union, ascending) and its count BIT-IDENTICAL to the host's", list_bad == 0u,
                         "n %u (card %u), %zu entries wrong", n, t->list[FT_TT_MOE_LIST_COUNT_ENTRY], list_bad);
    ft_tt_test_check_fmt("GATE: every scale tile (w x T2, entries < n) == the host's; entries >= n untouched",
                         bad == 0u, "%zu values wrong", bad);
    printf("PRICE: rows-mode sigmoid router descriptor (Mt=%u, %u rows, n = %u) %.1f us host wall\n", ROWS_BANDS,
           ROWS_MAX, n, (double)us);
    if (run_router(t, true, FTMR_RED_BIAS_OFF, ROWS_BANDS, true, &us) != FT_TT_OK)
        return;
    bad = rows_mismatches(t, 0u, &n, &list_bad);
    ft_tt_test_check_fmt("RED bias_off (rows): list or tiles DIFFER from the green host's", bad + list_bad > 0u,
                         "%zu values, %zu entries differ", bad, list_bad);
    bad = rows_mismatches(t, FTMR_RED_BIAS_OFF, &n, &list_bad);
    ft_tt_test_check_fmt("...and equal the host's red", bad == 0u && list_bad == 0u, "%zu values wrong", bad);
}

int main(int argc, char **argv)
{
    static router_test t;
    int rc;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <rtriad_router-dir>\n", argv[0]);
        return 2;
    }
    t.index = 76u;
    t.w = malloc((size_t)HIDDEN * EXPERTS * sizeof(float));
    t.b_tiles = malloc((size_t)KT * NT * BF16_TILE + SIDE_BYTES);
    t.a_tiles = malloc((size_t)ROWS_BANDS * KT * BF16_TILE);
    t.x_rows = malloc((size_t)ROWS_MAX * HIDDEN * sizeof(float));
    t.logits_rows = malloc((size_t)ROWS_BANDS * NT * FP32_TILE);
    t.scale_rows = malloc((size_t)ROUTED_TILES * BF16_TILE);
    if (!t.w || !t.b_tiles || !t.a_tiles || !t.x_rows || !t.logits_rows || !t.scale_rows)
        return ft_tt_test_finish();
    make_router(&t);

    rc = ft_tt_hardware_session_open(&t.session);
    ft_tt_test_check_fmt("card opens", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        return ft_tt_test_finish();
    (void)ft_tt_tensix_index_from_environment(&t.index);
    rc = ft_tt_hardware_session_claim_cores(&t.session, &t.index, 1u, "inkling p150 router", NULL, NULL);
    for (uint32_t bank = 0; bank < 8u && rc == FT_TT_OK; bank++)
        rc = ft_tt_coord_dram_bank(&t.session.grid, bank, FT_TT_COORD_TRANSLATED, &t.dram[bank]);
    if (rc == FT_TT_OK)
        rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &t.firmware);
    if (rc == FT_TT_OK)
        rc = ft_tt_program_directory_load(argv[1], TRIAD_MASK, &t.router);
    if (rc == FT_TT_OK) {
        memset(&t.group, 0, sizeof(t.group));
        t.group.first_tensix_index = t.index;
        t.group.tensix_index_count = 1u;
        t.group.queues = t.queue;
        t.group.resident_processor_mask = TRIAD_MASK;
        rc = ft_tt_launch_core_set_init(&t.group.cores, t.placement, 1u);
        if (rc == FT_TT_OK)
            rc = ft_tt_launch_core_set_add_tensix(&t.group.cores, &t.session.grid, t.index, NULL);
    }
    if (rc == FT_TT_OK)
        rc = ft_tt_core_boot_firmware(&t.session.noc, t.placement[0].x, t.placement[0].y, &t.firmware, NULL);
    if (rc == FT_TT_OK)
        rc = upload_router(&t);
    ft_tt_test_check_fmt("core claimed, program loaded, firmware up, router + side block uploaded", rc == FT_TT_OK,
                         "index %u: %s", t.index, ft_tt_error_string(rc));
    if (rc == FT_TT_OK) {
        stage_rounds(&t);
        stage_rows(&t);
        stage_planted(&t);
    }
    ft_tt_hardware_session_close(&t.session);
    return ft_tt_test_finish();
}
