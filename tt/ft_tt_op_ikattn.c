/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_op_ikattn.c
 * @brief The biased, sinked flash-decode attention's host driver (see ft_tt_op_ikattn.h). Pure:
 *   no device access, no allocation.
 * @status New 2026-12-18; the fp32 carry's pages and the fused gate 2026-12-19; hi / lo inputs 2026-12-23;
 *   three pieces 2026-12-24.
 * @issues None
 * @todo None
 */

#include "ft_tt_op_ikattn.h"

#include <math.h>
#include <string.h>

#include "convert/ft_float_convert.h"
#include "ft_tt_device.h"
#include "ft_tt_op_l1_layout.h"

#define IKATTN_KV_BLOCKS 2u
/** QSTAGE holds the group's Q tiles (three pieces), then the aux triples it spans (up to 3 x (1 + 17)), or in the
 *  `ikattn_pre` program the raw projections (q, k, v, r, the sink, two tap tiles: 25 at Inkling's shape). */
#define IKATTN_AUX_STAGE_MAX 54u

static uint32_t pack_coordinate(const ft_tt_op_operand *operand)
{
    return ((uint32_t)operand->y << 16) | (uint32_t)operand->x;
}

static bool residency_is_valid(const ft_tt_op_ikattn_residency *residency)
{
    return residency && residency->q_rows != 0u && residency->q_rows <= FT_TT_OP_TILE_DIM &&
           residency->dim_tiles != 0u && residency->block_tiles != 0u &&
           residency->block_tiles <= 0xFFu && residency->dim_tiles <= 0xFFu &&
           residency->tile_bytes == FT_TT_OP_TILE_BYTES_BF16;
}

static void page_counts(const ft_tt_op_ikattn_residency *r, uint32_t pages[FT_TT_OP_IKATTN_CB_COUNT],
                        unsigned index[FT_TT_OP_IKATTN_CB_COUNT])
{
    const uint32_t depth = 3u * r->block_tiles * r->dim_tiles; /* a K / V block, three pieces */
    const uint32_t spread = (r->q_rows + 1u) / 2u;
    const uint32_t stage = 3u * r->q_rows * r->dim_tiles > IKATTN_AUX_STAGE_MAX ? 3u * r->q_rows * r->dim_tiles
                                                                                : IKATTN_AUX_STAGE_MAX;
    unsigned n = 0;

#define IKATTN_CB(i, p) (index[n] = (i), pages[n++] = (p))
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_Q, 3u * spread * r->dim_tiles + r->dim_tiles); /* the pieces, then a gate */
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_QS, 1u);               /* unused */
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_K, IKATTN_KV_BLOCKS * depth);
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_V, IKATTN_KV_BLOCKS * depth);
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_CONST, FT_TT_OP_ATTENTION_CONST_PAGES);
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_S, 3u * spread * r->block_tiles); /* S, then P, three pieces */
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_SCRATCH, 1u); /* unused */
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_M_A, spread);
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_M_B, spread);
    /* the carried state (resident_ikattn_compute.c), three pieces a value: c, the output tiles and the sum, one
     * output tile normalised */
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_L, 1u);    /* unused */
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_LSUM, 1u); /* unused */
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_C, 3u * spread);
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_O, 3u * spread * (r->dim_tiles + 1u));
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_PV, 3u * spread);
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_QSTAGE, stage);
    IKATTN_CB(FT_TT_OP_ATTENTION_CB_OUT, 2u * r->dim_tiles);
    IKATTN_CB(FT_TT_OP_IKATTN_CB_R, 3u * spread);
    IKATTN_CB(FT_TT_OP_IKATTN_CB_B, IKATTN_KV_BLOCKS * 3u * r->block_tiles);
    IKATTN_CB(FT_TT_OP_IKATTN_CB_SEED, FT_TT_OP_IKATTN_SEED_PAGES(r->q_rows));
    /* the bias staging, then one page for the PRE sync words and their poll scratch (nothing else writes it) */
    IKATTN_CB(FT_TT_OP_IKATTN_CB_BSTAGE, 3u * r->block_tiles + 1u);
#undef IKATTN_CB
}

size_t ft_tt_op_ikattn_l1_bytes(const ft_tt_op_ikattn_residency *residency)
{
    uint32_t pages[FT_TT_OP_IKATTN_CB_COUNT];
    unsigned index[FT_TT_OP_IKATTN_CB_COUNT];
    size_t total = 0;

    if (!residency_is_valid(residency))
        return 0;
    page_counts(residency, pages, index);
    for (unsigned i = 0; i < FT_TT_OP_IKATTN_CB_COUNT; i++)
        total += ((size_t)pages[i] * residency->tile_bytes + 63u) & ~(size_t)63u;
    return total;
}

uint32_t ft_tt_op_ikattn_max_block_tiles(uint32_t q_rows, uint32_t dim_tiles)
{
    ft_tt_op_ikattn_residency r;
    uint32_t best = 0u;

    r.q_rows = q_rows;
    r.dim_tiles = dim_tiles;
    r.tile_bytes = FT_TT_OP_TILE_BYTES_BF16;
    for (uint32_t candidate = 1u; candidate <= 0xFFu; candidate++) {
        r.block_tiles = candidate;
        if (!residency_is_valid(&r))
            return 0u;
        if (ft_tt_op_ikattn_l1_bytes(&r) > (size_t)(FT_TT_OP_CB_ARENA_END - FT_TT_OP_CB_ARENA_BASE))
            break;
        best = candidate;
    }
    return best;
}

int ft_tt_op_ikattn_place_cbs(const ft_tt_op_ikattn_residency *residency,
                              ft_tt_launch_cb_entry out_entries[FT_TT_OP_IKATTN_CB_COUNT],
                              void *buffer, size_t buffer_bytes, uint64_t *out_mask)
{
    ft_tt_op_cb_request requests[FT_TT_OP_IKATTN_CB_COUNT];
    uint32_t pages[FT_TT_OP_IKATTN_CB_COUNT];
    unsigned index[FT_TT_OP_IKATTN_CB_COUNT];

    if (!residency_is_valid(residency) || !out_entries || !buffer || !out_mask)
        return FT_TT_EINVAL;
    page_counts(residency, pages, index);
    for (unsigned i = 0; i < FT_TT_OP_IKATTN_CB_COUNT; i++) {
        requests[i].index = index[i];
        requests[i].page_bytes = residency->tile_bytes;
        requests[i].page_count = pages[i];
    }
    return ft_tt_op_cb_place(requests, FT_TT_OP_IKATTN_CB_COUNT, out_entries, buffer, buffer_bytes,
                             out_mask);
}

uint32_t ft_tt_op_ikattn_pre_sync_address(const ft_tt_launch_cb_entry entries[FT_TT_OP_IKATTN_CB_COUNT])
{
    if (!entries)
        return 0u;
    for (unsigned i = 0; i < FT_TT_OP_IKATTN_CB_COUNT; i++)
        if (entries[i].index == FT_TT_OP_IKATTN_CB_BSTAGE && entries[i].size_bytes >= FT_TT_OP_IKATTN_PRE_SYNC_BYTES)
            return entries[i].address + entries[i].size_bytes - FT_TT_OP_IKATTN_PRE_SYNC_BYTES;
    return 0u;
}

int ft_tt_op_ikattn_parameters(const ft_tt_op_ikattn_request *request,
                               uint32_t out_words[FT_TT_OP_IKATTN_WORDS])
{
    const uint32_t tile_bytes = request ? request->query.tile_bytes : 0u;
    uint32_t padded;

    if (!request || !out_words || tile_bytes != FT_TT_OP_TILE_BYTES_BF16)
        return FT_TT_EINVAL;
    if (request->q_rows == 0u || request->q_first + request->q_rows > FT_TT_OP_TILE_DIM ||
        request->dim_tiles == 0u || request->dim_tiles > 0xFFu || request->block_tiles == 0u ||
        request->block_tiles > 0xFFu || request->kv_positions == 0u ||
        request->query_row >= FT_TT_OP_TILE_DIM || request->aux_address == 0u ||
        (request->flags & ~FT_TT_OP_IKATTN_FLAGS) != 0u ||
        (request->reds & ~(FT_TT_OP_IKATTN_RED_LIVE | FT_TT_OP_IKATTN_RED_ONCE | FT_TT_OP_IKATTN_RED_ROLES)) != 0u)
        return FT_TT_EINVAL;
    if (request->keys.tile_bytes != tile_bytes || request->values.tile_bytes != tile_bytes ||
        request->constants.tile_bytes != tile_bytes || request->output.tile_bytes != tile_bytes)
        return FT_TT_EINVAL;
    padded = ft_tt_op_attention_padded_tiles(request->kv_positions, request->block_tiles);
    if (padded == 0u || padded > request->capacity_tiles)
        return FT_TT_EINVAL;

    memset(out_words, 0, FT_TT_OP_IKATTN_WORDS * sizeof(out_words[0]));
    out_words[FT_TT_OP_IKATTN_HEADS] = request->q_rows | (request->query_row << 8) | (request->q_first << 16) |
                                       ((request->gated ? FT_TT_OP_IKATTN_FLAG_GATE : 0u) | request->flags) << 24;
    out_words[FT_TT_OP_IKATTN_TILES] = request->dim_tiles | (request->block_tiles << 8) | (request->reds << 16);
    out_words[FT_TT_OP_IKATTN_KV_POSITIONS] = request->kv_positions;
    out_words[FT_TT_OP_IKATTN_CAPACITY_TILES] = request->capacity_tiles;
    out_words[FT_TT_OP_IKATTN_BIAS_ROW0] = request->bias_row0;
    out_words[FT_TT_OP_IKATTN_AUX_BASE] = request->aux_address;
    out_words[FT_TT_OP_IKATTN_Q_COORD] = pack_coordinate(&request->query);
    out_words[FT_TT_OP_IKATTN_Q_BASE] = request->query.address;
    out_words[FT_TT_OP_IKATTN_K_COORD] = pack_coordinate(&request->keys);
    out_words[FT_TT_OP_IKATTN_K_BASE] = request->keys.address;
    out_words[FT_TT_OP_IKATTN_V_COORD] = pack_coordinate(&request->values);
    out_words[FT_TT_OP_IKATTN_V_BASE] = request->values.address;
    out_words[FT_TT_OP_IKATTN_CONST_COORD] = pack_coordinate(&request->constants);
    out_words[FT_TT_OP_IKATTN_CONST_BASE] = request->constants.address;
    out_words[FT_TT_OP_IKATTN_OUT_COORD] = pack_coordinate(&request->output);
    out_words[FT_TT_OP_IKATTN_OUT_BASE] = request->output.address;
    return FT_TT_OK;
}

void ft_tt_op_ikattn_split3(float x, uint16_t p[3])
{
    const float r1 = x - ft_float_from_bf16(p[0] = ft_bf16_from_float(x));

    p[1] = ft_bf16_from_float(r1);
    p[2] = ft_bf16_from_float(r1 - ft_float_from_bf16(p[1]));
}

void ft_tt_op_ikattn_build_table(const float *rel_bias, uint32_t rel_rows, uint32_t window,
                                 int64_t d_at_row0, uint32_t rows, uint16_t *out)
{
    const uint16_t mask = ft_bf16_from_float(FT_TT_OP_ATTENTION_MASK_VALUE);

    memset(out, 0, (size_t)rows * FT_TT_OP_IKATTN_BIAS_ROW_VALUES * sizeof(*out));
    for (uint32_t w = 0; w < rows; w++) {
        const int64_t d = d_at_row0 - (int64_t)w;
        uint16_t *row = out + (size_t)w * FT_TT_OP_IKATTN_BIAS_ROW_VALUES;

        if (window != 0u && d >= (int64_t)window)
            row[FT_TT_OP_IKATTN_MASK_COLUMN] = mask;
        else if (d >= 0 && d < (int64_t)rel_rows)
            for (uint32_t k = 0; k < FT_TT_OP_IKATTN_REL_DIM; k++) {
                uint16_t p[FT_TT_OP_IKATTN_PIECES];

                ft_tt_op_ikattn_split3(rel_bias[(size_t)d * FT_TT_OP_IKATTN_REL_DIM + k], p);
                for (uint32_t q = 0; q < FT_TT_OP_IKATTN_PIECES; q++)
                    row[q * FT_TT_OP_IKATTN_BIAS_PIECE_VALUES + k] = p[q];
            }
    }
}

int ft_tt_op_ikattn_kv_layout_init(uint32_t kv_heads, uint32_t head_dim, uint32_t capacity_positions,
                                   ft_tt_kv_cache_layout *out_layout)
{
    if (head_dim == 0u || head_dim > 0x7FFFFFFFu)
        return FT_TT_EINVAL;
    return ft_tt_kv_cache_layout_init(kv_heads, FT_TT_OP_IKATTN_PIECES * head_dim, capacity_positions, FT_TT_OP_TILE_BYTES_BF16,
                                      out_layout);
}

uint64_t ft_tt_op_ikattn_kv_tile_offset(const ft_tt_kv_cache_layout *layout, uint32_t head, uint32_t position,
                                        uint32_t dim_tile, uint32_t piece)
{
    return ft_tt_kv_cache_tile_offset(layout, head, position, piece * (layout->dim_tiles / FT_TT_OP_IKATTN_PIECES) + dim_tile);
}

uint32_t ft_tt_op_ikattn_bias_row0(int64_t d_at_row0, uint32_t pos, uint32_t first)
{
    return (uint32_t)(d_at_row0 - ((int64_t)pos - (int64_t)first));
}

int ft_tt_op_ikattn_pre_extension(const ft_tt_op_ikattn_pre *pre, uint32_t out_words[FT_TT_OP_IKATTN_WORDS])
{
    union { float f; uint32_t u; } tau;

    if (!pre || !out_words || (pre->pre_offset % 64u) != 0u || pre->kd == 0u || pre->qd == 0u ||
        pre->history.tile_bytes == 0u)
        return FT_TT_EINVAL;
    memset(out_words, 0, FT_TT_OP_IKATTN_WORDS * sizeof(out_words[0]));
    tau.f = pre->tau;
    out_words[0] = pre->k_tile;
    out_words[1] = pre->v_tile;
    out_words[2] = pre->r_tile;
    out_words[3] = pre->sink_tile;
    out_words[4] = pre->tk_tile;
    out_words[5] = pre->tv_tile;
    out_words[6] = pre->group;
    out_words[7] = pack_coordinate(&pre->history);
    out_words[8] = pre->history.address;
    out_words[9] = pre->pre_offset;
    out_words[10] = pre->kd;
    out_words[11] = pre->qd;
    out_words[12] = tau.u;
    out_words[13] = pre->position;
    out_words[14] = pre->global ? 1u : 0u;
    return FT_TT_OK;
}

int ft_tt_op_ikattn_roles_extension(const ft_tt_op_ikattn_roles *roles, uint32_t out_words[FT_TT_OP_IKATTN_WORDS])
{
    if (!roles || !out_words || roles->role == FT_TT_OP_IKATTN_ROLE_ALL || roles->role > FT_TT_OP_IKATTN_ROLE_Q ||
        roles->ticket == 0u)
        return FT_TT_EINVAL;
    memset(out_words, 0, FT_TT_OP_IKATTN_WORDS * sizeof(out_words[0]));
    out_words[0] = roles->role;
    out_words[1] = roles->ticket;
    out_words[2] = ((uint32_t)roles->k_y << 16) | roles->k_x;
    out_words[3] = ((uint32_t)roles->v_y << 16) | roles->v_x;
    out_words[4] = ((uint32_t)roles->q_y << 16) | roles->q_x;
    return FT_TT_OK;
}

int ft_tt_op_ikattn_gate_extension(const ft_tt_op_operand *gate, uint32_t words[FT_TT_OP_IKATTN_WORDS])
{
    if (!gate || !words || gate->x > 0xFFu || gate->y > 0xFFu || gate->address == 0u ||
        gate->tile_bytes != FT_TT_OP_TILE_BYTES_BF16)
        return FT_TT_EINVAL;
    words[14] = (words[14] & 0xFFFFu) | ((uint32_t)gate->x << 16) | ((uint32_t)gate->y << 24);
    words[15] = gate->address;
    return FT_TT_OK;
}

size_t ft_tt_op_ikattn_pre_bytes(uint32_t kd, uint32_t qd, uint32_t n_head)
{
    const size_t bytes = FT_TT_OP_IKATTN_PRE_HEADER_BYTES +
                         ((size_t)2u * kd * FT_TT_OP_IKATTN_CONV + qd + (size_t)n_head * FT_TT_OP_IKATTN_REL_DIM) * 4u;

    return (bytes + 63u) & ~(size_t)63u;
}

void ft_tt_op_ikattn_build_pre(float qk_clip, float rel_clip, float eps, const float *k_conv, const float *v_conv,
                               const float *q_clip, const float *rel_clip_scale, uint32_t kd, uint32_t qd,
                               uint32_t n_head, void *out)
{
    float *f = out;
    uint32_t conv = FT_TT_OP_IKATTN_CONV;

    memset(out, 0, ft_tt_op_ikattn_pre_bytes(kd, qd, n_head));
    f[0] = qk_clip;
    f[1] = rel_clip;
    f[2] = eps;
    memcpy(&f[3], &conv, sizeof(conv));
    f[4] = 1.0f / sqrtf((float)(qd / n_head)); /* the score scale, folded into q in fp32 by the reader */
    f += FT_TT_OP_IKATTN_PRE_HEADER_BYTES / 4u;
    memcpy(f, k_conv, (size_t)kd * FT_TT_OP_IKATTN_CONV * sizeof(float));
    f += (size_t)kd * FT_TT_OP_IKATTN_CONV;
    memcpy(f, v_conv, (size_t)kd * FT_TT_OP_IKATTN_CONV * sizeof(float));
    f += (size_t)kd * FT_TT_OP_IKATTN_CONV;
    memcpy(f, q_clip, (size_t)qd * sizeof(float));
    f += qd;
    memcpy(f, rel_clip_scale, (size_t)n_head * FT_TT_OP_IKATTN_REL_DIM * sizeof(float));
}
