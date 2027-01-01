/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_op_ikres.c
 * @brief The Inkling residual-stream program's host half (ft_tt_op_ikres.h).
 * @status New 2026-12-24.
 * @issues None
 * @todo None
 */
#include "ft_tt_op_ikres.h"

#include <math.h>
#include <string.h>

#include "convert/ft_float_convert.h"
#include "ft_tt_tilize.h"
#include "kernels/resident_ikres_protocol.h"

#define TILE_BYTES 2048u
#define TILE_DIM 32u

/* cb_tables/ikres_float16b.cbtable's indices, in the order their page counts are set below. */
static const unsigned cb_index[FT_TT_OP_IKRES_CB_COUNT] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16, 18, 19, 20};

uint32_t ft_tt_op_ikres_dense_tiles(uint32_t strip_tiles)
{
    return (strip_tiles + TILE_DIM - 1u) / TILE_DIM;
}

uint32_t ft_tt_op_ikres_vector_tiles(uint32_t strip_tiles)
{
    return 3u * ft_tt_op_ikres_dense_tiles(strip_tiles);
}

uint32_t ft_tt_op_ikres_const_tiles(void)
{
    return (uint32_t)kIrConstTiles;
}

static int residency_is_valid(const ft_tt_op_ikres_residency *r)
{
    return r && r->strip_tiles > 0u && r->strip_tiles <= (uint32_t)kIrMaxStripTiles;
}

static void page_counts(const ft_tt_op_ikres_residency *r, uint32_t pages[FT_TT_OP_IKRES_CB_COUNT])
{
    const uint32_t T = r->strip_tiles, dt = ft_tt_op_ikres_dense_tiles(T);

    /* by position in cb_index */
    pages[0] = (uint32_t)kIrConstPushed;           /* const: one block a descriptor */
    pages[1] = dt;                                 /* x */
    pages[2] = 3u * dt;                            /* history (ADD: v) */
    pages[3] = 12u * dt;                           /* taps */
    pages[4] = 3u * dt;                            /* cur */
    pages[5] = 1u;                                 /* A: unused since the SFPU dots (build 15) */
    pages[6] = 3u * dt * FT_TT_OP_IKRES_MAX_QUERIES; /* Q: the queries' dense pieces */
    pages[7] = 6u;                                 /* gamma, two dense tiles ahead */
    /* MIX's values are blocks of 3 pages (h, m, l; hi / lo + one unread page), so either form keeps every block whole */
    pages[8] = pages[9] = 6u;                      /* 8 t0, 10 t2: two values each */
    pages[10] = 6u;                                /* 12 inv */
    pages[11] = 6u;                                /* 14 c */
    pages[12] = 3u * dt * FT_TT_OP_IKRES_MAX_ROWS; /* 15 stage: the rows' three pieces */
    pages[13] = 6u;                                /* 16 out: CONV / ADD's blocks of 3, MIX's of 1 */
    pages[14] = 2u;                                /* 18 max */
    pages[15] = 3u * dt;                           /* 19 O, one query's dense tiles */
    pages[16] = 3u * FT_TT_OP_IKRES_MAX_ROWS;      /* 20 Y_r, every r */
}

size_t ft_tt_op_ikres_l1_bytes(const ft_tt_op_ikres_residency *residency)
{
    uint32_t pages[FT_TT_OP_IKRES_CB_COUNT];
    size_t total = 0;

    if (!residency_is_valid(residency))
        return 0;
    page_counts(residency, pages);
    for (unsigned i = 0; i < FT_TT_OP_IKRES_CB_COUNT; i++)
        total += ((size_t)pages[i] * TILE_BYTES + 63u) & ~(size_t)63u;
    return total;
}

int ft_tt_op_ikres_place_cbs(const ft_tt_op_ikres_residency *residency,
                             ft_tt_launch_cb_entry out_entries[FT_TT_OP_IKRES_CB_COUNT], void *buffer,
                             size_t buffer_bytes, uint64_t *out_mask)
{
    ft_tt_op_cb_request requests[FT_TT_OP_IKRES_CB_COUNT];
    uint32_t pages[FT_TT_OP_IKRES_CB_COUNT];

    if (!residency_is_valid(residency) || !out_entries || !buffer || !out_mask)
        return FT_TT_EINVAL;
    page_counts(residency, pages);
    for (unsigned i = 0; i < FT_TT_OP_IKRES_CB_COUNT; i++) {
        requests[i].index = cb_index[i];
        requests[i].page_bytes = TILE_BYTES;
        requests[i].page_count = pages[i];
    }
    return ft_tt_op_cb_place(requests, FT_TT_OP_IKRES_CB_COUNT, out_entries, buffer, buffer_bytes, out_mask);
}

static uint32_t coord(const ft_tt_op_operand *o)
{
    return (uint32_t)o->x | ((uint32_t)o->y << 16);
}

static int operand_ok(const ft_tt_op_operand *o)
{
    return o && o->address != 0u && o->tile_bytes == TILE_BYTES;
}

static int common_words(const ft_tt_op_ikres_common *c, uint32_t mode, uint32_t flags, uint32_t nq, uint32_t nr,
                        uint32_t w[FT_TT_OP_IKRES_WORDS])
{
    if (!c || c->strip_tiles == 0u || c->strip_tiles > (uint32_t)kIrMaxStripTiles || !operand_ok(&c->constants) ||
        !operand_ok(&c->pool) || c->self_x > 0xFFu || c->self_y > 0xFFu || c->red > 0xFFu)
        return FT_TT_EINVAL;
    memset(w, 0, FT_TT_OP_IKRES_WORDS * sizeof(w[0]));
    w[kIrMode] = mode | (flags << 8) | (nq << 16) | (nr << 24);
    w[kIrTiles] = c->strip_tiles | (ft_tt_op_ikres_dense_tiles(c->strip_tiles) << 8);
    w[kIrConstCoord] = coord(&c->constants);
    w[kIrConstBase] = c->constants.address;
    w[kIrPoolCoord] = coord(&c->pool);
    w[kIrPoolBase] = c->pool.address;
    w[kIrRed] = c->red | (c->self_x << 16) | (c->self_y << 24);
    return FT_TT_OK;
}

int ft_tt_op_ikres_conv_words(const ft_tt_op_ikres_common *c, uint32_t cur, uint32_t out, int residual,
                              const ft_tt_op_operand *x, const ft_tt_op_operand *taps, const ft_tt_op_operand *history,
                              const uint32_t order[3], uint32_t out_words[FT_TT_OP_IKRES_WORDS])
{
    if (cur > 0xFFu || out > 0xFFu || !operand_ok(x) || !operand_ok(taps) || !operand_ok(history) || !order ||
        order[0] > 2u || order[1] > 2u || order[2] > 2u || order[0] == order[1] || order[1] == order[2] ||
        order[0] == order[2] ||
        common_words(c, kIrModeConv, residual ? (uint32_t)kIrFlagResidual : 0u, 0u, 0u, out_words) != FT_TT_OK)
        return FT_TT_EINVAL;
    out_words[kIrRows] = cur | (out << 8);
    out_words[kIrACoord] = coord(x);
    out_words[kIrABase] = x->address;
    out_words[kIrBCoord] = coord(taps);
    out_words[kIrBBase] = taps->address;
    out_words[kIrCCoord] = coord(history);
    out_words[kIrCBase] = history->address;
    out_words[kIrOrder] = order[0] | (order[1] << 8) | (order[2] << 16);
    return FT_TT_OK;
}

int ft_tt_op_ikres_conv_words_at(const ft_tt_op_ikres_common *c, uint32_t cur, uint32_t out, int residual,
                                 const ft_tt_op_operand *x, const ft_tt_op_operand *taps,
                                 const ft_tt_op_operand *history, uint32_t step,
                                 uint32_t out_words[FT_TT_OP_IKRES_WORDS])
{
    const uint32_t order[3] = { step % 3u, (step + 1u) % 3u, (step + 2u) % 3u };

    if ((step & FIR_ORDER_COUNTER) != 0u ||
        ft_tt_op_ikres_conv_words(c, cur, out, residual, x, taps, history, order, out_words) != FT_TT_OK)
        return FT_TT_EINVAL;
    out_words[kIrOrder] = FIR_ORDER_COUNTER | step;
    return FT_TT_OK;
}

int ft_tt_op_ikres_add_words(const ft_tt_op_ikres_common *c, uint32_t cur, uint32_t out, const ft_tt_op_operand *v,
                             uint32_t out_words[FT_TT_OP_IKRES_WORDS])
{
    if (cur > 0xFFu || out > 0xFFu || !operand_ok(v) || common_words(c, kIrModeAdd, 0u, 0u, 0u, out_words) != FT_TT_OK)
        return FT_TT_EINVAL;
    out_words[kIrRows] = cur | (out << 8);
    out_words[kIrACoord] = coord(v);
    out_words[kIrABase] = v->address;
    return FT_TT_OK;
}

int ft_tt_op_ikres_mix_words(const ft_tt_op_ikres_common *c, const uint32_t *rows, uint32_t nr, uint32_t nq,
                             const ft_tt_op_operand *queries, const ft_tt_op_operand *gamma,
                             const ft_tt_op_operand *outputs, uint32_t stride, uint32_t out_words[FT_TT_OP_IKRES_WORDS])
{
    if (!rows || nr == 0u || nr > FT_TT_OP_IKRES_MAX_ROWS || nq == 0u || nq > FT_TT_OP_IKRES_MAX_QUERIES ||
        !operand_ok(queries) || (gamma && !operand_ok(gamma)) || !operand_ok(outputs) ||
        (nq > 1u && stride < (c ? c->strip_tiles : 0u) * TILE_BYTES) ||
        (c && c->mix32 > 1u) ||
        common_words(c, kIrModeMix, (gamma ? (uint32_t)kIrFlagNorm : 0u) | (c && c->mix32 ? (uint32_t)kIrFlagMix32 : 0u),
                     nq, nr, out_words) != FT_TT_OK)
        return FT_TT_EINVAL;
    for (uint32_t r = 0; r < nr; r++) {
        if (rows[r] > 0xFFu)
            return FT_TT_EINVAL;
        out_words[r < 4u ? kIrRows : kIrRows2] |= rows[r] << (8u * (r & 3u));
    }
    out_words[kIrACoord] = coord(queries);
    out_words[kIrABase] = queries->address;
    if (gamma) {
        out_words[kIrBCoord] = coord(gamma);
        out_words[kIrBBase] = gamma->address;
    }
    out_words[kIrCCoord] = coord(outputs);
    out_words[kIrCBase] = outputs->address;
    out_words[kIrOrder] = stride;
    return FT_TT_OK;
}

int ft_tt_op_ikres_mix_pool_words(const ft_tt_op_ikres_common *c, const uint32_t *rows, uint32_t nr, uint32_t nq,
                                  const ft_tt_op_operand *queries, const ft_tt_op_operand *outputs, uint32_t stride,
                                  uint32_t pool_out, uint32_t out_words[FT_TT_OP_IKRES_WORDS])
{
    if (pool_out + nq - 1u > 0xFFu ||
        ft_tt_op_ikres_mix_words(c, rows, nr, nq, queries, NULL, outputs, stride, out_words) != FT_TT_OK)
        return FT_TT_EINVAL;
    for (uint32_t r = 0; r < nr; r++)
        if (rows[r] >= pool_out && rows[r] < pool_out + nq) /* the rows are staged first, but never alias the outputs */
            return FT_TT_EINVAL;
    out_words[kIrMode] |= (uint32_t)kIrFlagPool << 8;
    out_words[kIrRed] |= pool_out << 8;
    return FT_TT_OK;
}

int ft_tt_op_ikres_ctl_words(const ft_tt_op_ikres_common *c, uint32_t x, uint32_t msg, const ft_tt_op_operand *gates,
                             const ft_tt_op_operand *gamma, const ft_tt_op_operand *output,
                             uint32_t out_words[FT_TT_OP_IKRES_WORDS])
{
    if (x > 0xFFu || msg > 0xFFu || !operand_ok(gates) || !operand_ok(gamma) || !operand_ok(output) ||
        (c && c->mix32 > 1u) ||
        common_words(c, kIrModeCtl, c && c->mix32 ? (uint32_t)kIrFlagMix32 : 0u, 0u, 0u, out_words) != FT_TT_OK)
        return FT_TT_EINVAL;
    out_words[kIrRows] = x | (msg << 8);
    out_words[kIrACoord] = coord(gates);
    out_words[kIrABase] = gates->address;
    out_words[kIrBCoord] = coord(gamma);
    out_words[kIrBBase] = gamma->address;
    out_words[kIrCCoord] = coord(output);
    out_words[kIrCBase] = output->address;
    return FT_TT_OK;
}

/* ---- the builders ---- */

static float bf_value(float x)
{
    return ft_float_from_bf16(ft_bf16_from_float(x));
}

void ft_tt_op_ikres_split3(float x, uint16_t *h, uint16_t *m, uint16_t *l)
{
    const float hv = bf_value(x), r = x - hv, mv = bf_value(r);

    *h = ft_bf16_from_float(hv);
    *m = ft_bf16_from_float(mv);
    *l = ft_bf16_from_float(r - mv); /* exact: r - mv has at most 8 significant bits */
}

static void fill(uint16_t *tile, float value)
{
    const uint16_t b = ft_bf16_from_float(value);

    for (uint32_t i = 0; i < FT_TT_OP_IKRES_TILE_VALUES; i++)
        tile[i] = b;
}

void ft_tt_op_ikres_build_constants(uint32_t strip_tiles, float eps_mix, float eps_norm, float conv_scale,
                                    uint16_t *out)
{
    const float E = (float)(strip_tiles * TILE_DIM);
    const float scalars[kIrScalarCount] = {1.0f / E, 1.0f / sqrtf(E), eps_mix, eps_norm, conv_scale};

    memset(out, 0, (size_t)kIrConstTiles * FT_TT_OP_IKRES_TILE_VALUES * sizeof(uint16_t));
    fill(out + kIrConstOnes * FT_TT_OP_IKRES_TILE_VALUES, 1.0f);
    for (uint32_t i = 0; i < TILE_DIM; i++)
        out[kIrConstIdent * FT_TT_OP_IKRES_TILE_VALUES + ft_tt_tile_face_index(i, i)] = ft_bf16_from_float(1.0f);
    for (uint32_t r = 1; r <= (uint32_t)kIrMaxRows; r++) {
        uint16_t *t = out + (kIrConstMask + r - 1u) * FT_TT_OP_IKRES_TILE_VALUES;

        for (uint32_t row = 0; row < TILE_DIM; row++)
            for (uint32_t col = 0; col < TILE_DIM; col++)
                t[ft_tt_tile_face_index(row, col)] = ft_bf16_from_float(col < r ? 0.0f : -1e30f);
    }
    for (uint32_t r = 0; r < (uint32_t)kIrMaxRows; r++)
        for (uint32_t col = 0; col < TILE_DIM; col++)
            out[(kIrConstRows + r) * FT_TT_OP_IKRES_TILE_VALUES + ft_tt_tile_face_index(r, col)] = ft_bf16_from_float(1.0f);
    for (uint32_t j = 0; j < (uint32_t)kIrMaxQueries; j++)
        for (uint32_t row = 0; row < TILE_DIM; row++)
            out[(kIrConstCols + j) * FT_TT_OP_IKRES_TILE_VALUES + ft_tt_tile_face_index(row, j)] = ft_bf16_from_float(1.0f);
    for (uint32_t s = 0; s < (uint32_t)kIrScalarCount; s++) {
        uint16_t h, m, l;
        uint16_t *t = out + kIrConstScalarTile(s) * FT_TT_OP_IKRES_TILE_VALUES;

        ft_tt_op_ikres_split3(scalars[s], &h, &m, &l);
        for (uint32_t i = 0; i < FT_TT_OP_IKRES_TILE_VALUES; i++) {
            t[i] = h;
            t[FT_TT_OP_IKRES_TILE_VALUES + i] = m;
            t[2u * FT_TT_OP_IKRES_TILE_VALUES + i] = l;
        }
    }
}

/* Value c of a dense piece: tile c / 1024, row (c % 1024) / 32, column c % 32. */
static size_t dense_index(uint32_t c)
{
    return (size_t)(c / FT_TT_OP_IKRES_TILE_VALUES) * FT_TT_OP_IKRES_TILE_VALUES +
           ft_tt_tile_face_index((c % FT_TT_OP_IKRES_TILE_VALUES) / TILE_DIM, c % TILE_DIM);
}

void ft_tt_op_ikres_build_vector(const float *x, uint32_t strip_tiles, uint16_t *out)
{
    const uint32_t E = strip_tiles * TILE_DIM;
    const size_t piece = (size_t)ft_tt_op_ikres_dense_tiles(strip_tiles) * FT_TT_OP_IKRES_TILE_VALUES;

    memset(out, 0, 3u * piece * sizeof(uint16_t));
    for (uint32_t c = 0; c < E; c++)
        ft_tt_op_ikres_split3(x[c], &out[dense_index(c)], &out[piece + dense_index(c)],
                              &out[2u * piece + dense_index(c)]);
}

void ft_tt_op_ikres_read_vector(const uint16_t *tiles, uint32_t strip_tiles, float *out)
{
    const uint32_t E = strip_tiles * TILE_DIM;
    const size_t piece = (size_t)ft_tt_op_ikres_dense_tiles(strip_tiles) * FT_TT_OP_IKRES_TILE_VALUES;

    for (uint32_t c = 0; c < E; c++) {
        const size_t i = dense_index(c);

        out[c] = (ft_float_from_bf16(tiles[i]) + ft_float_from_bf16(tiles[piece + i])) +
                 ft_float_from_bf16(tiles[2u * piece + i]);
    }
}

void ft_tt_op_ikres_build_taps(const float *w, uint32_t strip_tiles, uint16_t *out)
{
    const uint32_t E = strip_tiles * TILE_DIM;
    const size_t piece = (size_t)ft_tt_op_ikres_dense_tiles(strip_tiles) * FT_TT_OP_IKRES_TILE_VALUES;

    memset(out, 0, 12u * piece * sizeof(uint16_t));
    for (uint32_t k = 0; k < 4u; k++)
        for (uint32_t c = 0; c < E; c++) {
            uint16_t *t = out + (size_t)k * 3u * piece;

            ft_tt_op_ikres_split3(w[(size_t)c * 4u + k], &t[dense_index(c)], &t[piece + dense_index(c)],
                                  &t[2u * piece + dense_index(c)]);
        }
}

void ft_tt_op_ikres_build_queries(const float *q, uint32_t nq, uint32_t strip_tiles, uint16_t *out)
{
    const size_t vector = 3u * (size_t)ft_tt_op_ikres_dense_tiles(strip_tiles) * FT_TT_OP_IKRES_TILE_VALUES;

    for (uint32_t j = 0; j < nq; j++)
        ft_tt_op_ikres_build_vector(q + (size_t)j * strip_tiles * TILE_DIM, strip_tiles, out + j * vector);
}

void ft_tt_op_ikres_build_gamma(const float *gamma, uint32_t strip_tiles, uint16_t *out)
{
    ft_tt_op_ikres_build_vector(gamma, strip_tiles, out);
}
