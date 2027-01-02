/* SPDX-License-Identifier: AGPL-3.0-or-later */
/**
 * @file resident_ikattn_reader.c
 * @brief Reader third of the BIASED, SINKED flash-decode attention triad (`ikattn`,
 *   resident_ikattn_protocol.h): the plain decode reader's packed Q, constants and K / V blocks
 *   (resident_attention_reader.c), plus the packed relative query R, the three seed tiles (the
 *   sinks as the first running max, a ONES tile, a zero tile), with kIkFlagGate the group's gate
 *   tiles packed as Q's after them in CB_Q, and per block the bias table's rows for that block's
 *   positions, staged with one read and scattered into face layout.
 * @status New 2026-12-18 (Inkling p150 attention on the card; PRE mode the same day); the ONES seed
 *   and the fused gate's tiles 2026-12-19; every input hi / lo 2026-12-23; three pieces, Q and R
 *   spread 2026-12-24 (resident_ikattn_protocol.h §5).
 * @issues None
 * @todo None
 *
 * Compile-time args:
 *   0 CB_Q  1 CB_K  2 CB_V  3 CB_CONST  4 CB_QSTAGE (reader-private)  5 tile bytes (2048)
 *   6 wait mode  7 CB_R  8 CB_B  9 CB_SEED  10 CB_BSTAGE (reader-private)
 * Runtime args: the ten of resident_queue_protocol.h, identical on all five processors
 *
 * Build (BRISC, NoC 0): as resident_attention_reader.c with CTARGS=0,1,2,3,13,2048,1,17,18,19,15. The `ikattn_pre`
 * program: KERNEL_DEFINES=-DIKATTN_PRE (the pre-ops in this reader, resident_ikattn_protocol.h §4).
 *
 */

#include <stdbool.h>
#include <stdint.h>

#include "ft_tensix_dataflow.h"
#include "resident_queue_protocol.h"
#include "resident_precondition.h"
#include "resident_ikattn_protocol.h"

#define CB_Q ft_tensix_compile_time_arg(0)
#define CB_K ft_tensix_compile_time_arg(1)
#define CB_V ft_tensix_compile_time_arg(2)
#define CB_CONST ft_tensix_compile_time_arg(3)
#define CB_QSTAGE ft_tensix_compile_time_arg(4)
#define TILE_BYTES ft_tensix_compile_time_arg(5)
#define WAIT_MODE ft_tensix_compile_time_arg(6)
#define CB_R ft_tensix_compile_time_arg(7)
#define CB_B ft_tensix_compile_time_arg(8)
#define CB_SEED ft_tensix_compile_time_arg(9)
#define CB_BSTAGE ft_tensix_compile_time_arg(10)

#define BF16_ONE 0x3F80u

/** Aux logical tiles one descriptor stages (each a piece triple): the sink tile and the relative-query tiles its
 *  heads span. */
static uint32_t aux_rel_first(const fik_shape *shape)
{
    return 1u + shape->q_first / 2u;
}

static uint32_t aux_rel_tiles(const fik_shape *shape)
{
    return 1u + (shape->q_first + shape->base.q_rows - 1u) / 2u - shape->q_first / 2u;
}

/**
 * The plain reader's refusals (resident_attention_reader.c descriptor_is_executable) for the
 * buffers the two share, and the same two block-prefetch conditions for the bias CB: block_tiles
 * pages a block, the padded window a whole number of laps.
 */
static bool descriptor_is_executable(ftq_context *ctx, const fik_shape *shape)
{
    const fta_shape *b = &shape->base;
    const uint32_t depth = kIkPieces * b->block_tiles * b->dim_tiles; /* a block's K / V tiles, three pieces */
    const uint32_t bias = kIkPieces * b->block_tiles;                 /* a block's bias tiles, three pieces */
    const uint32_t k_pages = ft_tensix_cb(CB_K)->fifo_num_pages;
    const uint32_t v_pages = ft_tensix_cb(CB_V)->fifo_num_pages;
    const uint32_t b_pages = ft_tensix_cb(CB_B)->fifo_num_pages;
    const uint32_t tile_count = kIkPieces * b->padded_tiles * b->dim_tiles;
    uint32_t stage_needed = kIkPieces * b->q_rows * b->dim_tiles;
    const uint32_t q_pages = fik_q_pages(b->q_rows, b->dim_tiles);

    if (!fik_shape_is_valid(shape) || TILE_BYTES == 0u || depth == 0u) {
        ctx->error = kErrBadParameters;
        return false;
    }
    if (stage_needed < kIkPieces * (1u + aux_rel_tiles(shape)))
        stage_needed = kIkPieces * (1u + aux_rel_tiles(shape));
    if (k_pages == 0u || v_pages == 0u || ft_tensix_cb(CB_Q)->fifo_num_pages < q_pages ||
        ft_tensix_cb(CB_CONST)->fifo_num_pages < kAttnCbConstPages ||
        ft_tensix_cb(CB_QSTAGE)->fifo_num_pages < stage_needed ||
        ft_tensix_cb(CB_R)->fifo_num_pages != kIkPieces * fik_spread_tiles(b->q_rows) ||
        ft_tensix_cb(CB_SEED)->fifo_num_pages != fik_seed_pages(b->q_rows) ||
        ft_tensix_cb(CB_BSTAGE)->fifo_num_pages < bias)
        ctx->error = kErrBadParameters;
    else if (depth > k_pages || (k_pages % depth) != 0u || (tile_count % k_pages) != 0u)
        ctx->error = kErrBadParameters;
    else if (depth > v_pages || (v_pages % depth) != 0u || (tile_count % v_pages) != 0u)
        ctx->error = kErrBadParameters;
    else if (bias > b_pages || (b_pages % bias) != 0u || ((kIkPieces * b->padded_tiles) % b_pages) != 0u)
        ctx->error = kErrBadParameters;
    else
        return true;
    return false;
}

/** `bytes` at (x, y, address) into L1 `to`, one transaction; a zero length is a refusal. */
static bool read_into(ftq_context *ctx, uint32_t x, uint32_t y, uint32_t address, uint32_t to,
                      uint32_t bytes)
{
    if (!fta_length_is_issuable(bytes)) {
        ftq_abort(ctx, kErrBadParameters);
        return false;
    }
    if (!ctx->aborting) {
        ft_tensix_noc_read(ft_tensix_noc_address(x, y, address), to, bytes);
        ft_tensix_noc_read_barrier();
    }
    return true;
}

/** read_into's transfer with its barrier only when `alone`: a batched descriptor (kIkFlagBatch) issues several and
 *  waits once (read_settle). A zero length is a refusal. */
static bool read_part(ftq_context *ctx, bool alone, uint32_t x, uint32_t y, uint32_t address, uint32_t to,
                      uint32_t bytes)
{
    if (!fta_length_is_issuable(bytes)) {
        ftq_abort(ctx, kErrBadParameters);
        return false;
    }
    if (!ctx->aborting) {
        ft_tensix_noc_read(ft_tensix_noc_address(x, y, address), to, bytes);
        if (alone)
            ft_tensix_noc_read_barrier();
    }
    return true;
}

/** The one barrier after a batch of read_part()s (kIkFlagBatch); a no-op otherwise. */
static void read_settle(const fik_shape *shape)
{
    if (shape->batch)
        ft_tensix_noc_read_barrier();
}

/** `tiles` consecutive cache tiles at `base + first * TILE_BYTES` into `cb` as one block. */
static bool read_block(ftq_context *ctx, uint32_t cb, uint32_t x, uint32_t y, uint32_t base,
                       uint32_t first, uint32_t tiles)
{
    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)cb, (int32_t)tiles, WAIT_MODE))
        return false;
    if (!read_into(ctx, x, y, base + first * TILE_BYTES, ft_tensix_cb_write_pointer(cb),
                   tiles * TILE_BYTES))
        return false;
    ft_tensix_cb_push_back(cb, tiles);
    return true;
}

/** The scaler, the scale, the tail mask and the all-dead mask (the plain reader's four). */
static bool read_constants(ftq_context *ctx, const fik_shape *shape, uint32_t x, uint32_t y,
                           uint32_t base)
{
    uint32_t write;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_CONST, (int32_t)kAttnCbConstPages,
                                       WAIT_MODE))
        return false;
    write = ft_tensix_cb_write_pointer(CB_CONST);
    if (!read_part(ctx, !shape->batch, x, y, base + kAttnConstScalerTile * TILE_BYTES, write, 2u * TILE_BYTES) ||
        !read_part(ctx, !shape->batch, x, y, base + fta_tail_slot_source_tile(&shape->base) * TILE_BYTES,
                   write + kAttnCbConstTailMask * TILE_BYTES, TILE_BYTES) ||
        !read_part(ctx, !shape->batch, x, y, base + kAttnConstMaskTile * TILE_BYTES,
                   write + kAttnCbConstDeadMask * TILE_BYTES, TILE_BYTES)) {
        read_settle(shape);
        return false;
    }
    read_settle(shape);
    ft_tensix_cb_push_back(CB_CONST, kAttnCbConstPages);
    return true;
}

/** The plain pack: row h of tile dt is head q_first + h's dim tile dt (the plain decode pack). Used for the gate. */
static bool read_and_pack_q(ftq_context *ctx, const fik_shape *shape, uint32_t x, uint32_t y,
                            uint32_t base)
{
    const fta_shape *b = &shape->base;
    const uint32_t chunk = fta_chunk_bytes(TILE_BYTES);
    const uint32_t tiles = b->dim_tiles;
    uint32_t stage;
    uint32_t packed;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_Q, (int32_t)tiles, WAIT_MODE))
        return false;
    stage = ft_tensix_cb_write_pointer(CB_QSTAGE);
    packed = ft_tensix_cb_write_pointer(CB_Q);
    if (!read_into(ctx, x, y, base, stage, b->q_rows * tiles * TILE_BYTES))
        return false;
    if (!ctx->aborting)
        for (uint32_t dt = 0; dt < tiles; dt++)
            for (uint32_t head = 0; head < b->q_rows; head++)
                for (uint32_t half = 0; half < 2u; half++)
                    fta_copy_words((uint32_t *)(uintptr_t)(packed + dt * TILE_BYTES +
                                                           fta_chunk_offset(head, half, TILE_BYTES)),
                                   (const uint32_t *)(uintptr_t)(stage + (head * tiles + dt) * TILE_BYTES +
                                                                 fta_chunk_offset(b->query_row, half,
                                                                                  TILE_BYTES)),
                                   chunk / 4u);
    ft_tensix_cb_push_back(CB_Q, tiles);
    return true;
}

static void zero_words(uint32_t address, uint32_t bytes)
{
    volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)address;

    for (uint32_t i = 0; i < bytes / 4u; i++)
        p[i] = 0u;
}

/** A tile of bf16 1.0. */
static void ones_tile(uint32_t address)
{
    volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)address;

    for (uint32_t i = 0; i < TILE_BYTES / 4u; i++)
        p[i] = BF16_ONE | (BF16_ONE << 16);
}

static void put_bf16(uint32_t tile, uint32_t row, uint32_t col, uint32_t value)
{
    *(volatile uint16_t *)(uintptr_t)(tile + fik_element_offset(row, col, TILE_BYTES)) =
        (uint16_t)value;
}

static uint32_t get_bf16(uint32_t tile, uint32_t row, uint32_t col)
{
    return *(volatile uint16_t *)(uintptr_t)(tile + fik_element_offset(row, col, TILE_BYTES));
}

/** Head h's value at column c (c < 32 of its dim tile, or of R) into spread tile `tile`: row 16 (h % 2) + c % 16. */
static void put_spread(uint32_t tile, uint32_t h, uint32_t col, uint32_t value)
{
    put_bf16(tile, fik_head_row(h) + col % kIkResidues, col, value);
}

/**
 * The seed's constant pages (§5): ONES, ZERO, the residue mask (1.0 where column % 16 == row % 16), the residue-0
 * rows and the output selectors (tile t: 1.0 at (h, 16 (h % 2)) for the heads h of tile t); the other pages zero.
 */
static void seed_constants(uint32_t seed, uint32_t rows)
{
    const uint32_t spread = fik_spread_tiles(rows);

    zero_words(seed, fik_seed_pages(rows) * TILE_BYTES);
    ones_tile(seed + fik_seed_ones(spread) * TILE_BYTES);
    for (uint32_t r = 0; r < kAttnTileRows; r++)
        for (uint32_t c = r % kIkResidues; c < kAttnTileRows; c += kIkResidues)
            put_bf16(seed + fik_seed_residue(spread) * TILE_BYTES, r, c, BF16_ONE);
    for (uint32_t c = 0; c < kAttnTileRows; c++)
        for (uint32_t r = 0; r < kAttnTileRows; r += kIkResidues)
            put_bf16(seed + fik_seed_row0(spread) * TILE_BYTES, r, c, BF16_ONE);
    for (uint32_t h = 0; h < rows; h++)
        put_bf16(seed + fik_seed_select(spread, fik_head_tile(h)) * TILE_BYTES, h, fik_head_row(h), BF16_ONE);
}

/** Head h's sink pieces into the seed: the first max (piece 0, column 0 of each of its rows), and pieces 1 / 2 in
 *  every column of its residue-0 row (the first sum is exp of their sum). */
static void seed_sink(uint32_t seed, uint32_t rows, uint32_t h, const uint32_t piece[kIkPieces])
{
    const uint32_t spread = fik_spread_tiles(rows), t = fik_head_tile(h), row = fik_head_row(h);

    for (uint32_t k = 0; k < kIkResidues; k++)
        put_bf16(seed + t * TILE_BYTES, row + k, 0u, piece[0]);
    for (uint32_t q = 0; q < 2u; q++)
        for (uint32_t col = 0; col < kAttnTileRows; col++)
            put_bf16(seed + fik_seed_sink(spread, t, q) * TILE_BYTES, row, col, piece[1u + q]);
}

/**
 * The plain program's Q (§5): the group's heads' three pieces staged in CB_QSTAGE (each head 3 * dim_tiles tiles,
 * piece-major, the plain decode layout: row query_row), spread into CB_Q's first 3 T D pages.
 */
static bool read_and_spread_q(ftq_context *ctx, const fik_shape *shape, uint32_t x, uint32_t y, uint32_t base)
{
    const fta_shape *b = &shape->base;
    const uint32_t D = b->dim_tiles, pages = kIkPieces * fik_spread_tiles(b->q_rows) * D;
    uint32_t stage;
    uint32_t packed;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_Q, (int32_t)pages, WAIT_MODE))
        return false;
    stage = ft_tensix_cb_write_pointer(CB_QSTAGE);
    packed = ft_tensix_cb_write_pointer(CB_Q);
    if (!read_into(ctx, x, y, base, stage, b->q_rows * kIkPieces * D * TILE_BYTES))
        return false;
    if (!ctx->aborting) {
        zero_words(packed, pages * TILE_BYTES);
        for (uint32_t h = 0; h < b->q_rows; h++)
            for (uint32_t p = 0; p < kIkPieces; p++)
                for (uint32_t dt = 0; dt < D; dt++)
                    for (uint32_t c = 0; c < kAttnTileRows; c++)
                        put_spread(packed + ((fik_head_tile(h) * D + dt) * kIkPieces + p) * TILE_BYTES, h, c,
                                   get_bf16(stage + ((h * kIkPieces + p) * D + dt) * TILE_BYTES, b->query_row, c));
    }
    ft_tensix_cb_push_back(CB_Q, pages);
    return true;
}

/**
 * R and the seed, from the aux operand (resident_ikattn_protocol.h §2, its logical tiles as piece triples): the sink
 * triple and the relative-query triples the group spans, staged in CB_QSTAGE (the Q spread is done with it). R
 * spread (§5): head q_first + h's 16 relative values' pieces, then 1.0 in the mask column of piece 0.
 */
static bool read_aux(ftq_context *ctx, const fik_shape *shape, uint32_t x, uint32_t y, uint32_t base)
{
    const uint32_t stage = ft_tensix_cb_write_pointer(CB_QSTAGE);
    const uint32_t rel_first = aux_rel_first(shape), rows = shape->base.q_rows;
    const uint32_t spread = fik_spread_tiles(rows);
    uint32_t r;
    uint32_t seed;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_R, (int32_t)(kIkPieces * spread), WAIT_MODE) ||
        !ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_SEED, (int32_t)fik_seed_pages(rows), WAIT_MODE))
        return false;
    r = ft_tensix_cb_write_pointer(CB_R);
    seed = ft_tensix_cb_write_pointer(CB_SEED);
    if (!read_into(ctx, x, y, base, stage, kIkPieces * TILE_BYTES) ||
        !read_into(ctx, x, y, base + kIkPieces * rel_first * TILE_BYTES, stage + kIkPieces * TILE_BYTES,
                   kIkPieces * aux_rel_tiles(shape) * TILE_BYTES))
        return false;
    if (!ctx->aborting) {
        zero_words(r, kIkPieces * spread * TILE_BYTES);
        seed_constants(seed, rows);
        for (uint32_t h = 0; h < rows; h++) {
            const uint32_t head = shape->q_first + h;
            /* staged triple 0 is the sink triple, staged triple 1 is aux logical tile rel_first */
            const uint32_t from = stage + kIkPieces * (1u + head / 2u - rel_first + 1u) * TILE_BYTES;
            uint32_t sink[kIkPieces];

            for (uint32_t p = 0; p < kIkPieces; p++) {
                const uint32_t tile = r + (fik_head_tile(h) * kIkPieces + p) * TILE_BYTES;

                for (uint32_t i = 0; i < kIkRelDim; i++)
                    put_spread(tile, h, i, get_bf16(from + p * TILE_BYTES, 0u, (head % 2u) * kIkRelDim + i));
                sink[p] = get_bf16(stage + p * TILE_BYTES, 0u, head);
            }
            put_spread(r + fik_head_tile(h) * kIkPieces * TILE_BYTES, h, kIkMaskColumn, BF16_ONE);
            seed_sink(seed, rows, h, sink);
        }
    }
    ft_tensix_cb_push_back(CB_R, kIkPieces * spread);
    ft_tensix_cb_push_back(CB_SEED, fik_seed_pages(rows));
    return true;
}

/**
 * The bias table's rows for one block (block_tiles * 32 positions from `row`), ONE read into CB_BSTAGE, then two face
 * rows a half row into CB_B: row i of position tile t is piece p tile p * block_tiles + t's logical row i (the row's
 * piece p: 64 B at 64 p, 32 in column half 0, 32 in half 1).
 */
static bool read_bias_block(ftq_context *ctx, const fik_shape *shape, uint32_t x, uint32_t y,
                            uint32_t table, uint32_t row)
{
    const uint32_t tiles = shape->base.block_tiles;
    const uint32_t chunk = fta_chunk_bytes(TILE_BYTES);
    const uint32_t stage = ft_tensix_cb_write_pointer(CB_BSTAGE);
    uint32_t to;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_B, (int32_t)(kIkPieces * tiles), WAIT_MODE))
        return false;
    to = ft_tensix_cb_write_pointer(CB_B);
    if (!read_into(ctx, x, y, table + row * kIkBiasRowBytes, stage,
                   tiles * kAttnTileRows * kIkBiasRowBytes))
        return false;
    if (!ctx->aborting)
        for (uint32_t p = 0; p < kIkPieces; p++)
            for (uint32_t t = 0; t < tiles; t++)
                for (uint32_t i = 0; i < kAttnTileRows; i++)
                    for (uint32_t half = 0; half < 2u; half++)
                        fta_copy_words((uint32_t *)(uintptr_t)(to + (p * tiles + t) * TILE_BYTES +
                                                               fta_chunk_offset(i, half, TILE_BYTES)),
                                       (const uint32_t *)(uintptr_t)(stage +
                                                                     (t * kAttnTileRows + i) * kIkBiasRowBytes +
                                                                     p * kIkBiasPieceBytes + half * chunk),
                                       chunk / 4u);
    ft_tensix_cb_push_back(CB_B, kIkPieces * tiles);
    return true;
}

#ifdef IKATTN_PRE
/* EXACT IEEE ORDER: the data-movement build is -ffast-math, which may reassociate or reciprocate; the pre-ops must be
 * the reference's own sequence of correctly rounded operations (ft_tt_inkling_preop.h), so they are not. */
#pragma GCC push_options
#pragma GCC optimize("no-fast-math")
#include "ft_tt_inkling_preop.h"
#include "resident_ikattn_pre.h"

/** Logical row 0's element `col` of a staged bf16 tile row, as fp32. */
static float tile_value(uint32_t tile, uint32_t col)
{
    return ftp_from_bf16((uint16_t)get_bf16(tile, 0u, col));
}

#define split3 fik_pre_split3

/**
 * PRE mode (resident_ikattn_protocol.h §4). The raw projections land in CB_QSTAGE (q: q_rows * dim_tiles tiles, then
 * k, v: dim_tiles each, r: the group's 1-2 tiles, the sink tile, a global layer's two tap tiles); the constants,
 * the ring and the fp32 work rows in CB_BSTAGE (free until the first bias block). Then R, the seed and Q go into
 * their CBs from the computed values (Q x the header's scale in fp32; three pieces, spread, §5; the raw sink is bf16,
 * so its pieces 1 and 2 are zero), and this position's K / V rows, three pieces, into the cache (a write barrier before any block is read).
 */
static bool pre_ops(ftq_context *ctx, const fik_shape *shape, volatile FTQ_L1_PTR uint32_t *parameters,
                    bool *seeded)
{
    volatile FTQ_L1_PTR uint32_t *ext = parameters + kIkWords;
    const fta_shape *b = &shape->base;
    const uint32_t D = b->dim_tiles, hd = D * kAttnTileRows, rows = b->q_rows, g = ext[kIkxGroup];
    const uint32_t q_x = fta_coord_x(parameters[kIkQCoord]), q_y = fta_coord_y(parameters[kIkQCoord]);
    const uint32_t c_x = fta_coord_x(parameters[kIkConstCoord]), c_y = fta_coord_y(parameters[kIkConstCoord]);
    const uint32_t h_x = fta_coord_x(ext[kIkxHistCoord]), h_y = fta_coord_y(ext[kIkxHistCoord]);
    const uint32_t raw = parameters[kIkQBase], hist_base = ext[kIkxHistBase];
    const uint32_t pre = parameters[kIkConstBase] + ext[kIkxPreOff], kd = ext[kIkxKd], qd = ext[kIkxQd];
    const uint32_t pos = ext[kIkxPos], global = ext[kIkxFlags] & (uint32_t)kIkFlagGlobal;
    const uint32_t conv = kIkConv, rel = b->kv_positions - 1u;
    const uint32_t qst = ft_tensix_cb_write_pointer(CB_QSTAGE), bst = ft_tensix_cb_write_pointer(CB_BSTAGE);
    /* the layout the writer computes too (resident_ikattn_pre.h) */
    const fik_pre_layout l = fik_pre_layout_of(shape, qst, ft_tensix_cb(CB_QSTAGE)->fifo_num_pages * TILE_BYTES, bst,
                                               ft_tensix_cb(CB_BSTAGE)->fifo_num_pages * TILE_BYTES, TILE_BYTES);
    const uint32_t r_first = l.r_first, r_tiles = l.r_tiles;
    const uint32_t t_q = l.t_q, t_k = l.t_k, t_v = l.t_v, t_r = l.t_r, t_sink = l.t_sink, t_tk = l.t_tk, t_tv = l.t_tv;
    float *const hdr = l.hdr, *const kw = l.kw, *const vw = l.vw, *const qs = l.qs, *const rs = l.rs;
    float *const ring = l.ring, *const kp = l.kp, *const ko = l.ko;
    uint16_t *const row16 = l.row16;
    const float *hk[kIkConv - 1];
    volatile FTQ_L1_PTR uint32_t *const roles = parameters + 2u * kIkWords; /* §4c's block (kIkFlagRoles) */
    const uint32_t role = fik_pre_role(shape, parameters);
    float tk[kIkConv];
    const uint32_t seq = ctx->cursor + 1u;
    const bool alone = !shape->batch;
    bool fill = false;
    uint32_t cq, cr, cs, seen;

    if (!fik_pre_layout_fits(&l, qst, TILE_BYTES) || conv != 4u) {
        ftq_abort(ctx, kErrBadParameters);
        fik_pre_post(&l, 0u, seq | kIkPreSyncAbort); /* the writer does no V work for it */
        return false;
    }
    /* the raw projections and the constants */
    if (!read_part(ctx, alone, q_x, q_y, raw + shape->q_first * D * TILE_BYTES, t_q, rows * D * TILE_BYTES) ||
        !read_part(ctx, alone, q_x, q_y, raw + (ext[kIkxK] + g * D) * TILE_BYTES, t_k, D * TILE_BYTES) ||
        !read_part(ctx, alone, q_x, q_y, raw + (ext[kIkxV] + g * D) * TILE_BYTES, t_v, D * TILE_BYTES) ||
        !read_part(ctx, alone, q_x, q_y, raw + (ext[kIkxR] + r_first) * TILE_BYTES, t_r, r_tiles * TILE_BYTES) ||
        !read_part(ctx, alone, q_x, q_y, raw + ext[kIkxSink] * TILE_BYTES, t_sink, TILE_BYTES) ||
        (global && (!read_part(ctx, alone, q_x, q_y, raw + ext[kIkxTk] * TILE_BYTES, t_tk, TILE_BYTES) ||
                    !read_part(ctx, alone, q_x, q_y, raw + ext[kIkxTv] * TILE_BYTES, t_tv, TILE_BYTES))) ||
        !read_part(ctx, alone, c_x, c_y, pre, (uint32_t)(uintptr_t)hdr, kIkPreHeaderBytes) ||
        !read_part(ctx, alone, c_x, c_y, pre + kIkPreHeaderBytes + g * hd * conv * 4u, (uint32_t)(uintptr_t)kw,
                   hd * conv * 4u) ||
        !read_part(ctx, alone, c_x, c_y, pre + kIkPreHeaderBytes + (kd + g * hd) * conv * 4u, (uint32_t)(uintptr_t)vw,
                   hd * conv * 4u) ||
        !read_part(ctx, alone, c_x, c_y, pre + kIkPreHeaderBytes + 2u * kd * conv * 4u + shape->q_first * hd * 4u,
                   (uint32_t)(uintptr_t)qs, rows * hd * 4u) ||
        !read_part(ctx, alone, c_x, c_y, pre + kIkPreHeaderBytes + 2u * kd * conv * 4u + qd * 4u +
                                      shape->q_first * kIkRelDim * 4u,
                   (uint32_t)(uintptr_t)rs, rows * kIkRelDim * 4u) ||
        (pos > 0u && !read_part(ctx, alone, h_x, h_y, hist_base, (uint32_t)(uintptr_t)ring, 6u * hd * 4u))) {
        read_settle(shape);
        fik_pre_post(&l, 0u, seq | kIkPreSyncAbort);
        return false;
    }
    read_settle(shape); /* kIkFlagBatch: the reads above were issued together */
    /* the inputs are in L1 (barriered): the writer's V path starts on them (§4b) */
    fik_pre_post(&l, 0u, ctx->aborting ? seq | kIkPreSyncAbort : seq);
    if (ctx->aborting) { /* as before the split: an aborting descriptor returns true; the writer acks it first */
        (void)fik_pre_wait(ctx, &l, 1u, seq, &seen);
        return true;
    }
    /* §4c: the K row once a group (the K member, or every member without roles), this reader's own Q / R unless it
     * is the K member's (its writer's, fik_pre_q) */
    if (role == kIkRoleAll || role == kIkRoleK) {
        const float qk_clip = hdr[0];

        /* the inputs, widened: k of this group, the taps (v is the writer's) */
        for (uint32_t c = 0; c < hd; c++)
            kp[c] = tile_value(t_k + (c / kAttnTileRows) * TILE_BYTES, c % kAttnTileRows);
        for (uint32_t lag = 0; lag < conv; lag++)
            tk[lag] = global ? tile_value(t_tk, g * conv + lag) : 0.0f;
        /* the ring: logical k = position pos - 3 + k at physical (pos + k) % 3, absent before position 0 */
        for (uint32_t k = 0; k < conv - 1u; k++) {
            const uint32_t phys = (pos + k) % (conv - 1u);
            const int present = pos + k >= conv - 1u;

            hk[k] = present ? ring + phys * hd : 0;
        }
        ftp_conv(kp, kw, hk, conv, hd, global ? tk : 0, ko);
        ftp_clip(ko, 0, hd, qk_clip);
        /* this position's input into the ring, its K row (three pieces) into the cache */
        {
            const uint32_t phys = pos % (conv - 1u);
            const uint32_t k_x = fta_coord_x(parameters[kIkKCoord]), k_y = fta_coord_y(parameters[kIkKCoord]);
            const uint32_t chunk = fta_chunk_bytes(TILE_BYTES);

            ft_tensix_noc_write((uint32_t)(uintptr_t)kp,
                                ft_tensix_noc_address(h_x, h_y, hist_base + phys * hd * 4u), hd * 4u);
            /* row16: piece p of k at 2 p hd (v's at (2 p + 1) hd are the writer's) */
            for (uint32_t c = 0; c < hd; c++) {
                uint16_t pk[kIkPieces];

                split3(ko[c], pk);
                for (uint32_t p = 0; p < kIkPieces; p++)
                    row16[2u * p * hd + c] = pk[p];
            }
            /* a position tile holds its D dim tiles of piece 0, then of piece 1, then of piece 2 (RED kIkRedRoles:
             * the K member's row never written) */
            for (uint32_t p = 0; p < kIkPieces && !(role == kIkRoleK && shape->red_roles); p++)
                for (uint32_t d = 0; d < D; d++)
                    for (uint32_t half = 0; half < 2u; half++) {
                        const uint32_t at = ((rel / kAttnTileRows) * kIkPieces * D + p * D + d) * TILE_BYTES +
                                            fta_chunk_offset(rel % kAttnTileRows, half, TILE_BYTES);
                        const uint32_t from = 2u * p * hd + d * kAttnTileRows + half * (kAttnTileRows / 2u);

                        ft_tensix_noc_write((uint32_t)(uintptr_t)(row16 + from),
                                            ft_tensix_noc_address(k_x, k_y, parameters[kIkKBase] + at), chunk);
                    }
            ft_tensix_noc_write_barrier();
        }
        if (role == kIkRoleK) /* the K row is in the cache (acked): the group's V and Q members may read it */
            fik_pre_post(&l, 2u, roles[kIkyTicket]);
    }
    if (role == kIkRoleK) {
        /* the K member's Q / R are its writer's (§4c): wait for them */
        if (!fik_pre_wait(ctx, &l, 1u, seq, &seen))
            return false;
    } else {
        fik_pre_q(&l, shape, parameters, TILE_BYTES);
    }
    /* Q (x scale in fp32), R and the seed from the pieces, spread (§5) */
    {
        const uint32_t spread = fik_spread_tiles(rows), qpages = kIkPieces * spread * D;

        if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_Q, (int32_t)qpages, WAIT_MODE) ||
            !ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_R, (int32_t)(kIkPieces * spread), WAIT_MODE) ||
            !ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_SEED, (int32_t)fik_seed_pages(rows), WAIT_MODE))
            return false;
        cq = ft_tensix_cb_write_pointer(CB_Q);
        cr = ft_tensix_cb_write_pointer(CB_R);
        cs = ft_tensix_cb_write_pointer(CB_SEED);
        /* kIkFlagOnce: the zeros and the seed's constants stay from the residency's first fill (protocol §3) */
        if (!shape->once || !*seeded) {
            zero_words(cq, qpages * TILE_BYTES);
            zero_words(cr, kIkPieces * spread * TILE_BYTES);
            seed_constants(cs, rows);
            fill = true;
        }
        for (uint32_t h = 0; h < rows; h++) {
            const uint32_t t = fik_head_tile(h);
            /* the raw sink is the projection's bf16: its pieces 1 and 2 are zero, so the first sum is exp(0) = 1 */
            const uint32_t sink[kIkPieces] = {get_bf16(t_sink, 0u, shape->q_first + h), 0u, 0u};

            for (uint32_t i = 0; i < hd; i++)
                for (uint32_t p = 0; p < kIkPieces; p++)
                    put_spread(cq + ((t * D + i / kAttnTileRows) * kIkPieces + p) * TILE_BYTES, h, i % kAttnTileRows,
                               l.qp[(p * rows + h) * hd + i]);
            for (uint32_t i = 0; i < kIkRelDim; i++)
                for (uint32_t p = 0; p < kIkPieces; p++)
                    put_spread(cr + (t * kIkPieces + p) * TILE_BYTES, h, i, l.rp[(p * rows + h) * kIkRelDim + i]);
            put_spread(cr + t * kIkPieces * TILE_BYTES, h, kIkMaskColumn, BF16_ONE);
            if (fill || !shape->red_once) /* RED kIkRedOnce: the sinks kept from the first fill */
                seed_sink(cs, rows, h, sink);
        }
        *seeded = true;
        ft_tensix_cb_push_back(CB_Q, qpages);
        ft_tensix_cb_push_back(CB_R, kIkPieces * spread);
        ft_tensix_cb_push_back(CB_SEED, fik_seed_pages(rows));
    }
    /* the writer's part is done (its V row acked, or the K member's Q / R), CB_QSTAGE free for the gate; §4c: no block
     * is read before the group's K and V rows are both in the cache */
    if (!fik_pre_wait(ctx, &l, 1u, seq, &seen))
        return false;
    if ((role == kIkRoleV || role == kIkRoleQ) &&
        !fik_pre_wait_peer(ctx, &l, roles[kIkyKCoord], 2u, roles[kIkyTicket]))
        return false;
    if ((role == kIkRoleK || role == kIkRoleQ) &&
        !fik_pre_wait_peer(ctx, &l, roles[kIkyVCoord], 3u, roles[kIkyTicket]))
        return false;
    return true;
}
#pragma GCC pop_options
#endif

/* `seeded`: the residency's CB_Q / CB_R / CB_SEED have been filled once (kIkFlagOnce); PRE only. */
static bool read_one_attention(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *parameters, bool *seeded)
{
    const fik_shape shape = fik_decode(parameters);
    const uint32_t q_x = fta_coord_x(parameters[kIkQCoord]);
    const uint32_t q_y = fta_coord_y(parameters[kIkQCoord]);
    const uint32_t k_x = fta_coord_x(parameters[kIkKCoord]);
    const uint32_t k_y = fta_coord_y(parameters[kIkKCoord]);
    const uint32_t v_x = fta_coord_x(parameters[kIkVCoord]);
    const uint32_t v_y = fta_coord_y(parameters[kIkVCoord]);
    const uint32_t c_x = fta_coord_x(parameters[kIkConstCoord]);
    const uint32_t c_y = fta_coord_y(parameters[kIkConstCoord]);
    const uint32_t table = parameters[kIkConstBase] + kIkConstTiles * TILE_BYTES;
    const uint32_t depth = kIkPieces * shape.base.block_tiles * shape.base.dim_tiles; /* a block's K / V tiles */

    if (!descriptor_is_executable(ctx, &shape)) {
        ftq_abort(ctx, ctx->error);
        return false;
    }
#ifdef IKATTN_PRE
    if (!pre_ops(ctx, &shape, parameters, seeded) || !read_constants(ctx, &shape, c_x, c_y, parameters[kIkConstBase]))
        return false;
#else
    (void)seeded;
    if (!read_and_spread_q(ctx, &shape, q_x, q_y, parameters[kIkQBase]) ||
        !read_aux(ctx, &shape, q_x, q_y, parameters[kIkAuxBase]) ||
        !read_constants(ctx, &shape, c_x, c_y, parameters[kIkConstBase]))
        return false;
#endif
    /* CB_Q cycles fik_q_pages pages a descriptor, gated or not, so Q always starts the ring and the compute's
     * indexed read of the gate never runs past its end: the gate strip's group tiles after Q's pieces (CB_QSTAGE is
     * free again), or an empty push. */
    if (shape.gated) {
        volatile FTQ_L1_PTR uint32_t *ext = parameters + kIkWords;

        if (!read_and_pack_q(ctx, &shape, fik_gate_x(ext[kIkxFlags]), fik_gate_y(ext[kIkxFlags]),
                             ext[kIkxGateBase] + shape.q_first * shape.base.dim_tiles * TILE_BYTES))
            return false;
    } else {
        if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_Q, (int32_t)shape.base.dim_tiles, WAIT_MODE))
            return false;
        ft_tensix_cb_push_back(CB_Q, shape.base.dim_tiles);
    }
    for (uint32_t block = 0; block < shape.base.blocks; block++) {
        const uint32_t at = shape.block0 + block; /* the window's block (block0: the kIkRedLive red only) */

        if (!read_block(ctx, CB_K, k_x, k_y, parameters[kIkKBase], at * depth, depth) ||
            !read_bias_block(ctx, &shape, c_x, c_y, table,
                             shape.bias_row0 + at * shape.base.block_tiles * kAttnTileRows) ||
            !read_block(ctx, CB_V, v_x, v_y, parameters[kIkVBase], at * depth, depth))
            return false;
    }
    return !ctx->aborting;
}

void kernel_main(void)
{
    ftq_context ctx;
    bool running = true, seeded = false;

    ftq_context_init(&ctx);
    ftq_status_set(&ctx, kStateBoot);
    ctx.control[kFieldState] = kStateBoot;

    if (!ftq_check_control(&ctx)) {
        ctx.control[kFieldError] = ctx.error;
        ctx.control[kFieldState] = kStateExit;
        ftq_status_set(&ctx, kStateExit);
        return;
    }
    /* RESUME rather than restart (resident_matmul_reader.c). */
    if (ctx.control[kFieldTail] != ctx.control[kFieldCompletedCount]) {
        ctx.error = kErrBadParameters;
        ctx.control[kFieldError] = ctx.error;
        ctx.control[kFieldState] = kStateExit;
        ftq_status_set(&ctx, kStateExit);
        return;
    }
    ctx.cursor = ctx.control[kFieldCompletedCount];

    while (running) {
        if (!ftq_wait_for_work(&ctx, kFieldHead))
            break;

        ctx.aborting = false;
        ftq_status_set(&ctx, kStateExec);
        if (!ftq_precondition_wait(&ctx)) {
            running = false;
            continue;
        }

        volatile FTQ_L1_PTR uint32_t *descriptor = ftq_descriptor(&ctx);
        const uint32_t opcode = descriptor[kDescOpcode];
        bool done;

        ctx.control[kFieldLastOpcode] = opcode;
        ftq_status_opcode(&ctx, opcode);

        if (opcode == kOpAttention) {
            ftq_status_set(&ctx, kStateCbReserveBack);
            done = read_one_attention(&ctx, ftq_parameters(descriptor), &seeded);
            ftq_status_set(&ctx, kStateExec);
            if (!done)
                running = false;
        } else if (opcode == kOpNop) {
            done = true;
        } else if (opcode == kOpStop) {
            done = true;
            running = false;
        } else {
            ctx.error = kErrBadOpcode;
            done = false;
            running = false;
        }

        if (done) {
            ctx.cursor++;
            ctx.control[kFieldTail] = ctx.cursor;
        }
    }

    ft_tensix_noc_read_barrier();
    ft_tensix_noc_write_barrier();
    ctx.control[kFieldError] = ctx.error;
    ctx.control[kFieldState] = kStateExit;
    ftq_status_set(&ctx, kStateExit);
}
