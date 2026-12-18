/* SPDX-License-Identifier: AGPL-3.0-or-later */
/**
 * @file resident_ikattn_reader.c
 * @brief Reader third of the BIASED, SINKED flash-decode attention triad (`ikattn`,
 *   resident_ikattn_protocol.h): the plain decode reader's packed Q, constants and K / V blocks
 *   (resident_attention_reader.c), plus the packed relative query R, the three seed tiles (the
 *   sinks as the first running max, 1 as the first sum, a zero output), and per block the bias
 *   table's rows for that block's positions, staged with one read and scattered into face
 *   layout.
 *
 * Compile-time args:
 *   0 CB_Q  1 CB_K  2 CB_V  3 CB_CONST  4 CB_QSTAGE (reader-private)  5 tile bytes (2048)
 *   6 wait mode  7 CB_R  8 CB_B  9 CB_SEED  10 CB_BSTAGE (reader-private)
 * Runtime args: the ten of resident_queue_protocol.h, identical on all five processors
 *
 * Build (BRISC, NoC 0): as resident_attention_reader.c with CTARGS=0,1,2,3,13,2048,1,17,18,19,15.
 *
 * @status New 2026-12-18 (Inkling p150 attention on the card).
 * @issues None
 * @todo None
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

/** Aux tiles one descriptor stages: the sink tile and the relative-query tiles its heads span. */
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
    const uint32_t depth = b->block_tiles * b->dim_tiles;
    const uint32_t k_pages = ft_tensix_cb(CB_K)->fifo_num_pages;
    const uint32_t v_pages = ft_tensix_cb(CB_V)->fifo_num_pages;
    const uint32_t b_pages = ft_tensix_cb(CB_B)->fifo_num_pages;
    const uint32_t tile_count = b->padded_tiles * b->dim_tiles;
    uint32_t stage_needed = b->q_rows * b->dim_tiles;

    if (!fik_shape_is_valid(shape) || TILE_BYTES == 0u || depth == 0u) {
        ctx->error = kErrBadParameters;
        return false;
    }
    if (stage_needed < 1u + aux_rel_tiles(shape))
        stage_needed = 1u + aux_rel_tiles(shape);
    if (k_pages == 0u || v_pages == 0u || ft_tensix_cb(CB_Q)->fifo_num_pages < b->dim_tiles ||
        ft_tensix_cb(CB_CONST)->fifo_num_pages < kAttnCbConstPages ||
        ft_tensix_cb(CB_QSTAGE)->fifo_num_pages < stage_needed ||
        ft_tensix_cb(CB_R)->fifo_num_pages != 1u ||
        ft_tensix_cb(CB_SEED)->fifo_num_pages != kIkSeedPages ||
        ft_tensix_cb(CB_BSTAGE)->fifo_num_pages < b->block_tiles)
        ctx->error = kErrBadParameters;
    else if (depth > k_pages || (k_pages % depth) != 0u || (tile_count % k_pages) != 0u)
        ctx->error = kErrBadParameters;
    else if (depth > v_pages || (v_pages % depth) != 0u || (tile_count % v_pages) != 0u)
        ctx->error = kErrBadParameters;
    else if (b->block_tiles > b_pages || (b_pages % b->block_tiles) != 0u ||
             (b->padded_tiles % b_pages) != 0u)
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
    if (!read_into(ctx, x, y, base + kAttnConstScalerTile * TILE_BYTES, write, 2u * TILE_BYTES) ||
        !read_into(ctx, x, y, base + fta_tail_slot_source_tile(&shape->base) * TILE_BYTES,
                   write + kAttnCbConstTailMask * TILE_BYTES, TILE_BYTES) ||
        !read_into(ctx, x, y, base + kAttnConstMaskTile * TILE_BYTES,
                   write + kAttnCbConstDeadMask * TILE_BYTES, TILE_BYTES))
        return false;
    ft_tensix_cb_push_back(CB_CONST, kAttnCbConstPages);
    return true;
}

/** The packed Q: row h of tile dt is head q_first + h's dim tile dt (the plain decode pack). */
static bool read_and_pack_q(ftq_context *ctx, const fik_shape *shape, uint32_t x, uint32_t y,
                            uint32_t base)
{
    const fta_shape *b = &shape->base;
    const uint32_t chunk = fta_chunk_bytes(TILE_BYTES);
    uint32_t stage;
    uint32_t packed;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_Q, (int32_t)b->dim_tiles, WAIT_MODE))
        return false;
    stage = ft_tensix_cb_write_pointer(CB_QSTAGE);
    packed = ft_tensix_cb_write_pointer(CB_Q);
    if (!read_into(ctx, x, y, base, stage, b->q_rows * b->dim_tiles * TILE_BYTES))
        return false;
    if (!ctx->aborting)
        for (uint32_t dt = 0; dt < b->dim_tiles; dt++)
            for (uint32_t head = 0; head < b->q_rows; head++)
                for (uint32_t half = 0; half < 2u; half++)
                    fta_copy_words((uint32_t *)(uintptr_t)(packed + dt * TILE_BYTES +
                                                           fta_chunk_offset(head, half, TILE_BYTES)),
                                   (const uint32_t *)(uintptr_t)(stage +
                                                                 (head * b->dim_tiles + dt) * TILE_BYTES +
                                                                 fta_chunk_offset(b->query_row, half,
                                                                                  TILE_BYTES)),
                                   chunk / 4u);
    ft_tensix_cb_push_back(CB_Q, b->dim_tiles);
    return true;
}

static void zero_words(uint32_t address, uint32_t bytes)
{
    volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)address;

    for (uint32_t i = 0; i < bytes / 4u; i++)
        p[i] = 0u;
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

/**
 * R and the seed tiles, from the aux operand (resident_ikattn_protocol.h §2): the sink tile and
 * the relative-query tiles the group spans, staged in CB_QSTAGE (the Q pack is done with it).
 * R row h = head q_first + h's 16 relative values, then 1.0 in the mask column. Seed: the sinks
 * in column 0 of the max tile, 1.0 in column 0 of the sum tile, a zero tile.
 */
static bool read_aux(ftq_context *ctx, const fik_shape *shape, uint32_t x, uint32_t y, uint32_t base)
{
    const uint32_t stage = ft_tensix_cb_write_pointer(CB_QSTAGE);
    const uint32_t rel_first = aux_rel_first(shape);
    uint32_t r;
    uint32_t seed;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_R, 1, WAIT_MODE) ||
        !ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_SEED, (int32_t)kIkSeedPages, WAIT_MODE))
        return false;
    r = ft_tensix_cb_write_pointer(CB_R);
    seed = ft_tensix_cb_write_pointer(CB_SEED);
    if (!read_into(ctx, x, y, base, stage, TILE_BYTES) ||
        !read_into(ctx, x, y, base + rel_first * TILE_BYTES, stage + TILE_BYTES,
                   aux_rel_tiles(shape) * TILE_BYTES))
        return false;
    if (!ctx->aborting) {
        zero_words(r, TILE_BYTES);
        zero_words(seed, kIkSeedPages * TILE_BYTES);
        for (uint32_t h = 0; h < shape->base.q_rows; h++) {
            const uint32_t head = shape->q_first + h;
            /* staged tile 0 is the sink tile, staged tile 1 is aux tile rel_first */
            const uint32_t from = stage + (1u + (1u + head / 2u - rel_first)) * TILE_BYTES +
                                  fta_chunk_offset(0u, head % 2u, TILE_BYTES);

            fta_copy_words((uint32_t *)(uintptr_t)(r + fta_chunk_offset(h, 0u, TILE_BYTES)),
                           (const uint32_t *)(uintptr_t)from, fta_chunk_bytes(TILE_BYTES) / 4u);
            put_bf16(r, h, kIkMaskColumn, BF16_ONE);
            put_bf16(seed + kIkSeedMax * TILE_BYTES, h, 0u, get_bf16(stage, 0u, head));
            put_bf16(seed + kIkSeedSum * TILE_BYTES, h, 0u, BF16_ONE);
        }
    }
    ft_tensix_cb_push_back(CB_R, 1);
    ft_tensix_cb_push_back(CB_SEED, kIkSeedPages);
    return true;
}

/**
 * The bias table's rows for one block (block_tiles * 32 positions from `row`), ONE read into
 * CB_BSTAGE, then two face rows a table row into CB_B: row i of position tile t is tile t's
 * logical row i, its first 32 B in column half 0 and its second in half 1.
 */
static bool read_bias_block(ftq_context *ctx, const fik_shape *shape, uint32_t x, uint32_t y,
                            uint32_t table, uint32_t row)
{
    const uint32_t tiles = shape->base.block_tiles;
    const uint32_t chunk = fta_chunk_bytes(TILE_BYTES);
    const uint32_t stage = ft_tensix_cb_write_pointer(CB_BSTAGE);
    uint32_t to;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_B, (int32_t)tiles, WAIT_MODE))
        return false;
    to = ft_tensix_cb_write_pointer(CB_B);
    if (!read_into(ctx, x, y, table + row * kIkBiasRowBytes, stage,
                   tiles * kAttnTileRows * kIkBiasRowBytes))
        return false;
    if (!ctx->aborting)
        for (uint32_t t = 0; t < tiles; t++)
            for (uint32_t i = 0; i < kAttnTileRows; i++)
                for (uint32_t half = 0; half < 2u; half++)
                    fta_copy_words((uint32_t *)(uintptr_t)(to + t * TILE_BYTES +
                                                           fta_chunk_offset(i, half, TILE_BYTES)),
                                   (const uint32_t *)(uintptr_t)(stage +
                                                                 (t * kAttnTileRows + i) * kIkBiasRowBytes +
                                                                 half * chunk),
                                   chunk / 4u);
    ft_tensix_cb_push_back(CB_B, tiles);
    return true;
}

static bool read_one_attention(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *parameters)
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
    const uint32_t depth = shape.base.block_tiles * shape.base.dim_tiles;

    if (!descriptor_is_executable(ctx, &shape)) {
        ftq_abort(ctx, ctx->error);
        return false;
    }
    if (!read_and_pack_q(ctx, &shape, q_x, q_y, parameters[kIkQBase]) ||
        !read_aux(ctx, &shape, q_x, q_y, parameters[kIkAuxBase]) ||
        !read_constants(ctx, &shape, c_x, c_y, parameters[kIkConstBase]))
        return false;
    for (uint32_t block = 0; block < shape.base.blocks; block++) {
        if (!read_block(ctx, CB_K, k_x, k_y, parameters[kIkKBase], block * depth, depth) ||
            !read_bias_block(ctx, &shape, c_x, c_y, table,
                             shape.bias_row0 + block * shape.base.block_tiles * kAttnTileRows) ||
            !read_block(ctx, CB_V, v_x, v_y, parameters[kIkVBase], block * depth, depth))
            return false;
    }
    return !ctx->aborting;
}

void kernel_main(void)
{
    ftq_context ctx;
    bool running = true;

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
            done = read_one_attention(&ctx, ftq_parameters(descriptor));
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
