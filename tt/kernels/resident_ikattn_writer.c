/* SPDX-License-Identifier: AGPL-3.0-or-later */
/**
 * @file resident_ikattn_writer.c
 * @brief Writer third of the BIASED, SINKED flash-decode attention triad (`ikattn`,
 *   resident_ikattn_protocol.h): resident_attention_writer.c's decode scatter and completion
 *   publishing, over the ikattn parameter words (q_rows, query_row from word 0, dim_tiles from
 *   word 1's byte 0, the output at words 14 / 15).
 *
 * Compile-time args: 0 CB_OUT index  1 tile size in bytes  2 wait mode; the `ikattn_pre` program (-DIKATTN_PRE)
 *   also 3 CB_QSTAGE  4 CB_BSTAGE (the reader's staging, where its V path reads, resident_ikattn_protocol.h §4b)
 * Runtime args: the ten of resident_queue_protocol.h, identical on all five processors
 *
 * Build (NCRISC, NoC 1): as resident_attention_writer.c; `ikattn_pre`: WRITER_CTARGS=16,2048,1,13,15.
 *
 * @status New 2026-12-18 (Inkling p150 attention on the card).
 * @issues None
 * @todo None
 */

#include <stdbool.h>
#include <stdint.h>

#include "ft_tensix_dataflow.h"
#include "resident_busy_clock.h"
#include "resident_group_pull.h"
#include "resident_queue_protocol.h"
#include "resident_ikattn_protocol.h"

#define CB_OUT ft_tensix_compile_time_arg(0)
#define TILE_BYTES ft_tensix_compile_time_arg(1)
#define WAIT_MODE ft_tensix_compile_time_arg(2)

#ifdef IKATTN_PRE
#define CB_QSTAGE ft_tensix_compile_time_arg(3)
#define CB_BSTAGE ft_tensix_compile_time_arg(4)
/* EXACT IEEE ORDER, as the reader's pre-ops (the data-movement build is -ffast-math). */
#pragma GCC push_options
#pragma GCC optimize("no-fast-math")
#include "ft_tt_inkling_preop.h"
#include "resident_ikattn_pre.h"

/**
 * The writer's part of this PRE descriptor beside the reader's: wait for the reader's staged inputs, run it (unless
 * the reader aborted the descriptor first), post it done (sync word 1) with its writes acked. Its part: the V path
 * (§4b), or under §4c's roles the V member's V path (then the V row's ticket in its sync word 3), the K member's
 * Q / R (fik_pre_q), nothing on the Q member. false: the wait was stopped or ran out of its bound (the descriptor is
 * aborted).
 */
static bool pre_v(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *parameters)
{
    const fik_shape shape = fik_decode(parameters);
    const uint32_t qst = ft_tensix_cb_write_pointer(CB_QSTAGE), bst = ft_tensix_cb_write_pointer(CB_BSTAGE);
    const fik_pre_layout l = fik_pre_layout_of(&shape, qst, ft_tensix_cb(CB_QSTAGE)->fifo_num_pages * TILE_BYTES, bst,
                                               ft_tensix_cb(CB_BSTAGE)->fifo_num_pages * TILE_BYTES, TILE_BYTES);
    const uint32_t seq = ctx->cursor + 1u;
    uint32_t seen = 0u;

    if (!fik_pre_wait(ctx, &l, 0u, seq, &seen))
        return false;
    if ((seen & kIkPreSyncAbort) == 0u && fik_pre_layout_fits(&l, qst, TILE_BYTES)) {
        const uint32_t role = fik_pre_role(&shape, parameters);
        volatile FTQ_L1_PTR uint32_t *const roles = parameters + 2u * kIkWords;

        ft_bh_l1_cache_invalidate(); /* the reader's NoC reads landed in L1 after any line this processor holds */
        if (role == kIkRoleAll || role == kIkRoleV)
            fik_pre_v(&l, &shape, parameters, TILE_BYTES);
        if (role == kIkRoleV) /* the V row is in the cache (fik_pre_v acked it): the K and Q members may read it */
            fik_pre_post(&l, 3u, roles[kIkyTicket]);
        if (role == kIkRoleK)
            fik_pre_q(&l, &shape, parameters, TILE_BYTES);
    }
    fik_pre_post(&l, 1u, seq);
    return true;
}
#pragma GCC pop_options
#endif
/**
 * Scatter one output tile: row h of the tile becomes the query row of destination tile
 * `h * dim_tiles + dim_tile`.
 *
 * @return false if a length came out zero -- a REFUSAL, never a skipped write
 *         (resident_attention_protocol.h §6)
 */
static bool scatter_one_tile(const fta_shape *shape, uint32_t source, uint32_t x, uint32_t y,
                             uint32_t base, uint32_t dim_tile)
{
    const uint32_t chunk = fta_chunk_bytes(TILE_BYTES);

    if (!fta_length_is_issuable(chunk))
        return false;

    for (uint32_t p = 0; p < shape->positions; p++) {
        for (uint32_t head = 0; head < shape->q_rows; head++) {
            const uint32_t destination_tile = (head * shape->dim_tiles + dim_tile) * TILE_BYTES;

            for (uint32_t half = 0; half < 2u; half++) {
                ft_tensix_noc_write(source + fta_chunk_offset(p * shape->q_rows + head, half,
                                                              TILE_BYTES),
                                    ft_tensix_noc_address(x, y,
                                                          base + destination_tile +
                                                          fta_chunk_offset(shape->query_row + p,
                                                                           half, TILE_BYTES)),
                                    chunk);
            }
        }
    }
    ft_tensix_noc_write_barrier();
    return true;
}

/**
 * The writer half of one ATTENTION descriptor: `dim_tiles` tiles, scattered.
 *
 * One tile is waited for at a time, so nothing here depends on several circular-buffer
 * pages being contiguous -- which is what lets CB_OUT be double-buffered without the
 * block-prefetch invariant applying to it (§5 is about the PRODUCER's block size).
 *
 * @return true if the whole descriptor was written; false if a wait was abandoned
 */
static bool write_one_attention(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *parameters)
{
    const fik_shape ik = fik_decode(parameters);
    const fta_shape shape = ik.base;
    const uint32_t x = fta_coord_x(parameters[kIkOutCoord]);
    const uint32_t y = fta_coord_y(parameters[kIkOutCoord]);
    const uint32_t base = parameters[kIkOutBase];

    if (!fik_shape_is_valid(&ik) || TILE_BYTES == 0u) {
        ftq_abort(ctx, kErrBadParameters);
        return false;
    }

    for (uint32_t dt = 0; dt < shape.dim_tiles; dt++) {
        const bool have_tile = ftq_cb_wait_front_stoppable(ctx, (int32_t)CB_OUT, 1, WAIT_MODE);

        if (have_tile) {
            if (!scatter_one_tile(&shape, ft_tensix_cb_read_pointer(CB_OUT), x, y, base, dt)) {
                ftq_abort(ctx, kErrBadParameters);
                ft_tensix_cb_pop_front(CB_OUT, 1);
                return false;
            }
        }
        ft_tensix_cb_pop_front(CB_OUT, 1);
    }
    return !ctx->aborting;
}

void kernel_main(void)
{
    ftq_context ctx;
    uint32_t completed;
    bool running = true;

    ftq_context_init(&ctx);
    ftq_status_set(&ctx, kStateBoot);

    if (!ftq_check_control(&ctx)) {
        ftq_status_set(&ctx, kStateExit);
        return;
    }

    completed = ctx.control[kFieldCompletedCount];
    ctx.cursor = completed;

    while (running) {
        // FETCH on `head`, so the writer drains the output CB while the reader is still
        // filling the input ones. Publishing waits on `tail`, below.
        if (!ftq_wait_for_work(&ctx, kFieldHead))
            break;

        ctx.aborting = false;
        ftq_status_set(&ctx, kStateExec);
        const uint32_t busy_started = ftq_busy_pickup(&ctx);

        volatile FTQ_L1_PTR uint32_t *descriptor = ftq_descriptor(&ctx);
        const uint32_t opcode = descriptor[kDescOpcode];
        const uint32_t token = descriptor[kDescToken];
        const uint32_t group_sequence = descriptor[kDescA5];
        bool done = true;

        ftq_status_opcode(&ctx, opcode);
        if (opcode == kOpAttention) {
            ftq_status_set(&ctx, kStateCbWaitFront);
#ifdef IKATTN_PRE
            done = pre_v(&ctx, ftq_parameters(descriptor)) && write_one_attention(&ctx, ftq_parameters(descriptor));
#else
            done = write_one_attention(&ctx, ftq_parameters(descriptor));
#endif
            ftq_status_set(&ctx, kStateExec);
        } else if (opcode == kOpStop) {
            running = false;
        }

        if (!done) {
            running = false;
            continue;
        }

        // THE PRECONDITION, and the only place it belongs: the reader must have finished
        // this descriptor before its completion is published.
        if (!ftq_wait_until_reaches(&ctx, kFieldTail, ctx.cursor + 1u)) {
            running = false;
            continue;
        }

        ctx.cursor++;
        /* S1 GROUP PULL (resident_group_pull.h): on member 0 of a split descriptor, a3 names
         * the members and a4 the sequence they must reach; it publishes only after every one
         * of them has. a3 = 0 (every unsplit descriptor) skips it. */
        {
            const uint32_t pull = descriptor[kDescA3];

            if (opcode == kOpAttention && (pull & ~kGroupPullFlags) > 1u &&
                (pull & kPullRedSkip) == 0u &&
                !ftq_group_pull(&ctx, pull & ~kGroupPullFlags, descriptor[kDescA4])) {
                running = false;
                continue;
            }
        }
        // The done-sequence a member 0 pull reads (control word 56), before the count.
        ctx.control[kFieldGroupDone] = group_sequence;
        ftq_busy_publish(&ctx, busy_started); /* control words 12-15 (resident_busy_clock.h) */
        // Token before count: a host that sees the count is entitled to trust the token it
        // reads next. Both are plain stores from ONE in-order RISC-V.
        ctx.control[kFieldCompletedToken] = token;
        ctx.control[kFieldCompletedCount] = ++completed;
        ftq_group_post(&ctx, group_sequence, token);
    }

    // The writer does NOT touch kFieldError or kFieldState: the reader owns those, and one
    // writer per word is the whole ordering argument.
    ftq_status_set(&ctx, kStateExit);
}
