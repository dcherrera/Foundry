/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file resident_matmul_amc.h
 * @brief The prefill grid's PIPELINED A-MULTICAST reader loop (resident_matmul_amc_protocol.h):
 *   one descriptor, as the group's LEADER or as a RECEIVER.
 *
 *   ONE SOURCE, TWO BUILDS. resident_matmul_reader.c includes it under -DFT_RTRIAD_GRID_AMC=1
 *   after its own headers; tests/test_grid_amc.c includes it after a host model of the same
 *   names (CB records and pushes, NoC reads, multicasts, atomics, barriers) and runs it on
 *   simulated cores. So the code the test passes is the code the card runs. The includer
 *   provides: ftq_context / ftq_abort / ftq_cb_reserve_back_stoppable, the ft_tensix_* CB and
 *   NoC calls named below, ft_bh_l1_cache_invalidate, the kErr* codes and CB_IN0, CB_IN1,
 *   IN0_TILE_BYTES and WAIT_MODE. L1 words go through FTAMC_L1_WORD so the host can map them.
 *
 * THE BLOCK ORDER IS read_matmul_pipelined()'s at MB = 1: block -> (mt, nt, kt), K innermost,
 *   `depth` A tiles and `depth * NB` B pages a block, two chunks a ring. Per block b:
 *
 *   LEADER    wait A(b),B(b) landed -> wait every receiver's ready word >= blocks so far ->
 *             multicast A(b) from its own chunk to the same address on every receiver ->
 *             flush (payload left; also frees the counter word) -> stage arrivals ->
 *             multicast it into every receiver's arrival word -> reserve both chunks (its
 *             compute popped b-1) -> issue A(b+1),B(b+1) under the other trid -> push b
 *   RECEIVER  reserve both chunks (compute popped b-1, so chunk b+1 is free) -> issue B(b+1)
 *             -> announce b+1 (atomic +1 on its ready word on the leader) -> wait B(b) landed ->
 *             wait arrival >= this block's number -> push b
 *
 *   The multicast of b goes out as soon as A(b) has landed and every receiver has freed the
 *   chunk, BEFORE the leader waits on its own compute, so a receiver's next block can arrive
 *   while it computes this one. A receiver announces block 0 at the start of a descriptor.
 *
 * @status New (plan 3F.7 / U.3). Leader and receiver loops; host-tested.
 * @issues None
 * @todo None
 */
#ifndef RESIDENT_MATMUL_AMC_H
#define RESIDENT_MATMUL_AMC_H

#include <stdbool.h>
#include <stdint.h>

#include "resident_matmul_amc_protocol.h"
#include "resident_matmul_multicast_protocol.h"

#ifndef FTAMC_L1_WORD
#define FTAMC_L1_WORD(address) (*(volatile uint32_t *)(uintptr_t)(address))
#endif

/** A grid core's place in its group, fixed for the residency (runtime-arg tail), plus the two
 *  cumulative counters the descriptors advance. */
typedef struct ftamc_link {
    uint32_t role;            /**< FT_TT_RESIDENT_COOP_ROLE_LEADER or _RECEIVER */
    uint32_t leader_x, leader_y;
    uint32_t ready_address;   /**< on the leader: receiver i adds 1 a block at + i * stride */
    uint32_t arrival_address; /**< on every member: the leader multicasts `arrivals` here */
    uint32_t counter_address; /**< on the leader: the staged arrival value */
    uint32_t receiver_count;
    uint32_t receiver_index;  /**< a receiver's own ready word */
    uint32_t packet_count;    /**< <= FT_TT_RESIDENT_COOP_MAX_GROUPS packed rectangles */
    uint32_t packet[FT_TT_RESIDENT_COOP_MAX_GROUPS];
    uint32_t tag_address;         /**< on every member: the descriptor tag lands here */
    uint32_t tag_staging_address; /**< on the leader: the staged tag */
    uint32_t spin_limit;
    volatile const uint32_t *stop_flag;
    uint32_t arrivals;    /**< blocks multicast (leader) or taken (receiver) this residency */
    uint32_t ready_need;  /**< leader: the count every ready word must reach for the next block */
    uint32_t descriptors; /**< AMC descriptors begun this residency */
} ftamc_link;

/** One AMC descriptor's shape, from its parameter words and a1 (stash). */
typedef struct ftamc_shape {
    uint32_t tile_rows, tile_inner, tile_cols, depth, column_block;
    uint32_t a_x, a_y, a_base; /**< read by the leader only */
    uint32_t b_x, b_y, b_base; /**< this core's own panel (DRAM or its stash) */
    uint32_t b_tile_bytes;
    bool skip_payload; /**< RED: announce without sending */
} ftamc_shape;

/** Wait until the local word at `address` reaches `target` (wrap-safe), or equals it when
 *  `exact`. OK, or the multicast header's STOPPED / WAIT_TIMEOUT. */
static inline int ftamc_wait_word(const ftamc_link *link, uint32_t address, uint32_t target,
                                  bool exact)
{
    uint32_t spins = 0u;

    for (;;) {
        uint32_t value;

        ft_bh_l1_cache_invalidate();
        value = FTAMC_L1_WORD(address);
        if (exact ? value == target : ftamc_counter_reached(value, target))
            return FT_TENSIX_MULTICAST_OK;
        if (*link->stop_flag != 0u)
            return FT_TENSIX_MULTICAST_ERROR_STOPPED;
        if (++spins >= link->spin_limit)
            return FT_TENSIX_MULTICAST_ERROR_WAIT_TIMEOUT;
    }
}

/** A failed wait: a host that asked is not a fault; an expired bound is. */
static inline void ftamc_wait_failed(ftq_context *ctx, int code)
{
    ftq_abort(ctx, code == FT_TENSIX_MULTICAST_ERROR_STOPPED ? kErrNone : kErrCoopRendezvous);
}

/** Issue block `block`'s reads into the given chunks: A's `depth` tiles of row mt (leader
 *  only) and `depth` B tiles of each of the block's columns, column-major. */
static inline void ftamc_issue_block(const ftamc_shape *shape, uint32_t block, uint32_t a_write,
                                     uint32_t b_write, bool read_a)
{
    const uint32_t blocks_per_tile = shape->tile_inner / shape->depth;
    const uint32_t column_blocks = (shape->tile_cols + shape->column_block - 1u) /
                                   shape->column_block;
    const uint32_t kt = (block % blocks_per_tile) * shape->depth;
    const uint32_t pass = block / blocks_per_tile;
    const uint32_t mt = pass / column_blocks;
    const uint32_t nt = (pass % column_blocks) * shape->column_block;
    const uint32_t left = shape->tile_cols - nt;
    const uint32_t columns = left < shape->column_block ? left : shape->column_block;

    if (read_a)
        ft_tensix_noc_read(ft_tensix_noc_address(shape->a_x, shape->a_y,
                                                 shape->a_base +
                                                     (mt * shape->tile_inner + kt) * IN0_TILE_BYTES),
                           a_write, shape->depth * IN0_TILE_BYTES);
    for (uint32_t column = 0; column < columns; column++)
        ft_tensix_noc_read(ft_tensix_noc_address(shape->b_x, shape->b_y,
                                                 shape->b_base + ((nt + column) * shape->tile_inner +
                                                                  kt) * shape->b_tile_bytes),
                           b_write + column * shape->depth * shape->b_tile_bytes,
                           shape->depth * shape->b_tile_bytes);
}

/**
 * LEADER: multicast local `source` to `address` on every packet's rectangle — `bytes` of
 * payload, or (bytes == 0) the 4-byte word at `source` on the register-write buffer. False =
 * aborted (kErrCoopIssue: the kernel refused its own rectangle or alignment).
 */
static inline bool ftamc_multicast(ftq_context *ctx, const ftamc_link *link, uint32_t source,
                                   uint32_t address, uint32_t bytes)
{
    for (uint32_t p = 0; p < link->packet_count; p++) {
        const uint32_t packed = link->packet[p];
        uint64_t destination;
        int code = ft_tensix_multicast_address(
            ftcoop_rectangle_x_low(packed), ftcoop_rectangle_y_low(packed),
            ftcoop_rectangle_x_high(packed), ftcoop_rectangle_y_high(packed), address,
            &destination);

        if (code == FT_TENSIX_MULTICAST_OK)
            code = bytes != 0u
                       ? ft_tensix_noc_write_multicast(source, destination, bytes,
                                                       ftcoop_rectangle_destinations(packed))
                       : ft_tensix_noc_semaphore_set_multicast(
                             source, destination, ftcoop_rectangle_destinations(packed));
        if (code != FT_TENSIX_MULTICAST_OK) {
            ftq_abort(ctx, kErrCoopIssue);
            return false;
        }
    }
    return true;
}

/** LEADER: send the A chunk at `a_write` (`bytes`) once every receiver has freed it, then
 *  announce it. False = aborted. */
static inline bool ftamc_leader_send(ftq_context *ctx, ftamc_link *link, uint32_t a_write,
                                     uint32_t bytes, bool skip_payload)
{
    int code;

    link->ready_need++;
    for (uint32_t r = 0; r < link->receiver_count; r++) {
        code = ftamc_wait_word(link, link->ready_address + r * FT_TT_RESIDENT_AMC_READY_STRIDE,
                               link->ready_need, false);
        if (code != FT_TENSIX_MULTICAST_OK) {
            ftamc_wait_failed(ctx, code);
            return false;
        }
    }
    if (!skip_payload && !ftamc_multicast(ctx, link, a_write, a_write, bytes))
        return false;
    /* Blackhole: payload and semaphore use different command FIFOs; without this a receiver
     * can see the arrival before the bytes. It also covers the PREVIOUS block's counter
     * multicast, which is what makes restaging the counter word below safe. */
    ft_tensix_noc_writes_flushed_barrier();
    link->arrivals++;
    FTAMC_L1_WORD(link->counter_address) = link->arrivals;
    return ftamc_multicast(ctx, link, link->counter_address, link->arrival_address, 0u);
}

/**
 * Agree on WHICH descriptor this is before any block moves. The leader multicasts
 * ftamc_descriptor_tag(its AMC descriptor count, column blocks, block total); a receiver waits for the
 * tag it computes itself before it announces block 0, so the leader cannot pass block 0 —
 * and so cannot send the next tag — until every receiver has checked this one. A group whose
 * descriptor streams disagree (an extra AMC descriptor on one core, or different block
 * counts) then times out on this wait — a refusal — instead of one core taking the next
 * descriptor's A for this one. The previous tag was flushed with its descriptor.
 */
static inline bool ftamc_agree_descriptor(ftq_context *ctx, ftamc_link *link,
                                          uint32_t column_blocks, uint32_t total)
{
    const uint32_t tag = ftamc_descriptor_tag(++link->descriptors, column_blocks, total);
    int code;

    if (link->role == FT_TT_RESIDENT_COOP_ROLE_LEADER) {
        FTAMC_L1_WORD(link->tag_staging_address) = tag;
        return ftamc_multicast(ctx, link, link->tag_staging_address, link->tag_address, 0u);
    }
    code = ftamc_wait_word(link, link->tag_address, tag, true);
    if (code != FT_TENSIX_MULTICAST_OK) {
        ftamc_wait_failed(ctx, code);
        return false;
    }
    return true;
}

/** RECEIVER: tell the leader one more chunk is free. */
static inline void ftamc_receiver_announce(const ftamc_link *link)
{
    ft_tensix_noc_semaphore_increment(
        ft_tensix_noc_address(link->leader_x, link->leader_y,
                              link->ready_address +
                                  link->receiver_index * FT_TT_RESIDENT_AMC_READY_STRIDE),
        1u);
}

/** RECEIVER: wait for the next block's arrival. False = aborted. */
static inline bool ftamc_receiver_take(ftq_context *ctx, ftamc_link *link)
{
    const int code = ftamc_wait_word(link, link->arrival_address, ++link->arrivals, false);

    if (code != FT_TENSIX_MULTICAST_OK) {
        ftamc_wait_failed(ctx, code);
        return false;
    }
    return true;
}

/** The chunk after `address` in CB `cb`, wrapped (two chunks a ring). */
static inline uint32_t ftamc_next_chunk(uint32_t cb, uint32_t address, uint32_t pages)
{
    uint32_t next = address + pages * ft_tensix_cb(cb)->fifo_page_size;

    if (next >= ft_tensix_cb(cb)->fifo_limit)
        next -= ft_tensix_cb(cb)->fifo_size;
    return next;
}

/**
 * Is CB_IN0 where every member of the group must be: a ring of exactly two `a_pages` chunks
 * with the write pointer on its base? Checked before this core takes part in anything, so a
 * core whose ring drifted refuses instead of letting a multicast land in the chunk its
 * compute is still reading (the group then times out: a refusal, never a wrong answer).
 */
static inline bool ftamc_ring_is_aligned(uint32_t a_pages)
{
    const ft_tensix_cb_interface *in0 = ft_tensix_cb(CB_IN0);

    return in0->fifo_size == 2u * a_pages * in0->fifo_page_size &&
           ft_tensix_cb_write_pointer(CB_IN0) == in0->fifo_limit - in0->fifo_size;
}

/**
 * One AMC descriptor. True if every block was read and pushed; false if a wait was abandoned
 * (the descriptor is not retired and the host re-arms the residency, which resets both
 * counters and every rendezvous word).
 */
static inline bool ftamc_read_descriptor(ftq_context *ctx, ftamc_link *link,
                                         const ftamc_shape *shape)
{
    const bool leader = link->role == FT_TT_RESIDENT_COOP_ROLE_LEADER;
    const uint32_t a_pages = shape->depth;
    const uint32_t b_pages = shape->depth * shape->column_block;
    const uint32_t column_blocks =
        (shape->tile_cols + shape->column_block - 1u) / shape->column_block;
    const uint32_t total = shape->tile_rows * column_blocks * (shape->tile_inner / shape->depth);
    uint32_t a_write, b_write, trid = 1u;
    bool ok = true;

    if (!ftamc_ring_is_aligned(a_pages)) {
        ftq_abort(ctx, kErrCoopWritePointer);
        return false;
    }
    if (!ftamc_agree_descriptor(ctx, link, column_blocks, total))
        return false;
    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_IN0, (int32_t)a_pages, WAIT_MODE) ||
        !ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_IN1, (int32_t)b_pages, WAIT_MODE))
        return false;
    a_write = ft_tensix_cb_write_pointer(CB_IN0);
    b_write = ft_tensix_cb_write_pointer(CB_IN1);
    ft_tensix_noc_read_set_trid(trid);
    ftamc_issue_block(shape, 0u, a_write, b_write, leader);
    if (!leader)
        ftamc_receiver_announce(link);

    for (uint32_t block = 0; ok && block < total; block++) {
        const bool more = block + 1u < total;

        if (leader) {
            ft_tensix_noc_read_barrier_trid(trid);
            ok = ftamc_leader_send(ctx, link, a_write, a_pages * IN0_TILE_BYTES,
                                   shape->skip_payload);
        }
        if (ok && more) {
            ok = ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_IN0, (int32_t)(2u * a_pages),
                                               WAIT_MODE) &&
                 ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_IN1, (int32_t)(2u * b_pages),
                                               WAIT_MODE);
            if (ok) {
                ft_tensix_noc_read_set_trid(trid ^ 3u);
                ftamc_issue_block(shape, block + 1u, ftamc_next_chunk(CB_IN0, a_write, a_pages),
                                  ftamc_next_chunk(CB_IN1, b_write, b_pages), leader);
                if (!leader)
                    ftamc_receiver_announce(link);
            }
        }
        if (ok && !leader) {
            ft_tensix_noc_read_barrier_trid(trid);
            ok = ftamc_receiver_take(ctx, link);
        }
        if (!ok)
            break;
        ft_tensix_cb_push_back(CB_IN0, (int32_t)a_pages);
        ft_tensix_cb_push_back(CB_IN1, (int32_t)b_pages);
        a_write = ft_tensix_cb_write_pointer(CB_IN0);
        b_write = ft_tensix_cb_write_pointer(CB_IN1);
        trid ^= 3u;
    }
    /* Nothing outstanding across a descriptor boundary: reads, the leader's multicasts and
     * the receivers' announcements. */
    ft_tensix_noc_read_barrier();
    ft_tensix_noc_read_set_trid(0u);
    ft_tensix_noc_writes_flushed_barrier();
    ft_tensix_noc_write_barrier();
    ft_tensix_noc_atomic_barrier();
    return ok && !ctx->aborting;
}

#endif /* RESIDENT_MATMUL_AMC_H */
