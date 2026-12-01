/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ingottt_probe_dataflow.c
 * @brief IngotTT P2 probe, the data movers: what the matmul reader pays to stream IngotTT E2
 *   weights (convert/ft_tt_ingottt.h) into Bfp8_b super pages instead of plain Bfp8_b tiles.
 *   One binary on BRISC (NoC 0) and NCRISC (NoC 1). A block is `depth` K-tiles of `nb` adjacent
 *   columns (the decode reader's shape: resident_matmul_reader.c reads NB columns of depth tiles a
 *   block, the next block issued before waiting on this one):
 *     0  L1 rebuild   `repeats` passes rebuilding the strip in L1 into page heads (no NoC)
 *     1  control      today's reader: nb reads of depth x 1088 B a block, two blocks in flight
 *     2  super        the IngotTT reader: the nb column strips of a column group (records + bases +
 *                     escapes, contiguous in the payload) in ONE read into a two-slot group ring
 *                     (prefetched a group ahead), then nb reads of depth x 1024 B datums a block,
 *                     each to its column's page + depth*64 (the super page: [depth x 64 B
 *                     exponents][depth x 1024 B datums]), two blocks in flight. Rebuild of the
 *                     exponent heads: 0 none, 1 the reader, after issuing the NEXT block's reads
 *                     (disjoint bytes, so it overlaps the DRAM wait), 2 NCRISC (mode 4) through two
 *                     L1 counters, 3 split: the reader rebuilds tiles k < depth/2 of each column,
 *                     NCRISC the rest
 *     3  verify       mode 2 with rebuild 1, every page written back to DRAM as plain tiles
 *     4  consumer     NCRISC side of rebuild 2 / 3: wait `landed`, rebuild, publish `freed`
 *     5  idle
 *   Every wait is bounded: a stall writes error 1 into the status block and returns.
 *
 * Runtime args: 0 mode  1 tile rows (Kt)  2 tile cols (Nt)  3 repeats  4 strip ring (2 slots of nb
 *   strips)  5 pages (ring x nb x depth x 1088, 64-aligned)  6 ring blocks  7 dram x  8 dram y
 *   9 payload base  10 plain base  11 out base  12 status  13 depth  14 rebuild  15 counters (two L1
 *   words)  16 strip slot bytes  17 index (L1 copy of the payload's strip index, Nt + 1 words of 8 B)
 *   18 datum offset in the payload  19 nb (columns a block, divides Nt, <= PROBE_MAX_NB)
 * Status words: 0 magic  1 start  2 end  3 tiles  4 error  5 escapes seen
 * Compile-time arg 0: 1 builds the RED rebuild (one offset bit dropped).
 *
 * @status New 2026-12-01 (IngotTT P2). Round 3: decode-shaped blocks, plain-access rebuild.
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_dataflow.h"
#include "ingottt_rebuild_tile.h"

#define PROBE_STATUS_MAGIC 0x54544950u /* "PITT" */
#define PROBE_RED (ft_tensix_compile_time_arg(0) == 1u ? 1u : 0u)
#define PROBE_MAX_NB 16u
#define STRIP_TRID 3u

enum { kSpinLimit = 200000000 };

typedef struct probe_args {
    uint32_t mode, kt, nt, repeats, strip_ring, pages, ring, depth, rebuild, slot_bytes, index, nb;
    uint64_t payload, plain, out;
    uint32_t datum_offset;
    volatile uint32_t *counters, *status;
} probe_args;

static uint32_t strip_offset(const probe_args *a, uint32_t column)
{
    return ((const volatile uint32_t *)(unsigned long)a->index)[2u * column]; /* < 4 GiB: low word */
}

static uint32_t records_bytes(const probe_args *a)
{
    return (a->kt + 3u) / 4u * 64u;
}

/** Where a mover is in a strip's escape list: the escapes among rows [0, row) of strip `strip`. */
typedef struct escape_cursor {
    uint32_t strip, row, ordinal;
} escape_cursor;

/**
 * Rebuild tiles [k0, k1) of the block at row `kt0` of strip id `s` (its bytes at `strip`) into the exponent heads
 * at `pages`. The escape ordinal advances incrementally (one base load a tile, as the real reader would pay).
 */
static uint32_t rebuild_tiles(const probe_args *a, escape_cursor *cursor, uint32_t s, uint32_t strip, uint32_t kt0,
                              uint32_t k0, uint32_t k1, uint32_t pages)
{
    const uint8_t *bases = (const uint8_t *)(unsigned long)(strip + records_bytes(a));
    const uint32_t escapes = strip + records_bytes(a) + ((a->kt + 63u) & ~63u);
    uint32_t seen = 0;

    if (cursor->strip != s || cursor->row > kt0 + k0) {
        cursor->strip = s;
        cursor->row = 0u;
        cursor->ordinal = 0u;
    }
    for (; cursor->row < kt0 + k0; cursor->row++)
        cursor->ordinal += bases[cursor->row] == 0u;
    for (uint32_t k = k0; k < k1; k++) {
        const uint32_t base = bases[kt0 + k];
        uint32_t *out = (uint32_t *)(unsigned long)(pages + k * INGOTTT_EXPONENT_BYTES);

        if (base != 0u) {
            ingottt_rebuild_exponents((const uint32_t *)(unsigned long)(strip + (kt0 + k) * INGOTTT_OFFSET_BYTES), base,
                                      out, PROBE_RED);
        } else {
            ingottt_copy_exponents((const uint32_t *)(unsigned long)(escapes + cursor->ordinal * INGOTTT_EXPONENT_BYTES),
                                   out);
            cursor->ordinal++;
            seen++;
        }
    }
    cursor->row = kt0 + k1;
    return seen;
}

/** Spin until `*word >= target` (wrap-safe). 0 when reached, 1 on the spin limit. */
static uint32_t wait_at_least(const volatile uint32_t *word, uint32_t target)
{
    for (uint32_t spins = 0; spins < (uint32_t)kSpinLimit; spins++) {
        ft_bh_l1_cache_invalidate();
        if ((int32_t)(*word - target) >= 0)
            return 0u;
    }
    return 1u;
}

/** Where block g sits: column group G (first column column0), row kt0 and ring slot. Advanced a block at a
 *  time, so the hot loop has no divisions (the reader would not pay them either). */
typedef struct block_at {
    uint32_t group, column0, kt0, slot;
} block_at;

static void block_next(const probe_args *a, block_at *at)
{
    at->kt0 += a->depth;
    if (at->kt0 == a->kt) {
        at->kt0 = 0u;
        at->group++;
        at->column0 = at->column0 + a->nb == a->nt ? 0u : at->column0 + a->nb;
    }
    at->slot = at->slot + 1u == a->ring ? 0u : at->slot + 1u;
}

/** Column j's page block (depth tiles) of the block at `at`. */
static uint32_t column_pages(const probe_args *a, const block_at *at, uint32_t j)
{
    return a->pages + (at->slot * a->nb + j) * a->depth * INGOTTT_TILE_BYTES;
}

static uint32_t group_slot(const probe_args *a, uint32_t group)
{
    return a->strip_ring + (group & 1u) * a->nb * a->slot_bytes;
}

/** The nb strips of a column group are contiguous in the payload: one read. */
static void issue_group(const probe_args *a, uint32_t group)
{
    const uint32_t groups = a->nt / a->nb, column0 = (group % groups) * a->nb, start = strip_offset(a, column0);

    ft_tensix_noc_read_set_trid(STRIP_TRID);
    ft_tensix_noc_read(a->payload + start, group_slot(a, group), strip_offset(a, column0 + a->nb) - start);
}

/** A mover's view of the group being rebuilt: each column strip's L1 address. */
typedef struct group_view {
    uint32_t group, strip[PROBE_MAX_NB];
} group_view;

static void group_view_load(const probe_args *a, group_view *v, const block_at *at)
{
    const uint32_t slot = group_slot(a, at->group), start = strip_offset(a, at->column0);

    v->group = at->group;
    for (uint32_t j = 0; j < a->nb; j++)
        v->strip[j] = slot + strip_offset(a, at->column0 + j) - start;
}

/** Tiles [k0, k1) of every column of the block at `at`. */
static uint32_t rebuild_block(const probe_args *a, escape_cursor *cursors, group_view *v, const block_at *at,
                              uint32_t k0, uint32_t k1)
{
    uint32_t seen = 0;

    if (v->group != at->group)
        group_view_load(a, v, at);
    for (uint32_t j = 0; j < a->nb; j++)
        seen += rebuild_tiles(a, &cursors[j], at->group * a->nb + j, v->strip[j], at->kt0, k0, k1,
                              column_pages(a, at, j));
    ingottt_rebuild_fence();
    return seen;
}

static void issue_datums(const probe_args *a, const block_at *at, uint32_t trid)
{
    ft_tensix_noc_read_set_trid(trid);
    for (uint32_t j = 0; j < a->nb; j++)
        ft_tensix_noc_read(a->payload + a->datum_offset +
                               ((uint64_t)(at->column0 + j) * a->kt + at->kt0) * INGOTTT_DATUM_BYTES,
                           column_pages(a, at, j) + a->depth * INGOTTT_EXPONENT_BYTES, a->depth * INGOTTT_DATUM_BYTES);
}

/** The super pages of a block back to DRAM as plain tiles (verify only). */
static void write_back(const probe_args *a, const block_at *at)
{
    for (uint32_t j = 0; j < a->nb; j++) {
        const uint32_t pages = column_pages(a, at, j);

        for (uint32_t k = 0; k < a->depth; k++) {
            const uint64_t tile = (uint64_t)(at->column0 + j) * a->kt + at->kt0 + k;

            ft_tensix_noc_write(pages + k * INGOTTT_EXPONENT_BYTES, a->out + tile * INGOTTT_TILE_BYTES,
                                INGOTTT_EXPONENT_BYTES);
            ft_tensix_noc_write(pages + a->depth * INGOTTT_EXPONENT_BYTES + k * INGOTTT_DATUM_BYTES,
                                a->out + tile * INGOTTT_TILE_BYTES + INGOTTT_EXPONENT_BYTES, INGOTTT_DATUM_BYTES);
        }
    }
    ft_tensix_noc_write_barrier();
}

/** How many tiles of each column of a block the reader rebuilds itself. */
static uint32_t reader_tiles(const probe_args *a)
{
    return a->rebuild == 1u ? a->depth : a->rebuild == 3u ? a->depth / 2u : 0u;
}

/**
 * Mode 2 (and 3). Returns tiles streamed; errors go to status[4].
 * Per block g: issue block g+1's datum reads first (two blocks in flight, as in the control), publish g to the
 * consumer, rebuild the reader's share of g while both blocks land, then wait for g's datums.
 */
static uint32_t run_super(const probe_args *a, uint32_t write)
{
    const uint32_t per_group = a->kt / a->depth, groups = a->nt / a->nb * a->repeats, total = groups * per_group;
    const uint32_t mine = reader_tiles(a), consumer = a->rebuild >= 2u;
    escape_cursor cursors[PROBE_MAX_NB];
    group_view view; /* strips filled on the first block (group differs); no memset in these images */
    block_at at = {0u, 0u, 0u, 0u};
    uint32_t escapes = 0;

    view.group = UINT32_MAX;
    for (uint32_t j = 0; j < a->nb; j++)
        cursors[j] = (escape_cursor){UINT32_MAX, 0u, 0u};
    issue_group(a, 0u);
    ft_tensix_noc_read_barrier_trid(STRIP_TRID);
    if (groups > 1u)
        issue_group(a, 1u);
    issue_datums(a, &at, 1u);
    for (uint32_t g = 0; g < total; g++) {
        block_at next = at;

        block_next(a, &next);
        if (g + 1u < total) {
            /* the consumer must be done with the block that last used next's slot */
            if (consumer && g + 1u >= a->ring && wait_at_least(&a->counters[1], g + 2u - a->ring)) {
                a->status[4] = 1u;
                break;
            }
            issue_datums(a, &next, 1u + ((g + 1u) & 1u));
        }
        if (consumer)
            a->counters[0] = g + 1u; /* the consumer may rebuild block g (its group has landed) */
        if (mine)
            escapes += rebuild_block(a, cursors, &view, &at, 0u, mine);
        if (g + 1u < total && next.group != at.group) { /* the next block opens a group: it must have landed */
            ft_tensix_noc_read_barrier_trid(STRIP_TRID);
            if (consumer && wait_at_least(&a->counters[1], g + 1u)) {
                a->status[4] = 1u; /* the consumer still reads the slot being refilled */
                break;
            }
            if (next.group + 1u < groups)
                issue_group(a, next.group + 1u);
        }
        ft_tensix_noc_read_barrier_trid(1u + (g & 1u));
        if (write)
            write_back(a, &at);
        at = next;
    }
    ft_tensix_noc_read_barrier();
    ft_tensix_noc_read_set_trid(0u);
    if (consumer && a->status[4] == 0u && wait_at_least(&a->counters[1], total))
        a->status[4] = 1u;
    a->status[5] = escapes;
    return a->status[4] ? 0u : total * a->nb * a->depth;
}

/** Mode 4: NCRISC rebuilds what the reader's mode 2 published (tiles [first, depth) of each column). */
static uint32_t run_consumer(const probe_args *a)
{
    const uint32_t per_group = a->kt / a->depth, total = a->nt / a->nb * a->repeats * per_group;
    const uint32_t first = a->rebuild == 3u ? a->depth / 2u : 0u;
    escape_cursor cursors[PROBE_MAX_NB];
    group_view view; /* strips filled on the first block (group differs); no memset in these images */
    block_at at = {0u, 0u, 0u, 0u};
    uint32_t escapes = 0;

    view.group = UINT32_MAX;
    for (uint32_t j = 0; j < a->nb; j++)
        cursors[j] = (escape_cursor){UINT32_MAX, 0u, 0u};
    for (uint32_t g = 0; g < total; g++) {
        if (wait_at_least(&a->counters[0], g + 1u)) {
            a->status[4] = 1u;
            return 0u;
        }
        escapes += rebuild_block(a, cursors, &view, &at, first, a->depth);
        a->counters[1] = g + 1u;
        block_next(a, &at);
    }
    a->status[5] = escapes;
    return total * a->nb * (a->depth - first);
}

/** Mode 1: today's reader shape, nb reads of `depth` whole tiles a block, the next block issued first. */
static uint32_t run_control(const probe_args *a)
{
    const uint32_t total = a->kt / a->depth * (a->nt / a->nb) * a->repeats, bytes = a->depth * INGOTTT_TILE_BYTES;
    block_at at = {0u, 0u, 0u, 0u};

    ft_tensix_noc_read_set_trid(1u);
    for (uint32_t j = 0; j < a->nb; j++)
        ft_tensix_noc_read(a->plain + ((uint64_t)j * a->kt) * INGOTTT_TILE_BYTES, column_pages(a, &at, j), bytes);
    for (uint32_t g = 0; g < total; g++) {
        block_at next = at;

        block_next(a, &next);
        if (g + 1u < total) {
            ft_tensix_noc_read_set_trid(1u + ((g + 1u) & 1u));
            for (uint32_t j = 0; j < a->nb; j++)
                ft_tensix_noc_read(a->plain + ((uint64_t)(next.column0 + j) * a->kt + next.kt0) * INGOTTT_TILE_BYTES,
                                   column_pages(a, &next, j), bytes);
        }
        ft_tensix_noc_read_barrier_trid(1u + (g & 1u));
        at = next;
    }
    ft_tensix_noc_read_barrier();
    ft_tensix_noc_read_set_trid(0u);
    return total * a->nb * a->depth;
}

/** Mode 0: the strip already in ring slot 0; rebuild its blocks `repeats` times into `ring` blocks of
 *  exponent heads (depth x 64 B each, no datums: L1 -> L1 rebuild cost alone). */
static uint32_t run_l1_rebuild(const probe_args *a)
{
    const uint32_t per_strip = a->kt / a->depth;
    escape_cursor cursor = {UINT32_MAX, 0u, 0u};
    uint32_t escapes = 0, slot = 0;

    for (uint32_t r = 0; r < a->repeats; r++)
        for (uint32_t b = 0; b < per_strip; b++) {
            escapes += rebuild_tiles(a, &cursor, 0u, a->strip_ring, b * a->depth, 0u, a->depth,
                                     a->pages + slot * a->depth * INGOTTT_EXPONENT_BYTES);
            slot = slot + 1u == a->ring ? 0u : slot + 1u;
        }
    ingottt_rebuild_fence();
    a->status[5] = escapes;
    return a->repeats * per_strip * a->depth;
}

void kernel_main(void)
{
    probe_args a;
    uint32_t done = 0;

    a.mode = ft_tensix_runtime_arg(0);
    a.kt = ft_tensix_runtime_arg(1);
    a.nt = ft_tensix_runtime_arg(2);
    a.repeats = ft_tensix_runtime_arg(3);
    a.strip_ring = ft_tensix_runtime_arg(4);
    a.pages = ft_tensix_runtime_arg(5);
    a.ring = ft_tensix_runtime_arg(6);
    a.payload = ft_tensix_noc_address(ft_tensix_runtime_arg(7), ft_tensix_runtime_arg(8), ft_tensix_runtime_arg(9));
    a.plain = ft_tensix_noc_address(ft_tensix_runtime_arg(7), ft_tensix_runtime_arg(8), ft_tensix_runtime_arg(10));
    a.out = ft_tensix_noc_address(ft_tensix_runtime_arg(7), ft_tensix_runtime_arg(8), ft_tensix_runtime_arg(11));
    a.status = (volatile uint32_t *)(unsigned long)ft_tensix_runtime_arg(12);
    a.depth = ft_tensix_runtime_arg(13);
    a.rebuild = ft_tensix_runtime_arg(14);
    a.counters = (volatile uint32_t *)(unsigned long)ft_tensix_runtime_arg(15);
    a.slot_bytes = ft_tensix_runtime_arg(16);
    a.index = ft_tensix_runtime_arg(17);
    a.datum_offset = ft_tensix_runtime_arg(18);
    a.nb = ft_tensix_runtime_arg(19);
    a.status[4] = 0u;
    a.status[5] = 0u;
    if (a.mode != 5u && (a.depth == 0u || a.ring < 2u || a.kt % a.depth != 0u || a.nt == 0u || a.nb == 0u ||
                         a.nb > PROBE_MAX_NB || a.nt % a.nb != 0u))
        a.mode = 6u; /* malformed: report, never stream */
    a.status[1] = ft_bh_wall_clock_low();
    if (a.mode == 0u)
        done = run_l1_rebuild(&a);
    else if (a.mode == 1u)
        done = run_control(&a);
    else if (a.mode == 2u)
        done = run_super(&a, 0u);
    else if (a.mode == 3u)
        done = run_super(&a, 1u);
    else if (a.mode == 4u)
        done = run_consumer(&a);
    else if (a.mode == 6u)
        a.status[4] = 2u;
    a.status[2] = ft_bh_wall_clock_low();
    ft_tensix_noc_write_barrier();
    a.status[3] = done;
    a.status[0] = PROBE_STATUS_MAGIC;
}
