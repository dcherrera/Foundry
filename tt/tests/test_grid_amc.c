/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_grid_amc.c
 * @brief The prefill grid's pipelined A-multicast (kernels/resident_matmul_amc.h), off hardware:
 *   the kernel's OWN loop run on simulated Tensix cores, one reader thread and one compute
 *   thread per core, against a host model of the CB records, NoC reads, multicasts, atomics
 *   and barriers it calls.
 *
 * WHAT "BIT-IDENTICAL" MEANS HERE. The compute thread on the card is unchanged; it multiplies
 *   whatever CB_IN0/CB_IN1 hold, in push order. So the AMC reader is exact iff every chunk the
 *   compute pops holds the bytes the solo pipelined reader would have put there: A tiles
 *   (mt, kt..kt+depth) and the core's own B tiles (nt+c, kt..kt+depth), in the solo block
 *   order. The model compute checks exactly that for every chunk, twice (before and after a
 *   random delay, so a chunk overwritten while it is still in use is caught too).
 *
 * TWO DELIVERY MODES, because a NoC transfer may land at any time between issue and its
 *   barrier: EAGER (bytes land at issue: catches a chunk reused too early) and LATE (reads
 *   land at their barrier, multicasts at the next flush: catches bytes used before their
 *   barrier, or a source overwritten before it left).
 *
 * CASES: a 1+3 group and a 1+6 group (two packets) over several descriptor shapes with solo
 *   descriptors between, in both modes; then the refusals — a receiver whose ring drifted
 *   (kErrCoopWritePointer, nothing corrupted), descriptor streams that disagree (the tag
 *   wait refuses), and a stop during a wait (no error). RED: `RED=skip_payload` must FAIL
 *   (receivers then compute stale A); `make -f Makefile.gridamc mutants` builds the kernel
 *   header mutants listed there, each of which must FAIL.
 *
 * NO CARD. Runs on the Mac.
 */
#define _DEFAULT_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ft_tt_test_report.h"

/* ======================== the host model of the names the kernel header uses ============== */

#define FT_TENSIX_MULTICAST_OK 0
#define FT_TENSIX_MULTICAST_ERROR_RECTANGLE (-4)
#define FT_TENSIX_MULTICAST_ERROR_WAIT_TIMEOUT (-5)
#define FT_TENSIX_MULTICAST_ERROR_STOPPED (-6)

enum { kErrNone = 0, kErrCbWaitTimeout = 6, kErrBadParameters = 7, kErrCoopWritePointer = 9,
       kErrCoopRendezvous = 10, kErrCoopIssue = 11 };

#define CB_IN0 0u
#define CB_IN1 1u
#define IN0_TILE_BYTES 2048u
#define WAIT_MODE 1u

#define L1_BYTES 0x180000u
#define DRAM_BYTES (8u << 20)
#define MAX_CORES 8u
#define DRAM_X 0u
#define DRAM_Y 0u
#define PENDING_MAX 1024u

typedef struct ftq_context {
    bool aborting;
    uint32_t error;
    _Atomic uint32_t *stop;
} ftq_context;

typedef struct ft_tensix_cb_interface {
    uint32_t fifo_size, fifo_limit, fifo_page_size, fifo_num_pages;
    uint32_t fifo_read_pointer, fifo_write_pointer;
    _Atomic uint32_t received, acked;
} ft_tensix_cb_interface;

/** One deferred transfer (LATE mode): copy `bytes` from `source` to `destination`. */
typedef struct pending_copy {
    uint8_t *destination;
    const uint8_t *source;
    uint32_t bytes;
    uint32_t trid; /* reads: their id; multicasts: 0 */
} pending_copy;

typedef struct sim_core {
    uint32_t x, y;
    uint8_t *l1;
    ft_tensix_cb_interface cb[2];
    _Atomic uint32_t stop;
    uint32_t trid;
    pending_copy reads[PENDING_MAX], writes[PENDING_MAX];
    uint32_t read_count, write_count;
} sim_core;

static sim_core g_cores[MAX_CORES];
static uint32_t g_core_count;
static uint8_t *g_dram;
static bool g_late;
static _Thread_local sim_core *g_self;

#define FTAMC_L1_WORD(address) (*(_Atomic uint32_t *)(void *)(g_self->l1 + (address)))

static uint8_t *sim_endpoint(uint32_t x, uint32_t y, uint32_t address)
{
    if (x == DRAM_X && y == DRAM_Y)
        return g_dram + address;
    for (uint32_t i = 0; i < g_core_count; i++)
        if (g_cores[i].x == x && g_cores[i].y == y)
            return g_cores[i].l1 + address;
    fprintf(stderr, "NoC access to (%u,%u): no such endpoint\n", x, y);
    abort();
}

static void sim_queue(pending_copy *queue, uint32_t *count, uint8_t *destination,
                      const uint8_t *source, uint32_t bytes, uint32_t trid)
{
    if (!g_late) {
        memcpy(destination, source, bytes);
        return;
    }
    if (*count == PENDING_MAX) {
        fprintf(stderr, "pending queue full\n");
        abort();
    }
    queue[(*count)++] = (pending_copy){ destination, source, bytes, trid };
}

/** Land every queued copy (all, or only reads tagged `trid` when `only_trid`). */
static void sim_land(pending_copy *queue, uint32_t *count, bool only_trid, uint32_t trid)
{
    uint32_t kept = 0;

    for (uint32_t i = 0; i < *count; i++) {
        if (only_trid && queue[i].trid != trid) {
            queue[kept++] = queue[i];
            continue;
        }
        memcpy(queue[i].destination, queue[i].source, queue[i].bytes);
    }
    *count = kept;
    atomic_thread_fence(memory_order_seq_cst);
}

/** One spin of a host wait: a fence, and a real yield only now and then (macOS's sched_yield
 *  depresses the thread, which makes a yield per spin crawl). */
static void sim_spin(void)
{
    static _Thread_local uint32_t spins;

    atomic_thread_fence(memory_order_seq_cst);
    if ((++spins & 255u) == 0u)
        sched_yield();
}

static void ft_bh_l1_cache_invalidate(void) { sim_spin(); }

static ft_tensix_cb_interface *ft_tensix_cb(uint32_t cb) { return &g_self->cb[cb]; }
static uint32_t ft_tensix_cb_write_pointer(uint32_t cb) { return g_self->cb[cb].fifo_write_pointer; }

static void ft_tensix_cb_push_back(int32_t cb, int32_t pages)
{
    ft_tensix_cb_interface *record = &g_self->cb[cb];

    record->fifo_write_pointer += (uint32_t)pages * record->fifo_page_size;
    if (record->fifo_write_pointer == record->fifo_limit)
        record->fifo_write_pointer -= record->fifo_size;
    atomic_fetch_add(&record->received, (uint32_t)pages);
}

static void ftq_abort(ftq_context *ctx, uint32_t reason)
{
    ctx->aborting = true;
    if (reason != kErrNone && ctx->error == kErrNone)
        ctx->error = reason;
}

static bool ftq_cb_reserve_back_stoppable(ftq_context *ctx, int32_t cb, int32_t pages,
                                          uint32_t mode)
{
    ft_tensix_cb_interface *record = &g_self->cb[cb];
    uint32_t spins = 0;

    (void)mode;
    if (ctx->aborting)
        return false;
    while (record->fifo_num_pages - (atomic_load(&record->received) - atomic_load(&record->acked)) <
           (uint32_t)pages) {
        sim_spin();
        if (atomic_load(ctx->stop) != 0u) {
            ftq_abort(ctx, kErrNone);
            return false;
        }
        if (++spins > 2000000000u) {
            ftq_abort(ctx, kErrCbWaitTimeout);
            return false;
        }
    }
    return true;
}

static uint64_t ft_tensix_noc_address(uint32_t x, uint32_t y, uint32_t address)
{
    return ((uint64_t)x << 48) | ((uint64_t)y << 40) | address;
}

static void ft_tensix_noc_read(uint64_t source, uint32_t destination, uint32_t bytes)
{
    sim_queue(g_self->reads, &g_self->read_count, g_self->l1 + destination,
              sim_endpoint((uint32_t)(source >> 48) & 0xFFu, (uint32_t)(source >> 40) & 0xFFu,
                           (uint32_t)source),
              bytes, g_self->trid);
}

static void ft_tensix_noc_read_set_trid(uint32_t trid) { g_self->trid = trid; }

static void ft_tensix_noc_read_barrier_trid(uint32_t trid)
{
    sim_land(g_self->reads, &g_self->read_count, true, trid);
}

static void ft_tensix_noc_read_barrier(void) { sim_land(g_self->reads, &g_self->read_count, false, 0u); }

/** The rectangle rides in the high bits like the hardware's multicast address. */
static int ft_tensix_multicast_address(uint32_t x_low, uint32_t y_low, uint32_t x_high,
                                       uint32_t y_high, uint32_t address, uint64_t *out)
{
    if (x_low > x_high || y_low > y_high || x_high > 63u || y_high > 63u)
        return FT_TENSIX_MULTICAST_ERROR_RECTANGLE;
    *out = ((uint64_t)x_low << 58) | ((uint64_t)y_low << 52) | ((uint64_t)x_high << 46) |
           ((uint64_t)y_high << 40) | address;
    return FT_TENSIX_MULTICAST_OK;
}

/** Every simulated core inside the rectangle except the sender; returns how many. */
static uint32_t sim_rectangle_cores(uint64_t destination, sim_core **out)
{
    const uint32_t x_low = (uint32_t)(destination >> 58) & 63u, y_low = (uint32_t)(destination >> 52) & 63u;
    const uint32_t x_high = (uint32_t)(destination >> 46) & 63u, y_high = (uint32_t)(destination >> 40) & 63u;
    uint32_t n = 0;

    for (uint32_t i = 0; i < g_core_count; i++) {
        sim_core *core = &g_cores[i];

        if (core != g_self && core->x >= x_low && core->x <= x_high && core->y >= y_low &&
            core->y <= y_high)
            out[n++] = core;
    }
    return n;
}

static int ft_tensix_noc_write_multicast(uint32_t source, uint64_t destination, uint32_t bytes,
                                         uint32_t count)
{
    sim_core *targets[MAX_CORES];
    const uint32_t n = sim_rectangle_cores(destination, targets);

    if (n != count)
        return FT_TENSIX_MULTICAST_ERROR_RECTANGLE;
    for (uint32_t i = 0; i < n; i++)
        sim_queue(g_self->writes, &g_self->write_count, targets[i]->l1 + (uint32_t)destination,
                  g_self->l1 + source, bytes, 0u);
    return FT_TENSIX_MULTICAST_OK;
}

static int ft_tensix_noc_semaphore_set_multicast(uint32_t source, uint64_t destination,
                                                 uint32_t count)
{
    sim_core *targets[MAX_CORES];
    const uint32_t n = sim_rectangle_cores(destination, targets);
    const uint32_t value = atomic_load((_Atomic uint32_t *)(void *)(g_self->l1 + source));

    if (n != count)
        return FT_TENSIX_MULTICAST_ERROR_RECTANGLE;
    for (uint32_t i = 0; i < n; i++)
        atomic_store((_Atomic uint32_t *)(void *)(targets[i]->l1 + (uint32_t)destination), value);
    return FT_TENSIX_MULTICAST_OK;
}

static void ft_tensix_noc_writes_flushed_barrier(void)
{
    sim_land(g_self->writes, &g_self->write_count, false, 0u);
}

static void ft_tensix_noc_write_barrier(void) { ft_tensix_noc_writes_flushed_barrier(); }
static void ft_tensix_noc_atomic_barrier(void) { atomic_thread_fence(memory_order_seq_cst); }

static void ft_tensix_noc_semaphore_increment(uint64_t destination, uint32_t increment)
{
    atomic_fetch_add((_Atomic uint32_t *)(void *)sim_endpoint(
                         (uint32_t)(destination >> 48) & 0xFFu,
                         (uint32_t)(destination >> 40) & 0xFFu, (uint32_t)destination),
                     increment);
}

#include "kernels/resident_matmul_amc.h"

/* ============================== the fixture ============================================== */

#define B_TILE 1088u
#define DEPTH 4u
#define NB 8u
#define A_RING 0x30000u
#define B_RING 0x40000u
#define STASH 0x80000u
#define READY 0x25500u
#define ARRIVAL 0x25450u
#define COUNTER 0x25460u
#define TAG 0x25480u
#define TAG_STAGING 0x25490u
#define A_DRAM 0u
#define B_DRAM (1u << 20)
#define B_PANEL_STRIDE (512u * 1024u)

/** One descriptor on one core: AMC (the group's A) or a SOLO fixture push of `rows` rows. */
typedef struct sim_descriptor {
    bool amc;
    uint32_t mt, kt, cols, first_col, rows;
    bool stash;
    uint32_t a_first; /**< first A tile in DRAM: a different activation per descriptor */
} sim_descriptor;

typedef struct sim_plan {
    sim_descriptor list[8];
    uint32_t count;
} sim_plan;

typedef struct sim_result {
    uint32_t done, mismatches, chunks;
    uint32_t error;
} sim_result;

static ftamc_link g_link[MAX_CORES];
static sim_plan g_plan[MAX_CORES];
static sim_result g_result[MAX_CORES];
static bool g_skip_payload;
static uint32_t g_spin_limit;

/** The byte every A / B tile holds at offset `i`: unique per tile, so any misplaced tile shows. */
static uint8_t a_byte(uint32_t tile, uint32_t i) { return (uint8_t)(tile * 131u + i * 7u + 1u); }
static uint8_t b_byte(uint32_t core, uint32_t tile, uint32_t i)
{
    return (uint8_t)(core * 53u + tile * 29u + i * 3u + 5u);
}

static uint32_t total_blocks(const sim_descriptor *d)
{
    return d->amc ? d->mt * ((d->cols + NB - 1u) / NB) * (d->kt / DEPTH) : d->rows * (d->kt / DEPTH);
}

/** Does the popped chunk hold what the solo reader would have put there? */
static bool chunk_matches(uint32_t core, const sim_descriptor *d, uint32_t block,
                          const uint8_t *a, const uint8_t *b)
{
    const uint32_t blocks_per_tile = d->kt / DEPTH;
    const uint32_t column_blocks = d->amc ? (d->cols + NB - 1u) / NB : 1u;
    const uint32_t kt = (block % blocks_per_tile) * DEPTH, pass = block / blocks_per_tile;
    const uint32_t mt = pass / column_blocks, nt = (pass % column_blocks) * NB;
    const uint32_t columns = d->amc ? (d->cols - nt < NB ? d->cols - nt : NB) : 1u;

    for (uint32_t t = 0; t < DEPTH; t++)
        for (uint32_t i = 0; i < IN0_TILE_BYTES; i += 61u)
            if (a[t * IN0_TILE_BYTES + i] != a_byte(d->a_first + mt * d->kt + kt + t, i))
                return false;
    for (uint32_t c = 0; c < columns; c++)
        for (uint32_t t = 0; t < DEPTH; t++)
            for (uint32_t i = 0; i < B_TILE; i += 37u)
                if (b[(c * DEPTH + t) * B_TILE + i] !=
                    b_byte(core, (d->first_col + nt + c) * d->kt + kt + t, i))
                    return false;
    return true;
}

static void *compute_main(void *arg)
{
    const uint32_t index = (uint32_t)(uintptr_t)arg;
    sim_core *core = &g_cores[index];
    ft_tensix_cb_interface *in0 = &core->cb[CB_IN0], *in1 = &core->cb[CB_IN1];
    uint32_t seed = index * 2654435761u + 1u;

    for (uint32_t n = 0; n < g_plan[index].count; n++) {
        const sim_descriptor *d = &g_plan[index].list[n];
        const uint32_t total = total_blocks(d);

        for (uint32_t block = 0; block < total; block++) {
            const uint32_t a_pages = DEPTH, b_pages = DEPTH * NB;
            uint32_t spins = 0;

            while (atomic_load(&in0->received) - atomic_load(&in0->acked) < a_pages ||
                   atomic_load(&in1->received) - atomic_load(&in1->acked) < b_pages) {
                sim_spin();
                if (atomic_load(&core->stop) != 0u || ++spins > 2000000000u)
                    return NULL;
            }
            atomic_thread_fence(memory_order_seq_cst);
            {
                const uint8_t *a = core->l1 + in0->fifo_read_pointer;
                const uint8_t *b = core->l1 + in1->fifo_read_pointer;
                bool good = chunk_matches(index, d, block, a, b);

                seed = seed * 1103515245u + 12345u;
                for (volatile uint32_t spin = 0; spin < (seed >> 18); spin++)
                    ;
                good = good && chunk_matches(index, d, block, a, b);
                if (!good) {
                    if (getenv("GRID_AMC_DEBUG") && g_result[index].mismatches < 3u)
                        fprintf(stderr, "core %u descriptor %u (%s) block %u/%u: mismatch\n",
                                index, n, d->amc ? "amc" : "solo", block, total);
                    g_result[index].mismatches++;
                }
                g_result[index].chunks++;
            }
            in0->fifo_read_pointer += a_pages * in0->fifo_page_size;
            if (in0->fifo_read_pointer == in0->fifo_limit)
                in0->fifo_read_pointer -= in0->fifo_size;
            in1->fifo_read_pointer += b_pages * in1->fifo_page_size;
            if (in1->fifo_read_pointer == in1->fifo_limit)
                in1->fifo_read_pointer -= in1->fifo_size;
            atomic_fetch_add(&in0->acked, a_pages);
            atomic_fetch_add(&in1->acked, b_pages);
        }
    }
    return NULL;
}

/** A SOLO descriptor as the fixture: the right bytes, pushed `rows * Kt/depth` blocks. */
static bool solo_descriptor(ftq_context *ctx, uint32_t index, const sim_descriptor *d)
{
    for (uint32_t block = 0; block < total_blocks(d); block++) {
        const uint32_t kt = (block % (d->kt / DEPTH)) * DEPTH, mt = block / (d->kt / DEPTH);

        if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_IN0, (int32_t)DEPTH, 1u) ||
            !ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_IN1, (int32_t)(DEPTH * NB), 1u))
            return false;
        for (uint32_t t = 0; t < DEPTH; t++)
            memcpy(g_self->l1 + g_self->cb[CB_IN0].fifo_write_pointer + t * IN0_TILE_BYTES,
                   g_dram + A_DRAM + (d->a_first + mt * d->kt + kt + t) * IN0_TILE_BYTES, IN0_TILE_BYTES);
        memcpy(g_self->l1 + g_self->cb[CB_IN1].fifo_write_pointer,
               g_dram + B_DRAM + index * B_PANEL_STRIDE + (d->first_col * d->kt + kt) * B_TILE,
               DEPTH * B_TILE);
        ft_tensix_cb_push_back((int32_t)CB_IN0, (int32_t)DEPTH);
        ft_tensix_cb_push_back((int32_t)CB_IN1, (int32_t)(DEPTH * NB));
    }
    return true;
}

static void *reader_main(void *arg)
{
    const uint32_t index = (uint32_t)(uintptr_t)arg;
    ftq_context ctx = { false, kErrNone, &g_cores[index].stop };

    g_self = &g_cores[index];
    for (uint32_t n = 0; n < g_plan[index].count; n++) {
        const sim_descriptor *d = &g_plan[index].list[n];
        bool ok;

        ctx.aborting = false;
        if (d->amc) {
            const uint32_t panel = B_DRAM + index * B_PANEL_STRIDE + d->first_col * d->kt * B_TILE;
            ftamc_shape shape = { d->mt, d->kt, d->cols, DEPTH, NB, DRAM_X, DRAM_Y,
                                  A_DRAM + d->a_first * IN0_TILE_BYTES,
                                  d->stash ? g_self->x : DRAM_X, d->stash ? g_self->y : DRAM_Y,
                                  d->stash ? STASH : panel, B_TILE, g_skip_payload };

            if (d->stash)
                memcpy(g_self->l1 + STASH, g_dram + panel, d->cols * d->kt * B_TILE);
            ok = ftamc_read_descriptor(&ctx, &g_link[index], &shape);
        } else {
            ok = solo_descriptor(&ctx, index, d);
        }
        if (!ok) {
            if (getenv("GRID_AMC_DEBUG"))
                fprintf(stderr, "core %u: descriptor %u refused, error %u\n", index, n, ctx.error);
            g_result[index].error = ctx.error;
            atomic_store(&g_cores[index].stop, 1u); /* the compute thread leaves too */
            return NULL;
        }
        g_result[index].done++;
    }
    if (getenv("GRID_AMC_DEBUG"))
        fprintf(stderr, "core %u: reader finished %u descriptors\n", index, g_result[index].done);
    return NULL;
}

/** Reset the cores and the group: core 0 leads, cores 1.. receive, packed `per_packet` a row. */
static void setup_group(uint32_t cores, uint32_t per_packet)
{
    g_core_count = cores;
    for (uint32_t i = 0; i < cores; i++) {
        sim_core *core = &g_cores[i];

        memset(core->l1, 0xEE, L1_BYTES);
        memset(core->l1 + 0x25400u, 0, 0x200u);
        core->x = 1u + i;
        core->y = 2u;
        core->read_count = core->write_count = 0;
        atomic_store(&core->stop, 0u);
        core->cb[CB_IN0] = (ft_tensix_cb_interface){ 2u * DEPTH * IN0_TILE_BYTES,
                                                     A_RING + 2u * DEPTH * IN0_TILE_BYTES,
                                                     IN0_TILE_BYTES, 2u * DEPTH, A_RING, A_RING, 0, 0 };
        core->cb[CB_IN1] = (ft_tensix_cb_interface){ 2u * DEPTH * NB * B_TILE,
                                                     B_RING + 2u * DEPTH * NB * B_TILE, B_TILE,
                                                     2u * DEPTH * NB, B_RING, B_RING, 0, 0 };
        g_link[i] = (ftamc_link){ 0 };
        g_link[i].role = i == 0 ? FT_TT_RESIDENT_COOP_ROLE_LEADER : FT_TT_RESIDENT_COOP_ROLE_RECEIVER;
        g_link[i].leader_x = 1u;
        g_link[i].leader_y = 2u;
        g_link[i].ready_address = READY;
        g_link[i].arrival_address = ARRIVAL;
        g_link[i].counter_address = COUNTER;
        g_link[i].tag_address = TAG;
        g_link[i].tag_staging_address = TAG_STAGING;
        g_link[i].receiver_count = cores - 1u;
        g_link[i].receiver_index = i == 0 ? 0u : i - 1u;
        g_link[i].spin_limit = g_spin_limit;
        g_link[i].stop_flag = (volatile const uint32_t *)(void *)&core->stop;
        g_plan[i].count = 0;
        g_result[i] = (sim_result){ 0, 0, 0, kErrNone };
    }
    for (uint32_t first = 1; first < cores; first += per_packet) {
        const uint32_t last = first + per_packet - 1u < cores - 1u ? first + per_packet - 1u : cores - 1u;

        g_link[0].packet[g_link[0].packet_count++] =
            ftcoop_pack_rectangle(1u + first, 2u, 1u + last, 2u, last - first + 1u);
    }
}

static void add(uint32_t core, sim_descriptor d) { g_plan[core].list[g_plan[core].count++] = d; }

static void run_group(void)
{
    pthread_t readers[MAX_CORES], computes[MAX_CORES];

    for (uint32_t i = 0; i < g_core_count; i++) {
        pthread_create(&computes[i], NULL, compute_main, (void *)(uintptr_t)i);
        pthread_create(&readers[i], NULL, reader_main, (void *)(uintptr_t)i);
    }
    for (uint32_t i = 0; i < g_core_count; i++) {
        pthread_join(readers[i], NULL);
        pthread_join(computes[i], NULL);
    }
}

/** The shapes of a grid FFN pass, scaled down: ragged column pieces with stash chunks, a
 *  two-column-block shape, solo row pieces between (even block counts). */
static void plan_mixed(uint32_t cores)
{
    for (uint32_t i = 0; i < cores; i++) {
        const uint32_t ragged = 5u + (i % 2u);       /* 6/5 columns: one column block */
        const uint32_t wide = 9u + (i % 3u);         /* 9..11 columns: two column blocks */

        add(i, (sim_descriptor){ true, 3u, 16u, ragged, 0u, 0u, true, 0u });
        add(i, (sim_descriptor){ false, 0u, 16u, 1u, 0u, 2u, false, 0u });
        add(i, (sim_descriptor){ true, 3u, 16u, ragged, ragged, 0u, false, 48u });
        add(i, (sim_descriptor){ true, 2u, 24u, wide, 0u, 0u, true, 0u });
        add(i, (sim_descriptor){ false, 0u, 24u, 1u, 3u, 1u, false, 48u });
        add(i, (sim_descriptor){ true, 1u, 8u, 2u, 1u, 0u, false, 100u });
    }
}

static void check_clean(const char *what, uint32_t cores)
{
    uint32_t mismatches = 0, chunks = 0, done = 0, errors = 0, expected_chunks = 0;

    for (uint32_t i = 0; i < cores; i++) {
        mismatches += g_result[i].mismatches;
        chunks += g_result[i].chunks;
        done += g_result[i].done;
        errors += g_result[i].error != kErrNone;
        for (uint32_t n = 0; n < g_plan[i].count; n++)
            expected_chunks += total_blocks(&g_plan[i].list[n]);
    }
    ft_tt_test_check_fmt(what, mismatches == 0 && errors == 0 && chunks == expected_chunks,
                         "%u of %u chunks checked, %u mismatched, %u descriptors done, %u errors",
                         chunks, expected_chunks, mismatches, done, errors);
}

static void case_groups(bool late)
{
    const uint32_t shapes[2][2] = { { 4u, 3u }, { 7u, 4u } }; /* cores, receivers a packet */

    g_late = late;
    g_spin_limit = 2000000000u;
    for (uint32_t s = 0; s < 2; s++) {
        char what[96];

        setup_group(shapes[s][0], shapes[s][1]);
        plan_mixed(shapes[s][0]);
        run_group();
        snprintf(what, sizeof(what), "1+%u group, %u packet(s), %s: every chunk is the solo reader's",
                 shapes[s][0] - 1u, (shapes[s][0] - 1u + shapes[s][1] - 1u) / shapes[s][1],
                 late ? "LATE" : "EAGER");
        check_clean(what, shapes[s][0]);
    }
}

/** A receiver whose ring is one chunk off (an odd solo descriptor first) refuses before it
 *  takes part; nothing it or the others consumed is wrong; the group times out. */
static void case_drifted_ring(void)
{
    uint32_t mismatches = 0;

    g_late = false;
    g_spin_limit = 3000000u;
    setup_group(4u, 3u);
    add(2, (sim_descriptor){ false, 0u, 4u, 1u, 0u, 1u, false, 0u }); /* 1 block: odd */
    for (uint32_t i = 0; i < 4; i++)
        add(i, (sim_descriptor){ true, 2u, 16u, 6u, 0u, 0u, false, 0u });
    run_group();
    for (uint32_t i = 0; i < 4; i++)
        mismatches += g_result[i].mismatches;
    ft_tt_test_check_fmt("drifted ring: the receiver refuses (kErrCoopWritePointer)",
                         g_result[2].error == kErrCoopWritePointer, "error %u", g_result[2].error);
    ft_tt_test_check_fmt("drifted ring: the leader times out instead of sending (kErrCoopRendezvous)",
                         g_result[0].error == kErrCoopRendezvous, "error %u", g_result[0].error);
    ft_tt_test_check_fmt("drifted ring: no consumed chunk is wrong", mismatches == 0, "%u",
                         mismatches);
}

/** Descriptor streams that disagree (one receiver has an extra AMC descriptor, so without the
 *  tag it would take the leader's NEXT descriptor's A for it): the tag wait refuses and no
 *  receiver takes another descriptor's A. */
static void case_disagreeing_streams(void)
{
    uint32_t mismatches = 0;

    g_late = false;
    g_spin_limit = 3000000u;
    setup_group(4u, 3u);
    for (uint32_t i = 0; i < 4; i++) {
        add(i, (sim_descriptor){ true, 2u, 16u, 6u, 0u, 0u, false, 0u });
        if (i == 3)
            add(i, (sim_descriptor){ true, 1u, 16u, 6u, 0u, 0u, false, 0u });
        add(i, (sim_descriptor){ true, 2u, 16u, 6u, 0u, 0u, false, 64u });
    }
    run_group();
    for (uint32_t i = 0; i < 4; i++)
        mismatches += g_result[i].mismatches;
    ft_tt_test_check_fmt("disagreeing streams: the odd receiver refuses at the tag",
                         g_result[3].error == kErrCoopRendezvous && g_result[3].done == 1u,
                         "error %u after %u descriptors", g_result[3].error, g_result[3].done);
    ft_tt_test_check_fmt("disagreeing streams: no consumed chunk is wrong", mismatches == 0, "%u",
                         mismatches);
}

/** A stop while a receiver waits for a leader that never comes: no error, not retired. */
static void case_stop(void)
{
    pthread_t reader;

    g_late = false;
    g_spin_limit = 2000000000u;
    setup_group(2u, 1u);
    add(1, (sim_descriptor){ true, 1u, 8u, 2u, 0u, 0u, false, 0u });
    pthread_create(&reader, NULL, reader_main, (void *)(uintptr_t)1u);
    for (volatile uint32_t spin = 0; spin < 20000000u; spin++)
        ;
    atomic_store(&g_cores[1].stop, 1u);
    pthread_join(reader, NULL);
    ft_tt_test_check_fmt("stop during the tag wait: aborted with no error, not retired",
                         g_result[1].error == kErrNone && g_result[1].done == 0u,
                         "error %u, %u done", g_result[1].error, g_result[1].done);
}

/** Word 13 as the host builds it for a grid descriptor (pipe bit 8 and BYTES A-REUSE bit 18 on
 *  every pipelined descriptor) must pass; a reuse that would fire, row-0, the no-read probe and
 *  the reuse RED must not. The card refused every grid descriptor while bit 18 was refused. */
static void flag_check(const char *what, bool ok)
{
    ft_tt_test_check(what, ok, ok ? "as expected" : "WRONG");
}

static void case_flags(void)
{
    const uint32_t pipe = 1u << 8, ring = 2u * 4u; /* two depth-4 chunks */

    flag_check("grid word 13 (pipe + A-reuse), Kt 160",
               !ftamc_flags_refused(pipe | FTAMC_FLAG_A_REUSE, ring, 160u));
    flag_check("grid word 13 (pipe + A-reuse), Kt 544",
               !ftamc_flags_refused(pipe | FTAMC_FLAG_A_REUSE, ring, 544u));
    flag_check("plain pipelined word", !ftamc_flags_refused(pipe, ring, 160u));
    flag_check("A-reuse that would fire (ring == Kt) refused",
               ftamc_flags_refused(pipe | FTAMC_FLAG_A_REUSE, ring, ring));
    flag_check("row-0 refused", ftamc_flags_refused(pipe | FTAMC_FLAG_ROW0, ring, 160u));
    flag_check("no-read probe refused",
               ftamc_flags_refused(pipe | FTAMC_FLAG_PROBE_NO_READ, ring, 160u));
    flag_check("A-reuse RED refused",
               ftamc_flags_refused(pipe | FTAMC_FLAG_A_REUSE_RED, ring, 160u));
}

int main(void)
{
    g_dram = malloc(DRAM_BYTES);
    for (uint32_t i = 0; i < MAX_CORES; i++)
        g_cores[i].l1 = malloc(L1_BYTES);
    if (!g_dram || !g_cores[MAX_CORES - 1u].l1)
        return 2;
    for (uint32_t t = 0; t < 128u; t++)
        for (uint32_t i = 0; i < IN0_TILE_BYTES; i++)
            g_dram[A_DRAM + t * IN0_TILE_BYTES + i] = a_byte(t, i);
    for (uint32_t c = 0; c < MAX_CORES; c++)
        for (uint32_t t = 0; t < 400u; t++)
            for (uint32_t i = 0; i < B_TILE; i++)
                g_dram[B_DRAM + c * B_PANEL_STRIDE + t * B_TILE + i] = b_byte(c, t, i);
#ifdef GRID_AMC_TEST_RED_SKIP_PAYLOAD
    g_skip_payload = true;
#endif
    ft_tt_test_step("pipelined A-multicast: groups, both delivery modes");
    case_groups(false);
    case_groups(true);
    ft_tt_test_step("refusals");
    case_drifted_ring();
    case_disagreeing_streams();
    case_stop();
    ft_tt_test_step("word-13 flags");
    case_flags();
    return ft_tt_test_finish();
}
