/* SPDX-License-Identifier: AGPL-3.0-or-later */
/**
 * @file resident_ikres_reader.c
 * @brief Reader of the Inkling residual-stream program (`ikres`, resident_ikres_protocol.h): every DRAM read AND write
 *   of a descriptor, so the next descriptor's reads (on this processor, in order) always see this one's writes.
 *   CONV: the constants, x gathered from its row-0 strip into the dense layout (and written over the oldest history
 *   row), the history, the taps, cur; then the output vector's pieces back to the pool. ADD: cur, v, the output. MIX:
 *   the constants, the rows' dense h / m (kIrFlagMix32: h / m / l) pieces pushed as read (CB_STAGE: the compute's G,
 *   D and O), the queries'
 *   dense three pieces, gamma one dense tile at a time (norm), and each output's dense tiles scattered to row 0 of its
 *   strip (dense row p of tile d is strip tile 32 d + p), and of each of the strip's mirrors the host's replica table
 *   names (resident_output_replicas.h; the MoE's input, so its 48 readers spread over the banks); with kIrFlagPool also
 *   each output's three pieces to its pool vector. CTL: the constants, x and msg, forget and gain gathered dense,
 *   gamma a dense tile at a time, the output scattered as MIX's.
 * @status New 2026-12-24 (Inkling p150: the residual stream on the card).
 * @issues None
 * @todo None
 *
 * Compile-time args: 0 CB_CONST  1 CB_X  2 CB_H  3 CB_W  4 CB_CUR  5 CB_A  6 CB_Q  7 CB_G  8 CB_OUT  9 tile bytes (2048)
 *   10 wait mode  11 CB_STAGE (reader-private: the MIX rows' pieces)
 * Runtime args: the ten of resident_queue_protocol.h, identical on all five processors
 *
 * Build (BRISC, NoC 0): CTARGS=0,1,2,3,4,5,6,7,16,2048,1,15 with resident_ikres_compute.c / _writer.c.
 */

#include <stdbool.h>
#include <stdint.h>

#include "ft_tensix_dataflow.h"
#include "resident_queue_protocol.h"
#include "resident_precondition.h"
#include "resident_attention_protocol.h"
#include "resident_ikres_protocol.h"
#include "resident_output_replicas.h"

#define CB_CONST ft_tensix_compile_time_arg(0)
#define CB_X ft_tensix_compile_time_arg(1)
#define CB_H ft_tensix_compile_time_arg(2)
#define CB_W ft_tensix_compile_time_arg(3)
#define CB_CUR ft_tensix_compile_time_arg(4)
#define CB_A ft_tensix_compile_time_arg(5)
#define CB_Q ft_tensix_compile_time_arg(6)
#define CB_G ft_tensix_compile_time_arg(7)
#define CB_OUT ft_tensix_compile_time_arg(8)
#define TILE_BYTES ft_tensix_compile_time_arg(9)
#define WAIT_MODE ft_tensix_compile_time_arg(10)
#define CB_STAGE ft_tensix_compile_time_arg(11)

#define HALF_ROW 32u /* bytes of one row's half (16 bf16) */
/* TIMING PROBE ONLY (never in a shipped program): IKR_PROBE_SKIP a mask of read / write classes whose NoC traffic is
 * skipped (the CB protocol kept), so the card test's PRICE shows what each class costs. 1 the constants, 2 the conv
 * taps, 4 the conv's x gather, 8 the output vector and strip writes, 16 the MIX rows, 32 the conv history + cur. */
#ifndef IKR_PROBE_SKIP
#define IKR_PROBE_SKIP 0u
#endif
#define IKR_SKIP(bit) ((IKR_PROBE_SKIP & (bit)) != 0u)
/* Progress in the status slot's state word while a descriptor runs (a stuck core says where). */
#define IKR_MARK(ctx, n) ftq_status_set((ctx), 0x5101A000u + (n))

static uint64_t at(uint32_t coord, uint32_t address)
{
    return ft_tensix_noc_address(fta_coord_x(coord), fta_coord_y(coord), address);
}

static void zero_words(uint32_t address, uint32_t bytes)
{
    volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)address;

    for (uint32_t i = 0; i < bytes / 4u; i++)
        p[i] = 0u;
}

/** `pages` pages of `cb` from `count` contiguous tiles at (coord, address); one read each 32 tiles. */
static bool read_pages_as(ftq_context *ctx, uint32_t cb, uint32_t coord, uint32_t address, uint32_t pages,
                          bool skip)
{
    uint32_t done = skip ? pages : 0u;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)cb, (int32_t)pages, WAIT_MODE))
        return false;
    while (done < pages && !ctx->aborting) {
        const uint32_t n = pages - done < 32u ? pages - done : 32u;

        ft_tensix_noc_read(at(coord, address + done * TILE_BYTES), ft_tensix_cb_write_pointer(cb) + done * TILE_BYTES,
                           n * TILE_BYTES);
        done += n;
    }
    ft_tensix_noc_read_barrier();
    ft_tensix_cb_push_back(cb, (int32_t)pages);
    return true;
}

static bool read_pages(ftq_context *ctx, uint32_t cb, uint32_t coord, uint32_t address, uint32_t pages)
{
    return read_pages_as(ctx, cb, coord, address, pages, false);
}

/** CB_CONST, the same kIrConstPushed pages every descriptor (resident_ikres_protocol.h §4): ONES, ZERO, IDENT, the
 *  mask of `nr` rows, the five scalars' pieces, the ROW / COL selectors. One block the size of the CB, so it never
 *  straddles its end. */
/* kIrTilesConstResident: CB_CONST's pages in L1 (0: not pushed yet this residency) and the mask they hold. */
static uint32_t g_const_l1, g_const_mask;

static bool read_consts(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w, uint32_t nr)
{
    const uint32_t base = w[kIrConstBase], coord = w[kIrConstCoord];
    const bool resident = (w[kIrTiles] & (uint32_t)kIrTilesConstResident) != 0u;
    uint32_t to;

    if (resident && g_const_l1 != 0u) { /* pushed already: only a different row count's mask, in place */
        if (nr != g_const_mask && !((w[kIrRed] & 0xFFu) & (uint32_t)kIrRedStaleMask)) {
            ft_tensix_noc_read(at(coord, base + (kIrConstMask + nr - 1u) * TILE_BYTES),
                               g_const_l1 + kIrCbMask * TILE_BYTES, TILE_BYTES);
            ft_tensix_noc_read_barrier();
            g_const_mask = nr;
        }
        return true;
    }
    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_CONST, (int32_t)kIrConstPushed, WAIT_MODE))
        return false;
    to = ft_tensix_cb_write_pointer(CB_CONST);
    if (resident) {
        g_const_l1 = to;
        g_const_mask = nr;
    }
    if (IKR_SKIP(1u)) {
        ft_tensix_cb_push_back(CB_CONST, (int32_t)kIrConstPushed);
        return true;
    }
    ft_tensix_noc_read(at(coord, base + kIrConstOnes * TILE_BYTES), to, 3u * TILE_BYTES);
    ft_tensix_noc_read(at(coord, base + (kIrConstMask + nr - 1u) * TILE_BYTES), to + 3u * TILE_BYTES, TILE_BYTES);
    ft_tensix_noc_read(at(coord, base + kIrConstScalars * TILE_BYTES), to + kIrCbScalars * TILE_BYTES,
                       3u * kIrScalarCount * TILE_BYTES);
    ft_tensix_noc_read(at(coord, base + kIrConstRows * TILE_BYTES), to + kIrCbRows * TILE_BYTES,
                       (kIrMaxRows + kIrMaxQueries) * TILE_BYTES);
    ft_tensix_noc_read_barrier();
    ft_tensix_cb_push_back(CB_CONST, (int32_t)kIrConstPushed);
    return true;
}

/** 32 bytes L1 to L1 by the RISC-V. */
static void copy_half_row(uint32_t from, uint32_t to)
{
    volatile uint32_t *d = (volatile uint32_t *)(uintptr_t)to;
    const volatile uint32_t *f = (const volatile uint32_t *)(uintptr_t)from;

    for (uint32_t i = 0; i < HALF_ROW / 4u; i++)
        d[i] = f[i];
}

/** Row 0 of the strip's tiles gathered into `dense` dense tiles at L1 `to` (rows past the strip zero): each tile's two
 *  row-0 halves read as the 64-byte lines they open (DRAM reads stay 64-byte aligned and sized) into CB_STAGE, then
 *  copied into their dense rows. */
static void gather_dense(const fir_shape *s, uint32_t coord, uint32_t strip, uint32_t to)
{
    const uint32_t stage = ft_tensix_cb_write_pointer(CB_STAGE);

    if (IKR_SKIP(4u))
        return;
    for (uint32_t t = 0; t < s->strip_tiles; t++)
        for (uint32_t half = 0; half < 2u; half++)
            ft_tensix_noc_read(at(coord, strip + t * TILE_BYTES + fir_row_offset(0u, half)),
                               stage + (2u * t + half) * 2u * HALF_ROW, 2u * HALF_ROW);
    zero_words(to, s->dense_tiles * TILE_BYTES);
    ft_tensix_noc_read_barrier();
    for (uint32_t t = 0; t < s->strip_tiles; t++)
        for (uint32_t half = 0; half < 2u; half++)
            copy_half_row(stage + (2u * t + half) * 2u * HALF_ROW,
                          to + (t / 32u) * TILE_BYTES + fir_row_offset(t % 32u, half));
}

/** The pool vector `v`'s byte address. */
static uint32_t pool_vector(volatile FTQ_L1_PTR uint32_t *w, const fir_shape *s, uint32_t v)
{
    return w[kIrPoolBase] + v * kIrVectorTiles(s->dense_tiles) * TILE_BYTES;
}

/** The output vector's pieces: per dense tile d its h, m, l pages from CB_OUT into pool tiles p * dense + d. */
static bool write_vector(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w, const fir_shape *s, uint32_t v)
{
    const uint32_t base = pool_vector(w, s, v);

    for (uint32_t d = 0; d < s->dense_tiles; d++) {
        IKR_MARK(ctx, 0x10u + d);
        if (!ftq_cb_wait_front_stoppable(ctx, (int32_t)CB_OUT, 3, WAIT_MODE))
            return false;
        for (uint32_t p = 0; p < (IKR_SKIP(8u) ? 0u : 3u); p++)
            ft_tensix_noc_write(ft_tensix_cb_read_pointer(CB_OUT) + p * TILE_BYTES,
                                at(w[kIrPoolCoord], base + (p * s->dense_tiles + d) * TILE_BYTES), TILE_BYTES);
        ft_tensix_noc_write_barrier();
        ft_tensix_cb_pop_front(CB_OUT, 3);
    }
    return true;
}

/** CONV / ADD (resident_ikres_protocol.h §2). */
static bool read_stream(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w, const fir_shape *s)
{
    const uint32_t vt = kIrVectorTiles(s->dense_tiles), cur = w[kIrRows] & 0xFFu, out = (w[kIrRows] >> 8) & 0xFFu;
    const bool conv = s->mode == kIrModeConv;

    IKR_MARK(ctx, 1);
    if (!read_consts(ctx, w, 1u))
        return false;
    IKR_MARK(ctx, 2);
    if (conv) {
        const uint32_t dt = s->dense_tiles, hist = w[kIrCBase];

        /* the history first: x then overwrites its oldest row */
        if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_H, (int32_t)(3u * dt), WAIT_MODE))
            return false;
        for (uint32_t k = 0; k < (IKR_SKIP(32u) ? 0u : 3u); k++)
            ft_tensix_noc_read(at(w[kIrCCoord], hist + fta_byte(w[kIrOrder], k) * dt * TILE_BYTES),
                               ft_tensix_cb_write_pointer(CB_H) + k * dt * TILE_BYTES, dt * TILE_BYTES);
        ft_tensix_noc_read_barrier();
        ft_tensix_cb_push_back(CB_H, (int32_t)(3u * dt));
        if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_X, (int32_t)dt, WAIT_MODE))
            return false;
        gather_dense(s, w[kIrACoord], w[kIrABase], ft_tensix_cb_write_pointer(CB_X));
        ft_tensix_noc_write(ft_tensix_cb_write_pointer(CB_X),
                            at(w[kIrCCoord], hist + fta_byte(w[kIrOrder], 0) * dt * TILE_BYTES), dt * TILE_BYTES);
        ft_tensix_noc_write_barrier();
        ft_tensix_cb_push_back(CB_X, (int32_t)dt);
        IKR_MARK(ctx, 3);
        if (!read_pages_as(ctx, CB_W, w[kIrBCoord], w[kIrBBase], 12u * dt, IKR_SKIP(2u)))
            return false;
    } else if (!read_pages(ctx, CB_H, w[kIrACoord], w[kIrABase], vt)) { /* ADD's v: CB_H's 3 x dense pages */
        return false;
    }
    IKR_MARK(ctx, 4);
    if ((!conv || (s->flags & kIrFlagResidual)) &&
        !read_pages_as(ctx, CB_CUR, w[kIrPoolCoord], pool_vector(w, s, cur), vt, IKR_SKIP(32u)))
        return false;
    IKR_MARK(ctx, 5);
    return write_vector(ctx, w, s, out);
}

/** The rows' h and m pieces (kIrFlagMix32: h, m and l) read whole into CB_STAGE, pushed whole (row r's piece p, dense
 *  tile d at page (3 r + p) dt + d; the l pages of a hi / lo mix and rows past nr stale), so it advances by its size
 *  every descriptor. */
static bool stage_rows(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w, const fir_shape *s)
{
    const uint32_t dt = s->dense_tiles, pieces = (s->flags & kIrFlagMix32) ? 3u : 2u;
    uint32_t stage;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_STAGE, (int32_t)(3u * dt * kIrMaxRows), WAIT_MODE))
        return false;
    stage = ft_tensix_cb_write_pointer(CB_STAGE);
    for (uint32_t r = 0; r < (IKR_SKIP(16u) ? 0u : s->nr); r++)
        ft_tensix_noc_read(at(w[kIrPoolCoord], pool_vector(w, s, fir_row(w, r))), stage + r * 3u * dt * TILE_BYTES,
                           pieces * dt * TILE_BYTES);
    ft_tensix_noc_read_barrier();
    if (s->red & kIrRedNoLo)
        for (uint32_t r = 0; r < s->nr; r++)
            zero_words(stage + (r * 3u + 1u) * dt * TILE_BYTES, (pieces - 1u) * dt * TILE_BYTES);
    else if ((s->red & kIrRedNoL) && pieces == 3u)
        for (uint32_t r = 0; r < s->nr; r++)
            zero_words(stage + (r * 3u + 2u) * dt * TILE_BYTES, dt * TILE_BYTES);
    ft_tensix_cb_push_back(CB_STAGE, (int32_t)(3u * dt * kIrMaxRows));
    return true;
}

/** CB_Q: the nq queries' dense pieces, pushed as the whole CB (3 dense_tiles kIrMaxQueries pages; queries past nq
 *  stale), so a block never straddles its end whatever nq is. */
static bool read_queries(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w, const fir_shape *s)
{
    const uint32_t pages = 3u * s->dense_tiles * s->nq;

    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_Q, (int32_t)(3u * s->dense_tiles * kIrMaxQueries), WAIT_MODE))
        return false;
    for (uint32_t done = 0; done < pages && !ctx->aborting; done += 32u)
        ft_tensix_noc_read(at(w[kIrACoord], w[kIrABase] + done * TILE_BYTES),
                           ft_tensix_cb_write_pointer(CB_Q) + done * TILE_BYTES,
                           (pages - done < 32u ? pages - done : 32u) * TILE_BYTES);
    ft_tensix_noc_read_barrier();
    ft_tensix_cb_push_back(CB_Q, (int32_t)(3u * s->dense_tiles * kIrMaxQueries));
    return true;
}

/** gamma's three pieces of dense tile d (word 10 / 11) into CB_G. */
static bool read_gamma(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w, const fir_shape *s, uint32_t d)
{
    if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)CB_G, 3, WAIT_MODE))
        return false;
    for (uint32_t p = 0; p < 3u; p++)
        ft_tensix_noc_read(at(w[kIrBCoord], w[kIrBBase] + (p * s->dense_tiles + d) * TILE_BYTES),
                           ft_tensix_cb_write_pointer(CB_G) + p * TILE_BYTES, TILE_BYTES);
    ft_tensix_noc_read_barrier();
    ft_tensix_cb_push_back(CB_G, 3);
    return true;
}

/** CB_OUT's front page (dense tile d of an output) scattered to row 0 of strip tiles 32 d + p < T at each copy's base
 *  + `offset` (dense row p of tile d is strip tile 32 d + p). */
static void scatter_strip(uint32_t T, uint32_t d, uint32_t copies, const uint32_t *dx, const uint32_t *dy,
                          const uint32_t *dbase, uint32_t offset)
{
    for (uint32_t c = 0; c < (IKR_SKIP(8u) ? 0u : copies); c++)
        for (uint32_t p = 0; p < 32u && 32u * d + p < T; p++)
            for (uint32_t half = 0; half < 2u; half++)
                ft_tensix_noc_write(ft_tensix_cb_read_pointer(CB_OUT) + fir_row_offset(p, half),
                                    ft_tensix_noc_address(dx[c], dy[c],
                                                          dbase[c] + offset + (32u * d + p) * TILE_BYTES +
                                                              fir_row_offset(0u, half)),
                                    HALF_ROW);
}

/** MIX (resident_ikres_protocol.h §2). */
static bool read_mix(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w, const fir_shape *s)
{
    const uint32_t T = s->strip_tiles;
    const bool norm = (s->flags & kIrFlagNorm) != 0u, pool = (s->flags & kIrFlagPool) != 0u;
    uint32_t dx[FT_TT_REPLICA_MAX_DESTINATIONS], dy[FT_TT_REPLICA_MAX_DESTINATIONS];
    uint32_t dbase[FT_TT_REPLICA_MAX_DESTINATIONS];
    /* The output strip's mirrors (resident_output_replicas.h, keyed on its primary): once a descriptor; no table or
     * a miss is 1, the unmirrored writes as before. */
    const uint32_t copies =
        ftr_resolve_destinations((const volatile uint32_t *)(uintptr_t)FT_TT_REPLICA_TABLE_ADDRESS,
                                 fta_coord_x(w[kIrCCoord]), fta_coord_y(w[kIrCCoord]), w[kIrCBase], dx, dy, dbase);

    IKR_MARK(ctx, 0x20);
    if (!read_consts(ctx, w, (s->red & kIrRedMask) ? (uint32_t)kIrMaxRows : s->nr))
        return false;
    IKR_MARK(ctx, 0x21);
    if (!stage_rows(ctx, w, s) || !read_queries(ctx, w, s))
        return false;
    /* per output j, per dense tile d (the compute's order): gamma's three pieces of tile d (norm), then the output
     * tile's rows p < 32 with 32 d + p < T into row 0 of strip tile 32 d + p */
    for (uint32_t j = 0; j < s->nq; j++)
        for (uint32_t d = 0; d < s->dense_tiles; d++) {
            IKR_MARK(ctx, 0x100u + 4u * j + d);
            if (norm && !read_gamma(ctx, w, s, d))
                return false;
            if (!ftq_cb_wait_front_stoppable(ctx, (int32_t)CB_OUT, pool ? 3 : 1, WAIT_MODE))
                return false;
            scatter_strip(T, d, copies, dx, dy, dbase, j * w[kIrOrder]);
            if (pool) /* the three pieces into pool vector P + j, tiles p * dense + d */
                for (uint32_t p = 0; p < 3u; p++)
                    ft_tensix_noc_write(ft_tensix_cb_read_pointer(CB_OUT) + p * TILE_BYTES,
                                        at(w[kIrPoolCoord], pool_vector(w, s, s->pool_out + j) +
                                                                (p * s->dense_tiles + d) * TILE_BYTES),
                                        TILE_BYTES);
            ft_tensix_noc_write_barrier();
            ft_tensix_cb_pop_front(CB_OUT, pool ? 3 : 1);
        }
    return true;
}

/** CTL (resident_ikres_protocol.h §2): the constants, x and msg (pool vectors), forget and gain gathered from their
 *  row-0 strips into the dense layout, then per dense tile gamma's pieces and the output tile scattered to row 0 of
 *  the strip and its mirrors. */
static bool read_ctl(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w, const fir_shape *s)
{
    const uint32_t vt = kIrVectorTiles(s->dense_tiles), dt = s->dense_tiles;
    uint32_t dx[FT_TT_REPLICA_MAX_DESTINATIONS], dy[FT_TT_REPLICA_MAX_DESTINATIONS];
    uint32_t dbase[FT_TT_REPLICA_MAX_DESTINATIONS];
    const uint32_t copies =
        ftr_resolve_destinations((const volatile uint32_t *)(uintptr_t)FT_TT_REPLICA_TABLE_ADDRESS,
                                 fta_coord_x(w[kIrCCoord]), fta_coord_y(w[kIrCCoord]), w[kIrCBase], dx, dy, dbase);

    IKR_MARK(ctx, 0x40);
    if (!read_consts(ctx, w, 1u) ||
        !read_pages(ctx, CB_CUR, w[kIrPoolCoord], pool_vector(w, s, w[kIrRows] & 0xFFu), vt) ||
        !read_pages(ctx, CB_H, w[kIrPoolCoord], pool_vector(w, s, (w[kIrRows] >> 8) & 0xFFu), vt))
        return false;
    IKR_MARK(ctx, 0x41);
    /* forget into CB_X (CONV's block, dt), gain into the first dt pages of CB_W pushed as CONV's block (12 dt): one
     * block size a CB, so CONV's next block never straddles CB_W's end */
    for (uint32_t k = 0; k < 2u; k++) {
        const uint32_t cb = k == 0u ? CB_X : CB_W, pages = k == 0u ? dt : 12u * dt;

        if (!ftq_cb_reserve_back_stoppable(ctx, (int32_t)cb, (int32_t)pages, WAIT_MODE))
            return false;
        gather_dense(s, w[kIrACoord], w[kIrABase] + k * s->strip_tiles * TILE_BYTES, ft_tensix_cb_write_pointer(cb));
        ft_tensix_cb_push_back(cb, (int32_t)pages);
    }
    for (uint32_t d = 0; d < dt; d++) {
        IKR_MARK(ctx, 0x48u + d);
        if (!read_gamma(ctx, w, s, d) || !ftq_cb_wait_front_stoppable(ctx, (int32_t)CB_OUT, 1, WAIT_MODE))
            return false;
        scatter_strip(s->strip_tiles, d, copies, dx, dy, dbase, 0u);
        ft_tensix_noc_write_barrier();
        ft_tensix_cb_pop_front(CB_OUT, 1);
    }
    return true;
}

static bool read_one(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *w)
{
    const fir_shape s = fir_decode(w);

    if (!fir_shape_is_valid(&s) || TILE_BYTES != 2048u) {
        ftq_abort(ctx, kErrBadParameters);
        return false;
    }
    if (s.mode == kIrModeMix ? !read_mix(ctx, w, &s) : s.mode == kIrModeCtl ? !read_ctl(ctx, w, &s) : !read_stream(ctx, w, &s))
        return false;
    return !ctx->aborting;
}

void kernel_main(void)
{
    ftq_context ctx;
    bool running = true;

    ftq_context_init(&ctx);
    ftq_status_set(&ctx, kStateBoot);
    ctx.control[kFieldState] = kStateBoot;
    g_const_l1 = 0u; /* a fresh residency (an arm or a re-arm): the constants are read again */
    g_const_mask = 0u;

    if (!ftq_check_control(&ctx)) {
        ctx.control[kFieldError] = ctx.error;
        ctx.control[kFieldState] = kStateExit;
        ftq_status_set(&ctx, kStateExit);
        return;
    }
    if (ctx.control[kFieldTail] != ctx.control[kFieldCompletedCount]) {
        ctx.error = kErrBadParameters;
        ctx.control[kFieldError] = ctx.error;
        ctx.control[kFieldState] = kStateExit;
        ftq_status_set(&ctx, kStateExit);
        return;
    }
    /* Rows past a descriptor's nr keep an earlier descriptor's (finite) values, or these zeros: every page of CB_STAGE
     * is rewritten at the same place each descriptor (a MIX pushes and pops all of them; a CONV only stages there). */
    zero_words(ft_tensix_cb(CB_STAGE)->fifo_limit - ft_tensix_cb(CB_STAGE)->fifo_size, ft_tensix_cb(CB_STAGE)->fifo_size);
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
            done = read_one(&ctx, ftq_parameters(descriptor));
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
