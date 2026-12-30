/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_xboard.c
 * @brief fc_xb_gather_async: a row gather over dies on several boards (host memory between boards, peer
 *        writes inside a board) moves every rank's runs byte-exactly, waits for the others, and replays in a graph.
 * @status complete
 * @issues none
 * @todo none
 *
 * Ranks = the first FC_XB_RANKS visible dies (default 2). Shapes: a 16 KiB row in uneven per-rank runs (the
 * tensor-parallel E1 gather of a 4096-float row over ranks whose shares differ) and 9 rows of a 2 KiB row (E3).
 *   - direct: 4 sites x 30 rounds, new sources every round, host-synced; every rank holds every run; counters;
 *   - waits: rank 0 launched alone does not finish in 200 ms; it does once the others launch;
 *   - unsynced: 200 calls a rank back to back over 8 buffer sets, all exact at the end;
 *   - graph: 8 calls on every rank captured in one graph (fork / join events only), replayed 3 times;
 *   - refusals: overlapping runs, a misaligned width, a dst owned by another rank;
 *   - bench (FC_XB_BENCH=1): us per call, direct and graphed, at 8 / 16 / 18 / 64 KiB rows;
 *   - abort (FC_XB_ABORT=1, run alone): rank 0 alone must trap within the wait bound (~2.5 s), not hang.
 * A PTX built with -DFC_XB_RED_NOWAIT=1 (the waits removed) must fail direct / unsynced / graph.
 *
 * Build: make USE_CUDA=1 test-xboard
 * Run: CUDA_DEVICE_ORDER=PCI_BUS_ID FC_XB_RANKS=6 ./cuda/tests/test_xboard   (dies on 1-3 boards)
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXR  FC_XB_MAX_RANK
#define SITES 4
#define SETS  8

typedef struct {
    size_t row, height;            /* bytes per gathered row, rows */
    size_t width[MAXR], off[MAXR]; /* per rank */
} shape;

static uint32_t rng_state = 2463534242u;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static int g_n;
static fc_cuda_ctx *g_ctx[MAXR];

/* row bytes over n ranks in 16-byte units, the first ranks one unit wider when it does not divide. */
static shape make_shape(size_t row, size_t height, int n)
{
    shape s;
    memset(&s, 0, sizeof(s));
    s.row = row;
    s.height = height;
    const size_t u = row / 16, base = u / (size_t)n, extra = u % (size_t)n;
    size_t o = 0;
    for (int r = 0; r < n; r++) {
        s.width[r] = (base + ((size_t)r < extra ? 1 : 0)) * 16;
        s.off[r] = o;
        o += s.width[r];
    }
    return s;
}

typedef struct {
    shape sh;
    fc_xb_group *g;
    fc_buffer *src[SETS][MAXR], *dst[SETS][MAXR];
    uint8_t *host[SETS][MAXR];     /* each rank's source runs (height x width, packed) */
} rig;

static void rig_free(rig *t)
{
    for (int i = 0; i < SETS; i++)
        for (int r = 0; r < g_n; r++) {
            fc_buffer_free(t->src[i][r]);
            fc_buffer_free(t->dst[i][r]);
            free(t->host[i][r]);
        }
    fc_xb_group_free(t->g);
    memset(t, 0, sizeof(*t));
}

static void new_sources(rig *t, int i)
{
    for (int r = 0; r < g_n; r++) {
        const size_t n = t->sh.width[r] * t->sh.height;
        for (size_t k = 0; k < n; k++)
            t->host[i][r][k] = (uint8_t)rng();
        fc_buffer_from_cpu(t->src[i][r], t->host[i][r]);
    }
}

/* height < 0: |height| rows, rank 1's run empty (its share goes to rank 0). */
static int rig_init(rig *t, size_t row, long height_arg)
{
    memset(t, 0, sizeof(*t));
    const size_t height = (size_t)(height_arg < 0 ? -height_arg : height_arg);
    t->sh = make_shape(row, height, g_n);
    if (height_arg < 0) {
        t->sh.width[0] += t->sh.width[1];
        t->sh.width[1] = 0;
        t->sh.off[1] = 0;
    }
    t->g = fc_xb_group_new(g_ctx, g_n, SITES, t->sh.width[0] * height);
    if (!t->g)
        return 0;
    uint8_t *zero = calloc(1, row * height);
    int ok = zero != NULL;
    for (int i = 0; ok && i < SETS; i++)
        for (int r = 0; ok && r < g_n; r++) {
            const size_t sb = t->sh.width[r] ? t->sh.width[r] * height : 16;
            t->host[i][r] = malloc(sb);
            ok = t->host[i][r] != NULL;
            t->src[i][r] = ok ? fc_buffer_from_ptr_ctx(g_ctx[r], zero, sb) : NULL;
            t->dst[i][r] = ok ? fc_buffer_from_ptr_ctx(g_ctx[r], zero, row * height) : NULL;
            ok = t->src[i][r] && t->dst[i][r];
        }
    free(zero);
    for (int i = 0; ok && i < SETS; i++)
        new_sources(t, i);
    return ok;
}

static int call(rig *t, int i, int site, int r)
{
    return fc_xb_gather_async(t->g, r, site, t->dst[i], t->src[i][r], t->sh.width[r], t->sh.width, t->sh.off,
                              t->sh.row, (int)t->sh.height) == 0;
}

static int call_all(rig *t, int i, int site)
{
    int ok = 1;
    for (int r = 0; ok && r < g_n; r++)
        ok = call(t, i, site, r);
    return ok;
}

static void sync_all(void)
{
    for (int r = 0; r < g_n; r++)
        fc_sync_ctx(g_ctx[r]);
}

/* Every rank's dst holds every rank's runs at their offsets. */
static int set_ok(rig *t, int i)
{
    uint8_t *got = malloc(t->sh.row * t->sh.height);
    int ok = got != NULL;
    for (int d = 0; ok && d < g_n; d++) {
        fc_buffer_to_cpu(t->dst[i][d], got);
        for (int r = 0; ok && r < g_n; r++)
            for (size_t h = 0; ok && h < t->sh.height; h++)
                ok = memcmp(got + h * t->sh.row + t->sh.off[r], t->host[i][r] + h * t->sh.width[r],
                            t->sh.width[r]) == 0;
    }
    free(got);
    return ok;
}

static void run_direct(size_t row, long height)
{
    rig t;
    int ok = rig_init(&t, row, height);
    ASSERT_TRUE(ok);
    for (int round = 0; ok && round < 30; round++)
        for (int s = 0; ok && s < SITES; s++) {
            new_sources(&t, s);
            ok = call_all(&t, s, s);
            sync_all();
            ok = ok && set_ok(&t, s);
        }
    ASSERT_TRUE(ok);
    printf("    %d ranks on %d boards, %zu x %zu B rows%s: 4 sites x 30 rounds byte-exact\n", g_n,
           fc_xb_group_boards(t.g), t.sh.height, row, height < 0 ? ", rank 1 empty" : "");
    if (ok && height > 0) {   /* refusals (with an empty run, an "overlap" is legal) */
        shape bad = t.sh;
        bad.off[1] = bad.off[0];   /* overlapping runs */
        ASSERT_TRUE(fc_xb_gather_async(t.g, 0, 0, t.dst[0], t.src[0][0], bad.width[0], bad.width, bad.off,
                                       bad.row, (int)bad.height) == -1);
        bad = t.sh;
        bad.width[0] -= 8;         /* misaligned */
        ASSERT_TRUE(fc_xb_gather_async(t.g, 0, 0, t.dst[0], t.src[0][0], t.sh.width[0], bad.width, bad.off,
                                       bad.row, (int)bad.height) == -1);
        fc_buffer *wrong[MAXR];
        memcpy(wrong, t.dst[0], sizeof(wrong));
        wrong[0] = t.dst[0][1];    /* rank 0's dst owned by rank 1 */
        ASSERT_TRUE(fc_xb_gather_async(t.g, 0, 0, wrong, t.src[0][0], t.sh.width[0], t.sh.width, t.sh.off,
                                       t.sh.row, (int)t.sh.height) == -1);
    }
    rig_free(&t);
}

static void test_direct(void)
{
    run_direct(16384, 1);
    run_direct(2048, 9);
    run_direct(16384, -1);   /* rank 1 contributes nothing (a rank without the layer's heads) */
}

static void test_waits(void)
{
    rig t;
    int ok = rig_init(&t, 16384, 1);
    fc_event *ev = ok ? fc_event_create_ctx(g_ctx[0]) : NULL;
    ASSERT_TRUE(ok && ev);
    if (!ok || !ev) {
        fc_event_free(ev);
        rig_free(&t);
        return;
    }
    ASSERT_TRUE(call(&t, 0, 0, 0));
    ASSERT_TRUE(fc_event_record_ctx(g_ctx[0], ev) == 0);
    struct timespec ts = { 0, 200 * 1000 * 1000 };
    nanosleep(&ts, NULL);
    const int pending = fc_event_query(ev);   /* 1 = still waiting for the others */
    printf("    rank 0 alone after 200 ms: %s\n", pending == 1 ? "waiting" : "finished");
    ASSERT_TRUE(pending == 1);
    for (int r = 1; r < g_n; r++)
        ASSERT_TRUE(call(&t, 0, 0, r));
    sync_all();
    ASSERT_TRUE(set_ok(&t, 0));
    fc_event_free(ev);
    rig_free(&t);
}

static void test_unsynced(void)
{
    rig t;
    int ok = rig_init(&t, 16384, 1);
    ASSERT_TRUE(ok);
    for (int k = 0; ok && k < 200; k++)
        ok = call_all(&t, k % SETS, k % SITES);
    sync_all();
    for (int i = 0; ok && i < SETS; i++)
        ok = set_ok(&t, i);
    ASSERT_TRUE(ok);
    printf("    200 unsynced calls a rank byte-exact\n");
    rig_free(&t);
}

/* 8 calls on every rank in one graph captured on rank 0 (the others joined by events). */
static fc_graph *capture(rig *t, fc_event **ev)
{
    if (fc_graph_begin_ctx(g_ctx[0]) != 0)
        return NULL;
    int ok = fc_event_record_ctx(g_ctx[0], ev[0]) == 0;
    for (int r = 1; ok && r < g_n; r++)
        ok = fc_event_wait_ctx(g_ctx[r], ev[0]) == 0;
    for (int i = 0; ok && i < SETS; i++)
        ok = call_all(t, i, i % SITES);
    for (int r = 1; ok && r < g_n; r++)
        ok = fc_event_record_ctx(g_ctx[r], ev[r]) == 0 && fc_event_wait_ctx(g_ctx[0], ev[r]) == 0;
    fc_graph *gr = fc_graph_end_ctx(g_ctx[0]);
    if (!ok) {
        fc_graph_free(gr);
        return NULL;
    }
    return gr;
}

static void test_graph(void)
{
    rig t;
    fc_event *ev[MAXR] = { 0 };
    int ok = rig_init(&t, 16384, 1);
    for (int r = 0; ok && r < g_n; r++)
        ok = (ev[r] = fc_event_create_ctx(g_ctx[r])) != NULL;
    fc_graph *gr = ok ? capture(&t, ev) : NULL;
    ASSERT_TRUE(gr != NULL);
    for (int rep = 0; gr && rep < 3; rep++) {
        for (int i = 0; i < SETS; i++)
            new_sources(&t, i);
        ASSERT_TRUE(fc_graph_launch(gr) == 0);
        sync_all();
        for (int i = 0; i < SETS; i++)
            ASSERT_TRUE(set_ok(&t, i));
    }
    printf("    %d-rank graph of 8 calls replayed byte-exactly 3 times\n", g_n);
    fc_graph_free(gr);
    for (int r = 0; r < g_n; r++)
        fc_event_free(ev[r]);
    rig_free(&t);
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void bench(void)
{
    const size_t rows[] = { 8192, 16384, 18432, 65536 };
    for (size_t k = 0; k < sizeof(rows) / sizeof(rows[0]); k++) {
        rig t;
        fc_event *ev[MAXR] = { 0 };
        if (!rig_init(&t, rows[k], 1)) {
            rig_free(&t);
            continue;
        }
        for (int i = 0; i < 20; i++)
            call_all(&t, i % SETS, i % SITES);
        sync_all();
        const int n = 400;
        double t0 = now_us();
        for (int i = 0; i < n; i++)
            call_all(&t, i % SETS, i % SITES);
        sync_all();
        const double direct = (now_us() - t0) / n;
        int ok = 1;
        for (int r = 0; ok && r < g_n; r++)
            ok = (ev[r] = fc_event_create_ctx(g_ctx[r])) != NULL;
        fc_graph *gr = ok ? capture(&t, ev) : NULL;
        double graphed = -1;
        if (gr) {
            fc_graph_launch(gr);
            sync_all();
            t0 = now_us();
            for (int rep = 0; rep < 50; rep++)
                fc_graph_launch(gr);
            sync_all();
            graphed = (now_us() - t0) / (50.0 * SETS);
        }
        printf("XBBENCH ranks=%d boards=%d row=%zu direct_us=%.1f graph_us=%.1f exact=%d\n", g_n,
               fc_xb_group_boards(t.g), rows[k], direct, graphed, set_ok(&t, 0));
        fc_graph_free(gr);
        for (int r = 0; r < g_n; r++)
            fc_event_free(ev[r]);
        rig_free(&t);
    }
}

/* Rank 0 alone: its wait must end in a trap within the bound, never hang. */
static int abort_case(void)
{
    rig t;
    if (!rig_init(&t, 16384, 1))
        return 1;
    fc_event *ev = fc_event_create_ctx(g_ctx[0]);
    if (!ev)
        return 1;
    const double t0 = now_us();
    call(&t, 0, 0, 0);
    fc_event_record_ctx(g_ctx[0], ev);
    const int rc = fc_event_sync(ev);
    const double sec = (now_us() - t0) / 1e6;
    printf("XBABORT rank 0 alone: sync rc=%d after %.2f s (want an error within ~5 s)\n", rc, sec);
    return rc != 0 && sec < 10.0 ? 0 : 1;
}

int main(void)
{
    printf("Cross-Board Gather Tests\n");
    printf("========================\n");
    const char *e = getenv("FC_XB_RANKS");
    g_n = e ? atoi(e) : 2;
    if (g_n < 2 || g_n > MAXR || fc_init() != 0) {
        printf("  [SKIP] need FC_XB_RANKS in 2..%d and a CUDA device\n", MAXR);
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    g_ctx[0] = fc_default_ctx();
    for (int r = 1; r < g_n; r++)
        if (!(g_ctx[r] = fc_cuda_init_device(r))) {
            printf("  [SKIP] die %d not visible\n", r);
            return 1;
        }
    for (int r = 0; r < g_n; r++)
        printf("  rank %d = device %d\n", r, fc_cuda_ctx_device_id(g_ctx[r]));
    if (getenv("FC_XB_ABORT"))
        return abort_case();
    RUN_TEST(direct);
    RUN_TEST(waits);
    RUN_TEST(unsynced);
    RUN_TEST(graph);
    if (getenv("FC_XB_BENCH"))
        bench();
    for (int r = 1; r < g_n; r++)
        fc_cuda_ctx_free(g_ctx[r]);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
