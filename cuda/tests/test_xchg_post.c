/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_xchg_post.c
 * @brief fc_xchg_post_2d_async (handshake posted into the waiter's memory; pull or push):
 *        both halves byte-exact, the wait holds, counters shared with fc_xchg_2d, graph replay,
 *        and a microbench against fc_xchg_2d at Qwen4's decode exchange shapes.
 * @status complete
 * @issues none
 * @todo none
 *
 * Gates, for mode 0 (post, pull) and mode 1 (push):
 *   - direct: 4 slots x 50 rounds, host-synced, new sources every round; both dies hold
 *     [A | B] rows; cnt and the posted word end at 50;
 *   - waits (pull, push): die B launched alone does not finish until die A launches (the red,
 *     FC_XCHG_RED=1, skips the wait and fails here);
 *   - consumer (pull, push): die A's exchange, then a copy of its dst on its stream, die B
 *     launched 100 ms later: the copy holds B's rows;
 *   - unsynced: 400 launches a die with no host sync (8 buffer sets), all correct;
 *   - mixed: fc_xchg_2d, mode 0 and mode 1 taking turns on the same slots, unsynced;
 *   - graph: 8 exchanges over both dies captured (fork and join only), replayed 3 times;
 *   - refusals: too many rows, a peer buffer on the stream's own die, misaligned width.
 * Bench (printed, not gated): a captured graph of 80 exchanges (Qwen4's E1-E4 per layer, 20
 * layers, at 1 and 2 token rows) replayed 20 times; us per exchange for each call.
 *
 * Build: make USE_CUDA=1 test-xchg-post
 * Run (two dies of one board): CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5 ...
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The E3 hid gather at n = 1: 9 rows of 1 KiB halves into 2 KiB rows. */
#define W     1024
#define H     9
#define SP    W
#define DP    (2 * W)
#define SLOTS 4
#define SETS  8

static uint32_t rng_state = 2463534242u;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static void fill(uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        p[i] = (uint8_t)rng();
}

static int rows_ok(const uint8_t *got, const uint8_t *a, const uint8_t *b)
{
    for (size_t r = 0; r < H; r++)
        if (memcmp(got + r * DP, a + r * SP, W) || memcmp(got + r * DP + W, b + r * SP, W))
            return 0;
    return 1;
}

typedef struct {
    fc_cuda_ctx *a, *b;
    fc_buffer *sa[SETS], *sb[SETS], *da[SETS], *db[SETS];
    fc_buffer *ya, *yb;   /* sync words, SLOTS x FC_XCHG_SYNC_BYTES each */
    uint8_t *ha[SETS], *hb[SETS];
} pair;

static void pair_free(pair *p)
{
    for (int i = 0; i < SETS; i++) {
        fc_buffer_free(p->sa[i]); fc_buffer_free(p->sb[i]);
        fc_buffer_free(p->da[i]); fc_buffer_free(p->db[i]);
        free(p->ha[i]); free(p->hb[i]);
    }
    fc_buffer_free(p->ya);
    fc_buffer_free(p->yb);
    fc_cuda_ctx_free(p->b);
    memset(p, 0, sizeof(*p));
}

/* 1 ready, 0 no peer-capable second die, -1 failure. */
static int pair_init(pair *p)
{
    static const uint8_t zero[SLOTS * FC_XCHG_SYNC_BYTES];
    uint8_t *d0 = calloc(1, DP * H);
    memset(p, 0, sizeof(*p));
    p->a = fc_default_ctx();
    p->b = fc_cuda_init_device(1);
    if (!d0 || !p->b || fc_cuda_enable_peer(p->a, p->b) != 0) {
        free(d0);
        fc_cuda_ctx_free(p->b);
        p->b = NULL;
        return 0;
    }
    int ok = 1;
    for (int i = 0; ok && i < SETS; i++) {
        p->ha[i] = malloc(SP * H);
        p->hb[i] = malloc(SP * H);
        ok = p->ha[i] && p->hb[i];
        if (ok) {
            fill(p->ha[i], SP * H);
            fill(p->hb[i], SP * H);
        }
        p->sa[i] = ok ? fc_buffer_from_ptr_ctx(p->a, p->ha[i], SP * H) : NULL;
        p->sb[i] = ok ? fc_buffer_from_ptr_ctx(p->b, p->hb[i], SP * H) : NULL;
        p->da[i] = ok ? fc_buffer_from_ptr_ctx(p->a, d0, DP * H) : NULL;
        p->db[i] = ok ? fc_buffer_from_ptr_ctx(p->b, d0, DP * H) : NULL;
        ok = p->sa[i] && p->sb[i] && p->da[i] && p->db[i];
    }
    p->ya = ok ? fc_buffer_from_ptr_ctx(p->a, zero, sizeof(zero)) : NULL;
    p->yb = ok ? fc_buffer_from_ptr_ctx(p->b, zero, sizeof(zero)) : NULL;
    free(d0);
    return ok && p->ya && p->yb ? 1 : -1;
}

/* Die A's (die 0) or B's half of exchange set i through slot s; mode -1 = fc_xchg_2d. */
static int half(pair *p, int die, int i, int s, int mode)
{
    fc_buffer *d = die ? p->db[i] : p->da[i], *pd = die ? p->da[i] : p->db[i];
    fc_buffer *o = die ? p->sb[i] : p->sa[i], *ps = die ? p->sa[i] : p->sb[i];
    fc_buffer *y = die ? p->yb : p->ya, *py = die ? p->ya : p->yb;
    fc_cuda_ctx *c = die ? p->b : p->a;
    const size_t oo = die ? W : 0, po = die ? 0 : W;
    if (mode < 0)
        return fc_xchg_2d_async(d, oo, po, DP, o, ps, SP, W, H, y, py, s, c) == 0;
    return fc_xchg_post_2d_async(d, mode ? pd : NULL, oo, po, DP, o, mode ? NULL : ps, SP, W, H,
                                 y, py, s, mode, c) == 0;
}

static int xchg(pair *p, int i, int s, int mode)
{
    return half(p, 0, i, s, mode) && half(p, 1, i, s, mode);
}

static int set_ok(pair *p, int i)
{
    uint8_t *got = malloc(DP * H);
    int ok = got != NULL;
    if (ok) {
        fc_buffer_to_cpu(p->da[i], got);
        ok = rows_ok(got, p->ha[i], p->hb[i]);
        fc_buffer_to_cpu(p->db[i], got);
        ok = ok && rows_ok(got, p->ha[i], p->hb[i]);
    }
    free(got);
    return ok;
}

static void new_sources(pair *p, int i)
{
    fill(p->ha[i], SP * H);
    fill(p->hb[i], SP * H);
    fc_buffer_from_cpu(p->sa[i], p->ha[i]);
    fc_buffer_from_cpu(p->sb[i], p->hb[i]);
}

/* Every slot on both dies: cnt = n, ticket 0, the partner's post = post. */
static int counters_are(pair *p, unsigned int n, unsigned int post)
{
    unsigned int w[SLOTS * FC_XCHG_SYNC_BYTES / 4];
    for (int d = 0; d < 2; d++) {
        fc_buffer_to_cpu(d ? p->yb : p->ya, w);
        for (int s = 0; s < SLOTS; s++)
            if (w[4 * s + 1] != n || w[4 * s + 2] != 0 || w[4 * s + 3] != post)
                return 0;
    }
    return 1;
}

/* In a test function: a pair, or return (skipped, or failed). */
#define PAIR_OR_SKIP(p)                                              \
    do {                                                             \
        const int r_ = pair_init(p);                                 \
        if (!r_) {                                                   \
            printf("    no peer-capable second die: skipped\n");     \
            return;                                                  \
        }                                                            \
        ASSERT_TRUE(r_ == 1);                                        \
    } while (0)

static void test_direct(void)
{
    for (int mode = 0; mode < 2; mode++) {
        pair p;
        PAIR_OR_SKIP(&p);
        int ok = 1;
        for (int round = 0; ok && round < 50; round++)
            for (int s = 0; ok && s < SLOTS; s++) {
                new_sources(&p, s);
                ok = xchg(&p, s, s, mode);
                fc_sync_ctx(p.a);
                fc_sync_ctx(p.b);
                ok = ok && set_ok(&p, s);
            }
        ASSERT_TRUE(ok);
        ASSERT_TRUE(counters_are(&p, 50, 50));
        /* Refusals: too many rows; the far buffer on the stream's die; misaligned width. */
        ASSERT_TRUE(fc_xchg_post_2d_async(p.da[0], NULL, 0, 16, 32, p.sa[0], p.sb[0], 16, 16,
                                          FC_XCHG_POST_MAX_ROWS + 1, p.ya, p.yb, 0, 0, p.a) == -1);
        ASSERT_TRUE(fc_xchg_post_2d_async(p.da[0], p.da[1], 0, W, DP, p.sa[0], NULL, SP, W, H,
                                          p.ya, p.yb, 0, 1, p.a) == -1);
        ASSERT_TRUE(fc_xchg_post_2d_async(p.da[0], NULL, 0, W, DP, p.sa[0], p.sb[0], SP, W - 4, H,
                                          p.ya, p.yb, 0, 0, p.a) == -1);
        printf("    mode %d: 4 slots x 50 rounds byte-exact on both dies; counters at 50\n", mode);
        pair_free(&p);
    }
}

static void test_waits_mode(int mode)
{
    pair p;
    PAIR_OR_SKIP(&p);
    fc_event *eb = fc_event_create_ctx(p.b);
    ASSERT_TRUE(eb != NULL);
    int ok = eb && half(&p, 1, 0, 0, mode) && fc_event_record_ctx(p.b, eb) == 0;
    struct timespec ts = { 0, 200 * 1000 * 1000 };
    nanosleep(&ts, NULL);
    int pending = ok ? fc_event_query(eb) : -1;   /* 1 = still waiting for die A */
    printf("    mode %d: die B alone after 200 ms: %s\n", mode,
           pending == 1 ? "waiting" : "finished");
    ASSERT_TRUE(pending == 1);
    ok = ok && half(&p, 0, 0, 0, mode);
    fc_sync_ctx(p.a);
    fc_sync_ctx(p.b);
    ASSERT_TRUE(ok && set_ok(&p, 0));
    fc_event_free(eb);
    pair_free(&p);
}

static void test_waits_pull(void) { test_waits_mode(0); }
static void test_waits_push(void) { test_waits_mode(1); }

static void test_consumer_mode(int mode)
{
    pair p;
    PAIR_OR_SKIP(&p);
    fc_buffer *snap = fc_buffer_alloc_ctx(p.a, DP * H);
    uint8_t *got = malloc(DP * H);
    int ok = snap && got && half(&p, 0, 0, 0, mode) &&
             fc_buffer_copy_2d_kernel_async(snap, 0, DP, p.da[0], 0, DP, DP, H, p.a) == 0;
    struct timespec ts = { 0, 100 * 1000 * 1000 };
    nanosleep(&ts, NULL);
    ok = ok && half(&p, 1, 0, 0, mode);
    fc_sync_ctx(p.a);
    fc_sync_ctx(p.b);
    if (ok)
        fc_buffer_to_cpu(snap, got);
    ASSERT_TRUE(ok && rows_ok(got, p.ha[0], p.hb[0]));
    printf("    mode %d: a copy queued after die A's exchange holds die B's rows\n", mode);
    free(got);
    fc_buffer_free(snap);
    pair_free(&p);
}

static void test_consumer_pull(void) { test_consumer_mode(0); }
static void test_consumer_push(void) { test_consumer_mode(1); }

static void test_unsynced(void)
{
    for (int mode = 0; mode < 2; mode++) {
        pair p;
        PAIR_OR_SKIP(&p);
        int ok = 1;
        for (int i = 0; ok && i < 400; i++)
            ok = xchg(&p, i % SETS, i % SLOTS, mode);
        fc_sync_ctx(p.a);
        fc_sync_ctx(p.b);
        for (int i = 0; ok && i < SETS; i++)
            ok = set_ok(&p, i);
        ASSERT_TRUE(ok);
        ASSERT_TRUE(counters_are(&p, 100, 100));
        printf("    mode %d: 400 unsynced launches a die byte-exact; counters at 100\n", mode);
        pair_free(&p);
    }
}

static void test_mixed(void)
{
    pair p;
    PAIR_OR_SKIP(&p);
    int ok = 1;
    for (int i = 0; ok && i < 240; i++)
        ok = xchg(&p, i % SETS, i % SLOTS, i / SLOTS % 3 - 1);   /* -1, 0, 1 by round */
    fc_sync_ctx(p.a);
    fc_sync_ctx(p.b);
    for (int i = 0; ok && i < SETS; i++)
        ok = set_ok(&p, i);
    ASSERT_TRUE(ok);
    ASSERT_TRUE(counters_are(&p, 60, 60));   /* round 59 (target 60) is a mode 1 round */
    printf("    fc_xchg_2d, mode 0 and mode 1 by turns on 4 slots: 240 exchanges byte-exact\n");
    pair_free(&p);
}

static void test_graph(void)
{
    for (int mode = 0; mode < 2; mode++) {
        pair p;
        PAIR_OR_SKIP(&p);
        fc_event *ea = fc_event_create_ctx(p.a), *eb = fc_event_create_ctx(p.b);
        int ok = ea && eb && fc_graph_begin_ctx(p.a) == 0;
        ASSERT_TRUE(ok);
        ok = ok && fc_event_record_ctx(p.a, ea) == 0 && fc_event_wait_ctx(p.b, ea) == 0;
        for (int i = 0; ok && i < SETS; i++)
            ok = xchg(&p, i, i % SLOTS, mode);
        ok = ok && fc_event_record_ctx(p.b, eb) == 0 && fc_event_wait_ctx(p.a, eb) == 0;
        fc_graph *gr = ea && eb ? fc_graph_end_ctx(p.a) : NULL;
        ASSERT_TRUE(ok && gr);
        for (int rep = 0; ok && gr && rep < 3; rep++) {
            for (int i = 0; i < SETS; i++)
                new_sources(&p, i);
            ASSERT_TRUE(fc_graph_launch(gr) == 0);
            fc_sync_ctx(p.a);
            fc_sync_ctx(p.b);
            for (int i = 0; i < SETS; i++)
                ASSERT_TRUE(set_ok(&p, i));
        }
        ASSERT_TRUE(counters_are(&p, 6, 6));
        printf("    mode %d: 8-exchange two-die graph replayed byte-exactly 3 times\n", mode);
        fc_graph_free(gr);
        fc_event_free(ea);
        fc_event_free(eb);
        pair_free(&p);
    }
}

/* ---- Bench: Qwen4's four exchanges of a layer (row counts at 1 token, width of a half). ---- */
enum { NSHAPE = 4, LAYERS = 20, REPS = 20 };
static const int shape_rows[NSHAPE] = { 2, 1, 9, 2 };          /* E1 (GDN), E2, E3, E4 */
static const int shape_w[NSHAPE] = { 4096, 4096, 1024, 4096 }; /* bytes per half row */

typedef struct {
    fc_buffer *s[2], *d[2];
} bset;

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

/* us per exchange for one call (mode -1 / 0 / 1) at n token rows, or -1. */
static double bench_mode(pair *p, bset *b, int n, int mode)
{
    fc_cuda_ctx *c[2] = { p->a, p->b };
    fc_buffer *y[2] = { p->ya, p->yb };
    fc_event *ea = fc_event_create_ctx(p->a), *eb = fc_event_create_ctx(p->b);
    int ok = ea && eb && fc_graph_begin_ctx(p->a) == 0;
    ok = ok && fc_event_record_ctx(p->a, ea) == 0 && fc_event_wait_ctx(p->b, ea) == 0;
    for (int l = 0; ok && l < LAYERS; l++)
        for (int e = 0; ok && e < NSHAPE; e++) {
            const size_t w = (size_t)shape_w[e], h = (size_t)(shape_rows[e] * n);
            for (int d = 0; ok && d < 2; d++) {
                const size_t oo = d ? w : 0, po = d ? 0 : w;
                ok = mode < 0 ? fc_xchg_2d_async(b[e].d[d], oo, po, 2 * w, b[e].s[d], b[e].s[1 - d],
                                                 w, w, h, y[d], y[1 - d], e, c[d]) == 0
                              : fc_xchg_post_2d_async(b[e].d[d], b[e].d[1 - d], oo, po, 2 * w,
                                                      b[e].s[d], b[e].s[1 - d], w, w, h, y[d],
                                                      y[1 - d], e, mode, c[d]) == 0;
            }
        }
    ok = ok && fc_event_record_ctx(p->b, eb) == 0 && fc_event_wait_ctx(p->a, eb) == 0;
    fc_graph *gr = ea && eb ? fc_graph_end_ctx(p->a) : NULL;
    double us = -1;
    if (ok && gr && fc_graph_launch(gr) == 0) {   /* one warm replay */
        fc_sync_ctx(p->a);
        fc_sync_ctx(p->b);
        const double t0 = now_us();
        for (int r = 0; ok && r < REPS; r++)
            ok = fc_graph_launch(gr) == 0;
        fc_sync_ctx(p->a);
        fc_sync_ctx(p->b);
        if (ok)
            us = (now_us() - t0) / (REPS * LAYERS * NSHAPE);
    }
    fc_graph_free(gr);
    fc_event_free(ea);
    fc_event_free(eb);
    return us;
}

static void test_bench(void)
{
    pair p;
    PAIR_OR_SKIP(&p);
    bset b[NSHAPE];
    memset(b, 0, sizeof(b));
    int ok = 1;
    for (int e = 0; ok && e < NSHAPE; e++) {
        const size_t w = (size_t)shape_w[e], h = (size_t)shape_rows[e] * 2;   /* up to 2 rows */
        for (int d = 0; ok && d < 2; d++) {
            fc_cuda_ctx *c = d ? p.b : p.a;
            b[e].s[d] = fc_buffer_alloc_ctx(c, w * h);
            b[e].d[d] = fc_buffer_alloc_ctx(c, 2 * w * h);
            ok = b[e].s[d] && b[e].d[d];
        }
    }
    ASSERT_TRUE(ok);
    for (int n = 1; ok && n <= 2; n++) {
        const double old = bench_mode(&p, b, n, -1), post = bench_mode(&p, b, n, 0),
                     push = bench_mode(&p, b, n, 1);
        printf("    BENCH rows=%d us/exchange xchg_2d=%.2f post_pull=%.2f push=%.2f "
               "(x%d a die a step: saved %.0f / %.0f us)\n",
               n, old, post, push, LAYERS * NSHAPE, (old - post) * LAYERS * NSHAPE,
               (old - push) * LAYERS * NSHAPE);
        ASSERT_TRUE(old > 0 && post > 0 && push > 0);
    }
    for (int e = 0; e < NSHAPE; e++)
        for (int d = 0; d < 2; d++) {
            fc_buffer_free(b[e].s[d]);
            fc_buffer_free(b[e].d[d]);
        }
    pair_free(&p);
}

int main(void)
{
    printf("Two-Die Exchange, Posted Handshake\n");
    printf("==================================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    RUN_TEST(direct);
    RUN_TEST(waits_pull);
    RUN_TEST(waits_push);
    RUN_TEST(consumer_pull);
    RUN_TEST(consumer_push);
    RUN_TEST(unsynced);
    RUN_TEST(mixed);
    RUN_TEST(graph);
    RUN_TEST(bench);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
