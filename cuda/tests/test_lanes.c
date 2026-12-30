/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_lanes.c
 * @brief fc_cuda_lane_*: two streams of one context run side by side, so one lane's cross-die wait does not
 *        hold the other's work.
 * @status complete
 * @issues none
 * @todo none
 *
 * Two dies (the first two visible), each with lane 1:
 *   - select: refusals before init and out of range; a kernel and its buffers on lane 1 as on lane 0;
 *   - order: lane 0 -> fork -> lane 1 -> join -> lane 0 over a long chain gives the chained sum;
 *   - sync: fc_sync_ctx on lane 0 waits for lane 1's work;
 *   - crossed: two fc_xb groups over the same dies, issued in crossed order (die 0: group 0 on lane 0, then
 *     group 1 on lane 1; die 1: group 1 on lane 1, then group 0 on lane 0), 30 rounds byte-exact. On one
 *     stream a die would wait for a call the other die queues behind its own wait;
 *   - graph: the crossed order captured in one graph (fork / join on both dies), replayed 3 times.
 * FC_LANES_RED=1 runs crossed with every call on lane 0: it must FAIL (the wait traps, ~2.5 s).
 *
 * Build: make USE_CUDA=1 test-lanes
 * Run: CUDA_DEVICE_ORDER=PCI_BUS_ID ./cuda/tests/test_lanes
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROW    16384   /* bytes per gathered row */
#define CHAIN  (1 << 22)

static fc_cuda_ctx *g_ctx[2];
static int g_red;

static uint32_t rng_state = 2463534242u;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* the red keeps every call on lane 0 */
static int lane(int d, int l)
{
    return g_red ? 0 : fc_cuda_lane_select(g_ctx[d], l);
}

static void test_select(void)
{
    ASSERT_TRUE(fc_cuda_lane_current(g_ctx[0]) == 0);
    ASSERT_TRUE(fc_cuda_lane_select(g_ctx[0], 1) == -1);   /* no lane 1 yet */
    ASSERT_TRUE(fc_cuda_lane_fork(g_ctx[0]) == -1);
    ASSERT_TRUE(fc_cuda_lane_select(g_ctx[0], 0) == 0);
    for (int d = 0; d < 2; d++) {
        ASSERT_TRUE(fc_cuda_lane_init(g_ctx[d]) == 0);
        ASSERT_TRUE(fc_cuda_lane_init(g_ctx[d]) == 0);     /* idempotent */
    }
    ASSERT_TRUE(fc_cuda_lane_select(g_ctx[0], 2) == -1);
    ASSERT_TRUE(fc_cuda_lane_select(g_ctx[0], -1) == -1);
    ASSERT_TRUE(fc_cuda_lane_current(g_ctx[0]) == 0);
    const int n = 4096;
    float *a = malloc(n * sizeof(float)), *b = malloc(n * sizeof(float)), *got = malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) {
        a[i] = (float)(rng() % 1000);
        b[i] = (float)(rng() % 1000);
    }
    fc_buffer *A = fc_buffer_from_ptr_ctx(g_ctx[0], a, n * sizeof(float));
    fc_buffer *B = fc_buffer_from_ptr_ctx(g_ctx[0], b, n * sizeof(float));
    fc_buffer *C = fc_buffer_alloc_ctx(g_ctx[0], n * sizeof(float));
    ASSERT_TRUE(A && B && C);
    ASSERT_TRUE(fc_cuda_lane_select(g_ctx[0], 1) == 0);
    ASSERT_TRUE(fc_cuda_lane_current(g_ctx[0]) == 1);
    fc_add_ctx(g_ctx[0], A, B, C, n);
    fc_sync_ctx(g_ctx[0]);
    fc_buffer_to_cpu(C, got);
    int ok = 1;
    for (int i = 0; i < n; i++)
        ok &= got[i] == a[i] + b[i];
    ASSERT_TRUE(ok);
    ASSERT_TRUE(fc_cuda_lane_select(g_ctx[0], 0) == 0);
    printf("    a kernel on lane 1 over lane-0 buffers exact\n");
    fc_buffer_free(A);
    fc_buffer_free(B);
    fc_buffer_free(C);
    free(a);
    free(b);
    free(got);
}

/* lane 0: X = 1 + 1; lane 1: X += 1 (x 8); lane 0: X += 1. Every element 11 only if each lane waits. */
static void test_order(void)
{
    fc_cuda_ctx *c = g_ctx[0];
    float *one = malloc(CHAIN * sizeof(float)), *got = malloc(CHAIN * sizeof(float));
    for (int i = 0; i < CHAIN; i++)
        one[i] = 1.0f;
    fc_buffer *O = fc_buffer_from_ptr_ctx(c, one, CHAIN * sizeof(float));
    fc_buffer *X = fc_buffer_alloc_ctx(c, CHAIN * sizeof(float));
    ASSERT_TRUE(O && X);
    fc_add_ctx(c, O, O, X, CHAIN);
    ASSERT_TRUE(fc_cuda_lane_fork(c) == 0);
    fc_cuda_lane_select(c, 1);
    for (int k = 0; k < 8; k++)
        fc_add_ctx(c, X, O, X, CHAIN);
    fc_cuda_lane_select(c, 0);
    ASSERT_TRUE(fc_cuda_lane_join(c) == 0);
    fc_add_ctx(c, X, O, X, CHAIN);
    fc_sync_ctx(c);
    fc_buffer_to_cpu(X, got);
    int ok = 1;
    for (int i = 0; i < CHAIN; i++)
        ok &= got[i] == 11.0f;
    ASSERT_TRUE(ok);
    printf("    lane 0 -> fork -> lane 1 -> join -> lane 0 over %d floats: every element 11\n", CHAIN);
    fc_buffer_free(O);
    fc_buffer_free(X);
    free(one);
    free(got);
}

/* fc_sync_ctx with lane 0 selected also drains lane 1. */
static void test_sync(void)
{
    fc_cuda_ctx *c = g_ctx[0];
    fc_buffer *X = fc_buffer_alloc_ctx(c, CHAIN * sizeof(float));
    fc_cuda_lane_select(c, 1);
    fc_event *ev = fc_event_create_ctx(c);
    ASSERT_TRUE(X && ev);
    for (int k = 0; k < 32; k++)
        fc_add_ctx(c, X, X, X, CHAIN);
    ASSERT_TRUE(fc_event_record_ctx(c, ev) == 0);
    fc_cuda_lane_select(c, 0);
    fc_sync_ctx(c);
    ASSERT_TRUE(fc_event_query(ev) == 0);
    printf("    fc_sync_ctx on lane 0 drained lane 1\n");
    fc_event_free(ev);
    fc_buffer_free(X);
}

typedef struct {
    fc_xb_group *g[2];
    fc_buffer *src[2][2], *dst[2][2];   /* [group][die] */
    uint8_t host[2][2][ROW / 2];
    size_t width[2], off[2];
} rig;

static void rig_free(rig *t)
{
    for (int k = 0; k < 2; k++) {
        for (int d = 0; d < 2; d++) {
            fc_buffer_free(t->src[k][d]);
            fc_buffer_free(t->dst[k][d]);
        }
        fc_xb_group_free(t->g[k]);
    }
    memset(t, 0, sizeof(*t));
}

static void new_sources(rig *t)
{
    for (int k = 0; k < 2; k++)
        for (int d = 0; d < 2; d++) {
            for (size_t i = 0; i < ROW / 2; i++)
                t->host[k][d][i] = (uint8_t)rng();
            fc_buffer_from_cpu(t->src[k][d], t->host[k][d]);
        }
}

static int rig_init(rig *t)
{
    memset(t, 0, sizeof(*t));
    t->width[0] = t->width[1] = ROW / 2;
    t->off[1] = ROW / 2;
    int ok = 1;
    for (int k = 0; ok && k < 2; k++) {
        ok = (t->g[k] = fc_xb_group_new(g_ctx, 2, 1, ROW / 2)) != NULL;
        for (int d = 0; ok && d < 2; d++)
            ok = (t->src[k][d] = fc_buffer_alloc_ctx(g_ctx[d], ROW / 2)) != NULL &&
                 (t->dst[k][d] = fc_buffer_alloc_ctx(g_ctx[d], ROW)) != NULL;
    }
    if (ok)
        new_sources(t);
    return ok;
}

static int call(rig *t, int k, int d)
{
    return fc_xb_gather_async(t->g[k], d, 0, t->dst[k], t->src[k][d], ROW / 2, t->width, t->off, ROW, 1) == 0;
}

/* die 0: group 0 on lane 0, group 1 on lane 1; die 1: group 1 on lane 1, group 0 on lane 0. */
static int crossed(rig *t)
{
    int ok = lane(0, 0) == 0 && call(t, 0, 0);
    ok = ok && lane(1, 1) == 0 && call(t, 1, 1);
    ok = ok && lane(0, 1) == 0 && call(t, 1, 0);
    ok = ok && lane(1, 0) == 0 && call(t, 0, 1);
    return ok && lane(0, 0) == 0;
}

static int rig_ok(rig *t)
{
    uint8_t got[ROW];
    int ok = 1;
    for (int k = 0; k < 2; k++)
        for (int d = 0; d < 2; d++) {
            fc_buffer_to_cpu(t->dst[k][d], got);
            for (int r = 0; r < 2; r++)
                ok &= memcmp(got + t->off[r], t->host[k][r], ROW / 2) == 0;
        }
    return ok;
}

static void test_crossed(void)
{
    rig t;
    int ok = rig_init(&t);
    ASSERT_TRUE(ok);
    for (int round = 0; ok && round < 30; round++) {
        new_sources(&t);
        ok = crossed(&t);
        fc_sync_ctx(g_ctx[0]);
        fc_sync_ctx(g_ctx[1]);
        ok = ok && rig_ok(&t);
    }
    ASSERT_TRUE(ok);
    printf("    two groups in crossed order on two lanes: 30 rounds byte-exact\n");
    rig_free(&t);
}

static void test_graph(void)
{
    rig t;
    fc_event *ev[2] = { fc_event_create_ctx(g_ctx[0]), fc_event_create_ctx(g_ctx[1]) };
    int ok = rig_init(&t) && ev[0] && ev[1] && fc_graph_begin_ctx(g_ctx[0]) == 0;
    ASSERT_TRUE(ok);
    if (ok) {
        ok = fc_event_record_ctx(g_ctx[0], ev[0]) == 0 && fc_event_wait_ctx(g_ctx[1], ev[0]) == 0;
        for (int d = 0; ok && d < 2; d++)
            ok = fc_cuda_lane_fork(g_ctx[d]) == 0;
        ok = ok && crossed(&t);
        for (int d = 0; ok && d < 2; d++)
            ok = fc_cuda_lane_join(g_ctx[d]) == 0;
        ok = ok && fc_event_record_ctx(g_ctx[1], ev[1]) == 0 && fc_event_wait_ctx(g_ctx[0], ev[1]) == 0;
        fc_graph *gr = fc_graph_end_ctx(g_ctx[0]);
        ASSERT_TRUE(ok && gr);
        for (int rep = 0; ok && gr && rep < 3; rep++) {
            new_sources(&t);
            ASSERT_TRUE(fc_graph_launch(gr) == 0);
            fc_sync_ctx(g_ctx[0]);
            fc_sync_ctx(g_ctx[1]);
            ASSERT_TRUE(rig_ok(&t));
        }
        printf("    crossed order in one graph (fork / join on both dies) replayed 3 times\n");
        fc_graph_free(gr);
    }
    fc_event_free(ev[0]);
    fc_event_free(ev[1]);
    rig_free(&t);
}

int main(void)
{
    printf("Lane Tests\n");
    printf("==========\n");
    g_red = getenv("FC_LANES_RED") != NULL;
    if (fc_init() != 0 || !(g_ctx[0] = fc_default_ctx()) || !(g_ctx[1] = fc_cuda_init_device(1))) {
        printf("  [SKIP] need two CUDA devices\n");
        TEST_REPORT();
        return 1;
    }
    for (int d = 0; d < 2; d++)
        printf("  die %d = device %d\n", d, fc_cuda_ctx_device_id(g_ctx[d]));
    if (g_red) {
        printf("  RED: every call on lane 0 (must FAIL)\n");
        RUN_TEST(crossed);
    } else {
        RUN_TEST(select);
        RUN_TEST(order);
        RUN_TEST(sync);
        RUN_TEST(crossed);
        RUN_TEST(graph);
    }
    fc_cuda_ctx_free(g_ctx[1]);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
