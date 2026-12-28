/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_cuda_walk.c
 * @brief  CPU reference of the match walk (ingot_cuda_walk.h) against the codec: a file's match
 *         entries decoded as walks (one per layer, and the whole file as one) by 1, 3 and 64
 *         workers in round-robin and seeded uneven interleavings equal the codec's decode and
 *         their directory hashes, with no stall. Reds: items in reverse order with fewer
 *         workers than items stall (the watchdog flags them and the output is wrong); with
 *         INGOT_CUDA_RED_NOWAIT (built as test_ingot_cuda_walk_red) the outputs differ.
 *   Usage: build/test_ingot_cuda_walk [FILE.ingot]   (default: a synthetic chained model)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lib/test.h"
#include "ingot/core/ingot_hash.h"
#include "ingot/cuda/ingot_cuda_reference.h"
#include "ingot/cuda/ingot_cuda_walk_host.h"
#include "ingot/tests/ingot_walk_files.h"

#define DIR "build/test_data"

static const char *g_file;  /* the .ingot under test */
static ingot_reader *g_r;
static walk_plan g_plan;
static uint8_t **g_want;    /* [count]: codec decode of every match entry and resident source */

static int load_expected(void) {
    size_t count = ingot_reader_count(g_r), n = g_plan.n + g_plan.nres;
    size_t *idx = malloc((n ? n : 1) * sizeof(size_t));
    uint8_t **out = malloc((n ? n : 1) * sizeof(uint8_t *));
    g_want = calloc(count, sizeof(uint8_t *));
    for (size_t k = 0; k < g_plan.n; k++)
        idx[k] = g_plan.entry[k];
    for (size_t k = 0; k < g_plan.nres; k++)
        idx[g_plan.n + k] = g_plan.res[k];
    for (size_t k = 0; k < n; k++)
        out[k] = g_want[idx[k]] = malloc(ingot_reader_entry(g_r, idx[k])->source_size);
    int rc = ingot_reader_decode_many(g_r, n, idx, out, NULL, 4, NULL);
    free(idx);
    free(out);
    return rc;
}

/** One walk on host memory: images, params, outputs, counters. */
typedef struct {
    uint32_t n;
    ingot_cuda_image *img;
    ingot_cuda_params *p;
    const ingot_cuda_params **pp;
    ingot_cuda_walk_tensor *t;
    uint16_t **out;
    uint32_t **status, **parts, *rows_done;
    uint32_t *items, next;
    ingot_cuda_walk w;
} host_walk;

static void host_walk_free(host_walk *h) {
    for (uint32_t k = 0; k < h->n; k++) {
        ingot_cuda_image_free(&h->img[k]);
        free(h->out[k]), free(h->status[k]), free(h->parts[k]);
    }
    free(h->img), free(h->p), free(h->pp), free(h->t), free(h->out), free(h->status);
    free(h->parts), free(h->rows_done), free(h->items);
    memset(h, 0, sizeof(*h));
}

/* Build the walk of plan entries [first, first + n); sources before `first` are read from the
 * codec's decode (resident), later ones from this walk's outputs. */
static int host_walk_build(size_t first, uint32_t n, int reverse, host_walk *h) {
    memset(h, 0, sizeof(*h));
    h->n = n;
    h->img = calloc(n, sizeof(*h->img)), h->p = calloc(n, sizeof(*h->p));
    h->pp = calloc(n, sizeof(*h->pp)), h->t = calloc(n, sizeof(*h->t));
    h->out = calloc(n, sizeof(*h->out)), h->status = calloc(n, sizeof(*h->status));
    h->parts = calloc(n, sizeof(*h->parts)), h->rows_done = calloc(n, sizeof(uint32_t));
    int rc = 0;
    for (uint32_t k = 0; !rc && k < n; k++) {
        size_t i = g_plan.entry[first + k];
        const ingot_entry *e = ingot_reader_entry(g_r, i);
        uint64_t size = 0;
        const uint8_t *pay = ingot_reader_payload(g_r, i, &size);
        rc = ingot_cuda_image_build(e, pay, size, &h->img[k]);
        if (rc)
            break;
        ingot_cuda_params *p = &h->p[k];
        ingot_cuda_image_params(&h->img[k], (uint64_t)(uintptr_t)h->img[k].image, p);
        h->out[k] = malloc(e->source_size);
        memset(h->out[k], 0xFF, e->source_size); /* poison: a read before its decode shows */
        h->status[k] = calloc(p->block_count, 4);
        h->parts[k] = calloc(p->rows, 4);
        uint32_t src_walk[INGOT_CUDA_MAX_SOURCES];
        for (uint32_t s = 0; !rc && s < p->source_count; s++) {
            size_t si = g_plan.src[first + k][s], at = walk_plan_find(&g_plan, si);
            const ingot_entry *se = ingot_reader_entry(g_r, si);
            src_walk[s] = INGOT_CUDA_WALK_READY;
            if (h->img[k].shape[s].self)
                continue;
            uint64_t rows, cols, addr = (uint64_t)(uintptr_t)g_want[si];
            ingot_entry_rows_cols(se, &rows, &cols);
            if (at != (size_t)-1 && at >= first && at < first + k) {
                src_walk[s] = (uint32_t)(at - first);
                addr = (uint64_t)(uintptr_t)h->out[at - first];
            }
            rc = ingot_cuda_bind_source(&h->img[k], p, s, addr, rows, cols);
        }
        ingot_cuda_bind_self(p, (uint64_t)(uintptr_t)h->out[k]);
        p->flags = INGOT_CUDA_STORE;
        p->out = (uint64_t)(uintptr_t)h->out[k];
        p->status = (uint64_t)(uintptr_t)h->status[k];
        h->pp[k] = p;
        if (!rc)
            rc = ingot_cuda_walk_tensor_fill(&h->img[k], p, (uint64_t)(uintptr_t)p,
                                             (uint64_t)(uintptr_t)h->parts[k],
                                             (uint64_t)(uintptr_t)&h->rows_done[k], src_walk, k,
                                             &h->t[k]);
    }
    size_t items = rc ? 0 : ingot_cuda_walk_items(h->t, n, h->pp, reverse, NULL);
    h->items = calloc(2 * items + 2, sizeof(uint32_t));
    if (!rc)
        ingot_cuda_walk_items(h->t, n, h->pp, reverse, h->items);
    h->w = (ingot_cuda_walk){(uint64_t)(uintptr_t)h->t, (uint64_t)(uintptr_t)h->items, items,
                             (uint64_t)(uintptr_t)&h->next, 3, n, 0, 0};
    return rc;
}

/* Outputs equal the codec and the directory hash; *bad_status = blocks flagged. */
static int host_walk_same(const host_walk *h, size_t first, int *bad_status) {
    int same = 1;
    *bad_status = 0;
    for (uint32_t k = 0; k < h->n; k++) {
        const ingot_entry *e = ingot_reader_entry(g_r, g_plan.entry[first + k]);
        same &= !memcmp(h->out[k], g_want[g_plan.entry[first + k]], e->source_size);
        same &= ingot_hash64(h->out[k], e->source_size) == e->hash;
        for (uint64_t b = 0; b < h->p[k].block_count; b++)
            *bad_status += h->status[k][b] != 0;
    }
    return same;
}

/* Every batch of the plan (by layer) or the whole file as one walk. */
static void check_walks(int by_layer, uint32_t workers, uint64_t seed) {
    size_t first = 0;
    while (first < g_plan.n) {
        uint32_t n = 1;
        while (by_layer && first + n < g_plan.n && g_plan.batch[first + n] == g_plan.batch[first])
            n++;
        if (!by_layer)
            n = (uint32_t)g_plan.n;
        host_walk h;
        ASSERT_INT_EQ(0, host_walk_build(first, n, 0, &h));
        uint64_t stalls = ingot_cuda_reference_walk(&h.w, workers, seed);
        int bad = 0, same = host_walk_same(&h, first, &bad);
        ASSERT_TRUE(stalls == 0);
        ASSERT_INT_EQ(0, bad);
        ASSERT_TRUE(same);
        host_walk_free(&h);
        first += n;
    }
}

static void test_layer_walks_round_robin(void) { check_walks(1, 1, 0), check_walks(1, 3, 0); }
static void test_layer_walks_uneven(void) {
    for (uint64_t seed = 1; seed <= 4; seed++)
        check_walks(1, 64, seed);
}
static void test_whole_file_walk_uneven(void) { check_walks(0, 64, 7), check_walks(0, 5, 11); }

/* The topological claim's red: items backwards, fewer workers than items. The dependants take
 * every worker and wait for blocks nobody takes: stalls, flagged blocks, wrong output. */
static void test_reverse_order_stalls(void) {
    host_walk h;
    ASSERT_INT_EQ(0, host_walk_build(0, (uint32_t)g_plan.n, 1, &h));
    ASSERT_TRUE(h.w.item_count > 2);
    uint64_t stalls = ingot_cuda_reference_walk(&h.w, 2, 0);
    int bad = 0, same = host_walk_same(&h, 0, &bad);
    printf("  reverse order, 2 workers, %llu items: %llu stalls, %d flagged blocks, %s\n",
           (unsigned long long)h.w.item_count, (unsigned long long)stalls, bad,
           same ? "same" : "differs");
    ASSERT_TRUE(stalls > 0);
    ASSERT_TRUE(bad > 0);
    ASSERT_FALSE(same);
    host_walk_free(&h);
}

/* The plan really chains: self sources across blocks, in-walk sources, a column target. */
static void test_plan_has_chains(void) {
    ASSERT_TRUE(g_plan.n > 0);
    size_t self = 0, inwalk = 0, multi = 0;
    for (size_t k = 0; k < g_plan.n; k++) {
        const ingot_entry *e = ingot_reader_entry(g_r, g_plan.entry[k]);
        multi += e->source_size / 2 > (1u << 18);
        for (uint32_t s = 0; s < g_plan.nsrc[k]; s++) {
            self += g_plan.src[k][s] == g_plan.entry[k];
            inwalk += g_plan.src[k][s] != g_plan.entry[k] &&
                      walk_plan_find(&g_plan, g_plan.src[k][s]) != (size_t)-1;
        }
    }
    printf("  %zu match entries: %zu self sources, %zu match sources, %zu of several blocks\n",
           g_plan.n, self, inwalk, multi);
    ASSERT_TRUE(self > 0);
    ASSERT_TRUE(inwalk > 0);
    ASSERT_TRUE(multi > 0);
}

int main(int argc, char **argv) {
    g_file = argc > 1 ? argv[1] : DIR "/walk.ingot";
    if (argc <= 1 && walk_write_synthetic(DIR "/walk.safetensors", g_file)) {
        fprintf(stderr, "cannot write the synthetic model\n");
        return 1;
    }
    if (ingot_reader_open(g_file, &g_r) || walk_plan_build(g_r, 1, &g_plan) || load_expected()) {
        fprintf(stderr, "%s: cannot plan or decode\n", g_file);
        return 1;
    }
    RUN_TEST(plan_has_chains);
    RUN_TEST(layer_walks_round_robin);
    RUN_TEST(layer_walks_uneven);
    RUN_TEST(whole_file_walk_uneven);
    RUN_TEST(reverse_order_stalls);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
