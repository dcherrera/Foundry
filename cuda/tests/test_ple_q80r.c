/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Engram gather from an Ingot mode 3 Q8_0 row access table on the K80 (fc_ple_gather_q80r):
 *   - partials and owner masks bit-identical to fc_ple_gather_q80 on the raw rows, two shards
 *     split at a coded block, n = 1, 7 and 256 tokens of 16 heads (random rows plus every group,
 *     block and shard edge), no corrupt-stream flag; groups of 256 rows (streams longer than the
 *     kernel's shared-memory copy: read where they are) the same;
 *   - fc_q80r_check: every row of both shards equals its raw bytes; one flipped word in a
 *     shard's copy is caught, and restoring it clears the check;
 *   - checkpoints (fc_q80r_ckpt_build) every 2, 3, 4 and 8 rows: the gather from them
 *     bit-identical to the raw gather, n = 1 and 7, both shards;
 *   - timing: gather_q80r against gather_q80, with and without checkpoints, per launch, n = 1
 *     and n = 256.
 * Red: the PTX built with -DQ80R_RED=1 (code context without the median) or -DFC_Q80R_CK_RED=1
 * (checkpoints without the amax reference) must fail.
 */
#include "lib/test.h"
#include "cuda/fc_cuda.h"
#include "ingot/codec/ingot_q8.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/core/ingot_ggml.h"
#include "ingot/tests/ingot_test_files.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define Q8_DTYPE ((ingot_dtype)(INGOT_DTYPE_GGML + INGOT_GGML_Q8_0))
#define ROWS   20000
#define COLS   128
#define GROUP  16
#define HEADS  16
#define RB     (COLS / 32 * 34)
#define SPLIT  10240          /* shard boundary: a multiple of the 2048-row coded blocks */

static fc_cuda_ctx *g_ctx;
static uint8_t *g_raw;
static ingot_sink g_payload = {.fd = INGOT_SINK_MEMORY};
static ingot_qrow_reader *g_reader;

typedef struct {
    unsigned long long begin, end;
    fc_buffer *table;       /* raw rows */
    fc_buffer *area;        /* row access block area of the shard's blocks */
    uint8_t *area_host;
    size_t area_bytes;
    fc_q80r_shard s;
} shard;

static shard g_sh[2];
static fc_buffer *g_image;

static uint8_t *mixed(size_t rows, size_t cols) {
    uint8_t *q = test_q8_tensor(rows, cols, 0.02);
    for (size_t b = 0; b < rows * cols / 32; b++) {
        uint8_t *blk = q + b * 34;
        switch (test_next() % 23) {
        case 0:
            memset(blk, 0, 34);
            break;
        case 1: {
            uint16_t d16 = test_f32_to_f16((float)(0.0003 + 1e-6 * (double)(test_next() % 1000)));
            blk[0] = (uint8_t)d16;
            blk[1] = (uint8_t)(d16 >> 8);
            break;
        }
        case 2:
            for (int k = 0; k < 32; k++)
                if (blk[2 + k] == 127 || blk[2 + k] == (uint8_t)-127)
                    blk[2 + k] = 100;
            break;
        case 3:
            for (int k = 0; k < 34; k++)
                blk[k] = (uint8_t)test_next();
            break;
        default:
            break;
        }
    }
    return q;
}

/* The shard's blocks [b0, b1) of the payload's block area: offsets rebased, then the bytes. */
static int shard_area(const uint8_t *area, uint64_t blocks, uint64_t b0, uint64_t b1, shard *s) {
    uint64_t lo = ingot_load_u64(area + 8 * b0), hi = ingot_load_u64(area + 8 * b1);
    s->area_bytes = (size_t)(8 * (b1 - b0 + 1) + (hi - lo));
    s->area_host = malloc(s->area_bytes);
    if (!s->area_host)
        return -1;
    for (uint64_t k = 0; k <= b1 - b0; k++)
        ingot_store_u64(s->area_host + 8 * k, ingot_load_u64(area + 8 * (b0 + k)) - lo);
    memcpy(s->area_host + 8 * (b1 - b0 + 1), area + 8 * (blocks + 1) + lo, (size_t)(hi - lo));
    return 0;
}

static int setup(void) {
    test_rng = 41;
    g_raw = mixed(ROWS, COLS);
    ingot_qtensor_plan *p = NULL;
    int rc = ingot_qtensor_plan_create_rows(Q8_DTYPE, g_raw, ROWS, COLS, GROUP, NULL, 2, &p);
    if (!rc)
        rc = ingot_qtensor_encode(p, 2, &g_payload);
    ingot_qtensor_plan_free(p);
    if (!rc)
        rc = ingot_qrow_reader_open(Q8_DTYPE, ROWS, COLS, g_payload.mem, g_payload.pos, &g_reader);
    if (rc)
        return -1;
    uint8_t *image = malloc(INGOT_Q8_ROW_IMAGE_BYTES);
    if (!image || ingot_q8_row_image(g_reader, image))
        return -1;
    g_image = fc_buffer_from_ptr_ctx(g_ctx, image, INGOT_Q8_ROW_IMAGE_BYTES);
    free(image);
    uint64_t rpb = ingot_qrow_reader_rows_per_block(g_reader), blocks = (ROWS + rpb - 1) / rpb;
    const uint8_t *area = g_payload.mem + ingot_qrow_reader_area_offset(g_reader);
    const unsigned long long cut[3] = {0, SPLIT, ROWS};
    for (int i = 0; i < 2; i++) {
        shard *s = &g_sh[i];
        s->begin = cut[i];
        s->end = cut[i + 1];
        uint64_t b0 = s->begin / rpb, b1 = (s->end + rpb - 1) / rpb;
        if (shard_area(area, blocks, b0, b1, s))
            return -1;
        s->table = fc_buffer_from_ptr_ctx(g_ctx, g_raw + s->begin * RB, (s->end - s->begin) * RB);
        s->area = fc_buffer_from_ptr_ctx(g_ctx, s->area_host, s->area_bytes);
        s->s = (fc_q80r_shard){s->area, b1 - b0, g_image, rpb,
                               ingot_qrow_reader_group_rows(g_reader), NULL, 0};
        if (!s->table || !s->area)
            return -1;
    }
    return g_image ? 0 : -1;
}

/* n tokens x HEADS row ids: edges first (group, block and shard boundaries), then random. */
static void make_rows(unsigned long long *ids, int n) {
    static const unsigned long long edge[] = {0, 1, 15, 16, 17, 2047, 2048, 2049, SPLIT - 1,
                                              SPLIT, SPLIT + 1, SPLIT + 15, ROWS - 17, ROWS - 16,
                                              ROWS - 2, ROWS - 1};
    for (int i = 0; i < n * HEADS; i++)
        ids[i] = i < (int)(sizeof(edge) / sizeof(edge[0])) ? edge[i] : test_next() % ROWS;
}

static void test_gather_bit_identical(void) {
    static const int ns[] = {1, 7, 256};
    for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++) {
        int n = ns[k];
        size_t pb = (size_t)n * HEADS * COLS * sizeof(float);
        unsigned long long *ids = malloc((size_t)n * HEADS * 8);
        make_rows(ids, n);
        fc_buffer *rows = fc_buffer_from_ptr_ctx(g_ctx, ids, (size_t)n * HEADS * 8);
        fc_buffer *pa = fc_buffer_alloc_ctx(g_ctx, pb), *pr = fc_buffer_alloc_ctx(g_ctx, pb);
        fc_buffer *ma = fc_buffer_alloc_ctx(g_ctx, (size_t)n * 8);
        fc_buffer *mr = fc_buffer_alloc_ctx(g_ctx, (size_t)n * 8);
        fc_buffer *err = fc_buffer_alloc_ctx(g_ctx, sizeof(int));
        float *a = malloc(pb), *r = malloc(pb);
        unsigned long long *mra = malloc((size_t)n * 8), *mrr = malloc((size_t)n * 8);
        int zero = 0, flag = 1, diff = 0;
        for (int i = 0; i < 2; i++) {
            shard *s = &g_sh[i];
            fc_buffer_from_cpu_n(err, &zero, sizeof(zero));
            ASSERT_INT_EQ(0, fc_ple_gather_q80_ctx(g_ctx, s->table, rows, pa, ma, n, HEADS, COLS,
                                                   s->begin, s->end));
            ASSERT_INT_EQ(0, fc_ple_gather_q80r_ctx(g_ctx, &s->s, rows, pr, mr, err, n, HEADS,
                                                    COLS, s->begin, s->end));
            fc_sync_ctx(g_ctx);
            fc_buffer_to_cpu_n(pa, a, pb);
            fc_buffer_to_cpu_n(pr, r, pb);
            fc_buffer_to_cpu_n(ma, mra, (size_t)n * 8);
            fc_buffer_to_cpu_n(mr, mrr, (size_t)n * 8);
            fc_buffer_to_cpu_n(err, &flag, sizeof(flag));
            diff += memcmp(a, r, pb) != 0 || memcmp(mra, mrr, (size_t)n * 8) != 0;
            ASSERT_INT_EQ(0, flag);
        }
        printf("  n %d: partials + masks %s on both shards\n", n,
               diff ? "DIFFER" : "bit-identical");
        ASSERT_INT_EQ(0, diff);
        fc_buffer_free(rows);
        fc_buffer_free(pa);
        fc_buffer_free(pr);
        fc_buffer_free(ma);
        fc_buffer_free(mr);
        fc_buffer_free(err);
        free(ids);
        free(a);
        free(r);
        free(mra);
        free(mrr);
    }
}

/* Checkpoints every 2, 3, 4 and 8 rows (both shards): the gather from them equals the raw
 * gather at n = 1 and 7 (edge rows, then random), and building them flags no corrupt stream. */
static fc_buffer *build_ckpt(shard *s, unsigned int every) {
    const unsigned long long n_rows = s->end - s->begin;
    const size_t bytes = fc_q80r_ckpt_bytes(&s->s, n_rows, every);
    int zero = 0, flag = 1;
    fc_buffer *ck = bytes ? fc_buffer_alloc_ctx(g_ctx, bytes) : NULL;
    fc_buffer *err = fc_buffer_from_ptr_ctx(g_ctx, &zero, sizeof(zero));
    if (!ck || !err || fc_q80r_ckpt_build_ctx(g_ctx, &s->s, n_rows, every, COLS / 32, ck, err)) {
        fc_buffer_free(ck);
        fc_buffer_free(err);
        return NULL;
    }
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(err, &flag, sizeof(flag));
    fc_buffer_free(err);
    if (flag) {
        fc_buffer_free(ck);
        return NULL;
    }
    return ck;
}

static void test_gather_checkpoints(void) {
    static const unsigned int evs[] = {2, 3, 4, 8};
    static const int ns[] = {1, 7};
    ASSERT_TRUE(fc_q80r_ckpt_available_ctx(g_ctx));
    for (size_t e = 0; e < sizeof(evs) / sizeof(evs[0]); e++) {
        fc_buffer *ck[2];
        for (int i = 0; i < 2; i++) {
            ck[i] = build_ckpt(&g_sh[i], evs[e]);
            ASSERT_TRUE(ck[i] != NULL);
        }
        int diff = 0;
        for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++) {
            const int n = ns[k];
            const size_t pb = (size_t)n * HEADS * COLS * sizeof(float);
            unsigned long long *ids = malloc((size_t)n * HEADS * 8);
            make_rows(ids, n);
            fc_buffer *rows = fc_buffer_from_ptr_ctx(g_ctx, ids, (size_t)n * HEADS * 8);
            fc_buffer *pa = fc_buffer_alloc_ctx(g_ctx, pb), *pr = fc_buffer_alloc_ctx(g_ctx, pb);
            fc_buffer *ma = fc_buffer_alloc_ctx(g_ctx, (size_t)n * 8);
            fc_buffer *mr = fc_buffer_alloc_ctx(g_ctx, (size_t)n * 8);
            float *a = malloc(pb), *r = malloc(pb);
            for (int i = 0; i < 2 && ck[i]; i++) {
                shard *s = &g_sh[i];
                fc_q80r_shard sc = s->s;
                sc.ckpt = ck[i];
                sc.ckpt_every = evs[e];
                ASSERT_INT_EQ(0, fc_ple_gather_q80_ctx(g_ctx, s->table, rows, pa, ma, n, HEADS,
                                                       COLS, s->begin, s->end));
                ASSERT_INT_EQ(0, fc_ple_gather_q80r_ctx(g_ctx, &sc, rows, pr, mr, NULL, n, HEADS,
                                                        COLS, s->begin, s->end));
                fc_sync_ctx(g_ctx);
                fc_buffer_to_cpu_n(pa, a, pb);
                fc_buffer_to_cpu_n(pr, r, pb);
                diff += memcmp(a, r, pb) != 0;
            }
            fc_buffer *bufs[] = {rows, pa, pr, ma, mr};
            for (size_t b = 0; b < sizeof(bufs) / sizeof(bufs[0]); b++)
                fc_buffer_free(bufs[b]);
            free(ids);
            free(a);
            free(r);
        }
        printf("  checkpoints every %u: partials %s on both shards (n 1, 7)\n", evs[e],
               diff ? "DIFFER" : "bit-identical");
        ASSERT_INT_EQ(0, diff);
        fc_buffer_free(ck[0]);
        fc_buffer_free(ck[1]);
    }
}

/* Groups of 256 rows: each stream (~16,000 words) is longer than a warp's shared copy, so the
 * gather reads it from global memory; partials must still equal the raw gather's. */
static void test_gather_long_groups(void) {
    enum { LROWS = 4096, N = 7 };
    uint8_t *raw = mixed(LROWS, COLS);
    ingot_qtensor_plan *p = NULL;
    ingot_sink pay = {.fd = INGOT_SINK_MEMORY};
    ingot_qrow_reader *rd = NULL;
    uint8_t *image = malloc(INGOT_Q8_ROW_IMAGE_BYTES);
    int rc = ingot_qtensor_plan_create_rows(Q8_DTYPE, raw, LROWS, COLS, 256, NULL, 2, &p);
    if (!rc)
        rc = ingot_qtensor_encode(p, 2, &pay);
    ingot_qtensor_plan_free(p);
    if (!rc)
        rc = ingot_qrow_reader_open(Q8_DTYPE, LROWS, COLS, pay.mem, pay.pos, &rd);
    if (!rc)
        rc = ingot_q8_row_image(rd, image);
    ASSERT_INT_EQ(0, rc);
    if (rc)
        return;
    const uint64_t rpb = ingot_qrow_reader_rows_per_block(rd), blocks = (LROWS + rpb - 1) / rpb;
    shard sh = {0, LROWS, NULL, NULL, NULL, 0, {0}};
    ASSERT_INT_EQ(0, shard_area(pay.mem + ingot_qrow_reader_area_offset(rd), blocks, 0, blocks,
                                &sh));
    fc_buffer *img = fc_buffer_from_ptr_ctx(g_ctx, image, INGOT_Q8_ROW_IMAGE_BYTES);
    sh.table = fc_buffer_from_ptr_ctx(g_ctx, raw, (size_t)LROWS * RB);
    sh.area = fc_buffer_from_ptr_ctx(g_ctx, sh.area_host, sh.area_bytes);
    sh.s = (fc_q80r_shard){sh.area, blocks, img, rpb, 256, NULL, 0};
    unsigned long long ids[N * HEADS];
    for (int i = 0; i < N * HEADS; i++)   /* late rows of their groups first: the longest decodes */
        ids[i] = i < 8 ? (unsigned long long)(256 * i + 255) : test_next() % LROWS;
    const size_t pb = (size_t)N * HEADS * COLS * sizeof(float);
    fc_buffer *rows = fc_buffer_from_ptr_ctx(g_ctx, ids, sizeof(ids));
    fc_buffer *pa = fc_buffer_alloc_ctx(g_ctx, pb), *pr = fc_buffer_alloc_ctx(g_ctx, pb);
    fc_buffer *ma = fc_buffer_alloc_ctx(g_ctx, N * 8), *mr = fc_buffer_alloc_ctx(g_ctx, N * 8);
    int zero = 0, flag = 1;
    fc_buffer *err = fc_buffer_from_ptr_ctx(g_ctx, &zero, sizeof(zero));
    float *a = malloc(pb), *r = malloc(pb);
    ASSERT_INT_EQ(0, fc_ple_gather_q80_ctx(g_ctx, sh.table, rows, pa, ma, N, HEADS, COLS, 0, LROWS));
    ASSERT_INT_EQ(0, fc_ple_gather_q80r_ctx(g_ctx, &sh.s, rows, pr, mr, err, N, HEADS, COLS, 0,
                                            LROWS));
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(pa, a, pb);
    fc_buffer_to_cpu_n(pr, r, pb);
    fc_buffer_to_cpu_n(err, &flag, sizeof(flag));
    const int diff = memcmp(a, r, pb) != 0;
    printf("  groups of 256, n %d: partials %s, corrupt flag %d\n", N,
           diff ? "DIFFER" : "bit-identical", flag);
    ASSERT_INT_EQ(0, diff);
    ASSERT_INT_EQ(0, flag);
    fc_buffer *bufs[] = {img, sh.table, sh.area, rows, pa, pr, ma, mr, err};
    for (size_t k = 0; k < sizeof(bufs) / sizeof(bufs[0]); k++)
        fc_buffer_free(bufs[k]);
    free(a);
    free(r);
    free(sh.area_host);
    free(image);
    free(pay.mem);
    free(raw);
    ingot_qrow_reader_close(rd);
}

/* fc_q80r_check of a shard: rows that differ from raw. */
static unsigned long long check_shard(shard *s) {
    unsigned long long init[2] = {0, ~0ull}, out[2] = {0, 0};
    fc_buffer *bad = fc_buffer_from_ptr_ctx(g_ctx, init, sizeof(init));
    if (fc_q80r_check_ctx(g_ctx, &s->s, s->table, 0, s->end - s->begin, COLS / 32, bad)) {
        fc_buffer_free(bad);
        return ~0ull;
    }
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(bad, out, sizeof(out));
    fc_buffer_free(bad);
    return out[0];
}

static void test_check_every_row(void) {
    for (int i = 0; i < 2; i++) {
        unsigned long long bad = check_shard(&g_sh[i]);
        printf("  shard %d (rows %llu..%llu): %llu rows differ\n", i, g_sh[i].begin,
               g_sh[i].end - 1, bad);
        ASSERT_TRUE(bad == 0);
    }
    shard *s = &g_sh[1]; /* red: one flipped word in block 0, group 3 */
    size_t at = 8 * (s->s.blocks + 1);
    uint32_t raw_bytes = ingot_load_u32(s->area_host + at);
    size_t word = at + 136 + ((raw_bytes + 1) & ~1u) +
                  2 * (size_t)ingot_load_u32(s->area_host + at + 136 + 4 * 3) + 40;
    s->area_host[word] ^= 0x20;
    fc_buffer_from_cpu_n(s->area, s->area_host, s->area_bytes);
    unsigned long long flipped = check_shard(s);
    printf("  flipped word: %llu rows differ\n", flipped);
    ASSERT_TRUE(flipped > 0 && flipped != ~0ull);
    s->area_host[word] ^= 0x20;
    fc_buffer_from_cpu_n(s->area, s->area_host, s->area_bytes);
    ASSERT_TRUE(check_shard(s) == 0);
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e6 * (double)t.tv_sec + 1e-3 * (double)t.tv_nsec;
}

static void test_report_timing(void) {
    static const int ns[] = {1, 256};
    for (size_t k = 0; k < 2; k++) {
        int n = ns[k], reps = n == 1 ? 400 : 40;
        unsigned long long *ids = malloc((size_t)n * HEADS * 8);
        for (int i = 0; i < n * HEADS; i++)
            ids[i] = test_next() % SPLIT;
        fc_buffer *rows = fc_buffer_from_ptr_ctx(g_ctx, ids, (size_t)n * HEADS * 8);
        fc_buffer *p = fc_buffer_alloc_ctx(g_ctx, (size_t)n * HEADS * COLS * sizeof(float));
        fc_buffer *m = fc_buffer_alloc_ctx(g_ctx, (size_t)n * 8);
        static const unsigned int evs[4] = {0, 0, 4, 2};   /* arms 2, 3: checkpoints */
        double us[4];
        for (int v = 0; v < 4; v++) {
            shard *s = &g_sh[0];
            fc_q80r_shard sc = s->s;
            fc_buffer *ck = evs[v] ? build_ckpt(s, evs[v]) : NULL;
            ASSERT_TRUE(!evs[v] || ck);
            sc.ckpt = ck;
            sc.ckpt_every = evs[v];
            fc_sync_ctx(g_ctx);
            double t0 = now_us();
            for (int r = 0; r < reps; r++) {
                int rc = v ? fc_ple_gather_q80r_ctx(g_ctx, &sc, rows, p, m, NULL, n, HEADS, COLS,
                                                    s->begin, s->end)
                           : fc_ple_gather_q80_ctx(g_ctx, s->table, rows, p, m, n, HEADS, COLS,
                                                   s->begin, s->end);
                ASSERT_INT_EQ(0, rc);
                fc_sync_ctx(g_ctx);
            }
            us[v] = (now_us() - t0) / reps;
            fc_buffer_free(ck);
        }
        printf("  n %d (%d rows): gather_q80 %.1f us, gather_q80r %.1f us, checkpoints every 4 %.1f "
               "us, every 2 %.1f us per launch (synced)\n", n, n * HEADS, us[0], us[1], us[2],
               us[3]);
        fc_buffer_free(rows);
        fc_buffer_free(p);
        fc_buffer_free(m);
        free(ids);
    }
}

int main(void) {
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_ple_q80r_available_ctx(g_ctx)) {
        printf("test_ple_q80r: the row access kernels are not available on device 0 -- FAIL\n");
        return 1;
    }
    if (setup()) {
        printf("test_ple_q80r: setup failed -- FAIL\n");
        return 1;
    }
    RUN_TEST(gather_bit_identical);
    RUN_TEST(gather_checkpoints);
    RUN_TEST(gather_long_groups);
    RUN_TEST(check_every_row);
    RUN_TEST(report_timing);
    TEST_REPORT();
    for (int i = 0; i < 2; i++) {
        fc_buffer_free(g_sh[i].table);
        fc_buffer_free(g_sh[i].area);
        free(g_sh[i].area_host);
    }
    fc_buffer_free(g_image);
    ingot_qrow_reader_close(g_reader);
    free(g_payload.mem);
    free(g_raw);
    fc_cuda_ctx_free(g_ctx);
    printf("test_ple_q80r: %s\n", __ft_failed == 0 ? "PASS" : "FAIL");
    return __ft_failed > 0 ? 1 : 0;
}
