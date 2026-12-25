/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_cuda_fc.c
 * @brief  Coded experts through fc_cuda on a K80 die, end to end: a synthetic MoE layer (12
 *         experts, 6 coded, a ring of 5 slots), one token of 8 routed ids, then two tokens whose
 *         6 distinct coded experts overflow the ring (reported) and so run token by token. Each
 *         step routes and decodes on the device; then foundry's BF16 MoE kernels
 *         (fc_moe_gateup_ctx, fc_moe_down_accum_ctx) run once on the stock all-resident buffers
 *         with the expert ids and once on the residency regions with the routed slots. Pass =
 *         every decoded slot identical to its expert, outputs bit-identical, every block clean.
 *
 * Build: make ingot-fc (PTX: make -C third_party/ingot/ingot CC=gcc cuda, on the bank). Run on one die:
 *   CUDA_VISIBLE_DEVICES=<die> build/ingot_fc/test_ingot_cuda_fc third_party/ingot/ingot/build/ingot_cuda.ptx
 * Red: the red PTX (INGOT_CUDA_RED_SLOTS) writes decoded experts at their group index, not their
 * slot, so the slot checks and the kernel outputs must fail with it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda/fc_cuda.h"
#include "ingot/codec/ingot_plain.h"
#include "ingot/core/ingot_bf16.h"
#include "cuda/ingot_cuda_fc.h"
#include "ingot/tests/ingot_test_files.h"

enum {
    E = 12, CODED = 6, K = 8, MAX_IDS = 16, RING = 5, EMBD = 512, FF = 256, BLOCK_LOG2 = 10,
    BF16 = 30, RESIDENT = E - CODED, SLOTS = RESIDENT + RING,
};
static const uint32_t coded_experts[CODED] = {1, 4, 7, 9, 10, 11};
static const int32_t steps[2][MAX_IDS] = {
    {4, 0, 7, 4, 2, 10, 3, 11},
    {9, 1, 5, 4, 6, 1, 8, 0, 10, 7, 9, 2, 11, 4, 3, 0},
};
static const uint32_t step_n[2] = {8, 16};

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        s = NULL;
    }
    if (s)
        s[n] = 0;
    fclose(f);
    return s;
}

/** One expert matrix: host weights [E][rows][cols], the stock buffer, the region, the coded
 * subset payload. */
typedef struct {
    uint64_t rows, cols;
    uint16_t *w;
    fc_buffer *all, *region;
    ingot_entry e;
    uint8_t *payload;
    uint64_t size;
} matrix;

static int matrix_make(fc_cuda_ctx *ctx, matrix *m, uint64_t rows, uint64_t cols,
                       const int32_t *map) {
    const uint64_t gw = rows * cols;
    m->rows = rows;
    m->cols = cols;
    m->w = malloc(E * gw * 2);
    if (!m->w)
        return -1;
    for (uint64_t i = 0; i < E * gw; i++) /* a different scale per expert */
        m->w[i] = ingot_f32_to_bf16((float)(0.02 * (1 + i / gw) * test_gauss()));
    m->all = fc_buffer_alloc_ctx(ctx, E * gw * 2);
    m->region = fc_buffer_alloc_ctx(ctx, SLOTS * gw * 2);
    if (!m->all || !m->region)
        return -1;
    fc_buffer_from_cpu_n(m->all, m->w, E * gw * 2);
    uint16_t *region = calloc(SLOTS * gw, 2);
    for (int e = 0; region && e < E; e++)
        if (map[e] >= 0)
            memcpy(region + (uint64_t)map[e] * gw, m->w + e * gw, gw * 2);
    if (!region)
        return -1;
    fc_buffer_from_cpu_n(m->region, region, SLOTS * gw * 2);
    free(region);
    ingot_plain_plan *plan = NULL;
    ingot_sink full = {.fd = INGOT_SINK_MEMORY}, sub = {.fd = INGOT_SINK_MEMORY};
    int rc = ingot_plain_plan_create(m->w, E * gw, E, BLOCK_LOG2, 2, &plan);
    if (!rc)
        rc = ingot_plain_encode(plan, 2, &full);
    ingot_plain_plan_free(plan);
    if (!rc)
        rc = ingot_plain_subset(full.mem, full.pos, E * gw, coded_experts, CODED, &sub);
    free(full.mem);
    ingot_plain_decoder *d = NULL;
    uint64_t prefix = 0;
    if (!rc)
        rc = ingot_plain_decoder_open(sub.mem, sub.pos, CODED * gw, &d, &prefix);
    ingot_sink s = {.fd = INGOT_SINK_MEMORY};
    uint8_t frame[16];
    if (!rc) {
        ingot_store_u64(frame, 16 + prefix);
        ingot_store_u64(frame + 8, ingot_plain_decoder_blocks(d));
        rc = ingot_sink_write(&s, frame, 16);
    }
    if (!rc)
        rc = ingot_sink_write(&s, sub.mem, (size_t)sub.pos);
    ingot_plain_decoder_close(d);
    free(sub.mem);
    m->payload = s.mem;
    m->size = s.pos;
    m->e = (ingot_entry){.dtype = INGOT_DTYPE_BF16, .mode = INGOT_MODE_PLAIN, .ndim = 3,
                         .shape = {CODED, rows, cols}, .source_size = CODED * gw * 2,
                         .payload_size = s.pos};
    return rc;
}

static void matrix_free(matrix *m) {
    fc_buffer_free(m->all);
    fc_buffer_free(m->region);
    free(m->w);
    free(m->payload);
}

/* Every coded id's slot holds that expert, in all three matrices. */
static int slots_hold_experts(const matrix *m, const int32_t *ids, const int32_t *slot,
                              uint32_t n) {
    int bad = 0;
    for (int i = 0; i < 3; i++) {
        const uint64_t gw = m[i].rows * m[i].cols;
        uint16_t *region = malloc(SLOTS * gw * 2);
        fc_buffer_to_cpu_n(m[i].region, region, SLOTS * gw * 2);
        for (uint32_t j = 0; j < n; j++)
            bad += slot[j] < 0 || slot[j] >= SLOTS ||
                   memcmp(region + (uint64_t)slot[j] * gw, m[i].w + (uint64_t)ids[j] * gw,
                          gw * 2) != 0;
        free(region);
    }
    return bad;
}

/* Gate+up then down for token t: stock buffers with ids, regions with slots; outputs compared
 * bit for bit. */
static int kernels_identical(fc_cuda_ctx *ctx, const matrix *m, fc_buffer *ids, fc_buffer *slot,
                             uint32_t t) {
    float x[EMBD], wt[K];
    for (int i = 0; i < EMBD; i++)
        x[i] = (float)test_gauss();
    for (int i = 0; i < K; i++)
        wt[i] = (float)(0.05 + 0.1 * i);
    fc_buffer *bx = fc_buffer_alloc_ctx(ctx, sizeof(x)), *bw = fc_buffer_alloc_ctx(ctx, sizeof(wt));
    fc_buffer *hid[2] = {fc_buffer_alloc_ctx(ctx, K * FF * 4), fc_buffer_alloc_ctx(ctx, K * FF * 4)};
    fc_buffer *out[2] = {fc_buffer_alloc_ctx(ctx, EMBD * 4), fc_buffer_alloc_ctx(ctx, EMBD * 4)};
    fc_buffer *vi = fc_buffer_offset_view(ids, (size_t)t * K * 4);
    fc_buffer *vs = fc_buffer_offset_view(slot, (size_t)t * K * 4);
    fc_buffer_from_cpu_n(bx, x, sizeof(x));
    fc_buffer_from_cpu_n(bw, wt, sizeof(wt));
    int rc = 0;
    for (int r = 0; r < 2; r++) {
        fc_buffer *sel = r ? vs : vi;
        rc |= fc_moe_gateup_ctx(ctx, BF16, r ? m[0].region : m[0].all, r ? m[1].region : m[1].all,
                                bx, sel, hid[r], K, FF, EMBD, EMBD * 2);
        fc_moe_down_accum_ctx(ctx, BF16, r ? m[2].region : m[2].all, hid[r], sel, bw, out[r], K,
                              EMBD, FF, FF * 2);
    }
    fc_sync_ctx(ctx);
    float h[2][K * FF], o[2][EMBD];
    for (int r = 0; r < 2; r++) {
        fc_buffer_to_cpu_n(hid[r], h[r], sizeof(h[r]));
        fc_buffer_to_cpu_n(out[r], o[r], sizeof(o[r]));
    }
    int same = !rc && !memcmp(h[0], h[1], sizeof(h[0])) && !memcmp(o[0], o[1], sizeof(o[0]));
    fc_buffer_free_view(vi);
    fc_buffer_free_view(vs);
    fc_buffer_free(bx);
    fc_buffer_free(bw);
    for (int r = 0; r < 2; r++) {
        fc_buffer_free(hid[r]);
        fc_buffer_free(out[r]);
    }
    return same;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s KERNELS.ptx\n", argv[0]);
        return 2;
    }
    char *ptx = read_text(argv[1]);
    fc_cuda_ctx *ctx = fc_cuda_init_device(0);
    if (!ptx || !ctx || !fc_moe_gateup_quant_available_ctx(ctx, BF16) ||
        !fc_moe_down_quant_available_ctx(ctx, BF16)) {
        fprintf(stderr, "test_ingot_cuda_fc: no PTX, die or BF16 MoE kernels\n");
        return 2;
    }
    int32_t map[E];
    for (int e = 0, res = 0, cod = 0; e < E; e++) {
        int coded = cod < CODED && coded_experts[cod] == (uint32_t)e;
        map[e] = coded ? -(++cod) : res++;
    }
    test_rng = 0x1A9071ull;
    matrix m[3] = {{0}};
    int failures = 0;
    failures += matrix_make(ctx, &m[0], FF, EMBD, map) != 0;   /* gate [ff, embd] */
    failures += matrix_make(ctx, &m[1], FF, EMBD, map) != 0;   /* up */
    failures += matrix_make(ctx, &m[2], EMBD, FF, map) != 0;   /* down [embd, ff] */
    ingot_fc *k = NULL;
    ingot_fc_experts *x = NULL;
    ingot_fc_matrix in[3];
    for (int i = 0; i < 3; i++)
        in[i] = (ingot_fc_matrix){&m[i].e, m[i].payload, m[i].size, m[i].region};
    int rc = failures ? -1 : ingot_fc_open(ctx, ptx, &k);
    if (!rc)
        rc = ingot_fc_experts_create(k, in, map, E, RESIDENT, RING, &x);
    if (rc) {
        printf("FAILED: setup rc %d\n", rc);
        return 1;
    }
    printf("    device bytes %llu (payloads %llu + %llu + %llu)\n",
           (unsigned long long)ingot_fc_experts_device_bytes(x), (unsigned long long)m[0].size,
           (unsigned long long)m[1].size, (unsigned long long)m[2].size);
    fc_buffer *ids = fc_buffer_alloc_ctx(ctx, MAX_IDS * 4), *slot = fc_buffer_alloc_ctx(ctx, MAX_IDS * 4);
    for (int s = 0; s < 2; s++) {
        const uint32_t n = step_n[s];
        fc_buffer_from_cpu_n(ids, steps[s], n * 4);
        rc = ingot_fc_experts_step(x, ids, n, slot);
        uint32_t count = rc ? 0 : ingot_fc_experts_last_count(x);
        int split = count > RING; /* overflowed: run it token by token */
        int fail = rc != 0 || (s == 1) != split;
        for (uint32_t t = 0; !rc && t < n / K; t++) {
            fc_buffer *vi = fc_buffer_offset_view(ids, (size_t)t * K * 4);
            fc_buffer *vs = fc_buffer_offset_view(slot, (size_t)t * K * 4);
            if (split)
                rc = ingot_fc_experts_step(x, vi, K, vs);
            int32_t got[K];
            fc_sync_ctx(ctx);
            fc_buffer_to_cpu_n(vs, got, sizeof(got));
            uint32_t bad = ingot_fc_experts_bad_blocks(x);
            int wrong = rc ? 1 : slots_hold_experts(m, steps[s] + t * K, got, K);
            int same = !rc && kernels_identical(ctx, m, ids, slot, t);
            fail += rc != 0 || bad != 0 || wrong != 0 || !same;
            printf("    step n=%-2u token %u  coded %u%s  bad blocks %u  wrong slots %d  kernels %s\n",
                   n, t, count, split ? " (over the ring: per token)" : "", bad, wrong,
                   same ? "identical" : "DIFFERENT");
            fc_buffer_free_view(vi);
            fc_buffer_free_view(vs);
        }
        failures += fail != 0;
        printf("    step n=%-2u %s\n", n, fail ? "FAIL" : "ok");
    }
    fc_buffer_free(ids);
    fc_buffer_free(slot);
    ingot_fc_experts_free(x);
    ingot_fc_close(k);
    for (int i = 0; i < 3; i++)
        matrix_free(&m[i]);
    fc_cuda_ctx_free(ctx);
    free(ptx);
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
