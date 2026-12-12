/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_ingot_cuda_experts.c
 * @brief  K80 per-token expert decode on real MoE weights: the first E experts of a layer's
 *         gate_up and down tensors, plain-coded at several block sizes, decoded into BF16 slots
 *         through a group list (k experts per launch, alone and padded to 8 pairs with skips),
 *         against a fused decode + matvec of one expert and foundry's fc_matvec_bf16 on the same
 *         expert. Every slot is checked against the source.
 *
 *   CUDA_VISIBLE_DEVICES=<die> bench_ingot_cuda_experts KERNELS.ptx FILE.safetensors LAYER [E]
 *   LAYER: tensor prefix, e.g. model.language_model.layers.1.mlp.experts.  (E: 32)
 * Prints a TSV: tensor, block_log2, mode, k, median ms over RUNS launches, check.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/codec/ingot_plain.h"
#include "ingot/core/ingot_error.h"
#include "ingot/cuda/ingot_cuda_runtime.h"
#include "ingot/tests/ingot_cuda_baseline.h"
#include "safetensors/safetensors.h"

enum { RUNS = 21, MAX_K = 8, FRAME = 16 };

static const int block_sizes[] = {18, 15, 14, 13, 12};
static const int ks[] = {1, 2, 4, 8};

/** One coded tensor of E experts on the device. */
typedef struct {
    ingot_entry e;
    uint8_t *payload;
    uint64_t size;
    ingot_cuda_image img;
    uint64_t image;
} coded;

/* Plain payload of groups[0..n) of w (E experts of gw weights) at block_log2 b, framed. */
static int code_experts(const uint16_t *w, uint32_t experts, uint64_t gw, uint64_t rows,
                        uint64_t cols, int b, const uint32_t *groups, uint32_t n, coded *c) {
    memset(c, 0, sizeof(*c));
    ingot_plain_plan *plan = NULL;
    ingot_sink full = {.fd = INGOT_SINK_MEMORY}, sub = {.fd = INGOT_SINK_MEMORY};
    int rc = ingot_plain_plan_create(w, gw * experts, experts, (uint32_t)b, 2, &plan);
    if (!rc)
        rc = ingot_plain_encode(plan, 2, &full);
    ingot_plain_plan_free(plan);
    if (!rc)
        rc = ingot_plain_subset(full.mem, full.pos, gw * experts, groups, n, &sub);
    free(full.mem);
    ingot_plain_decoder *d = NULL;
    uint64_t prefix = 0;
    if (!rc)
        rc = ingot_plain_decoder_open(sub.mem, sub.pos, gw * n, &d, &prefix);
    ingot_sink s = {.fd = INGOT_SINK_MEMORY};
    uint8_t frame[FRAME];
    if (!rc) {
        ingot_store_u64(frame, FRAME + prefix);
        ingot_store_u64(frame + 8, ingot_plain_decoder_blocks(d));
        rc = ingot_sink_write(&s, frame, FRAME);
    }
    if (!rc)
        rc = ingot_sink_write(&s, sub.mem, (size_t)sub.pos);
    ingot_plain_decoder_close(d);
    free(sub.mem);
    c->payload = s.mem;
    c->size = s.pos;
    c->e = (ingot_entry){.dtype = INGOT_DTYPE_BF16, .mode = INGOT_MODE_PLAIN, .ndim = 3,
                         .shape = {n, rows, cols}, .source_size = gw * n * 2,
                         .payload_size = s.pos};
    if (!rc)
        rc = ingot_cuda_image_build(&c->e, c->payload, c->size, &c->img);
    return rc;
}

static void coded_free(ingot_cuda_runtime *rt, coded *c) {
    ingot_cuda_free(rt, c->image);
    ingot_cuda_image_free(&c->img);
    free(c->payload);
}

static int cmp_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* Median kernel time of RUNS launches of p. */
static int time_launch(ingot_cuda_runtime *rt, const coded *c, const ingot_cuda_params *p,
                       float *median) {
    float t[RUNS];
    for (int i = 0; i < RUNS; i++) {
        int rc = ingot_cuda_launch(rt, &c->img, p, &t[i]);
        if (rc)
            return rc;
    }
    qsort(t, RUNS, sizeof(float), cmp_float);
    *median = t[RUNS / 2];
    return 0;
}

/* Slot decode of k experts (padded with skips to `pairs`); checks every slot. */
static int bench_slots(ingot_cuda_runtime *rt, const coded *c, const uint16_t *w, uint64_t gw,
                       uint32_t experts, int k, int pairs, uint64_t slots, uint64_t status,
                       float *ms, int *same) {
    uint32_t list[2 * MAX_K];
    for (int i = 0; i < pairs; i++) {
        list[2 * i] = i < k ? (uint32_t)((7 * i + 3) % (int)experts) : INGOT_CUDA_SKIP;
        list[2 * i + 1] = (uint32_t)i;
    }
    uint64_t dlist = 0;
    int rc = ingot_cuda_alloc(rt, sizeof(list), &dlist);
    if (!rc)
        rc = ingot_cuda_upload(rt, dlist, list, sizeof(list));
    ingot_cuda_params p;
    ingot_cuda_image_params(&c->img, c->image, &p);
    p.flags = INGOT_CUDA_STORE;
    p.out = slots;
    p.status = status;
    p.group_list = dlist;
    p.launch_blocks = (uint64_t)pairs * p.blocks_per_group;
    if (!rc)
        rc = time_launch(rt, c, &p, ms);
    uint16_t *got = malloc(gw * 2 * (size_t)k);
    if (!rc)
        rc = ingot_cuda_download(rt, got, slots, gw * 2 * (size_t)k);
    *same = !rc;
    for (int i = 0; !rc && i < k; i++)
        *same &= !memcmp(got + gw * i, w + gw * list[2 * i], gw * 2);
    free(got);
    ingot_cuda_free(rt, dlist);
    return rc;
}

/* Fused decode + matvec of one expert (a one-group subset). */
static int bench_fused(ingot_cuda_runtime *rt, const uint16_t *w, uint32_t experts, uint64_t gw,
                       uint64_t rows, uint64_t cols, int b, float *ms) {
    const uint32_t one[1] = {3 % experts};
    coded c;
    int rc = code_experts(w, experts, gw, rows, cols, b, one, 1, &c);
    if (!rc)
        rc = ingot_cuda_image_upload(rt, &c.img, &c.image);
    uint64_t x = 0, y = 0, partials = 0, status = 0;
    float *hx = malloc(cols * sizeof(float));
    for (uint64_t i = 0; hx && i < cols; i++)
        hx[i] = (float)((i * 2654435761u % 2001) / 1000.0 - 1.0);
    if (!rc)
        rc = ingot_cuda_alloc(rt, cols * sizeof(float), &x);
    if (!rc)
        rc = ingot_cuda_upload(rt, x, hx, cols * sizeof(float));
    if (!rc)
        rc = ingot_cuda_alloc(rt, rows * sizeof(float), &y);
    if (!rc)
        rc = ingot_cuda_alloc(rt, 2 * c.img.params.block_count * sizeof(float), &partials);
    if (!rc)
        rc = ingot_cuda_alloc(rt, c.img.params.block_count * sizeof(uint32_t), &status);
    ingot_cuda_params p;
    ingot_cuda_image_params(&c.img, c.image, &p);
    p.flags = INGOT_CUDA_MATVEC;
    p.x = x;
    p.y = y;
    p.partials = partials;
    p.status = status;
    if (!rc)
        rc = time_launch(rt, &c, &p, ms);
    ingot_cuda_free(rt, x);
    ingot_cuda_free(rt, y);
    ingot_cuda_free(rt, partials);
    ingot_cuda_free(rt, status);
    free(hx);
    coded_free(rt, &c);
    return rc;
}

static int bench_tensor(ingot_cuda_runtime *rt, ingot_cuda_baseline *base, fs_file *f,
                        const char *name, uint32_t experts) {
    fs_tensor_info *info = fs_get_info(f, name);
    if (!info || info->dtype != FS_DTYPE_BF16 || info->ndim != 3 ||
        (uint64_t)info->shape[0] < experts) {
        fprintf(stderr, "bench: %s is not a 3-D BF16 tensor with >= %u experts\n", name, experts);
        return 1;
    }
    const uint64_t rows = (uint64_t)info->shape[1], cols = (uint64_t)info->shape[2];
    const uint64_t gw = rows * cols;
    fs_free_info(info);
    const uint16_t *w = fs_get_data(f, name);
    double bf16_ms = -1, q80_ms = -1;
    if (base)
        ingot_cuda_baseline_time(base, w + 3 * gw, rows, cols, &bf16_ms, &q80_ms);
    printf("%s\t-\tfc_matvec_bf16\t1\t%.4f\t-\n", name, bf16_ms);
    printf("%s\t-\tfc_matvec_q80\t1\t%.4f\t-\n", name, q80_ms);
    uint32_t *all = malloc(experts * sizeof(uint32_t));
    for (uint32_t i = 0; i < experts; i++)
        all[i] = i;
    int failures = 0;
    for (size_t bi = 0; bi < sizeof(block_sizes) / sizeof(block_sizes[0]); bi++) {
        int b = block_sizes[bi];
        coded c;
        uint64_t slots = 0, status = 0;
        int rc = code_experts(w, experts, gw, rows, cols, b, all, experts, &c);
        if (!rc)
            rc = ingot_cuda_image_upload(rt, &c.img, &c.image);
        if (!rc)
            rc = ingot_cuda_alloc(rt, gw * 2 * MAX_K, &slots);
        if (!rc)
            rc = ingot_cuda_alloc(rt, c.img.params.block_count * sizeof(uint32_t), &status);
        for (size_t ki = 0; !rc && ki < sizeof(ks) / sizeof(ks[0]); ki++)
            for (int padded = 0; !rc && padded < 2; padded++) {
                float ms = 0;
                int same = 0;
                rc = bench_slots(rt, &c, w, gw, experts, ks[ki], padded ? MAX_K : ks[ki], slots,
                                 status, &ms, &same);
                failures += !rc && !same;
                if (!rc)
                    printf("%s\t%d\t%s\t%d\t%.4f\t%s\n", name, b, padded ? "slots_pad8" : "slots",
                           ks[ki], (double)ms, same ? "identical" : "DIFFERENT");
            }
        float fused = 0;
        if (!rc)
            rc = bench_fused(rt, w, experts, gw, rows, cols, b, &fused);
        if (!rc)
            printf("%s\t%d\tfused_matvec\t1\t%.4f\t-\n", name, b, (double)fused);
        if (rc) {
            printf("%s\t%d\terror\t-\t-\trc %d\n", name, b, rc);
            failures++;
        }
        ingot_cuda_free(rt, slots);
        ingot_cuda_free(rt, status);
        coded_free(rt, &c);
        fflush(stdout);
    }
    free(all);
    return failures;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s KERNELS.ptx FILE.safetensors LAYER_PREFIX [experts]\n", argv[0]);
        return 2;
    }
    uint32_t experts = argc > 4 ? (uint32_t)atol(argv[4]) : 32;
    fs_file *f = fs_open(argv[2]);
    if (!f || experts < 8)
        return fprintf(stderr, "bench: cannot open %s (or experts < 8)\n", argv[2]), 2;
    ingot_cuda_baseline *base = NULL;
    if (ingot_cuda_baseline_open(0, &base))
        fprintf(stderr, "bench: no foundry baseline (fc_cuda); skipping it\n");
    ingot_cuda_runtime *rt = NULL;
    if (ingot_cuda_runtime_open(0, argv[1], &rt))
        return 2;
    printf("tensor\tblock_log2\tmode\tk\tms\tcheck\n");
    int failures = 0;
    const char *parts[2] = {"gate_up_proj", "down_proj"};
    for (int i = 0; i < 2; i++) {
        char name[512];
        snprintf(name, sizeof(name), "%s%s", argv[3], parts[i]);
        failures += bench_tensor(rt, base, f, name, experts);
    }
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    ingot_cuda_runtime_close(rt);
    ingot_cuda_baseline_close(base);
    fs_close(f);
    return failures ? 1 : 0;
}
