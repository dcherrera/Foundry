/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_cuda_walk_gpu.c
 * @brief  The match walk on one die: every match entry of a .ingot decoded by walks in payload
 *         order (one launch per layer, per tensor, or for the whole file), each tensor checked
 *         against its directory hash (over the source bytes) and, for the first entries, the
 *         CPU decoder's bytes; sha256 per tensor printed. Per walk: tensors, weights, items,
 *         launches and kernel time. A source is held on the die from its decode until its last
 *         reader's walk ends (peak printed).
 *   Usage (bank, one die):
 *     CUDA_VISIBLE_DEVICES=<die> build/test_ingot_cuda_walk_gpu build/ingot_cuda.ptx \
 *         FILE.ingot|synthetic layers|tensors|file|small|reverse [CPU_CHECK_ENTRIES]
 *   small: the whole file as one walk on one thread block (8 half-warps, far fewer than the
 *   items): must pass. reverse: the same with the items backwards: every wait is broken, the
 *   watchdog (0.1 s) gives them up, blocks are flagged and the run must FAIL, not hang.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/core/ingot_hash.h"
#include "ingot/cuda/ingot_cuda_runtime.h"
#include "ingot/cuda/ingot_cuda_walk_host.h"
#include "ingot/tests/ingot_walk_files.h"
#include "tt/convert/ft_sha256.h"

#define DIR "build/test_data"

enum { SM_HZ = 875000000, MAX_BLOCKS = 13 * 16 };

static ingot_reader *g_r;
static walk_plan g_plan;
static ingot_cuda_runtime *g_rt;
static uint64_t *g_dev;      /* [entry count]: device copy of a decoded match entry / resident source */
static long *g_last;         /* [plan n]: plan position of the last reader of entry plan[k] */
static uint64_t g_held, g_peak;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static int dev_alloc(size_t bytes, uint64_t *a) {
    int rc = ingot_cuda_alloc(g_rt, bytes, a);
    g_held += rc ? 0 : bytes;
    g_peak = g_held > g_peak ? g_held : g_peak;
    return rc;
}

static void dev_free(uint64_t *a, size_t bytes) {
    if (*a) {
        ingot_cuda_free(g_rt, *a);
        g_held -= bytes;
    }
    *a = 0;
}

/* Non-match sources: decoded on the CPU, uploaded once. */
static int upload_resident(void) {
    for (size_t k = 0; k < g_plan.nres; k++) {
        const ingot_entry *e = ingot_reader_entry(g_r, g_plan.res[k]);
        uint8_t *buf = malloc(e->source_size);
        int rc = buf ? ingot_reader_decode(g_r, g_plan.res[k], NULL, 2, buf) : -INGOT_ENOMEM;
        if (!rc)
            rc = dev_alloc(e->source_size, &g_dev[g_plan.res[k]]);
        if (!rc)
            rc = ingot_cuda_upload(g_rt, g_dev[g_plan.res[k]], buf, e->source_size);
        free(buf);
        if (rc)
            return rc;
    }
    return 0;
}

/** Totals over the run. */
typedef struct {
    int tensors, mismatches, bad_blocks, cpu_checked, cpu_mismatches, walks;
    uint64_t weights, items;
    double kernel_ms, build_s, check_s;
} totals;

/* One walk over plan entries [first, first + n). */
static int run_walk(size_t first, uint32_t n, int reverse, uint32_t max_blocks, uint64_t limit,
                    uint8_t **cpu, totals *tot) {
    double t0 = now_s();
    ingot_cuda_image *img = calloc(n, sizeof(*img));
    ingot_cuda_params *p = calloc(n, sizeof(*p));
    const ingot_cuda_params **pp = calloc(n, sizeof(*pp));
    ingot_cuda_walk_tensor *t = calloc(n, sizeof(*t));
    uint64_t *image = calloc(n, 8), *status = calloc(n, 8), dparams = 0, dtensors = 0, dparts = 0;
    uint64_t drows = 0, ditems = 0, dwalk = 0, part_rows = 0, weights = 0;
    int rc = img && p && pp && t && image && status ? 0 : -INGOT_ENOMEM;
    for (uint32_t k = 0; !rc && k < n; k++) {
        const ingot_entry *e = ingot_reader_entry(g_r, g_plan.entry[first + k]);
        uint64_t size = 0;
        const uint8_t *pay = ingot_reader_payload(g_r, g_plan.entry[first + k], &size);
        rc = ingot_cuda_image_build(e, pay, size, &img[k]);
        if (!rc)
            rc = dev_alloc(img[k].image_bytes, &image[k]);
        if (!rc)
            rc = ingot_cuda_upload(g_rt, image[k], img[k].image, img[k].image_bytes);
        if (rc)
            break;
        ingot_cuda_image_params(&img[k], image[k], &p[k]);
        part_rows += p[k].rows;
        weights += e->source_size / 2;
    }
    if (!rc)
        rc = dev_alloc(part_rows * 4, &dparts);
    if (!rc)
        rc = dev_alloc(n * 4, &drows);
    uint64_t part_at = 0;
    for (uint32_t k = 0; !rc && k < n; k++) {
        size_t i = g_plan.entry[first + k];
        const ingot_entry *e = ingot_reader_entry(g_r, i);
        rc = dev_alloc(e->source_size, &g_dev[i]);
        if (!rc)
            rc = dev_alloc(p[k].block_count * 4, &status[k]);
        uint32_t src_walk[INGOT_CUDA_MAX_SOURCES];
        for (uint32_t s = 0; !rc && s < p[k].source_count; s++) {
            size_t si = g_plan.src[first + k][s], at = walk_plan_find(&g_plan, si);
            src_walk[s] = INGOT_CUDA_WALK_READY;
            if (img[k].shape[s].self)
                continue;
            uint64_t rows, cols;
            ingot_entry_rows_cols(ingot_reader_entry(g_r, si), &rows, &cols);
            if (at != (size_t)-1 && at >= first && at < first + k)
                src_walk[s] = (uint32_t)(at - first);
            rc = g_dev[si] ? ingot_cuda_bind_source(&img[k], &p[k], s, g_dev[si], rows, cols)
                           : -INGOT_EINVAL;
        }
        ingot_cuda_bind_self(&p[k], g_dev[i]);
        p[k].flags = INGOT_CUDA_STORE;
        p[k].out = g_dev[i];
        p[k].status = status[k];
        pp[k] = &p[k];
        if (!rc)
            rc = ingot_cuda_walk_tensor_fill(&img[k], &p[k], 0, dparts + 4 * part_at, drows + 4 * k,
                                             src_walk, k, &t[k]);
        part_at += p[k].rows;
    }
    if (!rc)
        rc = dev_alloc(n * sizeof(ingot_cuda_params), &dparams);
    for (uint32_t k = 0; !rc && k < n; k++)
        t[k].params = dparams + k * sizeof(ingot_cuda_params);
    if (!rc)
        rc = ingot_cuda_upload(g_rt, dparams, p, n * sizeof(ingot_cuda_params));
    size_t items = rc ? 0 : ingot_cuda_walk_items(t, n, pp, reverse, NULL);
    uint32_t *hitems = calloc(2 * items + 2, 4);
    if (!rc)
        ingot_cuda_walk_items(t, n, pp, reverse, hitems);
    if (!rc)
        rc = dev_alloc(n * sizeof(*t), &dtensors);
    if (!rc)
        rc = ingot_cuda_upload(g_rt, dtensors, t, n * sizeof(*t));
    if (!rc)
        rc = dev_alloc(2 * items * 4 + 8, &ditems);
    if (!rc)
        rc = ingot_cuda_upload(g_rt, ditems, hitems, 2 * items * 4);
    uint64_t dprof = 0, prof_bytes = items * INGOT_CUDA_WALK_PROF * 8;
    if (!rc && getenv("INGOT_WALK_PROFILE"))
        rc = dev_alloc(prof_bytes, &dprof);
    ingot_cuda_walk w = {dtensors, ditems, items, ditems + 2 * items * 4, limit, n, 0, dprof};
    if (!rc)
        rc = dev_alloc(sizeof(w), &dwalk);
    if (!rc)
        rc = ingot_cuda_upload(g_rt, dwalk, &w, sizeof(w));
    double t1 = now_s();
    float ms = 0;
    if (!rc)
        rc = ingot_cuda_walk_launch(g_rt, dwalk, items, max_blocks, &ms);
    double t2 = now_s();
    if (!rc && dprof) {
        unsigned long long *pf = malloc(prof_bytes), sum[INGOT_CUDA_WALK_PROF] = {0}, mx = 0;
        rc = pf ? ingot_cuda_download(g_rt, pf, dprof, prof_bytes) : -INGOT_ENOMEM;
        for (size_t q = 0; !rc && q < items; q++) {
            for (int c = 0; c < INGOT_CUDA_PROF_SMID; c++)
                sum[c] += pf[q * INGOT_CUDA_WALK_PROF + c];
            mx = pf[q * INGOT_CUDA_WALK_PROF] > mx ? pf[q * INGOT_CUDA_WALK_PROF] : mx;
        }
        double it = (double)sum[INGOT_CUDA_PROF_ITERS] + 1e-9;
        if (!rc)
            printf("prof\titems %zu\tcycles/item mean %.0f max %llu\titers/item %.0f\twait %.1f%% of "
                   "iters, %.1f%% of cycles\tcycles/iter %.0f (ready %.0f)\tunit checks/item %.1f\n",
                   items, sum[0] / (double)items, mx, it / items,
                   100.0 * sum[INGOT_CUDA_PROF_WAIT_ITERS] / it,
                   100.0 * sum[INGOT_CUDA_PROF_WAIT_CYCLES] / (sum[0] + 1e-9), sum[0] / it,
                   (sum[0] - sum[INGOT_CUDA_PROF_WAIT_CYCLES]) /
                       (it - sum[INGOT_CUDA_PROF_WAIT_ITERS] + 1e-9),
                   sum[INGOT_CUDA_PROF_UNIT_CHECKS] / (double)items);
        free(pf);
        dev_free(&dprof, prof_bytes);
    }
    /* check every tensor: status, directory hash, CPU bytes, sha256 */
    int bad_walk = 0, mism_walk = 0;
    for (uint32_t k = 0; !rc && k < n; k++) {
        size_t i = g_plan.entry[first + k];
        const ingot_entry *e = ingot_reader_entry(g_r, i);
        uint8_t *got = malloc(e->source_size);
        uint32_t *st = calloc(p[k].block_count, 4), bad = 0;
        rc = got && st ? ingot_cuda_download(g_rt, got, g_dev[i], e->source_size) : -INGOT_ENOMEM;
        if (!rc)
            rc = ingot_cuda_download(g_rt, st, status[k], p[k].block_count * 4);
        uint32_t flags = 0;
        for (uint64_t b = 0; !rc && b < p[k].block_count; b++)
            bad += st[b] != 0, flags |= st[b];
        int same = !rc && ingot_hash64(got, e->source_size) == e->hash;
        if (!rc && cpu && cpu[first + k]) {
            int eq = !memcmp(got, cpu[first + k], e->source_size);
            tot->cpu_checked++;
            tot->cpu_mismatches += !eq;
            same &= eq;
        }
        unsigned char d[FT_SHA256_BYTES];
        char hex[2 * FT_SHA256_BYTES + 1];
        ft_sha256(got, e->source_size, d);
        ft_sha256_hex(d, hex);
        printf("tensor\t%s\t%s\tbad_blocks %u\tflags 0x%x\tsha256 %s\n", e->name,
               same && !bad ? "ok" : "BAD", bad, flags, hex);
        tot->tensors++;
        tot->mismatches += !same;
        tot->bad_blocks += (int)bad;
        mism_walk += !same, bad_walk += (int)bad;
        free(got);
        free(st);
    }
    double t3 = now_s();
    if (!rc)
        printf("walk\t%s\ttensors %u\tweights %.1f M\titems %zu\tlaunches 1\tkernel %.1f ms"
               "\t%.3f G w/s\tbuild+upload %.2f s\theld %.2f GiB\t%s\n",
               ingot_reader_entry(g_r, g_plan.entry[first])->name, n, weights / 1e6, items, ms,
               weights / 1e6 / (ms + 1e-9), t1 - t0, g_held / (double)(1ull << 30),
               mism_walk || bad_walk ? "BAD" : "ok");
    tot->walks++;
    tot->weights += weights;
    tot->items += items;
    tot->kernel_ms += ms;
    tot->build_s += t1 - t0;
    tot->check_s += t3 - t2;
    for (uint32_t k = 0; k < n; k++) {
        dev_free(&image[k], img[k].image_bytes);
        dev_free(&status[k], p[k].block_count * 4);
        ingot_cuda_image_free(&img[k]);
    }
    dev_free(&dparts, part_rows * 4);
    dev_free(&drows, n * 4);
    dev_free(&dparams, n * sizeof(ingot_cuda_params));
    dev_free(&dtensors, n * sizeof(*t));
    dev_free(&ditems, 2 * items * 4 + 8);
    dev_free(&dwalk, sizeof(w));
    /* drop the outputs no later walk reads */
    for (size_t k = 0; k < first + n; k++)
        if (g_last[k] < (long)(first + n)) {
            size_t i = g_plan.entry[k];
            dev_free(&g_dev[i], ingot_reader_entry(g_r, i)->source_size);
        }
    free(img), free(p), free(pp), free(t), free(image), free(status), free(hitems);
    return rc;
}

/* The CPU decoder's bytes of the first `count` plan entries (sources inside the set). */
static uint8_t **cpu_decode(size_t count) {
    if (!count)
        return NULL;
    count = count < g_plan.n ? count : g_plan.n;
    uint8_t **cpu = calloc(g_plan.n, sizeof(uint8_t *));
    size_t *idx = calloc(g_plan.n + g_plan.nres, sizeof(size_t)), m = 0;
    uint8_t **out = calloc(g_plan.n + g_plan.nres, sizeof(uint8_t *));
    for (size_t k = 0; k < count; k++) {
        idx[m] = g_plan.entry[k];
        out[m++] = cpu[k] = malloc(ingot_reader_entry(g_r, g_plan.entry[k])->source_size);
    }
    for (size_t k = 0; k < g_plan.nres; k++) {
        idx[m] = g_plan.res[k];
        out[m++] = malloc(ingot_reader_entry(g_r, g_plan.res[k])->source_size);
    }
    double t0 = now_s();
    int rc = ingot_reader_decode_many(g_r, m, idx, out, NULL, 2, NULL);
    printf("cpu\tfirst %zu match entries decoded on the CPU in %.1f s (rc %d)\n", count,
           now_s() - t0, rc);
    for (size_t k = count; k < m; k++)
        free(out[k]);
    free(idx), free(out);
    return cpu;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0); /* progress shows in a redirected log */
    if (argc < 4) {
        fprintf(stderr, "usage: %s KERNELS.ptx FILE.ingot|synthetic layers|tensors|file|small|"
                        "reverse [CPU_CHECK_ENTRIES]\n", argv[0]);
        return 2;
    }
    const char *file = argv[2], *mode = argv[3];
    if (!strcmp(file, "synthetic")) {
        file = DIR "/walk.ingot";
        if (walk_write_synthetic(DIR "/walk.safetensors", file))
            return 2;
    }
    int by_layer = !strcmp(mode, "layers"), per_tensor = !strcmp(mode, "tensors");
    int reverse = !strcmp(mode, "reverse"), small = reverse || !strcmp(mode, "small");
    if (ingot_reader_open(file, &g_r) || walk_plan_build(g_r, by_layer, &g_plan) ||
        ingot_cuda_runtime_open(0, argv[1], &g_rt)) {
        fprintf(stderr, "%s: open, plan or runtime failed\n", file);
        return 2;
    }
    g_dev = calloc(ingot_reader_count(g_r) + 1, 8);
    g_last = calloc(g_plan.n + 1, sizeof(long));
    for (size_t k = 0; k < g_plan.n; k++) {
        g_last[k] = (long)k;
        for (size_t q = k + 1; q < g_plan.n; q++)
            for (uint32_t s = 0; s < g_plan.nsrc[q]; s++)
                g_last[k] = g_plan.src[q][s] == g_plan.entry[k] ? (long)q : g_last[k];
    }
    uint8_t **cpu = cpu_decode(argc > 4 ? (size_t)atol(argv[4]) : 0);
    if (upload_resident()) {
        fprintf(stderr, "resident sources failed\n");
        return 2;
    }
    totals tot = {0};
    uint64_t limit = reverse ? SM_HZ / 10 : 600ull * SM_HZ;
    int rc = 0;
    double t0 = now_s();
    for (size_t first = 0; !rc && first < g_plan.n;) {
        uint32_t n = 1;
        if (!per_tensor && !by_layer)
            n = (uint32_t)g_plan.n;
        while (by_layer && first + n < g_plan.n && g_plan.batch[first + n] == g_plan.batch[first])
            n++;
        rc = run_walk(first, n, reverse, small ? 1 : MAX_BLOCKS, limit, cpu, &tot);
        first += n;
    }
    printf("total\t%s\ttensors %d\tweights %.3f G\titems %llu\twalks (launches) %d\tkernel %.1f s"
           "\t%.3f G w/s\tbuild+upload %.1f s\tcheck %.1f s\twall %.1f s\tpeak held %.2f GiB\n",
           mode, tot.tensors, tot.weights / 1e9, (unsigned long long)tot.items, tot.walks,
           tot.kernel_ms / 1e3, tot.weights / 1e6 / (tot.kernel_ms + 1e-9), tot.build_s,
           tot.check_s, now_s() - t0, g_peak / (double)(1ull << 30));
    int failures = rc != 0 || tot.mismatches || tot.bad_blocks;
    printf("%s: mismatches %d, bad blocks %d, cpu checked %d (mismatches %d), rc %d\n",
           failures ? "FAILED" : "PASSED", tot.mismatches, tot.bad_blocks, tot.cpu_checked,
           tot.cpu_mismatches, rc);
    ingot_cuda_runtime_close(g_rt);
    return failures ? 1 : 0;
}
