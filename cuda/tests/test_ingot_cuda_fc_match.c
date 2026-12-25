/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_cuda_fc_match.c
 * @brief  Match tensors decoded at load through fc_cuda (Moltra's driver layer): every match
 *         entry of a .ingot requested from the match lane (ingot_fc_match_to_host) in a loader's
 *         order, each checked against its directory hash and, for the first entries, the CPU
 *         decoder's bytes. Orders: `batch` (each walk batch backwards, so a tensor comes before
 *         the sources it reads) or `layer` (layers ascending, each layer's entries backwards: a
 *         loader's order where payload order interleaves layers, as Z-Image's middle layers do).
 *         Prints the lane's walks (launches), gathers, phase times and die memory; with a budget,
 *         a held peak over it fails.
 *   Usage (bank, one die):
 *     CUDA_VISIBLE_DEVICES=<die> build/ingot_fc/test_ingot_cuda_fc_match PTX|embedded FILE.ingot|synthetic
 *         [CPU_CHECK_ENTRIES [batch|layer [BUDGET_GIB]]]
 *   Red: with third_party/ingot/ingot/build/red/ingot_cuda_nowait.ptx the run must FAIL.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cuda/fc_cuda.h"
#include "ingot/core/ingot_hash.h"
#include "cuda/ingot_cuda_fc.h"
#include "ingot/tests/ingot_walk_files.h"

#define DIR "build/test_data"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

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

/* Plan positions in request order. */
static size_t *request_order(const walk_plan *pl, const ingot_reader *r, int by_layer) {
    size_t *order = malloc((pl->n + 1) * sizeof(size_t)), q = 0;
    long top = -1;
    for (size_t k = 0; by_layer && k < pl->n; k++) {
        long L = walk_layer(ingot_reader_entry(r, pl->entry[k])->name);
        top = L > top ? L : top;
    }
    for (long L = -1; by_layer && order && L <= top; L++)
        for (size_t k = pl->n; k-- > 0;)
            if (walk_layer(ingot_reader_entry(r, pl->entry[k])->name) == L)
                order[q++] = k;
    for (size_t first = 0; !by_layer && order && first < pl->n;) {
        size_t n = 1;
        while (first + n < pl->n && pl->batch[first + n] == pl->batch[first])
            n++;
        for (size_t k = first + n; k-- > first;)
            order[q++] = k;
        first += n;
    }
    return order;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0); /* progress shows in a redirected log */
    if (argc < 3) {
        fprintf(stderr, "usage: %s PTX|embedded FILE.ingot|synthetic [CPU_CHECK_ENTRIES]\n",
                argv[0]);
        return 2;
    }
    const char *file = argv[2];
    if (!strcmp(file, "synthetic")) {
        file = DIR "/walk.ingot";
        if (walk_write_synthetic(DIR "/walk.safetensors", file))
            return 2;
    }
    char *ptx = strcmp(argv[1], "embedded") ? read_text(argv[1]) : NULL;
    fc_cuda_ctx *ctx = fc_cuda_init_device(0);
    ingot_reader *r = NULL;
    ingot_fc *k = NULL;
    ingot_fc_match *m = NULL;
    walk_plan pl;
    if (!ctx || ingot_reader_open(file, &r) || walk_plan_build(r, 1, &pl) ||
        ingot_fc_open(ctx, ptx, &k)) {
        fprintf(stderr, "%s: open failed\n", file);
        return 2;
    }
    double t0 = now_s();
    int rc = ingot_fc_match_open(k, r, &m);
    printf("open\t%zu match entries, %u batches, rc %d, %.2f s\n", pl.n, pl.batches, rc,
           now_s() - t0);
    if (rc)
        return 1;
    size_t check = argc > 3 ? (size_t)atol(argv[3]) : 0;
    check = check < pl.n ? check : pl.n;
    uint8_t **cpu = calloc(pl.n + 1, sizeof(uint8_t *));
    if (check) {
        size_t *idx = calloc(check + pl.nres, sizeof(size_t)), q = 0;
        uint8_t **out = calloc(check + pl.nres, sizeof(uint8_t *));
        for (size_t i = 0; i < check; i++, q++)
            out[q] = cpu[i] = malloc(ingot_reader_entry(r, pl.entry[i])->source_size),
            idx[q] = pl.entry[i];
        for (size_t i = 0; i < pl.nres; i++, q++)
            out[q] = malloc(ingot_reader_entry(r, pl.res[i])->source_size), idx[q] = pl.res[i];
        double c0 = now_s();
        int crc = ingot_reader_decode_many(r, q, idx, out, NULL, 2, NULL);
        printf("cpu\tfirst %zu entries on the CPU: rc %d, %.1f s\n", check, crc, now_s() - c0);
        for (size_t i = check; i < q; i++)
            free(out[i]);
        free(idx), free(out);
    }
    const int by_layer = argc > 4 && !strcmp(argv[4], "layer");
    const double budget = argc > 5 ? atof(argv[5]) : 0;
    size_t *order = request_order(&pl, r, by_layer);
    if (!order)
        return 2;
    int bad = 0, done = 0, cpu_bad = 0;
    t0 = now_s();
    for (size_t o = 0; o < pl.n; o++) {
        const size_t q = order[o];
        const ingot_entry *e = ingot_reader_entry(r, pl.entry[q]);
        uint8_t *got = malloc(e->source_size);
        int trc = got ? ingot_fc_match_to_host(m, pl.entry[q], got) : -INGOT_ENOMEM;
        int same = !trc && ingot_hash64(got, e->source_size) == e->hash;
        if (!trc && cpu[q]) {
            int eq = !memcmp(got, cpu[q], e->source_size);
            cpu_bad += !eq;
            same &= eq;
        }
        if (!same)
            printf("BAD\t%s\trc %d\n", e->name, trc);
        bad += !same;
        done++;
        free(got);
    }
    double wall = now_s() - t0;
    ingot_fc_match_stats st;
    ingot_fc_match_get_stats(m, &st);
    printf("lane\ttensors %llu\tweights %.3f G\twalks %llu\tgathers %llu\tbuild %.1f s\tput %.1f s"
           "\tkernel %.1f s\tgather %.1f s\tget %.1f s\twall %.1f s\tpool peak %.2f GiB"
           "\theld peak %.2f GiB\n",
           (unsigned long long)st.tensors, st.weights / 1e9, (unsigned long long)st.walks,
           (unsigned long long)st.gathers, st.build_s, st.put_s, st.kernel_s, st.gather_s,
           st.get_s, wall, st.pool_peak / (double)(1ull << 30),
           st.held_peak / (double)(1ull << 30));
    const int over = budget > 0 && st.held_peak / (double)(1ull << 30) > budget;
    printf("%s: %d of %d tensors bad (cpu-checked mismatches %d), %s order, held peak %s%s\n",
           bad || over ? "FAILED" : "PASSED", bad, done, cpu_bad, by_layer ? "layer" : "batch",
           over ? "over the budget " : "", argc > 5 ? argv[5] : "unbounded");
    ingot_fc_match_close(m);
    ingot_fc_close(k);
    free(order);
    return bad || over ? 1 : 0;
}
