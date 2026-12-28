/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_cuda_fc_file.c
 * @brief  Decode at load through fc_cuda (Pantheon's driver layer), a whole .ingot on one die:
 *         every entry the kernels take (Q8_0 mode 3, BF16 plain) is decoded on the die and copied
 *         back (ingot_fc_decode_to_host, the loader's call), then compared byte for byte with the
 *         source tensor and its directory hash. Each payload is first read from the file on its
 *         own (timed: the disk), then decoded; prints the disk, decode + copy (by phase) and hash rates.
 *
 * Build: make ingot-fc (PTX: make -C third_party/ingot/ingot CC=gcc cuda, on the bank). Run on one die:
 *   CUDA_VISIBLE_DEVICES=<die> build/ingot_fc/test_ingot_cuda_fc_file PTX|embedded FILE.ingot MODEL_DIR
 * MODEL_DIR: the source directory or one source file (a GGUF shard).
 * `embedded` loads the kernels from foundry's fc_cuda_ptx.h (fc_ptx_ingot_decode), as Pantheon
 * does. Red: the red PTX (INGOT_CUDA_RED_WORDS) must fail every Q8_0 entry.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cuda/fc_cuda.h"
#include "ingot/container/ingot_base.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_hash.h"
#include "cuda/ingot_cuda_fc.h"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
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

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s PTX|embedded FILE.ingot MODEL_DIR\n", argv[0]);
        return 2;
    }
    char *ptx = strcmp(argv[1], "embedded") ? read_text(argv[1]) : NULL;
    if (strcmp(argv[1], "embedded") && !ptx) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 2;
    }
    ingot_reader *r = NULL;
    ingot_base_set *model = NULL;
    const char *dirs[1] = {argv[3]};
    fc_cuda_ctx *ctx = fc_cuda_init_device(0);
    ingot_fc *k = NULL;
    if (!ctx || ingot_reader_open(argv[2], &r) || ingot_base_set_open(dirs, 1, 1, &model) ||
        ingot_fc_open(ctx, ptx, &k)) {
        fprintf(stderr, "open failed\n");
        return 2;
    }
    int tensors = 0, failures = 0, left = 0;
    uint64_t bytes = 0, coded = 0, left_bytes = 0;
    double t_read = 0, t_decode = 0, t_hash = 0;
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        uint64_t size = 0;
        const uint8_t *payload = ingot_reader_payload(r, i, &size);
        uint8_t *got = e->source_size ? malloc(e->source_size) : NULL;
        if (!got) {
            left++;
            left_bytes += e->source_size;
            continue;
        }
        double tr = now_s();
        for (uint64_t at = 0; at < size; at += 4096) /* fault the payload in: the disk alone */
            sink ^= payload[at];
        double t0 = now_s();
        int rc = ingot_fc_decode_to_host(k, e, payload, size, got);
        double t1 = now_s();
        if (rc == -INGOT_EUNSUPPORTED) {
            left++;
            left_bytes += e->source_size;
        } else {
            double t2 = now_s();
            int same = !rc && ingot_hash64(got, e->source_size) == e->hash;
            double t3 = now_s();
            ingot_base_tensor t;
            const uint8_t *want = NULL;
            if (same && !ingot_base_set_find(model, e->name, &t) &&
                !ingot_base_set_load(model, &t, &want))
                same = t.size == e->source_size && !memcmp(got, want, e->source_size);
            else
                same = 0;
            tensors++;
            failures += !same;
            bytes += e->source_size;
            coded += size;
            t_read += t0 - tr;
            t_decode += t1 - t0;
            t_hash += t3 - t2;
            printf("%-48s m%d %10llu B %s rc %d  decode+copy %7.2f ms\n", e->name, e->mode,
                   (unsigned long long)e->source_size, same ? "ok " : "BAD", rc, (t1 - t0) * 1e3);
        }
        free(got);
    }
    printf("tensors %d, mismatches %d, source %.3f GB, coded %.3f GB\n", tensors, failures,
           bytes / 1e9, coded / 1e9);
    printf("not decoded on the die: %d entries, %.3f GB of source\n", left, left_bytes / 1e9);
    printf("read %.2f s (%.0f MB/s of coded)\n", t_read, coded / 1e6 / (t_read + 1e-9));
    printf("decode+copy %.2f s (%.0f MB/s of source), hash %.2f s (%.0f MB/s)\n", t_decode,
           bytes / 1e6 / (t_decode + 1e-9), t_hash, bytes / 1e6 / (t_hash + 1e-9));
    ingot_fc_stats st;
    ingot_fc_get_stats(k, &st);
    printf("phases: build %.2f s, put %.2f s, kernel %.2f s, get %.2f s (%llu tensors)\n",
           st.build_s, st.put_s, st.kernel_s, st.get_s, (unsigned long long)st.tensors);
    failures += tensors == 0;
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    ingot_fc_close(k);
    ingot_base_set_close(model);
    ingot_reader_close(r);
    free(ptx);
    return failures ? 1 : 0;
}
