/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_ingot_reader.c
 * @brief  Random-access decode speed, as a loader uses it: every entry of a .ingot in source
 *         order, in batches of at most BUDGET MiB of output (the host buffer a loader fills, then
 *         uploads and frees), decoded by ingot_reader_decode one entry at a time ("each") or by
 *         ingot_reader_decode_many per batch ("many"). Only the decode calls are timed; the
 *         rebuilt file's SHA-256 is then checked against the header (untimed).
 *   Usage: build/bench_ingot_reader FILE.ingot THREADS each|many [BUDGET_MIB (default 1024)]
 *   Out:   one line: mode, threads, source bytes, decode seconds, source MB/s, sha256 ok|BAD
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_error.h"
#include "tt/convert/ft_sha256.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static const ingot_reader *sort_reader;
static int by_offset(const void *a, const void *b) {
    uint64_t x = ingot_reader_entry(sort_reader, *(const size_t *)a)->source_offset;
    uint64_t y = ingot_reader_entry(sort_reader, *(const size_t *)b)->source_offset;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
    if (argc < 4 || (strcmp(argv[3], "each") && strcmp(argv[3], "many"))) {
        fprintf(stderr, "usage: %s FILE.ingot THREADS each|many [BUDGET_MIB]\n", argv[0]);
        return 2;
    }
    int threads = atoi(argv[2]), many = !strcmp(argv[3], "many");
    uint64_t budget = (uint64_t)(argc > 4 ? atoll(argv[4]) : 1024) << 20;
    ingot_reader *r = NULL;
    int rc = ingot_reader_open(argv[1], &r);
    if (rc) {
        fprintf(stderr, "open: %s\n", ingot_error_name(rc));
        return 1;
    }
    size_t count = ingot_reader_count(r);
    size_t *order = malloc((count ? count : 1) * sizeof(size_t));
    uint8_t **outs = calloc(count ? count : 1, sizeof(uint8_t *));
    for (size_t i = 0; i < count; i++)
        order[i] = i;
    sort_reader = r;
    qsort(order, count, sizeof(size_t), by_offset);
    ft_sha256_ctx sha;
    ft_sha256_init(&sha);
    uint64_t hsize = 0, pos = 0;
    const uint8_t *header = ingot_reader_source_header(r, &hsize);
    ft_sha256_update(&sha, header, (size_t)hsize);
    pos = hsize;
    double decode_s = 0;
    for (size_t first = 0; !rc && first < count;) {
        size_t end = first;
        uint64_t bytes = 0;
        while (end < count && (end == first ||
                               bytes + ingot_reader_entry(r, order[end])->source_size <= budget))
            bytes += ingot_reader_entry(r, order[end++])->source_size;
        for (size_t k = first; !rc && k < end; k++) {
            uint64_t n = ingot_reader_entry(r, order[k])->source_size;
            rc = (outs[k] = malloc((size_t)(n ? n : 1))) ? 0 : -INGOT_ENOMEM;
        }
        double t0 = now();
        if (!rc && many) {
            size_t failed = 0;
            rc = ingot_reader_decode_many(r, end - first, order + first, outs + first, NULL,
                                          threads, &failed);
        }
        for (size_t k = first; !rc && !many && k < end; k++)
            rc = ingot_reader_decode(r, order[k], NULL, threads, outs[k]);
        decode_s += now() - t0;
        for (size_t k = first; k < end; k++) {
            const ingot_entry *e = ingot_reader_entry(r, order[k]);
            if (!rc && e->source_offset != pos)
                rc = -INGOT_EFORMAT;
            if (!rc)
                ft_sha256_update(&sha, outs[k], (size_t)e->source_size);
            pos += e->source_size;
            free(outs[k]);
            outs[k] = NULL;
        }
        first = end;
    }
    unsigned char digest[FT_SHA256_BYTES];
    ft_sha256_final(&sha, digest);
    uint64_t source = ingot_reader_source_size(r);
    int ok = !rc && pos == source &&
             !memcmp(digest, ingot_reader_header(r)->source_sha256, FT_SHA256_BYTES);
    if (rc)
        fprintf(stderr, "decode: %s\n", ingot_error_name(rc));
    printf("%s\tthreads %d\tsource_bytes %llu\tdecode_s %.2f\tMB_per_s %.1f\tsha256 %s\n",
           argv[3], threads, (unsigned long long)source, decode_s,
           (double)source / 1e6 / (decode_s > 0 ? decode_s : 1e-9), ok ? "ok" : "BAD");
    free(outs);
    free(order);
    ingot_reader_close(r);
    return ok ? 0 : 1;
}
