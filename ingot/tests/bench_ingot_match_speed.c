/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_ingot_match_speed.c
 * @brief  CPU decode speed of match (mode 7) tensors as a loader runs it: a prefix of the file
 *         in payload order (every source inside it) is decoded by ingot_reader_decode_many, then
 *         its non-match entries alone; match time = the difference. The prefix ends once it
 *         holds MATCH_MIB of match tensors or BUDGET_MIB of output in all.
 *   Usage: build/bench_ingot_match_speed FILE.ingot THREADS [MATCH_MIB (256) [BUDGET_MIB (1536)
 *          [skip]]]   skip: the prefix starts at the first match entry (a shard that opens with
 *          a large embedding)
 *   Out:   one line: threads, prefix entries, match tensors (self ones), match MB, other MB, all s,
 *          other s, match s, match MB/s (source bytes)
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/codec/ingot_match.h"
#include "ingot/container/ingot_format.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_error.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* Flag bit 0 of a match prefix: a self source (payload frame, then 2 u32, 2 u64, i32, u32, u64,
 * 2 u32, i32, u32, u64, then the flags). */
static int match_self(const ingot_reader *r, size_t i) {
    uint64_t size = 0;
    const uint8_t *p = ingot_reader_payload(r, i, &size);
    const uint64_t at = INGOT_PAYLOAD_FRAME_BYTES + 4 + 4 + 8 + 8 + 4 + 4 + 8 + 4 + 4 + 4 + 4 + 8;
    if (!p || size < at + 4)
        return 0;
    return p[at] & INGOT_MATCH_FLAG_SELF;
}

static int run(const ingot_reader *r, size_t n, const size_t *idx, int threads, double *s) {
    uint8_t **out = calloc(n ? n : 1, sizeof(*out));
    int rc = out ? 0 : -INGOT_ENOMEM;
    for (size_t k = 0; !rc && k < n; k++) {
        uint64_t b = ingot_reader_entry(r, idx[k])->source_size;
        if (!(out[k] = malloc(b ? b : 1)))
            rc = -INGOT_ENOMEM;
    }
    double t0 = now();
    if (!rc)
        rc = ingot_reader_decode_many(r, n, idx, out, NULL, threads, NULL);
    *s = now() - t0;
    for (size_t k = 0; out && k < n; k++)
        free(out[k]);
    free(out);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s FILE.ingot THREADS [MATCH_MIB [BUDGET_MIB]]\n", argv[0]);
        return 2;
    }
    int threads = atoi(argv[2]);
    uint64_t want = (uint64_t)(argc > 3 ? atoll(argv[3]) : 256) << 20;
    uint64_t budget = (uint64_t)(argc > 4 ? atoll(argv[4]) : 1536) << 20;
    int skip = argc > 5 && !strcmp(argv[5], "skip");
    ingot_reader *r = NULL;
    int rc = ingot_reader_open(argv[1], &r);
    if (rc) {
        fprintf(stderr, "open: %s\n", ingot_error_name(rc));
        return 1;
    }
    size_t count = ingot_reader_count(r), n = 0, m = 0, selfs = 0, tensors = 0;
    size_t *all = malloc((count ? count : 1) * sizeof(size_t));
    size_t *other = malloc((count ? count : 1) * sizeof(size_t));
    uint64_t match_b = 0, other_b = 0;
    size_t start = 0;
    while (skip && start < count && ingot_reader_entry(r, start)->mode != INGOT_MODE_MATCH)
        start++;
    for (size_t i = start; i < count && match_b < want && match_b + other_b < budget; i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        if (ingot_reader_ref_count(r)) /* external refs: decode the first shard instead */
            break;
        all[n++] = i;
        if (e->mode == INGOT_MODE_MATCH) {
            match_b += e->source_size;
            tensors++;
            selfs += (size_t)match_self(r, i);
        } else {
            other[m++] = i;
            other_b += e->source_size;
        }
    }
    double t_all = 0, t_other = 0;
    rc = run(r, n, all, threads, &t_all);
    if (!rc)
        rc = run(r, m, other, threads, &t_other);
    if (rc) {
        fprintf(stderr, "decode: %s\n", ingot_error_name(rc));
        return 1;
    }
    double t_match = t_all - t_other;
    printf("threads %d\tentries %zu\tmatch %zu (self %zu)\tmatch_MB %.1f\tother_MB %.1f\tall_s %.2f"
           "\tother_s %.2f\tmatch_s %.2f\tmatch_MBps %.2f\n",
           threads, n, tensors, selfs, 1e-6 * (double)match_b, 1e-6 * (double)other_b, t_all,
           t_other, t_match, t_match > 0 ? 1e-6 * (double)match_b / t_match : 0.0);
    free(all);
    free(other);
    ingot_reader_close(r);
    return 0;
}
