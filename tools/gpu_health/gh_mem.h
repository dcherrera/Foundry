/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_mem.h
 * @brief Device memory tests over (nearly) all free memory of one die, in chunks.
 *
 * The region is the chunks taken in allocation order; "offset" is a byte offset in that
 * concatenation, and every mismatch also carries the word's device address.
 *
 * @status complete
 * @issues none
 * @todo none
 */

#ifndef GH_MEM_H
#define GH_MEM_H

#include "cuda/fc_cuda.h"
#include "gh_report.h"

#define GH_MAX_CHUNKS 256

typedef struct {
    fc_cuda_ctx *ctx;
    fc_module *mod;
    fc_event *ev;
    int n_chunks;
    fc_buffer *chunk[GH_MAX_CHUNKS];
    uint64_t words[GH_MAX_CHUNKS], base_word[GH_MAX_CHUNKS], addr[GH_MAX_CHUNKS];
    uint64_t total_words;
    fc_buffer *cnt, *rec;
    int inject;            /* flip one bit from the host before each test's first check */
    uint32_t inject_seed;
    int inject_no;         /* tests injected so far (picks a fresh word each time) */
    char error[160];
} gh_mem;

/* Load the test kernels and allocate the region: free memory minus reserve_bytes, at most
 * max_bytes (0 = no limit), in chunks of chunk_bytes or less. 0, or -1 (m->error says why). */
int gh_mem_open(gh_mem *m, fc_cuda_ctx *ctx, uint64_t max_bytes, uint64_t reserve_bytes,
                uint64_t chunk_bytes);
void gh_mem_close(gh_mem *m);

/* Test names, in run order: walk1 walk0 own_addr random mov_inv. */
extern const char *const gh_mem_tests[];
extern const int gh_mem_n_tests;

/* Run one named test over the whole region. 0, or -1 on a device error (m->error). */
int gh_mem_run(gh_mem *m, const char *name, uint32_t seed, gh_mem_result *out);

/* Retention: write random data (seed), wait `minutes`, re-read. */
int gh_mem_retention(gh_mem *m, uint32_t seed, double minutes, gh_mem_result *out);

/* Restore-and-watch: write random data, then every interval_s re-read the window of
 * window_bytes around byte `offset`; a changed word is logged (time, offset, values) and
 * rewritten. Runs for `minutes`, then checks the whole region (out). */
int gh_mem_watch(gh_mem *m, uint32_t seed, uint64_t offset, uint64_t window_bytes,
                 double minutes, double interval_s, gh_report *r, gh_mem_result *out);

#endif /* GH_MEM_H */
