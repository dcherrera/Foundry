/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_crash.c
 * @brief  IngotTS v2 R3: kill -9 during appends.  A child appends 1,000 blocks per round to an
 *         open shard (round 0 creates it, later rounds reopen it) and reports each append that
 *         returned through a pipe; the parent kills it at a random moment.  After every kill:
 *         reopen keeps every reported block, the file prefix up to the last reported block is
 *         unchanged (sha256), and each reported block decodes to its content.  Last, the shard is
 *         sealed and every block of every round is checked through the sealed reader.
 *
 *   test_its_crash WORK_DIR [TRIALS] [ROUNDS]     (defaults 20 and 5: 100 kills)
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "ingot/ingotts/its_container_internal.h"
#include "ingot/tests/its_test_util.h"

#define APPENDS   1000
#define MAX_BLOCK 20200
#define MAX_REC   (64 * APPENDS)

typedef struct {
    uint32_t k, usize, csize, pad;
    uint64_t offset;
} rec;

static rec table[MAX_REC];   /* block k as reported, cumulative over rounds */
static its_zstd_ctx *dctx;
static int torn;             /* recoveries that dropped a torn tail */

static size_t block_len(int trial, uint32_t k)
{
    uint64_t s = (uint64_t)trial * 1000003u + k + 1;

    return 100 + its_test_rand(&s) % (MAX_BLOCK - 100);
}

static void block_bytes(int trial, uint32_t k, uint8_t *buf, size_t len)
{
    its_test_docs(buf, len, (uint64_t)trial * 7919u + k, 0);
}

static double now_s(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* Child: append APPENDS blocks starting at block start; report each through fd. */
static void child(const char *path, int trial, int create, int fd)
{
    its_wshard *w = NULL;
    its_recovery r = {0};
    its_enc *e = its_enc_new(0, MAX_BLOCK);
    static uint8_t buf[MAX_BLOCK];
    int rc = create ? its_shard_create(path, 0, NULL, MAX_BLOCK, &w)
                    : its_shard_reopen(path, NULL, &w, &r);

    if (rc || !e)
        _exit(3);
    for (uint32_t k = r.blocks; k < r.blocks + APPENDS; k++) {
        rec x = {k, 0, 0, 0, 0};
        size_t len = block_len(trial, k);
        block_bytes(trial, k, buf, len);
        if (its_shard_add(w, e, buf, len, 0, k % 3 ? ITS_SYNC_NONE : ITS_SYNC_DATA, &x.offset,
                          &x.csize))
            _exit(4);
        x.usize = (uint32_t)len;
        if (write(fd, &x, sizeof(x)) != (ssize_t)sizeof(x))
            _exit(5);
    }
    its_shard_abandon(w);
    _exit(0);
}

/* Every reported block decodes from the file bytes to its content. */
static size_t check_blocks(const char *path, int trial, uint32_t n)
{
    size_t len = 0, bad = 0;
    uint8_t *file = its_test_read(path, &len);
    static uint8_t want[MAX_BLOCK], got[MAX_BLOCK];

    for (uint32_t k = 0; k < n && file; k++) {
        const rec *x = &table[k];
        block_bytes(trial, k, want, x->usize);
        if (x->offset + x->csize > len ||
            its_block_decode(dctx, file + x->offset, x->csize, NULL, got, x->usize) != 0 ||
            memcmp(got, want, x->usize) != 0)
            bad++;
    }
    free(file);
    return file ? bad : n;
}

/* One round: run the child, kill it after delay seconds (< 0: let it finish).  Returns the number
   of blocks known (reported) after the round, or -1 on a failed check. */
static int round_once(const char *path, int trial, int create, uint32_t known, double delay)
{
    int fds[2];
    pid_t pid = 0;
    int status = 0;
    rec x;

    if (pipe(fds) != 0)
        return -1;
    pid = fork();
    if (pid == 0) {
        close(fds[0]);
        child(path, trial, create, fds[1]);
    }
    close(fds[1]);
    if (delay >= 0) {
        struct timespec ts = {(time_t)delay, (long)((delay - (double)(time_t)delay) * 1e9)};
        nanosleep(&ts, NULL);
        kill(pid, SIGKILL);
    }
    while (read(fds[0], &x, sizeof(x)) == (ssize_t)sizeof(x))
        if (x.k < MAX_REC)
            table[x.k] = x, known = x.k + 1 > known ? x.k + 1 : known;
    close(fds[0]);
    waitpid(pid, &status, 0);
    if (!(WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) == 0))) {
        printf("FAIL trial %d: child exited %d\n", trial, WEXITSTATUS(status));
        return -1;
    }
    return (int)known;
}

/* Blocks the child wrote but was killed before reporting: level-0 frames have a known size. */
static void fill_unreported(int trial, uint32_t from, uint32_t to)
{
    static uint8_t buf[MAX_BLOCK], frame[MAX_BLOCK + 64];
    its_enc *e = its_enc_new(0, MAX_BLOCK);

    for (uint32_t k = from; k < to && k < MAX_REC; k++) {
        size_t len = block_len(trial, k);
        block_bytes(trial, k, buf, len);
        int64_t n = its_enc_block(e, buf, len, NULL, 0, frame, sizeof(frame));
        table[k].k = k;
        table[k].usize = (uint32_t)len;
        table[k].csize = n > 0 ? (uint32_t)n : 0;
        table[k].offset = k ? table[k - 1].offset + table[k - 1].csize : ITS_V2_HEADER_BYTES;
    }
    its_enc_free(e);
}

static int recover(const char *path, int trial, uint32_t known)
{
    uint64_t end = known ? table[known - 1].offset + table[known - 1].csize : ITS_V2_HEADER_BYTES;
    uint8_t before[32], after[32];
    size_t len = 0;
    uint8_t *file = its_test_read(path, &len);
    its_wshard *w = NULL;
    its_recovery r = {0};

    if (!file || len < end) {
        CHECK(0, "trial %d: file shorter (%zu) than its reported blocks (%llu)", trial, len,
              (unsigned long long)end);
        free(file);
        return -1;
    }
    its_sha256(file, (size_t)end, before);
    free(file);
    int rc = its_shard_reopen(path, NULL, &w, &r);
    CHECK(rc == 0 && r.blocks >= known && r.bytes_kept >= end,
          "trial %d: reopen %s, %u < %u blocks", trial, its_error_name(rc), r.blocks, known);
    torn += r.bytes_dropped > 0;
    file = its_test_read(path, &len);
    its_sha256(file, (size_t)end, after);
    free(file);
    CHECK(memcmp(before, after, 32) == 0, "trial %d: prefix changed by reopen", trial);
    CHECK(check_blocks(path, trial, known) == 0, "trial %d: reported blocks do not decode", trial);
    its_shard_abandon(w);
    return rc ? -1 : (int)r.blocks;
}

static void final_check(const char *path, int trial, uint32_t known)
{
    its_wshard *w = NULL;
    its_shard *s = NULL;
    its_shard_meta m;
    char err[256];
    static uint8_t want[MAX_BLOCK], got[MAX_BLOCK];

    CHECK(its_shard_reopen(path, NULL, &w, NULL) == 0 && its_shard_seal(w) == 0, "trial %d: seal",
          trial);
    CHECK(its_shard_open(path, NULL, 0, &s, err, sizeof(err)) == 0, "trial %d: open %s", trial,
          err);
    if (!s)
        return;
    its_shard_info(s, &m);
    CHECK(m.n_blocks >= known, "trial %d: %u blocks sealed, %u reported", trial, m.n_blocks, known);
    for (uint32_t k = 0; k < m.n_blocks; k++) {
        its_block_ref b;
        size_t len = block_len(trial, k);
        block_bytes(trial, k, want, len);
        CHECK(its_shard_block(s, k, &b) == 0 && b.usize == len &&
                  its_shard_decode(s, dctx, k, got, sizeof(got)) == 0 &&
                  memcmp(got, want, len) == 0,
              "trial %d: sealed block %u", trial, k);
    }
    CHECK(its_shard_verify(s, dctx, got, sizeof(got)) == 0, "trial %d: verify", trial);
    its_shard_close(s);
}

int main(int argc, char **argv)
{
    int trials = argc > 2 ? atoi(argv[2]) : 20, rounds = argc > 3 ? atoi(argv[3]) : 5, kills = 0;
    char path[1024];
    double full = 0.0;
    uint64_t seed = 0x5eed;

    if (argc < 2) {
        fprintf(stderr, "usage: test_its_crash WORK_DIR [TRIALS] [ROUNDS]\n");
        return 2;
    }
    dctx = its_zstd_ctx_new();
    for (int t = 0; t < trials; t++) {
        uint32_t known = 0;
        snprintf(path, sizeof(path), "%s/crash_%d.its", argv[1], t);
        remove(path);
        for (int r = 0; r < rounds; r++) {
            double t0 = now_s(), delay = -1.0;
            if (t > 0 || r > 0)   /* trial 0 round 0 runs to the end: it times a round */
                delay = full * (double)(its_test_rand(&seed) % 1000) / 1000.0;
            int got = round_once(path, t, r == 0, known, delay);
            if (t == 0 && r == 0)
                full = now_s() - t0;
            if (got < 0)
                break;
            if (got == 0 && r == 0 && delay >= 0) {   /* killed before the first append */
                remove(path);
                r--;
                continue;
            }
            kills += delay >= 0;
            int kept = recover(path, t, (uint32_t)got);
            if (kept < 0)
                break;
            known = (uint32_t)kept;
            fill_unreported(t, (uint32_t)got, known);
        }
        final_check(path, t, known);
        remove(path);
    }
    its_zstd_ctx_free(dctx);
    printf("test_its_crash: %s (%d failures; %d trials, %d kills, %d torn tails dropped, "
           "round %.2f s)\n",
           failures ? "FAIL" : "ok", failures, trials, kills, torn, full);
    return failures ? 1 : 0;
}
