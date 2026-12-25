/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_bench_tool.c
 * @brief  E6 measurement driver (Ingot spec §17.13): one matrix row per call, one thread.
 *
 *   its_bench_tool ours LEVEL IN BLOCK DICT|- REPS SHARD FRAMES
 *       IN cut into BLOCK-byte blocks, each encoded at LEVEL into one frame (best of REPS passes,
 *       in memory); the frames go into a sealed v2 shard at SHARD (and back to back into FRAMES,
 *       for the CLI oracle); the shard is opened, every block decoded and compared with IN, then
 *       decoded best of 5 passes in order and 256 blocks at random positions.
 *       Prints: raw  frame_bytes  shard_bytes  enc_MB/s  prep_ms  dec_MB/s  rand_ms  open_ms
 *               rss_KiB  sha16 (frames)
 *   its_bench_tool dec FRAMES DICT|- RAW N
 *       Concatenated frames (any zstd frames with a content size, e.g. the CLI's) decoded by our
 *       decoder, best of N passes, after one check against RAW.  Prints: frames  frame_bytes  MB/s
 *   its_bench_tool wall N OUT|- CMD ARG...
 *       Runs CMD N times (stdout to OUT, or discarded), waits for each.  Prints: best_s  rss_KiB
 *       (the largest child peak).  Exit 1 if any run fails.
 *
 * A DICT is raw content (kind 2), as the CLI reads a file without the dictionary magic.
 * MB = 10^6 bytes.  Output lines are tab-separated.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <fcntl.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>

#define ITS_TEST_NO_CHECK
#include "ingot/ingotts/ingotts.h"
#include "ingot/ingotts/its_container_internal.h"
#include "its_test_util.h"

extern char **environ;

enum { DEC_PASSES = 5, RAND_PICKS = 256, WALL_MAX = 10 };

static double now_s(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* ru_maxrss: bytes on macOS, KiB elsewhere. */
static long rss_kib(const struct rusage *u)
{
#ifdef __APPLE__
    return (long)(u->ru_maxrss / 1024);
#else
    return (long)u->ru_maxrss;
#endif
}

static long self_rss_kib(void)
{
    struct rusage u;

    return getrusage(RUSAGE_SELF, &u) == 0 ? rss_kib(&u) : -1;
}

static double mbps(size_t bytes, double s)
{
    return s > 0 ? (double)bytes / s / 1e6 : 0.0;
}

static int load_dict(const char *path, int max_level, its_dict **d, double *prep_s)
{
    size_t n = 0;
    uint8_t *buf;
    double t0;
    int r;

    *d = NULL;
    *prep_s = 0;
    if (!strcmp(path, "-"))
        return 0;
    if (!(buf = its_test_read(path, &n))) {
        fprintf(stderr, "its_bench_tool: cannot read %s\n", path);
        return ITS_EIO;
    }
    t0 = now_s();
    r = its_dict_new(buf, n, ITS_DICT_RAW, max_level, d);
    *prep_s = now_s() - t0;
    free(buf);
    if (r)
        fprintf(stderr, "its_bench_tool: dictionary %s: %s\n", path, its_error_name(r));
    return r;
}

/* One frame per block of in[0..n) into out; fsize[k] = frame k's bytes.  Returns total or < 0. */
static int64_t encode_all(its_enc *e, const uint8_t *in, size_t n, size_t block,
                          const its_dict *d, int level, uint8_t *out, size_t *fsize)
{
    size_t p = 0, at = 0, k = 0;

    do {
        size_t len = n - at < block ? n - at : block;
        int64_t r = its_enc_block(e, in + at, len, d, level, out + p, its_enc_bound(len));

        if (r < 0)
            return r;
        fsize[k++] = (size_t)r;
        p += (size_t)r;
        at += len;
    } while (at < n);
    return (int64_t)p;
}

static int write_shard(const char *path, const its_dict *d, size_t block, size_t n,
                       const uint8_t *frames, const size_t *fsize, size_t nb)
{
    its_wshard *w = NULL;
    size_t at = 0, fp = 0;
    int r;

    unlink(path);
    if ((r = its_shard_create(path, ITS_SEP_NONE, d, (uint32_t)block, &w)) != 0)
        return r;
    for (size_t k = 0; k < nb; k++) {
        size_t len = n - at < block ? n - at : block;

        if ((r = its_shard_append(w, frames + fp, fsize[k], (uint32_t)len, 0, ITS_SYNC_NONE,
                                  NULL)) != 0) {
            its_shard_abandon(w);
            return r;
        }
        fp += fsize[k];
        at += len;
    }
    return its_shard_seal(w);
}

/* Open the shard, check every block against in, then time sequential and random decodes. */
static int read_shard(const char *path, its_dict *d, const uint8_t *in, size_t n, size_t block,
                      double *dec_mbps, double *rand_ms, double *open_ms)
{
    its_shard *s = NULL;
    its_shard_meta m;
    its_zstd_ctx *dctx = its_zstd_ctx_new();
    uint8_t *out = malloc(block ? block : 1);
    char err[160] = "";
    double t0 = now_s(), best = 1e30;
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    int r = (!dctx || !out) ? ITS_ENOMEM : its_shard_open(path, &d, d ? 1 : 0, &s, err, sizeof(err));

    *open_ms = (now_s() - t0) * 1e3;
    if (r) {
        fprintf(stderr, "its_bench_tool: open %s: %s %s\n", path, its_error_name(r), err);
        goto out;
    }
    its_shard_info(s, &m);
    for (uint32_t i = 0, at = 0; i < m.n_blocks && r == 0; i++) {
        its_block_ref b;

        if ((r = its_shard_block(s, i, &b)) == 0 &&
            (r = its_shard_decode(s, dctx, i, out, block)) == 0 &&
            (at + b.usize > n || memcmp(out, in + at, b.usize) != 0)) {
            fprintf(stderr, "its_bench_tool: block %u differs from the input\n", i);
            r = ITS_EFRAME;
        }
        at += b.usize;
    }
    for (int p = 0; p < DEC_PASSES && r == 0; p++) {
        double t = now_s();

        for (uint32_t i = 0; i < m.n_blocks && r == 0; i++)
            r = its_shard_decode(s, dctx, i, out, block);
        if (now_s() - t < best)
            best = now_s() - t;
    }
    *dec_mbps = mbps(n, best);
    t0 = now_s();
    for (int k = 0; k < RAND_PICKS && r == 0 && m.n_blocks; k++)
        r = its_shard_decode(s, dctx, (uint32_t)(its_test_rand(&seed) % m.n_blocks), out, block);
    *rand_ms = (now_s() - t0) * 1e3 / RAND_PICKS;
    if (r)
        fprintf(stderr, "its_bench_tool: decode %s: %s\n", path, its_error_name(r));
out:
    its_shard_close(s);
    its_zstd_ctx_free(dctx);
    free(out);
    return r;
}

static int cmd_ours(char **argv)
{
    int level = atoi(argv[2]), reps = atoi(argv[6]), r = 1;
    size_t n = 0, block = (size_t)strtoull(argv[4], NULL, 10);
    uint8_t *in = its_test_read(argv[3], &n), *frames = NULL, sha[32];
    size_t nb = n ? (n + block - 1) / block : 1, *fsize = NULL;
    its_dict *d = NULL;
    its_enc *e = NULL;
    double prep = 0, best = 1e30, dec = 0, rnd = 0, opn = 0;
    int64_t len = -1;
    char hex[65];
    struct stat st;

    if (!in || block == 0 || block > ITS_BLOCK_MAX || level < 0 || level > 2 || reps < 1) {
        fprintf(stderr, "its_bench_tool ours: bad input or arguments\n");
        goto out;
    }
    if (load_dict(argv[5], level, &d, &prep))
        goto out;
    frames = malloc(its_enc_bound(block) * nb);
    fsize = malloc(nb * sizeof(*fsize));
    if (!frames || !fsize || !(e = its_enc_new(level, block)))
        goto out;
    for (int k = 0; k < reps; k++) {
        double t = now_s();

        len = encode_all(e, in, n, block, d, level, frames, fsize);
        if (len < 0) {
            fprintf(stderr, "its_bench_tool: encode: %s\n", its_error_name((int)len));
            goto out;
        }
        if (now_s() - t < best)
            best = now_s() - t;
    }
    if (its_test_write(argv[8], frames, (size_t)len) ||
        (r = write_shard(argv[7], d, block, n, frames, fsize, nb)) != 0 || stat(argv[7], &st)) {
        fprintf(stderr, "its_bench_tool: writing %s: %s\n", argv[7], its_error_name(r));
        r = 1;
        goto out;
    }
    if (read_shard(argv[7], d, in, n, block, &dec, &rnd, &opn)) {
        r = 1;
        goto out;
    }
    its_sha256(frames, (size_t)len, sha);
    its_test_hex(sha, 8, hex);
    printf("%zu\t%lld\t%lld\t%.2f\t%.1f\t%.1f\t%.3f\t%.3f\t%ld\t%s\n", n, (long long)len,
           (long long)st.st_size, mbps(n, best), prep * 1e3, dec, rnd, opn, self_rss_kib(), hex);
    r = 0;
out:
    free(in);
    free(frames);
    free(fsize);
    its_enc_free(e);
    its_dict_free(d);
    return r;
}

static int cmd_dec(char **argv)
{
    size_t len = 0, raw_len = 0, nf = 0, cap = 0, total = 0;
    uint8_t *z = its_test_read(argv[2], &len), *raw = its_test_read(argv[4], &raw_len), *out = NULL;
    int passes = atoi(argv[5]), r = 1;
    its_dict *d = NULL;
    its_zstd_ctx *ctx = its_zstd_ctx_new();
    double prep = 0, best = 1e30;

    if (!z || !raw || !ctx || passes < 1 || load_dict(argv[3], -1, &d, &prep))
        goto out;
    for (size_t pos = 0; pos < len; nf++) {   /* the largest content size, and the frame count */
        its_zstd_frame_info info;
        size_t fb = 0;

        if (its_zstd_frame_header(z + pos, len - pos, &info) || info.skippable ||
            info.content_size == ITS_ZSTD_UNKNOWN_SIZE || its_zstd_frame_bytes(z + pos, len - pos, &fb)) {
            fprintf(stderr, "its_bench_tool dec: bad frame at %zu\n", pos);
            goto out;
        }
        if (info.content_size > cap)
            cap = (size_t)info.content_size;
        pos += fb;
    }
    if (!(out = malloc(cap ? cap : 1)))
        goto out;
    for (int p = -1; p < passes; p++) {   /* pass -1 checks the output against RAW */
        double t = now_s();

        total = 0;
        for (size_t pos = 0; pos < len;) {
            size_t fb = 0, got = 0;

            if (its_zstd_frame_bytes(z + pos, len - pos, &fb) ||
                its_zstd_decompress(ctx, out, cap, z + pos, fb, d ? d->zd : NULL, &got) ||
                (p < 0 && (total + got > raw_len || memcmp(out, raw + total, got) != 0))) {
                fprintf(stderr, "its_bench_tool dec: frame at %zu fails or differs\n", pos);
                goto out;
            }
            total += got;
            pos += fb;
        }
        if (p < 0 && total != raw_len) {
            fprintf(stderr, "its_bench_tool dec: %zu bytes decoded, RAW has %zu\n", total, raw_len);
            goto out;
        }
        if (p >= 0 && now_s() - t < best)
            best = now_s() - t;
    }
    printf("%zu\t%zu\t%.1f\n", nf, len, mbps(total, best));
    r = 0;
out:
    free(z);
    free(raw);
    free(out);
    its_dict_free(d);
    its_zstd_ctx_free(ctx);
    return r;
}

/* Spawn CMD (argv[0] looked up in PATH) at most WALL_MAX times; only the pid just spawned is waited. */
static int cmd_wall(int argc, char **argv)
{
    int n = atoi(argv[2]);
    const char *dst = strcmp(argv[3], "-") ? argv[3] : "/dev/null";
    double best = 1e30;
    long rss = 0;

    if (n < 1 || n > WALL_MAX || argc < 5) {
        fprintf(stderr, "its_bench_tool wall: N must be 1-%d\n", WALL_MAX);
        return 2;
    }
    for (int k = 0; k < n; k++) {
        posix_spawn_file_actions_t fa;
        struct rusage u;
        pid_t pid = -1;
        int st = 0, rc;
        double t = now_s();

        if (posix_spawn_file_actions_init(&fa))
            return 1;
        posix_spawn_file_actions_addopen(&fa, 1, dst, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        rc = posix_spawnp(&pid, argv[4], &fa, NULL, argv + 4, environ);
        posix_spawn_file_actions_destroy(&fa);
        if (rc != 0 || pid <= 0) {
            fprintf(stderr, "its_bench_tool wall: cannot start %s\n", argv[4]);
            return 1;
        }
        if (wait4(pid, &st, 0, &u) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
            fprintf(stderr, "its_bench_tool wall: %s failed\n", argv[4]);
            return 1;
        }
        if (now_s() - t < best)
            best = now_s() - t;
        if (rss_kib(&u) > rss)
            rss = rss_kib(&u);
    }
    printf("%.4f\t%ld\n", best, rss);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 9 && !strcmp(argv[1], "ours"))
        return cmd_ours(argv);
    if (argc == 6 && !strcmp(argv[1], "dec"))
        return cmd_dec(argv);
    if (argc >= 5 && !strcmp(argv[1], "wall"))
        return cmd_wall(argc, argv);
    fprintf(stderr, "usage: its_bench_tool ours LEVEL IN BLOCK DICT|- REPS SHARD FRAMES | "
                    "dec FRAMES DICT|- RAW N | wall N OUT|- CMD ARG...\n");
    return 2;
}
