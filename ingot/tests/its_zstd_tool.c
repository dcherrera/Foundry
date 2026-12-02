/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_zstd_tool.c
 * @brief  Test driver for the IngotTS Zstandard decoder: decode a .zst file, or time decoding.
 *
 *   its_zstd_tool d IN OUT [DICT]       decode IN to OUT (exit 1 with the error name on failure)
 *   its_zstd_tool bench IN [DICT] [N]   decode in memory N times (default 10); best MB/s of output
 *   its_zstd_tool gen KIND SIZE SEED OUT  deterministic test data: random, zeros, ints (small
 *                                        little-endian deltas), runs (short random runs), tokens
 *                                        (3-byte tokens from a set of 256: many short sequences)
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/ingotts/its_zstd.h"

static uint8_t *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf = NULL;
    long n;

    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0) {
        buf = malloc((size_t)n + 1);
        if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) {
            free(buf);
            buf = NULL;
        }
        *len = (size_t)n;
    }
    fclose(f);
    return buf;
}

/* Sum of the frames' content sizes, or 0 when any frame omits it. */
static size_t content_total(const uint8_t *src, size_t len)
{
    size_t pos = 0, total = 0, n;
    its_zstd_frame_info info;

    while (pos < len) {
        if (its_zstd_frame_header(src + pos, len - pos, &info) ||
            its_zstd_frame_bytes(src + pos, len - pos, &n))
            return 0;
        if (!info.skippable) {
            if (info.content_size == ITS_ZSTD_UNKNOWN_SIZE)
                return 0;
            total += (size_t)info.content_size;
        }
        pos += n;
    }
    return total;
}

/* Decode src, growing the output buffer while it is too small.  NULL + *err on failure. */
static uint8_t *decode_all(its_zstd_ctx *ctx, const uint8_t *src, size_t len,
                           const its_zstd_dict *dict, size_t *out_len, int *err)
{
    size_t cap = content_total(src, len), known = cap != 0;

    if (!cap)
        cap = len * 4 + (1u << 20);
    for (;;) {
        uint8_t *dst = malloc(cap ? cap : 1);

        if (!dst) {
            *err = ITS_ZSTD_ENOMEM;
            return NULL;
        }
        *err = its_zstd_decompress(ctx, dst, cap, src, len, dict, out_len);
        if (*err == 0)
            return dst;
        free(dst);
        if (*err != ITS_ZSTD_EDST || known || cap > ((size_t)1 << 40))
            return NULL;
        cap *= 2;
    }
}

static its_zstd_dict *load_dict(const char *path)
{
    size_t n;
    uint8_t *buf = read_file(path, &n);
    its_zstd_dict *d = NULL;
    int r;

    if (!buf) {
        fprintf(stderr, "its_zstd_tool: cannot read %s\n", path);
        exit(2);
    }
    if ((r = its_zstd_dict_new(buf, n, &d))) {
        fprintf(stderr, "its_zstd_tool: %s: %s\n", path, its_zstd_error_name(r));
        exit(2);
    }
    free(buf);
    return d;
}

static double now_sec(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int bench(its_zstd_ctx *ctx, const uint8_t *src, size_t len, const its_zstd_dict *dict,
                 int runs)
{
    size_t out_len;
    int err;
    uint8_t *dst = decode_all(ctx, src, len, dict, &out_len, &err);
    double best = 1e30;

    if (!dst) {
        fprintf(stderr, "its_zstd_tool: %s\n", its_zstd_error_name(err));
        return 1;
    }
    for (int i = 0; i < runs; i++) {
        size_t got;
        double t0 = now_sec();

        if ((err = its_zstd_decompress(ctx, dst, out_len, src, len, dict, &got))) {
            fprintf(stderr, "its_zstd_tool: %s\n", its_zstd_error_name(err));
            return 1;
        }
        double dt = now_sec() - t0;

        if (dt < best)
            best = dt;
    }
    printf("%zu -> %zu bytes, best of %d: %.1f MB/s\n", len, out_len, runs,
           (double)out_len / best / 1e6);
    free(dst);
    return 0;
}

/* Deterministic test data for the round-trip corpus (xorshift64*). */
static int gen(const char *kind, size_t n, uint64_t seed, const char *path)
{
    uint8_t *buf = malloc(n ? n : 1);
    uint64_t x = seed * 2654435761u + 1, acc = 0;
    FILE *f;

    if (!buf)
        return 2;
    for (size_t i = 0; i < n; i++) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        uint64_t r = x * 0x2545F4914F6CDD1DULL;

        if (!strcmp(kind, "random"))
            buf[i] = (uint8_t)(r >> 56);
        else if (!strcmp(kind, "zeros"))
            buf[i] = 0;
        else if (!strcmp(kind, "tokens"))      /* 3-byte tokens from a set of 256: tiny matches */
            buf[i] = (uint8_t)(((i % 3 == 0 ? (acc = r >> 56) : acc) * 2654435761u >> (8 * (i % 3))) ^ (i % 3));
        else if (!strcmp(kind, "ints"))
            buf[i] = (i & 3) == 0 ? (uint8_t)(acc += (r >> 61)) : (i & 3) == 1 ? (uint8_t)(acc >> 8) : 0;
        else
            buf[i] = (uint8_t)((i / (1 + (r >> 62) * 7)) % 5 == 0 ? r >> 56 : 'a' + (i / 13) % 3);
    }
    f = fopen(path, "wb");
    if (!f || fwrite(buf, 1, n, f) != n || fclose(f))
        return 2;
    free(buf);
    return 0;
}

int main(int argc, char **argv)
{
    its_zstd_ctx *ctx = its_zstd_ctx_new();
    its_zstd_dict *dict = NULL;
    size_t len, out_len;
    uint8_t *src;
    int err, rc = 0;

    if (argc == 6 && !strcmp(argv[1], "gen"))
        return gen(argv[2], (size_t)strtoull(argv[3], NULL, 10), strtoull(argv[4], NULL, 10), argv[5]);
    if (argc < 3 || !ctx || (strcmp(argv[1], "d") && strcmp(argv[1], "bench"))) {
        fprintf(stderr, "usage: its_zstd_tool d IN OUT [DICT] | bench IN [DICT] [N] | gen KIND SIZE SEED OUT\n");
        return 2;
    }
    if (!(src = read_file(argv[2], &len))) {
        fprintf(stderr, "its_zstd_tool: cannot read %s\n", argv[2]);
        return 2;
    }
    if (!strcmp(argv[1], "bench")) {
        if (argc > 3 && strcmp(argv[3], "-"))
            dict = load_dict(argv[3]);
        rc = bench(ctx, src, len, dict, argc > 4 ? atoi(argv[4]) : 10);
    } else {
        if (argc < 4)
            return 2;
        if (argc > 4)
            dict = load_dict(argv[4]);
        uint8_t *dst = decode_all(ctx, src, len, dict, &out_len, &err);
        FILE *f;

        if (!dst) {
            fprintf(stderr, "its_zstd_tool: %s: %s\n", argv[2], its_zstd_error_name(err));
            rc = 1;
        } else if (!(f = fopen(argv[3], "wb")) || fwrite(dst, 1, out_len, f) != out_len ||
                   fclose(f)) {
            fprintf(stderr, "its_zstd_tool: cannot write %s\n", argv[3]);
            rc = 2;
        }
        free(dst);
    }
    its_zstd_dict_free(dict);
    its_zstd_ctx_free(ctx);
    free(src);
    return rc;
}
