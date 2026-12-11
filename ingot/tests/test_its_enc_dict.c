/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_enc_dict.c
 * @brief  IngotTS dictionaries in the encoder (R5, D1), no CLI needed: level-1 frames that copy
 *         from 1, 4 and 8 MiB raw dictionaries and a formatted one decode and shrink; the suffix
 *         array matches its definition; matches reach
 *         the dictionary's far end and run off its end into the frame; the prepared index fits
 *         5 x D + 4 MiB and is the same for levels 1 and 2; 8 threads share one dictionary; shards
 *         with missing, wrong and wrong-kind dictionaries and bare blocks with the wrong one fail
 *         with their own errors; a decode-only dictionary is refused at level 1.
 *
 *   test_its_enc_dict [DATA_DIR [WORK_DIR]]   (DATA_DIR holds its_golden_zstd.dict)
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/ingotts/its_enc_internal.h"
#include "its_enc_test_util.h"
#include "its_test_util.h"

#define MIB   (1u << 20)
#define BLOCK MIB

static const char *data_dir = "tests/data", *work_dir = "build/its2_work";

static void random_bytes(uint8_t *p, size_t n, uint64_t seed)
{
    for (size_t i = 0; i < n; i++)
        p[i] = (uint8_t)(syn_rand(&seed) >> 13);
}

static int64_t encode(its_enc *e, const uint8_t *src, size_t n, const its_dict *d, uint8_t *dst)
{
    return its_enc_block(e, src, n, d, ITS_LEVEL_FAST, dst, its_enc_bound(n));
}

/* R5 sizes and D1: 1, 4, 8 MiB raw dictionaries compress what copies them, round trip, and their
 * index fits; levels 1 and 2 prepare the same index; level <= 0 prepares none. */
static void test_raw_sizes(void)
{
    static const size_t sizes[] = {1 * MIB, 4 * MIB, 8 * MIB};
    uint8_t *dict = malloc(8 * MIB), *src = malloc(BLOCK), *dst = malloc(its_enc_bound(BLOCK));
    uint8_t *back = malloc(BLOCK);
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, BLOCK);
    its_zstd_ctx *z = its_zstd_ctx_new();

    for (size_t k = 0; k < 3; k++) {
        size_t dlen = sizes[k];
        its_dict *d = NULL, *d2 = NULL, *d0 = NULL;

        random_bytes(dict, dlen, 100 + k);
        syn_dict_block(src, BLOCK, dict, dlen, 200 + k);
        CHECK(its_dict_new(dict, dlen, ITS_DICT_RAW, ITS_LEVEL_FAST, &d) == 0 &&
                  its_dict_new(dict, dlen, ITS_DICT_RAW, ITS_LEVEL_HIGH, &d2) == 0 &&
                  its_dict_new(dict, dlen, ITS_DICT_RAW, ITS_LEVEL_RAW, &d0) == 0,
              "%zu MiB: dictionaries", dlen / MIB);
        if (!d || !d2 || !d0)
            continue;
        size_t bytes = itse_dindex_bytes(d->index) + d->zd->content_len;

        CHECK(bytes <= 5 * dlen + 4 * MIB, "%zu MiB: index + content %zu > 5 D + 4 MiB", dlen / MIB,
              bytes);
        CHECK(!d0->index && d2->index &&
                  !memcmp(d2->index->sa, d->index->sa, dlen * sizeof(uint32_t)) &&
                  !memcmp(d2->index->bucket, d->index->bucket, 65537 * sizeof(uint32_t)),
              "%zu MiB: level 2 index differs from level 1, or level 0 has one", dlen / MIB);
        int64_t with = encode(e, src, BLOCK, d, dst);
        int r = with > 0 ? its_block_decode(z, dst, (size_t)with, d, back, BLOCK) : (int)with;

        CHECK(r == 0 && !memcmp(back, src, BLOCK), "%zu MiB: decode %s", dlen / MIB,
              its_error_name(r));
        int64_t with2 = encode(e, src, BLOCK, d2, back);

        CHECK(with2 == with && !memcmp(back, dst, (size_t)with), "%zu MiB: level-2 dictionary "
              "gives other bytes", dlen / MIB);
        int64_t without = encode(e, src, BLOCK, NULL, dst);

        CHECK(with > 0 && without > 0 && with * 10 < without * 6,
              "%zu MiB: %lld bytes with the dictionary, %lld without", dlen / MIB, (long long)with,
              (long long)without);
        its_dict_free(d);
        its_dict_free(d2);
        its_dict_free(d0);
    }
    its_enc_free(e);
    its_zstd_ctx_free(z);
    free(dict);
    free(src);
    free(dst);
    free(back);
}

/* Suffix order of t[0..n) checked byte by byte: a permutation, each suffix below the next. */
static int sa_valid(const uint8_t *t, const uint32_t *sa, uint32_t n)
{
    uint8_t *seen = calloc(n ? n : 1, 1);
    int ok = seen != NULL;

    for (uint32_t i = 0; ok && i < n; i++) {
        ok = sa[i] < n && !seen[sa[i]];
        if (ok)
            seen[sa[i]] = 1;
    }
    for (uint32_t i = 0; ok && i + 1 < n; i++) {
        uint32_t a = sa[i], b = sa[i + 1], la = n - a, lb = n - b, l = la < lb ? la : lb;
        int c = memcmp(t + a, t + b, l);

        ok = c < 0 || (c == 0 && la < lb);
    }
    free(seen);
    return ok;
}

/* SA-IS against the definition: small alphabets, runs, periods, text, every length 1-300. */
static void test_suffix_array(void)
{
    size_t cap = 200000;
    uint8_t *t = malloc(cap);
    uint32_t *sa = malloc(cap * sizeof(*sa));
    uint64_t s = 5;

    for (int kind = 0; kind < 7; kind++) {
        size_t n = kind == 6 ? cap : 50000;

        for (size_t i = 0; i < n; i++) {
            uint64_t r = syn_rand(&s);

            t[i] = kind == 0 ? (uint8_t)(r >> 20)              /* random bytes */
                 : kind == 1 ? (uint8_t)(r >> 20 & 1)         /* two symbols */
                 : kind == 2 ? 'a'                            /* one run */
                 : kind == 3 ? (uint8_t)("abcab"[i % 5])      /* period 5 */
                 : kind == 4 ? (uint8_t)(i % 251 == 0 ? 'x' : 'a')
                 : kind == 5 ? (uint8_t)(255 - (i & 255))     /* falling bytes */
                             : 0;
        }
        if (kind == 6)
            its_test_docs(t, n, 9, 256);
        CHECK(itse_suffix_array(t, sa, (uint32_t)n) == 0 && sa_valid(t, sa, (uint32_t)n),
              "suffix array kind %d", kind);
    }
    for (uint32_t n = 1; n <= 300; n++) {
        for (uint32_t i = 0; i < n; i++)
            t[i] = (uint8_t)(syn_rand(&s) % 3);
        CHECK(itse_suffix_array(t, sa, n) == 0 && sa_valid(t, sa, n), "suffix array n %u", n);
    }
    free(t);
    free(sa);
}

/* A key whose first two bytes are the content's last byte and 0 meets the one-byte suffix in that
 * bucket (under ASan: no read past it); the block still round trips and finds the real match. */
static void test_last_byte_bucket(void)
{
    uint8_t dict[64], src[64], dst[256], back[64];
    itse_match out[8];
    its_dict *d = NULL;
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, sizeof(src));
    its_zstd_ctx *z = its_zstd_ctx_new();

    for (size_t i = 0; i < sizeof(dict); i++)
        dict[i] = (uint8_t)(i * 7 + 1);
    dict[sizeof(dict) - 1] = 'Q';
    for (size_t i = 0; i < sizeof(src); i++)
        src[i] = i < 2 ? (uint8_t)"Q"[i] : dict[i % 40];   /* 'Q', 0, then content */
    CHECK(its_dict_new(dict, sizeof(dict), ITS_DICT_RAW, ITS_LEVEL_FAST, &d) == 0 && e, "setup");
    if (d && e) {
        size_t n = itse_dict_matches(d->index, src, 0, sizeof(src), 0, 4, out, 8);
        int64_t l = encode(e, src, sizeof(src), d, dst);

        CHECK(n == 1 && out[0].len == 1 && out[0].off == 1, "last-byte match: n %zu", n);
        CHECK(l > 0 && its_block_decode(z, dst, (size_t)l, d, back, sizeof(src)) == 0 &&
                  !memcmp(back, src, sizeof(src)),
              "last-byte bucket: round trip");
    }
    its_dict_free(d);
    its_enc_free(e);
    its_zstd_ctx_free(z);
}

/* White box: the first sequences are the match off the content's end (offset 100, 300 bytes) and
 * the one from the content's first byte (offset 300 + D); see syn_dict_block. */
static void test_far_and_spanning(void)
{
    size_t dlen = 8 * MIB, n = ITS_FORMAT_BLOCK;
    uint8_t *dict = malloc(dlen), *src = malloc(n);
    its_seq *seq = malloc(ITSE_SEQ_MAX * sizeof(*seq));
    itse_fast *f = itse_fast_new(n);
    its_dict *d = NULL;
    const uint32_t rep[3] = {1, 4, 8};

    random_bytes(dict, dlen, 7);
    syn_dict_block(src, n, dict, dlen, 8);
    CHECK(its_dict_new(dict, dlen, ITS_DICT_RAW, ITS_LEVEL_FAST, &d) == 0 && f, "setup");
    if (d && f) {
        itse_fast_frame(f, n);
        size_t ns = itse_fast_parse(f, src, n, 0, n, rep, d->index, seq);

        CHECK(ns >= 2 && seq[0].lit_len == 0 && seq[0].offset == 100 && seq[0].match_len == 300,
              "spanning match: ll %u off %u len %u", seq[0].lit_len, seq[0].offset,
              seq[0].match_len);
        CHECK(ns >= 2 && seq[1].lit_len == 0 && seq[1].offset == 300 + dlen &&
                  seq[1].match_len >= 300,
              "farthest match: ll %u off %u len %u", seq[1].lit_len, seq[1].offset,
              seq[1].match_len);
    }
    its_dict_free(d);
    itse_fast_free(f);
    free(dict);
    free(src);
    free(seq);
}

/* A formatted dictionary's content is searched too: text copied from it shrinks. */
static void test_formatted(void)
{
    char path[512];
    size_t len = 0, n = 200000;
    uint8_t *buf, *src = malloc(n), *dst = malloc(its_enc_bound(n)), *back = malloc(n);
    its_dict *d = NULL;
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, n);
    its_zstd_ctx *z = its_zstd_ctx_new();

    snprintf(path, sizeof(path), "%s/its_golden_zstd.dict", data_dir);
    buf = its_test_read(path, &len);
    CHECK(buf && its_dict_new(buf, len, ITS_DICT_ZSTD, ITS_LEVEL_FAST, &d) == 0, "dictionary");
    if (d) {
        size_t cl = d->zd->content_len;

        random_bytes(src, n, 3);
        for (size_t at = 0; at + cl <= n; at += 2 * cl)   /* the content, then random, ... */
            memcpy(src + at, d->zd->content, cl);
        int64_t with = encode(e, src, n, d, dst);
        int r = with > 0 ? its_block_decode(z, dst, (size_t)with, d, back, n) : (int)with;

        CHECK(r == 0 && !memcmp(back, src, n), "formatted: decode %s", its_error_name(r));
        CHECK(with > 0 && (size_t)with < n * 6 / 10, "formatted: %lld of %zu bytes",
              (long long)with, n);
    }
    its_dict_free(d);
    its_enc_free(e);
    its_zstd_ctx_free(z);
    free(buf);
    free(src);
    free(dst);
    free(back);
}

typedef struct {
    const uint8_t  *src;
    const its_dict *dict;
    size_t          first, step, nb;
    uint8_t        *out;      /* frame k at out + k * its_enc_bound(BLOCK) */
    int64_t        *len;
} job_t;

static void *encode_blocks(void *arg)
{
    job_t *j = arg;
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, BLOCK);
    size_t cap = its_enc_bound(BLOCK);

    for (size_t k = j->first; k < j->nb; k += j->step)
        j->len[k] = encode(e, j->src + k * BLOCK, BLOCK, j->dict, j->out + k * cap);
    its_enc_free(e);
    return NULL;
}

/* 8 threads, one context each, one shared 4 MiB dictionary: the bytes of 1 thread. */
static void test_threads(void)
{
    enum { NB = 16 };
    size_t dlen = 4 * MIB, cap = its_enc_bound(BLOCK);
    uint8_t *dict = malloc(dlen), *src = malloc(NB * BLOCK), *one = malloc(NB * cap);
    uint8_t *many = malloc(NB * cap);
    int64_t len1[NB], len8[NB];
    its_dict *d = NULL;
    pthread_t th[8];
    job_t jobs[8];

    random_bytes(dict, dlen, 41);
    for (size_t k = 0; k < NB; k++)
        syn_dict_block(src + k * BLOCK, BLOCK, dict, dlen, 50 + k);
    CHECK(its_dict_new(dict, dlen, ITS_DICT_RAW, ITS_LEVEL_FAST, &d) == 0, "dictionary");
    job_t j1 = {src, d, 0, 1, NB, one, len1};

    encode_blocks(&j1);
    for (int t = 0; t < 8; t++) {
        jobs[t] = (job_t){src, d, (size_t)t, 8, NB, many, len8};
        pthread_create(&th[t], NULL, encode_blocks, &jobs[t]);
    }
    for (int t = 0; t < 8; t++)
        pthread_join(th[t], NULL);
    for (size_t k = 0; k < NB; k++)
        CHECK(len1[k] > 0 && len1[k] == len8[k] &&
                  !memcmp(one + k * cap, many + k * cap, (size_t)len1[k]),
              "block %zu: 8 threads differ from 1", k);
    its_dict_free(d);
    free(dict);
    free(src);
    free(one);
    free(many);
}

/* A level-1 shard of three syn_dict_blocks with d, sealed or left open.  @return 0 or an ITS_E* */
static int write_shard(const char *path, const its_dict *d, const uint8_t *dict, size_t dlen,
                       int seal)
{
    uint8_t *src = malloc(BLOCK);
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, BLOCK);
    its_wshard *w = NULL;
    int rc = 0;

    remove(path);   /* its_shard_create never replaces a file */
    rc = src && e ? its_shard_create(path, ITS_SEP_NONE, d, BLOCK, &w) : ITS_ENOMEM;

    for (uint64_t k = 0; rc == 0 && k < 3; k++) {
        syn_dict_block(src, BLOCK, dict, dlen, 60 + k);
        rc = its_shard_add(w, e, src, BLOCK, ITS_LEVEL_FAST, ITS_SYNC_NONE, NULL, NULL);
    }
    if (w)
        rc = rc || !seal ? (its_shard_abandon(w), rc) : its_shard_seal(w);
    its_enc_free(e);
    free(src);
    return rc;
}

static int open_with(const char *path, its_dict *const *dicts, int n)
{
    its_shard *s = NULL;
    int rc = its_shard_open(path, dicts, n, &s, NULL, 0);

    its_shard_close(s);
    return rc;
}

/* The shard at path with header and footer claiming kind 1 (ID 99) for its raw dictionary, written
 * to out: same sha256, other kind (its_dict_new refuses the one real case, a magic-prefixed raw
 * file).  @return 0 or -1 */
static int claim_formatted(const char *path, const char *out)
{
    size_t n = 0;
    uint8_t *m = its_test_read(path, &n);
    int rc = -1;

    if (m && n > ITS_V2_HEADER_BYTES + ITS_V2_FOOTER_BYTES) {
        its_put32(m + 28, ITS_DICT_ZSTD);
        its_put32(m + 32, 99);
        its_put32(m + 76, its_check32(m, 76));
        its_put32(m + n - 60, ITS_DICT_ZSTD);
        its_put32(m + n - 56, 99);
        its_put32(m + n - 4, its_check32(m + n - 96, 92));
        rc = its_test_write(out, m, n);
    }
    free(m);
    return rc;
}

/* R5 errors on dictionary-searched level-1 frames. */
static void test_errors(void)
{
    char raw_path[1024], fmt_path[1024], open_path[1024], kind_path[1024], dpath[512];
    size_t dlen = MIB, flen = 0;
    uint8_t *dict = malloc(dlen), *other = malloc(dlen), *fbuf, *src = malloc(BLOCK);
    uint8_t *dst = malloc(its_enc_bound(BLOCK)), *back = malloc(BLOCK);
    its_dict *a = NULL, *b = NULL, *fmt = NULL, *dec_only = NULL, *magic = NULL;
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, BLOCK);
    its_zstd_ctx *z = its_zstd_ctx_new();

    snprintf(dpath, sizeof(dpath), "%s/its_golden_zstd.dict", data_dir);
    snprintf(raw_path, sizeof(raw_path), "%s/dict_raw.its", work_dir);
    snprintf(fmt_path, sizeof(fmt_path), "%s/dict_fmt.its", work_dir);
    snprintf(open_path, sizeof(open_path), "%s/dict_open.its", work_dir);
    snprintf(kind_path, sizeof(kind_path), "%s/dict_kind.its", work_dir);
    fbuf = its_test_read(dpath, &flen);
    random_bytes(dict, dlen, 70);
    random_bytes(other, dlen, 71);
    CHECK(fbuf && its_dict_new(dict, dlen, ITS_DICT_RAW, 1, &a) == 0 &&
              its_dict_new(other, dlen, ITS_DICT_RAW, 1, &b) == 0 &&
              its_dict_new(fbuf, flen, ITS_DICT_ZSTD, 1, &fmt) == 0 &&
              its_dict_new(dict, dlen, ITS_DICT_RAW, -1, &dec_only) == 0,
          "dictionaries");
    if (!a || !b || !fmt || !dec_only)
        goto out;
    its_put32(other, ITS_ZSTD_DICT_MAGIC);
    CHECK(its_dict_new(other, dlen, ITS_DICT_RAW, 1, &magic) == ITS_EDICT_MAGIC && !magic,
          "magic-prefixed raw dictionary");
    CHECK(write_shard(raw_path, a, dict, dlen, 1) == 0 &&
              write_shard(fmt_path, fmt, dict, dlen, 1) == 0 &&
              write_shard(open_path, a, dict, dlen, 0) == 0,
          "write shards");
    CHECK(open_with(raw_path, &a, 1) == 0 && open_with(fmt_path, &fmt, 1) == 0,
          "right dictionaries");
    CHECK(open_with(raw_path, NULL, 0) == ITS_EDICT_MISSING, "raw shard, no dictionary");
    CHECK(open_with(raw_path, &b, 1) == ITS_EDICT_MISSING, "raw shard, another dictionary");
    CHECK(claim_formatted(raw_path, kind_path) == 0 &&
              open_with(kind_path, &a, 1) == ITS_EDICT_KIND,
          "raw shard claiming kind 1, same sha256");
    its_wshard *w = NULL;
    its_recovery rep;

    CHECK(its_shard_reopen(open_path, b, &w, &rep) == ITS_EDICT_WRONG && !w,
          "reopen, wrong dictionary");
    CHECK(its_shard_reopen(open_path, a, &w, &rep) == 0 && rep.blocks == 3 &&
              rep.bytes_dropped == 0,
          "reopen, right dictionary: every level-1 frame verifies");
    if (w)
        CHECK(its_shard_seal(w) == 0 && open_with(open_path, &a, 1) == 0, "seal after reopen");
    /* bare blocks: the content checksum or an offset check catches the wrong dictionary */
    syn_dict_block(src, BLOCK, dict, dlen, 80);
    int64_t l = encode(e, src, BLOCK, a, dst);
    int rb = its_block_decode(z, dst, (size_t)l, b, back, BLOCK);
    int rn = its_block_decode(z, dst, (size_t)l, NULL, back, BLOCK);

    CHECK(l > 0 && (rb == ITS_ZSTD_ECHECKSUM || rb == ITS_ZSTD_EOFFSET), "wrong raw dictionary: %s",
          its_error_name(rb));
    CHECK(rn == ITS_ZSTD_EOFFSET, "no dictionary: %s", its_error_name(rn));
    CHECK(encode(e, src, BLOCK, dec_only, dst) == ITS_ELEVEL, "decode-only dictionary at level 1");
    CHECK(its_enc_block(e, src, BLOCK, dec_only, ITS_LEVEL_RAW, dst, its_enc_bound(BLOCK)) > 0,
          "decode-only dictionary at level 0");
out:
    its_dict_free(a);
    its_dict_free(b);
    its_dict_free(fmt);
    its_dict_free(dec_only);
    its_enc_free(e);
    its_zstd_ctx_free(z);
    free(dict);
    free(other);
    free(fbuf);
    free(src);
    free(dst);
    free(back);
}

int main(int argc, char **argv)
{
    if (argc > 1)
        data_dir = argv[1];
    if (argc > 2)
        work_dir = argv[2];
    test_suffix_array();
    test_last_byte_bucket();
    test_raw_sizes();
    test_far_and_spanning();
    test_formatted();
    test_threads();
    test_errors();
    printf("test_its_enc_dict: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
