/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_enc_fast.c
 * @brief  IngotTS level 1 (fast), no CLI needed: frames of generated and edge-case inputs (no
 *         dictionary, raw and formatted dictionaries) decode through its_block_decode (v2 frame
 *         rules and checksum) and fit its_enc_bound; the same bytes from a fresh context, a reused
 *         one, after the position counter wraps and from contexts for other block sizes; 8
 *         threads, one context each, give the same bytes as one thread; argument and level errors.
 *
 *   test_its_enc_fast [DATA_DIR]   (DATA_DIR holds its_golden_zstd.dict; default tests/data)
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

#define BIG (16u << 20)

static uint64_t rng = 99;

/* Input kinds: documents, generated parses' data, random, zeros, period-3 runs. */
static void make_input(uint8_t *p, size_t n, int kind, uint64_t seed)
{
    if (kind == 0) {
        its_test_docs(p, n, seed, 256);
    } else if (kind == 1) {
        its_seq *seq = malloc((n / 3 + n / ITS_FORMAT_BLOCK + 2) * sizeof(*seq));
        itse_parse_block *b = malloc((n / ITS_FORMAT_BLOCK + 2) * sizeof(*b));

        syn_parse(p, n, seed, -1, NULL, 0, seq, b);
        free(seq);
        free(b);
    } else {
        for (size_t i = 0; i < n; i++)
            p[i] = kind == 2 ? (uint8_t)(its_test_rand(&rng) >> 11) : kind == 3 ? 0 : (uint8_t)(i % 3);
    }
}

static int64_t encode(its_enc *e, const uint8_t *src, size_t n, const its_dict *d, uint8_t *dst)
{
    return its_enc_block(e, src, n, d, ITS_LEVEL_FAST, dst, its_enc_bound(n));
}

static void test_roundtrips(const char *data_dir)
{
    static const size_t sizes[] = {0, 1, 4, 5, 6, 100, 131071, 131072, 131073, 1000000, 4194304};
    char path[512];
    size_t fdlen = 0;
    uint8_t *fd, *raw = malloc(1 << 20), *src = malloc(4194304), *dst = malloc(its_enc_bound(4194304));
    uint8_t *back = malloc(4194304);
    its_dict *dicts[3] = {NULL, NULL, NULL};
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, 4194304);
    its_zstd_ctx *d = its_zstd_ctx_new();

    snprintf(path, sizeof(path), "%s/its_golden_zstd.dict", data_dir);
    fd = its_test_read(path, &fdlen);
    its_test_docs(raw, 1 << 20, 11, 256);
    CHECK(e && fd && its_dict_new(raw, 1 << 20, ITS_DICT_RAW, 1, &dicts[1]) == 0 &&
          its_dict_new(fd, fdlen, ITS_DICT_ZSTD, 1, &dicts[2]) == 0, "setup");
    for (int di = 0; di < 3; di++)
        for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++)
            for (int kind = 0; kind < 5; kind++) {
                size_t n = sizes[k];

                make_input(src, n, kind, k * 10 + (size_t)kind);
                int64_t len = encode(e, src, n, dicts[di], dst);
                int r = len > 0 ? its_block_decode(d, dst, (size_t)len, dicts[di], back, n) : (int)len;

                CHECK(len > 0 && (size_t)len <= its_enc_bound(n), "dict %d n %zu kind %d: %lld", di,
                      n, kind, (long long)len);
                CHECK(r == 0 && !memcmp(back, src, n), "dict %d n %zu kind %d: decode %s", di, n,
                      kind, its_error_name(r));
                if (kind == 0 && n >= 1000000)   /* text compresses: matches were found */
                    CHECK(len > 0 && (size_t)len < n / 2, "docs n %zu: %lld bytes", n, (long long)len);
            }
    for (int di = 0; di < 3; di++)
        its_dict_free(dicts[di]);
    its_enc_free(e);
    its_zstd_ctx_free(d);
    free(fd);
    free(raw);
    free(src);
    free(dst);
    free(back);
}

/* a = R | C | Z | C (C 16 bytes, Z 64 KiB of zeros): the first C sits deep in a literal run, where
 * level 1 steps ~3,500 positions at a time, so a fresh context does not hash it; Z's match resets
 * the step, so the second C is searched and finds nothing.  b = zeros | C | Z: there C follows a
 * match and is hashed.  A context that leaked b's positions into a's frame would find C (checked
 * below by forcing such a leak). */
#define STALE_HALF 900000
#define STALE_A    (STALE_HALF + 16 + 65536 + 16)
static void stale_pair(uint8_t *a, uint8_t *b)
{
    uint64_t s = 1234;

    for (size_t i = 0; i < STALE_HALF + 16; i++)
        a[i] = (uint8_t)(its_test_rand(&s) >> 17);
    memset(a + STALE_HALF + 16, 0, 65536);
    memcpy(a + STALE_HALF + 16 + 65536, a + STALE_HALF, 16);
    memset(b, 0, STALE_HALF);
    memcpy(b + STALE_HALF, a + STALE_HALF, 16 + 65536);
}

static void test_context_state(void)
{
    size_t n = 1500000, cap = its_enc_bound(n), len[2];
    uint8_t *in[2] = {malloc(n), malloc(n)}, *fresh_f[2] = {malloc(cap), malloc(cap)}, *f = malloc(cap);
    int64_t fresh_len[2];
    its_enc *reused = its_enc_new(ITS_LEVEL_FAST, n);

    for (int pass = 0; pass < 2; pass++) {
        if (pass) {
            stale_pair(in[0], in[1]);
            len[0] = STALE_A;
            len[1] = STALE_A - 16;
        } else {
            for (int k = 0; k < 2; k++)
                its_test_docs(in[k], len[k] = 1500000, 5 + (uint64_t)k, 256);
        }
        for (int k = 0; k < 2; k++) {
            its_enc *fresh = its_enc_new(ITS_LEVEL_FAST, n);

            fresh_len[k] = encode(fresh, in[k], len[k], NULL, fresh_f[k]);
            its_enc_free(fresh);
        }
        for (int round = 0; round < 4; round++) {
            for (int k = 1; k >= 0; k--) {        /* b first: it leaves entries for a */
                int64_t l = encode(reused, in[k], len[k], NULL, f);

                CHECK(l == fresh_len[k] && !memcmp(f, fresh_f[k], (size_t)l),
                      "pass %d round %d input %d: reused context differs from a fresh one", pass,
                      round, k);
            }
            if (round == 1)                      /* the next frame crosses the counter wrap */
                itse_enc_fast_state(reused)->next = UINT32_MAX - 1000;
        }
    }
    /* The scenario must be sensitive: with b's positions leaked into a's frame, a changes. */
    encode(reused, in[1], len[1], NULL, f);
    itse_enc_fast_state(reused)->next = itse_enc_fast_state(reused)->base;
    int64_t l = encode(reused, in[0], len[0], NULL, f);

    CHECK(l != fresh_len[0] || memcmp(f, fresh_f[0], (size_t)l), "stale scenario finds nothing");
    its_enc_free(reused);
    for (int k = 0; k < 2; k++) {
        free(in[k]);
        free(fresh_f[k]);
    }
    free(f);
}

/* A formatted dictionary whose repeat offsets reach past the frame start: before position rep0,
 * rep0 points into the dictionary content and must be resolved there. */
static void test_far_dictionary_reps(const char *data_dir)
{
    char path[512];
    size_t len = 0, n = 200000;
    uint8_t *buf, *src = malloc(n), *dst = malloc(its_enc_bound(n)), *back = malloc(n);
    its_dict *d = NULL, *probe = NULL;
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, n);
    its_zstd_ctx *z = its_zstd_ctx_new();

    snprintf(path, sizeof(path), "%s/its_golden_zstd.dict", data_dir);
    buf = its_test_read(path, &len);
    CHECK(buf && its_dict_new(buf, len, ITS_DICT_ZSTD, -1, &probe) == 0, "dictionary");
    if (probe) {
        size_t content = probe->zd->content_len, at = len - content - 12;

        its_put32(buf + at, 3000);           /* rep0, rep1, rep2: far, all <= the content */
        its_put32(buf + at + 4, 2000);
        its_put32(buf + at + 8, 1000);
        CHECK(content >= 3000 && its_dict_new(buf, len, ITS_DICT_ZSTD, 1, &d) == 0 &&
              d->zd->entropy.rep[0] == 3000, "patched dictionary");
    }
    its_test_docs(src, n, 21, 256);
    int64_t l = d ? encode(e, src, n, d, dst) : -1;

    CHECK(l > 0 && its_block_decode(z, dst, (size_t)l, d, back, n) == 0 && !memcmp(back, src, n),
          "far dictionary repeat offsets: frame does not decode");
    its_dict_free(d);
    its_dict_free(probe);
    its_enc_free(e);
    its_zstd_ctx_free(z);
    free(buf);
    free(src);
    free(dst);
    free(back);
}

typedef struct {
    const uint8_t *src;
    size_t         n, block, first, step;
    uint8_t       *out;       /* frame k at out + k * its_enc_bound(block) */
    int64_t       *len;
} job_t;

static void *encode_blocks(void *arg)
{
    job_t *j = arg;
    its_enc *e = its_enc_new(ITS_LEVEL_FAST, j->block);
    size_t cap = its_enc_bound(j->block);

    for (size_t k = j->first; k * j->block < j->n; k += j->step) {
        size_t len = j->n - k * j->block < j->block ? j->n - k * j->block : j->block;

        j->len[k] = its_enc_block(e, j->src + k * j->block, len, NULL, ITS_LEVEL_FAST, j->out + k * cap, cap);
    }
    its_enc_free(e);
    return NULL;
}

static void test_threads(void)
{
    size_t n = BIG, block = 1 << 20, nb = n / block, cap = its_enc_bound(block);
    uint8_t *src = malloc(n), *one = malloc(nb * cap), *many = malloc(nb * cap);
    int64_t len1[16], len8[16];
    pthread_t th[8];
    job_t jobs[8];

    make_input(src, n, 1, 77);
    job_t j1 = {src, n, block, 0, 1, one, len1};

    encode_blocks(&j1);
    for (int t = 0; t < 8; t++) {
        jobs[t] = (job_t){src, n, block, (size_t)t, 8, many, len8};
        pthread_create(&th[t], NULL, encode_blocks, &jobs[t]);
    }
    for (int t = 0; t < 8; t++)
        pthread_join(th[t], NULL);
    for (size_t k = 0; k < nb; k++)
        CHECK(len1[k] > 0 && len1[k] == len8[k] && !memcmp(one + k * cap, many + k * cap, (size_t)len1[k]),
              "block %zu: 8 threads differ from 1", k);
    free(src);
    free(one);
    free(many);
}

/* The hash width follows the block, not the context: a 1 MiB block gives the same bytes from a
 * context made for 1 MiB blocks and one made for 4 MiB blocks. */
static void test_context_size(void)
{
    size_t n = 1 << 20, cap = its_enc_bound(n);
    uint8_t *src = malloc(n), *a = malloc(cap), *b = malloc(cap);
    its_enc *small = its_enc_new(ITS_LEVEL_FAST, n), *big = its_enc_new(ITS_LEVEL_FAST, 4 * n);

    make_input(src, n, 0, 31);
    int64_t la = encode(small, src, n, NULL, a), lb = encode(big, src, n, NULL, b);

    CHECK(la > 0 && la == lb && !memcmp(a, b, (size_t)la),
          "1 MiB block: context size changes bytes");
    its_enc_free(small);
    its_enc_free(big);
    free(src);
    free(a);
    free(b);
}

static void test_errors(void)
{
    uint8_t src[64] = {0}, dst[256];
    its_enc *e0 = its_enc_new(ITS_LEVEL_RAW, 1024), *e1 = its_enc_new(ITS_LEVEL_FAST, 32);

    CHECK(its_enc_block(e0, src, 64, NULL, ITS_LEVEL_FAST, dst, sizeof(dst)) == ITS_ELEVEL,
          "level 1 on a level-0 context");
    CHECK(its_enc_block(e1, src, 32, NULL, ITS_LEVEL_HIGH, dst, sizeof(dst)) == ITS_ELEVEL,
          "level 2 accepted");
    CHECK(its_enc_block(e1, src, 64, NULL, ITS_LEVEL_FAST, dst, sizeof(dst)) == ITS_ETOOBIG,
          "block over block_max");
    CHECK(its_enc_block(e1, src, 32, NULL, ITS_LEVEL_FAST, dst, 44) == ITS_EDST &&
              its_enc_block(e1, src, 32, NULL, ITS_LEVEL_FAST, dst, 45) > 0,
          "cap: level-0 size (45 B for 32 B) needed and enough");
    CHECK(its_enc_block(e1, NULL, 32, NULL, ITS_LEVEL_FAST, dst, sizeof(dst)) == ITS_EARG, "NULL src");
    CHECK(its_enc_new(3, 1024) == NULL && its_enc_new(ITS_LEVEL_FAST, ITS_BLOCK_MAX + 1) == NULL,
          "bad context arguments");
    its_enc_free(e0);
    its_enc_free(e1);
}

int main(int argc, char **argv)
{
    test_roundtrips(argc > 1 ? argv[1] : "tests/data");
    test_context_state();
    test_far_dictionary_reps(argc > 1 ? argv[1] : "tests/data");
    test_threads();
    test_context_size();
    test_errors();
    printf("test_its_enc_fast: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
