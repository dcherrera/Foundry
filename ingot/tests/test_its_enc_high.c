/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_enc_high.c
 * @brief  IngotTS level 2 (high), no CLI needed: frames of generated and edge-case inputs (no
 *         dictionary, raw and formatted dictionaries) decode through its_block_decode and fit
 *         its_enc_bound; level 2 is smaller than level 1 on text; the same bytes from a fresh
 *         context, a reused one switching between levels 1 and 2, after the position counter
 *         wraps, and from 8 threads sharing a dictionary; price helpers; level errors.
 *
 *   test_its_enc_high [DATA_DIR]   (DATA_DIR holds its_golden_zstd.dict; default tests/data)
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

#define MIB (1u << 20)

/* Input kinds: documents, generated parses' data, random, zeros, period-3 runs. */
static void make_input(uint8_t *p, size_t n, int kind, uint64_t seed)
{
    uint64_t s = seed + 1;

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
            p[i] = kind == 2 ? (uint8_t)(syn_rand(&s) >> 11) : kind == 3 ? 0 : (uint8_t)(i % 3);
    }
}

static int64_t encode(its_enc *e, const uint8_t *src, size_t n, const its_dict *d, int level,
                      uint8_t *dst)
{
    return its_enc_block(e, src, n, d, level, dst, its_enc_bound(n));
}

static void test_roundtrips(const char *data_dir)
{
    static const size_t sizes[] = {0, 1, 3, 4, 5, 100, 131071, 131072, 131073, 1000000, 4194304};
    char path[512];
    size_t fdlen = 0;
    uint8_t *fd, *raw = malloc(MIB), *src = malloc(4 * MIB), *dst = malloc(its_enc_bound(4 * MIB));
    uint8_t *back = malloc(4 * MIB);
    its_dict *dicts[3] = {NULL, NULL, NULL};
    its_enc *e = its_enc_new(ITS_LEVEL_HIGH, 4 * MIB);
    its_zstd_ctx *d = its_zstd_ctx_new();

    snprintf(path, sizeof(path), "%s/its_golden_zstd.dict", data_dir);
    fd = its_test_read(path, &fdlen);
    its_test_docs(raw, MIB, 11, 256);
    CHECK(e && fd && its_dict_new(raw, MIB, ITS_DICT_RAW, 2, &dicts[1]) == 0 &&
              its_dict_new(fd, fdlen, ITS_DICT_ZSTD, 2, &dicts[2]) == 0,
          "setup");
    for (int di = 0; di < 3; di++)
        for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++)
            for (int kind = 0; kind < 5; kind++) {
                size_t n = sizes[k];

                if (n > MIB && di > 0)
                    continue;
                make_input(src, n, kind, k * 10 + (size_t)kind);
                int64_t len = encode(e, src, n, dicts[di], ITS_LEVEL_HIGH, dst);
                int r = len > 0 ? its_block_decode(d, dst, (size_t)len, dicts[di], back, n)
                                : (int)len;

                CHECK(len > 0 && (size_t)len <= its_enc_bound(n), "dict %d n %zu kind %d: %lld",
                      di, n, kind, (long long)len);
                CHECK(r == 0 && !memcmp(back, src, n), "dict %d n %zu kind %d: decode %s", di, n,
                      kind, its_error_name(r));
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

/* Level 2 beats level 1 by at least 3% on documents and 1% on generated parses (mostly random
 * literals, little to gain). */
static void test_smaller(void)
{
    size_t n = 2 * MIB, cap = its_enc_bound(n);
    uint8_t *src = malloc(n), *dst = malloc(cap);
    its_enc *e = its_enc_new(ITS_LEVEL_HIGH, n);

    for (int kind = 0; kind < 2; kind++) {
        make_input(src, n, kind, 70 + (uint64_t)kind);
        int64_t l1 = encode(e, src, n, NULL, ITS_LEVEL_FAST, dst);
        int64_t l2 = encode(e, src, n, NULL, ITS_LEVEL_HIGH, dst);

        CHECK(l1 > 0 && l2 > 0 && l2 * 100 <= l1 * (kind ? 99 : 97),
              "kind %d: level 2 %lld, level 1 %lld", kind, (long long)l2, (long long)l1);
    }
    its_enc_free(e);
    free(src);
    free(dst);
}

/* A reused context gives a fresh one's bytes while levels alternate and both counters cross their
 * wrap. */
static void test_context_state(void)
{
    size_t n = 1500000, cap = its_enc_bound(n);
    uint8_t *in[2] = {malloc(n), malloc(n)}, *fresh_f[2][2], *f = malloc(cap);
    int64_t fresh_len[2][2];
    its_enc *reused = its_enc_new(ITS_LEVEL_HIGH, n);

    for (int k = 0; k < 2; k++) {
        its_test_docs(in[k], n, 5 + (uint64_t)k, 256);
        for (int lv = 0; lv < 2; lv++) {
            its_enc *fresh = its_enc_new(ITS_LEVEL_HIGH, n);

            fresh_f[k][lv] = malloc(cap);
            fresh_len[k][lv] = encode(fresh, in[k], n, NULL, 1 + lv, fresh_f[k][lv]);
            its_enc_free(fresh);
        }
    }
    static const int levels[] = {2, 2, 1, 1, 2, 2, 1, 2};

    for (int round = 0; round < (int)(sizeof(levels) / sizeof(levels[0])); round++) {
        int lv = levels[round] - 1;

        for (int k = 1; k >= 0; k--) {
            int64_t l = encode(reused, in[k], n, NULL, 1 + lv, f);

            CHECK(l == fresh_len[k][lv] && !memcmp(f, fresh_f[k][lv], (size_t)l),
                  "round %d input %d level %d: reused context differs from a fresh one", round, k,
                  1 + lv);
        }
        if (round == 5)                       /* the next frames cross the counter wraps */
            itse_enc_high_state(reused)->next = itse_enc_fast_state(reused)->next =
                UINT32_MAX - 1000;
    }
    its_enc_free(reused);
    for (int k = 0; k < 2; k++) {
        free(in[k]);
        free(fresh_f[k][0]);
        free(fresh_f[k][1]);
    }
    free(f);
}

typedef struct {
    const uint8_t  *src;
    const its_dict *dict;
    size_t          first, step, nb;
    uint8_t        *out;
    int64_t        *len;
} job_t;

static void *encode_blocks(void *arg)
{
    job_t *j = arg;
    its_enc *e = its_enc_new(ITS_LEVEL_HIGH, MIB);
    size_t cap = its_enc_bound(MIB);

    for (size_t k = j->first; k < j->nb; k += j->step)
        j->len[k] = encode(e, j->src + k * MIB, MIB, j->dict, ITS_LEVEL_HIGH, j->out + k * cap);
    its_enc_free(e);
    return NULL;
}

/* 8 threads, one context each, one shared dictionary: the bytes of one thread. */
static void test_threads(void)
{
    enum { NB = 8 };
    size_t dlen = MIB, cap = its_enc_bound(MIB);
    uint8_t *dict = malloc(dlen), *src = malloc(NB * MIB), *one = malloc(NB * cap);
    uint8_t *many = malloc(NB * cap);
    int64_t len1[NB], len8[NB];
    its_dict *d = NULL;
    pthread_t th[8];
    job_t jobs[8];

    its_test_docs(dict, dlen, 3, 256);
    for (size_t k = 0; k < NB; k++)
        its_test_docs(src + k * MIB, MIB, 40 + k, 256);
    CHECK(its_dict_new(dict, dlen, ITS_DICT_RAW, ITS_LEVEL_HIGH, &d) == 0, "dictionary");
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

/* log2 in 1/256 bit and the code helpers against the entropy stage's own tables. */
static void test_prices(void)
{
    itse_ctx *c = itse_ctx_new();
    itse_prices p;
    uint32_t prev = 0;

    for (unsigned k = 0; k < 32; k++)
        CHECK(itse_log2_q8(1u << k) == 256 * k, "log2(2^%u) = %u", k, itse_log2_q8(1u << k));
    CHECK(itse_log2_q8(3) == 405 && itse_log2_q8(UINT32_MAX) == 256 * 32 - 1,
          "log2(3) %u, log2(2^32 - 1) %u", itse_log2_q8(3), itse_log2_q8(UINT32_MAX));
    for (uint32_t x = 1; x < 70000; x++) {
        uint32_t v = itse_log2_q8(x);

        CHECK(v >= prev, "log2 not monotonic at %u", x);
        prev = v;
    }
    for (uint32_t v = 0; c && v < 64; v++)
        CHECK(itse_ll_code(v) == c->ll_small[v], "literal-length code of %u", v);
    for (uint32_t v = 0; c && v < 128; v++)
        CHECK(itse_ml_code(v) == c->ml_small[v], "match-length code of %u", v);
    itse_prices_initial(&p);
    CHECK(p.lit[0] == 2048 && p.ll[0] > 0 && itse_ml_price(&p, 3) == p.ml[0],
          "initial prices: literal 8 bits, codes from the predefined tables");
    itse_ctx_free(c);
}

static void test_errors(void)
{
    uint8_t src[64] = {0}, dst[256];
    its_enc *e1 = its_enc_new(ITS_LEVEL_FAST, 64), *e2 = its_enc_new(ITS_LEVEL_HIGH, 64);
    its_dict *d1 = NULL;

    CHECK(its_dict_new(src, 64, ITS_DICT_RAW, ITS_LEVEL_FAST, &d1) == 0, "dictionary");
    CHECK(encode(e1, src, 64, NULL, ITS_LEVEL_HIGH, dst) == ITS_ELEVEL,
          "level 2 on a level-1 context");
    CHECK(encode(e2, src, 64, d1, ITS_LEVEL_HIGH, dst) == ITS_ELEVEL,
          "level 2 with a dictionary prepared for level 1");
    CHECK(encode(e2, src, 64, d1, ITS_LEVEL_FAST, dst) > 0, "level 1 on a level-2 context");
    its_dict_free(d1);
    its_enc_free(e1);
    its_enc_free(e2);
}

int main(int argc, char **argv)
{
    test_prices();
    test_roundtrips(argc > 1 ? argv[1] : "tests/data");
    test_smaller();
    test_context_state();
    test_threads();
    test_errors();
    printf("test_its_enc_high: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
