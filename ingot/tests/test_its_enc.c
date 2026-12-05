/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_enc.c
 * @brief  IngotTS entropy stage (E2), no CLI needed: FSE normalization and descriptions read back
 *         by the decoder's reader; FSE encode tables against decode tables; package-merge Huffman
 *         lengths (complete, limited, optimal when the limit does not bind); literals sections
 *         decoded by the decoder; whole frames from generated parses (no dictionary, raw and
 *         formatted dictionaries) decoded by our decoder; every literal type, stream count and
 *         sequence table mode seen; must-fail arguments.
 *
 *   test_its_enc [DATA_DIR]   (DATA_DIR holds its_golden_zstd.dict; default tests/data)
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/ingotts/its_enc_internal.h"
#include "its_enc_test_util.h"
#include "its_test_util.h"

static uint64_t rng = 0x1234567;

/* Coverage: literal types, stream counts (1, 4), sequence modes per type. */
static int seen_lit[ITSE_LIT_TYPES], seen_streams[2], seen_mode[3][4];

/* ---- FSE ---- */

static unsigned random_counts(uint32_t *counts, unsigned max_sym, unsigned max_log)
{
    unsigned nsym = 2 + (unsigned)(its_test_rand(&rng) % (max_sym - 1)), distinct = 0, shape;

    shape = (unsigned)(its_test_rand(&rng) % 4);
    for (unsigned s = 0; s < nsym; s++) {
        uint64_t r = its_test_rand(&rng);

        counts[s] = shape == 0 ? (uint32_t)(r % 50)
                  : shape == 1 ? (uint32_t)(r % 3 == 0 ? r % 100000 : r % 3)
                  : shape == 2 ? (uint32_t)(1u << (r % 17))
                               : (uint32_t)(r % 2);
    }
    counts[nsym - 1] |= 1;
    for (unsigned s = 0; s < nsym; s++)
        distinct += counts[s] != 0;
    while (distinct > (1u << max_log)) {   /* keep it representable */
        for (unsigned s = 0; s < nsym - 1 && distinct > (1u << max_log); s++)
            if (counts[s]) {
                counts[s] = 0;
                distinct--;
            }
    }
    return nsym;
}

static void test_fse_normalize_describe(void)
{
    for (int iter = 0; iter < 3000; iter++) {
        uint32_t counts[ITSE_FSE_SYMBOLS] = {0};
        unsigned log = 5 + (unsigned)(its_test_rand(&rng) % 5);
        unsigned nsym = random_counts(counts, 53, log), rnsym = 0, rlog = 0, distinct = 0;
        int16_t norm[ITSE_FSE_SYMBOLS], back[ITZ_FSE_SYMBOLS];
        uint64_t total = 0;
        int32_t sum = 0;
        uint8_t desc[ITSE_DESC_MAX];

        for (unsigned s = 0; s < nsym; s++) {
            total += counts[s];
            distinct += counts[s] != 0;
        }
        if (distinct > (1u << log))
            continue;
        itse_fse_normalize(norm, counts, nsym, log);
        for (unsigned s = 0; s < nsym; s++) {
            sum += norm[s] < 0 ? 1 : norm[s];
            CHECK((counts[s] == 0) == (norm[s] == 0), "iter %d sym %u count %u norm %d", iter, s,
                  counts[s], norm[s]);
            CHECK(norm[s] != -1 || ((uint64_t)counts[s] << log) < total, "iter %d: -1 on a big count",
                  iter);
        }
        CHECK(sum == (1 << log), "iter %d: normalized sum %d, want %d", iter, sum, 1 << log);
        size_t n = itse_fse_write_norm(desc, sizeof(desc), norm, nsym, log);
        int r = itz_fse_read_norm(desc, n, 9, ITZ_FSE_SYMBOLS, back, &rnsym, &rlog);

        CHECK(n > 0 && r == (int)n, "iter %d: description %zu bytes, reader took %d", iter, n, r);
        CHECK(rnsym == nsym && rlog == log && !memcmp(back, norm, nsym * sizeof(norm[0])),
              "iter %d: description reads back differently", iter);
        CHECK(itse_fse_write_norm(desc, n - 1, norm, nsym, log) == 0, "iter %d: short cap accepted",
              iter);
    }
}

/* Encode syms with table t the way the sequences section does, decode as the decoder does. */
static int fse_stream_roundtrip(const itz_fse_table *t, const uint8_t *syms, size_t n)
{
    static uint8_t buf[1 << 16];
    itse_fse_enc e;
    itse_bitw w;
    itz_bitr b;
    uint32_t x, low;

    itse_fse_enc_build(&e, t);
    x = itse_fse_first(&e, syms[n - 1]);
    itse_bitw_init(&w, buf, sizeof(buf));
    for (size_t i = n - 1; i-- > 0;) {
        unsigned nb = itse_fse_step(&e, &x, syms[i], &low);

        itse_bitw_add(&w, low, nb);
    }
    itse_bitw_add(&w, x, e.log);
    size_t len = itse_bitw_close(&w, buf);

    if (!len || itse_fse_cost(&e, syms, n) + 1 > len * 8 || itz_bitr_init(&b, buf, len))
        return 0;
    uint32_t st = (uint32_t)itz_bitr_read(&b, t->log);

    for (size_t i = 0; i < n; i++) {
        if (t->e[st].symbol != syms[i])
            return 0;
        itz_bitr_reload(&b);
        if (i + 1 < n)
            st = t->e[st].base + (uint32_t)itz_bitr_read(&b, t->e[st].bits);
    }
    return b.left == 0 && (len - 1) * 8 < itse_fse_cost(&e, syms, n) + 1 + 8;
}

static void test_fse_tables(void)
{
    static uint8_t syms[20000];

    for (int iter = 0; iter < 500; iter++) {
        uint32_t counts[ITSE_FSE_SYMBOLS] = {0};
        unsigned log = 5 + (unsigned)(its_test_rand(&rng) % 5), nsym = random_counts(counts, 53, log);
        int16_t norm[ITSE_FSE_SYMBOLS];
        itz_fse_table t;
        size_t n = 1 + its_test_rand(&rng) % sizeof(syms), k = 0;

        itse_fse_normalize(norm, counts, nsym, log);
        CHECK(itz_fse_build(&t, norm, nsym, log) == 0, "iter %d: table does not build", iter);
        while (k < n) {               /* symbols drawn from the counted ones */
            unsigned s = (unsigned)(its_test_rand(&rng) % nsym);

            if (counts[s])
                syms[k++] = (uint8_t)s;
        }
        CHECK(fse_stream_roundtrip(&t, syms, n), "iter %d: FSE stream of %zu symbols", iter, n);
    }
}

/* ---- Huffman ---- */

/* Unlimited Huffman cost (sum count * length) by repeated minimum merging; *depth = its longest
 * code. */
static uint64_t huffman_cost(const uint32_t *count, unsigned *depth)
{
    uint64_t w[ITZ_HUF_SYMBOLS], cost = 0;
    unsigned d[ITZ_HUF_SYMBOLS], n = 0;

    for (unsigned s = 0; s < ITZ_HUF_SYMBOLS; s++)
        if (count[s]) {
            d[n] = 0;
            w[n++] = count[s];
        }
    while (n > 1) {
        unsigned a = 0, b = 1;

        if (w[b] < w[a]) {
            a = 1;
            b = 0;
        }
        for (unsigned i = 2; i < n; i++) {
            if (w[i] < w[a]) {
                b = a;
                a = i;
            } else if (w[i] < w[b]) {
                b = i;
            }
        }
        w[a] += w[b];
        d[a] = (d[a] > d[b] ? d[a] : d[b]) + 1;
        cost += w[a];
        n--;
        w[b] = w[n];
        d[b] = d[n];
    }
    *depth = d[0];
    return cost;
}

static void test_huf_lengths(void)
{
    int limited = 0;

    for (int iter = 0; iter < 2000; iter++) {
        uint32_t count[ITZ_HUF_SYMBOLS] = {0};
        unsigned nsym = 2 + (unsigned)(its_test_rand(&rng) % 255), shape = iter % 4;
        uint8_t bits[ITZ_HUF_SYMBOLS];
        uint64_t kraft = 0, cost = 0;
        unsigned maxb = 0;

        for (unsigned s = 0; s < nsym; s++) {
            uint64_t r = its_test_rand(&rng);

            count[s] = shape == 0 ? (uint32_t)(r % 1000)
                     : shape == 1 ? (uint32_t)(1u << (r % 24))                /* forces the limit */
                     : shape == 2 ? (uint32_t)(s < 30 ? 1u << (s % 26) : 0)
                                  : (uint32_t)(1 + r % 3);
        }
        count[0] |= 1;
        count[nsym - 1] |= 1;
        itse_huf_lengths(count, ITZ_HUF_LOG_MAX, bits);
        for (unsigned s = 0; s < ITZ_HUF_SYMBOLS; s++) {
            CHECK((count[s] != 0) == (bits[s] != 0), "iter %d sym %u: count %u bits %u", iter, s,
                  count[s], bits[s]);
            if (bits[s]) {
                kraft += 1u << (ITZ_HUF_LOG_MAX - bits[s]);
                cost += (uint64_t)count[s] * bits[s];
                maxb = bits[s] > maxb ? bits[s] : maxb;
            }
        }
        CHECK(kraft == 1u << ITZ_HUF_LOG_MAX, "iter %d: code not complete", iter);
        CHECK(maxb <= ITZ_HUF_LOG_MAX, "iter %d: length %u over the limit", iter, maxb);
        unsigned depth;
        uint64_t best = huffman_cost(count, &depth);

        CHECK(cost >= best, "iter %d: cheaper than Huffman", iter);
        if (depth <= ITZ_HUF_LOG_MAX)   /* the limit does not bind: package-merge is Huffman */
            CHECK(cost == best, "iter %d: %llu vs Huffman %llu", iter, (unsigned long long)cost,
                  (unsigned long long)best);
        limited += depth > ITZ_HUF_LOG_MAX;
    }
    CHECK(limited > 100, "only %d cases had the length limit bind", limited);
}

/* ---- literals ---- */

static void fill_literals(uint8_t *p, size_t n, int shape)
{
    for (size_t i = 0; i < n; i++) {
        uint64_t r = its_test_rand(&rng);

        p[i] = shape == 0 ? 'q'
             : shape == 1 ? (uint8_t)(r % 2 ? 'a' : 'b')
             : shape == 2 ? (uint8_t)(r % 5 == 0 ? ' ' : 'a' + (r >> 9) % ((r >> 20) % 26 + 1))
             : shape == 3 ? (uint8_t)(r >> 17)
                          : (uint8_t)(128 + (r >> 9) % 128);
    }
}

static void test_literals(void)
{
    static const size_t sizes[] = {0, 1, 2, 5, 6, 7, 31, 32, 100, 1023, 1024, 1025, 4095, 4096,
                                   20000, 131072};
    static uint8_t lit[ITS_FORMAT_BLOCK], dst[ITS_FORMAT_BLOCK + 64];
    its_zstd_ctx *dctx = its_zstd_ctx_new();
    itz_huf_table prev, fresh;

    prev.valid = 0;
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++)
        for (int shape = 0; shape < 5; shape++)
            for (int again = 0; again < 2; again++) {   /* again: the previous table is in force */
                size_t n = sizes[k];

                fill_literals(lit, n, again && shape == 2 ? 1 : shape);
                if (!again) {
                    prev.valid = 0;
                    dctx->ent.huf.valid = 0;
                }
                size_t len = itse_literals(lit, n, &prev, &fresh, dst, sizeof(dst));
                itz_huf_table made = fresh;

                int r = itz_literals(dctx, dst, len, ITZ_BLOCK_MAX);

                CHECK(len > 0 && r == (int)len, "n %zu shape %d: section %zu bytes, decoder %d", n,
                      shape, len, r);
                CHECK(r < 0 || (dctx->lit_len == n && !memcmp(dctx->lit_ptr, lit, n)),
                      "n %zu shape %d: literals differ", n, shape);
                if (len) {
                    unsigned type = dst[0] & 3u;

                    seen_lit[type] = 1;
                    if (type >= 2)
                        seen_streams[((dst[0] >> 2) & 3u) != 0] = 1;
                    CHECK(len <= (n < 32 ? 1 : n < 4096 ? 2 : 3) + n, "n %zu: bigger than raw", n);
                }
                CHECK(itse_literals(lit, n, &prev, &fresh, dst, len ? len - 1 : 0) == 0,
                      "n %zu shape %d: a short cap was accepted", n, shape);
                if (made.valid)
                    memcpy(&prev, &made, sizeof(prev));
            }
    its_zstd_ctx_free(dctx);
}

/* ---- frames ---- */

/* Walk the compressed blocks of a frame we wrote: record literal types and sequence modes. */
static void note_modes(const uint8_t *f, size_t flen, size_t hb, const its_zstd_dict *zd)
{
    its_zstd_ctx *d = its_zstd_ctx_new();
    size_t pos = hb;

    if (zd && zd->has_entropy)
        memcpy(&d->ent, &zd->entropy, sizeof(d->ent));

    while (pos + 3 <= flen) {
        uint32_t bh = itz_rd24(f + pos), type = (bh >> 1) & 3u, size = bh >> 3;

        pos += 3;
        if (type == 2) {
            const uint8_t *b = f + pos;
            unsigned lt = b[0] & 3u;

            seen_lit[lt] = 1;
            if (lt >= 2)
                seen_streams[((b[0] >> 2) & 3u) != 0] = 1;
            int n = itz_literals(d, b, size, ITZ_BLOCK_MAX);

            if (n > 0 && (size_t)n < size && b[n] != 0) {
                unsigned hl = b[n] < 128 ? 1 : b[n] < 255 ? 2 : 3, modes = b[n + hl];

                seen_mode[0][modes >> 6] = seen_mode[1][(modes >> 4) & 3] = 1;
                seen_mode[2][(modes >> 2) & 3] = 1;
            }
        }
        pos += type == 1 ? 1 : size;
        if (bh & 1)
            break;
    }
    its_zstd_ctx_free(d);
}

static int frame_roundtrip(itse_ctx *c, const uint8_t *src, size_t n, const its_dict *dict,
                           const itse_parse_block *blocks, size_t nb, size_t *out_len)
{
    size_t cap = 13 + 3 * (nb ? nb : 1) + n + 4, got = 0;
    uint8_t *f = malloc(cap), *back = malloc(n + 1);
    its_zstd_ctx *d = its_zstd_ctx_new();
    int64_t len = itse_frame(c, src, n, dict, blocks, nb, f, cap);
    int ok = len > 0 && its_zstd_decompress(d, back, n, f, (size_t)len, dict ? dict->zd : NULL,
                                            &got) == 0 &&
             got == n && !memcmp(back, src, n);

    uint8_t head[16];

    if (len > 0)
        note_modes(f, (size_t)len, its_enc_frame_header(head, n, dict), dict ? dict->zd : NULL);
    *out_len = len > 0 ? (size_t)len : 0;
    free(f);
    free(back);
    its_zstd_ctx_free(d);
    return ok;
}

static void test_frames(const char *data_dir)
{
    static const size_t sizes[] = {1, 2, 3, 200, 70000, 131072, 131073, 600000, 2100000};
    char path[512];
    size_t fdlen = 0, dlen = 1 << 20;
    uint8_t *fd, *raw = malloc(dlen);
    its_dict *dicts[3] = {NULL, NULL, NULL};
    itse_ctx *c = itse_ctx_new();

    snprintf(path, sizeof(path), "%s/its_golden_zstd.dict", data_dir);
    fd = its_test_read(path, &fdlen);
    CHECK(fd != NULL, "cannot read %s", path);
    its_test_docs(raw, dlen, 11, 256);
    CHECK(its_dict_new(raw, dlen, ITS_DICT_RAW, 0, &dicts[1]) == 0, "raw dictionary");
    if (fd)
        CHECK(its_dict_new(fd, fdlen, ITS_DICT_ZSTD, 0, &dicts[2]) == 0, "formatted dictionary");
    for (int di = 0; di < 3; di++)
        for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++)
            for (int kind = -1; kind < SYN_KINDS; kind++) {
                size_t n = sizes[k], nb, flen;
                const its_dict *dict = dicts[di];
                const uint8_t *hist = dict ? dict->zd->content : NULL;
                size_t hlen = dict ? dict->zd->content_len : 0;
                uint8_t *src = malloc(n);
                its_seq *seq = malloc((n / 3 + n / ITS_FORMAT_BLOCK + 2) * sizeof(*seq));
                itse_parse_block *blocks = malloc((n / ITS_FORMAT_BLOCK + 2) * sizeof(*blocks));

                if (di && !dict)
                    continue;
                nb = syn_parse(src, n, 100 * k + (size_t)kind + 1, kind, hist, hlen, seq, blocks);
                CHECK(frame_roundtrip(c, src, n, dict, blocks, nb, &flen),
                      "dict %d size %zu kind %d: frame does not decode to the input", di, n, kind);
                CHECK(flen <= its_enc_bound(n), "dict %d size %zu kind %d: %zu over the bound", di,
                      n, kind, flen);
                free(src);
                free(seq);
                free(blocks);
            }
    for (int di = 0; di < 3; di++)
        its_dict_free(dicts[di]);
    itse_ctx_free(c);
    free(raw);
    free(fd);
}

static void test_empty_frame(void)
{
    itse_ctx *c = itse_ctx_new();
    size_t flen;

    CHECK(frame_roundtrip(c, (const uint8_t *)"", 0, NULL, NULL, 0, &flen) && flen == 13,
          "empty frame: %zu bytes", flen);
    itse_ctx_free(c);
}

static void test_bad_arguments(void)
{
    itse_ctx *c = itse_ctx_new();
    uint8_t src[300] = {1, 2, 3}, dst[400];
    its_seq ok = {10, 20, 5}, s;
    itse_parse_block b = {300, &ok, 1};

    s = ok;
    s.match_len = 2;
    CHECK(itse_block(c, src, 300, &s, 1, 1, dst, sizeof(dst)) == ITS_EARG, "match of 2 accepted");
    s = ok;
    s.offset = 0;
    CHECK(itse_block(c, src, 300, &s, 1, 1, dst, sizeof(dst)) == ITS_EARG, "offset 0 accepted");
    s = ok;
    s.lit_len = 290;
    CHECK(itse_block(c, src, 300, &s, 1, 1, dst, sizeof(dst)) == ITS_EARG, "parse past the block");
    CHECK(itse_block(c, src, 0, NULL, 0, 1, dst, sizeof(dst)) == ITS_EARG, "empty block accepted");
    CHECK(itse_block(c, src, 300, &ok, 1, 1, dst, 302) == ITS_EDST, "short dst accepted");
    CHECK(itse_block(c, src, 300, &ok, 1, 1, dst, 303) > 0, "dst of blen + 3 refused");
    b.len = 299;
    CHECK(itse_frame(c, src, 300, NULL, &b, 1, dst, sizeof(dst)) == ITS_EARG, "lengths != len");
    b.len = 300;
    CHECK(itse_frame(c, src, 300, NULL, &b, 1, dst, 300) == ITS_EDST, "short frame dst accepted");
    itse_ctx_free(c);
}

int main(int argc, char **argv)
{
    const char *data_dir = argc > 1 ? argv[1] : "tests/data";

    test_fse_normalize_describe();
    test_fse_tables();
    test_huf_lengths();
    test_literals();
    test_frames(data_dir);
    test_empty_frame();
    test_bad_arguments();
    for (int t = 0; t < ITSE_LIT_TYPES; t++)
        CHECK(seen_lit[t], "literal type %d never chosen", t);
    CHECK(seen_streams[0] && seen_streams[1], "1 stream %d, 4 streams %d", seen_streams[0],
          seen_streams[1]);
    for (int t = 0; t < 3; t++)
        for (int m = 0; m < 4; m++)
            CHECK(seen_mode[t][m], "sequence type %d mode %d never chosen", t, m);
    printf("test_its_enc: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
