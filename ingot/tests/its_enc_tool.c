/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_tool.c
 * @brief  Test driver for the IngotTS encoder.
 *
 *   its_enc_tool replay IN.zst OUT [DICT KIND]   re-encode a CLI frame's own parse: every block's
 *                                                literals and sequences are read with our decoder's
 *                                                internals, then written by our entropy stage into
 *                                                a v2 frame (same block boundaries).  Prints one
 *                                                line: blocks and block bytes, the CLI's and ours.
 *   its_enc_tool synth KIND SIZE SEED OUT [DICT KIND]   generated data with its parse (KIND 0-5,
 *                                                -1 mixed per block) to OUT.orig, its frame to OUT
 *   its_enc_tool enc LEVEL IN OUT BLOCK [DICT KIND]   IN cut into BLOCK-byte blocks, one frame each,
 *                                                frames back to back in OUT
 *   its_enc_tool bench LEVEL IN BLOCK [N] [DICT KIND]   encode IN in memory N times (default 5);
 *                                                best MB/s of input, one thread, the ratio, the
 *                                                dictionary's preparation time and peak RSS
 *   its_enc_tool cut IN BLOCK PREFIX             IN cut into PREFIX.000000, PREFIX.000001, ...
 *   its_enc_tool dictblock DICT SIZE SEED OUT    SIZE bytes that copy from DICT (far end, end
 *                                                into the frame, anywhere): syn_dict_block
 *
 * KIND of a dictionary: 1 formatted, 2 raw content.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <sys/resource.h>

#define ITS_TEST_NO_CHECK
#include "ingot/ingotts/its_enc_internal.h"
#include "its_enc_test_util.h"
#include "its_test_util.h"
/* Included for its static helpers (seq_count, seq_table, resolve_offset); not linked separately. */
#include "ingot/ingotts/its_zstd_seq.c"

typedef struct {
    its_seq          *seq;
    size_t            nseq, seq_cap;
    itse_parse_block *blk;
    size_t            nblk, blk_cap;
    uint64_t          cli_bytes, cli_cmp;     /* all block bytes; compressed blocks only */
    uint32_t          cli_type[4];
} parse_t;

static int grow(void **p, size_t *cap, size_t need, size_t elem)
{
    if (need <= *cap)
        return 0;
    size_t n = *cap ? *cap : 64;

    while (n < need)
        n *= 2;
    void *q = realloc(*p, n * elem);

    if (!q)
        return -1;
    *p = q;
    *cap = n;
    return 0;
}

/* The sequences of one compressed block, as the decoder reads them (not executed). */
static int parse_sequences(its_zstd_ctx *ctx, const uint8_t *src, size_t len, parse_t *P,
                           uint64_t *match_bytes)
{
    uint32_t nseq = 0;
    int n = seq_count(src, len, &nseq), r;
    size_t p;
    itz_bitr b;

    *match_bytes = 0;
    if (n < 0)
        return n;
    p = (size_t)n;
    if (nseq == 0)
        return 0;
    unsigned modes = src[p++];

    if ((r = seq_table(ctx, &ctx->ent.ll, &ctx->pre_ll, modes >> 6, src + p, len - p,
                       ITZ_LL_LOG_MAX, ITZ_LL_CODES)) < 0)
        return r;
    p += (size_t)r;
    if ((r = seq_table(ctx, &ctx->ent.of, &ctx->pre_of, (modes >> 4) & 3u, src + p, len - p,
                       ITZ_OF_LOG_MAX, ITZ_OF_CODES)) < 0)
        return r;
    p += (size_t)r;
    if ((r = seq_table(ctx, &ctx->ent.ml, &ctx->pre_ml, (modes >> 2) & 3u, src + p, len - p,
                       ITZ_ML_LOG_MAX, ITZ_ML_CODES)) < 0)
        return r;
    p += (size_t)r;
    if (itz_bitr_init(&b, src + p, len - p) ||
        grow((void **)&P->seq, &P->seq_cap, P->nseq + nseq, sizeof(*P->seq)))
        return ITS_ZSTD_ESEQUENCES;
    const itz_fse_table *llt = &ctx->ent.ll, *oft = &ctx->ent.of, *mlt = &ctx->ent.ml;
    uint32_t lls = (uint32_t)itz_bitr_read(&b, llt->log), ofs = (uint32_t)itz_bitr_read(&b, oft->log);
    uint32_t mls = (uint32_t)itz_bitr_read(&b, mlt->log);

    for (uint32_t i = 0; i < nseq; i++) {
        unsigned ofc = oft->e[ofs].symbol, mlc = mlt->e[mls].symbol, llc = llt->e[lls].symbol;
        uint32_t off;

        itz_bitr_reload(&b);
        uint32_t ofv = (1u << ofc) + (uint32_t)itz_bitr_read(&b, ofc);
        if (ofc > 24)
            itz_bitr_reload(&b);
        uint32_t ml = itz_ml_base[mlc] + (uint32_t)itz_bitr_read(&b, itz_ml_bits[mlc]);
        uint32_t ll = itz_ll_base[llc] + (uint32_t)itz_bitr_read(&b, itz_ll_bits[llc]);

        if (resolve_offset(ctx->ent.rep, ofv, ll, &off))
            return ITS_ZSTD_ESEQUENCES;
        P->seq[P->nseq + i] = (its_seq){ll, ml, off};
        *match_bytes += ml;
        if (i + 1 < nseq) {
            itz_bitr_reload(&b);
            lls = llt->e[lls].base + (uint32_t)itz_bitr_read(&b, llt->e[lls].bits);
            mls = mlt->e[mls].base + (uint32_t)itz_bitr_read(&b, mlt->e[mls].bits);
            ofs = oft->e[ofs].base + (uint32_t)itz_bitr_read(&b, oft->e[ofs].bits);
        }
    }
    if (b.left != 0)
        return ITS_ZSTD_ESEQUENCES;
    P->nseq += nseq;
    return (int)nseq;
}

/* Every block of the one frame in src: its decoded length and parse (offsets into P->seq). */
static int parse_frame(const uint8_t *src, size_t len, const its_zstd_dict *zd, parse_t *P)
{
    its_zstd_frame_info info;
    its_zstd_ctx *ctx = its_zstd_ctx_new();
    int r = ctx ? its_zstd_frame_header(src, len, &info) : ITS_ZSTD_ENOMEM;
    size_t pos = info.header_bytes;

    if (r)
        goto out;
    if (zd && zd->has_entropy) {
        memcpy(&ctx->ent, &zd->entropy, sizeof(ctx->ent));
    } else {
        ctx->ent.rep[0] = 1;
        ctx->ent.rep[1] = 4;
        ctx->ent.rep[2] = 8;
    }
    for (;;) {
        r = ITS_ZSTD_ETRUNCATED;
        if (len - pos < 3)
            goto out;
        uint32_t bh = itz_rd24(src + pos), type = (bh >> 1) & 3u, size = bh >> 3;
        size_t body = type == 1 ? 1 : size, first = P->nseq;
        uint64_t blen = size, mb = 0;

        if (type == 3 || len - pos - 3 < body ||
            grow((void **)&P->blk, &P->blk_cap, P->nblk + 1, sizeof(*P->blk)))
            goto out;
        if (type == 2) {
            int n = itz_literals(ctx, src + pos + 3, size, ITZ_BLOCK_MAX);

            if (n < 0 || (r = parse_sequences(ctx, src + pos + 3 + n, size - (size_t)n, P, &mb)) < 0) {
                r = n < 0 ? n : r;
                goto out;
            }
            blen = ctx->lit_len + mb;
            P->cli_cmp += 3 + body;
        }
        P->blk[P->nblk++] = (itse_parse_block){(size_t)blen, NULL, P->nseq - first};
        P->cli_type[type]++;
        P->cli_bytes += 3 + body;
        pos += 3 + body;
        if (bh & 1)
            break;
    }
    r = 0;
out:
    its_zstd_ctx_free(ctx);
    return r;
}

/* Peak resident set of this process in KiB (ru_maxrss: bytes on macOS, KiB elsewhere). */
static long peak_rss_kib(void)
{
    struct rusage u;

    if (getrusage(RUSAGE_SELF, &u) != 0)
        return -1;
#ifdef __APPLE__
    return (long)(u.ru_maxrss / 1024);
#else
    return (long)u.ru_maxrss;
#endif
}

static double now_s(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* Load and prepare a dictionary for levels 1-2; *prep_s gets the its_dict_new time if not NULL. */
static int load_dict(const char *path, const char *kind, its_dict **d, double *prep_s)
{
    size_t n = 0;
    uint8_t *buf = its_test_read(path, &n);
    double t0 = now_s();
    int r = buf ? its_dict_new(buf, n, atoi(kind), ITS_LEVEL_HIGH, d) : ITS_EIO;

    if (prep_s)
        *prep_s = now_s() - t0;
    free(buf);
    return r;
}

/* Bytes of blocks in our frame (header and checksum excluded); compressed blocks per type. */
static uint64_t frame_block_bytes(const uint8_t *f, size_t flen, size_t hb, uint32_t *types)
{
    size_t pos = hb;

    while (pos + 3 <= flen) {
        uint32_t bh = itz_rd24(f + pos), type = (bh >> 1) & 3u, size = bh >> 3;

        types[type]++;
        pos += 3 + (type == 1 ? 1 : size);
        if (bh & 1)
            break;
    }
    return pos - hb;
}

static int cmd_replay(const char *in, const char *out, const char *dpath, const char *dkind)
{
    size_t zlen = 0, got = 0;
    uint8_t *z = its_test_read(in, &zlen), *content = NULL, *frame = NULL;
    its_dict *dict = NULL;
    its_zstd_ctx *dctx = its_zstd_ctx_new();
    itse_ctx *c = itse_ctx_new();
    parse_t P = {0};
    its_zstd_frame_info info;
    uint32_t ours_type[4] = {0};
    int r = 1;

    if (!z || !dctx || !c || (dpath && load_dict(dpath, dkind, &dict, NULL)) ||
        its_zstd_frame_header(z, zlen, &info) || info.content_size == ITS_ZSTD_UNKNOWN_SIZE) {
        fprintf(stderr, "replay: cannot read %s (or its dictionary / content size)\n", in);
        goto out;
    }
    content = malloc((size_t)info.content_size + 1);
    if (!content || its_zstd_decompress(dctx, content, (size_t)info.content_size, z, zlen,
                                        dict ? dict->zd : NULL, &got)) {
        fprintf(stderr, "replay: %s does not decode\n", in);
        goto out;
    }
    if ((r = parse_frame(z, zlen, dict ? dict->zd : NULL, &P)) != 0) {
        fprintf(stderr, "replay: %s: parse failed (%s)\n", in, its_zstd_error_name(r));
        r = 1;
        goto out;
    }
    r = 1;
    for (size_t b = 0, at = 0; b < P.nblk; b++) {   /* sequences now stay put: point at them */
        P.blk[b].seq = P.seq + (P.blk[b].nseq ? at : 0);
        at += P.blk[b].nseq;
    }
    size_t cap = 13 + 3 * (P.nblk ? P.nblk : 1) + got + 4;
    int64_t flen = (frame = malloc(cap)) ? itse_frame(c, content, got, dict, P.blk, P.nblk, frame, cap)
                                         : ITS_ENOMEM;

    if (flen < 0 || its_test_write(out, frame, (size_t)flen)) {
        fprintf(stderr, "replay: %s: encode failed (%s)\n", in, its_error_name((int)flen));
        goto out;
    }
    uint8_t head[16];
    uint64_t ours = frame_block_bytes(frame, (size_t)flen, its_enc_frame_header(head, got, dict),
                                      ours_type);

    printf("replay %s: %zu bytes, %zu blocks (cli raw %u rle %u cmp %u; ours raw %u rle %u cmp %u) "
           "%zu seqs: cli %llu ours %llu block bytes (%.4f)\n",
           in, got, P.nblk, P.cli_type[0], P.cli_type[1], P.cli_type[2], ours_type[0], ours_type[1],
           ours_type[2], P.nseq, (unsigned long long)P.cli_bytes, (unsigned long long)ours,
           P.cli_bytes ? (double)ours / (double)P.cli_bytes : 1.0);
    r = 0;
out:
    free(z);
    free(content);
    free(frame);
    free(P.seq);
    free(P.blk);
    its_dict_free(dict);
    its_zstd_ctx_free(dctx);
    itse_ctx_free(c);
    return r;
}

static int cmd_synth(int kind, size_t n, uint64_t seed, const char *out, const char *dpath,
                     const char *dkind)
{
    char path[1024];
    its_dict *dict = NULL;
    uint8_t *src = malloc(n ? n : 1), *frame = NULL;
    its_seq *seq = malloc((n / 3 + n / ITS_FORMAT_BLOCK + 2) * sizeof(*seq));
    itse_parse_block *blocks = malloc((n / ITS_FORMAT_BLOCK + 2) * sizeof(*blocks));
    itse_ctx *c = itse_ctx_new();
    int r = 1;

    if (!src || !seq || !blocks || !c || (dpath && load_dict(dpath, dkind, &dict, NULL)))
        goto out;
    size_t nb = syn_parse(src, n, seed, kind, dict ? dict->zd->content : NULL,
                          dict ? dict->zd->content_len : 0, seq, blocks);
    size_t cap = 13 + 3 * (nb ? nb : 1) + n + 4;
    int64_t flen = (frame = malloc(cap)) ? itse_frame(c, src, n, dict, blocks, nb, frame, cap)
                                         : ITS_ENOMEM;

    snprintf(path, sizeof(path), "%s.orig", out);
    if (flen < 0 || its_test_write(out, frame, (size_t)flen) || its_test_write(path, src, n)) {
        fprintf(stderr, "synth: failed (%s)\n", flen < 0 ? its_error_name((int)flen) : "write");
        goto out;
    }
    r = 0;
out:
    free(src);
    free(seq);
    free(blocks);
    free(frame);
    its_dict_free(dict);
    itse_ctx_free(c);
    return r;
}

/* Every block of in[0..n) encoded at level into out (frames back to back).  Returns bytes or < 0. */
static int64_t encode_all(its_enc *e, const uint8_t *in, size_t n, size_t block, const its_dict *d,
                          int level, uint8_t *out)
{
    size_t p = 0, at = 0;

    do {
        size_t len = n - at < block ? n - at : block;
        int64_t r = its_enc_block(e, in + at, len, d, level, out + p, its_enc_bound(len));

        if (r < 0)
            return r;
        p += (size_t)r;
        at += len;
    } while (at < n);
    return (int64_t)p;
}

static int cmd_enc(int argc, char **argv, int bench)
{
    int level = atoi(argv[2]), reps = 1, r = 1;
    double prep_s = 0;
    size_t n = 0, block = (size_t)strtoull(argv[bench ? 4 : 5], NULL, 10);
    const char *dpath = NULL, *dkind = NULL;
    uint8_t *in = its_test_read(argv[3], &n), *out = NULL;
    its_dict *dict = NULL;
    its_enc *e = NULL;

    if (bench && argc >= 6)
        reps = atoi(argv[5]);
    if (argc == (bench ? 8 : 8)) {
        dpath = argv[6];
        dkind = argv[7];
    }
    if (block == 0 || block > ITS_BLOCK_MAX)
        block = ITS_BLOCK_MAX;
    size_t nb = n ? (n + block - 1) / block : 1;

    out = malloc(its_enc_bound(block) * nb);
    e = its_enc_new(level, block);
    if (!in || !out || !e || (dpath && load_dict(dpath, dkind, &dict, &prep_s))) {
        fprintf(stderr, "enc: cannot read %s, its dictionary, or allocate\n", argv[3]);
        goto out;
    }
    double best = 0;
    int64_t len = 0;

    for (int k = 0; k < (reps > 0 ? reps : 1); k++) {
        double t0 = now_s();

        len = encode_all(e, in, n, block, dict, level, out);
        double s = now_s() - t0;
        if (s > 0 && (double)n / s / 1e6 > best)
            best = (double)n / s / 1e6;
    }
    if (len < 0) {
        fprintf(stderr, "enc: %s\n", its_error_name((int)len));
        goto out;
    }
    if (bench)
        printf("bench level %d %s: %zu -> %lld bytes (ratio %.4f), %.1f MB/s best of %d\n", level,
               argv[3], n, (long long)len, len ? (double)n / (double)len : 0.0, best, reps);
    if (bench && dict)
        printf("bench dictionary %s: prepared in %.1f ms\n", dpath, prep_s * 1e3);
    if (bench)
        printf("bench peak RSS %ld KiB\n", peak_rss_kib());
    else if (its_test_write(argv[4], out, (size_t)len))
        goto out;
    r = 0;
out:
    free(in);
    free(out);
    its_dict_free(dict);
    its_enc_free(e);
    return r;
}

static int cmd_cut(const char *in_path, size_t block, const char *prefix)
{
    size_t n = 0;
    uint8_t *in = its_test_read(in_path, &n);
    char path[1024];
    int r = in && block ? 0 : 1;

    for (size_t at = 0, k = 0; r == 0 && at < n; at += block, k++) {
        snprintf(path, sizeof(path), "%s.%06zu", prefix, k);
        r = its_test_write(path, in + at, n - at < block ? n - at : block) ? 1 : 0;
    }
    free(in);
    return r;
}

/* SIZE bytes (>= 600) that copy from the dictionary file (syn_dict_block). */
static int cmd_dictblock(const char *dict_path, size_t size, uint64_t seed, const char *out_path)
{
    size_t dlen = 0;
    uint8_t *dict = its_test_read(dict_path, &dlen), *out = malloc(size ? size : 1);
    int r = 1;

    if (dict && out && dlen > 300 && size >= 600) {
        syn_dict_block(out, size, dict, dlen, seed);
        r = its_test_write(out_path, out, size) ? 1 : 0;
    }
    free(dict);
    free(out);
    return r;
}

int main(int argc, char **argv)
{
    if ((argc == 6 || argc == 8) && !strcmp(argv[1], "enc"))
        return cmd_enc(argc, argv, 0);
    if ((argc >= 5 && argc <= 8 && argc != 7) && !strcmp(argv[1], "bench"))
        return cmd_enc(argc, argv, 1);
    if (argc == 5 && !strcmp(argv[1], "cut"))
        return cmd_cut(argv[2], (size_t)strtoull(argv[3], NULL, 10), argv[4]);
    if (argc == 6 && !strcmp(argv[1], "dictblock"))
        return cmd_dictblock(argv[2], (size_t)strtoull(argv[3], NULL, 10),
                             strtoull(argv[4], NULL, 10), argv[5]);
    if ((argc == 4 || argc == 6) && !strcmp(argv[1], "replay"))
        return cmd_replay(argv[2], argv[3], argc == 6 ? argv[4] : NULL, argc == 6 ? argv[5] : NULL);
    if ((argc == 6 || argc == 8) && !strcmp(argv[1], "synth"))
        return cmd_synth(atoi(argv[2]), (size_t)strtoull(argv[3], NULL, 10),
                         strtoull(argv[4], NULL, 10), argv[5], argc == 8 ? argv[6] : NULL,
                         argc == 8 ? argv[7] : NULL);
    fprintf(stderr, "usage: its_enc_tool replay IN.zst OUT [DICT KIND] | synth KIND SIZE SEED OUT "
                    "[DICT KIND] | enc LEVEL IN OUT BLOCK [DICT KIND] | bench LEVEL IN BLOCK [N] "
                    "[DICT KIND] | cut IN BLOCK PREFIX | dictblock DICT SIZE SEED OUT\n");
    return 2;
}
