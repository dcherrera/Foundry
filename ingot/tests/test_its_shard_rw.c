/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_shard_rw.c
 * @brief  IngotTS v2 open shards: create / add / append / seal / abandon / reopen, the append
 *         rules (frame rules, separators, dictionaries), recovery of torn and corrupt tails
 *         (truncated to the last good frame, nothing before it changed), sealed shards refused.
 *
 *   test_its_shard_rw DATA_DIR WORK_DIR
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ingot/ingotts/its_container_internal.h"
#include "ingot/tests/its_test_util.h"

static its_zstd_ctx *dctx;
static const char *data_dir, *work_dir;
static char path[1024];

#define NDOCS_BYTES 300000

static its_dict *load_dict(const char *name, int kind)
{
    char p[1024];
    size_t len = 0;
    uint8_t *buf = NULL;
    its_dict *d = NULL;

    snprintf(p, sizeof(p), "%s/%s", data_dir, name);
    buf = its_test_read(p, &len);
    CHECK(buf && its_dict_new(buf, len, kind, 0, &d) == 0, "dictionary %s", name);
    free(buf);
    return d;
}

static void sha_file(const char *p, size_t prefix, uint8_t out[32])
{
    size_t len = 0;
    uint8_t *buf = its_test_read(p, &len);

    its_sha256(buf, prefix <= len ? prefix : len, out);
    free(buf);
}

static long file_size(const char *p)
{
    size_t len = 0;
    uint8_t *buf = its_test_read(p, &len);

    free(buf);
    return buf ? (long)len : -1;
}

/* Write nb blocks of docs (sep 0) to a new shard at path; offsets/sizes into off/cs/us. */
static int write_blocks(its_wshard *w, its_enc *e, const uint8_t *docs, size_t len, size_t target,
                        uint64_t *off, uint32_t *cs, size_t *us, int max)
{
    size_t at = 0;
    int nb = 0;

    while (at < len && nb < max) {
        size_t b = its_test_cut(docs + at, len - at, target, 0);
        int rc = its_shard_add(w, e, docs + at, b, ITS_LEVEL_RAW, ITS_SYNC_DATA, &off[nb], &cs[nb]);
        if (rc)
            return rc;
        us[nb++] = b;
        at += b;
    }
    return nb;
}

static void test_create_seal(void)
{
    uint8_t *docs = malloc(NDOCS_BYTES);
    its_enc *e = its_enc_new(0, 65536);
    its_wshard *w = NULL;
    its_shard *s = NULL;
    its_shard_meta m;
    uint64_t off[64];
    uint32_t cs[64];
    size_t us[64], total = 0;
    char err[256];

    its_test_docs(docs, NDOCS_BYTES, 11, 0);
    snprintf(path, sizeof(path), "%s/rw_seal.its", work_dir);
    remove(path);
    CHECK(its_shard_create(path, 0, NULL, 65536, &w) == 0, "create");
    its_wshard *w2 = NULL;
    CHECK(its_shard_create(path, 0, NULL, 65536, &w2) == ITS_EIO && !w2, "create over a file");
    int nb = write_blocks(w, e, docs, NDOCS_BYTES, 65536, off, cs, us, 64);
    CHECK(nb >= 4, "blocks written: %d", nb);
    CHECK(off[0] == ITS_V2_HEADER_BYTES, "first frame at 80");
    for (int i = 1; i < nb; i++)
        CHECK(off[i] == off[i - 1] + cs[i - 1], "block %d gapless", i);
    CHECK(its_shard_sync(w) == 0, "sync");
    CHECK(its_shard_seal(w) == 0, "seal");
    CHECK(its_shard_open(path, NULL, 0, &s, err, sizeof(err)) == 0, "open sealed: %s", err);
    if (s) {
        its_shard_info(s, &m);
        for (int i = 0; i < nb; i++)
            total += us[i];
        CHECK(m.major == 2 && m.minor == 0 && m.n_blocks == (uint32_t)nb && m.total == total &&
                  m.sep == 0 && m.dict_kind == 0 &&
                  m.flags == (ITS_FLAG_SEP | ITS_FLAG_CHECKSUM | ITS_FLAG_CSIZE),
              "info");
        CHECK(m.docs == its_count_sep(docs, total, 0), "documents counted");
        uint8_t *out = malloc(65536 * 2);
        size_t at = 0;
        for (int i = 0; i < nb; i++) {
            its_block_ref b;
            CHECK(its_shard_block(s, (uint32_t)i, &b) == 0 && b.offset == off[i] &&
                      b.csize == cs[i] && b.usize == us[i],
                  "block %d ref", i);
            CHECK(its_shard_decode(s, dctx, (uint32_t)i, out, 65536 * 2) == 0 &&
                      memcmp(out, docs + at, us[i]) == 0,
                  "block %d decode", i);
            at += us[i];
        }
        CHECK(its_shard_verify(s, dctx, out, 65536 * 2) == 0, "verify");
        free(out);
        its_shard_close(s);
    }
    CHECK(its_shard_reopen(path, NULL, &w, NULL) == ITS_ESEALED, "reopen a sealed shard");
    its_enc_free(e);
    free(docs);
}

static void test_empty_and_nosep(void)
{
    its_wshard *w = NULL;
    its_shard *s = NULL;
    its_shard_meta m;
    its_enc *e = its_enc_new(0, 4096);
    uint8_t buf[3000];
    char err[256];

    snprintf(path, sizeof(path), "%s/rw_empty.its", work_dir);
    remove(path);
    CHECK(its_shard_create(path, ITS_SEP_NONE, NULL, 4096, &w) == 0 && its_shard_seal(w) == 0,
          "empty shard");
    CHECK(its_shard_open(path, NULL, 0, &s, err, sizeof(err)) == 0, "open empty: %s", err);
    if (s) {
        its_shard_info(s, &m);
        CHECK(m.n_blocks == 0 && m.total == 0 && m.sep == ITS_SEP_NONE && !(m.flags & ITS_FLAG_SEP),
              "empty info");
        its_shard_close(s);
    }
    remove(path);
    its_test_docs(buf, sizeof(buf), 3, 256);
    CHECK(its_shard_create(path, ITS_SEP_NONE, NULL, 4096, &w) == 0, "create no-sep");
    CHECK(its_shard_add(w, e, buf, sizeof(buf), 0, 0, NULL, NULL) == 0, "add without separator");
    uint8_t frame[4200];
    int64_t n = its_enc_block(e, buf, 100, NULL, 0, frame, sizeof(frame));
    CHECK(its_shard_append(w, frame, (size_t)n, 100, 1, 0, NULL) == ITS_ESEP, "ndocs without sep");
    CHECK(its_shard_append(w, frame, (size_t)n, 99, 0, 0, NULL) == ITS_EFRAME, "usize mismatch");
    CHECK(its_shard_append(w, frame, (size_t)n - 1, 100, 0, 0, NULL) == ITS_EFRAME, "torn frame");
    CHECK(its_shard_append(w, frame, (size_t)n, 100, 0, 0, NULL) == 0, "append");
    CHECK(its_shard_add(w, e, buf, sizeof(buf), 1, 0, NULL, NULL) == ITS_ELEVEL, "level 1");
    CHECK(its_shard_seal(w) == 0, "seal no-sep");
    its_enc_free(e);
}

static void test_sep_and_dicts(void)
{
    its_wshard *w = NULL;
    its_enc *e = its_enc_new(0, 4096);
    its_dict *rawd = load_dict("its_golden_raw.dict", ITS_DICT_RAW);
    its_dict *zd = load_dict("its_golden_zstd.dict", ITS_DICT_ZSTD);
    uint8_t buf[2000], frame[2100];
    int64_t n = 0;

    its_test_docs(buf, sizeof(buf), 5, 0);
    snprintf(path, sizeof(path), "%s/rw_dict.its", work_dir);
    remove(path);
    CHECK(its_shard_create(path, 0, rawd, 4096, &w) == 0, "create with raw dictionary");
    CHECK(its_shard_add(w, e, buf, sizeof(buf) - 1, 0, 0, NULL, NULL) == ITS_ESEP, "no final sep");
    CHECK(its_shard_add(w, e, buf, sizeof(buf), 0, 0, NULL, NULL) == 0, "whole documents");
    n = its_enc_block(e, buf, sizeof(buf), zd, 0, frame, sizeof(frame));
    CHECK(its_shard_append(w, frame, (size_t)n, sizeof(buf), its_count_sep(buf, sizeof(buf), 0), 0,
                           NULL) == ITS_EDICT_WRONG,
          "frame naming a formatted dictionary in a raw-dictionary shard");
    its_shard_abandon(w);
    w = NULL;
    CHECK(its_shard_reopen(path, NULL, &w, NULL) == ITS_EDICT_MISSING, "reopen without dictionary");
    CHECK(its_shard_reopen(path, zd, &w, NULL) == ITS_EDICT_WRONG, "reopen, other dictionary");
    its_recovery r;
    CHECK(its_shard_reopen(path, rawd, &w, &r) == 0 && r.blocks == 1 && r.bytes_dropped == 0,
          "reopen with its dictionary");
    if (w)
        CHECK(its_shard_seal(w) == 0, "seal after reopen");
    remove(path);
    CHECK(its_shard_create(path, 0, zd, 4096, &w) == 0, "create with formatted dictionary");
    n = its_enc_block(e, buf, sizeof(buf), NULL, 0, frame, sizeof(frame));
    CHECK(its_shard_append(w, frame, (size_t)n, sizeof(buf), its_count_sep(buf, sizeof(buf), 0), 0,
                           NULL) == ITS_EFRAME,
          "frame without the ID in a formatted-dictionary shard");
    CHECK(its_shard_add(w, e, buf, sizeof(buf), 0, 0, NULL, NULL) == 0, "add with formatted");
    CHECK(its_shard_seal(w) == 0, "seal formatted");
    CHECK(its_shard_create(path, 300, NULL, 4096, &w) == ITS_EARG, "separator 300");
    CHECK(its_shard_create(NULL, 0, NULL, 4096, &w) == ITS_EARG, "NULL path");
    its_enc_free(e);
    its_dict_free(rawd);
    its_dict_free(zd);
}

/* Build an open shard of nb blocks, abandoned; returns the block end offsets in ends[]. */
static int open_shard(const char *p, int nb, uint64_t *ends)
{
    uint8_t *docs = malloc(NDOCS_BYTES);
    its_enc *e = its_enc_new(0, 65536);
    its_wshard *w = NULL;
    uint64_t off[64];
    uint32_t cs[64];
    size_t us[64];
    int got = 0;

    its_test_docs(docs, NDOCS_BYTES, 17, 0);
    remove(p);
    if (its_shard_create(p, 0, NULL, 32768, &w) == 0)
        got = write_blocks(w, e, docs, NDOCS_BYTES, 32768, off, cs, us, nb);
    for (int i = 0; i < got; i++)
        ends[i] = off[i] + cs[i];
    its_shard_abandon(w);
    its_enc_free(e);
    free(docs);
    return got;
}

static void reopen_expect(const char *what, uint32_t blocks, uint64_t kept)
{
    its_wshard *w = NULL;
    its_recovery r = {0};
    uint8_t before[32], after[32];

    sha_file(path, kept, before);
    int rc = its_shard_reopen(path, NULL, &w, &r);
    CHECK(rc == 0 && r.blocks == blocks && r.bytes_kept == kept && file_size(path) == (long)kept,
          "%s: rc %s, %u blocks, kept %llu (want %u, %llu)", what, its_error_name(rc), r.blocks,
          (unsigned long long)r.bytes_kept, blocks, (unsigned long long)kept);
    sha_file(path, kept, after);
    CHECK(memcmp(before, after, 32) == 0, "%s: prefix changed", what);
    if (w)
        CHECK(its_shard_seal(w) == 0 && file_size(path) > (long)kept, "%s: seal", what);
}

static void test_recovery(void)
{
    uint64_t ends[64];
    int nb = 0;
    FILE *f = NULL;

    snprintf(path, sizeof(path), "%s/rw_open.its", work_dir);
    nb = open_shard(path, 6, ends);
    CHECK(nb == 6, "open shard of 6 blocks");
    reopen_expect("clean", 6, ends[5]);
    nb = open_shard(path, 6, ends);
    CHECK(truncate(path, (off_t)(ends[5] - 7)) == 0, "tear the last frame");
    reopen_expect("torn last frame", 5, ends[4]);
    nb = open_shard(path, 6, ends);
    f = fopen(path, "r+b");
    if (f) {
        fseek(f, (long)ends[2] - 1, SEEK_SET);   /* last checksum byte of block 2 */
        int c = fgetc(f);
        fseek(f, (long)ends[2] - 1, SEEK_SET);
        fputc(c ^ 0x40, f);
        fclose(f);
    }
    reopen_expect("bad checksum in block 2", 2, ends[1]);
    nb = open_shard(path, 3, ends);
    f = fopen(path, "ab");
    if (f) {
        fwrite("ITSIDX2", 1, 7, f);   /* a torn seal: part of a footer */
        fclose(f);
    }
    reopen_expect("garbage after the frames", 3, ends[2]);
    nb = open_shard(path, 1, ends);
    CHECK(truncate(path, ITS_V2_HEADER_BYTES) == 0, "drop every frame");
    reopen_expect("header only", 0, ITS_V2_HEADER_BYTES);
    nb = open_shard(path, 1, ends);
    CHECK(truncate(path, 40) == 0, "tear the header");
    its_wshard *w = NULL;
    CHECK(its_shard_reopen(path, NULL, &w, NULL) == ITS_EHEADER, "torn header refused");
    {
        char gp[1024];
        size_t glen = 0;
        uint8_t *g = NULL;
        snprintf(gp, sizeof(gp), "%s/its_golden_v1.its", data_dir);
        g = its_test_read(gp, &glen);
        snprintf(path, sizeof(path), "%s/rw_v1.its", work_dir);   /* a copy: reopen writes */
        CHECK(g && its_test_write(path, g, glen) == 0, "copy the v1 golden");
        free(g);
    }
    CHECK(its_shard_reopen(path, NULL, &w, NULL) == ITS_EVERSION, "a v1 shard is not reopened");
    (void)nb;
}

/* Power loss can leave any prefix of an open shard: each cut reopens to the last whole frame. */
static void test_every_truncation(void)
{
    char p2[1024];
    uint8_t docs[1500];
    its_enc *e = its_enc_new(0, 1024);
    its_wshard *w = NULL;
    uint64_t ends[3] = {0};
    size_t len = 0, wrong = 0;
    uint8_t *full = NULL;

    its_test_docs(docs, sizeof(docs), 23, 0);
    snprintf(path, sizeof(path), "%s/rw_trunc_src.its", work_dir);
    snprintf(p2, sizeof(p2), "%s/rw_trunc.its", work_dir);
    remove(path);
    CHECK(its_shard_create(path, 0, NULL, 1024, &w) == 0, "create");
    for (int i = 0, at = 0; w && i < 3; i++) {
        size_t b = its_test_cut(docs + at, sizeof(docs) - (size_t)at, 500, 0);
        uint32_t cs = 0;
        uint64_t off = 0;
        CHECK(its_shard_add(w, e, docs + at, b, 0, 0, &off, &cs) == 0, "add %d", i);
        ends[i] = off + cs;
        at += (int)b;
    }
    its_shard_abandon(w);
    full = its_test_read(path, &len);
    for (size_t k = ITS_V2_HEADER_BYTES; full && k <= len; k++) {
        uint32_t want = (k >= ends[0]) + (k >= ends[1]) + (k >= ends[2]);
        uint64_t kept = want ? ends[want - 1] : ITS_V2_HEADER_BYTES;
        its_recovery r = {0};
        size_t got_len = 0;
        uint8_t *got = NULL;
        w = NULL;
        its_test_write(p2, full, k);
        int rc = its_shard_reopen(p2, NULL, &w, &r);
        its_shard_abandon(w);
        got = its_test_read(p2, &got_len);
        if (rc || r.blocks != want || r.bytes_kept != kept || got_len != kept ||
            memcmp(got, full, (size_t)kept) != 0)
            wrong++;
        free(got);
    }
    CHECK(wrong == 0, "%zu of %zu truncations recovered wrongly", wrong,
          len - ITS_V2_HEADER_BYTES + 1);
    free(full);
    its_enc_free(e);
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: test_its_shard_rw DATA_DIR WORK_DIR\n");
        return 2;
    }
    data_dir = argv[1];
    work_dir = argv[2];
    dctx = its_zstd_ctx_new();
    test_create_seal();
    test_empty_and_nosep();
    test_sep_and_dicts();
    test_recovery();
    test_every_truncation();
    its_zstd_ctx_free(dctx);
    printf("test_its_shard_rw: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
