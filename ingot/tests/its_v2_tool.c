/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_v2_tool.c
 * @brief  IngotTS v2 test tool: makes the golden shards and the inputs of the CLI-oracle checks.
 *
 *   its_v2_tool gen-docs SIZE SEED SEP OUT        deterministic documents (SEP 0-255, 256 = none)
 *   its_v2_tool enc0 IN OUT [DICT KIND]           one level-0 frame of IN (KIND 1 formatted, 2 raw)
 *   its_v2_tool pack0 IN OUT BLOCK SEP [DICT KIND] v2 shard at level 0, blocks cut at document ends
 *   its_v2_tool unpack SHARD OUT [DICT KIND]...   decode a sealed v1/v2 shard (verified)
 *   its_v2_tool frames SHARD OUT                  the frames of a sealed v2 shard, back to back
 *   its_v2_tool cut IN BLOCK SEP PREFIX           blocks as files PREFIX.000, PREFIX.001, ...
 *   its_v2_tool mkv1 OUT SEP DICT_ID RAW FRAME [RAW FRAME]...   v1 shard from foreign frames
 *   its_v2_tool sha256 FILE...                    sha256 and name, like sha256sum
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/ingotts/its_container_internal.h"
#define ITS_TEST_NO_CHECK
#include "ingot/tests/its_test_util.h"

static int fail(const char *what, int rc)
{
    fprintf(stderr, "its_v2_tool: %s: %s\n", what, rc ? its_error_name(rc) : "failed");
    return 1;
}

static its_dict *dict_arg(const char *path, const char *kind)
{
    size_t len = 0;
    uint8_t *buf = its_test_read(path, &len);
    its_dict *d = NULL;
    int rc = buf ? its_dict_new(buf, len, atoi(kind), 0, &d) : ITS_EIO;

    if (rc)
        fail(path, rc);
    free(buf);
    return d;
}

static int cmd_gen(size_t n, uint64_t seed, int sep, const char *out)
{
    uint8_t *buf = malloc(n ? n : 1);
    int rc = 0;

    its_test_docs(buf, n, seed, sep);
    rc = its_test_write(out, buf, n);
    free(buf);
    return rc ? fail(out, ITS_EIO) : 0;
}

static int cmd_enc0(const char *in, const char *out, its_dict *d)
{
    size_t len = 0;
    uint8_t *src = its_test_read(in, &len), *dst = NULL;
    its_enc *e = its_enc_new(0, len);
    int64_t n = 0;

    if (!src || !e)
        return fail(in, ITS_EARG);
    dst = malloc(its_enc_bound(len));
    n = its_enc_block(e, src, len, d, 0, dst, its_enc_bound(len));
    if (n < 0 || its_test_write(out, dst, (size_t)n))
        return fail(out, n < 0 ? (int)n : ITS_EIO);
    its_enc_free(e);
    free(src);
    free(dst);
    return 0;
}

static int cmd_pack0(const char *in, const char *out, size_t block, int sep, its_dict *d)
{
    size_t len = 0, at = 0;
    uint8_t *src = its_test_read(in, &len);
    its_enc *e = its_enc_new(0, block);
    its_wshard *w = NULL;
    int rc = src && e ? its_shard_create(out, sep, d, (uint32_t)block, &w) : ITS_EARG;

    while (rc == 0 && at < len) {
        size_t b = its_test_cut(src + at, len - at, block, sep);
        rc = b > block ? ITS_ETOOBIG
                       : its_shard_add(w, e, src + at, b, 0, ITS_SYNC_NONE, NULL, NULL);
        at += b;
    }
    if (w)
        rc = rc ? (its_shard_abandon(w), rc) : its_shard_seal(w);
    its_enc_free(e);
    free(src);
    return rc ? fail(out, rc) : 0;
}

static int cmd_unpack(const char *in, const char *out, its_dict **dicts, int nd)
{
    its_shard *s = NULL;
    its_shard_meta m;
    its_zstd_ctx *ctx = its_zstd_ctx_new();
    char err[256];
    FILE *f = NULL;
    uint8_t *buf = malloc(ITS_BLOCK_MAX);
    int rc = its_shard_open(in, dicts, nd, &s, err, sizeof(err));

    if (rc) {
        fprintf(stderr, "its_v2_tool: %s\n", err);
        return 1;
    }
    its_shard_info(s, &m);
    rc = its_shard_verify(s, ctx, buf, ITS_BLOCK_MAX);
    f = rc ? NULL : fopen(out, "wb");
    for (uint32_t i = 0; f && !rc && i < m.n_blocks; i++) {
        its_block_ref b;
        rc = its_shard_block(s, i, &b);
        rc = rc ? rc : its_shard_decode(s, ctx, i, buf, ITS_BLOCK_MAX);
        if (!rc && fwrite(buf, 1, b.usize, f) != b.usize)
            rc = ITS_EIO;
    }
    if (f && fclose(f) != 0)
        rc = ITS_EIO;
    its_shard_close(s);
    its_zstd_ctx_free(ctx);
    free(buf);
    return rc || !f ? fail(in, rc ? rc : ITS_EIO) : 0;
}

static int cmd_frames(const char *in, const char *out)
{
    size_t len = 0;
    uint8_t *buf = its_test_read(in, &len);
    its_header h;

    if (!buf || its_header_parse(buf, len, &h) || h.major != 2 || !its_is_sealed(buf, len))
        return fail(in, ITS_EHEADER);
    uint64_t idx = its_get64(buf + len - ITS_V2_FOOTER_BYTES + 8);
    int rc = its_test_write(out, buf + ITS_V2_HEADER_BYTES, (size_t)idx - ITS_V2_HEADER_BYTES);
    free(buf);
    return rc ? fail(out, ITS_EIO) : 0;
}

static int cmd_cut(const char *in, size_t block, int sep, const char *prefix)
{
    size_t len = 0, at = 0;
    uint8_t *src = its_test_read(in, &len);
    char name[1024];

    for (int k = 0; src && at < len; k++) {
        size_t b = its_test_cut(src + at, len - at, block, sep);
        snprintf(name, sizeof(name), "%s.%03d", prefix, k);
        if (its_test_write(name, src + at, b))
            return fail(name, ITS_EIO);
        at += b;
    }
    free(src);
    return src ? 0 : fail(in, ITS_EIO);
}

/* v1 layout: header 16 (magic, u32 1, u32 sep) | frames | index | footer 32. */
static int cmd_mkv1(const char *out, int sep, uint32_t dict_id, char **pairs, int n)
{
    FILE *f = fopen(out, "wb");
    uint8_t hdr[ITS_V1_HEADER_BYTES], foot[ITS_V1_FOOTER_BYTES], *index = calloc((size_t)n, 24);
    uint64_t off = ITS_V1_HEADER_BYTES, total = 0;
    int rc = f && index ? 0 : ITS_EIO;

    memcpy(hdr, its_magic_header, 8);
    its_put32(hdr + 8, 1);
    its_put32(hdr + 12, (uint32_t)sep);
    if (!rc && fwrite(hdr, 1, sizeof(hdr), f) != sizeof(hdr))
        rc = ITS_EIO;
    for (int i = 0; !rc && i < n; i++) {
        size_t rl = 0, fl = 0;
        uint8_t *raw = its_test_read(pairs[2 * i], &rl), *fr = its_test_read(pairs[2 * i + 1], &fl);
        its_entry e = {off, (uint32_t)fl, (uint32_t)rl, its_count_sep(raw, rl, sep)};
        if (!raw || !fr || fwrite(fr, 1, fl, f) != fl)
            rc = ITS_EIO;
        its_entry_encode(&e, index + 24 * (size_t)i);
        off += fl;
        total += rl;
        free(raw);
        free(fr);
    }
    memcpy(foot, its_magic_footer1, 8);
    its_put64(foot + 8, off);
    its_put32(foot + 16, (uint32_t)n);
    its_put32(foot + 20, dict_id);
    its_put64(foot + 24, total);
    if (!rc && (fwrite(index, 24, (size_t)n, f) != (size_t)n || fwrite(foot, 1, 32, f) != 32))
        rc = ITS_EIO;
    if (f && fclose(f) != 0)
        rc = ITS_EIO;
    free(index);
    return rc ? fail(out, rc) : 0;
}

static int cmd_sha256(char **files, int n)
{
    for (int i = 0; i < n; i++) {
        size_t len = 0;
        uint8_t *buf = its_test_read(files[i], &len), h[32];
        char hex[65];
        if (!buf)
            return fail(files[i], ITS_EIO);
        its_sha256(buf, len, h);
        its_test_hex(h, 32, hex);
        printf("%s  %s\n", hex, files[i]);
        free(buf);
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";

    if (!strcmp(c, "gen-docs") && argc == 6)
        return cmd_gen(strtoull(argv[2], NULL, 10), strtoull(argv[3], NULL, 10), atoi(argv[4]),
                       argv[5]);
    if (!strcmp(c, "enc0") && (argc == 4 || argc == 6))
        return cmd_enc0(argv[2], argv[3], argc == 6 ? dict_arg(argv[4], argv[5]) : NULL);
    if (!strcmp(c, "pack0") && (argc == 6 || argc == 8))
        return cmd_pack0(argv[2], argv[3], strtoull(argv[4], NULL, 10), atoi(argv[5]),
                         argc == 8 ? dict_arg(argv[6], argv[7]) : NULL);
    if (!strcmp(c, "unpack") && argc >= 4 && argc % 2 == 0) {
        its_dict *d[8];
        int nd = 0;
        for (int i = 4; i + 1 < argc && nd < 8; i += 2)
            if (!(d[nd++] = dict_arg(argv[i], argv[i + 1])))
                return 1;
        return cmd_unpack(argv[2], argv[3], d, nd);
    }
    if (!strcmp(c, "frames") && argc == 4)
        return cmd_frames(argv[2], argv[3]);
    if (!strcmp(c, "cut") && argc == 6)
        return cmd_cut(argv[2], strtoull(argv[3], NULL, 10), atoi(argv[4]), argv[5]);
    if (!strcmp(c, "mkv1") && argc >= 7 && argc % 2 == 1)
        return cmd_mkv1(argv[2], atoi(argv[3]), (uint32_t)strtoul(argv[4], NULL, 0), argv + 5,
                        (argc - 5) / 2);
    if (!strcmp(c, "sha256") && argc >= 3)
        return cmd_sha256(argv + 2, argc - 2);
    fprintf(stderr, "usage: its_v2_tool gen-docs|enc0|pack0|unpack|frames|cut|mkv1|sha256 ... "
                    "(see its_v2_tool.c)\n");
    return 2;
}
