/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_container.c
 * @brief  IngotTS v2 container: sha256 vectors, dictionaries, level-0 frames, the v2 frame rules,
 *         golden v1 and v2 shards (decode, byte-identical rewrite, major 3 refused, minor 1 read),
 *         every single-bit flip of header, index and footer caught, every truncation refused.
 *         Output buffers are exact-size heap blocks, so ASan catches any overrun.
 *
 *   test_its_container DATA_DIR WORK_DIR    (DATA_DIR = ingot/tests/data)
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
#include "ingot/tests/its_test_util.h"

static its_zstd_ctx *dctx;
static const char *data_dir, *work_dir;

static uint8_t *data_file(const char *name, size_t *len)
{
    char path[1024];
    uint8_t *p = NULL;

    snprintf(path, sizeof(path), "%s/%s", data_dir, name);
    p = its_test_read(path, len);
    CHECK(p != NULL, "cannot read %s", path);
    return p;
}

static its_dict *load_dict(const char *name, int kind)
{
    size_t len = 0;
    uint8_t *buf = data_file(name, &len);
    its_dict *d = NULL;
    int rc = buf ? its_dict_new(buf, len, kind, 0, &d) : ITS_EARG;

    CHECK(rc == 0, "dictionary %s: %s", name, its_error_name(rc));
    free(buf);
    return d;
}

static void test_sha256(void)
{
    static const struct { const char *msg; const char *hex; } v[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
    };
    uint8_t h[32];
    char hex[65];

    for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) {
        its_sha256(v[i].msg, strlen(v[i].msg), h);
        its_test_hex(h, 32, hex);
        CHECK(strcmp(hex, v[i].hex) == 0, "sha256 vector %zu: %s", i, hex);
    }
    uint8_t *a = malloc(1000000);
    memset(a, 'a', 1000000);
    its_sha256(a, 1000000, h);
    its_test_hex(h, 32, hex);
    CHECK(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0,
          "sha256 of a million a: %s", hex);
    /* the 55- and 64-byte padding edges (values from an independent sha256 tool) */
    its_sha256(a, 55, h);
    its_test_hex(h, 32, hex);
    CHECK(strcmp(hex, "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318") == 0,
          "sha256 of 55 a: %s", hex);
    its_sha256(a, 64, h);
    its_test_hex(h, 32, hex);
    CHECK(strcmp(hex, "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb") == 0,
          "sha256 of 64 a: %s", hex);
    free(a);
}

static void test_error_names(void)
{
    for (int c = -1; c >= -18; c--)
        CHECK(strcmp(its_error_name(c), "unknown error") != 0, "no name for %d", c);
    for (int c = ITS_EVERSION; c >= ITS_EARG; c--)
        CHECK(strcmp(its_error_name(c), "unknown error") != 0, "no name for %d", c);
    CHECK(strcmp(its_error_name(-99), "unknown error") == 0, "-99 has a name");
}

static void test_dicts(void)
{
    uint8_t raw[4096], h[32];
    its_dict *d = NULL;

    its_test_docs(raw, sizeof(raw), 7, 256);
    CHECK(its_dict_new(raw, sizeof(raw), ITS_DICT_RAW, -1, &d) == 0, "raw dictionary");
    its_sha256(raw, sizeof(raw), h);
    CHECK(d && memcmp(its_dict_sha256(d), h, 32) == 0, "raw dictionary sha256");
    CHECK(d && its_dict_kind(d) == ITS_DICT_RAW && its_dict_id(d) == 0, "raw kind and id");
    its_dict_free(d);
    d = NULL;
    its_put32(raw, ITS_ZSTD_DICT_MAGIC);
    CHECK(its_dict_new(raw, sizeof(raw), ITS_DICT_RAW, 0, &d) == ITS_EDICT_MAGIC && !d,
          "raw dictionary with the formatted magic refused");
    CHECK(its_dict_new(raw, 0, ITS_DICT_RAW, 0, &d) == ITS_EDICT_SIZE, "empty raw dictionary");
    CHECK(its_dict_new(raw + 4, sizeof(raw) - 4, ITS_DICT_ZSTD, 0, &d) == ITS_ZSTD_EDICT_BAD,
          "kind 1 without the magic");
    CHECK(its_dict_new(raw, sizeof(raw), 0, 0, &d) == ITS_EARG, "kind 0");
    CHECK(its_dict_new(raw, sizeof(raw), 3, 0, &d) == ITS_EARG, "kind 3");
    CHECK(its_dict_new(raw + 4, 100, ITS_DICT_RAW, 3, &d) == ITS_EARG, "max_level 3");
    CHECK(its_dict_new(raw + 4, 100, ITS_DICT_RAW, -2, &d) == ITS_EARG, "max_level -2");
    CHECK(its_dict_new(NULL, 100, ITS_DICT_RAW, 0, &d) == ITS_EARG, "NULL buffer");
    uint8_t *big = calloc(1, ITS_DICT_MAX + 1);
    CHECK(its_dict_new(big, ITS_DICT_MAX + 1, ITS_DICT_RAW, 0, &d) == ITS_EDICT_SIZE, "8 MiB + 1");
    CHECK(its_dict_new(big, ITS_DICT_MAX, ITS_DICT_RAW, 0, &d) == 0, "8 MiB raw dictionary");
    its_dict_free(d);
    free(big);
    d = load_dict("its_golden_zstd.dict", ITS_DICT_ZSTD);
    CHECK(d && its_dict_kind(d) == ITS_DICT_ZSTD && its_dict_id(d) != 0, "formatted kind and id");
    its_dict_free(d);
}

/* Expected level-0 frame size for len bytes and an ID field of did bytes. */
static size_t raw_frame_size(size_t len, size_t did)
{
    size_t fcs = len < 256 ? 1 : len < 65792 ? 2 : 4;
    size_t blocks = len == 0 ? 1 : (len + ITS_FORMAT_BLOCK - 1) / ITS_FORMAT_BLOCK;

    return 4 + 1 + did + fcs + 3 * blocks + len + 4;
}

static void roundtrip0(its_enc *e, const uint8_t *src, size_t len, const its_dict *d, size_t did)
{
    size_t cap = its_enc_bound(len);
    uint8_t *frame = malloc(cap), *out = malloc(len ? len : 1);
    int64_t n = its_enc_block(e, src, len, d, ITS_LEVEL_RAW, frame, cap);
    its_zstd_frame_info fi;

    CHECK(n > 0 && (size_t)n == raw_frame_size(len, did), "level 0, %zu bytes: frame %lld", len,
          (long long)n);
    if (n > 0) {
        CHECK(its_zstd_frame_header(frame, (size_t)n, &fi) == 0 && fi.checksum &&
                  fi.content_size == len && fi.window_size == len && fi.dict_id == its_dict_id(d),
              "level 0, %zu bytes: frame header", len);
        CHECK(its_block_decode(dctx, frame, (size_t)n, d, len ? out : NULL, len) == 0 &&
                  memcmp(out, src, len) == 0,
              "level 0, %zu bytes: decode", len);
        CHECK(its_enc_block(e, src, len, d, ITS_LEVEL_RAW, frame, (size_t)n - 1) == ITS_EDST,
              "level 0, %zu bytes: one byte short", len);
    }
    free(frame);
    free(out);
}

static void test_level0(void)
{
    static const size_t sizes[] = {0, 1, 255, 256, 65791, 65792, (128u << 10) - 1, 128u << 10,
                                   (128u << 10) + 1, (1u << 20) + 3};
    size_t max = (1u << 20) + 3;
    uint8_t *src = malloc(max);
    its_enc *e = its_enc_new(ITS_LEVEL_RAW, max);
    its_dict *rawd = load_dict("its_golden_raw.dict", ITS_DICT_RAW);
    its_dict *zd = load_dict("its_golden_zstd.dict", ITS_DICT_ZSTD);
    uint32_t id = its_dict_id(zd);

    its_test_docs(src, max, 1, 256);
    CHECK(e != NULL, "its_enc_new");
    for (size_t i = 0; e && i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        roundtrip0(e, src, sizes[i], NULL, 0);
        roundtrip0(e, src, sizes[i], rawd, 0);
        roundtrip0(e, src, sizes[i], zd, id < 256 ? 1 : id < 65536 ? 2 : 4);
    }
    CHECK(its_enc_bound(0) == 21 && its_enc_bound(128u << 10) == (128u << 10) + 21 &&
              its_enc_bound((128u << 10) + 1) == (128u << 10) + 25,
          "its_enc_bound");
    uint8_t frame[64];
    CHECK(its_enc_block(e, src, max + 1, NULL, 0, frame, 64) == ITS_ETOOBIG, "over block_max");
    CHECK(its_enc_block(e, src, 10, NULL, ITS_LEVEL_FAST, frame, 64) == ITS_ELEVEL, "level 1");
    CHECK(its_enc_block(e, src, 10, NULL, ITS_LEVEL_HIGH, frame, 64) == ITS_ELEVEL, "level 2");
    CHECK(its_enc_block(e, src, 10, NULL, 3, frame, 64) == ITS_ELEVEL, "level 3");
    CHECK(its_enc_block(e, src, 10, NULL, -1, frame, 64) == ITS_ELEVEL, "level -1");
    CHECK(its_enc_block(e, NULL, 10, NULL, 0, frame, 64) == ITS_EARG, "NULL source");
    CHECK(its_enc_block(e, src, 10, NULL, 0, NULL, 64) == ITS_EARG, "NULL destination");
    CHECK(its_enc_new(3, 100) == NULL && its_enc_new(-1, 100) == NULL, "max_level out of range");
    CHECK(its_enc_new(0, ITS_BLOCK_MAX + 1) == NULL, "block_max over 16 MiB");
    its_enc_free(e);
    its_dict_free(rawd);
    its_dict_free(zd);
    free(src);
}

/* A level-0 frame of "hello" with no dictionary, to mutate. */
static size_t hello_frame(uint8_t *frame, size_t cap)
{
    its_enc *e = its_enc_new(0, 64);
    int64_t n = its_enc_block(e, "hello", 5, NULL, 0, frame, cap);

    its_enc_free(e);
    return n > 0 ? (size_t)n : 0;
}

static void test_block_rules(void)
{
    uint8_t f[64], g[128], out[8];
    size_t n = hello_frame(f, sizeof(f));
    its_dict *rawd = load_dict("its_golden_raw.dict", ITS_DICT_RAW);
    its_dict *zd = load_dict("its_golden_zstd.dict", ITS_DICT_ZSTD);

    CHECK(n == 18, "hello frame is %zu bytes", n);
    CHECK(its_block_decode(dctx, f, n, NULL, out, 5) == 0 && memcmp(out, "hello", 5) == 0, "hello");
    CHECK(its_block_decode(dctx, f, n, rawd, out, 5) == 0, "raw dictionary on a no-ID frame");
    CHECK(its_block_decode(dctx, f, n, zd, out, 5) == ITS_EFRAME, "kind 1 needs the ID field");
    CHECK(its_block_decode(dctx, f, n, NULL, out, 4) == ITS_EFRAME, "usize below content size");
    CHECK(its_block_decode(dctx, f, n, NULL, out, 6) == ITS_EFRAME, "usize above content size");
    CHECK(its_block_decode(dctx, f, n - 1, NULL, out, 5) == ITS_EFRAME, "csize one short");
    memcpy(g, f, n);
    g[n] = 0;
    CHECK(its_block_decode(dctx, g, n + 1, NULL, out, 5) == ITS_EFRAME, "trailing byte");
    memcpy(g + n, f, n);
    CHECK(its_block_decode(dctx, g, 2 * n, NULL, out, 5) == ITS_EFRAME, "two frames");
    memcpy(g, f, n);
    g[4] &= (uint8_t)~0x04;   /* checksum flag off; drop the 4 checksum bytes */
    CHECK(its_block_decode(dctx, g, n - 4, NULL, out, 5) == ITS_EFRAME, "no checksum flag");
    /* not single segment: FHD 0x04 + window descriptor (2^10) + 3-byte raw block + checksum */
    const uint8_t multi[] = {0x28, 0xB5, 0x2F, 0xFD, 0x04, 0x00, 0x29, 0x00, 0x00,
                             'h', 'e', 'l', 'l', 'o', f[n - 4], f[n - 3], f[n - 2], f[n - 1]};
    CHECK(its_block_decode(dctx, multi, sizeof(multi), NULL, out, 5) == ITS_EFRAME,
          "window descriptor (no single segment)");
    /* ID field present (1 byte, ID 7): FHD 0x25 */
    uint8_t named[32] = {0x28, 0xB5, 0x2F, 0xFD, 0x25, 0x07};
    memcpy(named + 6, f + 5, n - 5);
    CHECK(its_block_decode(dctx, named, n + 1, NULL, out, 5) == ITS_EDICT_MISSING, "names ID 7");
    CHECK(its_block_decode(dctx, named, n + 1, rawd, out, 5) == ITS_EDICT_WRONG, "raw for ID 7");
    CHECK(its_block_decode(dctx, named, n + 1, zd, out, 5) == ITS_EDICT_WRONG, "other ID");
    memcpy(g, f, n);
    g[n - 1] ^= 1;
    CHECK(its_block_decode(dctx, g, n, NULL, out, 5) == ITS_ZSTD_ECHECKSUM, "bad checksum");
    CHECK(its_block_decode(dctx, f, n, NULL, NULL, 5) == ITS_EARG, "NULL destination");
    CHECK(its_block_decode(NULL, f, n, NULL, out, 5) == ITS_EARG, "NULL context");
    CHECK(its_block_decode(dctx, f, n, NULL, out, ITS_BLOCK_MAX + 1u) == ITS_ETOOBIG, "16 MiB + 1");
    /* skippable frame */
    const uint8_t skip[] = {0x50, 0x2A, 0x4D, 0x18, 0x01, 0x00, 0x00, 0x00, 'x'};
    CHECK(its_block_decode(dctx, skip, sizeof(skip), NULL, out, 0) == ITS_EFRAME, "skippable");
    its_dict_free(rawd);
    its_dict_free(zd);
}

/* Open in memory, then verify; the shard is closed again.  Returns the first error. */
static int open_verify(const uint8_t *buf, size_t len, its_dict *const *dicts, int n)
{
    its_shard *s = NULL;
    its_shard_meta m;
    char err[256];
    int rc = its_shard_open_mem(buf, len, dicts, n, &s, err, sizeof(err));

    if (rc)
        return rc;
    its_shard_info(s, &m);
    size_t cap = 1;
    for (uint32_t i = 0; i < m.n_blocks; i++) {
        its_block_ref b;
        if (its_shard_block(s, i, &b) == 0 && b.usize > cap)
            cap = b.usize;
    }
    uint8_t *scratch = malloc(cap);
    rc = its_shard_verify(s, dctx, scratch, cap);
    free(scratch);
    its_shard_close(s);
    return rc;
}

/* Decode a sealed shard file block by block and compare with the golden payload. */
static void check_golden(const char *name, its_dict *const *dicts, int n, unsigned major,
                         const uint8_t *payload, size_t plen)
{
    char path[1024], err[256];
    its_shard *s = NULL;
    its_shard_meta m;
    size_t at = 0;
    int rc = 0;

    snprintf(path, sizeof(path), "%s/%s", data_dir, name);
    rc = its_shard_open(path, dicts, n, &s, err, sizeof(err));
    CHECK(rc == 0, "%s: open %s (%s)", name, its_error_name(rc), err);
    if (rc)
        return;
    its_shard_info(s, &m);
    CHECK(m.major == major && m.total == plen && m.sep == 0 && m.n_blocks >= 3, "%s: info", name);
    for (uint32_t i = 0; i < m.n_blocks; i++) {
        its_block_ref b;
        uint8_t *out = NULL;
        rc = its_shard_block(s, i, &b);
        out = malloc(b.usize ? b.usize : 1);
        CHECK(rc == 0 && its_shard_decode(s, dctx, i, out, b.usize) == 0 && at + b.usize <= plen &&
                  memcmp(out, payload + at, b.usize) == 0,
              "%s: block %u", name, i);
        if (b.usize)
            CHECK(its_shard_decode(s, dctx, i, out, b.usize - 1) == ITS_EDST, "%s: short dst",
                  name);
        at += b.usize;
        free(out);
    }
    CHECK(at == plen, "%s: decoded %zu of %zu", name, at, plen);
    its_block_ref b;
    CHECK(its_shard_block(s, m.n_blocks, &b) == ITS_EARG, "%s: block past the end", name);
    its_shard_close(s);
}

/* Every single-bit flip in [from, to) must make open or verify fail; prints nothing on success. */
static void flips(const char *name, const uint8_t *buf, size_t len, size_t from, size_t to,
                  its_dict *const *dicts, int n)
{
    uint8_t *m = malloc(len);
    size_t missed = 0, tried = 0;

    memcpy(m, buf, len);
    for (size_t i = from; i < to; i++) {
        for (int bit = 0; bit < 8; bit++) {
            m[i] ^= (uint8_t)(1u << bit);
            tried++;
            if (open_verify(m, len, dicts, n) == 0) {
                if (missed++ < 5)
                    printf("  %s: flip of byte %zu bit %d not caught\n", name, i, bit);
            }
            m[i] ^= (uint8_t)(1u << bit);
        }
    }
    CHECK(missed == 0, "%s: %zu of %zu flips in [%zu, %zu) not caught", name, missed, tried, from,
          to);
    free(m);
}

static void truncations(const char *name, const uint8_t *buf, size_t len, its_dict *const *dicts,
                        int n)
{
    size_t passed = 0;

    for (size_t k = 0; k < len; k++)
        if (open_verify(buf, k, dicts, n) == 0)
            passed++;
    CHECK(passed == 0, "%s: %zu truncations opened", name, passed);
}

/* Golden v2 shards: rewrite from the payload at level 0 must give the same bytes, the header's
 * writer_version aside (the goldens keep the version that wrote them, 1; level 0 never changed). */
static void check_rewrite(const char *name, const its_dict *d, const uint8_t *payload, size_t plen)
{
    char path[1024];
    size_t glen = 0, wlen = 0, at = 0;
    uint8_t *golden = data_file(name, &glen), *mine = NULL;
    its_wshard *w = NULL;
    its_enc *e = its_enc_new(0, 4096);
    int rc = 0;

    snprintf(path, sizeof(path), "%s/rewrite.its", work_dir);
    remove(path);
    rc = its_shard_create(path, 0, d, 4096, &w);
    while (rc == 0 && at < plen) {
        size_t b = its_test_cut(payload + at, plen - at, 4096, 0);
        rc = its_shard_add(w, e, payload + at, b, ITS_LEVEL_RAW, ITS_SYNC_NONE, NULL, NULL);
        at += b;
    }
    if (w)
        rc = rc ? rc : its_shard_seal(w);
    mine = its_test_read(path, &wlen);
    if (golden && glen >= ITS_V2_HEADER_BYTES) {
        its_put16(golden + 26, ITS_WRITER_VERSION);
        its_put32(golden + 76, its_check32(golden, 76));
    }
    CHECK(rc == 0 && golden && mine && wlen == glen && memcmp(mine, golden, glen) == 0,
          "%s: level-0 rewrite differs from the golden file (%s)", name, its_error_name(rc));
    its_enc_free(e);
    free(golden);
    free(mine);
}

/* Re-check a header after an edit (keeps the check valid), then expect rc from open. */
static void edit_header(const uint8_t *buf, size_t len, its_dict *const *dicts, int n,
                        void (*edit)(uint8_t *), int want, const char *what)
{
    uint8_t *m = malloc(len);

    memcpy(m, buf, len);
    edit(m);
    its_put32(m + 76, its_check32(m, 76));
    CHECK(open_verify(m, len, dicts, n) == want, "%s: got %s", what,
          its_error_name(open_verify(m, len, dicts, n)));
    free(m);
}

static void major3(uint8_t *h) { its_put16(h + 8, 3); }
static void minor1(uint8_t *h)
{
    its_put16(h + 10, 1);
    its_put32(h + 16, its_get32(h + 16) | (1u << 20));   /* unknown minor flag */
    its_put32(h + 36, 0xDEADBEEF);                        /* reserved, not checked above minor 0 */
}
static void major_flag(uint8_t *h) { its_put32(h + 16, its_get32(h + 16) | (1u << 4)); }
static void no_checksum_flag(uint8_t *h)
{
    its_put32(h + 16, its_get32(h + 16) & ~ITS_FLAG_CHECKSUM);
}
static void reserved0(uint8_t *h) { its_put32(h + 72, 1); }

static void test_goldens(void)
{
    size_t plen = 0, l1 = 0, l2 = 0, l2r = 0, l2z = 0;
    uint8_t *payload = data_file("its_golden.txt", &plen);
    its_dict *rawd = load_dict("its_golden_raw.dict", ITS_DICT_RAW);
    its_dict *zd = load_dict("its_golden_zstd.dict", ITS_DICT_ZSTD);
    its_dict *both[2] = {rawd, zd};
    uint8_t *v1 = data_file("its_golden_v1.its", &l1), *v2 = data_file("its_golden_v2.its", &l2);
    uint8_t *v2r = data_file("its_golden_v2_raw.its", &l2r);
    uint8_t *v2z = data_file("its_golden_v2_zstd.its", &l2z);

    if (!payload || !v1 || !v2 || !v2r || !v2z || !rawd || !zd)
        goto done;
    check_golden("its_golden_v1.its", both, 2, 1, payload, plen);
    check_golden("its_golden_v2.its", NULL, 0, 2, payload, plen);
    check_golden("its_golden_v2_raw.its", both, 2, 2, payload, plen);
    check_golden("its_golden_v2_zstd.its", both, 2, 2, payload, plen);
    check_rewrite("its_golden_v2.its", NULL, payload, plen);
    check_rewrite("its_golden_v2_raw.its", rawd, payload, plen);
    check_rewrite("its_golden_v2_zstd.its", zd, payload, plen);
    CHECK(open_verify(v1, l1, NULL, 0) == ITS_EDICT_MISSING, "v1 without its dictionary");
    CHECK(open_verify(v1, l1, &rawd, 1) == ITS_EDICT_MISSING, "v1 with a raw dictionary");
    CHECK(open_verify(v2r, l2r, &zd, 1) == ITS_EDICT_MISSING, "v2 raw with another dictionary");
    CHECK(open_verify(v2z, l2z, NULL, 0) == ITS_EDICT_MISSING, "v2 zstd without its dictionary");
    edit_header(v2, l2, NULL, 0, major3, ITS_EVERSION, "major 3");
    edit_header(v2, l2, NULL, 0, minor1, 0, "minor 1 with an unknown minor flag");
    edit_header(v2, l2, NULL, 0, major_flag, ITS_EHEADER, "unknown major flag");
    edit_header(v2, l2, NULL, 0, no_checksum_flag, ITS_EHEADER, "checksum flag clear");
    edit_header(v2, l2, NULL, 0, reserved0, ITS_EHEADER, "reserved field at minor 0");
    {
        /* header and footer name the same sha256 but the header says kind 1 for a raw file */
        uint8_t *m = malloc(l2r);
        memcpy(m, v2r, l2r);
        its_put32(m + 28, ITS_DICT_ZSTD);
        its_put32(m + 32, 99);
        its_put32(m + 76, its_check32(m, 76));
        its_put32(m + l2r - 60, ITS_DICT_ZSTD);   /* the footer says the same */
        its_put32(m + l2r - 56, 99);
        its_put32(m + l2r - 4, its_check32(m + l2r - 96, 92));
        CHECK(open_verify(m, l2r, both, 2) == ITS_EDICT_KIND, "same sha256, other kind");
        free(m);
    }
    {
        /* one document moved between index entries: sums unchanged, so only the index checksum
           catches it at open (before any decode) */
        uint8_t *m = malloc(l2);
        its_shard *s = NULL;
        size_t ix = l2 - ITS_V2_FOOTER_BYTES - (size_t)its_get32(v2 + l2 - 64) * ITS_INDEX_ENTRY;
        memcpy(m, v2, l2);
        its_put32(m + ix + 16, its_get32(m + ix + 16) - 1);
        its_put32(m + ix + 24 + 16, its_get32(m + ix + 24 + 16) + 1);
        CHECK(its_shard_open_mem(m, l2, NULL, 0, &s, NULL, 0) == ITS_EINDEX, "index edit at open");
        its_shard_close(s);
        free(m);
    }
    uint32_t n1 = its_get32(v1 + l1 - 16), n2 = its_get32(v2 + l2 - 64);
    flips("v1", v1, l1, 0, ITS_V1_HEADER_BYTES, both, 2);
    flips("v1", v1, l1, l1 - ITS_V1_FOOTER_BYTES - (size_t)n1 * ITS_INDEX_ENTRY, l1, both, 2);
    flips("v2", v2, l2, 0, ITS_V2_HEADER_BYTES, NULL, 0);
    flips("v2", v2, l2, l2 - ITS_V2_FOOTER_BYTES - (size_t)n2 * ITS_INDEX_ENTRY, l2, NULL, 0);
    flips("v2 raw", v2r, l2r, 0, ITS_V2_HEADER_BYTES, both, 2);
    uint32_t nz = its_get32(v2z + l2z - 64);
    size_t ix2 = l2 - ITS_V2_FOOTER_BYTES - (size_t)n2 * ITS_INDEX_ENTRY;
    flips("v2 zstd", v2z, l2z, l2z - ITS_V2_FOOTER_BYTES - (size_t)nz * ITS_INDEX_ENTRY, l2z, both,
          2);
    flips("v2 frames", v2, l2, ITS_V2_HEADER_BYTES, ix2, NULL, 0);
    truncations("v1", v1, l1, both, 2);
    truncations("v2", v2, l2, NULL, 0);
done:
    its_dict_free(rawd);
    its_dict_free(zd);
    free(payload);
    free(v1);
    free(v2);
    free(v2r);
    free(v2z);
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: test_its_container DATA_DIR WORK_DIR\n");
        return 2;
    }
    data_dir = argv[1];
    work_dir = argv[2];
    dctx = its_zstd_ctx_new();
    test_sha256();
    test_error_names();
    test_dicts();
    test_level0();
    test_block_rules();
    test_goldens();
    its_zstd_ctx_free(dctx);
    printf("test_its_container: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
