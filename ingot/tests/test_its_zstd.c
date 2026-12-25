/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_zstd.c
 * @brief  IngotTS Zstandard decoder: hand-made frames (every error path the format names), then
 *         must-fail sweeps over frames from the round-trip corpus: every truncation fails, every
 *         single-bit flip of a checksummed frame fails or decodes to the original, a buffer one
 *         byte short fails, a small window limit refuses large windows, and random bodies never
 *         crash.  Run it under ASan+UBSan (`make its-asan`): output buffers are exact-size heap
 *         blocks, so any overrun is caught.
 *
 *   test_its_zstd [CORPUS_DIR]   (CORPUS_DIR = ingot/build/its_corpus from test_its_zstd.sh)
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/ingotts/its_zstd_internal.h"   /* white box: dictionary content length */

static int failures;
static its_zstd_ctx *ctx;

#define CHECK(cond, ...)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            failures++;                                                                            \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                            \
            printf(__VA_ARGS__);                                                                   \
            printf("\n");                                                                          \
        }                                                                                          \
    } while (0)

/* Decode into an exact-size heap buffer of cap bytes. */
static int decode(const uint8_t *src, size_t n, size_t cap, const its_zstd_dict *dict,
                  uint8_t **out, size_t *out_len)
{
    uint8_t *dst = malloc(cap ? cap : 1);
    int r = its_zstd_decompress(ctx, cap ? dst : NULL, cap, src, n, dict, out_len);

    if (out && r == 0)
        *out = dst;
    else
        free(dst);
    return r;
}

static int expect(const uint8_t *frame, size_t n, size_t cap, int want, const char *what)
{
    size_t got;
    int r = decode(frame, n, cap, NULL, NULL, &got);

    CHECK(r == want, "%s: got %d (%s), want %d", what, r, its_zstd_error_name(r), want);
    return r;
}

static void test_xxh64(void)
{
    CHECK(its_xxh64("", 0, 0) == 0xEF46DB3751D8E999ULL, "XXH64 of the empty string");
}

/* Hand-made frames: FHD 0x20 = single segment with a 1-byte content size. */
static void test_hand_frames(void)
{
    const uint8_t empty[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00, 0x01, 0x00, 0x00};
    const uint8_t empty_rle[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00, 0x03, 0x00, 0x00, 'a'};
    /* 1 KB window; one compressed block with no literals and no sequences */
    const uint8_t empty_cmp[] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x00};
    const uint8_t rle[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x05, 0x2B, 0x00, 0x00, 'a'};
    const uint8_t reserved_bit[] = {0x28, 0xB5, 0x2F, 0xFD, 0x28, 0x00, 0x01, 0x00, 0x00};
    const uint8_t block_type3[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00, 0x07, 0x00, 0x00};
    const uint8_t bad_magic[] = {0x28, 0xB5, 0x2F, 0xFE, 0x20, 0x00, 0x01, 0x00, 0x00};
    const uint8_t window41[] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, 0xF8, 0x01, 0x00, 0x00};
    const uint8_t window32[] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, 0xB0, 0x01, 0x00, 0x00};
    const uint8_t size_short[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x06, 0x2B, 0x00, 0x00, 'a'};
    const uint8_t truncated[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x05, 0x2B};
    const uint8_t skip_only[] = {0x50, 0x2A, 0x4D, 0x18, 0x02, 0x00, 0x00, 0x00, 'h', 'i'};
    const uint8_t skip_short[] = {0x50, 0x2A, 0x4D, 0x18, 0x09, 0x00, 0x00, 0x00, 'h', 'i'};
    const uint8_t dict7[] = {0x28, 0xB5, 0x2F, 0xFD, 0x21, 0x07, 0x00, 0x01, 0x00, 0x00};
    uint8_t big_raw[16 + 2000] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00};   /* 1 KB window */
    uint32_t bh = (2000u << 3) | 1u;
    size_t got;
    uint8_t *out = NULL;

    expect(empty, sizeof(empty), 0, ITS_ZSTD_OK, "empty frame");
    expect(empty_rle, sizeof(empty_rle), 0, ITS_ZSTD_OK, "empty RLE block");
    expect(empty_cmp, sizeof(empty_cmp), 0, ITS_ZSTD_OK, "empty compressed block");
    CHECK(decode(rle, sizeof(rle), 5, NULL, &out, &got) == 0 && got == 5 && !memcmp(out, "aaaaa", 5),
          "RLE block");
    free(out);
    expect(rle, sizeof(rle), 4, ITS_ZSTD_EDST, "RLE into 4 bytes");
    expect(reserved_bit, sizeof(reserved_bit), 8, ITS_ZSTD_EHEADER, "reserved header bit");
    expect(block_type3, sizeof(block_type3), 8, ITS_ZSTD_EBLOCK, "reserved block type");
    expect(bad_magic, sizeof(bad_magic), 8, ITS_ZSTD_EMAGIC, "bad magic");
    expect(window41, sizeof(window41), 8, ITS_ZSTD_EWINDOW, "2^41 window");
    expect(window32, sizeof(window32), 8, ITS_ZSTD_EWINDOW, "2^32 window over the 2^31 default");
    expect(size_short, sizeof(size_short), 8, ITS_ZSTD_ESIZE, "content size 6, 5 decoded");
    expect(truncated, sizeof(truncated), 8, ITS_ZSTD_ETRUNCATED, "truncated block header");
    expect(skip_only, sizeof(skip_only), 8, ITS_ZSTD_OK, "skippable frame only");
    expect(skip_short, sizeof(skip_short), 8, ITS_ZSTD_ETRUNCATED, "skippable frame cut short");
    expect(dict7, sizeof(dict7), 8, ITS_ZSTD_EDICT_MISSING, "frame names dictionary 7");
    big_raw[6] = (uint8_t)bh;
    big_raw[7] = (uint8_t)(bh >> 8);
    big_raw[8] = (uint8_t)(bh >> 16);
    expect(big_raw, 9 + 2000, 4096, ITS_ZSTD_EBLOCK, "2000-byte block in a 1 KB window");
    CHECK(decode((const uint8_t *)"", 0, 8, NULL, NULL, &got) == ITS_ZSTD_ETRUNCATED, "empty input");
}

/* Checksummed raw frame "abc": right checksum decodes, a wrong one fails. */
static void test_checksum(void)
{
    uint8_t f[16] = {0x28, 0xB5, 0x2F, 0xFD, 0x24, 0x03, (3u << 3) | 1u, 0x00, 0x00, 'a', 'b', 'c'};
    uint32_t h = (uint32_t)its_xxh64("abc", 3, 0);

    for (int i = 0; i < 4; i++)
        f[12 + i] = (uint8_t)(h >> (8 * i));
    expect(f, 16, 3, ITS_ZSTD_OK, "right checksum");
    f[15] ^= 0x40;
    expect(f, 16, 3, ITS_ZSTD_ECHECKSUM, "wrong checksum");
}

/* Compressed blocks built by hand.  Sequences: raw literals "ab", one sequence with RLE tables
 * (LL code 1, OF code 0 = repeat offset 1, ML code 0 = 3) reading no bits, so the bitstream is
 * just its end marker: "a" + "aaa" + "b".  Literals: Huffman tree by direct weights ('a' weight 1,
 * 'b' implied), one stream "ab" = bits 0 then 1 under the marker.  Unread bits must fail.
 * Header 0x00 0x00: 1 KB window, no content size (a compressed block may not exceed the window,
 * and a single-segment window is the content size). */
static void test_exact_stream_ends(void)
{
    uint8_t seq[] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x4D, 0x00, 0x00,
                     0x10, 'a', 'b', 0x01, 0x54, 0x01, 0x00, 0x00, 0x01};
    uint8_t lit[9 + 55] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0xBD, 0x01, 0x00, 0x22, 0xC0, 0x0C, 225};
    uint8_t *out = NULL;
    size_t got;

    CHECK(decode(seq, sizeof(seq), 5, NULL, &out, &got) == 0 && got == 5 && !memcmp(out, "aaaab", 5),
          "hand sequences block");
    free(out);
    seq[sizeof(seq) - 1] = 0x02;
    expect(seq, sizeof(seq), 5, ITS_ZSTD_ESEQUENCES, "sequence bitstream with an unread bit");
    lit[13 + 48] = 0x01;                          /* weight of 'a' (97: byte 48, low nibble) */
    lit[13 + 49] = 0x05;                          /* stream: marker, 0 ('a'), 1 ('b') */
    lit[13 + 50] = 0x00;                          /* no sequences */
    out = NULL;
    CHECK(decode(lit, sizeof(lit), 2, NULL, &out, &got) == 0 && got == 2 && !memcmp(out, "ab", 2),
          "hand Huffman literals block");
    free(out);
    lit[13 + 49] = 0x0A;
    expect(lit, sizeof(lit), 2, ITS_ZSTD_ELITERALS, "Huffman stream with an unread bit");
}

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

static void test_dicts(const char *dir)
{
    char path[1024];
    size_t n;
    uint8_t *buf;
    its_zstd_dict *d = NULL, *raw = NULL;

    snprintf(path, sizeof(path), "%s/dict", dir);
    if (!(buf = read_file(path, &n))) {
        CHECK(0, "cannot read %s", path);
        return;
    }
    CHECK(its_zstd_dict_new(buf, n, &d) == 0 && its_zstd_dict_id(d) != 0, "trained dictionary loads");
    /* A cut dictionary loads only once the cut is past its tables and repeat offsets. */
    size_t first_ok = 0;

    for (size_t cut = 8; cut < 2048 && cut < n; cut++) {
        int r = its_zstd_dict_new(buf, cut, &raw);

        its_zstd_dict_free(raw);
        raw = NULL;
        if (r == 0 && !first_ok)
            first_ok = cut;
        CHECK(r == (first_ok ? 0 : ITS_ZSTD_EDICT_BAD), "dictionary cut at %zu: %d", cut, r);
    }
    CHECK(first_ok > 8 + 12 + 64, "dictionary loads when cut at %zu", first_ok);
    /* Repeat offsets (the 12 bytes before the content) may not exceed the content length. */
    if (d) {
        size_t rep_at = n - d->content_len - 12, cl = d->content_len;
        uint8_t keep[4];

        memcpy(keep, buf + rep_at, 4);
        for (int k = 0; k < 4; k++)
            buf[rep_at + (size_t)k] = (uint8_t)((cl + 1) >> (8 * k));
        CHECK(its_zstd_dict_new(buf, n, &raw) == ITS_ZSTD_EDICT_BAD, "repeat offset past the content");
        for (int k = 0; k < 4; k++)
            buf[rep_at + (size_t)k] = (uint8_t)(cl >> (8 * k));
        CHECK(its_zstd_dict_new(buf, n, &raw) == 0, "repeat offset = content length");
        its_zstd_dict_free(raw);
        raw = NULL;
        memcpy(buf + rep_at, keep, 4);
    }
    CHECK(its_zstd_dict_new("plain bytes", 11, &raw) == 0 && its_zstd_dict_id(raw) == 0, "raw content");
    free(buf);

    snprintf(path, sizeof(path), "%s/samples/s1.d3.zst", dir);
    if ((buf = read_file(path, &n)) && d) {
        size_t got;
        uint8_t *out = NULL;

        CHECK(decode(buf, n, 1 << 22, NULL, NULL, &got) == ITS_ZSTD_EDICT_MISSING, "dict missing");
        CHECK(decode(buf, n, 1 << 22, raw, NULL, &got) == ITS_ZSTD_EDICT_WRONG, "wrong dict");
        CHECK(decode(buf, n, 1 << 22, d, &out, &got) == 0, "right dict");
        free(out);
    }
    free(buf);
    its_zstd_dict_free(d);
    its_zstd_dict_free(raw);
}

typedef struct {
    long truncations, flips_failed, flips_benign, garbage;
} sweep_counts;

/* Every truncation (sampled above 64 KB), bit flips over the first 4 KB (512 B above 64 KB) plus
 * 256 sampled positions, and a buffer one byte short. */
static void sweep(const char *dir, const char *name, const char *dict_name, sweep_counts *c)
{
    char path[1024];
    size_t n, dn = 0, orig_len, got;
    uint8_t *src, *orig = NULL, *dbuf = NULL;
    its_zstd_dict *d = NULL;
    its_zstd_frame_info info;

    snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (!(src = read_file(path, &n))) {
        CHECK(0, "cannot read %s", path);
        return;
    }
    if (dict_name) {
        snprintf(path, sizeof(path), "%s/%s", dir, dict_name);
        dbuf = read_file(path, &dn);
        if (!dbuf || its_zstd_dict_new(dbuf, dn, &d)) {
            CHECK(0, "cannot load %s", path);
            free(src);
            return;
        }
    }
    CHECK(its_zstd_frame_header(src, n, &info) == 0 && info.content_size != ITS_ZSTD_UNKNOWN_SIZE,
          "%s: header with content size", name);
    orig_len = (size_t)info.content_size;
    if (decode(src, n, orig_len, d, &orig, &got) || got != orig_len) {
        CHECK(0, "%s: does not decode", name);
        goto done;
    }
    for (size_t cut = 0; cut < n; cut += n > 65536 ? 1 + n / 4096 : 1, c->truncations++)
        CHECK(decode(src, cut, orig_len, d, NULL, &got) != 0, "%s: truncated to %zu decodes", name, cut);
    if (orig_len)
        CHECK(decode(src, n, orig_len - 1, d, NULL, &got) != 0, "%s: buffer one byte short", name);
    size_t dense = n > 65536 ? 512 : 4096;

    for (size_t pos = 0; pos < n; pos += pos < dense ? 1 : 1 + n / 256)
        for (int bit = 0; bit < 8 && info.checksum; bit++) {
            uint8_t *out = NULL;

            src[pos] ^= (uint8_t)(1u << bit);
            if (decode(src, n, orig_len, d, &out, &got) != 0) {
                c->flips_failed++;
            } else {
                c->flips_benign++;
                CHECK(got == orig_len && !memcmp(out, orig, got), "%s: flip %zu.%d decodes to other bytes",
                      name, pos, bit);
            }
            free(out);
            src[pos] ^= (uint8_t)(1u << bit);
        }
done:
    free(orig);
    free(src);
    free(dbuf);
    its_zstd_dict_free(d);
}

/* Random bodies behind a valid frame header: must never crash or overrun. */
static void garbage(const char *dir, const char *name, sweep_counts *c)
{
    char path[1024];
    size_t n, got;
    uint8_t *src;
    its_zstd_frame_info info;
    uint64_t x = 88172645463325252ULL;

    snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (!(src = read_file(path, &n)) || its_zstd_frame_header(src, n, &info)) {
        CHECK(0, "cannot read %s", path);
        free(src);
        return;
    }
    for (int iter = 0; iter < 20000; iter++, c->garbage++) {
        size_t len = info.header_bytes + 1 + (size_t)(x % (n - info.header_bytes));

        for (size_t i = info.header_bytes; i < len; i++) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            src[i] = (uint8_t)x;
        }
        if (iter % 4 == 0)
            src[info.header_bytes] = (uint8_t)((x & ~6u) | 4u);   /* compressed block type */
        decode(src, len, (size_t)info.content_size, NULL, NULL, &got);
    }
    free(src);
}

static void test_window_limit(const char *dir)
{
    char path[1024];
    size_t n, got;
    uint8_t *src;

    snprintf(path, sizeof(path), "%s/z/huge.19long.zst", dir);
    if (!(src = read_file(path, &n))) {
        CHECK(0, "cannot read %s", path);
        return;
    }
    its_zstd_ctx_set_window_log(ctx, 20);
    CHECK(decode(src, n, 1 << 20, NULL, NULL, &got) == ITS_ZSTD_EWINDOW, "2^27 window over a 2^20 limit");
    its_zstd_ctx_set_window_log(ctx, ITS_ZSTD_WINDOW_LOG_MAX);
    free(src);
}

int main(int argc, char **argv)
{
    static const char *const frames[][2] = {
        {"z/tiny7.22.zst", NULL},     {"z/sw_text.zst", NULL},     {"z/binary.1.zst", NULL},
        {"z/sw_ints.zst", NULL},      {"z/sw_runs.zst", NULL},     {"z/sw_random.zst", NULL},
        {"samples/s1.d19.zst", "dict"}, {"samples/s10.d1.zst", "dict"},
        {"samples/s100.raw.zst", "rawdict"},
    };
    sweep_counts c = {0};

    ctx = its_zstd_ctx_new();
    test_xxh64();
    test_hand_frames();
    test_checksum();
    test_exact_stream_ends();
    if (argc > 1) {
        test_dicts(argv[1]);
        test_window_limit(argv[1]);
        for (size_t i = 0; i < sizeof(frames) / sizeof(frames[0]); i++)
            sweep(argv[1], frames[i][0], frames[i][1], &c);
        garbage(argv[1], "z/sw_text.zst", &c);
        garbage(argv[1], "z/sw_ints.zst", &c);
        printf("test_its_zstd: %ld truncations, %ld bit flips (%ld failed, %ld decoded identically), "
               "%ld garbage bodies\n", c.truncations, c.flips_failed + c.flips_benign, c.flips_failed,
               c.flips_benign, c.garbage);
    }
    its_zstd_ctx_free(ctx);
    printf("test_its_zstd: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures != 0;
}
