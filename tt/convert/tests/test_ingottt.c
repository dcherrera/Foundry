/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ingottt.c
 * @brief IngotTT: E2 exactness, whole-artifact encode/expand byte identity, range decode,
 *   the loader's logical directory and expanding upload, and red twins for each.
 *
 * A synthetic artifact (built here, no checkpoint needed) holds a raw embedding, coded
 * N-major weights with every kind of escape (span > 3, a zero exponent, a whole padded
 * strip, a Kt that is not a multiple of 4), a 1-D fp32 tensor and a provenance-like tail.
 * Files go to build/ next to the binary.
 *
 * @status Passes; every red twin fails the check it targets.
 * @issues None
 * @todo None
 */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ft_tt_fttw.h"
#include "ft_tt_ingottt_file.h"

#define SOURCE_PATH "build/test_ingottt_source.fttw"
#define CODED_PATH "build/test_ingottt_coded.fttw"
#define EXPANDED_PATH "build/test_ingottt_expanded.fttw"
#define MUTANT_PATH "build/test_ingottt_mutant.fttw"
#define TENSORS 5u

static int failures;

static void check(int condition, const char *what)
{
    printf("%s  %s\n", condition ? "ok  " : "FAIL", what);
    failures += !condition;
}

/* The loader logs through these; the rest of the device layer is not linked. */
void ft_tt_log_error(const char *fmt, ...)
{
    va_list args;

    va_start(args, fmt);
    fputs("  [log] ", stdout);
    vprintf(fmt, args);
    fputc('\n', stdout);
    va_end(args);
}

const char *ft_tt_error_string(int code)
{
    return code == 0 ? "ok" : "error";
}

static uint32_t rng_state = 0x1234567u;

static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* ---------------------------------------------------------------- synthetic artifact */

typedef struct {
    const char *name;
    uint32_t format, role, layout, rows, cols, n_dims;
    uint64_t bytes;
} spec;

static const spec SPECS[TENSORS] = {
    {"token_embd.weight", FT_TT_FORMAT_BFP8_B, FT_TT_ROLE_EMBEDDING, FT_TT_LAYOUT_SOURCE, 2, 3, 2, 0},
    {"blk.0.ffn_down.weight", FT_TT_FORMAT_BFP8_B, FT_TT_ROLE_FFN_DOWN, FT_TT_LAYOUT_MATMUL_NMAJOR,
     6, 3, 2, 0},
    {"blk.0.attn_norm.weight", FT_TT_FORMAT_FP32, FT_TT_ROLE_NORM, FT_TT_LAYOUT_SOURCE, 0, 0, 1, 280},
    {"blk.0.ssm_alpha.weight", FT_TT_FORMAT_BFP8_B, FT_TT_ROLE_SSM_GATE, FT_TT_LAYOUT_MATMUL_NMAJOR,
     5, 2, 2, 0},
    {"output.weight", FT_TT_FORMAT_BFP8_B, FT_TT_ROLE_LM_HEAD, FT_TT_LAYOUT_MATMUL_NMAJOR, 4, 1, 2, 0},
};

/** One tile: exponents in [low, low + span], random datums. */
static void make_tile(unsigned char *tile, unsigned low, unsigned span)
{
    int i;

    for (i = 0; i < 64; i++)
        tile[i] = (unsigned char)(low + (span ? rng() % (span + 1u) : 0u));
    if (span)
        tile[rng() % 64u] = (unsigned char)(low + span); /* the span is reached */
    for (i = 64; i < 1088; i++)
        tile[i] = (unsigned char)rng();
}

static void fill_payload(uint32_t index, unsigned char *payload)
{
    const spec *s = &SPECS[index];
    uint32_t tiles = s->rows * s->cols, t;

    if (s->format == FT_TT_FORMAT_FP32) {
        for (t = 0; t < s->bytes; t++)
            payload[t] = (unsigned char)rng();
        return;
    }
    for (t = 0; t < tiles; t++) {
        unsigned char *tile = payload + (uint64_t)t * 1088u;
        uint32_t column = t / s->rows, row = t % s->rows;

        make_tile(tile, 110u + rng() % 30u, rng() % 4u);
        if (index == 1 && column == 1 && row == 2)
            make_tile(tile, 120, 5);  /* span 5: escape */
        if (index == 1 && column == 2 && row == 0)
            make_tile(tile, 0, 0);    /* all-zero exponents: escape (base 0) */
        if (index == 1 && column == 0 && row == 5)
            make_tile(tile, 252, 3);  /* top of the byte range, fits */
        if (index == 1 && column == 0 && row == 1)
            make_tile(tile, 255, 0);  /* base 255, span 0, fits */
        if (index == 3 && column == 1)
            memset(tile, 0, 64);      /* a padded strip: every tile escapes */
        if (index == 3 && column == 0 && row == 4)
            tile[7] = 0;              /* a zero inside a tile: escape */
    }
}

static int write_source_artifact(void)
{
    ft_tt_artifact_header header = {FT_TT_ARTIFACT_MAGIC, 2u, TENSORS, 0u, 0u, 64u, 0u};
    ft_tt_artifact_entry directory[TENSORS];
    static unsigned char payload[64 * 1088];
    static const unsigned char zeros[64];
    uint64_t cursor = 64;
    uint32_t i;
    FILE *out = fopen(SOURCE_PATH, "wb");

    if (!out)
        return -1;
    memset(directory, 0, sizeof(directory));
    fwrite(&header, sizeof(header), 1, out);
    fwrite(zeros, 1, 64 - sizeof(header), out);
    for (i = 0; i < TENSORS; i++) {
        const spec *s = &SPECS[i];
        ft_tt_artifact_entry *e = &directory[i];

        snprintf(e->name, sizeof(e->name), "%s", s->name);
        e->format = s->format;
        e->role = s->role;
        e->layout = s->layout;
        e->n_dims = s->n_dims;
        e->tile_rows = s->rows;
        e->tile_cols = s->cols;
        e->dims[0] = s->n_dims == 1 ? s->bytes / 4u : (uint64_t)s->rows * 32u;
        e->dims[1] = (uint64_t)s->cols * 32u;
        e->byte_count = s->bytes ? s->bytes : (uint64_t)s->rows * s->cols * 1088u;
        e->data_offset = cursor;
        fill_payload(i, payload);
        fwrite(payload, 1, (size_t)e->byte_count, out);
        cursor += e->byte_count;
        fwrite(zeros, 1, (size_t)((64u - cursor % 64u) % 64u), out);
        cursor += (64u - cursor % 64u) % 64u;
    }
    header.directory_offset = cursor;
    fwrite(directory, sizeof(directory), 1, out);
    fwrite("PROVENANCE-LIKE-TAIL-0123456789-abcdefXYZ", 1, 41, out); /* not 64-aligned */
    header.total_bytes = cursor + sizeof(directory);
    fseek(out, 0, SEEK_SET);
    fwrite(&header, sizeof(header), 1, out);
    return fclose(out);
}

/* ---------------------------------------------------------------- file helpers */

static unsigned char *read_file(const char *path, long *bytes)
{
    FILE *f = fopen(path, "rb");
    unsigned char *data;

    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    *bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    data = malloc((size_t)*bytes + 1u);
    if (data && fread(data, 1, (size_t)*bytes, f) != (size_t)*bytes) {
        free(data);
        data = NULL;
    }
    fclose(f);
    return data;
}

static int write_file(const char *path, const unsigned char *data, long bytes)
{
    FILE *f = fopen(path, "wb");

    if (!f)
        return -1;
    fwrite(data, 1, (size_t)bytes, f);
    return fclose(f);
}

static int files_equal(const char *a, const char *b)
{
    long na = 0, nb = 0;
    unsigned char *da = read_file(a, &na), *db = read_file(b, &nb);
    int equal = da && db && na == nb && memcmp(da, db, (size_t)na) == 0;

    free(da);
    free(db);
    return equal;
}

/* ---------------------------------------------------------------- a mock NoC */

static unsigned char card[1u << 20];

static int mock_write(void *user, uint16_t x, uint16_t y, uint64_t addr, const void *src, size_t n)
{
    (void)user;
    (void)x;
    (void)y;
    if (addr + n > sizeof(card))
        return FT_TT_EINVAL;
    memcpy(card + addr, src, n);
    return FT_TT_OK;
}

static int mock_read(void *user, uint16_t x, uint16_t y, uint64_t addr, void *dst, size_t n)
{
    (void)user;
    (void)x;
    (void)y;
    memcpy(dst, card + addr, n);
    return FT_TT_OK;
}

static const ft_tt_noc_access NOC = {mock_write, mock_read, NULL};

/* ---------------------------------------------------------------- tests */

static void test_e2_exact(void)
{
    unsigned char tile[1088], offsets[16], base, rebuilt[64];
    int trial, exact = 1, escapes_right = 1;

    for (trial = 0; trial < 200000; trial++) {
        unsigned span = rng() % 6u, low = rng() % 256u;

        if (low + span > 255u)
            low = 255u - span;
        make_tile(tile, low, span);
        if (ft_tt_ingottt_pack_exponents(tile, offsets, &base)) {
            ft_tt_ingottt_rebuild_exponents(offsets, base, rebuilt);
            exact &= memcmp(rebuilt, tile, 64) == 0;
            escapes_right &= span <= 3u && low >= 1u && base == low;
        } else {
            escapes_right &= span > 3u || low == 0u;
        }
    }
    check(exact, "E2: 200k random tiles rebuild exactly");
    check(escapes_right, "E2: escapes exactly when span > 3 or an exponent is 0");
}

static void test_round_trip(void)
{
    ft_tt_ingottt_file_stats enc, exp;

    check(write_source_artifact() == 0, "synthetic source artifact written");
    check(ft_tt_ingottt_encode_file(SOURCE_PATH, CODED_PATH, &enc) == FT_TT_INGOTTT_OK,
          "encode the artifact");
    check(enc.coded_tensors == 3u && enc.raw_tensors == 2u,
          "3 matmul weights coded; the embedding and the 1-D tensor raw");
    /* ffn_down: 2 escapes; ssm_alpha: the 5-tile padded strip + the zero inside a tile. */
    check(enc.escapes == 8u, "8 escapes, as planted");
    check(ft_tt_ingottt_encode_file(CODED_PATH, MUTANT_PATH, NULL) != FT_TT_INGOTTT_OK,
          "an IngotTT artifact is refused as an encode source");
    check(ft_tt_ingottt_expand_file(CODED_PATH, EXPANDED_PATH, &exp) == FT_TT_INGOTTT_OK,
          "expand the IngotTT artifact");
    check(files_equal(SOURCE_PATH, EXPANDED_PATH),
          "expand(encode(source)) == source, every byte (header, padding, directory, tail)");
}

/** Decode random runs of every coded tensor and compare with the source bytes. */
static void test_decode_ranges(const ft_tt_fttw *source, const ft_tt_fttw *coded)
{
    static unsigned char decoded[64 * 1088];
    uint32_t i;
    int all_equal = 1, hashes = 1;

    for (i = 0; i < TENSORS; i++) {
        const ft_tt_artifact_entry *stored = &coded->stored_directory[i];
        const ft_tt_artifact_entry *src = &source->directory[i];
        ft_tt_ingottt_view view;
        int trial;

        if (stored->format != FT_TT_FORMAT_INGOTTT_E2)
            continue;
        if (ft_tt_ingottt_entry_view(coded->base, coded->bytes, stored, &view) != 0) {
            all_equal = 0;
            continue;
        }
        hashes &= ft_tt_ingottt_view_check_hash(&view) == FT_TT_INGOTTT_OK;
        for (trial = 0; trial < 2000; trial++) {
            uint64_t offset = rng() % src->byte_count;
            uint64_t length = 1u + rng() % (src->byte_count - offset);

            all_equal &= ft_tt_ingottt_decode_range(&view, offset, length, decoded) == 0 &&
                         memcmp(decoded, source->base + src->data_offset + offset,
                                (size_t)length) == 0;
        }
    }
    check(all_equal, "2000 random byte runs per coded tensor decode to the source bytes");
    check(hashes, "every coded tensor's stored hash matches its decode");
}

static void test_logical_directory(const ft_tt_fttw *source, const ft_tt_fttw *coded)
{
    int same = 1, poisoned = 1;
    uint32_t i;

    for (i = 0; i < TENSORS; i++) {
        ft_tt_artifact_entry a = source->directory[i], b = coded->directory[i];

        if (coded->stored_directory[i].format == FT_TT_FORMAT_INGOTTT_E2) {
            poisoned &= b.data_offset + b.byte_count == UINT64_MAX &&
                        b.data_offset + b.byte_count > (uint64_t)coded->bytes;
            a.data_offset = b.data_offset = 0;
        } else {
            a.data_offset = b.data_offset = 0;
        }
        same &= memcmp(&a, &b, sizeof(a)) == 0;
    }
    check(same, "the logical directory equals the source directory (offsets aside)");
    check(poisoned, "coded entries' data_offset fails every reader's bounds check");
    check(ft_tt_fttw_find(coded, "blk.0.ffn_down.weight") == &coded->directory[1] &&
              ft_tt_fttw_tile_bytes(coded->directory[1].format) == 1088u,
          "find + tile_bytes see a plain Bfp8_b weight");
}

/** The same upload calls against the source and the IngotTT artifact land the same bytes. */
static int upload_matches(const ft_tt_fttw *source, const ft_tt_fttw *coded, uint32_t index,
                          uint64_t offset, uint64_t length, uint32_t chunk)
{
    static unsigned char from_source[sizeof(card)];
    int rc_a, rc_b;

    memset(card, 0xA5, sizeof(card));
    rc_a = ft_tt_fttw_upload_range(source, &source->directory[index], offset, length, &NOC, 1, 1,
                                   4096u, chunk);
    memcpy(from_source, card, sizeof(card));
    memset(card, 0xA5, sizeof(card));
    rc_b = ft_tt_fttw_upload_range(coded, &coded->directory[index], offset, length, &NOC, 1, 1,
                                   4096u, chunk);
    return rc_a == FT_TT_OK && rc_b == FT_TT_OK && memcmp(from_source, card, sizeof(card)) == 0;
}

static void test_uploads(const ft_tt_fttw *source, const ft_tt_fttw *coded)
{
    static const uint32_t chunks[] = {0u, 1000u, 1088u, 200000u};
    static unsigned char from_source[sizeof(card)];
    int ranges = 1, whole = 1, trial;
    uint32_t i;

    for (trial = 0; trial < 400; trial++) {
        uint32_t index = (uint32_t)(rng() % TENSORS);
        uint64_t n = source->directory[index].byte_count;
        uint64_t offset = trial % 2 ? (rng() % (n / 1088u + 1u)) * 1088u % n : rng() % n;
        uint64_t length = 1u + rng() % (n - offset);

        ranges &= upload_matches(source, coded, index, offset, length, chunks[trial % 4]);
    }
    check(ranges, "400 upload_range runs (tile-aligned and not, 4 chunk sizes) land identical bytes");
    for (i = 0; i < TENSORS; i++) {
        memset(card, 0, sizeof(card));
        whole &= ft_tt_fttw_upload(source, &source->directory[i], &NOC, 0, 0, 0u, 0u) == 0;
        memcpy(from_source, card, sizeof(card));
        memset(card, 0, sizeof(card));
        whole &= ft_tt_fttw_upload(coded, &coded->directory[i], &NOC, 0, 0, 0u, 0u) == 0 &&
                 memcmp(from_source, card, sizeof(card)) == 0;
    }
    check(whole, "ft_tt_fttw_upload of every tensor lands identical bytes");
    check(ft_tt_fttw_upload_range(coded, &coded->directory[1], 1u,
                                  coded->directory[1].byte_count, &NOC, 0, 0, 0u, 0u) != FT_TT_OK,
          "a run past the logical tensor is refused");
}

/** Copy the coded file, flip `mask` at `offset`, and return 0 when it was written. */
static int write_mutant(long offset, unsigned char mask)
{
    long bytes = 0;
    unsigned char *data = read_file(CODED_PATH, &bytes);
    int rc;

    if (!data || offset >= bytes)
        return -1;
    data[offset] ^= mask;
    rc = write_file(MUTANT_PATH, data, bytes);
    free(data);
    return rc;
}

/** Strip offset of column `column` of coded tensor `index`, absolute in the file. */
static long strip_at(const ft_tt_fttw *coded, uint32_t index, uint32_t column)
{
    const ft_tt_artifact_entry *e = &coded->stored_directory[index];
    ft_tt_ingottt_view view;
    uint64_t at;

    ft_tt_ingottt_entry_view(coded->base, coded->bytes, e, &view);
    memcpy(&at, view.payload + view.header.index_offset + 8u * column, 8);
    return (long)(e->data_offset + at);
}

static void test_reds(const ft_tt_fttw *coded)
{
    ft_tt_fttw mutant;
    const long record = strip_at(coded, 1, 0) + 16 * 3 + 5;  /* ffn_down col 0 row 3 offsets */
    const long bases = strip_at(coded, 1, 0) + 64 * 2;       /* Kt = 6: 2 records */
    const long escape = strip_at(coded, 1, 1) + 64 * 2 + 64; /* col 1's one escape */
    long bytes = 0;
    unsigned char *data;

    check(write_mutant(record, 0x04) == 0 &&
              ft_tt_ingottt_expand_file(MUTANT_PATH, EXPANDED_PATH, NULL) == FT_TT_INGOTTT_OK &&
              !files_equal(SOURCE_PATH, EXPANDED_PATH),
          "RED one flipped offset bit -> the expansion differs from the source");
    check(ft_tt_fttw_open(MUTANT_PATH, &mutant) == FT_TT_OK, "RED (the mutant still opens)");
    {
        ft_tt_ingottt_view view;

        ft_tt_ingottt_entry_view(mutant.base, mutant.bytes, &mutant.stored_directory[1], &view);
        check(ft_tt_ingottt_view_check_hash(&view) == FT_TT_INGOTTT_EHASH,
              "RED one flipped offset bit -> the stored hash catches it");
    }
    ft_tt_fttw_close(&mutant);
    check(write_mutant(escape, 0x10) == 0 &&
              ft_tt_ingottt_expand_file(MUTANT_PATH, EXPANDED_PATH, NULL) == FT_TT_INGOTTT_OK &&
              !files_equal(SOURCE_PATH, EXPANDED_PATH),
          "RED one flipped escape byte -> the expansion differs");
    data = read_file(CODED_PATH, &bytes);
    if (data) {
        data[bases + 2] = 0; /* a fitting tile marked as an escape: strip size no longer holds */
        write_file(MUTANT_PATH, data, bytes);
        free(data);
    }
    check(ft_tt_fttw_open(MUTANT_PATH, &mutant) == FT_TT_OK &&
              ft_tt_fttw_upload(&mutant, &mutant.directory[1], &NOC, 0, 0, 0u, 0u) != FT_TT_OK,
          "RED a base forced to 0 (escape skipped) -> the strip does not validate, upload refused");
    ft_tt_fttw_close(&mutant);
    data = read_file(CODED_PATH, &bytes);
    check(write_mutant(bytes - 1, 0x01) == 0 && ft_tt_fttw_open(MUTANT_PATH, &mutant) != FT_TT_OK,
          "RED a damaged footer magic -> open refuses");
    check(write_mutant(12, FT_TT_ARTIFACT_FLAG_INGOTTT) == 0 &&
              ft_tt_fttw_open(MUTANT_PATH, &mutant) != FT_TT_OK,
          "RED the IngotTT flag cleared -> open refuses the coded entries");
    free(data);
}

int main(void)
{
    ft_tt_fttw source, coded;

    test_e2_exact();
    test_round_trip();
    check(ft_tt_fttw_open(SOURCE_PATH, &source) == FT_TT_OK, "open the source artifact");
    check(ft_tt_fttw_open(CODED_PATH, &coded) == FT_TT_OK, "open the IngotTT artifact");
    if (failures == 0) {
        test_decode_ranges(&source, &coded);
        test_logical_directory(&source, &coded);
        test_uploads(&source, &coded);
        test_reds(&coded);
    }
    ft_tt_fttw_close(&source);
    ft_tt_fttw_close(&coded);
    printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
