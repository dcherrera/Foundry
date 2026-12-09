/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_rows.c
 * @brief  Mode 3 row access (Q8_0 in one-lane groups): every row decodes alone and the whole
 *         payload decodes, bit-identical, on BF16-sourced, F32-sourced (scale escapes), zero,
 *         no-127 and arbitrary blocks, short last groups and blocks; tables from a chunked count
 *         and the encode from a forward-only input give the in-memory payload byte for byte; red:
 *         a flipped word, a bad group offset, a bad lane state and bad prefixes are refused.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/stat.h>

#include "lib/test.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/codec/ingot_tensor_codec.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_stream.h"
#include "ingot/container/ingot_writer.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_ggml.h"
#include "ingot/tests/ingot_test_files.h"

#define Q8_DTYPE ((ingot_dtype)(INGOT_DTYPE_GGML + INGOT_GGML_Q8_0))

/* BF16-sourced rows with every awkward block kind mixed in. */
static uint8_t *mixed_tensor(size_t rows, size_t cols) {
    uint8_t *q = test_q8_tensor(rows, cols, 0.02);
    size_t blocks = rows * cols / 32;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t *blk = q + b * 34;
        switch (test_next() % 23) {
        case 0: /* zero block */
            memset(blk, 0, 34);
            break;
        case 1: { /* F32-sourced scale: usually no BF16 amax (escape) */
            float d = (float)(0.0003 + 0.001 * (double)(test_next() % 1000) / 1000.0);
            uint16_t d16 = test_f32_to_f16(d);
            blk[0] = (uint8_t)d16;
            blk[1] = (uint8_t)(d16 >> 8);
            break;
        }
        case 2: /* no |code| = 127 */
            for (int k = 0; k < 32; k++)
                if (blk[2 + k] == 127 || blk[2 + k] == (uint8_t)-127)
                    blk[2 + k] = 100;
            break;
        case 3: /* arbitrary bytes (negative / NaN scales, code -128) */
            for (int k = 0; k < 34; k++)
                blk[k] = (uint8_t)test_next();
            break;
        default:
            break;
        }
    }
    return q;
}

typedef struct {
    ingot_sink sink;
    double bits;
} coded;

static int encode_rows(const uint8_t *data, uint64_t rows, uint64_t cols, uint32_t g,
                       const uint64_t *counts, coded *out) {
    ingot_qtensor_plan *p = NULL;
    *out = (coded){.sink = {.fd = INGOT_SINK_MEMORY}};
    int rc = ingot_qtensor_plan_create_rows(Q8_DTYPE, data, rows, cols, g, counts, 3, &p);
    if (!rc)
        rc = ingot_qtensor_encode(p, 3, &out->sink);
    out->bits = 8.0 * (double)out->sink.pos / (double)(rows * cols);
    ingot_qtensor_plan_free(p);
    return rc;
}

/* Whole-payload decode and every row alone; 0 when both give data back. */
static int check_rows(const uint8_t *data, uint64_t rows, uint64_t cols, const coded *c) {
    uint64_t rb = cols / 32 * 34, bytes = rows * rb;
    ingot_entry e = {.name = "t", .dtype = Q8_DTYPE, .mode = INGOT_MODE_QUANT, .ndim = 2,
                     .shape = {rows, cols}, .source_size = bytes};
    uint8_t *out = malloc((size_t)bytes), *row = malloc((size_t)rb);
    int rc = ingot_tensor_decode_payload(&e, c->sink.mem, c->sink.pos, 0, NULL, NULL, 3, out);
    if (!rc && memcmp(out, data, (size_t)bytes))
        rc = -INGOT_ECORRUPT;
    ingot_qrow_reader *r = NULL;
    if (!rc)
        rc = ingot_qrow_reader_open(Q8_DTYPE, rows, cols, c->sink.mem, c->sink.pos, &r);
    for (uint64_t i = 0; !rc && i < rows; i++) {
        rc = ingot_qrow_reader_row(r, i, row);
        if (!rc && memcmp(row, data + i * rb, (size_t)rb))
            rc = -INGOT_ECORRUPT;
    }
    ingot_qrow_reader_close(r);
    free(out);
    free(row);
    return rc;
}

static void test_rows_round_trip(void) {
    static const struct { uint64_t rows, cols; uint32_t g; } cases[] = {
        {5000, 128, 16}, /* 2 full coded blocks of 2048 rows + a short one, short last group */
        {3001, 256, 8},  /* 1024-row blocks */
        {40, 128, 16},   /* one short block */
        {700, 128, 1},   /* one row per group */
        {2048, 128, 256},
    };
    test_rng = 21;
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        uint8_t *q = mixed_tensor(cases[k].rows, cases[k].cols);
        coded c;
        ASSERT_INT_EQ(0, encode_rows(q, cases[k].rows, cases[k].cols, cases[k].g, NULL, &c));
        ASSERT_INT_EQ(0, check_rows(q, cases[k].rows, cases[k].cols, &c));
        printf("  rows %llu x %llu, groups of %u: %.4f bits/weight\n",
               (unsigned long long)cases[k].rows, (unsigned long long)cases[k].cols, cases[k].g,
               c.bits);
        free(c.sink.mem);
        free(q);
    }
}

/* BF16-sourced engram-like rows: row access costs ~0.03 bits/weight over the 32-lane blocks. */
static void test_rows_overhead(void) {
    enum { R = 32768, C = 128 };
    test_rng = 22;
    uint8_t *q = test_q8_tensor(R, C, 0.02);
    coded c;
    ingot_qtensor_plan *p = NULL;
    ingot_sink s = {.fd = INGOT_SINK_MEMORY};
    ASSERT_INT_EQ(0, encode_rows(q, R, C, 16, NULL, &c));
    ASSERT_INT_EQ(0, ingot_qtensor_plan_create(INGOT_MODE_QUANT, Q8_DTYPE, q, NULL, R, C, 3, &p));
    ASSERT_INT_EQ(0, ingot_qtensor_encode(p, 3, &s));
    double std_bits = 8.0 * (double)s.pos / (double)((uint64_t)R * C);
    printf("  groups of 16: %.4f bits/weight, 32-lane blocks %.4f (+%.4f)\n", c.bits, std_bits,
           c.bits - std_bits);
    ASSERT_DBL_LT(c.bits - std_bits, 0.05);
    ASSERT_DBL_LT(c.bits, 8.0);
    ingot_qtensor_plan_free(p);
    free(s.mem);
    free(c.sink.mem);
    free(q);
}

typedef struct {
    const uint8_t *data;
    size_t size, at;
} feed;

static int feed_read(void *ctx, void *buf, size_t n, size_t *got) {
    feed *f = ctx;
    size_t piece = 1 + (size_t)(test_next() % 5000); /* irregular reads */
    n = n < piece ? n : piece;
    n = n < f->size - f->at ? n : f->size - f->at;
    memcpy(buf, f->data + f->at, n);
    f->at += n;
    *got = n;
    return 0;
}

static void test_rows_counts_and_input(void) {
    enum { R = 9000, C = 128, G = 16, CHUNK = 1024 };
    const uint64_t rb = C / 32 * 34;
    test_rng = 23;
    uint8_t *q = mixed_tensor(R, C);
    size_t cells = 0;
    ASSERT_INT_EQ(0, ingot_qtensor_row_cells(Q8_DTYPE, C, G, &cells));
    uint64_t *counts = calloc(cells, sizeof(*counts));
    for (uint64_t r = 0; r < R; r += CHUNK)
        ASSERT_INT_EQ(0, ingot_qtensor_row_count(Q8_DTYPE, q + r * rb,
                                                 R - r < CHUNK ? R - r : CHUNK, C, G, counts));
    coded mem, from_counts;
    ASSERT_INT_EQ(0, encode_rows(q, R, C, G, NULL, &mem));
    ASSERT_INT_EQ(0, encode_rows(q, R, C, G, counts, &from_counts));
    ASSERT_TRUE(mem.sink.pos == from_counts.sink.pos &&
                !memcmp(mem.sink.mem, from_counts.sink.mem, (size_t)mem.sink.pos));

    feed f = {q, (size_t)(R * rb), 0};
    ingot_input *in = NULL;
    ingot_qtensor_plan *p = NULL;
    ingot_sink s = {.fd = INGOT_SINK_MEMORY};
    ingot_hash64_state h;
    ingot_hash64_begin(&h, R * rb);
    ASSERT_INT_EQ(0, ingot_input_open_callback(feed_read, &f, &in));
    ASSERT_INT_EQ(0, ingot_qtensor_plan_create_rows(Q8_DTYPE, NULL, R, C, G, counts, 3, &p));
    ASSERT_INT_EQ(0, ingot_qtensor_encode_input(p, 3, in, &h, &s));
    ASSERT_TRUE(s.pos == mem.sink.pos && !memcmp(s.mem, mem.sink.mem, (size_t)s.pos));
    ASSERT_TRUE(ingot_hash64_end(&h) == ingot_hash64(q, (size_t)(R * rb)));
    ASSERT_TRUE(f.at == f.size);
    ingot_qtensor_plan_free(p);
    ingot_input_close(in);
    free(s.mem);
    free(mem.sink.mem);
    free(from_counts.sink.mem);
    free(counts);
    free(q);
}

/* Offset in the payload of block 0's group-offset table (raw) and of its words. */
static void block0(const coded *c, uint64_t *raw, uint64_t *words) {
    ingot_qrow_reader *r = NULL;
    ingot_qrow_reader_open(Q8_DTYPE, 2048, 128, c->sink.mem, c->sink.pos, &r);
    uint64_t blocks_count = 1, area = ingot_qrow_reader_area_offset(r);
    uint64_t first = area + 8 * (blocks_count + 1);
    uint32_t raw_bytes = ingot_load_u32(c->sink.mem + first);
    *raw = first + INGOT_BLOCK_HEADER_BYTES;
    *words = *raw + ((raw_bytes + 1) & ~1u);
    ingot_qrow_reader_close(r);
}

static int any_row_fails(const uint8_t *data, const coded *c) {
    return check_rows(data, 2048, 128, c) != 0;
}

static void test_rows_red(void) {
    test_rng = 24;
    uint8_t *q = test_q8_tensor(2048, 128, 0.02);
    coded c;
    ASSERT_INT_EQ(0, encode_rows(q, 2048, 128, 16, NULL, &c));
    ASSERT_INT_EQ(0, check_rows(q, 2048, 128, &c));
    uint64_t raw = 0, words = 0;
    block0(&c, &raw, &words);

    c.sink.mem[words + 101] ^= 0x10; /* a word inside group 0 */
    ASSERT_TRUE(any_row_fails(q, &c));
    c.sink.mem[words + 101] ^= 0x10;

    ingot_store_u32(c.sink.mem + raw + 4 * 5, ingot_load_u32(c.sink.mem + raw + 4 * 5) + 1);
    ASSERT_TRUE(any_row_fails(q, &c)); /* group 5 starts one word late */
    ingot_store_u32(c.sink.mem + raw + 4 * 5, ingot_load_u32(c.sink.mem + raw + 4 * 5) - 1);

    uint64_t lane3 = raw - INGOT_BLOCK_HEADER_BYTES + 8 + 4 * 3;
    ingot_store_u32(c.sink.mem + lane3, 7);
    ASSERT_TRUE(any_row_fails(q, &c)); /* lane states must stay 2^16 */
    ingot_store_u32(c.sink.mem + lane3, INGOT_RANS_LOW);
    ASSERT_INT_EQ(0, check_rows(q, 2048, 128, &c));

    ingot_qrow_reader *r = NULL;
    ingot_store_u32(c.sink.mem + 44, 0); /* row access flag without a group size */
    ASSERT_INT_EQ(-INGOT_EFORMAT, ingot_qrow_reader_open(Q8_DTYPE, 2048, 128, c.sink.mem,
                                                         c.sink.pos, &r));
    ingot_store_u32(c.sink.mem + 44, 3); /* does not divide the 2048-row blocks */
    ASSERT_INT_EQ(-INGOT_EFORMAT, ingot_qrow_reader_open(Q8_DTYPE, 2048, 128, c.sink.mem,
                                                         c.sink.pos, &r));
    ingot_store_u32(c.sink.mem + 44, 16);
    ingot_store_u32(c.sink.mem + 4, 2 | 4); /* an unknown flag */
    ASSERT_INT_EQ(-INGOT_EFORMAT, ingot_qrow_reader_open(Q8_DTYPE, 2048, 128, c.sink.mem,
                                                         c.sink.pos, &r));
    ingot_store_u32(c.sink.mem + 4, 2);
    ASSERT_INT_EQ(0, check_rows(q, 2048, 128, &c));

    ingot_qtensor_plan *p = NULL; /* a 32-lane payload is not row access */
    ingot_sink s = {.fd = INGOT_SINK_MEMORY};
    ASSERT_INT_EQ(0, ingot_qtensor_plan_create(INGOT_MODE_QUANT, Q8_DTYPE, q, NULL, 2048, 128, 1,
                                               &p));
    ASSERT_INT_EQ(0, ingot_qtensor_encode(p, 1, &s));
    ASSERT_INT_EQ(-INGOT_EFORMAT, ingot_qrow_reader_open(Q8_DTYPE, 2048, 128, s.mem, s.pos, &r));
    ingot_qtensor_plan_free(p);
    free(s.mem);
    free(c.sink.mem);
    free(q);
}

#define DIR "build/test_data"
#define TABLE "per_layer_token_embd"

static uint8_t *read_file(const char *path, long *size) {
    FILE *f = fopen(path, "rb");
    uint8_t *buf = NULL;
    if (f && !fseek(f, 0, SEEK_END) && (*size = ftell(f)) > 0 && !fseek(f, 0, SEEK_SET) &&
        (buf = malloc((size_t)*size)) && fread(buf, 1, (size_t)*size, f) != (size_t)*size) {
        free(buf);
        buf = NULL;
    }
    if (f)
        fclose(f);
    return buf;
}

/* A GGUF with the table (row access) and another Q8_0 tensor (32-lane blocks): the file path
 * (count pass by read_at), a pipe with counts and a pipe without counts give the same file; it
 * decodes to the source byte for byte and every table row reads alone from its payload. */
static void test_rows_file(void) {
    enum { R = 5000, C = 128, OR = 64, OC = 256 };
    const uint64_t rb = C / 32 * 34;
    test_rng = 25;
    uint8_t *table = mixed_tensor(R, C), *other = test_q8_tensor(OR, OC, 0.02);
    test_gguf_tensor t[2] = {
        {TABLE, INGOT_GGML_Q8_0, 2, {C, R, 0, 0}, table, R * rb},
        {"blk.0.other", INGOT_GGML_Q8_0, 2, {OC, OR, 0, 0}, other, OR * OC / 32 * 34},
    };
    mkdir(DIR, 0755);
    ASSERT_INT_EQ(0, test_write_gguf(DIR "/rows.gguf", t, 2, 0));
    long src_size = 0;
    uint8_t *src = read_file(DIR "/rows.gguf", &src_size);
    ASSERT_NOT_NULL(src);

    ingot_row_access ra = {TABLE, 16, NULL};
    ingot_encode_options opt = {.threads = 3, .row_access = &ra, .row_access_count = 1};
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, ingot_encode_file(DIR "/rows.gguf", DIR "/rows_a.ingot", &opt, &st));

    size_t cells = 0;
    ASSERT_INT_EQ(0, ingot_qtensor_row_cells(Q8_DTYPE, C, 16, &cells));
    uint64_t *counts = calloc(cells, sizeof(*counts));
    ASSERT_INT_EQ(0, ingot_qtensor_row_count(Q8_DTYPE, table, R, C, 16, counts));
    const char *dst[2] = {DIR "/rows_b.ingot", DIR "/rows_c.ingot"};
    for (int k = 0; k < 2; k++) {
        feed f = {src, (size_t)src_size, 0};
        ingot_input *in = NULL;
        ra.counts = k == 0 ? counts : NULL;
        ASSERT_INT_EQ(0, ingot_input_open_callback(feed_read, &f, &in));
        ASSERT_INT_EQ(0, ingot_encode_input(in, dst[k], &opt, &st));
        ingot_input_close(in);
    }
    ASSERT_TRUE(test_files_equal(dst[0], dst[1]));

    ingot_input *in = NULL;
    ingot_stream_options so = {.threads = 3};
    ingot_stream_result res;
    ASSERT_INT_EQ(0, ingot_input_open_path(DIR "/rows_a.ingot", &in));
    ASSERT_INT_EQ(0, ingot_stream_decode_to_file(in, DIR "/rows_back.gguf", &so, &res));
    ingot_input_close(in);
    ASSERT_TRUE(test_files_equal(DIR "/rows.gguf", DIR "/rows_back.gguf"));

    /* a pipe adds an open tail entry, so the files differ; the table's payload does not */
    ingot_reader *r = NULL, *rp = NULL;
    size_t at = 0, atp = 0;
    long size = 0, size_p = 0;
    uint8_t *file = read_file(DIR "/rows_a.ingot", &size), *row = malloc((size_t)rb);
    uint8_t *file_p = read_file(dst[0], &size_p);
    ASSERT_INT_EQ(0, ingot_reader_open(DIR "/rows_a.ingot", &r));
    ASSERT_INT_EQ(0, ingot_reader_open(dst[0], &rp));
    ASSERT_INT_EQ(0, ingot_reader_find(r, TABLE, &at));
    ASSERT_INT_EQ(0, ingot_reader_find(rp, TABLE, &atp));
    const ingot_entry *e = ingot_reader_entry(r, at), *ep = ingot_reader_entry(rp, atp);
    ASSERT_INT_EQ(INGOT_MODE_QUANT, e->mode);
    ASSERT_TRUE(e->payload_size == ep->payload_size && e->hash == ep->hash &&
                !memcmp(file + e->payload_offset, file_p + ep->payload_offset,
                        (size_t)e->payload_size));
    ingot_reader_close(rp);
    free(file_p);
    ingot_qrow_reader *q = NULL;
    uint64_t psize = 0;
    const uint8_t *payload = ingot_reader_payload(r, at, &psize); /* the reader's mapping */
    ASSERT_TRUE(payload && psize == e->payload_size &&
                !memcmp(payload, file + e->payload_offset, (size_t)psize));
    ASSERT_INT_EQ(0, ingot_qrow_reader_open(Q8_DTYPE, R, C, payload + INGOT_PAYLOAD_FRAME_BYTES,
                                            psize - INGOT_PAYLOAD_FRAME_BYTES, &q));
    int bad = 0;
    for (uint64_t i = 0; q && i < R; i++)
        bad += ingot_qrow_reader_row(q, i, row) != 0 || memcmp(row, table + i * rb, (size_t)rb);
    ASSERT_INT_EQ(0, bad);
    ASSERT_INT_EQ(0, ingot_reader_find(r, "blk.0.other", &at));
    ASSERT_TRUE(ingot_qrow_reader_open(Q8_DTYPE, OR, OC,
                                       file + ingot_reader_entry(r, at)->payload_offset +
                                           INGOT_PAYLOAD_FRAME_BYTES,
                                       ingot_reader_entry(r, at)->payload_size -
                                           INGOT_PAYLOAD_FRAME_BYTES,
                                       &q) == -INGOT_EFORMAT);
    ingot_qrow_reader_close(q);
    ingot_reader_close(r);
    free(row);
    free(file);
    free(counts);
    free(src);
    free(table);
    free(other);
}

int main(void) {
    RUN_TEST(rows_round_trip);
    RUN_TEST(rows_overhead);
    RUN_TEST(rows_counts_and_input);
    RUN_TEST(rows_red);
    RUN_TEST(rows_file);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
