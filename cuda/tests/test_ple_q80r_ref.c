/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The device row access decoder (cuda_kernels/ple_q80r.h) compiled as C, on the CPU: every row
 * of Ingot mode 3 Q8_0 row access tables (BF16-sourced, scale escapes, zero, no-127 and arbitrary
 * blocks; short last groups and blocks; groups of 1, 8, 16, 256) decodes from the table image
 * and the block area to the source bytes. A flipped stream word must change a row. Built with
 * -DQ80R_RED=1 (code context without the median) it must fail: make test-ple-q80r-ref-red.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda_kernels/ple_q80r.h"
#include "ingot/codec/ingot_q8.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/core/ingot_ggml.h"
#include "ingot/tests/ingot_test_files.h"

#define Q8_DTYPE ((ingot_dtype)(INGOT_DTYPE_GGML + INGOT_GGML_Q8_0))

static int failures;

#define CHECK(c, ...) do { if (!(c)) { failures++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                                       printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint8_t *mixed(size_t rows, size_t cols) {
    uint8_t *q = test_q8_tensor(rows, cols, 0.02);
    for (size_t b = 0; b < rows * cols / 32; b++) {
        uint8_t *blk = q + b * 34;
        switch (test_next() % 23) {
        case 0:
            memset(blk, 0, 34);
            break;
        case 1: {
            uint16_t d16 = test_f32_to_f16((float)(0.0003 + 1e-6 * (double)(test_next() % 1000)));
            blk[0] = (uint8_t)d16;
            blk[1] = (uint8_t)(d16 >> 8);
            break;
        }
        case 2:
            for (int k = 0; k < 32; k++)
                if (blk[2 + k] == 127 || blk[2 + k] == (uint8_t)-127)
                    blk[2 + k] = 100;
            break;
        case 3:
            for (int k = 0; k < 34; k++)
                blk[k] = (uint8_t)test_next();
            break;
        default:
            break;
        }
    }
    return q;
}

/* Rows whose device-decoded bytes differ from src (corrupt rows count too). */
static uint64_t bad_rows(const uint8_t *payload, uint64_t size, const uint8_t *src, uint64_t rows,
                         uint64_t cols) {
    ingot_qrow_reader *r = NULL;
    if (ingot_qrow_reader_open(Q8_DTYPE, rows, cols, payload, size, &r))
        return rows;
    uint8_t *image = malloc(INGOT_Q8_ROW_IMAGE_BYTES), out[34 * Q80R_MAX_BLK];
    unsigned int d16[Q80R_MAX_BLK];
    uint64_t rpb = ingot_qrow_reader_rows_per_block(r), blocks = (rows + rpb - 1) / rpb, bad = 0;
    uint32_t group = ingot_qrow_reader_group_rows(r);
    const uint8_t *area = payload + ingot_qrow_reader_area_offset(r);
    int nblk = (int)(cols / 32);
    int no_image = ingot_q8_row_image(r, image) != 0;
    for (uint64_t i = 0; !no_image && i < rows; i++) {
        int target = 0;
        const unsigned short *end = 0;
        const unsigned short *w = q80r_locate(area, blocks, i, rpb, group, &target, &end);
        int corrupt = q80r_row(image, (const unsigned short *)(image + Q80R_TABLES), w, end,
                               target, nblk, d16, out);
        bad += corrupt || memcmp(out, src + i * (cols / 32 * 34), (size_t)(cols / 32 * 34));
    }
    ingot_qrow_reader_close(r);
    free(image);
    return no_image ? rows : bad;
}

int main(void) {
    static const struct { uint64_t rows, cols; uint32_t g; } cases[] = {
        {5000, 128, 16}, {3001, 256, 8}, {40, 128, 16}, {700, 128, 1}, {2048, 128, 256},
    };
    test_rng = 31;
    printf("Q80R_RED=%d\n", Q80R_RED);
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        uint64_t rows = cases[k].rows, cols = cases[k].cols;
        uint8_t *q = mixed(rows, cols);
        ingot_qtensor_plan *p = NULL;
        ingot_sink s = {.fd = INGOT_SINK_MEMORY};
        int rc = ingot_qtensor_plan_create_rows(Q8_DTYPE, q, rows, cols, cases[k].g, NULL, 2, &p);
        if (!rc)
            rc = ingot_qtensor_encode(p, 2, &s);
        CHECK(rc == 0, "encode case %zu: %d", k, rc);
        uint64_t bad = rc ? rows : bad_rows(s.mem, s.pos, q, rows, cols);
        printf("  %llu x %llu, groups of %u: %llu of %llu rows differ\n",
               (unsigned long long)rows, (unsigned long long)cols, cases[k].g,
               (unsigned long long)bad, (unsigned long long)rows);
        CHECK(bad == 0, "case %zu: %llu rows differ", k, (unsigned long long)bad);
        if (k == 0 && !rc) { /* red: a flipped word in block 0 changes some row */
            ingot_qrow_reader *r = NULL;
            ingot_qrow_reader_open(Q8_DTYPE, rows, cols, s.mem, s.pos, &r);
            uint64_t area = ingot_qrow_reader_area_offset(r), first = area + 8 * 4;
            uint32_t raw_bytes = ingot_load_u32(s.mem + first);
            uint64_t words = first + Q80R_HEADER + ((raw_bytes + 1) & ~1u);
            ingot_qrow_reader_close(r);
            s.mem[words + 301] ^= 0x04;
            uint64_t flipped = bad_rows(s.mem, s.pos, q, rows, cols);
            printf("  flipped word: %llu rows differ\n", (unsigned long long)flipped);
            CHECK(flipped > 0, "a flipped stream word went unnoticed");
            /* a group stream cut short is corrupt, and nothing past its end is read */
            uint8_t *image = malloc(INGOT_Q8_ROW_IMAGE_BYTES), out[34 * Q80R_MAX_BLK];
            unsigned int d16[Q80R_MAX_BLK];
            const unsigned short *w = (const unsigned short *)(s.mem + words);
            ingot_qrow_reader_open(Q8_DTYPE, rows, cols, s.mem, s.pos, &r);
            int cut = image && !ingot_q8_row_image(r, image) &&
                      q80r_row(image, (const unsigned short *)(image + Q80R_TABLES), w, w + 40,
                               3, (int)(cols / 32), d16, out) != 0;
            printf("  stream cut to 40 words: %s\n", cut ? "corrupt" : "NOT FLAGGED");
            CHECK(cut, "a short stream went unnoticed");
            ingot_qrow_reader_close(r);
            free(image);
        }
        ingot_qtensor_plan_free(p);
        free(s.mem);
        free(q);
    }
    printf("test_ple_q80r_ref: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}
