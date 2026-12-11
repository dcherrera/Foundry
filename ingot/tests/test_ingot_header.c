/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_header.c
 * @brief  Crafted headers that would make a reader allocate from unchecked fields are refused
 *         before any allocation: an entry count the directory cannot hold, a directory over
 *         INGOT_MAX_DIR_BYTES, past the end of the file or with an overflowing range; the stream
 *         decoder's directory buffer grows with the bytes that arrive, not the claimed size.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif

#include "lib/test.h"
#include "ingot/codec/ingot_block.h"
#include "ingot/container/ingot_header.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_stream.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_input.h"

#define DIR "build/test_data"

/* A version 2 header with an empty source header; the directory right after it. */
static void make_header(uint8_t *h, uint32_t entries, uint64_t dir_offset, uint64_t dir_size,
                        uint64_t file_size) {
    memset(h, 0, INGOT_HEADER_BYTES);
    memcpy(h, INGOT_MAGIC, INGOT_MAGIC_BYTES);
    ingot_store_u32(h + 4, 2);
    ingot_store_u32(h + 8, entries);
    ingot_store_u32(h + 12, INGOT_SOURCE_SAFETENSORS);
    ingot_store_u64(h + 16, INGOT_HEADER_BYTES);
    ingot_store_u64(h + 32, dir_offset);
    ingot_store_u64(h + 40, dir_size);
    ingot_store_u64(h + 56, file_size);
}

static int parse(uint32_t entries, uint64_t dir_offset, uint64_t dir_size, uint64_t file_size) {
    uint8_t h[INGOT_HEADER_BYTES];
    ingot_file_header out;
    make_header(h, entries, dir_offset, dir_size, file_size);
    return ingot_header_parse(h, sizeof(h), &out);
}

/* Bytes the allocator holds now (0: not measurable on this platform). */
static uint64_t heap_in_use(void) {
#ifdef __APPLE__
    malloc_statistics_t st;
    malloc_zone_statistics(NULL, &st);
    return st.size_in_use;
#elif defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 33)
    struct mallinfo2 mi = mallinfo2();
    return mi.uordblks + mi.hblkhd;
#else
    return 0;
#endif
}

/* An in-memory input that records the largest heap seen while it is read. */
typedef struct {
    const uint8_t *data;
    size_t size, at;
    uint64_t peak;
} mem_input;

static int mem_read(void *ctx, void *buf, size_t n, size_t *got) {
    mem_input *m = ctx;
    uint64_t now = heap_in_use();
    m->peak = now > m->peak ? now : m->peak;
    *got = n < m->size - m->at ? n : m->size - m->at;
    memcpy(buf, m->data + m->at, *got);
    m->at += *got;
    return 0;
}

static int discard(void *ctx, const void *buf, size_t n) {
    (void)ctx;
    (void)buf;
    (void)n;
    return 0;
}

static int stream(const uint8_t *data, size_t size, uint64_t *peak) {
    mem_input m = {.data = data, .size = size};
    ingot_input *in = NULL;
    int rc = ingot_input_open_callback(mem_read, &m, &in);
    if (!rc)
        rc = ingot_stream_decode(in, discard, NULL, NULL, NULL);
    ingot_input_close(in);
    if (peak)
        *peak = m.peak;
    return rc;
}

static void test_entry_count_bounded_by_directory(void) {
    const uint64_t dir = 4096, at = INGOT_HEADER_BYTES, end = at + dir;
    const uint32_t fits = (uint32_t)(dir / INGOT_ENTRY_FIXED_BYTES);
    ASSERT_INT_EQ(0, parse(fits, at, dir, end));
    ASSERT_INT_EQ(-INGOT_EFORMAT, parse(fits + 1, at, dir, end));
    ASSERT_INT_EQ(-INGOT_EFORMAT, parse(UINT32_MAX, at, dir, end));
    ASSERT_INT_EQ(-INGOT_EFORMAT, parse(1, at, 0, at));
}

static void test_directory_size_capped(void) {
    const uint64_t at = INGOT_HEADER_BYTES, big = 1ull << 40;
    ASSERT_INT_EQ(0, parse(1, at, INGOT_MAX_DIR_BYTES, big));
    ASSERT_INT_EQ(-INGOT_EFORMAT, parse(1, at, INGOT_MAX_DIR_BYTES + 1ull, big));
    ASSERT_INT_EQ(-INGOT_EFORMAT, parse(1, at, 5ull << 30, big));
}

static void test_directory_inside_file(void) {
    const uint64_t at = INGOT_HEADER_BYTES;
    ASSERT_INT_EQ(-INGOT_EFORMAT, parse(1, at, 4096, at + 4095));     /* past the end */
    ASSERT_INT_EQ(-INGOT_EFORMAT, parse(1, at + 8192, 64, at + 4096)); /* starts past it */
    ASSERT_INT_EQ(-INGOT_EFORMAT, parse(1, UINT64_MAX - 7, 64, UINT64_MAX)); /* wraps */
}

/* The parser refuses a count its bytes cannot hold, before it sizes the entry array (a count
 * whose array size overflows would otherwise fail as -INGOT_ENOMEM, or allocate). */
static void test_directory_parse_refuses_count(void) {
    uint8_t dir[2 * INGOT_ENTRY_FIXED_BYTES] = {0};
    ingot_entry *e = NULL;
    uint64_t used = 0;
    ASSERT_INT_EQ(0, ingot_directory_parse_used(dir, sizeof(dir), 2, &e, &used));
    ingot_entries_free(e, 2);
    e = NULL;
    ASSERT_INT_EQ(-INGOT_EFORMAT, ingot_directory_parse_used(dir, sizeof(dir) - 1, 2, &e, &used));
    ASSERT_INT_EQ(-INGOT_EFORMAT,
                  ingot_directory_parse_used(dir, sizeof(dir), (size_t)1 << 60, &e, &used));
    ASSERT_NULL(e);
}

/* The random-access reader and the stream decoder both refuse the crafted header cleanly. */
static void test_readers_refuse_crafted_header(void) {
    uint8_t file[INGOT_HEADER_BYTES + 1024] = {0};
    make_header(file, UINT32_MAX, INGOT_HEADER_BYTES, 1024, sizeof(file));
    ASSERT_INT_EQ(-INGOT_EFORMAT, stream(file, sizeof(file), NULL));
    FILE *f = fopen(DIR "/crafted.ingot", "wb");
    ASSERT_NOT_NULL(f);
    ASSERT_TRUE(fwrite(file, 1, sizeof(file), f) == sizeof(file));
    fclose(f);
    ingot_reader *r = NULL;
    ASSERT_INT_EQ(-INGOT_EFORMAT, ingot_reader_open(DIR "/crafted.ingot", &r));
    ASSERT_NULL(r);
    remove(DIR "/crafted.ingot");
}

/* A header claiming a directory near the cap, followed by 1 KiB: the stream decoder fails as
 * truncated without holding a buffer of the claimed size. */
static void test_stream_directory_grows_with_input(void) {
    const uint64_t claim = INGOT_MAX_DIR_BYTES - 64, bound = 16ull << 20;
    uint8_t file[INGOT_HEADER_BYTES + 1024] = {0};
    make_header(file, 1, INGOT_HEADER_BYTES, claim, INGOT_HEADER_BYTES + claim);
    uint64_t base = heap_in_use(), peak = 0;
    ASSERT_INT_EQ(-INGOT_ETRUNCATED, stream(file, sizeof(file), &peak));
    if (!base) {
        printf("  heap not measurable here: allocation bound not checked\n");
        return;
    }
    printf("  heap grew %.1f MiB while reading a %.0f MiB claimed directory (bound %.0f MiB)\n",
           (double)(peak - base) / 1048576.0, (double)claim / 1048576.0,
           (double)bound / 1048576.0);
    ASSERT_TRUE(peak - base < bound);
}

int main(void) {
    RUN_TEST(entry_count_bounded_by_directory);
    RUN_TEST(directory_size_capped);
    RUN_TEST(directory_inside_file);
    RUN_TEST(directory_parse_refuses_count);
    RUN_TEST(readers_refuse_crafted_header);
    RUN_TEST(stream_directory_grows_with_input);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
