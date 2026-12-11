/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fuzz_ingot_header.c
 * @brief  libFuzzer harness for the .ingot header and directory parsers (built with ASan + UBSan by
 *         `make -C ingot ingot-fuzz`). The input is used two ways:
 *           1. as a whole file in memory: header parse, then the directory, its entry checks and
 *              (version 4 and later) the directory tail, parsed where the header puts them
 *           2. as a stream: ingot_stream_decode from a forward-only callback input, with the
 *              output discarded (refused past 64 MiB, so a decode stays short)
 *         Run with -malloc_limit_mb so any allocation sized from an unchecked field is a crash.
 *
 *   ingot/build/fuzz_ingot_header CORPUS_DIR -malloc_limit_mb=512 -max_total_time=N
 *   (seed the corpus with small .ingot files, e.g. ingot/build/test_data/ after `make test`)
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <string.h>

#include "ingot/container/ingot_dirtail.h"
#include "ingot/container/ingot_header.h"
#include "ingot/container/ingot_stream.h"
#include "ingot/core/ingot_input.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

static void as_file(const uint8_t *data, size_t size)
{
    ingot_file_header h;
    ingot_entry *entries = NULL;
    ingot_dir_tail tail;
    uint64_t used = 0;

    if (ingot_header_parse(data, size, &h) != 0 || h.dir_offset > size ||
        h.dir_size > size - h.dir_offset)
        return;
    const uint8_t *dir = data + h.dir_offset;
    if (ingot_directory_parse_used(dir, h.dir_size, h.entry_count, &entries, &used) != 0)
        return;
    int rc = 0;
    for (size_t i = 0; !rc && i < h.entry_count; i++)
        rc = ingot_entry_check(&entries[i], &h);
    if (!rc && h.version >= 4 &&
        ingot_dir_tail_parse(dir + used, (size_t)(h.dir_size - used), entries, h.entry_count,
                             &tail) == 0)
        ingot_dir_tail_release(&tail);
    ingot_entries_free(entries, h.entry_count);
}

typedef struct {
    const uint8_t *data;
    size_t size, at;
} mem_input;

static int mem_read(void *ctx, void *buf, size_t n, size_t *got)
{
    mem_input *m = ctx;
    *got = n < m->size - m->at ? n : m->size - m->at;
    memcpy(buf, m->data + m->at, *got);
    m->at += *got;
    return 0;
}

static int sink(void *ctx, const void *buf, size_t n)
{
    uint64_t *total = ctx;
    (void)buf;
    *total += n;
    return *total > (64u << 20) ? -1 : 0;
}

static void as_stream(const uint8_t *data, size_t size)
{
    mem_input m = {.data = data, .size = size};
    ingot_input *in = NULL;
    uint64_t total = 0;

    if (ingot_input_open_callback(mem_read, &m, &in) != 0)
        return;
    ingot_stream_decode(in, sink, &total, NULL, NULL);
    ingot_input_close(in);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    as_file(data, size);
    as_stream(data, size);
    return 0;
}
