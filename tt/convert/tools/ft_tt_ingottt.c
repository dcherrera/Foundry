/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ingottt.c
 * @brief IngotTT artifact tool.
 *
 *   ft_tt_ingottt encode SOURCE.fttw OUT.fttw   code every Bfp8_b matmul weight (E2)
 *   ft_tt_ingottt expand IN.fttw OUT.fttw       rebuild the exact source artifact
 *   ft_tt_ingottt verify IN.fttw [--source SOURCE.fttw]
 *        decode every coded tensor and check its stored hash; with --source, also compare
 *        every entry's logical bytes and the header/directory with the source artifact,
 *        without writing an expanded copy
 *
 * Exit 0 on success, 1 on a usage error, 2 on a failure (a mismatch included).
 *
 * @status Used on the served Qwen3.8 trunk and MTP artifacts.
 * @issues None
 * @todo None
 */

#define _DEFAULT_SOURCE

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "ft_tt_ingottt_file.h"

#define COMPARE_CHUNK_BYTES (960u * FT_TT_INGOTTT_TILE_BYTES)

static double now_seconds(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void print_stats(const char *what, const ft_tt_ingottt_file_stats *s, double seconds)
{
    printf("%s: %u coded + %u raw tensors, %llu tiles, %llu escapes (%.3f%%)\n", what,
           s->coded_tensors, s->raw_tensors, (unsigned long long)s->tiles,
           (unsigned long long)s->escapes,
           s->tiles ? 100.0 * (double)s->escapes / (double)s->tiles : 0.0);
    printf("  source %llu B, IngotTT %llu B, saved %lld B (%.3f%%); coded entries %llu -> %llu B\n",
           (unsigned long long)s->source_bytes, (unsigned long long)s->encoded_bytes,
           (long long)s->source_bytes - (long long)s->encoded_bytes,
           s->source_bytes ? 100.0 * ((double)s->source_bytes - (double)s->encoded_bytes) /
                                 (double)s->source_bytes
                           : 0.0,
           (unsigned long long)s->coded_source_bytes, (unsigned long long)s->coded_encoded_bytes);
    printf("  %.1f s\n", seconds);
}

typedef struct {
    const unsigned char *base;
    uint64_t bytes;
    int fd;
} mapped;

static int map_read(const char *path, mapped *m)
{
    struct stat st;
    void *base;

    m->fd = open(path, O_RDONLY);
    if (m->fd < 0 || fstat(m->fd, &st) != 0 || st.st_size < 40) {
        fprintf(stderr, "ft_tt_ingottt: cannot open %s\n", path);
        return -1;
    }
    base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, m->fd, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "ft_tt_ingottt: cannot map %s\n", path);
        return -1;
    }
    (void)madvise(base, (size_t)st.st_size, MADV_SEQUENTIAL);
    m->base = base;
    m->bytes = (uint64_t)st.st_size;
    return 0;
}

/** Drop the mapping's pages of [offset, offset+length): the walk is done with them, and a
 *  whole-model verify would otherwise hold both files' pages (~56 GB) as resident memory. */
static void release_pages(const mapped *m, uint64_t offset, uint64_t length)
{
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    uint64_t start = offset / page * page;
    uint64_t stop = (offset + length + page - 1u) / page * page;

    if (stop > m->bytes)
        stop = (m->bytes + page - 1u) / page * page;
    if (stop > start)
        (void)madvise((void *)(m->base + start), (size_t)(stop - start), MADV_DONTNEED);
}

/** Compare a coded entry's decoded bytes with the source payload. */
static int compare_coded(const ft_tt_ingottt_view *view, const unsigned char *source,
                         unsigned char *buffer, const char *name)
{
    uint64_t total = ft_tt_ingottt_view_decoded_bytes(view), offset;

    for (offset = 0; offset < total; offset += COMPARE_CHUNK_BYTES) {
        uint64_t length = total - offset < COMPARE_CHUNK_BYTES ? total - offset
                                                              : COMPARE_CHUNK_BYTES;

        if (ft_tt_ingottt_decode_range(view, offset, length, buffer) != FT_TT_INGOTTT_OK ||
            memcmp(buffer, source + offset, (size_t)length) != 0) {
            fprintf(stderr, "MISMATCH %s in bytes %llu..%llu\n", name, (unsigned long long)offset,
                    (unsigned long long)(offset + length));
            return -1;
        }
    }
    return 0;
}

/** One entry: hash-check a coded one; with a source, compare its logical bytes. */
static int verify_entry(const mapped *in, const ft_tt_artifact_entry *stored,
                        const ft_tt_ingottt_source_entry *record, const mapped *source,
                        unsigned char *buffer, uint64_t *escapes)
{
    ft_tt_ingottt_view view;

    if (stored->format != FT_TT_FORMAT_INGOTTT_E2)
        return source && memcmp(in->base + stored->data_offset,
                                source->base + record->data_offset,
                                (size_t)stored->byte_count) != 0
                   ? (fprintf(stderr, "MISMATCH raw %.128s\n", stored->name), -1)
                   : 0;
    if (ft_tt_ingottt_entry_view(in->base, in->bytes, stored, &view) != FT_TT_INGOTTT_OK ||
        ft_tt_ingottt_view_check_hash(&view) != FT_TT_INGOTTT_OK) {
        fprintf(stderr, "BAD %.128s: structure or hash\n", stored->name);
        return -1;
    }
    *escapes += view.header.escapes;
    return source ? compare_coded(&view, source->base + record->data_offset, buffer, stored->name)
                  : 0;
}

/** The source header and directory must be what the trailer says they were. */
static int verify_source_metadata(const ft_tt_ingottt_trailer *trailer,
                                  const ft_tt_artifact_entry *stored, const mapped *source)
{
    const ft_tt_artifact_header *h = &trailer->source_header;
    const ft_tt_artifact_entry *sd = (const ft_tt_artifact_entry *)(source->base + h->directory_offset);
    uint64_t directory_end = h->directory_offset + (uint64_t)h->tensor_count * sizeof(*sd);
    uint32_t i;

    if (memcmp(source->base, h, sizeof(*h)) != 0 || directory_end + trailer->tail_bytes != source->bytes)
        return -1;
    for (i = 0; i < h->tensor_count; i++) {
        ft_tt_ingottt_source_entry record;
        ft_tt_artifact_entry e = stored[i];

        ft_tt_ingottt_trailer_entry(trailer, i, &record);
        e.format = record.format;
        e.byte_count = record.byte_count;
        e.data_offset = record.data_offset;
        if (memcmp(&e, &sd[i], sizeof(e)) != 0)
            return -1;
    }
    return 0;
}

static int run_verify(const char *path, const char *source_path)
{
    mapped in = {0}, source = {0};
    ft_tt_artifact_header header;
    ft_tt_ingottt_trailer trailer;
    const ft_tt_artifact_entry *stored;
    unsigned char *buffer = malloc(COMPARE_CHUNK_BYTES);
    uint64_t escapes = 0;
    double start = now_seconds();
    int failed = 0;
    uint32_t i;

    if (!buffer || map_read(path, &in) != 0 || (source_path && map_read(source_path, &source) != 0))
        return 2;
    memcpy(&header, in.base, sizeof(header));
    stored = (const ft_tt_artifact_entry *)(in.base + header.directory_offset);
    if (header.directory_offset + (uint64_t)header.tensor_count * sizeof(*stored) > in.bytes ||
        ft_tt_ingottt_trailer_read(in.base, in.bytes, &header, stored, &trailer) != FT_TT_INGOTTT_OK) {
        fprintf(stderr, "ft_tt_ingottt: %s is not a valid IngotTT artifact\n", path);
        return 2;
    }
    if (source_path && verify_source_metadata(&trailer, stored, &source) != 0) {
        fprintf(stderr, "MISMATCH header/directory/tail against %s\n", source_path);
        failed = 1;
    }
    for (i = 0; i < header.tensor_count; i++) {
        ft_tt_ingottt_source_entry record;

        ft_tt_ingottt_trailer_entry(&trailer, i, &record);
        failed |= verify_entry(&in, &stored[i], &record, source_path ? &source : NULL, buffer,
                               &escapes) != 0;
        release_pages(&in, stored[i].data_offset, stored[i].byte_count);
        if (source_path)
            release_pages(&source, record.data_offset, record.byte_count);
    }
    printf("verify %s: %u entries, %llu escapes, %s%s (%.1f s)\n", path, header.tensor_count,
           (unsigned long long)escapes, failed ? "FAILED" : "ok",
           source_path ? " against the source, byte for byte" : " (hashes)", now_seconds() - start);
    free(buffer);
    return failed ? 2 : 0;
}

int main(int argc, char **argv)
{
    ft_tt_ingottt_file_stats stats;
    double start = now_seconds();
    int rc;

    if (argc == 4 && strcmp(argv[1], "encode") == 0) {
        rc = ft_tt_ingottt_encode_file(argv[2], argv[3], &stats);
        if (rc != FT_TT_INGOTTT_OK) {
            fprintf(stderr, "ft_tt_ingottt: encode failed (%d)\n", rc);
            return 2;
        }
        print_stats("encode", &stats, now_seconds() - start);
        return 0;
    }
    if (argc == 4 && strcmp(argv[1], "expand") == 0) {
        rc = ft_tt_ingottt_expand_file(argv[2], argv[3], &stats);
        if (rc != FT_TT_INGOTTT_OK) {
            fprintf(stderr, "ft_tt_ingottt: expand failed (%d)\n", rc);
            return 2;
        }
        print_stats("expand", &stats, now_seconds() - start);
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "verify") == 0)
        return run_verify(argv[2], NULL);
    if (argc == 5 && strcmp(argv[1], "verify") == 0 && strcmp(argv[3], "--source") == 0)
        return run_verify(argv[2], argv[4]);
    fprintf(stderr, "usage: ft_tt_ingottt encode SOURCE.fttw OUT.fttw\n"
                    "       ft_tt_ingottt expand IN.fttw OUT.fttw\n"
                    "       ft_tt_ingottt verify IN.fttw [--source SOURCE.fttw]\n");
    return 1;
}
