/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ingottt_file.c
 * @brief IngotTT artifacts: the trailer, the logical directory, whole-file encode and
 *   expand. Format: ft_tt_ingottt_file.h.
 *
 * @status expand(encode(x)) == x byte for byte (tests + the served Qwen3.8 artifacts).
 * @issues None
 * @todo None
 */

#define _DEFAULT_SOURCE

#include "ft_tt_ingottt_file.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define ALIGN64(x) (((x) + 63u) & ~(uint64_t)63u)
#define WRITE_BUFFER_BYTES (1u << 20)
#define EXPAND_CHUNK_TILES 960u

/* ---------------------------------------------------------------- small helpers */

static uint64_t load_le64(const unsigned char *p)
{
    uint64_t v = 0;
    int i;

    for (i = 7; i >= 0; i--)
        v = v << 8 | p[i];
    return v;
}

static uint32_t load_le32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void store_le64(unsigned char *p, uint64_t v)
{
    int i;

    for (i = 0; i < 8; i++)
        p[i] = (unsigned char)(v >> (8 * i));
}

static void store_le32(unsigned char *p, uint32_t v)
{
    p[0] = (unsigned char)v;
    p[1] = (unsigned char)(v >> 8);
    p[2] = (unsigned char)(v >> 16);
    p[3] = (unsigned char)(v >> 24);
}

typedef struct {
    const unsigned char *base;
    uint64_t bytes;
    int fd;
} mapped_file;

static int map_file(const char *path, mapped_file *out)
{
    struct stat status;
    void *base;

    memset(out, 0, sizeof(*out));
    out->fd = open(path, O_RDONLY);
    if (out->fd < 0)
        return FT_TT_INGOTTT_EIO;
    if (fstat(out->fd, &status) != 0 || status.st_size < (off_t)sizeof(ft_tt_artifact_header)) {
        close(out->fd);
        return FT_TT_INGOTTT_EIO;
    }
    base = mmap(NULL, (size_t)status.st_size, PROT_READ, MAP_SHARED, out->fd, 0);
    if (base == MAP_FAILED) {
        close(out->fd);
        return FT_TT_INGOTTT_EIO;
    }
    (void)madvise(base, (size_t)status.st_size, MADV_SEQUENTIAL);
    out->base = base;
    out->bytes = (uint64_t)status.st_size;
    return FT_TT_INGOTTT_OK;
}

static void unmap_file(mapped_file *file)
{
    if (file->base)
        munmap((void *)file->base, (size_t)file->bytes);
    if (file->fd >= 0)
        close(file->fd);
    memset(file, 0, sizeof(*file));
}

/** Drop the mapping's pages of [offset, offset+length): the walk is done with them. */
static void release_pages(const mapped_file *file, uint64_t offset, uint64_t length)
{
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    uint64_t start = (offset + page - 1u) / page * page;
    uint64_t stop = (offset + length) / page * page;

    if (stop > start)
        (void)madvise((void *)(file->base + start), (size_t)(stop - start), MADV_DONTNEED);
}

/** A sequential writer that knows its own position. */
typedef struct {
    FILE *out;
    uint64_t cursor;
    int failed;
} file_writer;

static void writer_put(file_writer *w, const void *bytes, uint64_t length)
{
    if (w->failed || length == 0u)
        return;
    if (fwrite(bytes, 1, (size_t)length, w->out) != (size_t)length)
        w->failed = 1;
    w->cursor += length;
}

static void writer_zeros_to(file_writer *w, uint64_t target)
{
    static const unsigned char zeros[4096];

    if (target < w->cursor) {
        w->failed = 1;
        return;
    }
    while (w->cursor < target && !w->failed)
        writer_put(w, zeros, target - w->cursor < sizeof(zeros) ? target - w->cursor
                                                                : sizeof(zeros));
}

static int artifact_check(const mapped_file *file, ft_tt_artifact_header *header)
{
    memcpy(header, file->base, sizeof(*header));
    if (header->magic != FT_TT_ARTIFACT_MAGIC || header->version < FT_TT_ARTIFACT_VERSION_MIN ||
        header->version > FT_TT_ARTIFACT_VERSION ||
        header->directory_offset + (uint64_t)header->tensor_count * FT_TT_ARTIFACT_ENTRY_BYTES >
            file->bytes)
        return FT_TT_INGOTTT_ECORRUPT;
    return FT_TT_INGOTTT_OK;
}

/* ---------------------------------------------------------------- entries + trailer */

int ft_tt_ingottt_entry_codable(const ft_tt_artifact_entry *entry)
{
    if (!entry || entry->format != FT_TT_FORMAT_BFP8_B ||
        entry->layout != FT_TT_LAYOUT_MATMUL_NMAJOR || entry->n_dims != 2u ||
        entry->tile_rows == 0u || entry->tile_cols == 0u ||
        entry->byte_count != (uint64_t)entry->tile_rows * entry->tile_cols *
                                 FT_TT_INGOTTT_TILE_BYTES)
        return 0;
    switch (entry->role) {
    case FT_TT_ROLE_LM_HEAD:
    case FT_TT_ROLE_ATTENTION:
    case FT_TT_ROLE_FFN_UP:
    case FT_TT_ROLE_FFN_DOWN:
    case FT_TT_ROLE_SSM_IN:
    case FT_TT_ROLE_SSM_OUT:
    case FT_TT_ROLE_SSM_GATE:
    case FT_TT_ROLE_PROJECTION:
        return 1;
    default:
        return 0;
    }
}

void ft_tt_ingottt_trailer_entry(const ft_tt_ingottt_trailer *trailer, uint32_t index,
                                 ft_tt_ingottt_source_entry *out_entry)
{
    const unsigned char *record = trailer->records + (uint64_t)index * FT_TT_INGOTTT_RECORD_BYTES;

    out_entry->data_offset = load_le64(record);
    out_entry->byte_count = load_le64(record + 8);
    out_entry->format = load_le32(record + 16);
}

static int trailer_entry_consistent(const ft_tt_artifact_entry *stored,
                                    const ft_tt_ingottt_source_entry *source)
{
    if (stored->format == FT_TT_FORMAT_INGOTTT_E2) {
        ft_tt_artifact_entry as_source = *stored;

        as_source.format = source->format;
        as_source.byte_count = source->byte_count;
        return ft_tt_ingottt_entry_codable(&as_source);
    }
    return stored->format == source->format && stored->byte_count == source->byte_count;
}

int ft_tt_ingottt_trailer_read(const unsigned char *base, uint64_t bytes,
                               const ft_tt_artifact_header *header,
                               const ft_tt_artifact_entry *directory,
                               ft_tt_ingottt_trailer *out_trailer)
{
    const unsigned char *footer;
    uint64_t directory_end;
    uint32_t index;

    if (!base || !header || !directory || !out_trailer || bytes < FT_TT_INGOTTT_FOOTER_BYTES ||
        !(header->flags & FT_TT_ARTIFACT_FLAG_INGOTTT))
        return FT_TT_INGOTTT_ECORRUPT;
    footer = base + bytes - FT_TT_INGOTTT_FOOTER_BYTES;
    memset(out_trailer, 0, sizeof(*out_trailer));
    out_trailer->extension_offset = load_le64(footer);
    out_trailer->tail_offset = load_le64(footer + 8);
    out_trailer->tail_bytes = load_le64(footer + 16);
    directory_end = header->directory_offset +
                    (uint64_t)header->tensor_count * FT_TT_ARTIFACT_ENTRY_BYTES;
    if (load_le32(footer + 28) != FT_TT_INGOTTT_FOOTER_MAGIC ||
        load_le32(footer + 24) != FT_TT_INGOTTT_FILE_VERSION ||
        out_trailer->tail_offset != directory_end ||
        out_trailer->tail_offset + out_trailer->tail_bytes != out_trailer->extension_offset ||
        out_trailer->extension_offset + FT_TT_INGOTTT_EXT_HEADER_BYTES +
                (uint64_t)header->tensor_count * FT_TT_INGOTTT_RECORD_BYTES +
                FT_TT_INGOTTT_FOOTER_BYTES != bytes)
        return FT_TT_INGOTTT_ECORRUPT;
    memcpy(&out_trailer->source_header, base + out_trailer->extension_offset,
           sizeof(out_trailer->source_header));
    out_trailer->records = base + out_trailer->extension_offset + FT_TT_INGOTTT_EXT_HEADER_BYTES;
    if (out_trailer->source_header.magic != FT_TT_ARTIFACT_MAGIC ||
        out_trailer->source_header.tensor_count != header->tensor_count ||
        (out_trailer->source_header.flags & FT_TT_ARTIFACT_FLAG_INGOTTT) ||
        (out_trailer->source_header.flags | FT_TT_ARTIFACT_FLAG_INGOTTT) != header->flags)
        return FT_TT_INGOTTT_ECORRUPT;
    for (index = 0; index < header->tensor_count; index++) {
        ft_tt_ingottt_source_entry source;

        ft_tt_ingottt_trailer_entry(out_trailer, index, &source);
        if (!trailer_entry_consistent(&directory[index], &source) ||
            directory[index].data_offset + directory[index].byte_count > directory_end)
            return FT_TT_INGOTTT_ECORRUPT;
    }
    return FT_TT_INGOTTT_OK;
}

void ft_tt_ingottt_logical_entry(const ft_tt_artifact_entry *stored,
                                 const ft_tt_ingottt_source_entry *source,
                                 ft_tt_artifact_entry *out_entry)
{
    *out_entry = *stored;
    if (stored->format != FT_TT_FORMAT_INGOTTT_E2)
        return;
    out_entry->format = source->format;
    out_entry->byte_count = source->byte_count;
    out_entry->data_offset = UINT64_MAX - source->byte_count;
}

int ft_tt_ingottt_entry_view(const unsigned char *base, uint64_t bytes,
                             const ft_tt_artifact_entry *entry, ft_tt_ingottt_view *out_view)
{
    if (!base || !entry || entry->format != FT_TT_FORMAT_INGOTTT_E2 ||
        entry->data_offset + entry->byte_count > bytes)
        return FT_TT_INGOTTT_ECORRUPT;
    return ft_tt_ingottt_view_open(base + entry->data_offset, entry->byte_count,
                                   entry->tile_rows, entry->tile_cols, out_view);
}

/* ---------------------------------------------------------------- encode */

static int encode_payloads(const mapped_file *source, const ft_tt_artifact_header *header,
                           ft_tt_artifact_entry *directory, file_writer *w,
                           ft_tt_ingottt_file_stats *stats)
{
    uint32_t index;

    for (index = 0; index < header->tensor_count && !w->failed; index++) {
        ft_tt_artifact_entry *entry = &directory[index];
        const unsigned char *payload = source->base + entry->data_offset;

        if (entry->data_offset + entry->byte_count > source->bytes)
            return FT_TT_INGOTTT_ECORRUPT;
        writer_zeros_to(w, ALIGN64(w->cursor));
        if (ft_tt_ingottt_entry_codable(entry)) {
            ft_tt_ingottt_tensor_stats tensor;

            if (ft_tt_ingottt_encode_tensor(payload, entry->tile_rows, entry->tile_cols, w->out,
                                            &tensor) != FT_TT_INGOTTT_OK)
                return FT_TT_INGOTTT_EIO;
            stats->coded_tensors++;
            stats->tiles += tensor.tiles;
            stats->escapes += tensor.escapes;
            stats->coded_source_bytes += tensor.source_bytes;
            stats->coded_encoded_bytes += tensor.encoded_bytes;
            entry->format = FT_TT_FORMAT_INGOTTT_E2;
            entry->data_offset = w->cursor;
            entry->byte_count = tensor.encoded_bytes;
            w->cursor += tensor.encoded_bytes;
        } else {
            stats->raw_tensors++;
            entry->data_offset = w->cursor;
            writer_put(w, payload, entry->byte_count);
        }
        release_pages(source, (uint64_t)(payload - source->base), entry->byte_count);
    }
    return w->failed ? FT_TT_INGOTTT_EIO : FT_TT_INGOTTT_OK;
}

static void encode_trailer(const mapped_file *source, const ft_tt_artifact_header *header,
                           const ft_tt_artifact_entry *source_directory, file_writer *w)
{
    unsigned char ext_header[FT_TT_INGOTTT_EXT_HEADER_BYTES] = {0};
    unsigned char footer[FT_TT_INGOTTT_FOOTER_BYTES];
    uint64_t source_directory_end = header->directory_offset +
                                    (uint64_t)header->tensor_count * FT_TT_ARTIFACT_ENTRY_BYTES;
    uint64_t tail_offset = w->cursor, extension_offset;
    uint32_t index;

    writer_put(w, source->base + source_directory_end, source->bytes - source_directory_end);
    extension_offset = w->cursor;
    memcpy(ext_header, header, sizeof(*header));
    writer_put(w, ext_header, sizeof(ext_header));
    for (index = 0; index < header->tensor_count; index++) {
        unsigned char record[FT_TT_INGOTTT_RECORD_BYTES] = {0};

        store_le64(record, source_directory[index].data_offset);
        store_le64(record + 8, source_directory[index].byte_count);
        store_le32(record + 16, source_directory[index].format);
        writer_put(w, record, sizeof(record));
    }
    store_le64(footer, extension_offset);
    store_le64(footer + 8, tail_offset);
    store_le64(footer + 16, source->bytes - source_directory_end);
    store_le32(footer + 24, FT_TT_INGOTTT_FILE_VERSION);
    store_le32(footer + 28, FT_TT_INGOTTT_FOOTER_MAGIC);
    writer_put(w, footer, sizeof(footer));
}

static int encode_into(const mapped_file *source, FILE *out, ft_tt_ingottt_file_stats *stats)
{
    ft_tt_artifact_header header, written;
    ft_tt_artifact_entry *directory;
    const ft_tt_artifact_entry *source_directory;
    file_writer w = {out, 0, 0};
    int rc;

    if (artifact_check(source, &header) != FT_TT_INGOTTT_OK ||
        (header.flags & FT_TT_ARTIFACT_FLAG_INGOTTT) ||
        header.data_offset < sizeof(header))
        return FT_TT_INGOTTT_ECORRUPT;
    source_directory = (const ft_tt_artifact_entry *)(source->base + header.directory_offset);
    directory = malloc((size_t)header.tensor_count * sizeof(*directory) + 1u);
    if (!directory)
        return FT_TT_INGOTTT_EINVAL;
    memcpy(directory, source_directory, (size_t)header.tensor_count * sizeof(*directory));
    writer_put(&w, &header, sizeof(header));
    writer_zeros_to(&w, header.data_offset);
    rc = encode_payloads(source, &header, directory, &w, stats);
    if (rc == FT_TT_INGOTTT_OK) {
        written = header;
        writer_zeros_to(&w, ALIGN64(w.cursor));
        written.directory_offset = w.cursor;
        writer_put(&w, directory, (uint64_t)header.tensor_count * sizeof(*directory));
        encode_trailer(source, &header, source_directory, &w);
        written.flags |= FT_TT_ARTIFACT_FLAG_INGOTTT;
        written.total_bytes = w.cursor;
        stats->encoded_bytes = w.cursor;
        if (w.failed || fflush(out) != 0 || fseek(out, 0, SEEK_SET) != 0 ||
            fwrite(&written, sizeof(written), 1, out) != 1)
            rc = FT_TT_INGOTTT_EIO;
    }
    free(directory);
    return rc;
}

int ft_tt_ingottt_encode_file(const char *source_path, const char *out_path,
                              ft_tt_ingottt_file_stats *stats)
{
    ft_tt_ingottt_file_stats local;
    mapped_file source;
    FILE *out;
    int rc;

    if (!source_path || !out_path)
        return FT_TT_INGOTTT_EINVAL;
    if (!stats)
        stats = &local;
    memset(stats, 0, sizeof(*stats));
    if (map_file(source_path, &source) != FT_TT_INGOTTT_OK)
        return FT_TT_INGOTTT_EIO;
    stats->source_bytes = source.bytes;
    out = fopen(out_path, "wb");
    if (!out) {
        unmap_file(&source);
        return FT_TT_INGOTTT_EIO;
    }
    (void)setvbuf(out, NULL, _IOFBF, WRITE_BUFFER_BYTES);
    rc = encode_into(&source, out, stats);
    if (fclose(out) != 0 && rc == FT_TT_INGOTTT_OK)
        rc = FT_TT_INGOTTT_EIO;
    unmap_file(&source);
    return rc;
}

/* ---------------------------------------------------------------- expand */

static int expand_coded(const mapped_file *in, const ft_tt_artifact_entry *entry,
                        file_writer *w, unsigned char *buffer, ft_tt_ingottt_file_stats *stats)
{
    ft_tt_ingottt_view view;
    uint64_t total, offset;
    const uint64_t chunk = (uint64_t)EXPAND_CHUNK_TILES * FT_TT_INGOTTT_TILE_BYTES;

    if (ft_tt_ingottt_entry_view(in->base, in->bytes, entry, &view) != FT_TT_INGOTTT_OK)
        return FT_TT_INGOTTT_ECORRUPT;
    total = ft_tt_ingottt_view_decoded_bytes(&view);
    for (offset = 0; offset < total && !w->failed; offset += chunk) {
        uint64_t length = total - offset < chunk ? total - offset : chunk;

        if (ft_tt_ingottt_decode_range(&view, offset, length, buffer) != FT_TT_INGOTTT_OK)
            return FT_TT_INGOTTT_ECORRUPT;
        writer_put(w, buffer, length);
    }
    stats->coded_tensors++;
    stats->tiles += total / FT_TT_INGOTTT_TILE_BYTES;
    stats->escapes += view.header.escapes;
    stats->coded_source_bytes += total;
    stats->coded_encoded_bytes += entry->byte_count;
    release_pages(in, entry->data_offset, entry->byte_count);
    return FT_TT_INGOTTT_OK;
}

/** Entry indices in ascending source data_offset, so the output is written front to back. */
static uint32_t *expand_order(const ft_tt_ingottt_trailer *trailer, uint32_t count)
{
    uint32_t *order = malloc((size_t)count * sizeof(*order) + 1u);
    uint32_t i, j;

    if (!order)
        return NULL;
    for (i = 0; i < count; i++) {
        ft_tt_ingottt_source_entry key;

        ft_tt_ingottt_trailer_entry(trailer, i, &key);
        for (j = i; j > 0; j--) {
            ft_tt_ingottt_source_entry prior;

            ft_tt_ingottt_trailer_entry(trailer, order[j - 1], &prior);
            if (prior.data_offset <= key.data_offset)
                break;
            order[j] = order[j - 1];
        }
        order[j] = i;
    }
    return order;
}

static int expand_payloads(const mapped_file *in, const ft_tt_artifact_entry *directory,
                           const ft_tt_ingottt_trailer *trailer, file_writer *w,
                           ft_tt_ingottt_file_stats *stats)
{
    const uint32_t count = trailer->source_header.tensor_count;
    uint32_t *order = expand_order(trailer, count);
    unsigned char *buffer = malloc((size_t)EXPAND_CHUNK_TILES * FT_TT_INGOTTT_TILE_BYTES);
    int rc = order && buffer ? FT_TT_INGOTTT_OK : FT_TT_INGOTTT_EINVAL;
    uint32_t i;

    for (i = 0; i < count && rc == FT_TT_INGOTTT_OK && !w->failed; i++) {
        const ft_tt_artifact_entry *entry = &directory[order[i]];
        ft_tt_ingottt_source_entry source;

        ft_tt_ingottt_trailer_entry(trailer, order[i], &source);
        writer_zeros_to(w, source.data_offset);
        if (entry->format == FT_TT_FORMAT_INGOTTT_E2) {
            rc = expand_coded(in, entry, w, buffer, stats);
        } else {
            stats->raw_tensors++;
            writer_put(w, in->base + entry->data_offset, entry->byte_count);
        }
    }
    free(order);
    free(buffer);
    return rc != FT_TT_INGOTTT_OK ? rc : w->failed ? FT_TT_INGOTTT_EIO : FT_TT_INGOTTT_OK;
}

static int expand_into(const mapped_file *in, FILE *out, ft_tt_ingottt_file_stats *stats)
{
    ft_tt_artifact_header header;
    const ft_tt_artifact_entry *directory;
    ft_tt_ingottt_trailer trailer;
    file_writer w = {out, 0, 0};
    uint32_t index;
    int rc;

    if (artifact_check(in, &header) != FT_TT_INGOTTT_OK)
        return FT_TT_INGOTTT_ECORRUPT;
    directory = (const ft_tt_artifact_entry *)(in->base + header.directory_offset);
    if (ft_tt_ingottt_trailer_read(in->base, in->bytes, &header, directory, &trailer) !=
        FT_TT_INGOTTT_OK)
        return FT_TT_INGOTTT_ECORRUPT;
    writer_put(&w, &trailer.source_header, sizeof(trailer.source_header));
    rc = expand_payloads(in, directory, &trailer, &w, stats);
    if (rc != FT_TT_INGOTTT_OK)
        return rc;
    writer_zeros_to(&w, trailer.source_header.directory_offset);
    for (index = 0; index < header.tensor_count; index++) {
        ft_tt_ingottt_source_entry source;
        ft_tt_artifact_entry entry = directory[index];

        ft_tt_ingottt_trailer_entry(&trailer, index, &source);
        entry.format = source.format;
        entry.byte_count = source.byte_count;
        entry.data_offset = source.data_offset;
        writer_put(&w, &entry, sizeof(entry));
    }
    writer_put(&w, in->base + trailer.tail_offset, trailer.tail_bytes);
    stats->encoded_bytes = in->bytes;
    stats->source_bytes = w.cursor;
    return w.failed ? FT_TT_INGOTTT_EIO : FT_TT_INGOTTT_OK;
}

int ft_tt_ingottt_expand_file(const char *ingottt_path, const char *out_path,
                              ft_tt_ingottt_file_stats *stats)
{
    ft_tt_ingottt_file_stats local;
    mapped_file in;
    FILE *out;
    int rc;

    if (!ingottt_path || !out_path)
        return FT_TT_INGOTTT_EINVAL;
    if (!stats)
        stats = &local;
    memset(stats, 0, sizeof(*stats));
    if (map_file(ingottt_path, &in) != FT_TT_INGOTTT_OK)
        return FT_TT_INGOTTT_EIO;
    out = fopen(out_path, "wb");
    if (!out) {
        unmap_file(&in);
        return FT_TT_INGOTTT_EIO;
    }
    (void)setvbuf(out, NULL, _IOFBF, WRITE_BUFFER_BYTES);
    rc = expand_into(&in, out, stats);
    if (fclose(out) != 0 && rc == FT_TT_INGOTTT_OK)
        rc = FT_TT_INGOTTT_EIO;
    unmap_file(&in);
    return rc;
}
