/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ingottt.c
 * @brief IngotTT v1 tensor codec: E2 exponent packing, the encoder, the validated view and
 *   the range decoder. Format: ft_tt_ingottt.h.
 *
 * @status Exact on every tile (round-trip tests + the whole-artifact gate).
 * @issues None
 * @todo None
 */

#include "ft_tt_ingottt.h"

#include <stdlib.h>
#include <string.h>

#define ALIGN64(x) (((x) + 63u) & ~(uint64_t)63u)

/* ---------------------------------------------------------------- little-endian words */

static uint32_t load_le32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void store_le32(unsigned char *p, uint32_t v)
{
    p[0] = (unsigned char)v;
    p[1] = (unsigned char)(v >> 8);
    p[2] = (unsigned char)(v >> 16);
    p[3] = (unsigned char)(v >> 24);
}

static uint64_t load_le64(const unsigned char *p)
{
    return (uint64_t)load_le32(p) | (uint64_t)load_le32(p + 4) << 32;
}

static void store_le64(unsigned char *p, uint64_t v)
{
    store_le32(p, (uint32_t)v);
    store_le32(p + 4, (uint32_t)(v >> 32));
}

/* ---------------------------------------------------------------- hash */

uint64_t ft_tt_ingottt_hash_update(uint64_t state, const void *bytes, size_t length)
{
    const unsigned char *p = bytes;
    size_t i;

    for (i = 0; i + 8u <= length; i += 8u) {
        state ^= load_le64(p + i);
        state *= 0xff51afd7ed558ccdull;
        state ^= state >> 32;
    }
    return state;
}

uint64_t ft_tt_ingottt_hash_finish(uint64_t state)
{
    state ^= state >> 33;
    state *= 0xc4ceb9fe1a85ec53ull;
    state ^= state >> 33;
    return state;
}

/* ---------------------------------------------------------------- E2 */

int ft_tt_ingottt_pack_exponents(const unsigned char exponents[64], unsigned char offsets[16],
                                 unsigned char *base)
{
    unsigned char lowest = 255u, highest = 0u;
    int i;

    for (i = 0; i < 64; i++) {
        lowest = exponents[i] < lowest ? exponents[i] : lowest;
        highest = exponents[i] > highest ? exponents[i] : highest;
    }
    if (lowest == 0u || highest - lowest > 3)
        return 0;
    memset(offsets, 0, 16);
    /* Exponent byte b of word w lands in offsets byte 4*(w/4) + b, bits 2*(w%4). */
    for (i = 0; i < 64; i++) {
        int word = i / 4, byte = i % 4;

        offsets[4 * (word / 4) + byte] |=
            (unsigned char)((unsigned)(exponents[i] - lowest) << (2 * (word % 4)));
    }
    *base = lowest;
    return 1;
}

void ft_tt_ingottt_rebuild_exponents(const unsigned char offsets[16], unsigned char base,
                                     unsigned char exponents[64])
{
    const uint32_t base4 = (uint32_t)base * 0x01010101u;
    int word;

    for (word = 0; word < 16; word++) {
        uint32_t record = load_le32(offsets + 4 * (word / 4));

        store_le32(exponents + 4 * word, ((record >> (2 * (word % 4))) & 0x03030303u) + base4);
    }
}

/* ---------------------------------------------------------------- layout */

static uint64_t record_bytes(uint32_t tile_rows)
{
    uint64_t records = ((uint64_t)tile_rows + FT_TT_INGOTTT_RECORD_TILES - 1u) /
                       FT_TT_INGOTTT_RECORD_TILES;

    return records * FT_TT_INGOTTT_RECORD_TILES * FT_TT_INGOTTT_TILE_OFFSET_BYTES;
}

uint64_t ft_tt_ingottt_strip_bytes(uint32_t tile_rows, uint64_t escapes)
{
    return record_bytes(tile_rows) + ALIGN64((uint64_t)tile_rows) +
           escapes * FT_TT_INGOTTT_TILE_EXPONENT_BYTES;
}

static uint64_t index_bytes(uint32_t tile_cols)
{
    return ALIGN64(((uint64_t)tile_cols + 1u) * 8u);
}

static void header_layout(uint32_t tile_rows, uint32_t tile_cols, ft_tt_ingottt_header *h)
{
    uint64_t tiles = (uint64_t)tile_rows * tile_cols;

    memset(h, 0, sizeof(*h));
    h->magic = FT_TT_INGOTTT_TENSOR_MAGIC;
    h->version = FT_TT_INGOTTT_TENSOR_VERSION;
    h->scheme = FT_TT_INGOTTT_SCHEME_E2;
    h->record_tiles = FT_TT_INGOTTT_RECORD_TILES;
    h->tile_rows = tile_rows;
    h->tile_cols = tile_cols;
    h->datum_offset = FT_TT_INGOTTT_HEADER_BYTES;
    h->index_offset = h->datum_offset + tiles * FT_TT_INGOTTT_TILE_DATUM_BYTES;
    h->strips_offset = h->index_offset + index_bytes(tile_cols);
}

static void header_store(const ft_tt_ingottt_header *h, unsigned char out[64])
{
    store_le32(out + 0, h->magic);
    store_le32(out + 4, h->version);
    store_le32(out + 8, h->scheme);
    store_le32(out + 12, h->record_tiles);
    store_le32(out + 16, h->tile_rows);
    store_le32(out + 20, h->tile_cols);
    store_le64(out + 24, h->datum_offset);
    store_le64(out + 32, h->index_offset);
    store_le64(out + 40, h->strips_offset);
    store_le64(out + 48, h->escapes);
    store_le64(out + 56, h->hash);
}

static void header_load(const unsigned char in[64], ft_tt_ingottt_header *h)
{
    h->magic = load_le32(in + 0);
    h->version = load_le32(in + 4);
    h->scheme = load_le32(in + 8);
    h->record_tiles = load_le32(in + 12);
    h->tile_rows = load_le32(in + 16);
    h->tile_cols = load_le32(in + 20);
    h->datum_offset = load_le64(in + 24);
    h->index_offset = load_le64(in + 32);
    h->strips_offset = load_le64(in + 40);
    h->escapes = load_le64(in + 48);
    h->hash = load_le64(in + 56);
}

/* ---------------------------------------------------------------- encoder */

static int write_all(FILE *out, const void *bytes, size_t length)
{
    return length == 0u || fwrite(bytes, 1, length, out) == length ? FT_TT_INGOTTT_OK
                                                                   : FT_TT_INGOTTT_EIO;
}

static int write_zeros(FILE *out, uint64_t length)
{
    static const unsigned char zeros[64];

    while (length > 0u) {
        size_t piece = length < sizeof(zeros) ? (size_t)length : sizeof(zeros);

        if (write_all(out, zeros, piece) != FT_TT_INGOTTT_OK)
            return FT_TT_INGOTTT_EIO;
        length -= piece;
    }
    return FT_TT_INGOTTT_OK;
}

/** Pass 1: escapes per strip into the index, the source hash into the header. */
static void encode_count_strips(const unsigned char *source, ft_tt_ingottt_header *h,
                                uint64_t *strip_offsets)
{
    uint64_t state = FT_TT_INGOTTT_HASH_SEED;
    uint64_t cursor = h->strips_offset;
    uint32_t column, row;

    for (column = 0; column < h->tile_cols; column++) {
        uint64_t escapes = 0;

        strip_offsets[column] = cursor;
        for (row = 0; row < h->tile_rows; row++) {
            const unsigned char *tile =
                source + ((uint64_t)column * h->tile_rows + row) * FT_TT_INGOTTT_TILE_BYTES;
            unsigned char offsets[16], base;

            escapes += (uint64_t)!ft_tt_ingottt_pack_exponents(tile, offsets, &base);
            state = ft_tt_ingottt_hash_update(state, tile, FT_TT_INGOTTT_TILE_BYTES);
        }
        h->escapes += escapes;
        cursor += ft_tt_ingottt_strip_bytes(h->tile_rows, escapes);
    }
    strip_offsets[h->tile_cols] = cursor;
    h->hash = ft_tt_ingottt_hash_finish(state);
}

/** Pass 3 for one column: build the strip in `strip` (sized for Kt escapes). */
static uint64_t encode_build_strip(const unsigned char *source, uint32_t tile_rows,
                                   uint32_t column, unsigned char *strip)
{
    const uint64_t records = record_bytes(tile_rows);
    unsigned char *bases = strip + records;
    unsigned char *escapes = bases + ALIGN64((uint64_t)tile_rows);
    uint64_t escape_count = 0;
    uint32_t row;

    memset(strip, 0, (size_t)(records + ALIGN64((uint64_t)tile_rows)));
    for (row = 0; row < tile_rows; row++) {
        const unsigned char *tile =
            source + ((uint64_t)column * tile_rows + row) * FT_TT_INGOTTT_TILE_BYTES;
        unsigned char *offsets = strip + (uint64_t)row * FT_TT_INGOTTT_TILE_OFFSET_BYTES;

        if (!ft_tt_ingottt_pack_exponents(tile, offsets, &bases[row])) {
            memset(offsets, 0, FT_TT_INGOTTT_TILE_OFFSET_BYTES);
            bases[row] = 0u;
            memcpy(escapes + escape_count * FT_TT_INGOTTT_TILE_EXPONENT_BYTES, tile,
                   FT_TT_INGOTTT_TILE_EXPONENT_BYTES);
            escape_count++;
        }
    }
    return ft_tt_ingottt_strip_bytes(tile_rows, escape_count);
}

static int encode_write_body(const unsigned char *source, const ft_tt_ingottt_header *h,
                             const uint64_t *strip_offsets, FILE *out, unsigned char *strip)
{
    uint64_t tiles = (uint64_t)h->tile_rows * h->tile_cols, tile;
    uint32_t column;

    for (tile = 0; tile < tiles; tile++)
        if (write_all(out, source + tile * FT_TT_INGOTTT_TILE_BYTES +
                               FT_TT_INGOTTT_TILE_EXPONENT_BYTES,
                      FT_TT_INGOTTT_TILE_DATUM_BYTES) != FT_TT_INGOTTT_OK)
            return FT_TT_INGOTTT_EIO;
    for (column = 0; column <= h->tile_cols; column++) {
        unsigned char word[8];

        store_le64(word, strip_offsets[column]);
        if (write_all(out, word, sizeof(word)) != FT_TT_INGOTTT_OK)
            return FT_TT_INGOTTT_EIO;
    }
    if (write_zeros(out, index_bytes(h->tile_cols) - ((uint64_t)h->tile_cols + 1u) * 8u) != 0)
        return FT_TT_INGOTTT_EIO;
    for (column = 0; column < h->tile_cols; column++) {
        uint64_t bytes = encode_build_strip(source, h->tile_rows, column, strip);

        if (bytes != strip_offsets[column + 1] - strip_offsets[column] ||
            write_all(out, strip, (size_t)bytes) != FT_TT_INGOTTT_OK)
            return FT_TT_INGOTTT_EIO;
    }
    return FT_TT_INGOTTT_OK;
}

int ft_tt_ingottt_encode_tensor(const void *source, uint32_t tile_rows, uint32_t tile_cols,
                                FILE *out, ft_tt_ingottt_tensor_stats *stats)
{
    ft_tt_ingottt_header h;
    unsigned char header_bytes[FT_TT_INGOTTT_HEADER_BYTES];
    uint64_t *strip_offsets;
    unsigned char *strip;
    int rc;

    if (!source || !out || tile_rows == 0u || tile_cols == 0u)
        return FT_TT_INGOTTT_EINVAL;
    header_layout(tile_rows, tile_cols, &h);
    strip_offsets = malloc(((size_t)tile_cols + 1u) * sizeof(*strip_offsets));
    strip = malloc((size_t)ft_tt_ingottt_strip_bytes(tile_rows, tile_rows));
    if (!strip_offsets || !strip) {
        free(strip_offsets);
        free(strip);
        return FT_TT_INGOTTT_EINVAL;
    }
    encode_count_strips(source, &h, strip_offsets);
    header_store(&h, header_bytes);
    rc = write_all(out, header_bytes, sizeof(header_bytes));
    if (rc == FT_TT_INGOTTT_OK)
        rc = encode_write_body(source, &h, strip_offsets, out, strip);
    if (rc == FT_TT_INGOTTT_OK && stats) {
        stats->tiles = (uint64_t)tile_rows * tile_cols;
        stats->escapes = h.escapes;
        stats->source_bytes = stats->tiles * FT_TT_INGOTTT_TILE_BYTES;
        stats->encoded_bytes = strip_offsets[tile_cols];
    }
    free(strip_offsets);
    free(strip);
    return rc;
}

/* ---------------------------------------------------------------- view */

static uint64_t view_strip_offset(const ft_tt_ingottt_view *view, uint32_t column)
{
    return load_le64(view->payload + view->header.index_offset + (uint64_t)column * 8u);
}

static uint64_t count_escapes(const unsigned char *bases, uint32_t count)
{
    uint64_t zeros = 0;
    uint32_t i;

    for (i = 0; i < count; i++)
        zeros += (uint64_t)(bases[i] == 0u);
    return zeros;
}

static int view_check_header(const ft_tt_ingottt_header *h, uint64_t bytes, uint32_t tile_rows,
                             uint32_t tile_cols)
{
    ft_tt_ingottt_header want;

    header_layout(tile_rows, tile_cols, &want);
    if (h->magic != want.magic || h->version != want.version || h->scheme != want.scheme ||
        h->record_tiles != want.record_tiles || h->tile_rows != tile_rows ||
        h->tile_cols != tile_cols || h->datum_offset != want.datum_offset ||
        h->index_offset != want.index_offset || h->strips_offset != want.strips_offset ||
        h->strips_offset > bytes)
        return FT_TT_INGOTTT_ECORRUPT;
    return FT_TT_INGOTTT_OK;
}

int ft_tt_ingottt_view_open(const void *payload, uint64_t bytes, uint32_t tile_rows,
                            uint32_t tile_cols, ft_tt_ingottt_view *out_view)
{
    uint64_t escapes = 0;
    uint32_t column;

    if (!payload || !out_view || tile_rows == 0u || tile_cols == 0u ||
        bytes < FT_TT_INGOTTT_HEADER_BYTES)
        return FT_TT_INGOTTT_EINVAL;
    memset(out_view, 0, sizeof(*out_view));
    out_view->payload = payload;
    out_view->bytes = bytes;
    header_load(payload, &out_view->header);
    if (view_check_header(&out_view->header, bytes, tile_rows, tile_cols) != FT_TT_INGOTTT_OK)
        return FT_TT_INGOTTT_ECORRUPT;
    if (view_strip_offset(out_view, 0) != out_view->header.strips_offset ||
        view_strip_offset(out_view, tile_cols) != bytes)
        return FT_TT_INGOTTT_ECORRUPT;
    /* Every strip must be exactly the size its own bases imply, so a decoder that trusts a
     * strip's escape ordinal can never read past it. */
    for (column = 0; column < tile_cols; column++) {
        uint64_t start = view_strip_offset(out_view, column);
        uint64_t end = view_strip_offset(out_view, column + 1u);
        uint64_t strip_escapes;

        if (end < start || end > bytes ||
            end - start < ft_tt_ingottt_strip_bytes(tile_rows, 0))
            return FT_TT_INGOTTT_ECORRUPT;
        strip_escapes = count_escapes(out_view->payload + start + record_bytes(tile_rows),
                                      tile_rows);
        if (end - start != ft_tt_ingottt_strip_bytes(tile_rows, strip_escapes))
            return FT_TT_INGOTTT_ECORRUPT;
        escapes += strip_escapes;
    }
    return escapes == out_view->header.escapes ? FT_TT_INGOTTT_OK : FT_TT_INGOTTT_ECORRUPT;
}

uint64_t ft_tt_ingottt_view_decoded_bytes(const ft_tt_ingottt_view *view)
{
    return view ? (uint64_t)view->header.tile_rows * view->header.tile_cols *
                      FT_TT_INGOTTT_TILE_BYTES
                : 0u;
}

/* ---------------------------------------------------------------- decoder */

/** Decode tile (column, row) whose escape ordinal in the strip is `ordinal`. */
static void decode_tile(const ft_tt_ingottt_view *view, uint32_t column, uint32_t row,
                        uint64_t ordinal, unsigned char *out)
{
    const ft_tt_ingottt_header *h = &view->header;
    const unsigned char *strip = view->payload + view_strip_offset(view, column);
    const unsigned char base = strip[record_bytes(h->tile_rows) + row];
    const uint64_t tile = (uint64_t)column * h->tile_rows + row;

    if (base != 0u)
        ft_tt_ingottt_rebuild_exponents(strip + (uint64_t)row * FT_TT_INGOTTT_TILE_OFFSET_BYTES,
                                        base, out);
    else
        memcpy(out, strip + record_bytes(h->tile_rows) + ALIGN64((uint64_t)h->tile_rows) +
                        ordinal * FT_TT_INGOTTT_TILE_EXPONENT_BYTES,
               FT_TT_INGOTTT_TILE_EXPONENT_BYTES);
    memcpy(out + FT_TT_INGOTTT_TILE_EXPONENT_BYTES,
           view->payload + h->datum_offset + tile * FT_TT_INGOTTT_TILE_DATUM_BYTES,
           FT_TT_INGOTTT_TILE_DATUM_BYTES);
}

int ft_tt_ingottt_decode_range(const ft_tt_ingottt_view *view, uint64_t offset, uint64_t length,
                               void *out)
{
    unsigned char partial[FT_TT_INGOTTT_TILE_BYTES];
    unsigned char *dst = out;
    uint64_t end, tile, ordinal = 0;
    uint32_t column = UINT32_MAX;

    if (!view || !out || length == 0u || offset + length > ft_tt_ingottt_view_decoded_bytes(view))
        return FT_TT_INGOTTT_EINVAL;
    end = offset + length;
    for (tile = offset / FT_TT_INGOTTT_TILE_BYTES; tile * FT_TT_INGOTTT_TILE_BYTES < end; tile++) {
        uint64_t tile_start = tile * FT_TT_INGOTTT_TILE_BYTES;
        uint64_t from = offset > tile_start ? offset - tile_start : 0u;
        uint64_t to = end - tile_start < FT_TT_INGOTTT_TILE_BYTES ? end - tile_start
                                                                 : FT_TT_INGOTTT_TILE_BYTES;
        uint32_t row = (uint32_t)(tile % view->header.tile_rows);
        const unsigned char *bases;

        /* The escape ordinal: counted once at the first tile of a strip, then carried. */
        if ((uint32_t)(tile / view->header.tile_rows) != column) {
            column = (uint32_t)(tile / view->header.tile_rows);
            bases = view->payload + view_strip_offset(view, column) +
                    record_bytes(view->header.tile_rows);
            ordinal = count_escapes(bases, row);
        }
        if (from == 0u && to == FT_TT_INGOTTT_TILE_BYTES) {
            decode_tile(view, column, row, ordinal, dst);
        } else {
            decode_tile(view, column, row, ordinal, partial);
            memcpy(dst, partial + from, (size_t)(to - from));
        }
        bases = view->payload + view_strip_offset(view, column) +
                record_bytes(view->header.tile_rows);
        ordinal += (uint64_t)(bases[row] == 0u);
        dst += to - from;
    }
    return FT_TT_INGOTTT_OK;
}

int ft_tt_ingottt_view_check_hash(const ft_tt_ingottt_view *view)
{
    unsigned char *buffer;
    uint64_t total, offset, state = FT_TT_INGOTTT_HASH_SEED;
    const uint64_t chunk = 64u * FT_TT_INGOTTT_TILE_BYTES;
    int rc = FT_TT_INGOTTT_OK;

    if (!view)
        return FT_TT_INGOTTT_EINVAL;
    total = ft_tt_ingottt_view_decoded_bytes(view);
    buffer = malloc((size_t)chunk);
    if (!buffer)
        return FT_TT_INGOTTT_EINVAL;
    for (offset = 0; offset < total && rc == FT_TT_INGOTTT_OK; offset += chunk) {
        uint64_t length = total - offset < chunk ? total - offset : chunk;

        rc = ft_tt_ingottt_decode_range(view, offset, length, buffer);
        state = ft_tt_ingottt_hash_update(state, buffer, (size_t)length);
    }
    free(buffer);
    if (rc == FT_TT_INGOTTT_OK && ft_tt_ingottt_hash_finish(state) != view->header.hash)
        rc = FT_TT_INGOTTT_EHASH;
    return rc;
}
