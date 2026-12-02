/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ingottt.h
 * @brief IngotTT v1, one tensor: an exact, fixed-rate repacking of an N-major Bfp8_b matmul
 *   weight whose shared exponents are stored as a per-tile base byte plus 2-bit offsets (E2).
 *
 * ---------------------------------------------------------------------------
 * WHAT IT SAVES, AND WHY ONLY THE EXPONENTS
 * ---------------------------------------------------------------------------
 * A Bfp8_b tile is 64 shared-exponent bytes then 1024 datums (ft_bfp.h). On real models the
 * 64 exponents of a tile sit within a span of 3 for ~99.4% of tiles, so `base + 2 bits` holds
 * them exactly: 16 B of offsets + 1 base byte instead of 64 B, 47 B a tile, ~4.3% of the
 * tensor. The datums have no fixed-rate slack (the converter aligns each 16-value block to
 * its largest element, so every block uses all 7 magnitude bits) and are stored untouched.
 * A tile whose span is over 3, or whose smallest exponent is 0, is an ESCAPE: its raw 64
 * exponent bytes are stored. Base 0 marks an escape; a tile with a zero exponent always
 * escapes, so base 0 never means a real base.
 *
 * ---------------------------------------------------------------------------
 * THE PAYLOAD (little-endian; every section 64-byte aligned)
 * ---------------------------------------------------------------------------
 *   header   64 B  ft_tt_ingottt_header
 *   datums   tiles x 1024 B, the source tiles' datum bytes in the source tile order
 *            (N-major: tile nt*Kt + kt), so a column strip's datums are one contiguous run
 *   index    (Nt + 1) x u64, the byte offset of each column strip from the payload start;
 *            strip nt is [index[nt], index[nt+1]), and index[Nt] is the payload size
 *   strips   one per tile column nt, in order:
 *              records   ceil(Kt/4) x 64 B: tile kt's 16 B of offsets at kt*16 (a 4-tile
 *                        block's offsets are one 64 B record), unused slots zero
 *              bases     Kt bytes, padded with zeros to 64 B; 0 = escape
 *              escapes   64 B raw exponents per escaped tile, in kt order (no index stored:
 *                        the ordinal is the count of escapes before it in the strip)
 *
 * E2 offsets of one tile, as 4 words: exponent word w (bytes 4w..4w+3) is
 *   ((offsets[w / 4] >> 2*(w % 4)) & 0x03030303) + base * 0x01010101
 * which is the rebuild a Tensix RISC-V runs.
 *
 * The header carries a hash (ft_tt_ingottt_hash) of the DECODED Bfp8_b payload, so a
 * decoder can be checked end to end without the source file.
 *
 * @status Encodes and decodes N-major Bfp8_b tensors; exact on every tile.
 * @issues None
 * @todo None
 */

#ifndef FT_TT_INGOTTT_H
#define FT_TT_INGOTTT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/** 'ITT1' little-endian: the first word of an IngotTT tensor payload. */
#define FT_TT_INGOTTT_TENSOR_MAGIC 0x31545449u
#define FT_TT_INGOTTT_TENSOR_VERSION 1u
/** Exponent scheme: 2-bit offsets + base byte. */
#define FT_TT_INGOTTT_SCHEME_E2 2u
/** Tiles per offsets record. */
#define FT_TT_INGOTTT_RECORD_TILES 4u

#define FT_TT_INGOTTT_HEADER_BYTES 64u
#define FT_TT_INGOTTT_TILE_BYTES 1088u
#define FT_TT_INGOTTT_TILE_EXPONENT_BYTES 64u
#define FT_TT_INGOTTT_TILE_DATUM_BYTES 1024u
#define FT_TT_INGOTTT_TILE_OFFSET_BYTES 16u

/** Return codes. */
enum {
    FT_TT_INGOTTT_OK = 0,
    FT_TT_INGOTTT_EINVAL = -1,  /**< a bad argument or shape */
    FT_TT_INGOTTT_ECORRUPT = -2, /**< a payload whose structure does not hold */
    FT_TT_INGOTTT_EIO = -3,     /**< a write failed */
    FT_TT_INGOTTT_EHASH = -4    /**< decoded bytes disagree with the stored hash */
};

/** On-disk tensor header; 64 bytes. */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t scheme;
    uint32_t record_tiles;
    uint32_t tile_rows; /**< Kt */
    uint32_t tile_cols; /**< Nt */
    uint64_t datum_offset;
    uint64_t index_offset;
    uint64_t strips_offset;
    uint64_t escapes;
    uint64_t hash; /**< ft_tt_ingottt_hash of the decoded Bfp8_b payload */
} ft_tt_ingottt_header;

/** A validated, read-only view of one encoded tensor (borrowed bytes). */
typedef struct {
    const unsigned char *payload;
    uint64_t bytes;
    ft_tt_ingottt_header header;
} ft_tt_ingottt_view;

/** What an encode did. */
typedef struct {
    uint64_t tiles;
    uint64_t escapes;
    uint64_t source_bytes;
    uint64_t encoded_bytes;
} ft_tt_ingottt_tensor_stats;

/**
 * Incremental 64-bit hash over whole 8-byte little-endian words (every Bfp8_b tile is 136
 * of them). Start from FT_TT_INGOTTT_HASH_SEED, feed in order, finish with
 * ft_tt_ingottt_hash_finish(). Not cryptographic: it checks a decoder, not an adversary.
 */
#define FT_TT_INGOTTT_HASH_SEED 0x243F6A8885A308D3ull
uint64_t ft_tt_ingottt_hash_update(uint64_t state, const void *bytes, size_t length);
uint64_t ft_tt_ingottt_hash_finish(uint64_t state);

/** Pack one tile's 64 exponents as E2 if they fit. @return 1 packed, 0 an escape. */
int ft_tt_ingottt_pack_exponents(const unsigned char exponents[64], unsigned char offsets[16],
                                 unsigned char *base);

/** Rebuild 64 exponents from E2 offsets and a nonzero base, with the card's word ops. */
void ft_tt_ingottt_rebuild_exponents(const unsigned char offsets[16], unsigned char base,
                                     unsigned char exponents[64]);

/** Size of an encoded strip of `tile_rows` tiles with `escapes` escapes. */
uint64_t ft_tt_ingottt_strip_bytes(uint32_t tile_rows, uint64_t escapes);

/**
 * Encode one N-major Bfp8_b tensor of Kt x Nt tiles (`source`, Kt*Nt*1088 bytes) and write
 * the payload to `out` sequentially, unpadded. Reads the source three times, holds nothing
 * larger than one strip.
 *
 * @return FT_TT_INGOTTT_OK, EINVAL for a zero shape, EIO when a write fails
 */
int ft_tt_ingottt_encode_tensor(const void *source, uint32_t tile_rows, uint32_t tile_cols,
                                FILE *out, ft_tt_ingottt_tensor_stats *stats);

/**
 * Validate an encoded payload of `bytes` against the Kt x Nt the directory says it holds:
 * header fields, section bounds, a monotone index whose every strip has the size its own
 * bases imply. O(tiles) over the base bytes only.
 */
int ft_tt_ingottt_view_open(const void *payload, uint64_t bytes, uint32_t tile_rows,
                            uint32_t tile_cols, ft_tt_ingottt_view *out_view);

/** Logical (decoded) size: tiles x 1088. */
uint64_t ft_tt_ingottt_view_decoded_bytes(const ft_tt_ingottt_view *view);

/**
 * Decode the logical byte run [offset, offset + length) of the Bfp8_b tensor into `out`.
 * Any run inside the tensor works; tile-aligned runs avoid a partial-tile copy.
 */
int ft_tt_ingottt_decode_range(const ft_tt_ingottt_view *view, uint64_t offset, uint64_t length,
                               void *out);

/** Decode the whole tensor in order and compare with the header hash. */
int ft_tt_ingottt_view_check_hash(const ft_tt_ingottt_view *view);

#endif /* FT_TT_INGOTTT_H */
