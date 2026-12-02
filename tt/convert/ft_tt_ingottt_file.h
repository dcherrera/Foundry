/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ingottt_file.h
 * @brief An IngotTT artifact: an FTTW file whose Bfp8_b matmul weights are IngotTT-coded
 *   (ft_tt_ingottt.h), with everything needed to rebuild the source FTTW byte for byte.
 *
 * ---------------------------------------------------------------------------
 * THE FILE
 * ---------------------------------------------------------------------------
 * It is an ordinary FTTW container (same 40 B header, 200 B entries, 64 B-aligned payloads):
 *   header      the source header, with FT_TT_ARTIFACT_FLAG_INGOTTT set, and its own
 *               directory_offset / total_bytes
 *   payloads    coded entries hold an IngotTT tensor payload; every other entry its source
 *               bytes unchanged
 *   directory   coded entries say format FT_TT_FORMAT_INGOTTT_E2 and their coded size;
 *               every other field is the source entry's
 *   tail        the source's bytes after its directory (the provenance trailer), verbatim
 *   extension   the source header (40 B, padded to 64) then one 24 B record per entry:
 *               u64 source data_offset | u64 source byte_count | u32 source format | u32 0
 *   footer      u64 extension offset | u64 tail offset | u64 tail bytes | u32 version |
 *               u32 'ITTX' — the last 32 bytes, so it is found with one read at the end
 *
 * An older reader refuses the file: the header flag is unknown to it, and a coded entry's
 * format has no tile size. A reader in this tree either expands a coded entry where it reads
 * it (ft_tt_fttw_upload_range) or refuses.
 *
 * WHICH ENTRIES ARE CODED: 2-D Bfp8_b weights in the N-major matmul layout of a matmul role
 * (ft_tt_ingottt_entry_codable). The embedding (source layout, read by row on the host),
 * 1-D tensors, other formats and expert stacks stay raw.
 *
 * @status Encodes and expands whole artifacts; expand(encode(x)) == x byte for byte.
 * @issues None
 * @todo None
 */

#ifndef FT_TT_INGOTTT_FILE_H
#define FT_TT_INGOTTT_FILE_H

#include <stddef.h>
#include <stdint.h>

#include "ft_tt_ingottt.h"
#include "ft_tt_weight_convert.h"

/** 'ITTX' little-endian, the last word of an IngotTT artifact. */
#define FT_TT_INGOTTT_FOOTER_MAGIC 0x58545449u
#define FT_TT_INGOTTT_FILE_VERSION 1u
#define FT_TT_INGOTTT_FOOTER_BYTES 32u
#define FT_TT_INGOTTT_RECORD_BYTES 24u
#define FT_TT_INGOTTT_EXT_HEADER_BYTES 64u

/** The source facts of one entry, from the extension. */
typedef struct {
    uint64_t data_offset;
    uint64_t byte_count;
    uint32_t format;
} ft_tt_ingottt_source_entry;

/** A parsed, validated trailer (pointers borrow the mapping). */
typedef struct {
    ft_tt_artifact_header source_header;
    const unsigned char *records; /**< tensor_count x 24 B */
    uint64_t extension_offset;
    uint64_t tail_offset;
    uint64_t tail_bytes;
} ft_tt_ingottt_trailer;

/** Whole-file encode / expand results. */
typedef struct {
    uint32_t coded_tensors;
    uint32_t raw_tensors;
    uint64_t tiles;
    uint64_t escapes;
    uint64_t source_bytes;  /**< the source file */
    uint64_t encoded_bytes; /**< the IngotTT file */
    uint64_t coded_source_bytes;  /**< coded entries' Bfp8_b bytes */
    uint64_t coded_encoded_bytes; /**< the same entries coded */
} ft_tt_ingottt_file_stats;

/** Does `entry` get coded? 1 / 0. */
int ft_tt_ingottt_entry_codable(const ft_tt_artifact_entry *entry);

/**
 * Parse and check the trailer of a mapped IngotTT artifact: footer, bounds, the source
 * header, and every entry against its record (a coded entry must have been Bfp8_b of exactly
 * its tile grid; a raw one must be unchanged).
 *
 * @return FT_TT_INGOTTT_OK or FT_TT_INGOTTT_ECORRUPT
 */
int ft_tt_ingottt_trailer_read(const unsigned char *base, uint64_t bytes,
                               const ft_tt_artifact_header *header,
                               const ft_tt_artifact_entry *directory,
                               ft_tt_ingottt_trailer *out_trailer);

/** Record `index` of a validated trailer. */
void ft_tt_ingottt_trailer_entry(const ft_tt_ingottt_trailer *trailer, uint32_t index,
                                 ft_tt_ingottt_source_entry *out_entry);

/**
 * The directory as a plain FTTW reader expects it: a coded entry reads as its source Bfp8_b
 * entry, except that its data_offset is POISONED (UINT64_MAX - byte_count), so any reader
 * that bounds-checks `data_offset + byte_count` against the file refuses it instead of
 * reading coded bytes as tiles. Raw entries are copied unchanged.
 */
void ft_tt_ingottt_logical_entry(const ft_tt_artifact_entry *stored,
                                 const ft_tt_ingottt_source_entry *source,
                                 ft_tt_artifact_entry *out_entry);

/** Open a view on stored entry `entry` (a coded one) of a mapped IngotTT artifact. */
int ft_tt_ingottt_entry_view(const unsigned char *base, uint64_t bytes,
                             const ft_tt_artifact_entry *entry, ft_tt_ingottt_view *out_view);

/** FTTW -> IngotTT. Refuses an input that is already IngotTT. */
int ft_tt_ingottt_encode_file(const char *source_path, const char *out_path,
                              ft_tt_ingottt_file_stats *stats);

/** IngotTT -> the exact source FTTW. */
int ft_tt_ingottt_expand_file(const char *ingottt_path, const char *out_path,
                              ft_tt_ingottt_file_stats *stats);

#endif /* FT_TT_INGOTTT_FILE_H */
