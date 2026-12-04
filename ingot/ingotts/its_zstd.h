/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_zstd.h
 * @brief  IngotTS Zstandard decoder: an independent decoder for the Zstandard frame format
 *         (RFC 8878), written from the RFC.  IngotTS v1 shards store each block as one
 *         Zstandard frame; this is what reads them.
 *
 * Covers the whole format: frame and block headers; raw, RLE and compressed blocks; Huffman
 * literals (1 or 4 streams, treeless reuse); FSE sequences (predefined, RLE, compressed and
 * repeat tables); repeat offsets; content checksums (XXH64); skippable frames; concatenated
 * frames; and dictionaries (formatted dictionaries with ID, entropy tables and repeat offsets,
 * or raw content).  One-shot only: the whole output goes to one caller buffer, so the window is
 * that buffer and no history is kept between calls.
 *
 * Errors are negative ITS_ZSTD_E* codes; nothing is printed.  Corrupt input returns an error
 * and never reads or writes outside the given buffers.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_INGOTTS_ZSTD_H
#define FOUNDRY_INGOTTS_ZSTD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ITS_ZSTD_OK = 0,
    ITS_ZSTD_ETRUNCATED = -1,     /* input ends inside a frame */
    ITS_ZSTD_EMAGIC = -2,         /* not a Zstandard or skippable frame */
    ITS_ZSTD_EHEADER = -3,        /* reserved frame header bit set */
    ITS_ZSTD_EWINDOW = -4,        /* window larger than the context's limit */
    ITS_ZSTD_EDICT_MISSING = -5,  /* frame names a dictionary, none given */
    ITS_ZSTD_EDICT_WRONG = -6,    /* frame names a different dictionary ID */
    ITS_ZSTD_EDICT_BAD = -7,      /* malformed dictionary */
    ITS_ZSTD_EDST = -8,           /* output buffer too small */
    ITS_ZSTD_EBLOCK = -9,         /* reserved block type or oversize block */
    ITS_ZSTD_ELITERALS = -10,     /* bad literals section or Huffman stream */
    ITS_ZSTD_EHUFFMAN = -11,      /* bad Huffman tree description */
    ITS_ZSTD_EFSE = -12,          /* bad FSE table description */
    ITS_ZSTD_ESEQUENCES = -13,    /* bad sequences section or bitstream */
    ITS_ZSTD_EOFFSET = -14,       /* match offset before the start of history */
    ITS_ZSTD_ESIZE = -15,         /* decoded size differs from the frame content size */
    ITS_ZSTD_ECHECKSUM = -16,     /* content checksum mismatch */
    ITS_ZSTD_ENOMEM = -17,
    ITS_ZSTD_EARG = -18,          /* NULL where a buffer is needed */
};

#define ITS_ZSTD_MAGIC           0xFD2FB528u
#define ITS_ZSTD_DICT_MAGIC      0xEC30A437u
#define ITS_ZSTD_SKIP_MAGIC_MIN  0x184D2A50u
#define ITS_ZSTD_SKIP_MAGIC_MAX  0x184D2A5Fu
#define ITS_ZSTD_UNKNOWN_SIZE    UINT64_MAX
#define ITS_ZSTD_WINDOW_LOG_MAX  31          /* default window limit: 2 GiB */

/** Parsed frame header (its_zstd_frame_header). */
typedef struct {
    int      skippable;       /* 1: skippable frame (no content) */
    uint64_t content_size;    /* ITS_ZSTD_UNKNOWN_SIZE when the header omits it */
    uint64_t window_size;
    uint32_t dict_id;         /* 0 = none named */
    int      checksum;        /* 1: frame ends with a 4-byte content checksum */
    size_t   header_bytes;    /* magic + frame header */
} its_zstd_frame_info;

typedef struct its_zstd_ctx its_zstd_ctx;
typedef struct its_zstd_dict its_zstd_dict;

/**
 * Parse the frame header at src (Zstandard or skippable).
 *
 * @return 0, or ITS_ZSTD_ETRUNCATED / EMAGIC / EHEADER
 *
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
int its_zstd_frame_header(const void *src, size_t src_len, its_zstd_frame_info *info);

/**
 * Total bytes of the frame starting at src (header, blocks, checksum), without decoding it.
 *
 * @return 0 with *frame_bytes set, or a negative error
 */
int its_zstd_frame_bytes(const void *src, size_t src_len, size_t *frame_bytes);

/** New decode context (about 150 KB of tables and literal buffer).  NULL on out of memory. */
its_zstd_ctx *its_zstd_ctx_new(void);

/** Free a context.  NULL is a no-op. */
void its_zstd_ctx_free(its_zstd_ctx *ctx);

/** Refuse frames whose window exceeds 2^window_log bytes (10..41; default ITS_ZSTD_WINDOW_LOG_MAX). */
void its_zstd_ctx_set_window_log(its_zstd_ctx *ctx, unsigned window_log);

/**
 * Load a dictionary.  A buffer starting with ITS_ZSTD_DICT_MAGIC is a formatted dictionary (ID,
 * entropy tables, repeat offsets, content); anything else is raw content with ID 0.  The bytes
 * are copied; buf may be freed afterwards.
 *
 * @return 0 with *out set, or ITS_ZSTD_EDICT_BAD / ENOMEM / EARG
 */
int its_zstd_dict_new(const void *buf, size_t len, its_zstd_dict **out);

/** Dictionary kinds for its_zstd_dict_new_kind. */
enum { ITS_ZSTD_DICT_AUTO = 0, ITS_ZSTD_DICT_FORMATTED = 1, ITS_ZSTD_DICT_RAW = 2 };

/**
 * Load a dictionary of a stated kind: AUTO as its_zstd_dict_new; FORMATTED must start with
 * ITS_ZSTD_DICT_MAGIC and parse; RAW is raw content whatever its first bytes (ID 0).  The bytes
 * are copied.
 *
 * @return 0 with *out set, or ITS_ZSTD_EDICT_BAD / ENOMEM / EARG
 */
int its_zstd_dict_new_kind(const void *buf, size_t len, int kind, its_zstd_dict **out);

/** Dictionary ID (0 for raw content). */
uint32_t its_zstd_dict_id(const its_zstd_dict *dict);

/** Free a dictionary.  NULL is a no-op. */
void its_zstd_dict_free(its_zstd_dict *dict);

/**
 * Decode every frame in src (concatenated frames; skippable frames are skipped) into dst.
 * dict may be NULL.  A frame that names a dictionary ID needs dict with that ID; a frame naming
 * none uses dict if given.
 *
 * @param out_len  decoded bytes on success
 * @return 0, or a negative ITS_ZSTD_E* code (dst contents are then unspecified)
 *
 * Thread-safe: one ctx per thread (dict may be shared)   Reentrant: yes   Signal-safe: no
 */
int its_zstd_decompress(its_zstd_ctx *ctx, void *dst, size_t dst_cap, const void *src,
                        size_t src_len, const its_zstd_dict *dict, size_t *out_len);

/** Short constant name for an error code. */
const char *its_zstd_error_name(int code);

/** XXH64 of buf with seed (the frame checksum is its low 32 bits, seed 0). */
uint64_t its_xxh64(const void *buf, size_t len, uint64_t seed);

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_INGOTTS_ZSTD_H */
