/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_container_internal.h
 * @brief  IngotTS v2 container internals shared by the dictionary, encoder, block, shard reader and
 *         shard writer units (and white-box tests): byte layouts, little-endian access, header and
 *         footer coding, the v2 frame rules, and in-memory entry points for the reader and the
 *         open-shard walk.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_INGOTTS_CONTAINER_INTERNAL_H
#define FOUNDRY_INGOTTS_CONTAINER_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "ingot/ingotts/ingotts.h"

#define ITS_V2_HEADER_BYTES 80
#define ITS_V2_FOOTER_BYTES 96
#define ITS_V1_HEADER_BYTES 16
#define ITS_V1_FOOTER_BYTES 32
#define ITS_INDEX_ENTRY     24
#define ITS_FORMAT_BLOCK    (128u << 10)   /* RFC 8878 Block_Maximum_Size */
#define ITS_FLAGS_MAJOR_KNOWN (ITS_FLAG_SEP | ITS_FLAG_CHECKSUM | ITS_FLAG_DICT | ITS_FLAG_CSIZE)
#define ITS_WRITER_INGOTTS  1
#define ITS_WRITER_VERSION  2              /* bump whenever encoder output bytes change */

extern const uint8_t its_magic_header[8];   /* "INGOTTS1" */
extern const uint8_t its_magic_footer2[8];  /* "ITSIDX2\0" */
extern const uint8_t its_magic_footer1[8];  /* "ITSIDX1\0" */

static inline void its_put16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static inline void its_put32(uint8_t *p, uint32_t v)
{
    its_put16(p, v);
    its_put16(p + 2, v >> 16);
}

static inline void its_put64(uint8_t *p, uint64_t v)
{
    its_put32(p, (uint32_t)v);
    its_put32(p + 4, (uint32_t)(v >> 32));
}

static inline uint32_t its_get16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
static inline uint32_t its_get32(const uint8_t *p) { return its_get16(p) | its_get16(p + 2) << 16; }
static inline uint64_t its_get64(const uint8_t *p)
{
    return (uint64_t)its_get32(p) | (uint64_t)its_get32(p + 4) << 32;
}

/** Low 32 bits of XXH64(buf, seed 0): the header and footer check. */
uint32_t its_check32(const void *buf, size_t len);

/** Decoded v2 header (or v1 header: major 1, sep, the rest zero). */
typedef struct {
    unsigned major, minor;
    int      sep;
    uint32_t flags, block_target;
    unsigned writer, writer_version;
    int      dict_kind;
    uint32_t dict_id;
    uint8_t  dict_sha256[32];
} its_header;

typedef struct {
    uint64_t index_offset, total, docs, index_xxh64;
    uint32_t n_blocks;
    int      dict_kind;
    uint32_t dict_id;
    uint8_t  dict_sha256[32];
} its_footer;

typedef struct {
    uint64_t offset;
    uint32_t csize, usize, ndocs;
} its_entry;

/** Header for a new shard: flags from sep and dict, checksum and content-size flags set. */
void its_header_init(its_header *h, int sep, const its_dict *dict, uint32_t block_target);

/** 80 header bytes, check included. */
void its_header_encode(const its_header *h, uint8_t out[ITS_V2_HEADER_BYTES]);

/**
 * Parse the start of a shard: major 1 (16 B v1 header) or major 2 (80 B, every v2 header rule).
 * @return 0, ITS_EVERSION or ITS_EHEADER
 */
int its_header_parse(const uint8_t *buf, size_t len, its_header *h);

/** 96 footer bytes, check included. */
void its_footer_encode(const its_footer *f, uint8_t out[ITS_V2_FOOTER_BYTES]);

/** Parse a v2 footer (magic, check, index_entry, reserved at minor 0).  @return 0 or ITS_EFOOTER */
int its_footer_parse(const uint8_t *buf, unsigned minor, its_footer *f);

/** 24 index bytes. */
void its_entry_encode(const its_entry *e, uint8_t out[ITS_INDEX_ENTRY]);

/** Whether buf (a whole file) ends in a valid v2 footer whose index fits the file. */
int its_is_sealed(const uint8_t *buf, size_t len);

/**
 * Check one v2 frame without decoding it: exactly one Zstandard frame of csize bytes, single
 * segment, Unused_bit zero (RFC 8878 asks encoders to write 0; the v2 rule enforces it so no frame
 * header bit goes unchecked), content checksum on, content size == usize <= ITS_BLOCK_MAX, csize <=
 * its_enc_bound, Dictionary_ID present and equal to dict_id for kind 1, absent otherwise.
 * (dict_kind, dict_id) describe the dictionary the frame will be decoded with (0, 0 for none).
 *
 * @return 0, or ITS_EFRAME / ETOOBIG / EDICT_MISSING / EDICT_WRONG
 */
int its_frame_check(const uint8_t *src, size_t csize, uint32_t usize, int dict_kind,
                    uint32_t dict_id);

/** Separator bytes in buf (0 when sep is ITS_SEP_NONE). */
uint32_t its_count_sep(const uint8_t *buf, size_t len, int sep);

/** With a separator: a non-empty block must end with it.  @return 0 or ITS_ESEP */
int its_block_docs_check(const uint8_t *buf, size_t len, int sep, uint32_t ndocs);

typedef struct itse_dindex itse_dindex;

struct its_dict {
    int            kind;
    int            max_level;
    uint32_t       id;
    size_t         len;
    uint8_t        sha256[32];
    its_zstd_dict *zd;
    itse_dindex   *index;     /* encoder index over zd's content (max_level >= 1), else NULL */
};

/** Whether d is what a header (kind, id, sha256) names.  @return 0, EDICT_KIND, EDICT_WRONG */
int its_dict_match(const its_dict *d, int kind, uint32_t id, const uint8_t sha256[32]);

/**
 * its_shard_open on bytes already in memory (buf must outlive the shard; it is not freed).
 * @return as its_shard_open
 */
int its_shard_open_mem(const uint8_t *buf, size_t len, its_dict *const *dicts, int n_dicts,
                       its_shard **out, char *err, size_t errcap);

/**
 * Walk the frames of an open v2 shard in buf (header h already parsed) from offset 80: each frame
 * must meet the frame rules, decode with dict into scratch (ITS_BLOCK_MAX bytes) and pass its
 * checksum.  Stops at the first frame that is torn or fails.  *entries (malloc'd, may be NULL when
 * *n is 0) lists the good frames with their document counts; *end = where the last good one ends.
 *
 * @return 0 or ITS_ENOMEM (a bad frame is not an error: it ends the walk)
 */
int its_open_walk(const uint8_t *buf, size_t len, const its_header *h, const its_dict *dict,
                  its_zstd_ctx *dctx, uint8_t *scratch, its_entry **entries, uint32_t *n,
                  uint64_t *end);

#endif /* FOUNDRY_INGOTTS_CONTAINER_INTERNAL_H */
