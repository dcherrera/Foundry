/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingotts.h
 * @brief  IngotTS v2: text shards of independent Zstandard frames (RFC 8878), with a versioned
 *         header, an index and a footer; dictionaries named by sha256 and kind; open (appendable)
 *         and sealed shards; one-block encode and decode.  Reads v1 shards too.
 *
 * @status Active
 * @issues None
 * @todo   Level 2; encoder dictionary indexes (max_level > 0 builds none yet).
 */
#ifndef FOUNDRY_INGOTTS_H
#define FOUNDRY_INGOTTS_H

/*
 * Shard file, all integers little-endian:
 *   sealed: header (80 B) | frame 0 ... frame N-1 | index (24 B per block) | footer (96 B)
 *   open:   header (80 B) | frame 0 ... frame k-1
 * Each block is one frame: Single_Segment (window = content size = the block's bytes), content
 * checksum on, Dictionary_ID present only for a formatted (kind 1) dictionary.  Blocks share no
 * history, so any block decodes alone and a shard grows by appending.  v1 shards (16 B header,
 * 32 B footer, dictionary by zstd ID) are read by the same calls.
 *
 * Encoder levels: 0 = raw blocks (valid frames, ratio about 1.0); 1 = fast (hash + lazy match
 * finder over the block and the dictionary content, entropy coded).  Level 2 (high) is not built
 * yet: its_enc_block refuses it with ITS_ELEVEL.
 *
 * Errors are negative: the decoder's ITS_ZSTD_E* (-1 .. -18, its_zstd.h) or the ITS_E* below
 * (-100 ...).  Nothing is printed.  Corrupt input returns an error and never reads or writes
 * outside the buffers or files it was given.
 */

#include <stddef.h>
#include <stdint.h>

#include "ingot/ingotts/its_zstd.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ITS_OK = 0,
    ITS_EVERSION = -100,      /* unknown major version (or a v1 shard where v2 is required) */
    ITS_EHEADER = -101,       /* header magic, check, flags or reserved field */
    ITS_EFOOTER = -102,       /* footer magic, check, sizes, or disagrees with the header */
    ITS_EINDEX = -103,        /* index checksum, gaps, sizes, or index/frame mismatch */
    ITS_EFRAME = -104,        /* a frame breaks a v2 frame rule */
    ITS_EDICT_MISSING = -105, /* the shard or frame needs a dictionary that was not given */
    ITS_EDICT_WRONG = -106,   /* the dictionary given is not the one named */
    ITS_EDICT_KIND = -107,    /* same sha256, different kind */
    ITS_EDICT_MAGIC = -108,   /* raw-content dictionary starting with the formatted magic */
    ITS_EDICT_SIZE = -109,    /* dictionary empty or over ITS_DICT_MAX */
    ITS_ESEP = -110,          /* a block does not end with the separator, or ndocs is wrong */
    ITS_ETOOBIG = -111,       /* block over the context's block_max or ITS_BLOCK_MAX */
    ITS_ELEVEL = -112,        /* level unknown, above the context's max_level, or not built */
    ITS_EDST = -113,          /* output buffer too small */
    ITS_ESEALED = -114,       /* the shard is sealed (no appends) */
    ITS_EIO = -115,           /* open, read, write, sync, truncate or map failed */
    ITS_ENOMEM = -116,
    ITS_EARG = -117,          /* NULL or out-of-range argument */
};

enum { ITS_LEVEL_RAW = 0, ITS_LEVEL_FAST = 1, ITS_LEVEL_HIGH = 2 };
enum { ITS_DICT_NONE = 0, ITS_DICT_ZSTD = 1, ITS_DICT_RAW = 2 };
enum { ITS_SYNC_NONE = 0, ITS_SYNC_DATA = 1 };

/* Header flags.  Bits 0-15 belong to the major version: a reader refuses one it does not know.
   Bits 16-31 are minor flags: readers ignore ones they do not know. */
#define ITS_FLAG_SEP      (1u << 0)   /* separator present: sep != 256 */
#define ITS_FLAG_CHECKSUM (1u << 1)   /* every frame carries the content checksum */
#define ITS_FLAG_DICT     (1u << 2)   /* the shard uses a dictionary: dict_kind != 0 */
#define ITS_FLAG_CSIZE    (1u << 3)   /* every frame states its content size */

#define ITS_BLOCK_MAX (16u << 20)
#define ITS_DICT_MAX  (8u << 20)
#define ITS_SEP_NONE  256

typedef struct its_dict its_dict;
typedef struct its_enc its_enc;
typedef struct its_shard its_shard;
typedef struct its_wshard its_wshard;

/** What its_shard_info reports.  v1 shards: major 1, flags as a v2 header would set them,
    dict_kind 1 when the footer names a zstd ID, dict_sha256 of the matched dictionary. */
typedef struct {
    unsigned major, minor;
    int      sep;                /* 0-255, or ITS_SEP_NONE */
    uint32_t flags;
    uint32_t n_blocks;
    uint64_t total;              /* decoded bytes, all blocks */
    uint64_t docs;               /* documents (0 without a separator) */
    int      dict_kind;
    uint32_t dict_id;
    uint8_t  dict_sha256[32];
} its_shard_meta;

/** One block of a sealed shard (its_shard_block). */
typedef struct {
    uint64_t    offset;          /* frame start in the file */
    uint32_t    csize, usize, ndocs;
    const void *frame;           /* into the shard's mapping; valid until its_shard_close */
} its_block_ref;

/** What its_shard_reopen found. */
typedef struct {
    uint32_t blocks;             /* valid frames kept */
    uint64_t bytes_kept;         /* file size after recovery */
    uint64_t bytes_dropped;      /* truncated tail (a torn or failing frame and all after it) */
} its_recovery;

/* ---- hashes ---- */

/** SHA-256 (FIPS 180-4) of buf into out. */
void its_sha256(const void *buf, size_t len, uint8_t out[32]);

/** Short constant name for any IngotTS or decoder error code. */
const char *its_error_name(int code);

/* ---- dictionaries ---- */

/**
 * Load a dictionary.  kind ITS_DICT_ZSTD: a formatted dictionary (magic, ID, entropy tables,
 * repeat offsets, content).  ITS_DICT_RAW: raw content, any bytes except a formatted-magic prefix.
 * max_level: -1 decode only, 0-2 the highest level it will encode with; at 1 or 2 the encoder index
 * over the content is built here (its suffix array: 4 x content + 256 KiB, the same index for both
 * levels; building an 8 MiB one takes about a second).  The bytes are copied; the sha256 of buf is
 * computed here.  Read-only afterwards.
 *
 * @return 0 with *out set, or ITS_EARG / EDICT_SIZE / EDICT_MAGIC / ENOMEM / ITS_ZSTD_EDICT_BAD
 *
 * Thread-safe: the result may be shared by any number of threads   Reentrant: yes   Signal-safe: no
 */
int its_dict_new(const void *buf, size_t len, int kind, int max_level, its_dict **out);

/** sha256 of the dictionary file bytes. */
const uint8_t *its_dict_sha256(const its_dict *d);

/** ITS_DICT_ZSTD or ITS_DICT_RAW. */
int its_dict_kind(const its_dict *d);

/** zstd dictionary ID (kind 1), else 0. */
uint32_t its_dict_id(const its_dict *d);

/** Free a dictionary.  NULL is a no-op. */
void its_dict_free(its_dict *d);

/* ---- encoder ---- */

/**
 * New encoder context for blocks of at most block_max bytes (<= ITS_BLOCK_MAX) and levels up to
 * max_level (0-2).  All memory is allocated here; its_enc_block never allocates.
 *
 * @return the context, or NULL (bad argument or out of memory)
 *
 * Thread-safe: one context per thread   Reentrant: yes   Signal-safe: no
 */
its_enc *its_enc_new(int max_level, size_t block_max);

/** Free a context.  NULL is a no-op. */
void its_enc_free(its_enc *e);

/** Largest frame its_enc_block writes for len bytes: len + 3 * max(1, ceil(len / 128 KiB)) + 18. */
size_t its_enc_bound(size_t len);

/**
 * Encode one block into one v2 frame at level 0 or 1.  dict may be NULL; a kind-1 dictionary's ID
 * goes in the frame (and its entropy tables and repeat offsets seed level 1).  Level 1 searches the
 * dictionary content (either kind), so dict must be prepared for level 1 or higher.  Output is a
 * pure function of (block, level, dictionary, writer version).  cap >= its_enc_bound(len) always
 * suffices (the level-0 size is the real minimum).
 *
 * @return frame bytes (> 0), or ITS_EARG / ETOOBIG / EDST, or ITS_ELEVEL (the context's or the
 *         dictionary's max_level is below level)
 *
 * Thread-safe: one context per thread (dict may be shared)   Reentrant: yes   Signal-safe: no
 */
int64_t its_enc_block(its_enc *e, const void *src, size_t len, const its_dict *dict, int level,
                      void *dst, size_t cap);

/* ---- one block ---- */

/**
 * Decode one v2 block: src is exactly one frame of csize bytes whose content size is usize.  The
 * v2 frame rules, the dictionary named by the frame and the content checksum are all checked.
 * dict may be NULL.  Stateless apart from dctx.
 *
 * @return 0, ITS_EFRAME / EDICT_MISSING / EDICT_WRONG / ETOOBIG / EARG, or an ITS_ZSTD_E* code
 *
 * Thread-safe: one dctx per thread (dict may be shared)   Reentrant: yes   Signal-safe: no
 */
int its_block_decode(its_zstd_ctx *dctx, const void *src, size_t csize, const its_dict *dict,
                     void *dst, size_t usize);

/* ---- sealed shards (v1 and v2) ---- */

/**
 * Open a sealed shard read-only (mmap).  Header, footer, index and every frame header are checked;
 * the shard's dictionary is picked from dicts (v2 by sha256 and kind, v1 by zstd ID).  The chosen
 * dictionary must outlive the shard.  On failure, err (if errcap > 0) holds a one-line reason.
 *
 * @return 0 with *out set, or ITS_EVERSION / EHEADER / EFOOTER / EINDEX / EFRAME / EDICT_* / EIO /
 *         ENOMEM / EARG
 *
 * Thread-safe: the opened shard may be read by any number of threads   Reentrant: yes
 * Signal-safe: no
 */
int its_shard_open(const char *path, its_dict *const *dicts, int n_dicts, its_shard **out,
                   char *err, size_t errcap);

/** Shard summary. */
void its_shard_info(const its_shard *s, its_shard_meta *m);

/** Block i's place and sizes.  @return 0 or ITS_EARG (i out of range) */
int its_shard_block(const its_shard *s, uint32_t i, its_block_ref *b);

/**
 * Decode block i into dst (cap >= its usize).
 *
 * @return 0, ITS_EARG / EDST, or a decode error (as its_block_decode; v1: its_zstd_decompress)
 *
 * Thread-safe: one dctx per thread   Reentrant: yes   Signal-safe: no
 */
int its_shard_decode(const its_shard *s, its_zstd_ctx *dctx, uint32_t i, void *dst, size_t cap);

/**
 * Decode every block into scratch (cap >= the largest usize) and check document counts: with a
 * separator, each non-empty block ends with it and holds ndocs of it.
 *
 * @return 0, ITS_ESEP, or the first block's decode error
 */
int its_shard_verify(const its_shard *s, its_zstd_ctx *dctx, void *scratch, size_t cap);

/** Close a shard.  NULL is a no-op. */
void its_shard_close(its_shard *s);

/* ---- open shards (writer side; one writer per file) ---- */

/**
 * Create a new open shard (the file must not exist): writes the header and syncs it.  sep is
 * 0-255 or ITS_SEP_NONE; dict may be NULL and, if given, must outlive the writer.
 *
 * @return 0 with *out set, or ITS_EARG / EIO / ENOMEM
 *
 * Thread-safe: one thread per writer   Reentrant: yes   Signal-safe: no
 */
int its_shard_create(const char *path, int sep, const its_dict *dict, uint32_t block_target,
                     its_wshard **out);

/**
 * Reopen an open shard after a crash: check the header, walk and fully decode every frame, and
 * truncate the file at the first frame that is torn or fails (nothing before it changes).  dict
 * must be the one the header names (NULL for none).  rep may be NULL.
 *
 * @return 0 with *out set, or ITS_ESEALED / EVERSION / EHEADER / EDICT_MISSING / EDICT_WRONG /
 *         EDICT_KIND / EIO / ENOMEM / EARG
 */
int its_shard_reopen(const char *path, const its_dict *dict, its_wshard **out, its_recovery *rep);

/**
 * Append one frame (from its_enc_block, or any frame meeting the v2 frame rules for this shard's
 * dictionary) holding usize bytes and ndocs documents (0 without a separator).  sync:
 * ITS_SYNC_NONE or ITS_SYNC_DATA (fdatasync before returning).  *offset = the frame's file offset.
 *
 * @return 0, or ITS_EFRAME / EDICT_MISSING / EDICT_WRONG / ETOOBIG / ESEP / EIO / ENOMEM / EARG.
 *         After an EIO the writer refuses further appends (the file keeps every earlier block).
 */
int its_shard_append(its_wshard *w, const void *frame, size_t csize, uint32_t usize,
                     uint32_t ndocs, int sync, uint64_t *offset);

/**
 * Encode src (one block, whole documents when the shard has a separator) with e at level, count
 * its documents, and append it.  offset and csize may be NULL.
 *
 * @return 0, ITS_ESEP, or an its_enc_block / its_shard_append error
 */
int its_shard_add(its_wshard *w, its_enc *e, const void *src, size_t len, int level, int sync,
                  uint64_t *offset, uint32_t *csize);

/** fdatasync the file.  @return 0 or ITS_EIO */
int its_shard_sync(its_wshard *w);

/**
 * Append the index and footer, sync, close and free w (also on failure, when the file is left an
 * open shard).  Never rewrites a block.
 *
 * @return 0, or ITS_EIO / ENOMEM
 */
int its_shard_seal(its_wshard *w);

/** Close and free an unsealed writer; the file stays an open shard.  NULL is a no-op. */
void its_shard_abandon(its_wshard *w);

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_INGOTTS_H */
