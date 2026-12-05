/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_zstd_internal.h
 * @brief  Internals shared by the IngotTS Zstandard decoder's files: bit readers, entropy table
 *         types, the context and dictionary structs, and the stage entry points.
 *
 * Bit readers (RFC 8878 §4.1, §4.2):
 * - forward: FSE table descriptions are read least significant bit first from the start;
 * - backward: Huffman streams, FSE-coded weights and sequences are written forward and read
 *   from the end.  The last byte holds a 1-bit end marker above the data; reading moves toward
 *   the start, most recent bits first.  `left` counts the data bits not yet read, so a stream
 *   must end with left == 0 exactly; reads past the start yield zero bits and drive left < 0.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_INGOTTS_ZSTD_INTERNAL_H
#define FOUNDRY_INGOTTS_ZSTD_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ingot/ingotts/its_zstd.h"

#define ITZ_BLOCK_MAX      (128u * 1024u)
#define ITZ_HUF_LOG_MAX    11
#define ITZ_HUF_SYMBOLS    256
#define ITZ_LL_LOG_MAX     9
#define ITZ_ML_LOG_MAX     9
#define ITZ_OF_LOG_MAX     8
#define ITZ_LL_CODES       36
#define ITZ_ML_CODES       53
#define ITZ_OF_CODES       32
#define ITZ_OF_DEFAULT_CODES 29    /* the predefined offset table covers codes 0-28 */
#define ITZ_FSE_SYMBOLS    256     /* largest alphabet an FSE description may name */
#define ITZ_LIT_SLACK      32

/* ---- little-endian loads ---- */

static inline uint32_t itz_rd16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
static inline uint32_t itz_rd24(const uint8_t *p) { return itz_rd16(p) | (uint32_t)p[2] << 16; }
static inline uint32_t itz_rd32(const uint8_t *p) { return itz_rd24(p) | (uint32_t)p[3] << 24; }

static inline uint64_t itz_rd64(const uint8_t *p)
{
    uint64_t v;

    memcpy(&v, p, 8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap64(v);
#endif
    return v;
}

static inline unsigned itz_highbit32(uint32_t v) { return 31u - (unsigned)__builtin_clz(v); }

/* ---- backward bit reader ---- */

typedef struct {
    uint64_t       container;   /* 8 bytes at ptr; bit 63 is the next unread bit after `consumed` */
    unsigned       consumed;    /* bits of container already read (from the top) */
    const uint8_t *ptr;
    const uint8_t *start;
    int64_t        left;        /* data bits not yet read; < 0 after reading past the start */
    uint8_t        small[8];    /* streams shorter than 8 bytes, right-aligned, zero below */
} itz_bitr;

/** Start reading src[0..len) backward.  @return 0, or -1 (empty stream or missing end marker) */
static inline int itz_bitr_init(itz_bitr *b, const uint8_t *src, size_t len)
{
    if (len == 0 || src[len - 1] == 0)
        return -1;
    unsigned skip = 8u - itz_highbit32(src[len - 1]);   /* zero bits above the marker + marker */

    if (len >= 8) {
        b->start = src;
        b->ptr = src + len - 8;
    } else {
        memset(b->small, 0, 8);
        memcpy(b->small + 8 - len, src, len);
        b->start = b->small;
        b->ptr = b->small;
    }
    b->container = itz_rd64(b->ptr);
    b->consumed = skip;
    b->left = (int64_t)len * 8 - skip;
    return 0;
}

/** Refill so that at least 57 bits are readable (zeros once the start is passed). */
static inline void itz_bitr_reload(itz_bitr *b)
{
    if (b->consumed > 64)
        b->consumed = 64;
    size_t back = b->consumed >> 3;
    size_t avail = (size_t)(b->ptr - b->start);

    if (back > avail)
        back = avail;
    b->ptr -= back;
    b->consumed -= (unsigned)back * 8;
    b->container = itz_rd64(b->ptr);
}

/** Read n bits (0..56 since the last reload), most significant first. */
static inline uint64_t itz_bitr_read(itz_bitr *b, unsigned n)
{
    uint64_t v = 0;

    if (n == 0)
        return 0;
    if (b->consumed < 64)
        v = (b->container << b->consumed) >> (64 - n);
    b->consumed += n;
    b->left -= n;
    return v;
}

/** Peek n bits (1..56) without consuming. */
static inline uint32_t itz_bitr_peek(const itz_bitr *b, unsigned n)
{
    if (b->consumed >= 64)
        return 0;
    return (uint32_t)((b->container << b->consumed) >> (64 - n));
}

static inline void itz_bitr_skip(itz_bitr *b, unsigned n)
{
    b->consumed += n;
    b->left -= n;
}

/* ---- entropy tables ---- */

/** FSE decode entry: emit `symbol`, then state = base + read(bits). */
typedef struct {
    uint16_t base;
    uint8_t  symbol;
    uint8_t  bits;
} itz_fse_entry;

typedef struct {
    unsigned      log;          /* accuracy log; 0 = RLE (one symbol, no bits) */
    int           valid;
    itz_fse_entry e[1u << ITZ_LL_LOG_MAX];
} itz_fse_table;

/** Huffman decode entry: indexed by the next `log` bits. */
typedef struct {
    uint8_t symbol;
    uint8_t bits;
} itz_huf_entry;

typedef struct {
    unsigned      log;          /* Max_Number_of_Bits */
    int           valid;
    itz_huf_entry e[1u << ITZ_HUF_LOG_MAX];
} itz_huf_table;

/** Entropy state carried across blocks (and seeded by a dictionary). */
typedef struct {
    itz_huf_table huf;
    itz_fse_table ll, of, ml;
    uint32_t      rep[3];
} itz_entropy;

struct its_zstd_dict {
    uint32_t    id;
    int         has_entropy;    /* formatted dictionary: tables + repeat offsets below */
    itz_entropy entropy;
    uint8_t    *content;
    size_t      content_len;
};

struct its_zstd_ctx {
    unsigned    window_log_max;
    itz_entropy ent;
    itz_fse_table pre_ll, pre_of, pre_ml;   /* predefined distributions (§3.1.1.3.2.2) */
    uint8_t     lit[ITZ_BLOCK_MAX + ITZ_LIT_SLACK];
    size_t      lit_len;
    const uint8_t *lit_ptr;     /* next unread literal, in lit */
    int16_t     norm[ITZ_FSE_SYMBOLS];
};

/** Output state of the frame being decoded. */
typedef struct {
    uint8_t       *frame_start;  /* first byte of this frame's output */
    uint8_t       *op;
    uint8_t       *end;          /* dst + cap */
    uint8_t       *block_end;    /* min(end, start of this block + block_max) */
    const uint8_t *dict;         /* dictionary content (history before frame_start) */
    size_t         dict_len;
    size_t         block_max;
} itz_out;

/* ---- entropy (its_zstd_entropy.c) ---- */

/**
 * Read an FSE table description (§4.1.1) from src into norm[0..*nsym).
 * @return bytes consumed (> 0), or a negative error
 */
int itz_fse_read_norm(const uint8_t *src, size_t len, unsigned max_log, unsigned max_symbols,
                      int16_t *norm, unsigned *nsym, unsigned *log);

/** Build a decode table from a normalized distribution.  @return 0 or ITS_ZSTD_EFSE */
int itz_fse_build(itz_fse_table *t, const int16_t *norm, unsigned nsym, unsigned log);

/**
 * Weights -> Huffman decode table (§4.2.1.3): w[0..nw) as described, the last weight implied
 * (w needs room for nw + 1); codes laid out by ascending weight, then symbol.
 * @return 0 or ITS_ZSTD_EHUFFMAN
 */
int itz_huf_build(itz_huf_table *t, uint8_t *w, unsigned nw);

/** One-symbol table (RLE mode). */
void itz_fse_build_rle(itz_fse_table *t, uint8_t symbol);

/**
 * Read a Huffman tree description (§4.2.1) and build the table.
 * @return bytes consumed (> 0), or a negative error
 */
int itz_huf_read(itz_huf_table *t, const uint8_t *src, size_t len, int16_t *scratch_norm);

/**
 * Read a mode-2 FSE table for the sequences section (LL, OF or ML).
 * @return bytes consumed, or a negative error
 */
int itz_seq_table_read(itz_fse_table *t, const uint8_t *src, size_t len, unsigned max_log,
                       unsigned max_symbols, int16_t *norm);

/* ---- sequence code tables (its_zstd_seq.c; §3.1.1.3.2.1, §3.1.1.3.2.2) ---- */

extern const int16_t  itz_ll_default[ITZ_LL_CODES];
extern const int16_t  itz_ml_default[ITZ_ML_CODES];
extern const int16_t  itz_of_default[ITZ_OF_DEFAULT_CODES];
extern const uint32_t itz_ll_base[ITZ_LL_CODES];
extern const uint8_t  itz_ll_bits[ITZ_LL_CODES];
extern const uint32_t itz_ml_base[ITZ_ML_CODES];
extern const uint8_t  itz_ml_bits[ITZ_ML_CODES];

/* ---- block stages (its_zstd_literals.c, its_zstd_seq.c) ---- */

/** Decode the literals section into ctx.  @return bytes consumed or a negative error */
int itz_literals(its_zstd_ctx *ctx, const uint8_t *src, size_t len, size_t block_max);

/** Decode and execute the sequences section.  @return 0 or a negative error */
int itz_sequences(its_zstd_ctx *ctx, const uint8_t *src, size_t len, itz_out *out);

/** Build the three predefined sequence tables into ctx. */
void itz_seq_predefined(its_zstd_ctx *ctx);

#endif /* FOUNDRY_INGOTTS_ZSTD_INTERNAL_H */
