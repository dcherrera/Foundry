/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_internal.h
 * @brief  IngotTS encoder internals: the parse handed to the entropy stage, the forward bit writer,
 *         FSE and Huffman encode tables, and the entropy stage that turns one format block's parse
 *         into an RFC 8878 block (Raw, RLE or Compressed, by exact size).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
/*
 * The entropy stage mirrors the decoder's state across the format blocks of one frame: repeat
 * offsets, the previous Huffman table (Treeless literals) and the previous FSE tables (Repeat
 * mode), all kept as the decoder's own table types (itz_entropy).  Encode tables are derived from
 * those decode tables, so encoder and decoder can never disagree about a table.  State changes
 * only when a block is written Compressed (Raw and RLE blocks leave the decoder's state alone).
 *
 * No floating point; every tie has a rule (stated where it is broken).  Nothing here allocates
 * except itse_ctx_new.
 */
#ifndef FOUNDRY_INGOTTS_ENC_INTERNAL_H
#define FOUNDRY_INGOTTS_ENC_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ingot/ingotts/its_container_internal.h"
#include "ingot/ingotts/its_zstd_internal.h"

/** One sequence of a parse: lit_len literals, then match_len bytes copied from offset back. */
typedef struct {
    uint32_t lit_len;
    uint32_t match_len;    /* >= 3 */
    uint32_t offset;       /* distance back (>= 1); may reach into the dictionary content */
} its_seq;

#define ITSE_SEQ_MAX     (ITS_FORMAT_BLOCK / 3 + 1)   /* every sequence holds a match of >= 3 */
#define ITSE_FSE_SYMBOLS 64                           /* largest FSE alphabet encoded: ML, 53 */
#define ITSE_LIT_TYPES   4                            /* Raw, RLE, Compressed, Treeless */

/* ---- forward bit writer (least significant bit first) ---- */

typedef struct {
    uint64_t acc;
    unsigned n;            /* bits in acc */
    uint8_t *p, *end;
    int      overflow;     /* a write would have passed end: nothing past end was written */
} itse_bitw;

static inline void itse_bitw_init(itse_bitw *w, uint8_t *dst, size_t cap)
{
    w->acc = 0;
    w->n = 0;
    w->p = dst;
    w->end = dst + cap;
    w->overflow = 0;
}

/** Append the low nbits (0..32) of v. */
static inline void itse_bitw_add(itse_bitw *w, uint32_t v, unsigned nbits)
{
    w->acc |= (uint64_t)(nbits ? v & (0xFFFFFFFFu >> (32 - nbits)) : 0) << w->n;
    w->n += nbits;
    if (w->n < 32)
        return;
    if (w->end - w->p < 4) {
        w->overflow = 1;
        w->p = w->end;
    } else {
        its_put32(w->p, (uint32_t)w->acc);
        w->p += 4;
    }
    w->acc >>= 32;
    w->n -= 32;
}

/** Pad the last byte with zeros and flush.  @return bytes written, or 0 on overflow */
static inline size_t itse_bitw_finish(itse_bitw *w, uint8_t *start)
{
    while (w->n > 0) {
        if (w->p == w->end) {
            w->overflow = 1;
            break;
        }
        *w->p++ = (uint8_t)w->acc;
        w->acc >>= 8;
        w->n = w->n > 8 ? w->n - 8 : 0;
    }
    return w->overflow ? 0 : (size_t)(w->p - start);
}

/** End a backward-read stream: the 1-bit end marker, then finish. */
static inline size_t itse_bitw_close(itse_bitw *w, uint8_t *start)
{
    itse_bitw_add(w, 1, 1);
    return itse_bitw_finish(w, start);
}

/* ---- FSE (its_enc_fse.c) ---- */

/**
 * Encode table derived from a decode table.  The encoder's state is the decoder's state (a cell
 * index).  To code symbol s in front of state x: with X = x + 2^log, nb bits leave X >> nb in
 * [count[s], 2 count[s]); the low nb bits of X are written and the new state is the cell of s
 * whose decode rank is X >> nb (cells of s numbered from count[s] upward in table order, exactly
 * as itz_fse_build assigns them).
 */
typedef struct {
    unsigned log;
    uint16_t cell[1u << ITZ_LL_LOG_MAX];   /* cells of each symbol, in rank order, from start[s] */
    uint16_t start[ITSE_FSE_SYMBOLS];
    uint16_t count[ITSE_FSE_SYMBOLS];      /* cells per symbol; 0 = cannot code it */
    uint32_t dnb[ITSE_FSE_SYMBOLS];        /* nb = (X + dnb[s]) >> 16 (see itse_fse_enc_build) */
} itse_fse_enc;

/** Build the encode table of decode table t (valid, symbols < ITSE_FSE_SYMBOLS). */
void itse_fse_enc_build(itse_fse_enc *e, const itz_fse_table *t);

/** Bits to code s in front of state *x; *x becomes s's cell.  Writes nothing. */
static inline unsigned itse_fse_step(const itse_fse_enc *e, uint32_t *x, unsigned s,
                                     uint32_t *low)
{
    uint32_t big = *x + (1u << e->log);
    unsigned nb = (big + e->dnb[s]) >> 16;

    *low = big & ((1u << nb) - 1);
    *x = e->cell[e->start[s] + (big >> nb) - e->count[s]];
    return nb;
}

/** First state for a stream whose last-decoded symbol is s: its rank-count[s] cell (most bits). */
static inline uint32_t itse_fse_first(const itse_fse_enc *e, unsigned s)
{
    return e->cell[e->start[s]];
}

/**
 * Normalize counts[0..nsym) (nsym - 1 nonzero, at most 2^log nonzero) to a distribution summing
 * to 2^log: a symbol whose share is under one cell gets -1 ("less than 1"); the rest share what is
 * left in proportion (at least 1 each); a shortfall goes +1 by largest remainder, ties to the lower
 * symbol; an excess comes -1 off the largest count, ties to the lower symbol.
 */
void itse_fse_normalize(int16_t *norm, const uint32_t *counts, unsigned nsym, unsigned log);

/**
 * Write an FSE table description (§4.1.1) of norm[0..nsym) (norm[nsym - 1] != 0).
 * @return bytes written, or 0 when it does not fit in cap
 */
size_t itse_fse_write_norm(uint8_t *dst, size_t cap, const int16_t *norm, unsigned nsym,
                           unsigned log);

/** Exact bits to code syms[0..n) (n >= 1) with e, the final state included. */
uint64_t itse_fse_cost(const itse_fse_enc *e, const uint8_t *syms, size_t n);

/* ---- Huffman (its_enc_huf.c) ---- */

/** Huffman encode table: code and length per byte (length 0 = no code). */
typedef struct {
    uint16_t code[ITZ_HUF_SYMBOLS];
    uint8_t  bits[ITZ_HUF_SYMBOLS];
} itse_huf_enc;

/**
 * Optimal code lengths of at most max_bits (package-merge) for count[0..256), >= 2 nonzero.
 * Leaves sort by (count, symbol); on equal weight a leaf goes before a package.
 */
void itse_huf_lengths(const uint32_t *count, unsigned max_bits, uint8_t *bits);

/** Encode table of a decode table (each symbol's code read off its first entry). */
void itse_huf_enc_build(itse_huf_enc *e, const itz_huf_table *t);

/* ---- entropy stage (its_enc_literals.c, its_enc_seq.c, its_enc_block.c) ---- */

enum { ITSE_LL = 0, ITSE_OF = 1, ITSE_ML = 2 };   /* order of the modes byte and descriptions */
enum { ITSE_PREDEFINED = 0, ITSE_RLE = 1, ITSE_FSE = 2, ITSE_REPEAT = 3 };

#define ITSE_DESC_MAX 128     /* an FSE description of <= 53 symbols at log <= 9 is under 80 B */

/** One symbol type's table choice for a block. */
typedef struct {
    unsigned      mode;
    uint64_t      cost;       /* description bits + coded bits */
    size_t        desc_len;
    uint8_t       desc[ITSE_DESC_MAX];
    itz_fse_table dec;        /* the table the decoder will hold */
    itse_fse_enc  enc;
} itse_choice;

/** Entropy-stage workspace (one per encoder context). */
typedef struct itse_ctx {
    itz_entropy   ent;                    /* the decoder's state before the next block */
    itz_entropy   trial;                  /* the state a Compressed block would leave */
    itz_huf_table fresh;                  /* a new literal table, when the block makes one */
    itz_fse_table pre[3];                 /* predefined tables (LL, OF, ML) */
    itse_fse_enc  pre_enc[3];
    itse_choice   choice[3], cand;
    uint8_t       ll_small[64];           /* literal-length code of 0..63 */
    uint8_t       ml_small[128];          /* match-length code of (match length - 3) 0..127 */
    uint8_t       codes[3][ITSE_SEQ_MAX];
    uint32_t      ofv[ITSE_SEQ_MAX];      /* Offset_Value per sequence */
    uint8_t       lit[ITS_FORMAT_BLOCK];
    uint8_t       body[ITS_FORMAT_BLOCK];
} itse_ctx;

/** New workspace (about 0.6 MiB, all allocated here).  NULL on out of memory. */
itse_ctx *itse_ctx_new(void);
void      itse_ctx_free(itse_ctx *c);

/** Start a frame: the decoder's initial state (a formatted dictionary's, or 1, 4, 8). */
void itse_frame_reset(itse_ctx *c, const its_zstd_dict *dict);

/** Current repeat offsets (what the decoder holds before the next block). */
const uint32_t *itse_rep(const itse_ctx *c);

/**
 * One format block of blen (1 .. 128 KiB) bytes and its parse: seq[0..nseq) cover a prefix of
 * blk, the rest are trailing literals.  Writes the block (header included, last flag as given)
 * as RLE if every byte is equal, Compressed if strictly smaller than Raw, else Raw.  dst needs
 * blen + 3 bytes.
 *
 * @return bytes written, or ITS_EARG (the parse does not fit blk) / ITS_EDST
 */
int64_t itse_block(itse_ctx *c, const uint8_t *blk, size_t blen, const its_seq *seq, size_t nseq,
                   int last, uint8_t *dst, size_t cap);

/**
 * Literals section for lit[0..n) into dst, the type chosen by exact size (ties to the lower type
 * number: Raw 0, RLE 1, Compressed 2, Treeless 3).  prev: the Huffman table in force (may be
 * invalid); *fresh gets the new table when the type is Compressed (its valid flag says so).
 * @return bytes, or 0 when it does not fit in cap
 */
size_t itse_literals(const uint8_t *lit, size_t n, const itz_huf_table *prev, itz_huf_table *fresh,
                     uint8_t *dst, size_t cap);

/**
 * Offset_Value for a match at off after ll literals, and the repeat-offset update of rep, exactly
 * as the decoder resolves it (§3.1.1.5); the repeat codes are preferred when they name off.
 */
uint32_t itse_rep_update(uint32_t *rep, uint32_t off, uint32_t ll);

/**
 * Sequences section for seq[0..nseq) into dst: codes from the RFC tables (offsets through the
 * repeat offsets rep, updated), per symbol type Predefined / RLE / FSE_Compressed / Repeat by
 * exact cost (description + coded bits; ties to the lower mode), backward bitstream.  The
 * FSE_Compressed candidate's accuracy log is the one with the smallest estimate (fixed point,
 * description + sum count x (log - log2 norm)); only that one is costed exactly.  ent holds
 * the tables in force and receives the tables used.
 * @return bytes, or 0 when it does not fit in cap
 */
size_t itse_sequences(itse_ctx *c, const its_seq *seq, size_t nseq, itz_entropy *ent,
                      uint8_t *dst, size_t cap);

/** One format block of a whole-frame parse (itse_frame). */
typedef struct {
    size_t        len;        /* 1 .. 128 KiB */
    const its_seq *seq;
    size_t        nseq;
} itse_parse_block;

/**
 * A frame from a whole parse: header for (len, dict), blocks[0..nblocks) in order (their lengths
 * sum to len; nblocks 0 for an empty block), then the content checksum.
 *
 * @return frame bytes, or ITS_EARG / ITS_EDST
 */
int64_t itse_frame(itse_ctx *c, const uint8_t *src, size_t len, const its_dict *dict,
                   const itse_parse_block *blocks, size_t nblocks, uint8_t *dst, size_t cap);

/** Fill c's constant tables: small-value code lookups (from the decoder's baselines) and the
    predefined tables with their encode tables. */
void itse_seq_tables(itse_ctx *c);

/* ---- match helpers shared by the levels ---- */

#define ITSE_HASH_PRIME    0xCF1BBCDCB7A56463ull
#define ITSE_DICT_KEY      4096   /* a dictionary search orders on at most this many bytes */
#define ITSE_DICT_SCAN_MAX 16     /* suffix-array neighbours measured each side, at most */

/** A match candidate: length and offset. */
typedef struct {
    uint32_t len, off;
} itse_match;

/** Multiplicative hash (log bits) of the 5 bytes at p, assembled little-endian. */
static inline uint32_t itse_hash5(const uint8_t *p, unsigned log)
{
    uint64_t v = (uint64_t)p[0] | (uint64_t)p[1] << 8 | (uint64_t)p[2] << 16 |
                 (uint64_t)p[3] << 24 | (uint64_t)p[4] << 32;

    return (uint32_t)((v << 24) * ITSE_HASH_PRIME >> (64 - log));
}

/** Bytes equal at a and b, at most n. */
static inline size_t itse_common(const uint8_t *a, const uint8_t *b, size_t n)
{
    size_t k = 0;

    while (k + 8 <= n) {
        uint64_t x, y;

        memcpy(&x, a + k, 8);
        memcpy(&y, b + k, 8);
        if (x != y) {
            uint64_t d = x ^ y;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            return k + (size_t)(__builtin_clzll(d) >> 3);
#else
            return k + (size_t)(__builtin_ctzll(d) >> 3);
#endif
        }
        k += 8;
    }
    while (k < n && a[k] == b[k])
        k++;
    return k;
}

/* ---- dictionary index (its_enc_dict.c) ---- */

/**
 * Encoder index over a dictionary's content: its suffix array and the start of each 2-byte bucket
 * in it.  One index serves every level (level 1 measures fewer neighbours than level 2), so a frame
 * never depends on the level a dictionary was prepared for.  Built once by its_dict_new, read-only
 * afterwards, shared by any number of threads.
 */
struct itse_dindex {
    const uint8_t *content;   /* the decoder dictionary's copy (not owned) */
    size_t         len;
    uint32_t      *sa;        /* content positions in suffix order */
    uint32_t      *bucket;    /* 65,537 entries: sa index where each first-two-bytes value starts */
};

/** Suffix array of t[0..n) (SA-IS, its_enc_sais.c): a suffix that is a prefix of another sorts
    first.  @return 0 or ITS_ENOMEM */
int itse_suffix_array(const uint8_t *t, uint32_t *sa, uint32_t n);

/** Index of content[0..len) (len may be 0).  NULL on out of memory. */
itse_dindex *itse_dindex_new(const uint8_t *content, size_t len);
void         itse_dindex_free(itse_dindex *x);

/** Bytes the index holds (suffix array + buckets; the content is the decoder dictionary's). */
size_t itse_dindex_bytes(const itse_dindex *x);

/**
 * Bytes equal at src[pos..] and the dictionary content from dp on, at most room.  A match that
 * runs off the content's end continues at the frame start (src[0]), as the decoder copies it.
 */
static inline size_t itse_dict_common(const uint8_t *src, size_t pos, const itse_dindex *x,
                                      size_t dp, size_t room)
{
    size_t n = x->len - dp < room ? x->len - dp : room;
    size_t k = itse_common(src + pos, x->content + dp, n);

    return k == n && n < room ? k + itse_common(src + pos + k, src, room - k) : k;
}

/** Bytes equal at src[pos..] and the history off back (the frame, then the dictionary content,
    x may be NULL), at most room; 0 when off reaches past the history. */
static inline size_t itse_hist_common(const uint8_t *src, size_t pos, uint32_t off, size_t room,
                                      const itse_dindex *x)
{
    if (off <= pos)
        return itse_common(src + pos, src + pos - off, room);
    if (!x || off - pos > x->len)
        return 0;
    return itse_dict_common(src, pos, x, x->len - (off - pos), room);
}

/**
 * Dictionary matches at src[pos..] (at most room bytes) longer than best: up to scan (<=
 * ITSE_DICT_SCAN_MAX) suffix-array neighbours each side of where src[pos..] sorts are measured;
 * out gets, by increasing length, each length's smallest offset among them.  @return count (<= cap)
 */
size_t itse_dict_matches(const itse_dindex *x, const uint8_t *src, size_t pos, size_t room,
                         uint32_t best, unsigned scan, itse_match *out, size_t cap);

/** Whether src[p] equals the history byte off before it (frame or dictionary, x may be NULL). */
static inline int itse_hist_eq(const uint8_t *src, size_t p, uint32_t off, const itse_dindex *x)
{
    if (off <= p)
        return src[p] == src[p - off];
    return x && off - p <= x->len && src[p] == x->content[x->len - (off - p)];
}

/* ---- level 1 match finder (its_enc_fast.c) ---- */

/** Hash heads and chains over one frame's positions (white-box tests read next). */
typedef struct itse_fast {
    unsigned  hash_log;         /* this frame's: 17 for blocks up to 1 MiB, else 18 */
    unsigned  head_log;         /* allocated: 17 when block_max <= 1 MiB, else 18 */
    int       shared;           /* head and chain belong to a level-2 match finder */
    uint32_t  base;             /* positions of the current frame are base + i */
    uint32_t  next;             /* the next frame's base */
    uint32_t *head;
    uint32_t *chain;            /* one per position of the largest block */
    size_t    chain_len;
} itse_fast;

/** Tables for blocks of at most block_max bytes.  NULL on out of memory. */
itse_fast *itse_fast_new(size_t block_max);

/** The same over memory the caller owns: head (>= 2^18 entries) and chain (>= block_max), as a
    level-2 context lends its own (the two levels then never run without a reset between). */
itse_fast *itse_fast_new_shared(size_t block_max, uint32_t *head, uint32_t *chain);

/** Forget every position: clear the heads and restart the position counter. */
void itse_fast_reset(itse_fast *f);
void       itse_fast_free(itse_fast *f);

/** Start a frame of len bytes: older positions become stale (cleared only on counter wrap). */
void itse_fast_frame(itse_fast *f, size_t len);

/**
 * Parse format block [bs, be) of the frame src[0..len) (bs is where the previous call ended, or
 * 0): matches reach back to the frame start and, through dx (NULL for none), into the dictionary
 * content.  rep: the repeat offsets in force at bs.  Writes at most ITSE_SEQ_MAX sequences; the
 * bytes after the last are literals.  @return their count
 */
size_t itse_fast_parse(itse_fast *f, const uint8_t *src, size_t len, size_t bs, size_t be,
                       const uint32_t *rep, const itse_dindex *dx, its_seq *seq);

/* ---- level 2 prices (its_enc_price.c) ---- */

/** Literal-length code of ll (RFC 8878 §3.1.1.3.2.1.1). */
static inline unsigned itse_ll_code(uint32_t ll)
{
    static const uint8_t small[64] = {
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 16, 17, 17, 18, 18,
        19, 19, 20, 20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23,
        23, 23, 23, 23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24};

    return ll < 64 ? small[ll] : itz_highbit32(ll) + 19;
}

/** Match-length code of mlb = match length - 3 (§3.1.1.3.2.1.1). */
static inline unsigned itse_ml_code(uint32_t mlb)
{
    static const uint8_t small[128] = {
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36,
        37, 37, 37, 37, 38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39, 40, 40,
        40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 41, 41,
        41, 41, 41, 41, 41, 41, 41, 41, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42};

    return mlb < 128 ? small[mlb] : itz_highbit32(mlb) + 36;
}

/** Symbol counts of parsed format blocks. */
typedef struct {
    uint32_t lit[256], ll[ITZ_LL_CODES], ml[ITZ_ML_CODES], of[ITZ_OF_CODES];
} itse_stats;

/** Prices in 1/256 bit: per literal byte, per code (extra bits not included), and the small
    literal / match lengths with their extra bits. */
typedef struct {
    uint32_t lit[256], ll[ITZ_LL_CODES], ml[ITZ_ML_CODES], of[ITZ_OF_CODES];
    uint32_t ll_small[64];      /* literal length 0-63 */
    uint32_t ml_small[256];     /* match length - 3, 0-255 */
} itse_prices;

/** log2(x) in 1/256 bit, x >= 1 (integer squaring; no floating point). */
uint32_t itse_log2_q8(uint32_t x);

void itse_stats_clear(itse_stats *s);

/** Halve every count (older blocks weigh less). */
void itse_stats_decay(itse_stats *s);

/** Count blk's literals and the codes of seq[0..nseq) (offsets coded through rep_in, as the
    entropy stage will code them). */
void itse_stats_add(itse_stats *s, const uint8_t *blk, size_t blen, const its_seq *seq,
                    size_t nseq, const uint32_t *rep_in);

/** Prices from statistics: log2(total) - log2(count + 1), every symbol counted once more. */
void itse_prices_from_stats(itse_prices *p, const itse_stats *s);

/** First-pass prices: 8 bits per literal, codes from the predefined distributions. */
void itse_prices_initial(itse_prices *p);

static inline uint32_t itse_ll_price(const itse_prices *p, uint32_t ll)
{
    if (ll < 64)
        return p->ll_small[ll];
    unsigned c = itse_ll_code(ll);

    return p->ll[c] + 256u * itz_ll_bits[c];
}

static inline uint32_t itse_ml_price(const itse_prices *p, uint32_t ml)
{
    uint32_t mlb = ml - 3;

    if (mlb < 256)
        return p->ml_small[mlb];
    unsigned c = itse_ml_code(mlb);

    return p->ml[c] + 256u * itz_ml_bits[c];
}

/** Offset_Value ofv's price: its code (highbit) plus as many extra bits. */
static inline uint32_t itse_of_price(const itse_prices *p, uint32_t ofv)
{
    unsigned c = itz_highbit32(ofv);

    return p->of[c] + 256u * c;
}

/* ---- level 2 match finder and parser (its_enc_high.c) ---- */

/** One node of the parser's window: the cheapest way found to reach it. */
typedef struct {
    uint32_t price;             /* 1/256 bit since the window start; UINT32_MAX = unreached */
    uint32_t mlen;              /* 0: reached by a literal, else by a match of this length */
    uint32_t off;               /* that match's offset */
    uint32_t litlen;            /* literals since the last match on this path */
    uint32_t rep[3];            /* repeat offsets after the last match on this path */
} itse_node;

/** A match on a window's best path: frame position, length, offset. */
typedef struct {
    uint32_t start, len, off;
} itse_path_match;

/** Binary trees over one frame's positions (one per 4-byte hash bucket, 2^20 roots) and the
    parser's window. */
typedef struct itse_high {
    uint32_t   base, next;      /* as itse_fast: positions are base + offset in the frame */
    uint32_t  *head;            /* bucket roots */
    uint32_t  *tree;            /* per position: smaller and larger child */
    size_t     tree_len;
    size_t     inserted;        /* frame positions below this are in the trees */
    itse_node *node;
    itse_path_match *path;      /* one window's matches, collected backward */
    itse_match cand[80];        /* candidates at one position: reps, then by increasing length */
} itse_high;

/** Tables for blocks of at most block_max bytes.  NULL on out of memory. */
itse_high *itse_high_new(size_t block_max);
void       itse_high_free(itse_high *h);

/** Start a frame of len bytes (older positions become stale). */
void itse_high_frame(itse_high *h, size_t len);

/**
 * Optimal parse of format block [bs, be) of the frame src[0..len) at prices pr: matches reach
 * back to the frame start and through dx into the dictionary content; rep: the repeat offsets
 * in force at bs.  After each window its sequences are added to st and pr is recomputed from st.
 * Positions up to be are added to the trees.  @return sequences in seq
 */
size_t itse_high_parse(itse_high *h, const uint8_t *src, size_t len, size_t bs, size_t be,
                       const uint32_t *rep, const itse_dindex *dx, itse_stats *st,
                       itse_prices *pr, its_seq *seq);

/* ---- frames (its_enc.c) ---- */

/** Magic + frame header for a len-byte block (§17.7).  @return its length (<= 13) */
size_t its_enc_frame_header(uint8_t *dst, size_t len, const its_dict *dict);

/** The level 1 tables of e (NULL below level 1), for white-box tests. */
itse_fast *itse_enc_fast_state(its_enc *e);

/** The level 2 tables of e (NULL below level 2), for white-box tests. */
itse_high *itse_enc_high_state(its_enc *e);

#endif /* FOUNDRY_INGOTTS_ENC_INTERNAL_H */
