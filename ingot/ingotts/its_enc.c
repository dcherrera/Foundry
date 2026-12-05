/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc.c
 * @brief  IngotTS block encoder: one block in, one v2 frame out (RFC 8878 §3.1.1).  Level 0 writes
 *         raw format blocks of at most 128 KiB; level 1 parses each 128 KiB format block with the
 *         fast match finder (its_enc_fast.c), level 2 with the optimal parser (its_enc_high.c),
 *         and writes it through the entropy stage.
 *
 * Frame header: Single_Segment (no Window_Descriptor), the smallest Frame_Content_Size field that
 * holds the block (1 B below 256, 2 B stored as size - 256 below 65,792, else 4 B), the content
 * checksum flag, and for a formatted dictionary the smallest Dictionary_ID field that holds its ID.
 *
 * Level 2 prices from running statistics of its own parse: halved at each format block, updated
 * after every parser window.  The first block of a frame is parsed twice (pass 1 from flat literal
 * and predefined code prices, pass 2 from pass 1's statistics).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_enc_internal.h"

#include <stdlib.h>
#include <string.h>

struct its_enc {
    int        max_level;
    size_t     block_max;
    itse_ctx  *ent;             /* levels >= 1 */
    itse_fast *fast;
    itse_high *high;            /* level 2; when present, fast runs inside its tables */
    int        last_level;      /* the level of the previous frame (levels 1-2 share tables) */
    its_seq   *seq;             /* one format block's parse */
    itse_stats  stats;
    itse_prices prices;
};

its_enc *its_enc_new(int max_level, size_t block_max)
{
    its_enc *e = NULL;

    if (max_level < ITS_LEVEL_RAW || max_level > ITS_LEVEL_HIGH || block_max > ITS_BLOCK_MAX)
        return NULL;
    e = calloc(1, sizeof(*e));
    if (!e)
        return NULL;
    e->max_level = max_level;
    e->block_max = block_max;
    if (max_level >= ITS_LEVEL_FAST) {
        e->ent = itse_ctx_new();
        e->seq = malloc(ITSE_SEQ_MAX * sizeof(*e->seq));
        if (max_level >= ITS_LEVEL_HIGH) {    /* one set of tables (D1: 8 x block + 16 MiB) */
            e->high = itse_high_new(block_max);
            e->fast = e->high ? itse_fast_new_shared(block_max, e->high->head, e->high->tree)
                              : NULL;
        } else {
            e->fast = itse_fast_new(block_max);
        }
        if (!e->ent || !e->fast || !e->seq) {
            its_enc_free(e);
            return NULL;
        }
    }
    return e;
}

void its_enc_free(its_enc *e)
{
    if (!e)
        return;
    itse_ctx_free(e->ent);
    itse_fast_free(e->fast);           /* before high: it may use high's tables */
    itse_high_free(e->high);
    free(e->seq);
    free(e);
}

itse_fast *itse_enc_fast_state(its_enc *e)
{
    return e ? e->fast : NULL;
}

itse_high *itse_enc_high_state(its_enc *e)
{
    return e ? e->high : NULL;
}

size_t its_enc_bound(size_t len)
{
    size_t blocks = (len + ITS_FORMAT_BLOCK - 1) / ITS_FORMAT_BLOCK;

    return len + 3 * (blocks ? blocks : 1) + 18;
}

size_t its_enc_frame_header(uint8_t *dst, size_t len, const its_dict *dict)
{
    uint32_t id = dict && dict->kind == ITS_DICT_ZSTD ? dict->id : 0;
    unsigned did = id == 0 ? 0 : id < 256 ? 1 : id < 65536 ? 2 : 3;
    unsigned fcs = len < 256 ? 0 : len < 65792 ? 1 : 2;
    size_t p = 5;

    its_put32(dst, ITS_ZSTD_MAGIC);
    dst[4] = (uint8_t)(fcs << 6 | 1u << 5 | 1u << 2 | did);
    if (did) {   /* 1, 2 or 4 bytes */
        its_put32(dst + p, id);
        p += did == 3 ? 4 : did;
    }
    if (fcs == 0) {
        dst[p++] = (uint8_t)len;
    } else if (fcs == 1) {
        its_put16(dst + p, (uint32_t)(len - 256));
        p += 2;
    } else {
        its_put32(dst + p, (uint32_t)len);
        p += 4;
    }
    return p;
}

/* Level 0: raw format blocks.  dst has room (checked by the caller). */
static size_t encode_raw(uint8_t *dst, const uint8_t *src, size_t len)
{
    size_t p = 0, at = 0;

    do {
        size_t n = len - at < ITS_FORMAT_BLOCK ? len - at : ITS_FORMAT_BLOCK;
        uint32_t last = at + n == len;
        uint32_t bh = last | 0u << 1 | (uint32_t)n << 3;   /* Block_Type 0 = Raw_Block */
        dst[p] = (uint8_t)bh;
        dst[p + 1] = (uint8_t)(bh >> 8);
        dst[p + 2] = (uint8_t)(bh >> 16);
        if (n)
            memcpy(dst + p + 3, src + at, n);
        p += 3 + n;
        at += n;
    } while (at < len);
    return p;
}

/* Level 1: each format block parsed by the fast match finder, then entropy coded. */
static size_t encode_fast(its_enc *e, uint8_t *dst, const uint8_t *src, size_t len,
                          const its_dict *dict)
{
    size_t p = 0, bs = 0;

    itse_frame_reset(e->ent, dict ? dict->zd : NULL);
    itse_fast_frame(e->fast, len);
    if (len == 0)
        return encode_raw(dst, src, 0);
    do {
        size_t be = len - bs < ITS_FORMAT_BLOCK ? len : bs + ITS_FORMAT_BLOCK;
        size_t ns = itse_fast_parse(e->fast, src, len, bs, be, itse_rep(e->ent),
                                    dict ? dict->index : NULL, e->seq);
        int64_t n = itse_block(e->ent, src + bs, be - bs, e->seq, ns, be == len, dst + p,
                               be - bs + 3);

        p += (size_t)n;      /* cannot fail: the parse fits the block and dst holds raw + 3 */
        bs = be;
    } while (bs < len);
    return p;
}

/* Level 2 parse of format block [bs, be), with a first pass from initial prices when bs is the
 * frame start; e->stats and e->prices carry over to the next block. */
static size_t parse_high(its_enc *e, const uint8_t *src, size_t len, size_t bs, size_t be,
                         const itse_dindex *dx)
{
    uint32_t rep[3];

    memcpy(rep, itse_rep(e->ent), sizeof(rep));
    if (bs == 0) {
        itse_prices_initial(&e->prices);
        itse_stats_clear(&e->stats);
        itse_high_parse(e->high, src, len, 0, be, rep, dx, &e->stats, &e->prices, e->seq);
        itse_high_frame(e->high, len);   /* pass 2 inserts the block again */
    }
    itse_stats_decay(&e->stats);
    itse_prices_from_stats(&e->prices, &e->stats);
    return itse_high_parse(e->high, src, len, bs, be, rep, dx, &e->stats, &e->prices, e->seq);
}

/* Level 2: each format block parsed by parse_high, then entropy coded. */
static size_t encode_high(its_enc *e, uint8_t *dst, const uint8_t *src, size_t len,
                          const its_dict *dict)
{
    size_t p = 0, bs = 0;

    itse_frame_reset(e->ent, dict ? dict->zd : NULL);
    itse_high_frame(e->high, len);
    if (len == 0)
        return encode_raw(dst, src, 0);
    do {
        size_t be = len - bs < ITS_FORMAT_BLOCK ? len : bs + ITS_FORMAT_BLOCK;
        size_t ns = parse_high(e, src, len, bs, be, dict ? dict->index : NULL);
        int64_t n = itse_block(e->ent, src + bs, be - bs, e->seq, ns, be == len, dst + p,
                               be - bs + 3);

        p += (size_t)n;      /* cannot fail: the parse fits the block and dst holds raw + 3 */
        bs = be;
    } while (bs < len);
    return p;
}

int64_t its_enc_block(its_enc *e, const void *src, size_t len, const its_dict *dict, int level,
                      void *dst_, size_t cap)
{
    uint8_t *dst = dst_, head[16];
    size_t hb = 0, p = 0;

    if (!e || (!src && len) || !dst)
        return ITS_EARG;
    if (len > e->block_max)
        return ITS_ETOOBIG;
    if (level < ITS_LEVEL_RAW || level > ITS_LEVEL_HIGH || level > e->max_level ||
        (dict && level >= ITS_LEVEL_FAST && level > dict->max_level))
        return ITS_ELEVEL;
    hb = its_enc_frame_header(head, len, dict);
    size_t blocks = len ? (len + ITS_FORMAT_BLOCK - 1) / ITS_FORMAT_BLOCK : 1;

    if (cap < hb + 3 * blocks + len + 4)   /* levels 1-2 never write more than level 0 */
        return ITS_EDST;
    memcpy(dst, head, hb);
    if (e->high && level >= ITS_LEVEL_FAST && level != e->last_level) {
        /* Level 1 writes only the low 2^18 roots and the tree slots reached through them:
           clearing those hides its positions from both levels.  Level 2's older entries are
           below its base. */
        itse_fast_reset(e->fast);
        e->last_level = level;
    }
    if (level == ITS_LEVEL_RAW)
        p = hb + encode_raw(dst + hb, src, len);
    else if (level == ITS_LEVEL_FAST)
        p = hb + encode_fast(e, dst + hb, src, len, dict);
    else
        p = hb + encode_high(e, dst + hb, src, len, dict);
    its_put32(dst + p, (uint32_t)its_xxh64(src, len, 0));
    return (int64_t)(p + 4);
}
