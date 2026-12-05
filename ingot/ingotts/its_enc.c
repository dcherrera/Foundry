/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc.c
 * @brief  IngotTS block encoder: one block in, one v2 frame out (RFC 8878 §3.1.1).  Level 0 writes
 *         raw format blocks of at most 128 KiB; level 1 parses each 128 KiB format block with the
 *         fast match finder (its_enc_fast.c) and writes it through the entropy stage.
 *
 * Frame header: Single_Segment (no Window_Descriptor), the smallest Frame_Content_Size field that
 * holds the block (1 B below 256, 2 B stored as size - 256 below 65,792, else 4 B), the content
 * checksum flag, and for a formatted dictionary the smallest Dictionary_ID field that holds its ID.
 *
 * @status Active
 * @issues None
 * @todo   Level 2 (high).
 */
#include "ingot/ingotts/its_enc_internal.h"

#include <stdlib.h>
#include <string.h>

struct its_enc {
    int        max_level;
    size_t     block_max;
    itse_ctx  *ent;             /* levels >= 1 */
    itse_fast *fast;
    its_seq   *seq;             /* one format block's parse */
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
        e->fast = itse_fast_new(block_max);
        e->seq = malloc(ITSE_SEQ_MAX * sizeof(*e->seq));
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
    itse_fast_free(e->fast);
    free(e->seq);
    free(e);
}

itse_fast *itse_enc_fast_state(its_enc *e)
{
    return e ? e->fast : NULL;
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

int64_t its_enc_block(its_enc *e, const void *src, size_t len, const its_dict *dict, int level,
                      void *dst_, size_t cap)
{
    uint8_t *dst = dst_, head[16];
    size_t hb = 0, p = 0;

    if (!e || (!src && len) || !dst)
        return ITS_EARG;
    if (len > e->block_max)
        return ITS_ETOOBIG;
    if (level < ITS_LEVEL_RAW || level > ITS_LEVEL_FAST || level > e->max_level ||
        (dict && level >= ITS_LEVEL_FAST && level > dict->max_level))
        return ITS_ELEVEL;   /* level 2 is not built yet */
    hb = its_enc_frame_header(head, len, dict);
    size_t blocks = len ? (len + ITS_FORMAT_BLOCK - 1) / ITS_FORMAT_BLOCK : 1;

    if (cap < hb + 3 * blocks + len + 4)   /* level 1 never writes more than level 0 */
        return ITS_EDST;
    memcpy(dst, head, hb);
    p = hb + (level == ITS_LEVEL_RAW ? encode_raw(dst + hb, src, len)
                                     : encode_fast(e, dst + hb, src, len, dict));
    its_put32(dst + p, (uint32_t)its_xxh64(src, len, 0));
    return (int64_t)(p + 4);
}
