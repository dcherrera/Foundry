/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc.c
 * @brief  IngotTS block encoder: one block in, one v2 frame out (RFC 8878 §3.1.1).  Level 0 writes
 *         raw format blocks of at most 128 KiB; levels 1 and 2 are not built yet.
 *
 * Frame header: Single_Segment (no Window_Descriptor), the smallest Frame_Content_Size field that
 * holds the block (1 B below 256, 2 B stored as size - 256 below 65,792, else 4 B), the content
 * checksum flag, and for a formatted dictionary the smallest Dictionary_ID field that holds its ID.
 *
 * @status Active
 * @issues None
 * @todo   Levels 1 (fast) and 2 (high).
 */
#include "ingot/ingotts/its_container_internal.h"

#include <stdlib.h>
#include <string.h>

struct its_enc {
    int    max_level;
    size_t block_max;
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
    return e;
}

void its_enc_free(its_enc *e)
{
    free(e);
}

size_t its_enc_bound(size_t len)
{
    size_t blocks = (len + ITS_FORMAT_BLOCK - 1) / ITS_FORMAT_BLOCK;

    return len + 3 * (blocks ? blocks : 1) + 18;
}

/* Magic + frame header; returns its length (at most 13 bytes). */
static size_t frame_header(uint8_t *dst, size_t len, const its_dict *dict)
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

int64_t its_enc_block(its_enc *e, const void *src, size_t len, const its_dict *dict, int level,
                      void *dst_, size_t cap)
{
    uint8_t *dst = dst_, head[16];
    size_t hb = 0, blocks = 0, need = 0;

    if (!e || (!src && len) || !dst)
        return ITS_EARG;
    if (len > e->block_max)
        return ITS_ETOOBIG;
    if (level != ITS_LEVEL_RAW || level > e->max_level)
        return ITS_ELEVEL;   /* levels 1 and 2 are not built yet */
    hb = frame_header(head, len, dict);
    blocks = len ? (len + ITS_FORMAT_BLOCK - 1) / ITS_FORMAT_BLOCK : 1;
    need = hb + 3 * blocks + len + 4;
    if (cap < need)
        return ITS_EDST;
    memcpy(dst, head, hb);
    size_t p = hb + encode_raw(dst + hb, src, len);
    its_put32(dst + p, (uint32_t)its_xxh64(src, len, 0));
    return (int64_t)(p + 4);
}
