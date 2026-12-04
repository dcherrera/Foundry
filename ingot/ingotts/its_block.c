/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_block.c
 * @brief  IngotTS blocks: decode one v2 block (frame rules, dictionary, checksum), and walk the
 *         frames of an open shard (crash recovery), stopping at the first torn or failing frame.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_container_internal.h"

#include <stdlib.h>

int its_block_decode(its_zstd_ctx *dctx, const void *src, size_t csize, const its_dict *dict,
                     void *dst, size_t usize)
{
    size_t got = 0;
    int rc = 0;

    if (!dctx || !src || (!dst && usize))
        return ITS_EARG;
    if (usize > ITS_BLOCK_MAX)
        return ITS_ETOOBIG;
    rc = its_frame_check(src, csize, (uint32_t)usize, dict ? dict->kind : ITS_DICT_NONE,
                         dict ? dict->id : 0);
    if (rc)
        return rc;
    rc = its_zstd_decompress(dctx, dst, usize, src, csize, dict ? dict->zd : NULL, &got);
    if (rc)
        return rc;
    return got == usize ? 0 : ITS_EFRAME;
}

/* One frame of an open shard at buf[pos]: frame rules, decode, checksum, documents. */
static int walk_one(const uint8_t *buf, size_t len, uint64_t pos, const its_header *h,
                    const its_dict *dict, its_zstd_ctx *dctx, uint8_t *scratch, its_entry *e)
{
    its_zstd_frame_info fi;
    size_t bytes = 0;

    if (its_zstd_frame_header(buf + pos, len - (size_t)pos, &fi) != 0 || fi.skippable ||
        fi.content_size > ITS_BLOCK_MAX ||
        its_zstd_frame_bytes(buf + pos, len - (size_t)pos, &bytes) != 0)
        return ITS_EFRAME;
    e->offset = pos;
    e->csize = (uint32_t)bytes;
    e->usize = (uint32_t)fi.content_size;
    if (its_block_decode(dctx, buf + pos, bytes, dict, scratch, e->usize) != 0)
        return ITS_EFRAME;
    e->ndocs = its_count_sep(scratch, e->usize, h->sep);
    return its_block_docs_check(scratch, e->usize, h->sep, e->ndocs);
}

int its_open_walk(const uint8_t *buf, size_t len, const its_header *h, const its_dict *dict,
                  its_zstd_ctx *dctx, uint8_t *scratch, its_entry **entries, uint32_t *n,
                  uint64_t *end)
{
    uint64_t pos = ITS_V2_HEADER_BYTES;
    uint32_t cap = 0, count = 0;
    its_entry *list = NULL, e;

    *entries = NULL;
    *n = 0;
    *end = pos;
    while (pos < len && walk_one(buf, len, pos, h, dict, dctx, scratch, &e) == 0) {
        if (count == cap) {
            uint32_t grown_cap = cap ? 2 * cap : 64;
            its_entry *grown = realloc(list, (size_t)grown_cap * sizeof(*list));
            if (!grown) {
                free(list);
                return ITS_ENOMEM;
            }
            list = grown;
            cap = grown_cap;
        }
        list[count++] = e;
        pos += e.csize;
    }
    *entries = list;
    *n = count;
    *end = pos;
    return 0;
}
