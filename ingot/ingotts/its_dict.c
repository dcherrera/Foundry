/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_dict.c
 * @brief  IngotTS dictionaries: formatted (kind 1, zstd ID) or raw content (kind 2), named by the
 *         sha256 of the dictionary file.  One object serves decode and, prepared for level 1 or
 *         higher, encode (its content index, its_enc_dict.c).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_enc_internal.h"

#include <stdlib.h>
#include <string.h>

int its_dict_new(const void *buf, size_t len, int kind, int max_level, its_dict **out)
{
    its_dict *d = NULL;
    int rc = 0;

    if (!out)
        return ITS_EARG;
    *out = NULL;
    if (!buf || (kind != ITS_DICT_ZSTD && kind != ITS_DICT_RAW) || max_level < -1 ||
        max_level > ITS_LEVEL_HIGH)
        return ITS_EARG;
    if (len == 0 || len > ITS_DICT_MAX)
        return ITS_EDICT_SIZE;
    /* the CLI oracle (and an AUTO load) would read such a raw file as a formatted dictionary */
    if (kind == ITS_DICT_RAW && len >= 4 && its_get32(buf) == ITS_ZSTD_DICT_MAGIC)
        return ITS_EDICT_MAGIC;
    d = calloc(1, sizeof(*d));
    if (!d)
        return ITS_ENOMEM;
    rc = its_zstd_dict_new_kind(buf, len,
                                kind == ITS_DICT_ZSTD ? ITS_ZSTD_DICT_FORMATTED : ITS_ZSTD_DICT_RAW,
                                &d->zd);
    if (rc) {
        free(d);
        return rc == ITS_ZSTD_ENOMEM ? ITS_ENOMEM : rc;
    }
    if (max_level >= ITS_LEVEL_FAST) {
        d->index = itse_dindex_new(d->zd->content, d->zd->content_len);
        if (!d->index) {
            its_zstd_dict_free(d->zd);
            free(d);
            return ITS_ENOMEM;
        }
    }
    d->kind = kind;
    d->max_level = max_level;
    d->id = its_zstd_dict_id(d->zd);
    d->len = len;
    its_sha256(buf, len, d->sha256);
    *out = d;
    return 0;
}

const uint8_t *its_dict_sha256(const its_dict *d)
{
    return d->sha256;
}

int its_dict_kind(const its_dict *d)
{
    return d->kind;
}

uint32_t its_dict_id(const its_dict *d)
{
    return d ? d->id : 0;
}

void its_dict_free(its_dict *d)
{
    if (!d)
        return;
    itse_dindex_free(d->index);
    its_zstd_dict_free(d->zd);
    free(d);
}

int its_dict_match(const its_dict *d, int kind, uint32_t id, const uint8_t sha256[32])
{
    if (memcmp(d->sha256, sha256, 32) != 0)
        return ITS_EDICT_WRONG;
    if (d->kind != kind || d->id != id)
        return ITS_EDICT_KIND;
    return 0;
}
