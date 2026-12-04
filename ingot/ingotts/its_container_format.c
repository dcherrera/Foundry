/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_container_format.c
 * @brief  IngotTS v2 byte layouts: header (80 B), footer (96 B), index entries (24 B), the v1
 *         header, the v2 frame rules, document counting, and error names.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_container_internal.h"

#include <string.h>

const uint8_t its_magic_header[8] = {'I', 'N', 'G', 'O', 'T', 'T', 'S', '1'};
const uint8_t its_magic_footer2[8] = {'I', 'T', 'S', 'I', 'D', 'X', '2', 0};
const uint8_t its_magic_footer1[8] = {'I', 'T', 'S', 'I', 'D', 'X', '1', 0};

static const uint8_t zero32[32];

uint32_t its_check32(const void *buf, size_t len)
{
    return (uint32_t)its_xxh64(buf, len, 0);
}

void its_header_init(its_header *h, int sep, const its_dict *dict, uint32_t block_target)
{
    memset(h, 0, sizeof(*h));
    h->major = 2;
    h->sep = sep;
    h->flags = ITS_FLAG_CHECKSUM | ITS_FLAG_CSIZE | (sep != ITS_SEP_NONE ? ITS_FLAG_SEP : 0);
    h->block_target = block_target;
    h->writer = ITS_WRITER_INGOTTS;
    h->writer_version = ITS_WRITER_VERSION;
    if (dict) {
        h->flags |= ITS_FLAG_DICT;
        h->dict_kind = dict->kind;
        h->dict_id = dict->id;
        memcpy(h->dict_sha256, dict->sha256, 32);
    }
}

void its_header_encode(const its_header *h, uint8_t out[ITS_V2_HEADER_BYTES])
{
    memset(out, 0, ITS_V2_HEADER_BYTES);
    memcpy(out, its_magic_header, 8);
    its_put16(out + 8, h->major);
    its_put16(out + 10, h->minor);
    its_put32(out + 12, (uint32_t)h->sep);
    its_put32(out + 16, h->flags);
    its_put32(out + 20, h->block_target);
    its_put16(out + 24, h->writer);
    its_put16(out + 26, h->writer_version);
    its_put32(out + 28, (uint32_t)h->dict_kind);
    its_put32(out + 32, h->dict_id);
    memcpy(out + 40, h->dict_sha256, 32);
    its_put32(out + 76, its_check32(out, 76));
}

static int parse_v1(const uint8_t *buf, size_t len, its_header *h)
{
    if (h->minor != 0)
        return ITS_EVERSION;   /* v1 stored a u32 version; only 1 exists */
    if (len < ITS_V1_HEADER_BYTES || its_get32(buf + 12) > ITS_SEP_NONE)
        return ITS_EHEADER;
    h->sep = (int)its_get32(buf + 12);
    h->flags = ITS_FLAG_CSIZE | (h->sep != ITS_SEP_NONE ? ITS_FLAG_SEP : 0);
    return 0;
}

/* The v2 rules that tie header fields to each other. */
static int header_consistent(const its_header *h)
{
    int has_sep = (h->flags & ITS_FLAG_SEP) != 0, has_dict = (h->flags & ITS_FLAG_DICT) != 0;

    if ((h->flags & 0xFFFFu & ~ITS_FLAGS_MAJOR_KNOWN) || h->sep < 0 || h->sep > ITS_SEP_NONE)
        return ITS_EHEADER;
    if (has_sep != (h->sep != ITS_SEP_NONE) || !(h->flags & ITS_FLAG_CHECKSUM) ||
        !(h->flags & ITS_FLAG_CSIZE))
        return ITS_EHEADER;
    if (h->dict_kind < ITS_DICT_NONE || h->dict_kind > ITS_DICT_RAW ||
        has_dict != (h->dict_kind != ITS_DICT_NONE))
        return ITS_EHEADER;
    if ((h->dict_kind == ITS_DICT_ZSTD) != (h->dict_id != 0))
        return ITS_EHEADER;
    if ((h->dict_kind == ITS_DICT_NONE) != (memcmp(h->dict_sha256, zero32, 32) == 0))
        return ITS_EHEADER;
    return 0;
}

int its_header_parse(const uint8_t *buf, size_t len, its_header *h)
{
    memset(h, 0, sizeof(*h));
    if (len < 12 || memcmp(buf, its_magic_header, 8) != 0)
        return ITS_EHEADER;
    h->major = its_get16(buf + 8);
    h->minor = its_get16(buf + 10);
    if (h->major == 1)
        return parse_v1(buf, len, h);
    if (h->major != 2)
        return ITS_EVERSION;
    if (len < ITS_V2_HEADER_BYTES || its_get32(buf + 76) != its_check32(buf, 76))
        return ITS_EHEADER;
    h->sep = (int)its_get32(buf + 12);
    h->flags = its_get32(buf + 16);
    h->block_target = its_get32(buf + 20);
    h->writer = its_get16(buf + 24);
    h->writer_version = its_get16(buf + 26);
    h->dict_kind = its_get32(buf + 28) > ITS_DICT_RAW ? -1 : (int)its_get32(buf + 28);
    h->dict_id = its_get32(buf + 32);
    memcpy(h->dict_sha256, buf + 40, 32);
    if (h->minor == 0 && (its_get32(buf + 36) != 0 || its_get32(buf + 72) != 0))
        return ITS_EHEADER;
    return header_consistent(h);
}

void its_footer_encode(const its_footer *f, uint8_t out[ITS_V2_FOOTER_BYTES])
{
    memset(out, 0, ITS_V2_FOOTER_BYTES);
    memcpy(out, its_magic_footer2, 8);
    its_put64(out + 8, f->index_offset);
    its_put64(out + 16, f->total);
    its_put64(out + 24, f->docs);
    its_put32(out + 32, f->n_blocks);
    its_put32(out + 36, (uint32_t)f->dict_kind);
    its_put32(out + 40, f->dict_id);
    its_put32(out + 44, ITS_INDEX_ENTRY);
    memcpy(out + 48, f->dict_sha256, 32);
    its_put64(out + 80, f->index_xxh64);
    its_put32(out + 92, its_check32(out, 92));
}

int its_footer_parse(const uint8_t *buf, unsigned minor, its_footer *f)
{
    memset(f, 0, sizeof(*f));
    if (memcmp(buf, its_magic_footer2, 8) != 0 || its_get32(buf + 92) != its_check32(buf, 92) ||
        its_get32(buf + 44) != ITS_INDEX_ENTRY || its_get32(buf + 36) > ITS_DICT_RAW)
        return ITS_EFOOTER;
    if (minor == 0 && its_get32(buf + 88) != 0)
        return ITS_EFOOTER;
    f->index_offset = its_get64(buf + 8);
    f->total = its_get64(buf + 16);
    f->docs = its_get64(buf + 24);
    f->n_blocks = its_get32(buf + 32);
    f->dict_kind = (int)its_get32(buf + 36);
    f->dict_id = its_get32(buf + 40);
    memcpy(f->dict_sha256, buf + 48, 32);
    f->index_xxh64 = its_get64(buf + 80);
    return 0;
}

void its_entry_encode(const its_entry *e, uint8_t out[ITS_INDEX_ENTRY])
{
    its_put64(out, e->offset);
    its_put32(out + 8, e->csize);
    its_put32(out + 12, e->usize);
    its_put32(out + 16, e->ndocs);
    its_put32(out + 20, 0);
}

int its_is_sealed(const uint8_t *buf, size_t len)
{
    its_footer f;

    if (len < ITS_V2_HEADER_BYTES + ITS_V2_FOOTER_BYTES ||
        its_footer_parse(buf + len - ITS_V2_FOOTER_BYTES, 0xFFFF, &f) != 0)
        return 0;
    uint64_t index_len = (uint64_t)f.n_blocks * ITS_INDEX_ENTRY;
    if (f.index_offset < ITS_V2_HEADER_BYTES || f.index_offset > len ||
        f.index_offset + index_len + ITS_V2_FOOTER_BYTES != len)
        return 0;
    return its_xxh64(buf + f.index_offset, (size_t)index_len, 0) == f.index_xxh64;
}

/* The Dictionary_ID field against the dictionary the frame will be decoded with. */
static int frame_dict_check(unsigned did_flag, uint32_t frame_id, int dict_kind, uint32_t dict_id)
{
    if (did_flag == 0)
        return dict_kind == ITS_DICT_ZSTD ? ITS_EFRAME : 0;
    if (frame_id == 0)
        return ITS_EFRAME;   /* a present field must name a dictionary */
    if (dict_kind == ITS_DICT_NONE)
        return ITS_EDICT_MISSING;
    return dict_kind == ITS_DICT_ZSTD && frame_id == dict_id ? 0 : ITS_EDICT_WRONG;
}

int its_frame_check(const uint8_t *src, size_t csize, uint32_t usize, int dict_kind,
                    uint32_t dict_id)
{
    its_zstd_frame_info fi;
    size_t bytes = 0;

    if (usize > ITS_BLOCK_MAX)
        return ITS_ETOOBIG;
    if (!src || csize < 5 || its_zstd_frame_header(src, csize, &fi) != 0 || fi.skippable)
        return ITS_EFRAME;
    unsigned fhd = src[4];
    if ((fhd & 0x10u) || !((fhd >> 5) & 1u) || !fi.checksum || fi.content_size != usize ||
        csize > its_enc_bound(usize))
        return ITS_EFRAME;
    if (its_zstd_frame_bytes(src, csize, &bytes) != 0 || bytes != csize)
        return ITS_EFRAME;
    return frame_dict_check(fhd & 3u, fi.dict_id, dict_kind, dict_id);
}

uint32_t its_count_sep(const uint8_t *buf, size_t len, int sep)
{
    uint32_t n = 0;

    if (sep == ITS_SEP_NONE)
        return 0;
    for (size_t i = 0; i < len; i++)
        n += buf[i] == (uint8_t)sep;
    return n;
}

int its_block_docs_check(const uint8_t *buf, size_t len, int sep, uint32_t ndocs)
{
    if (sep == ITS_SEP_NONE)
        return ndocs == 0 ? 0 : ITS_ESEP;
    if (len > 0 && buf[len - 1] != (uint8_t)sep)
        return ITS_ESEP;
    return its_count_sep(buf, len, sep) == ndocs ? 0 : ITS_ESEP;
}

const char *its_error_name(int code)
{
    static const char *const names[] = {
        "unknown major version", "bad header", "bad footer", "bad index", "frame breaks a v2 rule",
        "dictionary missing", "wrong dictionary", "dictionary kind differs",
        "raw dictionary has the formatted magic", "dictionary size", "separator or document count",
        "block too big", "level not available", "output buffer too small", "shard is sealed",
        "I/O error", "out of memory", "bad argument"};

    if (code <= ITS_EVERSION && code >= ITS_EARG)
        return names[ITS_EVERSION - code];
    return its_zstd_error_name(code);
}
