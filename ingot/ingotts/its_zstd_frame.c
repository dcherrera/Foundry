/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_zstd_frame.c
 * @brief  Frames, blocks and dictionaries (RFC 8878 §3.1, §3.1.1, §3.1.2, §5), and the public
 *         API of its_zstd.h.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_zstd_internal.h"

#include <stdlib.h>

int its_zstd_frame_header(const void *src_, size_t len, its_zstd_frame_info *info)
{
    static const unsigned did_bytes[4] = {0, 1, 2, 4};
    const uint8_t *src = src_;

    memset(info, 0, sizeof(*info));
    if (len < 4)
        return ITS_ZSTD_ETRUNCATED;
    uint32_t magic = itz_rd32(src);

    if (magic >= ITS_ZSTD_SKIP_MAGIC_MIN && magic <= ITS_ZSTD_SKIP_MAGIC_MAX) {
        if (len < 8)
            return ITS_ZSTD_ETRUNCATED;
        info->skippable = 1;
        info->header_bytes = 8;
        return 0;
    }
    if (magic != ITS_ZSTD_MAGIC)
        return ITS_ZSTD_EMAGIC;
    if (len < 5)
        return ITS_ZSTD_ETRUNCATED;
    unsigned fhd = src[4], fcs_flag = fhd >> 6, single = (fhd >> 5) & 1u;
    unsigned nd = did_bytes[fhd & 3u], nf = fcs_flag ? 1u << fcs_flag : single;
    size_t hb = 5 + !single + nd + nf;
    const uint8_t *p = src + 5;

    if (fhd & 8u)
        return ITS_ZSTD_EHEADER;
    if (len < hb)
        return ITS_ZSTD_ETRUNCATED;
    if (!single) {
        unsigned wlog = 10u + (*p >> 3);
        uint64_t base = 1ULL << wlog;

        info->window_size = base + (base >> 3) * (*p & 7u);
        p++;
    }
    for (unsigned i = 0; i < nd; i++)
        info->dict_id |= (uint32_t)p[i] << (8 * i);
    p += nd;
    info->content_size = nf == 0 ? ITS_ZSTD_UNKNOWN_SIZE
                       : nf == 1 ? p[0]
                       : nf == 2 ? itz_rd16(p) + 256u
                       : nf == 4 ? itz_rd32(p)
                                 : itz_rd64(p);
    if (single)
        info->window_size = info->content_size;
    info->checksum = (fhd >> 2) & 1u;
    info->header_bytes = hb;
    return 0;
}

int its_zstd_frame_bytes(const void *src_, size_t len, size_t *frame_bytes)
{
    const uint8_t *src = src_;
    its_zstd_frame_info info;
    int r = its_zstd_frame_header(src, len, &info);
    size_t pos = info.header_bytes;

    if (r)
        return r;
    if (info.skippable) {
        uint64_t total = 8 + (uint64_t)itz_rd32(src + 4);

        if (total > len)
            return ITS_ZSTD_ETRUNCATED;
        *frame_bytes = (size_t)total;
        return 0;
    }
    for (;;) {
        if (len - pos < 3)
            return ITS_ZSTD_ETRUNCATED;
        uint32_t bh = itz_rd24(src + pos), type = (bh >> 1) & 3u, size = bh >> 3;
        size_t body = type == 1 ? 1 : size;

        if (type == 3)
            return ITS_ZSTD_EBLOCK;
        pos += 3;
        if (len - pos < body)
            return ITS_ZSTD_ETRUNCATED;
        pos += body;
        if (bh & 1u)
            break;
    }
    if (info.checksum && len - pos < 4)
        return ITS_ZSTD_ETRUNCATED;
    *frame_bytes = pos + (info.checksum ? 4 : 0);
    return 0;
}

/* Fresh entropy state for a frame: the dictionary's, or none with repeat offsets 1, 4, 8. */
static void frame_entropy_reset(its_zstd_ctx *ctx, const its_zstd_dict *dict)
{
    if (dict && dict->has_entropy) {
        memcpy(&ctx->ent, &dict->entropy, sizeof(ctx->ent));
        return;
    }
    ctx->ent.huf.valid = 0;
    ctx->ent.ll.valid = ctx->ent.of.valid = ctx->ent.ml.valid = 0;
    ctx->ent.rep[0] = 1;
    ctx->ent.rep[1] = 4;
    ctx->ent.rep[2] = 8;
}

/* One block body (header already parsed). */
static int decode_block(its_zstd_ctx *ctx, unsigned type, const uint8_t *body, size_t size,
                        itz_out *out)
{
    size_t room = (size_t)(out->end - out->op);

    if (type == 3 || size > out->block_max)
        return ITS_ZSTD_EBLOCK;
    if (type == 0 || type == 1) {
        if (size > room)
            return ITS_ZSTD_EDST;
        if (size == 0)   /* out->op may be NULL (dst NULL, capacity 0) */
            return 0;
        if (type == 0)
            memcpy(out->op, body, size);
        else
            memset(out->op, body[0], size);
        out->op += size;
        return 0;
    }
    out->block_end = room > out->block_max ? out->op + out->block_max : out->end;
    int n = itz_literals(ctx, body, size, out->block_max);

    if (n < 0)
        return n;
    return itz_sequences(ctx, body + n, size - (size_t)n, out);
}

/* Blocks of one frame, then its checksum.  *used = frame bytes consumed. */
static int decode_blocks(its_zstd_ctx *ctx, const uint8_t *src, size_t len,
                         const its_zstd_frame_info *info, itz_out *out, size_t *used)
{
    size_t pos = info->header_bytes;

    out->block_max = info->window_size < ITZ_BLOCK_MAX ? (size_t)info->window_size : ITZ_BLOCK_MAX;
    for (;;) {
        if (len - pos < 3)
            return ITS_ZSTD_ETRUNCATED;
        uint32_t bh = itz_rd24(src + pos), type = (bh >> 1) & 3u, size = bh >> 3;
        size_t body = type == 1 ? 1 : size;

        pos += 3;
        if (type != 3 && len - pos < body)
            return ITS_ZSTD_ETRUNCATED;
        int r = decode_block(ctx, type, src + pos, size, out);

        if (r)
            return r;
        pos += body;
        if (bh & 1u)
            break;
    }
    if (info->checksum) {
        if (len - pos < 4)
            return ITS_ZSTD_ETRUNCATED;
        uint64_t h = its_xxh64(out->frame_start, (size_t)(out->op - out->frame_start), 0);

        if ((uint32_t)h != itz_rd32(src + pos))
            return ITS_ZSTD_ECHECKSUM;
        pos += 4;
    }
    *used = pos;
    return 0;
}

/* One Zstandard frame at src into out->op.  *used = its bytes. */
static int decode_frame(its_zstd_ctx *ctx, const uint8_t *src, size_t len,
                        const its_zstd_frame_info *info, const its_zstd_dict *dict, itz_out *out,
                        size_t *used)
{
    if (info->window_size > (1ULL << ctx->window_log_max))
        return ITS_ZSTD_EWINDOW;
    if (info->dict_id && !dict)
        return ITS_ZSTD_EDICT_MISSING;
    if (info->dict_id && dict->id != info->dict_id)
        return ITS_ZSTD_EDICT_WRONG;
    if (info->content_size != ITS_ZSTD_UNKNOWN_SIZE &&
        info->content_size > (uint64_t)(out->end - out->op))
        return ITS_ZSTD_EDST;
    frame_entropy_reset(ctx, dict);
    out->frame_start = out->op;
    out->dict = dict ? dict->content : NULL;
    out->dict_len = dict ? dict->content_len : 0;
    int r = decode_blocks(ctx, src, len, info, out, used);

    if (r)
        return r;
    if (info->content_size != ITS_ZSTD_UNKNOWN_SIZE &&
        info->content_size != (uint64_t)(out->op - out->frame_start))
        return ITS_ZSTD_ESIZE;
    return 0;
}

int its_zstd_decompress(its_zstd_ctx *ctx, void *dst, size_t dst_cap, const void *src_,
                        size_t src_len, const its_zstd_dict *dict, size_t *out_len)
{
    const uint8_t *src = src_;
    itz_out out = {0};
    size_t pos = 0;

    if (!ctx || !out_len || (!dst && dst_cap) || !src)
        return ITS_ZSTD_EARG;
    if (src_len == 0)
        return ITS_ZSTD_ETRUNCATED;
    out.op = dst;
    out.end = (uint8_t *)dst + dst_cap;
    while (pos < src_len) {
        its_zstd_frame_info info;
        size_t used;
        int r = its_zstd_frame_header(src + pos, src_len - pos, &info);

        if (r)
            return r;
        if (info.skippable) {
            if ((r = its_zstd_frame_bytes(src + pos, src_len - pos, &used)))
                return r;
        } else if ((r = decode_frame(ctx, src + pos, src_len - pos, &info, dict, &out, &used))) {
            return r;
        }
        pos += used;
    }
    *out_len = (size_t)(out.op - (uint8_t *)dst);
    return 0;
}

its_zstd_ctx *its_zstd_ctx_new(void)
{
    its_zstd_ctx *ctx = calloc(1, sizeof(*ctx));

    if (!ctx)
        return NULL;
    ctx->window_log_max = ITS_ZSTD_WINDOW_LOG_MAX;
    itz_seq_predefined(ctx);
    return ctx;
}

void its_zstd_ctx_free(its_zstd_ctx *ctx)
{
    free(ctx);
}

void its_zstd_ctx_set_window_log(its_zstd_ctx *ctx, unsigned window_log)
{
    if (window_log < 10)
        window_log = 10;
    if (window_log > 41)
        window_log = 41;
    ctx->window_log_max = window_log;
}

/* Entropy tables of a formatted dictionary (§5): Huffman, then OF, ML, LL FSE tables. */
static int dict_entropy(its_zstd_dict *d, const uint8_t *p, size_t len, size_t *used)
{
    static const unsigned max_log[3] = {ITZ_OF_LOG_MAX, ITZ_ML_LOG_MAX, ITZ_LL_LOG_MAX};
    static const unsigned max_sym[3] = {ITZ_OF_CODES, ITZ_ML_CODES, ITZ_LL_CODES};
    itz_fse_table *tables[3] = {&d->entropy.of, &d->entropy.ml, &d->entropy.ll};
    int16_t norm[ITZ_FSE_SYMBOLS];
    int n = itz_huf_read(&d->entropy.huf, p, len, norm);
    size_t pos;

    if (n < 0)
        return ITS_ZSTD_EDICT_BAD;
    pos = (size_t)n;
    for (int k = 0; k < 3; k++) {
        n = itz_seq_table_read(tables[k], p + pos, len - pos, max_log[k], max_sym[k], norm);
        if (n < 0)
            return ITS_ZSTD_EDICT_BAD;
        pos += (size_t)n;
    }
    *used = pos;
    return 0;
}

static int dict_parse(its_zstd_dict *d, const uint8_t *buf, size_t len, const uint8_t **content,
                      size_t *content_len)
{
    size_t used;

    d->id = itz_rd32(buf + 4);
    if (d->id == 0 || dict_entropy(d, buf + 8, len - 8, &used))
        return ITS_ZSTD_EDICT_BAD;
    size_t pos = 8 + used;

    if (len - pos < 12)
        return ITS_ZSTD_EDICT_BAD;
    *content = buf + pos + 12;
    *content_len = len - pos - 12;
    for (int k = 0; k < 3; k++) {
        d->entropy.rep[k] = itz_rd32(buf + pos + 4 * (size_t)k);
        if (d->entropy.rep[k] == 0 || d->entropy.rep[k] > *content_len)
            return ITS_ZSTD_EDICT_BAD;
    }
    d->has_entropy = 1;
    return 0;
}

int its_zstd_dict_new_kind(const void *buf_, size_t len, int kind, its_zstd_dict **out)
{
    const uint8_t *buf = buf_, *content = buf;
    size_t content_len = len;
    its_zstd_dict *d;
    int magic = 0;

    if (!out || (!buf && len) || kind < ITS_ZSTD_DICT_AUTO || kind > ITS_ZSTD_DICT_RAW)
        return ITS_ZSTD_EARG;
    *out = NULL;
    magic = len >= 8 && itz_rd32(buf) == ITS_ZSTD_DICT_MAGIC;
    if (kind == ITS_ZSTD_DICT_FORMATTED && !magic)
        return ITS_ZSTD_EDICT_BAD;
    d = calloc(1, sizeof(*d));
    if (!d)
        return ITS_ZSTD_ENOMEM;
    if (magic && kind != ITS_ZSTD_DICT_RAW && dict_parse(d, buf, len, &content, &content_len)) {
        free(d);
        return ITS_ZSTD_EDICT_BAD;
    }
    d->content = malloc(content_len ? content_len : 1);
    if (!d->content) {
        free(d);
        return ITS_ZSTD_ENOMEM;
    }
    if (content_len)
        memcpy(d->content, content, content_len);
    d->content_len = content_len;
    *out = d;
    return 0;
}

int its_zstd_dict_new(const void *buf, size_t len, its_zstd_dict **out)
{
    return its_zstd_dict_new_kind(buf, len, ITS_ZSTD_DICT_AUTO, out);
}

uint32_t its_zstd_dict_id(const its_zstd_dict *dict)
{
    return dict ? dict->id : 0;
}

void its_zstd_dict_free(its_zstd_dict *dict)
{
    if (!dict)
        return;
    free(dict->content);
    free(dict);
}

const char *its_zstd_error_name(int code)
{
    static const char *const names[] = {
        "ok", "truncated input", "bad magic", "reserved frame header bit", "window too large",
        "dictionary missing", "wrong dictionary", "bad dictionary", "output buffer too small",
        "bad block", "bad literals", "bad Huffman tree", "bad FSE table", "bad sequences",
        "offset before history", "content size mismatch", "checksum mismatch", "out of memory",
        "bad argument"};

    if (code > 0 || -code >= (int)(sizeof(names) / sizeof(names[0])))
        return "unknown error";
    return names[-code];
}
