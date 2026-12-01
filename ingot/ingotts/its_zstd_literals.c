/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_zstd_literals.c
 * @brief  Literals section (RFC 8878 §3.1.1.3.1): raw, RLE, Huffman-compressed and treeless
 *         literals; 1 or 4 Huffman streams.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_zstd_internal.h"

/* Symbols per reload: 57 readable bits / 11-bit codes. */
#define HUF_PER_RELOAD 5

static inline uint8_t huf_symbol(const itz_huf_table *t, itz_bitr *b)
{
    const itz_huf_entry *e = &t->e[itz_bitr_peek(b, t->log)];

    itz_bitr_skip(b, e->bits);
    return e->symbol;
}

/* As huf_symbol, for a reader known to have fewer than 64 - log bits consumed. */
static inline uint8_t huf_symbol_fast(const itz_huf_table *t, itz_bitr *b)
{
    const itz_huf_entry *e = &t->e[(uint32_t)((b->container << b->consumed) >> (64 - t->log))];

    b->consumed += e->bits;
    b->left -= e->bits;
    return e->symbol;
}

/* One stream of exactly n symbols; the stream must be consumed exactly. */
static int huf_stream(const itz_huf_table *t, const uint8_t *src, size_t len, uint8_t *dst,
                      size_t n)
{
    itz_bitr b;
    size_t i = 0;

    if (itz_bitr_init(&b, src, len))
        return ITS_ZSTD_ELITERALS;
    while (i + HUF_PER_RELOAD <= n) {
        itz_bitr_reload(&b);
        for (int k = 0; k < HUF_PER_RELOAD; k++)
            dst[i++] = huf_symbol(t, &b);
    }
    itz_bitr_reload(&b);
    while (i < n)
        dst[i++] = huf_symbol(t, &b);
    return b.left == 0 ? 0 : ITS_ZSTD_ELITERALS;
}

/* Four streams (§3.1.1.3.1.6): jump table of three u16 sizes, then the streams; each of the
 * first three regenerates ceil(regen / 4) bytes, the fourth the rest.  Decoded interleaved. */
static int huf_four_streams(const itz_huf_table *t, const uint8_t *src, size_t len, uint8_t *dst,
                            size_t regen)
{
    itz_bitr b[4];
    size_t seg = (regen + 3) / 4, size[4], count[4], i = 0;
    const uint8_t *p = src + 6;

    if (len < 6 || 3 * seg > regen)
        return ITS_ZSTD_ELITERALS;
    size[0] = itz_rd16(src);
    size[1] = itz_rd16(src + 2);
    size[2] = itz_rd16(src + 4);
    if (size[0] + size[1] + size[2] > len - 6)
        return ITS_ZSTD_ELITERALS;
    size[3] = len - 6 - size[0] - size[1] - size[2];
    count[0] = count[1] = count[2] = seg;
    count[3] = regen - 3 * seg;
    for (int s = 0; s < 4; s++) {
        if (itz_bitr_init(&b[s], p, size[s]))
            return ITS_ZSTD_ELITERALS;
        p += size[s];
    }
    /* Fast loop: while every stream has 8 bytes behind it, a reload leaves <= 7 bits consumed,
     * so 5 codes of <= 11 bits stay inside the container and peeks need no range check. */
    while (i + HUF_PER_RELOAD <= count[3] && b[0].ptr - b[0].start >= 8 && b[1].ptr - b[1].start >= 8 &&
           b[2].ptr - b[2].start >= 8 && b[3].ptr - b[3].start >= 8) {
        for (int s = 0; s < 4; s++)
            itz_bitr_reload(&b[s]);
        for (int k = 0; k < HUF_PER_RELOAD; k++, i++) {
            dst[i] = huf_symbol_fast(t, &b[0]);
            dst[seg + i] = huf_symbol_fast(t, &b[1]);
            dst[2 * seg + i] = huf_symbol_fast(t, &b[2]);
            dst[3 * seg + i] = huf_symbol_fast(t, &b[3]);
        }
    }
    while (i + HUF_PER_RELOAD <= count[3]) {
        for (int s = 0; s < 4; s++)
            itz_bitr_reload(&b[s]);
        for (int k = 0; k < HUF_PER_RELOAD; k++, i++) {
            dst[i] = huf_symbol(t, &b[0]);
            dst[seg + i] = huf_symbol(t, &b[1]);
            dst[2 * seg + i] = huf_symbol(t, &b[2]);
            dst[3 * seg + i] = huf_symbol(t, &b[3]);
        }
    }
    for (int s = 0; s < 4; s++) {
        uint8_t *d = dst + (size_t)s * seg;

        for (size_t j = i; j < count[s]; j++) {
            if ((j - i) % HUF_PER_RELOAD == 0)
                itz_bitr_reload(&b[s]);
            d[j] = huf_symbol(t, &b[s]);
        }
        if (b[s].left != 0)
            return ITS_ZSTD_ELITERALS;
    }
    return 0;
}

/* Raw or RLE literals: 1-3 byte header with a 5, 12 or 20-bit size. */
static int literals_plain(its_zstd_ctx *ctx, const uint8_t *src, size_t len, size_t block_max)
{
    unsigned type = src[0] & 3u, format = (src[0] >> 2) & 3u;
    size_t hl, regen;

    if (format == 0 || format == 2) {
        hl = 1;
        regen = src[0] >> 3;
    } else if (format == 1) {
        if (len < 2)
            return ITS_ZSTD_ELITERALS;
        hl = 2;
        regen = (src[0] >> 4) + ((size_t)src[1] << 4);
    } else {
        if (len < 3)
            return ITS_ZSTD_ELITERALS;
        hl = 3;
        regen = (src[0] >> 4) + ((size_t)src[1] << 4) + ((size_t)src[2] << 12);
    }
    if (regen > block_max)
        return ITS_ZSTD_ELITERALS;
    ctx->lit_len = regen;
    if (type == 0) {
        if (hl + regen > len)
            return ITS_ZSTD_ELITERALS;
        memcpy(ctx->lit, src + hl, regen);    /* the copy keeps ITZ_LIT_SLACK readable after */
        ctx->lit_ptr = ctx->lit;
        return (int)(hl + regen);
    }
    if (hl + 1 > len)
        return ITS_ZSTD_ELITERALS;
    memset(ctx->lit, src[hl], regen);
    ctx->lit_ptr = ctx->lit;
    return (int)(hl + 1);
}

int itz_literals(its_zstd_ctx *ctx, const uint8_t *src, size_t len, size_t block_max)
{
    static const unsigned header_len[4] = {3, 3, 4, 5}, size_bits[4] = {10, 10, 14, 18};

    if (len < 1)
        return ITS_ZSTD_ELITERALS;
    unsigned type = src[0] & 3u, format = (src[0] >> 2) & 3u;

    if (type < 2)
        return literals_plain(ctx, src, len, block_max);
    size_t hl = header_len[format];
    uint64_t h = 0, mask = (1u << size_bits[format]) - 1;

    if (len < hl)
        return ITS_ZSTD_ELITERALS;
    for (size_t i = 0; i < hl; i++)
        h |= (uint64_t)src[i] << (8 * i);
    size_t regen = (size_t)((h >> 4) & mask), csize = (size_t)((h >> (4 + size_bits[format])) & mask);

    if (regen > block_max || csize > len - hl)
        return ITS_ZSTD_ELITERALS;
    const uint8_t *p = src + hl;
    size_t avail = csize;

    if (type == 2) {
        int n = itz_huf_read(&ctx->ent.huf, p, avail, ctx->norm);

        if (n < 0)
            return n;
        p += n;
        avail -= (size_t)n;
    } else if (!ctx->ent.huf.valid) {
        return ITS_ZSTD_ELITERALS;               /* treeless with no previous table */
    }
    int r = format == 0 ? huf_stream(&ctx->ent.huf, p, avail, ctx->lit, regen)
                        : huf_four_streams(&ctx->ent.huf, p, avail, ctx->lit, regen);

    if (r)
        return r;
    ctx->lit_ptr = ctx->lit;
    ctx->lit_len = regen;
    return (int)(hl + csize);
}
