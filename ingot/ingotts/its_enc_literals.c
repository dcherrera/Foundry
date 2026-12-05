/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_literals.c
 * @brief  Literals section encoder (RFC 8878 §3.1.1.3.1): Raw, RLE, Compressed (a new Huffman
 *         table, its description FSE-coded or direct) or Treeless (the previous table), 1 or 4
 *         streams, all chosen by exact size.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_enc_internal.h"

#define DESC_MAX     128      /* a tree description fits in 1 + 127 bytes */
#define WEIGHT_SYMS  12       /* weights 0..11 */
#define LIT_FOUR_MIN 6        /* fewer literals cannot be split in 4 streams (the CLI refuses) */

/* Raw / RLE header bytes for n literals (Size_Format 00, 01, 11). */
static size_t plain_header_len(size_t n)
{
    return n < 32 ? 1 : n < 4096 ? 2 : 3;
}

static size_t plain_header(uint8_t *dst, unsigned type, size_t n)
{
    if (n < 32) {
        dst[0] = (uint8_t)(type | n << 3);
        return 1;
    }
    if (n < 4096) {
        dst[0] = (uint8_t)(type | 1u << 2 | (n & 15) << 4);
        dst[1] = (uint8_t)(n >> 4);
        return 2;
    }
    dst[0] = (uint8_t)(type | 3u << 2 | (n & 15) << 4);
    dst[1] = (uint8_t)(n >> 4);
    dst[2] = (uint8_t)(n >> 12);
    return 3;
}

/* Compressed / Treeless Size_Format for (regen, csize, streams): 0 single, 1-3 four. */
static unsigned huf_format(size_t regen, size_t csize, int four)
{
    size_t m = regen > csize ? regen : csize;

    if (!four)
        return 0;
    return m < 1024 ? 1 : m < 16384 ? 2 : 3;
}

/* Bytes of one stream holding src[0..n): the codes, the end marker, padding. */
static size_t stream_bytes(const itse_huf_enc *e, const uint8_t *src, size_t n)
{
    uint64_t bits = 1;

    for (size_t i = 0; i < n; i++)
        bits += e->bits[src[i]];
    return (size_t)((bits + 7) / 8);
}

/* Streams (with the jump table when four) for lit[0..n).  four: 0 or 1. */
static size_t streams_bytes(const itse_huf_enc *e, const uint8_t *lit, size_t n, int four)
{
    size_t seg = (n + 3) / 4;

    if (!four)
        return stream_bytes(e, lit, n);
    return 6 + stream_bytes(e, lit, seg) + stream_bytes(e, lit + seg, seg) +
           stream_bytes(e, lit + 2 * seg, seg) + stream_bytes(e, lit + 3 * seg, n - 3 * seg);
}

static size_t stream_write(const itse_huf_enc *e, const uint8_t *src, size_t n, uint8_t *dst,
                           size_t cap)
{
    itse_bitw w;

    itse_bitw_init(&w, dst, cap);
    for (size_t i = n; i-- > 0;)       /* read backward: the first literal comes out first */
        itse_bitw_add(&w, e->code[src[i]], e->bits[src[i]]);
    return itse_bitw_close(&w, dst);
}

static size_t streams_write(const itse_huf_enc *e, const uint8_t *lit, size_t n, int four,
                            uint8_t *dst, size_t cap)
{
    size_t seg = (n + 3) / 4, p = 6;

    if (!four)
        return stream_write(e, lit, n, dst, cap);
    if (cap < 6)
        return 0;
    for (int s = 0; s < 4; s++) {
        size_t cnt = s < 3 ? seg : n - 3 * seg;
        size_t b = stream_write(e, lit + (size_t)s * seg, cnt, dst + p, cap - p);

        if (!b)
            return 0;
        if (s < 3)
            its_put16(dst + 2 * s, (uint32_t)b);
        p += b;
    }
    return p;
}

/* FSE-coded weights w[0..nw) with accuracy log al: description, then two interleaved states
 * over one backward stream (§4.2.1.2).  Returns bytes (0 if it cannot be written in cap). */
static size_t weights_fse(const uint8_t *w, unsigned nw, unsigned al, uint8_t *dst, size_t cap)
{
    uint32_t counts[WEIGHT_SYMS] = {0}, x[2], low;
    unsigned nsym = 0, distinct = 0;
    int16_t norm[WEIGHT_SYMS];
    itz_fse_table t;
    itse_fse_enc e;
    itse_bitw b;

    for (unsigned i = 0; i < nw; i++)
        counts[w[i]]++;
    for (unsigned s = 0; s < WEIGHT_SYMS; s++)
        if (counts[s]) {
            nsym = s + 1;
            distinct++;
        }
    if (distinct < 2)               /* one value fills the table: the stream could not end */
        return 0;
    itse_fse_normalize(norm, counts, nsym, al);
    if (itz_fse_build(&t, norm, nsym, al))
        return 0;
    itse_fse_enc_build(&e, &t);
    size_t hdr = itse_fse_write_norm(dst, cap, norm, nsym, al);

    if (!hdr)
        return 0;
    /* The decoder stops when the update after w[nw - 2] reads past the start, so w[nw - 2]'s
       state starts at its cell with the most bits (>= 1 because distinct >= 2). */
    x[(nw - 1) & 1] = itse_fse_first(&e, w[nw - 1]);
    x[(nw - 2) & 1] = itse_fse_first(&e, w[nw - 2]);
    itse_bitw_init(&b, dst + hdr, cap - hdr);
    for (unsigned k = nw - 2; k-- > 0;) {
        unsigned nb = itse_fse_step(&e, &x[k & 1], w[k], &low);

        itse_bitw_add(&b, low, nb);
    }
    itse_bitw_add(&b, x[1], al);
    itse_bitw_add(&b, x[0], al);
    size_t body = itse_bitw_close(&b, dst + hdr);

    return body ? hdr + body : 0;
}

/* Tree description of weights w[0..nw) into dst (<= DESC_MAX): the smaller of FSE-coded (accuracy
 * log 5 or 6) and direct 4-bit weights (nw <= 128); ties to FSE, then to the smaller log. */
static size_t tree_description(const uint8_t *w, unsigned nw, uint8_t *dst)
{
    uint8_t tmp[DESC_MAX];
    size_t best = 0;

    for (unsigned al = 5; al <= 6; al++) {
        size_t n = weights_fse(w, nw, al, tmp + 1, DESC_MAX - 1);

        if (n && n <= 127 && (!best || n + 1 < best)) {
            tmp[0] = (uint8_t)n;
            memcpy(dst, tmp, n + 1);
            best = n + 1;
        }
    }
    if (nw <= 128 && (!best || 1 + (nw + 1) / 2 < best)) {
        dst[0] = (uint8_t)(127 + nw);
        memset(dst + 1, 0, (nw + 1) / 2);
        for (unsigned i = 0; i < nw; i++)
            dst[1 + i / 2] |= (uint8_t)((i & 1) ? w[i] : w[i] << 4);
        best = 1 + (nw + 1) / 2;
    }
    return best;
}

/* A new table for counts (>= 2 symbols): lengths, weights, decode table, description.  Returns
 * the description bytes, or 0 when no description can be written. */
static size_t new_table(const uint32_t *counts, itz_huf_table *t, uint8_t *desc)
{
    uint8_t bits[ITZ_HUF_SYMBOLS], w[ITZ_HUF_SYMBOLS + 1];
    unsigned maxbits = 0, last = 0;

    itse_huf_lengths(counts, ITZ_HUF_LOG_MAX, bits);
    for (unsigned s = 0; s < ITZ_HUF_SYMBOLS; s++)
        if (bits[s]) {
            last = s;
            if (bits[s] > maxbits)
                maxbits = bits[s];
        }
    for (unsigned s = 0; s <= last; s++)
        w[s] = bits[s] ? (uint8_t)(maxbits + 1 - bits[s]) : 0;
    size_t d = tree_description(w, last, desc);

    t->valid = 0;
    if (!d || itz_huf_build(t, w, last))
        return 0;
    return d;
}

/* Whole compressed section size for table e, choosing 1 or 4 streams; sets *four. */
static size_t huf_section_bytes(const itse_huf_enc *e, const uint8_t *lit, size_t n, size_t desc,
                                int *four)
{
    static const size_t hlen[4] = {3, 3, 4, 5};
    size_t one = 0, all4 = 0;

    if (n < 1024) {
        size_t cs = desc + streams_bytes(e, lit, n, 0);

        if (cs < 1024)
            one = hlen[0] + cs;
    }
    if (n >= LIT_FOUR_MIN) {
        size_t cs = desc + streams_bytes(e, lit, n, 1);

        all4 = hlen[huf_format(n, cs, 1)] + cs;
    }
    *four = !(one && (!all4 || one < all4));
    return *four ? all4 : one;
}

/* Every literal has a code in e. */
static int covers(const itse_huf_enc *e, const uint32_t *counts)
{
    for (unsigned s = 0; s < ITZ_HUF_SYMBOLS; s++)
        if (counts[s] && !e->bits[s])
            return 0;
    return 1;
}

static size_t write_huf(unsigned type, const itse_huf_enc *e, const uint8_t *desc, size_t dlen,
                        const uint8_t *lit, size_t n, int four, uint8_t *dst, size_t cap)
{
    static const unsigned hlen[4] = {3, 3, 4, 5}, sbits[4] = {10, 10, 14, 18};
    size_t cs = dlen + streams_bytes(e, lit, n, four);
    unsigned fmt = huf_format(n, cs, four), hl = hlen[fmt];
    uint64_t h = type | (uint64_t)fmt << 2 | (uint64_t)n << 4 | (uint64_t)cs << (4 + sbits[fmt]);

    if (cap < hl + cs)
        return 0;
    for (unsigned i = 0; i < hl; i++)
        dst[i] = (uint8_t)(h >> (8 * i));
    memcpy(dst + hl, desc, dlen);
    if (streams_write(e, lit, n, four, dst + hl + dlen, cs - dlen) != cs - dlen)
        return 0;
    return hl + cs;
}

size_t itse_literals(const uint8_t *lit, size_t n, const itz_huf_table *prev, itz_huf_table *fresh,
                     uint8_t *dst, size_t cap)
{
    uint32_t counts[ITZ_HUF_SYMBOLS] = {0};
    unsigned distinct = 0, type = 0;
    size_t best = plain_header_len(n) + n, dlen = 0;
    uint8_t desc[DESC_MAX];
    itse_huf_enc fresh_enc, prev_enc;
    int four_new = 0, four_prev = 0;

    fresh->valid = 0;
    for (size_t i = 0; i < n; i++)
        counts[lit[i]]++;
    for (unsigned s = 0; s < ITZ_HUF_SYMBOLS; s++)
        distinct += counts[s] != 0;
    if (distinct == 1 && plain_header_len(n) + 1 < best) {
        best = plain_header_len(n) + 1;
        type = 1;
    }
    if (distinct >= 2 && (dlen = new_table(counts, fresh, desc))) {
        itse_huf_enc_build(&fresh_enc, fresh);
        size_t b = huf_section_bytes(&fresh_enc, lit, n, dlen, &four_new);

        if (b && b < best) {
            best = b;
            type = 2;
        }
    }
    if (prev->valid && n > 0) {
        itse_huf_enc_build(&prev_enc, prev);
        if (covers(&prev_enc, counts)) {
            size_t b = huf_section_bytes(&prev_enc, lit, n, 0, &four_prev);

            if (b && b < best) {
                best = b;
                type = 3;
            }
        }
    }
    if (type != 2)
        fresh->valid = 0;
    if (best > cap)
        return 0;
    if (type == 2)
        return write_huf(2, &fresh_enc, desc, dlen, lit, n, four_new, dst, cap);
    if (type == 3)
        return write_huf(3, &prev_enc, desc, 0, lit, n, four_prev, dst, cap);
    size_t h = plain_header(dst, type, n);

    if (type == 1) {
        dst[h] = lit[0];
        return h + 1;
    }
    memcpy(dst + h, lit, n);
    return h + n;
}
