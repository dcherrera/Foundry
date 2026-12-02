/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_zstd_entropy.c
 * @brief  FSE table descriptions and decode tables (RFC 8878 §4.1), Huffman tree descriptions
 *         and decode tables (§4.2.1).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_zstd_internal.h"

/* Next n (<= 25) bits of a forward, least-significant-first stream; zeros past the end. */
static uint32_t fwd_peek(const uint8_t *src, size_t len, uint64_t bitpos, unsigned n)
{
    uint64_t w = 0;
    size_t byte = (size_t)(bitpos >> 3);

    for (unsigned i = 0; i < 4; i++)
        if (byte + i < len)
            w |= (uint64_t)src[byte + i] << (8 * i);
    return (uint32_t)(w >> (bitpos & 7)) & ((1u << n) - 1);
}

/* Zero-probability repeat flags (§4.1.1): 2-bit counts of extra zeros, 3 = keep reading. */
static int read_zero_repeats(const uint8_t *src, size_t len, uint64_t *bitpos, int16_t *norm,
                             unsigned *sym, unsigned max_symbols)
{
    for (;;) {
        uint32_t rep = fwd_peek(src, len, *bitpos, 2);

        *bitpos += 2;
        if (*bitpos > (uint64_t)len * 8)
            return ITS_ZSTD_EFSE;
        for (uint32_t i = 0; i < rep; i++) {
            if (*sym >= max_symbols)
                return ITS_ZSTD_EFSE;
            norm[(*sym)++] = 0;
        }
        if (rep != 3)
            return 0;
    }
}

int itz_fse_read_norm(const uint8_t *src, size_t len, unsigned max_log, unsigned max_symbols,
                      int16_t *norm, unsigned *nsym, unsigned *log)
{
    if (len < 1)
        return ITS_ZSTD_EFSE;
    unsigned al = (src[0] & 15u) + 5u;
    uint64_t bitpos = 4;
    int32_t remaining = (1 << al) + 1, threshold = 1 << al;
    unsigned nbits = al + 1, sym = 0;

    if (al > max_log)
        return ITS_ZSTD_EFSE;
    while (remaining > 1) {
        if (sym >= max_symbols)
            return ITS_ZSTD_EFSE;
        uint32_t v = fwd_peek(src, len, bitpos, nbits);
        int32_t max = 2 * threshold - 1 - remaining, count;

        if ((int32_t)(v & (uint32_t)(threshold - 1)) < max) {
            count = (int32_t)(v & (uint32_t)(threshold - 1));
            bitpos += nbits - 1;
        } else {
            count = (int32_t)(v & (uint32_t)(2 * threshold - 1));
            if (count >= threshold)
                count -= max;
            bitpos += nbits;
        }
        count--;                                   /* stored value is probability + 1 */
        remaining -= count < 0 ? -count : count;
        norm[sym++] = (int16_t)count;
        if (count == 0 && read_zero_repeats(src, len, &bitpos, norm, &sym, max_symbols))
            return ITS_ZSTD_EFSE;
        if (remaining <= 1)
            break;
        while (remaining < threshold) {
            nbits--;
            threshold >>= 1;
        }
    }
    if (remaining != 1 || bitpos > (uint64_t)len * 8)
        return ITS_ZSTD_EFSE;
    *nsym = sym;
    *log = al;
    return (int)((bitpos + 7) >> 3);
}

int itz_fse_build(itz_fse_table *t, const int16_t *norm, unsigned nsym, unsigned log)
{
    uint32_t size = 1u << log, high = size - 1, pos = 0;
    uint32_t step = (size >> 1) + (size >> 3) + 3, mask = size - 1;
    uint16_t next[ITZ_FSE_SYMBOLS];

    t->valid = 0;
    if (log > ITZ_LL_LOG_MAX || nsym > ITZ_FSE_SYMBOLS)
        return ITS_ZSTD_EFSE;
    for (unsigned s = 0; s < nsym; s++) {
        if (norm[s] == -1) {
            if (high == 0)
                return ITS_ZSTD_EFSE;
            t->e[high--].symbol = (uint8_t)s;
            next[s] = 1;
        } else {
            next[s] = (uint16_t)norm[s];
        }
    }
    for (unsigned s = 0; s < nsym; s++)
        for (int i = 0; i < norm[s]; i++) {
            t->e[pos].symbol = (uint8_t)s;
            do
                pos = (pos + step) & mask;
            while (pos > high);
        }
    if (pos != 0)                                  /* counts did not fill the table */
        return ITS_ZSTD_EFSE;
    for (uint32_t u = 0; u < size; u++) {
        uint8_t s = t->e[u].symbol;
        uint32_t ns = next[s]++;
        unsigned bits = log - itz_highbit32(ns);

        t->e[u].bits = (uint8_t)bits;
        t->e[u].base = (uint16_t)((ns << bits) - size);
    }
    t->log = log;
    t->valid = 1;
    return 0;
}

void itz_fse_build_rle(itz_fse_table *t, uint8_t symbol)
{
    t->e[0].symbol = symbol;
    t->e[0].bits = 0;
    t->e[0].base = 0;
    t->log = 0;
    t->valid = 1;
}

int itz_seq_table_read(itz_fse_table *t, const uint8_t *src, size_t len, unsigned max_log,
                       unsigned max_symbols, int16_t *norm)
{
    unsigned nsym, log;
    int n = itz_fse_read_norm(src, len, max_log, max_symbols, norm, &nsym, &log);

    if (n < 0)
        return n;
    if (itz_fse_build(t, norm, nsym, log))
        return ITS_ZSTD_EFSE;
    return n;
}

/* FSE-coded Huffman weights: two interleaved states over one backward stream (§4.2.1.2). */
static int huf_fse_weights(const uint8_t *src, size_t len, uint8_t *w, unsigned *nw,
                           int16_t *norm)
{
    itz_fse_table t;
    itz_bitr b;
    unsigned nsym, log, n = 0;
    int hdr = itz_fse_read_norm(src, len, 6, 12, norm, &nsym, &log);

    if (hdr < 0 || itz_fse_build(&t, norm, nsym, log) || itz_bitr_init(&b, src + hdr, len - (size_t)hdr))
        return ITS_ZSTD_EHUFFMAN;
    uint32_t s1 = (uint32_t)itz_bitr_read(&b, log), s2 = (uint32_t)itz_bitr_read(&b, log);

    for (;;) {
        if (n + 2 > 255)
            return ITS_ZSTD_EHUFFMAN;
        itz_bitr_reload(&b);
        w[n++] = t.e[s1].symbol;
        s1 = t.e[s1].base + (uint32_t)itz_bitr_read(&b, t.e[s1].bits);
        if (b.left < 0) {
            w[n++] = t.e[s2].symbol;
            break;
        }
        w[n++] = t.e[s2].symbol;
        s2 = t.e[s2].base + (uint32_t)itz_bitr_read(&b, t.e[s2].bits);
        if (b.left < 0) {
            w[n++] = t.e[s1].symbol;
            break;
        }
    }
    *nw = n;
    return 0;
}

/* Weights -> table: last weight implied, codes laid out by ascending weight then symbol. */
static int huf_build(itz_huf_table *t, uint8_t *w, unsigned nw)
{
    uint32_t sum = 0, pos = 0;

    for (unsigned i = 0; i < nw; i++) {
        if (w[i] > ITZ_HUF_LOG_MAX)
            return ITS_ZSTD_EHUFFMAN;
        if (w[i])
            sum += 1u << (w[i] - 1);
    }
    if (sum == 0 || nw >= ITZ_HUF_SYMBOLS)
        return ITS_ZSTD_EHUFFMAN;
    unsigned log = itz_highbit32(sum) + 1;
    uint32_t rest = (1u << log) - sum;

    if (log > ITZ_HUF_LOG_MAX || (rest & (rest - 1)))
        return ITS_ZSTD_EHUFFMAN;
    w[nw++] = (uint8_t)(itz_highbit32(rest) + 1);
    for (unsigned weight = 1; weight <= log; weight++)
        for (unsigned s = 0; s < nw; s++) {
            if (w[s] != weight)
                continue;
            uint32_t count = 1u << (weight - 1);

            for (uint32_t k = 0; k < count; k++) {
                t->e[pos + k].symbol = (uint8_t)s;
                t->e[pos + k].bits = (uint8_t)(log + 1 - weight);
            }
            pos += count;
        }
    t->log = log;
    t->valid = 1;
    return 0;
}

int itz_huf_read(itz_huf_table *t, const uint8_t *src, size_t len, int16_t *scratch_norm)
{
    uint8_t w[ITZ_HUF_SYMBOLS];
    unsigned nw;
    size_t used;

    t->valid = 0;
    if (len < 1)
        return ITS_ZSTD_EHUFFMAN;
    if (src[0] >= 128) {
        nw = src[0] - 127u;
        used = 1 + (nw + 1) / 2;
        if (used > len)
            return ITS_ZSTD_EHUFFMAN;
        for (unsigned i = 0; i < nw; i++)
            w[i] = (i & 1) ? src[1 + i / 2] & 15 : src[1 + i / 2] >> 4;
    } else {
        used = 1 + (size_t)src[0];
        if (src[0] == 0 || used > len || huf_fse_weights(src + 1, src[0], w, &nw, scratch_norm))
            return ITS_ZSTD_EHUFFMAN;
    }
    if (huf_build(t, w, nw))
        return ITS_ZSTD_EHUFFMAN;
    return (int)used;
}
