/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_test_util.h
 * @brief  Encoder test helpers: data generated together with a valid parse (literals and matches
 *         into the frame's history and the dictionary), cut into 128 KiB format blocks, so the
 *         entropy stage can be tested before any match finder exists.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_ITS_ENC_TEST_UTIL_H
#define FOUNDRY_ITS_ENC_TEST_UTIL_H

#include <stdint.h>
#include <string.h>

#include "ingot/ingotts/its_enc_internal.h"

enum {
    SYN_TEXT = 0,   /* a-z and space, short matches at small offsets, a share of repeats */
    SYN_LONG = 1,   /* long matches at any offset, the dictionary's far end included */
    SYN_LITS = 2,   /* few matches; literals over all 256 values, skewed */
    SYN_DENSE = 3,  /* 3-byte matches and few literals: > 32,512 sequences per block */
    SYN_NOISE = 4,  /* random bytes with a few short matches: Raw blocks between compressed ones */
    SYN_FLAT = 5,   /* one literal length, match length and offset code per block: RLE tables */
    SYN_KINDS = 6
};

static inline uint64_t syn_rand(uint64_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

static inline uint8_t syn_literal(int kind, uint64_t *s)
{
    uint64_t r = syn_rand(s);

    if (kind == SYN_TEXT)
        return (uint8_t)(r % 7 == 0 ? ' ' : 'a' + (r >> 8) % ((r >> 20) % 26 + 1));
    if (kind == SYN_LITS)
        return (uint8_t)((r >> 8) % ((r >> 24) % 256 + 1));
    if (kind == SYN_NOISE)
        return (uint8_t)(r >> 13);
    return (uint8_t)((r >> 8) % 16);
}

/* One sequence's literal and match lengths for kind; *off from the recent offsets or fresh. */
static inline void syn_shape(int kind, uint64_t *s, const uint32_t *recent, size_t hist,
                             uint32_t *ll, uint32_t *ml, uint32_t *off)
{
    uint64_t r = syn_rand(s);

    switch (kind) {
    case SYN_TEXT:
        *ll = (uint32_t)(r % 12);
        *ml = 3 + (uint32_t)((r >> 8) % 28);
        *off = 1 + (uint32_t)((r >> 16) % (hist < 4096 ? hist : 4096));
        break;
    case SYN_LONG:
        *ll = (uint32_t)(r % 40 == 0 ? (r >> 8) % 2000 : (r >> 8) % 8);
        *ml = 3 + (uint32_t)(r % 9 == 0 ? (r >> 20) % 70000 : (r >> 20) % 300);
        *off = 1 + (uint32_t)((r >> 40) % hist);
        if (r % 5 == 0)
            *off = (uint32_t)hist;     /* the farthest byte: the dictionary's first */
        break;
    case SYN_LITS:
        *ll = 20 + (uint32_t)(r % 400);
        *ml = 3 + (uint32_t)((r >> 12) % 6);
        *off = 1 + (uint32_t)((r >> 24) % hist);
        break;
    case SYN_DENSE:
        *ll = r % 9 == 0 ? 1 : 0;
        *ml = 3;
        *off = 1 + (uint32_t)((r >> 8) % (hist < 300 ? hist : 300));
        break;
    case SYN_NOISE:
        *ll = 200 + (uint32_t)(r % 3000);
        *ml = 3;
        *off = 1 + (uint32_t)((r >> 16) % hist);
        break;
    default:                           /* offsets 29..60 cycle: Offset_Value 32..63, never a repeat */
        *ll = 5;
        *ml = 4;
        *off = 29 + (uint32_t)(r % 32);
        if (*off == recent[0] || *off == recent[1] || *off == recent[2])
            *off = 29 + (*off - 29 + 7) % 32;
        if (*off == recent[0] || *off == recent[1] || *off == recent[2])
            *off = 29 + (*off - 29 + 11) % 32;
        if (hist < 64)
            *off = (uint32_t)hist;
        return;
    }
    if (r % 4 == 1)                    /* reuse a recent offset: repeat codes */
        *off = recent[(r >> 3) % 3];
    if (r % 29 == 2 && recent[0] > 1) {
        *ll = 0;                       /* ll == 0 with rep0 - 1: the third repeat code */
        *off = recent[0] - 1;
    }
    if (*off > hist)
        *off = (uint32_t)hist;
}

/**
 * Fill buf[0..n) and its parse: seq (capacity n / 3 + n / 131072 + 1) and blocks (capacity
 * n / 131072 + 1), one format block per 128 KiB.  dict[0..dlen) is the history before buf.
 * kind -1 varies the kind per block.  Returns the number of blocks (0 when n is 0).
 */
static inline size_t syn_parse(uint8_t *buf, size_t n, uint64_t seed, int kind, const uint8_t *dict,
                               size_t dlen, its_seq *seq, itse_parse_block *blocks)
{
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 7;
    uint32_t recent[3] = {1, 4, 8};
    size_t pos = 0, nb = 0, ns = 0;

    while (pos < n) {
        size_t end = n - pos < ITS_FORMAT_BLOCK ? n : pos + ITS_FORMAT_BLOCK;
        int k = kind >= 0 ? kind : (int)(syn_rand(&s) % SYN_KINDS);

        blocks[nb].len = end - pos;
        blocks[nb].seq = seq + ns;
        blocks[nb].nseq = 0;
        while (pos < end) {
            uint32_t ll, ml, off;

            syn_shape(k, &s, recent, pos + dlen ? pos + dlen : 1, &ll, &ml, &off);
            if (ll == 0 && pos + dlen == 0)
                ll = 1;                /* nothing to copy from yet */
            if (ll > end - pos)
                ll = (uint32_t)(end - pos);
            for (uint32_t i = 0; i < ll; i++)
                buf[pos++] = syn_literal(k, &s);
            if (end - pos < 3) {       /* too short for a match: trailing literals */
                while (pos < end)
                    buf[pos++] = syn_literal(k, &s);
                break;
            }
            if (ml > end - pos)
                ml = (uint32_t)(end - pos);
            if (off > pos + dlen)
                off = (uint32_t)(pos + dlen);
            for (uint32_t i = 0; i < ml; i++, pos++)   /* byte by byte: overlap repeats */
                buf[pos] = pos >= off ? buf[pos - off] : dict[dlen - (off - pos)];
            seq[ns].lit_len = ll;
            seq[ns].match_len = ml;
            seq[ns].offset = off;
            ns++;
            blocks[nb].nseq++;
            if (off != recent[0]) {
                recent[2] = recent[1];
                recent[1] = recent[0];
                recent[0] = off;
            }
        }
        nb++;
    }
    return nb;
}

/**
 * A block that only a dictionary of dlen (> 300) random bytes can compress: [0, 300) the
 * dictionary's last 100 bytes three times (a match off the content's end into the frame), [300,
 * 600) its first 300 (the farthest offset), then copies of 20-200 bytes from anywhere in it
 * between random runs of 1-40 bytes.  n >= 600.
 */
static inline void syn_dict_block(uint8_t *b, size_t n, const uint8_t *dict, size_t dlen,
                                  uint64_t seed)
{
    size_t i = 600;

    for (size_t k = 0; k < 300; k++)
        b[k] = dict[dlen - 100 + k % 100];
    memcpy(b + 300, dict, 300);
    while (i < n) {
        size_t run = 1 + syn_rand(&seed) % 40, copy = 20 + syn_rand(&seed) % 181;
        size_t at = syn_rand(&seed) % (dlen - copy);

        for (; run && i < n; run--)
            b[i++] = (uint8_t)(syn_rand(&seed) >> 7);
        for (size_t k = 0; k < copy && i < n; k++)
            b[i++] = dict[at + k];
    }
}

#endif /* FOUNDRY_ITS_ENC_TEST_UTIL_H */
