/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_dict.c
 * @brief  Encoder index over a dictionary's content: its suffix array with the start of every
 *         2-byte bucket, built once per dictionary and shared read-only by every encoder context;
 *         and the search for the dictionary matches at a frame position.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
/*
 * Search: a binary search inside the bucket of the position's first two bytes finds where its
 * suffix would sort among the content's suffixes (comparison resumes past the common prefix of
 * both bounds); the longest dictionary matches are its neighbours in that order.  Up to `scan`
 * neighbours each side are measured in full (a match running off the content's end continues into
 * the frame, as the decoder copies it).  For every length the nearest content position (smallest
 * offset) among the measured ones is kept.  Memory (spec §17.10, D1): 4 x content + 256 KiB; with
 * the content copy, under 5 x D + 4 MiB.  Building it takes transient bookkeeping (its_enc_sais.c).
 */
#include "ingot/ingotts/its_enc_internal.h"

#include <stdlib.h>

#define BUCKETS 65536u

itse_dindex *itse_dindex_new(const uint8_t *content, size_t len)
{
    itse_dindex *x = calloc(1, sizeof(*x));

    if (!x)
        return NULL;
    x->content = content;
    x->len = len;
    x->sa = malloc((len ? len : 1) * sizeof(*x->sa));
    x->bucket = calloc(BUCKETS + 1, sizeof(*x->bucket));
    if (!x->sa || !x->bucket || itse_suffix_array(content, x->sa, (uint32_t)len) != 0) {
        itse_dindex_free(x);
        return NULL;
    }
    /* bucket b: suffixes whose first two bytes are b (a one-byte suffix c sorts first in c << 8) */
    for (size_t i = 0; i < len; i++) {
        size_t p = x->sa[i];

        x->bucket[((uint32_t)content[p] << 8 | (p + 1 < len ? content[p + 1] : 0)) + 1]++;
    }
    for (uint32_t b = 0; b < BUCKETS; b++)
        x->bucket[b + 1] += x->bucket[b];
    return x;
}

void itse_dindex_free(itse_dindex *x)
{
    if (!x)
        return;
    free(x->sa);
    free(x->bucket);
    free(x);
}

size_t itse_dindex_bytes(const itse_dindex *x)
{
    return x ? (x->len ? x->len : 1) * sizeof(*x->sa) + (BUCKETS + 1) * sizeof(*x->bucket) : 0;
}

/* Where key[0..n) sorts against the suffix at dp, comparing from byte `from` (known equal):
 * *lcp gets the common length.  @return < 0 if key sorts first (or is a prefix of it), else > 0 */
static int compare(const itse_dindex *x, const uint8_t *key, size_t n, size_t dp, size_t from,
                   size_t *lcp)
{
    size_t rest = x->len - dp, lim = n < rest ? n : rest;
    size_t k = 0;

    if (from > lim)                    /* a one-byte suffix in its 2-byte bucket */
        from = lim;
    k = from + itse_common(key + from, x->content + dp + from, lim - from);

    *lcp = k;
    if (k == n)
        return -1;
    if (k == rest)
        return 1;
    return key[k] < x->content[dp + k] ? -1 : 1;
}

size_t itse_dict_matches(const itse_dindex *x, const uint8_t *src, size_t pos, size_t room,
                         uint32_t best, unsigned scan, itse_match *out, size_t cap)
{
    const uint8_t *key = src + pos;
    size_t n = room < ITSE_DICT_KEY ? room : ITSE_DICT_KEY, k = 0, m = 0;
    uint32_t len_at[2 * ITSE_DICT_SCAN_MAX];
    size_t dp_at[2 * ITSE_DICT_SCAN_MAX];

    if (room < 2 || x->len < 2 || best >= room)
        return 0;
    uint32_t b = (uint32_t)key[0] << 8 | key[1];
    size_t first = x->bucket[b], end = x->bucket[b + 1], lo = first, hi = end, llo = 2, lhi = 2;

    while (lo < hi) {                  /* the first suffix of the bucket that key sorts before */
        size_t mid = lo + (hi - lo) / 2, l = 0;

        if (compare(x, key, n, x->sa[mid], llo < lhi ? llo : lhi, &l) < 0) {
            hi = mid;
            lhi = l;
        } else {
            lo = mid + 1;
            llo = l;
        }
    }
    if (scan > ITSE_DICT_SCAN_MAX)
        scan = ITSE_DICT_SCAN_MAX;
    for (size_t i = lo; i > first && lo - i < scan; i--)
        dp_at[m++] = x->sa[i - 1];
    for (size_t i = lo; i < end && i - lo < scan; i++)
        dp_at[m++] = x->sa[i];
    for (size_t i = 0; i < m; i++)
        len_at[i] = (uint32_t)itse_dict_common(src, pos, x, dp_at[i], room);
    for (;;) {                         /* by increasing length > best, each with its nearest dp */
        uint32_t top = 0;
        size_t near = 0;

        for (size_t i = 0; i < m; i++)
            if (len_at[i] > best && (top == 0 || len_at[i] < top))
                top = len_at[i];
        if (top == 0 || k == cap)
            break;
        for (size_t i = 0; i < m; i++)
            if (len_at[i] >= top && dp_at[i] >= near)
                near = dp_at[i];
        out[k++] = (itse_match){top, (uint32_t)(pos + x->len - near)};
        best = top;
    }
    return k;
}
