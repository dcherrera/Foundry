/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_sais.c
 * @brief  Suffix array by induced sorting (SA-IS; Nong, Zhang and Chan 2009), for the dictionary
 *         index: linear time, deterministic, 4 bytes per input byte plus transient bookkeeping.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
/*
 * Suffixes compare byte-wise; one that is a prefix of another sorts first (a virtual smallest
 * sentinel follows the text).  Types: S if a suffix is smaller than the next one, L otherwise; an
 * LMS position is an S position after an L one.  The LMS substrings are sorted by one induced
 * pass, named, and if two share a name the reduced string of names is sorted recursively; the
 * sorted LMS suffixes then induce the order of all suffixes.  Transient memory: a type bit per
 * position and a bucket counter per symbol at each level (the recursion's alphabet is at most
 * half the length of its input).
 */
#include "ingot/ingotts/its_enc_internal.h"

#include <stdlib.h>

#define EMPTY UINT32_MAX

/* Symbol i of a byte (cs 1) or 32-bit (cs 4) string. */
static inline uint32_t chr(const void *t, int cs, uint32_t i)
{
    return cs == 1 ? ((const uint8_t *)t)[i] : ((const uint32_t *)t)[i];
}

static inline int is_s(const uint8_t *ty, uint32_t i)
{
    return ty[i >> 3] >> (i & 7) & 1;
}

static inline int is_lms(const uint8_t *ty, uint32_t i)
{
    return i > 0 && is_s(ty, i) && !is_s(ty, i - 1);
}

/* Bucket starts (end 0) or ends (end 1) of every symbol < k. */
static void bucket_bounds(const void *t, int cs, uint32_t n, uint32_t k, uint32_t *bkt, int end)
{
    uint32_t sum = 0;

    memset(bkt, 0, (size_t)k * sizeof(*bkt));
    for (uint32_t i = 0; i < n; i++)
        bkt[chr(t, cs, i)]++;
    for (uint32_t c = 0; c < k; c++) {
        sum += bkt[c];
        bkt[c] = end ? sum : sum - bkt[c];
    }
}

/* From sorted LMS entries in sa: L suffixes left to right at bucket starts (n - 1 first, the
 * sentinel's predecessor), then S suffixes right to left at bucket ends. */
static void induce(const void *t, int cs, const uint8_t *ty, uint32_t *sa, uint32_t n, uint32_t k,
                   uint32_t *bkt)
{
    bucket_bounds(t, cs, n, k, bkt, 0);
    sa[bkt[chr(t, cs, n - 1)]++] = n - 1;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = sa[i];

        if (j != EMPTY && j > 0 && !is_s(ty, j - 1))
            sa[bkt[chr(t, cs, j - 1)]++] = j - 1;
    }
    bucket_bounds(t, cs, n, k, bkt, 1);
    for (uint32_t i = n; i-- > 0;) {
        uint32_t j = sa[i];

        if (j != EMPTY && j > 0 && is_s(ty, j - 1))
            sa[--bkt[chr(t, cs, j - 1)]] = j - 1;
    }
}

/* Whether the LMS substrings at a and b (both LMS) are equal: same symbols and types up to and
 * including the next LMS position; one running into the end equals nothing.  With types equal at
 * d - 1 and d, a + d is LMS exactly when b + d is. */
static int lms_equal(const void *t, int cs, const uint8_t *ty, uint32_t n, uint32_t a, uint32_t b)
{
    for (uint32_t d = 0;; d++) {
        if (a + d == n || b + d == n)
            return 0;
        if (chr(t, cs, a + d) != chr(t, cs, b + d) || is_s(ty, a + d) != is_s(ty, b + d))
            return 0;
        if (d > 0 && is_lms(ty, a + d))
            return 1;
    }
}

/* Name the sorted LMS substrings in sa[0..n1) and gather the names in text order into
 * sa[n - n1..n).  @return the number of names */
static uint32_t name_lms(const void *t, int cs, const uint8_t *ty, uint32_t *sa, uint32_t n,
                         uint32_t n1)
{
    uint32_t name = 0, prev = EMPTY;

    for (uint32_t i = n1; i < n; i++)
        sa[i] = EMPTY;
    for (uint32_t i = 0; i < n1; i++) {
        uint32_t pos = sa[i];

        if (prev == EMPTY || !lms_equal(t, cs, ty, n, prev, pos)) {
            name++;
            prev = pos;
        }
        sa[n1 + pos / 2] = name - 1;          /* LMS positions are at least 2 apart */
    }
    for (uint32_t i = n, j = n; i-- > n1;)
        if (sa[i] != EMPTY)
            sa[--j] = sa[i];
    return name;
}

static int sais(const void *t, int cs, uint32_t *sa, uint32_t n, uint32_t k)
{
    uint8_t *ty = NULL;
    uint32_t *bkt = NULL, n1 = 0;
    int rc = 0;

    if (n == 1) {
        sa[0] = 0;
        return 0;
    }
    ty = calloc((size_t)n / 8 + 1, 1);
    bkt = malloc((size_t)k * sizeof(*bkt));
    if (!ty || !bkt) {
        rc = ITS_ENOMEM;
        goto out;
    }
    for (uint32_t i = n - 1; i-- > 0;)       /* position n - 1 is L (the sentinel is smaller) */
        if (chr(t, cs, i) < chr(t, cs, i + 1) ||
            (chr(t, cs, i) == chr(t, cs, i + 1) && is_s(ty, i + 1)))
            ty[i >> 3] |= (uint8_t)(1u << (i & 7));
    bucket_bounds(t, cs, n, k, bkt, 1);
    for (uint32_t i = 0; i < n; i++)
        sa[i] = EMPTY;
    for (uint32_t i = 1; i < n; i++)
        if (is_lms(ty, i))
            sa[--bkt[chr(t, cs, i)]] = i;
    induce(t, cs, ty, sa, n, k, bkt);
    for (uint32_t i = 0; i < n; i++)
        if (is_lms(ty, sa[i]))
            sa[n1++] = sa[i];
    uint32_t names = name_lms(t, cs, ty, sa, n, n1), *s1 = sa + n - n1;

    if (names < n1) {
        rc = sais(s1, 4, sa, n1, names);      /* sa[0..n1) and s1 do not overlap: n1 <= n / 2 */
        if (rc)
            goto out;
    } else {
        for (uint32_t i = 0; i < n1; i++)
            sa[s1[i]] = i;
    }
    for (uint32_t i = 1, j = 0; i < n; i++)  /* LMS positions in text order */
        if (is_lms(ty, i))
            s1[j++] = i;
    for (uint32_t i = 0; i < n1; i++)
        sa[i] = s1[sa[i]];
    for (uint32_t i = n1; i < n; i++)
        sa[i] = EMPTY;
    bucket_bounds(t, cs, n, k, bkt, 1);
    for (uint32_t i = n1; i-- > 0;) {
        uint32_t j = sa[i];

        sa[i] = EMPTY;
        sa[--bkt[chr(t, cs, j)]] = j;
    }
    induce(t, cs, ty, sa, n, k, bkt);
out:
    free(ty);
    free(bkt);
    return rc;
}

int itse_suffix_array(const uint8_t *t, uint32_t *sa, uint32_t n)
{
    return n ? sais(t, 1, sa, n, 256) : 0;
}
