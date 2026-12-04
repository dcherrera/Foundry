/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_fast.c
 * @brief  Level 1 (fast) match finder: a hash table of 5-byte prefixes with depth-4 chains over the
 *         frame's history, rep0 tried first at the next position, and a one-step lazy parse.
 *
 * @status Active
 * @issues None
 * @todo   Dictionary search through a prepared index (E4).
 */
/*
 * Positions are stored as base + offset in the frame, base moving past the previous frame's
 * positions at each frame: an entry below the current base is stale and skipped, which gives the
 * same result as clearing the tables every frame without paying for it on small blocks.  The
 * tables are cleared only when base would overflow.
 *
 * Lazy rule (integers only): a match's gain is 4 x length - log2(offset); one literal is worth 4.
 * The match at the next position replaces the current one when its gain exceeds the current
 * gain + 4.  Matches shorter than 5 come only from rep0 (4 bytes checked).
 */
#include "ingot/ingotts/its_enc_internal.h"

#include <stdlib.h>

#define FAST_DEPTH   4
#define FAST_MIN     5
#define FAST_REP_MIN 4
#define FAST_PRIME   0xCF1BBCDCB7A56463ull
#define FAST_SKIP    8          /* literal run length (log2) after which the step grows */

itse_fast *itse_fast_new(size_t block_max)
{
    itse_fast *f = calloc(1, sizeof(*f));

    if (!f)
        return NULL;
    f->hash_log = block_max <= (1u << 20) ? 17 : 18;
    f->chain_len = block_max ? block_max : 1;
    f->head = calloc((size_t)1 << f->hash_log, sizeof(*f->head));
    f->chain = calloc(f->chain_len, sizeof(*f->chain));
    f->base = f->next = 1;
    if (!f->head || !f->chain) {
        itse_fast_free(f);
        return NULL;
    }
    return f;
}

void itse_fast_free(itse_fast *f)
{
    if (!f)
        return;
    free(f->head);
    free(f->chain);
    free(f);
}

void itse_fast_frame(itse_fast *f, size_t len)
{
    if ((uint64_t)f->next + (uint64_t)len + 1 >= UINT32_MAX) {
        memset(f->head, 0, ((size_t)1 << f->hash_log) * sizeof(*f->head));
        f->next = 1;
    }
    f->base = f->next;              /* every older entry is now below base */
    f->next = f->base + (uint32_t)len + 1;
}

/* Hash of the 5 bytes at p, assembled little-endian. */
static inline uint32_t hash5(const uint8_t *p, unsigned log)
{
    uint64_t v = (uint64_t)p[0] | (uint64_t)p[1] << 8 | (uint64_t)p[2] << 16 |
                 (uint64_t)p[3] << 24 | (uint64_t)p[4] << 32;

    return (uint32_t)((v << 24) * FAST_PRIME >> (64 - log));
}

static inline void insert(itse_fast *f, const uint8_t *src, size_t pos)
{
    uint32_t h = hash5(src + pos, f->hash_log);

    f->chain[pos] = f->head[h];
    f->head[h] = f->base + (uint32_t)pos;
}

/* Bytes equal at a and b, at most n. */
static inline size_t common(const uint8_t *a, const uint8_t *b, size_t n)
{
    size_t k = 0;

    while (k + 8 <= n) {
        uint64_t x, y;

        memcpy(&x, a + k, 8);
        memcpy(&y, b + k, 8);
        if (x != y) {
            uint64_t d = x ^ y;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            return k + (size_t)(__builtin_clzll(d) >> 3);
#else
            return k + (size_t)(__builtin_ctzll(d) >> 3);
#endif
        }
        k += 8;
    }
    while (k < n && a[k] == b[k])
        k++;
    return k;
}

static inline int gain(size_t len, uint32_t off)
{
    return 4 * (int)len - (int)itz_highbit32(off);
}

typedef struct {
    size_t   len;
    uint32_t off;
} fast_match;

/* Longest match at pos among the chain's FAST_DEPTH most recent candidates (ties: the nearest),
 * at most room bytes.  len 0 when none reaches FAST_MIN. */
static fast_match search(const itse_fast *f, const uint8_t *src, size_t pos, size_t room)
{
    fast_match m = {0, 0};
    uint32_t cand = f->head[hash5(src + pos, f->hash_log)];

    for (int d = 0; d < FAST_DEPTH && cand >= f->base; d++) {
        size_t cp = cand - f->base;

        if (cp >= pos)
            break;
        size_t n = common(src + pos, src + cp, room);

        if (n > m.len) {
            m.len = n;
            m.off = (uint32_t)(pos - cp);
        }
        cand = f->chain[cp];
    }
    if (m.len < FAST_MIN)
        m.len = 0;
    return m;
}

/* rep0 at pos: at least FAST_REP_MIN bytes, at most room. */
static fast_match rep_match(const uint8_t *src, size_t pos, size_t room, uint32_t rep0)
{
    fast_match m = {0, 0};

    if (rep0 > pos || room < FAST_REP_MIN)
        return m;
    size_t n = common(src + pos, src + pos - rep0, room);

    if (n >= FAST_REP_MIN) {
        m.len = n;
        m.off = rep0;
    }
    return m;
}

size_t itse_fast_parse(itse_fast *f, const uint8_t *src, size_t len, size_t bs, size_t be,
                       const uint32_t *rep_in, its_seq *seq)
{
    uint32_t rep[3] = {rep_in[0], rep_in[1], rep_in[2]};
    size_t anchor = bs, pos = bs, ns = 0;
    size_t last = len >= 5 ? len - 5 : 0;   /* last position whose 5 bytes can be hashed */

    while (pos + FAST_REP_MIN < be) {
        fast_match m = rep_match(src, pos + 1, be - pos - 1, rep[0]);
        size_t at = pos + 1;

        if (len < 5 || pos > last) {
            pos++;
            continue;
        }
        if (!m.len) {
            m = search(f, src, pos, be - pos);
            at = pos;
            insert(f, src, pos);
            if (m.len && pos + 1 <= last) {   /* lazy by one step */
                fast_match n2 = search(f, src, pos + 1, be - pos - 1);

                if (n2.len && gain(n2.len, n2.off) > gain(m.len, m.off) + 4) {
                    m = n2;
                    at = pos + 1;
                }
            }
        }
        if (!m.len) {
            pos += 1 + ((pos - anchor) >> FAST_SKIP);
            continue;
        }
        while (at > anchor && at > m.off && src[at - 1] == src[at - 1 - m.off]) {   /* extend back */
            at--;
            m.len++;
        }
        seq[ns++] = (its_seq){(uint32_t)(at - anchor), (uint32_t)m.len, m.off};
        itse_rep_update(rep, m.off, (uint32_t)(at - anchor));
        for (size_t p = pos + 1; p < at + m.len && p <= last; p++)
            insert(f, src, p);
        pos = anchor = at + m.len;
    }
    return ns;
}
