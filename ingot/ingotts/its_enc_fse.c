/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_fse.c
 * @brief  FSE encoder side (RFC 8878 §4.1): deterministic normalization, table descriptions, encode
 *         tables derived from decode tables, and exact coded-bit costs.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_enc_internal.h"

void itse_fse_enc_build(itse_fse_enc *e, const itz_fse_table *t)
{
    uint32_t size = 1u << t->log;
    uint16_t fill[ITSE_FSE_SYMBOLS] = {0};
    unsigned at = 0;

    memset(e->count, 0, sizeof(e->count));
    for (uint32_t u = 0; u < size; u++)
        e->count[t->e[u].symbol]++;
    /* nb is the most bits m = log - highbit(count - 1) (log for count 1), less one when X is
       below count << m: both folded into one add and shift. */
    for (unsigned s = 0; s < ITSE_FSE_SYMBOLS; s++) {
        uint32_t c = e->count[s], m = c > 1 ? t->log - itz_highbit32(c - 1) : t->log;

        e->start[s] = (uint16_t)at;
        e->dnb[s] = c ? (m << 16) - (c << m) : 0;
        at += c;
    }
    /* itz_fse_build numbers a symbol's cells count, count + 1, ... in ascending cell order */
    for (uint32_t u = 0; u < size; u++) {
        unsigned s = t->e[u].symbol;

        e->cell[e->start[s] + fill[s]++] = (uint16_t)u;
    }
    e->log = t->log;
}

uint64_t itse_fse_cost(const itse_fse_enc *e, const uint8_t *syms, size_t n)
{
    uint32_t x = itse_fse_first(e, syms[n - 1]), low;
    uint64_t bits = e->log;

    for (size_t i = n - 1; i-- > 0;)
        bits += itse_fse_step(e, &x, syms[i], &low);
    return bits;
}

/* Index of the largest key among candidates (ties: lowest index); -1 if none. */
static int pick_max(const uint64_t *key, const uint8_t *ok, unsigned n)
{
    int best = -1;

    for (unsigned s = 0; s < n; s++)
        if (ok[s] && (best < 0 || key[s] > key[best]))
            best = (int)s;
    return best;
}

void itse_fse_normalize(int16_t *norm, const uint32_t *counts, unsigned nsym, unsigned log)
{
    uint64_t total = 0, rest_total = 0, rem[ITZ_FSE_SYMBOLS], big[ITZ_FSE_SYMBOLS];
    uint8_t  open[ITZ_FSE_SYMBOLS] = {0};
    int64_t  slots = (int64_t)1 << log, left = 0;

    for (unsigned s = 0; s < nsym; s++)
        total += counts[s];
    for (unsigned s = 0; s < nsym; s++) {
        norm[s] = 0;
        if (counts[s] == 0)
            continue;
        if (((uint64_t)counts[s] << log) < total) {
            norm[s] = -1;
            slots--;
        } else {
            open[s] = 1;
            rest_total += counts[s];
        }
    }
    left = slots;
    for (unsigned s = 0; s < nsym; s++) {
        if (!open[s])
            continue;
        uint64_t p = (uint64_t)counts[s] * (uint64_t)slots;
        uint64_t q = p / rest_total;

        rem[s] = q ? p % rest_total : 0;
        norm[s] = (int16_t)(q ? q : 1);
        left -= norm[s];
    }
    /* Shortfall: +1 by largest remainder.  Each floor lost under one slot, so left < the open
       symbols and one pass over them suffices. */
    for (; left > 0; left--) {
        int s = pick_max(rem, open, nsym);

        norm[s]++;
        open[s] = 0;
    }
    for (unsigned s = 0; s < nsym; s++) {
        open[s] = norm[s] > 1;
        big[s] = norm[s] > 1 ? (uint64_t)norm[s] : 0;
    }
    for (; left < 0; left++) {      /* excess (from the minimum of 1): off the largest */
        int s = pick_max(big, open, nsym);

        norm[s]--;
        big[s]--;
        open[s] = norm[s] > 1;
    }
}

/* Variable-length value of one normalized count (§4.1.1); returns the bits it takes. */
static unsigned norm_value(int32_t stored, int32_t threshold, int32_t remaining, unsigned nbits,
                           uint32_t *v)
{
    int32_t max = 2 * threshold - 1 - remaining;

    if (stored < max) {
        *v = (uint32_t)stored;
        return nbits - 1;
    }
    *v = (uint32_t)(stored < threshold ? stored : stored + max);
    return nbits;
}

size_t itse_fse_write_norm(uint8_t *dst, size_t cap, const int16_t *norm, unsigned nsym,
                           unsigned log)
{
    itse_bitw w;
    int32_t remaining = (1 << log) + 1, threshold = 1 << log;
    unsigned nbits = log + 1, s = 0;

    itse_bitw_init(&w, dst, cap);
    itse_bitw_add(&w, log - 5, 4);
    while (s < nsym) {
        int32_t count = norm[s];
        uint32_t v;
        unsigned n = norm_value(count + 1, threshold, remaining, nbits, &v);

        itse_bitw_add(&w, v, n);
        remaining -= count < 0 ? -count : count;
        s++;
        if (count == 0) {           /* zero-probability run: 2-bit repeat flags, 3 = more */
            unsigned run = 0;

            while (s + run < nsym && norm[s + run] == 0)
                run++;
            s += run;
            for (; run >= 3; run -= 3)
                itse_bitw_add(&w, 3, 2);
            itse_bitw_add(&w, run, 2);
        }
        while (remaining < threshold && remaining > 1) {
            nbits--;
            threshold >>= 1;
        }
    }
    return itse_bitw_finish(&w, dst);
}
