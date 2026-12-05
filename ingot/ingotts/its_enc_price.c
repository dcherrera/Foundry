/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_price.c
 * @brief  Parse prices for level 2: bits (1/256) of a literal byte and of literal-length,
 *         match-length and offset codes (extra bits included), from a format block's statistics
 *         or, for a frame's first pass, from flat literals and the predefined distributions.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
/*
 * A symbol seen c times out of n costs log2(n) - log2(c) bits; every symbol is counted once more
 * than seen, so none is free or impossible.  Integers only: log2 in 1/256 bit by squaring.
 */
#include "ingot/ingotts/its_enc_internal.h"

uint32_t itse_log2_q8(uint32_t x)
{
    unsigned k = itz_highbit32(x);
    uint64_t y = k >= 16 ? (uint64_t)x >> (k - 16) : (uint64_t)x << (16 - k);   /* Q16, [1, 2) */
    uint32_t frac = 0;

    for (int i = 7; i >= 0; i--) {
        y = y * y >> 16;
        if (y >= 2u << 16) {
            frac |= 1u << i;
            y >>= 1;
        }
    }
    return 256 * k + frac;
}

void itse_stats_clear(itse_stats *s)
{
    memset(s, 0, sizeof(*s));
}

void itse_stats_decay(itse_stats *s)
{
    for (unsigned i = 0; i < 256; i++)
        s->lit[i] >>= 1;
    for (unsigned i = 0; i < ITZ_LL_CODES; i++)
        s->ll[i] >>= 1;
    for (unsigned i = 0; i < ITZ_ML_CODES; i++)
        s->ml[i] >>= 1;
    for (unsigned i = 0; i < ITZ_OF_CODES; i++)
        s->of[i] >>= 1;
}

void itse_stats_add(itse_stats *s, const uint8_t *blk, size_t blen, const its_seq *seq,
                    size_t nseq, const uint32_t *rep_in)
{
    uint32_t rep[3] = {rep_in[0], rep_in[1], rep_in[2]};
    size_t at = 0;

    for (size_t i = 0; i < nseq; i++) {
        for (uint32_t k = 0; k < seq[i].lit_len; k++)
            s->lit[blk[at + k]]++;
        at += seq[i].lit_len + seq[i].match_len;
        s->ll[itse_ll_code(seq[i].lit_len)]++;
        s->ml[itse_ml_code(seq[i].match_len - 3)]++;
        s->of[itz_highbit32(itse_rep_update(rep, seq[i].offset, seq[i].lit_len))]++;
    }
    for (; at < blen; at++)
        s->lit[blk[at]]++;
}

/* prices[s] = log2(total) - log2(count[s] + 1) over n symbols, total = sum (count + 1). */
static void code_prices(uint32_t *prices, const uint32_t *count, unsigned n)
{
    uint64_t total = 0;

    for (unsigned s = 0; s < n; s++)
        total += (uint64_t)count[s] + 1;
    uint32_t lt = itse_log2_q8(total > UINT32_MAX ? UINT32_MAX : (uint32_t)total);

    for (unsigned s = 0; s < n; s++)
        prices[s] = lt - itse_log2_q8(count[s] + 1);
}

/* Small-value tables with the extra bits added (LL 0-63, ML - 3 0-255). */
static void fill_small(itse_prices *p)
{
    for (uint32_t v = 0; v < 64; v++) {
        unsigned c = itse_ll_code(v);

        p->ll_small[v] = p->ll[c] + 256u * itz_ll_bits[c];
    }
    for (uint32_t v = 0; v < 256; v++) {
        unsigned c = itse_ml_code(v);

        p->ml_small[v] = p->ml[c] + 256u * itz_ml_bits[c];
    }
}

void itse_prices_from_stats(itse_prices *p, const itse_stats *s)
{
    code_prices(p->lit, s->lit, 256);
    code_prices(p->ll, s->ll, ITZ_LL_CODES);
    code_prices(p->ml, s->ml, ITZ_ML_CODES);
    code_prices(p->of, s->of, ITZ_OF_CODES);
    fill_small(p);
}

/* Prices of a predefined distribution (accuracy log, "less than 1" as one cell; codes past the
 * table get its rarest price). */
static void default_prices(uint32_t *prices, const int16_t *norm, unsigned n, unsigned all,
                           unsigned log)
{
    for (unsigned s = 0; s < all; s++) {
        uint32_t cells = s < n && norm[s] > 0 ? (uint32_t)norm[s] : 1;

        prices[s] = 256 * log - itse_log2_q8(cells);
    }
}

void itse_prices_initial(itse_prices *p)
{
    for (unsigned b = 0; b < 256; b++)
        p->lit[b] = 8 * 256;
    default_prices(p->ll, itz_ll_default, ITZ_LL_CODES, ITZ_LL_CODES, 6);
    default_prices(p->ml, itz_ml_default, ITZ_ML_CODES, ITZ_ML_CODES, 6);
    default_prices(p->of, itz_of_default, ITZ_OF_DEFAULT_CODES, ITZ_OF_CODES, 5);
    fill_small(p);
}
