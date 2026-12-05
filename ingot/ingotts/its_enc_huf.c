/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_huf.c
 * @brief  Huffman encoder side (RFC 8878 §4.2): length-limited code lengths by package-merge, and
 *         encode tables read off decode tables.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_enc_internal.h"

#define PM_ITEMS (2 * ITZ_HUF_SYMBOLS)

/* Leaves in (count, symbol) order; returns how many. */
static unsigned sorted_leaves(const uint32_t *count, uint16_t *leaf)
{
    unsigned n = 0;

    for (unsigned s = 0; s < ITZ_HUF_SYMBOLS; s++) {
        if (!count[s])
            continue;
        unsigned i = n++;

        for (; i > 0 && count[leaf[i - 1]] > count[s]; i--)   /* stable: equal counts keep symbol order */
            leaf[i] = leaf[i - 1];
        leaf[i] = (uint16_t)s;
    }
    return n;
}

void itse_huf_lengths(const uint32_t *count, unsigned max_bits, uint8_t *bits)
{
    uint16_t leaf[ITZ_HUF_SYMBOLS];
    uint8_t  is_leaf[ITZ_HUF_LOG_MAX][PM_ITEMS];
    uint64_t prev[PM_ITEMS], cur[PM_ITEMS];
    unsigned len[ITZ_HUF_LOG_MAX], n = sorted_leaves(count, leaf);

    memset(bits, 0, ITZ_HUF_SYMBOLS);
    for (unsigned i = 0; i < n; i++) {
        prev[i] = count[leaf[i]];
        is_leaf[0][i] = 1;
    }
    len[0] = n;
    /* Level lv: the leaves merged with the packages (pairs) of level lv - 1. */
    for (unsigned lv = 1; lv < max_bits; lv++) {
        unsigned npk = len[lv - 1] / 2, i = 0, j = 0, k = 0;

        while (i < n || j < npk) {
            uint64_t pk = j < npk ? prev[2 * j] + prev[2 * j + 1] : 0;

            if (j == npk || (i < n && count[leaf[i]] <= pk)) {   /* tie: the leaf first */
                cur[k] = count[leaf[i++]];
                is_leaf[lv][k++] = 1;
            } else {
                cur[k] = pk;
                is_leaf[lv][k++] = 0;
                j++;
            }
        }
        len[lv] = k;
        memcpy(prev, cur, k * sizeof(cur[0]));
    }
    /* The first 2n - 2 items of the top level are chosen; a chosen package at level lv chooses
       the first two items of level lv - 1 per package.  A leaf's length = times it is chosen. */
    unsigned take = 2 * n - 2;

    for (unsigned lv = max_bits; lv-- > 0;) {
        unsigned packages = 0, li = 0;

        for (unsigned k = 0; k < take; k++) {
            if (is_leaf[lv][k])
                bits[leaf[li++]]++;
            else
                packages++;
        }
        take = 2 * packages;
    }
}

void itse_huf_enc_build(itse_huf_enc *e, const itz_huf_table *t)
{
    uint32_t size = 1u << t->log;

    memset(e->bits, 0, sizeof(e->bits));
    memset(e->code, 0, sizeof(e->code));
    for (uint32_t i = 0; i < size; i++) {
        const itz_huf_entry *x = &t->e[i];

        if (e->bits[x->symbol])
            continue;
        e->bits[x->symbol] = x->bits;
        e->code[x->symbol] = (uint16_t)(i >> (t->log - x->bits));
    }
}
