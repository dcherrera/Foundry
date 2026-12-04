/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_seq.c
 * @brief  Sequences section encoder (RFC 8878 §3.1.1.3.2, §3.1.1.4, §3.1.1.5): repeat-offset
 *         coding, literal-length / match-length / offset codes, a table mode per symbol type by
 *         exact cost, and the backward bitstream.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_enc_internal.h"

static const unsigned MAX_LOG[3] = {ITZ_LL_LOG_MAX, ITZ_OF_LOG_MAX, ITZ_ML_LOG_MAX};

/* Offset_Value for a match at off after ll literals, and the repeat-offset update, exactly as the
 * decoder resolves it (§3.1.1.5): the repeat codes are preferred when they name off. */
static uint32_t offset_value(uint32_t *rep, uint32_t off, uint32_t ll)
{
    uint32_t ofv = off + 3;

    if (ll) {
        if (off == rep[0])
            ofv = 1;
        else if (off == rep[1])
            ofv = 2;
        else if (off == rep[2])
            ofv = 3;
    } else if (off == rep[1]) {
        ofv = 1;
    } else if (off == rep[2]) {
        ofv = 2;
    } else if (off == rep[0] - 1) {
        ofv = 3;
    }
    if (ofv > 3) {
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = off;
    } else {
        unsigned idx = ofv - 1 + (ll == 0);

        if (idx >= 2)
            rep[2] = rep[1];
        if (idx >= 1) {
            rep[1] = rep[0];
            rep[0] = off;
        }
    }
    return ofv;
}

/* Codes of every sequence into c->codes / c->ofv; counts per type.  Returns the largest code
 * + 1 per type in nsym. */
static void sequence_codes(itse_ctx *c, const its_seq *seq, size_t nseq, uint32_t *rep,
                           uint32_t counts[3][ITSE_FSE_SYMBOLS], unsigned nsym[3])
{
    memset(counts, 0, 3 * sizeof(counts[0]));
    nsym[0] = nsym[1] = nsym[2] = 0;
    for (size_t i = 0; i < nseq; i++) {
        uint32_t ll = seq[i].lit_len, mlb = seq[i].match_len - 3;
        uint32_t ofv = offset_value(rep, seq[i].offset, ll);
        unsigned code[3];

        code[ITSE_LL] = ll < 64 ? c->ll_small[ll] : itz_highbit32(ll) + 19;
        code[ITSE_OF] = itz_highbit32(ofv);
        code[ITSE_ML] = mlb < 128 ? c->ml_small[mlb] : itz_highbit32(mlb) + 36;
        c->ofv[i] = ofv;
        for (int t = 0; t < 3; t++) {
            c->codes[t][i] = (uint8_t)code[t];
            counts[t][code[t]]++;
            if (code[t] + 1 > nsym[t])
                nsym[t] = code[t] + 1;
        }
    }
}

/* Every used symbol has a cell in e. */
static int table_covers(const itse_fse_enc *e, const uint32_t *counts, unsigned nsym)
{
    for (unsigned s = 0; s < nsym; s++)
        if (counts[s] && !e->count[s])
            return 0;
    return 1;
}

/* Keep cand in *best when it is strictly cheaper (equal cost: the earlier, lower mode stays). */
static void keep_cheaper(itse_choice *best, const itse_choice *cand, int *have)
{
    if (!*have || cand->cost < best->cost) {
        memcpy(best, cand, sizeof(*best));
        *have = 1;
    }
}

/* log2(x) in 1/256 bit for x in 1..2^16, by integer squaring (no floating point). */
static uint32_t log2_q8(uint32_t x)
{
    unsigned k = itz_highbit32(x);
    uint64_t y = (uint64_t)x << (16 - k);       /* Q16 in [1, 2) */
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

/* Estimated bits (1/256) of a normalized table: description + sum count x (log - log2 norm). */
static uint64_t estimate_q8(const uint32_t *counts, const int16_t *norm, unsigned nsym,
                            unsigned log, size_t desc_len)
{
    uint64_t bits = (uint64_t)desc_len * 8 * 256;

    for (unsigned s = 0; s < nsym; s++)
        if (counts[s])
            bits += (uint64_t)counts[s] * (256 * log - log2_q8(norm[s] < 0 ? 1 : (uint32_t)norm[s]));
    return bits;
}

/* FSE_Compressed: the accuracy log (from the smallest that holds every symbol to the type's
 * maximum) with the smallest estimate (ties to the smaller log), then its exact cost. */
static void try_fse(itse_ctx *c, int t, const uint32_t *counts, unsigned nsym, unsigned distinct,
                    size_t nseq, itse_choice *best, int *have)
{
    itse_choice *cand = &c->cand;
    int16_t norm[ITSE_FSE_SYMBOLS], keep[ITSE_FSE_SYMBOLS];
    uint64_t best_est = UINT64_MAX;
    unsigned lo = 5, best_log = 0;

    while ((1u << lo) < distinct)
        lo++;
    for (unsigned log = lo; log <= MAX_LOG[t]; log++) {
        itse_fse_normalize(norm, counts, nsym, log);
        size_t d = itse_fse_write_norm(cand->desc, ITSE_DESC_MAX, norm, nsym, log);
        uint64_t est = d ? estimate_q8(counts, norm, nsym, log, d) : UINT64_MAX;

        if (est < best_est) {
            best_est = est;
            best_log = log;
            memcpy(keep, norm, nsym * sizeof(norm[0]));
        }
    }
    if (!best_log)
        return;
    cand->desc_len = itse_fse_write_norm(cand->desc, ITSE_DESC_MAX, keep, nsym, best_log);
    if (itz_fse_build(&cand->dec, keep, nsym, best_log))
        return;
    itse_fse_enc_build(&cand->enc, &cand->dec);
    cand->mode = ITSE_FSE;
    cand->cost = 8 * (uint64_t)cand->desc_len + itse_fse_cost(&cand->enc, c->codes[t], nseq);
    keep_cheaper(best, cand, have);
}

/* Choose type t's mode by exact cost: Predefined, RLE, FSE_Compressed, Repeat in that order. */
static void choose_table(itse_ctx *c, int t, const itz_fse_table *prev, const uint32_t *counts,
                         unsigned nsym, size_t nseq)
{
    itse_choice *best = &c->choice[t], *cand = &c->cand;
    unsigned distinct = 0;
    int have = 0;

    for (unsigned s = 0; s < nsym; s++)
        distinct += counts[s] != 0;
    if (table_covers(&c->pre_enc[t], counts, nsym)) {
        cand->mode = ITSE_PREDEFINED;
        cand->desc_len = 0;
        memcpy(&cand->dec, &c->pre[t], sizeof(cand->dec));
        memcpy(&cand->enc, &c->pre_enc[t], sizeof(cand->enc));
        cand->cost = itse_fse_cost(&cand->enc, c->codes[t], nseq);
        keep_cheaper(best, cand, &have);
    }
    if (distinct == 1) {
        cand->mode = ITSE_RLE;
        cand->desc_len = 1;
        cand->desc[0] = c->codes[t][0];
        itz_fse_build_rle(&cand->dec, c->codes[t][0]);
        itse_fse_enc_build(&cand->enc, &cand->dec);
        cand->cost = 8;
        keep_cheaper(best, cand, &have);
    }
    try_fse(c, t, counts, nsym, distinct, nseq, best, &have);
    if (prev->valid) {
        itse_fse_enc_build(&cand->enc, prev);
        if (table_covers(&cand->enc, counts, nsym)) {
            cand->mode = ITSE_REPEAT;
            cand->desc_len = 0;
            memcpy(&cand->dec, prev, sizeof(cand->dec));
            cand->cost = itse_fse_cost(&cand->enc, c->codes[t], nseq);
            keep_cheaper(best, cand, &have);
        }
    }
}

/* Extra bits of sequence i: literal length, match length, offset (the decoder reads them in the
 * reverse order). */
static void write_extras(itse_bitw *w, const itse_ctx *c, const its_seq *s, size_t i)
{
    unsigned llc = c->codes[ITSE_LL][i], mlc = c->codes[ITSE_ML][i], ofc = c->codes[ITSE_OF][i];

    itse_bitw_add(w, s->lit_len - itz_ll_base[llc], itz_ll_bits[llc]);
    itse_bitw_add(w, s->match_len - itz_ml_base[mlc], itz_ml_bits[mlc]);
    itse_bitw_add(w, c->ofv[i] - (1u << ofc), ofc);
}

/* The bitstream, last sequence first, so the decoder reads the first sequence first. */
static size_t write_bitstream(const itse_ctx *c, const its_seq *seq, size_t nseq, uint8_t *dst,
                              size_t cap)
{
    const itse_fse_enc *e[3] = {&c->choice[0].enc, &c->choice[1].enc, &c->choice[2].enc};
    uint32_t x[3], low;
    itse_bitw w;

    itse_bitw_init(&w, dst, cap);
    for (int t = 0; t < 3; t++)
        x[t] = itse_fse_first(e[t], c->codes[t][nseq - 1]);
    write_extras(&w, c, &seq[nseq - 1], nseq - 1);
    for (size_t i = nseq - 1; i-- > 0;) {
        static const int order[3] = {ITSE_OF, ITSE_ML, ITSE_LL};   /* decoder updates LL, ML, OF */

        for (int k = 0; k < 3; k++) {
            int t = order[k];
            unsigned nb = itse_fse_step(e[t], &x[t], c->codes[t][i], &low);

            itse_bitw_add(&w, low, nb);
        }
        write_extras(&w, c, &seq[i], i);
    }
    itse_bitw_add(&w, x[ITSE_ML], e[ITSE_ML]->log);            /* decoder reads LL, OF, ML */
    itse_bitw_add(&w, x[ITSE_OF], e[ITSE_OF]->log);
    itse_bitw_add(&w, x[ITSE_LL], e[ITSE_LL]->log);
    return itse_bitw_close(&w, dst);
}

static size_t sequence_count(uint8_t *dst, size_t nseq)
{
    if (nseq < 128) {
        dst[0] = (uint8_t)nseq;
        return 1;
    }
    if (nseq < 0x7F00) {
        dst[0] = (uint8_t)((nseq >> 8) + 128);
        dst[1] = (uint8_t)nseq;
        return 2;
    }
    dst[0] = 255;
    its_put16(dst + 1, (uint32_t)(nseq - 0x7F00));
    return 3;
}

size_t itse_sequences(itse_ctx *c, const its_seq *seq, size_t nseq, itz_entropy *ent,
                      uint8_t *dst, size_t cap)
{
    uint32_t counts[3][ITSE_FSE_SYMBOLS];
    itz_fse_table *prev[3] = {&ent->ll, &ent->of, &ent->ml};
    unsigned nsym[3];
    uint8_t head[4];
    size_t p = sequence_count(head, nseq);

    if (cap < p)
        return 0;
    memcpy(dst, head, p);
    if (nseq == 0)
        return p;
    sequence_codes(c, seq, nseq, ent->rep, counts, nsym);
    for (int t = 0; t < 3; t++)
        choose_table(c, t, prev[t], counts[t], nsym[t], nseq);
    if (cap - p < 1)
        return 0;
    dst[p++] = (uint8_t)(c->choice[ITSE_LL].mode << 6 | c->choice[ITSE_OF].mode << 4 |
                         c->choice[ITSE_ML].mode << 2);
    for (int t = 0; t < 3; t++) {
        if (cap - p < c->choice[t].desc_len)
            return 0;
        memcpy(dst + p, c->choice[t].desc, c->choice[t].desc_len);
        p += c->choice[t].desc_len;
        memcpy(prev[t], &c->choice[t].dec, sizeof(*prev[t]));
    }
    size_t b = write_bitstream(c, seq, nseq, dst + p, cap - p);

    return b ? p + b : 0;
}

void itse_seq_tables(itse_ctx *c)
{
    for (unsigned v = 0; v < 64; v++) {
        unsigned code = 0;

        while (code + 1 < ITZ_LL_CODES && itz_ll_base[code + 1] <= v)
            code++;
        c->ll_small[v] = (uint8_t)code;
    }
    for (unsigned v = 0; v < 128; v++) {
        unsigned code = 0;

        while (code + 1 < ITZ_ML_CODES && itz_ml_base[code + 1] <= v + 3)
            code++;
        c->ml_small[v] = (uint8_t)code;
    }
    itz_fse_build(&c->pre[ITSE_LL], itz_ll_default, ITZ_LL_CODES, 6);
    itz_fse_build(&c->pre[ITSE_OF], itz_of_default, ITZ_OF_DEFAULT_CODES, 5);
    itz_fse_build(&c->pre[ITSE_ML], itz_ml_default, ITZ_ML_CODES, 6);
    for (int t = 0; t < 3; t++)
        itse_fse_enc_build(&c->pre_enc[t], &c->pre[t]);
}
