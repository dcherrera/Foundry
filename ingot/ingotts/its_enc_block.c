/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_block.c
 * @brief  Entropy stage, block level: one format block's parse in, one RFC 8878 block out (RLE,
 *         Compressed or Raw), with the decoder's entropy state mirrored across the frame.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_enc_internal.h"

#include <stdlib.h>

itse_ctx *itse_ctx_new(void)
{
    itse_ctx *c = calloc(1, sizeof(*c));

    if (!c)
        return NULL;
    itse_seq_tables(c);
    itse_frame_reset(c, NULL);
    return c;
}

void itse_ctx_free(itse_ctx *c)
{
    free(c);
}

void itse_frame_reset(itse_ctx *c, const its_zstd_dict *dict)
{
    if (dict && dict->has_entropy) {
        memcpy(&c->ent, &dict->entropy, sizeof(c->ent));
        return;
    }
    c->ent.huf.valid = 0;
    c->ent.ll.valid = c->ent.of.valid = c->ent.ml.valid = 0;
    c->ent.rep[0] = 1;
    c->ent.rep[1] = 4;
    c->ent.rep[2] = 8;
}

const uint32_t *itse_rep(const itse_ctx *c)
{
    return c->ent.rep;
}

static void block_header(uint8_t *dst, int last, unsigned type, size_t size)
{
    uint32_t bh = (uint32_t)(last != 0) | type << 1 | (uint32_t)size << 3;

    dst[0] = (uint8_t)bh;
    dst[1] = (uint8_t)(bh >> 8);
    dst[2] = (uint8_t)(bh >> 16);
}

/* Literals of the parse into c->lit.  Returns their count, or -1 if the parse does not fit. */
static int64_t gather_literals(itse_ctx *c, const uint8_t *blk, size_t blen, const its_seq *seq,
                               size_t nseq)
{
    size_t pos = 0, n = 0;

    for (size_t i = 0; i < nseq; i++) {
        size_t ll = seq[i].lit_len, ml = seq[i].match_len;

        if (ml < 3 || seq[i].offset == 0 || ll > blen - pos || ml > blen - pos - ll)
            return -1;
        memcpy(c->lit + n, blk + pos, ll);
        n += ll;
        pos += ll + ml;
    }
    memcpy(c->lit + n, blk + pos, blen - pos);
    return (int64_t)(n + blen - pos);
}

static int all_equal(const uint8_t *p, size_t n)
{
    for (size_t i = 1; i < n; i++)
        if (p[i] != p[0])
            return 0;
    return 1;
}

int64_t itse_block(itse_ctx *c, const uint8_t *blk, size_t blen, const its_seq *seq, size_t nseq,
                   int last, uint8_t *dst, size_t cap)
{
    if (!c || !blk || blen == 0 || blen > ITS_FORMAT_BLOCK || nseq > ITSE_SEQ_MAX ||
        (nseq && !seq))
        return ITS_EARG;
    if (cap < blen + 3)
        return ITS_EDST;
    int64_t nlit = gather_literals(c, blk, blen, seq, nseq);

    if (nlit < 0)
        return ITS_EARG;
    if (all_equal(blk, blen)) {
        block_header(dst, last, 1, blen);
        dst[3] = blk[0];
        return 4;
    }
    /* Compressed only if strictly smaller than Raw: body <= blen - 1. */
    memcpy(&c->trial, &c->ent, sizeof(c->trial));
    size_t nl = itse_literals(c->lit, (size_t)nlit, &c->ent.huf, &c->fresh, c->body, blen - 1);
    size_t ns = nl ? itse_sequences(c, seq, nseq, &c->trial, c->body + nl, blen - 1 - nl) : 0;

    if (nl && ns) {
        block_header(dst, last, 2, nl + ns);
        memcpy(dst + 3, c->body, nl + ns);
        if (c->fresh.valid)
            memcpy(&c->trial.huf, &c->fresh, sizeof(c->trial.huf));
        memcpy(&c->ent, &c->trial, sizeof(c->ent));
        return (int64_t)(3 + nl + ns);
    }
    block_header(dst, last, 0, blen);
    memcpy(dst + 3, blk, blen);
    return (int64_t)(3 + blen);
}

int64_t itse_frame(itse_ctx *c, const uint8_t *src, size_t len, const its_dict *dict,
                   const itse_parse_block *blocks, size_t nblocks, uint8_t *dst, size_t cap)
{
    size_t total = 0, p = 0;

    if (!c || !dst || (!src && len) || (!blocks && nblocks))
        return ITS_EARG;
    for (size_t b = 0; b < nblocks; b++) {
        if (blocks[b].len == 0 || blocks[b].len > ITS_FORMAT_BLOCK)
            return ITS_EARG;
        total += blocks[b].len;
    }
    if (total != len || (len && !nblocks))
        return ITS_EARG;
    if (cap < 13 + 3 * (nblocks ? nblocks : 1) + len + 4)
        return ITS_EDST;
    p = its_enc_frame_header(dst, len, dict);
    itse_frame_reset(c, dict ? dict->zd : NULL);
    if (!nblocks) {
        block_header(dst + p, 1, 0, 0);
        p += 3;
    }
    for (size_t b = 0, at = 0; b < nblocks; at += blocks[b].len, b++) {
        int64_t n = itse_block(c, src + at, blocks[b].len, blocks[b].seq, blocks[b].nseq,
                               b + 1 == nblocks, dst + p, cap - p);

        if (n < 0)
            return n;
        p += (size_t)n;
    }
    its_put32(dst + p, (uint32_t)its_xxh64(src, len, 0));
    return (int64_t)(p + 4);
}
