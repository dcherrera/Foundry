/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_zstd_seq.c
 * @brief  Sequences section (RFC 8878 §3.1.1.3.2, §3.1.1.4, §3.1.1.5): table modes, the
 *         sequence bitstream, repeat offsets, and sequence execution into the output.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_zstd_internal.h"

/* Predefined distributions (§3.1.1.3.2.2). */
const int16_t itz_ll_default[ITZ_LL_CODES] = {
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1};
const int16_t itz_ml_default[ITZ_ML_CODES] = {
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
const int16_t itz_of_default[ITZ_OF_DEFAULT_CODES] = {
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1};

/* Literals length and match length codes: baseline and extra bits (§3.1.1.3.2.1). */
const uint32_t itz_ll_base[ITZ_LL_CODES] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
const uint8_t itz_ll_bits[ITZ_LL_CODES] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16};
const uint32_t itz_ml_base[ITZ_ML_CODES] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051,
    4099, 8195, 16387, 32771, 65539};
const uint8_t itz_ml_bits[ITZ_ML_CODES] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

void itz_seq_predefined(its_zstd_ctx *ctx)
{
    itz_fse_build(&ctx->pre_ll, itz_ll_default, ITZ_LL_CODES, 6);
    itz_fse_build(&ctx->pre_ml, itz_ml_default, ITZ_ML_CODES, 6);
    itz_fse_build(&ctx->pre_of, itz_of_default, ITZ_OF_DEFAULT_CODES, 5);
}

/* One table per its mode (§3.1.1.3.2.1): predefined, RLE, FSE-described, or repeat. */
static int seq_table(its_zstd_ctx *ctx, itz_fse_table *t, const itz_fse_table *pre, unsigned mode,
                     const uint8_t *p, size_t avail, unsigned max_log, unsigned max_symbols)
{
    switch (mode) {
    case 0:
        memcpy(t, pre, sizeof(*t));
        return 0;
    case 1:
        if (avail < 1 || p[0] >= max_symbols)
            return ITS_ZSTD_ESEQUENCES;
        itz_fse_build_rle(t, p[0]);
        return 1;
    case 2: {
        int n = itz_seq_table_read(t, p, avail, max_log, max_symbols, ctx->norm);

        return n < 0 ? ITS_ZSTD_ESEQUENCES : n;
    }
    default:
        return t->valid ? 0 : ITS_ZSTD_ESEQUENCES;
    }
}

/* Error for running past out->block_end: the caller's buffer, or the block size limit. */
static int over_limit(const itz_out *out)
{
    return out->block_end == out->end ? ITS_ZSTD_EDST : ITS_ZSTD_EBLOCK;
}

/* Copy a match of length ml from offset back (may reach into the dictionary, may overlap). */
static int copy_match(itz_out *out, size_t off, size_t ml)
{
    uint8_t *op = out->op;
    size_t hist = (size_t)(op - out->frame_start);

    if (ml > (size_t)(out->block_end - op))
        return over_limit(out);
    if (off > hist) {
        size_t back = off - hist, n;

        if (back > out->dict_len)
            return ITS_ZSTD_EOFFSET;
        n = back < ml ? back : ml;
        memcpy(op, out->dict + out->dict_len - back, n);
        op += n;
        ml -= n;
    }
    const uint8_t *src = op - off;

    if (off >= 16 && (size_t)(out->end - op) >= ml + 16) {
        for (size_t i = 0; i < ml; i += 16)          /* may write up to 15 bytes past the match */
            memcpy(op + i, src + i, 16);
    } else if (off >= ml) {
        memcpy(op, src, ml);
    } else if (off >= 8) {
        size_t i = 0;

        for (; i + 8 <= ml; i += 8)
            memcpy(op + i, src + i, 8);
        for (; i < ml; i++)
            op[i] = src[i];
    } else {
        for (size_t i = 0; i < ml; i++)
            op[i] = src[i];
    }
    out->op = op + ml;
    return 0;
}

/* Offset_Value -> offset, updating the repeat offsets (§3.1.1.5). */
static int resolve_offset(uint32_t *rep, uint32_t ofv, uint32_t ll, uint32_t *off)
{
    if (ofv > 3) {
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = ofv - 3;
    } else {
        unsigned idx = ofv - 1 + (ll == 0);
        uint32_t o = idx == 3 ? rep[0] - 1 : rep[idx];

        if (o == 0)
            return ITS_ZSTD_ESEQUENCES;
        if (idx >= 2)
            rep[2] = rep[1];
        if (idx >= 1) {
            rep[1] = rep[0];
            rep[0] = o;
        }
    }
    *off = rep[0];
    return 0;
}

/* Number_of_Sequences (§3.1.1.3.2.1).  @return header bytes, or a negative error */
static int seq_count(const uint8_t *src, size_t len, uint32_t *nseq)
{
    if (src[0] < 128) {
        *nseq = src[0];
        return 1;
    }
    if (src[0] < 255) {
        if (len < 2)
            return ITS_ZSTD_ESEQUENCES;
        *nseq = ((uint32_t)(src[0] - 128) << 8) + src[1];
        return 2;
    }
    if (len < 3)
        return ITS_ZSTD_ESEQUENCES;
    *nseq = src[1] + ((uint32_t)src[2] << 8) + 0x7F00;
    return 3;
}

/* Literals then match for each sequence; the bitstream must end exactly. */
static int seq_run(its_zstd_ctx *ctx, itz_bitr *b, uint32_t nseq, itz_out *out)
{
    const itz_fse_table *llt = &ctx->ent.ll, *oft = &ctx->ent.of, *mlt = &ctx->ent.ml;
    const uint8_t *lit = ctx->lit_ptr, *lit_end = ctx->lit_ptr + ctx->lit_len;
    uint32_t lls = (uint32_t)itz_bitr_read(b, llt->log);
    uint32_t ofs = (uint32_t)itz_bitr_read(b, oft->log);
    uint32_t mls = (uint32_t)itz_bitr_read(b, mlt->log);

    for (uint32_t i = 0; i < nseq; i++) {
        unsigned ofc = oft->e[ofs].symbol, mlc = mlt->e[mls].symbol, llc = llt->e[lls].symbol;
        uint32_t off;

        if (ofc >= ITZ_OF_CODES || mlc >= ITZ_ML_CODES || llc >= ITZ_LL_CODES)
            return ITS_ZSTD_ESEQUENCES;
        itz_bitr_reload(b);
        uint32_t ofv = (1u << ofc) + (uint32_t)itz_bitr_read(b, ofc);
        if (ofc > 24)                                /* 57 bits after a reload: 24 + 16 + 16 fit */
            itz_bitr_reload(b);
        uint32_t ml = itz_ml_base[mlc] + (uint32_t)itz_bitr_read(b, itz_ml_bits[mlc]);
        uint32_t ll = itz_ll_base[llc] + (uint32_t)itz_bitr_read(b, itz_ll_bits[llc]);

        if (resolve_offset(ctx->ent.rep, ofv, ll, &off))
            return ITS_ZSTD_ESEQUENCES;
        if (ll > (size_t)(lit_end - lit))
            return ITS_ZSTD_ESEQUENCES;
        if (ll > (size_t)(out->block_end - out->op))
            return over_limit(out);
        if (ll <= 16 && out->end - out->op >= 16)
            memcpy(out->op, lit, 16);               /* literals buffer has ITZ_LIT_SLACK after */
        else
            memcpy(out->op, lit, ll);
        out->op += ll;
        lit += ll;
        int r = copy_match(out, off, ml);

        if (r)
            return r;
        if (i + 1 < nseq) {
            itz_bitr_reload(b);
            lls = llt->e[lls].base + (uint32_t)itz_bitr_read(b, llt->e[lls].bits);
            mls = mlt->e[mls].base + (uint32_t)itz_bitr_read(b, mlt->e[mls].bits);
            ofs = oft->e[ofs].base + (uint32_t)itz_bitr_read(b, oft->e[ofs].bits);
        }
    }
    if (b->left != 0)
        return ITS_ZSTD_ESEQUENCES;
    ctx->lit_ptr = lit;
    ctx->lit_len = (size_t)(lit_end - lit);
    return 0;
}

int itz_sequences(its_zstd_ctx *ctx, const uint8_t *src, size_t len, itz_out *out)
{
    uint32_t nseq = 0;
    size_t p;
    itz_bitr b;

    if (len < 1)
        return ITS_ZSTD_ESEQUENCES;
    int n = seq_count(src, len, &nseq);

    if (n < 0)
        return n;
    p = (size_t)n;
    if (nseq == 0 && p != len)
        return ITS_ZSTD_ESEQUENCES;
    if (nseq > 0) {
        if (p >= len || (src[p] & 3u))
            return ITS_ZSTD_ESEQUENCES;
        unsigned modes = src[p++];
        int r = seq_table(ctx, &ctx->ent.ll, &ctx->pre_ll, modes >> 6, src + p, len - p,
                          ITZ_LL_LOG_MAX, ITZ_LL_CODES);

        if (r < 0)
            return r;
        p += (size_t)r;
        if ((r = seq_table(ctx, &ctx->ent.of, &ctx->pre_of, (modes >> 4) & 3u, src + p, len - p,
                           ITZ_OF_LOG_MAX, ITZ_OF_CODES)) < 0)
            return r;
        p += (size_t)r;
        if ((r = seq_table(ctx, &ctx->ent.ml, &ctx->pre_ml, (modes >> 2) & 3u, src + p, len - p,
                           ITZ_ML_LOG_MAX, ITZ_ML_CODES)) < 0)
            return r;
        p += (size_t)r;
        if (itz_bitr_init(&b, src + p, len - p))
            return ITS_ZSTD_ESEQUENCES;
        if ((r = seq_run(ctx, &b, nseq, out)))
            return r;
    }
    if (ctx->lit_len > (size_t)(out->block_end - out->op))
        return over_limit(out);
    if (ctx->lit_len) {   /* out->op may be NULL (dst NULL, capacity 0) */
        memcpy(out->op, ctx->lit_ptr, ctx->lit_len);
        out->op += ctx->lit_len;
    }
    return 0;
}
