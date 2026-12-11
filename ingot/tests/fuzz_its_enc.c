/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fuzz_its_enc.c
 * @brief  libFuzzer harness for the IngotTS encoder (ASan + UBSan; `make -C ingot its-enc-fuzz`).
 *         The input is a program that builds content and its parse together: a control byte gives
 *         a literal count (literal bytes come from the input) and whether a match follows; a match
 *         takes a length and an offset into the history (frame so far + dictionary), or a recent
 *         offset.  The entropy stage writes the frame (format blocks at a cut chosen by the input),
 *         which must be no bigger than raw blocks with the same cuts and decode, in our decoder,
 *         back to the content.  The first byte picks no dictionary, the golden raw one, or the
 *         golden formatted one; with its top bit set the rest of the input is instead one block
 *         for level 1 or (bit 5) level 2 (its_enc_block, one context for both), checked the same
 *         way through its_block_decode (bit 6 with a dictionary: the block splices in slices of the
 *         dictionary's content, so the encoder matches into it).
 *
 *   ITS_FUZZ_DATA=ingot/tests/data ingot/build/fuzz_its_enc CORPUS_DIR -max_total_time=N
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/ingotts/its_enc_internal.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
int LLVMFuzzerInitialize(int *argc, char ***argv);

#define CONTENT_MAX (3 * ITS_FORMAT_BLOCK + 1000)

static its_zstd_ctx *dctx;
static itse_ctx *ectx;
static its_enc *enc1;
static its_dict *dicts[2];
static uint8_t *content, *back, *frame;
static its_seq *seqs;

static its_dict *load(const char *dir, const char *name, int kind)
{
    static uint8_t buf[1 << 16];
    char path[1024];
    its_dict *d = NULL;
    size_t n = 0;
    FILE *f = NULL;

    snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (!(f = fopen(path, "rb")))
        return NULL;
    n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    return its_dict_new(buf, n, kind, ITS_LEVEL_HIGH, &d) == 0 ? d : NULL;
}

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
    const char *dir = getenv("ITS_FUZZ_DATA");

    (void)argc;
    (void)argv;
    dctx = its_zstd_ctx_new();
    ectx = itse_ctx_new();
    enc1 = its_enc_new(ITS_LEVEL_HIGH, CONTENT_MAX);
    content = malloc(CONTENT_MAX);
    back = malloc(CONTENT_MAX);
    frame = malloc(its_enc_bound(CONTENT_MAX) + 64);
    seqs = malloc((CONTENT_MAX / 3 + 8) * sizeof(*seqs));
    if (dir) {
        dicts[0] = load(dir, "its_golden_raw.dict", ITS_DICT_RAW);
        dicts[1] = load(dir, "its_golden_zstd.dict", ITS_DICT_ZSTD);
    }
    return 0;
}

static uint32_t take(const uint8_t *d, size_t size, size_t *at, unsigned bytes)
{
    uint32_t v = 0;

    for (unsigned k = 0; k < bytes; k++)
        v = v << 8 | (*at < size ? d[(*at)++] : 0);
    return v;
}

/* Content from the input after two bytes and slices of the dictionary's content: per step a control
 * byte, up to 32 input bytes, then 5-132 bytes of the content from an offset the input picks.
 * @return the content length */
static size_t splice(const uint8_t *data, size_t size, const its_dict *dict)
{
    const uint8_t *dc = dict->zd->content;
    size_t dlen = dict->zd->content_len, at = 2, n = 0;

    while (at < size && n < CONTENT_MAX - 200) {
        uint32_t c = take(data, size, &at, 1), off = take(data, size, &at, 2);
        size_t len = 5 + (c >> 1 & 127);

        for (uint32_t i = 0; i < (c & 1) * 32 && at < size; i++)
            content[n++] = data[at++];
        for (size_t i = 0; i < len && dlen; i++)
            content[n++] = dc[(off + i) % dlen];
    }
    return n;
}

/* The input after two bytes as one level-1 block (level 2 with data[0] bit 5; one context serves
 * both, so levels alternate on it), or (bit 6, with a dictionary) spliced with dictionary
 * slices. */
static int level1(const uint8_t *data, size_t size)
{
    int level = data[0] & 0x20 ? ITS_LEVEL_HIGH : ITS_LEVEL_FAST;
    const its_dict *dict = data[0] % 3 ? dicts[data[0] % 3 - 1] : NULL;
    const uint8_t *src = data + 2;
    size_t n = size - 2 < CONTENT_MAX ? size - 2 : CONTENT_MAX;

    if ((data[0] & 0x40) && dict) {
        n = splice(data, size, dict);
        src = content;
    }
    int64_t flen = its_enc_block(enc1, src, n, dict, level, frame, its_enc_bound(n));
    int r = flen > 0 ? its_block_decode(dctx, frame, (size_t)flen, dict, back, n) : (int)flen;

    if (flen <= 0 || (size_t)flen > its_enc_bound(n) || r || memcmp(back, src, n)) {
        fprintf(stderr, "fuzz_its_enc: level %d, %zu bytes: frame %lld, decode %s\n", level, n,
                (long long)flen, its_error_name(r));
        abort();
    }
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    itse_parse_block blocks[8];
    uint32_t recent[3] = {1, 4, 8};
    size_t at = 2, n = 0, ns = 0, nb = 0, block_start = 0;
    uint32_t pending = 0;

    if (size < 2)
        return 0;
    if (data[0] & 0x80)
        return level1(data, size);
    const its_dict *dict = data[0] % 3 ? dicts[data[0] % 3 - 1] : NULL;
    size_t dlen = dict ? dict->zd->content_len : 0, cut = 1 + (size_t)data[1] * 997;

    if (cut > ITS_FORMAT_BLOCK)
        cut = ITS_FORMAT_BLOCK;
    blocks[0] = (itse_parse_block){0, seqs, 0};
    while (at < size && n < CONTENT_MAX - 300 && nb < 7) {
        uint32_t c = take(data, size, &at, 1), ll = c & 31;

        for (uint32_t i = 0; i < ll && n - block_start < cut; i++, pending++)
            content[n++] = (uint8_t)take(data, size, &at, 1);
        if (ll == 0 && n - block_start < cut) {
            content[n++] = (uint8_t)c;      /* progress even without literals */
            pending++;
        }
        size_t room = cut - (n - block_start);

        if (room > CONTENT_MAX - n)
            room = CONTENT_MAX - n;

        if ((c & 32) && room >= 3) {
            uint32_t ml = 3 + take(data, size, &at, c & 64 ? 2 : 1), off;

            off = c & 128 ? recent[take(data, size, &at, 1) % 3]
                          : 1 + take(data, size, &at, 3) % (uint32_t)(n + dlen);
            if (off > n + dlen)
                off = (uint32_t)(n + dlen);
            if (ml > room)
                ml = (uint32_t)room;
            for (uint32_t i = 0; i < ml; i++, n++)
                content[n] = n >= off ? content[n - off] : dict->zd->content[dlen - (off - n)];
            seqs[ns++] = (its_seq){pending, ml, off};
            pending = 0;
            blocks[nb].nseq++;
            if (off != recent[0]) {
                recent[2] = recent[1];
                recent[1] = recent[0];
                recent[0] = off;
            }
        }
        if (n - block_start == cut) {      /* close the block; pending literals trail it */
            blocks[nb++].len = cut;
            block_start = n;
            pending = 0;
            blocks[nb] = (itse_parse_block){0, seqs + ns, 0};
        }
    }
    if (n > block_start) {
        blocks[nb].len = n - block_start;
        nb++;
    }
    size_t cap = its_enc_bound(n) + 64, got = 0;
    int64_t flen = itse_frame(ectx, content, n, dict, blocks, nb, frame, cap);

    /* Never over level 0 with the same cuts (its_enc_bound assumes 128 KiB cuts). */
    if (flen < 0 || (size_t)flen > 17 + 3 * (nb ? nb : 1) + n) {
        fprintf(stderr, "fuzz_its_enc: %zu bytes in %zu blocks: frame %lld\n", n, nb, (long long)flen);
        abort();
    }
    int r = its_zstd_decompress(dctx, back, n, frame, (size_t)flen, dict ? dict->zd : NULL, &got);

    if (r || got != n || memcmp(back, content, n)) {
        fprintf(stderr, "fuzz_its_enc: %zu bytes in %zu blocks: decode %s, %zu bytes\n", n, nb,
                its_zstd_error_name(r), got);
        abort();
    }
    return 0;
}
