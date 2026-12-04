/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fuzz_its_shard.c
 * @brief  libFuzzer harness for the IngotTS v2 container (built with ASan + UBSan by
 *         `make -C ingot its2-fuzz`).  The input is used three ways:
 *           1. a sealed shard (v1 or v2): open in memory, verify, decode every block
 *           2. an open shard: header parse, then the crash-recovery frame walk
 *           3. one block: its_block_decode with the frame's own content size (capped at 1 MiB)
 *         with the golden raw and formatted dictionaries from $ITS_FUZZ_DATA (ingot/tests/data)
 *         offered to the shard opener, and the first input byte choosing the block's dictionary.
 *         Every output buffer is an exact-size heap block, so an overrun is caught.
 *
 *   ITS_FUZZ_DATA=ingot/tests/data ingot/build/fuzz_its_shard CORPUS_DIR -max_total_time=N
 *   (seed the corpus with ingot/tests/data/its_golden_v*.its)
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/ingotts/its_container_internal.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
int LLVMFuzzerInitialize(int *argc, char ***argv);

static its_zstd_ctx *ctx;
static its_dict *dicts[2];
static uint8_t *scratch;

static its_dict *load(const char *dir, const char *name, int kind)
{
    char path[1024];
    static uint8_t buf[1 << 16];
    its_dict *d = NULL;
    FILE *f = NULL;
    size_t n = 0;

    snprintf(path, sizeof(path), "%s/%s", dir, name);
    f = fopen(path, "rb");
    if (!f)
        return NULL;
    n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    if (its_dict_new(buf, n, kind, -1, &d) != 0)
        return NULL;
    return d;
}

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
    const char *dir = getenv("ITS_FUZZ_DATA");

    (void)argc;
    (void)argv;
    ctx = its_zstd_ctx_new();
    scratch = malloc(ITS_BLOCK_MAX);
    if (dir) {
        dicts[0] = load(dir, "its_golden_raw.dict", ITS_DICT_RAW);
        dicts[1] = load(dir, "its_golden_zstd.dict", ITS_DICT_ZSTD);
    }
    return 0;
}

static void as_sealed(const uint8_t *data, size_t size)
{
    its_shard *s = NULL;
    its_shard_meta m;
    char err[128];

    if (its_shard_open_mem(data, size, dicts, 2, &s, err, sizeof(err)) != 0)
        return;
    its_shard_info(s, &m);
    for (uint32_t i = 0; i < m.n_blocks; i++) {
        its_block_ref b;
        if (its_shard_block(s, i, &b) != 0 || b.usize > (1u << 20))
            continue;
        uint8_t *out = malloc(b.usize ? b.usize : 1);
        its_shard_decode(s, ctx, i, b.usize ? out : NULL, b.usize);
        free(out);
    }
    its_shard_verify(s, ctx, scratch, ITS_BLOCK_MAX);
    its_shard_close(s);
}

static void as_open(const uint8_t *data, size_t size)
{
    its_header h;
    its_entry *e = NULL;
    uint32_t n = 0;
    uint64_t end = 0;
    const its_dict *d = NULL;

    if (its_header_parse(data, size, &h) != 0 || h.major != 2)
        return;
    for (int k = 0; k < 2; k++)
        if (dicts[k] && its_dict_match(dicts[k], h.dict_kind, h.dict_id, h.dict_sha256) == 0)
            d = dicts[k];
    if (its_open_walk(data, size, &h, d, ctx, scratch, &e, &n, &end) == 0 && end > size)
        abort();   /* the walk may never claim bytes past the end */
    free(e);
}

static void as_block(const uint8_t *data, size_t size)
{
    its_zstd_frame_info fi;

    if (size < 2 || its_zstd_frame_header(data + 1, size - 1, &fi) != 0 || fi.skippable ||
        fi.content_size > (1u << 20))
        return;
    size_t usize = (size_t)fi.content_size;
    uint8_t *out = malloc(usize ? usize : 1);
    its_block_decode(ctx, data + 1, size - 1, data[0] % 3 ? dicts[data[0] % 3 - 1] : NULL,
                     usize ? out : NULL, usize);
    free(out);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    as_sealed(data, size);
    as_open(data, size);
    as_block(data, size);
    return 0;
}
