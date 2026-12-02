/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fuzz_its_zstd.c
 * @brief  libFuzzer harness for the IngotTS Zstandard decoder (built with ASan + UBSan by
 *         `make -C ingot its-fuzz`).  The first input byte picks the setup, the rest is the frame:
 *           bit 0  decode with the dictionary named by $ITS_FUZZ_DICT (if set)
 *           bit 1  window limit 2^20 instead of the default
 *           bits 2-3  output buffer: frame content size (capped at 8 MB), 0, 4 KB, or 1 MB
 *         The output buffer is an exact-size heap block, so an overrun is caught.  The same bytes
 *         are also parsed as a dictionary.
 *
 *   ITS_FUZZ_DICT=ingot/build/its_corpus/dict ingot/build/fuzz_its_zstd CORPUS_DIR -max_total_time=N
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "ingot/ingotts/its_zstd.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
int LLVMFuzzerInitialize(int *argc, char ***argv);

static its_zstd_ctx *ctx;
static its_zstd_dict *dict;

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
    const char *path = getenv("ITS_FUZZ_DICT");

    (void)argc;
    (void)argv;
    ctx = its_zstd_ctx_new();
    if (path) {
        FILE *f = fopen(path, "rb");
        static uint8_t buf[1 << 20];
        size_t n = f ? fread(buf, 1, sizeof(buf), f) : 0;

        if (f)
            fclose(f);
        if (!n || its_zstd_dict_new(buf, n, &dict)) {
            fprintf(stderr, "fuzz_its_zstd: cannot load %s\n", path);
            abort();
        }
    }
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    static const size_t caps[4] = {0, 0, 4096, 1 << 20};
    its_zstd_frame_info info;
    its_zstd_dict *d2 = NULL;
    size_t cap, got;

    if (size < 1)
        return 0;
    unsigned mode = data[0];

    data++;
    size--;
    cap = caps[(mode >> 2) & 3];
    if (((mode >> 2) & 3) == 0) {
        cap = 1 << 16;
        if (!its_zstd_frame_header(data, size, &info) && info.content_size <= (8u << 20))
            cap = (size_t)info.content_size;
    }
    uint8_t *dst = malloc(cap ? cap : 1);

    its_zstd_ctx_set_window_log(ctx, (mode & 2) ? 20 : ITS_ZSTD_WINDOW_LOG_MAX);
    its_zstd_decompress(ctx, cap ? dst : NULL, cap, data, size, (mode & 1) ? dict : NULL, &got);
    its_zstd_dict_new(data, size, &d2);
    its_zstd_dict_free(d2);
    free(dst);
    return 0;
}
