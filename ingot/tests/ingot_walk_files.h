/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_walk_files.h
 * @brief  Test helpers for the match walk (ingot_cuda_walk.h): a synthetic multi-layer model
 *         whose match tensors chain (self rows across blocks, the previous layer, earlier roles,
 *         column units), and a walk plan of a .ingot: its match entries in payload order, each
 *         source as a walk index or an entry decoded before the walk, grouped into batches
 *         (one per layer, or the whole file).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_INGOT_WALK_FILES_H
#define FOUNDRY_INGOT_WALK_FILES_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/codec/ingot_match.h"
#include "ingot/codec/ingot_tensor_codec.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_writer.h"
#include "ingot/core/ingot_bf16.h"
#include "ingot/core/ingot_error.h"
#include "ingot/cuda/ingot_cuda_walk.h"
#include "ingot/tests/ingot_test_files.h"
#include "safetensors/safetensors.h"

enum { WALK_LAYERS = 4, WALK_I = 1536, WALK_H = 400 }; /* 400-weight rows straddle blocks */

static inline double walk_val(uint16_t w) { return (double)ingot_bf16_to_f32(w); }
static inline uint16_t walk_bf(double v) { return ingot_f32_to_bf16((float)v); }

/* Layer L: gate rows from layer L-1's gate (shifted) and their own row u - 3 (self, so later
 * blocks read earlier ones), up from gate, down (columns) from gate and up. */
static inline int walk_write_synthetic(const char *st_path, const char *ingot_path) {
    const size_t gn = (size_t)WALK_I * WALK_H;
    uint16_t *g[WALK_LAYERS], *u[WALK_LAYERS], *d[WALK_LAYERS];
    test_rng = 4242;
    for (int L = 0; L < WALK_LAYERS; L++) {
        g[L] = malloc(gn * 2), u[L] = malloc(gn * 2), d[L] = malloc(gn * 2);
        for (size_t r = 0; r < WALK_I; r++)
            for (size_t h = 0; h < WALK_H; h++) {
                double v = 0.02 * test_gauss();
                if (L)
                    v += 0.8 * walk_val(g[L - 1][((r + 7) % WALK_I) * WALK_H + h]);
                if (r >= 3)
                    v += 0.5 * walk_val(g[L][(r - 3) * WALK_H + h]);
                g[L][r * WALK_H + h] = walk_bf(v);
                u[L][r * WALK_H + h] = walk_bf(0.6 * walk_val(g[L][r * WALK_H + h]) +
                                               0.01 * test_gauss());
            }
        for (size_t h = 0; h < WALK_H; h++)
            for (size_t c = 0; c < WALK_I; c++)
                d[L][h * WALK_I + c] = walk_bf(0.3 * walk_val(g[L][c * WALK_H + h]) +
                                               0.3 * walk_val(u[L][c * WALK_H + h]) +
                                               0.004 * test_gauss());
    }
    int64_t s_gu[2] = {WALK_I, WALK_H}, s_d[2] = {WALK_H, WALK_I};
    fs_writer *w = fs_writer_new();
    char name[96];
    for (int L = 0; L < WALK_LAYERS; L++) {
        snprintf(name, sizeof(name), "m.layers.%d.mlp.down_proj.weight", L);
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_d, 2, d[L]);
        snprintf(name, sizeof(name), "m.layers.%d.mlp.gate_proj.weight", L);
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_gu, 2, g[L]);
        snprintf(name, sizeof(name), "m.layers.%d.mlp.up_proj.weight", L);
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_gu, 2, u[L]);
    }
    int rc = fs_writer_save(w, st_path) ? 0 : -1;
    fs_writer_free(w);
    for (int L = 0; L < WALK_LAYERS; L++)
        free(g[L]), free(u[L]), free(d[L]);
    ingot_encode_options opt = {.threads = 4, .self_check = 1};
    return rc ? rc : ingot_encode_file(st_path, ingot_path, &opt, NULL);
}

/** A file's match entries and what their sources are. */
typedef struct {
    size_t n;                    /* match entries (payload order) */
    size_t *entry;               /* [n] */
    uint32_t (*src)[INGOT_MATCH_MAX_SOURCES]; /* entry index of each source (self: own) */
    uint32_t *nsrc;
    uint32_t *batch;             /* [n]: batch of each entry (layer order, or 0) */
    uint32_t batches;
    size_t nres;                 /* non-match entries some match entry reads */
    size_t *res;
} walk_plan;

/* The layer number in a tensor name (".layers.N." / ".blocks.N." / ".h.N."), or -1. */
static inline long walk_layer(const char *name) {
    const char *keys[] = {".layers.", ".blocks.", ".h."};
    for (int k = 0; k < 3; k++) {
        const char *at = strstr(name, keys[k]);
        if (at)
            return strtol(at + strlen(keys[k]), NULL, 10);
    }
    return -1;
}

static inline void walk_plan_free(walk_plan *pl) {
    free(pl->entry), free(pl->src), free(pl->nsrc), free(pl->batch), free(pl->res);
    memset(pl, 0, sizeof(*pl));
}

/* Plan a file's walk. by_layer: one batch per run of entries with the same layer number.
 * @return 0, -INGOT_EUNSUPPORTED (external refs: decode the earlier shards first) or an error */
static inline int walk_plan_build(const ingot_reader *r, int by_layer, walk_plan *pl) {
    memset(pl, 0, sizeof(*pl));
    size_t count = ingot_reader_count(r);
    pl->entry = calloc(count + 1, sizeof(size_t));
    pl->src = calloc(count + 1, sizeof(*pl->src));
    pl->nsrc = calloc(count + 1, sizeof(uint32_t));
    pl->batch = calloc(count + 1, sizeof(uint32_t));
    pl->res = calloc(count + 1, sizeof(size_t));
    uint8_t *is_res = calloc(count + 1, 1);
    int rc = pl->entry && pl->src && pl->nsrc && pl->batch && pl->res && is_res ? 0 : -INGOT_ENOMEM;
    long last_layer = -2;
    for (size_t i = 0; !rc && i < count; i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        if (e->mode != INGOT_MODE_MATCH)
            continue;
        uint64_t size = 0, rows, cols, used = 0;
        const uint8_t *pay = ingot_reader_payload(r, i, &size);
        ingot_entry_rows_cols(e, &rows, &cols);
        ingot_match_decoder *dec = NULL;
        rc = ingot_match_decoder_open(rows, cols, pay + INGOT_PAYLOAD_FRAME_BYTES,
                                      size - INGOT_PAYLOAD_FRAME_BYTES, &dec, &used);
        if (rc)
            break;
        const ingot_match_params *p = ingot_match_decoder_params(dec);
        size_t k = pl->n++;
        pl->entry[k] = i;
        pl->nsrc[k] = p->source_count;
        for (uint32_t s = 0; !rc && s < p->source_count; s++) {
            uint32_t ref = p->source[s].ref;
            if (p->source[s].self) {
                pl->src[k][s] = (uint32_t)i;
            } else if (ref >= count) {
                rc = -INGOT_EUNSUPPORTED;
            } else {
                pl->src[k][s] = ref;
                if (ingot_reader_entry(r, ref)->mode != INGOT_MODE_MATCH && !is_res[ref]) {
                    is_res[ref] = 1;
                    pl->res[pl->nres++] = ref;
                }
            }
        }
        ingot_match_decoder_close(dec);
        long layer = by_layer ? walk_layer(e->name) : 0;
        if (k && layer != last_layer)
            pl->batches++;
        pl->batch[k] = pl->batches;
        last_layer = layer;
    }
    pl->batches += pl->n ? 1 : 0;
    free(is_res);
    if (rc)
        walk_plan_free(pl);
    return rc;
}

/* Position of entry i in the plan, or SIZE_MAX. */
static inline size_t walk_plan_find(const walk_plan *pl, size_t i) {
    for (size_t k = 0; k < pl->n; k++)
        if (pl->entry[k] == i)
            return k;
    return (size_t)-1;
}

#endif /* FOUNDRY_INGOT_WALK_FILES_H */
