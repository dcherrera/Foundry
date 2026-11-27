/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_match_pools.c
 * @brief  Layer roles and match pools by tensor name (see header).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot_match_pools.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const struct {
    const char *suffix;
    int rank;
    ingot_predict_axis axis;
} ROLES[INGOT_MATCH_ROLE_SUFFIXES] = {
    {".mlp.gate_proj.weight", 0, INGOT_PREDICT_ROWS},
    {".mlp.up_proj.weight", 1, INGOT_PREDICT_ROWS},
    {".mlp.down_proj.weight", 2, INGOT_PREDICT_COLS},
    {".self_attn.q_proj.weight", 3, INGOT_PREDICT_ROWS},
    {".linear_attn.in_proj_qkv.weight", 3, INGOT_PREDICT_ROWS},
    {".self_attn.k_proj.weight", 4, INGOT_PREDICT_ROWS},
    {".self_attn.v_proj.weight", 5, INGOT_PREDICT_ROWS},
    {".linear_attn.in_proj_z.weight", 6, INGOT_PREDICT_ROWS},
    {".linear_attn.in_proj_a.weight", 7, INGOT_PREDICT_ROWS},
    {".linear_attn.in_proj_b.weight", 8, INGOT_PREDICT_ROWS},
    {".self_attn.o_proj.weight", 9, INGOT_PREDICT_COLS},
    {".linear_attn.out_proj.weight", 9, INGOT_PREDICT_COLS},
};

static const char *const ANCHORS[] = {"layers", "blocks", "h", "layer"};
static const char *const WRITER_KEYS[] = {".down_proj.weight", ".o_proj.weight",
                                          ".out_proj.weight", ".w2.weight", ".c_proj.weight",
                                          ".wo.weight"};
static const char EXPERTS[] = ".experts.";

/* The last "A.<digits>." (A an anchor starting the name or following a '.'): offsets of A and of
 * the digits, the layer number, and the '.' that ends it. */
static int find_anchor(const char *name, size_t *at, size_t *num, size_t *key, long *layer) {
    int found = 0;
    for (size_t a = 0; a < sizeof(ANCHORS) / sizeof(ANCHORS[0]); a++) {
        size_t n = strlen(ANCHORS[a]);
        for (const char *p = strstr(name, ANCHORS[a]); p; p = strstr(p + 1, ANCHORS[a])) {
            if ((p != name && p[-1] != '.') || p[n] != '.')
                continue;
            const char *d = p + n + 1;
            char *end = NULL;
            long v = strtol(d, &end, 10);
            if (!isdigit((unsigned char)*d) || *end != '.')
                continue;
            if (!found || (size_t)(p - name) > *at) {
                *at = (size_t)(p - name);
                *num = (size_t)(d - name);
                *key = (size_t)(end - name);
                *layer = v;
                found = 1;
            }
        }
    }
    return found;
}

static int ends_with(const char *s, const char *tail) {
    size_t n = strlen(s), m = strlen(tail);
    return n >= m && !strcmp(s + n - m, tail);
}

static long expert_of(const char *key) {
    const char *p = strstr(key, EXPERTS);
    if (!p)
        return -1;
    const char *d = p + sizeof(EXPERTS) - 1;
    char *end = NULL;
    long v = strtol(d, &end, 10);
    return !isdigit((unsigned char)*d) || *end != '.' ? -1 : v;
}

int ingot_match_role_of(const char *name, ingot_dtype dtype, int ndim, const uint64_t *shape,
                        ingot_match_role *out) {
    if (!name || dtype != INGOT_DTYPE_BF16 || (ndim != 2 && ndim != 3) || !shape[0] || !shape[1] ||
        (ndim == 3 && !shape[2]))
        return 0;
    if (ndim == 3 && (shape[2] < INGOT_MATCH_3D_MIN_UNIT_LEN ||
                      shape[0] * shape[1] < INGOT_MATCH_3D_MIN_UNITS))
        return 0;
    size_t at, num, key;
    long layer;
    if (!find_anchor(name, &at, &num, &key, &layer))
        return 0;
    int rank = -1;
    ingot_predict_axis axis = INGOT_PREDICT_ROWS;
    for (size_t k = 0; ndim == 2 && k < INGOT_MATCH_ROLE_SUFFIXES; k++)
        if (!strcmp(name + key, ROLES[k].suffix)) {
            rank = ROLES[k].rank;
            axis = ROLES[k].axis;
            break;
        }
    long expert = -1;
    if (rank < 0) {
        for (size_t k = 0; ndim == 2 && k < sizeof(WRITER_KEYS) / sizeof(WRITER_KEYS[0]); k++)
            if (ends_with(name + key, WRITER_KEYS[k]))
                axis = INGOT_PREDICT_COLS;
        rank = axis == INGOT_PREDICT_ROWS ? INGOT_MATCH_RANK_OTHER_ROWS
                                          : INGOT_MATCH_RANK_OTHER_COLS;
        expert = expert_of(name + key);
    }
    int rows = axis == INGOT_PREDICT_ROWS;
    uint64_t row_units = ndim == 3 ? shape[0] * shape[1] : shape[0];
    uint64_t row_len = ndim == 3 ? shape[2] : shape[1];
    *out = (ingot_match_role){.is_role = 1, .prefix_len = at, .num_off = num, .key_off = key,
                              .layer = layer, .expert = expert, .rank = rank, .axis = axis,
                              .units = rows ? row_units : shape[1],
                              .unit_len = rows ? row_len : shape[0]};
    return 1;
}

int ingot_match_role_before(const char *a_name, const ingot_match_role *a, const char *b_name,
                            const ingot_match_role *b) {
    if (a->rank != b->rank)
        return a->rank < b->rank;
    if (a->rank < INGOT_MATCH_RANK_OTHER_ROWS)
        return 0;
    if (a->expert != b->expert)
        return a->expert < b->expert;
    return strcmp(a_name + a->key_off, b_name + b->key_off) < 0;
}

size_t ingot_match_pool_group(const ingot_match_role *t, size_t k) {
    return t->rank < INGOT_MATCH_RANK_OTHER_ROWS ? k / INGOT_MATCH_ROLE_SUFFIXES : k;
}

/* Known target: for each offset (layer L - o) every known suffix, then layer L's known suffixes
 * ranked below the target. Other target: for each offset its own KEY, then layer L's known
 * suffixes. Index k walks that list. */
size_t ingot_match_pool_names(const char *target_name, const ingot_match_role *t,
                              const int *offsets, size_t offset_count, size_t k, char *name,
                              size_t name_size) {
    int known = t->rank < INGOT_MATCH_RANK_OTHER_ROWS;
    size_t per = INGOT_MATCH_ROLE_SUFFIXES;
    size_t total = known ? (offset_count + 1) * per : offset_count + per;
    if (!t->is_role || k >= total || offset_count > INGOT_MATCH_MAX_POOL_LAYERS)
        return 0;
    size_t group = known ? k / per : k < offset_count ? k : offset_count;
    size_t s = known ? k % per : k - offset_count;
    long layer = t->layer;
    const char *tail = known ? ROLES[s].suffix : target_name + t->key_off;
    if (group < offset_count) {
        layer -= offsets[group];
        if (offsets[group] <= 0 || layer < 0) {
            name[0] = '\0';
            return total;
        }
    } else {
        tail = ROLES[s].suffix;
        if (ROLES[s].rank >= t->rank) {
            name[0] = '\0';
            return total;
        }
    }
    int n = snprintf(name, name_size, "%.*s%ld%s", (int)t->num_off, target_name, layer, tail);
    if (n < 0 || (size_t)n >= name_size)
        name[0] = '\0';
    return total;
}
