/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_writer_match.c
 * @brief  The writer's match-mode state: pools, caches, candidate search, directory tail (see
 *         header).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot_writer_match.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/container/ingot_base.h"
#include "ingot/container/ingot_dirtail.h"
#include "ingot/container/ingot_match_pools.h"
#include "ingot/container/ingot_predict_rules.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_hash.h"

enum {
    MEMBER_ENTRY = 0,
    MEMBER_REF = 1,
    MEMBER_SELF = 2,
    DEFAULT_CANDIDATES = 32,
    MAX_NAME = 2048,
};

static const int DEFAULT_POOL_LAYERS[] = {1, 16};

typedef struct {
    int kind;
    size_t id;        /* entry index or ref index */
    int aligned_only; /* not in the sketch search: exact aligned candidates only */
} pool_member;

/* 3-D roles need format version 5; with max_version 4 only 2-D tensors are roles. */
static int role_allowed(const ingot_encode_options *opt, int ndim) {
    return ndim != 3 || opt->max_version == 0 || opt->max_version >= 5;
}

/* An other-role entry (see ingot_match_pools.h), for the per-layer coding order. */
typedef struct {
    const char *name;
    const ingot_match_role *role;
    size_t entry;
} other_role;

/* Per entry: role, pool (targets only), caches. */
typedef struct {
    int is_target;
    ingot_match_role role;
    size_t other_at;      /* index in the writer's others (other roles) */
    size_t layout_index;
    pool_member *pool;
    uint32_t pool_count;
    size_t *deps;
    uint32_t dep_count;
    uint32_t *used;      /* source refs of the written payload */
    uint32_t used_count;
    int written;
    uint16_t *unit_major; /* transposed copy (column units), else NULL */
    int16_t *sketch;
} entry_info;

/* An external tensor some target's pool names. */
typedef struct {
    ingot_entry e;        /* name, dtype, ndim, shape, source_size, hash (once loaded) */
    ingot_base_tensor t;
    ingot_match_role role;
    uint8_t *data;
    uint16_t *unit_major;
    int16_t *sketch;
    uint32_t pending;     /* targets not yet written that pool it */
} ref_info;

struct ingot_match_writer {
    const ingot_encode_options *opt;
    const ingot_layout *layout;
    const size_t *tensor_entry;
    size_t entry_count;
    entry_info *info;
    ref_info *refs;
    uint32_t ref_count;
    uint32_t ref_capacity;
    other_role *others;   /* every other-role entry in coding order, grouped by layer */
    size_t other_count;
};

static int find_ref(ingot_match_writer *w, const char *name, const ingot_match_role *t,
                    int same_shape, size_t *id) {
    for (uint32_t r = 0; r < w->ref_count; r++)
        if (!strcmp(w->refs[r].e.name, name)) {
            *id = r;
            return 1;
        }
    ingot_base_tensor bt;
    ref_info ri = {0};
    if (!w->opt->refs || ingot_base_set_find(w->opt->refs, name, &bt) ||
        ingot_base_set_shape(w->opt->refs, &bt, &ri.e.ndim, ri.e.shape) ||
        !role_allowed(w->opt, ri.e.ndim) ||
        !ingot_match_role_of(name, bt.dtype, ri.e.ndim, ri.e.shape, &ri.role) ||
        ri.role.unit_len != t->unit_len || (same_shape && ri.role.units != t->units) ||
        bt.size != ri.role.units * ri.role.unit_len * 2)
        return 0;
    if (w->ref_count == w->ref_capacity) {
        uint32_t cap = w->ref_capacity ? 2 * w->ref_capacity : 32;
        ref_info *grown = realloc(w->refs, cap * sizeof(*grown));
        if (!grown)
            return -INGOT_ENOMEM;
        w->refs = grown;
        w->ref_capacity = cap;
    }
    ri.e.name = strdup(name);
    if (!ri.e.name)
        return -INGOT_ENOMEM;
    ri.e.dtype = bt.dtype;
    ri.e.source_size = bt.size;
    ri.t = bt;
    *id = w->ref_count;
    w->refs[w->ref_count++] = ri;
    return 1;
}

/* Pool member k's name: an entry of this file (same unit length), else a ref, else none. */
static int add_member(ingot_match_writer *w, entry_info *ti, const char *name,
                      int same_shape, int aligned_only) {
    size_t at = 0, id = 0;
    if (!name[0])
        return 0;
    if (ingot_layout_find(w->layout, name, &at) == 0) {
        size_t e = w->tensor_entry[at];
        entry_info *m = &w->info[e];
        if (!m->role.is_role || m->role.unit_len != ti->role.unit_len ||
            (same_shape && m->role.units != ti->role.units))
            return 0;
        ti->pool[ti->pool_count++] = (pool_member){MEMBER_ENTRY, e, aligned_only};
        ti->deps[ti->dep_count++] = e;
        return 0;
    }
    int rc = find_ref(w, name, &ti->role, same_shape, &id);
    if (rc == 1) {
        ti->pool[ti->pool_count++] = (pool_member){MEMBER_REF, id, aligned_only};
        w->refs[id].pending++;
        rc = 0;
    }
    return rc;
}

/* Layer order of the other roles: by layer (name up to the number, then the number), then
 * coding order inside the layer. */
static int other_cmp(const void *pa, const void *pb) {
    const other_role *a = pa, *b = pb;
    if (a->role->num_off != b->role->num_off)
        return a->role->num_off < b->role->num_off ? -1 : 1;
    int c = memcmp(a->name, b->name, a->role->num_off);
    if (c)
        return c;
    if (a->role->layer != b->role->layer)
        return a->role->layer < b->role->layer ? -1 : 1;
    return ingot_match_role_before(a->name, a->role, b->name, b->role)   ? -1
           : ingot_match_role_before(b->name, b->role, a->name, a->role) ? 1
                                                                          : 0;
}

static int same_layer(const other_role *a, const other_role *b) {
    return a->role->num_off == b->role->num_off && a->role->layer == b->role->layer &&
           !memcmp(a->name, b->name, a->role->num_off);
}

/* Other target: the earlier other roles of its layer, nearest first. */
static void add_layer_others(ingot_match_writer *w, entry_info *ti) {
    const other_role *self = &w->others[ti->other_at];
    for (size_t j = ti->other_at; j-- > 0 && ti->pool_count < INGOT_MATCH_MAX_SOURCES - 1;) {
        const other_role *o = &w->others[j];
        if (!same_layer(o, self))
            break;
        if (o->role->unit_len != self->role->unit_len ||
            (!w->opt->match_expert_pool && o->role->expert != self->role->expert))
            continue;
        ti->pool[ti->pool_count++] = (pool_member){MEMBER_ENTRY, o->entry, 0};
        ti->deps[ti->dep_count++] = o->entry;
    }
}

static int build_pool(ingot_match_writer *w, size_t e) {
    entry_info *ti = &w->info[e];
    const ingot_layout_tensor *lt = ingot_layout_tensor_at(w->layout, ti->layout_index);
    const int *offs = w->opt->pool_layers ? w->opt->pool_layers : DEFAULT_POOL_LAYERS;
    size_t noff = w->opt->pool_layers ? (size_t)w->opt->pool_layer_count : 2;
    int other = ti->role.rank >= INGOT_MATCH_RANK_OTHER_ROWS;
    char name[MAX_NAME];
    size_t total = ingot_match_pool_names(lt->name, &ti->role, offs, noff, 0, name, sizeof(name));
    size_t room = total + (other ? w->other_count : 0) + 1;
    ti->pool = calloc(room, sizeof(*ti->pool));
    ti->deps = calloc(room, sizeof(*ti->deps));
    if (!ti->pool || !ti->deps)
        return -INGOT_ENOMEM;
    int rc = 0;
    for (size_t k = 0; !rc && k < total && ti->pool_count < INGOT_MATCH_MAX_SOURCES - 1; k++) {
        ingot_match_pool_names(lt->name, &ti->role, offs, noff, k, name, sizeof(name));
        size_t group = ingot_match_pool_group(&ti->role, k);
        int far = group < noff && w->opt->match_search_layers > 0 &&
                  offs[group] > w->opt->match_search_layers;
        rc = add_member(w, ti, name, other && group < noff, far);
    }
    if (!rc && other)
        add_layer_others(w, ti);
    if (ti->role.axis == INGOT_PREDICT_ROWS && !w->opt->match_no_self)
        ti->pool[ti->pool_count++] = (pool_member){MEMBER_SELF, e, 0};
    if (!rc && !ti->pool_count) /* no partner to match against (fused names, first layer) */
        ti->is_target = 0;
    return rc;
}

int ingot_match_writer_create(const ingot_encode_options *opt, const ingot_layout *layout,
                              const size_t *tensor_entry, size_t entry_count,
                              ingot_match_writer **out) {
    ingot_match_writer *w = calloc(1, sizeof(*w));
    if (!w)
        return -INGOT_ENOMEM;
    *w = (ingot_match_writer){.opt = opt, .layout = layout, .tensor_entry = tensor_entry,
                              .entry_count = entry_count};
    w->info = calloc(entry_count ? entry_count : 1, sizeof(*w->info));
    int rc = w->info ? 0 : -INGOT_ENOMEM;
    size_t tensors = ingot_layout_count(layout);
    for (size_t t = 0; !rc && t < tensors; t++) {
        const ingot_layout_tensor *lt = ingot_layout_tensor_at(layout, t);
        entry_info *ti = &w->info[tensor_entry[t]];
        ti->layout_index = t;
        ti->is_target = role_allowed(opt, lt->ndim) &&
                        ingot_match_role_of(lt->name, lt->dtype, lt->ndim, lt->shape, &ti->role);
        if (ti->is_target && ti->role.rank >= INGOT_MATCH_RANK_OTHER_ROWS)
            w->other_count++;
    }
    if (!rc && w->other_count) {
        w->others = calloc(w->other_count, sizeof(*w->others));
        rc = w->others ? 0 : -INGOT_ENOMEM;
    }
    for (size_t t = 0, n = 0; !rc && t < tensors; t++) {
        entry_info *ti = &w->info[tensor_entry[t]];
        if (ti->is_target && ti->role.rank >= INGOT_MATCH_RANK_OTHER_ROWS)
            w->others[n++] = (other_role){ingot_layout_tensor_at(layout, t)->name, &ti->role,
                                          tensor_entry[t]};
    }
    if (!rc && w->other_count) {
        qsort(w->others, w->other_count, sizeof(*w->others), other_cmp);
        for (size_t n = 0; n < w->other_count; n++)
            w->info[w->others[n].entry].other_at = n;
    }
    for (size_t t = 0; !rc && t < tensors; t++)
        if (w->info[tensor_entry[t]].is_target)
            rc = build_pool(w, tensor_entry[t]);
    if (rc) {
        ingot_match_writer_free(w);
        return rc;
    }
    *out = w;
    return 0;
}

int ingot_match_writer_is_target(const ingot_match_writer *w, size_t i) {
    return w && i < w->entry_count && w->info[i].is_target;
}

uint32_t ingot_match_writer_deps(const ingot_match_writer *w, size_t i, const size_t **deps) {
    if (!ingot_match_writer_is_target(w, i))
        return 0;
    *deps = w->info[i].deps;
    return w->info[i].dep_count;
}

/* ---- Caches ---- */

/* Unit-major view of a tensor: data itself for row units, else a transposed copy. */
static int unit_major(const uint8_t *data, const ingot_match_role *r, uint16_t **copy,
                      const uint16_t **view) {
    const uint16_t *src = (const uint16_t *)(const void *)data;
    if (r->axis == INGOT_PREDICT_ROWS) {
        *view = src;
        return 0;
    }
    if (!*copy) { /* stored [H][U] */
        *copy = malloc((size_t)(r->unit_len * r->units) * sizeof(uint16_t));
        if (!*copy)
            return -INGOT_ENOMEM;
        ingot_match_transpose(src, r->unit_len, r->units, *copy);
    }
    *view = *copy;
    return 0;
}

static int sketch_of(const uint16_t *view, const ingot_match_role *r, int threads,
                     int16_t **sketch) {
    if (*sketch)
        return 0;
    *sketch = malloc((size_t)r->units * INGOT_MATCH_SKETCH_DIM * sizeof(int16_t));
    if (!*sketch)
        return -INGOT_ENOMEM;
    return ingot_match_sketch(view, r->units, r->unit_len, threads, *sketch);
}

static int load_ref(ingot_match_writer *w, ref_info *r) {
    if (r->data)
        return 0;
    const uint8_t *buf = NULL;
    int rc = ingot_base_set_load(w->opt->refs, &r->t, &buf);
    if (rc)
        return rc == -INGOT_EUNSUPPORTED ? -INGOT_EBASE : rc;
    r->data = malloc((size_t)r->e.source_size);
    if (!r->data)
        return -INGOT_ENOMEM;
    memcpy(r->data, buf, (size_t)r->e.source_size);
    r->e.hash = ingot_hash64(r->data, (size_t)r->e.source_size);
    return 0;
}

static void ref_drop(ref_info *r) {
    free(r->data);
    free(r->unit_major);
    free(r->sketch);
    r->data = NULL;
    r->unit_major = NULL;
    r->sketch = NULL;
}

void ingot_match_writer_release_entry(ingot_match_writer *w, size_t i) {
    if (!w || i >= w->entry_count)
        return;
    free(w->info[i].unit_major);
    free(w->info[i].sketch);
    w->info[i].unit_major = NULL;
    w->info[i].sketch = NULL;
}

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---- Prepare ---- */

/* Source s of the prepared candidate from pool member m. */
static int prepare_member(ingot_match_writer *w, const pool_member *m, size_t target,
                          const uint8_t *data, const ingot_entry *entries,
                          const uint8_t *const *entry_data, const uint32_t *position,
                          ingot_writer_match *out, ingot_match_pool *pool) {
    int threads = w->opt->threads;
    uint32_t s = out->source_count;
    ingot_match_input *in = &out->src[s];
    int rc = 0;
    if (m->kind == MEMBER_REF) {
        ref_info *r = &w->refs[m->id];
        rc = load_ref(w, r);
        if (!rc)
            rc = unit_major(r->data, &r->role, &r->unit_major, &in->unit_major);
        if (!rc && !m->aligned_only)
            rc = sketch_of(in->unit_major, &r->role, threads, &r->sketch);
        *in = (ingot_match_input){(uint32_t)(w->entry_count + m->id), r->role.axis,
                                  r->role.units, (const uint16_t *)(const void *)r->data,
                                  in->unit_major, 0};
        out->src_entry[s] = &r->e;
        pool[s] = (ingot_match_pool){r->sketch, m->aligned_only ? 0 : r->role.units, 0};
    } else {
        size_t j = m->kind == MEMBER_SELF ? target : m->id;
        entry_info *ei = &w->info[j];
        const uint8_t *bytes = m->kind == MEMBER_SELF ? data : entry_data[j];
        if (!bytes)
            return -INGOT_EINVAL;
        rc = unit_major(bytes, &ei->role, &ei->unit_major, &in->unit_major);
        if (!rc && !m->aligned_only)
            rc = sketch_of(in->unit_major, &ei->role, threads, &ei->sketch);
        int self = m->kind == MEMBER_SELF;
        *in = (ingot_match_input){self ? INGOT_MATCH_SELF_REF : position[j], ei->role.axis,
                                  ei->role.units, (const uint16_t *)(const void *)bytes,
                                  in->unit_major, self};
        out->src_entry[s] = &entries[j];
        pool[s] = (ingot_match_pool){ei->sketch, m->aligned_only ? 0 : ei->role.units, self};
    }
    if (!rc)
        out->source_count++;
    return rc;
}

/* The v3 same-unit partners as extra candidates (slots after the searched ones). */
static void add_rule_candidates(ingot_match_writer *w, size_t target, ingot_writer_match *out,
                                uint32_t searched) {
    ingot_predict_geometry g;
    size_t partner[INGOT_PREDICT_MAX_PARTNERS] = {0};
    entry_info *ti = &w->info[target];
    uint32_t per = out->cand.per_unit;
    for (uint64_t u = 0; u < out->units; u++)
        for (uint32_t j = searched; j < searched + INGOT_PREDICT_MAX_PARTNERS; j++)
            out->cand.source[u * per + j] = 0xFF;
    if (ingot_predict_rule(w->layout, ti->layout_index, &g, partner) != 1 ||
        g.units != out->units)
        return;
    for (uint32_t j = 0; j < g.partner_count && searched + j < per; j++) {
        size_t e = w->tensor_entry[partner[j]];
        uint32_t s = 0;
        while (s < ti->pool_count && !(ti->pool[s].kind == MEMBER_ENTRY && ti->pool[s].id == e))
            s++;
        if (s >= ti->pool_count || s >= out->source_count ||
            out->src[s].axis != INGOT_PREDICT_ROWS)
            continue;
        for (uint64_t u = 0; u < out->units; u++) {
            out->cand.source[u * per + searched + j] = (uint8_t)s;
            out->cand.index[u * per + searched + j] = ingot_predict_map(&g.partner[j], u);
        }
    }
}

/* Exactly scored aligned candidates (slots after the searched and rule ones): unit u of every
 * same-size source (sibling layers keep neuron order), u -+ the twin offset (grown models copy
 * neurons), and the tensor's own rows u - 1, 2, 32, 64, 128, 256 (neighbours, RoPE pairs, the
 * previous heads). The sketch alone misses these: its cosine noise at 128 dimensions is larger
 * than their typical |cos| among ~10^5 pool units. */
static const uint64_t SELF_OFFSETS[] = {1, 2, 32, 64, 128, 256};

static uint32_t aligned_count(const ingot_writer_match *out, uint64_t twin) {
    uint32_t n = sizeof(SELF_OFFSETS) / sizeof(SELF_OFFSETS[0]);
    for (uint32_t s = 0; s < out->source_count; s++)
        if (out->src[s].units == out->units)
            n += out->src[s].self ? (twin ? 1 : 0) : (twin ? 3 : 1);
    return n;
}

static void add_aligned_candidates(ingot_writer_match *out, uint32_t first, uint64_t twin) {
    uint32_t per = out->cand.per_unit;
    for (uint64_t u = 0; u < out->units; u++) {
        uint32_t j = first;
        uint8_t *cs = out->cand.source + u * per;
        uint64_t *ci = out->cand.index + u * per;
        for (uint32_t s = 0; s < out->source_count; s++) {
            if (out->src[s].units != out->units)
                continue;
            int self = out->src[s].self;
            if (!self) {
                cs[j] = (uint8_t)s, ci[j++] = u;
                if (twin)
                    cs[j] = u + twin < out->units ? (uint8_t)s : 0xFF, ci[j++] = u + twin;
            }
            if (twin)
                cs[j] = u >= twin ? (uint8_t)s : 0xFF, ci[j++] = u - twin;
            if (!self)
                continue;
            for (size_t k = 0; k < sizeof(SELF_OFFSETS) / sizeof(SELF_OFFSETS[0]); k++)
                cs[j] = u >= SELF_OFFSETS[k] ? (uint8_t)s : 0xFF, ci[j++] = u - SELF_OFFSETS[k];
        }
        for (; j < per; j++)
            cs[j] = 0xFF;
    }
}

static int search(ingot_match_writer *w, size_t target, const ingot_match_pool *pool,
                  ingot_writer_match *out) {
    entry_info *ti = &w->info[target];
    uint32_t m = w->opt->match_candidates > 0 ? (uint32_t)w->opt->match_candidates
                                              : DEFAULT_CANDIDATES;
    uint64_t twin = w->opt->match_twin_offset > 0 ? (uint64_t)w->opt->match_twin_offset : 0;
    uint32_t per = m + INGOT_PREDICT_MAX_PARTNERS + aligned_count(out, twin);
    ingot_match_candidates found = {m, malloc((size_t)out->units * m),
                                    malloc((size_t)out->units * m * sizeof(uint64_t))};
    out->cand = (ingot_match_candidates){per, malloc((size_t)out->units * per),
                                         malloc((size_t)out->units * per * sizeof(uint64_t))};
    int rc = found.source && found.index && out->cand.source && out->cand.index
                 ? ingot_match_search(ti->sketch, out->units, pool, out->source_count,
                                      w->opt->threads, &found)
                 : -INGOT_ENOMEM;
    for (uint64_t u = 0; !rc && u < out->units; u++) {
        memcpy(out->cand.source + u * per, found.source + u * m, m);
        memcpy(out->cand.index + u * per, found.index + u * m, m * sizeof(uint64_t));
    }
    if (!rc) {
        add_rule_candidates(w, target, out, m);
        add_aligned_candidates(out, m + INGOT_PREDICT_MAX_PARTNERS, twin);
    }
    free(found.source);
    free(found.index);
    return rc;
}

int ingot_match_writer_prepare(ingot_match_writer *w, size_t i, const uint8_t *data,
                               const ingot_entry *entries, const uint8_t *const *entry_data,
                               const uint32_t *position, ingot_writer_match *out) {
    entry_info *ti = &w->info[i];
    *out = (ingot_writer_match){.axis = ti->role.axis, .units = ti->role.units,
                                .unit_len = ti->role.unit_len};
    double t0 = now_seconds();
    ingot_match_pool pool[INGOT_MATCH_MAX_SOURCES];
    int rc = unit_major(data, &ti->role, &ti->unit_major, &out->unit_major);
    if (!rc)
        rc = sketch_of(out->unit_major, &ti->role, w->opt->threads, &ti->sketch);
    for (uint32_t k = 0; !rc && k < ti->pool_count; k++)
        rc = prepare_member(w, &ti->pool[k], i, data, entries, entry_data, position, out, pool);
    double t1 = now_seconds();
    if (!rc)
        rc = search(w, i, pool, out);
    if (getenv("INGOT_MATCH_STATS")) {
        uint64_t searched = 0;
        for (uint32_t s = 0; s < out->source_count; s++)
            searched += pool[s].units;
        fprintf(stderr, "match-time %s prepare %.1f s search %.1f s (%llu x %llu)\n",
                entries[i].name, t1 - t0, now_seconds() - t1,
                (unsigned long long)out->units, (unsigned long long)searched);
    }
    return rc;
}

void ingot_match_writer_done(ingot_writer_match *m) {
    free(m->cand.source);
    free(m->cand.index);
    m->cand.source = NULL;
    m->cand.index = NULL;
}

int ingot_match_writer_note_used(ingot_match_writer *w, size_t i, const uint32_t *refs,
                                 uint32_t n) {
    entry_info *ti = &w->info[i];
    ti->written = 1;
    if (n) {
        ti->used = malloc(n * sizeof(*ti->used));
        if (!ti->used)
            return -INGOT_ENOMEM;
        memcpy(ti->used, refs, n * sizeof(*refs));
        ti->used_count = n;
    }
    for (uint32_t k = 0; k < ti->pool_count; k++)
        if (ti->pool[k].kind == MEMBER_REF && --w->refs[ti->pool[k].id].pending == 0)
            ref_drop(&w->refs[ti->pool[k].id]);
    return 0;
}

/* ---- Tail ---- */

int ingot_match_writer_uses_3d(const ingot_match_writer *w, const ingot_entry *entries,
                               const uint32_t *position) {
    if (!w)
        return 0;
    uint32_t *at = calloc(w->entry_count ? w->entry_count : 1, sizeof(*at));
    if (!at)
        return -INGOT_ENOMEM;
    for (size_t j = 0; j < w->entry_count; j++)
        at[position[j]] = (uint32_t)j;
    int found = 0;
    for (size_t i = 0; !found && i < w->entry_count; i++) {
        const entry_info *ti = &w->info[i];
        found = ti->used_count && entries[i].ndim == 3;
        for (uint32_t s = 0; !found && s < ti->used_count; s++) {
            uint32_t ref = ti->used[s];
            if (ref == INGOT_MATCH_SELF_REF)
                continue;
            found = ref < w->entry_count ? entries[at[ref]].ndim == 3
                                         : w->refs[ref - w->entry_count].e.ndim == 3;
        }
    }
    free(at);
    return found;
}

size_t ingot_match_writer_tail_reserve(const ingot_match_writer *w) {
    size_t n = 8, targets = 0;
    for (uint32_t r = 0; r < w->ref_count; r++)
        n += ingot_dir_tail_ref_size(&w->refs[r].e);
    for (size_t i = 0; i < w->entry_count; i++)
        if (w->info[i].is_target) {
            n += ingot_dir_tail_list_size(w->info[i].pool_count);
            targets++;
        }
    return targets ? (n + 7) & ~(size_t)7 : 0;
}

int ingot_match_writer_tail_write(const ingot_match_writer *w, const uint32_t *position,
                                  uint8_t *out, size_t size) {
    size_t lists = 0;
    for (size_t i = 0; i < w->entry_count; i++)
        lists += w->info[i].used_count > 0;
    ingot_entry *refs = calloc(w->ref_count ? w->ref_count : 1, sizeof(*refs));
    uint32_t *entry = calloc(lists ? lists : 1, sizeof(*entry));
    uint32_t *count = calloc(lists ? lists : 1, sizeof(*count));
    const uint32_t **src = calloc(lists ? lists : 1, sizeof(*src));
    int rc = refs && entry && count && src ? 0 : -INGOT_ENOMEM;
    for (uint32_t r = 0; !rc && r < w->ref_count; r++) {
        refs[r] = w->refs[r].e;
    }
    size_t l = 0;
    for (size_t i = 0; !rc && i < w->entry_count; i++) {
        if (!w->info[i].used_count)
            continue;
        entry[l] = position[i];
        count[l] = w->info[i].used_count;
        src[l++] = w->info[i].used;
    }
    if (!rc)
        rc = ingot_dir_tail_write(refs, w->ref_count, entry, count, src, (uint32_t)lists, out,
                                  size);
    free(refs);
    free(entry);
    free(count);
    free(src);
    return rc;
}

void ingot_match_writer_free(ingot_match_writer *w) {
    if (!w)
        return;
    for (size_t i = 0; w->info && i < w->entry_count; i++) {
        free(w->info[i].pool);
        free(w->info[i].deps);
        free(w->info[i].used);
        free(w->info[i].unit_major);
        free(w->info[i].sketch);
    }
    for (uint32_t r = 0; r < w->ref_count; r++) {
        free(w->refs[r].e.name);
        ref_drop(&w->refs[r]);
    }
    free(w->refs);
    free(w->others);
    free(w->info);
    free(w);
}
