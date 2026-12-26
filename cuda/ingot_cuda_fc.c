/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_cuda_fc.c
 * @brief  Coded MoE experts decoded on demand through fc_cuda (see header).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "cuda/ingot_cuda_fc.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/core/ingot_error.h"
#include "ingot/cuda/ingot_cuda_image.h"

#ifndef INGOT_REPO /* ingot_version.h, through ingot_error.h: only the Ingot repo has it */
#error "ingot/ resolved to Foundry's frozen copy: put -Ithird_party/ingot before -I."
#endif

enum { STAGE_BYTES = 16u << 20 }; /* one pinned staging buffer (two of them) */

/** A grow-only device buffer. */
typedef struct {
    fc_buffer *b;
    size_t cap;
} scratch;

struct ingot_fc {
    fc_cuda_ctx *ctx;
    fc_module *mod;
    scratch image, status, out;   /* ingot_fc_decode / _to_host: reused across tensors */
    fc_buffer *params;
    uint8_t *stage[2];            /* pinned staging (NULL: blocking pageable copies) */
    fc_event *ev[2];
    int staged[2];                /* a copy through stage[i] may be in flight */
    ingot_fc_stats stats;
};

/** One matrix: its image and status on the device. */
typedef struct {
    fc_buffer *image;
    fc_buffer *status;
    uint64_t block_count;
    uint32_t blocks_per_group;
    uint32_t shared;
} fc_matrix;

struct ingot_fc_experts {
    ingot_fc *k;
    fc_matrix m[INGOT_FC_MATRICES];
    fc_buffer *map;
    fc_buffer *list;    /* [ring_slots] (group, slot) pairs, written by the route */
    fc_buffer *count;   /* u32: the last step's distinct coded experts */
    fc_buffer *params;  /* [ring_slots][3] ingot_cuda_params: row n - 1 decodes n pairs of
                           gate, up and down in one ingot_cuda_plain_y launch */
    uint32_t n_expert, ring, ring_slots;
    uint64_t device_bytes;
};

int ingot_fc_open(fc_cuda_ctx *ctx, const char *ptx, ingot_fc **out) {
    if (!ptx)
        ptx = fc_ptx_ingot_decode();
    if (!ptx)
        return -INGOT_EIO;
    ingot_fc *k = calloc(1, sizeof(*k));
    if (!k)
        return -INGOT_ENOMEM;
    k->ctx = ctx;
    k->mod = fc_module_load_ctx(ctx, ptx);
    if (!k->mod || !fc_module_has(k->mod, "ingot_cuda_plain_y") ||
        !fc_module_has(k->mod, "ingot_cuda_route")) {
        ingot_fc_close(k);
        return -INGOT_EIO;
    }
    *out = k;
    return 0;
}

void ingot_fc_close(ingot_fc *k) {
    if (!k)
        return;
    fc_buffer_free(k->image.b);
    fc_buffer_free(k->status.b);
    fc_buffer_free(k->out.b);
    fc_buffer_free(k->params);
    for (int i = 0; i < 2; i++) {
        if (k->staged[i])
            fc_event_sync(k->ev[i]);
        fc_event_free(k->ev[i]);
        fc_host_free(k->ctx, k->stage[i]);
    }
    fc_module_free(k->mod);
    free(k);
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

void ingot_fc_get_stats(const ingot_fc *k, ingot_fc_stats *out) {
    if (k && out)
        *out = k->stats;
}

void ingot_fc_trim(ingot_fc *k) {
    if (!k)
        return;
    scratch *all[3] = {&k->image, &k->status, &k->out};
    for (int i = 0; i < 3; i++) {
        fc_buffer_free(all[i]->b);
        all[i]->b = NULL;
        all[i]->cap = 0;
    }
}

/* s holds at least n bytes (contents not kept). 0 or -INGOT_ENOMEM. */
static int scratch_fit(fc_cuda_ctx *ctx, scratch *s, size_t n) {
    if (s->b && s->cap >= n)
        return 0;
    fc_buffer_free(s->b);
    s->cap = 0;
    s->b = fc_buffer_alloc_ctx(ctx, n ? n : 1);
    if (!s->b)
        return -INGOT_ENOMEM;
    s->cap = n;
    return 0;
}

/* Pinned staging and its events, on first use; 0 when unavailable (blocking copies then). */
static int stage_ready(ingot_fc *k) {
    for (int i = 0; i < 2; i++) {
        if (!k->stage[i])
            k->stage[i] = fc_host_alloc(k->ctx, STAGE_BYTES);
        if (!k->ev[i])
            k->ev[i] = fc_event_create_ctx(k->ctx);
    }
    return k->stage[0] && k->stage[1] && k->ev[0] && k->ev[1];
}

/* Wait for stage i's last copy. */
static void stage_wait(ingot_fc *k, int i) {
    if (k->staged[i])
        fc_event_sync(k->ev[i]);
    k->staged[i] = 0;
}

/* Host bytes to dst (device) at byte at, through the two pinned buffers: the memcpy of a chunk
 * overlaps the DMA of the one before. Queued on the die's stream (ordered before later launches). */
static int put(ingot_fc *k, fc_buffer *dst, size_t at, const uint8_t *src, size_t n) {
    if (!stage_ready(k)) {
        fc_buffer *v = at ? fc_buffer_offset_view(dst, at) : dst;
        if (!v)
            return -INGOT_EIO;
        fc_buffer_from_cpu_n(v, src, n);
        if (at)
            fc_buffer_free_view(v);
        return 0;
    }
    for (size_t off = 0, c = 0; off < n; off += STAGE_BYTES, c++) {
        const int i = (int)(c & 1);
        const size_t len = n - off < STAGE_BYTES ? n - off : STAGE_BYTES;
        stage_wait(k, i);
        memcpy(k->stage[i], src + off, len);
        fc_buffer *v = fc_buffer_offset_view(dst, at + off);
        const int rc = v ? fc_buffer_from_cpu_n_async(v, k->stage[i], len) : -1;
        fc_buffer_free_view(v);
        if (rc || fc_event_record_ctx(k->ctx, k->ev[i]))
            return -INGOT_EIO;
        k->staged[i] = 1;
    }
    return 0;
}

/* src (device) to host dst through the pinned buffers: chunk c + 1's DMA overlaps chunk c's
 * memcpy. Waits for the die. */
static int get(ingot_fc *k, uint8_t *dst, fc_buffer *src, size_t n) {
    if (!stage_ready(k)) {
        fc_sync_ctx(k->ctx);
        fc_buffer_to_cpu_n(src, dst, n);
        return 0;
    }
    const size_t chunks = (n + STAGE_BYTES - 1) / STAGE_BYTES;
    for (size_t c = 0; c <= chunks; c++) {
        if (c < chunks) { /* queue chunk c */
            const int i = (int)(c & 1);
            const size_t off = c * STAGE_BYTES;
            const size_t len = n - off < STAGE_BYTES ? n - off : STAGE_BYTES;
            stage_wait(k, i);
            fc_buffer *v = fc_buffer_offset_view(src, off);
            const int rc = v ? fc_buffer_to_cpu_n_async(v, k->stage[i], len) : -1;
            fc_buffer_free_view(v);
            if (rc || fc_event_record_ctx(k->ctx, k->ev[i]))
                return -INGOT_EIO;
            k->staged[i] = 1;
        }
        if (c > 0) { /* drain chunk c - 1 */
            const int i = (int)((c - 1) & 1);
            const size_t off = (c - 1) * STAGE_BYTES;
            const size_t len = n - off < STAGE_BYTES ? n - off : STAGE_BYTES;
            stage_wait(k, i);
            memcpy(dst + off, k->stage[i], len);
        }
    }
    return 0;
}

/* A device buffer holding a copy of `bytes` host bytes (NULL src: zeroed). */
static fc_buffer *device_copy(fc_cuda_ctx *ctx, const void *src, size_t bytes, uint64_t *total) {
    fc_buffer *b = fc_buffer_alloc_ctx(ctx, bytes ? bytes : 1);
    if (!b)
        return NULL;
    if (src)
        fc_buffer_from_cpu_n(b, src, bytes);
    else {
        void *zero = calloc(1, bytes ? bytes : 1);
        if (!zero) {
            fc_buffer_free(b);
            return NULL;
        }
        fc_buffer_from_cpu_n(b, zero, bytes ? bytes : 1);
        free(zero);
    }
    *total += bytes;
    return b;
}

/* Decode e into out (device): the image through the pinned staging (its block area straight from
 * the payload), one launch. Waits for the die; checks every block's end state. */
static int decode_into(ingot_fc *k, const ingot_entry *e, const uint8_t *payload, uint64_t size,
                       fc_buffer *out) {
    const int q8 = (int)e->dtype == INGOT_DTYPE_GGML + 8 && e->mode == INGOT_MODE_QUANT;
    const int plain = e->dtype == INGOT_DTYPE_BF16 && e->mode == INGOT_MODE_PLAIN;
    const char *kernel = q8 ? "ingot_cuda_q8" : "ingot_cuda_plain";
    if ((!q8 && !plain) || !fc_module_has(k->mod, kernel))
        return -INGOT_EUNSUPPORTED;
    const double t0 = now_s();
    ingot_cuda_image img;
    int rc = ingot_cuda_image_build_ref(e, payload, size, &img);
    if (rc)
        return rc;
    const double t1 = now_s();
    double t2 = t1;
    ingot_cuda_params p;
    const size_t status_bytes = (size_t)img.params.block_count * 4;
    uint32_t *st = malloc(status_bytes ? status_bytes : 4);
    rc = st ? 0 : -INGOT_ENOMEM;
    if (!rc)
        rc = scratch_fit(k->ctx, &k->image, img.image_bytes);
    if (!rc)
        rc = scratch_fit(k->ctx, &k->status, status_bytes);
    if (!rc && !k->params) {
        k->params = fc_buffer_alloc_ctx(k->ctx, sizeof(p));
        rc = k->params ? 0 : -INGOT_ENOMEM;
    }
    if (!rc)
        rc = put(k, k->image.b, 0, img.area_src, (size_t)img.area_bytes);
    if (!rc)
        rc = put(k, k->image.b, (size_t)img.area_bytes, img.image + img.area_bytes,
                 img.image_bytes - (size_t)img.area_bytes);
    if (!rc) {
        t2 = now_s();
        memset(st, 0, status_bytes);
        fc_buffer_from_cpu_n(k->status.b, st, status_bytes);
        ingot_cuda_image_params(&img, fc_buffer_device_address(k->image.b), &p);
        p.flags = INGOT_CUDA_STORE;
        p.out = fc_buffer_device_address(out);
        p.status = fc_buffer_device_address(k->status.b);
        fc_buffer_from_cpu_n(k->params, &p, sizeof(p));
        const uint32_t shared = q8 ? INGOT_CUDA_PLAIN_WARPS * ingot_cuda_q8_scale_slot(p.cols) * 2
                                   : ingot_cuda_table_slots(&p, INGOT_CUDA_PLAIN_WARPS) *
                                         p.table_slot_bytes;
        uint64_t a = fc_buffer_device_address(k->params);
        void *args[] = {&a};
        unsigned gx = (unsigned)((p.launch_blocks + INGOT_CUDA_PLAIN_WARPS - 1) /
                                 INGOT_CUDA_PLAIN_WARPS);
        rc = fc_module_launch(k->mod, kernel, gx, 1, INGOT_CUDA_THREADS, shared, args)
                 ? -INGOT_EIO
                 : 0;
    }
    if (!rc) {
        fc_sync_ctx(k->ctx);
        fc_buffer_to_cpu_n(k->status.b, st, status_bytes);
        for (uint64_t b = 0; !rc && b < p.block_count; b++)
            rc = st[b] ? -INGOT_ECORRUPT : 0;
    }
    if (!rc) {
        k->stats.tensors++;
        k->stats.coded_bytes += size;
        k->stats.source_bytes += e->source_size;
        k->stats.build_s += t1 - t0;
        k->stats.put_s += t2 - t1;
        k->stats.kernel_s += now_s() - t2;
    }
    free(st);
    ingot_cuda_image_free(&img);
    return rc;
}

int ingot_fc_decode(ingot_fc *k, const ingot_entry *e, const uint8_t *payload, uint64_t size,
                    fc_buffer *out) {
    if (!k || !e || !payload || !out)
        return -INGOT_EINVAL;
    return decode_into(k, e, payload, size, out);
}

int ingot_fc_decode_to_host(ingot_fc *k, const ingot_entry *e, const uint8_t *payload,
                            uint64_t size, uint8_t *dst) {
    if (!k || !e || !payload || !dst)
        return -INGOT_EINVAL;
    int rc = scratch_fit(k->ctx, &k->out, (size_t)e->source_size);
    if (!rc)
        rc = decode_into(k, e, payload, size, k->out.b);
    const double t0 = now_s();
    if (!rc)
        rc = get(k, dst, k->out.b, (size_t)e->source_size);
    k->stats.get_s += rc ? 0 : now_s() - t0;
    return rc;
}

/* Upload matrix mi's image; fill its column of the params table all[ring_slots][3]. */
static int matrix_create(ingot_fc_experts *x, const ingot_fc_matrix *in, uint64_t coded, int mi,
                         ingot_cuda_params *all, fc_matrix *m) {
    fc_cuda_ctx *ctx = x->k->ctx;
    const ingot_entry *e = in->entry;
    if (!e || e->mode != INGOT_MODE_PLAIN || e->ndim != 3 || e->shape[0] != coded || !in->out)
        return -INGOT_EINVAL;
    ingot_cuda_image img;
    int rc = ingot_cuda_image_build(e, in->payload, in->size, &img);
    if (rc)
        return rc;
    const uint64_t gw = e->shape[1] * e->shape[2];
    if (img.params.group_weights != gw || img.params.block_count % coded) {
        ingot_cuda_image_free(&img);
        return -INGOT_EFORMAT;
    }
    m->image = device_copy(ctx, img.image, img.image_bytes, &x->device_bytes);
    m->block_count = img.params.block_count;
    m->status = device_copy(ctx, NULL, m->block_count * sizeof(uint32_t), &x->device_bytes);
    rc = m->image && m->status ? 0 : -INGOT_ENOMEM;
    for (uint32_t i = 0; !rc && i < x->ring_slots; i++) {
        ingot_cuda_params *p = &all[(size_t)i * INGOT_FC_MATRICES + mi];
        ingot_cuda_image_params(&img, fc_buffer_device_address(m->image), p);
        p->flags = INGOT_CUDA_STORE;
        p->out = fc_buffer_device_address(in->out);
        p->status = fc_buffer_device_address(m->status);
        p->group_list = fc_buffer_device_address(x->list);
        p->launch_blocks = (uint64_t)(i + 1) * p->blocks_per_group;
    }
    if (!rc) {
        m->blocks_per_group = (uint32_t)all[mi].blocks_per_group;
        m->shared = ingot_cuda_table_slots(&all[mi], INGOT_CUDA_PLAIN_WARPS) *
                    all[mi].table_slot_bytes;
    }
    ingot_cuda_image_free(&img);
    return rc;
}

int ingot_fc_experts_create(ingot_fc *k, const ingot_fc_matrix m[INGOT_FC_MATRICES],
                            const int32_t *map, uint32_t n_expert, uint32_t ring,
                            uint32_t ring_slots, ingot_fc_experts **out) {
    if (!k || !m || !map || !n_expert || !ring_slots || !out)
        return -INGOT_EINVAL;
    uint64_t coded = 0;
    for (uint32_t e = 0; e < n_expert; e++) {
        if (map[e] < 0)
            coded = (uint64_t)(-(int64_t)map[e]) > coded ? (uint64_t)(-(int64_t)map[e]) : coded;
        else if ((uint32_t)map[e] >= ring)
            return -INGOT_EINVAL; /* a resident slot inside the ring */
    }
    ingot_fc_experts *x = calloc(1, sizeof(*x));
    if (!x)
        return -INGOT_ENOMEM;
    x->k = k;
    x->n_expert = n_expert;
    x->ring = ring;
    x->ring_slots = ring_slots;
    x->map = device_copy(k->ctx, map, n_expert * sizeof(int32_t), &x->device_bytes);
    x->list = device_copy(k->ctx, NULL, 2 * ring_slots * sizeof(uint32_t), &x->device_bytes);
    x->count = device_copy(k->ctx, NULL, sizeof(uint32_t), &x->device_bytes);
    int rc = x->map && x->list && x->count ? 0 : -INGOT_ENOMEM;
    ingot_cuda_params *all =
        coded ? calloc((size_t)ring_slots * INGOT_FC_MATRICES, sizeof(*all)) : NULL;
    if (!rc && coded && !all)
        rc = -INGOT_ENOMEM;
    for (int i = 0; !rc && coded && i < INGOT_FC_MATRICES; i++)
        rc = matrix_create(x, &m[i], coded, i, all, &x->m[i]);
    if (!rc && coded) {
        x->params = device_copy(k->ctx, all, (size_t)ring_slots * INGOT_FC_MATRICES * sizeof(*all),
                                &x->device_bytes);
        rc = x->params ? 0 : -INGOT_ENOMEM;
    }
    free(all);
    if (rc) {
        ingot_fc_experts_free(x);
        return rc;
    }
    *out = x;
    return 0;
}

int ingot_fc_experts_step(ingot_fc_experts *x, fc_buffer *ids, uint32_t n, fc_buffer *slot) {
    if (!x || !ids || !slot || !n)
        return -INGOT_EINVAL;
    uint64_t a_ids = fc_buffer_device_address(ids), a_map = fc_buffer_device_address(x->map);
    uint64_t a_list = fc_buffer_device_address(x->list), a_slot = fc_buffer_device_address(slot);
    uint64_t a_count = fc_buffer_device_address(x->count);
    uint32_t n_expert = x->n_expert, ring = x->ring;
    uint32_t pairs = n < x->ring_slots ? n : x->ring_slots;
    void *route[] = {&a_ids, &n, &a_map, &n_expert, &ring, &pairs, &a_list, &a_slot, &a_count};
    if (fc_module_launch(x->k->mod, "ingot_cuda_route", 1, 1, 32, 0, route))
        return -INGOT_EIO;
    if (!x->params)
        return 0; /* every expert resident */
    uint64_t blocks = 0;
    uint32_t shared = 0;
    for (int i = 0; i < INGOT_FC_MATRICES; i++) {
        uint64_t b = (uint64_t)pairs * x->m[i].blocks_per_group;
        blocks = b > blocks ? b : blocks;
        shared = x->m[i].shared > shared ? x->m[i].shared : shared;
    }
    uint64_t p = fc_buffer_device_address(x->params) +
                 (uint64_t)(pairs - 1) * INGOT_FC_MATRICES * sizeof(ingot_cuda_params);
    unsigned gx = (unsigned)((blocks + INGOT_CUDA_PLAIN_WARPS - 1) / INGOT_CUDA_PLAIN_WARPS);
    void *args[] = {&p};
    return fc_module_launch(x->k->mod, "ingot_cuda_plain_y", gx, INGOT_FC_MATRICES,
                            INGOT_CUDA_THREADS, shared, args)
               ? -INGOT_EIO
               : 0;
}

uint32_t ingot_fc_experts_last_count(ingot_fc_experts *x) {
    uint32_t count = 0;
    fc_sync_ctx(x->k->ctx);
    fc_buffer_to_cpu_n(x->count, &count, sizeof(count));
    return count;
}

uint32_t ingot_fc_experts_ring_slots(const ingot_fc_experts *x) { return x->ring_slots; }

uint32_t ingot_fc_experts_bad_blocks(ingot_fc_experts *x) {
    uint32_t bad = 0;
    fc_sync_ctx(x->k->ctx);
    for (int i = 0; i < INGOT_FC_MATRICES; i++) {
        const fc_matrix *m = &x->m[i];
        uint32_t *st = m->status ? malloc(m->block_count * sizeof(uint32_t)) : NULL;
        if (!st)
            continue;
        fc_buffer_to_cpu_n(m->status, st, m->block_count * sizeof(uint32_t));
        for (uint64_t b = 0; b < m->block_count; b++)
            bad += st[b] != 0;
        free(st);
    }
    return bad;
}

uint64_t ingot_fc_experts_device_bytes(const ingot_fc_experts *x) {
    return x ? x->device_bytes : 0;
}

void ingot_fc_experts_free(ingot_fc_experts *x) {
    if (!x)
        return;
    for (int i = 0; i < INGOT_FC_MATRICES; i++) {
        fc_buffer_free(x->m[i].image);
        fc_buffer_free(x->m[i].status);
    }
    fc_buffer_free(x->params);
    fc_buffer_free(x->map);
    fc_buffer_free(x->list);
    fc_buffer_free(x->count);
    free(x);
}

/* ---- Match tensors at load (ingot_fc_match_*) ----------------------------------------------- */

#include "ingot/codec/ingot_match.h"
#include "ingot/codec/ingot_tensor_codec.h"
#include "ingot/cuda/ingot_cuda_walk_host.h"

enum { MATCH_GRID_MAX = 13 * 16 };
#define MATCH_WAIT_LIMIT (600ull * 875000000ull) /* SM cycles: a hang guard, never a real wait */
#define NO_SLOT 0xFFFFFFFFu

/** A match entry of the plan (payload order). */
typedef struct {
    size_t entry;
    uint32_t batch, nsrc;
    uint32_t src[INGOT_MATCH_MAX_SOURCES]; /* entry index of each source (self: its own) */
} lane_entry;

/** What the lane holds of one directory entry (a match entry or a source). */
typedef struct {
    fc_buffer *full;       /* the decoded tensor */
    fc_buffer *compact;    /* rows later batches read (row units), slot order */
    uint32_t *slot;        /* [rows]: slot in compact, or NO_SLOT */
    uint8_t *need;         /* [rows]: read by another batch */
    uint32_t nrows;        /* compact rows */
    int whole;             /* a later batch reads it by columns: keep it full */
    long batch, mark;      /* its batch (non-match: -1); the last reader batch counted */
    uint32_t pending;      /* other batches reading it, not decoded yet */
    int decoded, requested;
    uint64_t rows, cols;
} lane_tensor;

struct ingot_fc_match {
    ingot_fc *k;
    const ingot_reader *r;
    size_t count, n;
    lane_entry *me;
    long *pos;             /* [count]: index in me, or -1 */
    lane_tensor *t;        /* [count] */
    uint32_t batches;
    int broken;            /* a batch failed: everything else goes to the CPU */
    uint64_t held, pool;
    ingot_fc_match_stats st;
};

/* The layer number in a tensor name (".layers.N." / ".blocks.N." / ".h.N."), or -1. */
static long match_layer(const char *name) {
    const char *keys[] = {".layers.", ".blocks.", ".h."};
    for (int i = 0; i < 3; i++) {
        const char *at = strstr(name, keys[i]);
        if (at)
            return strtol(at + strlen(keys[i]), NULL, 10);
    }
    return -1;
}

static fc_buffer *lane_alloc(ingot_fc_match *m, size_t bytes, int pool) {
    fc_buffer *b = fc_buffer_alloc_ctx(m->k->ctx, bytes ? bytes : 1);
    if (!b)
        return NULL;
    m->held += fc_buffer_size(b);
    m->pool += pool ? fc_buffer_size(b) : 0;
    m->st.held_peak = m->held > m->st.held_peak ? m->held : m->st.held_peak;
    m->st.pool_peak = m->pool > m->st.pool_peak ? m->pool : m->st.pool_peak;
    return b;
}

static void lane_free(ingot_fc_match *m, fc_buffer **b, int pool) {
    if (!*b)
        return;
    m->held -= fc_buffer_size(*b);
    m->pool -= pool ? fc_buffer_size(*b) : 0;
    fc_buffer_free(*b);
    *b = NULL;
}

/* Record entry k's reads of earlier batches (rows of row-read sources; whole column-read ones). */
static int plan_reads(ingot_fc_match *m, const lane_entry *le, const ingot_match_params *p) {
    for (uint32_t s = 0; s < p->source_count; s++) {
        lane_tensor *src = &m->t[le->src[s]];
        if (p->source[s].self)
            continue;
        if (src->batch != (long)le->batch && src->mark != (long)le->batch)
            src->mark = (long)le->batch, src->pending++;
        if (src->batch == (long)le->batch)
            continue; /* in the same walk: read from its full output */
        if (p->source[s].axis != INGOT_PREDICT_ROWS || src->batch < 0)
            src->whole = 1;
    }
    for (uint64_t u = 0; u < p->units; u++)
        for (uint32_t j = 0; j < p->k[u]; j++) {
            uint32_t s = p->link[u * INGOT_MATCH_MAX_K + j];
            lane_tensor *src = &m->t[le->src[s]];
            if (p->source[s].self || src->batch == (long)le->batch || src->whole)
                continue;
            if (!src->need && !(src->need = calloc(src->rows ? src->rows : 1, 1)))
                return -INGOT_ENOMEM;
            src->need[p->index[u * INGOT_MATCH_MAX_K + j]] = 1;
        }
    return 0;
}

int ingot_fc_match_open(ingot_fc *k, const ingot_reader *r, ingot_fc_match **out) {
    if (!k || !r || !out)
        return -INGOT_EINVAL;
    if (!fc_module_has(k->mod, "ingot_cuda_match_walk") ||
        !fc_module_has(k->mod, "ingot_cuda_gather_rows"))
        return -INGOT_EUNSUPPORTED; /* kernels built before the walk */
    ingot_fc_match *m = calloc(1, sizeof(*m));
    if (!m)
        return -INGOT_ENOMEM;
    m->k = k, m->r = r, m->count = ingot_reader_count(r);
    m->me = calloc(m->count + 1, sizeof(*m->me));
    m->pos = malloc((m->count + 1) * sizeof(long));
    m->t = calloc(m->count + 1, sizeof(*m->t));
    int rc = m->me && m->pos && m->t ? 0 : -INGOT_ENOMEM;
    long last_layer = -2;
    for (size_t i = 0; !rc && i < m->count; i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        m->pos[i] = -1;
        m->t[i].batch = m->t[i].mark = -1;
        ingot_entry_rows_cols(e, &m->t[i].rows, &m->t[i].cols);
        if (e->mode != INGOT_MODE_MATCH)
            continue;
        long layer = match_layer(e->name);
        if (m->n && layer != last_layer)
            m->batches++;
        last_layer = layer;
        m->pos[i] = (long)m->n;
        m->t[i].batch = m->batches;
        lane_entry *le = &m->me[m->n++];
        le->entry = i, le->batch = m->batches;
    }
    m->batches += m->n ? 1 : 0;
    for (size_t q = 0; !rc && q < m->n; q++) {
        lane_entry *le = &m->me[q];
        const ingot_entry *e = ingot_reader_entry(r, le->entry);
        uint64_t size = 0, used = 0;
        const uint8_t *pay = ingot_reader_payload(r, le->entry, &size);
        ingot_match_decoder *dec = NULL;
        rc = e->dtype == INGOT_DTYPE_BF16 && size > INGOT_PAYLOAD_FRAME_BYTES
                 ? ingot_match_decoder_open(m->t[le->entry].rows, m->t[le->entry].cols,
                                            pay + INGOT_PAYLOAD_FRAME_BYTES,
                                            size - INGOT_PAYLOAD_FRAME_BYTES, &dec, &used)
                 : -INGOT_EUNSUPPORTED;
        const ingot_match_params *p = rc ? NULL : ingot_match_decoder_params(dec);
        for (uint32_t s = 0; !rc && s < p->source_count; s++) {
            uint32_t ref = p->source[s].ref;
            if (p->source[s].self) {
                le->src[s] = (uint32_t)le->entry;
                continue;
            }
            const ingot_entry *se = ref < m->count ? ingot_reader_entry(r, ref) : NULL;
            if (!se || se->dtype != INGOT_DTYPE_BF16 ||
                (se->mode != INGOT_MODE_MATCH && se->mode != INGOT_MODE_PLAIN &&
                 se->mode != INGOT_MODE_RAW))
                rc = -INGOT_EUNSUPPORTED; /* external refs, predict or delta sources */
            le->src[s] = ref;
        }
        le->nsrc = rc ? 0 : p->source_count;
        if (!rc)
            rc = plan_reads(m, le, p);
        ingot_match_decoder_close(dec);
    }
    for (size_t i = 0; !rc && i < m->count; i++) {
        lane_tensor *t = &m->t[i];
        t->mark = -1; /* decode_needed counts the readers down with it */
        if (!t->need || t->whole)
            continue;
        if (!(t->slot = malloc(t->rows * sizeof(uint32_t))))
            rc = -INGOT_ENOMEM;
        for (uint64_t row = 0; !rc && row < t->rows; row++)
            t->slot[row] = t->need[row] ? t->nrows++ : NO_SLOT;
    }
    if (rc) {
        ingot_fc_match_close(m);
        return rc;
    }
    *out = m;
    return 0;
}

/* A non-match source on the die: plain decoded by its kernel, raw uploaded. */
static int source_ready(ingot_fc_match *m, size_t i) {
    lane_tensor *t = &m->t[i];
    if (t->full)
        return 0;
    const ingot_entry *e = ingot_reader_entry(m->r, i);
    uint64_t size = 0;
    const uint8_t *pay = ingot_reader_payload(m->r, i, &size);
    if (!(t->full = lane_alloc(m, (size_t)e->source_size, 0)))
        return -INGOT_ENOMEM;
    if (e->mode == INGOT_MODE_RAW)
        return put(m->k, t->full, 0, pay, (size_t)e->source_size);
    return decode_into(m->k, e, pay, size, t->full);
}

/* Partner records of an image (host copy) that name compacted sources: index -> slot. */
static int remap_partners(ingot_fc_match *m, const lane_entry *le, ingot_cuda_image *img) {
    const ingot_cuda_params *p = &img->params;
    const uint32_t *off = (const uint32_t *)(img->image + p->partner_offsets);
    unsigned long long *part = (unsigned long long *)(img->image + p->partners);
    for (uint64_t q = 0; q < off[p->units]; q++) {
        uint32_t s = (uint32_t)(part[q] >> 48);
        const lane_tensor *src = &m->t[le->src[s]];
        if (img->shape[s].self || src->batch == (long)le->batch || src->whole || src->batch < 0)
            continue;
        uint32_t slot = src->slot ? src->slot[(uint32_t)part[q]] : NO_SLOT;
        if (slot == NO_SLOT)
            return -INGOT_EFORMAT; /* the plan missed a read */
        part[q] = (part[q] & ~0xFFFFFFFFull) | slot;
    }
    return 0;
}

/* Keep the rows later batches read: one gather launch into the compact buffer. */
static int compact_rows(ingot_fc_match *m, lane_tensor *t) {
    if (!t->nrows || t->whole || t->compact)
        return 0;
    uint32_t *list = malloc(t->nrows * sizeof(uint32_t));
    if (!list)
        return -INGOT_ENOMEM;
    for (uint64_t row = 0; row < t->rows; row++)
        if (t->slot[row] != NO_SLOT)
            list[t->slot[row]] = (uint32_t)row;
    fc_buffer *rows = fc_buffer_alloc_ctx(m->k->ctx, t->nrows * sizeof(uint32_t));
    t->compact = lane_alloc(m, (size_t)t->nrows * t->cols * 2, 1);
    int rc = rows && t->compact ? 0 : -INGOT_ENOMEM;
    if (!rc) {
        fc_buffer_from_cpu_n(rows, list, t->nrows * sizeof(uint32_t));
        uint64_t a = fc_buffer_device_address(t->full), b = fc_buffer_device_address(t->compact);
        uint64_t l = fc_buffer_device_address(rows);
        uint32_t n = t->nrows, h = (uint32_t)t->cols;
        void *args[] = {&a, &b, &l, &n, &h};
        uint64_t total = (uint64_t)n * h;
        unsigned gx = (unsigned)((total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096);
        rc = fc_module_launch(m->k->mod, "ingot_cuda_gather_rows", gx ? gx : 1, 1, 256, 0, args)
                 ? -INGOT_EIO
                 : 0;
        if (!rc)
            fc_sync_ctx(m->k->ctx);
        m->st.gathers++;
    }
    fc_buffer_free(rows);
    free(list);
    return rc;
}

/* Free what no later request or batch needs. */
static void lane_release(ingot_fc_match *m) {
    for (size_t i = 0; i < m->count; i++) {
        lane_tensor *t = &m->t[i];
        const int later = t->pending > 0;
        if (t->compact && !later)
            lane_free(m, &t->compact, 1);
        if (t->full && (t->batch < 0 ? !later
                                     : t->requested && (!t->whole || !later) &&
                                           (t->compact || !t->nrows || !later)))
            lane_free(m, &t->full, 0);
    }
}

/** The device side of one batch's walk (freed after the launch). */
typedef struct {
    ingot_cuda_image *img;
    ingot_cuda_params *p;
    const ingot_cuda_params **pp;
    ingot_cuda_walk_tensor *wt;
    fc_buffer **image, **status, *params, *tensors, *parts, *items, *walk;
} batch_dev;

static void batch_free(batch_dev *d, uint32_t n) {
    for (uint32_t q = 0; q < n; q++) {
        if (d->img)
            ingot_cuda_image_free(&d->img[q]);
        if (d->image)
            fc_buffer_free(d->image[q]);
        if (d->status)
            fc_buffer_free(d->status[q]);
    }
    fc_buffer_free(d->params), fc_buffer_free(d->tensors), fc_buffer_free(d->parts);
    fc_buffer_free(d->items), fc_buffer_free(d->walk);
    free(d->img), free(d->p), free(d->pp), free(d->wt), free(d->image), free(d->status);
}

/* Decode batch b (me[first, first + n)) in one walk. */
static int decode_batch(ingot_fc_match *m, size_t first, uint32_t n) {
    const double t0 = now_s();
    batch_dev d = {calloc(n, sizeof(*d.img)), calloc(n, sizeof(*d.p)), calloc(n, sizeof(*d.pp)),
                   calloc(n, sizeof(*d.wt)), calloc(n, sizeof(fc_buffer *)),
                   calloc(n, sizeof(fc_buffer *)), NULL, NULL, NULL, NULL, NULL};
    int rc = d.img && d.p && d.pp && d.wt && d.image && d.status ? 0 : -INGOT_ENOMEM;
    uint64_t rows = 0;
    for (uint32_t q = 0; !rc && q < n; q++) {
        const lane_entry *le = &m->me[first + q];
        const ingot_entry *e = ingot_reader_entry(m->r, le->entry);
        uint64_t size = 0;
        const uint8_t *pay = ingot_reader_payload(m->r, le->entry, &size);
        for (uint32_t s = 0; !rc && s < le->nsrc; s++)
            if (m->t[le->src[s]].batch < 0)
                rc = source_ready(m, le->src[s]);
        if (!rc)
            rc = ingot_cuda_image_build_ref(e, pay, size, &d.img[q]);
        if (!rc)
            rc = remap_partners(m, le, &d.img[q]);
        if (!rc && !(m->t[le->entry].full = lane_alloc(m, (size_t)e->source_size, 0)))
            rc = -INGOT_ENOMEM;
        if (!rc && !(d.image[q] = fc_buffer_alloc_ctx(m->k->ctx, d.img[q].image_bytes)))
            rc = -INGOT_ENOMEM;
        if (!rc && !(d.status[q] = device_copy(m->k->ctx, NULL, (size_t)d.img[q].params.block_count * 4,
                                              &(uint64_t){0})))
            rc = -INGOT_ENOMEM;
        if (!rc)
            rc = put(m->k, d.image[q], 0, d.img[q].area_src, (size_t)d.img[q].area_bytes);
        if (!rc)
            rc = put(m->k, d.image[q], (size_t)d.img[q].area_bytes,
                     d.img[q].image + d.img[q].area_bytes,
                     d.img[q].image_bytes - (size_t)d.img[q].area_bytes);
        rows += m->t[le->entry].rows;
        m->st.weights += e->source_size / 2;
    }
    const double t1 = now_s();
    uint64_t parts_at = 0, z = 0;
    if (!rc && !(d.parts = device_copy(m->k->ctx, NULL, (size_t)(rows + n) * 4, &z)))
        rc = -INGOT_ENOMEM;
    if (!rc && !(d.params = fc_buffer_alloc_ctx(m->k->ctx, n * sizeof(ingot_cuda_params))))
        rc = -INGOT_ENOMEM;
    for (uint32_t q = 0; !rc && q < n; q++) {
        const lane_entry *le = &m->me[first + q];
        lane_tensor *self = &m->t[le->entry];
        ingot_cuda_params *p = &d.p[q];
        ingot_cuda_image_params(&d.img[q], fc_buffer_device_address(d.image[q]), p);
        uint32_t src_walk[INGOT_CUDA_MAX_SOURCES];
        for (uint32_t s = 0; !rc && s < le->nsrc; s++) {
            const lane_tensor *src = &m->t[le->src[s]];
            src_walk[s] = INGOT_CUDA_WALK_READY;
            if (d.img[q].shape[s].self)
                continue;
            const fc_buffer *at = src->batch == (long)le->batch || src->whole || src->batch < 0
                                      ? src->full
                                      : src->compact;
            if (src->batch == (long)le->batch)
                src_walk[s] = (uint32_t)(m->pos[le->src[s]] - (long)first);
            rc = at ? ingot_cuda_bind_source(&d.img[q], p, s, fc_buffer_device_address(at),
                                             src->rows, src->cols)
                    : -INGOT_EFORMAT;
        }
        ingot_cuda_bind_self(p, fc_buffer_device_address(self->full));
        p->flags = INGOT_CUDA_STORE;
        p->out = fc_buffer_device_address(self->full);
        p->status = fc_buffer_device_address(d.status[q]);
        d.pp[q] = p;
        uint64_t pa = fc_buffer_device_address(d.parts);
        if (!rc)
            rc = ingot_cuda_walk_tensor_fill(&d.img[q], p,
                                             fc_buffer_device_address(d.params) + q * sizeof(*p),
                                             pa + 4 * (n + parts_at), pa + 4 * q, src_walk, q,
                                             &d.wt[q]);
        parts_at += self->rows;
    }
    size_t items = rc ? 0 : ingot_cuda_walk_items(d.wt, n, d.pp, 0, NULL);
    uint32_t *hitems = rc ? NULL : calloc(2 * items + 2, sizeof(uint32_t));
    if (!rc && !hitems)
        rc = -INGOT_ENOMEM;
    if (!rc) {
        ingot_cuda_walk_items(d.wt, n, d.pp, 0, hitems);
        fc_buffer_from_cpu_n(d.params, d.p, n * sizeof(ingot_cuda_params));
        d.tensors = device_copy(m->k->ctx, d.wt, n * sizeof(*d.wt), &z);
        d.items = device_copy(m->k->ctx, hitems, (2 * items + 2) * sizeof(uint32_t), &z);
        rc = d.tensors && d.items ? 0 : -INGOT_ENOMEM;
    }
    if (!rc) {
        ingot_cuda_walk w = {fc_buffer_device_address(d.tensors),
                             fc_buffer_device_address(d.items), items,
                             fc_buffer_device_address(d.items) + 2 * items * sizeof(uint32_t),
                             MATCH_WAIT_LIMIT, n, 0, 0};
        d.walk = device_copy(m->k->ctx, &w, sizeof(w), &z);
        rc = d.walk ? 0 : -INGOT_ENOMEM;
    }
    const double t2 = now_s();
    if (!rc) {
        uint64_t a = fc_buffer_device_address(d.walk);
        void *args[] = {&a};
        uint64_t want = (items + 7) / 8;
        unsigned gx = (unsigned)(want < MATCH_GRID_MAX ? want : MATCH_GRID_MAX);
        rc = fc_module_launch(m->k->mod, "ingot_cuda_match_walk", gx ? gx : 1, 1,
                              INGOT_CUDA_THREADS, 0, args)
                 ? -INGOT_EIO
                 : 0;
        if (!rc)
            fc_sync_ctx(m->k->ctx);
        m->st.walks++;
    }
    const double t3 = now_s();
    for (uint32_t q = 0; !rc && q < n; q++) {
        size_t bytes = (size_t)d.p[q].block_count * 4;
        uint32_t *st = malloc(bytes ? bytes : 4);
        rc = st ? 0 : -INGOT_ENOMEM;
        if (!rc)
            fc_buffer_to_cpu_n(d.status[q], st, bytes);
        for (uint64_t b = 0; !rc && b < d.p[q].block_count; b++)
            rc = st[b] ? -INGOT_ECORRUPT : 0;
        free(st);
        m->t[m->me[first + q].entry].decoded = !rc;
    }
    for (uint32_t q = 0; !rc && q < n; q++)
        rc = compact_rows(m, &m->t[m->me[first + q].entry]);
    m->st.tensors += rc ? 0 : n;
    m->st.build_s += t1 - t0;
    m->st.put_s += t2 - t1;
    m->st.kernel_s += t3 - t2;
    m->st.gather_s += now_s() - t3;
    free(hitems);
    batch_free(&d, n);
    return rc;
}

/* Batch b, after the batches it reads (each source is earlier in payload order: this ends). Only
 * what a request needs is decoded, so a loader's order holds about one layer, not a prefix. */
static int decode_needed(ingot_fc_match *m, uint32_t b) {
    size_t first = 0;
    while (first < m->n && m->me[first].batch < b)
        first++;
    uint32_t n = 0;
    while (first + n < m->n && m->me[first + n].batch == b)
        n++;
    if (!n || m->t[m->me[first].entry].decoded)
        return 0;
    int rc = 0;
    for (uint32_t q = 0; !rc && q < n; q++)
        for (uint32_t s = 0; !rc && s < m->me[first + q].nsrc; s++) {
            long sb = m->t[m->me[first + q].src[s]].batch;
            if (sb >= 0 && sb != (long)b)
                rc = decode_needed(m, (uint32_t)sb);
        }
    if (!rc)
        rc = decode_batch(m, first, n);
    for (uint32_t q = 0; !rc && q < n; q++)
        for (uint32_t s = 0; s < m->me[first + q].nsrc; s++) {
            lane_tensor *src = &m->t[m->me[first + q].src[s]];
            if (src->batch != (long)b && src->mark != (long)b)
                src->mark = (long)b, src->pending--;
        }
    if (rc)
        m->broken = 1;
    lane_release(m);
    return rc;
}

int ingot_fc_match_to_host(ingot_fc_match *m, size_t i, uint8_t *dst) {
    if (!m || !dst || i >= m->count)
        return -INGOT_EINVAL;
    if (m->pos[i] < 0)
        return -INGOT_EUNSUPPORTED;
    lane_tensor *t = &m->t[i];
    int rc = m->broken ? -INGOT_ENOMEM : 0;
    if (!rc && !t->decoded)
        rc = decode_needed(m, (uint32_t)t->batch);
    if (!rc && (!t->decoded || !t->full))
        rc = -INGOT_ENOMEM; /* an earlier failure left it to the CPU */
    const double t0 = now_s();
    if (!rc)
        rc = get(m->k, dst, t->full, (size_t)ingot_reader_entry(m->r, i)->source_size);
    m->st.get_s += now_s() - t0;
    t->requested = 1;
    lane_release(m);
    return rc;
}

void ingot_fc_match_get_stats(const ingot_fc_match *m, ingot_fc_match_stats *out) {
    if (m && out)
        *out = m->st;
}

void ingot_fc_match_close(ingot_fc_match *m) {
    if (!m)
        return;
    for (size_t i = 0; m->t && i < m->count; i++) {
        lane_free(m, &m->t[i].full, 0);
        lane_free(m, &m->t[i].compact, 1);
        free(m->t[i].slot);
        free(m->t[i].need);
    }
    free(m->me), free(m->pos), free(m->t);
    free(m);
}
