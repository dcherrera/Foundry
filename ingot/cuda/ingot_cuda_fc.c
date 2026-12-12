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
#include "ingot/cuda/ingot_cuda_fc.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/core/ingot_error.h"
#include "ingot/cuda/ingot_cuda_image.h"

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
