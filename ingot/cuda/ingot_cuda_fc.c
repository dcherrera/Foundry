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

#include "ingot/core/ingot_error.h"
#include "ingot/cuda/ingot_cuda_image.h"

struct ingot_fc {
    fc_cuda_ctx *ctx;
    fc_module *mod;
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
    fc_module_free(k->mod);
    free(k);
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

int ingot_fc_decode(ingot_fc *k, const ingot_entry *e, const uint8_t *payload, uint64_t size,
                    fc_buffer *out) {
    if (!k || !e || !payload || !out)
        return -INGOT_EINVAL;
    const int q8 = (int)e->dtype == INGOT_DTYPE_GGML + 8 && e->mode == INGOT_MODE_QUANT;
    const int plain = e->dtype == INGOT_DTYPE_BF16 && e->mode == INGOT_MODE_PLAIN;
    const char *kernel = q8 ? "ingot_cuda_q8" : "ingot_cuda_plain";
    if ((!q8 && !plain) || !fc_module_has(k->mod, kernel))
        return -INGOT_EUNSUPPORTED;
    ingot_cuda_image img;
    int rc = ingot_cuda_image_build(e, payload, size, &img);
    if (rc)
        return rc;
    ingot_cuda_params p;
    uint64_t total = 0;
    fc_buffer *image = device_copy(k->ctx, img.image, img.image_bytes, &total);
    fc_buffer *status = image ? device_copy(k->ctx, NULL, img.params.block_count * 4, &total) : NULL;
    fc_buffer *params = NULL;
    uint32_t *st = status ? malloc(img.params.block_count * 4) : NULL;
    rc = st ? 0 : -INGOT_ENOMEM;
    if (!rc) {
        ingot_cuda_image_params(&img, fc_buffer_device_address(image), &p);
        p.flags = INGOT_CUDA_STORE;
        p.out = fc_buffer_device_address(out);
        p.status = fc_buffer_device_address(status);
        params = device_copy(k->ctx, &p, sizeof(p), &total);
        rc = params ? 0 : -INGOT_ENOMEM;
    }
    if (!rc) {
        const uint32_t shared = q8 ? INGOT_CUDA_PLAIN_WARPS * ingot_cuda_q8_scale_slot(p.cols) * 2
                                   : ingot_cuda_table_slots(&p, INGOT_CUDA_PLAIN_WARPS) *
                                         p.table_slot_bytes;
        uint64_t a = fc_buffer_device_address(params);
        void *args[] = {&a};
        unsigned gx = (unsigned)((p.launch_blocks + INGOT_CUDA_PLAIN_WARPS - 1) /
                                 INGOT_CUDA_PLAIN_WARPS);
        rc = fc_module_launch(k->mod, kernel, gx, 1, INGOT_CUDA_THREADS, shared, args)
                 ? -INGOT_EIO
                 : 0;
    }
    if (!rc) {
        fc_sync_ctx(k->ctx);
        fc_buffer_to_cpu_n(status, st, p.block_count * 4);
        for (uint64_t b = 0; !rc && b < p.block_count; b++)
            rc = st[b] ? -INGOT_ECORRUPT : 0;
    }
    free(st);
    fc_buffer_free(params);
    fc_buffer_free(status);
    fc_buffer_free(image);
    ingot_cuda_image_free(&img);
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
