/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_cuda_walk_host.c
 * @brief  Host side of a walk (see header).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot_cuda_walk_host.h"

#include <string.h>

#include "ingot/core/ingot_error.h"

int ingot_cuda_walk_tensor_fill(const ingot_cuda_image *img, const ingot_cuda_params *p,
                                uint64_t params, uint64_t row_parts, uint64_t rows_done,
                                const uint32_t *src_walk, uint32_t self_index,
                                ingot_cuda_walk_tensor *out) {
    if (!img || !p || !out || p->kind != INGOT_CUDA_KIND_MATCH ||
        p->source_count > INGOT_CUDA_MAX_SOURCES)
        return -INGOT_EINVAL;
    memset(out, 0, sizeof(*out));
    out->params = params;
    out->row_parts = row_parts;
    out->rows_done = rows_done;
    out->rows = p->rows;
    out->cols = p->cols;
    out->block_weights = p->block_weights;
    out->axis = p->axis;
    out->source_count = p->source_count;
    for (uint32_t s = 0; s < p->source_count; s++) {
        uint32_t w = src_walk ? src_walk[s] : INGOT_CUDA_WALK_READY;
        if (img->shape[s].self)
            w = self_index;
        else if (w != INGOT_CUDA_WALK_READY && w >= self_index)
            return -INGOT_EINVAL; /* a source must decode earlier in the walk */
        out->src_wait[s] = w;
        out->col_sources |= (uint64_t)(img->shape[s].axis != 0) << s;
    }
    return 0;
}

size_t ingot_cuda_walk_items(const ingot_cuda_walk_tensor *t, uint32_t n,
                             const ingot_cuda_params *const *params, int reverse,
                             uint32_t *items) {
    size_t total = 0;
    for (uint32_t k = 0; k < n; k++)
        total += (size_t)params[k]->block_count;
    if (!items || !t)
        return total;
    size_t at = 0;
    for (uint32_t k = 0; k < n; k++)
        for (uint64_t b = 0; b < params[k]->block_count; b++, at++) {
            size_t slot = reverse ? total - 1 - at : at;
            items[2 * slot] = k;
            items[2 * slot + 1] = (uint32_t)b;
        }
    return total;
}
