/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_cuda_walk_host.h
 * @brief  Host side of a walk (ingot_cuda_walk.h): a walk tensor from a match payload's image
 *         and bound params, and the item list. Pure C: the CPU reference and the GPU runtime
 *         use the same layout.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_INGOT_CUDA_WALK_HOST_H
#define FOUNDRY_INGOT_CUDA_WALK_HOST_H

#include <stddef.h>
#include <stdint.h>

#include "ingot/cuda/ingot_cuda_image.h"
#include "ingot/cuda/ingot_cuda_walk.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Fill walk tensor `out` for a match image (kind MATCH) and its params.
 *
 * @param img        The payload's image (source axes, self)
 * @param p          Its params as launched (rows, cols, block_weights)
 * @param params     Address of those params where the walk runs
 * @param row_parts  Address of a zeroed u32 per row
 * @param rows_done  Address of a zeroed u32
 * @param src_walk   [source_count]: walk index of each source (the tensor's own index for a
 *                   self source), or INGOT_CUDA_WALK_READY (decoded before the walk)
 * @return           0, or -INGOT_EINVAL (not a match image, or a walk index not earlier than
 *                   `self_index` other than self)
 *
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
int ingot_cuda_walk_tensor_fill(const ingot_cuda_image *img, const ingot_cuda_params *p,
                                uint64_t params, uint64_t row_parts, uint64_t rows_done,
                                const uint32_t *src_walk, uint32_t self_index,
                                ingot_cuda_walk_tensor *out);

/**
 * The items of n walk tensors: (tensor, block) pairs, tensors in walk order, blocks in order
 * (topological when every source's walk index is earlier). reverse: the list backwards (a
 * broken order, for the deadlock red tests). items NULL: count only.
 * @return the item count
 *
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
size_t ingot_cuda_walk_items(const ingot_cuda_walk_tensor *t, uint32_t n,
                             const ingot_cuda_params *const *params, int reverse,
                             uint32_t *items);

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_INGOT_CUDA_WALK_HOST_H */
