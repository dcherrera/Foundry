/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_cuda_walk.h
 * @brief  A batch of match payloads (modes 6 and 7) decoded in one launch: the walk. Work items
 *         are (tensor, block) pairs in topological order (payload order, then block order);
 *         each half-warp takes the next item and decodes the block as ingot_cuda_match does.
 *         A row unit starts only once the rows its partners name are decoded (a counter per
 *         row: the row's parts done, one part per block it lies in); a column-unit target, or
 *         a target reading a source by columns, waits at block start for the whole source.
 *         Layout shared by the host, the CPU reference and the kernel (identical in C and CUDA).
 *
 * @status Active
 * @issues None
 * @todo   None
 *
 * Exactness. The format decodes a self source's blocks in order; that order is sufficient, not
 * required: every block has its own rANS states, and a weight's context reads only its unit's
 * partner values. A block whose units' partner rows are decoded gives the same weights whatever
 * else is still running, so the walk's output equals the codec's.
 *
 * Progress. Items are taken in topological order (every row an item reads lies in an earlier
 * item, or earlier in the same item), only by half-warps that are running, so the oldest
 * unfinished item always has its inputs: the walk cannot deadlock however few half-warps are
 * resident. A wait longer than `wait_limit` (a hang: a broken order or a bad batch) gives up,
 * marks INGOT_CUDA_BAD_WAIT in the block's status and decodes on, so a launch always ends.
 */
#ifndef FOUNDRY_INGOT_CUDA_WALK_H
#define FOUNDRY_INGOT_CUDA_WALK_H

#include "ingot/cuda/ingot_cuda_device.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Status bit: a wait gave up (the walk's order or its batch is broken). */
enum { INGOT_CUDA_BAD_WAIT = 64 };

/** src_wait of a source outside the batch (decoded earlier: no wait). */
#define INGOT_CUDA_WALK_READY 0xFFFFFFFFu

/** One tensor of a walk. */
typedef struct {
    uint64_t params;     /* ingot_cuda_params (STORE into out; self bound to out) */
    uint64_t row_parts;  /* u32 per row of the tensor as stored: parts decoded (zeroed) */
    uint64_t rows_done;  /* u32: rows fully decoded (zeroed) */
    uint64_t rows, cols; /* as stored */
    uint64_t block_weights;
    uint32_t axis;       /* 0 row units, 1 column units */
    uint32_t source_count;
    uint64_t col_sources; /* bit s: source s is read by columns (units of [H, n]) */
    uint32_t src_wait[INGOT_CUDA_MAX_SOURCES]; /* walk index of source s, or WALK_READY */
} ingot_cuda_walk_tensor;

/** The walk: its tensors, items and counter. */
typedef struct {
    uint64_t tensors;     /* ingot_cuda_walk_tensor[tensor_count] */
    uint64_t items;       /* u32 pairs (tensor, block) */
    uint64_t item_count;
    uint64_t next;        /* u32: the next item (zeroed before a launch) */
    uint64_t wait_limit;  /* GPU: SM clock cycles; CPU reference: polls without progress */
    uint32_t tensor_count;
    uint32_t pad;
    uint64_t profile;     /* 0, or u64[item_count][INGOT_CUDA_WALK_PROF] per item (the kernel
                             built with INGOT_CUDA_WALK_PROFILE fills it) */
} ingot_cuda_walk;

/** Profile counters of one item (SM cycles and iterations of its half-warp). */
enum {
    INGOT_CUDA_PROF_CYCLES = 0,  /* from the item's take to its end */
    INGOT_CUDA_PROF_ITERS,       /* loop iterations */
    INGOT_CUDA_PROF_WAIT_ITERS,  /* iterations not ready */
    INGOT_CUDA_PROF_WAIT_CYCLES, /* cycles of those */
    INGOT_CUDA_PROF_UNIT_CHECKS, /* walk_unit_blocked calls (lane 0) */
    INGOT_CUDA_PROF_SMID,
    INGOT_CUDA_WALK_PROF
};

/**
 * Parts of row r: the blocks it lies in (rows of 2^18 weights or fewer: 1 or 2).
 *
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
INGOT_CUDA_FN uint32_t ingot_cuda_walk_row_parts(uint64_t r, uint64_t cols, uint64_t block) {
    return (uint32_t)(((r + 1) * cols - 1) / block - r * cols / block + 1);
}

/**
 * Whether row `r` of walk tensor t is decoded (all its parts). parts: the row_parts array.
 *
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
INGOT_CUDA_FN int ingot_cuda_walk_row_ready(const ingot_cuda_walk_tensor *t,
                                            const volatile uint32_t *parts, uint64_t r) {
    return parts[r] >= ingot_cuda_walk_row_parts(r, t->cols, t->block_weights);
}

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_INGOT_CUDA_WALK_H */
