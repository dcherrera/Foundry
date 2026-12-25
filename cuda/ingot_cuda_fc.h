/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_cuda_fc.h
 * @brief  Ingot decode through foundry's fc_cuda (the driver layer Pantheon uses; no -lcuda):
 *         one coded tensor decoded on a die at load (ingot_fc_decode), and coded MoE experts
 *         decoded on demand. One layer's coded experts stay resident as plain device
 *         images (gate, up, down: subsets of the same experts in the same order). Each step, a
 *         device route maps the router's expert ids to slots, and the coded experts it listed
 *         decode into ring slots of the layer's BF16 regions, so the MoE kernels read every
 *         selected expert as BF16 at its slot, exactly as if it were resident.
 *
 * @status Active
 * @issues None
 * @todo   None
 *
 * Every launch goes on the die's stream with no host sync, so a step orders with the MoE
 * kernels after it and can be captured in a graph. Region layout: slot s of a matrix starts at
 * s * rows * cols BF16 weights from its `out` base; resident experts fill slots from the map,
 * ring slots are ring .. ring + ring_slots - 1. A step's distinct coded experts must fit the ring:
 * always true when it routes at most ring_slots ids; a larger step (a prefill chunk) is the
 * caller's to split by tokens.
 */
#ifndef FOUNDRY_INGOT_CUDA_FC_H
#define FOUNDRY_INGOT_CUDA_FC_H

#include <stdint.h>

#include "cuda/fc_cuda.h"
#include "ingot/container/ingot_format.h"
#include "ingot/container/ingot_reader.h"

#ifdef __cplusplus
extern "C" {
#endif

/** The decode kernels loaded on one die. Opaque. */
typedef struct ingot_fc ingot_fc;

/**
 * Load the kernels (PTX text of ingot_cuda_kernels.cu; NULL: the copy embedded in foundry's
 * fc_cuda_ptx.h) into ctx.
 * @return 0, -INGOT_EIO (load failed, no embedded copy, or a kernel is missing) or -INGOT_ENOMEM
 *
 * Thread-safe: no (the die's owner)   Reentrant: yes   Signal-safe: no
 */
int ingot_fc_open(fc_cuda_ctx *ctx, const char *ptx, ingot_fc **out);
void ingot_fc_close(ingot_fc *k);

/**
 * Decode one coded tensor on the die into `out` (at least e->source_size bytes): the source
 * tensor's bytes. Q8_0 mode 3, or BF16 mode 1 (plain). Waits for the die and checks every block's
 * end state; the caller checks the decoded bytes' hash (e->hash) before trusting them.
 *
 * @return 0, -INGOT_EUNSUPPORTED (another mode or dtype: decode it on the CPU), -INGOT_ECORRUPT (a
 *         block failed its end checks), -INGOT_EFORMAT (payload refused), -INGOT_EINVAL,
 *         -INGOT_EIO or -INGOT_ENOMEM
 *
 * Thread-safe: no (the die's owner)   Reentrant: yes   Signal-safe: no
 */
int ingot_fc_decode(ingot_fc *k, const ingot_entry *e, const uint8_t *payload, uint64_t size,
                    fc_buffer *out);

/**
 * As ingot_fc_decode, into host memory: decoded into a device scratch kept for the next call
 * (until ingot_fc_close), copied back through pinned staging. The die-side half of a load that
 * decodes on the device and then lays the tensor out on the host.
 *
 * @return as ingot_fc_decode (-INGOT_ENOMEM also when the die has no room for the scratch)
 *
 * Thread-safe: no (the die's owner)   Reentrant: yes   Signal-safe: no
 */
int ingot_fc_decode_to_host(ingot_fc *k, const ingot_entry *e, const uint8_t *payload,
                            uint64_t size, uint8_t *dst);

/** Free the device scratch _to_host keeps between calls (the next call allocates it again). */
void ingot_fc_trim(ingot_fc *k);

/** Time spent in ingot_fc_decode / _to_host since ingot_fc_open, by phase (wall seconds). */
typedef struct {
    uint64_t tensors;      /* decoded on the die */
    uint64_t coded_bytes;  /* their payloads */
    uint64_t source_bytes; /* their decoded bytes */
    double build_s;        /* checking the payload and laying out the image's tables */
    double put_s;          /* queuing the image's copy to the die (reads the block area) */
    double kernel_s;       /* the copy's tail and the decode launch, to the die's sync */
    double get_s;          /* copying the decoded tensor back (_to_host only) */
} ingot_fc_stats;

/** Copy out k's phase times. */
void ingot_fc_get_stats(const ingot_fc *k, ingot_fc_stats *out);

enum { INGOT_FC_MATRICES = 3 }; /* gate, up, down */

/** One matrix of a layer's coded experts. */
typedef struct {
    const ingot_entry *entry; /* plain BF16, 3-D [coded experts, rows, cols] */
    const uint8_t *payload;   /* framed payload (copied to the device; may be freed after) */
    uint64_t size;
    fc_buffer *out;           /* the layer's BF16 region of this matrix (slot 0 at its start) */
} ingot_fc_matrix;

/** One layer's coded experts on a die. Opaque. */
typedef struct ingot_fc_experts ingot_fc_experts;

/**
 * Upload a layer's coded experts.
 *
 * @param k         Kernels on the die
 * @param m         Gate, up and down: the same coded experts, in the same order
 * @param map       [n_expert]: >= 0 resident slot; < 0 coded, payload group -map[e] - 1
 * @param n_expert  Router width
 * @param ring        First ring slot
 * @param ring_slots  Ring size (every out region holds ring + ring_slots slots)
 * @param out         Out: experts, freed with ingot_fc_experts_free
 * @return          0, -INGOT_EINVAL (shapes or map disagree), -INGOT_EFORMAT, -INGOT_EIO or
 *                  -INGOT_ENOMEM
 *
 * Thread-safe: no   Reentrant: yes   Signal-safe: no
 */
int ingot_fc_experts_create(ingot_fc *k, const ingot_fc_matrix m[INGOT_FC_MATRICES],
                            const int32_t *map, uint32_t n_expert, uint32_t ring,
                            uint32_t ring_slots, ingot_fc_experts **out);

/**
 * Enqueue one step: route ids [n] (device int32, router order) to slot [n] (device int32), then
 * decode the listed coded experts of all three matrices into their ring slots (a launch of
 * min(n, ring_slots) pairs).
 * @return 0, -INGOT_EINVAL (n of 0) or -INGOT_EIO (launch failed)
 *
 * Thread-safe: no   Reentrant: yes   Signal-safe: no
 */
int ingot_fc_experts_step(ingot_fc_experts *x, fc_buffer *ids, uint32_t n, fc_buffer *slot);

/**
 * Distinct coded experts of the last step (syncs the die); above ring_slots means it overflowed
 * the ring and its output is wrong.
 *
 * Thread-safe: no   Reentrant: yes   Signal-safe: no
 */
uint32_t ingot_fc_experts_last_count(ingot_fc_experts *x);

/** Ring size given at create. */
uint32_t ingot_fc_experts_ring_slots(const ingot_fc_experts *x);

/**
 * Blocks whose last decode failed its end checks, over all three matrices (syncs the die; for
 * tests and audits).
 *
 * Thread-safe: no   Reentrant: yes   Signal-safe: no
 */
uint32_t ingot_fc_experts_bad_blocks(ingot_fc_experts *x);

/** Device bytes the experts hold (images, map, list, params, status). */
uint64_t ingot_fc_experts_device_bytes(const ingot_fc_experts *x);

void ingot_fc_experts_free(ingot_fc_experts *x);

/* ---- Match tensors at load: walks with a resident partner pool ---------------------------- */

/** A coded file's match (mode 7) entries decoded on one die for a loader. Opaque. */
typedef struct ingot_fc_match ingot_fc_match;

/**
 * Plan the file's match entries (their side streams: which rows of which tensors each reads),
 * grouped into batches of payload-order runs of one layer.
 * @return 0, -INGOT_EUNSUPPORTED (external refs, a predict entry or a non-BF16 source: decode on
 *         the CPU), -INGOT_EFORMAT or -INGOT_ENOMEM
 *
 * Thread-safe: no (the die's owner)   Reentrant: yes   Signal-safe: no
 */
int ingot_fc_match_open(ingot_fc *k, const ingot_reader *r, ingot_fc_match **out);

/**
 * Entry i's decoded bytes into dst (its source_size). The first request in a batch decodes that
 * batch after the batches it reads (and theirs), each in one walk launch, so any request order
 * works and holds only what the request needs; a decoded entry stays on the die until it is
 * requested; afterwards only the rows other batches read stay, in a compact per-tensor buffer,
 * until every batch reading them is decoded. The caller checks the hash.
 * @return 0, -INGOT_EUNSUPPORTED (not a match entry), -INGOT_ENOMEM (no room on the die: decode
 *         it on the CPU), -INGOT_ECORRUPT (a block failed its checks or a wait gave up),
 *         -INGOT_EINVAL or -INGOT_EIO
 *
 * Thread-safe: no (the die's owner)   Reentrant: yes   Signal-safe: no
 */
int ingot_fc_match_to_host(ingot_fc_match *m, size_t i, uint8_t *dst);

/** What the match lane did: batches (one walk launch each), gather launches, times, memory. */
typedef struct {
    uint64_t tensors, weights, walks, gathers;
    double build_s, put_s, kernel_s, gather_s, get_s;
    uint64_t pool_peak, held_peak; /* compact rows; everything the lane holds on the die */
} ingot_fc_match_stats;

void ingot_fc_match_get_stats(const ingot_fc_match *m, ingot_fc_match_stats *out);

/** Free everything the lane holds on the die (NULL is a no-op). */
void ingot_fc_match_close(ingot_fc_match *m);

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_INGOT_CUDA_FC_H */
