/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_match_pools.h
 * @brief  Encoder policy for match mode (not part of the format): which tensors are layer roles,
 *         their coding order, and the pool of earlier tensors a target's partners come from.
 *
 * @status Active
 * @issues None
 * @todo   None
 *
 * A layer role is a 2-D BF16 tensor (or a 3-D [E, R, C] one, see below) named P + A + "." + L + KEY, with A one of layers / blocks /
 * h / layer (the last such "A.<digits>." in the name; A starts the name or follows a '.'), L
 * the layer number and KEY the rest of the name (it starts with '.').
 *
 * KEY is a known suffix (rank) when it is one of: .mlp.gate_proj (0), .mlp.up_proj (1),
 * .mlp.down_proj (2), .self_attn.q_proj / .linear_attn.in_proj_qkv (3), .self_attn.k_proj (4),
 * .self_attn.v_proj (5), .linear_attn.in_proj_z (6), .linear_attn.in_proj_a (7),
 * .linear_attn.in_proj_b (8), .self_attn.o_proj / .linear_attn.out_proj (9), each ".weight".
 * Any other KEY is an other role (rank 10 for row units, 11 for column units). Known readers
 * (ranks 0, 1, 3-8) have row units, writers (2, 9) column units; an other role has column
 * units when KEY ends in ".down_proj.weight", ".o_proj.weight", ".out_proj.weight",
 * ".w2.weight", ".c_proj.weight" or ".wo.weight", else row units. The unit length is the
 * residual width H.
 *
 * A 3-D tensor [E, R, C] is always an other role with row units: the matrix [E * R, C] (the same
 * bytes), E * R units of length C.
 *
 * An expert index is the number in a KEY segment "experts.<digits>.".
 *
 * Coding order inside a layer: known ranks, then other roles by (rank, expert index, KEY bytes).
 * Every pool member precedes its target in that order.
 *
 * Pool of a known target T (layer L, rank r): every known role with the same P and H in layers
 * L - o for each pool offset o, the known roles of layer L with rank < r, and T itself when its
 * units are rows.
 * Pool of an other target T: the role with the same KEY and shape in layers L - o, every known
 * role of layer L with the same H, the other roles of layer L with the same H that precede T
 * (only those with T's expert index, unless expert pooling is on: then every earlier one,
 * nearest first), and T itself when its units are rows.
 */
#ifndef FOUNDRY_INGOT_MATCH_POOLS_H
#define FOUNDRY_INGOT_MATCH_POOLS_H

#include <stddef.h>
#include <stdint.h>

#include "ingot/codec/ingot_predict.h"
#include "ingot/container/ingot_format.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    INGOT_MATCH_ROLE_SUFFIXES = 12,
    INGOT_MATCH_MAX_POOL_LAYERS = 8,
    INGOT_MATCH_RANK_OTHER_ROWS = 10,
    INGOT_MATCH_RANK_OTHER_COLS = 11,
};

/* A 3-D [E, R, C] tensor is a match target or source only when its unit length C and its unit
 * count E * R reach these bounds: shorter units (conv1d weights [N, 1, 4]) cannot pay for a
 * directory entry, and such tensors are left exactly as the previous release leaves them. */
#define INGOT_MATCH_3D_MIN_UNIT_LEN 64
#define INGOT_MATCH_3D_MIN_UNITS 256

/** What a tensor is to the match policy. */
typedef struct {
    int is_role;
    size_t prefix_len;          /* bytes of P */
    size_t num_off;             /* offset of the layer number in the name */
    size_t key_off;             /* offset of KEY in the name */
    long layer;
    long expert;                /* expert index, -1: none */
    int rank;
    ingot_predict_axis axis;
    uint64_t units;
    uint64_t unit_len;
} ingot_match_role;

/**
 * Classify a tensor by name, dtype and shape. @return 1 for a layer role (out filled), else 0
 *
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
int ingot_match_role_of(const char *name, ingot_dtype dtype, int ndim, const uint64_t *shape,
                        ingot_match_role *out);

/** Does role a precede role b in coding order (same P and layer assumed)? */
int ingot_match_role_before(const char *a_name, const ingot_match_role *a, const char *b_name,
                            const ingot_match_role *b);

/**
 * Candidate names of pool member k for a target (k = 0 .. count-1, in pool order), by name:
 * a known target takes, for each pool offset, the 12 known suffixes of that layer, then the
 * 12 of its own layer; an other target takes, for each pool offset, its own KEY, then the 12
 * known suffixes of its own layer. name is empty for a candidate that cannot exist (layer < 0,
 * an own-layer suffix that does not precede the target).
 * @return number of candidate names, or 0
 *
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
size_t ingot_match_pool_names(const char *target_name, const ingot_match_role *t,
                              const int *offsets, size_t offset_count, size_t k, char *name,
                              size_t name_size);

/** Pool offset group of candidate k (>= offset_count: the target's own layer). */
size_t ingot_match_pool_group(const ingot_match_role *t, size_t k);

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_INGOT_MATCH_POOLS_H */
