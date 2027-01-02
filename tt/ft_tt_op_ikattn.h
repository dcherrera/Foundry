/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_op_ikattn.h
 * @brief Host driver for the BIASED, SINKED flash-decode attention (`ikattn`, Inkling 2's
 *   attention): one GQA group's query against one KV head's cache with a learned relative
 *   bias per (head, distance) and a per-head sink logit. The device half is
 *   kernels/resident_ikattn_protocol.h; tests/test_ikattn_ops.c pins the pair off-hardware.
 * @status New 2026-12-18. Off-hardware: test_ikattn_ops; on the card: test_ikattn_card, test_ikattn_pre_card.
 *   2026-12-23 every input hi / lo; 2026-12-24 three pieces and spread sums (kernels/resident_ikattn_protocol.h
 *   §5).
 * @issues None
 * @todo None
 *
 *     s_hj  = (q_h / sqrt(head_dim)) . k_j + r_h . B[bias_row0 + j]
 *     out_h = sum_j exp(s_hj) v_j / (exp(sink_h) + sum_j exp(s_hj))
 *
 * Everything else is ft_tt_op_attention.h's decode op: the K / V layout (ft_tt_op_memory.h
 * PART 1), Q and the output in the activation layout, the constants' first
 * FT_TT_OP_ATTENTION_CONST_TILES tiles (ft_tt_op_attention_build_constants()), the online
 * softmax, the masks and the block-prefetch invariant.
 *
 * THREE PIECES. The card takes every input as three bf16 values p0 = bf16(x), p1 = bf16(x - p0), p2 = bf16(x - p0 - p1)
 * (ft_tt_op_ikattn_split3()), whose sum is x (resident_ikattn_protocol.h §5):
 * - K / V: ft_tt_op_ikattn_kv_layout_init() (ft_tt_op_memory.h's layout at three times the head dim: a position
 *   tile's dim tiles' piece 0, then piece 1, then piece 2; ft_tt_op_ikattn_kv_tile_offset()).
 * - Q (the plain program): the host's Qs = q x 1/sqrt(head_dim) in fp32, 3 * dim_tiles tiles a head (piece 0's dim
 *   tiles, then piece 1's, then piece 2's; the plain decode pack, row query_row), Q's base the group's first head's.
 *   The PRE program folds the scale itself (the PRE header's word 4).
 * - THE AUX OPERAND's logical tile i is the triple of tiles 3i + p.
 *
 * THE BIAS TABLE. Row-major, FT_TT_OP_IKATTN_BIAS_ROW_BYTES a row: three pieces of
 * FT_TT_OP_IKATTN_BIAS_PIECE_VALUES (the 16 relative weights' piece; in piece 0 the mask weight in column 16: 0, or
 * FT_TT_OP_ATTENTION_MASK_VALUE for a position the query must not see; zeros). It sits in the
 * constants operand right after the standard tiles. Cache
 * position j of a descriptor reads row `bias_row0 + j`, so the host lays a table out by
 * distance and points `bias_row0` at the row of position 0's distance:
 * ft_tt_op_ikattn_build_table() + ft_tt_op_ikattn_bias_row0().
 *
 * THE AUX OPERAND (Q's coordinate): logical tile 0 the sinks (row 0, column h = head h), logical
 * tiles 1.. the relative queries (row 0, head h's 16 values at flat columns 16h..16h+15), each a
 * triple of pieces: Inkling's `attn_sink_proj` and `attn_rel` matvec outputs, 3 x (1 + n_head * 16 / 32) tiles.
 *
 */
#ifndef FT_TT_OP_IKATTN_H
#define FT_TT_OP_IKATTN_H

#include <stddef.h>
#include <stdint.h>

#include "ft_tt_launch.h"
#include "ft_tt_op_attention.h"
#include "ft_tt_op_dispatch.h"
#include "ft_tt_op_memory.h"

typedef enum ft_tt_op_ikattn_field {
    FT_TT_OP_IKATTN_HEADS = 0,     /**< q_rows | query_row << 8 | q_first << 16 */
    FT_TT_OP_IKATTN_TILES = 1,     /**< dim_tiles | block_tiles << 8 */
    FT_TT_OP_IKATTN_KV_POSITIONS = 2,
    FT_TT_OP_IKATTN_CAPACITY_TILES = 3,
    FT_TT_OP_IKATTN_BIAS_ROW0 = 4,
    FT_TT_OP_IKATTN_AUX_BASE = 5,
    FT_TT_OP_IKATTN_Q_COORD = 6,
    FT_TT_OP_IKATTN_Q_BASE = 7,
    FT_TT_OP_IKATTN_K_COORD = 8,
    FT_TT_OP_IKATTN_K_BASE = 9,
    FT_TT_OP_IKATTN_V_COORD = 10,
    FT_TT_OP_IKATTN_V_BASE = 11,
    FT_TT_OP_IKATTN_CONST_COORD = 12,
    FT_TT_OP_IKATTN_CONST_BASE = 13,
    FT_TT_OP_IKATTN_OUT_COORD = 14,
    FT_TT_OP_IKATTN_OUT_BASE = 15,
    FT_TT_OP_IKATTN_WORDS = 16
} ft_tt_op_ikattn_field;

#define FT_TT_OP_IKATTN_PIECES 3u
#define FT_TT_OP_IKATTN_BIAS_ROW_BYTES 192u
#define FT_TT_OP_IKATTN_BIAS_ROW_VALUES 96u
/** Values a piece in a table row (piece p starts at p * this). */
#define FT_TT_OP_IKATTN_BIAS_PIECE_VALUES 32u
#define FT_TT_OP_IKATTN_REL_DIM 16u
#define FT_TT_OP_IKATTN_MASK_COLUMN 16u
/** The seed CB's pages for a group of `q_rows` heads (resident_ikattn_protocol.h fik_seed_pages). */
#define FT_TT_OP_IKATTN_SEED_PAGES(q_rows) (4u * (((q_rows) + 1u) / 2u) + 4u)
/** Byte 3 of the heads word: the output gate fused (resident_ikattn_protocol.h kIkFlagGate). */
#define FT_TT_OP_IKATTN_FLAG_GATE 1u
/** Byte 3, request.flags (resident_ikattn_protocol.h): only the live blocks run (kIkFlagLive); PRE: the pre-ops'
 *  reads under one barrier (kIkFlagBatch), the zeros and the seed's constants written once a residency
 *  (kIkFlagOnce). */
#define FT_TT_OP_IKATTN_FLAG_LIVE 2u
#define FT_TT_OP_IKATTN_FLAG_BATCH 4u
#define FT_TT_OP_IKATTN_FLAG_ONCE 8u
/** PRE: the group's pre-ops split by role (kIkFlagRoles, resident_ikattn_protocol.h §4c): the K and V rows computed
 *  once a group. The descriptor carries ft_tt_op_ikattn_roles_extension()'s block in the parameter slot after its
 *  extension. */
#define FT_TT_OP_IKATTN_FLAG_ROLES 16u
#define FT_TT_OP_IKATTN_FLAGS (FT_TT_OP_IKATTN_FLAG_LIVE | FT_TT_OP_IKATTN_FLAG_BATCH | FT_TT_OP_IKATTN_FLAG_ONCE | \
                               FT_TT_OP_IKATTN_FLAG_ROLES)
/** request.reds, test only (kIkRed*): the window one block late (with live), the sinks once (with once), the K
 *  member's K row never written (with roles). */
#define FT_TT_OP_IKATTN_RED_LIVE 1u
#define FT_TT_OP_IKATTN_RED_ONCE 2u
#define FT_TT_OP_IKATTN_RED_ROLES 4u
/** A member's role in its group's pre-ops (§4c). */
#define FT_TT_OP_IKATTN_ROLE_ALL 0u
#define FT_TT_OP_IKATTN_ROLE_K 1u
#define FT_TT_OP_IKATTN_ROLE_V 2u
#define FT_TT_OP_IKATTN_ROLE_Q 3u
/** Bytes of the PRE sync words at the end of CB_BSTAGE (§4b's two, §4c's two), zeroed by the host before a boot. */
#define FT_TT_OP_IKATTN_PRE_SYNC_BYTES 16u

/* CB indices (the compile-time args the triad is built with): the plain op's sixteen, then
 * the relative query, the bias block, the seed tiles and the bias staging. */
#define FT_TT_OP_IKATTN_CB_R      17u
#define FT_TT_OP_IKATTN_CB_B      18u
#define FT_TT_OP_IKATTN_CB_SEED   19u
#define FT_TT_OP_IKATTN_CB_BSTAGE 15u
#define FT_TT_OP_IKATTN_CB_COUNT  20u

/** The plain residency (q_rows, dim_tiles, block_tiles, tile_bytes 2048): bf16 KV only. */
typedef ft_tt_op_attention_residency ft_tt_op_ikattn_residency;

size_t ft_tt_op_ikattn_l1_bytes(const ft_tt_op_ikattn_residency *residency);
uint32_t ft_tt_op_ikattn_max_block_tiles(uint32_t q_rows, uint32_t dim_tiles);

/**
 * Place the triad's twenty circular buffers (resident_ikattn_protocol.h §5; T = spread tiles, D = dim tiles, B =
 * block tiles): K / V 2 blocks of 3BD, Q 3TD + D (the pieces, then a fused gate), S 3TB (S, then P), M_A / M_B T,
 * C 3T (c), O 3T(D + 1) (the carried output tiles and the sum), PV 3T (one output tile's normalised pieces), QSTAGE
 * the larger of the plain Q / aux staging and the PRE inputs, OUT 2D, R 3T, B 2 x 3B, SEED 4T + 3, BSTAGE 3B; QS,
 * SCRATCH, L and LSUM 1 (unused).
 *
 * @return FT_TT_OK; FT_TT_EINVAL; FT_TT_ENOMEM if it does not fit the arena
 */
int ft_tt_op_ikattn_place_cbs(const ft_tt_op_ikattn_residency *residency,
                              ft_tt_launch_cb_entry out_entries[FT_TT_OP_IKATTN_CB_COUNT],
                              void *buffer, size_t buffer_bytes, uint64_t *out_mask);

/**
 * The `ikattn_pre` program's four sync words (resident_ikattn_protocol.h §4b, §4c): the last
 * FT_TT_OP_IKATTN_PRE_SYNC_BYTES of CB_BSTAGE in a placement ft_tt_op_ikattn_place_cbs() made. The host writes them
 * zero before the residency boots (L1 outlives a process: a value left from the last one would pass the first wait).
 * 0 when the placement has no CB_BSTAGE.
 */
uint32_t ft_tt_op_ikattn_pre_sync_address(const ft_tt_launch_cb_entry entries[FT_TT_OP_IKATTN_CB_COUNT]);

typedef struct ft_tt_op_ikattn_request {
    uint32_t q_rows;         /**< Q heads in the group */
    uint32_t q_first;        /**< the group's first Q head (its index in the aux operand) */
    uint32_t dim_tiles;
    uint32_t block_tiles;    /**< the residency's */
    uint32_t kv_positions;   /**< live cache positions from the K / V base */
    uint32_t capacity_tiles; /**< position tiles the region holds from the K / V base */
    uint32_t query_row;      /**< the query's row in its tiles */
    uint32_t bias_row0;      /**< the bias table's row for cache position 0 */
    ft_tt_op_operand query;  /**< the group's first Q tile */
    uint32_t aux_address;    /**< the aux operand, on query's coordinate */
    ft_tt_op_operand keys, values;
    ft_tt_op_operand constants; /**< the standard tiles, then the bias table */
    ft_tt_op_operand output;
    uint32_t gated;          /**< 1: out = sigmoid(gate) x attention in fp32 (the gate's address in the extension,
                              *   ft_tt_op_ikattn_gate_extension()); 0: the attention alone */
    uint32_t flags;          /**< FT_TT_OP_IKATTN_FLAGS' bits; not the gate */
    uint32_t reds;           /**< FT_TT_OP_IKATTN_RED_* (test only); 0 */
} ft_tt_op_ikattn_request;

/**
 * Encode `request` into the sixteen words. Pure.
 *
 * @return FT_TT_OK; FT_TT_EINVAL on what ft_tt_op_attention_parameters() refuses for a decode
 *         descriptor, a group past head 31, a field past its byte, or an unknown flag. The aux operand has no
 *         coordinate of its own: it must be on query's.
 */
int ft_tt_op_ikattn_parameters(const ft_tt_op_ikattn_request *request,
                               uint32_t out_words[FT_TT_OP_IKATTN_WORDS]);

/** x as three bf16 pieces: p[0] = bf16_rne(x), p[1] = bf16_rne(x - p0), p[2] = bf16_rne(x - p0 - p1) (finite x; their
 *  sum is x for a normal x). */
void ft_tt_op_ikattn_split3(float x, uint16_t p[3]);

/** The K / V cache layout of `kv_heads` heads of `head_dim` (three pieces): ft_tt_kv_cache_layout_init() at
 *  3 * head_dim, bf16. */
int ft_tt_op_ikattn_kv_layout_init(uint32_t kv_heads, uint32_t head_dim, uint32_t capacity_positions,
                                   ft_tt_kv_cache_layout *out_layout);

/** The byte offset of head `head`'s dim tile `dim_tile` (< head_dim / 32) at `position`, piece `piece` (< 3), in a
 *  ft_tt_op_ikattn_kv_layout_init() layout. */
uint64_t ft_tt_op_ikattn_kv_tile_offset(const ft_tt_kv_cache_layout *layout, uint32_t head, uint32_t position,
                                        uint32_t dim_tile, uint32_t piece);

/**
 * Build one layer's bias table: `rows` rows, row w for distance `d_at_row0 - w`. A distance in
 * [0, rel_rows) takes rel_bias[d * 16 .. d * 16 + 15] (fp32, as three pieces: ft_tt_op_ikattn_split3()) and
 * mask 0; a distance >= `window` (0: no window) takes zero weights and the mask; any other
 * (negative, or past rel_rows inside the window) zero weights and mask 0.
 *
 * @param out  rows * FT_TT_OP_IKATTN_BIAS_ROW_VALUES bf16 values
 */
void ft_tt_op_ikattn_build_table(const float *rel_bias, uint32_t rel_rows, uint32_t window,
                                 int64_t d_at_row0, uint32_t rows, uint16_t *out);

/** The bias_row0 for a descriptor whose cache position 0 holds absolute position `first` when
 *  the query sits at absolute position `pos`, over a table whose row 0 is distance
 *  `d_at_row0`: the row of distance pos - first. */
uint32_t ft_tt_op_ikattn_bias_row0(int64_t d_at_row0, uint32_t pos, uint32_t first);

/* ================================================================
 * PRE mode: the `ikattn_pre` program (kernels/resident_ikattn_protocol.h §4)
 * ================================================================
 * The group's pre-ops in the reader, from the visit's RAW strip (the projections as the matmuls wrote them):
 * query.address = the raw strip's tile 0 (q there, the rest at the tile offsets below); aux_address is unused.
 * One more parameter block of FT_TT_OP_IKATTN_WORDS words follows the descriptor's (the extension). */
typedef struct ft_tt_op_ikattn_pre {
    uint32_t k_tile, v_tile, r_tile, sink_tile, tk_tile, tv_tile; /**< raw-strip tile offsets (taps: global only) */
    uint32_t group;                 /**< the KV head */
    ft_tt_op_operand history;       /**< this slot's ring for this group: 6 rows of head_dim fp32 (k 0-2, v 0-2) */
    uint32_t pre_offset;            /**< the PRE constants' byte offset from the constants base (64-aligned) */
    uint32_t kd, qd;                /**< KV and Q channels of the layer (all heads) */
    float tau;                      /**< 1 on a sliding-window layer */
    uint32_t position;              /**< absolute */
    uint32_t global;                /**< dynamic taps and tau */
} ft_tt_op_ikattn_pre;

#define FT_TT_OP_IKATTN_PRE_HEADER_BYTES 64u
#define FT_TT_OP_IKATTN_CONV 4u

int ft_tt_op_ikattn_pre_extension(const ft_tt_op_ikattn_pre *pre, uint32_t out_words[FT_TT_OP_IKATTN_WORDS]);

/** §4c's block for one member: its role, the run's ticket (nonzero, rising a residency, the same for the group's
 *  three descriptors) and the NoC coordinates of its group's K, V and Q members (queue coordinates). */
typedef struct ft_tt_op_ikattn_roles {
    uint32_t role;   /**< FT_TT_OP_IKATTN_ROLE_K / _V / _Q */
    uint32_t ticket;
    uint16_t k_x, k_y, v_x, v_y, q_x, q_y;
} ft_tt_op_ikattn_roles;

/** @return FT_TT_OK; FT_TT_EINVAL for a role past Q, ROLE_ALL (no block needed), a zero ticket or a coordinate past
 *  0xFFFF */
int ft_tt_op_ikattn_roles_extension(const ft_tt_op_ikattn_roles *roles, uint32_t out_words[FT_TT_OP_IKATTN_WORDS]);

/**
 * The fused gate's operand into an extension block (words 14 bits 16-31 and 15; word 14's low half, the PRE flags,
 * is kept): the gate strip's tile 0, in Q's layout (head h's dims at flat columns h * head_dim ..). A gated
 * descriptor carries the extension in either mode: after ft_tt_op_ikattn_pre_extension(), or on zeroed words.
 * @return FT_TT_OK; FT_TT_EINVAL for a coordinate past 255, a zero address or a non-bf16 tile
 */
int ft_tt_op_ikattn_gate_extension(const ft_tt_op_operand *gate, uint32_t words[FT_TT_OP_IKATTN_WORDS]);

/** Bytes of one layer's PRE constants (header, k_conv, v_conv, q_clip, rel_clip), a multiple of 64. */
size_t ft_tt_op_ikattn_pre_bytes(uint32_t kd, uint32_t qd, uint32_t n_head);

/** Lay out one layer's PRE constants into `out` (ft_tt_op_ikattn_pre_bytes() bytes): the header (qk_clip, rel_clip,
 *  eps, conv, the score scale 1.0f / sqrtf(qd / n_head)), k_conv / v_conv [kd][4], q_clip [qd], rel_clip
 *  [n_head * 16], all fp32 as the model holds them. */
void ft_tt_op_ikattn_build_pre(float qk_clip, float rel_clip, float eps, const float *k_conv, const float *v_conv,
                               const float *q_clip, const float *rel_clip_scale, uint32_t kd, uint32_t qd,
                               uint32_t n_head, void *out);

#endif /* FT_TT_OP_IKATTN_H */
