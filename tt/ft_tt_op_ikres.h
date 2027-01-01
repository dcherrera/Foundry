/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_op_ikres.h
 * @brief Host driver for the Inkling residual-stream program (`ikres`): the short convs with their residual adds and
 *   the depth mixes (attention over the block rows) with their RMS norms, the stream held as three exact bf16 pieces.
 *   The device half is kernels/resident_ikres_protocol.h (the layouts, the modes, the words); tests/test_ikres_ops.c
 *   pins the pair off-hardware, tests/test_ikres_card.c on the card against tests/ft_tt_ikres_model.h.
 * @status New 2026-12-24 (Inkling p150: the residual stream on the card).
 * @issues None
 * @todo None
 *
 * The builders lay host fp32 data out in the program's layouts (bf16 tiles in face order, `uint16_t` arrays of
 * FT_TT_OP_IKRES_TILE_VALUES a tile): a stream vector (dense, three pieces), the conv taps (dense, three pieces), the
 * queries and gamma (dense, three pieces), the constants operand.
 */
#ifndef FT_TT_OP_IKRES_H
#define FT_TT_OP_IKRES_H

#include <stddef.h>
#include <stdint.h>

#include "ft_tt_launch.h"
#include "ft_tt_op_dispatch.h"

#define FT_TT_OP_IKRES_WORDS 16u
#define FT_TT_OP_IKRES_TILE_VALUES 1024u
#define FT_TT_OP_IKRES_MAX_ROWS 8u
#define FT_TT_OP_IKRES_MAX_QUERIES 4u
#define FT_TT_OP_IKRES_CB_COUNT 17u

/** The program's shape: E = 32 * strip_tiles values a vector (strip_tiles <= 96). */
typedef struct ft_tt_op_ikres_residency {
    uint32_t strip_tiles;
} ft_tt_op_ikres_residency;

/** Dense tiles a vector piece spans: ceil(strip_tiles / 32). */
uint32_t ft_tt_op_ikres_dense_tiles(uint32_t strip_tiles);
/** Tiles of one pool vector (three pieces). */
uint32_t ft_tt_op_ikres_vector_tiles(uint32_t strip_tiles);
/** Tiles of the constants operand. */
uint32_t ft_tt_op_ikres_const_tiles(void);

size_t ft_tt_op_ikres_l1_bytes(const ft_tt_op_ikres_residency *residency);

/** Place the triad's 17 circular buffers (kernels/cb_tables/ikres_float16b.cbtable). FT_TT_OK; FT_TT_EINVAL; FT_TT_ENOMEM. */
int ft_tt_op_ikres_place_cbs(const ft_tt_op_ikres_residency *residency,
                             ft_tt_launch_cb_entry out_entries[FT_TT_OP_IKRES_CB_COUNT], void *buffer,
                             size_t buffer_bytes, uint64_t *out_mask);

/** Every descriptor's common operands. `self_x` / `self_y`: the core's own NoC coordinate. */
typedef struct ft_tt_op_ikres_common {
    uint32_t strip_tiles;
    ft_tt_op_operand constants; /**< ft_tt_op_ikres_build_constants() */
    ft_tt_op_operand pool;      /**< vector v at address + v * vector tiles * 2048 */
    uint32_t self_x, self_y;
    uint32_t red;               /**< tests only: kIrRed* bits */
    uint32_t mix32;             /**< 1: MIX at three pieces throughout (kIrFlagMix32) */
} ft_tt_op_ikres_common;

/**
 * CONV: pool[out] = conv(x; history; taps) [+ pool[cur] when `residual`], then x over the oldest history row.
 * `x` a row-0 strip, `taps` ft_tt_op_ikres_build_taps(), `history` three dense rows (dense_tiles tiles each),
 * `order` the history rows oldest first. FT_TT_OK or FT_TT_EINVAL.
 */
int ft_tt_op_ikres_conv_words(const ft_tt_op_ikres_common *c, uint32_t cur, uint32_t out, int residual,
                              const ft_tt_op_operand *x, const ft_tt_op_operand *taps, const ft_tt_op_operand *history,
                              const uint32_t order[3], uint32_t out_words[FT_TT_OP_IKRES_WORDS]);

/**
 * CONV as ft_tt_op_ikres_conv_words() with the ring at step `step` (< 2^31): history rows (step + k) % 3, oldest
 * first, named by the count itself (FIR_ORDER_COUNTER), so the word is linear in the step. FT_TT_OK or FT_TT_EINVAL.
 */
int ft_tt_op_ikres_conv_words_at(const ft_tt_op_ikres_common *c, uint32_t cur, uint32_t out, int residual,
                                 const ft_tt_op_operand *x, const ft_tt_op_operand *taps,
                                 const ft_tt_op_operand *history, uint32_t step,
                                 uint32_t out_words[FT_TT_OP_IKRES_WORDS]);

/** ADD: pool[out] = pool[cur] + v (`v` a dense three-piece vector, ft_tt_op_ikres_build_vector()). */
int ft_tt_op_ikres_add_words(const ft_tt_op_ikres_common *c, uint32_t cur, uint32_t out, const ft_tt_op_operand *v,
                             uint32_t out_words[FT_TT_OP_IKRES_WORDS]);

/**
 * MIX: the `nr` pool vectors `rows` under `nq` queries (ft_tt_op_ikres_build_queries()), output j into row 0 of the
 * strip at outputs->address + j * stride; `gamma` (ft_tt_op_ikres_build_gamma()) or NULL: the outputs RMS-normed.
 * c->mix32: the mix at three pieces throughout (resident_ikres_protocol.h kIrFlagMix32).
 */
int ft_tt_op_ikres_mix_words(const ft_tt_op_ikres_common *c, const uint32_t *rows, uint32_t nr, uint32_t nq,
                             const ft_tt_op_operand *queries, const ft_tt_op_operand *gamma,
                             const ft_tt_op_operand *outputs, uint32_t stride, uint32_t out_words[FT_TT_OP_IKRES_WORDS]);

/**
 * MIX without a norm, each output also as a stream vector: output j's three pieces at pool vector pool_out + j
 * (resident_ikres_protocol.h kIrFlagPool); the strips as ft_tt_op_ikres_mix_words' (the same bytes). The rows must
 * not be among the outputs' vectors.
 */
int ft_tt_op_ikres_mix_pool_words(const ft_tt_op_ikres_common *c, const uint32_t *rows, uint32_t nr, uint32_t nq,
                                  const ft_tt_op_operand *queries, const ft_tt_op_operand *outputs, uint32_t stride,
                                  uint32_t pool_out, uint32_t out_words[FT_TT_OP_IKRES_WORDS]);

/**
 * CTL: a loop visit's FFN controller gates and the FFN norm (resident_ikres_protocol.h kIrModeCtl): pool vectors x
 * and msg, `gates` two bf16 row-0 strips (forget, then gain at + strip_tiles tiles), `gamma`
 * (ft_tt_op_ikres_build_gamma()), into row 0 of `output`. c->mix32: x and msg at three pieces, else h + m.
 */
int ft_tt_op_ikres_ctl_words(const ft_tt_op_ikres_common *c, uint32_t x, uint32_t msg, const ft_tt_op_operand *gates,
                             const ft_tt_op_operand *gamma, const ft_tt_op_operand *output,
                             uint32_t out_words[FT_TT_OP_IKRES_WORDS]);

/** The constants operand: ft_tt_op_ikres_const_tiles() tiles (resident_ikres_protocol.h §4). */
void ft_tt_op_ikres_build_constants(uint32_t strip_tiles, float eps_mix, float eps_norm, float conv_scale,
                                    uint16_t *out);

/** x (32 * strip_tiles values) as a pool vector (ft_tt_op_ikres_vector_tiles() tiles). */
void ft_tt_op_ikres_build_vector(const float *x, uint32_t strip_tiles, uint16_t *out);
/** A pool vector back to fp32 (h + m + l). */
void ft_tt_op_ikres_read_vector(const uint16_t *tiles, uint32_t strip_tiles, float *out);
/** The conv taps w [E][4] (the model's layout) as 4 x 3 x dense tiles. */
void ft_tt_op_ikres_build_taps(const float *w, uint32_t strip_tiles, uint16_t *out);
/** nq queries [nq][E], each a dense three-piece vector (ft_tt_op_ikres_build_vector's layout): 3 * nq * dense_tiles
 *  tiles. */
void ft_tt_op_ikres_build_queries(const float *q, uint32_t nq, uint32_t strip_tiles, uint16_t *out);
/** gamma [E] as a dense three-piece vector (ft_tt_op_ikres_build_vector's layout): 3 * dense_tiles tiles. */
void ft_tt_op_ikres_build_gamma(const float *gamma, uint32_t strip_tiles, uint16_t *out);
/** x's three exact bf16 pieces. */
void ft_tt_op_ikres_split3(float x, uint16_t *h, uint16_t *m, uint16_t *l);

#endif /* FT_TT_OP_IKRES_H */
