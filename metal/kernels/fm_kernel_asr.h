/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file fm_kernel_asr.h
 * @brief Audio-encoder family: the ops a Whisper-style encoder (conv stem +
 *   pre-LN transformer with windowed bidirectional attention) needs beside
 *   the BF16 GEMM, plus the SwiGLU a dense decoder layer needs.
 *
 *   - fm_layer_norm_bias     LayerNorm with gain and bias, per row
 *   - fm_gelu_erf            GELU (erf form) in place
 *   - fm_im2col_3x3s2        3x3 stride-2 pad-1 patches of a channel-last
 *                            input, one row per output pixel
 *   - fm_attn_window_bidir   softmax(q k^T / sqrt(d)) v inside each window
 *                            of a block-diagonal mask
 *   - fm_add_rows_indexed    x[t] += table[idx[t]] (positional embeddings
 *                            that restart every chunk)
 *   - fm_swiglu              out = silu(g) * u
 *
 *   Every function validates its shapes and returns 0, or -1 without
 *   dispatching anything. All operands are fm_bufref, float32 unless noted.
 *
 * @status Implemented and tested against CPU references
 *   (metal/tests/test_metal_asr.c).
 * @issues None
 * @todo None
 *
 * FUNCTION-CONSTANT INDICES OWNED BY THIS FAMILY: 300-319 (none in use).
 */

#ifndef FOUNDRY_METAL_KERNEL_ASR_H
#define FOUNDRY_METAL_KERNEL_ASR_H

#include "metal/fm_metal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Longest window fm_attn_window_bidir accepts (keys per window), and the
 * largest head_dim (a multiple of 32). */
#define FM_ASR_ATTN_MAX_WINDOW   128
#define FM_ASR_ATTN_MAX_HEAD_DIM 128

/* fm_im2col_3x3s2 output row orders. */
#define FM_IM2COL_ROWS_YX 0   /* row = (sample, oy, ox) */
#define FM_IM2COL_ROWS_XY 1   /* row = (sample, ox, oy) */

/**
 * y[r] = (x[r] - mean) / sqrt(var + eps) * g + b, mean and var over d
 * (two passes, as a CPU reference does). y may alias x.
 *
 * Thread-safe: no (shares the global command buffer)  Reentrant: no  Signal-safe: no
 */
int fm_layer_norm_bias(fm_bufref x, fm_bufref g, fm_bufref b, fm_bufref y,
                       int rows, int d, float eps);

/** x = 0.5 x (1 + erf(x / sqrt 2)) for n floats, in place (fm_bf16_gelu_ref). */
int fm_gelu_erf(fm_bufref x, size_t n);

/**
 * Patches of in [n][h][w][c] (channel-last) for a 3x3 stride-2 conv with
 * zero padding 1: out[row][ic * 9 + ky * 3 + kx] = in[s][2 oy - 1 + ky][2 ox - 1 + kx][ic]
 * (0 outside), ho = (h + 1) / 2, wo = (w + 1) / 2, row order `order`.
 * The column order is the checkpoint's [out][in][3][3] weight layout, so the
 * conv is then fm_gemm_bf16 with that weight, giving [rows][c_out]
 * (channel-last again for FM_IM2COL_ROWS_YX).
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int fm_im2col_3x3s2(fm_bufref in, fm_bufref out, int n, int h, int w, int c, int order);

/**
 * Bidirectional attention inside windows: tokens win[i] .. win[i + 1] - 1
 * attend only to each other (n_win windows, win[n_win] == n_tok, each at
 * most FM_ASR_ATTN_MAX_WINDOW long). q, k, v, out are [n_tok][n_head * head_dim];
 * scale 1 / sqrt(head_dim). `win` is (n_win + 1) int32 on the GPU side.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int fm_attn_window_bidir(fm_bufref q, fm_bufref k, fm_bufref v, fm_bufref out,
                         fm_bufref win, int n_tok, int n_head, int head_dim, int n_win);

/**
 * x[t][:] += table[idx[t]][:] for t < rows (rows of d floats; idx int32,
 * each < table_rows; checked by the caller).
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int fm_add_rows_indexed(fm_bufref x, fm_bufref table, fm_bufref idx, int rows, int d);

/** out[i] = g[i] / (1 + exp(-g[i])) * u[i], n floats (out may alias g or u). */
int fm_swiglu(fm_bufref g, fm_bufref u, fm_bufref out, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_METAL_KERNEL_ASR_H */
