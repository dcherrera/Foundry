/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_rows.h
 * @brief  Dense matvecs with one warp per row (matvec_rows.cu; one row of x or two), for short rows where the
 *         block-per-row fc_matvec_{f32,f16,bf16}_ctx are bound by their per-row reduction, not by bytes. The
 *         tree kernels of the same module give the block-per-row kernels' bits: fc_matvec_{f32,f16,bf16}{,_nx}_ctx
 *         take them whenever the shape fits (cols a multiple of 256), so every caller gets them with no change.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef FC_CUDA_ROWS_H
#define FC_CUDA_ROWS_H

/* Are the warp-per-row kernels loaded on ctx? */
int fc_matvec_rows_available_ctx(fc_cuda_ctx *ctx);

/* out[rows] = W x, W [rows][cols] F32 / F16 / BF16 rows `row_stride` bytes apart. Queued on ctx's stream:
 * 0, or -1 with nothing queued when the kernel is absent or the shape does not fit (cols * element size a
 * multiple of 16 bytes, row_stride a multiple of 16 and at least the row, w and x 16-byte aligned, buffers
 * large enough); the caller then uses fc_matvec_<type>_ctx. Rounding differs from those kernels (see
 * matvec_rows.cu), so a caller that needs their exact results keeps them. */
int fc_matvec_f32_wr_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                         int row_stride);
int fc_matvec_f16_wr_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                         int row_stride);
int fc_matvec_bf16_wr_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                          int row_stride);

/* Are the two-row kernels loaded on ctx (an older PTX header has none)? */
int fc_matvec_rows2_available_ctx(fc_cuda_ctx *ctx);

/* The same for two rows of x ([2][cols]) into out ([2][rows]), each weight read once: row k of out is bit for bit
 * what fc_matvec_<type>_wr_ctx gives on row k of x. 0, or -1 with nothing queued (as above, x and out sized for
 * two rows). */
int fc_matvec_f32_wr2_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                          int row_stride);
int fc_matvec_f16_wr2_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                          int row_stride);
int fc_matvec_bf16_wr2_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                           int row_stride);

/* Are the tree kernels (the block-per-row kernels' bits, one warp a row) loaded on ctx? */
int fc_matvec_tree_available_ctx(fc_cuda_ctx *ctx);

/* on = 0: fc_matvec_{f32,f16,bf16}{,_nx}_ctx launch the block-per-row kernels (tests, timing; FC_MATVEC_TREE=0
 * at context load does the same); 1: the tree kernels where the shape fits (the default). */
void fc_matvec_tree_set_ctx(fc_cuda_ctx *ctx, int on);

#endif /* FC_CUDA_ROWS_H */
