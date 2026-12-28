/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_rows.h
 * @brief  Dense matvecs with one warp per row (matvec_rows.cu), for short rows where the block-per-row
 *         fc_matvec_{f32,f16,bf16}_ctx are bound by their per-row reduction, not by bytes.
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

#endif /* FC_CUDA_ROWS_H */
