/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_rife.h
 * @brief  Frame-interpolation kernels (cuda_kernels/rife_ops.cu), bit-exact with cuda/fc_rife_ref.h.
 *
 * @status None
 * @issues None
 * @todo   None
 */
/*
 * fc_cuda_rife.h — frame-interpolation kernels (cuda_kernels/rife_ops.cu). Included by
 * fc_cuda.h.
 *
 * Every kernel here is bit-exact against its C reference (cuda/fc_rife_ref.h). Images are
 * fp32 [C][H][W] (channel-first, batch 1); a channel slice of a bigger buffer is a view
 * (fc_buffer_offset_view). Calls return 0 when launched, -1 (stderr) on bad arguments or when
 * the kernels are absent (an fc_cuda_ptx.h built before rife_ops.cu); probe
 * fc_rife_available_ctx first. Launches are async on ctx's stream. A NULL bias means 0.
 *
 * A 3x3 conv is fc_im2col_3x3_ctx (fc_cuda_encoder.h) into col [HoWo][Cin*9], then
 * fc_sgemm_nt_ctx(weight [Cout][Cin*9], col) -> y [Cout][HoWo], then fc_bias_leaky_chw_ctx.
 * A ConvTranspose 4x4 s2 is fc_sgemm_ctx(weight^T [Cout*16][Cin], x [Cin][HW]) -> cols, then
 * fc_col2im_4x4s2_ctx.
 */
#ifndef FC_CUDA_RIFE_H
#define FC_CUDA_RIFE_H

/* Are the frame-interpolation kernels loaded on ctx? */
int fc_rife_available_ctx(fc_cuda_ctx *ctx);

/* Bilinear resize x [C][h_in][w_in] -> y [C][h_out][w_out] (align_corners off), times mul.
 * y must not alias x. */
int fc_resize_bilinear_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int C, int h_in,
                           int w_in, int h_out, int w_out, float mul);

/* Backward warp of x [C][H][W] by flow [2][H][W] (x then y, pixels), border padding. y must not
 * alias x or flow. */
int fc_warp_bilinear_border_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *flow, fc_buffer *y,
                                int C, int H, int W);

/* Conv epilogue in place on y [C][hw]: y += bias[c], then LeakyReLU(0.2) when leaky. */
int fc_bias_leaky_chw_ctx(fc_cuda_ctx *ctx, fc_buffer *y, fc_buffer *bias, int C, int hw,
                          int leaky);

/* ResConv tail: y = LeakyReLU(conv * beta[c] + x) over [C][hw]; y may be conv or x. */
int fc_resconv_leaky_ctx(fc_cuda_ctx *ctx, fc_buffer *conv, fc_buffer *x, fc_buffer *beta,
                         fc_buffer *y, int C, int hw);

/* ConvTranspose 4x4 s2 p1 from its GEMM columns: cols [C*16][H*W] -> y [C][2H][2W] + bias. */
int fc_col2im_4x4s2_ctx(fc_cuda_ctx *ctx, fc_buffer *cols, fc_buffer *bias, fc_buffer *y, int C,
                        int H, int W);

/* PixelShuffle(2): x [4C][H][W] -> y [C][2H][2W]. y must not alias x. */
int fc_pixel_shuffle2_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int C, int H, int W);

/* out [C][hw] = a * s + b * (1 - s), s = sigmoid(mask [hw]) (rife_math.h). */
int fc_sigmoid_blend_ctx(fc_cuda_ctx *ctx, fc_buffer *a, fc_buffer *b, fc_buffer *mask,
                         fc_buffer *out, int C, int hw);

/* y[0 .. n) = v. */
int fc_fill_f32_ctx(fc_cuda_ctx *ctx, fc_buffer *y, float v, int n);

/* RGB8 pixels rgb [hw][3] (3 * hw bytes) -> x [3][hw], each value / 255. */
int fc_rgb8_to_chw_ctx(fc_cuda_ctx *ctx, fc_buffer *rgb, fc_buffer *x, int hw);

/* x [3][hw] -> RGB8 pixels rgb [hw][3]: x * 255 + 0.5, clamped to 0 .. 255, truncated. */
int fc_chw_to_rgb8_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *rgb, int hw);

#endif /* FC_CUDA_RIFE_H */
