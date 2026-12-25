/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_dit.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  diffusion-transformer and VAE kernels (cuda_kernels/dit_ops.cu). Included by
 * fc_cuda.h.
 *
 * Every kernel here is bit-exact against its C reference (cuda/fc_dit_ref.h). Buffers are
 * fp32 row-major; ld_* are leading dimensions in floats, so views of a fused buffer
 * (fc_buffer_offset_view) work. Calls return 0 when launched, -1 (stderr) on bad arguments
 * or when the kernels are absent (an fc_cuda_ptx.h built before dit_ops.cu); probe
 * fc_dit_available_ctx first. Launches are async on ctx's stream.
 */
#ifndef FC_CUDA_DIT_H
#define FC_CUDA_DIT_H

/* Are the DiT / VAE kernels loaded on ctx? */
int fc_dit_available_ctx(fc_cuda_ctx *ctx);

/* adaLN modulate: y[r][c] = x[r][c] * (1 + scale[c]) (+ shift[c]; shift may be NULL).
 * scale / shift: cols floats. y may be x. */
int fc_modulate_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *scale, fc_buffer *shift,
                       fc_buffer *y, int rows, int cols, int ld_x, int ld_y);

/* Gated residual: x[r][c] += g[c] * y[r][c], g = tanh(gate[c]) when use_tanh, else gate[c]. */
int fc_gated_add_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *gate, fc_buffer *y,
                        int rows, int cols, int ld_x, int ld_y, int use_tanh);

/* SwiGLU: out[r][c] = silu(a[r][c]) * b[r][c]; a and b rows have stride ld_ab. */
int fc_swiglu_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *a, fc_buffer *b, fc_buffer *out, int rows,
                     int cols, int ld_ab, int ld_out);

/* RoPE from a per-token angle table, in place on every head: cos_t / sin_t are
 * [rows][head_dim / 2] (fc_ref_rope3_table builds the 3-axis one); interleaved = 1 rotates
 * (x[2i], x[2i+1]), 0 rotates (x[i], x[i + head_dim/2]). */
int fc_rope3_apply_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *cos_t, fc_buffer *sin_t,
                       int rows, int n_heads, int head_dim, int ld_x, int interleaved);

/* GroupNorm over x [C][HW] (batch 1, NCHW): G groups, per-channel gamma / beta, then SiLU
 * when silu != 0. y may be x. scratch: fc_group_norm_scratch_bytes(C, HW, G) bytes. */
size_t fc_group_norm_scratch_bytes(int C, int HW, int G);
int fc_group_norm_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *gamma, fc_buffer *beta,
                      fc_buffer *y, int C, int HW, int G, float eps, int silu,
                      fc_buffer *scratch);

/* Nearest 2x upsample: x [C][H][W] -> y [C][2H][2W]. */
int fc_upsample2x_nearest_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int C, int H,
                              int W);

/* GGUF Q8_0 rows (cols / 32 blocks of 34 B per row; cols % 32 == 0) -> f32 [rows][cols], for
 * the GEMM path (dequant one weight into a scratch, then SGEMM). Exact. */
int fc_q8_0_to_f32_rows_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *out, int rows,
                            int cols);

#endif /* FC_CUDA_DIT_H */
