/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_dit_audio.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  audio DiT / 1-D conv VAE kernels (cuda_kernels/dit_audio.cu) and the
 *         row-major no-transpose SGEMM a ConvTranspose1d needs. Included by fc_cuda.h.
 *
 * Every kernel here is bit-exact against its C reference (cuda/fc_dit_audio_ref.h). Buffers
 * are fp32 row-major and time-major ([t][channel]); ld_* are leading dimensions in floats.
 * Calls return 0 when launched, -1 (stderr) on bad arguments or when the kernels are absent
 * (an fc_cuda_ptx.h built before dit_audio.cu); probe fc_dit_audio_available_ctx first.
 * Launches are async on ctx's stream.
 *
 * Conv1d (weight [C_out][C][K], bias): per chunk of output rows,
 *   fc_im2col_1d_ctx(x -> col) ; fc_sgemm_nt_ctx(col, weight, out) ; fc_bias_add_nx_ctx.
 * ConvTranspose1d (weight [C_in][C_out][K]): Y = fc_sgemm_nn_ctx(x rows, weight) over the
 *   input frames fc_col2im_1d_rows names, then fc_col2im_1d_ctx(Y -> out, bias).
 */
#ifndef FC_CUDA_DIT_AUDIO_H
#define FC_CUDA_DIT_AUDIO_H

#include "cuda/fc_conv1d_len.h"

/* Are the audio DiT / VAE kernels loaded on ctx? */
int fc_dit_audio_available_ctx(fc_cuda_ctx *ctx);

/* col [n_rows][C * K] for Conv1d output rows [t0, t0 + n_rows): col[r][c * K + kk] =
 * x[(t0 + r) * stride - pad + kk * dil][c], 0 outside [0, T_in). x rows have ld_x floats. */
typedef struct {
    int T_in, C, K, stride, pad, dil;
    int ld_x;
} fc_conv1d_shape;
int fc_im2col_1d_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col, const fc_conv1d_shape *s,
                     int t0, int n_rows);

/* The same values transposed, for a channel-first x: col [C * K][n_cols] for output columns [t0, t0 + n_cols),
 * col[(c * K + kk) * n_cols + j] = x[c][(t0 + j) * stride - pad + kk * dil], 0 outside [0, T_in); x channel c at
 * x + c * ld_x (ld_x >= T_in), C * K <= 65535. fc_sgemm_nn_ctx(weight, C * K, col, n_cols, out + t0, T_out, C_out,
 * n_cols, C * K) then writes a channel-first out [C_out][T_out] directly. OPTIONAL PTX symbol: probe
 * fc_im2col_1d_cf_available_ctx. */
int fc_im2col_1d_cf_available_ctx(fc_cuda_ctx *ctx);
int fc_im2col_1d_cf_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col, const fc_conv1d_shape *s,
                        int t0, int n_cols);

/* ConvTranspose1d output rows [t0, t0 + n_rows) of out (rows ld_out) from Y (input frames
 * [y_t0, y_t0 + y_rows), rows ld_y >= C_out * K); bias [C_out] or NULL. Y must hold every
 * input frame fc_col2im_1d_rows names for the window (refused otherwise). */
typedef struct {
    int T_in, C_out, K, stride, pad;
    int ld_y, ld_out;
} fc_convt1d_shape;
int fc_col2im_1d_ctx(fc_cuda_ctx *ctx, fc_buffer *y, fc_buffer *bias, fc_buffer *out,
                     const fc_convt1d_shape *s, int t0, int n_rows, int y_t0, int y_rows);

/* FSQ indices [N] (int32) -> out. w NULL: out [N][n_dim] (rows ld_out) of code values; w
 * [H][n_dim]: out [N][H] = values x w^T (+ bias [H], may be NULL). n_dim <= 8. An index
 * outside [0, prod levels) gives a row of NaN. symmetric: vector-quantize-pytorch's
 * preserve_symmetry map; scale: the residual level's per-dim scale (NULL = all 1). */
int fc_fsq_dequant_ctx(fc_cuda_ctx *ctx, fc_buffer *idx, int N, const int *levels, int n_dim,
                       int symmetric, const float *scale, fc_buffer *w, fc_buffer *bias,
                       fc_buffer *out, int H, int ld_out);

/* dst[i] = (float)src[i] for n binary16 values (exact). */
int fc_f16_to_f32_ctx(fc_cuda_ctx *ctx, fc_buffer *src, fc_buffer *dst, size_t n);

/* Row-major C[M][N] = A[M][K] x B[K][N] through cuBLAS (a ConvTranspose1d weight [C_in][C_out
 * * K] used as is). Not bit-exact; error bounded like fc_sgemm_nt_ctx. lda / ldb / ldc are the
 * row strides in floats (>= K, N, N). */
int fc_sgemm_nn_ctx(fc_cuda_ctx *ctx, fc_buffer *A, int lda, fc_buffer *B, int ldb,
                    fc_buffer *C, int ldc, int M, int N, int K);

#endif /* FC_CUDA_DIT_AUDIO_H */
