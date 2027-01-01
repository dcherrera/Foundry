/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_vocoder.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  vocoder (TTS) kernels (cuda_kernels/vocoder_ops.cu). Included by
 * fc_cuda.h.
 *
 * Every kernel here is bit-exact against its C reference (cuda/fc_vocoder_ref.h); shapes and
 * the meaning of each parameter are in cuda_kernels/vocoder_shapes.h. Buffers are fp32 device
 * buffers. Calls return 0 when launched, -1 (stderr) on bad arguments or when the kernels
 * are absent (an fc_cuda_ptx.h built before vocoder_ops.cu); probe fc_vocoder_available_ctx
 * first. Launches are async on ctx's stream. Optional buffers are NULL.
 */
#ifndef FC_CUDA_VOCODER_H
#define FC_CUDA_VOCODER_H

#include "cuda_kernels/vocoder_shapes.h"

/* Are the vocoder kernels loaded on ctx? */
int fc_vocoder_available_ctx(fc_cuda_ctx *ctx);

/* conv1d: FC_CONV_AUTO takes the tiled kernel for groups 1 when its shared-memory chunk
 * fits, else the direct one; FC_CONV_TILED / FC_CONV_DIRECT force one (the bits are the
 * same). bias [Cout], res [B][Cout][T_out] (may be y). y must not alias x. */
#define FC_CONV_AUTO 0
#define FC_CONV_TILED 1
#define FC_CONV_DIRECT 2
int fc_conv1d_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                  fc_buffer *res, fc_buffer *y, const fc_voc_conv1d_shape *s);
int fc_conv1d_path_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                       fc_buffer *res, fc_buffer *y, const fc_voc_conv1d_shape *s, int path);
int fc_conv_transpose1d_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                            fc_buffer *res, fc_buffer *y, const fc_voc_conv1d_shape *s);

/* Instance norm over T of x [B][C][T] + optional norm affine (in_w, in_b [C], both or
 * neither) + optional AdaIN from style [B][style_ld] (gamma = cols [0, C), beta = [C, 2C))
 * + act (FC_VOC_ACT_*; act_alpha [C] for snake). y may be x. */
int fc_instance_norm_adain_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int B, int C,
                               int T, fc_buffer *in_w, fc_buffer *in_b, fc_buffer *style,
                               int style_ld, float eps, int act, fc_buffer *act_alpha,
                               float act_slope);

/* Snake / snake_beta on a strided view (fc_snake_shape); y uses x's strides; y may be x.
 * alpha, beta [C] (beta NULL: b = a). B * C <= 65535 runs a row per block where the PTX has fc_snake_rows (the same
 * bits; probe fc_snake_rows_available_ctx), else fc_snake. */
int fc_snake_rows_available_ctx(fc_cuda_ctx *ctx);
int fc_snake_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, fc_buffer *alpha,
                 fc_buffer *beta, const fc_snake_shape *s);

int fc_leaky_relu_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int n, float slope);
int fc_mish_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int n);

/* v = FC_CFG_LERP / FC_CFG_DELTA (c, u, w); x NULL: out = v, else x += dt v (Euler step).
 * c and u may be views of one batch-2 buffer (fc_buffer_offset_view). */
int fc_cfg_combine_ctx(fc_cuda_ctx *ctx, fc_buffer *c, fc_buffer *u, fc_buffer *out,
                       fc_buffer *x, int n, float w, float dt, int form);

/* Whole-sequence LSTM, ndir directions in one launch (fc_lstm_shape; reverse = 1 with
 * ndir 1 runs the one direction from the end). gx: the input half of the gates; w_hh
 * [ndir][4H][H]; b_hh [ndir][4H]. H % 32 == 0, H <= 1024. */
int fc_lstm_seq_ctx(fc_cuda_ctx *ctx, fc_buffer *gx, fc_buffer *w_hh, fc_buffer *b_hh,
                    fc_buffer *y, const fc_lstm_shape *s);

/* Harmonic source (fc_sinegen_params): f0 [L_f], phase0 [n_harm] turns, noise
 * [n_harm][L_f*up], merge_w [n_harm], out [L_f*up]; scratch >= fc_sinegen_scratch_bytes. */
size_t fc_sinegen_scratch_bytes(const fc_sinegen_params *p);
int fc_sinegen_ctx(fc_cuda_ctx *ctx, fc_buffer *f0, fc_buffer *phase0, fc_buffer *noise,
                   fc_buffer *merge_w, fc_buffer *out, fc_buffer *scratch,
                   const fc_sinegen_params *p);

/* STFT / iSTFT for even n_fft <= 64 (fc_stft_shape, fc_istft_shape); window [n_fft].
 * iSTFT scratch >= fc_istft_scratch_bytes. */
int fc_stft_small_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *window, fc_buffer *out,
                      const fc_stft_shape *s);
size_t fc_istft_scratch_bytes(const fc_istft_shape *s);
int fc_istft_small_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *window, fc_buffer *out,
                       fc_buffer *scratch, const fc_istft_shape *s);

/* Conformer relative-position attention (fc_attn_relpos_shape); head dim 64. */
int fc_attn_relpos_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k, fc_buffer *v,
                       fc_buffer *p, fc_buffer *bias_u, fc_buffer *bias_v, fc_buffer *out,
                       const fc_attn_relpos_shape *s);

/* The table's remaining ops (cuda_kernels/vocoder_aux.cuh; references in
 * cuda/fc_vocoder_ref_aux.c). y may be x for act, axpbz, layer_norm_cf and instance_norm_gb;
 * transpose, pad_reflect and upsample_nearest need separate buffers. */
int fc_voc_act_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int n, int act, float param);
/* y = a x + b z (z NULL: a x + b; x NULL: y = b, e.g. zeroing a buffer). */
int fc_voc_axpbz_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *z, fc_buffer *y, int n,
                     float a, float b);
/* LayerNorm over C of x [B][C][T] for each (b, t); gamma / beta [C] or NULL. */
int fc_layer_norm_cf_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, fc_buffer *gamma,
                         fc_buffer *beta, int B, int C, int T, float eps);
/* Instance norm over T, then y = gamma[b*ld + c] tn + beta[b*ld + c] (gamma as given: pass
 * 1 + the AdaIN gamma); either NULL for 1 / 0. */
int fc_instance_norm_gb_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int B, int C, int T,
                            fc_buffer *gamma, fc_buffer *beta, int ld, float eps);
/* y[b][c][r] = x[b][r][c]. */
int fc_voc_transpose_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int batch, int rows,
                         int cols);
/* ReflectionPad1d((left, right)) of rows of T: y [rows][T + left + right]; left, right < T. */
int fc_voc_pad_reflect_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int rows, int T,
                           int left, int right);
/* y[r][j] = x[r][j / factor], y [rows][T * factor]. */
int fc_voc_upsample_nearest_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int rows, int T,
                                int factor);

/* A codec transformer / speaker encoder's ops (cuda_kernels/vocoder_codec.cuh; references in
 * cuda/fc_vocoder_ref_codec.c). */
/* RMSNorm of each row of x [rows][dim]: y = w * (x / sqrt(mean(x^2) + eps)) (w NULL: 1). y may be x. */
int fc_voc_rms_norm_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, fc_buffer *w, int rows, int dim,
                        float eps);
/* NEOX RoPE in place on x [rows][heads][dim], row r at position pos0 + r; inv_freq [dim / 2] the
 * caller's (e.g. 1 / theta^(2i / dim) in float). */
int fc_voc_rope_neox_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *inv_freq, int rows, int heads, int dim,
                         int pos0);
/* y[r] = table[ids[r]] (accumulate: +=); ids int32 [rows] on the device, each < table_rows. */
int fc_voc_gather_rows_ctx(fc_cuda_ctx *ctx, fc_buffer *table, int table_rows, fc_buffer *ids, fc_buffer *y,
                           int rows, int dim, int accumulate);
/* y[b][c][t] = x * scale[c] + shift[c] (NULL: 1 / 0). y may be x. B * C <= 65535 runs a row per block where the PTX
 * has fc_voc_channel_affine_rows (the same bits; probe fc_voc_channel_affine_rows_available_ctx). */
int fc_voc_channel_affine_rows_available_ctx(fc_cuda_ctx *ctx);
int fc_voc_channel_affine_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, fc_buffer *scale, fc_buffer *shift,
                              int B, int C, int T);
/* Softmax attention with an additive bias [heads][t_q][t_k] (NULL: none; -1e30 masks a key): q [t_q][heads *
 * dim], k / v [t_k][heads * dim], out [t_q][heads * dim] (not aliasing q / k / v). t_k <= 2048, dim <= 128. */
int fc_voc_attn_bias_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k, fc_buffer *v, fc_buffer *bias,
                         fc_buffer *out, int heads, int t_q, int t_k, int dim, float scale);

#endif /* FC_CUDA_VOCODER_H */
