/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_vocoder_ref.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the vocoder (TTS) kernels (cuda_kernels/vocoder_ops.cu),
 * bit for bit
 *
 * Each function walks its kernel's own order of operations, so a kernel output must equal
 * the reference's bits (cuda/tests/test_vocoder_ops*.c). The math behind each one is
 * checked against plain double implementations in cuda/tests/test_vocoder_ref.c.
 * Shapes and parameters: cuda_kernels/vocoder_shapes.h. Compile with -fno-fast-math
 * -ffp-contract=off (the sources refuse a fast-math build).
 *   fc_vocoder_ref.c      conv1d, conv_transpose1d, instance_norm_adain, snake, leaky_relu,
 *                         mish, cfg_combine, instance_norm_gb
 *   fc_vocoder_ref_seq.c  lstm_seq, sinegen, stft_small, istft_small, attn_relpos
 *   fc_vocoder_ref_aux.c  act, axpbz, layer_norm_cf, transpose, pad_reflect, upsample_nearest
 *   fc_vocoder_ref_codec.c rms_norm, rope_neox, gather_rows, channel_affine, attn_bias
 */
#ifndef FC_VOCODER_REF_H
#define FC_VOCODER_REF_H

#include "cuda_kernels/vocoder_shapes.h"

#include <stddef.h>

/* acc = 0; for ci ascending, k ascending: acc = fmaf(w, x_or_0, acc); y = (acc + bias) + res.
 * bias and res may be NULL (res: [B][Cout][T_out], added after the bias). */
void fc_ref_conv1d(const float *x, const float *w, const float *bias, const float *res,
                   float *y, const fc_voc_conv1d_shape *s);

/* Same order over the valid (ci, k) taps only (ci ascending, k ascending). */
void fc_ref_conv_transpose1d(const float *x, const float *w, const float *bias,
                             const float *res, float *y, const fc_voc_conv1d_shape *s);

/* Instance norm over T per (b, c) row (biased variance; the LayerNorm block order of
 * cuda_kernels/vocoder_instance_norm.cuh), then the optional affine of the norm itself
 * (in_w, in_b [C], both or neither), then AdaIN: y = fmaf(1 + gamma, tn, beta) with
 * gamma = style + b*style_ld + c, beta = style + b*style_ld + C + c (style NULL: no AdaIN),
 * then act (FC_VOC_ACT_*: snake with act_alpha [C], leaky with act_slope). y may be x. */
void fc_ref_instance_norm_adain(const float *x, float *y, int B, int C, int T,
                                const float *in_w, const float *in_b, const float *style,
                                int style_ld, float eps, int act, const float *act_alpha,
                                float act_slope);

/* Instance norm (the statistics above), then y = fmaf(gamma[b*ld + c], tn, beta[b*ld + c])
 * (gamma NULL: 1, beta NULL: 0; gamma is the caller's 1 + AdaIN gamma). y may be x. */
void fc_ref_instance_norm_gb(const float *x, float *y, int B, int C, int T, const float *gamma,
                             const float *beta, int ld, float eps);

/* fc_vocoder_ref_aux.c (cuda_kernels/vocoder_aux.cuh) */
float fc_ref_act1(float v, int act, float param);   /* FC_VA_* */
void fc_ref_act(const float *x, float *y, size_t n, int act, float param);
/* y = a x + b z (z NULL: a x + b; x NULL: y = b), products and the sum each rounded. */
void fc_ref_axpbz(const float *x, const float *z, float *y, size_t n, float a, float b);
/* Per (b, t) over c ascending: mean, var (fmaf), inv = 1 / sqrt(var + eps), y = fmaf(gamma[c],
 * (x - mean) inv, beta[c]); x, y [B][C][T]; gamma / beta NULL: 1 / 0. */
void fc_ref_layer_norm_cf(const float *x, float *y, const float *gamma, const float *beta,
                          int B, int C, int T, float eps);
void fc_ref_transpose(const float *x, float *y, int batch, int rows, int cols);
void fc_ref_pad_reflect(const float *x, float *y, int rows, int T, int left, int right);
void fc_ref_upsample_nearest(const float *x, float *y, int rows, int T, int factor);

/* fc_vocoder_ref_codec.c (cuda_kernels/vocoder_codec.cuh) */
void fc_ref_rms_norm(const float *x, float *y, const float *w, int rows, int dim, float eps);
void fc_ref_rope_neox(float *x, const float *inv_freq, int rows, int heads, int dim, int pos0);
void fc_ref_gather_rows(const float *table, const int *ids, float *y, int rows, int dim, int accumulate);
void fc_ref_channel_affine(const float *x, float *y, const float *scale, const float *shift, int B, int C,
                           int T);
/* scratch: t_k floats. */
void fc_ref_attn_bias(const float *q, const float *k, const float *v, const float *bias, float *out, int heads,
                      int t_q, int t_k, int dim, float scale, float *scratch);

/* Snake on a strided view (fc_snake_shape); y uses the same strides; y may be x. */
void fc_ref_snake(const float *x, float *y, const float *alpha, const float *beta,
                  const fc_snake_shape *s);

/* One snake term, as the kernels compute it: x + inv * s * s, s = float(sin(a x)). */
float fc_ref_snake1(float x, float a, float inv);

void fc_ref_leaky_relu(const float *x, float *y, size_t n, float slope);
void fc_ref_mish(const float *x, float *y, size_t n);

/* v = FC_CFG_LERP / FC_CFG_DELTA of (c, u) with weight w; x NULL: out = v; else
 * x = x + dt * v (an Euler step; out unused). */
void fc_ref_cfg_combine(const float *c, const float *u, float *out, float *x, size_t n,
                        float w, float dt, int form);

/* The LSTM recurrence (fc_lstm_shape): per step and gate row r, lane l sums
 * w_hh[r][l + 32i] h[l + 32i] (i ascending, fmaf), the 32 lane sums fold by shfl-down
 * halving (16 .. 1); pre = (dot + b_hh) + gx; c = fmaf(f, c, i g); h = o tanh(c). */
void fc_ref_lstm_seq(const float *gx, const float *w_hh, const float *b_hh, float *y,
                     const fc_lstm_shape *s);

/* Harmonic source (fc_sinegen_params): out [L_f * up]. noise [n_harm][L] or NULL. */
void fc_ref_sinegen(const float *f0, const float *phase0, const float *noise,
                    const float *merge_w, float *out, const fc_sinegen_params *p);

/* Direct STFT and iSTFT (fc_stft_shape, fc_istft_shape); window: n_fft floats. */
void fc_ref_stft_small(const float *x, const float *window, float *out, const fc_stft_shape *s);
void fc_ref_istft_small(const float *x, const float *window, float *out,
                        const fc_istft_shape *s);

/* The periodic Hann window (torch.hann_window(n)): 0.5 - 0.5 cos(2 pi i / n), double,
 * rounded once. */
void fc_ref_hann_periodic(float *w, int n);

/* Relative-position attention (fc_attn_relpos_shape), key order and the online softmax
 * of cuda_kernels/vocoder_attn_relpos.cuh. */
void fc_ref_attn_relpos(const float *q, const float *k, const float *v, const float *p,
                        const float *bias_u, const float *bias_v, float *out,
                        const fc_attn_relpos_shape *s);

#endif /* FC_VOCODER_REF_H */
