/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_encoder_ref.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the audio encoder kernels (cuda_kernels/audio_encoder.cu)
 *
 * Each function gives the bits its kernel gives (same operation order, same exp / erf from
 * cuda_kernels/encoder_math.h), so a test can demand equality, and a CPU backend can use
 * them where it must match the GPU exactly. fc_encoder_ref.c must be compiled with
 * -fno-fast-math -ffp-contract=off (it refuses a fast-math build). Arguments mean what the
 * kernel's do; see the .cuh file named on each.
 */
#ifndef FC_ENCODER_REF_H
#define FC_ENCODER_REF_H

#include <stddef.h>

/* encoder_layer_norm.cuh: rows of n floats; y may equal x. */
void fc_ref_layer_norm_bias(const float *x, const float *g, const float *b, float *y,
                            int n, int rows, float eps);

/* encoder_gelu_bias.cuh */
void fc_ref_gelu_erf(const float *x, float *y, size_t n);
void fc_ref_bias_add_nx(float *x, const float *bias, int rows, int cols, int bias_rows);
void fc_ref_bias_gelu_erf_nx(float *x, const float *bias, int rows, int cols, int bias_rows);

/* encoder_im2col.cuh: col is [B*Ho*Wo][C*9]. */
void fc_ref_im2col_3x3s2(const float *x, float *col, int B, int C, int H, int W,
                         int sb, int sc, int sh, int sw, int order);

/* encoder_attn_window.cuh: head dim 64; cu_seqlens has n_win + 1 entries. */
void fc_ref_attn_window_bidir(const float *q, const float *k, const float *v, float *out,
                              int ld_qkv, int ld_out, const int *cu_seqlens, int n_win,
                              int n_heads, float scale);

#endif /* FC_ENCODER_REF_H */
