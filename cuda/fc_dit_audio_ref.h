/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_dit_audio_ref.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the audio DiT / 1-D VAE kernels (cuda_kernels/dit_audio.cu)
 *
 * Each function gives the bits its kernel gives (same operation order, same roundings), so a
 * test can demand equality and a CPU backend can use them where it must match the GPU
 * exactly. fc_dit_audio_ref.c must be compiled with -fno-fast-math -ffp-contract=off (it
 * refuses a fast-math build). Arguments mean what the kernel's do; see the .cuh file named
 * on each.
 */
#ifndef FC_DIT_AUDIO_REF_H
#define FC_DIT_AUDIO_REF_H

#include <stddef.h>
#include <stdint.h>

#include "cuda/fc_conv1d_len.h"

#define FC_REF_FSQ_MAX_DIM 8   /* dit_audio_fsq.cuh FC_FSQ_MAX_DIM */

/* dit_audio_conv1d.cuh: col [n_rows][C * K] for output rows [t0, t0 + n_rows). */
void fc_ref_im2col_1d(const float *x, float *col, int ld_x, int T_in, int C, int K, int stride,
                      int pad, int dil, int t0, int n_rows);
/* dit_audio_im2col_cf.cuh: the same values for a channel-first x (channel c at x + c * ld_x), col [C * K][n_cols]. */
void fc_ref_im2col_1d_cf(const float *x, float *col, int ld_x, int T_in, int C, int K, int stride,
                         int pad, int dil, int t0, int n_cols);

/* dit_audio_conv1d.cuh: out rows [t0, t0 + n_rows) of a ConvTranspose1d from Y (input frames
 * [y_t0, y_t0 + y_rows), rows of ld_y floats). bias may be NULL. */
void fc_ref_col2im_1d(const float *y, const float *bias, float *out, int ld_y, int ld_out,
                      int T_in, int C_out, int K, int stride, int pad, int t0, int n_rows,
                      int y_t0);

/* fc_conv1d_out_len, fc_conv_transpose1d_out_len, fc_col2im_1d_rows: cuda/fc_conv1d_len.h. */

/* dit_audio_fsq.cuh. w [H][n_dim] or NULL (then out is [N][n_dim]); bias may be NULL. */
typedef struct {
    int n_dim;
    int symmetric;
    int levels[FC_REF_FSQ_MAX_DIM];
    float scale[FC_REF_FSQ_MAX_DIM];
} fc_ref_fsq_params;
void fc_ref_fsq_dequant(const int32_t *idx, int N, const float *w, const float *bias,
                        float *out, int ld_out, int H, const fc_ref_fsq_params *p);

/* dit_audio_f16.cuh: exact binary16 -> binary32 with integer ops. */
float fc_ref_f16_to_f32(uint16_t h);
void fc_ref_f16_to_f32_n(const uint16_t *src, float *dst, size_t n);

#endif /* FC_DIT_AUDIO_REF_H */
