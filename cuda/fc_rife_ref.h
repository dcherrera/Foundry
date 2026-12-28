/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_rife_ref.h
 * @brief  C references of the frame-interpolation kernels (cuda_kernels/rife_ops.cu).
 *
 * @status None
 * @issues None
 * @todo   None
 */
/*
 * fc_rife_ref.h — C references of the frame-interpolation kernels (cuda_kernels/rife_ops.cu)
 *
 * Each function gives the bits its kernel gives (same operation order, the sigmoid from
 * cuda_kernels/rife_math.h), so a test can demand equality. fc_rife_ref.c must be compiled
 * with -fno-fast-math -ffp-contract=off (it refuses a fast-math build). Images are fp32
 * [C][H][W]; arguments mean what the kernel's do (see the .cuh file named on each).
 */
#ifndef FC_RIFE_REF_H
#define FC_RIFE_REF_H

/* rife_resample.cuh */
void fc_ref_resize_bilinear(const float *x, float *y, int C, int h_in, int w_in, int h_out,
                            int w_out, float mul);
void fc_ref_warp_bilinear_border(const float *x, const float *flow, float *y, int C, int H,
                                 int W);

/* rife_elementwise.cuh; bias may be NULL (0) */
void fc_ref_bias_leaky_chw(float *y, const float *bias, int C, int hw, int leaky);
void fc_ref_resconv_leaky(const float *conv, const float *x, const float *beta, float *y, int C,
                          int hw);
void fc_ref_col2im_4x4s2(const float *cols, const float *bias, float *y, int C, int H, int W);
void fc_ref_pixel_shuffle2(const float *x, float *y, int C, int H, int W);
void fc_ref_sigmoid_blend(const float *a, const float *b, const float *mask, float *out, int C,
                          int hw);
void fc_ref_rgb8_to_chw(const unsigned char *rgb, float *x, int hw);
void fc_ref_chw_to_rgb8(const float *x, unsigned char *rgb, int hw);

#endif /* FC_RIFE_REF_H */
