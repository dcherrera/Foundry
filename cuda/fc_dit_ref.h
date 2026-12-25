/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_dit_ref.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  C references of the diffusion-transformer / VAE kernels (cuda_kernels/dit_ops.cu)
 *
 * Each function gives the bits its kernel gives (same operation order, same tanh / SiLU from
 * cuda_kernels/dit_math.h), so a test can demand equality and a CPU backend can use them
 * where it must match the GPU exactly. fc_dit_ref.c must be compiled with -fno-fast-math
 * -ffp-contract=off (it refuses a fast-math build). Arguments mean what the kernel's do; see
 * the .cuh file named on each.
 */
#ifndef FC_DIT_REF_H
#define FC_DIT_REF_H

#include <stddef.h>

/* fc_dm_silu's bits (cuda_kernels/dit_math.h), fast on a CPU without FMA, where fc_dm_silu's
 * exp is ~16 software fma() calls: x / (1 + exp(-x)) in double through libm, which is within
 * a few double ulps of fc_dm_silu's double; when both ends of a 2^-36 (relative) interval
 * around it round to one float, that float is fc_dm_silu's, else (about 1 input in 2^12,
 * NaN, inf) fc_dm_silu decides. cuda/tests/test_dit_ref.c checks the two agree (red:
 * -DFC_REF_SILU_RED=1, a float exp). The references below use it. */
float fc_ref_silu(float x);

/* dit_elementwise.cuh; shift may be NULL; y may equal x. */
void fc_ref_modulate_nx(const float *x, const float *scale, const float *shift, float *y,
                        int rows, int cols, int ld_x, int ld_y);
void fc_ref_gated_add_nx(float *x, const float *gate, const float *y, int rows, int cols,
                         int ld_x, int ld_y, int use_tanh);
void fc_ref_swiglu_nx(const float *a, const float *b, float *out, int rows, int cols,
                      int ld_ab, int ld_out);
void fc_ref_upsample2x_nearest(const float *x, float *y, int C, int H, int W);
/* w: rows of cols / 32 GGUF block_q8_0 (34 B each); out: [rows][cols]. */
void fc_ref_q8_0_to_f32_rows(const unsigned char *w, float *out, int rows, int cols);

/* dit_rope3.cuh; cos_t / sin_t are [rows][head_dim / 2]. In place. */
void fc_ref_rope3_apply(float *x, const float *cos_t, const float *sin_t, int rows,
                        int n_heads, int head_dim, int ld_x, int interleaved);

/* The angle table for 3-axis RoPE: token r at position pos[r][0..2]; axis a owns
 * axes_dim[a] head dims (axes_dim[0] + axes_dim[1] + axes_dim[2] = head_dim), its pairs come
 * in axis order, pair j of axis a turns at pos * theta^(-2j / axes_dim[a]). Angles and
 * cos / sin in double, each rounded once to float. Host-only (no kernel). */
void fc_ref_rope3_table(const int *pos, int rows, const int axes_dim[3], double theta,
                        float *cos_t, float *sin_t);

/* dit_group_norm.cuh: x, y [C][HW]; G groups; y may equal x. */
void fc_ref_group_norm(const float *x, const float *gamma, const float *beta, float *y,
                       int C, int HW, int G, float eps, int silu);

#endif /* FC_DIT_REF_H */
