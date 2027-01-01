/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_audio.cu
 * @status complete
 * @issues None
 * @todo   None
 * @brief  kernels for an audio diffusion transformer and its 1-D conv VAE (ACE-Step
 *         class models): im2col / col2im for Conv1d and ConvTranspose1d as GEMMs, FSQ code
 *         dequantisation with a fused output projection, and f16 -> f32 weight widening for SGEMM.
 *         One kernel family per .cuh file.
 *
 * Every kernel is bit-exact against its C reference in cuda/fc_dit_audio_ref.c: fixed
 * summation orders and each float operation spelled with a round-to-nearest intrinsic (no
 * contraction). The GEMMs between them go through cuBLAS (fc_sgemm_nt_ctx, fc_sgemm_nn_ctx).
 *
 * Target: sm_37 (K80). fp32 storage and math.
 *
 * Red proof (cuda/tests/test_dit_audio.c): build the PTX with NVCCFLAGS_EXTRA=-DFC_DA_RED=N,
 * N = 1 (im2col ignores dilation), 2 (im2col replicates the edge instead of zero padding),
 * 3 (col2im drops the last tap), 4 (FSQ always the symmetric map), 5 (f16 subnormals
 * flushed), 6 (col2im adds the bias first), 7 (the channel-first im2col ignores dilation); each must fail
 * the test.
 */

#ifndef FC_DA_RED
#define FC_DA_RED 0
#endif

extern "C" {

#include "dit_audio_conv1d.cuh"
#include "dit_audio_fsq.cuh"
#include "dit_audio_f16.cuh"
#include "dit_audio_im2col_cf.cuh"   /* last: an optional kernel after the others */

} /* extern "C" */
