/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   audio_encoder.cu
 * @status complete
 * @issues None
 * @todo   None
 * @brief  kernels for a Whisper-style audio encoder (conv stem + windowed
 * bidirectional transformer): LayerNorm with bias, GELU (erf), row bias add, 3x3 im2col
 * (stride 1 / 2, any padding, row chunks: the stem and a VAE), and bidirectional attention
 * (windows, GQA, radius, mask, cross; head dim 64 / 128 / 512: the encoder and DiTs). One
 * kernel family per .cuh file.
 *
 * Every kernel is bit-exact against its C reference in cuda/fc_encoder_ref.c: fixed
 * reduction orders, each float operation spelled with a round-to-nearest intrinsic (no
 * contraction), and exp / erf from encoder_math.h instead of the CUDA math library.
 * The GEMMs (projections, the conv as col x W^T) go through cuBLAS or the matvec kernels.
 *
 * Target: sm_37 (K80). fp32 storage and math; encoder_math.h computes in fp64.
 *
 * Red proof (cuda/tests/test_audio_encoder.c): build the PTX with
 * NVCCFLAGS_EXTRA=-DFC_ENC_RED=N, N = 1 (LayerNorm variance unfused), 2 (GELU through the
 * library erff), 3 (im2col without the pad offset), 4 (softmax through the library expf),
 * 5 (bias period ignored), 6 (attention key mask ignored), 7 (a radius
 * block's key range one short), 8 (the last butterfly level of a head-dim-128 / 512 score
 * dropped), 9 (im2col's row offset of a later launch dropped); each must fail the
 * test (6-8: cuda/tests/test_dit_attn.c; 9: cuda/tests/test_dit_ops.c).
 */

#ifndef FC_ENC_RED
#define FC_ENC_RED 0
#endif

#include "encoder_math.h"

extern "C" {

#include "encoder_layer_norm.cuh"
#include "encoder_gelu_bias.cuh"
#include "encoder_im2col.cuh"

} /* extern "C" */

/* A template body; its kernels are extern "C" inside the file. */
#include "encoder_attn_window.cuh"
