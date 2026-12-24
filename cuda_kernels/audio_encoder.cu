/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   audio_encoder.cu
 * @status complete
 * @issues None
 * @todo   None
 * @brief  kernels for a Whisper-style audio encoder (conv stem + windowed
 * bidirectional transformer): LayerNorm with bias, GELU (erf), row bias add, im2col for the
 * 3x3 stride-2 stem convs, and attention inside windows. One kernel per .cuh file.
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
 * 5 (bias period ignored); each must fail the test.
 */

#ifndef FC_ENC_RED
#define FC_ENC_RED 0
#endif

#include "encoder_math.h"

extern "C" {

#include "encoder_layer_norm.cuh"
#include "encoder_gelu_bias.cuh"
#include "encoder_im2col.cuh"
#include "encoder_attn_window.cuh"

} /* extern "C" */
