/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops.cu
 * @brief  Kernels for frame interpolation (an IFNet-style flow network).
 *
 * @status None
 * @issues None
 * @todo   None
 */
/*
 * rife_ops.cu — kernels for frame interpolation (an IFNet-style flow network): bilinear resize,
 * backward warp with border padding, ConvTranspose 4x4 s2 col2im, PixelShuffle(2), the conv
 * epilogue (bias + LeakyReLU), the ResConv tail, the sigmoid blend, a fill and RGB8 <-> fp32
 * planes. One kernel group per .cuh file. The convs themselves are im2col (audio_encoder.cu's
 * general fc_im2col_3x3) plus cuBLAS SGEMM.
 *
 * Every kernel is bit-exact against its C reference in cuda/fc_rife_ref.c: each float
 * operation spelled with a round-to-nearest intrinsic (no contraction), fixed tap orders, and
 * the sigmoid from rife_math.h instead of the CUDA math library.
 *
 * Target: sm_37 (K80). fp32 storage and math; rife_math.h's exp computes in fp64.
 *
 * Red proof (cuda/tests/test_rife_ops.c, cuda/tests/run_rife_gate.sh): build the PTX with
 * NVCCFLAGS_EXTRA=-DFC_RIFE_RED=N, N = 1 (resize without the half-pixel offset), 2 (resize
 * without mul), 3 (warp border one column in), 4 (warp north-east weight wrong), 5 (col2im
 * tap parity flipped), 6 (pixel shuffle order transposed), 7 (ResConv without beta),
 * 8 (LeakyReLU slope 0.1), 9 (blend through the library exp), 10 (blend with one product
 * fused), 11 (fill one short), 12 (RGB8 in / 256), 13 (RGB8 out without the 0.5); each must fail
 * the test.
 */

#ifndef FC_RIFE_RED
#define FC_RIFE_RED 0
#endif

#include "rife_math.h"

extern "C" {

#include "rife_resample.cuh"
#include "rife_elementwise.cuh"

} /* extern "C" */
