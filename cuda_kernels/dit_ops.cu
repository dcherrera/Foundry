/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_ops.cu
 * @status complete
 * @issues None
 * @todo   None
 * @brief  kernels for a single-stream diffusion transformer (adaLN modulate, gated
 * residual, SwiGLU, 3-axis RoPE from a table) and its convolutional VAE (GroupNorm + SiLU,
 * 2x nearest upsample), plus the Q8_0 -> f32 dequant that feeds cuBLAS SGEMM.
 *
 * Every kernel is bit-exact against its C reference in cuda/fc_dit_ref.c: fixed reduction
 * orders, each float operation spelled with a round-to-nearest intrinsic (no contraction),
 * and tanh / SiLU from dit_math.h instead of the CUDA math library.
 *
 * Target: sm_37 (K80). fp32 storage and math; dit_math.h computes in fp64.
 *
 * Red proof (cuda/tests/test_dit_ops.c, cuda/tests/run_dit_gate.sh): build the PTX with
 * NVCCFLAGS_EXTRA=-DFC_DIT_RED=N, N = 1 (modulate without the 1 +), 2 (gate without tanh),
 * 3 (SwiGLU through the library expf), 4 (RoPE pair layout swapped), 5 (GroupNorm variance
 * unfused), 6 (upsample column rounded up), 7 (Q8_0 scale byte-swapped), 8 (GroupNorm SiLU
 * through the library expf); each must fail the test.
 */

#ifndef FC_DIT_RED
#define FC_DIT_RED 0
#endif

#include "dit_math.h"

extern "C" {

#include "dit_elementwise.cuh"
#include "dit_rope3.cuh"
#include "dit_group_norm.cuh"

} /* extern "C" */
