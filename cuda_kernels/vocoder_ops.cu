/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops.cu
 * @status complete
 * @issues None
 * @todo   None
 * @brief  kernels for neural vocoders and TTS front ends (iSTFTNet / HiFT style):
 * 1-D convolution and transposed convolution, instance norm + AdaIN with a fused snake or
 * leaky ReLU, snake / snake_beta, Mish, a persistent bidirectional LSTM, the NSF harmonic
 * source, small-n_fft STFT / iSTFT, conformer relative-position attention and the
 * classifier-free-guidance combine, and the table's remaining ops (vocoder_aux.cuh: generic
 * activation, axpbz, channel-first LayerNorm, instance norm with given gamma / beta,
 * transpose, reflect pad, nearest upsample) and a codec transformer / speaker encoder's
 * (vocoder_codec.cuh: RMSNorm, NEOX RoPE, row gather, channel affine, attention with a bias).
 * One kernel family per .cuh file.
 *
 * Every kernel is bit-exact against its C reference (cuda/fc_vocoder_ref.c,
 * cuda/fc_vocoder_ref_seq.c, cuda/fc_vocoder_ref_aux.c, cuda/fc_vocoder_ref_codec.c): fixed reduction orders, each float operation spelled with a
 * round-to-nearest intrinsic, and exp / tanh / sin / atan2 from encoder_math.h and
 * vocoder_math.h instead of the CUDA math library. Large GEMMs (linear layers, the LSTM's
 * input projection as a 1x1 conv when bit-exactness is wanted) are the caller's.
 *
 * Target: sm_37 (K80). fp32 storage and math; the transcendental functions and the STFT
 * compute in fp64.
 *
 * Red proof (cuda/tests/test_vocoder_ops.c, test_vocoder_seq.c, test_vocoder_aux.c): build the PTX with
 * NVCCFLAGS_EXTRA=-DFC_VOC_RED=N: 1 (tiled conv taps reversed), 2 (transposed conv drops
 * each output's first tap), 3 (instance norm variance unfused), 4 (snake through sinf),
 * 5 (Mish through the library), 6 (CFG contracted to an fma), 7 (LSTM i / f gates
 * swapped), 8 (HiFT phase cumsum exclusive), 9 (STFT phase through atan2f), 10 (iSTFT
 * leaves out the last covering frame), 11 (rel-pos row one off), 12 (GELU-tanh through the
 * library), 13 (axpbz contracted), 14 (channel-first LayerNorm without eps), 15 (instance
 * norm gb adds 1 to gamma), 16 (transpose tile read untransposed), 17 (reflect pad repeats
 * the edge), 18 (LSTM reverse-only flag ignored), 19 (RMSNorm without eps), 20 (RoPE one
 * position off), 21 (gather ignores accumulate), 22 (channel affine contracted), 23 (attention
 * bias dropped), 24 (attention not normalised), 25 (clamp without its lower bound), 26 (the row
 * snake ignores beta), 27 (the row channel affine contracted); each must fail (12 .. 17: test_vocoder_aux.c,
 * 18: test_vocoder_seq.c, 19 .. 25 and 27: test_vocoder_codec.c, 26: test_vocoder_ops.c).
 */

#ifndef FC_VOC_RED
#define FC_VOC_RED 0
#endif

#include "vocoder_math.h"
#include "vocoder_shapes.h"

extern "C" {

#include "vocoder_conv1d.cuh"
#include "vocoder_instance_norm.cuh"
#include "vocoder_elementwise.cuh"
#include "vocoder_lstm.cuh"
#include "vocoder_sinegen.cuh"
#include "vocoder_stft.cuh"
#include "vocoder_attn_relpos.cuh"
#include "vocoder_aux.cuh"
#include "vocoder_codec.cuh"
#include "vocoder_snake_rows.cuh"   /* last: optional kernels after the others */
#include "vocoder_affine_rows.cuh"

} /* extern "C" */
