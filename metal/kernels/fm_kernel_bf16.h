/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file fm_kernel_bf16.h
 * @brief BF16-weight family: matrix-vector and matrix-matrix products whose
 *   weight is stored as bfloat16 (the checkpoint's own bytes, read in place
 *   from a no-copy region) and whose activations and results are float32.
 *
 *   BF16 -> f32 is exact (a bfloat16 is the top 16 bits of a float32), so the
 *   weights the GPU multiplies are the stored ones; only the summation order
 *   differs from a CPU loop, and the results are compared within a bound, not
 *   bit for bit.
 *
 *   Both take an optional bias, an optional GELU (erf form, fm_bf16_gelu_ref) and
 *   an optional accumulate (out += W x, the residual add of a transformer
 *   layer) as flags.
 *
 * @status fm_matvec_bf16 and fm_gemm_bf16 are implemented and tested against
 *   a double-precision CPU reference (metal/tests/test_metal_bf16.c).
 * @issues None
 * @todo None
 *
 * FUNCTION-CONSTANT INDICES OWNED BY THIS FAMILY: 280-299 (none in use).
 *   Allocated so far: 0-2 probe / 30 Q3_K / 50 Q5_K / 60 Q6_K / 70 Q8_0 /
 *   80 Q4_K / 100-109 rope / 110-119 norm / 120-129 elementwise / 200-219 ssm /
 *   220-239 ssm_chunked / 240-259 moe / 260-279 attn / 280-299 bf16 /
 *   300-319 asr.
 */

#ifndef FOUNDRY_METAL_KERNEL_BF16_H
#define FOUNDRY_METAL_KERNEL_BF16_H

#include "metal/fm_metal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Flags shared by both kernels. */
#define FM_BF16_BIAS       1u   /* add bias[o] */
#define FM_BF16_GELU       2u   /* apply GELU (erf) after the bias */
#define FM_BF16_ACCUMULATE 4u   /* out += result instead of out = result */

/* Rows one threadgroup of fm_matvec_bf16 produces: 8 SIMD groups x 4 rows. */
#define FM_BF16_MV_ROWS_PER_GROUP 32

/**
 * out[r] = sum_c W[r][c] * x[c] (+ bias[r]) (GELU) (+ out[r] when accumulating).
 *
 * Each SIMD group owns 4 rows and reads them 8 bfloat16 per lane at a time,
 * so `cols` must be a multiple of 8 and every row must start 16-byte aligned
 * (cols * 2 % 16 == 0 and the weight offset 16-aligned; GGUF's 32-byte tensor
 * alignment satisfies it).
 *
 * @param w      BF16 weight [rows][cols], row-major
 * @param x      [cols] float32
 * @param bias   [rows] float32, read only with FM_BF16_BIAS (any ref otherwise)
 * @param out    [rows] float32
 * @param rows   Output rows
 * @param cols   Input length (multiple of 8)
 * @param flags  FM_BF16_* bits
 *
 * Thread-safe: no (shares the global command buffer)
 * Reentrant: no
 * Signal-safe: no
 */
void fm_matvec_bf16(fm_bufref w, fm_bufref x, fm_bufref bias, fm_bufref out,
                    int rows, int cols, unsigned flags);

/**
 * Y[r][o] = sum_i X[r][i] * W[o][i] (+ bias[o]) (GELU) (+ Y[r][o] when accumulating).
 *
 * The weight is widened to f32 into a scratch buffer this family keeps (n * k
 * floats, grown on demand; exact), then multiplied by MPS SGEMM with the
 * right operand transposed, then a bias / GELU pass. Measured on an M4 (10
 * GPU cores) at 1300 rows: 1.6-2.5 TFLOPS at 2048-6144 wide, where a
 * hand-tiled simdgroup kernel reached 0.15-0.3 (metal/tests/bench_matvec_bf16).
 * Any m, n, k; n * k and m * n below 2^31. ACCUMULATE with GELU is refused
 * (nothing dispatched): the GELU would see the sum.
 *
 * @param x      [m][k] float32, row-major
 * @param w      BF16 weight [n][k], row-major
 * @param bias   [n] float32, read only with FM_BF16_BIAS
 * @param y      [m][n] float32
 * @param m      Rows of X and Y
 * @param n      Output features
 * @param k      Input features
 * @param flags  FM_BF16_* bits
 *
 * Thread-safe: no (shares the global command buffer and the scratch)
 * Reentrant: no
 * Signal-safe: no
 */
void fm_gemm_bf16(fm_bufref x, fm_bufref w, fm_bufref bias, fm_bufref y,
                  int m, int n, int k, unsigned flags);

/**
 * The GELU these kernels apply, on the CPU: 0.5 v (1 + erf(v / sqrt 2)) with
 * the kernels' erf (Numerical Recipes erfc, fractional error < 1.2e-7). For references and tests.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: yes
 */
float fm_bf16_gelu_ref(float v);

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_METAL_KERNEL_BF16_H */
