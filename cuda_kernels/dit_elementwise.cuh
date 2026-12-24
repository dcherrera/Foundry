/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_elementwise.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  row-wise elementwise kernels of a diffusion transformer and its VAE
 * (dit_ops.cu): adaLN modulate, gated residual add, SwiGLU, 2x nearest upsample and the
 * Q8_0 -> f32 weight dequant for the GEMM path.
 *
 * Buffers are fp32 row-major with a leading dimension per operand, so views of a fused buffer
 * work. Every float operation is one round-to-nearest intrinsic in the order written here;
 * cuda/fc_dit_ref.c repeats it, so results are bit-identical. Copies are exact by
 * construction.
 *
 *   fc_modulate_nx      y[r][c] = x[r][c] * (1 + scale[c])  (+ shift[c] when shift != NULL,
 *                       a second rounding). y may be x.
 *   fc_gated_add_nx     x[r][c] = x[r][c] + g[c] * y[r][c], g = tanh(gate[c]) when use_tanh
 *                       (fc_em_tanhf), else gate[c]. Block (256 cols) x FC_GA_ROWS rows: one
 *                       tanh per column per block.
 *   fc_swiglu_nx        out[r][c] = silu(a[r][c]) * b[r][c] (fc_dm_silu, then one multiply);
 *                       a and b share ld_ab (two views of one [rows][2F] buffer work).
 *   fc_upsample2x_nearest  y[c][oh][ow] = x[c][oh/2][ow/2] over C planes of H x W.
 *   fc_q8_0_to_f32_rows out[r][c] = d * q for GGUF block_q8_0 rows (34 B per 32 values: f16
 *                       d, then 32 s8). d * q is exact in f32 (11 + 8 significant bits).
 */

#define FC_GA_ROWS 16

__global__ void fc_modulate_nx(const float *x, const float *scale, const float *shift,
                               float *y, int rows, int cols, int ld_x, int ld_y)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * cols)
        return;
    int r = (int)(idx / (size_t)cols), c = (int)(idx - (size_t)r * cols);
#if FC_DIT_RED == 1
    float v = __fmul_rn(x[(size_t)r * ld_x + c], scale[c]);   /* red: the 1 + dropped */
#else
    float v = __fmul_rn(x[(size_t)r * ld_x + c], __fadd_rn(1.0f, scale[c]));
#endif
    if (shift)
        v = __fadd_rn(v, shift[c]);
    y[(size_t)r * ld_y + c] = v;
}

/* grid (ceil(cols / blockDim.x), ceil(rows / FC_GA_ROWS)) */
__global__ void fc_gated_add_nx(float *x, const float *gate, const float *y, int rows,
                                int cols, int ld_x, int ld_y, int use_tanh)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols)
        return;
    float g = gate[c];
#if FC_DIT_RED != 2   /* red: tanh skipped */
    if (use_tanh)
        g = fc_em_tanhf(g);
#endif
    int r0 = blockIdx.y * FC_GA_ROWS, r1 = min(rows, r0 + FC_GA_ROWS);
    for (int r = r0; r < r1; r++) {
        float *xp = x + (size_t)r * ld_x + c;
        *xp = __fadd_rn(*xp, __fmul_rn(g, y[(size_t)r * ld_y + c]));
    }
}

__global__ void fc_swiglu_nx(const float *a, const float *b, float *out, int rows, int cols,
                             int ld_ab, int ld_out)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * cols)
        return;
    int r = (int)(idx / (size_t)cols), c = (int)(idx - (size_t)r * cols);
    float av = a[(size_t)r * ld_ab + c];
#if FC_DIT_RED == 3
    float s = __fdiv_rn(av, __fadd_rn(1.0f, expf(-av)));   /* red: the library expf */
#else
    float s = fc_dm_silu(av);
#endif
    out[(size_t)r * ld_out + c] = __fmul_rn(s, b[(size_t)r * ld_ab + c]);
}

__global__ void fc_upsample2x_nearest(const float *x, float *y, int C, int H, int W)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t ow_n = (size_t)W * 2, plane = (size_t)H * 2 * ow_n;
    if (idx >= (size_t)C * plane)
        return;
    size_t c = idx / plane, rem = idx - c * plane;
    int oh = (int)(rem / ow_n), ow = (int)(rem - (size_t)oh * ow_n);
#if FC_DIT_RED == 6
    int iw = min(W - 1, (ow + 1) / 2);   /* red: column rounded up */
#else
    int iw = ow / 2;
#endif
    y[idx] = x[(c * H + (size_t)(oh / 2)) * W + iw];
}

__global__ void fc_q8_0_to_f32_rows(const unsigned char *w, float *out, int rows, int cols)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * cols)
        return;
    int r = (int)(idx / (size_t)cols), c = (int)(idx - (size_t)r * cols);
    const unsigned char *blk = w + (size_t)r * (size_t)(cols / 32) * 34 + (size_t)(c / 32) * 34;
#if FC_DIT_RED == 7
    unsigned short h = (unsigned short)((blk[0] << 8) | blk[1]);   /* red: big-endian d */
#else
    unsigned short h = (unsigned short)(blk[0] | (blk[1] << 8));
#endif
    float d = fc_dm_half_to_float(h);
    out[idx] = __fmul_rn(d, (float)(signed char)blk[2 + (c & 31)]);
}
