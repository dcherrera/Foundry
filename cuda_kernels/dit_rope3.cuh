/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_rope3.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  rotary embedding from a per-token angle table (dit_ops.cu)
 *
 * The 3-axis RoPE of a single-stream DiT (a (t, h, w) position per token, each axis its own
 * slice of the head dim and its own frequencies) is all in the table: cos_t / sin_t are
 * [rows][head_dim / 2], one angle per rotated pair, built on the host
 * (fc_ref_rope3_table). The kernel applies it in place to every head of every row:
 * pair i = (x[2i], x[2i + 1]) when interleaved (complex-pair layout), else
 * (x[i], x[i + head_dim / 2]) (NEOX halves), and
 *   x_a' = a*c - b*s,  x_b' = a*s + b*c   (two products, then one sub / add, each rounded).
 * Head h of row r starts at x[r * ld_x + h * head_dim]. One thread per (row, head, pair).
 */

__global__ void fc_rope3_apply(float *x, const float *cos_t, const float *sin_t, int rows,
                               int n_heads, int head_dim, int ld_x, int interleaved)
{
    int half = head_dim / 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t per_row = (size_t)n_heads * half;
    if (idx >= (size_t)rows * per_row)
        return;
    int r = (int)(idx / per_row);
    int rem = (int)(idx - (size_t)r * per_row);
    int h = rem / half, i = rem - h * half;
#if FC_DIT_RED == 4
    interleaved = !interleaved;   /* red: the other pair layout */
#endif
    int ia = interleaved ? 2 * i : i, ib = interleaved ? 2 * i + 1 : i + half;
    float *xh = x + (size_t)r * ld_x + (size_t)h * head_dim;
    float c = cos_t[(size_t)r * half + i], s = sin_t[(size_t)r * half + i];
    float a = xh[ia], b = xh[ib];
    xh[ia] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
    xh[ib] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
}
