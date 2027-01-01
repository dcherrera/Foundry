/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_gemm.h
 * @brief  Row-invariant batched prefill kernels (gemm_rows.cu): a GEMM that reads F32 or BF16 weights as stored,
 *         and a causal flash prefill with QT query rows a block. Each output row is a function of its own inputs
 *         alone (bit for bit, whatever else the launch holds), so rows of several sequences can share a launch.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef FC_CUDA_GEMM_H
#define FC_CUDA_GEMM_H

/* Are the gemm_rows kernels loaded on ctx? */
int fc_gemm_rows_available_ctx(fc_cuda_ctx *ctx);

/* C[M][N] = A[M][K] . W[N][K]^T: A and C f32 rows (K and N floats), W rows `w_stride` bytes apart, F32 (wtype 0)
 * or BF16 (wtype 1). Each C[m][n] is fmaf over k in order from 0 (fc_ref_gemm_nt, bit for bit). Queued on ctx's
 * stream: 0, or -1 with nothing queued when the kernel is absent or the shape does not fit (K % 16, N % 4, A / C
 * 16-byte aligned, W 8-byte aligned and its stride a multiple of 8, buffers large enough). The last M % 64 rows,
 * when at most FC_GEMM_TAIL (default 32; 0 = never) of them, take 16-row tail tiles instead of one padded 64-row
 * tile: the same bits. */
int fc_gemm_nt_ctx(fc_cuda_ctx *ctx, fc_buffer *A, fc_buffer *W, fc_buffer *C, int M, int N, int K, int w_stride,
                   int wtype);

/* Causal GQA flash prefill: q [n][n_head][128] (after q/k norm and RoPE), k/v caches [n_head_kv][kv_cap][128]
 * f32 with rows [0, pos0 + n) live, out as q. Query t attends keys [0, pos0 + t]. n_head / n_head_kv must divide
 * 32 and head_dim be 128. 0, or -1 with nothing queued. */
int fc_attn_prefill_qt_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k_cache, fc_buffer *v_cache, fc_buffer *out,
                           int n_head, int n_head_kv, int head_dim, int kv_cap, int pos0, int n, float scale);

#endif /* FC_CUDA_GEMM_H */
