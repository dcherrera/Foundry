/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_encoder.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  audio encoder kernels (cuda_kernels/audio_encoder.cu) and the
 * linear-layer GEMMs they sit between. Included by fc_cuda.h.
 *
 * Every kernel here is bit-exact against its C reference (cuda/fc_encoder_ref.h). Buffers
 * are fp32 row-major; "rows" are tokens or positions, "cols" features or channels. Calls
 * return 0 when launched, -1 (stderr) on bad arguments or when the kernels are absent (an
 * fc_cuda_ptx.h built before audio_encoder.cu); probe fc_encoder_available_ctx first.
 * Launches are async on ctx's stream.
 */
#ifndef FC_CUDA_ENCODER_H
#define FC_CUDA_ENCODER_H

/* Are the audio encoder kernels loaded on ctx? */
int fc_encoder_available_ctx(fc_cuda_ctx *ctx);

/* LayerNorm with weight g and bias b over n floats: one row, or rows of a [rows][n]
 * buffer (one launch). y may be x. g, b: n floats. */
int fc_layer_norm_bias_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *g, fc_buffer *b,
                           fc_buffer *y, int n, float eps);
int fc_layer_norm_bias_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *g, fc_buffer *b,
                              fc_buffer *y, int n, int rows, float eps);

/* y = GELU(x), the exact erf form; y may be x. */
int fc_gelu_erf_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int n);

/* x[r][c] += bias[r % bias_rows][c], in place. bias_rows = 1: a plain bias row; larger:
 * a table repeated every bias_rows rows (a position table restarting per chunk). */
int fc_bias_add_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *bias, int rows, int cols,
                       int bias_rows);

/* x = GELU(x + bias) as fc_bias_add_nx_ctx then fc_gelu_erf_ctx, one launch. */
int fc_bias_gelu_erf_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *bias, int rows,
                            int cols, int bias_rows);

/* im2col for a 3x3, stride 2, pad 1 conv2d. Input element (b, c, h, w) (PyTorch NCHW
 * meaning) at x[b*sb + c*sc + h*sh + w*sw]. col: [B*Ho*Wo][C*9], k = c*9 + kh*3 + kw,
 * rows (b, ho, wo) for order 0 or (b, wo, ho) for order 1; Ho = (H-1)/2 + 1, likewise Wo.
 * The conv is then fc_sgemm_nt_ctx(col, weight [Cout][C*9]) plus a per-column bias. */
typedef struct {
    int B, C, H, W;
    int sb, sc, sh, sw;   /* element strides of the input */
    int order;            /* 0: rows (b, ho, wo); 1: rows (b, wo, ho) */
} fc_im2col_shape;
int fc_im2col_3x3s2_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col,
                        const fc_im2col_shape *shape);

/* Bidirectional attention inside windows: window w = rows [cu_seqlens[w], cu_seqlens[w+1])
 * (device ints, n_win + 1 of them); head h = columns [64h, 64h + 64). q, k, v rows have
 * stride ld_qkv floats (views of one fused buffer work: fc_buffer_offset_view), out rows
 * ld_out. Head dim 64 only. */
int fc_attn_window_bidir_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k, fc_buffer *v,
                             fc_buffer *out, int ld_qkv, int ld_out, fc_buffer *cu_seqlens,
                             int n_win, int n_heads, float scale);

/* Linear layer through cuBLAS: row-major C[M][N] = A[M][K] x W[N][K]^T (W as a PyTorch
 * weight [out][in]). cuBLAS's reduction order is its own: not bit-exact, error bounded
 * (cuda/tests/test_audio_encoder.c measures it at the encoder's shapes). */
int fc_sgemm_nt_ctx(fc_cuda_ctx *ctx, fc_buffer *A, fc_buffer *W, fc_buffer *C,
                    int M, int N, int K);

/* The same through cublasSgemmEx with A and W each stored f32 (FC_GEMM_F32) or f16
 * (FC_GEMM_F16); math and C are f32. Returns the cuBLAS status (0 = done), or -1 when
 * cuBLAS has no cublasSgemmEx. Which type pairs a K80 accepts is what
 * cuda/tests/test_audio_encoder.c probes. */
#define FC_GEMM_F32 0   /* CUDA_R_32F */
#define FC_GEMM_F16 2   /* CUDA_R_16F */
int fc_sgemm_ex_nt_ctx(fc_cuda_ctx *ctx, fc_buffer *A, int a_type, fc_buffer *W, int w_type,
                       fc_buffer *C, int M, int N, int K);

#endif /* FC_CUDA_ENCODER_H */
