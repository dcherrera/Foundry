/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_encoder.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  launches for the audio encoder kernels and the linear-layer GEMMs
 * (fc_cuda_encoder.h). Included at the end of fc_cuda.c: it uses the context struct,
 * fc_ctx_enter / fc_ctx_leave and the driver / cuBLAS function table there.
 */

#define FC_ENC_LN_THREADS 256   /* encoder_layer_norm.cuh FC_LN_THREADS */
#define FC_ENC_AW_THREADS 128   /* encoder_attn_window.cuh FC_AW_THREADS */
#define FC_ENC_AW_HEAD_DIM 64   /* encoder_attn_window.cuh FC_AW_HEAD_DIM */
#define FC_ENC_EW_THREADS 256

static void fc_encoder_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_AUDIO_ENCODER
    const char *names[] = { "fc_layer_norm_bias", "fc_gelu_erf", "fc_bias_add_nx",
                            "fc_bias_gelu_erf_nx", "fc_im2col_3x3s2", "fc_attn_window_bidir" };
    CUfunction *funcs[] = { &ctx->kern_enc_ln_bias, &ctx->kern_enc_gelu, &ctx->kern_enc_bias_add,
                            &ctx->kern_enc_bias_gelu, &ctx->kern_enc_im2col,
                            &ctx->kern_enc_attn_win };
    int n = (int)(sizeof(funcs) / sizeof(funcs[0]));
    if (fc_load_ptx_module(FC_PTX_AUDIO_ENCODER, &ctx->mod_enc, names, funcs, n) != 0) {
        fprintf(stderr, "[fc_cuda] audio encoder PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < n; i++)
            *funcs[i] = NULL;
    }
#else
    (void)ctx;
#endif
}

int fc_encoder_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_cuda_ctx_available(ctx) && ctx->kern_enc_ln_bias && ctx->kern_enc_gelu &&
           ctx->kern_enc_bias_add && ctx->kern_enc_bias_gelu && ctx->kern_enc_im2col &&
           ctx->kern_enc_attn_win;
}

/* One launch on ctx's stream; 0 when it went in. */
static int fc_encoder_launch(fc_cuda_ctx *ctx, CUfunction f, const char *what,
                             unsigned gx, unsigned gy, unsigned block, void **args)
{
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    CUresult err = fcw_cuLaunchKernel(f, gx, gy, 1, block, 1, 1, 0, ctx->stream, args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] %s launch failed: %d\n", what, err);
        return -1;
    }
    return 0;
}

static int fc_encoder_refuse(const char *what)
{
    fprintf(stderr, "[fc_cuda] %s: kernels unavailable or bad arguments\n", what);
    return -1;
}

static unsigned fc_encoder_blocks(size_t total)
{
    return (unsigned)((total + FC_ENC_EW_THREADS - 1) / FC_ENC_EW_THREADS);
}

int fc_layer_norm_bias_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *g, fc_buffer *b,
                              fc_buffer *y, int n, int rows, float eps)
{
    size_t bytes = (size_t)n * (size_t)rows * sizeof(float);
    if (!fc_encoder_available_ctx(ctx) || !x || !g || !b || !y || n <= 0 || rows <= 0 ||
        x->size < bytes || y->size < bytes || g->size < (size_t)n * 4 || b->size < (size_t)n * 4)
        return fc_encoder_refuse("layer_norm_bias");
    void *args[] = { &x->dptr, &g->dptr, &b->dptr, &y->dptr, &n, &eps };
    return fc_encoder_launch(ctx, ctx->kern_enc_ln_bias, "layer_norm_bias", (unsigned)rows, 1,
                             FC_ENC_LN_THREADS, args);
}

int fc_layer_norm_bias_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *g, fc_buffer *b,
                           fc_buffer *y, int n, float eps)
{
    return fc_layer_norm_bias_nx_ctx(ctx, x, g, b, y, n, 1, eps);
}

int fc_gelu_erf_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int n)
{
    if (!fc_encoder_available_ctx(ctx) || !x || !y || n <= 0 ||
        x->size < (size_t)n * 4 || y->size < (size_t)n * 4)
        return fc_encoder_refuse("gelu_erf");
    void *args[] = { &x->dptr, &y->dptr, &n };
    return fc_encoder_launch(ctx, ctx->kern_enc_gelu, "gelu_erf", fc_encoder_blocks((size_t)n),
                             1, FC_ENC_EW_THREADS, args);
}

static int fc_encoder_bias_launch(fc_cuda_ctx *ctx, CUfunction f, const char *what,
                                  fc_buffer *x, fc_buffer *bias, int rows, int cols,
                                  int bias_rows)
{
    size_t total = (size_t)rows * (size_t)cols;
    if (!fc_encoder_available_ctx(ctx) || !x || !bias || rows <= 0 || cols <= 0 ||
        bias_rows <= 0 || x->size < total * 4 || bias->size < (size_t)bias_rows * cols * 4)
        return fc_encoder_refuse(what);
    void *args[] = { &x->dptr, &bias->dptr, &rows, &cols, &bias_rows };
    return fc_encoder_launch(ctx, f, what, fc_encoder_blocks(total), 1, FC_ENC_EW_THREADS, args);
}

int fc_bias_add_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *bias, int rows, int cols,
                       int bias_rows)
{
    return fc_encoder_bias_launch(ctx, ctx ? ctx->kern_enc_bias_add : NULL, "bias_add_nx", x,
                                  bias, rows, cols, bias_rows);
}

int fc_bias_gelu_erf_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *bias, int rows,
                            int cols, int bias_rows)
{
    return fc_encoder_bias_launch(ctx, ctx ? ctx->kern_enc_bias_gelu : NULL, "bias_gelu_erf_nx",
                                  x, bias, rows, cols, bias_rows);
}

int fc_im2col_3x3s2_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col,
                        const fc_im2col_shape *s)
{
    if (!fc_encoder_available_ctx(ctx) || !x || !col || !s || s->B <= 0 || s->C <= 0 ||
        s->H <= 0 || s->W <= 0 || (s->order != 0 && s->order != 1))
        return fc_encoder_refuse("im2col_3x3s2");
    size_t ho = (size_t)(s->H - 1) / 2 + 1, wo = (size_t)(s->W - 1) / 2 + 1;
    size_t total = (size_t)s->B * ho * wo * (size_t)s->C * 9;
    size_t last = (size_t)(s->B - 1) * s->sb + (size_t)(s->C - 1) * s->sc +
                  (size_t)(s->H - 1) * s->sh + (size_t)(s->W - 1) * s->sw;
    if (col->size < total * 4 || x->size < (last + 1) * 4 || total > 0xFFFFFFFFull * 256)
        return fc_encoder_refuse("im2col_3x3s2");
    int B = s->B, C = s->C, H = s->H, W = s->W, sb = s->sb, sc = s->sc, sh = s->sh, sw = s->sw;
    int order = s->order;
    void *args[] = { &x->dptr, &col->dptr, &B, &C, &H, &W, &sb, &sc, &sh, &sw, &order };
    return fc_encoder_launch(ctx, ctx->kern_enc_im2col, "im2col_3x3s2", fc_encoder_blocks(total),
                             1, FC_ENC_EW_THREADS, args);
}

int fc_attn_window_bidir_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k, fc_buffer *v,
                             fc_buffer *out, int ld_qkv, int ld_out, fc_buffer *cu_seqlens,
                             int n_win, int n_heads, float scale)
{
    if (!fc_encoder_available_ctx(ctx) || !q || !k || !v || !out || !cu_seqlens ||
        n_win <= 0 || n_heads <= 0 || ld_qkv < n_heads * FC_ENC_AW_HEAD_DIM ||
        ld_out < n_heads * FC_ENC_AW_HEAD_DIM ||
        cu_seqlens->size < (size_t)(n_win + 1) * sizeof(int))
        return fc_encoder_refuse("attn_window_bidir");
    void *args[] = { &q->dptr, &k->dptr, &v->dptr, &out->dptr, &ld_qkv, &ld_out,
                     &cu_seqlens->dptr, &scale };
    return fc_encoder_launch(ctx, ctx->kern_enc_attn_win, "attn_window_bidir", (unsigned)n_win,
                             (unsigned)n_heads, FC_ENC_AW_THREADS, args);
}

int fc_sgemm_nt_ctx(fc_cuda_ctx *ctx, fc_buffer *A, fc_buffer *W, fc_buffer *C,
                    int M, int N, int K)
{
    if (!fc_cuda_ctx_available(ctx) || !ctx->cublas || !A || !W || !C || M <= 0 || N <= 0 ||
        K <= 0 || A->size < (size_t)M * K * 4 || W->size < (size_t)N * K * 4 ||
        C->size < (size_t)M * N * 4)
        return fc_encoder_refuse("sgemm_nt");
    const float one = 1.0f, zero = 0.0f;
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    /* col-major C^T[N][M] = op_T(W col-major [K][N]) x A col-major [K][M] */
    cublasStatus_t err = p_cublasSgemm(ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one,
                                       (const float *)(uintptr_t)W->dptr, K,
                                       (const float *)(uintptr_t)A->dptr, K, &zero,
                                       (float *)(uintptr_t)C->dptr, N);
    fc_ctx_leave();
    if (err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[fc_cuda] sgemm_nt: cublasSgemm failed: %d\n", err);
        return -1;
    }
    return 0;
}

int fc_sgemm_ex_nt_ctx(fc_cuda_ctx *ctx, fc_buffer *A, int a_type, fc_buffer *W, int w_type,
                       fc_buffer *C, int M, int N, int K)
{
    size_t ea = a_type == FC_GEMM_F16 ? 2 : 4, ew = w_type == FC_GEMM_F16 ? 2 : 4;
    if (!p_cublasSgemmEx)
        return -1;
    if (!fc_cuda_ctx_available(ctx) || !ctx->cublas || !A || !W || !C || M <= 0 || N <= 0 ||
        K <= 0 || A->size < (size_t)M * K * ea || W->size < (size_t)N * K * ew ||
        C->size < (size_t)M * N * 4)
        return fc_encoder_refuse("sgemm_ex_nt");
    const float one = 1.0f, zero = 0.0f;
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    cublasStatus_t err = p_cublasSgemmEx(ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one,
                                         (const void *)(uintptr_t)W->dptr, w_type, K,
                                         (const void *)(uintptr_t)A->dptr, a_type, K, &zero,
                                         (void *)(uintptr_t)C->dptr, FC_GEMM_F32, N);
    fc_ctx_leave();
    return (int)err;
}
