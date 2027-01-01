/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_dit_audio.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  launches for the audio DiT / 1-D VAE kernels and the no-transpose SGEMM
 *         (fc_cuda_dit_audio.h). Included at the end of fc_cuda.c: it uses the context
 *         struct, fc_ctx_enter / fc_ctx_leave, the driver / cuBLAS function table there,
 *         and fc_encoder_launch / fc_encoder_refuse (fc_cuda_encoder.c).
 */

#define FC_DA_LAUNCH_THREADS 256   /* dit_audio_conv1d.cuh FC_DA_THREADS */
#define FC_DA_FSQ_MAX_DIM 8        /* dit_audio_fsq.cuh FC_FSQ_MAX_DIM */

/* dit_audio_fsq.cuh fc_fsq_params, passed by value. */
typedef struct {
    int n_dim;
    int symmetric;
    int levels[FC_DA_FSQ_MAX_DIM];
    float scale[FC_DA_FSQ_MAX_DIM];
} fc_da_fsq_params;

static void fc_dit_audio_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_DIT_AUDIO
    const char *names[] = { "fc_im2col_1d", "fc_col2im_1d", "fc_fsq_dequant", "fc_f16_to_f32" };
    CUfunction *funcs[] = { &ctx->kern_da_im2col, &ctx->kern_da_col2im, &ctx->kern_da_fsq,
                            &ctx->kern_da_f16 };
    int n = (int)(sizeof(funcs) / sizeof(funcs[0]));
    if (fc_load_ptx_module(FC_PTX_DIT_AUDIO, &ctx->mod_da, names, funcs, n) != 0) {
        fprintf(stderr, "[fc_cuda] dit_audio PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < n; i++)
            *funcs[i] = NULL;
    }
    if (!ctx->mod_da || p_cuModuleGetFunction(&ctx->kern_da_im2col_cf, ctx->mod_da, "fc_im2col_1d_cf") != CUDA_SUCCESS)
        ctx->kern_da_im2col_cf = NULL;   /* fc_im2col_1d_cf_ctx refuses */
#else
    (void)ctx;
#endif
}

int fc_dit_audio_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_cuda_ctx_available(ctx) && ctx->kern_da_im2col && ctx->kern_da_col2im &&
           ctx->kern_da_fsq && ctx->kern_da_f16;
}

int fc_im2col_1d_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col, const fc_conv1d_shape *s,
                     int t0, int n_rows)
{
    if (!fc_dit_audio_available_ctx(ctx) || !x || !col || !s || s->T_in <= 0 || s->C <= 0 ||
        s->K <= 0 || s->stride <= 0 || s->pad < 0 || s->dil <= 0 || s->ld_x < s->C || t0 < 0 ||
        n_rows <= 0)
        return fc_encoder_refuse("im2col_1d");
    size_t width = (size_t)s->C * s->K;
    size_t x_need = ((size_t)(s->T_in - 1) * s->ld_x + s->C) * 4;
    if (x->size < x_need || col->size < (size_t)n_rows * width * 4 ||
        (long long)(t0 + n_rows - 1) * s->stride > 0x7FFFFFFFll)
        return fc_encoder_refuse("im2col_1d");
    int ld_x = s->ld_x, T_in = s->T_in, C = s->C, K = s->K, stride = s->stride, pad = s->pad;
    int dil = s->dil;
    void *args[] = { &x->dptr, &col->dptr, &ld_x, &T_in, &C, &K, &stride, &pad, &dil, &t0 };
    return fc_encoder_launch(ctx, ctx->kern_da_im2col, "im2col_1d", (unsigned)n_rows, 1,
                             FC_DA_LAUNCH_THREADS, args);
}

int fc_im2col_1d_cf_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_dit_audio_available_ctx(ctx) && ctx->kern_da_im2col_cf;
}

int fc_im2col_1d_cf_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col, const fc_conv1d_shape *s,
                        int t0, int n_cols)
{
    if (!fc_im2col_1d_cf_available_ctx(ctx) || !x || !col || !s || s->T_in <= 0 || s->C <= 0 ||
        s->K <= 0 || s->stride <= 0 || s->pad < 0 || s->dil <= 0 || s->ld_x < s->T_in || t0 < 0 ||
        n_cols <= 0 || (long long)s->C * s->K > 65535)
        return fc_encoder_refuse("im2col_1d_cf");
    size_t x_need = ((size_t)(s->C - 1) * s->ld_x + s->T_in) * 4;
    if (x->size < x_need || col->size < (size_t)s->C * s->K * n_cols * 4 ||   /* the kernel's t in an int: */
        (long long)(t0 + n_cols - 1) * s->stride + (long long)(s->K - 1) * s->dil > 0x7FFFFFFFll)
        return fc_encoder_refuse("im2col_1d_cf");
    int ld_x = s->ld_x, T_in = s->T_in, K = s->K, stride = s->stride, pad = s->pad, dil = s->dil;
    void *args[] = { &x->dptr, &col->dptr, &ld_x, &T_in, &K, &stride, &pad, &dil, &t0, &n_cols };
    return fc_encoder_launch(ctx, ctx->kern_da_im2col_cf, "im2col_1d_cf",
                             (unsigned)((n_cols + 4 * FC_DA_LAUNCH_THREADS - 1) / (4 * FC_DA_LAUNCH_THREADS)),
                             (unsigned)(s->C * s->K), FC_DA_LAUNCH_THREADS, args);
}

int fc_col2im_1d_ctx(fc_cuda_ctx *ctx, fc_buffer *y, fc_buffer *bias, fc_buffer *out,
                     const fc_convt1d_shape *s, int t0, int n_rows, int y_t0, int y_rows)
{
    if (!fc_dit_audio_available_ctx(ctx) || !y || !out || !s || s->T_in <= 0 ||
        s->C_out <= 0 || s->K <= 0 || s->stride <= 0 || s->pad < 0 ||
        s->ld_y < s->C_out * s->K || s->ld_out < s->C_out || t0 < 0 || n_rows <= 0 ||
        y_t0 < 0 || y_rows <= 0)
        return fc_encoder_refuse("col2im_1d");
    int first, last;
    fc_col2im_1d_rows(t0, n_rows, s->T_in, s->K, s->stride, s->pad, &first, &last);
    if ((first <= last && (first < y_t0 || last >= y_t0 + y_rows)) ||
        y->size < (size_t)y_rows * s->ld_y * 4 ||
        out->size < ((size_t)(t0 + n_rows - 1) * s->ld_out + s->C_out) * 4 ||
        (bias && bias->size < (size_t)s->C_out * 4))
        return fc_encoder_refuse("col2im_1d");
    int ld_y = s->ld_y, ld_out = s->ld_out, T_in = s->T_in, C_out = s->C_out, K = s->K;
    int stride = s->stride, pad = s->pad;
    CUdeviceptr bptr = bias ? bias->dptr : 0;
    void *args[] = { &y->dptr, &bptr, &out->dptr, &ld_y, &ld_out, &T_in, &C_out, &K, &stride,
                     &pad, &t0, &y_t0 };
    unsigned gy = (unsigned)((C_out + FC_DA_LAUNCH_THREADS - 1) / FC_DA_LAUNCH_THREADS);
    return fc_encoder_launch(ctx, ctx->kern_da_col2im, "col2im_1d", (unsigned)n_rows, gy,
                             FC_DA_LAUNCH_THREADS, args);
}

int fc_fsq_dequant_ctx(fc_cuda_ctx *ctx, fc_buffer *idx, int N, const int *levels, int n_dim,
                       int symmetric, const float *scale, fc_buffer *w, fc_buffer *bias,
                       fc_buffer *out, int H, int ld_out)
{
    if (!fc_dit_audio_available_ctx(ctx) || !idx || !levels || !out || N <= 0 || n_dim <= 0 ||
        n_dim > FC_DA_FSQ_MAX_DIM || (w && H <= 0))
        return fc_encoder_refuse("fsq_dequant");
    fc_da_fsq_params p;
    memset(&p, 0, sizeof p);
    p.n_dim = n_dim;
    p.symmetric = symmetric ? 1 : 0;
    for (int d = 0; d < n_dim; d++) {
        if (levels[d] < 2 || (!symmetric && levels[d] < 3))
            return fc_encoder_refuse("fsq_dequant");
        p.levels[d] = levels[d];
        p.scale[d] = scale ? scale[d] : 1.0f;
    }
    int cols = w ? H : n_dim;
    if (ld_out < cols || idx->size < (size_t)N * 4 ||
        out->size < ((size_t)(N - 1) * ld_out + cols) * 4 ||
        (w && w->size < (size_t)H * n_dim * 4) || (bias && (!w || bias->size < (size_t)H * 4)))
        return fc_encoder_refuse("fsq_dequant");
    CUdeviceptr wptr = w ? w->dptr : 0, bptr = bias ? bias->dptr : 0;
    void *args[] = { &idx->dptr, &wptr, &bptr, &out->dptr, &ld_out, &H, &p };
    return fc_encoder_launch(ctx, ctx->kern_da_fsq, "fsq_dequant", (unsigned)N, 1,
                             FC_DA_LAUNCH_THREADS, args);
}

int fc_f16_to_f32_ctx(fc_cuda_ctx *ctx, fc_buffer *src, fc_buffer *dst, size_t n)
{
    size_t per_block = (size_t)FC_DA_LAUNCH_THREADS * 4;
    if (!fc_dit_audio_available_ctx(ctx) || !src || !dst || n == 0 || src->size < n * 2 ||
        dst->size < n * 4 || (n + per_block - 1) / per_block > 0x7FFFFFFFull)
        return fc_encoder_refuse("f16_to_f32");
    void *args[] = { &src->dptr, &dst->dptr, &n };
    return fc_encoder_launch(ctx, ctx->kern_da_f16, "f16_to_f32",
                             (unsigned)((n + per_block - 1) / per_block), 1,
                             FC_DA_LAUNCH_THREADS, args);
}

int fc_sgemm_nn_ctx(fc_cuda_ctx *ctx, fc_buffer *A, int lda, fc_buffer *B, int ldb,
                    fc_buffer *C, int ldc, int M, int N, int K)
{
    if (!fc_cuda_ctx_available(ctx) || !ctx->cublas || !A || !B || !C || M <= 0 || N <= 0 ||
        K <= 0 || lda < K || ldb < N || ldc < N ||
        A->size < ((size_t)(M - 1) * lda + K) * 4 || B->size < ((size_t)(K - 1) * ldb + N) * 4 ||
        C->size < ((size_t)(M - 1) * ldc + N) * 4)
        return fc_encoder_refuse("sgemm_nn");
    const float one = 1.0f, zero = 0.0f;
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    /* col-major C^T[N][M] = B^T (col-major [N][K], ld ldb) x A^T (col-major [K][M], ld lda) */
    cublasStatus_t err = p_cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one,
                                       (const float *)(uintptr_t)B->dptr, ldb,
                                       (const float *)(uintptr_t)A->dptr, lda, &zero,
                                       (float *)(uintptr_t)C->dptr, ldc);
    fc_ctx_leave();
    if (err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[fc_cuda] sgemm_nn: cublasSgemm failed: %d\n", err);
        return -1;
    }
    return 0;
}
