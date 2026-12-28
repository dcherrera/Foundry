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

#include "cuda_kernels/fc_udiv.h"

#define FC_ENC_LN_THREADS 256   /* encoder_layer_norm.cuh FC_LN_THREADS */
#define FC_ENC_AW_THREADS 128   /* encoder_attn_window.cuh FC_AW_THREADS */
#define FC_ENC_AW_HEAD_DIM 64   /* encoder_attn_window.cuh FC_AW_HEAD_DIM */
#define FC_ENC_EW_THREADS 256

static void fc_encoder_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_AUDIO_ENCODER
    const char *names[] = { "fc_layer_norm_bias", "fc_gelu_erf", "fc_bias_add_nx",
                            "fc_bias_gelu_erf_nx", "fc_im2col_3x3", "fc_attn_bidir_d64",
                            "fc_attn_bidir_d128", "fc_attn_bidir_d512" };
    CUfunction *funcs[] = { &ctx->kern_enc_ln_bias, &ctx->kern_enc_gelu, &ctx->kern_enc_bias_add,
                            &ctx->kern_enc_bias_gelu, &ctx->kern_enc_im2col,
                            &ctx->kern_enc_attn_win, &ctx->kern_enc_attn_d128,
                            &ctx->kern_enc_attn_d512 };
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
           ctx->kern_enc_attn_win && ctx->kern_enc_attn_d128 && ctx->kern_enc_attn_d512;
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

/* Largest col elements per im2col launch: the kernel's 32-bit index (fc_udiv takes n < 2^31). */
static size_t fc_enc_im2col_chunk = FC_UDIV_MAX - FC_ENC_EW_THREADS;

size_t fc_im2col_chunk_elems_set(size_t elems)
{
    size_t prev = fc_enc_im2col_chunk;
    fc_enc_im2col_chunk = elems && elems < FC_UDIV_MAX - FC_ENC_EW_THREADS
                              ? elems
                              : FC_UDIV_MAX - FC_ENC_EW_THREADS;
    return prev;
}

/* im2col over output rows [ho0, ho0 + n_ho) of an ho_n x wo_n grid: one launch per chunk of
 * whole col rows, col pointed at the chunk's first row. */
static int fc_encoder_im2col_launch(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col,
                                    const fc_im2col_shape *s, int stride, int pad_t, int pad_l,
                                    int ho0, int n_ho, int wo_n, const char *what)
{
    size_t rows = (size_t)s->B * n_ho * wo_n, K = (size_t)s->C * 9;
    size_t last = (size_t)(s->B - 1) * s->sb + (size_t)(s->C - 1) * s->sc +
                  (size_t)(s->H - 1) * s->sh + (size_t)(s->W - 1) * s->sw;
    if (rows > FC_UDIV_MAX || K > fc_enc_im2col_chunk || col->size < rows * K * 4 ||
        x->size < (last + 1) * 4)
        return fc_encoder_refuse(what);
    int C = s->C, H = s->H, W = s->W, sb = s->sb, sc = s->sc, sh = s->sh, sw = s->sw;
    int order = s->order;
    unsigned Ku = (unsigned)K, per_b = (unsigned)n_ho * (unsigned)wo_n;
    unsigned inner = (unsigned)(order == 0 ? wo_n : n_ho);
    unsigned mK, sK, mP, sP, mI, sI;
    fc_udiv_init(Ku, &mK, &sK);
    fc_udiv_init(per_b, &mP, &sP);
    fc_udiv_init(inner, &mI, &sI);
    size_t step = fc_enc_im2col_chunk / K;
    for (size_t r0 = 0; r0 < rows; r0 += step) {
        size_t nr = rows - r0 < step ? rows - r0 : step;
        unsigned n0 = (unsigned)r0, total = (unsigned)(nr * K);
        CUdeviceptr cp = col->dptr + (CUdeviceptr)(r0 * K * 4);
        void *args[] = { &x->dptr, &cp, &C, &H, &W, &sb, &sc, &sh, &sw, &order, &stride,
                         &pad_t, &pad_l, &ho0, &n0, &total, &Ku, &mK, &sK, &per_b, &mP, &sP,
                         &inner, &mI, &sI };
        if (fc_encoder_launch(ctx, ctx->kern_enc_im2col, what, fc_encoder_blocks(total), 1,
                              FC_ENC_EW_THREADS, args) != 0)
            return -1;
    }
    return 0;
}

static int fc_encoder_im2col_base_ok(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col,
                                     const fc_im2col_shape *s)
{
    return fc_encoder_available_ctx(ctx) && x && col && s && s->B > 0 && s->C > 0 &&
           s->H > 0 && s->W > 0 && (s->order == 0 || s->order == 1);
}

int fc_im2col_3x3s2_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col,
                        const fc_im2col_shape *s)
{
    if (!fc_encoder_im2col_base_ok(ctx, x, col, s))
        return fc_encoder_refuse("im2col_3x3s2");
    int ho = (s->H - 1) / 2 + 1, wo = (s->W - 1) / 2 + 1;
    return fc_encoder_im2col_launch(ctx, x, col, s, 2, 1, 1, 0, ho, wo, "im2col_3x3s2");
}

int fc_im2col_3x3_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *col,
                      const fc_im2col_ex_shape *e)
{
    const fc_im2col_shape *s = e ? &e->in : NULL;
    if (!fc_encoder_im2col_base_ok(ctx, x, col, s) || (e->stride != 1 && e->stride != 2) ||
        e->pad_t < 0 || e->pad_b < 0 || e->pad_l < 0 || e->pad_r < 0 ||
        s->H + e->pad_t + e->pad_b < 3 || s->W + e->pad_l + e->pad_r < 3)
        return fc_encoder_refuse("im2col_3x3");
    int ho = (s->H + e->pad_t + e->pad_b - 3) / e->stride + 1;
    int wo = (s->W + e->pad_l + e->pad_r - 3) / e->stride + 1;
    int n_ho = e->n_ho ? e->n_ho : ho - e->ho0;
    if (e->ho0 < 0 || n_ho <= 0 || e->ho0 + n_ho > ho)
        return fc_encoder_refuse("im2col_3x3");
    return fc_encoder_im2col_launch(ctx, x, col, s, e->stride, e->pad_t, e->pad_l, e->ho0, n_ho,
                                    wo, "im2col_3x3");
}

/* The launch of fc_attn_bidir_d<head_dim>: grid (n_win * tiles, n_heads). */
static int fc_encoder_attn_launch(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k, fc_buffer *v,
                                  fc_buffer *out, const fc_attn_bidir_shape *s,
                                  CUdeviceptr kmask, CUdeviceptr cu_q, CUdeviceptr cu_k,
                                  int n_win, int tiles_per_win)
{
    CUfunction f = s->head_dim == 64    ? ctx->kern_enc_attn_win
                   : s->head_dim == 128 ? ctx->kern_enc_attn_d128
                                        : ctx->kern_enc_attn_d512;
    int ld_q = s->ld_q, ld_k = s->ld_k, ld_v = s->ld_v, ld_out = s->ld_out;
    int n_q = s->n_q, n_k = s->n_k, radius = s->radius;
    int heads_per_kv = s->n_heads / s->n_kv_heads;
    float scale = s->scale;
    void *args[] = { &q->dptr, &k->dptr, &v->dptr, &out->dptr, &ld_q, &ld_k, &ld_v, &ld_out,
                     &n_q, &n_k, &cu_q, &cu_k, &tiles_per_win, &heads_per_kv, &radius, &kmask,
                     &scale };
    return fc_encoder_launch(ctx, f, "attn_bidir", (unsigned)(n_win * tiles_per_win),
                             (unsigned)s->n_heads, FC_ENC_AW_THREADS, args);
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
    /* one block per window walking all its query tiles, as before; rows bounded by cu */
    fc_attn_bidir_shape s = { n_heads, n_heads, FC_ENC_AW_HEAD_DIM, 0, 0, ld_qkv, ld_qkv,
                              ld_qkv, ld_out, 0, 0, scale };
    return fc_encoder_attn_launch(ctx, q, k, v, out, &s, 0, cu_seqlens->dptr, cu_seqlens->dptr,
                                  n_win, 1);
}

int fc_attn_bidir_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k, fc_buffer *v,
                      fc_buffer *out, const fc_attn_bidir_shape *s, fc_buffer *key_mask,
                      fc_buffer *cu_q, fc_buffer *cu_k, int n_win)
{
    int D = s ? s->head_dim : 0;
    if (!fc_encoder_available_ctx(ctx) || !q || !k || !v || !out || !s ||
        (D != 64 && D != 128 && D != 512) || s->n_heads <= 0 || s->n_kv_heads <= 0 ||
        s->n_heads % s->n_kv_heads || s->n_q <= 0 || s->n_k <= 0 || s->radius < 0 ||
        s->max_q_win < 0 || n_win <= 0 || (!cu_q != !cu_k) || (!cu_q && n_win != 1) ||
        s->ld_q < s->n_heads * D || s->ld_out < s->n_heads * D ||
        s->ld_k < s->n_kv_heads * D || s->ld_v < s->n_kv_heads * D ||
        q->size < ((size_t)(s->n_q - 1) * s->ld_q + (size_t)s->n_heads * D) * 4 ||
        out->size < ((size_t)(s->n_q - 1) * s->ld_out + (size_t)s->n_heads * D) * 4 ||
        k->size < ((size_t)(s->n_k - 1) * s->ld_k + (size_t)s->n_kv_heads * D) * 4 ||
        v->size < ((size_t)(s->n_k - 1) * s->ld_v + (size_t)s->n_kv_heads * D) * 4 ||
        (key_mask && key_mask->size < (size_t)s->n_k) ||
        (cu_q && (cu_q->size < (size_t)(n_win + 1) * sizeof(int) ||
                  cu_k->size < (size_t)(n_win + 1) * sizeof(int))))
        return fc_encoder_refuse("attn_bidir");
    int qpb = FC_ENC_AW_THREADS / (D / FC_ENC_AW_HEAD_DIM);
    int rows = s->max_q_win ? s->max_q_win : s->n_q;
    int tiles = (rows + qpb - 1) / qpb;
    return fc_encoder_attn_launch(ctx, q, k, v, out, s, key_mask ? key_mask->dptr : 0,
                                  cu_q ? cu_q->dptr : 0, cu_k ? cu_k->dptr : 0, n_win, tiles);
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
