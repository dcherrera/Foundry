/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_gemm.c
 * @brief  Launches for the row-invariant prefill kernels (fc_cuda_gemm.h). Included at the end of fc_cuda.c: it
 *         uses the context struct, fc_ctx_enter / fc_ctx_leave and the driver function table there.
 *
 * @status complete
 * @issues None
 * @todo   None
 */

#define FC_GEMM_TILE 64
#define FC_GEMM_NTHREADS 256
#define FC_QT_HEADS 32
#define FC_QT_KEYS 16
#define FC_QT_DIM 128

static void fc_gemm_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_GEMM_ROWS
    const char *names[] = { "fc_gemm_nt_f32", "fc_gemm_nt_bf16", "fc_attn_prefill_qt", "fc_gemm_nt_f32_w",
                            "fc_gemm_nt_bf16_w", "fc_gemm_nt_f32_t", "fc_gemm_nt_bf16_t" };
    CUfunction *funcs[] = { &ctx->kern_gemm_nt_f32, &ctx->kern_gemm_nt_bf16, &ctx->kern_attn_prefill_qt,
                            &ctx->kern_gemm_nt_f32_w, &ctx->kern_gemm_nt_bf16_w, &ctx->kern_gemm_nt_f32_t,
                            &ctx->kern_gemm_nt_bf16_t };
    int n = (int)(sizeof(funcs) / sizeof(funcs[0]));
    if (fc_load_ptx_module(FC_PTX_GEMM_ROWS, &ctx->mod_gemm, names, funcs, n) != 0) {
        fprintf(stderr, "[fc_cuda] gemm_rows PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < n; i++)
            *funcs[i] = NULL;
    }
#else
    (void)ctx;
#endif
}

int fc_gemm_rows_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_cuda_ctx_available(ctx) && ctx->kern_gemm_nt_f32 && ctx->kern_gemm_nt_bf16 &&
           ctx->kern_attn_prefill_qt;
}

/* The wide tile (64 x 128, 8 x 8 a thread) or the small one (64 x 64, 4 x 4): the same bits (fmaf over k in order),
 * so the pick may follow the shape. FC_GEMM_TILE=small / wide forces one (timing). */
static int fc_gemm_wide(int M, int N, int wtype, int w_stride)
{
    const char *f = getenv("FC_GEMM_TILE");
    if (f && f[0] == 's')
        return 0;
    (void)wtype;
    int fits = w_stride % 16 == 0;
    if (f && f[0] == 'w')
        return fits;
    return fits && ((N >= 6144 && M > 32) || (N >= 2048 && M > 160));   /* the faster one at the measured shapes */
}

/* Rows of a launch's last partial 64-row tile that take the tail tile instead (FC_GEMM_TAIL: 0 = never, default
 * FC_GEMM_TAIL_ROWS; timing): a tail this short costs less in 16-row tiles than in one 64-row tile. */
#define FC_GEMM_TAIL_ROWS 32
static int fc_gemm_tail_rows(void)
{
    const char *v = getenv("FC_GEMM_TAIL");
    int rows = v && v[0] ? atoi(v) : FC_GEMM_TAIL_ROWS;
    return rows < 0 ? 0 : rows > 63 ? 63 : rows;
}

/* One launch of kernel f over rows [m0, m0 + M) of A and C (the same W): tile bm x bn, `threads` a block. */
static CUresult fc_gemm_launch(fc_cuda_ctx *ctx, CUfunction f, fc_buffer *A, fc_buffer *W, fc_buffer *C, int m0,
                               int M, int N, int K, int w_stride, int bm, int bn, int threads)
{
    CUdeviceptr a = A->dptr + (CUdeviceptr)m0 * (CUdeviceptr)K * 4, c = C->dptr + (CUdeviceptr)m0 * (CUdeviceptr)N * 4;
    unsigned gx = (unsigned)((N + bn - 1) / bn), gy = (unsigned)((M + bm - 1) / bm);
    void *args[] = { &a, &W->dptr, &c, &M, &N, &K, &w_stride };
    return fcw_cuLaunchKernel(f, gx, gy, 1, (unsigned)threads, 1, 1, 0, ctx->stream, args, NULL);
}

int fc_gemm_nt_ctx(fc_cuda_ctx *ctx, fc_buffer *A, fc_buffer *W, fc_buffer *C, int M, int N, int K, int w_stride,
                   int wtype)
{
    size_t esize = wtype == 1 ? 2 : 4;
    if (!fc_cuda_ctx_available(ctx) || (wtype != 0 && wtype != 1) || !A || !W || !C || M <= 0 || N <= 0 || K <= 0 ||
        K % 16 || N % 4 || w_stride % 8 || (size_t)w_stride < (size_t)K * esize || (A->dptr & 15) || (C->dptr & 15) ||
        (W->dptr & 7) || A->size < (size_t)M * K * 4 || C->size < (size_t)M * N * 4 ||
        W->size < (size_t)(N - 1) * (size_t)w_stride + (size_t)K * esize)
        return -1;
    CUfunction ft = wtype == 1 ? ctx->kern_gemm_nt_bf16_t : ctx->kern_gemm_nt_f32_t;
    int tail = M % FC_GEMM_TILE, whole = M - tail;   /* the whole tiles, then the tail in 16-row tiles */
    if (!ft || tail > fc_gemm_tail_rows()) {
        tail = 0;
        whole = M;
    }
    int wide = whole > 0 && fc_gemm_wide(whole, N, wtype, w_stride) && !(W->dptr & 15);
    CUfunction fw = wtype == 1 ? ctx->kern_gemm_nt_bf16_w : ctx->kern_gemm_nt_f32_w;
    wide = wide && fw;
    CUfunction f = wide ? fw : (wtype == 1 ? ctx->kern_gemm_nt_bf16 : ctx->kern_gemm_nt_f32);
    if (!f)
        return -1;
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    CUresult err = CUDA_SUCCESS;
    if (whole > 0)
        err = fc_gemm_launch(ctx, f, A, W, C, 0, whole, N, K, w_stride, FC_GEMM_TILE, wide ? 128 : FC_GEMM_TILE,
                             wide ? 128 : FC_GEMM_NTHREADS);
    if (err == CUDA_SUCCESS && tail > 0)
        err = fc_gemm_launch(ctx, ft, A, W, C, whole, tail, N, K, w_stride, 16, 64, 64);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] gemm_nt launch failed: %d\n", err);
        return -1;
    }
    return 0;
}

/* Dynamic shared bytes of fc_attn_prefill_qt: q [32][128], k [16][132], v [16][128], p [16][32], m / l / corr [32],
 * scores [32][16]. */
static unsigned fc_attn_prefill_qt_shared_bytes(void)
{
    return (unsigned)((FC_QT_HEADS * FC_QT_DIM + FC_QT_KEYS * (FC_QT_DIM + 4) + FC_QT_KEYS * FC_QT_DIM +
                       FC_QT_KEYS * FC_QT_HEADS + 3 * FC_QT_HEADS + FC_QT_HEADS * FC_QT_KEYS) * sizeof(float));
}

int fc_attn_prefill_qt_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k_cache, fc_buffer *v_cache, fc_buffer *out,
                           int n_head, int n_head_kv, int head_dim, int kv_cap, int pos0, int n, float scale)
{
    int G = n_head_kv > 0 ? n_head / n_head_kv : 0;
    if (!fc_cuda_ctx_available(ctx) || !ctx->kern_attn_prefill_qt || !q || !k_cache || !v_cache || !out || n <= 0 ||
        pos0 < 0 || head_dim != FC_QT_DIM || G < 1 || G * n_head_kv != n_head || FC_QT_HEADS % G ||
        pos0 + n > kv_cap || q->size < (size_t)n * n_head * head_dim * 4 || out->size < q->size ||
        k_cache->size < (size_t)n_head_kv * kv_cap * head_dim * 4 || v_cache->size < k_cache->size)
        return -1;
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    int qt = FC_QT_HEADS / G;
    unsigned gx = (unsigned)((n + qt - 1) / qt);
    void *args[] = { &q->dptr, &k_cache->dptr, &v_cache->dptr, &out->dptr, &n, &G, &kv_cap, &pos0, &scale };
    CUresult err = fcw_cuLaunchKernel(ctx->kern_attn_prefill_qt, gx, (unsigned)n_head_kv, 1, FC_QT_DIM, 1, 1,
                                      fc_attn_prefill_qt_shared_bytes(), ctx->stream, args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] attn_prefill_qt launch failed: %d\n", err);
        return -1;
    }
    return 0;
}
