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
                            "fc_gemm_nt_bf16_w" };
    CUfunction *funcs[] = { &ctx->kern_gemm_nt_f32, &ctx->kern_gemm_nt_bf16, &ctx->kern_attn_prefill_qt,
                            &ctx->kern_gemm_nt_f32_w, &ctx->kern_gemm_nt_bf16_w };
    int n = (int)(sizeof(funcs) / sizeof(funcs[0]));
    if (fc_load_ptx_module(FC_PTX_GEMM_ROWS, &ctx->mod_gemm, names, funcs, n) != 0) {
        fprintf(stderr, "[fc_cuda] gemm_rows PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < n; i++)
            *funcs[i] = NULL;
    }
    /* The big tile: an older header's module has none (the other tiles stay). */
    if (ctx->mod_gemm && (p_cuModuleGetFunction(&ctx->kern_gemm_nt_f32_b, ctx->mod_gemm, "fc_gemm_nt_f32_b") !=
                              CUDA_SUCCESS ||
                          p_cuModuleGetFunction(&ctx->kern_gemm_nt_bf16_b, ctx->mod_gemm, "fc_gemm_nt_bf16_b") !=
                              CUDA_SUCCESS))
        ctx->kern_gemm_nt_f32_b = ctx->kern_gemm_nt_bf16_b = NULL;
    /* Eight-byte shared banks for the GEMM kernels (their float4 shared reads; the same bits): FC_GEMM_BANKS=4
     * keeps the driver default. */
    const char *banks = getenv("FC_GEMM_BANKS");
    CUfunction gemms[] = { ctx->kern_gemm_nt_f32, ctx->kern_gemm_nt_bf16, ctx->kern_gemm_nt_f32_w,
                           ctx->kern_gemm_nt_bf16_w, ctx->kern_gemm_nt_f32_b, ctx->kern_gemm_nt_bf16_b };
    for (size_t i = 0; p_cuFuncSetSharedMemConfig && !(banks && banks[0] == '4') && i < sizeof gemms / sizeof gemms[0];
         i++)
        if (gemms[i])
            p_cuFuncSetSharedMemConfig(gemms[i], 2);
#else
    (void)ctx;
#endif
}

int fc_gemm_rows_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_cuda_ctx_available(ctx) && ctx->kern_gemm_nt_f32 && ctx->kern_gemm_nt_bf16 &&
           ctx->kern_attn_prefill_qt;
}

/* The big tile (128 x 128), the wide one (64 x 128, 8 x 8 a thread) or the small one (64 x 64, 4 x 4): 2, 1 or 0,
 * the same bits (fmaf over k in order), so the pick may follow the shape. FC_GEMM_TILE=small / wide / big forces
 * one (timing). */
static int fc_gemm_wide(int M, int N, int wtype, int w_stride)
{
    const char *f = getenv("FC_GEMM_TILE");
    if (f && f[0] == 's')
        return 0;
    (void)wtype;
    int fits = w_stride % 16 == 0;
    if (f && (f[0] == 'w' || f[0] == 'b'))
        return fits ? (f[0] == 'b' ? 2 : 1) : 0;
    /* The fastest at the measured decoder shapes (test-gemm-rows, one K80 die, 8-byte banks): the big tile for the
     * 6144-wide gate / up past 64 rows, the 2048-wide q / o / down past 160, everything at 384+; the wide one for the
     * 6144-wide rows at 33-64 (the LM head's batches); else the small one. */
    if (fits && (M >= 384 || (N >= 6144 && M > 64) || (N >= 2048 && M > 160)))
        return 2;
    return fits && N >= 6144 && M > 32;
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
    int wide = W->dptr & 15 ? 0 : fc_gemm_wide(M, N, wtype, w_stride);
    CUfunction fb = wtype == 1 ? ctx->kern_gemm_nt_bf16_b : ctx->kern_gemm_nt_f32_b;
    CUfunction fw = wtype == 1 ? ctx->kern_gemm_nt_bf16_w : ctx->kern_gemm_nt_f32_w;
    if (wide == 2 && !fb)
        wide = 1;
    if (wide == 1 && !fw)
        wide = 0;
    CUfunction f = wide == 2 ? fb : wide ? fw : (wtype == 1 ? ctx->kern_gemm_nt_bf16 : ctx->kern_gemm_nt_f32);
    if (!f)
        return -1;
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    int bm = wide == 2 ? 128 : FC_GEMM_TILE, bn = wide ? 128 : FC_GEMM_TILE;
    int threads = wide == 2 ? 256 : wide ? 128 : FC_GEMM_NTHREADS;
    unsigned gx = (unsigned)((N + bn - 1) / bn), gy = (unsigned)((M + bm - 1) / bm);
    void *args[] = { &A->dptr, &W->dptr, &C->dptr, &M, &N, &K, &w_stride };
    CUresult err = fcw_cuLaunchKernel(f, gx, gy, 1, (unsigned)threads, 1, 1, 0, ctx->stream, args, NULL);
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
