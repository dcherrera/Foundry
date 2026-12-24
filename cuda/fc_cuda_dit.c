/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_dit.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  launches for the diffusion-transformer / VAE kernels (fc_cuda_dit.h).
 * Included at the end of fc_cuda.c: it uses the context struct, fc_ctx_enter / fc_ctx_leave
 * and the driver function table there.
 */

#define FC_DIT_THREADS 256      /* elementwise launches */
#define FC_DIT_GA_ROWS 16       /* dit_elementwise.cuh FC_GA_ROWS */
#define FC_DIT_GN_THREADS 256   /* dit_group_norm.cuh FC_GN_THREADS */
#define FC_DIT_GN_CHUNK (FC_DIT_GN_THREADS * 16)   /* dit_group_norm.cuh FC_GN_CHUNK */

static void fc_dit_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_DIT_OPS
    const char *names[] = { "fc_modulate_nx", "fc_gated_add_nx", "fc_swiglu_nx",
                            "fc_upsample2x_nearest", "fc_q8_0_to_f32_rows", "fc_rope3_apply",
                            "fc_group_norm_partial", "fc_group_norm_stats",
                            "fc_group_norm_apply" };
    CUfunction *funcs[] = { &ctx->kern_dit_modulate, &ctx->kern_dit_gated_add,
                            &ctx->kern_dit_swiglu, &ctx->kern_dit_upsample,
                            &ctx->kern_dit_q8_f32, &ctx->kern_dit_rope3,
                            &ctx->kern_dit_gn_partial, &ctx->kern_dit_gn_stats,
                            &ctx->kern_dit_gn_apply };
    int n = (int)(sizeof(funcs) / sizeof(funcs[0]));
    if (fc_load_ptx_module(FC_PTX_DIT_OPS, &ctx->mod_dit, names, funcs, n) != 0) {
        fprintf(stderr, "[fc_cuda] DiT PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < n; i++)
            *funcs[i] = NULL;
    }
#else
    (void)ctx;
#endif
}

int fc_dit_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_cuda_ctx_available(ctx) && ctx->kern_dit_modulate && ctx->kern_dit_gated_add &&
           ctx->kern_dit_swiglu && ctx->kern_dit_upsample && ctx->kern_dit_q8_f32 &&
           ctx->kern_dit_rope3 && ctx->kern_dit_gn_partial && ctx->kern_dit_gn_stats &&
           ctx->kern_dit_gn_apply;
}

/* One launch on ctx's stream; 0 when it went in. */
static int fc_dit_launch(fc_cuda_ctx *ctx, CUfunction f, const char *what, unsigned gx,
                         unsigned gy, unsigned block, void **args)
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

static int fc_dit_refuse(const char *what)
{
    fprintf(stderr, "[fc_cuda] %s: kernels unavailable or bad arguments\n", what);
    return -1;
}

static unsigned fc_dit_blocks(size_t total)
{
    return (unsigned)((total + FC_DIT_THREADS - 1) / FC_DIT_THREADS);
}

/* Does buf hold a [rows][cols] view with leading dimension ld (floats)? */
static int fc_dit_fits(const fc_buffer *buf, int rows, int cols, int ld)
{
    return buf && ld >= cols && buf->size >= ((size_t)(rows - 1) * ld + cols) * sizeof(float);
}

static int fc_dit_rows_ok(int rows, int cols)
{
    return rows > 0 && cols > 0 && (size_t)rows * cols / FC_DIT_THREADS < 0x7FFFFFFFull;
}

int fc_modulate_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *scale, fc_buffer *shift,
                       fc_buffer *y, int rows, int cols, int ld_x, int ld_y)
{
    if (!fc_dit_available_ctx(ctx) || !fc_dit_rows_ok(rows, cols) ||
        !fc_dit_fits(x, rows, cols, ld_x) || !fc_dit_fits(y, rows, cols, ld_y) ||
        !fc_dit_fits(scale, 1, cols, cols) || (shift && !fc_dit_fits(shift, 1, cols, cols)))
        return fc_dit_refuse("modulate_nx");
    CUdeviceptr sh = shift ? shift->dptr : 0;
    void *args[] = { &x->dptr, &scale->dptr, &sh, &y->dptr, &rows, &cols, &ld_x, &ld_y };
    return fc_dit_launch(ctx, ctx->kern_dit_modulate, "modulate_nx",
                         fc_dit_blocks((size_t)rows * cols), 1, FC_DIT_THREADS, args);
}

int fc_gated_add_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *gate, fc_buffer *y,
                        int rows, int cols, int ld_x, int ld_y, int use_tanh)
{
    if (!fc_dit_available_ctx(ctx) || !fc_dit_rows_ok(rows, cols) ||
        !fc_dit_fits(x, rows, cols, ld_x) || !fc_dit_fits(y, rows, cols, ld_y) ||
        !fc_dit_fits(gate, 1, cols, cols))
        return fc_dit_refuse("gated_add_nx");
    void *args[] = { &x->dptr, &gate->dptr, &y->dptr, &rows, &cols, &ld_x, &ld_y, &use_tanh };
    unsigned gx = (unsigned)((cols + FC_DIT_THREADS - 1) / FC_DIT_THREADS);
    unsigned gy = (unsigned)((rows + FC_DIT_GA_ROWS - 1) / FC_DIT_GA_ROWS);
    return fc_dit_launch(ctx, ctx->kern_dit_gated_add, "gated_add_nx", gx, gy, FC_DIT_THREADS,
                         args);
}

int fc_swiglu_nx_ctx(fc_cuda_ctx *ctx, fc_buffer *a, fc_buffer *b, fc_buffer *out, int rows,
                     int cols, int ld_ab, int ld_out)
{
    if (!fc_dit_available_ctx(ctx) || !fc_dit_rows_ok(rows, cols) ||
        !fc_dit_fits(a, rows, cols, ld_ab) || !fc_dit_fits(b, rows, cols, ld_ab) ||
        !fc_dit_fits(out, rows, cols, ld_out))
        return fc_dit_refuse("swiglu_nx");
    void *args[] = { &a->dptr, &b->dptr, &out->dptr, &rows, &cols, &ld_ab, &ld_out };
    return fc_dit_launch(ctx, ctx->kern_dit_swiglu, "swiglu_nx",
                         fc_dit_blocks((size_t)rows * cols), 1, FC_DIT_THREADS, args);
}

int fc_rope3_apply_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *cos_t, fc_buffer *sin_t,
                       int rows, int n_heads, int head_dim, int ld_x, int interleaved)
{
    int half = head_dim / 2;
    if (!fc_dit_available_ctx(ctx) || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) ||
        !fc_dit_rows_ok(rows, n_heads * half) || !fc_dit_fits(x, rows, n_heads * head_dim, ld_x) ||
        !fc_dit_fits(cos_t, rows, half, half) || !fc_dit_fits(sin_t, rows, half, half))
        return fc_dit_refuse("rope3_apply");
    void *args[] = { &x->dptr, &cos_t->dptr, &sin_t->dptr, &rows, &n_heads, &head_dim, &ld_x,
                     &interleaved };
    return fc_dit_launch(ctx, ctx->kern_dit_rope3, "rope3_apply",
                         fc_dit_blocks((size_t)rows * n_heads * half), 1, FC_DIT_THREADS, args);
}

static int fc_dit_gn_chunks(int C, int HW, int G)
{
    long n_g = (long)(C / G) * HW;
    return (int)((n_g + FC_DIT_GN_CHUNK - 1) / FC_DIT_GN_CHUNK);
}

size_t fc_group_norm_scratch_bytes(int C, int HW, int G)
{
    if (C <= 0 || HW <= 0 || G <= 0 || C % G)
        return 0;
    return ((size_t)G * fc_dit_gn_chunks(C, HW, G) + 2 * (size_t)G) * sizeof(float);
}

int fc_group_norm_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *gamma, fc_buffer *beta,
                      fc_buffer *y, int C, int HW, int G, float eps, int silu,
                      fc_buffer *scratch)
{
    size_t need = fc_group_norm_scratch_bytes(C, HW, G);
    /* n_g must stay exact as a float divisor (< 2^24) and index as an int */
    if (!fc_dit_available_ctx(ctx) || need == 0 || (long)(C / G) * HW >= (1L << 24) ||
        !fc_dit_fits(x, C, HW, HW) || !fc_dit_fits(y, C, HW, HW) ||
        !fc_dit_fits(gamma, 1, C, C) || !fc_dit_fits(beta, 1, C, C) || !scratch ||
        scratch->size < need)
        return fc_dit_refuse("group_norm");
    int n_g = (C / G) * HW, n_chunks = fc_dit_gn_chunks(C, HW, G);
    CUdeviceptr part = scratch->dptr;
    CUdeviceptr stats = scratch->dptr + (size_t)G * n_chunks * sizeof(float);
    CUdeviceptr none = 0;
    int pass0 = 0, pass1 = 1;
    void *a_sum[] = { &x->dptr, &part, &none, &n_g, &n_chunks };
    void *a_mean[] = { &part, &stats, &n_chunks, &n_g, &eps, &pass0 };
    void *a_var[] = { &x->dptr, &part, &stats, &n_g, &n_chunks };
    void *a_inv[] = { &part, &stats, &n_chunks, &n_g, &eps, &pass1 };
    void *a_apply[] = { &x->dptr, &stats, &gamma->dptr, &beta->dptr, &y->dptr, &C, &HW, &G,
                        &silu };
    if (fc_dit_launch(ctx, ctx->kern_dit_gn_partial, "group_norm sum", (unsigned)n_chunks,
                      (unsigned)G, FC_DIT_GN_THREADS, a_sum) ||
        fc_dit_launch(ctx, ctx->kern_dit_gn_stats, "group_norm mean", (unsigned)G, 1,
                      FC_DIT_GN_THREADS, a_mean) ||
        fc_dit_launch(ctx, ctx->kern_dit_gn_partial, "group_norm var", (unsigned)n_chunks,
                      (unsigned)G, FC_DIT_GN_THREADS, a_var) ||
        fc_dit_launch(ctx, ctx->kern_dit_gn_stats, "group_norm inv", (unsigned)G, 1,
                      FC_DIT_GN_THREADS, a_inv))
        return -1;
    return fc_dit_launch(ctx, ctx->kern_dit_gn_apply, "group_norm apply",
                         fc_dit_blocks((size_t)C * HW), 1, FC_DIT_THREADS, a_apply);
}

int fc_upsample2x_nearest_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int C, int H,
                              int W)
{
    if (!fc_dit_available_ctx(ctx) || C <= 0 || !fc_dit_rows_ok(H, W) ||
        !fc_dit_rows_ok(C, 4 * H * W) || !fc_dit_fits(x, C, H * W, H * W) ||
        !fc_dit_fits(y, C, 4 * H * W, 4 * H * W))
        return fc_dit_refuse("upsample2x_nearest");
    void *args[] = { &x->dptr, &y->dptr, &C, &H, &W };
    return fc_dit_launch(ctx, ctx->kern_dit_upsample, "upsample2x_nearest",
                         fc_dit_blocks((size_t)C * 4 * H * W), 1, FC_DIT_THREADS, args);
}

int fc_q8_0_to_f32_rows_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *out, int rows,
                            int cols)
{
    if (!fc_dit_available_ctx(ctx) || cols % 32 || !fc_dit_rows_ok(rows, cols) || !w ||
        w->size < (size_t)rows * (cols / 32) * 34 || !fc_dit_fits(out, rows, cols, cols))
        return fc_dit_refuse("q8_0_to_f32_rows");
    void *args[] = { &w->dptr, &out->dptr, &rows, &cols };
    return fc_dit_launch(ctx, ctx->kern_dit_q8_f32, "q8_0_to_f32_rows",
                         fc_dit_blocks((size_t)rows * cols), 1, FC_DIT_THREADS, args);
}
