/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_rows.c
 * @brief  Launches for the warp-per-row dense matvecs (fc_cuda_rows.h), one row of x or two. Included at the end of fc_cuda.c:
 *         it uses the context struct, fc_ctx_enter / fc_ctx_leave and the driver function table there.
 *
 * @status complete
 * @issues None
 * @todo   None
 */

#define FC_ROWS_THREADS 256
#define FC_ROWS_PER_BLOCK (FC_ROWS_THREADS / 32)

static void fc_rows_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_MATVEC_ROWS
    const char *names[] = { "fc_matvec_f32_wr", "fc_matvec_f16_wr", "fc_matvec_bf16_wr",
                            "fc_matvec_f32_wt", "fc_matvec_f32_wt_nx2", "fc_matvec_f32_wt_nx", "fc_matvec_f32_wt_nx8",
                            "fc_matvec_f16_wt", "fc_matvec_f16_wt_nx2", "fc_matvec_f16_wt_nx", "fc_matvec_f16_wt_nx8",
                            "fc_matvec_bf16_wt", "fc_matvec_bf16_wt_nx2", "fc_matvec_bf16_wt_nx",
                            "fc_matvec_bf16_wt_nx8" };
    CUfunction *funcs[15] = { &ctx->kern_matvec_f32_wr, &ctx->kern_matvec_f16_wr, &ctx->kern_matvec_bf16_wr };
    for (int t = 0; t < 3; t++)
        for (int k = 0; k < 4; k++)
            funcs[3 + t * 4 + k] = &ctx->kern_matvec_wt[t][k];
    int n = (int)(sizeof(funcs) / sizeof(funcs[0]));
    const char *off = getenv("FC_MATVEC_TREE");
    ctx->wt_off = off && off[0] == '0';
    if (fc_load_ptx_module(FC_PTX_MATVEC_ROWS, &ctx->mod_rows, names, funcs, n) != 0) {
        fprintf(stderr, "[fc_cuda] matvec_rows PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < n; i++)
            *funcs[i] = NULL;
    }
    /* the two-row kernels: optional, so a header without them keeps the one-row ones */
    const char *two[] = { "fc_matvec_f32_wr2", "fc_matvec_f16_wr2", "fc_matvec_bf16_wr2" };
    CUfunction *two_f[] = { &ctx->kern_matvec_f32_wr2, &ctx->kern_matvec_f16_wr2, &ctx->kern_matvec_bf16_wr2 };
    for (int i = 0; i < 3; i++)
        if (!ctx->mod_rows || p_cuModuleGetFunction(two_f[i], ctx->mod_rows, two[i]) != CUDA_SUCCESS)
            *two_f[i] = NULL;
#else
    (void)ctx;
#endif
}

int fc_matvec_rows_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_cuda_ctx_available(ctx) && ctx->kern_matvec_f32_wr && ctx->kern_matvec_f16_wr &&
           ctx->kern_matvec_bf16_wr;
}

/* nx rows of x ([nx][cols]) into out ([nx][rows]). */
static int fc_rows_launch(fc_cuda_ctx *ctx, CUfunction f, const char *what, fc_buffer *w, fc_buffer *x,
                          fc_buffer *out, int rows, int cols, int row_stride, int esize, int nx)
{
    const size_t row_bytes = (size_t)cols * (size_t)esize;
    if (!fc_cuda_ctx_available(ctx) || !f || !w || !x || !out || rows <= 0 || cols <= 0 || row_bytes % 16 ||
        row_stride % 16 || (size_t)row_stride < row_bytes || (w->dptr & 15) || (x->dptr & 15) ||
        w->size < (size_t)(rows - 1) * (size_t)row_stride + row_bytes || x->size < (size_t)nx * (size_t)cols * 4 ||
        out->size < (size_t)nx * (size_t)rows * 4)
        return -1;
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    unsigned blocks = (unsigned)((rows + FC_ROWS_PER_BLOCK - 1) / FC_ROWS_PER_BLOCK);
    void *args[] = { &w->dptr, &x->dptr, &out->dptr, &rows, &cols, &row_stride };
    CUresult err = fcw_cuLaunchKernel(f, blocks, 1, 1, FC_ROWS_THREADS, 1, 1, 0, ctx->stream, args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] %s launch failed: %d\n", what, err);
        return -1;
    }
    return 0;
}

int fc_matvec_f32_wr_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                         int row_stride)
{
    return fc_rows_launch(ctx, ctx ? ctx->kern_matvec_f32_wr : NULL, "matvec_f32_wr", w, x, out, rows, cols,
                          row_stride, 4, 1);
}

int fc_matvec_f16_wr_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                         int row_stride)
{
    return fc_rows_launch(ctx, ctx ? ctx->kern_matvec_f16_wr : NULL, "matvec_f16_wr", w, x, out, rows, cols,
                          row_stride, 2, 1);
}

int fc_matvec_bf16_wr_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                          int row_stride)
{
    return fc_rows_launch(ctx, ctx ? ctx->kern_matvec_bf16_wr : NULL, "matvec_bf16_wr", w, x, out, rows, cols,
                          row_stride, 2, 1);
}

int fc_matvec_rows2_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_matvec_rows_available_ctx(ctx) && ctx->kern_matvec_f32_wr2 && ctx->kern_matvec_f16_wr2 &&
           ctx->kern_matvec_bf16_wr2;
}

int fc_matvec_f32_wr2_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                          int row_stride)
{
    return fc_rows_launch(ctx, ctx ? ctx->kern_matvec_f32_wr2 : NULL, "matvec_f32_wr2", w, x, out, rows, cols,
                          row_stride, 4, 2);
}

int fc_matvec_f16_wr2_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                          int row_stride)
{
    return fc_rows_launch(ctx, ctx ? ctx->kern_matvec_f16_wr2 : NULL, "matvec_f16_wr2", w, x, out, rows, cols,
                          row_stride, 2, 2);
}

int fc_matvec_bf16_wr2_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows, int cols,
                           int row_stride)
{
    return fc_rows_launch(ctx, ctx ? ctx->kern_matvec_bf16_wr2 : NULL, "matvec_bf16_wr2", w, x, out, rows, cols,
                          row_stride, 2, 2);
}

int fc_matvec_tree_available_ctx(fc_cuda_ctx *ctx)
{
    if (!fc_cuda_ctx_available(ctx))
        return 0;
    for (int t = 0; t < 3; t++)
        for (int k = 0; k < 4; k++)
            if (!ctx->kern_matvec_wt[t][k])
                return 0;
    return 1;
}

void fc_matvec_tree_set_ctx(fc_cuda_ctx *ctx, int on)
{
    if (ctx)
        ctx->wt_off = !on;
}

/* The tree kernel for `type` (0 f32, 1 f16, 2 bf16) over n columns of x: queued and 0, or -1 with nothing queued
 * (off, absent, or a shape it does not take: cols not a multiple of 256, a row stride or buffer not 16-byte
 * aligned, short buffers); the caller then launches the block-per-row kernel. */
static int fc_wt_launch(fc_cuda_ctx *ctx, int type, fc_buffer *w, fc_buffer *x, fc_buffer *out, int rows,
                        int cols, int row_stride, int n)
{
    const size_t esize = type == 0 ? 4 : 2, row_bytes = (size_t)cols * esize;
    if (!fc_cuda_ctx_available(ctx) || ctx->wt_off || type < 0 || type > 2 || !w || !x || !out || rows <= 0 ||
        cols <= 0 || n <= 0 || cols % 256 || row_stride % 16 || (size_t)row_stride < row_bytes || (w->dptr & 15) ||
        (x->dptr & 15) || w->size < (size_t)(rows - 1) * (size_t)row_stride + row_bytes ||
        x->size < (size_t)n * (size_t)cols * 4 || out->size < (size_t)n * (size_t)rows * 4)
        return -1;
    int k = n == 1 ? 0 : n == 2 ? 1 : n <= 4 ? 2 : 3, tile = k == 0 ? 1 : k == 1 ? 2 : k == 2 ? 4 : 8;
    CUfunction f = ctx->kern_matvec_wt[type][k];
    if (!f || fc_ctx_enter(ctx) != 0)
        return -1;
    unsigned blocks = (unsigned)((rows + FC_ROWS_PER_BLOCK - 1) / FC_ROWS_PER_BLOCK);
    unsigned grid_y = (unsigned)((n + tile - 1) / tile);
    void *args[] = { &w->dptr, &x->dptr, &out->dptr, &rows, &cols, &row_stride, &n };
    CUresult err = fcw_cuLaunchKernel(f, blocks, grid_y, 1, FC_ROWS_THREADS, 1, 1, 0, ctx->stream, args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] matvec tree launch failed: %d\n", err);
        return -1;
    }
    return 0;
}
