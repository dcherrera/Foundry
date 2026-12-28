/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_rife.c
 * @brief  Launches for the frame-interpolation kernels (fc_cuda_rife.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
/*
 * fc_cuda_rife.c — launches for the frame-interpolation kernels (fc_cuda_rife.h). Included at
 * the end of fc_cuda.c: it uses the context struct, fc_ctx_enter / fc_ctx_leave and the driver
 * function table there.
 */

#define FC_RIFE_THREADS 256

static void fc_rife_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_RIFE_OPS
    const char *names[] = { "fc_resize_bilinear", "fc_warp_bilinear_border", "fc_bias_leaky_chw",
                            "fc_resconv_leaky", "fc_col2im_4x4s2", "fc_pixel_shuffle2",
                            "fc_sigmoid_blend", "fc_fill_f32", "fc_rgb8_to_chw", "fc_chw_to_rgb8" };
    CUfunction *funcs[] = { &ctx->kern_rife_resize, &ctx->kern_rife_warp,
                            &ctx->kern_rife_bias_leaky, &ctx->kern_rife_resconv,
                            &ctx->kern_rife_col2im, &ctx->kern_rife_shuffle,
                            &ctx->kern_rife_blend, &ctx->kern_rife_fill,
                            &ctx->kern_rife_from_rgb8, &ctx->kern_rife_to_rgb8 };
    int n = (int)(sizeof(funcs) / sizeof(funcs[0]));
    if (fc_load_ptx_module(FC_PTX_RIFE_OPS, &ctx->mod_rife, names, funcs, n) != 0) {
        fprintf(stderr, "[fc_cuda] RIFE PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < n; i++)
            *funcs[i] = NULL;
    }
#else
    (void)ctx;
#endif
}

int fc_rife_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_cuda_ctx_available(ctx) && ctx->kern_rife_resize && ctx->kern_rife_warp &&
           ctx->kern_rife_bias_leaky && ctx->kern_rife_resconv && ctx->kern_rife_col2im &&
           ctx->kern_rife_shuffle && ctx->kern_rife_blend && ctx->kern_rife_fill &&
           ctx->kern_rife_from_rgb8 && ctx->kern_rife_to_rgb8;
}

/* One launch of total threads on ctx's stream; 0 when it went in. */
static int fc_rife_launch(fc_cuda_ctx *ctx, CUfunction f, const char *what, size_t total,
                          void **args)
{
    unsigned blocks = (unsigned)((total + FC_RIFE_THREADS - 1) / FC_RIFE_THREADS);
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    CUresult err = fcw_cuLaunchKernel(f, blocks, 1, 1, FC_RIFE_THREADS, 1, 1, 0, ctx->stream,
                                      args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] %s launch failed: %d\n", what, err);
        return -1;
    }
    return 0;
}

static int fc_rife_refuse(const char *what)
{
    fprintf(stderr, "[fc_cuda] %s: kernels unavailable or bad arguments\n", what);
    return -1;
}

/* Positive sizes whose product (floats) fits a one-dimensional grid of FC_RIFE_THREADS blocks. */
static int fc_rife_dims_ok(int a, int b, int c)
{
    return a > 0 && b > 0 && c > 0 &&
           (size_t)a * b * c / FC_RIFE_THREADS < 0x7FFFFFFFull;
}

/* Does buf hold n floats? (NULL is fine when optional.) */
static int fc_rife_holds(const fc_buffer *buf, size_t n, int optional)
{
    return buf ? buf->size >= n * sizeof(float) : optional;
}

int fc_resize_bilinear_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int C, int h_in,
                           int w_in, int h_out, int w_out, float mul)
{
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(C, h_in, w_in) ||
        !fc_rife_dims_ok(C, h_out, w_out) || !fc_rife_holds(x, (size_t)C * h_in * w_in, 0) ||
        !fc_rife_holds(y, (size_t)C * h_out * w_out, 0) || x->dptr == y->dptr)
        return fc_rife_refuse("resize_bilinear");
    void *args[] = { &x->dptr, &y->dptr, &C, &h_in, &w_in, &h_out, &w_out, &mul };
    return fc_rife_launch(ctx, ctx->kern_rife_resize, "resize_bilinear",
                          (size_t)C * h_out * w_out, args);
}

int fc_warp_bilinear_border_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *flow, fc_buffer *y,
                                int C, int H, int W)
{
    size_t plane = (size_t)H * W;
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(C, H, W) ||
        !fc_rife_holds(x, C * plane, 0) || !fc_rife_holds(flow, 2 * plane, 0) ||
        !fc_rife_holds(y, C * plane, 0) || y->dptr == x->dptr || y->dptr == flow->dptr)
        return fc_rife_refuse("warp_bilinear_border");
    void *args[] = { &x->dptr, &flow->dptr, &y->dptr, &C, &H, &W };
    return fc_rife_launch(ctx, ctx->kern_rife_warp, "warp_bilinear_border", plane, args);
}

int fc_bias_leaky_chw_ctx(fc_cuda_ctx *ctx, fc_buffer *y, fc_buffer *bias, int C, int hw,
                          int leaky)
{
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(C, hw, 1) ||
        !fc_rife_holds(y, (size_t)C * hw, 0) || !fc_rife_holds(bias, (size_t)C, 1))
        return fc_rife_refuse("bias_leaky_chw");
    CUdeviceptr b = bias ? bias->dptr : 0;
    void *args[] = { &y->dptr, &b, &C, &hw, &leaky };
    return fc_rife_launch(ctx, ctx->kern_rife_bias_leaky, "bias_leaky_chw", (size_t)C * hw, args);
}

int fc_resconv_leaky_ctx(fc_cuda_ctx *ctx, fc_buffer *conv, fc_buffer *x, fc_buffer *beta,
                         fc_buffer *y, int C, int hw)
{
    size_t n = (size_t)C * hw;
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(C, hw, 1) || !fc_rife_holds(conv, n, 0) ||
        !fc_rife_holds(x, n, 0) || !fc_rife_holds(beta, (size_t)C, 0) || !fc_rife_holds(y, n, 0))
        return fc_rife_refuse("resconv_leaky");
    void *args[] = { &conv->dptr, &x->dptr, &beta->dptr, &y->dptr, &C, &hw };
    return fc_rife_launch(ctx, ctx->kern_rife_resconv, "resconv_leaky", n, args);
}

int fc_col2im_4x4s2_ctx(fc_cuda_ctx *ctx, fc_buffer *cols, fc_buffer *bias, fc_buffer *y, int C,
                        int H, int W)
{
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(C * 16, H, W) ||
        !fc_rife_holds(cols, (size_t)C * 16 * H * W, 0) || !fc_rife_holds(bias, (size_t)C, 1) ||
        !fc_rife_holds(y, (size_t)C * 4 * H * W, 0) || y->dptr == cols->dptr)
        return fc_rife_refuse("col2im_4x4s2");
    CUdeviceptr b = bias ? bias->dptr : 0;
    void *args[] = { &cols->dptr, &b, &y->dptr, &C, &H, &W };
    return fc_rife_launch(ctx, ctx->kern_rife_col2im, "col2im_4x4s2", (size_t)C * 4 * H * W, args);
}

int fc_pixel_shuffle2_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int C, int H, int W)
{
    size_t n = (size_t)C * 4 * H * W;
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(C * 4, H, W) || !fc_rife_holds(x, n, 0) ||
        !fc_rife_holds(y, n, 0) || x->dptr == y->dptr)
        return fc_rife_refuse("pixel_shuffle2");
    void *args[] = { &x->dptr, &y->dptr, &C, &H, &W };
    return fc_rife_launch(ctx, ctx->kern_rife_shuffle, "pixel_shuffle2", n, args);
}

int fc_sigmoid_blend_ctx(fc_cuda_ctx *ctx, fc_buffer *a, fc_buffer *b, fc_buffer *mask,
                         fc_buffer *out, int C, int hw)
{
    size_t n = (size_t)C * hw;
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(C, hw, 1) || !fc_rife_holds(a, n, 0) ||
        !fc_rife_holds(b, n, 0) || !fc_rife_holds(mask, (size_t)hw, 0) || !fc_rife_holds(out, n, 0))
        return fc_rife_refuse("sigmoid_blend");
    void *args[] = { &a->dptr, &b->dptr, &mask->dptr, &out->dptr, &C, &hw };
    return fc_rife_launch(ctx, ctx->kern_rife_blend, "sigmoid_blend", (size_t)hw, args);
}

int fc_fill_f32_ctx(fc_cuda_ctx *ctx, fc_buffer *y, float v, int n)
{
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(n, 1, 1) || !fc_rife_holds(y, (size_t)n, 0))
        return fc_rife_refuse("fill_f32");
    void *args[] = { &y->dptr, &v, &n };
    return fc_rife_launch(ctx, ctx->kern_rife_fill, "fill_f32", (size_t)n, args);
}

int fc_rgb8_to_chw_ctx(fc_cuda_ctx *ctx, fc_buffer *rgb, fc_buffer *x, int hw)
{
    size_t n = (size_t)3 * hw;
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(3, hw, 1) || !rgb || rgb->size < n ||
        !fc_rife_holds(x, n, 0))
        return fc_rife_refuse("rgb8_to_chw");
    void *args[] = { &rgb->dptr, &x->dptr, &hw };
    return fc_rife_launch(ctx, ctx->kern_rife_from_rgb8, "rgb8_to_chw", n, args);
}

int fc_chw_to_rgb8_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *rgb, int hw)
{
    size_t n = (size_t)3 * hw;
    if (!fc_rife_available_ctx(ctx) || !fc_rife_dims_ok(3, hw, 1) || !fc_rife_holds(x, n, 0) || !rgb ||
        rgb->size < n)
        return fc_rife_refuse("chw_to_rgb8");
    void *args[] = { &x->dptr, &rgb->dptr, &hw };
    return fc_rife_launch(ctx, ctx->kern_rife_to_rgb8, "chw_to_rgb8", n, args);
}
