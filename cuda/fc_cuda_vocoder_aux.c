/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_vocoder_aux.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  launches for the vocoder table's remaining kernels
 * (cuda_kernels/vocoder_aux.cuh; fc_cuda_vocoder.h). Included by fc_cuda_vocoder.c.
 */

/* Elementwise checks shared by act / axpbz: n floats in each non-NULL buffer. */
static int fc_voc_ew_ok(fc_cuda_ctx *ctx, int n, fc_buffer *a, fc_buffer *b, fc_buffer *c)
{
    return fc_vocoder_available_ctx(ctx) && n > 0 && fc_voc_fits(a, (size_t)n) &&
           fc_voc_fits(b, (size_t)n) && fc_voc_fits(c, (size_t)n);
}

int fc_voc_act_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int n, int act, float param)
{
    if (!x || !y || act < FC_VA_NONE || act > FC_VA_CLAMP || !fc_voc_ew_ok(ctx, n, x, y, NULL))
        return fc_voc_refuse("voc_act");
    void *args[] = { &x->dptr, &y->dptr, &n, &act, &param };
    return fc_voc_launch(ctx, FC_VK_ACT, "voc_act", fc_voc_blocks((size_t)n, FC_VOC_EW_THREADS),
                         1, 1, FC_VOC_EW_THREADS, 0, args);
}

int fc_voc_axpbz_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *z, fc_buffer *y, int n,
                     float a, float b)
{
    if (!y || !fc_voc_ew_ok(ctx, n, x, y, z))
        return fc_voc_refuse("voc_axpbz");
    CUdeviceptr px = fc_voc_ptr(x), pz = fc_voc_ptr(z);
    void *args[] = { &px, &pz, &y->dptr, &n, &a, &b };
    return fc_voc_launch(ctx, FC_VK_AXPBZ, "voc_axpbz", fc_voc_blocks((size_t)n, FC_VOC_EW_THREADS),
                         1, 1, FC_VOC_EW_THREADS, 0, args);
}

int fc_layer_norm_cf_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, fc_buffer *gamma,
                         fc_buffer *beta, int B, int C, int T, float eps)
{
    size_t n = (size_t)B * C * T;
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || B <= 0 || B > 65535 || C <= 0 ||
        T <= 0 || !fc_voc_fits(x, n) || !fc_voc_fits(y, n) || !fc_voc_fits(gamma, (size_t)C) ||
        !fc_voc_fits(beta, (size_t)C))
        return fc_voc_refuse("layer_norm_cf");
    CUdeviceptr pg = fc_voc_ptr(gamma), pb = fc_voc_ptr(beta);
    void *args[] = { &x->dptr, &y->dptr, &pg, &pb, &C, &T, &eps };
    return fc_voc_launch(ctx, FC_VK_LN_CF, "layer_norm_cf",
                         fc_voc_blocks((size_t)T, FC_VOC_EW_THREADS), (unsigned)B, 1,
                         FC_VOC_EW_THREADS, 0, args);
}

int fc_instance_norm_gb_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int B, int C, int T,
                            fc_buffer *gamma, fc_buffer *beta, int ld, float eps)
{
    size_t n = (size_t)B * C * T, ng = (size_t)(B - 1) * ld + C;
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || B <= 0 || B > 65535 || C <= 0 ||
        T <= 0 || ld < C || !fc_voc_fits(x, n) || !fc_voc_fits(y, n) ||
        !fc_voc_fits(gamma, ng) || !fc_voc_fits(beta, ng))
        return fc_voc_refuse("instance_norm_gb");
    CUdeviceptr pg = fc_voc_ptr(gamma), pb = fc_voc_ptr(beta);
    void *args[] = { &x->dptr, &y->dptr, &C, &T, &pg, &pb, &ld, &eps };
    return fc_voc_launch(ctx, FC_VK_IN_GB, "instance_norm_gb", (unsigned)C, (unsigned)B, 1,
                         FC_VOC_IN_THREADS, 0, args);
}

int fc_voc_transpose_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int batch, int rows,
                         int cols)
{
    size_t n = (size_t)batch * rows * cols;
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || x == y || batch <= 0 || batch > 65535 ||
        rows <= 0 || cols <= 0 || !fc_voc_fits(x, n) || !fc_voc_fits(y, n) ||
        fc_voc_blocks((size_t)rows, FC_VOC_AUX_TILE) > 65535)
        return fc_voc_refuse("voc_transpose");
    void *args[] = { &x->dptr, &y->dptr, &rows, &cols };
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    CUresult err = fcw_cuLaunchKernel(ctx->kern_voc[FC_VK_TRANSPOSE],
                                      fc_voc_blocks((size_t)cols, FC_VOC_AUX_TILE),
                                      fc_voc_blocks((size_t)rows, FC_VOC_AUX_TILE), (unsigned)batch,
                                      FC_VOC_AUX_TILE, 8, 1, 0, ctx->stream, args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] voc_transpose launch failed: %d\n", err);
        return -1;
    }
    return 0;
}

int fc_voc_pad_reflect_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int rows, int T,
                           int left, int right)
{
    size_t no = (size_t)rows * (T + left + right);
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || x == y || rows <= 0 || T <= 0 ||
        left < 0 || right < 0 || left >= T || right >= T ||
        !fc_voc_fits(x, (size_t)rows * T) || !fc_voc_fits(y, no))
        return fc_voc_refuse("voc_pad_reflect");
    void *args[] = { &x->dptr, &y->dptr, &rows, &T, &left, &right };
    return fc_voc_launch(ctx, FC_VK_PAD_REFLECT, "voc_pad_reflect",
                         fc_voc_blocks(no, FC_VOC_EW_THREADS), 1, 1, FC_VOC_EW_THREADS, 0, args);
}

int fc_voc_upsample_nearest_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int rows, int T,
                                int factor)
{
    size_t no = (size_t)rows * T * (size_t)(factor > 0 ? factor : 0);
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || x == y || rows <= 0 || T <= 0 ||
        factor <= 0 || !fc_voc_fits(x, (size_t)rows * T) || !fc_voc_fits(y, no))
        return fc_voc_refuse("voc_upsample_nearest");
    void *args[] = { &x->dptr, &y->dptr, &rows, &T, &factor };
    return fc_voc_launch(ctx, FC_VK_UPSAMPLE, "voc_upsample_nearest",
                         fc_voc_blocks(no, FC_VOC_EW_THREADS), 1, 1, FC_VOC_EW_THREADS, 0, args);
}
