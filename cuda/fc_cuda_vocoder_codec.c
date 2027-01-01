/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_vocoder_codec.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  launches for a codec transformer / speaker encoder's kernels (cuda_kernels/vocoder_codec.cuh;
 * fc_cuda_vocoder.h): RMSNorm, NEOX RoPE, row gather, channel affine, attention with a bias.
 * Included by fc_cuda_vocoder.c.
 */

#define FC_VOC_CODEC_THREADS 128   /* vocoder_codec.cuh FC_VCD_THREADS */
#define FC_VOC_CODEC_MAX_TK 2048   /* FC_VCD_MAX_TK */

int fc_voc_rms_norm_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, fc_buffer *w, int rows, int dim,
                        float eps)
{
    size_t n = (size_t)rows * (size_t)(dim > 0 ? dim : 0);
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || rows <= 0 || dim <= 0 || !fc_voc_fits(x, n) ||
        !fc_voc_fits(y, n) || !fc_voc_fits(w, (size_t)dim))
        return fc_voc_refuse("voc_rms_norm");
    CUdeviceptr pw = fc_voc_ptr(w);
    void *args[] = { &x->dptr, &y->dptr, &pw, &dim, &eps };
    return fc_voc_launch(ctx, FC_VK_RMS_NORM, "voc_rms_norm", (unsigned)rows, 1, 1, FC_VOC_CODEC_THREADS, 0,
                         args);
}

int fc_voc_rope_neox_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *inv_freq, int rows, int heads, int dim,
                         int pos0)
{
    size_t n = (size_t)rows * (size_t)(heads > 0 ? heads : 0) * (size_t)(dim > 0 ? dim : 0);
    if (!fc_vocoder_available_ctx(ctx) || !x || !inv_freq || rows <= 0 || heads <= 0 || dim <= 0 ||
        dim % 2 != 0 || pos0 < 0 || !fc_voc_fits(x, n) || !fc_voc_fits(inv_freq, (size_t)dim / 2))
        return fc_voc_refuse("voc_rope_neox");
    unsigned gy = fc_voc_blocks((size_t)heads * (dim / 2), FC_VOC_CODEC_THREADS);
    if (gy > 65535)
        return fc_voc_refuse("voc_rope_neox");
    void *args[] = { &x->dptr, &inv_freq->dptr, &heads, &dim, &pos0 };
    return fc_voc_launch(ctx, FC_VK_ROPE_NEOX, "voc_rope_neox", (unsigned)rows, gy, 1, FC_VOC_CODEC_THREADS, 0,
                         args);
}

int fc_voc_gather_rows_ctx(fc_cuda_ctx *ctx, fc_buffer *table, int table_rows, fc_buffer *ids, fc_buffer *y,
                           int rows, int dim, int accumulate)
{
    size_t n = (size_t)rows * (size_t)(dim > 0 ? dim : 0);
    if (!fc_vocoder_available_ctx(ctx) || !table || !ids || !y || table == y || rows <= 0 || dim <= 0 ||
        table_rows <= 0 || !fc_voc_fits(table, (size_t)table_rows * dim) || !fc_voc_fits(y, n) ||
        ids->size < (size_t)rows * sizeof(int))
        return fc_voc_refuse("voc_gather_rows");
    void *args[] = { &table->dptr, &ids->dptr, &y->dptr, &rows, &dim, &accumulate };
    return fc_voc_launch(ctx, FC_VK_GATHER_ROWS, "voc_gather_rows", fc_voc_blocks(n, FC_VOC_EW_THREADS), 1, 1,
                         FC_VOC_EW_THREADS, 0, args);
}

int fc_voc_channel_affine_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, fc_buffer *scale, fc_buffer *shift,
                              int B, int C, int T)
{
    size_t n = (size_t)(B > 0 ? B : 0) * (size_t)(C > 0 ? C : 0) * (size_t)(T > 0 ? T : 0);
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || n == 0 || !fc_voc_fits(x, n) || !fc_voc_fits(y, n) ||
        !fc_voc_fits(scale, (size_t)C) || !fc_voc_fits(shift, (size_t)C))
        return fc_voc_refuse("voc_channel_affine");
    CUdeviceptr ps = fc_voc_ptr(scale), ph = fc_voc_ptr(shift);
    if (ctx->kern_voc_affine_rows && (long long)B * C <= 65535) {   /* a row per block: the same bits */
        void *rargs[] = { &x->dptr, &y->dptr, &ps, &ph, &C, &T };
        if (fc_ctx_enter(ctx) != 0)
            return -1;
        CUresult err = fcw_cuLaunchKernel(ctx->kern_voc_affine_rows, fc_voc_blocks((size_t)T, 4 * FC_VOC_EW_THREADS),
                                          (unsigned)(B * C), 1, FC_VOC_EW_THREADS, 1, 1, 0, ctx->stream, rargs, NULL);
        fc_ctx_leave();
        if (err != CUDA_SUCCESS) {
            fprintf(stderr, "[fc_cuda] voc_channel_affine_rows launch failed: %d\n", err);
            return -1;
        }
        return 0;
    }
    void *args[] = { &x->dptr, &y->dptr, &ps, &ph, &C, &T, &n };
    return fc_voc_launch(ctx, FC_VK_CHANNEL_AFFINE, "voc_channel_affine", fc_voc_blocks(n, FC_VOC_EW_THREADS),
                         1, 1, FC_VOC_EW_THREADS, 0, args);
}

int fc_voc_attn_bias_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k, fc_buffer *v, fc_buffer *bias,
                         fc_buffer *out, int heads, int t_q, int t_k, int dim, float scale)
{
    size_t ld = (size_t)(heads > 0 ? heads : 0) * (size_t)(dim > 0 ? dim : 0);
    if (!fc_vocoder_available_ctx(ctx) || !q || !k || !v || !out || out == q || out == k || out == v ||
        heads <= 0 || t_q <= 0 || t_q > 65535 || heads > 65535 || t_k <= 0 || t_k > FC_VOC_CODEC_MAX_TK ||
        dim <= 0 || dim > FC_VOC_CODEC_THREADS || !fc_voc_fits(q, (size_t)t_q * ld) ||
        !fc_voc_fits(k, (size_t)t_k * ld) || !fc_voc_fits(v, (size_t)t_k * ld) ||
        !fc_voc_fits(out, (size_t)t_q * ld) || !fc_voc_fits(bias, (size_t)heads * t_q * t_k))
        return fc_voc_refuse("voc_attn_bias");
    CUdeviceptr pb = fc_voc_ptr(bias);
    void *args[] = { &q->dptr, &k->dptr, &v->dptr, &pb, &out->dptr, &heads, &t_q, &t_k, &dim, &scale };
    return fc_voc_launch(ctx, FC_VK_ATTN_BIAS, "voc_attn_bias", (unsigned)t_q, (unsigned)heads, 1,
                         FC_VOC_CODEC_THREADS, 0, args);
}
