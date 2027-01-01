/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_vocoder.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  launches for the vocoder kernels (fc_cuda_vocoder.h). Included at the
 * end of fc_cuda.c: it uses the context struct, fc_ctx_enter / fc_ctx_leave and the driver
 * function table there.
 */

#define FC_VOC_EW_THREADS 256    /* elementwise / one-thread-per-output launches */
#define FC_VOC_CONV_THREADS 256  /* vocoder_conv1d.cuh FC_VC_THREADS */
#define FC_VOC_CONV_CO_TILE 32   /* FC_VC_CO_TILE */
#define FC_VOC_CONV_T_TILE 64    /* FC_VC_T_TILE */
#define FC_VOC_CONV_SMEM 40960   /* tiled conv dynamic shared memory budget (bytes) */
#define FC_VOC_IN_THREADS 256    /* vocoder_instance_norm.cuh FC_VIN_THREADS */
#define FC_VOC_LSTM_THREADS 1024 /* vocoder_lstm.cuh FC_VL_THREADS */
#define FC_VOC_STFT_THREADS 128  /* vocoder_stft.cuh FC_VS_THREADS */
#define FC_VOC_STFT_MAX_FFT 64   /* FC_VS_MAX_FFT */
#define FC_VOC_AR_THREADS 64     /* vocoder_attn_relpos.cuh FC_AR_THREADS */
#define FC_VOC_AR_HEAD_DIM 64
#define FC_VOC_AUX_TILE 32       /* vocoder_aux.cuh FC_VAX_TILE */

/* ctx->kern_voc[] slots, in fc_vocoder_load_kernels' name order. */
enum {
    FC_VK_CONV_TILED, FC_VK_CONV_DIRECT, FC_VK_CONV_T, FC_VK_IN_ADAIN, FC_VK_SNAKE,
    FC_VK_LEAKY, FC_VK_MISH, FC_VK_CFG, FC_VK_LSTM, FC_VK_SG_SCAN, FC_VK_SG_APPLY,
    FC_VK_STFT, FC_VK_ISTFT_FRAMES, FC_VK_ISTFT_OLA, FC_VK_ATTN_RELPOS, FC_VK_ACT, FC_VK_AXPBZ,
    FC_VK_LN_CF, FC_VK_IN_GB, FC_VK_TRANSPOSE, FC_VK_PAD_REFLECT, FC_VK_UPSAMPLE, FC_VK_RMS_NORM,
    FC_VK_ROPE_NEOX, FC_VK_GATHER_ROWS, FC_VK_CHANNEL_AFFINE, FC_VK_ATTN_BIAS, FC_VK_COUNT
};
_Static_assert(FC_VK_COUNT <= FC_VOC_N_KERNELS, "fc_cuda_ctx.kern_voc too small");

static void fc_vocoder_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_VOCODER_OPS
    const char *names[FC_VK_COUNT] = {
        "fc_conv1d_tiled", "fc_conv1d_direct", "fc_conv_transpose1d", "fc_instance_norm_adain",
        "fc_snake", "fc_leaky_relu", "fc_mish", "fc_cfg_combine", "fc_lstm_seq",
        "fc_sinegen_scan", "fc_sinegen_apply", "fc_stft_small", "fc_istft_frames",
        "fc_istft_ola", "fc_attn_relpos", "fc_voc_act", "fc_voc_axpbz", "fc_layer_norm_cf",
        "fc_instance_norm_gb", "fc_voc_transpose", "fc_voc_pad_reflect",
        "fc_voc_upsample_nearest", "fc_voc_rms_norm", "fc_voc_rope_neox", "fc_voc_gather_rows",
        "fc_voc_channel_affine", "fc_voc_attn_bias" };
    CUfunction *funcs[FC_VK_COUNT];
    for (int i = 0; i < FC_VK_COUNT; i++)
        funcs[i] = &ctx->kern_voc[i];
    if (fc_load_ptx_module(FC_PTX_VOCODER_OPS, &ctx->mod_voc, names, funcs, FC_VK_COUNT) != 0) {
        fprintf(stderr, "[fc_cuda] vocoder PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < FC_VK_COUNT; i++)
            ctx->kern_voc[i] = NULL;
    }
    if (!ctx->mod_voc || p_cuModuleGetFunction(&ctx->kern_voc_snake_rows, ctx->mod_voc, "fc_snake_rows") != CUDA_SUCCESS)
        ctx->kern_voc_snake_rows = NULL;   /* fc_snake_ctx uses fc_snake */
    if (!ctx->mod_voc ||
        p_cuModuleGetFunction(&ctx->kern_voc_affine_rows, ctx->mod_voc, "fc_voc_channel_affine_rows") != CUDA_SUCCESS)
        ctx->kern_voc_affine_rows = NULL;   /* fc_voc_channel_affine_ctx uses fc_voc_channel_affine */
#else
    (void)ctx;
#endif
}

int fc_vocoder_available_ctx(fc_cuda_ctx *ctx)
{
    if (!fc_cuda_ctx_available(ctx))
        return 0;
    for (int i = 0; i < FC_VK_COUNT; i++)
        if (!ctx->kern_voc[i])
            return 0;
    return 1;
}

int fc_snake_rows_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_vocoder_available_ctx(ctx) && ctx->kern_voc_snake_rows;
}

int fc_voc_channel_affine_rows_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_vocoder_available_ctx(ctx) && ctx->kern_voc_affine_rows;
}

/* One launch on ctx's stream with smem bytes of dynamic shared memory; 0 when it went in. */
static int fc_voc_launch(fc_cuda_ctx *ctx, int kern, const char *what, unsigned gx,
                         unsigned gy, unsigned gz, unsigned block, unsigned smem, void **args)
{
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    CUresult err = fcw_cuLaunchKernel(ctx->kern_voc[kern], gx, gy, gz, block, 1, 1, smem,
                                      ctx->stream, args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] %s launch failed: %d\n", what, err);
        return -1;
    }
    return 0;
}

static int fc_voc_refuse(const char *what)
{
    fprintf(stderr, "[fc_cuda] %s: kernels unavailable or bad arguments\n", what);
    return -1;
}

static unsigned fc_voc_blocks(size_t total, unsigned threads)
{
    return (unsigned)((total + threads - 1) / threads);
}

/* Device pointer of an optional buffer (0 for NULL), and whether it holds n floats. */
static CUdeviceptr fc_voc_ptr(fc_buffer *b) { return b ? b->dptr : 0; }
static int fc_voc_fits(fc_buffer *b, size_t n_floats) { return !b || b->size >= n_floats * 4; }

static int fc_voc_conv_args_ok(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                               fc_buffer *res, fc_buffer *y, const fc_voc_conv1d_shape *s,
                               int transpose)
{
    if (!fc_vocoder_available_ctx(ctx) || !x || !w || !y || !s || x == y || s->B <= 0 ||
        s->Cin <= 0 || s->Cout <= 0 || s->T_in <= 0 || s->T_out <= 0 || s->K <= 0 ||
        s->stride <= 0 || s->dilation <= 0 || s->groups <= 0 || s->pad_left < 0 ||
        s->Cin % s->groups || s->Cout % s->groups)
        return 0;
    size_t nw = (size_t)(transpose ? s->Cin * (s->Cout / s->groups)
                                   : s->Cout * (s->Cin / s->groups)) * s->K;
    size_t ny = (size_t)s->B * s->Cout * s->T_out;
    return fc_voc_fits(x, (size_t)s->B * s->Cin * s->T_in) && fc_voc_fits(w, nw) &&
           fc_voc_fits(y, ny) && fc_voc_fits(bias, (size_t)s->Cout) && fc_voc_fits(res, ny) &&
           ny / s->Cout / s->B <= 0x7FFFFFFF;
}

/* The tiled conv's input-channel chunk for s, 0 when even one channel does not fit. */
static int fc_voc_conv_chunk(const fc_voc_conv1d_shape *s)
{
    size_t span = (size_t)(FC_VOC_CONV_T_TILE - 1) * s->stride + (size_t)(s->K - 1) * s->dilation + 1;
    size_t per_ci = (span + (size_t)FC_VOC_CONV_CO_TILE * s->K) * sizeof(float);
    size_t c = FC_VOC_CONV_SMEM / per_ci;
    if (c > (size_t)s->Cin)
        c = (size_t)s->Cin;
    return (int)(c > 64 ? 64 : c);
}

int fc_conv1d_path_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                       fc_buffer *res, fc_buffer *y, const fc_voc_conv1d_shape *s, int path)
{
    if (!fc_voc_conv_args_ok(ctx, x, w, bias, res, y, s, 0))
        return fc_voc_refuse("conv1d");
    int chunk = s->groups == 1 ? fc_voc_conv_chunk(s) : 0;
    if ((path == FC_CONV_TILED && chunk == 0) || s->B > 65535 ||
        (s->Cout + FC_VOC_CONV_CO_TILE - 1) / FC_VOC_CONV_CO_TILE > 65535)
        return fc_voc_refuse("conv1d tiled");
    CUdeviceptr pb = fc_voc_ptr(bias), pr = fc_voc_ptr(res);
    if (path != FC_CONV_DIRECT && chunk > 0) {
        int span = (FC_VOC_CONV_T_TILE - 1) * s->stride + (s->K - 1) * s->dilation + 1;
        unsigned smem = (unsigned)((chunk * span + FC_VOC_CONV_CO_TILE * chunk * s->K) * 4);
        void *args[] = { &x->dptr, &w->dptr, &pb, &pr, &y->dptr, (void *)&s->Cin,
                         (void *)&s->Cout, (void *)&s->T_in, (void *)&s->T_out, (void *)&s->K,
                         (void *)&s->stride, (void *)&s->dilation, (void *)&s->pad_left, &chunk };
        return fc_voc_launch(ctx, FC_VK_CONV_TILED, "conv1d_tiled",
                             fc_voc_blocks((size_t)s->T_out, FC_VOC_CONV_T_TILE),
                             fc_voc_blocks((size_t)s->Cout, FC_VOC_CONV_CO_TILE), (unsigned)s->B,
                             FC_VOC_CONV_THREADS, smem, args);
    }
    void *args[] = { &x->dptr, &w->dptr, &pb, &pr, &y->dptr, (void *)&s->B, (void *)&s->Cin,
                     (void *)&s->Cout, (void *)&s->T_in, (void *)&s->T_out, (void *)&s->K,
                     (void *)&s->stride, (void *)&s->dilation, (void *)&s->pad_left,
                     (void *)&s->groups };
    size_t total = (size_t)s->B * s->Cout * s->T_out;
    return fc_voc_launch(ctx, FC_VK_CONV_DIRECT, "conv1d_direct",
                         fc_voc_blocks(total, FC_VOC_EW_THREADS), 1, 1, FC_VOC_EW_THREADS, 0, args);
}

int fc_conv1d_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                  fc_buffer *res, fc_buffer *y, const fc_voc_conv1d_shape *s)
{
    return fc_conv1d_path_ctx(ctx, x, w, bias, res, y, s, FC_CONV_AUTO);
}

int fc_conv_transpose1d_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                            fc_buffer *res, fc_buffer *y, const fc_voc_conv1d_shape *s)
{
    if (!fc_voc_conv_args_ok(ctx, x, w, bias, res, y, s, 1))
        return fc_voc_refuse("conv_transpose1d");
    CUdeviceptr pb = fc_voc_ptr(bias), pr = fc_voc_ptr(res);
    void *args[] = { &x->dptr, &w->dptr, &pb, &pr, &y->dptr, (void *)&s->B, (void *)&s->Cin,
                     (void *)&s->Cout, (void *)&s->T_in, (void *)&s->T_out, (void *)&s->K,
                     (void *)&s->stride, (void *)&s->dilation, (void *)&s->pad_left,
                     (void *)&s->groups };
    size_t total = (size_t)s->B * s->Cout * s->T_out;
    return fc_voc_launch(ctx, FC_VK_CONV_T, "conv_transpose1d",
                         fc_voc_blocks(total, FC_VOC_EW_THREADS), 1, 1, FC_VOC_EW_THREADS, 0, args);
}

int fc_instance_norm_adain_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int B, int C,
                               int T, fc_buffer *in_w, fc_buffer *in_b, fc_buffer *style,
                               int style_ld, float eps, int act, fc_buffer *act_alpha,
                               float act_slope)
{
    size_t n = (size_t)B * C * T;
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || B <= 0 || B > 65535 || C <= 0 ||
        T <= 0 || !fc_voc_fits(x, n) || !fc_voc_fits(y, n) || !in_w != !in_b ||
        !fc_voc_fits(in_w, (size_t)C) || !fc_voc_fits(in_b, (size_t)C) ||
        (style && (style_ld < 2 * C || !fc_voc_fits(style, (size_t)B * style_ld))) ||
        act < FC_VOC_ACT_NONE || act > FC_VOC_ACT_LEAKY ||
        (act == FC_VOC_ACT_SNAKE && (!act_alpha || !fc_voc_fits(act_alpha, (size_t)C))))
        return fc_voc_refuse("instance_norm_adain");
    CUdeviceptr pw = fc_voc_ptr(in_w), pb = fc_voc_ptr(in_b), ps = fc_voc_ptr(style);
    CUdeviceptr pa = fc_voc_ptr(act_alpha);
    void *args[] = { &x->dptr, &y->dptr, &C, &T, &pw, &pb, &ps, &style_ld, &eps, &act, &pa,
                     &act_slope };
    return fc_voc_launch(ctx, FC_VK_IN_ADAIN, "instance_norm_adain", (unsigned)C, (unsigned)B,
                         1, FC_VOC_IN_THREADS, 0, args);
}

int fc_snake_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, fc_buffer *alpha,
                 fc_buffer *beta, const fc_snake_shape *s)
{
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || !alpha || !s || s->B <= 0 ||
        s->C <= 0 || s->T <= 0 || s->sb < 0 || s->sc < 0 || s->st < 0)
        return fc_voc_refuse("snake");
    size_t last = (size_t)((s->B - 1) * s->sb + (s->C - 1) * s->sc + (s->T - 1) * s->st);
    if (!fc_voc_fits(x, last + 1) || !fc_voc_fits(y, last + 1) ||
        !fc_voc_fits(alpha, (size_t)s->C) || !fc_voc_fits(beta, (size_t)s->C))
        return fc_voc_refuse("snake");
    CUdeviceptr pbeta = fc_voc_ptr(beta);
    if (ctx->kern_voc_snake_rows && (long long)s->B * s->C <= 65535) {   /* a row per block: the same bits */
        void *rargs[] = { &x->dptr, &y->dptr, &alpha->dptr, &pbeta, (void *)&s->C, (void *)&s->T,
                          (void *)&s->sb, (void *)&s->sc, (void *)&s->st, (void *)&s->logscale, (void *)&s->eps };
        if (fc_ctx_enter(ctx) != 0)
            return -1;
        CUresult err = fcw_cuLaunchKernel(ctx->kern_voc_snake_rows, fc_voc_blocks((size_t)s->T, 4 * FC_VOC_EW_THREADS),
                                          (unsigned)(s->B * s->C), 1, FC_VOC_EW_THREADS, 1, 1, 0, ctx->stream, rargs,
                                          NULL);
        fc_ctx_leave();
        if (err != CUDA_SUCCESS) {
            fprintf(stderr, "[fc_cuda] snake_rows launch failed: %d\n", err);
            return -1;
        }
        return 0;
    }
    void *args[] = { &x->dptr, &y->dptr, &alpha->dptr, &pbeta, (void *)&s->B, (void *)&s->C,
                     (void *)&s->T, (void *)&s->sb, (void *)&s->sc, (void *)&s->st,
                     (void *)&s->logscale, (void *)&s->eps };
    return fc_voc_launch(ctx, FC_VK_SNAKE, "snake",
                         fc_voc_blocks((size_t)s->B * s->C * s->T, FC_VOC_EW_THREADS), 1, 1,
                         FC_VOC_EW_THREADS, 0, args);
}

int fc_leaky_relu_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int n, float slope)
{
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || n <= 0 || !fc_voc_fits(x, (size_t)n) ||
        !fc_voc_fits(y, (size_t)n))
        return fc_voc_refuse("leaky_relu");
    void *args[] = { &x->dptr, &y->dptr, &n, &slope };
    return fc_voc_launch(ctx, FC_VK_LEAKY, "leaky_relu", fc_voc_blocks((size_t)n, FC_VOC_EW_THREADS),
                         1, 1, FC_VOC_EW_THREADS, 0, args);
}

int fc_mish_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *y, int n)
{
    if (!fc_vocoder_available_ctx(ctx) || !x || !y || n <= 0 || !fc_voc_fits(x, (size_t)n) ||
        !fc_voc_fits(y, (size_t)n))
        return fc_voc_refuse("mish");
    void *args[] = { &x->dptr, &y->dptr, &n };
    return fc_voc_launch(ctx, FC_VK_MISH, "mish", fc_voc_blocks((size_t)n, FC_VOC_EW_THREADS), 1,
                         1, FC_VOC_EW_THREADS, 0, args);
}

int fc_cfg_combine_ctx(fc_cuda_ctx *ctx, fc_buffer *c, fc_buffer *u, fc_buffer *out,
                       fc_buffer *x, int n, float w, float dt, int form)
{
    if (!fc_vocoder_available_ctx(ctx) || !c || !u || (!out && !x) || n <= 0 ||
        (form != FC_CFG_LERP && form != FC_CFG_DELTA) || !fc_voc_fits(c, (size_t)n) ||
        !fc_voc_fits(u, (size_t)n) || !fc_voc_fits(out, (size_t)n) || !fc_voc_fits(x, (size_t)n))
        return fc_voc_refuse("cfg_combine");
    CUdeviceptr po = fc_voc_ptr(out), px = fc_voc_ptr(x);
    void *args[] = { &c->dptr, &u->dptr, &po, &px, &n, &w, &dt, &form };
    return fc_voc_launch(ctx, FC_VK_CFG, "cfg_combine", fc_voc_blocks((size_t)n, FC_VOC_EW_THREADS),
                         1, 1, FC_VOC_EW_THREADS, 0, args);
}

#include "cuda/fc_cuda_vocoder_seq.c"
#include "cuda/fc_cuda_vocoder_aux.c"
#include "cuda/fc_cuda_vocoder_codec.c"
