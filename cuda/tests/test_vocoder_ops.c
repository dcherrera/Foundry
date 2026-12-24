/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_vocoder_ops.c — the vocoder's convolutions, instance norm + AdaIN and elementwise
 * kernels bit-exact against their C references (cuda/fc_vocoder_ref.c) at the shapes of
 * an iSTFTNet (Kokoro-82M), a HiFT vocoder and a flow-matching decoder, on ONE K80 die
 *
 * Shapes: Kokoro decoder conv 1090 -> 1024 k3 at 80 frames/s, generator resblocks (256 ch at
 * 800 Hz, 128 ch at 4.8 kHz; k 3 / 7 / 11, dilation 1 / 3 / 5), the noise conv 22 -> 256 k12
 * stride 6, conv_post 128 -> 22 k7, the generator upsamplers (k20 s10, k12 s6), the depthwise
 * x2 upsampler, HiFT's k16 s8 / k11 s5 / k7 s3, a causal k3 (left pad only), an FSMN
 * depthwise k31; snake channel-first and snake_beta on a time-major view. Every output
 * must equal its reference bit for bit (memcmp), for both conv paths. Times print as
 * @assay metric lines (ms per call, ms per audio second).
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_VOC_RED=N (cuda_kernels/vocoder_ops.cu),
 * N = 1 .. 6 must fail a case here (7 .. 11: test_vocoder_seq.c).
 *
 * Build: make USE_CUDA=1 test-vocoder-ops (compiled -fno-fast-math -ffp-contract=off).
 */

#include "cuda/tests/vocoder_gpu_util.h"
#include "cuda/fc_dit_ref.h"

/* ---- conv1d / conv_transpose1d ---- */

/* Run one conv shape on the GPU and compare with the reference (computed once): conv1d by
 * both paths (the tiled one only when its chunk fits, groups 1), else the transposed conv.
 * with_res adds a residual input. Times the first path. */
static size_t conv_case(const fc_conv1d_shape *s, int transpose, int with_res,
                        const char *timing_name, double audio_s)
{
    int cin_g = s->Cin / s->groups, cout_g = s->Cout / s->groups;
    size_t nx = (size_t)s->B * s->Cin * s->T_in, ny = (size_t)s->B * s->Cout * s->T_out;
    size_t nw = (size_t)(transpose ? s->Cin * cout_g : s->Cout * cin_g) * s->K;
    float *x = rnd_array(nx, 0.0f, 1.0f), *w = rnd_array(nw, 0.0f, 0.2f);
    float *bias = rnd_array((size_t)s->Cout, 0.0f, 0.3f);
    float *res = with_res ? rnd_array(ny, 0.0f, 1.0f) : NULL;
    float *ref = malloc(ny * sizeof(float));
    if (transpose)
        fc_ref_conv_transpose1d(x, w, bias, res, ref, s);
    else
        fc_ref_conv1d(x, w, bias, res, ref, s);
    fc_buffer *dx = upload(x, nx * 4), *dw = upload(w, nw * 4), *db = upload(bias, (size_t)s->Cout * 4);
    fc_buffer *dr = res ? upload(res, ny * 4) : NULL, *dy = upload(NULL, ny * 4);
    size_t bad = 0;
    int first = transpose ? 0 : s->groups == 1 ? FC_CONV_TILED : FC_CONV_DIRECT;
    int last = transpose ? 0 : FC_CONV_DIRECT;
    float *poison = malloc(ny * sizeof(float));
    for (size_t i = 0; i < ny; i++)
        poison[i] = NAN;
    for (int path = first; path <= last; path++) {
        fc_buffer_from_cpu(dy, poison);   /* every output must be written */
        int rc = transpose ? fc_conv_transpose1d_ctx(g_ctx, dx, dw, db, dr, dy, s)
                           : fc_conv1d_path_ctx(g_ctx, dx, dw, db, dr, dy, s, path);
        bad += rc != 0 ? 1 : check_buffer(transpose ? "conv_transpose1d" : path == FC_CONV_TILED
                                              ? "conv1d tiled" : "conv1d direct", dy, ref, ny);
        if (timing_name && rc == 0 && path == first)
            TIME_CALL(timing_name, audio_s, 5,
                      transpose ? fc_conv_transpose1d_ctx(g_ctx, dx, dw, db, dr, dy, s)
                                : fc_conv1d_path_ctx(g_ctx, dx, dw, db, dr, dy, s, path));
    }
    fc_buffer_free(dx); fc_buffer_free(dw); fc_buffer_free(db); fc_buffer_free(dy);
    if (dr)
        fc_buffer_free(dr);
    free(x); free(w); free(bias); free(res); free(ref); free(poison);
    return bad;
}

static void test_conv1d(void)
{
    /* B, Cin, Cout, T_in, T_out, K, stride, dil, groups, pad_left */
    const fc_conv1d_shape dec = { 1, 1090, 1024, 200, 200, 3, 1, 1, 1, 1 };       /* 2.5 s decoder */
    const fc_conv1d_shape g1 = { 1, 256, 256, 800, 800, 11, 1, 5, 1, 25 };        /* 1 s, stage 1 */
    const fc_conv1d_shape g2 = { 1, 128, 128, 4800, 4800, 7, 1, 3, 1, 9 };        /* 1 s, stage 2 */
    const fc_conv1d_shape noise = { 1, 22, 256, 4801, 800, 12, 6, 1, 1, 3 };      /* noise conv */
    const fc_conv1d_shape post = { 1, 128, 22, 4801, 4801, 7, 1, 1, 1, 3 };       /* conv_post */
    const fc_conv1d_shape causal = { 2, 256, 256, 333, 333, 3, 1, 1, 1, 2 };      /* CFM, CFG batch */
    const fc_conv1d_shape fsmn = { 1, 1280, 1280, 250, 250, 31, 1, 1, 1280, 15 }; /* depthwise */
    ASSERT_TRUE(conv_case(&dec, 0, 0, "conv_dec_1090_1024_k3", 2.5) == 0);
    ASSERT_TRUE(conv_case(&g1, 0, 1, "conv_gen1_256_k11_d5", 1.0) == 0);
    ASSERT_TRUE(conv_case(&g2, 0, 1, "conv_gen2_128_k7_d3", 1.0) == 0);
    ASSERT_TRUE(conv_case(&noise, 0, 0, NULL, 0) == 0);
    ASSERT_TRUE(conv_case(&post, 0, 0, NULL, 0) == 0);
    ASSERT_TRUE(conv_case(&causal, 0, 1, NULL, 0) == 0);
    ASSERT_TRUE(conv_case(&fsmn, 0, 0, "conv_fsmn_dw_k31", 0) == 0);
}

static void test_conv_transpose1d(void)
{
    const fc_conv1d_shape ups0 = { 1, 512, 256, 80, 800, 20, 10, 1, 1, 5 };    /* Kokoro, 1 s */
    const fc_conv1d_shape ups1 = { 1, 256, 128, 800, 4800, 12, 6, 1, 1, 3 };
    const fc_conv1d_shape dw2 = { 1, 512, 512, 100, 200, 3, 2, 1, 512, 1 };    /* output_padding 1 */
    const fc_conv1d_shape h8 = { 1, 512, 256, 50, 400, 16, 8, 1, 1, 4 };       /* HiFT */
    const fc_conv1d_shape h5 = { 1, 256, 128, 400, 2000, 11, 5, 1, 1, 3 };
    const fc_conv1d_shape h3 = { 1, 128, 64, 2000, 6000, 7, 3, 1, 1, 2 };
    const fc_conv1d_shape dil = { 2, 16, 24, 37, 150, 5, 3, 2, 1, 4 };          /* dilated path */
    ASSERT_TRUE(conv_case(&ups0, 1, 0, "convt_ups0_k20_s10", 1.0) == 0);
    ASSERT_TRUE(conv_case(&ups1, 1, 0, "convt_ups1_k12_s6", 1.0) == 0);
    ASSERT_TRUE(conv_case(&dw2, 1, 1, NULL, 0) == 0);
    ASSERT_TRUE(conv_case(&h8, 1, 0, NULL, 0) == 0);
    ASSERT_TRUE(conv_case(&h5, 1, 0, NULL, 0) == 0);
    ASSERT_TRUE(conv_case(&h3, 1, 0, NULL, 0) == 0);
    ASSERT_TRUE(conv_case(&dil, 1, 1, NULL, 0) == 0);
}

/* ---- instance norm + AdaIN ---- */

static size_t instance_norm_case(int B, int C, int T, int affine, int adain, int act,
                                 int in_place, const char *timing_name)
{
    size_t n = (size_t)B * C * T;
    float *x = rnd_array(n, 1.5f, 4.0f), *ref = malloc(n * sizeof(float));
    float *in_w = rnd_array((size_t)C, 1.0f, 0.2f), *in_b = rnd_array((size_t)C, 0.0f, 0.2f);
    float *style = rnd_array((size_t)B * 2 * C, 0.0f, 0.5f);
    float *alpha = rnd_array((size_t)C, 1.0f, 0.6f);
    fc_ref_instance_norm_adain(x, ref, B, C, T, affine ? in_w : NULL, affine ? in_b : NULL,
                               adain ? style : NULL, 2 * C, 1e-5f, act, alpha, 0.2f);
    fc_buffer *dx = upload(x, n * 4), *dy = in_place ? dx : upload(NULL, n * 4);
    fc_buffer *dw = upload(in_w, (size_t)C * 4), *db = upload(in_b, (size_t)C * 4);
    fc_buffer *ds = upload(style, (size_t)B * 2 * C * 4), *da = upload(alpha, (size_t)C * 4);
    int rc = fc_instance_norm_adain_ctx(g_ctx, dx, dy, B, C, T, affine ? dw : NULL,
                                        affine ? db : NULL, adain ? ds : NULL, 2 * C, 1e-5f,
                                        act, da, 0.2f);
    size_t bad = rc != 0 ? 1 : check_buffer("instance_norm_adain", dy, ref, n);
    if (timing_name && rc == 0)
        TIME_CALL(timing_name, 1.0, 5,
                  fc_instance_norm_adain_ctx(g_ctx, dx, dy, B, C, T, dw, db, ds, 2 * C, 1e-5f,
                                             act, da, 0.2f));
    if (!in_place)
        fc_buffer_free(dy);
    fc_buffer_free(dx); fc_buffer_free(dw); fc_buffer_free(db); fc_buffer_free(ds);
    fc_buffer_free(da);
    free(x); free(ref); free(in_w); free(in_b); free(style); free(alpha);
    return bad;
}

static void test_instance_norm_adain(void)
{
    ASSERT_TRUE(instance_norm_case(1, 128, 4800, 1, 1, FC_VOC_ACT_SNAKE, 0, "in_adain_snake_128x4800") == 0);
    ASSERT_TRUE(instance_norm_case(1, 1024, 400, 1, 1, FC_VOC_ACT_LEAKY, 1, NULL) == 0);
    ASSERT_TRUE(instance_norm_case(2, 64, 1000, 0, 1, FC_VOC_ACT_NONE, 0, NULL) == 0);
    ASSERT_TRUE(instance_norm_case(1, 30, 100, 0, 0, FC_VOC_ACT_NONE, 1, NULL) == 0);   /* T < block */
}

/* ---- snake, leaky ReLU, Mish, CFG ---- */

static size_t snake_case(const fc_snake_shape *s, size_t n_alloc, int with_beta)
{
    float *x = rnd_array(n_alloc, 0.0f, 6.0f), *ref = malloc(n_alloc * sizeof(float));
    float *al = rnd_array((size_t)s->C, s->logscale ? 0.0f : 1.0f, 0.6f);
    float *be = rnd_array((size_t)s->C, 0.0f, 0.6f);
    memcpy(ref, x, n_alloc * sizeof(float));
    fc_ref_snake(x, ref, al, with_beta ? be : NULL, s);
    fc_buffer *dx = upload(x, n_alloc * 4), *da = upload(al, (size_t)s->C * 4);
    fc_buffer *dbe = upload(be, (size_t)s->C * 4);
    int rc = fc_snake_ctx(g_ctx, dx, dx, da, with_beta ? dbe : NULL, s);   /* in place */
    size_t bad = rc != 0 ? 1 : check_buffer("snake", dx, ref, n_alloc);
    fc_buffer_free(dx); fc_buffer_free(da); fc_buffer_free(dbe);
    free(x); free(ref); free(al); free(be);
    return bad;
}

static void test_snake(void)
{
    const fc_snake_shape kokoro = { 1, 128, 4800, 128 * 4800, 4800, 1, 0, 0.0f };
    const fc_snake_shape hift = { 2, 64, 3000, 64 * 3000, 3000, 1, 0, 1e-9f };
    const fc_snake_shape tc = { 1, 128, 2000, 0, 1, 136, 1, 1e-9f };   /* [T][C], ld 136 */
    ASSERT_TRUE(snake_case(&kokoro, (size_t)128 * 4800, 0) == 0);
    ASSERT_TRUE(snake_case(&hift, (size_t)2 * 64 * 3000, 0) == 0);
    ASSERT_TRUE(snake_case(&tc, (size_t)2000 * 136, 1) == 0);   /* padding columns untouched */
    size_t n = (size_t)128 * 4800;
    float *x = rnd_array(n, 0.0f, 6.0f);
    fc_buffer *dx = upload(x, n * 4), *da = upload(x, 128 * 4);
    TIME_CALL("snake_128x4800", 1.0, 5, fc_snake_ctx(g_ctx, dx, dx, da, NULL, &kokoro));
    fc_buffer_free(dx); fc_buffer_free(da);
    free(x);
}

static void test_leaky_mish(void)
{
    size_t n = 300001;
    float *x = rnd_array(n, 0.0f, 30.0f), *ref = malloc(n * 4);
    const float special[] = { 0.0f, -0.0f, 19.99f, 20.0f, 20.01f, -30.0f, 1e-30f, -1e-30f };
    memcpy(x, special, sizeof special);
    fc_buffer *dx = upload(x, n * 4), *dy = upload(NULL, n * 4);
    fc_ref_leaky_relu(x, ref, n, 0.2f);
    ASSERT_TRUE(fc_leaky_relu_ctx(g_ctx, dx, dy, (int)n, 0.2f) == 0);
    ASSERT_TRUE(check_buffer("leaky_relu", dy, ref, n) == 0);
    fc_ref_mish(x, ref, n);
    ASSERT_TRUE(fc_mish_ctx(g_ctx, dx, dy, (int)n) == 0);
    ASSERT_TRUE(check_buffer("mish", dy, ref, n) == 0);
    ASSERT_TRUE(fc_mish_ctx(g_ctx, dx, dx, (int)n) == 0);   /* in place */
    ASSERT_TRUE(check_buffer("mish in place", dx, ref, n) == 0);
    fc_buffer_free(dx); fc_buffer_free(dy);
    free(x); free(ref);
}

static void test_cfg_combine(void)
{
    size_t n = 80 * 1000;   /* mel 80 x 1000 frames; c and u are two halves of one buffer */
    float *cu = rnd_array(2 * n, 0.0f, 2.0f), *x = rnd_array(n, 0.0f, 1.0f);
    float *ref = malloc(n * 4), *xref = malloc(n * 4);
    fc_buffer *dcu = upload(cu, 2 * n * 4), *dx = upload(x, n * 4), *dout = upload(NULL, n * 4);
    fc_buffer *du = fc_buffer_offset_view(dcu, n * 4);
    fc_ref_cfg_combine(cu, cu + n, ref, NULL, n, 0.7f, 0.0f, FC_CFG_LERP);
    ASSERT_TRUE(fc_cfg_combine_ctx(g_ctx, dcu, du, dout, NULL, (int)n, 0.7f, 0.0f, FC_CFG_LERP) == 0);
    ASSERT_TRUE(check_buffer("cfg lerp", dout, ref, n) == 0);
    memcpy(xref, x, n * 4);
    fc_ref_cfg_combine(cu, cu + n, NULL, xref, n, 0.5f, 0.1f, FC_CFG_DELTA);
    ASSERT_TRUE(fc_cfg_combine_ctx(g_ctx, dcu, du, NULL, dx, (int)n, 0.5f, 0.1f, FC_CFG_DELTA) == 0);
    ASSERT_TRUE(check_buffer("cfg delta euler", dx, xref, n) == 0);
    memcpy(xref, x, n * 4);   /* lerp with an Euler step, the flow-matching update */
    fc_ref_cfg_combine(cu, cu + n, NULL, xref, n, 0.7f, 0.1f, FC_CFG_LERP);
    fc_buffer_from_cpu(dx, x);
    ASSERT_TRUE(fc_cfg_combine_ctx(g_ctx, dcu, du, NULL, dx, (int)n, 0.7f, 0.1f, FC_CFG_LERP) == 0);
    ASSERT_TRUE(check_buffer("cfg lerp euler", dx, xref, n) == 0);
    fc_buffer_free_view(du);
    fc_buffer_free(dcu); fc_buffer_free(dx); fc_buffer_free(dout);
    free(cu); free(x); free(ref); free(xref);
}

/* GroupNorm is the DiT module's kernel (fc_group_norm_ctx, red-proofed by its own gate); this
 * checks it at 1-D shapes (HW = T): a flow decoder's Block1D (256 ch, 8 groups) and a wider one. */
static size_t group_norm_1d_case(int C, int T, int G, int silu)
{
    size_t n = (size_t)C * T;
    float *x = rnd_array(n, 0.5f, 3.0f), *g = rnd_array((size_t)C, 1.0f, 0.3f);
    float *b = rnd_array((size_t)C, 0.0f, 0.3f), *ref = malloc(n * 4);
    fc_ref_group_norm(x, g, b, ref, C, T, G, 1e-5f, silu);
    fc_buffer *dx = upload(x, n * 4), *dg = upload(g, (size_t)C * 4), *db = upload(b, (size_t)C * 4);
    fc_buffer *dy = upload(NULL, n * 4), *ds = upload(NULL, fc_group_norm_scratch_bytes(C, T, G));
    int rc = fc_group_norm_ctx(g_ctx, dx, dg, db, dy, C, T, G, 1e-5f, silu, ds);
    size_t bad = rc != 0 ? 1 : check_buffer("group_norm 1-D", dy, ref, n);
    fc_buffer_free(dx); fc_buffer_free(dg); fc_buffer_free(db); fc_buffer_free(dy); fc_buffer_free(ds);
    free(x); free(g); free(b); free(ref);
    return bad;
}

static void test_group_norm_1d(void)
{
    ASSERT_TRUE(group_norm_1d_case(256, 1000, 8, 0) == 0);
    ASSERT_TRUE(group_norm_1d_case(512, 4800, 32, 1) == 0);
}

static void test_refusals(void)
{
    fc_buffer *a = upload(NULL, 4096), *b = upload(NULL, 4096);
    fc_conv1d_shape s = { 1, 4, 4, 16, 16, 3, 1, 1, 1, 1 };
    ASSERT_TRUE(fc_conv1d_ctx(g_ctx, a, b, NULL, NULL, a, &s) == -1);   /* y aliases x */
    s.groups = 3;
    ASSERT_TRUE(fc_conv1d_ctx(g_ctx, a, b, NULL, NULL, b, &s) == -1);   /* Cin % groups */
    s.groups = 1;
    s.T_out = 100000;
    ASSERT_TRUE(fc_conv1d_ctx(g_ctx, a, b, NULL, NULL, b, &s) == -1);   /* y too small */
    fc_lstm_shape ls = { 4, 48, 1, 0, 4, 1, 4, 1, 0 };
    ASSERT_TRUE(fc_lstm_seq_ctx(g_ctx, a, b, NULL, a, &ls) == -1);      /* H % 32 */
    fc_stft_shape st = { 1, 100, 15, 5, FC_STFT_RE_IM };
    ASSERT_TRUE(fc_stft_small_ctx(g_ctx, a, b, a, &st) == -1);          /* odd n_fft */
    fc_buffer_free(a); fc_buffer_free(b);
}

int main(void)
{
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_vocoder_available_ctx(g_ctx)) {
        printf("test_vocoder_ops: vocoder kernels not available on device 0 -- FAIL\n");
        return 1;
    }
    printf("test_vocoder_ops: kernels vs C references, bit for bit\n");
    RUN_TEST(conv1d);
    RUN_TEST(conv_transpose1d);
    RUN_TEST(instance_norm_adain);
    RUN_TEST(snake);
    RUN_TEST(leaky_mish);
    RUN_TEST(cfg_combine);
    RUN_TEST(group_norm_1d);
    RUN_TEST(refusals);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed ? 1 : 0;
}
