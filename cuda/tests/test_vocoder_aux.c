/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_vocoder_aux.c — the vocoder table's remaining kernels (cuda_kernels/vocoder_aux.cuh)
 * bit-exact against their C references (cuda/fc_vocoder_ref_aux.c, fc_ref_instance_norm_gb)
 * on ONE K80 die, at Kokoro-82M shapes
 *
 * Every FC_VA_* activation over [-30, 30] (in place once); axpbz with and without z, and as
 * a fill; the
 * predictor's AdaLayerNorm (512 channels over up to 510 phonemes) and a 2-batch case;
 * instance norm with given gamma / beta at the decoder (1024 x 400) and generator (256 x
 * 8000) shapes; ALBERT's [510][768] rows to channel-first and odd sizes; the generator's
 * ReflectionPad1d((1, 0)) at 128 x 7200; nearest x2 upsampling of the decoder. Outputs must
 * equal their references bit for bit; times print as @assay metric lines.
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_VOC_RED=N (cuda_kernels/vocoder_ops.cu),
 * N = 12 .. 17 must fail a case here.
 *
 * Build: make USE_CUDA=1 cuda/tests/test_vocoder_aux (-fno-fast-math -ffp-contract=off).
 */

#include "cuda/tests/vocoder_gpu_util.h"

static void test_act(void)
{
    const size_t n = 1u << 16;
    float *x = rnd_array(n, 0.0f, 30.0f), *ref = malloc(n * 4);
    fc_buffer *dx = upload(x, n * 4), *dy = upload(NULL, n * 4);
    for (int a = FC_VA_NONE; a <= FC_VA_SIN; a++) {
        fc_ref_act(x, ref, n, a, 0.2f);
        ASSERT_TRUE(fc_voc_act_ctx(g_ctx, dx, dy, (int)n, a, 0.2f) == 0);
        char what[32];
        snprintf(what, sizeof what, "voc_act %d", a);
        ASSERT_TRUE(check_buffer(what, dy, ref, n) == 0);
    }
    /* in place, the BERT FFN's GELU-tanh at 510 x 2048 */
    ASSERT_TRUE(fc_voc_act_ctx(g_ctx, dx, dx, (int)n, FC_VA_GELU_TANH, 0.0f) == 0);
    fc_ref_act(x, ref, n, FC_VA_GELU_TANH, 0.0f);
    ASSERT_TRUE(check_buffer("voc_act in place", dx, ref, n) == 0);
    fc_buffer *db = upload(NULL, (size_t)510 * 2048 * 4);
    TIME_CALL("act_gelu_tanh_510x2048", 0, 5,
              fc_voc_act_ctx(g_ctx, db, db, 510 * 2048, FC_VA_GELU_TANH, 0.0f));
    fc_buffer_free(dx); fc_buffer_free(dy); fc_buffer_free(db);
    free(x); free(ref);
}

static void test_axpbz(void)
{
    const size_t n = 100003;
    float *x = rnd_array(n, 0.0f, 4.0f), *z = rnd_array(n, 0.0f, 4.0f), *ref = malloc(n * 4);
    fc_buffer *dx = upload(x, n * 4), *dz = upload(z, n * 4), *dy = upload(NULL, n * 4);
    fc_ref_axpbz(x, z, ref, n, 1.0f, 1.0f);
    ASSERT_TRUE(fc_voc_axpbz_ctx(g_ctx, dx, dz, dy, (int)n, 1.0f, 1.0f) == 0);
    ASSERT_TRUE(check_buffer("axpbz", dy, ref, n) == 0);
    fc_ref_axpbz(x, z, ref, n, 0.7071f, -1.3f);
    ASSERT_TRUE(fc_voc_axpbz_ctx(g_ctx, dx, dz, dy, (int)n, 0.7071f, -1.3f) == 0);
    ASSERT_TRUE(check_buffer("axpbz a, b", dy, ref, n) == 0);
    fc_ref_axpbz(x, NULL, ref, n, 1.0f, 1.0f);   /* 1 + gamma */
    ASSERT_TRUE(fc_voc_axpbz_ctx(g_ctx, dx, NULL, dx, (int)n, 1.0f, 1.0f) == 0);
    ASSERT_TRUE(check_buffer("axpbz no z, in place", dx, ref, n) == 0);
    for (size_t i = 0; i < n; i++)
        ref[i] = 0.0f;
    ASSERT_TRUE(fc_voc_axpbz_ctx(g_ctx, NULL, NULL, dz, (int)n, 0.0f, 0.0f) == 0);   /* fill */
    ASSERT_TRUE(check_buffer("axpbz fill", dz, ref, n) == 0);
    fc_buffer_free(dx); fc_buffer_free(dz); fc_buffer_free(dy);
    free(x); free(z); free(ref);
}

static size_t layer_norm_cf_case(int B, int C, int T, int affine, const char *timing_name)
{
    size_t n = (size_t)B * C * T;
    float *x = rnd_array(n, 0.2f, 3.0f), *ref = malloc(n * 4);
    float *g = rnd_array((size_t)C, 1.0f, 0.5f), *be = rnd_array((size_t)C, 0.0f, 0.5f);
    fc_ref_layer_norm_cf(x, ref, affine ? g : NULL, affine ? be : NULL, B, C, T, 1e-5f);
    fc_buffer *dx = upload(x, n * 4), *dg = upload(g, (size_t)C * 4), *db = upload(be, (size_t)C * 4);
    int rc = fc_layer_norm_cf_ctx(g_ctx, dx, dx, affine ? dg : NULL, affine ? db : NULL, B, C, T,
                                  1e-5f);
    size_t bad = rc != 0 ? 1 : check_buffer("layer_norm_cf", dx, ref, n);
    if (timing_name && rc == 0)
        TIME_CALL(timing_name, 0, 5, fc_layer_norm_cf_ctx(g_ctx, dx, dx, dg, db, B, C, T, 1e-5f));
    fc_buffer_free(dx); fc_buffer_free(dg); fc_buffer_free(db);
    free(x); free(ref); free(g); free(be);
    return bad;
}

static void test_layer_norm_cf(void)
{
    ASSERT_TRUE(layer_norm_cf_case(1, 512, 510, 1, "layer_norm_cf_512x510") == 0);
    ASSERT_TRUE(layer_norm_cf_case(2, 640, 33, 1, NULL) == 0);
    ASSERT_TRUE(layer_norm_cf_case(1, 7, 300, 0, NULL) == 0);
}

static size_t instance_norm_gb_case(int B, int C, int T, int ld, const char *timing_name)
{
    size_t n = (size_t)B * C * T, ng = (size_t)B * ld;
    float *x = rnd_array(n, 0.1f, 2.0f), *ref = malloc(n * 4);
    float *g = rnd_array(ng, 1.0f, 0.4f), *be = rnd_array(ng, 0.0f, 0.4f);
    fc_ref_instance_norm_gb(x, ref, B, C, T, g, be, ld, 1e-5f);
    fc_buffer *dx = upload(x, n * 4), *dy = upload(NULL, n * 4);
    fc_buffer *dg = upload(g, ng * 4), *db = upload(be, ng * 4);
    int rc = fc_instance_norm_gb_ctx(g_ctx, dx, dy, B, C, T, dg, db, ld, 1e-5f);
    size_t bad = rc != 0 ? 1 : check_buffer("instance_norm_gb", dy, ref, n);
    if (timing_name && rc == 0)
        TIME_CALL(timing_name, 1.0, 5,
                  fc_instance_norm_gb_ctx(g_ctx, dx, dy, B, C, T, dg, db, ld, 1e-5f));
    fc_buffer_free(dx); fc_buffer_free(dy); fc_buffer_free(dg); fc_buffer_free(db);
    free(x); free(ref); free(g); free(be);
    return bad;
}

static void test_instance_norm_gb(void)
{
    ASSERT_TRUE(instance_norm_gb_case(1, 1024, 400, 1024, "in_gb_1024x400") == 0);
    ASSERT_TRUE(instance_norm_gb_case(1, 256, 8000, 256, "in_gb_256x8000") == 0);
    ASSERT_TRUE(instance_norm_gb_case(2, 64, 1000, 80, NULL) == 0);   /* ld > C */
    ASSERT_TRUE(instance_norm_gb_case(1, 30, 100, 30, NULL) == 0);    /* T < block */
}

static size_t transpose_case(int batch, int rows, int cols, const char *timing_name)
{
    size_t n = (size_t)batch * rows * cols;
    float *x = rnd_array(n, 0.0f, 1.0f), *ref = malloc(n * 4);
    fc_ref_transpose(x, ref, batch, rows, cols);
    fc_buffer *dx = upload(x, n * 4), *dy = upload(NULL, n * 4);
    int rc = fc_voc_transpose_ctx(g_ctx, dx, dy, batch, rows, cols);
    size_t bad = rc != 0 ? 1 : check_buffer("voc_transpose", dy, ref, n);
    if (timing_name && rc == 0)
        TIME_CALL(timing_name, 0, 5, fc_voc_transpose_ctx(g_ctx, dx, dy, batch, rows, cols));
    fc_buffer_free(dx); fc_buffer_free(dy);
    free(x); free(ref);
    return bad;
}

static void test_transpose(void)
{
    ASSERT_TRUE(transpose_case(1, 510, 768, "transpose_510x768") == 0);
    ASSERT_TRUE(transpose_case(1, 512, 510, NULL) == 0);
    ASSERT_TRUE(transpose_case(2, 37, 70, NULL) == 0);
    ASSERT_TRUE(transpose_case(3, 1, 33, NULL) == 0);
}

static size_t pad_up_case(int rows, int T, int left, int right, int factor)
{
    size_t no = factor ? (size_t)rows * T * factor : (size_t)rows * (T + left + right);
    float *x = rnd_array((size_t)rows * T, 0.0f, 1.0f), *ref = malloc(no * 4);
    fc_buffer *dx = upload(x, (size_t)rows * T * 4), *dy = upload(NULL, no * 4);
    int rc;
    if (factor) {
        fc_ref_upsample_nearest(x, ref, rows, T, factor);
        rc = fc_voc_upsample_nearest_ctx(g_ctx, dx, dy, rows, T, factor);
    } else {
        fc_ref_pad_reflect(x, ref, rows, T, left, right);
        rc = fc_voc_pad_reflect_ctx(g_ctx, dx, dy, rows, T, left, right);
    }
    size_t bad = rc != 0 ? 1 : check_buffer(factor ? "upsample_nearest" : "pad_reflect", dy, ref, no);
    fc_buffer_free(dx); fc_buffer_free(dy);
    free(x); free(ref);
    return bad;
}

static void test_pad_upsample(void)
{
    ASSERT_TRUE(pad_up_case(128, 7200, 1, 0, 0) == 0);
    ASSERT_TRUE(pad_up_case(3, 10, 4, 5, 0) == 0);
    ASSERT_TRUE(pad_up_case(5, 4, 0, 3, 0) == 0);
    ASSERT_TRUE(pad_up_case(512, 255, 0, 0, 2) == 0);
    ASSERT_TRUE(pad_up_case(7, 13, 0, 0, 3) == 0);
}

static void test_refusals(void)
{
    fc_buffer *a = upload(NULL, 4096), *b = upload(NULL, 4096);
    ASSERT_TRUE(fc_voc_act_ctx(g_ctx, a, b, 16, FC_VA_CLAMP + 1, 0.0f) == -1);   /* bad act */
    ASSERT_TRUE(fc_voc_act_ctx(g_ctx, a, b, 2048, FC_VA_RELU, 0.0f) == -1);    /* too long */
    ASSERT_TRUE(fc_voc_transpose_ctx(g_ctx, a, a, 1, 4, 4) == -1);             /* in place */
    ASSERT_TRUE(fc_voc_pad_reflect_ctx(g_ctx, a, b, 1, 4, 4, 0) == -1);        /* left >= T */
    ASSERT_TRUE(fc_instance_norm_gb_ctx(g_ctx, a, b, 1, 8, 8, a, b, 4, 1e-5f) == -1);   /* ld < C */
    ASSERT_TRUE(fc_voc_upsample_nearest_ctx(g_ctx, a, b, 1, 600, 2) == -1);    /* y too small */
    fc_buffer_free(a); fc_buffer_free(b);
}

int main(void)
{
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_vocoder_available_ctx(g_ctx)) {
        printf("test_vocoder_aux: vocoder kernels not available on device 0 -- FAIL\n");
        return 1;
    }
    printf("test_vocoder_aux: kernels vs C references, bit for bit\n");
    RUN_TEST(act);
    RUN_TEST(axpbz);
    RUN_TEST(layer_norm_cf);
    RUN_TEST(instance_norm_gb);
    RUN_TEST(transpose);
    RUN_TEST(pad_upsample);
    RUN_TEST(refusals);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed ? 1 : 0;
}
