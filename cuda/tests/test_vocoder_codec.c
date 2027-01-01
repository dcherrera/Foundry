/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_vocoder_codec.c — a codec transformer / speaker encoder's kernels (cuda_kernels/vocoder_codec.cuh and
 * the SiLU / clamp activations) bit-exact against their C references (cuda/fc_vocoder_ref_codec.c) on ONE K80
 * die, at Qwen3-TTS codec shapes
 *
 * The codec decoder's transformer: 8 layers of 16 heads x 64 over a 325-frame chunk (300 + 25 of left context),
 * RMSNorm over 512, NEOX RoPE theta 10000 from position 0, causal sliding-window(72) attention as a bias; its
 * RVQ dequant (16 codebooks [2048][512] gathered and summed); the speaker encoder's per-channel affine at 512 x
 * 1000; SiLU and clamp; the code predictor's RoPE shape (16 heads x 128 at position 3). Outputs must equal their
 * references bit for bit; times print as @assay metric lines.
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_VOC_RED=N (cuda_kernels/vocoder_ops.cu), N = 19 .. 25 and 27 must
 * fail a case here.
 *
 * Build: make USE_CUDA=1 cuda/tests/test_vocoder_codec (-fno-fast-math -ffp-contract=off).
 */

#include "cuda/tests/vocoder_gpu_util.h"

static void test_act(void)
{
    const size_t n = 1u << 16;
    float *x = rnd_array(n, 0.0f, 30.0f), *ref = malloc(n * 4);
    fc_buffer *dx = upload(x, n * 4), *dy = upload(NULL, n * 4);
    const int acts[2] = { FC_VA_SILU, FC_VA_CLAMP };
    for (int a = 0; a < 2; a++) {
        fc_ref_act(x, ref, n, acts[a], 1.0f);
        ASSERT_TRUE(fc_voc_act_ctx(g_ctx, dx, dy, (int)n, acts[a], 1.0f) == 0);
        ASSERT_TRUE(check_buffer(a ? "clamp" : "silu", dy, ref, n) == 0);
    }
    fc_buffer_free(dx); fc_buffer_free(dy);
    free(x); free(ref);
}

static size_t rms_case(int rows, int dim, int weighted, float scale, const char *timing)
{
    size_t n = (size_t)rows * dim;
    float *x = rnd_array(n, 0.0f, scale), *w = rnd_array((size_t)dim, 1.0f, 0.5f), *ref = malloc(n * 4);
    fc_ref_rms_norm(x, ref, weighted ? w : NULL, rows, dim, 1e-5f);
    fc_buffer *dx = upload(x, n * 4), *dw = upload(w, (size_t)dim * 4);
    int rc = fc_voc_rms_norm_ctx(g_ctx, dx, dx, weighted ? dw : NULL, rows, dim, 1e-5f);
    size_t bad = rc != 0 ? 1 : check_buffer("rms_norm", dx, ref, n);
    if (timing && rc == 0)
        TIME_CALL(timing, 0, 5, fc_voc_rms_norm_ctx(g_ctx, dx, dx, dw, rows, dim, 1e-5f));
    fc_buffer_free(dx); fc_buffer_free(dw);
    free(x); free(w); free(ref);
    return bad;
}

static void test_rms_norm(void)
{
    ASSERT_TRUE(rms_case(325, 512, 1, 2.0f, "rms_norm_325x512") == 0);
    ASSERT_TRUE(rms_case(7, 512, 1, 1e-3f, NULL) == 0);   /* eps matters */
    ASSERT_TRUE(rms_case(3, 1000, 0, 1.0f, NULL) == 0);
    ASSERT_TRUE(rms_case(16 * 2, 128, 1, 1.0f, NULL) == 0);   /* per-head q/k norm rows */
}

static size_t rope_case(int rows, int heads, int dim, int pos0, float theta, const char *timing)
{
    size_t n = (size_t)rows * heads * dim;
    float *x = rnd_array(n, 0.0f, 1.0f), *ref = malloc(n * 4), *inv = malloc((size_t)dim / 2 * 4);
    for (int i = 0; i < dim / 2; i++)
        inv[i] = 1.0f / powf(theta, (float)(2 * i) / (float)dim);
    memcpy(ref, x, n * 4);
    fc_ref_rope_neox(ref, inv, rows, heads, dim, pos0);
    fc_buffer *dx = upload(x, n * 4), *di = upload(inv, (size_t)dim / 2 * 4);
    int rc = fc_voc_rope_neox_ctx(g_ctx, dx, di, rows, heads, dim, pos0);
    size_t bad = rc != 0 ? 1 : check_buffer("rope_neox", dx, ref, n);
    if (timing && rc == 0)
        TIME_CALL(timing, 0, 5, fc_voc_rope_neox_ctx(g_ctx, dx, di, rows, heads, dim, pos0));
    fc_buffer_free(dx); fc_buffer_free(di);
    free(x); free(ref); free(inv);
    return bad;
}

static void test_rope(void)
{
    ASSERT_TRUE(rope_case(325, 16, 64, 0, 10000.0f, "rope_325x16x64") == 0);
    ASSERT_TRUE(rope_case(40, 16, 64, 300, 10000.0f, NULL) == 0);
    ASSERT_TRUE(rope_case(1, 16, 128, 3, 1e6f, NULL) == 0);
}

static void test_gather(void)
{
    const int V = 2048, D = 512, T = 300, CB = 16;
    float *table = rnd_array((size_t)CB * V * D, 0.0f, 1.0f), *ref = calloc((size_t)T * D, 4);
    int *ids = malloc(sizeof(int) * (size_t)CB * T);
    for (int i = 0; i < CB * T; i++)
        ids[i] = (int)((g_rng = g_rng * 1664525u + 1013904223u) % (uint32_t)V);
    fc_buffer *dt = upload(table, (size_t)CB * V * D * 4), *di = upload(ids, sizeof(int) * (size_t)CB * T);
    fc_buffer *dy = upload(NULL, (size_t)T * D * 4);
    int rc = 0;
    for (int c = 0; c < CB; c++) {   /* the RVQ sum: codebook c's rows added in order */
        fc_buffer *tv = fc_buffer_offset_view(dt, (size_t)c * V * D * 4);
        fc_buffer *iv = fc_buffer_offset_view(di, (size_t)c * T * sizeof(int));
        rc |= fc_voc_gather_rows_ctx(g_ctx, tv, V, iv, dy, T, D, c > 0);
        fc_ref_gather_rows(table + (size_t)c * V * D, ids + (size_t)c * T, ref, T, D, c > 0);
        fc_buffer_free_view(tv);
        fc_buffer_free_view(iv);
    }
    ASSERT_TRUE(rc == 0);
    ASSERT_TRUE(check_buffer("gather_rows (16 codebooks summed)", dy, ref, (size_t)T * D) == 0);
    TIME_CALL("gather_rows_300x512", 0, 5, fc_voc_gather_rows_ctx(g_ctx, dt, V, di, dy, T, D, 1));
    fc_buffer_free(dt); fc_buffer_free(di); fc_buffer_free(dy);
    free(table); free(ref); free(ids);
}

static size_t channel_affine_case(int B, int C, int T, int with_scale)
{
    size_t n = (size_t)B * C * T;
    float *x = rnd_array(n, 0.0f, 3.0f), *s = rnd_array((size_t)C, 1.0f, 0.5f), *h = rnd_array((size_t)C, 0.0f, 1.0f);
    float *ref = malloc(n * 4);
    fc_buffer *dx = upload(x, n * 4), *ds = upload(s, (size_t)C * 4), *dh = upload(h, (size_t)C * 4);
    fc_ref_channel_affine(x, ref, with_scale ? s : NULL, h, B, C, T);
    size_t bad = fc_voc_channel_affine_ctx(g_ctx, dx, dx, with_scale ? ds : NULL, dh, B, C, T) == 0
                     ? check_buffer("channel_affine", dx, ref, n) : 1;
    fc_buffer_free(dx); fc_buffer_free(ds); fc_buffer_free(dh);
    free(x); free(s); free(h); free(ref);
    return bad;
}

/* The speaker encoder's, the Oobleck VAE's conv bias (no scale; a row per block) and more rows than a grid's y (the
 * one-value kernel). */
static void test_channel_affine(void)
{
    ASSERT_TRUE(fc_voc_channel_affine_rows_available_ctx(g_ctx));
    ASSERT_TRUE(channel_affine_case(2, 512, 1000, 1) == 0);
    ASSERT_TRUE(channel_affine_case(1, 2048, 30000, 0) == 0);
    ASSERT_TRUE(channel_affine_case(40, 2048, 6, 1) == 0);
}

static size_t attn_case(int heads, int t_q, int t_k, int dim, int window, const char *timing)
{
    size_t ld = (size_t)heads * dim, nb = (size_t)heads * t_q * t_k;
    float *q = rnd_array((size_t)t_q * ld, 0.0f, 1.0f), *k = rnd_array((size_t)t_k * ld, 0.0f, 1.0f);
    float *v = rnd_array((size_t)t_k * ld, 0.0f, 1.0f), *bias = NULL, *ref = malloc((size_t)t_q * ld * 4);
    float *scr = malloc((size_t)t_k * 4);
    if (window > 0) {
        bias = malloc(nb * 4);
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < t_q; i++)
                for (int j = 0; j < t_k; j++)
                    bias[((size_t)h * t_q + i) * t_k + j] = j <= i && j > i - window ? 0.0f : -1e30f;
    }
    float scale = 1.0f / sqrtf((float)dim);
    fc_ref_attn_bias(q, k, v, bias, ref, heads, t_q, t_k, dim, scale, scr);
    fc_buffer *dq = upload(q, (size_t)t_q * ld * 4), *dk = upload(k, (size_t)t_k * ld * 4);
    fc_buffer *dv = upload(v, (size_t)t_k * ld * 4), *db = bias ? upload(bias, nb * 4) : NULL;
    fc_buffer *dout = upload(NULL, (size_t)t_q * ld * 4);
    int rc = fc_voc_attn_bias_ctx(g_ctx, dq, dk, dv, db, dout, heads, t_q, t_k, dim, scale);
    size_t bad = rc != 0 ? 1 : check_buffer("attn_bias", dout, ref, (size_t)t_q * ld);
    if (timing && rc == 0)
        TIME_CALL(timing, 0, 5, fc_voc_attn_bias_ctx(g_ctx, dq, dk, dv, db, dout, heads, t_q, t_k, dim, scale));
    fc_buffer_free(dq); fc_buffer_free(dk); fc_buffer_free(dv); fc_buffer_free(db); fc_buffer_free(dout);
    free(q); free(k); free(v); free(bias); free(ref); free(scr);
    return bad;
}

static void test_attn_bias(void)
{
    ASSERT_TRUE(attn_case(16, 325, 325, 64, 72, "attn_causal72_325x16x64") == 0);
    ASSERT_TRUE(attn_case(16, 40, 40, 64, 72, NULL) == 0);
    ASSERT_TRUE(attn_case(2, 9, 300, 64, 0, NULL) == 0);   /* no bias, t_q != t_k */
    ASSERT_TRUE(attn_case(4, 17, 17, 128, 5, NULL) == 0);
}

static void test_refusals(void)
{
    fc_buffer *a = upload(NULL, 4096), *b = upload(NULL, 4096);
    ASSERT_TRUE(fc_voc_act_ctx(g_ctx, a, b, 16, FC_VA_CLAMP + 1, 0.0f) == -1);
    ASSERT_TRUE(fc_voc_rms_norm_ctx(g_ctx, a, b, NULL, 2, 1024, 1e-5f) == -1);           /* too long */
    ASSERT_TRUE(fc_voc_rope_neox_ctx(g_ctx, a, b, 1, 1, 7, 0) == -1);                    /* odd dim */
    ASSERT_TRUE(fc_voc_gather_rows_ctx(g_ctx, a, 4, b, a, 1, 4, 0) == -1);               /* y aliases table */
    ASSERT_TRUE(fc_voc_attn_bias_ctx(g_ctx, a, a, a, NULL, a, 1, 2, 2, 8, 1.0f) == -1);  /* out aliases */
    ASSERT_TRUE(fc_voc_attn_bias_ctx(g_ctx, a, a, a, NULL, b, 1, 1, 2049, 4, 1.0f) == -1);   /* t_k too long */
    fc_buffer_free(a); fc_buffer_free(b);
}

int main(void)
{
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_vocoder_available_ctx(g_ctx)) {
        printf("test_vocoder_codec: vocoder kernels not available on device 0 -- FAIL\n");
        return 1;
    }
    printf("test_vocoder_codec: kernels vs C references, bit for bit\n");
    RUN_TEST(act);
    RUN_TEST(rms_norm);
    RUN_TEST(rope);
    RUN_TEST(gather);
    RUN_TEST(channel_affine);
    RUN_TEST(attn_bias);
    RUN_TEST(refusals);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed ? 1 : 0;
}
