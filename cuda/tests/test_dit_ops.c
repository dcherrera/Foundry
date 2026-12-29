/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_dit_ops.c — the DiT / VAE kernels (cuda_kernels/dit_ops.cu, the general im2col in
 * audio_encoder.cu) against their C references, bit for bit, at a 6B single-stream DiT's and
 * a 16-channel VAE's shapes on ONE K80 die, and each kernel's time (ms, GB/s) as @assay
 * metric lines.
 *
 * Shapes: rows T = 1,280 / 2,560 / 4,352 (512^2, 768^2, 1024^2 plus caption) x 3,840 (DiT
 * width), the FFN at 10,240 through a fused [T][2F] gate|up buffer, RoPE over 30 heads of
 * 128, GroupNorm (32 groups, eps 1e-6, + SiLU) and upsample at the decoder's
 * channels x resolutions up to 128 x 1024^2, im2col for 3x3 s1 and the s2 (0,1,0,1)
 * downsample, and one im2col call split into many launches (both row orders, 2 images).
 * The GEMM path (Q8_0 dequant + cuBLAS) is cuda/tests/test_dit_gemm.c.
 *
 * Red proof: cuda/tests/run_dit_gate.sh rebuilds dit_ops.ptx with -DFC_DIT_RED=1..8 (and
 * audio_encoder.ptx with -DFC_ENC_RED=3 and 9 for im2col); each build must end "gate=FAIL".
 *
 * Build: make USE_CUDA=1 cuda/tests/test_dit_ops (no fast-math, no FMA contraction).
 * Run:   CUDA_VISIBLE_DEVICES=<die> ./cuda/tests/test_dit_ops [quick]
 *        (quick: small shapes, for the red builds)
 * Last line: "RESULT gate=PASS|FAIL".
 */
#define _POSIX_C_SOURCE 200809L

#include "cuda/fc_cuda.h"
#include "cuda/fc_dit_ref.h"
#include "cuda/fc_encoder_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fail;
static fc_cuda_ctx *g_ctx;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint32_t g_rng = 0x1B873593u;
static float frand(float lo, float hi)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return lo + (hi - lo) * (float)(g_rng >> 8) / 16777216.0f;
}

static float *host_rand(size_t n, float lo, float hi)
{
    float *p = malloc(n * sizeof(float));
    if (!p) {
        fprintf(stderr, "out of host memory (%zu floats)\n", n);
        exit(2);
    }
    for (size_t i = 0; i < n; i++)
        p[i] = frand(lo, hi);
    return p;
}

static fc_buffer *up(const void *src, size_t bytes)
{
    fc_buffer *b = fc_buffer_alloc_ctx(g_ctx, bytes);
    if (!b) {
        fprintf(stderr, "device alloc of %zu bytes failed\n", bytes);
        exit(2);
    }
    if (src)
        fc_buffer_from_cpu_n(b, src, bytes);
    return b;
}

/* GPU buffer vs host reference, bitwise, in 64 MB pieces; reports the first difference. */
static void expect_same(const char *what, fc_buffer *got, const float *want, size_t n)
{
    const size_t piece = 16u << 20;
    float *tmp = malloc(sizeof(float) * piece);
    size_t bad = 0, first = (size_t)-1;
    for (size_t off = 0; off < n; off += piece) {
        size_t m = n - off < piece ? n - off : piece;
        fc_buffer_to_cpu_at(got, tmp, off * sizeof(float), m * sizeof(float));
        for (size_t i = 0; i < m; i++)
            if (memcmp(&tmp[i], &want[off + i], sizeof(float))) {
                if (first == (size_t)-1)
                    first = off + i;
                bad++;
            }
    }
    if (bad) {
        float g;
        fc_buffer_to_cpu_at(got, &g, first * sizeof(float), sizeof(float));
        printf("FAIL %-34s %zu / %zu differ, first [%zu] gpu %.9g ref %.9g\n", what, bad, n,
               first, g, want[first]);
        g_fail++;
    } else {
        printf("ok   %-34s %zu floats bit-identical\n", what, n);
    }
    free(tmp);
}

/* Time fn over reps launches (after one warm-up) and print GB/s for bytes moved per launch. */
#define TIME_IT(name, bytes, reps, call)                                                    \
    do {                                                                                   \
        call;                                                                              \
        fc_sync_ctx(g_ctx);                                                                \
        double t0_ = now_s();                                                              \
        for (int r_ = 0; r_ < (reps); r_++)                                                \
            call;                                                                          \
        fc_sync_ctx(g_ctx);                                                                \
        double ms_ = (now_s() - t0_) * 1e3 / (reps);                                       \
        printf("@assay metric step=0 %s_ms=%.4f\n", name, ms_);                            \
        printf("@assay metric step=0 %s_gbs=%.2f\n", name, (double)(bytes) / ms_ / 1e6);   \
    } while (0)

static void test_rows(int T, int timing)
{
    const int D = 3840, F = 10240;
    char nm[64];
    size_t n = (size_t)T * D;
    float *x = host_rand(n, -4, 4), *y = host_rand(n, -4, 4), *r = malloc(sizeof(float) * n);
    float *sc = host_rand(D, -1, 1), *sh = host_rand(D, -1, 1), *g = host_rand(D, -3, 3);
    fc_buffer *bx = up(x, n * 4), *by = up(y, n * 4), *bo = up(NULL, n * 4);
    fc_buffer *bsc = up(sc, D * 4), *bsh = up(sh, D * 4), *bg = up(g, D * 4);

    fc_ref_modulate_nx(x, sc, NULL, r, T, D, D, D);
    fc_modulate_nx_ctx(g_ctx, bx, bsc, NULL, bo, T, D, D, D);
    snprintf(nm, sizeof nm, "modulate T=%d", T);
    expect_same(nm, bo, r, n);
    fc_ref_modulate_nx(x, sc, sh, r, T, D, D, D);
    fc_modulate_nx_ctx(g_ctx, bx, bsc, bsh, bo, T, D, D, D);
    snprintf(nm, sizeof nm, "modulate+shift T=%d", T);
    expect_same(nm, bo, r, n);
    for (int use_tanh = 0; use_tanh <= 1; use_tanh++) {
        memcpy(r, x, n * 4);
        fc_ref_gated_add_nx(r, g, y, T, D, D, D, use_tanh);
        fc_buffer_from_cpu_n(bo, x, n * 4);
        fc_gated_add_nx_ctx(g_ctx, bo, bg, by, T, D, D, D, use_tanh);
        snprintf(nm, sizeof nm, "gated_add tanh=%d T=%d", use_tanh, T);
        expect_same(nm, bo, r, n);
    }
    if (timing) {
        snprintf(nm, sizeof nm, "modulate_t%d", T);
        TIME_IT(nm, n * 8, 20, fc_modulate_nx_ctx(g_ctx, bx, bsc, NULL, bo, T, D, D, D));
        snprintf(nm, sizeof nm, "gated_add_tanh_t%d", T);
        TIME_IT(nm, n * 12, 20, fc_gated_add_nx_ctx(g_ctx, bo, bg, by, T, D, D, D, 1));
    }
    fc_buffer_free(bx), fc_buffer_free(by), fc_buffer_free(bo);
    fc_buffer_free(bsc), fc_buffer_free(bsh), fc_buffer_free(bg);
    free(x), free(y), free(r), free(sc), free(sh), free(g);

    /* SwiGLU over a fused [T][2F] gate|up buffer */
    size_t nab = (size_t)T * 2 * F, no = (size_t)T * F;
    float *ab = host_rand(nab, -8, 8), *ro = malloc(sizeof(float) * no);
    fc_buffer *bab = up(ab, nab * 4), *bout = up(NULL, no * 4);
    fc_buffer *bb = fc_buffer_offset_view(bab, (size_t)F * 4);
    fc_ref_swiglu_nx(ab, ab + F, ro, T, F, 2 * F, F);
    fc_swiglu_nx_ctx(g_ctx, bab, bb, bout, T, F, 2 * F, F);
    snprintf(nm, sizeof nm, "swiglu T=%d F=%d", T, F);
    expect_same(nm, bout, ro, no);
    if (timing) {
        snprintf(nm, sizeof nm, "swiglu_t%d", T);
        TIME_IT(nm, no * 12, 10, fc_swiglu_nx_ctx(g_ctx, bab, bb, bout, T, F, 2 * F, F));
    }
    fc_buffer_free_view(bb), fc_buffer_free(bab), fc_buffer_free(bout);
    free(ab), free(ro);
}

/* RoPE over 30 heads of 128 with the DiT's 3-axis table (32 / 48 / 48, theta 256). */
static void test_rope3(int T, int timing)
{
    const int H = 30, HD = 128, half = 64, ld = 3 * H * HD;   /* q of a fused qkv row */
    const int axes[3] = { 32, 48, 48 };
    int cap = 256, side = 1;
    while ((side + 2) * (side + 2) + cap <= T)
        side += 2;
    int *pos = malloc(sizeof(int) * T * 3);
    for (int r = 0; r < T; r++) {
        int img = r < side * side;
        pos[r * 3] = img ? cap + 1 : r - side * side + 1;
        pos[r * 3 + 1] = img ? r / side : 0;
        pos[r * 3 + 2] = img ? r % side : 0;
    }
    float *ct = malloc(sizeof(float) * T * half), *st = malloc(sizeof(float) * T * half);
    fc_ref_rope3_table(pos, T, axes, 256.0, ct, st);
    size_t n = (size_t)T * ld;
    float *x = host_rand(n, -3, 3), *r = malloc(sizeof(float) * n);
    fc_buffer *bx = up(x, n * 4), *bc = up(ct, (size_t)T * half * 4), *bs = up(st, (size_t)T * half * 4);
    char nm[64];
    for (int inter = 0; inter <= 1; inter++) {
        memcpy(r, x, n * 4);
        fc_ref_rope3_apply(r, ct, st, T, H, HD, ld, inter);
        fc_buffer_from_cpu_n(bx, x, n * 4);
        fc_rope3_apply_ctx(g_ctx, bx, bc, bs, T, H, HD, ld, inter);
        snprintf(nm, sizeof nm, "rope3 interleaved=%d T=%d", inter, T);
        expect_same(nm, bx, r, n);
    }
    if (timing) {
        snprintf(nm, sizeof nm, "rope3_t%d", T);
        TIME_IT(nm, (size_t)T * H * HD * 8, 20,
                fc_rope3_apply_ctx(g_ctx, bx, bc, bs, T, H, HD, ld, 1));
    }
    fc_buffer_free(bx), fc_buffer_free(bc), fc_buffer_free(bs);
    free(pos), free(ct), free(st), free(x), free(r);
}

static void test_group_norm(int C, int H, int W, int G, int timing)
{
    int HW = H * W;
    size_t n = (size_t)C * HW;
    float *x = host_rand(n, -2, 3), *gm = host_rand(C, 0.5f, 1.5f), *bt = host_rand(C, -0.5f, 0.5f);
    float *r = malloc(sizeof(float) * n);
    fc_buffer *bx = up(x, n * 4), *by = up(NULL, n * 4), *bg = up(gm, C * 4), *bb = up(bt, C * 4);
    fc_buffer *scr = up(NULL, fc_group_norm_scratch_bytes(C, HW, G));
    char nm[64];
    for (int silu = 0; silu <= 1; silu++) {
        fc_ref_group_norm(x, gm, bt, r, C, HW, G, 1e-6f, silu);
        fc_group_norm_ctx(g_ctx, bx, bg, bb, by, C, HW, G, 1e-6f, silu, scr);
        snprintf(nm, sizeof nm, "group_norm silu=%d %dx%dx%d G=%d", silu, C, H, W, G);
        expect_same(nm, by, r, n);
    }
    if (timing) {
        snprintf(nm, sizeof nm, "group_norm_silu_c%d_%d", C, H);
        TIME_IT(nm, n * 12, 5, fc_group_norm_ctx(g_ctx, bx, bg, bb, by, C, HW, G, 1e-6f, 1, scr));
    }
    fc_buffer_free(bx), fc_buffer_free(by), fc_buffer_free(bg), fc_buffer_free(bb);
    fc_buffer_free(scr);
    free(x), free(gm), free(bt), free(r);
}

static void test_upsample(int C, int H, int W, int timing)
{
    size_t n = (size_t)C * H * W, no = n * 4;
    float *x = host_rand(n, -1, 1), *r = malloc(sizeof(float) * no);
    fc_buffer *bx = up(x, n * 4), *by = up(NULL, no * 4);
    fc_ref_upsample2x_nearest(x, r, C, H, W);
    fc_upsample2x_nearest_ctx(g_ctx, bx, by, C, H, W);
    char nm[64];
    snprintf(nm, sizeof nm, "upsample2x %dx%dx%d", C, H, W);
    expect_same(nm, by, r, no);
    if (timing) {
        snprintf(nm, sizeof nm, "upsample2x_c%d_%d", C, H);
        TIME_IT(nm, no * 4 + n * 4, 5, fc_upsample2x_nearest_ctx(g_ctx, bx, by, C, H, W));
    }
    fc_buffer_free(bx), fc_buffer_free(by);
    free(x), free(r);
}

/* im2col for the VAE: 3x3 s1 pad 1 and the s2 (0,1,0,1) downsample, in two row chunks. */
static void test_im2col(int C, int H, int W, int stride)
{
    int pt = stride == 1 ? 1 : 0, pb = 1;
    int ho = (H + pt + pb - 3) / stride + 1, wo = (W + pt + pb - 3) / stride + 1;
    int split = ho / 3;
    size_t n = (size_t)C * H * W, ncol = (size_t)ho * wo * C * 9;
    float *x = host_rand(n, -1, 1), *r = malloc(sizeof(float) * ncol);
    fc_buffer *bx = up(x, n * 4), *bcol = up(NULL, ncol * 4);
    fc_ref_im2col_3x3(x, r, 1, C, H, W, C * H * W, H * W, W, 1, 0, stride, pt, pt, 0, ho, wo);
    size_t first = (size_t)split * wo * C * 9;
    fc_buffer *tail = fc_buffer_offset_view(bcol, first * 4);
    fc_im2col_ex_shape s = { { 1, C, H, W, C * H * W, H * W, W, 1, 0 }, stride, pt, pb, pt, pb,
                             0, split };
    fc_im2col_3x3_ctx(g_ctx, bx, bcol, &s);
    s.ho0 = split;
    s.n_ho = 0;   /* through the last row */
    fc_im2col_3x3_ctx(g_ctx, bx, tail, &s);
    char nm[64];
    snprintf(nm, sizeof nm, "im2col s%d %dx%dx%d (2 chunks)", stride, C, H, W);
    expect_same(nm, bcol, r, ncol);
    fc_buffer_free_view(tail), fc_buffer_free(bx), fc_buffer_free(bcol);
    free(x), free(r);
}

/* One im2col call split into launches of 7 col rows (the chunk limit set to 7 rows + 5
 * elements): rows past the first launch must land at their own place. s1 pad 1, B images. */
static void test_im2col_launches(int B, int C, int H, int W, int order)
{
    size_t n = (size_t)B * C * H * W, ncol = (size_t)B * H * W * C * 9;
    float *x = host_rand(n, -1, 1), *r = malloc(sizeof(float) * ncol);
    fc_buffer *bx = up(x, n * 4), *bcol = up(NULL, ncol * 4);
    fc_ref_im2col_3x3(x, r, B, C, H, W, C * H * W, H * W, W, 1, order, 1, 1, 1, 0, H, W);
    fc_im2col_ex_shape s = { { B, C, H, W, C * H * W, H * W, W, 1, order }, 1, 1, 1, 1, 1, 0, 0 };
    size_t prev = fc_im2col_chunk_elems_set((size_t)C * 9 * 7 + 5);
    int rc = fc_im2col_3x3_ctx(g_ctx, bx, bcol, &s);
    fc_im2col_chunk_elems_set(prev);
    char nm[64];
    snprintf(nm, sizeof nm, "im2col %d launches B%d order %d %dx%dx%d", (B * H * W + 6) / 7, B,
             order, C, H, W);
    if (rc != 0) {
        printf("FAIL %s: rc %d\n", nm, rc);
        g_fail = 1;
    }
    expect_same(nm, bcol, r, ncol);
    fc_buffer_free(bx), fc_buffer_free(bcol);
    free(x), free(r);
}

int main(int argc, char **argv)
{
    int quick = argc > 1 && strcmp(argv[1], "quick") == 0;
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_dit_available_ctx(g_ctx) || !fc_encoder_available_ctx(g_ctx)) {
        printf("RESULT gate=FAIL (no device or DiT / encoder module)\n");
        return 1;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    /* quick: the red builds. Each red is a local math change; random data shows most at any
     * shape, but the unfused GroupNorm variance changes the output of only ~2 groups in 32,
     * so its case has one group per channel (512 groups: 27-46 of them differ, 20 seeds). */
    if (quick) {
        test_rows(64, 0);
        test_rope3(64, 0);
        test_group_norm(64, 64, 64, 32, 0);
        test_group_norm(512, 32, 32, 512, 0);
        test_upsample(64, 16, 16, 0);
    } else {
        const int Ts[3] = { 1280, 2560, 4352 };
        for (int i = 0; i < 3; i++) {
            test_rows(Ts[i], 1);
            test_rope3(Ts[i], 1);
        }
        /* decoder levels at 1024^2 (latent 128^2): 512 @ 128^2 / 256^2 / 512^2,
         * 256 @ 512^2, 128 @ 1024^2; upsample 512 @ 128, 256; 256 @ 512 */
        test_group_norm(512, 128, 128, 32, 1);
        test_group_norm(512, 256, 256, 32, 1);
        test_group_norm(256, 512, 512, 32, 1);
        test_group_norm(128, 1024, 1024, 32, 1);
        test_group_norm(512, 32, 32, 512, 0);   /* the red builds' case */
        test_upsample(512, 128, 128, 1);
        test_upsample(512, 256, 256, 1);
        test_upsample(256, 512, 512, 1);
    }
    test_im2col(128, 96, 80, 1);
    test_im2col(128, 96, 80, 2);
    test_im2col(16, 128, 128, 1);
    test_im2col_launches(2, 5, 13, 11, 0);
    test_im2col_launches(2, 5, 13, 11, 1);
    fc_cuda_ctx_free(g_ctx);
    printf("RESULT gate=%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
