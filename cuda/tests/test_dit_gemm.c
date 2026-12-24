/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_dit_gemm.c — the GEMM path of a 6B DiT on ONE K80 die: a Q8_0 weight dequantised to
 * an f32 scratch (fc_q8_0_to_f32_rows_ctx, bit-exact against fc_ref_q8_0_to_f32_rows), then
 * cuBLAS SGEMM (fc_sgemm_nt_ctx). cuBLAS keeps its own reduction order, so SGEMM is not
 * bit-exact: on sampled entries against a double dot product, the error divided by
 * sum |a_k w_k| must stay under K * 2^-24 (the worst-case bound of a float dot product);
 * the worst ratio found is printed in those units. Times (ms, TFLOPS) go out as @assay
 * metric lines.
 *
 * Shapes (rows = tokens T, DiT width 3,840, FFN 10,240): q/k/v/out 3,840 x 3,840, gate|up
 * fused 20,480 x 3,840, down 3,840 x 10,240 at T = 1,280 / 2,560 / 4,352; a VAE 3x3 conv as
 * weights [128][1,152] x col [65,536][1,152].
 *
 * Red proof: cuda/tests/run_dit_gate.sh (FC_DIT_RED=7 breaks the dequant). Argument "red"
 * compares SGEMM against the double product of a weight with one entry changed; it must
 * fail.
 *
 * Build: make USE_CUDA=1 cuda/tests/test_dit_gemm
 * Run:   CUDA_VISIBLE_DEVICES=<die> ./cuda/tests/test_dit_gemm [quick|red]
 * Last line: "RESULT gate=PASS|FAIL".
 */
#define _POSIX_C_SOURCE 200809L

#include "cuda/fc_cuda.h"
#include "cuda/fc_dit_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fail, g_red;
static fc_cuda_ctx *g_ctx;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint32_t g_rng = 0x85EBCA6Bu;
static uint32_t rnd32(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static float frand(float lo, float hi)
{
    return lo + (hi - lo) * (float)(rnd32() >> 8) / 16777216.0f;
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) {
        fprintf(stderr, "out of host memory (%zu bytes)\n", n);
        exit(2);
    }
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

/* A Q8_0 weight [rows][cols] as GGUF blocks, d in [2^-10, 2^-9) (weights up to ~0.25). */
static unsigned char *make_q8(int rows, int cols)
{
    size_t nb = (size_t)rows * (cols / 32);
    unsigned char *w = xmalloc(nb * 34);
    for (size_t b = 0; b < nb; b++) {
        unsigned short h = (unsigned short)(0x1400 + (rnd32() % 0x0400));   /* d in [2^-10, 2^-9) */
        w[b * 34] = (unsigned char)(h & 0xFF);
        w[b * 34 + 1] = (unsigned char)(h >> 8);
        for (int i = 0; i < 32; i++)
            w[b * 34 + 2 + i] = (unsigned char)(rnd32() & 0xFF);
    }
    return w;
}

/* Dequant bit-exact, then SGEMM C[T][N] = A[T][K] x W[N][K]^T checked and timed. */
static void gemm_case(const char *name, int T, int N, int K, int timing)
{
    unsigned char *wq = make_q8(N, K);
    size_t nw = (size_t)N * K, na = (size_t)T * K, nc = (size_t)T * N;
    float *wref = xmalloc(nw * 4), *a = xmalloc(na * 4), *wgot = xmalloc(nw * 4);
    for (size_t i = 0; i < na; i++)
        a[i] = frand(-3, 3);
    fc_ref_q8_0_to_f32_rows(wq, wref, N, K);
    fc_buffer *bq = up(wq, (size_t)N * (K / 32) * 34), *bw = up(NULL, nw * 4);
    fc_buffer *ba = up(a, na * 4), *bc = up(NULL, nc * 4);
    fc_q8_0_to_f32_rows_ctx(g_ctx, bq, bw, N, K);
    fc_buffer_to_cpu_n(bw, wgot, nw * 4);
    size_t bad = 0;
    for (size_t i = 0; i < nw; i++)
        bad += memcmp(&wgot[i], &wref[i], 4) != 0;
    printf("%s q8_0_to_f32 %s %dx%d: %zu differ\n", bad ? "FAIL" : "ok  ", name, N, K, bad);
    g_fail += bad != 0;

    fc_sgemm_nt_ctx(g_ctx, ba, bw, bc, T, N, K);
    if (g_red)
        wref[(size_t)7 * K + 11] += 0.5f;   /* red: the check's weight differs from the GPU's */
    double worst = 0.0;
    for (int s = 0; s < 4000; s++) {
        int i = (int)(rnd32() % (uint32_t)T), j = (int)(rnd32() % (uint32_t)N);
        if (s == 0)
            i = 3, j = 7;
        float got;
        fc_buffer_to_cpu_at(bc, &got, ((size_t)i * N + j) * 4, 4);
        double dot = 0.0, mag = 0.0;
        for (int k = 0; k < K; k++) {
            double p = (double)a[(size_t)i * K + k] * wref[(size_t)j * K + k];
            dot += p;
            mag += fabs(p);
        }
        double ratio = fabs(got - dot) / (mag * K * 0x1p-24);
        worst = ratio > worst ? ratio : worst;
    }
    printf("%s sgemm_nt %s T=%d N=%d K=%d: worst error %.4f of the K*2^-24 bound\n",
           worst <= 1.0 ? "ok  " : "FAIL", name, T, N, K, worst);
    g_fail += worst > 1.0;
    printf("@assay metric step=0 sgemm_%s_t%d_err_of_bound=%.5f\n", name, T, worst);
    if (timing) {
        double t0 = now_s();
        for (int r = 0; r < 5; r++)
            fc_q8_0_to_f32_rows_ctx(g_ctx, bq, bw, N, K);
        fc_sync_ctx(g_ctx);
        double dq_ms = (now_s() - t0) * 1e3 / 5;
        t0 = now_s();
        for (int r = 0; r < 5; r++)
            fc_sgemm_nt_ctx(g_ctx, ba, bw, bc, T, N, K);
        fc_sync_ctx(g_ctx);
        double mm_ms = (now_s() - t0) * 1e3 / 5;
        double tflops = 2.0 * T * N * K / (mm_ms * 1e9);
        printf("@assay metric step=0 dequant_%s_ms=%.3f\n", name, dq_ms);
        printf("@assay metric step=0 sgemm_%s_t%d_ms=%.3f\n", name, T, mm_ms);
        printf("@assay metric step=0 sgemm_%s_t%d_tflops=%.3f\n", name, T, tflops);
    }
    fc_buffer_free(bq), fc_buffer_free(bw), fc_buffer_free(ba), fc_buffer_free(bc);
    free(wq), free(wref), free(a), free(wgot);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    int quick = argc > 1 && strcmp(argv[1], "quick") == 0;
    g_red = argc > 1 && strcmp(argv[1], "red") == 0;
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_dit_available_ctx(g_ctx) || !fc_encoder_available_ctx(g_ctx)) {
        printf("RESULT gate=FAIL (no device or DiT / encoder module)\n");
        return 1;
    }
    const int Ts[3] = { 1280, 2560, 4352 };
    for (int i = quick || g_red ? 2 : 0; i < 3; i++) {
        gemm_case("qkvo", Ts[i], 3840, 3840, 1);
        if (!g_red) {
            gemm_case("gateup", Ts[i], 20480, 3840, 1);
            gemm_case("down", Ts[i], 3840, 10240, 1);
        }
    }
    if (!g_red) {
        /* a VAE 3x3 conv at 128 channels over a 64-row chunk of 1024^2: weights x col */
        gemm_case("vaeconv", 128, 65536, 1152, 1);
    }
    fc_cuda_ctx_free(g_ctx);
    printf("RESULT gate=%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
