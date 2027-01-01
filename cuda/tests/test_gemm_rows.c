/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_gemm_rows.c — the row-invariant prefill kernels (gemm_rows.cu) on ONE K80 die.
 *
 * GEMM (fc_gemm_nt_ctx, F32 and BF16 weights): sampled entries of every case equal the C reference (fmaf over k in
 * order from 0) bit for bit, at M = 1, 7, 64, 65, 190, 300 and edge N; and each sampled row of a big launch equals
 * the same row run alone (M = 1) and at another place of another launch, bit for bit. The tail tile (the last
 * M % 64 <= 32 rows in 16-row tiles): M = 96, 97, 135, 150 against the reference, and a whole 135-row output equal
 * with the tail on and off (FC_GEMM_TAIL=0); timed on and off at M = 135, 150, 196. Timed at the Qwen3-1.7B
 * decoder's shapes (q 2048x2048, kv 1024x2048, gate/up 6144x2048, down 2048x6144) against fc_widen_bf16 + cuBLAS
 * SGEMM (the path it replaces), as @assay metric lines (ms, TFLOPS).
 *
 * Attention (fc_attn_prefill_qt_ctx, head_dim 128, 16 q heads on 8 kv heads): every output is within 2e-5 of a
 * double reference (relative to the largest |v|), and a prefill of n rows at pos0 equals the same rows split into
 * two launches (k rows at pos0, then n - k at pos0 + k) and the rows one at a time, bit for bit. Timed at n = 190,
 * pos0 = 700 against fc_attn_flash_prefill.
 *
 * The step's per-row kernels a batched step shares across sequences: fc_matvec_bf16_nx rows (n = 2..9, 32) equal
 * fc_matvec_bf16 of each row alone, and fc_rms_norm_nx rows equal fc_rms_norm alone, bit for bit.
 *
 * Red proof: build with -DFC_GEMM_RED=1 (the GEMM drops a k step: the reference check fails) or =2 (the causal
 * bound one short: the attention check fails), which needs the PTX rebuilt with the same flag
 * (cuda/tests/run_gemm_rows_gate.sh does both).
 *
 * Build: make USE_CUDA=1 cuda/tests/test_gemm_rows
 * Run:   CUDA_VISIBLE_DEVICES=<die> ./cuda/tests/test_gemm_rows [quick]
 * Last line: "RESULT gate=PASS|FAIL".
 */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "cuda/fc_cuda.h"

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

static uint32_t g_rng = 0x9E3779B9u;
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
    void *p = malloc(n ? n : 1);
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

static float bf16_f(uint16_t h)
{
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* The reference: fmaf over k in order from 0.0f, one accumulator (the kernel's contract). */
static float ref_dot(const float *a, const float *w, int K)
{
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc = fmaf(a[k], w[k], acc);
    return acc;
}

static int same(float x, float y)
{
    return memcmp(&x, &y, 4) == 0;
}

/* One GEMM case: M rows, N x K weight (BF16 when bf16, else F32). */
static void gemm_case(int M, int N, int K, int bf16)
{
    size_t esize = bf16 ? 2 : 4, stride = (size_t)K * esize;
    float *a = xmalloc((size_t)M * K * 4), *wf = xmalloc((size_t)N * K * 4), *c = xmalloc((size_t)M * N * 4);
    unsigned char *wb = xmalloc((size_t)N * stride);
    for (size_t i = 0; i < (size_t)M * K; i++)
        a[i] = frand(-2, 2);
    for (size_t i = 0; i < (size_t)N * K; i++) {
        float v = frand(-0.1f, 0.1f);
        if (bf16) {
            uint32_t u;
            memcpy(&u, &v, 4);
            uint16_t h = (uint16_t)(u >> 16);
            memcpy(wb + i * 2, &h, 2);
            wf[i] = bf16_f(h);
        } else {
            memcpy(wb + i * 4, &v, 4);
            wf[i] = v;
        }
    }
    fc_buffer *ba = up(a, (size_t)M * K * 4), *bw = up(wb, (size_t)N * stride), *bc = up(NULL, (size_t)M * N * 4);
    int rc = fc_gemm_nt_ctx(g_ctx, ba, bw, bc, M, N, K, (int)stride, bf16);
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(bc, c, (size_t)M * N * 4);
    size_t checks = (size_t)M * N <= 4096 ? (size_t)M * N : 4096, bad = 0;
    for (size_t s = 0; rc == 0 && s < checks; s++) {
        size_t i = checks == (size_t)M * N ? s : rnd32() % ((uint32_t)M * (uint32_t)N);
        if (s == 0 && checks != (size_t)M * N)
            i = (size_t)M * N - 1;   /* the last row and column: the tile edges */
        int m = (int)(i / (size_t)N), n = (int)(i % (size_t)N);
        bad += !same(c[i], ref_dot(a + (size_t)m * K, wf + (size_t)n * K, K));
    }
    /* Row invariance: rows alone (M = 1) and moved (row r at row 0 of a 3-row launch). */
    size_t moved_bad = 0;
    float *one = xmalloc((size_t)N * 4);
    fc_buffer *b1 = up(NULL, (size_t)3 * K * 4), *c1 = up(NULL, (size_t)3 * N * 4);
    for (int t = 0; rc == 0 && t < 3; t++) {
        int r = t == 0 ? M - 1 : (int)(rnd32() % (uint32_t)M), rows = t == 2 ? 3 : 1;
        fc_buffer_from_cpu_n(b1, a + (size_t)r * K, (size_t)K * 4);
        if (rows == 3) {   /* two other rows after it */
            fc_buffer_from_cpu_at(b1, (size_t)K * 4, a, (size_t)K * 4);
            fc_buffer_from_cpu_at(b1, (size_t)2 * K * 4, a + (size_t)(M / 2) * K, (size_t)K * 4);
        }
        rc = fc_gemm_nt_ctx(g_ctx, b1, bw, c1, rows, N, K, (int)stride, bf16);
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(c1, one, (size_t)N * 4);
        for (int n = 0; n < N; n++)
            moved_bad += !same(one[n], c[(size_t)r * N + n]);
    }
    int ok = rc == 0 && bad == 0 && moved_bad == 0;
    printf("%s gemm_nt %s M=%d N=%d K=%d: %zu of %zu differ from the reference, %zu row values differ alone%s\n",
           ok ? "ok  " : "FAIL", bf16 ? "bf16" : "f32", M, N, K, bad, checks, moved_bad, rc ? " (refused)" : "");
    g_fail += !ok;
    fc_buffer_free(ba), fc_buffer_free(bw), fc_buffer_free(bc), fc_buffer_free(b1), fc_buffer_free(c1);
    free(a), free(wf), free(c), free(wb), free(one);
}

/* A whole M-row BF16 output with the tail tile on and off (FC_GEMM_TAIL=0): the same bits. */
static void tail_same(int M, int N, int K)
{
    size_t stride = (size_t)K * 2, nc = (size_t)M * N;
    float *a = xmalloc((size_t)M * K * 4), *c0 = xmalloc(nc * 4), *c1 = xmalloc(nc * 4);
    unsigned char *wb = xmalloc((size_t)N * stride);
    for (size_t i = 0; i < (size_t)M * K; i++)
        a[i] = frand(-2, 2);
    for (size_t i = 0; i < (size_t)N * K; i++) {
        uint16_t h = (uint16_t)(0x3c00 + (rnd32() & 0x7ff) + ((rnd32() & 1) << 15));
        memcpy(wb + i * 2, &h, 2);
    }
    fc_buffer *ba = up(a, (size_t)M * K * 4), *bw = up(wb, (size_t)N * stride), *bc = up(NULL, nc * 4);
    int rc = fc_gemm_nt_ctx(g_ctx, ba, bw, bc, M, N, K, (int)stride, 1);
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(bc, c0, nc * 4);
    setenv("FC_GEMM_TAIL", "0", 1);
    rc |= fc_gemm_nt_ctx(g_ctx, ba, bw, bc, M, N, K, (int)stride, 1);
    unsetenv("FC_GEMM_TAIL");
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(bc, c1, nc * 4);
    size_t bad = 0;
    for (size_t i = 0; i < nc; i++)
        bad += !same(c0[i], c1[i]);
    int ok = rc == 0 && bad == 0;
    printf("%s gemm_nt bf16 M=%d N=%d K=%d tail on vs off: %zu of %zu differ\n", ok ? "ok  " : "FAIL", M, N, K, bad,
           nc);
    g_fail += !ok;
    fc_buffer_free(ba), fc_buffer_free(bw), fc_buffer_free(bc);
    free(a), free(c0), free(c1), free(wb);
}

/* Time the BF16 GEMM against widen + cuBLAS SGEMM at one decoder shape. */
static void gemm_time(const char *tile, const char *name, int M, int N, int K)
{
    size_t stride = (size_t)K * 2;
    unsigned char *wb = xmalloc((size_t)N * stride);
    float *a = xmalloc((size_t)M * K * 4);
    for (size_t i = 0; i < (size_t)N * K; i++) {
        uint16_t h = (uint16_t)(0x3c00 + (rnd32() & 0x3ff));
        memcpy(wb + i * 2, &h, 2);
    }
    for (size_t i = 0; i < (size_t)M * K; i++)
        a[i] = frand(-1, 1);
    fc_buffer *ba = up(a, (size_t)M * K * 4), *bw = up(wb, (size_t)N * stride), *bc = up(NULL, (size_t)M * N * 4);
    fc_buffer *wf = up(NULL, (size_t)N * K * 4);
    const int reps = 10;
    fc_gemm_nt_ctx(g_ctx, ba, bw, bc, M, N, K, (int)stride, 1);
    fc_sync_ctx(g_ctx);
    double t0 = now_s();
    for (int r = 0; r < reps; r++)
        fc_gemm_nt_ctx(g_ctx, ba, bw, bc, M, N, K, (int)stride, 1);
    fc_sync_ctx(g_ctx);
    double ours = (now_s() - t0) * 1e3 / reps;
    double theirs = -1;
    if (fc_widen_bf16_available_ctx(g_ctx)) {
        fc_widen_bf16_ctx(g_ctx, bw, wf, N, K, (int)stride);
        fc_sgemm_nt_ctx(g_ctx, ba, wf, bc, M, N, K);
        fc_sync_ctx(g_ctx);
        t0 = now_s();
        for (int r = 0; r < reps; r++) {
            fc_widen_bf16_ctx(g_ctx, bw, wf, N, K, (int)stride);
            fc_sgemm_nt_ctx(g_ctx, ba, wf, bc, M, N, K);
        }
        fc_sync_ctx(g_ctx);
        theirs = (now_s() - t0) * 1e3 / reps;
    }
    double tf = 2.0 * M * N * K / (ours * 1e9);
    printf("time gemm_nt_bf16 %s %s M=%d: %.3f ms (%.2f TFLOPS); widen + sgemm %.3f ms\n", tile, name, M, ours, tf,
           theirs);
    printf("@assay metric step=0 gemm_bf16_%s_%s_m%d_ms=%.3f\n", tile, name, M, ours);
    printf("@assay metric step=0 gemm_bf16_%s_%s_m%d_tflops=%.3f\n", tile, name, M, tf);
    printf("@assay metric step=0 widen_sgemm_%s_m%d_ms=%.3f\n", name, M, theirs);
    fc_buffer_free(ba), fc_buffer_free(bw), fc_buffer_free(bc), fc_buffer_free(wf);
    free(wb), free(a);
}

/* A batched step's shared kernels, row by row against the one-row kernels. */
static void nx_case(void)
{
    const int rows = 4096, cols = 2048, ns[9] = { 2, 3, 4, 5, 7, 8, 9, 16, 32 };
    size_t stride = (size_t)cols * 2;
    unsigned char *wb = xmalloc((size_t)rows * stride);
    float *x = xmalloc((size_t)32 * cols * 4), *y = xmalloc((size_t)32 * rows * 4), *y1 = xmalloc((size_t)rows * 4);
    float *g = xmalloc((size_t)cols * 4);
    for (size_t i = 0; i < (size_t)rows * cols; i++) {
        uint16_t h = (uint16_t)(0x3c00 + (rnd32() & 0x7ff) + ((rnd32() & 1) << 15));
        memcpy(wb + i * 2, &h, 2);
    }
    for (size_t i = 0; i < (size_t)32 * cols; i++)
        x[i] = frand(-2, 2);
    for (int i = 0; i < cols; i++)
        g[i] = frand(0.5f, 1.5f);
    fc_buffer *bw = up(wb, (size_t)rows * stride), *bx = up(x, (size_t)32 * cols * 4), *by = up(NULL, (size_t)32 * rows * 4);
    fc_buffer *b1 = up(NULL, (size_t)cols * 4), *o1 = up(NULL, (size_t)rows * 4), *bg = up(g, (size_t)cols * 4);
    size_t bad = 0;
    for (int t = 0; t < 9; t++) {
        int n = ns[t];
        fc_matvec_bf16_nx_ctx(g_ctx, bw, bx, by, rows, cols, (int)stride, n);
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(by, y, (size_t)n * rows * 4);
        for (int r = 0; r < n; r++) {
            fc_buffer_from_cpu_n(b1, x + (size_t)r * cols, (size_t)cols * 4);
            fc_matvec_bf16_ctx(g_ctx, bw, b1, o1, rows, cols, (int)stride);
            fc_sync_ctx(g_ctx);
            fc_buffer_to_cpu_n(o1, y1, (size_t)rows * 4);
            for (int i = 0; i < rows; i++)
                bad += !same(y1[i], y[(size_t)r * rows + i]);
        }
    }
    printf("%s matvec_bf16_nx rows (n 2-32) vs fc_matvec_bf16 alone: %zu differ\n", bad ? "FAIL" : "ok  ", bad);
    g_fail += bad != 0;
    size_t nbad = 0;
    fc_rms_norm_nx_ctx(g_ctx, bx, bg, by, cols, 1e-6f, 32);
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(by, y, (size_t)32 * cols * 4);
    for (int r = 0; r < 32; r++) {
        fc_buffer_from_cpu_n(b1, x + (size_t)r * cols, (size_t)cols * 4);
        fc_rms_norm_ctx(g_ctx, b1, bg, o1, cols, 1e-6f);
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(o1, y1, (size_t)cols * 4);
        for (int i = 0; i < cols; i++)
            nbad += !same(y1[i], y[(size_t)r * cols + i]);
    }
    printf("%s rms_norm_nx rows vs fc_rms_norm alone: %zu differ\n", nbad ? "FAIL" : "ok  ", nbad);
    g_fail += nbad != 0;
    fc_buffer_free(bw), fc_buffer_free(bx), fc_buffer_free(by), fc_buffer_free(b1), fc_buffer_free(o1);
    fc_buffer_free(bg);
    free(wb), free(x), free(y), free(y1), free(g);
}

#define HD 128
#define NH 16
#define NKV 8

/* out[t] for q row t at position pos0 + t, in double. */
static void attn_ref(const float *q, const float *k, const float *v, int cap, int pos0, int n, float scale, double *out)
{
    int G = NH / NKV;
    double *s = xmalloc((size_t)(pos0 + n) * sizeof(double));
    for (int t = 0; t < n; t++)
        for (int h = 0; h < NH; h++) {
            const float *qv = q + ((size_t)t * NH + h) * HD;
            int kvh = h / G, len = pos0 + t + 1;
            double mx = -1e300, sum = 0.0;
            for (int j = 0; j < len; j++) {
                double d = 0.0;
                for (int e = 0; e < HD; e++)
                    d += (double)qv[e] * k[((size_t)kvh * cap + j) * HD + e];
                s[j] = d * scale;
                mx = s[j] > mx ? s[j] : mx;
            }
            for (int j = 0; j < len; j++)
                sum += (s[j] = exp(s[j] - mx));
            for (int e = 0; e < HD; e++) {
                double o = 0.0;
                for (int j = 0; j < len; j++)
                    o += s[j] * v[((size_t)kvh * cap + j) * HD + e];
                out[((size_t)t * NH + h) * HD + e] = o / sum;
            }
        }
    free(s);
}

static void attn_case(int pos0, int n, int split, int timing)
{
    int cap = 1024;
    float scale = 1.0f / sqrtf((float)HD);
    size_t nq = (size_t)n * NH * HD, nkv = (size_t)NKV * cap * HD;
    float *q = xmalloc(nq * 4), *k = xmalloc(nkv * 4), *v = xmalloc(nkv * 4), *o = xmalloc(nq * 4);
    float *o2 = xmalloc(nq * 4), *o1 = xmalloc(nq * 4);
    for (size_t i = 0; i < nq; i++)
        q[i] = frand(-2, 2);
    for (size_t i = 0; i < nkv; i++) {
        k[i] = frand(-2, 2);
        v[i] = frand(-1, 1);
    }
    fc_buffer *bq = up(q, nq * 4), *bk = up(k, nkv * 4), *bv = up(v, nkv * 4), *bo = up(NULL, nq * 4);
    int rc = fc_attn_prefill_qt_ctx(g_ctx, bq, bk, bv, bo, NH, NKV, HD, cap, pos0, n, scale);
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(bo, o, nq * 4);
    double *ref = xmalloc(nq * sizeof(double)), worst = 0.0;
    attn_ref(q, k, v, cap, pos0, n, scale, ref);
    for (size_t i = 0; i < nq; i++) {
        double e = fabs(o[i] - ref[i]);
        worst = e > worst || isnan(o[i]) ? (isnan(o[i]) ? 1e9 : e) : worst;
    }
    /* The same rows in two launches, then one at a time. */
    size_t row = (size_t)NH * HD;
    fc_buffer *sq = up(NULL, nq * 4), *so = up(NULL, nq * 4);
    int parts[2][2] = { { 0, split }, { split, n - split } };
    for (int p = 0; rc == 0 && p < 2; p++) {
        if (parts[p][1] <= 0)
            continue;
        fc_buffer_from_cpu_n(sq, q + parts[p][0] * row, (size_t)parts[p][1] * row * 4);
        rc = fc_attn_prefill_qt_ctx(g_ctx, sq, bk, bv, so, NH, NKV, HD, cap, pos0 + parts[p][0], parts[p][1], scale);
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(so, o2 + parts[p][0] * row, (size_t)parts[p][1] * row * 4);
    }
    for (int t = 0; rc == 0 && t < n; t++) {
        fc_buffer_from_cpu_n(sq, q + t * row, row * 4);
        rc = fc_attn_prefill_qt_ctx(g_ctx, sq, bk, bv, so, NH, NKV, HD, cap, pos0 + t, 1, scale);
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(so, o1 + t * row, row * 4);
    }
    size_t d2 = 0, d1 = 0;
    for (size_t i = 0; i < nq; i++) {
        d2 += !same(o2[i], o[i]);
        d1 += !same(o1[i], o[i]);
    }
    int ok = rc == 0 && worst <= 2e-5 && d2 == 0 && d1 == 0;
    printf("%s attn_prefill_qt pos0=%d n=%d: worst error %.3g vs double; split at %d: %zu differ; one row at a "
           "time: %zu differ%s\n", ok ? "ok  " : "FAIL", pos0, n, worst, split, d2, d1, rc ? " (refused)" : "");
    g_fail += !ok;
    if (timing && rc == 0) {
        const int reps = 20;
        double t0 = now_s();
        for (int r = 0; r < reps; r++)
            fc_attn_prefill_qt_ctx(g_ctx, bq, bk, bv, bo, NH, NKV, HD, cap, pos0, n, scale);
        fc_sync_ctx(g_ctx);
        double ours = (now_s() - t0) * 1e3 / reps;
        t0 = now_s();
        for (int r = 0; r < reps; r++)
            fc_attn_flash_prefill_ctx(g_ctx, bq, bk, bv, bo, NH, NKV, HD, cap, pos0, n, 0, 0, scale);
        fc_sync_ctx(g_ctx);
        double theirs = (now_s() - t0) * 1e3 / reps;
        printf("time attn_prefill_qt pos0=%d n=%d: %.3f ms; flash_prefill %.3f ms\n", pos0, n, ours, theirs);
        printf("@assay metric step=0 attn_qt_p%d_n%d_ms=%.3f\n", pos0, n, ours);
        printf("@assay metric step=0 attn_flash_p%d_n%d_ms=%.3f\n", pos0, n, theirs);
    }
    fc_buffer_free(bq), fc_buffer_free(bk), fc_buffer_free(bv), fc_buffer_free(bo), fc_buffer_free(sq);
    fc_buffer_free(so);
    free(q), free(k), free(v), free(o), free(o2), free(o1), free(ref);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    int quick = argc > 1 && strcmp(argv[1], "quick") == 0;
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_gemm_rows_available_ctx(g_ctx)) {
        printf("RESULT gate=FAIL (no device or no gemm_rows module)\n");
        return 1;
    }
    const int Ms[6] = { 1, 7, 64, 65, 190, 300 };
    const char *tiles[2] = { "small", "wide" };
    for (int t = 0; t < 2; t++) {
        setenv("FC_GEMM_TILE", tiles[t], 1);
        printf("tile %s\n", tiles[t]);
        for (int i = 0; i < 6; i++) {
            gemm_case(Ms[i], 2048, 2048, 1);
            gemm_case(Ms[i], 68, 48, i % 2);   /* N and K past one tile, N not a multiple of 64 */
        }
        gemm_case(190, 6144, 2048, 1);
        gemm_case(190, 2048, 6144, 1);
        gemm_case(65, 1024, 2048, 0);
    }
    unsetenv("FC_GEMM_TILE");
    const int Mtail[4] = { 96, 97, 135, 150 };
    for (int i = 0; i < 4; i++) {
        gemm_case(Mtail[i], 2048, 2048, 1);
        gemm_case(Mtail[i], 68, 48, i % 2);
    }
    tail_same(135, 2048, 2048);
    nx_case();
    attn_case(0, 37, 16, 0);
    attn_case(5, 70, 33, 0);
    attn_case(700, 190, 101, !quick);
    if (!quick) {
        const int Mt[6] = { 16, 32, 64, 128, 256, 512 };
        const char *tt[3] = { "small", "wide", "auto" };
        for (int t = 0; t < 3; t++) {
            if (t < 2)
                setenv("FC_GEMM_TILE", tt[t], 1);
            else
                unsetenv("FC_GEMM_TILE");
            printf("tile %s\n", tt[t]);
            for (int i = 0; i < 6; i++) {
                gemm_time(tt[t], "q", Mt[i], 2048, 2048);
                gemm_time(tt[t], "kv", Mt[i], 1024, 2048);
                gemm_time(tt[t], "gate", Mt[i], 6144, 2048);
                gemm_time(tt[t], "down", Mt[i], 2048, 6144);
            }
        }
        attn_case(100, 94, 50, 1);
        const int Mtt[3] = { 135, 150, 196 };
        const char *tail[2] = { "tail", "notail" };
        for (int t = 0; t < 2; t++) {
            if (t == 1)
                setenv("FC_GEMM_TAIL", "0", 1);
            for (int i = 0; i < 3; i++) {
                gemm_time(tail[t], "q", Mtt[i], 2048, 2048);
                gemm_time(tail[t], "kv", Mtt[i], 1024, 2048);
                gemm_time(tail[t], "gate", Mtt[i], 6144, 2048);
                gemm_time(tail[t], "down", Mtt[i], 2048, 6144);
            }
            unsetenv("FC_GEMM_TAIL");
        }
    }
    fc_cuda_ctx_free(g_ctx);
    printf("RESULT gate=%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
