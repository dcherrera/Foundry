/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_dit_attn.c — the general bidirectional attention (fc_attn_bidir_ctx, kernel in
 * cuda_kernels/encoder_attn_window.cuh) against fc_ref_attn_bidir, bit for bit, on ONE K80
 * die, plus its time (ms, TFLOPS) as @assay metric lines.
 *
 * Cases:
 *   dit   head dim 128, 30 heads, T = 1,280 / 2,560 / 4,352, rows with the stride of a fused
 *         [T][3 x 3,840] qkv buffer, no mask (a 6B single-stream DiT); T = 1,280 with a key mask
 *   vae   head dim 512, 1 head, T = 4,096 / 9,216 / 16,384 (a VAE's mid-block attention)
 *   gqa   head dim 128, 16 q / 8 kv heads, n = 3,000: full, sliding radius 128, and cross
 *         over 2,400 cached keys
 *   win   head dim 64, windows of 104 through fc_attn_bidir_ctx and the old
 *         fc_attn_window_bidir_ctx (same bits)
 * Full-window cases compare sampled query rows (each query is independent; the reference runs
 * them one at a time); radius and window cases compare every row.
 *
 * Red proof: cuda/tests/run_dit_gate.sh rebuilds audio_encoder.ptx with -DFC_ENC_RED=4 (exp),
 * 6 (mask ignored), 7 (radius key range short), 8 (butterfly level dropped); each must end
 * "gate=FAIL".
 *
 * Build: make USE_CUDA=1 cuda/tests/test_dit_attn
 * Run:   CUDA_VISIBLE_DEVICES=<die> ./cuda/tests/test_dit_attn [quick]
 * Last line: "RESULT gate=PASS|FAIL".
 */
#define _POSIX_C_SOURCE 200809L

#include "cuda/fc_cuda.h"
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

static uint32_t g_rng = 0xC2B2AE35u;
static uint32_t rnd32(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static float *host_rand(size_t n, float amp)
{
    float *p = malloc(n * sizeof(float));
    if (!p) {
        fprintf(stderr, "out of host memory\n");
        exit(2);
    }
    for (size_t i = 0; i < n; i++)
        p[i] = amp * ((float)(rnd32() >> 8) / 8388608.0f - 1.0f);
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

typedef struct {
    const char *name;
    fc_attn_bidir_shape s;
    const unsigned char *mask;   /* NULL: none */
    const int *cu;               /* windows (cu_q = cu_k), NULL: one */
    int n_win;
    int samples;                 /* 0: every row */
    double vis_keys;             /* visible keys per query (for TFLOPS) */
} attn_case;

/* Reference rows for case c: every row, or `samples` rows (row 0, the last, random). */
static int pick_rows(const attn_case *c, int *rows)
{
    int n = c->samples ? c->samples : c->s.n_q;
    for (int i = 0; i < n; i++)
        rows[i] = !c->samples ? i : i == 0 ? 0 : i == 1 ? c->s.n_q - 1
                                                         : (int)(rnd32() % (uint32_t)c->s.n_q);
    return n;
}

static void run_case(const attn_case *c, int reps)
{
    const fc_attn_bidir_shape *s = &c->s;
    int D = s->head_dim;
    size_t nq = (size_t)s->n_q * s->ld_q, nk = (size_t)s->n_k * s->ld_k;
    size_t nv = (size_t)s->n_k * s->ld_v, no = (size_t)s->n_q * s->ld_out;
    float *q = host_rand(nq, 1.5f), *k = host_rand(nk, 1.5f), *v = host_rand(nv, 2.0f);
    float *got = malloc(sizeof(float) * no), *ref = malloc(sizeof(float) * no);
    fc_buffer *bq = up(q, nq * 4), *bk = up(k, nk * 4), *bv = up(v, nv * 4), *bo = up(NULL, no * 4);
    fc_buffer *bm = c->mask ? up(c->mask, (size_t)s->n_k) : NULL;
    fc_buffer *bcu = c->cu ? up(c->cu, sizeof(int) * (size_t)(c->n_win + 1)) : NULL;
    if (fc_attn_bidir_ctx(g_ctx, bq, bk, bv, bo, s, bm, bcu, bcu, c->n_win) != 0) {
        printf("FAIL %-28s launch refused\n", c->name);
        g_fail++;
        goto out;
    }
    fc_buffer_to_cpu_n(bo, got, no * 4);
    int *rows = malloc(sizeof(int) * (size_t)s->n_q), n = pick_rows(c, rows);
    if (!c->samples) {
        fc_ref_attn_bidir(q, k, v, ref, s, c->mask, c->cu, c->cu, c->n_win);
    } else {   /* one query at a time: full window, no radius */
        fc_attn_bidir_shape one = *s;
        one.n_q = 1;
        for (int i = 0; i < n; i++)
            fc_ref_attn_bidir(q + (size_t)rows[i] * s->ld_q, k, v,
                              ref + (size_t)rows[i] * s->ld_out, &one, c->mask, NULL, NULL, 1);
    }
    size_t bad = 0, checked = 0;
    int first = -1;
    for (int i = 0; i < n; i++)
        for (int e = 0; e < s->n_heads * D; e++, checked++) {
            size_t at = (size_t)rows[i] * s->ld_out + e;
            if (memcmp(&got[at], &ref[at], 4)) {
                bad++;
                if (first < 0)
                    first = rows[i];
            }
        }
    if (bad) {
        printf("FAIL %-28s %zu / %zu differ (first row %d)\n", c->name, bad, checked, first);
        g_fail++;
    } else {
        printf("ok   %-28s %zu floats over %d rows bit-identical\n", c->name, checked, n);
    }
    free(rows);
    if (reps > 0) {
        double t0 = now_s();
        for (int r = 0; r < reps; r++)
            fc_attn_bidir_ctx(g_ctx, bq, bk, bv, bo, s, bm, bcu, bcu, c->n_win);
        fc_sync_ctx(g_ctx);
        double ms = (now_s() - t0) * 1e3 / reps;
        double tf = 4.0 * s->n_q * c->vis_keys * D * s->n_heads / (ms * 1e9);
        printf("@assay metric step=0 attn_%s_ms=%.3f\n", c->name, ms);
        printf("@assay metric step=0 attn_%s_tflops=%.3f\n", c->name, tf);
    }
out:
    fc_buffer_free(bq), fc_buffer_free(bk), fc_buffer_free(bv), fc_buffer_free(bo);
    if (bm)
        fc_buffer_free(bm);
    if (bcu)
        fc_buffer_free(bcu);
    free(q), free(k), free(v), free(got), free(ref);
}

/* Rows with the stride of a fused [T][3 x 3,840] qkv buffer. Z-Image attends every token (no
 * mask at batch 1); the masked case (caption pad rows at the end + 8 in the middle) covers the
 * key-mask path. */
static void dit_case(int T, int masked, int quick)
{
    const int H = 30, D = 128, ld = 3 * H * D;
    unsigned char *mask = NULL;
    int n_masked = 0;
    if (masked) {
        mask = malloc((size_t)T);
        for (int j = 0; j < T; j++) {
            mask[j] = !(j >= T - 24 || (j >= 500 && j < 508));
            n_masked += !mask[j];
        }
    }
    char name[40];
    snprintf(name, sizeof name, "dit_d128_t%d%s", T, masked ? "_masked" : "");
    attn_case c = { name, { H, H, D, T, T, ld, ld, ld, H * D, 0, 0, 0.08838834764f }, mask,
                    NULL, 1, quick ? 24 : 96, (double)(T - n_masked) };
    run_case(&c, masked ? 0 : 3);
    free(mask);
}

static void vae_case(int T, int quick)
{
    char name[32];
    snprintf(name, sizeof name, "vae_d512_t%d", T);
    attn_case c = { name, { 1, 1, 512, T, T, 512, 512, 512, 512, 0, 0, 0.04419417382f }, NULL,
                    NULL, 1, quick ? 12 : 48, (double)T };
    run_case(&c, 2);
}

static void gqa_cases(int quick)
{
    const int n = quick ? 600 : 3000, nk = quick ? 480 : 2400;
    char nf[32], ns[32], nc[40];
    snprintf(nf, sizeof nf, "gqa16_8_full_n%d", n);
    snprintf(ns, sizeof ns, "gqa16_8_r128_n%d", n);
    snprintf(nc, sizeof nc, "gqa16_8_cross_%dx%d", n, nk);
    attn_case full = { nf, { 16, 8, 128, n, n, 16 * 128, 8 * 128, 8 * 128, 16 * 128, 0, 0,
                                0.08838834764f },
                       NULL, NULL, 1, quick ? 16 : 64, (double)n };
    run_case(&full, 3);
    attn_case slide = { ns, { 16, 8, 128, n, n, 16 * 128, 8 * 128, 8 * 128, 16 * 128, 128, 0,
                                 0.08838834764f },
                        NULL, NULL, 1, 0, 257.0 };
    run_case(&slide, 3);
    attn_case cross = { nc, { 16, 8, 128, n, nk, 16 * 128, 8 * 128, 8 * 128, 16 * 128, 0, 0,
                                 0.08838834764f },
                        NULL, NULL, 1, quick ? 16 : 64, (double)nk };
    run_case(&cross, 3);
}

/* Windows of 104 (+ a short last one), head dim 64: the general entry against the reference,
 * and the old entry against the general one. */
static void window_case(void)
{
    const int H = 14, n_win = 9, T = 8 * 104 + 37, ld = 3 * H * 64;
    int cu[10];
    for (int w = 0; w <= n_win; w++)
        cu[w] = w < n_win ? w * 104 : T;
    attn_case c = { "win_d64_104", { H, H, 64, T, T, ld, ld, ld, H * 64, 0, 104, 0.125f },
                    NULL, cu, n_win, 0, 104.0 };
    run_case(&c, 0);

    float *qkv = host_rand((size_t)T * ld, 1.5f);
    fc_buffer *b = up(qkv, (size_t)T * ld * 4), *o1 = up(NULL, (size_t)T * H * 64 * 4);
    fc_buffer *o2 = up(NULL, (size_t)T * H * 64 * 4), *bcu = up(cu, sizeof cu);
    fc_buffer *bk = fc_buffer_offset_view(b, (size_t)H * 64 * 4);
    fc_buffer *bv = fc_buffer_offset_view(b, (size_t)2 * H * 64 * 4);
    fc_attn_window_bidir_ctx(g_ctx, b, bk, bv, o1, ld, H * 64, bcu, n_win, H, 0.125f);
    fc_attn_bidir_ctx(g_ctx, b, bk, bv, o2, &c.s, NULL, bcu, bcu, n_win);
    size_t no = (size_t)T * H * 64;
    float *a1 = malloc(no * 4), *a2 = malloc(no * 4);
    fc_buffer_to_cpu_n(o1, a1, no * 4);
    fc_buffer_to_cpu_n(o2, a2, no * 4);
    int same = memcmp(a1, a2, no * 4) == 0;
    printf("%s old fc_attn_window_bidir_ctx == fc_attn_bidir_ctx at head dim 64\n",
           same ? "ok  " : "FAIL");
    g_fail += !same;
    fc_buffer_free_view(bk), fc_buffer_free_view(bv);
    fc_buffer_free(b), fc_buffer_free(o1), fc_buffer_free(o2), fc_buffer_free(bcu);
    free(qkv), free(a1), free(a2);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    int quick = argc > 1 && strcmp(argv[1], "quick") == 0;
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_encoder_available_ctx(g_ctx)) {
        printf("RESULT gate=FAIL (no device or encoder module)\n");
        return 1;
    }
    const int dit_T[3] = { 1280, 2560, 4352 }, vae_T[3] = { 4096, 9216, 16384 };
    for (int i = 0; i < (quick ? 1 : 3); i++)   /* quick (the red builds): the smallest */
        dit_case(dit_T[i], 0, quick);
    dit_case(1280, 1, quick);
    for (int i = 0; i < (quick ? 1 : 3); i++)
        vae_case(vae_T[i], quick);
    gqa_cases(quick);
    window_case();
    fc_cuda_ctx_free(g_ctx);
    printf("RESULT gate=%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
