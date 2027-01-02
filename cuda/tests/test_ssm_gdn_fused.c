/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_ssm_gdn_fused.c
 * @brief fc_ssm_gdn_fused_ctx vs the separate one-token GDN launches, byte for byte (ONE K80 die).
 * @status complete
 * @issues none
 * @todo none
 *
 * Reference chain (what a one-token decode ran before): fc_sigmoid (beta), fc_ssm_decay_gate,
 * fc_ssm_conv1d_silu, fc_ssm_qknorm_gqa (+ v copy), fc_ssm_recurrence_seq_ctx at one position,
 * fc_ssm_gated_norm_gate, once per row. n = 1..4 rows, each its own sequence (own recurrent and
 * conv state); both paths start from the same states and run GDN_STEPS tokens in a row (new qkv,
 * alpha, beta, z each token; alpha reaches past 20, the softplus branch). After every token each
 * row's gated output, y, recurrent state and conv state must be byte-identical, and the fused
 * kernel's counters back to zero. Shapes: 8 / 16 and 16 / 32 k / v heads (S 128), sigmoid and
 * silu gates. Then the median time of both paths per step.
 * Red: build the PTX with NVCCFLAGS_EXTRA=-DFC_SSM_GDN_FUSE_RED=1 (q / k divided by the norm
 * instead of multiplied by its reciprocal): this test must FAIL.
 *
 * Build: make USE_CUDA=1 test-ssm-gdn-fused
 */

#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GDN_S 128
#define GDN_STEPS 6
#define GDN_ITERS 41
#define GDN_EPS 1e-6f

static uint32_t g_rng = 0x2545f491u;

static float rndf(float lo, float hi)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    if ((g_rng & 31) == 0)
        return 0.0f;
    return lo + (hi - lo) * (float)(g_rng >> 8) / 16777216.0f;
}

static void fill(float *v, size_t n, float lo, float hi)
{
    for (size_t i = 0; i < n; i++)
        v[i] = rndf(lo, hi);
}

static fc_buffer *up(const float *v, size_t n)
{
    fc_buffer *b = fc_buffer_alloc(n * sizeof(float));
    if (b)
        fc_buffer_from_cpu_n(b, v, n * sizeof(float));
    return b;
}

/* 1 when the two device buffers hold the same bytes (first n floats). */
static int same(fc_buffer *a, fc_buffer *b, size_t n, const char *what, int step)
{
    float *x = malloc(n * sizeof(float)), *y = malloc(n * sizeof(float));
    fc_buffer_to_cpu_n(a, x, n * sizeof(float));
    fc_buffer_to_cpu_n(b, y, n * sizeof(float));
    size_t diff = 0;
    for (size_t i = 0; i < n; i++)
        diff += memcmp(&x[i], &y[i], sizeof(float)) != 0;
    if (diff)
        printf("    step %d %s: %zu of %zu floats differ\n", step, what, diff, n);
    free(x);
    free(y);
    return diff == 0;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

#define GDN_ROWS 4

typedef struct {
    int nk, nv, gs, n;
    size_t key, val, conv;
    fc_buffer *qkv, *cw, *alpha, *dt, *a, *braw, *z, *nw;           /* inputs: n rows */
    fc_buffer *s_ref[GDN_ROWS], *cs_ref[GDN_ROWS], *s_f[GDN_ROWS], *cs_f[GDN_ROWS];
    fc_buffer *conv_out, *qg, *kg, *vg, *gdec, *beta;              /* reference scratch, 1 row */
    fc_buffer *y_ref, *g_ref, *y_f, *g_f, *cnt;                    /* n rows */
} gdn_case;

static fc_buffer *view(fc_buffer *b, size_t row, size_t width)
{
    return fc_buffer_offset_view(b, row * width * sizeof(float));
}

/* The separate launches, row by row, each on its own states (row views of the inputs). */
static void ref_step(fc_cuda_ctx *c, gdn_case *t)
{
    for (int r = 0; r < t->n; r++) {
        fc_buffer *v[6] = { view(t->qkv, r, t->conv), view(t->alpha, r, t->nv),
                            view(t->braw, r, t->nv), view(t->z, r, t->val),
                            view(t->y_ref, r, t->val), view(t->g_ref, r, t->val) };
        fc_buffer_copy_d2d_ctx(c, t->beta, 0, v[2], 0, (size_t)t->nv * sizeof(float));
        fc_sigmoid_ctx(c, t->beta, t->nv);
        fc_ssm_decay_gate_ctx(c, v[1], t->dt, t->a, t->gdec, t->nv);
        fc_ssm_conv1d_silu_ctx(c, v[0], t->cw, t->cs_ref[r], t->conv_out, (int)t->conv, 4);
        fc_ssm_qknorm_gqa_ctx(c, t->conv_out, t->qg, t->kg, t->vg, t->nk, t->nv / t->nk, GDN_S,
                              (int)t->key, (int)t->val, GDN_EPS);
        fc_ssm_recurrence_seq_ctx(c, t->s_ref[r], t->qg, t->kg, t->vg, t->gdec, t->beta, v[4],
                                  t->nv, GDN_S, 1, 1.0f / sqrtf((float)GDN_S), NULL);
        fc_ssm_gated_norm_gate_ctx(c, v[4], t->nw, v[3], v[5], t->nv, GDN_S, GDN_EPS, t->gs);
        for (int i = 0; i < 6; i++)
            fc_buffer_free_view(v[i]);
    }
}

static int fused_step(fc_cuda_ctx *c, gdn_case *t)
{
    fc_ssm_gdn_fused_args a = { .qkv = t->qkv, .conv_w = t->cw, .alpha = t->alpha,
                                .ssm_dt = t->dt, .ssm_a = t->a, .beta_raw = t->braw, .z = t->z,
                                .norm_w = t->nw, .y = t->y_f, .gated = t->g_f, .cnt = t->cnt,
                                .n = t->n, .n_k_heads = t->nk, .n_v_heads = t->nv,
                                .state_size = GDN_S, .conv_kernel = 4, .gate_sigmoid = t->gs,
                                .scale = 1.0f / sqrtf((float)GDN_S), .eps = GDN_EPS };
    for (int r = 0; r < t->n; r++) {
        a.state[r] = t->s_f[r];
        a.conv_state[r] = t->cs_f[r];
    }
    return fc_ssm_gdn_fused_ctx(c, &a);
}

static fc_buffer *up_rnd(float *h, size_t n, float lo, float hi)
{
    fill(h, n, lo, hi);
    return up(h, n);
}

/* New per-token inputs of every row (the same buffers feed both paths). */
static void new_token(gdn_case *t)
{
    const size_t n = (size_t)t->n;
    float *h = malloc(n * t->conv * sizeof(float));
    fill(h, n * t->conv, -3.0f, 3.0f);
    fc_buffer_from_cpu_n(t->qkv, h, n * t->conv * sizeof(float));
    fill(h, n * t->nv, -8.0f, 26.0f);
    fc_buffer_from_cpu_n(t->alpha, h, n * t->nv * sizeof(float));
    fill(h, n * t->nv, -6.0f, 6.0f);
    fc_buffer_from_cpu_n(t->braw, h, n * t->nv * sizeof(float));
    fill(h, n * t->val, -5.0f, 5.0f);
    fc_buffer_from_cpu_n(t->z, h, n * t->val * sizeof(float));
    free(h);
}

static int run_case(int nk, int nv, int gs, int n)
{
    gdn_case t = { .nk = nk, .nv = nv, .gs = gs, .n = n };
    t.key = (size_t)nk * GDN_S;
    t.val = (size_t)nv * GDN_S;
    t.conv = 2 * t.key + t.val;
    const size_t st = t.val * GDN_S, rows = (size_t)n, nc = rows * (size_t)(nk + nv);
    float *h = malloc(st * sizeof(float));
    t.cw = up_rnd(h, t.conv * 4, -0.6f, 0.6f);
    t.dt = up_rnd(h, (size_t)nv, -1.0f, 1.0f);
    t.a = up_rnd(h, (size_t)nv, -2.0f, -0.01f);
    t.nw = up_rnd(h, GDN_S, 0.5f, 1.5f);
    for (int r = 0; r < n; r++) {
        fill(h, t.conv * 3, -2.0f, 2.0f);
        t.cs_ref[r] = up(h, t.conv * 3);
        t.cs_f[r] = up(h, t.conv * 3);
        fill(h, st, -1.0f, 1.0f);
        t.s_ref[r] = up(h, st);
        t.s_f[r] = up(h, st);
    }
    free(h);
    t.qkv = fc_buffer_alloc(rows * t.conv * sizeof(float));
    t.alpha = fc_buffer_alloc(rows * nv * sizeof(float));
    t.braw = fc_buffer_alloc(rows * nv * sizeof(float));
    t.z = fc_buffer_alloc(rows * t.val * sizeof(float));
    t.conv_out = fc_buffer_alloc(t.conv * sizeof(float));
    t.qg = fc_buffer_alloc(t.val * sizeof(float));
    t.kg = fc_buffer_alloc(t.val * sizeof(float));
    t.vg = fc_buffer_alloc(t.val * sizeof(float));
    t.gdec = fc_buffer_alloc((size_t)nv * sizeof(float));
    t.beta = fc_buffer_alloc((size_t)nv * sizeof(float));
    t.y_ref = fc_buffer_alloc(rows * t.val * sizeof(float));
    t.g_ref = fc_buffer_alloc(rows * t.val * sizeof(float));
    t.y_f = fc_buffer_alloc(rows * t.val * sizeof(float));
    t.g_f = fc_buffer_alloc(rows * t.val * sizeof(float));
    t.cnt = fc_buffer_alloc(nc * sizeof(unsigned));
    unsigned *zero = calloc(nc, sizeof(unsigned)), *cn = malloc(nc * sizeof(unsigned));
    fc_buffer_from_cpu_n(t.cnt, zero, nc * sizeof(unsigned));
    fc_cuda_ctx *c = fc_default_ctx();
    int ok = 1;
    for (int step = 0; step < GDN_STEPS && ok; step++) {
        new_token(&t);
        ref_step(c, &t);
        if (fused_step(c, &t) != 0) {
            printf("    fused launch refused\n");
            ok = 0;
            break;
        }
        fc_sync_ctx(c);
        ok &= same(t.g_ref, t.g_f, rows * t.val, "gated", step);
        ok &= same(t.y_ref, t.y_f, rows * t.val, "y", step);
        for (int r = 0; r < n; r++) {
            ok &= same(t.s_ref[r], t.s_f[r], st, "state", step);
            ok &= same(t.cs_ref[r], t.cs_f[r], t.conv * 3, "conv state", step);
        }
        fc_buffer_to_cpu_n(t.cnt, cn, nc * sizeof(unsigned));
        const int zeroed = memcmp(cn, zero, nc * sizeof(unsigned)) == 0;
        if (!zeroed)
            printf("    step %d: counters not back to zero\n", step);
        ok &= zeroed;
    }
    double tr[GDN_ITERS], tf[GDN_ITERS];
    for (int i = 0; ok && i < GDN_ITERS; i++) {   /* timing only (the states keep moving) */
        double t0 = now_s();
        ref_step(c, &t);
        fc_sync_ctx(c);
        tr[i] = now_s() - t0;
        t0 = now_s();
        fused_step(c, &t);
        fc_sync_ctx(c);
        tf[i] = now_s() - t0;
    }
    if (ok) {
        qsort(tr, GDN_ITERS, sizeof tr[0], cmp_d);
        qsort(tf, GDN_ITERS, sizeof tf[0], cmp_d);
    }
    printf("case k %2d v %2d gate %s rows %d: %s | separate %.1f us, fused %.1f us (host-timed, "
           "synced)\n", nk, nv, gs ? "sigmoid" : "silu", n, ok ? "bit-identical" : "DIFFERS",
           ok ? 1e6 * tr[GDN_ITERS / 2] : 0.0, ok ? 1e6 * tf[GDN_ITERS / 2] : 0.0);
    fc_buffer *bufs[] = { t.qkv, t.cw, t.alpha, t.dt, t.a, t.braw, t.z, t.nw, t.conv_out, t.qg,
                          t.kg, t.vg, t.gdec, t.beta, t.y_ref, t.g_ref, t.y_f, t.g_f, t.cnt };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        if (bufs[i])
            fc_buffer_free(bufs[i]);
    for (int r = 0; r < n; r++) {
        fc_buffer_free(t.s_ref[r]);
        fc_buffer_free(t.cs_ref[r]);
        fc_buffer_free(t.s_f[r]);
        fc_buffer_free(t.cs_f[r]);
    }
    free(zero);
    free(cn);
    return ok;
}

int main(void)
{
    if (fc_init() != 0 || !fc_ssm_gdn_fused_available_ctx(fc_default_ctx())) {
        printf("test_ssm_gdn_fused: fused kernel unavailable -- FAIL\n");
        return 1;
    }
    int fails = 0;
    fails += !run_case(8, 16, 1, 1);
    fails += !run_case(8, 16, 0, 1);
    fails += !run_case(16, 32, 1, 1);
    fails += !run_case(4, 16, 1, 1);   /* 4 v heads per k head */
    for (int n = 2; n <= GDN_ROWS; n++)
        fails += !run_case(8, 16, 1, n);
    printf("test_ssm_gdn_fused: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
