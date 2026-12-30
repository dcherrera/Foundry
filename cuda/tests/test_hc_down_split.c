/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_hc_down_split.c
 * @brief fc_hc_set_down_split_ctx: a one-token lanes-layout mixer with launch 1 split by stream
 *        against the fused launch (ONE K80 die).
 * @status complete
 * @issues none
 * @todo none
 *
 * At Qwen4's shape (n_embd 2048, 4 streams, low rank 256; Q8_0 lanes layout): the attention
 * mixer (combine first, inject rows), the same without the combine, and the head mixer (no
 * inject rows). X_out and xn must be the fused call's bytes (the split keeps each stream's
 * norm); lo, inject and m must be within 1e-5 of it (max |split - fused| / max |fused|), and
 * some of their bytes must differ (else the split did not run: a PTX without its kernels falls
 * back to the fused launch). Also prints us per mixer call, fused vs split. The fused kernel is
 * checked against the CPU reference in test_hyper_conn. Red: build hyper_conn with
 * -DFC_HC_RED=9 (the sum drops the last stream's partial): lo must miss the bound.
 *
 * Build: make USE_CUDA=1 test-hc-down-split
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define E 2048
#define HC 4
#define LR 256
#define HCD (HC * E)
#define TOL 1e-5f

static uint32_t rng_state = 2463534242u;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float rnd(void) { return ((float)(int)(rng() % 20001) - 10000.0f) * 1e-4f; }

/* Random GGUF Q8_0 rows (fp16 d in [2^-14, 2^-10), random codes) in the lanes layout. */
static fc_buffer *q8l_rows(size_t rows, size_t cols, int *stride)
{
    const size_t rb = cols / 32 * 34, nb = rows * (cols / 32);
    uint8_t *q = malloc(rows * rb), *t = malloc(rows * rb);
    fc_buffer *b = NULL;
    for (size_t i = 0; q && i < nb; i++) {
        uint16_t d = (uint16_t)(0x0400 + rng() % 0x1000);
        memcpy(q + 34 * i, &d, 2);
        for (int j = 0; j < 32; j++)
            q[34 * i + 2 + j] = (uint8_t)rng();
    }
    if (q && t && fc_hc_q8l_pack(q, t, rows, cols, rb) == 0)
        b = fc_buffer_from_ptr(t, rows * rb);
    *stride = (int)rb;
    free(q);
    free(t);
    return b;
}

static fc_buffer *f32_buf(size_t n, float base, float scale)
{
    float *x = malloc(n * sizeof(float));
    fc_buffer *b = NULL;
    if (x) {
        for (size_t i = 0; i < n; i++)
            x[i] = base + scale * rnd();
        b = fc_buffer_from_ptr(x, n * sizeof(float));
    }
    free(x);
    return b;
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* One mixer's buffers and its outputs read back. */
typedef struct {
    fc_hc_weights w;
    fc_buffer *dj, *X, *y, *injp, *Xo, *m, *inj, *xn, *lo;
    float Xo_h[HCD], xn_h[HCD], m_h[E], lo_h[LR], inj_h[HC];
} mixer;

static int mixer_make(mixer *mx, int with_y, int with_inject)
{
    int ds = 0, us = 0;
    memset(mx, 0, sizeof(*mx));
    mx->dj = q8l_rows((size_t)LR + (with_inject ? HC : 0), HCD, &ds);
    fc_buffer *up = q8l_rows(HCD, LR, &us);
    fc_buffer *gamma = f32_buf(HCD, 1.0f, 0.5f);
    if (!mx->dj || !up || !gamma)
        return -1;
    mx->w = (fc_hc_weights){ gamma, mx->dj,
                             with_inject ? fc_buffer_offset_view(mx->dj, (size_t)LR * ds) : NULL,
                             up, FC_HC_WTYPE_Q8_0_LANES, ds, us };
    mx->X = f32_buf(HCD, 0.0f, 1.0f);
    mx->y = with_y ? f32_buf(E, 0.0f, 1.0f) : NULL;
    mx->injp = with_y ? f32_buf(HC, 0.0f, 2.0f) : NULL;
    mx->Xo = with_y ? fc_buffer_alloc(HCD * sizeof(float)) : NULL;
    mx->m = fc_buffer_alloc(E * sizeof(float));
    mx->inj = with_inject ? fc_buffer_alloc(HC * sizeof(float)) : NULL;
    mx->xn = fc_buffer_alloc(HCD * sizeof(float));
    mx->lo = fc_buffer_alloc(LR * sizeof(float));
    return mx->X && mx->m && mx->xn && mx->lo && (!with_y || (mx->y && mx->injp && mx->Xo)) &&
                   (!with_inject || (mx->w.inject && mx->inj))
               ? 0
               : -1;
}

static void mixer_free(mixer *mx)
{
    if (mx->w.inject)
        fc_buffer_free_view(mx->w.inject);
    fc_buffer *b[] = { mx->w.gamma, mx->w.up, mx->dj, mx->X, mx->y, mx->injp, mx->Xo, mx->m,
                       mx->inj, mx->xn, mx->lo };
    for (size_t i = 0; i < sizeof(b) / sizeof(b[0]); i++)
        fc_buffer_free(b[i]);
}

static int mixer_call(fc_cuda_ctx *ctx, mixer *mx)
{
    const fc_hc_dims d = { E, HC, LR, 1e-6f };
    const fc_hc_io io = { mx->X, mx->y, mx->injp, mx->Xo, mx->m, mx->inj, mx->xn, mx->lo };
    return fc_hc_mix_ctx(ctx, &d, &mx->w, &io, 1);
}

static void mixer_read(mixer *mx)
{
    if (mx->Xo)
        fc_buffer_to_cpu_n(mx->Xo, mx->Xo_h, sizeof(mx->Xo_h));
    fc_buffer_to_cpu_n(mx->xn, mx->xn_h, sizeof(mx->xn_h));
    fc_buffer_to_cpu_n(mx->m, mx->m_h, sizeof(mx->m_h));
    fc_buffer_to_cpu_n(mx->lo, mx->lo_h, sizeof(mx->lo_h));
    if (mx->inj)
        fc_buffer_to_cpu_n(mx->inj, mx->inj_h, sizeof(mx->inj_h));
}

/* max |a - b| / max |b|; *diff += elements whose bytes differ. */
static float rel_err(const float *a, const float *b, int n, int *diff)
{
    float d = 0.0f, mag = 1e-30f;
    for (int i = 0; i < n; i++) {
        const float e = fabsf(a[i] - b[i]), m = fabsf(b[i]);
        d = e > d ? e : d;
        mag = m > mag ? m : mag;
        *diff += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return d / mag;
}

static void check_case(const char *name, int with_y, int with_inject)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    const int iters = 300;
    static mixer mx;
    static float Xo[HCD], xn[HCD], m[E], lo[LR], inj[HC];
    ASSERT_TRUE(mixer_make(&mx, with_y, with_inject) == 0);
    fc_hc_set_down_split_ctx(ctx, 0);
    ASSERT_TRUE(mixer_call(ctx, &mx) == 0);
    fc_sync_ctx(ctx);
    mixer_read(&mx);
    memcpy(Xo, mx.Xo_h, sizeof(Xo));
    memcpy(xn, mx.xn_h, sizeof(xn));
    memcpy(m, mx.m_h, sizeof(m));
    memcpy(lo, mx.lo_h, sizeof(lo));
    memcpy(inj, mx.inj_h, sizeof(inj));
    fc_hc_set_down_split_ctx(ctx, 1);
    ASSERT_TRUE(mixer_call(ctx, &mx) == 0);
    fc_sync_ctx(ctx);
    mixer_read(&mx);
    ASSERT_TRUE(memcmp(xn, mx.xn_h, sizeof(xn)) == 0);
    ASSERT_TRUE(!with_y || memcmp(Xo, mx.Xo_h, sizeof(Xo)) == 0);
    int diff = 0;
    const float e_lo = rel_err(mx.lo_h, lo, LR, &diff), e_m = rel_err(mx.m_h, m, E, &diff);
    const float e_inj = with_inject ? rel_err(mx.inj_h, inj, HC, &diff) : 0.0f;
    printf("    %s: lo %.2e  inj %.2e  m %.2e  (%d values differ)\n", name, e_lo, e_inj, e_m, diff);
    ASSERT_TRUE(e_lo <= TOL && e_inj <= TOL && e_m <= TOL);
    ASSERT_TRUE(diff > 0);   /* the split ran */
    double t[2];
    for (int s = 0; s < 2; s++) {
        fc_hc_set_down_split_ctx(ctx, s);
        const double t0 = now_us();
        for (int i = 0; i < iters; i++)
            mixer_call(ctx, &mx);
        fc_sync_ctx(ctx);
        t[s] = (now_us() - t0) / iters;
    }
    printf("    %s: mixer call fused %.1f us, split %.1f us\n", name, t[0], t[1]);
    fc_hc_set_down_split_ctx(ctx, -1);
    mixer_free(&mx);
}

static void test_attn_mixer(void) { check_case("combine + inject", 1, 1); }
static void test_no_combine(void) { check_case("inject, no combine", 0, 1); }
static void test_head_mixer(void) { check_case("head (no inject)", 1, 0); }

int main(void)
{
    printf("HC [D;J] Split by Stream Tests\n");
    printf("==============================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    if (!fc_hc_q8l_available_ctx(fc_default_ctx())) {
        printf("  Q8_0 lanes HC kernels not in this PTX -- FAIL\n");
        return 1;
    }
    RUN_TEST(attn_mixer);
    RUN_TEST(no_combine);
    RUN_TEST(head_mixer);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
