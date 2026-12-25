/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_attn_flash_hd.c
 * @brief  The fp32 flash prefill and device-position flash decode against a double-precision host
 *         attention at head_dim 64, 128 and 256 (ONE die).
 * @status complete
 * @issues None
 * @todo   None
 *
 * A block of head_dim threads scores head_dim / 16 keys per pass over a 16-key tile; below
 * head_dim 256 the kernels need several passes. Each case: random q / K / V (fixed seed), GQA
 * groups 1 and 2, prefill from position 0 and from 37 (earlier keys already cached), decode at
 * positions across tile and split boundaries. Bound: max |gpu - ref| <= 1e-5 * max |ref| + 1e-6.
 * Every case also runs twice and must give the same bits.
 * FC_ATTN_DUMP=<file> writes every head_dim 256 output (the gate compares them with the base kernel's).
 *
 * Red proof: build the PTX with -DFC_ATTN_RED=1 (one scoring pass per tile): head_dim 64 and 128
 * must FAIL, 256 still passes (cuda/tests/run_attn_flash_gate.sh).
 *
 * Build: make USE_CUDA=1 test-attn-flash-hd
 */
#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SEQ 512
#define N_KV 2
#define KPS 128
#define SPLITS_CAP 64

static fc_cuda_ctx *g_ctx;
static FILE *g_dump;   /* FC_ATTN_DUMP: every head_dim 256 output, for the gate's base comparison */

static uint32_t g_seed = 20261224u;
static float rnd(void)
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)(g_seed >> 8) / 16777216.0f * 2.0f - 1.0f;
}

/* out[h][d] = softmax_j(q_h . k_j * scale) v_j over keys [0, n_keys); head h reads kv head h / G. */
static void ref_attn(const float *q, const float *k, const float *v, double *out, int n_head, int G,
                     int hd, int n_keys, float scale)
{
    double *s = malloc((size_t)n_keys * sizeof(double));
    for (int h = 0; h < n_head; h++) {
        const float *kh = k + (size_t)(h / G) * MAX_SEQ * hd, *vh = v + (size_t)(h / G) * MAX_SEQ * hd;
        double m = -INFINITY, l = 0.0;
        for (int j = 0; j < n_keys; j++) {
            double d = 0.0;
            for (int e = 0; e < hd; e++)
                d += (double)q[(size_t)h * hd + e] * kh[(size_t)j * hd + e];
            s[j] = d * scale;
            if (s[j] > m)
                m = s[j];
        }
        for (int e = 0; e < hd; e++)
            out[(size_t)h * hd + e] = 0.0;
        for (int j = 0; j < n_keys; j++) {
            double p = exp(s[j] - m);
            l += p;
            for (int e = 0; e < hd; e++)
                out[(size_t)h * hd + e] += p * vh[(size_t)j * hd + e];
        }
        for (int e = 0; e < hd; e++)
            out[(size_t)h * hd + e] /= l;
    }
    free(s);
}

static double rel_err(const float *gpu, const double *ref, size_t n)
{
    double worst = 0.0, mag = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)gpu[i] - ref[i]);
        if (d > worst || d != d)
            worst = d != d ? INFINITY : d;
        if (fabs(ref[i]) > mag)
            mag = fabs(ref[i]);
    }
    return worst / (mag + 1e-6);
}

typedef struct {
    fc_buffer *k, *v, *q, *out, *m, *l, *acc, *pos;
    float *hk, *hv;
} bufs;

static int case_prefill(const bufs *b, int hd, int G, int pos0, int npos)
{
    int n_head = N_KV * G;
    float scale = 1.0f / sqrtf((float)hd);
    size_t qn = (size_t)npos * n_head * hd;
    float *q = malloc(qn * sizeof(float)), *o1 = malloc(qn * sizeof(float)), *o2 = malloc(qn * sizeof(float));
    double *ref = malloc((size_t)n_head * hd * sizeof(double));
    for (size_t i = 0; i < qn; i++)
        q[i] = rnd();
    fc_buffer_from_cpu_n(b->q, q, qn * sizeof(float));
    int rc = fc_attn_flash_prefill_ctx(g_ctx, b->q, b->k, b->v, b->out, n_head, N_KV, hd, MAX_SEQ, pos0,
                                       npos, 0, 0, scale);
    fc_buffer_to_cpu_n(b->out, o1, qn * sizeof(float));
    rc |= fc_attn_flash_prefill_ctx(g_ctx, b->q, b->k, b->v, b->out, n_head, N_KV, hd, MAX_SEQ, pos0, npos,
                                    0, 0, scale);
    fc_buffer_to_cpu_n(b->out, o2, qn * sizeof(float));
    double worst = 0.0;
    for (int t = 0; t < npos; t++) {
        ref_attn(q + (size_t)t * n_head * hd, b->hk, b->hv, ref, n_head, G, hd, pos0 + t + 1, scale);
        double e = rel_err(o1 + (size_t)t * n_head * hd, ref, (size_t)n_head * hd);
        if (e > worst)
            worst = e;
    }
    if (g_dump && hd == 256)
        fwrite(o1, sizeof(float), qn, g_dump);
    int same = memcmp(o1, o2, qn * sizeof(float)) == 0;
    printf("    prefill hd %3d G %d pos0 %3d n %3d: rel err %.2e%s\n", hd, G, pos0, npos, worst,
           same ? "" : ", runs differ");
    free(q);
    free(o1);
    free(o2);
    free(ref);
    return rc == 0 && worst <= 1e-5 && same;
}

static int case_decode(const bufs *b, int hd, int G, int pos)
{
    int n_head = N_KV * G;
    float scale = 1.0f / sqrtf((float)hd);
    size_t qn = (size_t)n_head * hd;
    float *q = malloc(qn * sizeof(float)), *o1 = malloc(qn * sizeof(float)), *o2 = malloc(qn * sizeof(float));
    double *ref = malloc(qn * sizeof(double));
    for (size_t i = 0; i < qn; i++)
        q[i] = rnd();
    int32_t p = pos;
    fc_buffer_from_cpu_n(b->q, q, qn * sizeof(float));
    fc_buffer_from_cpu_n(b->pos, &p, sizeof p);
    int rc = fc_attn_flash_decode_dev_ctx(g_ctx, b->q, b->k, b->v, b->m, b->l, b->acc, b->out, n_head, N_KV,
                                          hd, MAX_SEQ, b->pos, KPS, SPLITS_CAP, 0, 0, scale);
    fc_buffer_to_cpu_n(b->out, o1, qn * sizeof(float));
    rc |= fc_attn_flash_decode_dev_ctx(g_ctx, b->q, b->k, b->v, b->m, b->l, b->acc, b->out, n_head, N_KV, hd,
                                       MAX_SEQ, b->pos, KPS, SPLITS_CAP, 0, 0, scale);
    fc_buffer_to_cpu_n(b->out, o2, qn * sizeof(float));
    ref_attn(q, b->hk, b->hv, ref, n_head, G, hd, pos + 1, scale);
    double e = rel_err(o1, ref, qn);
    if (g_dump && hd == 256)
        fwrite(o1, sizeof(float), qn, g_dump);
    int same = memcmp(o1, o2, qn * sizeof(float)) == 0;
    printf("    decode  hd %3d G %d pos %3d: rel err %.2e%s\n", hd, G, pos, e, same ? "" : ", runs differ");
    free(q);
    free(o1);
    free(o2);
    free(ref);
    return rc == 0 && e <= 1e-5 && same;
}

static int run_hd(int hd)
{
    bufs b;
    size_t kvn = (size_t)N_KV * MAX_SEQ * hd, qmax = (size_t)MAX_SEQ * N_KV * 2 * hd;
    size_t ms = (size_t)N_KV * 2 * SPLITS_CAP * sizeof(float);
    b.hk = malloc(kvn * sizeof(float));
    b.hv = malloc(kvn * sizeof(float));
    for (size_t i = 0; i < kvn; i++) {
        b.hk[i] = rnd();
        b.hv[i] = rnd();
    }
    b.k = fc_buffer_alloc_ctx(g_ctx, kvn * sizeof(float));
    b.v = fc_buffer_alloc_ctx(g_ctx, kvn * sizeof(float));
    b.q = fc_buffer_alloc_ctx(g_ctx, qmax * sizeof(float));
    b.out = fc_buffer_alloc_ctx(g_ctx, qmax * sizeof(float));
    b.m = fc_buffer_alloc_ctx(g_ctx, ms);
    b.l = fc_buffer_alloc_ctx(g_ctx, ms);
    b.acc = fc_buffer_alloc_ctx(g_ctx, ms * hd);
    b.pos = fc_buffer_alloc_ctx(g_ctx, sizeof(int32_t));
    int ok = b.k && b.v && b.q && b.out && b.m && b.l && b.acc && b.pos;
    if (ok) {
        fc_buffer_from_cpu_n(b.k, b.hk, kvn * sizeof(float));
        fc_buffer_from_cpu_n(b.v, b.hv, kvn * sizeof(float));
        static const int dec_pos[] = { 0, 3, 15, 16, 17, 69, 127, 128, 300 };
        for (int G = 1; G <= 2; G++) {
            ok &= case_prefill(&b, hd, G, 0, 71);
            ok &= case_prefill(&b, hd, G, 37, 40);
            for (size_t i = 0; i < sizeof dec_pos / sizeof dec_pos[0]; i++)
                ok &= case_decode(&b, hd, G, dec_pos[i]);
        }
    }
    fc_buffer *all[] = { b.k, b.v, b.q, b.out, b.m, b.l, b.acc, b.pos };
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
        fc_buffer_free(all[i]);
    free(b.hk);
    free(b.hv);
    return ok;
}

static void test_hd64(void) { ASSERT_TRUE(run_hd(64)); }
static void test_hd128(void) { ASSERT_TRUE(run_hd(128)); }
static void test_hd256(void) { ASSERT_TRUE(run_hd(256)); }

int main(void)
{
    printf("test_attn_flash_hd\n");
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_attn_flash_available_ctx(g_ctx)) {
        printf("  FAIL: no CUDA die or no flash kernels\n");
        return 1;
    }
    const char *dump = getenv("FC_ATTN_DUMP");
    g_dump = dump ? fopen(dump, "wb") : NULL;
    RUN_TEST(hd64);
    RUN_TEST(hd128);
    RUN_TEST(hd256);
    if (g_dump)
        fclose(g_dump);
    fc_cuda_ctx_free(g_ctx);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
