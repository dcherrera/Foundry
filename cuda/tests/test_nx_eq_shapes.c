/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_nx_eq_shapes.c
 * @brief The batched Q8_0 calls give each token the one-token call's bits at the TP
 *   all-reduce shapes (each rank's columns, every output row).
 * @status complete
 * @issues none
 * @todo none
 *
 * Qwen4's TP2 all-reduce form runs the output and down projections on a rank's columns:
 * fc_matvec_q80 at 2048 rows x 2048 / 256 columns and the grouped Q8_0 down (272-B layout)
 * at ff 256. A batched pass (n tokens) must give token t exactly what a one-token call on
 * token t gives (the engine's batched rows = the conversation alone rule). For each shape
 * and n = 2..6: column t of fc_matvec_q80_nx_ctx vs fc_matvec_q80_ctx(x[t]), and token t of
 * fc_moe_down_accum_nx_ctx vs fc_moe_down_accum_ctx, memcmp. The gather form's shapes
 * (1024 x 4096, ff 512) run as the control.
 *
 * Build: make USE_CUDA=1 cuda/tests/test_nx_eq_shapes
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GGUF_Q80 8
#define TOPK     8
#define N_EXPERT 32
#define MAXN     6

static fc_cuda_ctx *g_ctx;
static uint32_t rng_state = 2463534242u;
static int g_bad;

static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* rows x cols random GGUF Q8_0 (normal fp16 scales). */
static uint8_t *q80_raw(int rows, int cols)
{
    const size_t nblk = (size_t)rows * (size_t)(cols / 32);
    uint8_t *raw = malloc(nblk * 34);
    for (size_t i = 0; raw && i < nblk; i++) {
        const uint16_t d = (uint16_t)(0x1000 + rng() % 0x1000);
        memcpy(raw + 34 * i, &d, 2);
        for (int j = 0; j < 32; j++)
            raw[34 * i + 2 + j] = (uint8_t)rng();
    }
    return raw;
}

static float *f32_rand(size_t n)
{
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; v && i < n; i++)
        v[i] = (float)((int)(rng() % 2001) - 1000) / 500.0f;
    return v;
}

static void report(const char *what, int rows, int cols, int n, int diff)
{
    printf("    %s %dx%d n=%d: %s\n", what, rows, cols, n, diff ? "DIFFERENT" : "bit-identical");
    g_bad += diff != 0;
}

/* fc_matvec_q80: n tokens batched vs each alone. */
static void matvec_case(int rows, int cols)
{
    uint8_t *raw = q80_raw(rows, cols);
    const size_t rb = fc_repack_row_bytes(GGUF_Q80, cols);
    uint8_t *rep = malloc(rb * (size_t)rows);
    ASSERT_TRUE(raw && rep && fc_repack_weight(GGUF_Q80, raw, rep, rows, cols) == 0);
    fc_buffer *w = fc_buffer_from_ptr_ctx(g_ctx, rep, rb * (size_t)rows);
    float *x = f32_rand((size_t)MAXN * cols);
    float *a = malloc((size_t)MAXN * rows * sizeof(float)), *b = malloc((size_t)rows * sizeof(float));
    fc_buffer *xb = fc_buffer_from_ptr_ctx(g_ctx, x, (size_t)MAXN * cols * sizeof(float));
    fc_buffer *ob = fc_buffer_alloc_ctx(g_ctx, (size_t)MAXN * rows * sizeof(float));
    fc_buffer *o1 = fc_buffer_alloc_ctx(g_ctx, (size_t)rows * sizeof(float));
    for (int n = 2; n <= MAXN; n++) {
        fc_matvec_q80_nx_ctx(g_ctx, w, xb, ob, rows, cols, (int)rb, n);
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(ob, a, (size_t)n * rows * sizeof(float));
        int diff = 0;
        for (int t = 0; t < n; t++) {
            fc_buffer *xt = fc_buffer_offset_view(xb, (size_t)t * cols * sizeof(float));
            fc_matvec_q80_ctx(g_ctx, w, xt, o1, rows, cols, (int)rb);
            fc_sync_ctx(g_ctx);
            fc_buffer_to_cpu_n(o1, b, (size_t)rows * sizeof(float));
            diff += memcmp(a + (size_t)t * rows, b, (size_t)rows * sizeof(float)) != 0;
            fc_buffer_free_view(xt);
        }
        report("matvec_q80", rows, cols, n, diff);
    }
    fc_buffer_free(w);
    fc_buffer_free(xb);
    fc_buffer_free(ob);
    fc_buffer_free(o1);
    free(raw);
    free(rep);
    free(x);
    free(a);
    free(b);
}

/* fc_moe_down_accum (272-B layout, rows output rows, ff columns): batched vs alone. */
static void down_case(int rows, int ff)
{
    uint8_t *raw = q80_raw(N_EXPERT * rows, ff);
    const size_t rb = fc_moe_repack_q80h_row_bytes(ff);
    uint8_t *rep = malloc(rb * (size_t)N_EXPERT * rows);
    ASSERT_TRUE(raw && rep && fc_moe_repack_q80h_weight(raw, rep, (long)N_EXPERT * rows, ff) == 0);
    fc_buffer *w = fc_buffer_from_ptr_ctx(g_ctx, rep, rb * (size_t)N_EXPERT * rows);
    int32_t idx[MAXN * TOPK];
    float wt[MAXN * TOPK];
    for (int t = 0; t < MAXN; t++)
        for (int j = 0; j < TOPK; j++) {
            idx[t * TOPK + j] = (t * 5 + j * 3) % N_EXPERT;
            wt[t * TOPK + j] = (float)(rng() % 1000) / 1000.0f;
        }
    float *hid = f32_rand((size_t)MAXN * TOPK * ff);
    float *a = malloc((size_t)MAXN * rows * sizeof(float)), *b = malloc((size_t)rows * sizeof(float));
    fc_buffer *ib = fc_buffer_from_ptr_ctx(g_ctx, idx, sizeof(idx));
    fc_buffer *wb = fc_buffer_from_ptr_ctx(g_ctx, wt, sizeof(wt));
    fc_buffer *hb = fc_buffer_from_ptr_ctx(g_ctx, hid, (size_t)MAXN * TOPK * ff * sizeof(float));
    fc_buffer *ob = fc_buffer_alloc_ctx(g_ctx, (size_t)MAXN * rows * sizeof(float));
    fc_buffer *o1 = fc_buffer_alloc_ctx(g_ctx, (size_t)rows * sizeof(float));
    for (int n = 2; n <= MAXN; n++) {
        fc_moe_down_accum_nx_ctx(g_ctx, GGUF_Q80, w, hb, ib, wb, ob, TOPK, rows, ff, (int)rb, n);
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(ob, a, (size_t)n * rows * sizeof(float));
        int diff = 0;
        for (int t = 0; t < n; t++) {
            fc_buffer *ht = fc_buffer_offset_view(hb, (size_t)t * TOPK * ff * sizeof(float));
            fc_buffer *it = fc_buffer_offset_view(ib, (size_t)t * TOPK * sizeof(int32_t));
            fc_buffer *wtt = fc_buffer_offset_view(wb, (size_t)t * TOPK * sizeof(float));
            fc_moe_down_accum_ctx(g_ctx, GGUF_Q80, w, ht, it, wtt, o1, TOPK, rows, ff, (int)rb);
            fc_sync_ctx(g_ctx);
            fc_buffer_to_cpu_n(o1, b, (size_t)rows * sizeof(float));
            diff += memcmp(a + (size_t)t * rows, b, (size_t)rows * sizeof(float)) != 0;
            fc_buffer_free_view(ht);
            fc_buffer_free_view(it);
            fc_buffer_free_view(wtt);
        }
        report("moe_down q80h", rows, ff, n, diff);
    }
    fc_buffer *bufs[] = { w, ib, wb, hb, ob, o1 };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        fc_buffer_free(bufs[i]);
    free(raw);
    free(rep);
    free(hid);
    free(a);
    free(b);
}

static void test_gather_form_shapes(void)
{
    matvec_case(1024, 4096);
    down_case(1024, 512);
}

static void test_allreduce_shapes(void)
{
    matvec_case(2048, 2048);
    matvec_case(2048, 256);
    down_case(2048, 256);
}

int main(void)
{
    printf("Batched vs one-token bits at the TP shapes\n");
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_moe_q80h_available_ctx(g_ctx)) {
        printf("test_nx_eq_shapes: no device 0 or no moe_q80h kernels -- FAIL\n");
        return 1;
    }
    RUN_TEST(gather_form_shapes);
    RUN_TEST(allreduce_shapes);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    printf("test_nx_eq_shapes: %s (%d shapes differ)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad || __ft_failed ? 1 : 0;
}
