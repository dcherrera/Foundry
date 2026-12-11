/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_moe_q80h.c
 * @brief Q8_0 experts in the 272-B half-scale layout (moe_q80h module) give the 288-B
 *   layout's outputs bit for bit, on every grouped MoE call, at 5.6% fewer device bytes.
 * @status complete
 * @issues none
 * @todo none
 *
 * The same random GGUF Q8_0 expert tensors are uploaded twice (fc_moe_repack_weight: 288-B;
 * fc_moe_repack_q80h_weight: 272-B) and every call runs on both: gate+up and down at decode
 * (k 8), the batched forms at a few tokens (the __ldg kernels) and past
 * fc_moe_q80_ldg_max_tok (the plain-load kernels), and the dedup gate+up when loaded. Gate:
 * outputs memcmp-identical, and the 272-B row bytes = the file's (34 per 32 weights).
 * Shapes: Qwen4's expert (ff 512, n_embd 2048) and its TP2 rank (ff 256), 32 experts.
 * Prints decode us per call for both layouts (gate+up, down) at the TP2 rank shape.
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_Q80H_RED (the half layout reads its
 * scales one slot off); this test must fail.
 *
 * Build: make USE_CUDA=1 test-moe-q80h
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GGUF_Q80 8
#define TOPK     8
#define N_EXPERT 32
#define N_EMBD   2048
#define MAXTOK   96

static fc_cuda_ctx *g_ctx;
static uint32_t rng_state = 2463534242u;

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

typedef struct {
    fc_buffer *w[2];   /* [0] 288-B, [1] 272-B */
    int stride[2];
} q80_pair;

static int pair_upload(q80_pair *p, const uint8_t *raw, int rows, int cols)
{
    const size_t rb[2] = { fc_moe_repack_row_bytes(GGUF_Q80, cols),
                           fc_moe_repack_q80h_row_bytes(cols) };
    int ok = rb[0] && rb[1] && rb[1] == (size_t)cols / 32 * 34;
    for (int l = 0; ok && l < 2; l++) {
        uint8_t *rep = malloc((size_t)rows * rb[l]);
        ok = rep && (l ? fc_moe_repack_q80h_weight(raw, rep, rows, cols)
                       : fc_moe_repack_weight(GGUF_Q80, raw, rep, rows, cols)) == 0;
        p->w[l] = ok ? fc_buffer_from_ptr_ctx(g_ctx, rep, (size_t)rows * rb[l]) : NULL;
        p->stride[l] = (int)rb[l];
        ok = ok && p->w[l];
        free(rep);
    }
    return ok;
}

static void pair_free(q80_pair *p)
{
    fc_buffer_free(p->w[0]);
    fc_buffer_free(p->w[1]);
}

/* ntok tokens' top-8 distinct experts, their weights, x and hid. */
typedef struct {
    fc_buffer *idx, *wt, *x, *hid, *out;
    int ntok;
} moe_io;

static void io_init(moe_io *io, int ntok, int ff)
{
    int32_t *idx = malloc((size_t)ntok * TOPK * sizeof(int32_t));
    float *wt = malloc((size_t)ntok * TOPK * sizeof(float));
    float *x = malloc((size_t)ntok * N_EMBD * sizeof(float));
    float *hid = malloc((size_t)ntok * TOPK * (size_t)ff * sizeof(float));
    for (int t = 0; t < ntok; t++)
        for (int j = 0; j < TOPK; j++) {
            idx[t * TOPK + j] = (int32_t)((t * 5 + j * 3 + (rng() % 2)) % N_EXPERT);
            for (int i = 0; i < j; i++)
                if (idx[t * TOPK + i] == idx[t * TOPK + j]) {
                    idx[t * TOPK + j] = (idx[t * TOPK + j] + 1) % N_EXPERT;
                    i = -1;
                }
            wt[t * TOPK + j] = (float)(rng() % 1000) / 1000.0f;
        }
    for (size_t i = 0; i < (size_t)ntok * N_EMBD; i++)
        x[i] = (float)((int)(rng() % 2001) - 1000) / 1000.0f;
    for (size_t i = 0; i < (size_t)ntok * TOPK * (size_t)ff; i++)
        hid[i] = (float)((int)(rng() % 2001) - 1000) / 500.0f;
    io->ntok = ntok;
    io->idx = fc_buffer_from_ptr_ctx(g_ctx, idx, (size_t)ntok * TOPK * sizeof(int32_t));
    io->wt = fc_buffer_from_ptr_ctx(g_ctx, wt, (size_t)ntok * TOPK * sizeof(float));
    io->x = fc_buffer_from_ptr_ctx(g_ctx, x, (size_t)ntok * N_EMBD * sizeof(float));
    io->hid = fc_buffer_from_ptr_ctx(g_ctx, hid, (size_t)ntok * TOPK * (size_t)ff * sizeof(float));
    io->out = fc_buffer_alloc_ctx(g_ctx, (size_t)ntok * TOPK * (size_t)ff * sizeof(float) +
                                         (size_t)ntok * N_EMBD * sizeof(float));
    free(idx);
    free(wt);
    free(x);
    free(hid);
}

static void io_free(moe_io *io)
{
    fc_buffer *b[] = { io->idx, io->wt, io->x, io->hid, io->out };
    for (size_t i = 0; i < sizeof(b) / sizeof(b[0]); i++)
        fc_buffer_free(b[i]);
}

/* One call on layout l into io->out; the bytes read back into host (n floats). */
typedef int (*moe_call)(const q80_pair *gate, const q80_pair *up, const q80_pair *down,
                        moe_io *io, int l, int ff);

static int call_gateup(const q80_pair *g, const q80_pair *u, const q80_pair *d, moe_io *io,
                       int l, int ff)
{
    (void)d;
    if (io->ntok == 1)
        return fc_moe_gateup_ctx(g_ctx, GGUF_Q80, g->w[l], u->w[l], io->x, io->idx, io->out,
                                 TOPK, ff, N_EMBD, g->stride[l]);
    return fc_moe_gateup_nx_ctx(g_ctx, GGUF_Q80, g->w[l], u->w[l], io->x, io->idx, io->out,
                                TOPK, ff, N_EMBD, g->stride[l], io->ntok);
}

static int call_down(const q80_pair *g, const q80_pair *u, const q80_pair *d, moe_io *io,
                     int l, int ff)
{
    (void)g;
    (void)u;
    if (io->ntok == 1)
        fc_moe_down_accum_ctx(g_ctx, GGUF_Q80, d->w[l], io->hid, io->idx, io->wt, io->out,
                              TOPK, N_EMBD, ff, d->stride[l]);
    else
        fc_moe_down_accum_nx_ctx(g_ctx, GGUF_Q80, d->w[l], io->hid, io->idx, io->wt, io->out,
                                 TOPK, N_EMBD, ff, d->stride[l], io->ntok);
    return 0;
}

static fc_buffer *g_ec, *g_er, *g_wl;

static int call_dedup(const q80_pair *g, const q80_pair *u, const q80_pair *d, moe_io *io,
                      int l, int ff)
{
    (void)d;
    const int n = io->ntok, wmax = fc_moe_dedup_wmax(N_EXPERT, TOPK, n, n);
    fc_moe_dedup_build_ctx(g_ctx, io->idx, g_ec, g_er, N_EXPERT, TOPK, n, n);
    fc_moe_dedup_build_wl_ctx(g_ctx, g_ec, g_wl, N_EXPERT, wmax);
    return fc_moe_gateup_q80_dedup_ctx(g_ctx, g->w[l], u->w[l], io->x, g_er, g_wl, io->out,
                                       TOPK, ff, N_EMBD, g->stride[l], wmax, n);
}

/* The call on both layouts: 1 when the outputs are bit-identical. */
static int same_bits(moe_call fn, const q80_pair *g, const q80_pair *u, const q80_pair *d,
                     int ntok, int ff, size_t out_floats, const char *what)
{
    moe_io io;
    io_init(&io, ntok, ff);
    float *o[2] = { calloc(out_floats, sizeof(float)), calloc(out_floats, sizeof(float)) };
    int rc = 0;
    for (int l = 0; l < 2 && rc == 0; l++) {
        rc = fn(g, u, d, &io, l, ff);
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(io.out, o[l], out_floats * sizeof(float));
    }
    const int same = rc == 0 && memcmp(o[0], o[1], out_floats * sizeof(float)) == 0;
    printf("    %-34s ff %d ntok %-3d 272-B vs 288-B: %s\n", what, ff, ntok,
           rc ? "LAUNCH FAILED" : same ? "bit-identical" : "DIFFERENT");
    free(o[0]);
    free(o[1]);
    io_free(&io);
    return same;
}

static void run_shape(int ff)
{
    uint8_t *graw = q80_raw(N_EXPERT * ff, N_EMBD), *uraw = q80_raw(N_EXPERT * ff, N_EMBD);
    uint8_t *draw = q80_raw(N_EXPERT * N_EMBD, ff);
    q80_pair g = { { 0 }, { 0 } }, u = g, d = g;
    ASSERT_TRUE(pair_upload(&g, graw, N_EXPERT * ff, N_EMBD) &&
                pair_upload(&u, uraw, N_EXPERT * ff, N_EMBD) &&
                pair_upload(&d, draw, N_EXPERT * N_EMBD, ff));
    const int big = fc_moe_q80_ldg_max_tok() + 5 < MAXTOK ? fc_moe_q80_ldg_max_tok() + 5 : MAXTOK;
    const int ntoks[3] = { 1, 3, big };
    for (int i = 0; i < 3; i++) {
        const int n = ntoks[i];
        ASSERT_TRUE(same_bits(call_gateup, &g, &u, &d, n, ff, (size_t)n * TOPK * ff,
                              n == 1 ? "gate+up decode" : "gate+up batched"));
        ASSERT_TRUE(same_bits(call_down, &g, &u, &d, n, ff, (size_t)n * N_EMBD,
                              n == 1 ? "down decode" : "down batched"));
    }
    if (fc_moe_dedup_q80_available_ctx(g_ctx))
        ASSERT_TRUE(same_bits(call_dedup, &g, &u, &d, 64, ff, (size_t)64 * TOPK * ff,
                              "gate+up dedup"));
    pair_free(&g);
    pair_free(&u);
    pair_free(&d);
    free(graw);
    free(uraw);
    free(draw);
}

static void test_qwen4_expert(void) { run_shape(512); }
static void test_qwen4_tp2_rank(void) { run_shape(256); }

static double now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

/* Not a gate: decode us per call on each layout, Qwen4 TP2 rank (256 experts, ff 256). */
static void test_report_timing(void)
{
    const int ff = 256, ne = 256, iters = 400;
    uint8_t *graw = q80_raw(ne * ff, N_EMBD), *uraw = q80_raw(ne * ff, N_EMBD);
    uint8_t *draw = q80_raw(ne * N_EMBD, ff);
    q80_pair g = { { 0 }, { 0 } }, u = g, d = g;
    ASSERT_TRUE(pair_upload(&g, graw, ne * ff, N_EMBD) && pair_upload(&u, uraw, ne * ff, N_EMBD) &&
                pair_upload(&d, draw, ne * N_EMBD, ff));
    moe_io io;
    io_init(&io, 1, ff);
    for (int round = 0; round < 2; round++)   /* layouts alternated twice: clocks settle */
        for (int l = 0; l < 2; l++) {
            double t[2];
            for (int which = 0; which < 2; which++) {
                for (int i = 0; i < 50; i++)
                    which ? call_down(&g, &u, &d, &io, l, ff) : call_gateup(&g, &u, &d, &io, l, ff);
                fc_sync_ctx(g_ctx);
                const double t0 = now_us();
                for (int i = 0; i < iters; i++)
                    which ? call_down(&g, &u, &d, &io, l, ff) : call_gateup(&g, &u, &d, &io, l, ff);
                fc_sync_ctx(g_ctx);
                t[which] = (now_us() - t0) / iters;
            }
            printf("    timing round %d %s: gate+up %.1f us, down %.1f us per decode call\n",
                   round, l ? "272-B" : "288-B", t[0], t[1]);
        }
    io_free(&io);
    pair_free(&g);
    pair_free(&u);
    pair_free(&d);
    free(graw);
    free(uraw);
    free(draw);
}

int main(void)
{
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_moe_q80h_available_ctx(g_ctx)) {
        printf("test_moe_q80h: the moe_q80h kernels are not available on device 0 -- FAIL\n");
        return 1;
    }
    g_ec = fc_buffer_alloc_ctx(g_ctx, N_EXPERT * sizeof(int32_t));
    g_er = fc_buffer_alloc_ctx(g_ctx, (size_t)N_EXPERT * MAXTOK * sizeof(int32_t));
    g_wl = fc_buffer_alloc_ctx(g_ctx, (size_t)fc_moe_dedup_wmax(N_EXPERT, TOPK, MAXTOK, MAXTOK) *
                                          2 * sizeof(int32_t));
    RUN_TEST(qwen4_expert);
    RUN_TEST(qwen4_tp2_rank);
    RUN_TEST(report_timing);
    TEST_REPORT();
    fc_buffer_free(g_ec);
    fc_buffer_free(g_er);
    fc_buffer_free(g_wl);
    fc_cuda_ctx_free(g_ctx);
    printf("test_moe_q80h: %s\n", __ft_failed == 0 ? "PASS" : "FAIL");
    return __ft_failed > 0 ? 1 : 0;
}
