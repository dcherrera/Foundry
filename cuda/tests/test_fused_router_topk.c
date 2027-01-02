/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file test_fused_router_topk.c
 * @brief fc_fused_multi's router top-k epilogue (ep 5) is bit for bit the fused launch then
 *        fc_moe_router_topk_ctx, and faster (ONE K80 die).
 * @status complete
 * @issues none
 * @todo none
 *
 * Qwen4's one-token MoE on a TP2 rank (n_embd 2048, 256 experts, k 8, 256 shared-expert rows):
 * one fc_fused_multi with the shared gate / up pair (kind 2) first, the shared gate dot (kind 1,
 * sigmoid) and the router (kind 1). Today the router's selection is a second launch,
 * fc_moe_router_topk_ctx (the rank kernel). With ep 5 the router's last block selects. Gates:
 *   - bits: top_idx, top_wt, the rewritten logits (probs, -1 at the chosen) and the shared
 *     hidden row identical, 5 draws x 3 launches in a row (the ticket word is reused), then after
 *     a graph of 20 chains replayed 5 times;
 *   - the ticket word reads 0 after every launch;
 *   - the red (-DFC_FU_TOPK_RED: the first ticket selects) must fail the bits;
 *   - speed (printed; gated only as "not slower"): us per layer, the chain in a graph.
 *
 * Build: make USE_CUDA=1 test-fused-router-topk
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define E    2048   /* n_embd */
#define NEXP 256    /* router rows */
#define K    8      /* experts used */
#define SFF  256    /* shared-expert rows of one TP2 rank */

static uint32_t rng_state = 2463534242u;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float rnd(void) { return ((float)(int)(rng() % 20001) - 10000.0f) * 1e-4f; }

/* Random GGUF Q8_0 rows (fp16 d in [2^-14, 2^-10), random qs), repacked. */
static fc_buffer *q80_weight(int rows, int cols, int *stride)
{
    const int nb = cols / 32;
    const size_t raw_row = (size_t)nb * 34, rb = fc_repack_row_bytes(8, cols);
    uint8_t *raw = malloc((size_t)rows * raw_row), *rep = rb ? malloc((size_t)rows * rb) : NULL;
    fc_buffer *w = NULL;
    if (raw && rep) {
        for (size_t i = 0; i < (size_t)rows * nb; i++) {
            uint8_t *b = raw + 34 * i;
            const uint16_t d = (uint16_t)(0x0400 + rng() % 0x1000);
            memcpy(b, &d, 2);
            for (int j = 0; j < 32; j++)
                b[2 + j] = (uint8_t)rng();
        }
        if (fc_repack_weight(8, raw, rep, rows, cols) == 0)
            w = fc_buffer_from_ptr(rep, (size_t)rows * rb);
    }
    *stride = (int)rb;
    free(raw);
    free(rep);
    return w;
}

static fc_buffer *f32_buf(size_t n, float scale)
{
    float *h = malloc(n * sizeof(float));
    fc_buffer *b = NULL;
    if (h) {
        for (size_t i = 0; i < n; i++)
            h[i] = rnd() * scale;
        b = fc_buffer_from_ptr(h, n * sizeof(float));
    }
    free(h);
    return b;
}

static int same_bytes(fc_buffer *a, fc_buffer *b, size_t bytes, const char *what)
{
    unsigned char *ha = malloc(bytes), *hb = malloc(bytes);
    int ok = ha && hb;
    if (ok) {
        fc_buffer_to_cpu_n(a, ha, bytes);
        fc_buffer_to_cpu_n(b, hb, bytes);
        ok = memcmp(ha, hb, bytes) == 0;
        if (!ok)
            printf("    %s differs\n", what);
    }
    free(ha);
    free(hb);
    return ok;
}

/* _a: fused (ep 0) then fc_moe_router_topk_ctx; _b: fused with ep 5. */
typedef struct {
    fc_buffer *router, *gate, *up, *gate_inp, *m;
    int rs_q;
    fc_buffer *lg_a, *lg_b, *hid_a, *hid_b, *s_a, *s_b, *ti_a, *ti_b, *tw_a, *tw_b, *ticket;
    fc_buffer *desc[2];
    int blocks[2], shb[2];
} chain;

static void chain_free(chain *c)
{
    fc_buffer *all[] = { c->router, c->gate, c->up, c->gate_inp, c->m, c->lg_a, c->lg_b,
                         c->hid_a, c->hid_b, c->s_a, c->s_b, c->ti_a, c->ti_b, c->tw_a,
                         c->tw_b, c->ticket, c->desc[0], c->desc[1] };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        fc_buffer_free(all[i]);
    memset(c, 0, sizeof(*c));
}

static int chain_init(chain *c, fc_cuda_ctx *ctx)
{
    const int zero[4] = { 0 };
    memset(c, 0, sizeof(*c));
    c->router = f32_buf((size_t)NEXP * E, 0.05f);
    c->gate = q80_weight(SFF, E, &c->rs_q);
    c->up = q80_weight(SFF, E, &c->rs_q);
    c->gate_inp = f32_buf(E, 0.02f);
    c->m = f32_buf(E, 1.0f);
    c->lg_a = fc_buffer_alloc(NEXP * sizeof(float));
    c->lg_b = fc_buffer_alloc(NEXP * sizeof(float));
    c->hid_a = fc_buffer_alloc(SFF * sizeof(float));
    c->hid_b = fc_buffer_alloc(SFF * sizeof(float));
    c->s_a = fc_buffer_alloc(16);
    c->s_b = fc_buffer_alloc(16);
    c->ti_a = fc_buffer_alloc(K * sizeof(int));
    c->ti_b = fc_buffer_alloc(K * sizeof(int));
    c->tw_a = fc_buffer_alloc(K * sizeof(float));
    c->tw_b = fc_buffer_alloc(K * sizeof(float));
    c->ticket = fc_buffer_from_ptr(zero, sizeof zero);
    if (!c->router || !c->gate || !c->up || !c->gate_inp || !c->m || !c->lg_a || !c->lg_b ||
        !c->hid_a || !c->hid_b || !c->s_a || !c->s_b || !c->ti_a || !c->ti_b || !c->tw_a ||
        !c->tw_b || !c->ticket)
        return 0;
    for (int v = 0; v < 2; v++) {
        const fc_fused_seg seg[3] = {
            { .w = c->gate, .w2 = c->up, .out = v ? c->hid_b : c->hid_a, .rows = SFF, .cols = E,
              .row_stride = c->rs_q, .kind = 2, .qtype = 8 },
            { .w = c->gate_inp, .out = v ? c->s_b : c->s_a, .rows = 1, .cols = E,
              .row_stride = E * (int)sizeof(float), .kind = 1, .ep = 1 },
            { .w = c->router, .out = v ? c->lg_b : c->lg_a, .rows = NEXP, .cols = E,
              .row_stride = E * (int)sizeof(float), .kind = 1, .ep = v ? 5 : 0,
              .aux0 = v ? c->ticket : NULL, .aux1 = v ? c->ti_b : NULL, .aux2 = v ? c->tw_b : NULL,
              .topk = v ? K : 0 },
        };
        c->desc[v] = fc_fused_build_ctx(ctx, seg, 3, &c->blocks[v], &c->shb[v]);
    }
    return c->desc[0] && c->desc[1];
}

static void run_a(chain *c, fc_cuda_ctx *ctx)
{
    fc_fused_multi_ctx(ctx, c->desc[0], 3, c->blocks[0], c->shb[0], c->m);
    fc_moe_router_topk_ctx(ctx, c->lg_a, c->ti_a, c->tw_a, NEXP, K, 1.0f);
}

static void run_b(chain *c, fc_cuda_ctx *ctx)
{
    fc_fused_multi_ctx(ctx, c->desc[1], 3, c->blocks[1], c->shb[1], c->m);
}

static int chain_same(chain *c)
{
    int t[4] = { -1, -1, -1, -1 };
    fc_buffer_to_cpu_n(c->ticket, t, sizeof t);
    if (t[0] != 0)
        printf("    ticket word %d after the launch\n", t[0]);
    return same_bytes(c->ti_a, c->ti_b, K * sizeof(int), "top_idx") &&
           same_bytes(c->tw_a, c->tw_b, K * sizeof(float), "top_wt") &&
           same_bytes(c->lg_a, c->lg_b, NEXP * sizeof(float), "logits") &&
           same_bytes(c->hid_a, c->hid_b, SFF * sizeof(float), "shared hidden") && t[0] == 0;
}

static void test_refusals(void)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    chain c;
    ASSERT_TRUE(fc_fused_router_topk_available_ctx(ctx));
    ASSERT_TRUE(chain_init(&c, ctx));
    fc_fused_seg bad = { .w = c.router, .out = c.lg_b, .rows = NEXP, .cols = E,
                         .row_stride = E * (int)sizeof(float), .kind = 1, .ep = 5,
                         .aux0 = c.ticket, .aux1 = c.ti_b, .aux2 = c.tw_b, .topk = K };
    int bl, sh;
    bad.rows = 128;   /* not 256 experts */
    ASSERT_TRUE(fc_fused_build_ctx(ctx, &bad, 1, &bl, &sh) == NULL);
    bad.rows = NEXP;
    bad.topk = 33;
    ASSERT_TRUE(fc_fused_build_ctx(ctx, &bad, 1, &bl, &sh) == NULL);
    bad.topk = K;
    bad.aux0 = NULL;
    ASSERT_TRUE(fc_fused_build_ctx(ctx, &bad, 1, &bl, &sh) == NULL);
    chain_free(&c);
}

static void test_bits(void)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    for (int draw = 0; draw < 5; draw++) {
        chain c;
        ASSERT_TRUE(chain_init(&c, ctx));
        int ok = 1;
        for (int rep = 0; ok && rep < 3; rep++) {
            fc_buffer *m = f32_buf(E, 1.0f);   /* a new token each launch */
            fc_buffer_copy_d2d_ctx(ctx, c.m, 0, m, 0, E * sizeof(float));
            run_a(&c, ctx);
            run_b(&c, ctx);
            fc_sync_ctx(ctx);
            fc_buffer_free(m);
            ok = chain_same(&c);
        }
        chain_free(&c);
        ASSERT_TRUE(ok);
    }
    printf("    top_idx, top_wt, logits and shared hidden bit-identical: 5 draws x 3 launches\n");
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* us per layer: 20 chains of one form in a graph, replayed REPS times; -1 on failure. */
static double chain_us(chain *c, fc_cuda_ctx *ctx, int b, int reps)
{
    enum { LAYERS = 20 };
    int ok = fc_graph_begin_ctx(ctx) == 0;
    for (int l = 0; ok && l < LAYERS; l++)
        b ? run_b(c, ctx) : run_a(c, ctx);
    fc_graph *gr = fc_graph_end_ctx(ctx);
    double us = -1;
    if (ok && gr && fc_graph_launch(gr) == 0) {
        fc_sync_ctx(ctx);
        const double t0 = now_us();
        for (int r = 0; ok && r < reps; r++)
            ok = fc_graph_launch(gr) == 0;
        fc_sync_ctx(ctx);
        if (ok)
            us = (now_us() - t0) / (reps * LAYERS);
    }
    fc_graph_free(gr);
    return us;
}

static void test_graph_and_speed(void)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    chain c;
    ASSERT_TRUE(chain_init(&c, ctx));
    ASSERT_TRUE(chain_us(&c, ctx, 0, 5) > 0 && chain_us(&c, ctx, 1, 5) > 0);
    ASSERT_TRUE(chain_same(&c));   /* after 120 graph launches of each form */
    double best[2] = { 1e30, 1e30 };
    for (int rep = 0; rep < 3; rep++)   /* interleaved: clocks drift */
        for (int b = 0; b < 2; b++) {
            const double us = chain_us(&c, ctx, b, 20);
            if (us > 0 && us < best[b])
                best[b] = us;
        }
    printf("    BENCH us per layer: fused + top-k launch %.1f, fused with ep 5 %.1f "
           "(x20 layers a stage die: saved %.0f us)\n", best[0], best[1], (best[0] - best[1]) * 20);
    ASSERT_TRUE(chain_same(&c));
    chain_free(&c);
    ASSERT_TRUE(best[1] < 1e29 && best[1] <= best[0]);
}

int main(void)
{
    printf("Fused Router Top-k (Qwen4 shapes)\n");
    printf("=================================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    RUN_TEST(refusals);
    RUN_TEST(bits);
    RUN_TEST(graph_and_speed);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
