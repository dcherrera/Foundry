/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_fused_gate_add.c
 * @brief Qwen4's shared-expert chain in two launches (fc_fused_multi + fc_fused_gate_add) is
 *        bit for bit the five stand-alone kernels it replaces, and faster (ONE K80 die).
 * @status complete
 * @issues none
 * @todo none
 *
 * A TP2 rank's MoE at one token row, Qwen4 shapes (n_embd 2048, 256 experts, 256 shared-expert
 * rows a rank). Stand-alone (Moltra main): router fc_matvec_f32; shared gate / up
 * fc_matvec_q80_multi + fc_moe_silu_mul; later fc_moe_shexp_dot_gate (shexp *= sigmoid(g . m)) and
 * fc_add (y = routed + shexp). Fused: ONE fc_fused_multi over m with the router (kind 1), the
 * gate / up pair (kind 2, silu(g) * u) and the gate dot (kind 1, 1 row, sigmoid epilogue) into a
 * scalar, then fc_fused_gate_add (y = routed + shexp * s[0]). Two segment orders: router first,
 * and the pair first (its 8 long blocks start first; router first leaves them as a tail). Gates:
 *   - bits: router logits and the shared hidden row identical in both orders, and y, 3 draws;
 *   - the red (FC_FUSED_GATE_ADD_RED=1: one fma in the add) must fail the y check;
 *   - speed (printed; gated only as "the faster order is not slower"): the chain in a graph, us per
 *     layer.
 *
 * Build: make USE_CUDA=1 test-fused-gate-add
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define E    2048   /* n_embd */
#define NEXP 256    /* router rows */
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

static int same_bits(fc_buffer *a, fc_buffer *b, int n, const char *what)
{
    float *ha = malloc((size_t)n * sizeof(float)), *hb = malloc((size_t)n * sizeof(float));
    int ok = ha && hb, bad = 0;
    if (ok) {
        fc_buffer_to_cpu(a, ha);
        fc_buffer_to_cpu(b, hb);
        for (int i = 0; i < n; i++)
            if (memcmp(&ha[i], &hb[i], sizeof(float)) && bad++ < 3)
                printf("    %s[%d]: fused %a vs stand-alone %a\n", what, i, ha[i], hb[i]);
        if (bad)
            printf("    %s: %d of %d differ\n", what, bad, n);
    }
    free(ha);
    free(hb);
    return ok && !bad;
}

typedef struct {
    fc_buffer *router, *gate, *up, *gate_inp, *m, *routed;   /* weights and inputs */
    int rs_router, rs_q;
    /* _a: the stand-alone chain, _b: the fused one; s the fused gate */
    fc_buffer *lg_a, *lg_b, *sh_a, *sh_b, *hid_a, *hid_b, *up_a, *y_a, *y_b, *s;
    fc_buffer *desc[2];   /* [0] router first, [1] the gate / up pair first */
    int blocks[2], shb[2];
} chain;

static void chain_free(chain *c)
{
    fc_buffer *all[] = { c->router, c->gate, c->up, c->gate_inp, c->m, c->routed, c->lg_a,
                         c->lg_b, c->sh_a, c->sh_b, c->hid_a, c->hid_b, c->up_a, c->y_a,
                         c->y_b, c->s, c->desc[0], c->desc[1] };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        fc_buffer_free(all[i]);
    memset(c, 0, sizeof(*c));
}

static int chain_init(chain *c, fc_cuda_ctx *ctx)
{
    memset(c, 0, sizeof(*c));
    c->rs_router = E * (int)sizeof(float);
    c->router = f32_buf((size_t)NEXP * E, 0.05f);
    c->gate = q80_weight(SFF, E, &c->rs_q);
    c->up = q80_weight(SFF, E, &c->rs_q);
    c->gate_inp = f32_buf(E, 0.02f);
    c->m = f32_buf(E, 1.0f);
    c->routed = f32_buf(E, 1.0f);
    c->sh_a = f32_buf(E, 1.0f);   /* the gathered shared-expert output (mof_sh) */
    c->sh_b = f32_buf(E, 0.0f);
    c->lg_a = fc_buffer_alloc(NEXP * sizeof(float));
    c->lg_b = fc_buffer_alloc(NEXP * sizeof(float));
    c->hid_a = fc_buffer_alloc(SFF * sizeof(float));
    c->hid_b = fc_buffer_alloc(SFF * sizeof(float));
    c->up_a = fc_buffer_alloc(SFF * sizeof(float));
    c->y_a = fc_buffer_alloc(E * sizeof(float));
    c->y_b = fc_buffer_alloc(E * sizeof(float));
    c->s = fc_buffer_alloc(16);
    if (!c->router || !c->gate || !c->up || !c->gate_inp || !c->m || !c->routed || !c->sh_a ||
        !c->sh_b || !c->lg_a || !c->lg_b || !c->hid_a || !c->hid_b || !c->up_a || !c->y_a ||
        !c->y_b || !c->s)
        return 0;
    fc_fused_seg seg[3];
    memset(seg, 0, sizeof(seg));
    seg[0] = (fc_fused_seg){ .w = c->router, .out = c->lg_b, .rows = NEXP, .cols = E,
                             .row_stride = c->rs_router, .kind = 1, .qtype = 0, .ep = 0 };
    seg[1] = (fc_fused_seg){ .w = c->gate, .w2 = c->up, .out = c->hid_b, .rows = SFF, .cols = E,
                             .row_stride = c->rs_q, .kind = 2, .qtype = 8, .ep = 0 };
    seg[2] = (fc_fused_seg){ .w = c->gate_inp, .out = c->s, .rows = 1, .cols = E,
                             .row_stride = E * (int)sizeof(float), .kind = 1, .qtype = 0,
                             .ep = 1 };
    c->desc[0] = fc_fused_build_ctx(ctx, seg, 3, &c->blocks[0], &c->shb[0]);
    const fc_fused_seg pair_first[3] = { seg[1], seg[2], seg[0] };
    c->desc[1] = fc_fused_build_ctx(ctx, pair_first, 3, &c->blocks[1], &c->shb[1]);
    return c->desc[0] && c->desc[1];
}

/* The stand-alone chain (the _a buffers) and the fused one (_b). sh_b starts as a copy of sh_a. */
static int run_alone(chain *c, fc_cuda_ctx *ctx)
{
    fc_buffer *w[2] = { c->gate, c->up }, *o[2] = { c->hid_a, c->up_a };
    const int rows[2] = { SFF, SFF }, st[2] = { c->rs_q, c->rs_q };
    fc_matvec_f32_ctx(ctx, c->router, c->m, c->lg_a, NEXP, E, c->rs_router);
    if (fc_matvec_q80_multi_ctx(ctx, 2, w, o, rows, st, c->m, E) != 0)
        return 0;
    fc_moe_silu_mul_ctx(ctx, c->hid_a, c->up_a, c->hid_a, SFF);
    fc_moe_shexp_dot_gate_ctx(ctx, c->gate_inp, c->m, c->sh_a, E);
    fc_add_ctx(ctx, c->routed, c->sh_a, c->y_a, E);
    return 1;
}

static int run_fused(chain *c, fc_cuda_ctx *ctx, int order)
{
    fc_fused_multi_ctx(ctx, c->desc[order], 3, c->blocks[order], c->shb[order], c->m);
    return fc_fused_gate_add_ctx(ctx, c->routed, c->sh_b, c->s, c->y_b, E) == 0;
}

static void test_bits(void)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    for (int draw = 0; draw < 3; draw++) {
        chain c;
        const int init = chain_init(&c, ctx);
        ASSERT_TRUE(init);
        int ok = run_alone(&c, ctx);
        for (int order = 0; ok && order < 2; order++) {   /* the router and the shared hidden */
            fc_buffer_copy_d2d_ctx(ctx, c.sh_b, 0, c.sh_a, 0, E * sizeof(float));
            ok = run_fused(&c, ctx, order);
            fc_sync_ctx(ctx);
            ok = ok && same_bits(c.lg_b, c.lg_a, NEXP, "router logits") &&
                 same_bits(c.hid_b, c.hid_a, SFF, "shared hidden");
        }
        chain_free(&c);
        ASSERT_TRUE(ok);
    }
    for (int draw = 0; draw < 3; draw++) {   /* y: the fused combine on the unscaled shared row */
        chain c;
        const int init = chain_init(&c, ctx);
        ASSERT_TRUE(init);
        fc_buffer_copy_d2d_ctx(ctx, c.sh_b, 0, c.sh_a, 0, E * sizeof(float));
        const int ran = run_fused(&c, ctx, draw % 2) && run_alone(&c, ctx);
        fc_sync_ctx(ctx);
        ASSERT_TRUE(ran);
        const int ok = same_bits(c.y_b, c.y_a, E, "y");
        chain_free(&c);
        ASSERT_TRUE(ok);
    }
    printf("    router, shared hidden (both segment orders) and y bit-identical over 3 draws\n");
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* us per chain (20 chains captured in one graph, replayed 20 times), or -1. */
static double chain_us(chain *c, fc_cuda_ctx *ctx, int fused)   /* fused: 0 alone, 1 + order */
{
    enum { LAYERS = 20, REPS = 20 };
    int ok = fc_graph_begin_ctx(ctx) == 0;
    for (int l = 0; ok && l < LAYERS; l++)
        ok = fused ? run_fused(c, ctx, fused - 1) : run_alone(c, ctx);
    fc_graph *gr = fc_graph_end_ctx(ctx);
    double us = -1;
    if (ok && gr && fc_graph_launch(gr) == 0) {
        fc_sync_ctx(ctx);
        const double t0 = now_us();
        for (int r = 0; ok && r < REPS; r++)
            ok = fc_graph_launch(gr) == 0;
        fc_sync_ctx(ctx);
        if (ok)
            us = (now_us() - t0) / (REPS * LAYERS);
    }
    fc_graph_free(gr);
    return us;
}

static void test_speed(void)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    chain c;
    const int init = chain_init(&c, ctx);
    ASSERT_TRUE(init);
    double best[3] = { 1e30, 1e30, 1e30 };   /* alone, router first, pair first */
    for (int rep = 0; rep < 3; rep++)   /* interleaved: clocks drift */
        for (int a = 0; a < 3; a++) {
            const double us = chain_us(&c, ctx, a);
            if (us > 0 && us < best[a])
                best[a] = us;
        }
    const double fused = best[1] < best[2] ? best[1] : best[2];
    printf("    BENCH us per layer: stand-alone (5 launches) %.1f, fused router first %.1f, "
           "pair first %.1f (x20 layers a stage die: saved %.0f us)\n", best[0], best[1], best[2],
           (best[0] - fused) * 20);
    chain_free(&c);
    ASSERT_TRUE(best[0] < 1e29 && fused < 1e29 && fused <= best[0]);
}

int main(void)
{
    printf("Fused Shared-Expert Chain (Qwen4 shapes)\n");
    printf("========================================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    RUN_TEST(bits);
    RUN_TEST(speed);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
