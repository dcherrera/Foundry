/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_qsa_dpos.c
 * @brief Gate for the device-position QSA decode launches: fc_attn_qknorm_rope_dpos_ctx and
 *        fc_qsa_kv_append_dpos_ctx against their host-position twins, direct and as a replayed
 *        CUDA graph.
 *
 * Per case (Qwen4's real shapes and the tiny model's, every KV type the dpos append takes:
 * fp32, f16, Q8_0, Q8W with its fp16 sink / window), at a run of positions (both sides of the
 * Q8W sink, past the window ring's wrap, the cache's last row), with fresh q / k / v at each:
 *   host   fc_attn_qknorm_rope_ctx + fc_qsa_kv_append_sw_ctx at the host position;
 *   direct the dpos launchers with the position uploaded to a device int;
 *   graph  the dpos launches captured once at the first position, then replayed at every
 *          position with only the device int (and the inputs) rewritten.
 * Pass = q, k, the whole K / V caches and the shadows byte-identical across the three, at
 * every position. QSA_DPOS_RED=1 uploads a neighbouring position to the graph's int: it must
 * FAIL (the compare can see a wrong position).
 *
 * Build + run (one K80 die, from foundry/): make USE_CUDA=1 test-qsa-dpos
 * Exit 0 = every check passed, 1 = a check failed, 2 = setup error.
 *
 * @status Working.
 * @issues None
 * @todo None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda/fc_cuda.h"

#define DP_SINKMAX 8      /* FC_KVQ4_SINKMAX */
#define DP_WMAX 256       /* FC_KVQ4_WMAX */
#define DP_MAX_POS 12

typedef struct {
    const char *name;
    int n_head, n_head_kv, head_dim, rope_dim, max_seq, kv_type, sink, win;
    int n_pos;
    int pos[DP_MAX_POS];
} DpCase;

static const DpCase dp_cases[] = {
    { "real-fp32", 16, 2, 256, 64, 4096, FC_KV_FP32, 0, 0, 6, { 0, 1, 7, 300, 2049, 4095 } },
    { "real-f16", 16, 2, 256, 64, 4096, FC_KV_F16, 0, 0, 6, { 0, 1, 7, 300, 2049, 4095 } },
    { "real-q8", 16, 2, 256, 64, 4096, FC_KV_Q8, 0, 0, 6, { 0, 1, 7, 300, 2049, 4095 } },
    { "real-q8w", 16, 2, 256, 64, 4096, FC_KV_Q8W, 4, 128, 9,
      { 0, 1, 3, 4, 5, 127, 128, 300, 4095 } },
    { "tiny-f16", 4, 2, 32, 8, 64, FC_KV_F16, 0, 0, 5, { 0, 2, 31, 32, 63 } },
    { "tiny-q8w", 4, 2, 32, 8, 300, FC_KV_Q8W, 4, 8, 7, { 0, 3, 4, 7, 8, 9, 299 } },
};

static uint64_t dp_rng = 0x2545f4914f6cdd1dull;

static float dp_rand(void) {
    dp_rng ^= dp_rng << 13;
    dp_rng ^= dp_rng >> 7;
    dp_rng ^= dp_rng << 17;
    return (float)((dp_rng >> 40) & 0xffffff) / (float)0x800000 - 1.0f;
}

static void dp_fill(float *x, size_t n, float scale, float offset) {
    for (size_t i = 0; i < n; i++)
        x[i] = offset + scale * dp_rand();
}

/* One path's device state: the rows it ropes, its caches and shadows. */
typedef struct {
    fc_buffer *q, *k, *v, *k_cache, *v_cache, *k_sink, *v_sink, *k_win, *v_win, *pos;
} DpPath;

static fc_buffer *dp_zeros(fc_cuda_ctx *ctx, size_t bytes) {
    fc_buffer *b = fc_buffer_alloc_ctx(ctx, bytes);
    void *z = calloc(1, bytes);
    if (!b || !z) {
        fprintf(stderr, "out of memory (%zu bytes)\n", bytes);
        exit(2);
    }
    fc_buffer_from_cpu_n(b, z, bytes);
    free(z);
    return b;
}

static void dp_path_new(fc_cuda_ctx *ctx, const DpCase *c, DpPath *p) {
    const size_t nq = (size_t)c->n_head * (size_t)c->head_dim * sizeof(float);
    const size_t nk = (size_t)c->n_head_kv * (size_t)c->head_dim * sizeof(float);
    const size_t cache = (size_t)c->n_head_kv * (size_t)c->max_seq *
                         fc_kv_row_bytes(c->kv_type, c->head_dim);
    const size_t sink = (size_t)c->n_head_kv * DP_SINKMAX * (size_t)c->head_dim * 2;
    const size_t win = (size_t)c->n_head_kv * DP_WMAX * (size_t)c->head_dim * 2;
    p->q = dp_zeros(ctx, nq);
    p->k = dp_zeros(ctx, nk);
    p->v = dp_zeros(ctx, nk);
    p->k_cache = dp_zeros(ctx, cache);
    p->v_cache = dp_zeros(ctx, cache);
    p->k_sink = dp_zeros(ctx, sink);
    p->v_sink = dp_zeros(ctx, sink);
    p->k_win = dp_zeros(ctx, win);
    p->v_win = dp_zeros(ctx, win);
    p->pos = dp_zeros(ctx, sizeof(int));
}

static void dp_path_free(DpPath *p) {
    fc_buffer *b[] = { p->q, p->k, p->v, p->k_cache, p->v_cache, p->k_sink, p->v_sink,
                       p->k_win, p->v_win, p->pos };
    for (size_t i = 0; i < sizeof(b) / sizeof(b[0]); i++)
        fc_buffer_free(b[i]);
}

/* The decode token's q / k / v into the path (q and k before their norm + RoPE). */
static void dp_inputs(const DpPath *p, const float *q, const float *k, const float *v, size_t nq,
                      size_t nk) {
    fc_buffer_from_cpu_n(p->q, q, nq * sizeof(float));
    fc_buffer_from_cpu_n(p->k, k, nk * sizeof(float));
    fc_buffer_from_cpu_n(p->v, v, nk * sizeof(float));
}

/* The dpos launches on the path (what a graph records). 0 or -1. */
static int dp_issue_dpos(fc_cuda_ctx *ctx, const DpCase *c, const DpPath *p, fc_buffer *qw,
                         fc_buffer *kw) {
    const int sw = c->kv_type == FC_KV_Q8W;
    if (fc_attn_qknorm_rope_dpos_ctx(ctx, p->q, p->k, qw, kw, c->n_head, c->n_head_kv,
                                     c->head_dim, 1e-6f, c->rope_dim, p->pos, 1.0e7f) != 0)
        return -1;
    return fc_qsa_kv_append_dpos_ctx(ctx, p->k, p->v, p->k_cache, p->v_cache,
                                     sw ? p->k_sink : NULL, sw ? p->v_sink : NULL,
                                     sw ? p->k_win : NULL, sw ? p->v_win : NULL, c->n_head_kv,
                                     c->head_dim, c->max_seq, p->pos, c->sink, c->win,
                                     c->kv_type);
}

/* Byte compare of two buffers; prints the first difference. 0 = equal. */
static int dp_cmp(const char *what, fc_buffer *a, fc_buffer *b, const char *case_name, int pos,
                  const char *arm) {
    const size_t n = fc_buffer_size(a);
    unsigned char *x = malloc(n), *y = malloc(n);
    if (!x || !y) {
        fprintf(stderr, "out of host memory\n");
        exit(2);
    }
    fc_buffer_to_cpu_n(a, x, n);
    fc_buffer_to_cpu_n(b, y, n);
    int bad = 0;
    for (size_t i = 0; i < n && !bad; i++)
        if (x[i] != y[i]) {
            printf("  %s pos %d: %s %s differs at byte %zu of %zu\n", case_name, pos, arm, what,
                   i, n);
            bad = 1;
        }
    free(x);
    free(y);
    return bad;
}

static int dp_cmp_paths(const DpPath *h, const DpPath *d, const char *case_name, int pos,
                        const char *arm, int sw) {
    int bad = dp_cmp("q", h->q, d->q, case_name, pos, arm) |
              dp_cmp("k", h->k, d->k, case_name, pos, arm) |
              dp_cmp("k_cache", h->k_cache, d->k_cache, case_name, pos, arm) |
              dp_cmp("v_cache", h->v_cache, d->v_cache, case_name, pos, arm);
    if (sw)
        bad |= dp_cmp("k_sink", h->k_sink, d->k_sink, case_name, pos, arm) |
               dp_cmp("v_sink", h->v_sink, d->v_sink, case_name, pos, arm) |
               dp_cmp("k_win", h->k_win, d->k_win, case_name, pos, arm) |
               dp_cmp("v_win", h->v_win, d->v_win, case_name, pos, arm);
    return bad;
}

/* Failing checks of one case. */
static int dp_run_case(fc_cuda_ctx *ctx, const DpCase *c, int red) {
    const size_t nq = (size_t)c->n_head * (size_t)c->head_dim;
    const size_t nk = (size_t)c->n_head_kv * (size_t)c->head_dim;
    const int sw = c->kv_type == FC_KV_Q8W;
    if (!fc_qsa_dpos_available_ctx(ctx, c->kv_type)) {
        fprintf(stderr, "%s: dpos kernels for kv type %d missing from the PTX\n", c->name,
                c->kv_type);
        exit(2);
    }
    float *q = malloc(nq * sizeof(float)), *k = malloc(nk * sizeof(float));
    float *v = malloc(nk * sizeof(float)), *w = malloc((size_t)c->head_dim * sizeof(float));
    if (!q || !k || !v || !w) {
        fprintf(stderr, "out of host memory\n");
        exit(2);
    }
    dp_fill(w, (size_t)c->head_dim, 0.5f, 1.0f);
    fc_buffer *qw = dp_zeros(ctx, (size_t)c->head_dim * sizeof(float));
    fc_buffer_from_cpu_n(qw, w, (size_t)c->head_dim * sizeof(float));
    dp_fill(w, (size_t)c->head_dim, 0.5f, 1.0f);
    fc_buffer *kw = dp_zeros(ctx, (size_t)c->head_dim * sizeof(float));
    fc_buffer_from_cpu_n(kw, w, (size_t)c->head_dim * sizeof(float));
    DpPath host, direct, graph;
    dp_path_new(ctx, c, &host);
    dp_path_new(ctx, c, &direct);
    dp_path_new(ctx, c, &graph);
    fc_graph *gr = NULL;
    int bad = 0;
    for (int i = 0; i < c->n_pos; i++) {
        const int pos = c->pos[i];
        const int gpos = !red ? pos : pos + 1 < c->max_seq ? pos + 1 : pos - 1;
        dp_fill(q, nq, 2.0f, 0.0f);
        dp_fill(k, nk, 2.0f, 0.0f);
        dp_fill(v, nk, 2.0f, 0.0f);
        dp_inputs(&host, q, k, v, nq, nk);
        dp_inputs(&direct, q, k, v, nq, nk);
        dp_inputs(&graph, q, k, v, nq, nk);
        fc_buffer_from_cpu_n(direct.pos, &pos, sizeof(pos));
        fc_buffer_from_cpu_n(graph.pos, &gpos, sizeof(gpos));
        if (fc_attn_qknorm_rope_ctx(ctx, host.q, host.k, qw, kw, c->n_head, c->n_head_kv,
                                    c->head_dim, 1e-6f, c->rope_dim, pos, 1.0e7f) != 0 ||
            fc_qsa_kv_append_sw_ctx(ctx, host.k, host.v, host.k_cache, host.v_cache,
                                    sw ? host.k_sink : NULL, sw ? host.v_sink : NULL,
                                    sw ? host.k_win : NULL, sw ? host.v_win : NULL,
                                    c->n_head_kv, c->head_dim, c->max_seq, pos, 1, c->sink,
                                    c->win, c->kv_type) != 0 ||
            dp_issue_dpos(ctx, c, &direct, qw, kw) != 0) {
            fprintf(stderr, "%s pos %d: a launch was refused\n", c->name, pos);
            exit(2);
        }
        if (!gr) {   /* captured once, at the first position: later ones only replay */
            if (fc_graph_begin_ctx(ctx) != 0 || dp_issue_dpos(ctx, c, &graph, qw, kw) != 0 ||
                !(gr = fc_graph_end_ctx(ctx))) {
                fprintf(stderr, "%s: graph capture failed\n", c->name);
                exit(2);
            }
        }
        if (fc_graph_launch(gr) != 0) {
            fprintf(stderr, "%s pos %d: graph launch failed\n", c->name, pos);
            exit(2);
        }
        fc_sync_ctx(ctx);
        const int bd = dp_cmp_paths(&host, &direct, c->name, pos, "direct", sw);
        const int bg = dp_cmp_paths(&host, &graph, c->name, pos, "graph", sw);
        bad += bd + bg;
    }
    printf("%-10s %d positions: %s\n", c->name, c->n_pos, bad ? "FAIL" : "ok");
    fc_graph_free(gr);
    dp_path_free(&host);
    dp_path_free(&direct);
    dp_path_free(&graph);
    fc_buffer_free(qw);
    fc_buffer_free(kw);
    free(q);
    free(k);
    free(v);
    free(w);
    return bad;
}

int main(void) {
    if (fc_init_on(0) != 0) {
        fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    fc_cuda_ctx *ctx = fc_default_ctx();
    const char *r = getenv("QSA_DPOS_RED");
    const int red = r && r[0] == '1';
    if (red)
        printf("red: the graph's device position is one ahead (must FAIL)\n");
    int bad = 0;
    for (size_t i = 0; i < sizeof(dp_cases) / sizeof(dp_cases[0]); i++)
        bad += dp_run_case(ctx, &dp_cases[i], red);
    printf("%s: %d failing check(s)\n", bad ? "FAIL" : "PASS", bad);
    fc_free();
    return bad ? 1 : 0;
}
