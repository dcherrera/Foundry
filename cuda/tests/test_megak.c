/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_megak.c
 * @brief Decode megakernel on ONE K80 die: a recorded chain of fc_add / fc_matvec_q80 replayed
 *        in the megakernel must equal the launched chain byte for byte; reds must fail.
 * @status complete
 * @issues none
 * @todo none
 *
 * Gates (both barrier variants, several grids):
 *   chain        record + replay = launched, every output, byte for byte; includes a buffer
 *                rewritten and re-read in one launch and an add launched with < 256 threads
 *   red_drop     the same chain with no barriers must differ (the barriers are needed)
 *   red_ldg      with a megakernel PTX built -DFC_MK_ACT_LDG (argv[1], optional), the rewrite
 *                chain must differ (activation reads through the read-only cache go stale)
 *   timeout      a barrier expecting one block more than the grid aborts within the budget,
 *                fc_megak_check names its op, and the next launch on the context is exact
 *   refusals     a grid above residency is refused; a sync, a host copy or an unregistered
 *                kernel inside a recording makes it unreplayable
 * Bench (`test_megak bench`): ptxas-side numbers (registers, stack, occupancy) and
 * microseconds per op: launched chain, graph, megakernel (both barriers) at 13-104 blocks,
 * on tiny adds (one block per op, as the launch-gap probe) and Q8_0 matvecs at decode shapes.
 *
 * Build: make USE_CUDA=1 cuda/tests/test_megak (PTX header with megak_interp)
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"
#include "cuda/fc_megak.h"
#include "cuda_kernels/megak_abi.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static fc_cuda_ctx *g_ctx;
static const char *g_red_ptx;   /* argv[1]: megakernel PTX built with -DFC_MK_ACT_LDG */

static uint32_t rng_state = 2463534242u;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Random Q8_0 weight (GGUF blocks, fp16 d in [2^-14, 2^-10)), repacked for fc_matvec_q80. */
static fc_buffer *q80_weight(int rows, int cols, int *stride)
{
    size_t nb = (size_t)rows * (cols / 32);
    uint8_t *raw = malloc(nb * 34);
    size_t rb = fc_repack_row_bytes(8, cols);
    uint8_t *rep = malloc((size_t)rows * rb);
    fc_buffer *w = NULL;
    if (raw && rep) {
        for (size_t i = 0; i < nb; i++) {
            uint16_t d = (uint16_t)(0x0400 + rng() % 0x1000);
            memcpy(raw + 34 * i, &d, 2);
            for (int j = 0; j < 32; j++)
                raw[34 * i + 2 + j] = (uint8_t)rng();
        }
        if (fc_repack_weight(8, raw, rep, rows, cols) == 0 &&
            (w = fc_buffer_alloc_ctx(g_ctx, (size_t)rows * rb)) != NULL)
            fc_buffer_from_cpu(w, rep);
    }
    *stride = (int)rb;
    free(raw);
    free(rep);
    return w;
}

static fc_buffer *f32_buf(int n, int random)
{
    float *h = malloc((size_t)n * sizeof(float));
    fc_buffer *b = fc_buffer_alloc_ctx(g_ctx, (size_t)n * sizeof(float));
    if (h && b) {
        for (int i = 0; i < n; i++)
            h[i] = random ? (float)((int)(rng() % 2001) - 1000) / 1000.0f : 0.0f;
        fc_buffer_from_cpu(b, h);
    }
    free(h);
    return b;
}

/* ---------------------------------------------------------------------------------------
 * The chain: H-wide activations, two square Q8_0 weights and a tall one (more virtual
 * blocks than any grid), x1 rewritten after it was read and read again, and one add over
 * fewer than 256 elements (launched with fewer threads than the megakernel's blocks).
 * ------------------------------------------------------------------------------------- */

#define H 2048
#define TALL 8192
#define SMALL 100
#define NOUT 7

typedef struct {
    fc_buffer *a, *b, *c, *w1, *w2, *w3;
    int s1, s2, s3;
    fc_buffer *out[NOUT];   /* x1 y1 x2 y2 y3 y4 z */
    int len[NOUT];
} chain_t;

static int chain_init(chain_t *k)
{
    memset(k, 0, sizeof(*k));
    k->a = f32_buf(H, 1);
    k->b = f32_buf(H, 1);
    k->c = f32_buf(H, 1);
    k->w1 = q80_weight(H, H, &k->s1);
    k->w2 = q80_weight(H, H, &k->s2);
    k->w3 = q80_weight(TALL, H, &k->s3);
    const int len[NOUT] = { H, H, H, H, H, TALL, SMALL };
    for (int i = 0; i < NOUT; i++) {
        k->len[i] = len[i];
        k->out[i] = f32_buf(len[i], 0);
        if (!k->out[i])
            return -1;
    }
    return k->a && k->b && k->c && k->w1 && k->w2 && k->w3 ? 0 : -1;
}

static void chain_free(chain_t *k)
{
    fc_buffer *all[] = { k->a, k->b, k->c, k->w1, k->w2, k->w3 };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        fc_buffer_free(all[i]);
    for (int i = 0; i < NOUT; i++)
        fc_buffer_free(k->out[i]);
}

/* The launches (identical whether they run or are recorded). */
static void chain_issue(chain_t *k)
{
    fc_buffer **o = k->out;
    fc_add_ctx(g_ctx, k->a, k->b, o[0], H);                          /* x1 = a + b    */
    fc_matvec_q80_ctx(g_ctx, k->w1, o[0], o[1], H, H, k->s1);        /* y1 = W1 x1    */
    fc_add_ctx(g_ctx, o[1], k->c, o[2], H);                          /* x2 = y1 + c   */
    fc_matvec_q80_ctx(g_ctx, k->w2, o[2], o[3], H, H, k->s2);        /* y2 = W2 x2    */
    fc_add_ctx(g_ctx, o[3], k->a, o[0], H);                          /* x1 = y2 + a   */
    fc_matvec_q80_ctx(g_ctx, k->w1, o[0], o[4], H, H, k->s1);        /* y3 = W1 x1    */
    fc_matvec_q80_ctx(g_ctx, k->w3, o[2], o[5], TALL, H, k->s3);     /* y4 = W3 x2    */
    fc_add_ctx(g_ctx, o[4], k->c, o[6], SMALL);                      /* z = y3 + c    */
}

/* Fill every output with a NaN pattern, so a missed write cannot match. */
static void chain_poison(chain_t *k)
{
    for (int i = 0; i < NOUT; i++) {
        uint32_t *h = malloc((size_t)k->len[i] * 4);
        for (int j = 0; j < k->len[i]; j++)
            h[j] = 0x7fc0dead;
        fc_buffer_from_cpu(k->out[i], h);
        free(h);
    }
}

static void chain_read(chain_t *k, uint32_t **dst)
{
    for (int i = 0; i < NOUT; i++) {
        dst[i] = malloc((size_t)k->len[i] * 4);
        fc_buffer_to_cpu(k->out[i], dst[i]);
    }
}

/* Outputs that differ from ref (0 = byte-identical). */
static int chain_diff(chain_t *k, uint32_t **ref, uint32_t **got)
{
    int bad = 0;
    for (int i = 0; i < NOUT; i++)
        bad += memcmp(ref[i], got[i], (size_t)k->len[i] * 4) != 0;
    return bad;
}

static void outs_free(uint32_t **o)
{
    for (int i = 0; i < NOUT; i++)
        free(o[i]);
}

static void set_cfg(int grid, int barrier, int drop, int extra, long long spin)
{
    fc_megak_cfg c = { grid, barrier, spin, extra, drop };
    fc_megak_config_ctx(g_ctx, &c);
}

/* Launched reference of the chain. */
static void chain_ref(chain_t *k, uint32_t **ref)
{
    chain_poison(k);
    chain_issue(k);
    fc_sync_ctx(g_ctx);
    chain_read(k, ref);
}

/* One megakernel replay under the current config: -1 not recorded / refused, else the
 * number of differing outputs; *abort_op gets fc_megak_check. */
static int chain_megak(chain_t *k, uint32_t **ref, int *abort_op)
{
    if (fc_megak_record_begin(g_ctx) != 0)
        return -1;
    chain_issue(k);
    fc_megak_tab *t = fc_megak_record_end(g_ctx);
    if (!t)
        return -1;
    chain_poison(k);
    int rc = fc_megak_launch(t);
    int ab = fc_megak_check(g_ctx);
    if (abort_op)
        *abort_op = ab;
    fc_megak_tab_free(t);
    if (rc != 0)
        return -1;
    uint32_t *got[NOUT];
    chain_read(k, got);
    int d = chain_diff(k, ref, got);
    outs_free(got);
    return d;
}

static void test_chain(void)
{
    chain_t k;
    ASSERT_TRUE(chain_init(&k) == 0);
    uint32_t *ref[NOUT];
    chain_ref(&k, ref);
    fc_megak_info inf;
    ASSERT_TRUE(fc_megak_info_ctx(g_ctx, 0, 8192, &inf) == 0);
    const int full = inf.blocks_per_sm * inf.sms;
    const int grids[] = { 0, 13, 26, 39, 1 };
    for (int bar = 0; bar < FC_MK_BAR_VARIANTS; bar++)
        for (size_t g = 0; g < sizeof(grids) / sizeof(grids[0]); g++) {
            if (grids[g] > full)
                continue;
            set_cfg(grids[g], bar, 0, 0, 0);
            int ab = -1;
            int d = chain_megak(&k, ref, &ab);
            printf("    chain barrier=%d grid=%d: differing outputs %d, abort %d\n", bar,
                   grids[g] ? grids[g] : full, d, ab);
            ASSERT_TRUE(d == 0 && ab == 0);
        }
    set_cfg(0, 0, 0, 0, 0);
    outs_free(ref);
    chain_free(&k);
}

/* Red: no barriers. Repeated, since a race can happen to land right; must differ at least
 * once at the full grid. */
static void test_red_drop(void)
{
    chain_t k;
    ASSERT_TRUE(chain_init(&k) == 0);
    uint32_t *ref[NOUT];
    chain_ref(&k, ref);
    int differed = 0, runs = 0;
    for (int bar = 0; bar < FC_MK_BAR_VARIANTS; bar++)
        for (int r = 0; r < 10; r++) {
            set_cfg(0, bar, 1, 0, 0);
            int d = chain_megak(&k, ref, NULL);
            ASSERT_TRUE(d >= 0);
            differed += d > 0;
            runs++;
        }
    set_cfg(0, 0, 0, 0, 0);
    printf("    red_drop: %d of %d runs differ (want > 0)\n", differed, runs);
    ASSERT_TRUE(differed > 0);
    outs_free(ref);
    chain_free(&k);
}

static char *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        s = NULL;
    }
    if (s)
        s[n] = 0;
    fclose(f);
    return s;
}

/* Red: activations through __ldg inside the megakernel. One-block matvecs (32 rows) over a
 * buffer rewritten in place between them, so the same SM re-reads the rewritten x. */
static void test_red_ldg(void)
{
    if (!g_red_ptx) {
        printf("    red_ldg: SKIPPED (no red PTX given)\n");
        return;
    }
    char *ptx = read_file(g_red_ptx);
    ASSERT_NOT_NULL(ptx);
    const int rows = 32, cols = 512, steps = 8;
    int s;
    fc_buffer *w = q80_weight(rows, cols, &s), *x = f32_buf(cols, 1), *c = f32_buf(cols, 1);
    fc_buffer *x0 = f32_buf(cols, 0), *y[8];
    ASSERT_TRUE(w && x && c && x0);
    uint32_t *hx = malloc((size_t)cols * 4), *ref = malloc((size_t)steps * rows * 4),
             *got = malloc((size_t)steps * rows * 4);
    fc_buffer_to_cpu(x, hx);
    for (int i = 0; i < steps; i++)
        y[i] = f32_buf(rows, 0);
    int differ[2] = { 0, 0 };
    for (int pass = 0; pass < 3; pass++) {   /* 0 launched ref, 1 megakernel, 2 red module */
        if (pass == 2)
            ASSERT_TRUE(fc_megak_load_ptx_ctx(g_ctx, ptx) == 0);
        for (int rep = 0; rep < (pass ? 5 : 1); rep++) {
            fc_buffer_from_cpu(x0, hx);
            if (pass)
                ASSERT_TRUE(fc_megak_record_begin(g_ctx) == 0);
            for (int i = 0; i < steps; i++) {
                fc_matvec_q80_ctx(g_ctx, w, x0, y[i], rows, cols, s);
                fc_add_ctx(g_ctx, x0, c, x0, cols);
            }
            if (pass) {
                fc_megak_tab *t = fc_megak_record_end(g_ctx);
                ASSERT_NOT_NULL(t);
                ASSERT_TRUE(fc_megak_launch(t) == 0);
                ASSERT_TRUE(fc_megak_check(g_ctx) == 0);
                fc_megak_tab_free(t);
            }
            fc_sync_ctx(g_ctx);
            for (int i = 0; i < steps; i++)
                fc_buffer_to_cpu(y[i], (pass ? got : ref) + (size_t)i * rows);
            if (pass)
                differ[pass - 1] += memcmp(ref, got, (size_t)steps * rows * 4) != 0;
        }
    }
#ifdef FC_PTX_HAVE_MEGAK_INTERP
    ASSERT_TRUE(fc_megak_load_ptx_ctx(g_ctx, FC_PTX_MEGAK_INTERP) == 0);
#endif
    printf("    red_ldg: plain loads differ %d of 5, __ldg differ %d of 5 (want 0, > 0)\n",
           differ[0], differ[1]);
    ASSERT_TRUE(differ[0] == 0);
    ASSERT_TRUE(differ[1] > 0);
    for (int i = 0; i < steps; i++)
        fc_buffer_free(y[i]);
    fc_buffer_free(w);
    fc_buffer_free(x);
    fc_buffer_free(c);
    fc_buffer_free(x0);
    free(hx);
    free(ref);
    free(got);
    free(ptx);
}

/* Timeout red: one arrival short at every barrier. 50 ms budget at ~875 MHz. */
static void test_timeout(void)
{
    chain_t k;
    ASSERT_TRUE(chain_init(&k) == 0);
    uint32_t *ref[NOUT];
    chain_ref(&k, ref);
    for (int bar = 0; bar < FC_MK_BAR_VARIANTS; bar++) {
        set_cfg(0, bar, 0, 1, 43750000LL);
        int ab = 0;
        double t0 = now_s();
        int d = chain_megak(&k, ref, &ab);
        double ms = 1e3 * (now_s() - t0);
        printf("    timeout barrier=%d: abort op %d after %.1f ms, differing outputs %d\n", bar,
               ab - 1, ms, d);
        ASSERT_TRUE(ab == 1);        /* op 0's barrier */
        ASSERT_TRUE(d > 0);          /* partial: later outputs never written */
        ASSERT_TRUE(ms < 1000.0);
        set_cfg(0, bar, 0, 0, 0);    /* the next launch on the context is exact */
        d = chain_megak(&k, ref, &ab);
        printf("    after timeout barrier=%d: differing outputs %d, abort %d\n", bar, d, ab);
        ASSERT_TRUE(d == 0 && ab == 0);
    }
    set_cfg(0, 0, 0, 0, 0);
    outs_free(ref);
    chain_free(&k);
}

static void test_refusals(void)
{
    chain_t k;
    ASSERT_TRUE(chain_init(&k) == 0);
    fc_megak_info inf;
    ASSERT_TRUE(fc_megak_info_ctx(g_ctx, 0, 8192, &inf) == 0);
    /* a grid one block above residency */
    ASSERT_TRUE(fc_megak_record_begin(g_ctx) == 0);
    chain_issue(&k);
    fc_megak_tab *t = fc_megak_record_end(g_ctx);
    ASSERT_NOT_NULL(t);
    set_cfg(inf.blocks_per_sm * inf.sms + 1, 0, 0, 0, 0);
    ASSERT_TRUE(fc_megak_launch(t) == -1);
    set_cfg(0, 0, 0, 0, 0);
    fc_megak_tab_free(t);
    /* a sync, a host copy, an unregistered kernel */
    for (int which = 0; which < 3; which++) {
        ASSERT_TRUE(fc_megak_record_begin(g_ctx) == 0);
        fc_add_ctx(g_ctx, k.a, k.b, k.out[0], H);
        float h[4];
        if (which == 0)
            fc_sync_ctx(g_ctx);
        else if (which == 1)
            fc_buffer_from_cpu_n(k.out[1], h, sizeof(h));
        else
            fc_mul_ctx(g_ctx, k.a, k.b, k.out[1], H);
        t = fc_megak_record_end(g_ctx);
        printf("    refusal %s: %s\n", which == 0 ? "sync" : which == 1 ? "host copy" : "fc_mul",
               t ? "RECORDED (wrong)" : "unreplayable");
        ASSERT_TRUE(t == NULL);
    }
    chain_free(&k);
}

/* ---------------------------------------------------------------------------------------
 * Bench
 * ------------------------------------------------------------------------------------- */

static void report_info(void)
{
    for (int bar = 0; bar < FC_MK_BAR_VARIANTS; bar++) {
        fc_megak_info i;
        if (fc_megak_info_ctx(g_ctx, bar, 8192, &i) == 0)
            printf("INFO barrier=%d regs=%d local_bytes=%d static_shared=%d blocks_per_sm=%d "
                   "(dyn 8192) sms=%d\n", bar, i.regs, i.local_bytes, i.static_shared,
                   i.blocks_per_sm, i.sms);
    }
}

typedef void (*issue_fn)(void *arg);

/* Microseconds per op of n_ops ops issued by fn: launched, graph, megakernel. */
static void bench_modes(const char *what, int width, issue_fn fn, void *arg, int n_ops,
                        int reps)
{
    for (int i = 0; i < 3; i++)
        fn(arg);
    fc_sync_ctx(g_ctx);
    double t0 = now_s();
    for (int r = 0; r < reps; r++)
        fn(arg);
    fc_sync_ctx(g_ctx);
    double us = 1e6 * (now_s() - t0) / ((double)reps * n_ops);
    printf("BENCH op=%s width=%d mode=launch us_per_op=%.3f\n", what, width, us);

    if (fc_graph_begin_ctx(g_ctx) == 0) {
        fn(arg);
        fc_graph *g = fc_graph_end_ctx(g_ctx);
        if (g) {
            for (int i = 0; i < 3; i++)
                fc_graph_launch(g);
            fc_sync_ctx(g_ctx);
            t0 = now_s();
            for (int r = 0; r < reps; r++)
                fc_graph_launch(g);
            fc_sync_ctx(g_ctx);
            us = 1e6 * (now_s() - t0) / ((double)reps * n_ops);
            printf("BENCH op=%s width=%d mode=graph us_per_op=%.3f\n", what, width, us);
            fc_graph_free(g);
        }
    }

    const int grids[] = { 13, 26, 39, 52, 65, 78, 91 };
    for (int bar = 0; bar < FC_MK_BAR_VARIANTS; bar++)
        for (size_t gi = 0; gi < sizeof(grids) / sizeof(grids[0]); gi++) {
            set_cfg(grids[gi], bar, 0, 0, 0);
            if (fc_megak_record_begin(g_ctx) != 0)
                continue;
            fn(arg);
            fc_megak_tab *t = fc_megak_record_end(g_ctx);
            if (!t)
                continue;
            int ok = fc_megak_launch(t) == 0;
            fc_megak_check(g_ctx);
            if (ok) {
                t0 = now_s();
                for (int r = 0; r < reps; r++)
                    fc_megak_launch(t);
                int ab = fc_megak_check(g_ctx);
                us = 1e6 * (now_s() - t0) / ((double)reps * n_ops);
                printf("BENCH op=%s width=%d mode=megak barrier=%s grid=%d us_per_op=%.3f "
                       "abort=%d\n", what, width, bar ? "flags" : "counter", grids[gi], us, ab);
            } else {
                printf("BENCH op=%s width=%d mode=megak barrier=%s grid=%d refused\n", what,
                       width, bar ? "flags" : "counter", grids[gi]);
            }
            fc_megak_tab_free(t);
        }
    set_cfg(0, 0, 0, 0, 0);
}

typedef struct {
    fc_buffer *x, *w, *y;
    int n, rows, cols, stride, ops;
} bench_arg;

/* Tiny dependent adds, n = width x 256 elements: one block per op per physical block. */
static void issue_adds(void *p)
{
    bench_arg *b = p;
    for (int i = 0; i < b->ops; i++)
        fc_add_ctx(g_ctx, b->x, b->x, b->x, b->n);
}

static void issue_matvecs(void *p)
{
    bench_arg *b = p;
    for (int i = 0; i < b->ops; i++)
        fc_matvec_q80_ctx(g_ctx, b->w, i & 1 ? b->y : b->x, i & 1 ? b->x : b->y, b->rows,
                          b->cols, b->stride);
}

static int run_bench(void)
{
    report_info();
    const int widths[] = { 13, 26, 52, 104 };
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++) {
        bench_arg b = { 0 };
        b.n = widths[i] * 256;
        b.ops = 500;
        b.x = f32_buf(b.n, 0);
        bench_modes("add", widths[i], issue_adds, &b, b.ops, 20);
        fc_buffer_free(b.x);
    }
    /* square Q8_0 matvecs ping-ponging x <-> y (rows = cols, so each feeds the next) */
    const int dims[] = { 1024, 2048, 4096 };
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); i++) {
        bench_arg b = { 0 };
        b.rows = b.cols = dims[i];
        b.ops = 200;
        b.w = q80_weight(b.rows, b.cols, &b.stride);
        b.x = f32_buf(b.cols, 1);
        b.y = f32_buf(b.rows, 0);
        bench_modes("matvec_q80", dims[i], issue_matvecs, &b, b.ops, 10);
        fc_buffer_free(b.w);
        fc_buffer_free(b.x);
        fc_buffer_free(b.y);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (fc_init() != 0) {
        printf("test_megak: no CUDA device\n");
        return 1;
    }
    g_ctx = fc_default_ctx();
    if (!g_ctx || !fc_megak_available_ctx(g_ctx)) {
        printf("test_megak: no CUDA context or no megakernel module\n");
        return 1;
    }
    if (argc > 1 && strcmp(argv[1], "bench") == 0) {
        int rc = run_bench();
        fc_free();
        return rc;
    }
    g_red_ptx = argc > 1 ? argv[1] : NULL;
    printf("test_megak (one die)\n");
    report_info();
    RUN_TEST(chain);
    RUN_TEST(red_drop);
    RUN_TEST(red_ldg);
    RUN_TEST(timeout);
    RUN_TEST(refusals);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
