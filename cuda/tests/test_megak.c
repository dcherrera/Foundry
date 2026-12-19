/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_megak.c
 * @brief Decode megakernel on ONE K80 die: recorded launches replayed in the megakernel must
 *        equal the launched kernels byte for byte; reds must fail.
 * @status complete
 * @issues none
 * @todo none
 *
 * Gates (both barrier variants, several grids):
 *   chain        record + replay = launched, every output, byte for byte; includes a buffer
 *                rewritten and re-read in one launch and an add launched with < 256 threads
 *   red_drop     the same chain with no barriers must differ (the barriers are needed)
 *   red_ldg      with a megakernel PTX built -DFC_MK_KEEP_LDG (argv[1], optional), the rewrite
 *                chain must differ (activation reads through the read-only cache go stale)
 *   timeout      a barrier expecting one block more than the grid aborts within the budget,
 *                fc_megak_check names its op, and the next launch on the context is exact;
 *                fc_megak_poll after a plain sync reports the same abort once
 *   graph_items  a replay captured into a CUDA graph, launched 10 times: exact with device epochs;
 *                with the host epoch baked in, two chained matvecs must differ (red)
 *   refusals     a grid above residency is refused; a sync or a host copy inside a recording
 *                makes it unreplayable
 *   body_*       every Qwen4 decode kernel with a body (body_q36: the Qwen3.6 norms, RoPE, slot
 *                conv, gated norm and shared-expert combine), through the engine's ctx calls at
 *                1-4 rows: record + replay = launched, every byte of every buffer, at grids
 *                13 / 65 / resident and with bodies off (all replayed as launches)
 *   launch_items a kernel without a body inside a recording replays as a launch between two
 *                megakernel runs, exactly
 *   red_group    two dependent ops marked independent (no barrier) must differ
 *   pair_xchg    two dies (CUDA_VISIBLE_DEVICES with a board's two dies; else skipped): an
 *                add, the rank pair's fc_xchg_2d, an add, recorded on both contexts at once:
 *                each die's megakernel waits on the other's inside the exchange; replays exact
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
static const char *g_red_ptx;   /* argv[1]: megakernel PTX built with -DFC_MK_KEEP_LDG */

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
    fc_megak_cfg c = { grid, barrier, spin, extra, drop, 0, 0 };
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
        /* the same abort seen by fc_megak_poll after a plain sync, once, and cleared */
        set_cfg(0, bar, 0, 1, 43750000LL);
        ASSERT_TRUE(fc_megak_record_begin(g_ctx) == 0);
        chain_issue(&k);
        fc_megak_tab *t = fc_megak_record_end(g_ctx);
        ASSERT_NOT_NULL(t);
        ASSERT_TRUE(fc_megak_poll(g_ctx) == 0);
        ASSERT_TRUE(fc_megak_launch(t) == 0);
        fc_sync_ctx(g_ctx);
        const int p1 = fc_megak_poll(g_ctx), p2 = fc_megak_poll(g_ctx);
        fc_megak_tab_free(t);
        set_cfg(0, bar, 0, 0, 0);
        d = chain_megak(&k, ref, &ab);
        printf("    poll barrier=%d: %d then %d; next launch differing %d, abort %d\n", bar, p1,
               p2, d, ab);
        ASSERT_TRUE(p1 == 1 && p2 == 0);
        ASSERT_TRUE(d == 0 && ab == 0);
    }
    set_cfg(0, 0, 0, 0, 0);
    outs_free(ref);
    chain_free(&k);
}

/* Two chained matvecs, y1 = W1 a, y2 = W2 y1: every block of the second reads all of the first,
 * whose virtual blocks spread over the whole grid (a missed barrier between them is seen). */
static void mv2_issue(chain_t *k)
{
    fc_matvec_q80_ctx(g_ctx, k->w1, k->a, k->out[1], H, H, k->s1);
    fc_matvec_q80_ctx(g_ctx, k->w2, k->out[1], k->out[3], H, H, k->s2);
}

/* Record issue's launches, capture their replay into a CUDA graph, launch the graph reps times
 * (outputs poisoned before each): the launches that differ from ref. */
static int graph_reps(chain_t *k, void (*issue)(chain_t *), uint32_t **ref, int reps)
{
    if (fc_megak_record_begin(g_ctx) != 0)
        return -1;
    issue(k);
    fc_megak_tab *t = fc_megak_record_end(g_ctx);
    if (!t)
        return -1;
    fc_graph *gr = NULL;
    int differ = -1;
    if (fc_graph_begin_ctx(g_ctx) == 0) {
        const int rc = fc_megak_launch(t);
        gr = fc_graph_end_ctx(g_ctx);
        if (rc == 0 && gr)
            differ = 0;
    }
    for (int rep = 0; rep < reps && differ >= 0; rep++) {
        chain_poison(k);
        if (fc_graph_launch(gr) != 0) {
            differ = -1;
            break;
        }
        fc_sync_ctx(g_ctx);
        uint32_t *got[NOUT];
        chain_read(k, got);
        differ += chain_diff(k, ref, got) != 0;
        outs_free(got);
    }
    fc_megak_check(g_ctx);
    fc_graph_free(gr);
    fc_megak_tab_free(t);
    return differ;
}

/* A replay captured into a CUDA graph and the graph launched many times: with device epochs
 * every launch is exact (the chain and two chained matvecs, both barriers). With the host's
 * epoch baked into the captured arguments a later launch's first barrier is already passed
 * (the barrier word then falls back to the baked epoch, so only that one is skipped): the
 * chained matvecs must differ (the red). */
static void test_graph_items(void)
{
    chain_t k;
    ASSERT_TRUE(chain_init(&k) == 0);
    uint32_t *ref[NOUT], *ref2[NOUT];
    chain_ref(&k, ref);
    chain_poison(&k);
    mv2_issue(&k);
    fc_sync_ctx(g_ctx);
    chain_read(&k, ref2);
    const int reps = 10;
    int red = 0;
    for (int bar = 0; bar < FC_MK_BAR_VARIANTS; bar++) {
        fc_megak_cfg c = { 0, bar, 0, 0, 0, 0, 1 };
        fc_megak_config_ctx(g_ctx, &c);
        const int d_chain = graph_reps(&k, chain_issue, ref, reps);
        const int d_mv2 = graph_reps(&k, mv2_issue, ref2, reps);
        c.device_epoch = 0;
        fc_megak_config_ctx(g_ctx, &c);
        const int d_host = graph_reps(&k, mv2_issue, ref2, reps);
        printf("    graph_items barrier=%d: device epochs differ chain %d, matvecs %d of %d; "
               "host epoch baked differ %d of %d (want 0, 0, > 0 over both barriers)\n", bar,
               d_chain, d_mv2, reps, d_host, reps);
        ASSERT_TRUE(d_chain == 0 && d_mv2 == 0);
        ASSERT_TRUE(d_host >= 0);
        red += d_host;
    }
    set_cfg(0, 0, 0, 0, 0);
    ASSERT_TRUE(red > 0);
    outs_free(ref);
    outs_free(ref2);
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
    /* a sync, a host copy */
    for (int which = 0; which < 2; which++) {
        ASSERT_TRUE(fc_megak_record_begin(g_ctx) == 0);
        fc_add_ctx(g_ctx, k.a, k.b, k.out[0], H);
        float h[4];
        if (which == 0)
            fc_sync_ctx(g_ctx);
        else
            fc_buffer_from_cpu_n(k.out[1], h, sizeof(h));
        t = fc_megak_record_end(g_ctx);
        printf("    refusal %s: %s\n", which == 0 ? "sync" : "host copy",
               t ? "RECORDED (wrong)" : "unreplayable");
        ASSERT_TRUE(t == NULL);
    }
    chain_free(&k);
}

/* ---------------------------------------------------------------------------------------
 * Every Qwen4 decode body on its own, through the ctx call the engine uses, at decode shapes
 * (1-4 rows): record + replay = launched, every byte of every buffer the call touches
 * (in-place state included: all buffers are restored between the two runs). The case must
 * change something (else it could not fail), and its kernels must run as megakernel ops, not
 * as launches. A third arm records with bodies off (every kernel replayed as a launch): the
 * replay machinery alone must be exact too.
 * ------------------------------------------------------------------------------------- */

#define KB_MAX 16

typedef struct {
    fc_buffer *b[KB_MAX];
    size_t bytes[KB_MAX];
    int n;
} kbufs;

static fc_buffer *kb_f32(kbufs *s, int n, int random)
{
    fc_buffer *b = f32_buf(n, random);
    s->b[s->n] = b;
    s->bytes[s->n++] = (size_t)n * sizeof(float);
    return b;
}

static fc_buffer *kb_raw(kbufs *s, const void *h, size_t bytes)
{
    fc_buffer *b = fc_buffer_alloc_ctx(g_ctx, bytes);
    if (b)
        fc_buffer_from_cpu(b, h);
    s->b[s->n] = b;
    s->bytes[s->n++] = bytes;
    return b;
}

static void kb_free(kbufs *s)
{
    for (int i = 0; i < s->n; i++)
        fc_buffer_free(s->b[i]);
    s->n = 0;
}

static unsigned char **kb_read(kbufs *s)
{
    unsigned char **o = calloc((size_t)s->n, sizeof(*o));
    fc_sync_ctx(g_ctx);
    for (int i = 0; i < s->n; i++) {
        o[i] = malloc(s->bytes[i]);
        fc_buffer_to_cpu(s->b[i], o[i]);
    }
    return o;
}

static void kb_write(kbufs *s, unsigned char **h)
{
    for (int i = 0; i < s->n; i++)
        fc_buffer_from_cpu(s->b[i], h[i]);
    fc_sync_ctx(g_ctx);
}

static void kb_drop(kbufs *s, unsigned char **h)
{
    for (int i = 0; i < s->n; i++)
        free(h[i]);
    free(h);
}

/* Buffers whose bytes differ between a and b. */
static int kb_diff(kbufs *s, unsigned char **a, unsigned char **b)
{
    int d = 0;
    for (int i = 0; i < s->n; i++)
        d += memcmp(a[i], b[i], s->bytes[i]) != 0;
    return d;
}

typedef void (*case_fn)(void *);

/* One case: 0 = exact in every arm. expect_launch: launches the replay may keep (kernels
 * outside the megakernel on purpose); -1 = do not check. */
static int body_case(const char *name, kbufs *s, case_fn issue, void *arg, int expect_launch)
{
    unsigned char **init = kb_read(s);
    issue(arg);
    unsigned char **ref = kb_read(s);
    int bad = 0;
    if (kb_diff(s, init, ref) == 0) {
        printf("    %-28s changes nothing (the case cannot fail)\n", name);
        bad = 1;
    }
    fc_megak_info inf;
    fc_megak_info_ctx(g_ctx, 0, 8192, &inf);
    const int grids[] = { 13, 65, 0 };
    for (int arm = 0; arm < 4 && !bad; arm++) {
        const int nobody = arm == 3;
        fc_megak_cfg c = { 0 };
        c.grid = nobody ? 0 : grids[arm];
        c.no_bodies = nobody;
        fc_megak_config_ctx(g_ctx, &c);
        kb_write(s, init);
        if (fc_megak_record_begin(g_ctx) != 0) {
            bad = 1;
            break;
        }
        issue(arg);
        fc_megak_tab *t = fc_megak_record_end(g_ctx);
        if (!t) {
            printf("    %-28s not recordable\n", name);
            bad = 1;
            break;
        }
        if (!nobody && expect_launch >= 0 && fc_megak_tab_launches(t) != expect_launch) {
            printf("    %-28s %d launch(es) in the replay, want %d\n", name,
                   fc_megak_tab_launches(t), expect_launch);
            bad = 1;
        }
        int rc = fc_megak_launch(t);
        int ab = fc_megak_check(g_ctx);
        unsigned char **got = kb_read(s);
        int d = kb_diff(s, ref, got);
        if (rc != 0 || ab != 0 || d != 0) {
            printf("    %-28s arm %s: launch %d abort %d, %d buffer(s) differ\n", name,
                   nobody ? "launches" : grids[arm] ? (grids[arm] == 13 ? "grid13" : "grid65")
                                                     : "resident",
                   rc, ab, d);
            bad = 1;
        }
        if (arm == 0)
            printf("    %-28s ops %d, launches %d, runs %d\n", name, fc_megak_tab_ops(t),
                   fc_megak_tab_launches(t), fc_megak_tab_runs(t));
        kb_drop(s, got);
        fc_megak_tab_free(t);
    }
    set_cfg(0, 0, 0, 0, 0);
    kb_write(s, init);
    kb_drop(s, init);
    kb_drop(s, ref);
    return bad;
}

/* Integers -> a device buffer (top-k expert ids, positions). */
static fc_buffer *kb_i32(kbufs *s, const int *v, int n)
{
    return kb_raw(s, v, (size_t)n * sizeof(int));
}

typedef struct {
    kbufs s;
    fc_buffer *x[KB_MAX];
    int i[8];
    float f[4];
} kcase;

/* GDN decode set at one row: conv, q/k norm + GQA, sigmoid, decay gate, recurrence, gated
 * norm (as the engine issues it), two consecutive tokens so the state carries. */
static void issue_gdn(void *p)
{
    kcase *k = p;
    fc_buffer **x = k->x;
    const int S = 128, nv = 16, nk = 8, kd = nk * S, vd = nv * S, conv = 2 * kd + vd;
    for (int tok = 0; tok < 2; tok++) {
        fc_ssm_conv1d_silu_ctx(g_ctx, x[0], x[1], x[2], x[3], conv, 4);
        fc_ssm_qknorm_gqa_ctx(g_ctx, x[3], x[4], x[5], x[6], nk, nv / nk, S, kd, vd, 1e-6f);
        fc_sigmoid_ctx(g_ctx, x[7], nv);
        fc_ssm_decay_gate_ctx(g_ctx, x[8], x[9], x[10], x[11], nv);
        fc_ssm_recurrence_ctx(g_ctx, x[12], x[4], x[5], x[6], x[11], x[7],
                              x[3], nv, S, 0.0883883f);
    }
    (void)conv;
}

static void test_body_gdn(void)
{
    kcase k = { 0 };
    const int S = 128, nv = 16, nk = 8, kd = nk * S, vd = nv * S, conv = 2 * kd + vd;
    k.x[0] = kb_f32(&k.s, conv, 1);
    k.x[1] = kb_f32(&k.s, conv * 4, 1);
    k.x[2] = kb_f32(&k.s, conv * 3, 1);
    k.x[3] = kb_f32(&k.s, conv > vd ? conv : vd, 0);
    k.x[4] = kb_f32(&k.s, vd, 0);
    k.x[5] = kb_f32(&k.s, vd, 0);
    k.x[6] = kb_f32(&k.s, vd, 0);
    k.x[7] = kb_f32(&k.s, nv, 1);
    k.x[8] = kb_f32(&k.s, nv, 1);
    k.x[9] = kb_f32(&k.s, nv, 1);
    k.x[10] = kb_f32(&k.s, nv, 1);
    k.x[11] = kb_f32(&k.s, nv, 0);
    k.x[12] = kb_f32(&k.s, nv * S * S, 1);
    ASSERT_TRUE(body_case("gdn set (1 row, 2 tokens)", &k.s, issue_gdn, &k, 0) == 0);
    kb_free(&k.s);
}

/* GDN rows-batched forms (decode at 2 / 4 rows) + gated norm (sigmoid gate). */
static void issue_gdn_nx(void *p)
{
    kcase *k = p;
    fc_buffer **x = k->x;
    const int S = 128, nv = 16, nk = 8, kd = nk * S, vd = nv * S, n = k->i[0];
    fc_ssm_qknorm_gqa_nx_ctx(g_ctx, x[0], x[1], x[2], x[3], nk, nv / nk, S, kd, vd, 1e-6f, n);
    fc_ssm_decay_gate_nx_ctx(g_ctx, x[4], x[5], x[6], x[7], nv, n);
    fc_ssm_gated_norm_gate_ctx(g_ctx, x[3], x[8], x[1], x[9], nv * n, S, 1e-6f, 1);
}

static void test_body_gdn_nx(void)
{
    for (int n = 2; n <= 4; n += 2) {
        kcase k = { 0 };
        const int S = 128, nv = 16, nk = 8, kd = nk * S, vd = nv * S, conv = 2 * kd + vd;
        k.i[0] = n;
        k.x[0] = kb_f32(&k.s, conv * n, 1);
        k.x[1] = kb_f32(&k.s, vd * n, 0);
        k.x[2] = kb_f32(&k.s, vd * n, 0);
        k.x[3] = kb_f32(&k.s, vd * n, 0);
        k.x[4] = kb_f32(&k.s, nv * n, 1);
        k.x[5] = kb_f32(&k.s, nv, 1);
        k.x[6] = kb_f32(&k.s, nv, 1);
        k.x[7] = kb_f32(&k.s, nv * n, 0);
        k.x[8] = kb_f32(&k.s, S, 1);
        k.x[9] = kb_f32(&k.s, vd * n, 0);
        char nm[48];
        snprintf(nm, sizeof(nm), "gdn nx set (%d rows)", n);
        ASSERT_TRUE(body_case(nm, &k.s, issue_gdn_nx, &k, 0) == 0);
        kb_free(&k.s);
    }
}

/* Dense matvecs at 1, 2 and 4 rows: Q8_0 (repacked) and F32, with the elementwise ops and a
 * device copy between them. */
static void issue_matvecs_nx(void *p)
{
    kcase *k = p;
    fc_buffer **x = k->x;
    const int rows = 2048, cols = 2048, n = k->i[1];
    if (n == 1)
        fc_matvec_q80_ctx(g_ctx, x[0], x[1], x[2], rows, cols, k->i[0]);
    else
        fc_matvec_q80_nx_ctx(g_ctx, x[0], x[1], x[2], rows, cols, k->i[0], n);
    fc_add_ctx(g_ctx, x[2], x[1], x[3], rows * n);
    fc_mul_ctx(g_ctx, x[3], x[1], x[3], rows * n);
    fc_buffer_copy_d2d_ctx(g_ctx, x[1], 0, x[3], 0, (size_t)rows * n * sizeof(float));
    fc_buffer_copy_d2d_ctx(g_ctx, x[6], 4, x[3], 8, 100);   /* unaligned: the byte path */
    if (n == 1)
        fc_matvec_f32_ctx(g_ctx, x[4], x[1], x[5], 64, cols, cols * 4);
    else
        fc_matvec_f32_nx_ctx(g_ctx, x[4], x[1], x[5], 64, cols, cols * 4, n);
    fc_moe_silu_mul_ctx(g_ctx, x[2], x[3], x[2], rows * n);
}

static void test_body_matvecs(void)
{
    const int ns[] = { 1, 2, 4 };
    for (int a = 0; a < 3; a++) {
        kcase k = { 0 };
        const int rows = 2048, cols = 2048, n = ns[a];
        int stride = 0;
        k.x[0] = q80_weight(rows, cols, &stride);
        k.s.b[k.s.n] = k.x[0];
        k.s.bytes[k.s.n++] = (size_t)rows * (size_t)stride;
        k.i[0] = stride;
        k.i[1] = n;
        k.x[1] = kb_f32(&k.s, cols * n, 1);
        k.x[2] = kb_f32(&k.s, rows * n, 0);
        k.x[3] = kb_f32(&k.s, rows * n, 0);
        k.x[4] = kb_f32(&k.s, 64 * cols, 1);
        k.x[5] = kb_f32(&k.s, 64 * n, 0);
        k.x[6] = kb_f32(&k.s, 64, 0);
        char nm[48];
        snprintf(nm, sizeof(nm), "matvecs + glue (%d rows)", n);
        ASSERT_TRUE(body_case(nm, &k.s, issue_matvecs_nx, &k, 0) == 0);
        kb_free(&k.s);
    }
}

/* Router top-k (rank form, as the engine at any row count), shared-expert dot gate, q/z
 * split, q/k norm + RoPE at a device position. */
static void issue_misc(void *p)
{
    kcase *k = p;
    fc_buffer **x = k->x;
    const int n = k->i[0], ne = 256, topk = 8, e = 2048;
    fc_moe_router_topk_nx_ctx(g_ctx, x[0], x[1], x[2], ne, topk, 1.0f, n);
    if (n == 1)
        fc_moe_shexp_dot_gate_ctx(g_ctx, x[3], x[4], x[5], e);
    else
        fc_moe_shexp_dot_gate_nx_ctx(g_ctx, x[3], x[4], x[5], e, n);
    fc_attn_qz_split_ctx(g_ctx, x[6], x[7], x[8], 8, 256, n);
    fc_attn_qknorm_rope_dpos_ctx(g_ctx, x[7], x[9], x[10], x[11], 8, 2, 256, 1e-6f, 64,
                                 k->s.b[k->s.n - 1], 1e7f);
}

static void test_body_misc(void)
{
    for (int n = 1; n <= 4; n += 3) {
        kcase k = { 0 };
        const int ne = 256, topk = 8, e = 2048;
        k.i[0] = n;
        k.x[0] = kb_f32(&k.s, ne * n, 1);
        int zi[64] = { 0 };
        k.x[1] = kb_i32(&k.s, zi, topk * n);
        k.x[2] = kb_f32(&k.s, topk * n, 0);
        k.x[3] = kb_f32(&k.s, e, 1);
        k.x[4] = kb_f32(&k.s, e * n, 1);
        k.x[5] = kb_f32(&k.s, e * n, 1);
        k.x[6] = kb_f32(&k.s, 2 * 8 * 256 * n, 1);
        k.x[7] = kb_f32(&k.s, 8 * 256 * n, 0);
        k.x[8] = kb_f32(&k.s, 8 * 256 * n, 0);
        k.x[9] = kb_f32(&k.s, 2 * 256 * n, 1);
        k.x[10] = kb_f32(&k.s, 256, 1);
        k.x[11] = kb_f32(&k.s, 256, 1);
        int pos[4] = { 4095, 17, 300, 9000 };
        kb_i32(&k.s, pos, 4);
        char nm[48];
        snprintf(nm, sizeof(nm), "router/gate/qz/rope (%d rows)", n);
        ASSERT_TRUE(body_case(nm, &k.s, issue_misc, &k, 0) == 0);
        kb_free(&k.s);
    }
}

/* Qwen3.6 decode set at 1-4 rows: RMSNorm over rows, per-head q/k norm, RoPE at per-row
 * device positions, the GDN slot conv + gated norm, the shared-expert gate + combine. */
static void issue_q36(void *p)
{
    kcase *k = p;
    fc_buffer **x = k->x;
    const int n = k->i[0], e = 2048, nh = 16, hd = 256, conv = 8192, nv = 32, S = 128;
    fc_rms_norm_nx_ctx(g_ctx, x[0], x[1], x[2], e, 1e-6f, n);
    fc_qk_rms_norm_ctx(g_ctx, x[3], x[4], nh * n, hd, 1e-6f);
    fc_rope_neox_partial_pos_ctx(g_ctx, x[3], nh, hd, 64, x[5], 1e7f, n);
    fc_ssm_conv1d_silu_slots_ctx(g_ctx, x[6], x[7], x[8], x[9], conv, 4, n, NULL);
    fc_ssm_gated_norm_ctx(g_ctx, x[9], x[10], x[11], x[12], nv * n, S, 1e-6f);
    fc_moe_shexp_gate_combine_nx_ctx(g_ctx, x[13], x[2], x[14], x[15], x[0], x[1], e, n);
}

static void test_body_q36(void)
{
    for (int n = 1; n <= 4; n += 3) {
        kcase k = { 0 };
        const int e = 2048, nh = 16, hd = 256, conv = 8192, nv = 32, S = 128;
        k.i[0] = n;
        k.x[0] = kb_f32(&k.s, e * n, 1);
        k.x[1] = kb_f32(&k.s, e * n, 1);
        k.x[2] = kb_f32(&k.s, e * n, 0);
        k.x[3] = kb_f32(&k.s, nh * hd * n, 1);
        k.x[4] = kb_f32(&k.s, hd, 1);
        int pos[4] = { 4095, 17, 300, 9000 };
        k.x[5] = kb_i32(&k.s, pos, 4);
        k.x[6] = kb_f32(&k.s, conv * n, 1);
        k.x[7] = kb_f32(&k.s, conv * 4, 1);
        k.x[8] = kb_f32(&k.s, conv * 3 * n, 1);
        k.x[9] = kb_f32(&k.s, conv * n, 0);
        k.x[10] = kb_f32(&k.s, S, 1);
        k.x[11] = kb_f32(&k.s, conv * n, 1);
        k.x[12] = kb_f32(&k.s, nv * S * n, 0);
        k.x[13] = kb_f32(&k.s, e, 1);
        k.x[14] = kb_f32(&k.s, e * n, 1);
        k.x[15] = kb_f32(&k.s, e * n, 1);
        char nm[48];
        snprintf(nm, sizeof(nm), "q36 norm/rope/conv/gate (%d rows)", n);
        ASSERT_TRUE(body_case(nm, &k.s, issue_q36, &k, 0) == 0);
        kb_free(&k.s);
    }
}

/* A kernel with no body (fc_silu) between two bodies: recorded as a launch between two
 * megakernel runs, and the replay is exact. */
static void issue_mixed(void *p)
{
    kcase *k = p;
    fc_add_ctx(g_ctx, k->x[0], k->x[1], k->x[2], H);
    fc_silu_ctx(g_ctx, k->x[2], k->x[3], H);
    fc_add_ctx(g_ctx, k->x[3], k->x[0], k->x[2], H);
}

static void test_launch_items(void)
{
    kcase k = { 0 };
    for (int i = 0; i < 4; i++)
        k.x[i] = kb_f32(&k.s, H, i < 2);
    ASSERT_TRUE(fc_megak_has_body_ctx(g_ctx, "fc_silu") == 0);
    ASSERT_TRUE(body_case("add, silu (launch), add", &k.s, issue_mixed, &k, 1) == 0);
    kb_free(&k.s);
}

/* Red: an independent group around two DEPENDENT ops (y2 = W y1 reads all of y1 = W a, which
 * every physical block writes a part of) must differ from the launched chain: the barrier
 * between them is needed. */
static void test_red_group(void)
{
    kcase k = { 0 };
    int stride = 0;
    k.x[0] = q80_weight(H, H, &stride);
    k.s.b[k.s.n] = k.x[0];
    k.s.bytes[k.s.n++] = (size_t)H * (size_t)stride;
    k.x[1] = kb_f32(&k.s, H, 1);
    k.x[2] = kb_f32(&k.s, H, 0);
    k.x[3] = kb_f32(&k.s, H, 0);
    unsigned char **init = kb_read(&k.s);
    fc_matvec_q80_ctx(g_ctx, k.x[0], k.x[1], k.x[2], H, H, stride);
    fc_matvec_q80_ctx(g_ctx, k.x[0], k.x[2], k.x[3], H, H, stride);
    unsigned char **ref = kb_read(&k.s);
    int differ = 0;
    for (int rep = 0; rep < 10; rep++) {
        kb_write(&k.s, init);
        ASSERT_TRUE(fc_megak_record_begin(g_ctx) == 0);
        fc_megak_group_begin(g_ctx);
        fc_matvec_q80_ctx(g_ctx, k.x[0], k.x[1], k.x[2], H, H, stride);
        fc_matvec_q80_ctx(g_ctx, k.x[0], k.x[2], k.x[3], H, H, stride);
        fc_megak_group_end(g_ctx);
        fc_megak_tab *t = fc_megak_record_end(g_ctx);
        ASSERT_NOT_NULL(t);
        ASSERT_TRUE(fc_megak_tab_barriers(t) == 0);
        set_cfg(13, 0, 0, 0, 0);
        ASSERT_TRUE(fc_megak_launch(t) == 0);
        ASSERT_TRUE(fc_megak_check(g_ctx) == 0);
        unsigned char **got = kb_read(&k.s);
        differ += kb_diff(&k.s, ref, got) != 0;
        set_cfg(0, 0, 0, 0, 0);
        fc_megak_tab_free(t);
        kb_drop(&k.s, got);
    }
    printf("    red_group: %d/10 replays differ (must be > 0)\n", differ);
    ASSERT_TRUE(differ > 0);
    kb_drop(&k.s, init);
    kb_drop(&k.s, ref);
    kb_free(&k.s);
}

/* Two dies (the TP rank pair, both dies of a board): each adds, the pair exchanges halves
 * through fc_xchg_2d (device counters, the pull side spins on the peer), each adds again.
 * Recorded as one set across both contexts: each die's megakernel waits on the other's
 * inside the exchange op. Replays = the launched pair, byte for byte, three times over. */
#define PX_N 4096   /* floats per die's half */

static fc_buffer *pair_f32(fc_cuda_ctx *c, int n, int random)
{
    float *h = malloc((size_t)n * sizeof(float));
    for (int i = 0; h && i < n; i++)
        h[i] = random ? (float)((int)(rng() % 2001) - 1000) / 1000.0f : 0.0f;
    fc_buffer *b = h ? fc_buffer_from_ptr_ctx(c, h, (size_t)n * sizeof(float)) : NULL;
    free(h);
    return b;
}

typedef struct {
    fc_cuda_ctx *c[2];
    fc_buffer *x[2], *y[2], *d[2], *z[2], *sync[2];
} pair_t;

static int pair_issue(pair_t *p)
{
    const size_t half = (size_t)PX_N * sizeof(float);
    for (int r = 0; r < 2; r++)
        fc_add_ctx(p->c[r], p->x[r], p->x[r], p->y[r], PX_N);
    if (fc_xchg_2d_async(p->d[0], 0, half, 2 * half, p->y[0], p->y[1], half, half, 1, p->sync[0],
                         p->sync[1], 0, p->c[0]) != 0 ||
        fc_xchg_2d_async(p->d[1], half, 0, 2 * half, p->y[1], p->y[0], half, half, 1, p->sync[1],
                         p->sync[0], 0, p->c[1]) != 0)
        return -1;
    for (int r = 0; r < 2; r++)
        fc_add_ctx(p->c[r], p->d[r], p->d[r], p->z[r], 2 * PX_N);
    return 0;
}

static void pair_read(pair_t *p, float **o)
{
    for (int r = 0; r < 2; r++) {
        fc_sync_ctx(p->c[r]);
        o[r] = malloc((size_t)2 * PX_N * sizeof(float));
        fc_buffer_to_cpu(p->z[r], o[r]);
    }
}

static void test_pair_xchg(void)
{
    pair_t p;
    memset(&p, 0, sizeof(p));
    p.c[0] = g_ctx;
    p.c[1] = fc_cuda_init_device(1);
    if (!p.c[1] || fc_cuda_enable_peer(p.c[0], p.c[1]) != 0 || !fc_megak_available_ctx(p.c[1])) {
        printf("    pair_xchg: SKIPPED (no second die with peer access)\n");
        fc_cuda_ctx_free(p.c[1]);
        return;
    }
    static const unsigned char zero[4 * FC_XCHG_SYNC_BYTES];
    for (int r = 0; r < 2; r++) {
        p.x[r] = pair_f32(p.c[r], PX_N, 1);
        p.y[r] = pair_f32(p.c[r], PX_N, 0);
        p.d[r] = pair_f32(p.c[r], 2 * PX_N, 0);
        p.z[r] = pair_f32(p.c[r], 2 * PX_N, 0);
        p.sync[r] = fc_buffer_from_ptr_ctx(p.c[r], zero, sizeof(zero));
        ASSERT_TRUE(p.x[r] && p.y[r] && p.d[r] && p.z[r] && p.sync[r]);
    }
    float *ref[2], *got[2];
    ASSERT_TRUE(pair_issue(&p) == 0);
    pair_read(&p, ref);
    int bad = 0;
    for (int rep = 0; rep < 3; rep++) {
        for (int r = 0; r < 2; r++) {   /* poison the outputs */
            fc_buffer *zz = pair_f32(p.c[r], 2 * PX_N, 0);
            fc_buffer_copy_d2d_ctx(p.c[r], p.z[r], 0, zz, 0, (size_t)2 * PX_N * sizeof(float));
            fc_buffer_copy_d2d_ctx(p.c[r], p.d[r], 0, zz, 0, (size_t)2 * PX_N * sizeof(float));
            fc_sync_ctx(p.c[r]);
            fc_buffer_free(zz);
        }
        ASSERT_TRUE(fc_megak_record_begin_set(p.c, 2) == 0);
        ASSERT_TRUE(pair_issue(&p) == 0);
        fc_megak_tab *t = fc_megak_record_end_set();
        ASSERT_NOT_NULL(t);
        if (rep == 0)
            printf("    pair_xchg: ops %d, launches %d, runs %d\n", fc_megak_tab_ops(t),
                   fc_megak_tab_launches(t), fc_megak_tab_runs(t));
        ASSERT_TRUE(fc_megak_tab_launches(t) == 0 && fc_megak_tab_runs(t) == 2);
        ASSERT_TRUE(fc_megak_launch(t) == 0);
        int ab0 = fc_megak_check(p.c[0]), ab1 = fc_megak_check(p.c[1]);
        pair_read(&p, got);
        for (int r = 0; r < 2; r++) {
            bad += memcmp(ref[r], got[r], (size_t)2 * PX_N * sizeof(float)) != 0;
            free(got[r]);
        }
        printf("    pair_xchg replay %d: abort %d/%d, %s\n", rep, ab0, ab1,
               bad ? "DIFFERS" : "exact");
        bad += ab0 != 0 || ab1 != 0;
        fc_megak_tab_free(t);
    }
    ASSERT_TRUE(bad == 0);
    for (int r = 0; r < 2; r++) {
        free(ref[r]);
        fc_buffer_free(p.x[r]);
        fc_buffer_free(p.y[r]);
        fc_buffer_free(p.d[r]);
        fc_buffer_free(p.z[r]);
        fc_buffer_free(p.sync[r]);
    }
    fc_cuda_ctx_free(p.c[1]);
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
    RUN_TEST(graph_items);
    RUN_TEST(refusals);
    RUN_TEST(launch_items);
    RUN_TEST(body_gdn);
    RUN_TEST(body_gdn_nx);
    RUN_TEST(body_matvecs);
    RUN_TEST(body_misc);
    RUN_TEST(body_q36);
    RUN_TEST(red_group);
    RUN_TEST(pair_xchg);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
