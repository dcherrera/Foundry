/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_hc_pair.c — a mixer split by U columns over the two dies of a board (fc_hc_mix_pair_ctx)
 * vs the whole mixer on one die (fc_hc_mix_ctx). TWO K80 dies of one board (devices 0 and 1).
 *
 * Qwen4 shape (n_embd 2048, 4 streams, rank 256, lanes-layout Q8_0, merged [D;J] as two views),
 * n = 1..4 tokens, with and without the fused combine. Each die's m, Xn, lo, inject and
 * combined X must equal the one-die call's byte for byte, over several calls in a row (the slot
 * counters advance) with m poisoned before each. Then the timing: microseconds per mixer with
 * the whole mixer on both dies at once (today's tensor-parallel pair), the pair split, and the
 * whole mixer on one die alone.
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_HC_RED=10 (the last block skips the wait
 * and the pull): the partner's columns of m stay poisoned, so the test fails.
 *
 * Build: make USE_CUDA=1 test-hc-pair. `test_hc_pair --timing` runs only the timing.
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define E 2048
#define HC 4
#define LR 256
#define HCD (HC * E)
#define ROWS (LR + HC)
#define NMAX 4
#define REPS 200
#define CALLS 3

static fc_cuda_ctx *g_c[2];
static uint32_t g_rng = 0x2545F491u;

static uint32_t rnd32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static float frand(void) { return (float)(rnd32() >> 8) / 8388608.0f - 1.0f; }

/* Random GGUF Q8_0 rows (codes uniform, fp16 scale 0x1419, about 0.001), then the lanes layout. */
static uint8_t *q8l_rows(size_t rows, size_t cols) {
    const size_t stride = cols / 32 * 34;
    uint8_t *q = malloc(rows * stride), *l = malloc(rows * stride);
    if (!q || !l) {
        free(q);
        free(l);
        return NULL;
    }
    for (size_t r = 0; r < rows; r++)
        for (size_t b = 0; b < cols / 32; b++) {
            uint8_t *blk = q + r * stride + b * 34;
            blk[0] = 0x19;
            blk[1] = 0x14;
            for (int k = 0; k < 32; k++)
                blk[2 + k] = (uint8_t)(rnd32() >> 24);
        }
    const int rc = fc_hc_q8l_pack(q, l, rows, cols, stride);
    free(q);
    if (rc != 0) {
        free(l);
        return NULL;
    }
    return l;
}

static float *floats(size_t n, float scale, float offset) {
    float *h = malloc(n * sizeof(float));
    for (size_t i = 0; h && i < n; i++)
        h[i] = offset + scale * frand();
    return h;
}

/* One die's copy of the weights and of one call's buffers. */
typedef struct {
    fc_buffer *gamma, *dj, *inj_view, *up;
    fc_buffer *X, *y, *injp, *Xo, *m, *inj, *xn, *lo, *sync;
    fc_hc_weights w;
} die_t;

typedef struct {
    float *gamma, *X, *y, *injp;
    uint8_t *dj, *up;
} host_t;

static int die_init(die_t *d, fc_cuda_ctx *c, const host_t *h) {
    static const uint8_t zero[FC_XCHG_SYNC_BYTES];
    const size_t ds = HCD / 32 * 34, us = LR / 32 * 34, f = sizeof(float);
    memset(d, 0, sizeof(*d));
    d->gamma = fc_buffer_from_ptr_ctx(c, h->gamma, HCD * f);
    d->dj = fc_buffer_from_ptr_ctx(c, h->dj, ROWS * ds);
    d->up = fc_buffer_from_ptr_ctx(c, h->up, HCD * us);
    d->X = fc_buffer_from_ptr_ctx(c, h->X, (size_t)NMAX * HCD * f);
    d->y = fc_buffer_from_ptr_ctx(c, h->y, (size_t)NMAX * E * f);
    d->injp = fc_buffer_from_ptr_ctx(c, h->injp, (size_t)NMAX * HC * f);
    d->Xo = fc_buffer_alloc_ctx(c, (size_t)NMAX * HCD * f);
    d->m = fc_buffer_alloc_ctx(c, (size_t)NMAX * E * f);
    d->inj = fc_buffer_alloc_ctx(c, (size_t)NMAX * HC * f);
    d->xn = fc_buffer_alloc_ctx(c, (size_t)NMAX * HCD * f);
    d->lo = fc_buffer_alloc_ctx(c, (size_t)NMAX * LR * f);
    d->sync = fc_buffer_from_ptr_ctx(c, zero, sizeof(zero));
    if (!d->gamma || !d->dj || !d->up || !d->X || !d->y || !d->injp || !d->Xo || !d->m ||
        !d->inj || !d->xn || !d->lo || !d->sync)
        return -1;
    d->inj_view = fc_buffer_offset_view(d->dj, (size_t)LR * ds);
    d->w = (fc_hc_weights){ d->gamma, d->dj, d->inj_view, d->up, FC_HC_WTYPE_Q8_0_LANES, (int)ds,
                            (int)us };
    return d->inj_view ? 0 : -1;
}

static void die_free(die_t *d) {
    fc_buffer *b[] = { d->gamma, d->dj, d->up, d->X, d->y, d->injp, d->Xo, d->m, d->inj, d->xn,
                       d->lo, d->sync };
    if (d->inj_view)
        fc_buffer_free_view(d->inj_view);
    for (size_t i = 0; i < sizeof(b) / sizeof(b[0]); i++)
        fc_buffer_free(b[i]);
}

static fc_hc_io die_io(const die_t *d, int with_y) {
    return (fc_hc_io){ d->X, with_y ? d->y : NULL, with_y ? d->injp : NULL,
                       with_y ? d->Xo : NULL, d->m, d->inj, d->xn, d->lo };
}

static const fc_hc_dims g_dims = { E, HC, LR, 1e-6f };

/* The outputs of one call, read back: m, Xn, lo, inject, combined X. */
typedef struct {
    float m[NMAX * E], xn[NMAX * HCD], lo[NMAX * LR], inj[NMAX * HC], Xo[NMAX * HCD];
} out_t;

static void die_read(const die_t *d, int n, int with_y, out_t *o) {
    const size_t f = sizeof(float);
    fc_buffer_to_cpu_n(d->m, o->m, (size_t)n * E * f);
    fc_buffer_to_cpu_n(d->xn, o->xn, (size_t)n * HCD * f);
    fc_buffer_to_cpu_n(d->lo, o->lo, (size_t)n * LR * f);
    fc_buffer_to_cpu_n(d->inj, o->inj, (size_t)n * HC * f);
    if (with_y)
        fc_buffer_to_cpu_n(d->Xo, o->Xo, (size_t)n * HCD * f);
}

static int out_same(const out_t *a, const out_t *b, int n, int with_y) {
    const size_t f = sizeof(float);
    return memcmp(a->m, b->m, (size_t)n * E * f) == 0 && memcmp(a->xn, b->xn, (size_t)n * HCD * f) == 0 &&
           memcmp(a->lo, b->lo, (size_t)n * LR * f) == 0 &&
           memcmp(a->inj, b->inj, (size_t)n * HC * f) == 0 &&
           (!with_y || memcmp(a->Xo, b->Xo, (size_t)n * HCD * f) == 0);
}

static void poison_m(die_t *d) {
    static float junk[NMAX * E];
    memset(junk, 0x7f, sizeof(junk));   /* 3.39e38, never a mixer output */
    fc_buffer_from_cpu_n(d->m, junk, sizeof(junk));
}

static int pair_call(die_t *d, int n, int with_y) {
    for (int r = 0; r < 2; r++) {
        const fc_hc_io io = die_io(&d[r], with_y);
        if (fc_hc_mix_pair_ctx(g_c[r], &g_dims, &d[r].w, &io, n, r, d[1 - r].m, d[r].sync,
                               d[1 - r].sync, 0) != 0)
            return -1;
    }
    return 0;
}

static die_t g_d[2];
static host_t g_h;

static void test_pair_bits(void) {
    static out_t ref, got;
    int bad = 0, calls = 0;
    for (int with_y = 0; with_y <= 1; with_y++)
        for (int n = 1; n <= NMAX; n++) {
            ASSERT_TRUE(fc_hc_pair_ok_ctx(g_c[0], &g_dims, &g_d[0].w, n));
            const fc_hc_io io = die_io(&g_d[0], with_y);
            ASSERT_TRUE(fc_hc_mix_ctx(g_c[0], &g_dims, &g_d[0].w, &io, n) == 0);
            fc_sync_ctx(g_c[0]);
            die_read(&g_d[0], n, with_y, &ref);
            for (int k = 0; k < CALLS; k++) {
                for (int r = 0; r < 2; r++) {
                    poison_m(&g_d[r]);
                    fc_sync_ctx(g_c[r]);
                }
                ASSERT_TRUE(pair_call(g_d, n, with_y) == 0);
                for (int r = 0; r < 2; r++) {
                    fc_sync_ctx(g_c[r]);
                    die_read(&g_d[r], n, with_y, &got);
                    const int same = out_same(&ref, &got, n, with_y);
                    bad += !same;
                    calls++;
                    if (!same)
                        printf("    n=%d combine=%d call %d die %d: DIFFERS from the one-die mixer\n",
                               n, with_y, k, r);
                }
            }
        }
    printf("    pair bits: %d of %d die-calls differ from the one-die mixer (must be 0)\n", bad,
           calls);
    ASSERT_INT_EQ(bad, 0);
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}

/* Microseconds per mixer: arm 0 the whole mixer on both dies, 1 the pair split, 2 die 0 alone. */
static double time_arm(int arm, int n) {
    double t0 = 0.0;
    for (int it = 0; it < REPS + 5; it++) {
        if (it == 5) {
            for (int r = 0; r < 2; r++)
                fc_sync_ctx(g_c[r]);
            t0 = now_us();
        }
        if (arm == 1) {
            if (pair_call(g_d, n, 1) != 0)
                return -1.0;
            continue;
        }
        for (int r = 0; r < (arm == 0 ? 2 : 1); r++) {
            const fc_hc_io io = die_io(&g_d[r], 1);
            if (fc_hc_mix_ctx(g_c[r], &g_dims, &g_d[r].w, &io, n) != 0)
                return -1.0;
        }
    }
    for (int r = 0; r < 2; r++)
        fc_sync_ctx(g_c[r]);
    return (now_us() - t0) / REPS;
}

static void test_pair_timing(void) {
    printf("    us per mixer (with the combine; REPS %d): whole on both dies | pair split | whole, one die\n",
           REPS);
    for (int n = 1; n <= NMAX; n++) {
        const double a = time_arm(0, n), b = time_arm(1, n), c = time_arm(2, n);
        ASSERT_TRUE(a > 0.0 && b > 0.0 && c > 0.0);
        printf("    n=%d  %7.1f | %7.1f | %7.1f  (pair saves %.1f us a mixer)\n", n, a, b, c, a - b);
    }
}

int main(int argc, char **argv) {
    const int timing_only = argc == 2 && strcmp(argv[1], "--timing") == 0;
    g_c[0] = fc_cuda_init_device(0);
    g_c[1] = fc_cuda_init_device(1);
    if (!g_c[0] || !g_c[1] || fc_cuda_devices_same_board(0, 1) != 1 ||
        fc_cuda_enable_peer(g_c[0], g_c[1]) != 0) {
        printf("test_hc_pair: SKIPPED (needs devices 0 and 1 on one board with peer access)\n");
        fc_cuda_ctx_free(g_c[0]);
        fc_cuda_ctx_free(g_c[1]);
        return 2;
    }
    g_h.gamma = floats(HCD, 0.1f, 1.0f);
    g_h.X = floats((size_t)NMAX * HCD, 1.0f, 0.0f);
    g_h.y = floats((size_t)NMAX * E, 1.0f, 0.0f);
    g_h.injp = floats((size_t)NMAX * HC, 1.0f, 0.0f);
    g_h.dj = q8l_rows(ROWS, HCD);
    g_h.up = q8l_rows(HCD, LR);
    if (!g_h.gamma || !g_h.X || !g_h.y || !g_h.injp || !g_h.dj || !g_h.up ||
        die_init(&g_d[0], g_c[0], &g_h) != 0 || die_init(&g_d[1], g_c[1], &g_h) != 0) {
        printf("test_hc_pair: setup failed\n");
        return 1;
    }
    if (!timing_only)
        RUN_TEST(pair_bits);
    RUN_TEST(pair_timing);
    TEST_REPORT();
    for (int r = 0; r < 2; r++) {
        die_free(&g_d[r]);
        fc_cuda_ctx_free(g_c[r]);
    }
    free(g_h.gamma);
    free(g_h.X);
    free(g_h.y);
    free(g_h.injp);
    free(g_h.dj);
    free(g_h.up);
    return __ft_failed > 0 ? 1 : 0;
}
