/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file test_matvec_q80_run.c
 * @brief The Q8_0 run order (fc_cuda_set_q80_run, matvec_q80_run.cuh) on ONE K80 die.
 * @status complete
 * @issues none
 * @todo none
 *
 * With the run order on, every Q8_0 path must give the bits of a CPU replica of that order
 * (per lane s of a row's 8: a = q0 * x0, fma q1..q3 in order; chain j = block index mod 4 takes
 * fma(d, a, P_j); the 4/2/1 lane tree; (S0 + S2) + (S1 + S3)): fc_matvec_q80_ctx, _nx_ctx at
 * n = 2 / 3 / 4 / 5 / 8 (nx2, the row tiles or _nx by the grid rule), _multi_ctx, _multi_nx_ctx,
 * and fc_fused_multi Q8_0 segments (kind 0 = fc_matvec_q80_ctx's bytes, kind 2 = the pair then
 * fc_moe_silu_mul). It must differ from the exact order (it is engaged) and stay within 1e-5 of
 * a row's L1 size; with it off, and on a non-G4 layout (cols % 128 != 0), the bytes must be the
 * exact order's. Shapes: Qwen4's per-rank decode matvecs (cols 2048 / 4096 / 512). Then us per
 * call, exact vs run, interleaved. Red: build the PTX with -DFC_Q80_RUN_RED (the a chain starts
 * at byte 3): the replica checks must fail.
 *
 * Build: make USE_CUDA=1 test-matvec-q80-run
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The replica's order must survive the test build's -ffast-math (no reassociation, no contraction). */
#if defined(__GNUC__) && !defined(__clang__)
#define Q80_RUN_STRICT __attribute__((optimize("no-fast-math", "fp-contract=off")))
#else
#define Q80_RUN_STRICT
#endif

static uint32_t rng_state = 2463534242u;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static Q80_RUN_STRICT float half_to_float(uint16_t h)
{
    const int e = (h >> 10) & 31, m = h & 1023;   /* normal halves only (d in [2^-14, 2^-10)) */
    return ldexpf((float)(1024 + m), e - 25);
}

/* A random GGUF Q8_0 matrix: raw bytes (for the replica) and the repacked device buffer. */
typedef struct {
    int rows, cols, stride;
    uint8_t *raw;
    fc_buffer *w;
} q80m;

static int q80m_make(q80m *m, int rows, int cols)
{
    const size_t n = (size_t)rows * (size_t)(cols / 32);
    const size_t rb = fc_repack_row_bytes(8, cols);
    uint8_t *rep = malloc((size_t)rows * rb);
    m->rows = rows;
    m->cols = cols;
    m->stride = (int)rb;
    m->raw = malloc(n * 34);
    m->w = NULL;
    for (size_t i = 0; m->raw && i < n; i++) {
        uint16_t d = (uint16_t)(0x0400 + rng() % 0x1000);
        memcpy(m->raw + 34 * i, &d, 2);
        for (int j = 0; j < 32; j++)
            m->raw[34 * i + 2 + j] = (uint8_t)rng();
    }
    if (m->raw && rep && fc_repack_weight(8, m->raw, rep, rows, cols) == 0)
        m->w = fc_buffer_from_ptr(rep, (size_t)rows * rb);
    free(rep);
    return m->w ? 0 : -1;
}

static void q80m_free(q80m *m)
{
    free(m->raw);
    fc_buffer_free(m->w);
}

static float *rand_x(size_t n)
{
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; x && i < n; i++)
        x[i] = ((float)(int)(rng() % 20001) - 10000.0f) * 1e-4f;
    return x;
}

/* One row in the run order (the replica), and in exact arithmetic (double, for the size check). */
static Q80_RUN_STRICT float replica_row(const q80m *m, int r, const float *x, double *l1)
{
    const int nb = m->cols / 32;
    float p[8][4] = { { 0 } };
    *l1 = 0.0;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = m->raw + ((size_t)r * nb + k) * 34;
        uint16_t dh;
        memcpy(&dh, b, 2);
        const float d = half_to_float(dh);
        for (int s = 0; s < 8; s++) {
            const float *xs = x + 32 * k + 4 * s;
            const int8_t *q = (const int8_t *)(b + 2 + 4 * s);
            float a = (float)q[0] * xs[0];
            a = fmaf((float)q[1], xs[1], a);
            a = fmaf((float)q[2], xs[2], a);
            a = fmaf((float)q[3], xs[3], a);
            p[s][k & 3] = fmaf(d, a, p[s][k & 3]);
            for (int e = 0; e < 4; e++)
                *l1 += fabs((double)d * q[e] * xs[e]);
        }
    }
    float S[4];
    for (int j = 0; j < 4; j++)
        S[j] = ((p[0][j] + p[4][j]) + (p[2][j] + p[6][j])) + ((p[1][j] + p[5][j]) + (p[3][j] + p[7][j]));
    return (S[0] + S[2]) + (S[1] + S[3]);
}

/* Compare n token rows of device output against the replica (same bytes) and, when exact is
 * given, against the exact order (must differ somewhere, within 1e-5 of the row's L1 size). */
static int check_rows(const char *what, const q80m *m, const float *x, int n, fc_buffer *got,
                      fc_buffer *exact)
{
    const size_t cnt = (size_t)n * (size_t)m->rows;
    float *g = malloc(cnt * sizeof(float)), *e = exact ? malloc(cnt * sizeof(float)) : NULL;
    int bad = 0, moved = 0;
    double worst = 0.0;
    fc_buffer_to_cpu_n(got, g, cnt * sizeof(float));
    if (e)
        fc_buffer_to_cpu_n(exact, e, cnt * sizeof(float));
    for (int t = 0; t < n; t++)
        for (int r = 0; r < m->rows; r++) {
            double l1;
            const float want = replica_row(m, r, x + (size_t)t * m->cols, &l1);
            const float v = g[(size_t)t * m->rows + r];
            if (memcmp(&v, &want, sizeof v) != 0 && bad++ < 3)
                printf("    %s: token %d row %d %.9g, replica %.9g\n", what, t, r, v, want);
            if (e) {
                const float ev = e[(size_t)t * m->rows + r];
                moved += memcmp(&v, &ev, sizeof v) != 0;
                if (fabs((double)v - ev) / (l1 > 0 ? l1 : 1) > worst)
                    worst = fabs((double)v - ev) / (l1 > 0 ? l1 : 1);
            }
        }
    if (e)
        printf("    %s %dx%d n=%d: %d replica mismatches, %d of %zu outputs moved vs exact, "
               "max |run - exact| / L1 %.2e\n", what, m->rows, m->cols, n, bad, moved, cnt, worst);
    free(g);
    free(e);
    return bad == 0 && (!exact || (moved > 0 && worst < 1e-5));
}

static fc_buffer *upload(const float *x, size_t n)
{
    return fc_buffer_from_ptr(x, n * sizeof(float));
}

/* Single and batched widths on one matrix: run vs replica and vs exact. */
static int check_widths(int rows, int cols)
{
    static const int widths[] = { 1, 2, 3, 4, 5, 8 };
    fc_cuda_ctx *ctx = fc_default_ctx();
    q80m m;
    int ok = q80m_make(&m, rows, cols) == 0;
    for (size_t wi = 0; ok && wi < sizeof widths / sizeof widths[0]; wi++) {
        const int n = widths[wi];
        float *x = rand_x((size_t)n * cols);
        fc_buffer *xb = upload(x, (size_t)n * cols);
        fc_buffer *run = fc_buffer_alloc((size_t)n * rows * sizeof(float));
        fc_buffer *ex = fc_buffer_alloc((size_t)n * rows * sizeof(float));
        const char *what = n == 1 ? "single" : "nx";
        fc_cuda_set_q80_run(ctx, 0);
        if (n == 1)
            fc_matvec_q80_ctx(ctx, m.w, xb, ex, rows, cols, m.stride);
        else
            fc_matvec_q80_nx_ctx(ctx, m.w, xb, ex, rows, cols, m.stride, n);
        ok = fc_cuda_set_q80_run(ctx, 1) == 0 && ok;
        if (n == 1)
            fc_matvec_q80_ctx(ctx, m.w, xb, run, rows, cols, m.stride);
        else
            fc_matvec_q80_nx_ctx(ctx, m.w, xb, run, rows, cols, m.stride, n);
        fc_cuda_set_q80_run(ctx, 0);
        fc_sync_ctx(ctx);
        ok = check_rows(what, &m, x, n, run, ex) && ok;
        fc_buffer_free(xb);
        fc_buffer_free(run);
        fc_buffer_free(ex);
        free(x);
    }
    q80m_free(&m);
    return ok;
}

static void test_widths(void)
{
    fc_cuda_set_q80_run(fc_default_ctx(), 0);   /* a failed test before may have left it on */
    ASSERT_TRUE(check_widths(4096, 2048));   /* GDN qkv, QSA q (the tiles at n = 3-5) */
    ASSERT_TRUE(check_widths(1024, 4096));   /* ssm_out / attn_o half */
    ASSERT_TRUE(check_widths(256, 2048));    /* shared-expert gate / up (_nx by the grid rule) */
    ASSERT_TRUE(check_widths(1024, 512));    /* shared-expert down half */
}

/* fc_matvec_q80_multi_ctx / _multi_nx_ctx in the run order: each part's replica bytes. */
static void test_multi(void)
{
    fc_cuda_set_q80_run(fc_default_ctx(), 0);   /* a failed test before may have left it on */
    static const int rows[] = { 4096, 2048, 16, 16 };   /* GDN qkv / z / beta / alpha */
    fc_cuda_ctx *ctx = fc_default_ctx();
    const int cols = 2048;
    q80m m[4];
    fc_buffer *w[4], *out[4];
    int st[4], rr[4], ok = 1;
    for (int i = 0; i < 4; i++) {
        ok = q80m_make(&m[i], rows[i], cols) == 0 && ok;
        w[i] = m[i].w;
        st[i] = m[i].stride;
        rr[i] = rows[i];
        out[i] = fc_buffer_alloc(2 * (size_t)rows[i] * sizeof(float));
    }
    for (int n = 1; ok && n <= 2; n++) {
        float *x = rand_x((size_t)n * cols);
        fc_buffer *xb = upload(x, (size_t)n * cols);
        ASSERT_TRUE(fc_cuda_set_q80_run(ctx, 1) == 0);
        const int rc = n == 1 ? fc_matvec_q80_multi_ctx(ctx, 4, w, out, rr, st, xb, cols)
                              : fc_matvec_q80_multi_nx_ctx(ctx, 4, w, out, rr, st, xb, cols, 2);
        fc_cuda_set_q80_run(ctx, 0);
        fc_sync_ctx(ctx);
        ASSERT_TRUE(rc == 0);
        for (int i = 0; i < 4; i++)
            ASSERT_TRUE(check_rows(n == 1 ? "multi" : "multi_nx2", &m[i], x, n, out[i], NULL));
        fc_buffer_free(xb);
        free(x);
    }
    for (int i = 0; i < 4; i++) {
        q80m_free(&m[i]);
        fc_buffer_free(out[i]);
    }
}

/* fc_fused_multi with a kind 0 segment and a kind 2 pair, descriptors built with run on. */
static void test_fused(void)
{
    fc_cuda_set_q80_run(fc_default_ctx(), 0);   /* a failed test before may have left it on */
    fc_cuda_ctx *ctx = fc_default_ctx();
    const int cols = 2048, rows = 256;
    q80m g, u;
    int ok = q80m_make(&g, rows, cols) == 0 && q80m_make(&u, rows, cols) == 0;
    float *x = rand_x(cols);
    fc_buffer *xb = upload(x, cols), *o0 = fc_buffer_alloc(rows * sizeof(float));
    fc_buffer *o2 = fc_buffer_alloc(rows * sizeof(float)), *rg = fc_buffer_alloc(rows * sizeof(float));
    fc_buffer *ru = fc_buffer_alloc(rows * sizeof(float));
    fc_fused_seg s[2];
    int blocks = 0, sh = 0;
    memset(s, 0, sizeof s);
    s[0] = (fc_fused_seg){ .w = g.w, .out = o0, .rows = rows, .cols = cols, .row_stride = g.stride,
                           .kind = 0, .qtype = 8 };
    s[1] = (fc_fused_seg){ .w = g.w, .w2 = u.w, .out = o2, .rows = rows, .cols = cols,
                           .row_stride = g.stride, .kind = 2, .qtype = 8 };
    ASSERT_TRUE(ok && fc_cuda_set_q80_run(ctx, 1) == 0);
    fc_buffer *desc = ok ? fc_fused_build_ctx(ctx, s, 2, &blocks, &sh) : NULL;
    ASSERT_TRUE(desc != NULL);
    if (desc) {
        fc_fused_multi_ctx(ctx, desc, 2, blocks, sh, xb);
        fc_matvec_q80_ctx(ctx, g.w, xb, rg, rows, cols, g.stride);
        fc_matvec_q80_ctx(ctx, u.w, xb, ru, rows, cols, u.stride);
        fc_sync_ctx(ctx);
        ASSERT_TRUE(check_rows("fused kind 0", &g, x, 1, o0, NULL));
        fc_moe_silu_mul_ctx(ctx, rg, ru, rg, rows);
        fc_sync_ctx(ctx);
        float a[256], b[256];
        fc_buffer_to_cpu_n(o2, a, sizeof a);
        fc_buffer_to_cpu_n(rg, b, sizeof b);
        printf("    fused kind 2 vs run pair + silu_mul: %s\n", memcmp(a, b, sizeof a) ? "DIFFER" : "same bytes");
        ASSERT_TRUE(memcmp(a, b, sizeof a) == 0);
    }
    fc_cuda_set_q80_run(ctx, 0);
    fc_buffer_free(desc);
    fc_buffer_free(xb);
    fc_buffer_free(o0);
    fc_buffer_free(o2);
    fc_buffer_free(rg);
    fc_buffer_free(ru);
    q80m_free(&g);
    q80m_free(&u);
    free(x);
}

/* Off again, and a non-G4 layout with it on: the exact order's bytes. */
static void test_exact_kept(void)
{
    fc_cuda_set_q80_run(fc_default_ctx(), 0);   /* a failed test before may have left it on */
    fc_cuda_ctx *ctx = fc_default_ctx();
    static const int colset[] = { 2048, 2080 };   /* G4; 65 blocks (not G4) */
    for (int c = 0; c < 2; c++) {
        const int rows = 512, cols = colset[c];
        q80m m;
        ASSERT_TRUE(q80m_make(&m, rows, cols) == 0);
        float *x = rand_x(cols), a[512], b[512];
        fc_buffer *xb = upload(x, cols), *oa = fc_buffer_alloc(sizeof a), *ob = fc_buffer_alloc(sizeof b);
        fc_matvec_q80_ctx(ctx, m.w, xb, oa, rows, cols, m.stride);
        fc_cuda_set_q80_run(ctx, c == 1);   /* G4: on then off; not G4: on */
        if (c == 0) {
            fc_cuda_set_q80_run(ctx, 1);
            fc_cuda_set_q80_run(ctx, 0);
        }
        fc_matvec_q80_ctx(ctx, m.w, xb, ob, rows, cols, m.stride);
        fc_cuda_set_q80_run(ctx, 0);
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu_n(oa, a, sizeof a);
        fc_buffer_to_cpu_n(ob, b, sizeof b);
        printf("    cols %d (%s): %s\n", cols, c ? "not G4, run on" : "run off again",
               memcmp(a, b, sizeof a) ? "DIFFER" : "exact bytes");
        ASSERT_TRUE(memcmp(a, b, sizeof a) == 0);
        fc_buffer_free(xb);
        fc_buffer_free(oa);
        fc_buffer_free(ob);
        free(x);
        q80m_free(&m);
    }
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* us per call, exact vs run, 5 alternating rounds (medians of the rounds printed). */
static void time_one(const char *name, int rows, int cols, int n)
{
    fc_cuda_ctx *ctx = fc_default_ctx();
    const int iters = 200;
    double t[2][5];
    q80m m;
    if (q80m_make(&m, rows, cols) != 0)
        return;
    float *x = rand_x((size_t)n * cols);
    fc_buffer *xb = upload(x, (size_t)n * cols), *o = fc_buffer_alloc((size_t)n * rows * 4);
    for (int r = 0; r < 5; r++)
        for (int k = 0; k < 2; k++) {
            const int run = (r & 1) ? !k : k;
            fc_cuda_set_q80_run(ctx, run);
            fc_sync_ctx(ctx);
            const double t0 = now_us();
            for (int i = 0; i < iters; i++)
                if (n == 1)
                    fc_matvec_q80_ctx(ctx, m.w, xb, o, rows, cols, m.stride);
                else
                    fc_matvec_q80_nx_ctx(ctx, m.w, xb, o, rows, cols, m.stride, n);
            fc_sync_ctx(ctx);
            t[run][r] = (now_us() - t0) / iters;
        }
    fc_cuda_set_q80_run(ctx, 0);
    for (int k = 0; k < 2; k++)   /* median of 5 */
        for (int i = 0; i < 5; i++)
            for (int j = i + 1; j < 5; j++)
                if (t[k][j] < t[k][i]) {
                    const double s = t[k][i];
                    t[k][i] = t[k][j];
                    t[k][j] = s;
                }
    printf("    timing %-14s %5dx%-5d n=%d  exact %7.1f us  run %7.1f us  %.3fx\n", name, rows, cols,
           n, t[0][2], t[1][2], t[0][2] / t[1][2]);
    fc_buffer_free(xb);
    fc_buffer_free(o);
    free(x);
    q80m_free(&m);
}

static void test_timing(void)
{
    static const struct { const char *name; int rows, cols; } sh[] = {
        { "gdn_qkv/qsa_q", 4096, 2048 }, { "ssm_z", 2048, 2048 }, { "ssm_out/attn_o", 1024, 4096 },
        { "shexp/kv", 256, 2048 }, { "shexp_down", 1024, 512 },
    };
    for (int n = 1; n <= 2; n++)
        for (size_t i = 0; i < sizeof sh / sizeof sh[0]; i++)
            time_one(sh[i].name, sh[i].rows, sh[i].cols, n);
}

int main(int argc, char **argv)
{
    printf("Q8_0 Run-Order Matvec Tests\n");
    printf("===========================\n");
    if (fc_init() != 0) {
        printf("  [SKIP] no CUDA device\n");
        TEST_REPORT();
        return __ft_failed > 0 ? 1 : 0;
    }
    if (fc_cuda_set_q80_run(fc_default_ctx(), 1) != 0) {
        printf("  [FAIL] no run-order kernels in this PTX\n");
        return 1;
    }
    fc_cuda_set_q80_run(fc_default_ctx(), 0);
    RUN_TEST(widths);
    RUN_TEST(multi);
    RUN_TEST(fused);
    RUN_TEST(exact_kept);
    if (argc < 2 || strcmp(argv[1], "--no-timing") != 0)
        RUN_TEST(timing);
    fc_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
