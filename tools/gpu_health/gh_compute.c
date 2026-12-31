/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_compute.c
 * @brief GPU health compute checks (SGEMM, Q8_0 matvec, softmax) against double references.
 *
 * @status complete
 * @issues none
 * @todo none
 */

#include "gh_compute.h"
#include "gh_pattern.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EPS24 (1.0 / 16777216.0)   /* unit roundoff of f32 */

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

/* Seeded value in [-1, 1). */
static float rnd(uint32_t seed, uint64_t i)
{
    return (float)(gh_hash(seed, i) >> 8) * (1.0f / 8388608.0f) - 1.0f;
}

static float gh_half_to_float(uint16_t h)
{
    int e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? ldexpf((float)m, -24)
            : e == 31 ? (m ? NAN : INFINITY)
            : ldexpf(1.0f + (float)m / 1024.0f, e - 15);
    return (h & 0x8000) ? -v : v;
}

static int dev_sync(fc_cuda_ctx *ctx, fc_event *ev)
{
    return fc_event_record_ctx(ctx, ev) == 0 && fc_event_sync(ev) == 0 ? 0 : -1;
}

/* Compare a GPU result with the reference over per-element bounds. */
static double worst(const float *got, const double *ref, const double *bound, size_t n)
{
    double w = 0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs((double)got[i] - ref[i]);
        double b = bound[i] > 0 ? bound[i] : 1e-300;
        if (!(e <= b * 1e300))   /* NaN */
            return INFINITY;
        if (e / b > w)
            w = e / b;
    }
    return w;
}

typedef struct {
    float *host_out, *first;
    double *ref, *bound;
    size_t n;
} gh_case;

static gh_comp_result *next_comp(gh_report *r, const char *name, const char *shape, int reps)
{
    if (r->n_comp >= GH_MAX_COMP)
        return NULL;
    gh_comp_result *c = &r->comp[r->n_comp++];
    memset(c, 0, sizeof(*c));
    snprintf(c->name, sizeof(c->name), "%s", name);
    snprintf(c->shape, sizeof(c->shape), "%s", shape);
    c->ran = 1;
    c->reps = reps;
    c->deterministic = 1;
    return c;
}

/* After rep k's output landed in host_out: keep rep 0, compare the others bit for bit. */
static void judge_rep(gh_comp_result *c, gh_case *g, int k)
{
    if (k == 0) {
        memcpy(g->first, g->host_out, g->n * sizeof(float));
        c->max_err = worst(g->first, g->ref, g->bound, g->n);
    } else if (memcmp(g->first, g->host_out, g->n * sizeof(float)) != 0) {
        c->deterministic = 0;
    }
    c->pass = c->deterministic && c->max_err <= 1.0;
}

static int alloc_case(gh_case *g, size_t n)
{
    g->n = n;
    g->host_out = malloc(n * sizeof(float));
    g->first = malloc(n * sizeof(float));
    g->ref = malloc(n * sizeof(double));
    g->bound = malloc(n * sizeof(double));
    return g->host_out && g->first && g->ref && g->bound ? 0 : -1;
}

static void free_case(gh_case *g)
{
    free(g->host_out);
    free(g->first);
    free(g->ref);
    free(g->bound);
}

static int run_sgemm(fc_cuda_ctx *ctx, fc_event *ev, uint32_t seed, int reps, gh_report *r)
{
    enum { M = 512, N = 512, K = 512 };
    float *a = malloc(sizeof(float) * M * K), *b = malloc(sizeof(float) * K * N);
    gh_case g;
    memset(&g, 0, sizeof(g));
    int rc = -1;
    if (!a || !b || alloc_case(&g, (size_t)M * N))
        goto out;
    for (size_t i = 0; i < (size_t)M * K; i++)
        a[i] = rnd(seed, i);
    for (size_t i = 0; i < (size_t)K * N; i++)
        b[i] = rnd(seed + 1, i);
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double s = 0, sa = 0;
            for (int k = 0; k < K; k++) {
                double t = (double)a[(size_t)i * K + k] * b[(size_t)k * N + j];
                s += t;
                sa += fabs(t);
            }
            g.ref[(size_t)i * N + j] = s;
            g.bound[(size_t)i * N + j] = (K + 2) * EPS24 * sa;
        }
    fc_buffer *da = fc_buffer_from_ptr_ctx(ctx, a, sizeof(float) * M * K);
    fc_buffer *db = fc_buffer_from_ptr_ctx(ctx, b, sizeof(float) * K * N);
    fc_buffer *dc = fc_buffer_alloc_ctx(ctx, sizeof(float) * M * N);
    gh_comp_result *c = next_comp(r, "sgemm", "512x512x512 cuBLAS", reps);
    if (da && db && dc && c) {
        rc = 0;
        for (int k = 0; k < reps && !rc; k++) {
            fc_sgemm_ctx(ctx, da, db, dc, M, N, K, 1.0f, 0.0f);
            rc = dev_sync(ctx, ev);
            fc_buffer_to_cpu(dc, g.host_out);
            if (!rc)
                judge_rep(c, &g, k);
        }
    }
    fc_buffer_free(da);
    fc_buffer_free(db);
    fc_buffer_free(dc);
out:
    free(a);
    free(b);
    free_case(&g);
    return rc;
}

static int run_q80(fc_cuda_ctx *ctx, fc_event *ev, uint32_t seed, int reps, gh_report *r)
{
    enum { ROWS = 4096, COLS = 2048, NB = COLS / 32 };
    size_t raw_bytes = (size_t)ROWS * NB * 34, rb = fc_repack_row_bytes(8, COLS);
    uint8_t *raw = malloc(raw_bytes), *rep = rb ? malloc((size_t)ROWS * rb) : NULL;
    float *x = malloc(sizeof(float) * COLS);
    gh_case g;
    memset(&g, 0, sizeof(g));
    int rc = -1;
    if (!raw || !rep || !x || alloc_case(&g, ROWS))
        goto out;
    for (size_t i = 0; i < (size_t)ROWS * NB; i++) {
        uint32_t h = gh_hash(seed + 2, i);
        uint16_t d = (uint16_t)(0x0400 + h % 0x1000);   /* fp16 in [2^-14, 2^-10) */
        memcpy(raw + 34 * i, &d, 2);
        for (int j = 0; j < 32; j++)
            raw[34 * i + 2 + j] = (uint8_t)(gh_hash(h, (uint64_t)j) >> 13);
    }
    for (int i = 0; i < COLS; i++)
        x[i] = rnd(seed + 3, (uint64_t)i);
    for (int row = 0; row < ROWS; row++) {
        double s = 0, sa = 0;
        for (int blk = 0; blk < NB; blk++) {
            const uint8_t *p = raw + ((size_t)row * NB + blk) * 34;
            uint16_t h;
            memcpy(&h, p, 2);
            double d = gh_half_to_float(h);
            for (int j = 0; j < 32; j++) {
                double t = d * (int8_t)p[2 + j] * x[blk * 32 + j];
                s += t;
                sa += fabs(t);
            }
        }
        g.ref[row] = s;
        g.bound[row] = (COLS + 64) * EPS24 * sa;
    }
    if (fc_repack_weight(8, raw, rep, ROWS, COLS) != 0)
        goto out;
    fc_buffer *dw = fc_buffer_from_ptr_ctx(ctx, rep, (size_t)ROWS * rb);
    fc_buffer *dx = fc_buffer_from_ptr_ctx(ctx, x, sizeof(float) * COLS);
    fc_buffer *dy = fc_buffer_alloc_ctx(ctx, sizeof(float) * ROWS);
    gh_comp_result *c = next_comp(r, "matvec_q80", "4096x2048 Q8_0", reps);
    if (dw && dx && dy && c) {
        rc = 0;
        for (int k = 0; k < reps && !rc; k++) {
            fc_matvec_q80_ctx(ctx, dw, dx, dy, ROWS, COLS, (int)rb);
            rc = dev_sync(ctx, ev);
            fc_buffer_to_cpu(dy, g.host_out);
            if (!rc)
                judge_rep(c, &g, k);
        }
    }
    fc_buffer_free(dw);
    fc_buffer_free(dx);
    fc_buffer_free(dy);
out:
    free(raw);
    free(rep);
    free(x);
    free_case(&g);
    return rc;
}

static int run_softmax(fc_cuda_ctx *ctx, fc_event *ev, uint32_t seed, int reps, gh_report *r)
{
    enum { ROWS = 128, COLS = 4096 };
    float *x = malloc(sizeof(float) * ROWS * COLS);
    gh_case g;
    memset(&g, 0, sizeof(g));
    int rc = -1;
    if (!x || alloc_case(&g, (size_t)ROWS * COLS))
        goto out;
    for (size_t i = 0; i < (size_t)ROWS * COLS; i++)
        x[i] = 8.0f * rnd(seed + 4, i);
    for (int row = 0; row < ROWS; row++) {
        const float *xr = x + (size_t)row * COLS;
        float mx = -1e30f;
        for (int i = 0; i < COLS; i++)
            mx = xr[i] > mx ? xr[i] : mx;
        double sum = 0;
        for (int i = 0; i < COLS; i++)
            sum += exp((double)(xr[i] - mx));   /* the f32 difference the kernel takes */
        for (int i = 0; i < COLS; i++) {
            double v = exp((double)(xr[i] - mx)) / sum;
            g.ref[(size_t)row * COLS + i] = v;
            /* expf (2 ulp) + the two roundings of v * (1/sum) + the sum's error (16 per thread
             * + an 8-level tree), in units of 2^-24, with margin. */
            g.bound[(size_t)row * COLS + i] = v * EPS24 * (2.0 * (COLS / 256 + 8) + 16);
        }
    }
    fc_buffer *dx = fc_buffer_from_ptr_ctx(ctx, x, sizeof(float) * ROWS * COLS);
    fc_buffer *dy = fc_buffer_alloc_ctx(ctx, sizeof(float) * ROWS * COLS);
    gh_comp_result *c = next_comp(r, "softmax", "128x4096", reps);
    if (dx && dy && c) {
        rc = 0;
        for (int k = 0; k < reps && !rc; k++) {
            fc_softmax_ctx(ctx, dx, dy, ROWS, COLS);
            rc = dev_sync(ctx, ev);
            fc_buffer_to_cpu(dy, g.host_out);
            if (!rc)
                judge_rep(c, &g, k);
        }
    }
    fc_buffer_free(dx);
    fc_buffer_free(dy);
out:
    free(x);
    free_case(&g);
    return rc;
}

/* Keep the die busy with 2048^3 SGEMMs for burn_s; every result must equal the first. The first
 * is checked against the bound on a sample of 64 elements (a full double reference is 8.6 G
 * multiply-adds on the host). */
static int run_burn(fc_cuda_ctx *ctx, fc_event *ev, uint32_t seed, double burn_s, gh_report *r)
{
    enum { S = 2048, SAMPLES = 64 };
    size_t n = (size_t)S * S;
    float *a = malloc(n * sizeof(float)), *b = malloc(n * sizeof(float));
    float *out = malloc(n * sizeof(float)), *first = malloc(n * sizeof(float));
    int rc = -1;
    if (!a || !b || !out || !first)
        goto out;
    for (size_t i = 0; i < n; i++) {
        a[i] = rnd(seed + 5, i);
        b[i] = rnd(seed + 6, i);
    }
    fc_buffer *da = fc_buffer_from_ptr_ctx(ctx, a, n * sizeof(float));
    fc_buffer *db = fc_buffer_from_ptr_ctx(ctx, b, n * sizeof(float));
    fc_buffer *dc = fc_buffer_alloc_ctx(ctx, n * sizeof(float));
    gh_comp_result *c = next_comp(r, "sgemm_burn", "2048^3 cuBLAS, timed", 0);
    if (da && db && dc && c) {
        rc = 0;
        double t0 = now_s();
        for (int k = 0; !rc && (k == 0 || now_s() - t0 < burn_s); k++) {
            fc_sgemm_ctx(ctx, da, db, dc, S, S, S, 1.0f, 0.0f);
            rc = dev_sync(ctx, ev);
            fc_buffer_to_cpu(dc, out);
            c->reps++;
            if (rc)
                break;
            if (k == 0) {
                memcpy(first, out, n * sizeof(float));
                for (int s = 0; s < SAMPLES; s++) {
                    uint32_t h = gh_hash(seed + 7, (uint64_t)s);
                    int i = (int)(h % S), j = (int)((h >> 11) % S);
                    double sum = 0, sa = 0;
                    for (int t = 0; t < S; t++) {
                        double v = (double)a[(size_t)i * S + t] * b[(size_t)t * S + j];
                        sum += v;
                        sa += fabs(v);
                    }
                    double bound = (S + 2) * EPS24 * sa, e = fabs((double)out[(size_t)i * S + j] - sum);
                    double w = e <= bound * 1e300 ? e / (bound > 0 ? bound : 1e-300) : INFINITY;
                    if (w > c->max_err)
                        c->max_err = w;
                }
            } else if (memcmp(first, out, n * sizeof(float)) != 0) {
                c->deterministic = 0;
            }
        }
        c->pass = c->deterministic && c->max_err <= 1.0;
    }
    fc_buffer_free(da);
    fc_buffer_free(db);
    fc_buffer_free(dc);
out:
    free(a);
    free(b);
    free(out);
    free(first);
    return rc;
}

int gh_compute_run(fc_cuda_ctx *ctx, uint32_t seed, int reps, double burn_s, gh_report *r)
{
    fc_event *ev = fc_event_create_ctx(ctx);
    if (!ev) {
        snprintf(r->error, sizeof(r->error), "no CUDA events");
        return -1;
    }
    int rc = run_sgemm(ctx, ev, seed, reps, r);
    if (!rc)
        rc = run_q80(ctx, ev, seed, reps, r);
    if (!rc)
        rc = run_softmax(ctx, ev, seed, reps, r);
    if (!rc && burn_s > 0)
        rc = run_burn(ctx, ev, seed, burn_s, r);
    fc_event_free(ev);
    if (rc && !r->error[0])
        snprintf(r->error, sizeof(r->error), "compute check could not run (allocation or device error)");
    return rc;
}
