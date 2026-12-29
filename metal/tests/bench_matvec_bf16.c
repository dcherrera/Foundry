/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * bench_matvec_bf16.c — GB/s of fm_matvec_bf16 and GFLOPS of fm_gemm_bf16 at
 * a 1.7B dense decoder's and an audio encoder's shapes.
 *
 * Matvec: one decode step's projections (28 layers x q, k, v, o, gate, up,
 * down over distinct weights, so nothing stays in cache) plus a 151,936-row
 * head, encoded into ONE command buffer the way a decode step runs, best of
 * N; bytes = the BF16 weights read. GEMM: m x n x k at prefill / encoder
 * shapes, best of N. Prints the 1-minute load average beside the numbers
 * (the Mac it runs on is shared).
 *
 * Usage: bench_matvec_bf16 [reps]   (default 5)
 */

#include "metal/fm_metal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

typedef struct {
    int rows, cols;
} shape;

int main(int argc, char **argv)
{
    int reps = argc > 1 ? atoi(argv[1]) : 5;
    if (reps <= 0)
        reps = 5;
    if (fm_init() != 0 || !fm_available() || !fm_shaders_available()) {
        fprintf(stderr, "Metal unavailable\n");
        return 77;
    }
    double la[3] = { 0, 0, 0 };
    getloadavg(la, 3);
    printf("load average %.1f\n", la[0]);

    /* One decode step of a 28-layer, 2048-wide dense model with 8 kv heads of 128 and a 6144 FFN. */
    const shape layer[] = { { 2048, 2048 }, { 1024, 2048 }, { 1024, 2048 }, { 2048, 2048 },
                            { 6144, 2048 }, { 6144, 2048 }, { 2048, 6144 } };
    const int n_layer = 28, n_per = (int)(sizeof(layer) / sizeof(layer[0]));
    size_t layer_bytes = 0;
    for (int i = 0; i < n_per; i++)
        layer_bytes += (size_t)layer[i].rows * layer[i].cols * 2;
    size_t head_bytes = (size_t)151936 * 2048 * 2, total = layer_bytes * n_layer + head_bytes;
    fm_buffer *w = fm_buffer_alloc(total), *x = fm_buffer_alloc(6144 * 4), *y = fm_buffer_alloc(151936 * 4);
    if (!w || !x || !y) {
        fprintf(stderr, "alloc of %.2f GB failed\n", (double)total / 1e9);
        return 1;
    }
    memset(fm_buffer_data(w), 0x3f, total);   /* bf16 0x3f3f ~ 0.75: finite */
    float *xs = fm_buffer_data(x);
    for (int i = 0; i < 6144; i++)
        xs[i] = 0.001f * (float)(i % 97);
    double best = 1e30;
    fm_set_auto_batch(true);
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        size_t off = 0;
        for (int l = 0; l < n_layer; l++)
            for (int i = 0; i < n_per; i++) {
                fm_matvec_bf16(fm_bufref_at(w, off), fm_bufref_at(x, 0), fm_bufref_at(x, 0), fm_bufref_at(y, 0),
                               layer[i].rows, layer[i].cols, 0);
                off += (size_t)layer[i].rows * layer[i].cols * 2;
            }
        fm_matvec_bf16(fm_bufref_at(w, off), fm_bufref_at(x, 0), fm_bufref_at(x, 0), fm_bufref_at(y, 0), 151936, 2048,
                       0);
        fm_sync();
        double dt = now_s() - t0;
        best = dt < best ? dt : best;
    }
    printf("matvec decode step: %.2f GB in %.2f ms = %.1f GB/s (%d dispatches, one command buffer)\n",
           (double)total / 1e9, best * 1e3, (double)total / best / 1e9, n_layer * n_per + 1);
    fm_buffer_free(w);
    fm_buffer_free(x);
    fm_buffer_free(y);

    const int g[][3] = { { 1300, 1024, 1024 }, { 1300, 4096, 1024 }, { 1300, 1024, 4096 }, { 800, 480, 4320 },
                         { 1300, 2048, 2048 }, { 1300, 6144, 2048 }, { 1300, 2048, 6144 } };
    for (size_t c = 0; c < sizeof(g) / sizeof(g[0]); c++) {
        int m = g[c][0], n = g[c][1], k = g[c][2];
        fm_buffer *xb = fm_buffer_alloc((size_t)m * k * 4), *wb = fm_buffer_alloc((size_t)n * k * 2);
        fm_buffer *yb = fm_buffer_alloc((size_t)m * n * 4);
        if (!xb || !wb || !yb)
            return 1;
        memset(fm_buffer_data(xb), 0, (size_t)m * k * 4);
        memset(fm_buffer_data(wb), 0x3f, (size_t)n * k * 2);
        double gb = 1e30;
        for (int r = 0; r < reps; r++) {
            double t0 = now_s();
            fm_gemm_bf16(fm_bufref_at(xb, 0), fm_bufref_at(wb, 0), fm_bufref_at(xb, 0), fm_bufref_at(yb, 0), m, n, k, 0);
            fm_sync();
            double dt = now_s() - t0;
            gb = dt < gb ? dt : gb;
        }
        fm_buffer *wf = fm_buffer_alloc((size_t)n * k * 4);   /* MPS f32 SGEMM on the same shape, for scale */
        double mb = 1e30;
        for (int r = 0; wf && r < reps; r++) {
            double t0 = now_s();
            fm_sgemm(xb, wf, yb, m, n, k, 1.0f, 0.0f);
            fm_sync();
            double dt = now_s() - t0;
            mb = dt < mb ? dt : mb;
        }
        fm_buffer_free(wf);
        printf("gemm %5d x %5d x %5d: %.2f ms = %.0f GFLOPS (MPS f32 sgemm: %.0f)\n", m, n, k, gb * 1e3,
               2.0 * m * n * k / gb / 1e9, 2.0 * m * n * k / mb / 1e9);
        fm_buffer_free(xb);
        fm_buffer_free(wb);
        fm_buffer_free(yb);
    }
    fm_free();
    return 0;
}
