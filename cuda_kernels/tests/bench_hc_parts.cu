/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_hc_parts.cu
 * @brief  GPU time of each hyper-connection launch on one K80 die, Q8_0 vs the Q8_0 lanes
 *         layout, at n = 1..4 tokens: where a small batch's mixer time goes.
 *
 * Qwen4 shape (n_embd 2048, 4 streams, rank 256, merged [D;J]), launch geometry as
 * cuda/fc_cuda.c (256 threads; [D;J]: 33 row blocks; U: 256 column blocks). Weights are random
 * Q8_0 blocks (small fp16 scales), packed for the lanes layout as fc_hc_q8l_pack does. Each
 * launch is timed alone, REPS back to back between two events:
 *   down   fused combine + norm + [D;J] (the decode launch, grid (row blocks, n))
 *   norm   fc_hc_norm (a batch's launch 1a, n blocks)
 *   nx     fc_hc_down_nx_* (a batch's launch 1b, 8-token tiles)
 *   up1    fc_hc_up_mix_* (one token per tile, grid (column blocks, n))
 *   up4    fc_hc_up_mix_*_nt4 (4-token tiles)
 * Then, lanes only, the full grid beside a half grid (the first half of the [D;J] row blocks and of
 * the U column blocks): what one die runs when a mixer's rows are split over two.
 *
 * Build (bank, CUDA 11.4):
 *   nvcc -O3 -arch=sm_37 -ccbin gcc-11 -isystem cuda_kernels/nvcc_shim \
 *        -o bench_hc_parts cuda_kernels/tests/bench_hc_parts.cu
 * Run: bench_hc_parts
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "../hyper_conn.cu"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define E 2048
#define HC 4
#define LR 256
#define HCD (HC * E)
#define ROWS (LR + HC)
#define THREADS 256
#define WARPS (THREADS / 32)
#define NMAX 4
#define REPS 200

#define CK(x)                                                                              \
    do {                                                                                   \
        cudaError_t err_ = (x);                                                            \
        if (err_ != cudaSuccess) {                                                         \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err_));   \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

static uint32_t g_seed = 12345u;
static uint32_t rnd32(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}
static float frand(void) { return (float)(rnd32() >> 8) / 8388608.0f - 1.0f; }

/* Random Q8_0 rows: codes uniform, scale fp16 0x1419 (about 0.001). */
static void q8_rows(unsigned char *q, size_t rows, size_t cols) {
    const size_t stride = cols / 32 * 34;
    for (size_t r = 0; r < rows; r++)
        for (size_t b = 0; b < cols / 32; b++) {
            unsigned char *blk = q + r * stride + b * 34;
            blk[0] = 0x19;
            blk[1] = 0x14;
            for (int k = 0; k < 32; k++)
                blk[2 + k] = (unsigned char)(rnd32() >> 24);
        }
}

/* fc_hc_q8l_pack (cuda/fc_cuda.c), for rows without stride padding. */
static void q8l_pack(const unsigned char *in, unsigned char *out, size_t rows, size_t cols) {
    const size_t R = cols % 512 == 0 ? 4 : cols % 256 == 0 ? 2 : 1, gb = 136 * R;
    const size_t stride = cols / 32 * 34, ng = cols / (128 * R);
    for (size_t r = 0; r < rows; r++)
        for (size_t g = 0; g < ng; g++) {
            const unsigned char *gi = in + r * stride + g * gb;
            unsigned char *go = out + r * stride + g * gb;
            for (size_t j = 0; j < 32 * R; j++) {
                const size_t lane = j % 32, u = j / 32, blk = j / 8, at = j % 8;
                memcpy(go + 4 * (lane * R + u), gi + blk * 34 + 2 + 4 * at, 4);
                if (at == 0)
                    memcpy(go + 128 * R + 2 * ((lane / 8) * R + u), gi + blk * 34, 2);
            }
        }
}

template <typename T> static T *dev_copy(const T *h, size_t n) {
    T *d;
    CK(cudaMalloc(&d, n * sizeof(T)));
    CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static float *dev_floats(size_t n, float scale, float offset) {
    float *h = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        h[i] = offset + scale * frand();
    float *d = dev_copy(h, n);
    free(h);
    return d;
}

static cudaEvent_t g_a, g_b;

/* Microseconds per launch of the macro body, REPS back to back. */
#define TIME(US, BODY)                                                                     \
    do {                                                                                   \
        for (int i_ = 0; i_ < 5; i_++) { BODY; }                                           \
        CK(cudaEventRecord(g_a));                                                          \
        for (int i_ = 0; i_ < REPS; i_++) { BODY; }                                        \
        CK(cudaEventRecord(g_b));                                                          \
        CK(cudaEventSynchronize(g_b));                                                     \
        float ms_;                                                                         \
        CK(cudaEventElapsedTime(&ms_, g_a, g_b));                                          \
        CK(cudaGetLastError());                                                            \
        (US) = ms_ * 1000.0 / REPS;                                                        \
    } while (0)

int main(void) {
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&g_a));
    CK(cudaEventCreate(&g_b));
    const size_t ds = HCD / 32 * 34, us = LR / 32 * 34;
    unsigned char *hq_dj = (unsigned char *)malloc(ROWS * ds), *hq_u = (unsigned char *)malloc(HCD * us);
    unsigned char *hl_dj = (unsigned char *)malloc(ROWS * ds), *hl_u = (unsigned char *)malloc(HCD * us);
    q8_rows(hq_dj, ROWS, HCD);
    q8_rows(hq_u, HCD, LR);
    q8l_pack(hq_dj, hl_dj, ROWS, HCD);
    q8l_pack(hq_u, hl_u, HCD, LR);
    unsigned char *q_dj = dev_copy(hq_dj, ROWS * ds), *q_u = dev_copy(hq_u, HCD * us);
    unsigned char *l_dj = dev_copy(hl_dj, ROWS * ds), *l_u = dev_copy(hl_u, HCD * us);
    float *X = dev_floats((size_t)NMAX * HCD, 1.0f, 0.0f), *y = dev_floats((size_t)NMAX * E, 1.0f, 0.0f);
    float *injp = dev_floats((size_t)NMAX * HC, 1.0f, 0.0f), *gamma = dev_floats(HCD, 0.1f, 1.0f);
    float *lo = dev_floats((size_t)NMAX * LR, 0.5f, 0.0f), *xn = dev_floats((size_t)NMAX * HCD, 1.0f, 0.0f);
    float *Xo, *inj, *m;
    CK(cudaMalloc(&Xo, (size_t)NMAX * HCD * 4));
    CK(cudaMalloc(&inj, (size_t)NMAX * HC * 4));
    CK(cudaMalloc(&m, (size_t)NMAX * E * 4));
    const unsigned char *wj_q = q_dj + (size_t)LR * ds, *wj_l = l_dj + (size_t)LR * ds;
    const int row_blocks = (ROWS + WARPS - 1) / WARPS, cols = E / WARPS;
    const size_t norm_sh = (HCD + FC_HC_MAX_STREAMS * WARPS + FC_HC_MAX_STREAMS) * 4;
    const size_t nx_sh = (size_t)FC_HC_DOWN_TILE * FC_HC_STAGE * 4;
    const int dsi = (int)ds, usi = (int)us;
    const float eps = 1e-6f;
    printf("bench_hc_parts: us per launch (REPS %d), Q8_0 | lanes\n", REPS);
    for (int n = 1; n <= NMAX; n++) {
        double t[2][5];
        for (int L = 0; L < 2; L++) {
            const unsigned char *wd = L ? l_dj : q_dj, *wj = L ? wj_l : wj_q, *wu = L ? l_u : q_u;
            if (L) {
                TIME(t[L][0], (fc_hc_down_q8l<<<dim3(row_blocks, n), THREADS, norm_sh>>>(
                                  X, y, injp, Xo, gamma, wd, wj, dsi, lo, inj, xn, E, HC, LR, eps, 1)));
                TIME(t[L][2], (fc_hc_down_nx_q8l<<<dim3(row_blocks, 1), THREADS, nx_sh>>>(
                                  xn, wd, wj, dsi, lo, inj, E, HC, LR, n)));
                TIME(t[L][3], (fc_hc_up_mix_q8l<<<dim3(cols, n), THREADS, LR * 4>>>(
                                  lo, xn, wu, usi, m, E, HC, LR, n, 1)));
                TIME(t[L][4], (fc_hc_up_mix_q8l_nt4<<<dim3(cols, 1), THREADS, 4 * LR * 4>>>(
                                  lo, xn, wu, usi, m, E, HC, LR, n, 1)));
            } else {
                TIME(t[L][0], (fc_hc_down_q80<<<dim3(row_blocks, n), THREADS, norm_sh>>>(
                                  X, y, injp, Xo, gamma, wd, wj, dsi, lo, inj, xn, E, HC, LR, eps, 1)));
                TIME(t[L][2], (fc_hc_down_nx_q80<<<dim3(row_blocks, 1), THREADS, nx_sh>>>(
                                  xn, wd, wj, dsi, lo, inj, E, HC, LR, n)));
                TIME(t[L][3], (fc_hc_up_mix_q80<<<dim3(cols, n), THREADS, LR * 4>>>(
                                  lo, xn, wu, usi, m, E, HC, LR, n, 1)));
                TIME(t[L][4], (fc_hc_up_mix_q80_nt4<<<dim3(cols, 1), THREADS, 4 * LR * 4>>>(
                                  lo, xn, wu, usi, m, E, HC, LR, n, 1)));
            }
            TIME(t[L][1], (fc_hc_norm<<<dim3(n, 1), THREADS, norm_sh>>>(X, y, injp, Xo, gamma, xn,
                                                                         E, HC, eps)));
        }
        printf("n=%d  down %6.1f | %6.1f  norm %6.1f  nx %6.1f | %6.1f  up1 %6.1f | %6.1f  "
               "up4 %6.1f | %6.1f\n", n, t[0][0], t[1][0], t[0][1], t[0][2], t[1][2], t[0][3],
               t[1][3], t[0][4], t[1][4]);
    }
    /* One rank of a mixer split by rows over two dies: the first half of the [D;J] row blocks
     * and of the U column blocks (a prefix grid computes the same rows as the full one) */
    printf("half grid (one rank of a 2-die row split), lanes, timed beside the full grid: [D;J] %d of %d row blocks, U %d of %d\n",
           (row_blocks + 1) / 2, row_blocks, cols / 2, cols);
    for (int n = 1; n <= NMAX; n++) {
        double h[3], f[3];
        TIME(f[0], (fc_hc_down_q8l<<<dim3(row_blocks, n), THREADS, norm_sh>>>(
                       X, y, injp, Xo, gamma, l_dj, wj_l, dsi, lo, inj, xn, E, HC, LR, eps, 1)));
        TIME(f[1], (fc_hc_up_mix_q8l<<<dim3(cols, n), THREADS, LR * 4>>>(
                       lo, xn, l_u, usi, m, E, HC, LR, n, 1)));
        TIME(f[2], (fc_hc_up_mix_q8l_nt4<<<dim3(cols, 1), THREADS, 4 * LR * 4>>>(
                       lo, xn, l_u, usi, m, E, HC, LR, n, 1)));
        TIME(h[0], (fc_hc_down_q8l<<<dim3((row_blocks + 1) / 2, n), THREADS, norm_sh>>>(
                       X, y, injp, Xo, gamma, l_dj, wj_l, dsi, lo, inj, xn, E, HC, LR, eps, 1)));
        TIME(h[1], (fc_hc_up_mix_q8l<<<dim3(cols / 2, n), THREADS, LR * 4>>>(
                       lo, xn, l_u, usi, m, E, HC, LR, n, 1)));
        TIME(h[2], (fc_hc_up_mix_q8l_nt4<<<dim3(cols / 2, 1), THREADS, 4 * LR * 4>>>(
                       lo, xn, l_u, usi, m, E, HC, LR, n, 1)));
        printf("n=%d  down %6.1f / %6.1f  up1 %6.1f / %6.1f  up4 %6.1f / %6.1f  (full / half)\n", n,
               f[0], h[0], f[1], h[1], f[2], h[2]);
    }
    return 0;
}
