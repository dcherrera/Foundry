/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_hyper_conn.cu
 * @brief  One-token hyper-connection mixer on one K80 die: GPU time per kernel, and an
 *         output dump for bit comparison between two builds of hyper_conn.cu.
 *
 * Includes the kernel source named by FC_HC_SRC (default ../hyper_conn.cu), so an old copy
 * of the file builds into a second binary with the same driver code. Qwen4 shape: n_embd
 * 2048, 4 streams, rank 256, BF16 [D;J] and U, the previous block's combine fused (y set),
 * launch geometry as cuda/fc_cuda.c (256 threads; down: 33 row blocks, up: 256 column
 * blocks). Inputs come from a fixed-seed generator, so two builds see the same data.
 *
 * Prints GPU microseconds per launch (cudaEvent around back-to-back launches) for launch 1
 * (fc_hc_down_bf16), launch 2 (fc_hc_up_mix_bf16), the pair, and a plain streaming read of
 * the same byte count (the die's practical ceiling for this traffic).
 *
 * Build (bank, CUDA 11.4):
 *   nvcc -O3 -arch=sm_37 -ccbin gcc-11 -isystem cuda_kernels/nvcc_shim \
 *        [-DFC_HC_SRC='"path/to/hyper_conn.cu"'] -o bench_hyper_conn \
 *        cuda_kernels/tests/bench_hyper_conn.cu
 * Run: bench_hyper_conn [dump_file]
 *
 * @status None
 * @issues None
 * @todo   None
 */

#ifndef FC_HC_SRC
#define FC_HC_SRC "../hyper_conn.cu"
#endif
#include FC_HC_SRC

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define E 2048
#define HC 4
#define LR 256
#define HCD (HC * E)
#define THREADS 256
#define REPS 400

#define CK(x)                                                                              \
    do {                                                                                   \
        cudaError_t err_ = (x);                                                            \
        if (err_ != cudaSuccess) {                                                         \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err_));   \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

/* Streaming read of n uint4, 4 loads in flight per thread; the XOR keeps the loads. */
__global__ void bench_read(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const uint4 a = __ldg(p + i), b = __ldg(p + i + stride);
        const uint4 c = __ldg(p + i + 2 * stride), d = __ldg(p + i + 3 * stride);
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
        acc ^= c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n; i += stride) {
        const uint4 a = __ldg(p + i);
        acc ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    if (acc == 0x12345678u)
        out[0] = acc;
}

static uint32_t g_seed = 12345u;
static float frand(void) { /* uniform [-1, 1) */
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)(g_seed >> 8) / 8388608.0f - 1.0f;
}
static uint16_t bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static float *dev_floats(size_t n, float scale, float offset) {
    float *h = (float *)malloc(n * sizeof(float)), *d;
    for (size_t i = 0; i < n; i++)
        h[i] = offset + scale * frand();
    CK(cudaMalloc(&d, n * sizeof(float)));
    CK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    free(h);
    return d;
}

static unsigned char *dev_bf16(size_t n, float scale) {
    uint16_t *h = (uint16_t *)malloc(n * 2);
    unsigned char *d;
    for (size_t i = 0; i < n; i++)
        h[i] = bf16(scale * frand());
    CK(cudaMalloc(&d, n * 2));
    CK(cudaMemcpy(d, h, n * 2, cudaMemcpyHostToDevice));
    free(h);
    return d;
}

int main(int argc, char **argv) {
    CK(cudaSetDevice(0));
    float *X = dev_floats((size_t)HCD, 1.0f, 0.0f);
    float *y = dev_floats((size_t)E, 1.0f, 0.0f);
    float *injp = dev_floats((size_t)HC, 1.0f, 0.0f);
    float *gamma = dev_floats((size_t)HCD, 0.1f, 1.0f);
    unsigned char *wd = dev_bf16((size_t)LR * HCD, 0.02f);
    unsigned char *wj = dev_bf16((size_t)HC * HCD, 0.02f);
    unsigned char *wu = dev_bf16((size_t)HCD * LR, 0.05f);
    float *Xo, *lo, *inj, *xn, *m;
    unsigned *sink;
    CK(cudaMalloc(&Xo, HCD * sizeof(float)));
    CK(cudaMalloc(&lo, LR * sizeof(float)));
    CK(cudaMalloc(&inj, HC * sizeof(float)));
    CK(cudaMalloc(&xn, HCD * sizeof(float)));
    CK(cudaMalloc(&m, E * sizeof(float)));
    CK(cudaMalloc(&sink, sizeof(unsigned)));
    CK(cudaMemset(Xo, 0, HCD * sizeof(float)));

    const int rows = LR + HC, row_blocks = (rows + THREADS / 32 - 1) / (THREADS / 32);
    const size_t down_sh = (HCD + FC_HC_MAX_STREAMS * (THREADS / 32) + FC_HC_MAX_STREAMS) * 4;
    const size_t up_sh = LR * 4;
    const int ds = HCD * 2, us = LR * 2;
    const double wbytes_d = (double)rows * HCD * 2, wbytes_u = (double)HCD * LR * 2;

#define DOWN() fc_hc_down_bf16<<<dim3(row_blocks, 1), THREADS, down_sh>>>(                  \
        X, y, injp, Xo, gamma, wd, wj, ds, lo, inj, xn, E, HC, LR, 1e-6f, 1)
#define UP() fc_hc_up_mix_bf16<<<dim3((E + THREADS / 32 - 1) / (THREADS / 32), 1), THREADS, \
                                    up_sh>>>(lo, xn, wu, us, m, E, HC, LR, 1, 1)

    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    float ms;
    for (int i = 0; i < 20; i++) {
        DOWN();
        UP();
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    /* dump one pair's outputs (inputs unchanged: X_out is a separate buffer) */
    DOWN();
    UP();
    CK(cudaDeviceSynchronize());
    if (argc > 1) {
        float *h = (float *)malloc((2 * HCD + LR + HC + E) * sizeof(float));
        CK(cudaMemcpy(h, Xo, HCD * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h + HCD, xn, HCD * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h + 2 * HCD, lo, LR * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h + 2 * HCD + LR, inj, HC * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h + 2 * HCD + LR + HC, m, E * 4, cudaMemcpyDeviceToHost));
        FILE *f = fopen(argv[1], "wb");
        if (!f || fwrite(h, sizeof(float), 2 * HCD + LR + HC + E, f) != 2 * HCD + LR + HC + E) {
            fprintf(stderr, "dump write failed\n");
            return 1;
        }
        fclose(f);
        printf("dump %s: m[0] %.9g lo[0] %.9g inj[0] %.9g\n", argv[1], h[2 * HCD + LR + HC],
               h[2 * HCD], h[2 * HCD + LR]);
        free(h);
    }

    CK(cudaEventRecord(a));
    for (int i = 0; i < REPS; i++)
        DOWN();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    const double t_down = ms * 1000.0 / REPS;
    CK(cudaEventRecord(a));
    for (int i = 0; i < REPS; i++)
        UP();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    const double t_up = ms * 1000.0 / REPS;
    CK(cudaEventRecord(a));
    for (int i = 0; i < REPS; i++) {
        DOWN();
        UP();
    }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    const double t_pair = ms * 1000.0 / REPS;
    CK(cudaEventRecord(a));
    for (int i = 0; i < REPS; i++)
        bench_read<<<13 * 8, 256>>>((const uint4 *)wu, (size_t)HCD * LR * 2 / 16, sink);
    for (int i = 0; i < REPS; i++)
        bench_read<<<13 * 8, 256>>>((const uint4 *)wd, (size_t)LR * HCD * 2 / 16, sink);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    const double t_read = ms * 1000.0 / REPS;
    CK(cudaGetLastError());

    printf("down  %7.1f us  (%5.1f GB/s of [D;J])\n", t_down, wbytes_d / t_down / 1e3);
    printf("up    %7.1f us  (%5.1f GB/s of U)\n", t_up, wbytes_u / t_up / 1e3);
    printf("pair  %7.1f us  (%5.1f GB/s, x80 = %.2f ms/token)\n", t_pair,
           (wbytes_d + wbytes_u) / t_pair / 1e3, t_pair * 80 / 1000);
    printf("read  %7.1f us  (%5.1f GB/s, D and U bytes, plain streaming reads)\n", t_read,
           2.0 * wbytes_u / t_read / 1e3);
    return 0;
}
