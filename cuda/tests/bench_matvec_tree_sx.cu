/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file   bench_matvec_tree_sx.cu
 * @brief  The BF16 tree matvec (matvec_rows.cu fc_wt_body: the block-per-row kernels' bits, one warp a row) for 2-8
 *         columns of x, as shipped (x read with __ldg by every warp) against a variant that stages each 256-column
 *         slice of x in shared once a block (lane l's 8 values at [k][l], conflict-free reads). Same arithmetic:
 *         the outputs must be equal bit for bit. Research bench: the faster one goes into matvec_rows.cu.
 * @status complete
 * @issues None
 * @todo   None
 *
 * Build (on the box): nvcc -O3 -std=c++14 -arch=sm_37 -o bench_matvec_tree_sx cuda/tests/bench_matvec_tree_sx.cu
 * Run:   CUDA_VISIBLE_DEVICES=N ./bench_matvec_tree_sx
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                              \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));         \
            exit(2);                                                                          \
        }                                                                                     \
    } while (0)

#define T 256
#define WARPS 8

__device__ __forceinline__ void load8(const unsigned char *wrow, int e, float *v)
{
    const uint4 r = *(const uint4 *)(wrow + (size_t)e * 2);
    const unsigned u[4] = { r.x, r.y, r.z, r.w };
#pragma unroll
    for (int i = 0; i < 4; i++) {
        v[2 * i] = __uint_as_float(u[i] << 16);
        v[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
    }
}

/* The shipped tree's halving (lane 0 ends with the row's sum). */
template <int NC>
__device__ __forceinline__ void tree(float (*p)[8], int lane, float *out, int rows, int row, int col0, int nc)
{
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
#pragma unroll
        for (int c = 0; c < NC; c++)
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const float o = __shfl_down_sync(0xffffffffu, p[c][k], d);
                if (lane < d)
                    p[c][k] = __fadd_rn(p[c][k], o);
            }
    if (lane != 0)
        return;
#pragma unroll
    for (int c = 0; c < NC; c++) {
        if (c >= nc)
            continue;
#pragma unroll
        for (int k = 0; k < 4; k++)
            p[c][k] = __fadd_rn(p[c][k], p[c][k + 4]);
        p[c][0] = __fadd_rn(p[c][0], p[c][2]);
        p[c][1] = __fadd_rn(p[c][1], p[c][3]);
        out[(size_t)(col0 + c) * rows + row] = __fadd_rn(p[c][0], p[c][1]);
    }
}

/* As shipped: every warp reads its x from global. */
template <int NC>
__global__ void __launch_bounds__(T) k_ldg(const unsigned char *w, const float *x, float *out, int rows, int cols,
                                           int ws, int n)
{
    const int lane = threadIdx.x & 31, row = blockIdx.x * WARPS + (threadIdx.x >> 5), col0 = NC * blockIdx.y;
    const int nc = min(NC, n - col0);
    if (row >= rows)
        return;
    const unsigned char *wrow = w + (size_t)row * ws;
    float p[NC][8];
#pragma unroll
    for (int c = 0; c < NC; c++)
#pragma unroll
        for (int k = 0; k < 8; k++)
            p[c][k] = 0.0f;
#pragma unroll 2
    for (int e = lane * 8; e < cols; e += T) {
        float v[8];
        load8(wrow, e, v);
#pragma unroll
        for (int c = 0; c < NC; c++)
            if (c < nc) {
                const float4 *xc = (const float4 *)(x + (size_t)(col0 + c) * cols + e);
                const float4 a = __ldg(xc), b = __ldg(xc + 1);
                const float xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
                for (int k = 0; k < 8; k++)
                    p[c][k] = __fmaf_rn(v[k], xv[k], p[c][k]);
            }
    }
    tree<NC>(p, lane, out, rows, row, col0, nc);
}

/* x staged a 256-column slice at a time in shared, lane l's value k at xs[c][k][l]. */
template <int NC>
__global__ void __launch_bounds__(T) k_sx(const unsigned char *w, const float *x, float *out, int rows, int cols,
                                          int ws, int n)
{
    __shared__ float xs[NC][8][32];
    const int t = threadIdx.x, lane = t & 31, row = blockIdx.x * WARPS + (t >> 5), col0 = NC * blockIdx.y;
    const int nc = min(NC, n - col0), live = row < rows;
    const unsigned char *wrow = w + (size_t)(live ? row : 0) * ws;
    const int sl = t >> 3, sk = t & 7;   /* the slice element t is lane sl's value sk */
    float p[NC][8];
#pragma unroll
    for (int c = 0; c < NC; c++)
#pragma unroll
        for (int k = 0; k < 8; k++)
            p[c][k] = 0.0f;
    for (int j0 = 0; j0 < cols; j0 += T) {
        float v[8];
        if (live)
            load8(wrow, j0 + lane * 8, v);
#pragma unroll
        for (int c = 0; c < NC; c++)
            if (c < nc)
                xs[c][sk][sl] = __ldg(x + (size_t)(col0 + c) * cols + j0 + t);
        __syncthreads();
        if (live) {
#pragma unroll
            for (int c = 0; c < NC; c++)
                if (c < nc)
#pragma unroll
                    for (int k = 0; k < 8; k++)
                        p[c][k] = __fmaf_rn(v[k], xs[c][k][lane], p[c][k]);
        }
        __syncthreads();
    }
    if (!live)
        return;
    tree<NC>(p, lane, out, rows, row, col0, nc);
}

static uint32_t g_rng = 0x13579bdfu;
static uint32_t rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

template <int NC>
static void launch(int v, const unsigned char *w, const float *x, float *out, int rows, int cols, int n)
{
    dim3 g((rows + WARPS - 1) / WARPS, (n + NC - 1) / NC);
    if (v == 0)
        k_ldg<NC><<<g, T>>>(w, x, out, rows, cols, cols * 2, n);
    else
        k_sx<NC><<<g, T>>>(w, x, out, rows, cols, cols * 2, n);
}

static void run(int v, int n, const unsigned char *w, const float *x, float *out, int rows, int cols)
{
    if (n == 2)
        launch<2>(v, w, x, out, rows, cols, n);
    else if (n <= 4)
        launch<4>(v, w, x, out, rows, cols, n);
    else
        launch<8>(v, w, x, out, rows, cols, n);
}

int main(void)
{
    const int shapes[5][2] = { { 2048, 2048 }, { 1024, 2048 }, { 6144, 2048 }, { 2048, 6144 }, { 151936, 2048 } };
    const char *names[5] = { "q", "kv", "gate", "down", "head" };
    const int ns[4] = { 2, 3, 4, 8 };
    int bad_total = 0;
    for (int s = 0; s < 5; s++) {
        const int rows = shapes[s][0], cols = shapes[s][1];
        size_t wn = (size_t)rows * cols;
        uint16_t *hw = (uint16_t *)malloc(wn * 2);
        float *hx = (float *)malloc((size_t)8 * cols * 4), *o0 = (float *)malloc((size_t)8 * rows * 4);
        float *o1 = (float *)malloc((size_t)8 * rows * 4);
        for (size_t i = 0; i < wn; i++)
            hw[i] = (uint16_t)(0x3c00 + (rnd() & 0x7ff) + ((rnd() & 1) << 15));
        for (int i = 0; i < 8 * cols; i++)
            hx[i] = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
        unsigned char *dw;
        float *dx, *dout;
        CK(cudaMalloc(&dw, wn * 2));
        CK(cudaMalloc(&dx, (size_t)8 * cols * 4));
        CK(cudaMalloc(&dout, (size_t)8 * rows * 4));
        CK(cudaMemcpy(dw, hw, wn * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx, (size_t)8 * cols * 4, cudaMemcpyHostToDevice));
        for (int ni = 0; ni < 4; ni++) {
            const int n = ns[ni];
            float ms[2];
            for (int v = 0; v < 2; v++) {
                CK(cudaMemset(dout, 0xff, (size_t)8 * rows * 4));
                run(v, n, dw, dx, dout, rows, cols);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(v ? o1 : o0, dout, (size_t)n * rows * 4, cudaMemcpyDeviceToHost));
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                const int reps = s == 4 ? 5 : 20;
                cudaEventRecord(e0);
                for (int r = 0; r < reps; r++)
                    run(v, n, dw, dx, dout, rows, cols);
                cudaEventRecord(e1);
                CK(cudaEventSynchronize(e1));
                cudaEventElapsedTime(&ms[v], e0, e1);
                ms[v] /= reps;
            }
            long bad = 0;
            for (size_t i = 0; i < (size_t)n * rows; i++)
                bad += memcmp(o0 + i, o1 + i, 4) != 0;
            bad_total += bad != 0;
            const double gb = (double)wn * 2 / 1e9;
            printf("%-4s %6d x %-5d n %d: ldg %8.1f us %6.1f GB/s, staged %8.1f us %6.1f GB/s, %.2fx; %ld differ\n",
                   names[s], rows, cols, n, ms[0] * 1e3, gb / (ms[0] / 1e3), ms[1] * 1e3, gb / (ms[1] / 1e3),
                   ms[0] / ms[1], bad);
            printf("@assay result %s_n%d_ldg_us=%.1f %s_n%d_staged_us=%.1f %s_n%d_differ=%ld\n", names[s], n,
                   ms[0] * 1e3, names[s], n, ms[1] * 1e3, names[s], n, bad);
        }
        cudaFree(dw), cudaFree(dx), cudaFree(dout);
        free(hw), free(hx), free(o0), free(o1);
    }
    printf("RESULT %s\n", bad_total ? "FAIL (a variant differs)" : "PASS (the variants are equal bit for bit)");
    return bad_total ? 1 : 0;
}
