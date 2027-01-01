/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file   bench_gemm_tiles.cu
 * @brief  Tile variants of the row-invariant BF16 GEMM (gemm_rows.cu) timed on one sm_37 die at a dense 1.7B
 *         decoder's prefill shapes, each checked bit for bit against the shipped wide tile (every output is fmaf
 *         over k in order from 0, whatever the tile). Research bench: the winner moves into gemm_rows.cu.
 * @status complete
 * @issues None
 * @todo   None
 *
 * Variants (C[M][N] = A[M][K] . W[N][K]^T, A f32, W BF16):
 *   w8   the shipped wide tile: 64 x 128 a 128-thread block, 8 x 8 a thread, K steps of 8, two shared buffers;
 *   w8e  w8 with 8-byte shared banks;
 *   w16  64 x 128, K steps of 16 (one 32-byte W sector a thread a step), one shared buffer, 8-byte banks;
 *   b16  128 x 128 a 256-thread block, 8 x 8 a thread, K steps of 16, one shared buffer, 8-byte banks;
 *   and cuBLAS SGEMM on the widened weight (the rate its row-count-dependent bits reach) for reference.
 *
 * Build (on the box): nvcc -O3 -arch=sm_37 -o bench_gemm_tiles cuda/tests/bench_gemm_tiles.cu -lcublas
 * Run:   CUDA_VISIBLE_DEVICES=N ./bench_gemm_tiles
 * Prints one line a variant and shape (ms, TFLOPS, outputs differing from w8) and `@assay result` lines.
 */
#include <cublas_v2.h>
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

__device__ __forceinline__ float4 bf4(uint2 u)
{
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xffff0000u));
}

/* ---- w8: the shipped wide tile (gemm_rows.cu fc_gw_body, BF16) ---- */
__global__ void __launch_bounds__(128) k_w8(const float *A, const unsigned char *W, float *C, int M, int N, int K,
                                            int ws)
{
    __shared__ __align__(16) float As[2][8][68];
    __shared__ __align__(16) float Ws[2][8][132];
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 128, t = threadIdx.x, tx = t & 15, ty = t >> 4;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
            acc[i][j] = 0.0f;
    const float4 z = make_float4(0, 0, 0, 0);
    float4 ra, r0, r1;
    int m = m0 + (t >> 1), n = n0 + t, ka = (t & 1) << 2;
#define W8_LOAD(k0)                                                                                \
    {                                                                                              \
        ra = m < M ? *(const float4 *)(A + (size_t)m * K + (k0) + ka) : z;                         \
        if (n < N) {                                                                               \
            const uint4 u = *(const uint4 *)(W + (size_t)n * ws + (size_t)(k0) * 2);               \
            r0 = bf4(make_uint2(u.x, u.y));                                                        \
            r1 = bf4(make_uint2(u.z, u.w));                                                        \
        } else {                                                                                   \
            r0 = r1 = z;                                                                           \
        }                                                                                          \
    }
#define W8_STORE(b)                                                                                \
    {                                                                                              \
        As[b][ka][t >> 1] = ra.x; As[b][ka + 1][t >> 1] = ra.y;                                    \
        As[b][ka + 2][t >> 1] = ra.z; As[b][ka + 3][t >> 1] = ra.w;                                \
        Ws[b][0][t] = r0.x; Ws[b][1][t] = r0.y; Ws[b][2][t] = r0.z; Ws[b][3][t] = r0.w;            \
        Ws[b][4][t] = r1.x; Ws[b][5][t] = r1.y; Ws[b][6][t] = r1.z; Ws[b][7][t] = r1.w;            \
    }
    W8_LOAD(0);
    W8_STORE(0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += 8) {
        const int more = k0 + 8 < K;
        if (more)
            W8_LOAD(k0 + 8);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const float4 a0 = *(const float4 *)&As[buf][k][ty << 2], a1 = *(const float4 *)&As[buf][k][32 + (ty << 2)];
            const float4 w0 = *(const float4 *)&Ws[buf][k][tx << 2], w1 = *(const float4 *)&Ws[buf][k][64 + (tx << 2)];
            const float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            const float wv[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] = fmaf(av[i], wv[j], acc[i][j]);
        }
        if (more) {
            W8_STORE(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int mm = m0 + (i < 4 ? (ty << 2) + i : 32 + (ty << 2) + i - 4);
        if (mm >= M)
            continue;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int nn = n0 + h * 64 + (tx << 2);
            if (nn < N)
                *(float4 *)(C + (size_t)mm * N + nn) =
                    make_float4(acc[i][h * 4], acc[i][h * 4 + 1], acc[i][h * 4 + 2], acc[i][h * 4 + 3]);
        }
    }
}

/* ---- BM x 128 tiles, K steps of 16, one shared buffer (BM = 64: 128 threads; BM = 128: 256 threads) ---- */
template <int BM>
__global__ void __launch_bounds__(BM * 2) k_s16(const float *A, const unsigned char *W, float *C, int M, int N,
                                                 int K, int ws)
{
    constexpr int T = BM * 2;          /* threads: 16 across N (8 columns each over two halves), BM / 8 down M */
    __shared__ __align__(16) float As[16][BM + 4];
    __shared__ __align__(16) float Ws[16][128 + 4];
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * 128, t = threadIdx.x, tx = t & 15, ty = t >> 4;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
            acc[i][j] = 0.0f;
    const float4 z = make_float4(0, 0, 0, 0);
    /* A tile BM x 16 floats = BM * 4 float4: T threads, 2 float4 each. W tile 128 rows x 32 bytes: 128 rows, each
     * row by T / 128 threads. */
    constexpr int WT = T / 128;        /* threads a W row: 1 (BM 64) or 2 (BM 128) */
    float4 ra[2], rw[2][4 / WT > 0 ? 4 / WT : 1];
    const int wr = t / WT, wk = (t % WT) * (16 / WT);
#define S16_LOAD(k0)                                                                               \
    {                                                                                              \
        for (int q = 0; q < 2; q++) {                                                              \
            const int idx = t + q * T, r = idx >> 2, kk = (idx & 3) << 2;                          \
            ra[q] = m0 + r < M && r < BM ? *(const float4 *)(A + (size_t)(m0 + r) * K + (k0) + kk) : z; \
        }                                                                                          \
        const int nn = n0 + wr;                                                                    \
        for (int q = 0; q < 4 / WT; q++)                                                           \
            rw[0][q] = z;                                                                          \
        if (nn < N) {                                                                              \
            const uint2 *p = (const uint2 *)(W + (size_t)nn * ws + (size_t)((k0) + wk) * 2);        \
            for (int q = 0; q < 4 / WT; q++)                                                       \
                rw[0][q] = bf4(p[q]);                                                              \
        }                                                                                          \
    }
#define S16_STORE()                                                                                \
    {                                                                                              \
        for (int q = 0; q < 2; q++) {                                                              \
            const int idx = t + q * T, r = idx >> 2, kk = (idx & 3) << 2;                          \
            if (r < BM) {                                                                          \
                As[kk][r] = ra[q].x; As[kk + 1][r] = ra[q].y;                                      \
                As[kk + 2][r] = ra[q].z; As[kk + 3][r] = ra[q].w;                                  \
            }                                                                                      \
        }                                                                                          \
        for (int q = 0; q < 4 / WT; q++) {                                                         \
            Ws[wk + 4 * q][wr] = rw[0][q].x; Ws[wk + 4 * q + 1][wr] = rw[0][q].y;                  \
            Ws[wk + 4 * q + 2][wr] = rw[0][q].z; Ws[wk + 4 * q + 3][wr] = rw[0][q].w;              \
        }                                                                                          \
    }
    S16_LOAD(0);
    for (int k0 = 0; k0 < K; k0 += 16) {
        __syncthreads();   /* every thread is past the last step's reads */
        S16_STORE();
        __syncthreads();
        if (k0 + 16 < K)
            S16_LOAD(k0 + 16);
#pragma unroll
        for (int k = 0; k < 16; k++) {
            const float4 a0 = *(const float4 *)&As[k][ty << 2], a1 = *(const float4 *)&As[k][BM / 2 + (ty << 2)];
            const float4 w0 = *(const float4 *)&Ws[k][tx << 2], w1 = *(const float4 *)&Ws[k][64 + (tx << 2)];
            const float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            const float wv[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] = fmaf(av[i], wv[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int mm = m0 + (i < 4 ? (ty << 2) + i : BM / 2 + (ty << 2) + i - 4);
        if (mm >= M)
            continue;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int nn = n0 + h * 64 + (tx << 2);
            if (nn < N)
                *(float4 *)(C + (size_t)mm * N + nn) =
                    make_float4(acc[i][h * 4], acc[i][h * 4 + 1], acc[i][h * 4 + 2], acc[i][h * 4 + 3]);
        }
    }
}

/* bf16 -> f32 (cuBLAS reference) */
__global__ void k_widen(const uint16_t *w, float *f, size_t n)
{
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        f[i] = __uint_as_float((unsigned)w[i] << 16);
}

static uint32_t g_rng = 0x2468ace1u;
static uint32_t rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

typedef void (*launch_fn)(const float *, const unsigned char *, float *, int, int, int, int);

static void run(int v, const float *A, const unsigned char *W, float *C, int M, int N, int K)
{
    int ws = K * 2;
    if (v <= 1) {
        dim3 g((N + 127) / 128, (M + 63) / 64);
        k_w8<<<g, 128>>>(A, W, C, M, N, K, ws);
    } else if (v == 2) {
        dim3 g((N + 127) / 128, (M + 63) / 64);
        k_s16<64><<<g, 128>>>(A, W, C, M, N, K, ws);
    } else {
        dim3 g((N + 127) / 128, (M + 127) / 128);
        k_s16<128><<<g, 256>>>(A, W, C, M, N, K, ws);
    }
}

int main(void)
{
    const char *names[4] = { "w8", "w8e", "w16", "b16" };
    const int shapes[5][3] = { { 6144, 2048, 0 }, { 2048, 2048, 0 }, { 1024, 2048, 0 }, { 2048, 6144, 0 },
                               { 151936, 2048, 0 } };
    const char *sname[5] = { "gate", "q", "kv", "down", "head" };
    const int Ms[4] = { 64, 135, 192, 512 };
    cublasHandle_t cb;
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS)
        return 2;
    int bad_total = 0;
    for (int s = 0; s < 5; s++) {
        const int N = shapes[s][0], K = shapes[s][1];
        const int Mmax = s == 4 ? 64 : 512;
        size_t wn = (size_t)N * K;
        uint16_t *hw = (uint16_t *)malloc(wn * 2);
        float *ha = (float *)malloc((size_t)Mmax * K * 4), *c0 = (float *)malloc((size_t)Mmax * N * 4);
        float *c1 = (float *)malloc((size_t)Mmax * N * 4);
        for (size_t i = 0; i < wn; i++)
            hw[i] = (uint16_t)(0x3c00 + (rnd() & 0x7ff) + ((rnd() & 1) << 15));
        for (size_t i = 0; i < (size_t)Mmax * K; i++)
            ha[i] = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
        float *dA, *dC, *dF;
        unsigned char *dW;
        CK(cudaMalloc(&dA, (size_t)Mmax * K * 4));
        CK(cudaMalloc(&dC, (size_t)Mmax * N * 4));
        CK(cudaMalloc(&dW, wn * 2));
        CK(cudaMalloc(&dF, wn * 4));
        CK(cudaMemcpy(dA, ha, (size_t)Mmax * K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dW, hw, wn * 2, cudaMemcpyHostToDevice));
        k_widen<<<(unsigned)((wn + 255) / 256), 256>>>((const uint16_t *)dW, dF, wn);
        for (int mi = 0; mi < 4; mi++) {
            const int M = Ms[mi];
            if (M > Mmax)
                continue;
            for (int v = 0; v < 4; v++) {
                cudaSharedMemConfig cfg = v == 0 ? cudaSharedMemBankSizeFourByte : cudaSharedMemBankSizeEightByte;
                CK(cudaFuncSetSharedMemConfig(k_w8, cfg));
                CK(cudaFuncSetSharedMemConfig(k_s16<64>, cfg));
                CK(cudaFuncSetSharedMemConfig(k_s16<128>, cfg));
                CK(cudaMemset(dC, 0xff, (size_t)M * N * 4));
                run(v, dA, dW, dC, M, N, K);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(v == 0 ? c0 : c1, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
                long bad = 0;
                if (v > 0)
                    for (size_t i = 0; i < (size_t)M * N; i++)
                        bad += memcmp(c0 + i, c1 + i, 4) != 0;
                bad_total += bad != 0;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                const int reps = s == 4 ? 3 : 10;
                cudaEventRecord(e0);
                for (int r = 0; r < reps; r++)
                    run(v, dA, dW, dC, M, N, K);
                cudaEventRecord(e1);
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                ms /= reps;
                const double tf = 2.0 * M * N * K / (ms * 1e9);
                printf("%-5s %-4s M=%3d: %8.3f ms %5.2f TFLOPS, %ld differ from w8\n", names[v], sname[s], M, ms, tf,
                       bad);
                printf("@assay result kind=gemm variant=%s shape=%s m=%d ms=%.3f tflops=%.3f differ=%ld\n", names[v],
                       sname[s], M, ms, tf, bad);
            }
            const float one = 1.0f, zero = 0.0f;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, dF, K, dA, K, &zero, dC, N);
            cudaEventRecord(e0);
            for (int r = 0; r < 5; r++)
                cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, dF, K, dA, K, &zero, dC, N);
            cudaEventRecord(e1);
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            ms /= 5;
            printf("cublas %-4s M=%3d: %8.3f ms %5.2f TFLOPS (sgemm on f32 weights)\n", sname[s], M, ms,
                   2.0 * M * N * K / (ms * 1e9));
        }
        cudaFree(dA), cudaFree(dC), cudaFree(dW), cudaFree(dF);
        free(hw), free(ha), free(c0), free(c1);
    }
    printf("RESULT %s (variants equal to w8 bit for bit: %s)\n", bad_total ? "FAIL" : "PASS", bad_total ? "no" : "yes");
    cublasDestroy(cb);
    return bad_total ? 1 : 0;
}
