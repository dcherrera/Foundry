/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   matvec_iq.cu
 * @brief  sm_37 IngotQuant kernels, reading the packed superblocks as stored: fc_iq_dequant{4..8} (rows to f32) and
 *         fc_matvec_iq{4..8}{_a,_u} (y = W x, one warp a row).
 *
 * @status complete
 * @issues None
 * @todo   None
 *
 * Format (cuda/fc_cuda_iq.h): a row is cols / sb superblocks of sb weights (256; 128, 64 or 32), nb = sb / 32 blocks.
 * A superblock: d fp16 (2 bytes); ls, nb x 6 bits little-endian (lb = ceil(6 nb / 8) bytes); N = 4..7: q_lo, sb / 2
 * bytes (block b, byte i: weight i low nibble, weight i + 16 high nibble) then N - 4 bit planes of sb / 8 bytes
 * (plane p, byte j / 8, bit j % 8: bit 4 + p of weight j); N = 8: sb plain bytes. Weight = g * ((d * ls) * T[q]),
 * T the tensor's 2^N levels as f32, each product rounded (__fmul_rn: no contraction).
 *
 * Matvec rounding order (fixed; cuda/fc_iq_ref.c replays it): lane l takes blocks l, l + 32, ... of the row in order,
 * inside a block weights 0..31 in order, one fmaf each from 0.0f; then the shuffle tree 16, 8, 4, 2, 1. _a reads the
 * codes with 32-bit loads (every superblock 4-byte aligned: sb = 256, w and the row stride multiples of 4), _u byte
 * by byte (the 5-byte header at sb = 128 leaves q_lo unaligned).
 *
 * FC_IQ_RED (build flag, gate only): 1 = bit plane 0 ignored (q loses bit 4).
 */

#define FC_IQ_WARPS 8 /* rows a 256-thread block */

__device__ __forceinline__ float fc_iq_half(unsigned short h)
{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

/* Block b of the superblock at s: its scale d * ls and its 32 codes (lo nibbles in lo[4], bit planes in hi[]). */
template <int N, bool AL>
__device__ __forceinline__ float fc_iq_block(const unsigned char *s, int sb, int lb, int b, unsigned lo[8],
                                             unsigned hi[3])
{
    const float d = fc_iq_half((unsigned short)(__ldg(s) | (__ldg(s + 1) << 8)));
    const int bit = 6 * b;
    const unsigned two = __ldg(s + 2 + bit / 8) | ((bit % 8 > 2 ? __ldg(s + 3 + bit / 8) : 0u) << 8);
    const float ls = (float)((two >> (bit % 8)) & 63u);
    const unsigned char *q = s + 2 + lb;
    if (N == 8) {
        const unsigned char *p = q + 32 * b;
        for (int i = 0; i < 8; i++)
            lo[i] = AL ? __ldg((const unsigned *)p + i)
                       : (__ldg(p + 4 * i) | (__ldg(p + 4 * i + 1) << 8) | (__ldg(p + 4 * i + 2) << 16) |
                          ((unsigned)__ldg(p + 4 * i + 3) << 24));
    } else {
        const unsigned char *p = q + 16 * b;
        for (int i = 0; i < 4; i++)
            lo[i] = AL ? __ldg((const unsigned *)p + i)
                       : (__ldg(p + 4 * i) | (__ldg(p + 4 * i + 1) << 8) | (__ldg(p + 4 * i + 2) << 16) |
                          ((unsigned)__ldg(p + 4 * i + 3) << 24));
        for (int k = 0; k < N - 4; k++) {
            const unsigned char *h = q + sb / 2 + k * (sb / 8) + 4 * b;
            hi[k] = AL ? __ldg((const unsigned *)h)
                       : (__ldg(h) | (__ldg(h + 1) << 8) | (__ldg(h + 2) << 16) | ((unsigned)__ldg(h + 3) << 24));
        }
    }
    return __fmul_rn(d, ls);
}

/* Code of weight j (0..31) of a block. */
template <int N>
__device__ __forceinline__ unsigned fc_iq_code(const unsigned lo[8], const unsigned hi[3], int j)
{
    if (N == 8)
        return (lo[j >> 2] >> (8 * (j & 3))) & 255u;
    const int i = j & 15;
    unsigned c = (lo[i >> 2] >> (8 * (i & 3) + (j >= 16 ? 4 : 0))) & 15u;
#if defined(FC_IQ_RED) && FC_IQ_RED == 1
    for (int k = 1; k < N - 4; k++)
#else
    for (int k = 0; k < N - 4; k++)
#endif
        c |= ((hi[k] >> j) & 1u) << (4 + k);
    return c;
}

template <int N>
__device__ __forceinline__ void fc_iq_table(const float *table, float *t_s)
{
    for (int i = threadIdx.x; i < (1 << N); i += blockDim.x)
        t_s[i] = table[i];
    __syncthreads();
}

template <int N, bool AL>
__device__ __forceinline__ void fc_matvec_iq_body(const unsigned char *w, const float *table, float g, const float *x,
                                                  float *y, int rows, int cols, int sb, int row_stride)
{
    __shared__ float t_s[1 << N];
    fc_iq_table<N>(table, t_s);
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * FC_IQ_WARPS + (threadIdx.x >> 5);
    if (row >= rows) /* a whole warp leaves together */
        return;
    const int nb = sb / 32, lb = (6 * nb + 7) / 8;
    const int sb_bytes = 2 + lb + (N == 8 ? sb : sb / 2 + (N - 4) * (sb / 8));
    const unsigned char *r = w + (size_t)row * (size_t)row_stride;
    float p = 0.0f;
    for (int k = lane; k < cols / 32; k += 32) {
        unsigned lo[8], hi[3];
        const float s = fc_iq_block<N, AL>(r + (size_t)(k / nb) * sb_bytes, sb, lb, k % nb, lo, hi);
        const float4 *xv = (const float4 *)(x + 32 * k);
        for (int v = 0; v < 8; v++) {
            const float4 xx = __ldg(xv + v);
            const float xs[4] = { xx.x, xx.y, xx.z, xx.w };
            for (int e = 0; e < 4; e++) {
                const float wt = __fmul_rn(g, __fmul_rn(s, t_s[fc_iq_code<N>(lo, hi, 4 * v + e)]));
                p = __fmaf_rn(wt, xs[e], p);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1)
        p += __shfl_down_sync(0xffffffffu, p, off);
    if (lane == 0)
        y[row] = p;
}

/* One thread a 32-block: its 32 weights as f32 into out (rows x cols, row-major). */
template <int N>
__device__ __forceinline__ void fc_iq_dequant_body(const unsigned char *w, const float *table, float g, float *out,
                                                   int rows, int cols, int sb, int row_stride)
{
    __shared__ float t_s[1 << N];
    fc_iq_table<N>(table, t_s);
    const int per_row = cols / 32;
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)rows * per_row)
        return;
    const int row = (int)(k / per_row), kb = (int)(k % per_row);
    const int nb = sb / 32, lb = (6 * nb + 7) / 8;
    const int sb_bytes = 2 + lb + (N == 8 ? sb : sb / 2 + (N - 4) * (sb / 8));
    unsigned lo[8], hi[3];
    const float s = fc_iq_block<N, false>(w + (size_t)row * (size_t)row_stride + (size_t)(kb / nb) * sb_bytes, sb, lb,
                                          kb % nb, lo, hi);
    float *o = out + (size_t)row * (size_t)cols + 32 * kb;
    for (int j = 0; j < 32; j++)
        o[j] = __fmul_rn(g, __fmul_rn(s, t_s[fc_iq_code<N>(lo, hi, j)]));
}

#define FC_IQ_KERNELS(N)                                                                                              \
    extern "C" __global__ void fc_matvec_iq##N##_a(const unsigned char *w, const float *table, float g,             \
                                                    const float *x, float *y, int rows, int cols, int sb,            \
                                                    int row_stride)                                                  \
    {                                                                                                                 \
        fc_matvec_iq_body<N, true>(w, table, g, x, y, rows, cols, sb, row_stride);                                   \
    }                                                                                                                 \
    extern "C" __global__ void fc_matvec_iq##N##_u(const unsigned char *w, const float *table, float g,             \
                                                    const float *x, float *y, int rows, int cols, int sb,            \
                                                    int row_stride)                                                  \
    {                                                                                                                 \
        fc_matvec_iq_body<N, false>(w, table, g, x, y, rows, cols, sb, row_stride);                                  \
    }                                                                                                                 \
    extern "C" __global__ void fc_iq_dequant##N(const unsigned char *w, const float *table, float g, float *out,    \
                                                 int rows, int cols, int sb, int row_stride)                          \
    {                                                                                                                 \
        fc_iq_dequant_body<N>(w, table, g, out, rows, cols, sb, row_stride);                                         \
    }

FC_IQ_KERNELS(4)
FC_IQ_KERNELS(5)
FC_IQ_KERNELS(6)
FC_IQ_KERNELS(7)
FC_IQ_KERNELS(8)
