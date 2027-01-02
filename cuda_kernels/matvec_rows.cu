/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   matvec_rows.cu
 * @brief  sm_37 dense F32/F16/BF16 matvecs with one warp per row: fc_matvec_{f32,f16,bf16}_wr, _wr2 for two
 *         input rows at once (each weight read once), and the tree kernels fc_matvec_{f32,f16,bf16}_wt{,_nx2,_nx,
 *         _nx8} that give the block-per-row kernels' bits.
 *
 * @status complete
 * @issues None
 * @todo   None
 *
 * The block-per-row kernels (matvec_kquants.cu) pay a 256-thread shared-memory tree per row, which on
 * short rows (1-2k columns) costs more than the row's bytes: their time follows the row count, not the
 * bytes. Here eight warps of a 256-thread block each take one row: every lane reads 16 bytes of weights
 * per step (four F32 or eight F16/BF16 values) and the matching x, and the warp sums with shuffles.
 *
 * Rounding order (fixed, not the block-per-row kernels'): lane l accumulates its 16-byte groups
 * l, l + 32, ... in order with one fmaf per value, then the shuffle tree 16, 8, 4, 2, 1.
 * The host launcher (fc_cuda_rows.c) only launches when the row is a whole number of 16-byte groups,
 * the row stride is a multiple of 16 bytes and w and x are 16-byte aligned.
 *
 * The tree kernels (_wt): the block-per-row kernels' arithmetic (matvec_kquants.cu fc_dense_body, 256 threads),
 * one warp a row. There, thread t sums columns t, t + 256, ... in order with one fmaf each from 0.0f, and the 256
 * partials halve in shared: s[t] += s[t + h] for h = 128, 64, ..., 1. Here lane l holds the partials 8l .. 8l + 7
 * (one 16-byte load a lane per 256 columns) with the same fmaf chains, and runs the same halving: h = 128 .. 8 are
 * shuffles down by h / 8 lanes (the partner is the same slot of that lane), h = 4, 2, 1 are in the lane. Every
 * addition is the block kernel's, so every output is its bits, for 1 to 8 columns of x (each column alone). The
 * host launcher takes them only when cols is a multiple of 256 (the block kernel's thread count).
 *
 * FC_ROWS_RED (build flag, gate only): 1 = the last shuffle step skipped; 2 = the tree kernels skip the h = 16
 * step; 3 = _wr2 skips the last shuffle step.
 */

#define FC_ROWS_WARPS 8   /* rows a 256-thread block */
#define FC_WT_THREADS 256 /* the block-per-row kernels' thread count: the tree the _wt kernels follow */

#define FC_ROWS_F32 0
#define FC_ROWS_F16 1
#define FC_ROWS_BF16 2

__device__ __forceinline__ float fc_rows_f16(unsigned bits)
{
    float f;
    const unsigned short h = (unsigned short)bits;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

/* The 16-bit pair in u: low half first. */
template <int WTYPE>
__device__ __forceinline__ float2 fc_rows_pair(unsigned u)
{
    if (WTYPE == FC_ROWS_BF16)
        return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
    return make_float2(fc_rows_f16(u & 0xffffu), fc_rows_f16(u >> 16));
}

template <int WTYPE>
__device__ __forceinline__ void fc_rows_body(const unsigned char *w, const float *x, float *out, int rows,
                                             int cols, int row_stride)
{
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * FC_ROWS_WARPS + (threadIdx.x >> 5);
    if (row >= rows)   /* a whole warp leaves together: the shuffles below see all 32 lanes */
        return;
    const uint4 *wg = (const uint4 *)(w + (size_t)row * (size_t)row_stride);
    const float4 *xg = (const float4 *)x;
    float p = 0.0f;
    if (WTYPE == FC_ROWS_F32) {
        const int groups = cols >> 2;
        for (int g = lane; g < groups; g += 32) {
            const uint4 r = wg[g];
            const float4 v = __ldg(xg + g);
            p = __fmaf_rn(__uint_as_float(r.x), v.x, p);
            p = __fmaf_rn(__uint_as_float(r.y), v.y, p);
            p = __fmaf_rn(__uint_as_float(r.z), v.z, p);
            p = __fmaf_rn(__uint_as_float(r.w), v.w, p);
        }
    } else {
        const int groups = cols >> 3;
        for (int g = lane; g < groups; g += 32) {
            const uint4 r = wg[g];
            const float4 a = __ldg(xg + 2 * g), b = __ldg(xg + 2 * g + 1);
            float2 q = fc_rows_pair<WTYPE>(r.x);
            p = __fmaf_rn(q.x, a.x, p);
            p = __fmaf_rn(q.y, a.y, p);
            q = fc_rows_pair<WTYPE>(r.y);
            p = __fmaf_rn(q.x, a.z, p);
            p = __fmaf_rn(q.y, a.w, p);
            q = fc_rows_pair<WTYPE>(r.z);
            p = __fmaf_rn(q.x, b.x, p);
            p = __fmaf_rn(q.y, b.y, p);
            q = fc_rows_pair<WTYPE>(r.w);
            p = __fmaf_rn(q.x, b.z, p);
            p = __fmaf_rn(q.y, b.w, p);
        }
    }
#if defined(FC_ROWS_RED) && FC_ROWS_RED == 1
    for (int o = 16; o > 1; o >>= 1)
#else
    for (int o = 16; o > 0; o >>= 1)
#endif
        p += __shfl_down_sync(0xffffffffu, p, o);
    if (lane == 0)
        out[row] = p;
}

extern "C" __global__ void fc_matvec_f32_wr(const unsigned char *w, const float *x, float *out, int rows, int cols,
                                            int row_stride)
{
    fc_rows_body<FC_ROWS_F32>(w, x, out, rows, cols, row_stride);
}

extern "C" __global__ void fc_matvec_f16_wr(const unsigned char *w, const float *x, float *out, int rows, int cols,
                                            int row_stride)
{
    fc_rows_body<FC_ROWS_F16>(w, x, out, rows, cols, row_stride);
}

extern "C" __global__ void fc_matvec_bf16_wr(const unsigned char *w, const float *x, float *out, int rows, int cols,
                                             int row_stride)
{
    fc_rows_body<FC_ROWS_BF16>(w, x, out, rows, cols, row_stride);
}

/* ---- The tree kernels (the file comment): the block-per-row kernels' bits, one warp a row ---- */

/* Eight values of w from a 16-byte group at elements e .. e + 7 (F32: two groups). */
template <int WTYPE>
__device__ __forceinline__ void fc_wt_load8(const unsigned char *wrow, int e, float *v)
{
    if (WTYPE == FC_ROWS_F32) {
        const uint4 a = *(const uint4 *)(wrow + (size_t)e * 4), b = *(const uint4 *)(wrow + (size_t)e * 4 + 16);
        v[0] = __uint_as_float(a.x);
        v[1] = __uint_as_float(a.y);
        v[2] = __uint_as_float(a.z);
        v[3] = __uint_as_float(a.w);
        v[4] = __uint_as_float(b.x);
        v[5] = __uint_as_float(b.y);
        v[6] = __uint_as_float(b.z);
        v[7] = __uint_as_float(b.w);
        return;
    }
    const uint4 r = *(const uint4 *)(wrow + (size_t)e * 2);
    float2 q = fc_rows_pair<WTYPE>(r.x);
    v[0] = q.x; v[1] = q.y;
    q = fc_rows_pair<WTYPE>(r.y);
    v[2] = q.x; v[3] = q.y;
    q = fc_rows_pair<WTYPE>(r.z);
    v[4] = q.x; v[5] = q.y;
    q = fc_rows_pair<WTYPE>(r.w);
    v[6] = q.x; v[7] = q.y;
}

template <int WTYPE, int NC>
__device__ __forceinline__ void fc_wt_body(const unsigned char *w, const float *x, float *out, int rows, int cols,
                                           int row_stride, int col0, int nc)
{
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * FC_ROWS_WARPS + (threadIdx.x >> 5);
    if (row >= rows)   /* a whole warp leaves together: the shuffles below see all 32 lanes */
        return;
    const unsigned char *wrow = w + (size_t)row * (size_t)row_stride;
    float p[NC][8];
#pragma unroll
    for (int c = 0; c < NC; c++)
#pragma unroll
        for (int k = 0; k < 8; k++)
            p[c][k] = 0.0f;
#pragma unroll 2
    for (int e = lane * 8; e < cols; e += FC_WT_THREADS) {   /* partial 8l + k takes column e + k */
        float v[8];
        fc_wt_load8<WTYPE>(wrow, e, v);
#pragma unroll
        for (int c = 0; c < NC; c++) {
            if (c < nc) {
                const float4 *xc = (const float4 *)(x + (size_t)(col0 + c) * cols + e);
                const float4 a = __ldg(xc), b = __ldg(xc + 1);
                p[c][0] = __fmaf_rn(v[0], a.x, p[c][0]);
                p[c][1] = __fmaf_rn(v[1], a.y, p[c][1]);
                p[c][2] = __fmaf_rn(v[2], a.z, p[c][2]);
                p[c][3] = __fmaf_rn(v[3], a.w, p[c][3]);
                p[c][4] = __fmaf_rn(v[4], b.x, p[c][4]);
                p[c][5] = __fmaf_rn(v[5], b.y, p[c][5]);
                p[c][6] = __fmaf_rn(v[6], b.z, p[c][6]);
                p[c][7] = __fmaf_rn(v[7], b.w, p[c][7]);
            }
        }
    }
    /* h = 128, 64, 32, 16, 8: partial t (lane t / 8, slot t % 8) += partial t + h (lane + h / 8, the same slot) */
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
#if defined(FC_ROWS_RED) && FC_ROWS_RED == 2
        if (d == 2)
            continue;
#endif
#pragma unroll
        for (int c = 0; c < NC; c++)
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const float o = __shfl_down_sync(0xffffffffu, p[c][k], d);
                if (lane < d)
                    p[c][k] = __fadd_rn(p[c][k], o);
            }
    }
    if (lane != 0)
        return;
#pragma unroll
    for (int c = 0; c < NC; c++) {   /* h = 4, 2, 1 in lane 0 */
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

#define FC_WT_KERNELS(TYPE, WTYPE)                                                                            \
    extern "C" __global__ void fc_matvec_##TYPE##_wt(const unsigned char *w, const float *x, float *out,      \
                                                     int rows, int cols, int row_stride)                      \
    {                                                                                                         \
        fc_wt_body<WTYPE, 1>(w, x, out, rows, cols, row_stride, 0, 1);                                        \
    }                                                                                                         \
    FC_WT_NX(TYPE, WTYPE, _nx2, 2)                                                                            \
    FC_WT_NX(TYPE, WTYPE, _nx, 4)                                                                             \
    FC_WT_NX(TYPE, WTYPE, _nx8, 8)

#define FC_WT_NX(TYPE, WTYPE, SUFFIX, NC)                                                                     \
    extern "C" __global__ void fc_matvec_##TYPE##_wt##SUFFIX(const unsigned char *w, const float *x,          \
                                                             float *out, int rows, int cols, int row_stride,  \
                                                             int n)                                           \
    {                                                                                                         \
        const int col0 = (NC) * blockIdx.y;                                                                  \
        fc_wt_body<WTYPE, NC>(w, x, out, rows, cols, row_stride, col0, min((NC), n - col0));                  \
    }

FC_WT_KERNELS(f32, FC_ROWS_F32)
FC_WT_KERNELS(f16, FC_ROWS_F16)
FC_WT_KERNELS(bf16, FC_ROWS_BF16)

/* Two rows of x ([2][cols]) through the same weights, out [2][rows]: each weight group is read once and fed to
 * both. Each output keeps fc_rows_body's order exactly (the same groups, fmaf sequence and shuffle tree), so row k
 * of out is bit for bit what a one-row launch on row k of x gives. */
template <int WTYPE>
__device__ __forceinline__ void fc_rows2_body(const unsigned char *w, const float *x, float *out, int rows,
                                              int cols, int row_stride)
{
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * FC_ROWS_WARPS + (threadIdx.x >> 5);
    if (row >= rows)
        return;
    const uint4 *wg = (const uint4 *)(w + (size_t)row * (size_t)row_stride);
    const float4 *x0 = (const float4 *)x, *x1 = (const float4 *)(x + cols);
    float p = 0.0f, q = 0.0f;
    if (WTYPE == FC_ROWS_F32) {
        const int groups = cols >> 2;
        for (int g = lane; g < groups; g += 32) {
            const uint4 r = wg[g];
            const float4 v = __ldg(x0 + g), u = __ldg(x1 + g);
            p = __fmaf_rn(__uint_as_float(r.x), v.x, p);
            q = __fmaf_rn(__uint_as_float(r.x), u.x, q);
            p = __fmaf_rn(__uint_as_float(r.y), v.y, p);
            q = __fmaf_rn(__uint_as_float(r.y), u.y, q);
            p = __fmaf_rn(__uint_as_float(r.z), v.z, p);
            q = __fmaf_rn(__uint_as_float(r.z), u.z, q);
            p = __fmaf_rn(__uint_as_float(r.w), v.w, p);
            q = __fmaf_rn(__uint_as_float(r.w), u.w, q);
        }
    } else {
        const int groups = cols >> 3;
        for (int g = lane; g < groups; g += 32) {
            const uint4 r = wg[g];
            const float4 a = __ldg(x0 + 2 * g), b = __ldg(x0 + 2 * g + 1);
            const float4 c = __ldg(x1 + 2 * g), d = __ldg(x1 + 2 * g + 1);
            float2 e = fc_rows_pair<WTYPE>(r.x);
            p = __fmaf_rn(e.x, a.x, p);
            q = __fmaf_rn(e.x, c.x, q);
            p = __fmaf_rn(e.y, a.y, p);
            q = __fmaf_rn(e.y, c.y, q);
            e = fc_rows_pair<WTYPE>(r.y);
            p = __fmaf_rn(e.x, a.z, p);
            q = __fmaf_rn(e.x, c.z, q);
            p = __fmaf_rn(e.y, a.w, p);
            q = __fmaf_rn(e.y, c.w, q);
            e = fc_rows_pair<WTYPE>(r.z);
            p = __fmaf_rn(e.x, b.x, p);
            q = __fmaf_rn(e.x, d.x, q);
            p = __fmaf_rn(e.y, b.y, p);
            q = __fmaf_rn(e.y, d.y, q);
            e = fc_rows_pair<WTYPE>(r.w);
            p = __fmaf_rn(e.x, b.z, p);
            q = __fmaf_rn(e.x, d.z, q);
            p = __fmaf_rn(e.y, b.w, p);
            q = __fmaf_rn(e.y, d.w, q);
        }
    }
#if defined(FC_ROWS_RED) && FC_ROWS_RED == 3
    for (int o = 16; o > 1; o >>= 1) {
#else
    for (int o = 16; o > 0; o >>= 1) {
#endif
        p += __shfl_down_sync(0xffffffffu, p, o);
        q += __shfl_down_sync(0xffffffffu, q, o);
    }
    if (lane == 0) {
        out[row] = p;
        out[rows + row] = q;
    }
}

extern "C" __global__ void fc_matvec_f32_wr2(const unsigned char *w, const float *x, float *out, int rows, int cols,
                                             int row_stride)
{
    fc_rows2_body<FC_ROWS_F32>(w, x, out, rows, cols, row_stride);
}

extern "C" __global__ void fc_matvec_f16_wr2(const unsigned char *w, const float *x, float *out, int rows, int cols,
                                             int row_stride)
{
    fc_rows2_body<FC_ROWS_F16>(w, x, out, rows, cols, row_stride);
}

extern "C" __global__ void fc_matvec_bf16_wr2(const unsigned char *w, const float *x, float *out, int rows,
                                              int cols, int row_stride)
{
    fc_rows2_body<FC_ROWS_BF16>(w, x, out, rows, cols, row_stride);
}
