/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   matvec_rows.cu
 * @brief  sm_37 dense F32/F16/BF16 matvecs with one warp per row: fc_matvec_{f32,f16,bf16}_wr, and _wr2 for two
 *         input rows at once (each weight read once).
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
 * FC_ROWS_RED (build flag, gate only): 1 = the last shuffle step skipped; 2 = the same in _wr2.
 */

#define FC_ROWS_WARPS 8   /* rows a 256-thread block */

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
#if defined(FC_ROWS_RED) && FC_ROWS_RED == 2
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
