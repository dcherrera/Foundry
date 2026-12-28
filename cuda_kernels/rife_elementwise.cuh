/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_elementwise.cuh
 * @brief  The per-element kernels of frame interpolation (rife_ops.cu).
 *
 * @status None
 * @issues None
 * @todo   None
 */
/*
 * rife_elementwise.cuh — the per-element kernels of frame interpolation (rife_ops.cu) around
 * its conv GEMMs. Images are fp32 [C][H][W] (channel-first, batch 1); LeakyReLU slope 0.2.
 *
 *   fc_bias_leaky_chw   conv epilogue on y [C][HW] (the GEMM's W x col^T): v = y + bias[c]
 *                       (bias NULL: 0), then LeakyReLU when leaky. In place.
 *   fc_resconv_leaky    ResConv tail: y = leaky(conv * beta[c] + x); y may be conv or x.
 *   fc_col2im_4x4s2     ConvTranspose 4x4 stride 2 pad 1 from the GEMM's columns:
 *                       cols [Cout*16][H*W] (row co*16 + ky*4 + kx) -> y [Cout][2H][2W]; output
 *                       (oy, ox) sums its taps ky = (oy+1)&1, +2 (then kx likewise, inner),
 *                       reading input (iy, ix) = ((oy+1-ky)/2, (ox+1-kx)/2) when inside, in
 *                       that order from 0, then adds bias[co] (NULL: 0).
 *   fc_pixel_shuffle2   PixelShuffle(2): x [4C][H][W] -> y [C][2H][2W],
 *                       y[k][2i+a][2j+b] = x[4k + 2a + b][i][j]. A copy.
 *   fc_sigmoid_blend    out[c][i] = a[c][i]*s + b[c][i]*(1 - s), s = fc_rife_sigmoid(mask[i]).
 *   fc_fill_f32         y[0 .. n) = v (the time plane, zero padding).
 *
 * Every float operation is one round-to-nearest intrinsic in the order written here;
 * cuda/fc_rife_ref.c repeats it, so the results are bit-identical. One thread per output
 * element.
 */

static __device__ __forceinline__ float fc_rife_leaky(float v)
{
#if FC_RIFE_RED == 8
    return v < 0.0f ? __fmul_rn(v, 0.1f) : v;   /* red: slope 0.1 */
#else
    return v < 0.0f ? __fmul_rn(v, 0.2f) : v;
#endif
}

__global__ void fc_bias_leaky_chw(float *y, const float *bias, int C, int hw, int leaky)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * hw)
        return;
    int c = (int)(idx / (size_t)hw);
    float v = __fadd_rn(y[idx], bias ? bias[c] : 0.0f);
    y[idx] = leaky ? fc_rife_leaky(v) : v;
}

__global__ void fc_resconv_leaky(const float *conv, const float *x, const float *beta, float *y,
                                 int C, int hw)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * hw)
        return;
    int c = (int)(idx / (size_t)hw);
#if FC_RIFE_RED == 7
    float pr = conv[idx];   /* red: beta dropped */
#else
    float pr = __fmul_rn(conv[idx], beta[c]);
#endif
    y[idx] = fc_rife_leaky(__fadd_rn(pr, x[idx]));
}

__global__ void fc_col2im_4x4s2(const float *cols, const float *bias, float *y, int C, int H,
                                int W)
{
    int oh = 2 * H, ow = 2 * W;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)oh * ow;
    if (idx >= (size_t)C * plane)
        return;
    int co = (int)(idx / plane);
    int rem = (int)(idx - (size_t)co * plane);
    int oy = rem / ow, ox = rem - oy * ow;
    size_t np = (size_t)H * W;
    float acc = 0.0f;
#if FC_RIFE_RED == 5
    for (int ky = oy & 1; ky < 4; ky += 2) {   /* red: the other tap parity */
#else
    for (int ky = (oy + 1) & 1; ky < 4; ky += 2) {
#endif
        int iy = (oy + 1 - ky) / 2;
        if (iy < 0 || iy >= H)
            continue;
        for (int kx = (ox + 1) & 1; kx < 4; kx += 2) {
            int ix = (ox + 1 - kx) / 2;
            if (ix < 0 || ix >= W)
                continue;
            acc = __fadd_rn(acc, cols[((size_t)co * 16 + ky * 4 + kx) * np + (size_t)iy * W + ix]);
        }
    }
    y[idx] = __fadd_rn(acc, bias ? bias[co] : 0.0f);
}

__global__ void fc_pixel_shuffle2(const float *x, float *y, int C, int H, int W)
{
    int oh = 2 * H, ow = 2 * W;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)oh * ow;
    if (idx >= (size_t)C * plane)
        return;
    int k = (int)(idx / plane);
    int rem = (int)(idx - (size_t)k * plane);
    int oy = rem / ow, ox = rem - oy * ow;
    int i = oy >> 1, a = oy & 1, j = ox >> 1, b = ox & 1;
#if FC_RIFE_RED == 6
    int src = 4 * k + a + 2 * b;   /* red: sub-pixel order transposed */
#else
    int src = 4 * k + 2 * a + b;
#endif
    y[idx] = x[((size_t)src * H + i) * W + j];
}

__global__ void fc_sigmoid_blend(const float *a, const float *b, const float *mask, float *out,
                                 int C, int hw)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)hw)
        return;
#if FC_RIFE_RED == 9
    float s = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-mask[i])));   /* red: the library exp */
#else
    float s = fc_rife_sigmoid(mask[i]);
#endif
    float r = __fsub_rn(1.0f, s);
    for (int c = 0; c < C; c++) {
        size_t at = (size_t)c * hw + i;
#if FC_RIFE_RED == 10
        out[at] = __fmaf_rn(a[at], s, __fmul_rn(b[at], r));   /* red: one product fused */
#else
        out[at] = __fadd_rn(__fmul_rn(a[at], s), __fmul_rn(b[at], r));
#endif
    }
}

__global__ void fc_fill_f32(float *y, float v, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
#if FC_RIFE_RED == 11
    if (i >= n - 1)   /* red: the last element left */
#else
    if (i >= n)
#endif
        return;
    y[i] = v;
}

/* RGB8 pixels [hw][3] -> fp32 planes [3][hw], each value / 255 (IEEE division). */
__global__ void fc_rgb8_to_chw(const unsigned char *rgb, float *x, int hw)
{
    size_t o = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= (size_t)3 * hw)
        return;
    size_t c = o / (size_t)hw, p = o - c * (size_t)hw;
#if FC_RIFE_RED == 12
    x[o] = __fdiv_rn((float)rgb[3 * p + c], 256.0f);   /* red: the wrong scale */
#else
    x[o] = __fdiv_rn((float)rgb[3 * p + c], 255.0f);
#endif
}

/* fp32 planes [3][hw] -> RGB8 pixels [hw][3]: v = x * 255 + 0.5 (two roundings); 0 at or below 0, 255 at
 * or above 255, else v truncated. */
__global__ void fc_chw_to_rgb8(const float *x, unsigned char *rgb, int hw)
{
    size_t o = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= (size_t)3 * hw)
        return;
    size_t p = o / 3, c = o - 3 * p;
#if FC_RIFE_RED == 13
    float v = __fmul_rn(x[c * (size_t)hw + p], 255.0f);   /* red: no rounding offset */
#else
    float v = __fadd_rn(__fmul_rn(x[c * (size_t)hw + p], 255.0f), 0.5f);
#endif
    rgb[o] = v <= 0.0f ? 0 : v >= 255.0f ? 255 : (unsigned char)v;
}
