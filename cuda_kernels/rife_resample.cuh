/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_resample.cuh
 * @brief  The two resampling kernels of frame interpolation (rife_ops.cu).
 *
 * @status None
 * @issues None
 * @todo   None
 */
/*
 * rife_resample.cuh — the two resampling kernels of frame interpolation (rife_ops.cu):
 * bilinear resize and the backward warp with border padding. Images are fp32 [C][H][W]
 * (channel-first, batch 1).
 *
 *   fc_resize_bilinear  F.interpolate(mode bilinear, align_corners False): output (oy, ox)
 *                       reads source s = (o + 0.5) * (n_in / n_out) - 0.5, clamped at 0;
 *                       i0 = (int)s (at most n_in - 1), i1 = i0 + 1 (or i0 at the edge),
 *                       l1 = s - i0, l0 = 1 - l1; top = w0*r0[x0] + w1*r0[x1] (rows y0, y1
 *                       likewise), v = h0*top + h1*bot, then y = v * mul (flow rescaling).
 *                       One thread per output element.
 *   fc_warp_bilinear_border  y[c][i][j] = bilinear(x[c], j + flow[0][i][j], i + flow[1][i][j])
 *                       with the sample point clamped to [0, W-1] x [0, H-1] (grid_sample
 *                       align_corners True, padding border); corner weights (1-ax)(1-ay),
 *                       ax(1-ay), (1-ax)ay, ax*ay summed nw, ne, sw, se. One thread per pixel,
 *                       all C channels.
 *
 * Every float operation is one round-to-nearest intrinsic in the order written here;
 * cuda/fc_rife_ref.c repeats it, so the results are bit-identical.
 */

static __device__ __forceinline__ void fc_rife_src_index(int o, int n_in, float scale, int *i0,
                                                         int *i1, float *l0, float *l1)
{
#if FC_RIFE_RED == 1
    float s = __fmul_rn((float)o, scale); /* red: the half-pixel offset dropped */
#else
    float s = __fsub_rn(__fmul_rn(__fadd_rn((float)o, 0.5f), scale), 0.5f);
#endif
    if (s < 0.0f)
        s = 0.0f;
    int i = (int)s;
    if (i > n_in - 1)
        i = n_in - 1;
    *i0 = i;
    *i1 = i < n_in - 1 ? i + 1 : i;
    *l1 = __fsub_rn(s, (float)i);
    *l0 = __fsub_rn(1.0f, *l1);
}

__global__ void fc_resize_bilinear(const float *x, float *y, int C, int h_in, int w_in, int h_out,
                                   int w_out, float mul)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)h_out * w_out;
    if (idx >= (size_t)C * plane)
        return;
    int c = (int)(idx / plane);
    int rem = (int)(idx - (size_t)c * plane);
    int oy = rem / w_out, ox = rem - oy * w_out;
    int y0, y1, x0, x1;
    float h0, h1, w0, w1;
    fc_rife_src_index(oy, h_in, __fdiv_rn((float)h_in, (float)h_out), &y0, &y1, &h0, &h1);
    fc_rife_src_index(ox, w_in, __fdiv_rn((float)w_in, (float)w_out), &x0, &x1, &w0, &w1);
    const float *src = x + (size_t)c * h_in * w_in;
    const float *r0 = src + (size_t)y0 * w_in, *r1 = src + (size_t)y1 * w_in;
    float top = __fadd_rn(__fmul_rn(w0, r0[x0]), __fmul_rn(w1, r0[x1]));
    float bot = __fadd_rn(__fmul_rn(w0, r1[x0]), __fmul_rn(w1, r1[x1]));
    float v = __fadd_rn(__fmul_rn(h0, top), __fmul_rn(h1, bot));
#if FC_RIFE_RED == 2
    y[idx] = v; /* red: mul dropped */
#else
    y[idx] = __fmul_rn(v, mul);
#endif
}

__global__ void fc_warp_bilinear_border(const float *x, const float *flow, float *y, int C, int H,
                                        int W)
{
    size_t at = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)H * W;
    if (at >= plane)
        return;
    int i = (int)(at / (size_t)W), j = (int)(at - (size_t)i * W);
    float sx = __fadd_rn((float)j, flow[at]), sy = __fadd_rn((float)i, flow[plane + at]);
#if FC_RIFE_RED == 3
    sx = sx < 0.0f ? 0.0f
                   : (sx > (float)(W - 2) ? (float)(W - 2) : sx); /* red: border one column in */
#else
    sx = sx < 0.0f ? 0.0f : (sx > (float)(W - 1) ? (float)(W - 1) : sx);
#endif
    sy = sy < 0.0f ? 0.0f : (sy > (float)(H - 1) ? (float)(H - 1) : sy);
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    int x1 = x0 + 1 < W ? x0 + 1 : x0, y1 = y0 + 1 < H ? y0 + 1 : y0;
    float ax = __fsub_rn(sx, (float)x0), ay = __fsub_rn(sy, (float)y0);
    float bx = __fsub_rn(1.0f, ax), by = __fsub_rn(1.0f, ay);
    float nw = __fmul_rn(bx, by), sw = __fmul_rn(bx, ay), se = __fmul_rn(ax, ay);
#if FC_RIFE_RED == 4
    float ne = __fmul_rn(bx, by); /* red: north-east weight from the wrong column */
#else
    float ne = __fmul_rn(ax, by);
#endif
    size_t a00 = (size_t)y0 * W + x0, a01 = (size_t)y0 * W + x1;
    size_t a10 = (size_t)y1 * W + x0, a11 = (size_t)y1 * W + x1;
    for (int c = 0; c < C; c++) {
        const float *s = x + (size_t)c * plane;
        float v = __fmul_rn(nw, s[a00]);
        v = __fadd_rn(v, __fmul_rn(ne, s[a01]));
        v = __fadd_rn(v, __fmul_rn(sw, s[a10]));
        v = __fadd_rn(v, __fmul_rn(se, s[a11]));
        y[(size_t)c * plane + at] = v;
    }
}
