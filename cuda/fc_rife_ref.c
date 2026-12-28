/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_rife_ref.c
 * @brief  C references of the frame-interpolation kernels, bit for bit.
 *
 * @status None
 * @issues None
 * @todo   None
 */
/*
 * fc_rife_ref.c — C references of the frame-interpolation kernels, bit for bit
 *
 * Each loop computes its kernel's element with one rounding per float operation where the
 * kernel spells one intrinsic, in the same order. See fc_rife_ref.h.
 */
#if defined(__FAST_MATH__)
#error "fc_rife_ref.c needs -fno-fast-math (the kernels round every operation IEEE)"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "cuda/fc_rife_ref.h"
#include "cuda_kernels/rife_math.h"

#include <math.h>
#include <stddef.h>

static float leaky(float v)
{
    return v < 0.0f ? v * 0.2f : v;
}

/* rife_resample.cuh fc_rife_src_index */
static void src_index(int o, int n_in, float scale, int *i0, int *i1, float *l0, float *l1)
{
    float s = ((float)o + 0.5f) * scale - 0.5f;
    if (s < 0.0f)
        s = 0.0f;
    int i = (int)s;
    if (i > n_in - 1)
        i = n_in - 1;
    *i0 = i;
    *i1 = i < n_in - 1 ? i + 1 : i;
    *l1 = s - (float)i;
    *l0 = 1.0f - *l1;
}

void fc_ref_resize_bilinear(const float *x, float *y, int C, int h_in, int w_in, int h_out,
                            int w_out, float mul)
{
    float sy = (float)h_in / (float)h_out, sx = (float)w_in / (float)w_out;
    for (int c = 0; c < C; c++)
        for (int oy = 0; oy < h_out; oy++) {
            int y0, y1;
            float h0, h1;
            src_index(oy, h_in, sy, &y0, &y1, &h0, &h1);
            const float *src = x + (size_t)c * h_in * w_in;
            const float *r0 = src + (size_t)y0 * w_in, *r1 = src + (size_t)y1 * w_in;
            float *dst = y + ((size_t)c * h_out + oy) * w_out;
            for (int ox = 0; ox < w_out; ox++) {
                int x0, x1;
                float w0, w1;
                src_index(ox, w_in, sx, &x0, &x1, &w0, &w1);
                float top = w0 * r0[x0] + w1 * r0[x1];
                float bot = w0 * r1[x0] + w1 * r1[x1];
                float v = h0 * top + h1 * bot;
                dst[ox] = v * mul;
            }
        }
}

void fc_ref_warp_bilinear_border(const float *x, const float *flow, float *y, int C, int H, int W)
{
    size_t plane = (size_t)H * W;
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            size_t at = (size_t)i * W + j;
            float sx = (float)j + flow[at], sy = (float)i + flow[plane + at];
            sx = sx < 0.0f ? 0.0f : (sx > (float)(W - 1) ? (float)(W - 1) : sx);
            sy = sy < 0.0f ? 0.0f : (sy > (float)(H - 1) ? (float)(H - 1) : sy);
            int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
            int x1 = x0 + 1 < W ? x0 + 1 : x0, y1 = y0 + 1 < H ? y0 + 1 : y0;
            float ax = sx - (float)x0, ay = sy - (float)y0;
            float bx = 1.0f - ax, by = 1.0f - ay;
            float nw = bx * by, ne = ax * by, sw = bx * ay, se = ax * ay;
            for (int c = 0; c < C; c++) {
                const float *s = x + (size_t)c * plane;
                float v = nw * s[(size_t)y0 * W + x0];
                v = v + ne * s[(size_t)y0 * W + x1];
                v = v + sw * s[(size_t)y1 * W + x0];
                v = v + se * s[(size_t)y1 * W + x1];
                y[(size_t)c * plane + at] = v;
            }
        }
}

void fc_ref_bias_leaky_chw(float *y, const float *bias, int C, int hw, int leaky_on)
{
    for (int c = 0; c < C; c++)
        for (int i = 0; i < hw; i++) {
            size_t at = (size_t)c * hw + i;
            float v = y[at] + (bias ? bias[c] : 0.0f);
            y[at] = leaky_on ? leaky(v) : v;
        }
}

void fc_ref_resconv_leaky(const float *conv, const float *x, const float *beta, float *y, int C,
                          int hw)
{
    for (int c = 0; c < C; c++)
        for (int i = 0; i < hw; i++) {
            size_t at = (size_t)c * hw + i;
            float pr = conv[at] * beta[c];
            y[at] = leaky(pr + x[at]);
        }
}

void fc_ref_col2im_4x4s2(const float *cols, const float *bias, float *y, int C, int H, int W)
{
    size_t np = (size_t)H * W;
    int oh = 2 * H, ow = 2 * W;
    for (int co = 0; co < C; co++)
        for (int oy = 0; oy < oh; oy++)
            for (int ox = 0; ox < ow; ox++) {
                float acc = 0.0f;
                for (int ky = (oy + 1) & 1; ky < 4; ky += 2) {
                    int iy = (oy + 1 - ky) / 2;
                    if (iy < 0 || iy >= H)
                        continue;
                    for (int kx = (ox + 1) & 1; kx < 4; kx += 2) {
                        int ix = (ox + 1 - kx) / 2;
                        if (ix < 0 || ix >= W)
                            continue;
                        acc =
                            acc + cols[((size_t)co * 16 + ky * 4 + kx) * np + (size_t)iy * W + ix];
                    }
                }
                y[((size_t)co * oh + oy) * ow + ox] = acc + (bias ? bias[co] : 0.0f);
            }
}

void fc_ref_pixel_shuffle2(const float *x, float *y, int C, int H, int W)
{
    for (int k = 0; k < C; k++)
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++) {
                const float *src = x + (size_t)(4 * k + 2 * a + b) * H * W;
                for (int i = 0; i < H; i++)
                    for (int j = 0; j < W; j++)
                        y[((size_t)k * 2 * H + 2 * i + a) * 2 * W + 2 * j + b] =
                            src[(size_t)i * W + j];
            }
}

void fc_ref_sigmoid_blend(const float *a, const float *b, const float *mask, float *out, int C,
                          int hw)
{
    for (int i = 0; i < hw; i++) {
        float s = fc_rife_sigmoid(mask[i]);
        float r = 1.0f - s;
        for (int c = 0; c < C; c++) {
            size_t at = (size_t)c * hw + i;
            float pa = a[at] * s, pb = b[at] * r;
            out[at] = pa + pb;
        }
    }
}

void fc_ref_rgb8_to_chw(const unsigned char *rgb, float *x, int hw)
{
    for (int c = 0; c < 3; c++)
        for (int p = 0; p < hw; p++)
            x[(size_t)c * hw + p] = (float)rgb[3 * (size_t)p + c] / 255.0f;
}

void fc_ref_chw_to_rgb8(const float *x, unsigned char *rgb, int hw)
{
    for (int p = 0; p < hw; p++)
        for (int c = 0; c < 3; c++) {
            float t = x[(size_t)c * hw + p] * 255.0f;
            float v = t + 0.5f;
            rgb[3 * (size_t)p + c] = v <= 0.0f ? 0 : v >= 255.0f ? 255 : (unsigned char)v;
        }
}
