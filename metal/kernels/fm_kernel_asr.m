/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file fm_kernel_asr.m
 * @brief Host dispatch and MSL source for the audio-encoder family. The MSL
 *   uses fm_gelu_erf_f from the bf16 fragment, which the registry places first.
 *
 * @status Done.
 * @issues None
 * @todo None
 */

#include "metal/kernels/fm_kernel_asr.h"

#include <string.h>

#include "metal/fm_metal_internal.h"
#include "metal/kernels/fm_kernel_registry.h"

#define FM_ASR_LN_THREADS   256   /* one threadgroup per row */
#define FM_ASR_ATTN_THREADS 256   /* 8 SIMD groups, one (token, head) each */

static int live(fm_bufref r)
{
    return r.buffer != NULL;
}

static uint32_t float_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

int fm_layer_norm_bias(fm_bufref x, fm_bufref g, fm_bufref b, fm_bufref y, int rows, int d, float eps)
{
    if (!fm_metal_is_initialized() || !live(x) || !live(g) || !live(b) || !live(y) || rows <= 0 || d <= 0)
        return -1;
    fm_bufref refs[] = { x, g, b, y };
    uint32_t consts[] = { (uint32_t)d, float_bits(eps) };
    fm_dispatch_threadgroups_refs(@"asr_layer_norm_bias", NULL, refs, 4, consts, 2, rows, FM_ASR_LN_THREADS);
    return 0;
}

int fm_gelu_erf(fm_bufref x, size_t n)
{
    if (!fm_metal_is_initialized() || !live(x) || n == 0 || n > 0x7fffffffu)
        return -1;
    uint32_t consts[] = { (uint32_t)n };
    fm_dispatch_1d_refs(@"asr_gelu_erf", NULL, &x, 1, consts, 1, (int)n);
    return 0;
}

int fm_im2col_3x3s2(fm_bufref in, fm_bufref out, int n, int h, int w, int c, int order)
{
    if (!fm_metal_is_initialized() || !live(in) || !live(out) || n <= 0 || h <= 0 || w <= 0 || c <= 0 ||
        (order != FM_IM2COL_ROWS_YX && order != FM_IM2COL_ROWS_XY))
        return -1;
    long total = (long)n * ((h + 1) / 2) * ((w + 1) / 2) * c * 9;
    if (total > 0x7fffffffL)
        return -1;
    fm_bufref refs[] = { in, out };
    uint32_t consts[] = { (uint32_t)n, (uint32_t)h, (uint32_t)w, (uint32_t)c, (uint32_t)order };
    fm_dispatch_1d_refs(@"asr_im2col_3x3s2", NULL, refs, 2, consts, 5, (int)total);
    return 0;
}

int fm_attn_window_bidir(fm_bufref q, fm_bufref k, fm_bufref v, fm_bufref out, fm_bufref win, int n_tok, int n_head,
                         int head_dim, int n_win)
{
    if (!fm_metal_is_initialized() || !live(q) || !live(k) || !live(v) || !live(out) || !live(win) || n_tok <= 0 ||
        n_head <= 0 || n_win <= 0 || head_dim <= 0 || head_dim % 32 != 0 || head_dim > FM_ASR_ATTN_MAX_HEAD_DIM)
        return -1;
    /* The window list is read on the host here (shared memory) to check it: the kernel trusts it. */
    const int32_t *wl = (const int32_t *)((const char *)fm_buffer_data(win.buffer) + win.offset);
    if (wl[0] != 0 || wl[n_win] != n_tok)
        return -1;
    for (int i = 0; i < n_win; i++)
        if (wl[i + 1] <= wl[i] || wl[i + 1] - wl[i] > FM_ASR_ATTN_MAX_WINDOW)
            return -1;
    fm_bufref refs[] = { q, k, v, out, win };
    uint32_t consts[] = { (uint32_t)n_tok, (uint32_t)n_head, (uint32_t)head_dim, (uint32_t)n_win };
    long pairs = (long)n_tok * n_head;
    fm_dispatch_threadgroups_refs(@"asr_attn_window_bidir", NULL, refs, 5, consts, 4, (int)((pairs + 7) / 8),
                                  FM_ASR_ATTN_THREADS);
    return 0;
}

int fm_add_rows_indexed(fm_bufref x, fm_bufref table, fm_bufref idx, int rows, int d)
{
    if (!fm_metal_is_initialized() || !live(x) || !live(table) || !live(idx) || rows <= 0 || d <= 0 ||
        (long)rows * d > 0x7fffffffL)
        return -1;
    fm_bufref refs[] = { x, table, idx };
    uint32_t consts[] = { (uint32_t)rows, (uint32_t)d };
    fm_dispatch_1d_refs(@"asr_add_rows_indexed", NULL, refs, 3, consts, 2, rows * d);
    return 0;
}

int fm_swiglu(fm_bufref g, fm_bufref u, fm_bufref out, size_t n)
{
    if (!fm_metal_is_initialized() || !live(g) || !live(u) || !live(out) || n == 0 || n > 0x7fffffffu)
        return -1;
    fm_bufref refs[] = { g, u, out };
    uint32_t consts[] = { (uint32_t)n };
    fm_dispatch_1d_refs(@"asr_swiglu", NULL, refs, 3, consts, 1, (int)n);
    return 0;
}

NSString *fm_kernel_msl_asr(void)
{
    return @
    "/* ============================================================\n"
    " * Audio-encoder family (LayerNorm, GELU, im2col, windowed attention,\n"
    " * indexed row add) + SwiGLU\n"
    " * ============================================================ */\n"
    "\n"
    "/* Sum of v over a 256-thread group (8 SIMD groups). */\n"
    "static inline float asr_group_sum(float v, threadgroup float* part, uint sg, uint lane) {\n"
    "    v = simd_sum(v);\n"
    "    if (lane == 0) part[sg] = v;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float t = lane < 8u ? part[lane] : 0.0f;\n"
    "    t = simd_sum(t);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return t;\n"
    "}\n"
    "\n"
    "kernel void asr_layer_norm_bias(\n"
    "    device const float* x [[buffer(0)]],\n"
    "    device const float* g [[buffer(1)]],\n"
    "    device const float* b [[buffer(2)]],\n"
    "    device float*       y [[buffer(3)]],\n"
    "    constant uint& d        [[buffer(4)]],\n"
    "    constant uint& eps_bits [[buffer(5)]],\n"
    "    uint row  [[threadgroup_position_in_grid]],\n"
    "    uint tid  [[thread_index_in_threadgroup]],\n"
    "    uint sg   [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]\n"
    ") {\n"
    "    threadgroup float part[8];\n"
    "    device const float* xr = x + (ulong)row * d;\n"
    "    device float* yr = y + (ulong)row * d;\n"
    "    float s = 0.0f;\n"
    "    for (uint i = tid; i < d; i += 256u) s += xr[i];\n"
    "    float mean = asr_group_sum(s, part, sg, lane) / float(d);\n"
    "    float q = 0.0f;\n"
    "    for (uint i = tid; i < d; i += 256u) { float c = xr[i] - mean; q += c * c; }\n"
    "    float var = asr_group_sum(q, part, sg, lane) / float(d);\n"
    "    float inv = 1.0f / precise::sqrt(var + as_type<float>(eps_bits));\n"
    "    for (uint i = tid; i < d; i += 256u) yr[i] = (xr[i] - mean) * inv * g[i] + b[i];\n"
    "}\n"
    "\n"
    "kernel void asr_gelu_erf(\n"
    "    device float* x   [[buffer(0)]],\n"
    "    constant uint& n  [[buffer(1)]],\n"
    "    uint i [[thread_position_in_grid]]\n"
    ") {\n"
    "    if (i < n) x[i] = fm_gelu_erf_f(x[i]);\n"
    "}\n"
    "\n"
    "/* One thread per output element: out[row][col], col = ic * 9 + ky * 3 + kx. */\n"
    "kernel void asr_im2col_3x3s2(\n"
    "    device const float* in  [[buffer(0)]],\n"
    "    device float*       out [[buffer(1)]],\n"
    "    constant uint& n     [[buffer(2)]],\n"
    "    constant uint& h     [[buffer(3)]],\n"
    "    constant uint& w     [[buffer(4)]],\n"
    "    constant uint& c     [[buffer(5)]],\n"
    "    constant uint& order [[buffer(6)]],\n"
    "    uint gid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint ho = (h + 1u) / 2u, wo = (w + 1u) / 2u, k = c * 9u;\n"
    "    if (gid >= n * ho * wo * k) return;\n"
    "    uint row = gid / k, col = gid % k;\n"
    "    uint ic = col / 9u, kyx = col % 9u, ky = kyx / 3u, kx = kyx % 3u;\n"
    "    uint s = row / (ho * wo), p = row % (ho * wo), oy, ox;\n"
    "    if (order == 0u) { oy = p / wo; ox = p % wo; } else { ox = p / ho; oy = p % ho; }\n"
    "    int iy = int(2u * oy + ky) - 1, ix = int(2u * ox + kx) - 1;\n"
    "    float v = 0.0f;\n"
    "    if (iy >= 0 && iy < int(h) && ix >= 0 && ix < int(w))\n"
    "        v = in[(((ulong)s * h + uint(iy)) * w + uint(ix)) * c + ic];\n"
    "    out[gid] = v;\n"
    "}\n"
    "\n"
    "/* One SIMD group per (token, head): lanes score the window's keys\n"
    " * (lane, lane + 32, ...), the softmax weights go to threadgroup memory,\n"
    " * then each lane sums head_dim / 32 output dims over the window. */\n"
    "kernel void asr_attn_window_bidir(\n"
    "    device const float* q   [[buffer(0)]],\n"
    "    device const float* k   [[buffer(1)]],\n"
    "    device const float* v   [[buffer(2)]],\n"
    "    device float*       out [[buffer(3)]],\n"
    "    device const int*   win [[buffer(4)]],\n"
    "    constant uint& n_tok    [[buffer(5)]],\n"
    "    constant uint& n_head   [[buffer(6)]],\n"
    "    constant uint& head_dim [[buffer(7)]],\n"
    "    constant uint& n_win    [[buffer(8)]],\n"
    "    uint tg   [[threadgroup_position_in_grid]],\n"
    "    uint sg   [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]\n"
    ") {\n"
    "    threadgroup float pw[8][128];\n"
    "    uint pair = tg * 8u + sg;\n"
    "    if (pair >= n_tok * n_head) return;\n"
    "    uint t = pair / n_head, hh = pair % n_head;\n"
    "    uint lo = 0u, hi = n_win;   /* the window holding t: win[j] <= t < win[j + 1] */\n"
    "    while (hi - lo > 1u) { uint mid = (lo + hi) / 2u; if (uint(win[mid]) <= t) lo = mid; else hi = mid; }\n"
    "    uint s0 = uint(win[lo]), len = uint(win[lo + 1u]) - s0;\n"
    "    uint dm = n_head * head_dim;\n"
    "    device const float* qt = q + (ulong)t * dm + hh * head_dim;\n"
    "    float scale = 1.0f / precise::sqrt(float(head_dim));\n"
    "    float mx = -1e30f;\n"
    "    for (uint j = lane; j < len; j += 32u) {\n"
    "        device const float* ks = k + (ulong)(s0 + j) * dm + hh * head_dim;\n"
    "        float dot = 0.0f;\n"
    "        for (uint i = 0; i < head_dim; i++) dot += qt[i] * ks[i];\n"
    "        pw[sg][j] = dot * scale;\n"
    "        mx = max(mx, pw[sg][j]);\n"
    "    }\n"
    "    mx = simd_max(mx);\n"
    "    float sum = 0.0f;\n"
    "    for (uint j = lane; j < len; j += 32u) { float e = precise::exp(pw[sg][j] - mx); pw[sg][j] = e; sum += e; }\n"
    "    sum = simd_sum(sum);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float inv = 1.0f / sum;\n"
    "    device float* ot = out + (ulong)t * dm + hh * head_dim;\n"
    "    for (uint i = lane; i < head_dim; i += 32u) {\n"
    "        float o = 0.0f;\n"
    "        for (uint j = 0; j < len; j++) o += pw[sg][j] * v[(ulong)(s0 + j) * dm + hh * head_dim + i];\n"
    "        ot[i] = o * inv;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void asr_add_rows_indexed(\n"
    "    device float*       x     [[buffer(0)]],\n"
    "    device const float* table [[buffer(1)]],\n"
    "    device const int*   idx   [[buffer(2)]],\n"
    "    constant uint& rows [[buffer(3)]],\n"
    "    constant uint& d    [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]\n"
    ") {\n"
    "    if (gid >= rows * d) return;\n"
    "    uint t = gid / d, c = gid % d;\n"
    "    x[gid] += table[(ulong)uint(idx[t]) * d + c];\n"
    "}\n"
    "\n"
    "kernel void asr_swiglu(\n"
    "    device const float* g   [[buffer(0)]],\n"
    "    device const float* u   [[buffer(1)]],\n"
    "    device float*       out [[buffer(2)]],\n"
    "    constant uint& n [[buffer(3)]],\n"
    "    uint i [[thread_position_in_grid]]\n"
    ") {\n"
    "    if (i < n) { float a = g[i]; out[i] = a / (1.0f + precise::exp(-a)) * u[i]; }\n"
    "}\n"
    "\n"
    ;
}
