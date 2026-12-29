/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file fm_kernel_bf16.m
 * @brief Host dispatch and MSL source for the BF16-weight matvec and GEMM.
 *
 * @status Done.
 * @issues None
 * @todo None
 */

#include "metal/kernels/fm_kernel_bf16.h"

#include <math.h>

#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "metal/fm_metal_internal.h"
#include "metal/kernels/fm_kernel_registry.h"

#define FM_BF16_MV_THREADS   256   /* 8 SIMD groups, 4 rows each */

/* The erf both kernels and fm_kernel_asr's GELU use (Numerical Recipes erfc, fractional error < 1.2e-7),
 * written once for the C side; the MSL copy below is the same expression. */
static float bf16_erf(float x)
{
    float z = fabsf(x), t = 1.0f / (1.0f + 0.5f * z);
    float r = t * expf(-z * z - 1.26551223f +
                       t * (1.00002368f +
                            t * (0.37409196f +
                                 t * (0.09678418f +
                                      t * (-0.18628806f +
                                           t * (0.27886807f +
                                                t * (-1.13520398f +
                                                     t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - r : r - 1.0f;
}

float fm_bf16_gelu_ref(float v)
{
    return 0.5f * v * (1.0f + bf16_erf(v * 0.70710678118654752f));
}

/* A bias slot is always bound (Metal validation wants every declared buffer); without FM_BF16_BIAS the kernel never
 * reads it, so any live buffer stands in. */
static fm_bufref bias_or(fm_bufref bias, fm_bufref stand_in, unsigned flags)
{
    return (flags & FM_BF16_BIAS) && bias.buffer ? bias : stand_in;
}

void fm_matvec_bf16(fm_bufref w, fm_bufref x, fm_bufref bias, fm_bufref out,
                    int rows, int cols, unsigned flags)
{
    if (!fm_metal_is_initialized() || !w.buffer || !x.buffer || !out.buffer) return;
    if (rows <= 0 || cols <= 0 || (cols % 8) != 0) return;
    if ((flags & FM_BF16_BIAS) && !bias.buffer) return;
    fm_bufref refs[] = { w, x, bias_or(bias, x, flags), out };
    uint32_t consts[] = { (uint32_t)rows, (uint32_t)cols, (uint32_t)flags };
    int groups = (rows + FM_BF16_MV_ROWS_PER_GROUP - 1) / FM_BF16_MV_ROWS_PER_GROUP;
    fm_dispatch_threadgroups_refs(@"matvec_bf16", NULL, refs, 4, consts, 3, groups, FM_BF16_MV_THREADS);
}

/* The widened right operand, grown on demand and kept (hazard tracking orders its reuse across the GEMMs of one
 * command buffer). */
static fm_buffer *g_wide;

void fm_gemm_bf16(fm_bufref x, fm_bufref w, fm_bufref bias, fm_bufref y,
                  int m, int n, int k, unsigned flags)
{
    if (!fm_metal_is_initialized() || !x.buffer || !w.buffer || !y.buffer) return;
    if (m <= 0 || n <= 0 || k <= 0) return;
    if ((flags & FM_BF16_BIAS) && !bias.buffer) return;
    if ((flags & FM_BF16_ACCUMULATE) && (flags & FM_BF16_GELU)) return;   /* GELU would see the sum */
    long count = (long)n * k, out = (long)m * n;
    if (count > 0x7fffffffL || out > 0x7fffffffL) return;
    size_t need = (size_t)count * sizeof(float);
    if (!g_wide || fm_buffer_size(g_wide) < need) {
        fm_buffer_free(g_wide);
        if (!(g_wide = fm_buffer_alloc(need))) return;
    }
    fm_bufref wide = fm_bufref_at(g_wide, 0);
    fm_bufref wrefs[] = { w, wide };
    uint32_t wc[] = { (uint32_t)count };
    fm_dispatch_1d_refs(@"bf16_widen", NULL, wrefs, 2, wc, 1, (int)count);

    MPSMatrixDescriptor *dx = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:k rowBytes:(NSUInteger)k * 4
                                                                    dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dw = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:k rowBytes:(NSUInteger)k * 4
                                                                    dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dy = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n rowBytes:(NSUInteger)n * 4
                                                                    dataType:MPSDataTypeFloat32];
    MPSMatrix *mx = [[MPSMatrix alloc] initWithBuffer:x.buffer->mtl offset:x.offset descriptor:dx];
    MPSMatrix *mw = [[MPSMatrix alloc] initWithBuffer:g_wide->mtl offset:0 descriptor:dw];
    MPSMatrix *my = [[MPSMatrix alloc] initWithBuffer:y.buffer->mtl offset:y.offset descriptor:dy];
    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:fm_metal_device() transposeLeft:NO transposeRight:YES resultRows:m resultColumns:n
       interiorColumns:k alpha:1.0 beta:(flags & FM_BF16_ACCUMULATE) ? 1.0 : 0.0];
    [mm encodeToCommandBuffer:fm_get_command_buffer() leftMatrix:mx rightMatrix:mw resultMatrix:my];
    fm_submit_if_not_batching();

    if (flags & (FM_BF16_BIAS | FM_BF16_GELU)) {
        fm_bufref erefs[] = { y, bias_or(bias, y, flags) };
        uint32_t ec[] = { (uint32_t)out, (uint32_t)n, flags & (FM_BF16_BIAS | FM_BF16_GELU) };
        fm_dispatch_1d_refs(@"bf16_gemm_epilogue", NULL, erefs, 2, ec, 3, (int)out);
    }
}

NSString *fm_kernel_msl_bf16(void)
{
    return @
    "/* ============================================================\n"
    " * BF16-weight matvec and GEMM (f32 activations, f32 accumulate)\n"
    " * ============================================================ */\n"
    "\n"
    "/* Numerical Recipes erfc (fractional error < 1.2e-7); the C side is\n"
    " * fm_kernel_bf16.m's bf16_erf, the same expression. */\n"
    "static inline float fm_erf(float x) {\n"
    "    float z = fabs(x), t = 1.0f / (1.0f + 0.5f * z);\n"
    "    float r = t * precise::exp(-z * z - 1.26551223f +\n"
    "        t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +\n"
    "        t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f +\n"
    "        t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));\n"
    "    return x >= 0.0f ? 1.0f - r : r - 1.0f;\n"
    "}\n"
    "\n"
    "static inline float fm_gelu_erf_f(float v) {\n"
    "    return 0.5f * v * (1.0f + fm_erf(v * 0.70710678118654752f));\n"
    "}\n"
    "\n"
    "static inline float fm_bf16_epilogue(float v, uint flags, device const float* bias,\n"
    "                                     uint o, device const float* prev) {\n"
    "    if (flags & 1u) v += bias[o];\n"
    "    if (flags & 2u) v = fm_gelu_erf_f(v);\n"
    "    if (flags & 4u) v += *prev;\n"
    "    return v;\n"
    "}\n"
    "\n"
    "/* Two bfloat16 packed in a uint (little endian: element c in the low\n"
    " * half) widened exactly to float32. */\n"
    "static inline float2 fm_bf16x2(uint q) {\n"
    "    return float2(as_type<float>(q << 16), as_type<float>(q & 0xffff0000u));\n"
    "}\n"
    "\n"
    "/* out[r] = W[r] . x. Threadgroup = 8 SIMD groups x 4 rows; a lane reads\n"
    " * 8 weights (16 bytes) per row per step, so a step covers 256 columns\n"
    " * and the 32 lanes read each row contiguously. */\n"
    "kernel void matvec_bf16(\n"
    "    device const uint*  W     [[buffer(0)]],\n"
    "    device const float* x     [[buffer(1)]],\n"
    "    device const float* bias  [[buffer(2)]],\n"
    "    device float*       out   [[buffer(3)]],\n"
    "    constant uint& rows       [[buffer(4)]],\n"
    "    constant uint& cols       [[buffer(5)]],\n"
    "    constant uint& flags      [[buffer(6)]],\n"
    "    uint tg   [[threadgroup_position_in_grid]],\n"
    "    uint sg   [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]\n"
    ") {\n"
    "    uint r0 = tg * 32u + sg * 4u;\n"
    "    if (r0 >= rows) return;\n"
    "    uint nr = min(4u, rows - r0);\n"
    "    uint half_cols = cols / 2u;   /* uints per row */\n"
    "    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };\n"
    "    for (uint c = lane * 8u; c < cols; c += 256u) {\n"
    "        float4 xa = *(device const float4*)(x + c);\n"
    "        float4 xb = *(device const float4*)(x + c + 4u);\n"
    "        for (uint i = 0; i < 4u; i++) {\n"
    "            if (i < nr) {\n"
    "                uint4 q = *(device const uint4*)(W + (ulong)(r0 + i) * half_cols + c / 2u);\n"
    "                float2 w0 = fm_bf16x2(q.x), w1 = fm_bf16x2(q.y);\n"
    "                float2 w2 = fm_bf16x2(q.z), w3 = fm_bf16x2(q.w);\n"
    "                acc[i] += dot(float4(w0, w1), xa) + dot(float4(w2, w3), xb);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint i = 0; i < 4u; i++) {\n"
    "        float s = simd_sum(acc[i]);\n"
    "        if (lane == 0 && i < nr) {\n"
    "            uint o = r0 + i;\n"
    "            out[o] = fm_bf16_epilogue(s, flags, bias, o, out + o);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "/* W [count] bfloat16 -> f32, exactly (the GEMM's right operand). */\n"
    "kernel void bf16_widen(\n"
    "    device const ushort* W   [[buffer(0)]],\n"
    "    device float*        out [[buffer(1)]],\n"
    "    constant uint& count     [[buffer(2)]],\n"
    "    uint i [[thread_position_in_grid]]\n"
    ") {\n"
    "    if (i < count) out[i] = as_type<float>((uint)W[i] << 16);\n"
    "}\n"
    "\n"
    "/* Y[r][o] = epilogue(Y[r][o]) for bias / GELU after the GEMM (the\n"
    " * accumulate, when asked, is already in Y: MPS ran with beta = 1). */\n"
    "kernel void bf16_gemm_epilogue(\n"
    "    device float*       Y    [[buffer(0)]],\n"
    "    device const float* bias [[buffer(1)]],\n"
    "    constant uint& count     [[buffer(2)]],\n"
    "    constant uint& n         [[buffer(3)]],\n"
    "    constant uint& flags     [[buffer(4)]],\n"
    "    uint i [[thread_position_in_grid]]\n"
    ") {\n"
    "    if (i >= count) return;\n"
    "    float v = Y[i];\n"
    "    if (flags & 1u) v += bias[i % n];\n"
    "    if (flags & 2u) v = fm_gelu_erf_f(v);\n"
    "    Y[i] = v;\n"
    "}\n"
    "\n"
    ;
}
