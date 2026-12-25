/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   dit_audio_f16.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  f16 weights -> f32 scratch for the SGEMM path (dit_audio.cu)
 *
 * dst[i] = (float)src[i], n values, by cvt.f32.f16 (exact: every finite binary16 value,
 * subnormals included, and both infinities are binary32 values; a NaN stays a NaN, its payload
 * as the hardware gives it). A layer's f16 weight is widened
 * into a f32 scratch, then multiplied with cuBLAS SGEMM. grid ceil(n / FC_DA_THREADS / 4),
 * block FC_DA_THREADS; each thread converts 4 consecutive values.
 */

__global__ void fc_f16_to_f32(const unsigned short *src, float *dst, size_t n)
{
    size_t base = ((size_t)blockIdx.x * FC_DA_THREADS + threadIdx.x) * 4;
    for (int j = 0; j < 4; j++) {
        size_t i = base + j;
        if (i >= n)
            return;
        unsigned short h = src[i];
        float f;
        asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
#if FC_DA_RED == 5
        if ((h & 0x7C00u) == 0)   /* red: subnormals flushed to (signed) zero */
            f = (h & 0x8000u) ? -0.0f : 0.0f;
#endif
        dst[i] = f;
    }
}
