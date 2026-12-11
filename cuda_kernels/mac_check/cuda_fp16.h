/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* Stand-in for the SDK's cuda_fp16.h in check.sh (declarations only). */
#pragma once
struct __half { unsigned short x; };
__device__ __half __float2half_rn(float);
__device__ float __half2float(__half);
__device__ __half __ushort_as_half(unsigned short);
__device__ unsigned short __half_as_ushort(__half);
__device__ __half __float2half(float);
__device__ __half __float2half_rz(float);
