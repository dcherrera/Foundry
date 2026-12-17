/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   megak_body.cuh
 * @brief  Kernel bodies callable from a launched kernel or from the decode megakernel.
 * @status None
 * @issues None
 * @todo   None
 *
 * A kernel that the megakernel (megak_interp.cu) can run is split into a __device__ body
 * and a thin __global__ wrapper. The body takes its block coordinates as an fc_vb instead
 * of reading blockIdx / gridDim / blockDim, so the megakernel can run any of its virtual
 * blocks on any physical block. The wrapper passes the hardware values (fc_vb_hw), so the
 * launched kernel computes the same thing in the same order as before the split.
 *
 * megak_interp.cu defines FC_MK_BODIES_ONLY before it includes a kernel file: the file's
 * __global__ entries are left out (the megakernel module carries bodies only), and
 * fc_ld_act reads activations with plain loads. A persistent kernel must not read data an
 * earlier op of the same launch wrote through the read-only cache (__ldg / ld.global.nc):
 * that cache is not coherent with global stores inside one launch. A launched kernel only
 * reads what earlier launches wrote, so it keeps __ldg. Weights stay __ldg in both.
 */
#ifndef FC_MEGAK_BODY_CUH
#define FC_MEGAK_BODY_CUH

/* A block's coordinates and the op's grid and block size. */
struct fc_vb {
    unsigned x, y, z;
    unsigned gx, gy, gz;
    unsigned bd;   /* threads per block the op was launched with (blockDim.x) */
};

__device__ __forceinline__ fc_vb fc_vb_hw() {
    fc_vb v;
    v.x = blockIdx.x;
    v.y = blockIdx.y;
    v.z = blockIdx.z;
    v.gx = gridDim.x;
    v.gy = gridDim.y;
    v.gz = gridDim.z;
    v.bd = blockDim.x;
    return v;
}

/* An activation read: __ldg launched; a plain (L2-coherent) load inside the megakernel.
 * FC_MK_ACT_LDG forces __ldg in the megakernel too (the stale-read red only). */
#if defined(FC_MK_BODIES_ONLY) && !defined(FC_MK_ACT_LDG)
#define fc_ld_act(p) (*(p))
#else
#define fc_ld_act(p) __ldg(p)
#endif

#endif /* FC_MEGAK_BODY_CUH */
