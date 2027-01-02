/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file   matvec_q80_run.cuh
 * @brief  The Q8_0 run order: the block scale applied once per lane's 4-weight run.
 *
 * Included by matvec_kquants.cu (fc_q80_run_block: the fc_q80 bodies and row tiles) and
 * fused_layer.cu (the fc_fused_multi Q8_0 segments). No templates: fused_layer.cu is extern "C".
 *
 * The exact order (fc_q80_block) rounds t = d * q for every weight and keeps 4 chains a lane
 * (P_m = fma(t_m, x_m, P_m)). The run order is the expert kernels' (moe_expert_group.cu
 * fc_q80_sb_run): a = q0 * x0, then a = fma(q_m, x_m, a) for m = 1..3, then
 * P_j = fma(d, a, P_j), where j = the block's index mod 4 inside its G4 group. It saves the
 * 4 multiplies (and, with the I2F decode, the 4 subtracts) per lane per block. NOT bit-exact
 * with the exact order (the logits move at ~1e-5); it is the same bits in every run kernel per
 * output: the same a chain, the same slot, the same 4/2/1 tree (fc_q80_store_row). G4 layout
 * only (cols % 128 == 0): a run kernel on another layout runs the exact order.
 *
 * FC_Q80_RUN_I2F: 1 decodes each byte with one I2F.F32.S8, 0 with the byte-permute and
 * subtract (matvec_kquants.cu fc_q80_byte). Both are exact, so both give the same bits.
 * FC_Q80_RUN_RED (test-only): the a chain starts at byte 3, so the run tests must fail.
 *
 * @status Working.
 * @issues None
 * @todo   None
 */

#ifndef FC_MATVEC_Q80_RUN_CUH
#define FC_MATVEC_Q80_RUN_CUH

#ifndef FC_Q80_RUN_I2F
#define FC_Q80_RUN_I2F 1
#endif

/* Byte m of the raw block word as an exact float: bfe.s32 + cvt.rn.f32.s32 (one
 * I2F.F32.S8 with a byte selector on sm_37), or the byte under exponent 0x4B less
 * 2^23 + 128 (the word XOR 0x80808080). m is a literal at every call. */
#define FC_Q80_RUN_CVT(POS) "{ .reg .b32 r; bfe.s32 r, %1, " #POS ", 8; cvt.rn.f32.s32 %0, r; }"
__device__ __forceinline__ float fc_q80_run_byte(unsigned word, int m) {
    float f;
    if (!FC_Q80_RUN_I2F)
        return __fsub_rn(__uint_as_float(__byte_perm(word ^ 0x80808080u, 0x4B000000u,
                                                     0x7440 | m)),
                         8388736.0f);
    if (m == 0)
        asm(FC_Q80_RUN_CVT(0) : "=f"(f) : "r"(word));
    else if (m == 1)
        asm(FC_Q80_RUN_CVT(8) : "=f"(f) : "r"(word));
    else if (m == 2)
        asm(FC_Q80_RUN_CVT(16) : "=f"(f) : "r"(word));
    else
        asm(FC_Q80_RUN_CVT(24) : "=f"(f) : "r"(word));
    return f;
}

/* The lane's 4 bytes of a block decoded. */
struct fc_q80_run_q {
    float v[4];
};
__device__ __forceinline__ fc_q80_run_q fc_q80_run_decode(unsigned word) {
    fc_q80_run_q q;
    q.v[0] = fc_q80_run_byte(word, 0);
    q.v[1] = fc_q80_run_byte(word, 1);
    q.v[2] = fc_q80_run_byte(word, 2);
    q.v[3] = fc_q80_run_byte(word, 3);
    return q;
}

/* acc + d * (the 4 products q_m * x_m summed in order, the first a plain product). */
__device__ __forceinline__ float fc_q80_run_acc(const fc_q80_run_q &q, float4 xv, float d,
                                                float acc) {
#ifdef FC_Q80_RUN_RED
    float a = __fmul_rn(q.v[3], xv.w);
    a = __fmaf_rn(q.v[0], xv.x, a);
    a = __fmaf_rn(q.v[1], xv.y, a);
    a = __fmaf_rn(q.v[2], xv.z, a);
#else
    float a = __fmul_rn(q.v[0], xv.x);
    a = __fmaf_rn(q.v[1], xv.y, a);
    a = __fmaf_rn(q.v[2], xv.z, a);
    a = __fmaf_rn(q.v[3], xv.w, a);
#endif
    return __fmaf_rn(d, a, acc);
}

#endif /* FC_MATVEC_Q80_RUN_CUH */
