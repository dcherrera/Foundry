/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_lstm.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  a whole LSTM sequence in one persistent launch, both directions at
 * once (vocoder_ops.cu)
 *
 * grid ndir (block d = direction d: 0 forward, 1 reverse; rev0 = 1, ndir 1: block 0 runs
 * reverse), block FC_VL_THREADS = 32 warps; dynamic shared memory 5 H floats (h, then the 4H
 * gate pre-activations). Layouts:
 * cuda_kernels/vocoder_shapes.h fc_lstm_shape; the input half of the gates (W_ih x + b_ih) comes
 * precomputed (a 1x1 conv over the whole sequence). Per step, in this order (the reference
 * cuda/fc_vocoder_ref_seq.c walks the same):
 *   warp w takes gate rows r = w, w + 32, ...; lane l sums w_hh[r][l + 32i] h[l + 32i]
 *   (i ascending, fma from 0); the lanes fold by __shfl_down_sync 16, 8, 4, 2, 1 into lane 0;
 *   pre = (dot + b_hh[r]) + gx[r][t];
 *   thread j < H: i, f, o = sigmoid, g = tanh of their rows; c = fma(f, c, i g);
 *   h = o tanh(c), written to y and to shared h for the next step.
 * W_hh streams from global memory every step (1 MB per direction at H 256). H % 32 == 0,
 * H <= 1024.
 */

#define FC_VL_THREADS 1024

__global__ void __launch_bounds__(FC_VL_THREADS)
fc_lstm_seq(const float *gx, const float *w_hh, const float *b_hh, float *y, int T, int H,
            long long gx_ds, long long gx_rs, long long gx_ts, long long y_rs, long long y_ts,
            int rev0)
{
    extern __shared__ float fc_vl_smem[];
    float *h = fc_vl_smem, *gates = fc_vl_smem + H;
    int d = blockIdx.x, G = 4 * H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float *w = w_hh + (size_t)d * G * H;
    const float *bh = b_hh ? b_hh + (size_t)d * G : NULL;
    const float *gxd = gx + d * gx_ds;
    float c = 0.0f;
    if (tid < H)
        h[tid] = 0.0f;
    __syncthreads();

    for (int step = 0; step < T; step++) {
#if FC_VOC_RED == 18
        int t = d == 0 ? step : T - 1 - step;   /* red: rev0 ignored */
#else
        int t = d == 0 && !rev0 ? step : T - 1 - step;
#endif
        for (int r = warp; r < G; r += FC_VL_THREADS / 32) {
            const float *wr = w + (size_t)r * H;
            float acc = 0.0f;
            for (int i = lane; i < H; i += 32)
                acc = __fmaf_rn(wr[i], h[i], acc);
            for (int off = 16; off > 0; off >>= 1)
                acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
            if (lane == 0) {
                float pre = bh ? __fadd_rn(acc, bh[r]) : acc;
                gates[r] = __fadd_rn(pre, gxd[r * gx_rs + t * gx_ts]);
            }
        }
        __syncthreads();
        if (tid < H) {
#if FC_VOC_RED == 7
            float ig = fc_vm_sigmoidf(gates[H + tid]), fg = fc_vm_sigmoidf(gates[tid]);   /* red: i / f swapped */
#else
            float ig = fc_vm_sigmoidf(gates[tid]), fg = fc_vm_sigmoidf(gates[H + tid]);
#endif
            float gg = fc_vm_tanhf(gates[2 * H + tid]), og = fc_vm_sigmoidf(gates[3 * H + tid]);
            c = __fmaf_rn(fg, c, __fmul_rn(ig, gg));
            float hv = __fmul_rn(og, fc_vm_tanhf(c));
            h[tid] = hv;
            y[(size_t)(d * H + tid) * y_rs + (size_t)t * y_ts] = hv;
        }
        __syncthreads();
    }
}
