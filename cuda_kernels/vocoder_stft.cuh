/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_stft.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  direct-DFT STFT and iSTFT for the vocoders' small n_fft (16, 20)
 * (vocoder_ops.cu)
 *
 * Meaning: cuda_kernels/vocoder_shapes.h fc_stft_shape / fc_istft_shape. All math is double,
 * each output rounded once; twiddles are fc_vm_twiddle (exact at the quarter turns).
 *   fc_stft_small: one thread per (b, k, f): re = sum_n fma(w x, cos, re), im = sum_n
 *     fma(w x, -sin, im) (n ascending, w x exact in double; im stays 0 for bins 0 and
 *     n_fft/2), from the reflect-padded input; then magnitude sqrt(fma(re, re, im im)) and
 *     phase fc_vm_atan2(im, re), or re and im.
 *   fc_istft_frames: one thread per (b, f): mag = min(exp(x), mag_max), phase =
 *     sin(x'), re / im = mag cos / sin(phase); each frame sample n is
 *     ((re_0 +- re_{N/2}) then fma(2 re_k, cos, .), fma(-2 im_k, sin, .) for k = 1 ..
 *     N/2 - 1) / N * w[n], into scratch [B][F][n_fft] doubles.
 *   fc_istft_ola: one thread per output sample: the frames that cover it in ascending f,
 *     num += frame sample, env = fma(w, w, env); out = float(num / env) (0 where env <=
 *     1e-11), clamped when out_clamp > 0.
 * n_fft even, <= FC_VS_MAX_FFT.
 */

#define FC_VS_THREADS 128
#define FC_VS_MAX_FFT 64

__global__ void fc_stft_small(const float *x, const float *window, float *out, int B, int L,
                              int n_fft, int hop, int out_mode)
{
    int nb = n_fft / 2 + 1, F = L / hop + 1, pad = n_fft / 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * nb * F)
        return;
    int f = (int)(idx % (size_t)F), k = (int)((idx / (size_t)F) % (size_t)nb);
    int b = (int)(idx / ((size_t)F * nb));
    const float *xb = x + (size_t)b * L;
    double re = 0.0, im = 0.0;
    for (int n = 0; n < n_fft; n++) {
        int q = f * hop + n - pad;
        q = q < 0 ? -q : q >= L ? 2 * (L - 1) - q : q;
        double wx = __dmul_rn((double)window[n], (double)xb[q]);
        double c, s;
        fc_vm_twiddle(k * n, n_fft, &c, &s);
        re = __fma_rn(wx, c, re);
        if (k != 0 && 2 * k != n_fft)
            im = __fma_rn(wx, -s, im);
    }
    float a, bv;
    if (out_mode == FC_STFT_MAG_PHASE) {
        a = (float)__dsqrt_rn(__fma_rn(re, re, __dmul_rn(im, im)));
#if FC_VOC_RED == 9
        bv = atan2f((float)im, (float)re);   /* red: the CUDA math library's atan2f */
#else
        bv = (float)fc_vm_atan2(im, re);
#endif
    } else {
        a = (float)re;
        bv = (float)im;
    }
    float *ob = out + (size_t)b * 2 * nb * F;
    ob[(size_t)k * F + f] = a;
    ob[(size_t)(nb + k) * F + f] = bv;
}

__global__ void fc_istft_frames(const float *x, const float *window, double *frames, int B,
                                int F, int n_fft, float mag_max)
{
    int nb = n_fft / 2 + 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * F)
        return;
    int f = (int)(idx % (size_t)F), b = (int)(idx / (size_t)F);
    const float *xb = x + (size_t)b * 2 * nb * F;
    double re[FC_VS_MAX_FFT / 2 + 1], im[FC_VS_MAX_FFT / 2 + 1];
    for (int k = 0; k < nb; k++) {
        double m = fc_em_exp((double)xb[(size_t)k * F + f]);
        if (m > (double)mag_max)
            m = (double)mag_max;
        double sp, cp;
        fc_vm_sincos(fc_vm_sin((double)xb[(size_t)(nb + k) * F + f]), &sp, &cp);
        re[k] = __dmul_rn(m, cp);
        im[k] = __dmul_rn(m, sp);
    }
    double *yw = frames + idx * n_fft;
    for (int n = 0; n < n_fft; n++) {
        double acc = __dadd_rn(re[0], (n & 1) ? -re[nb - 1] : re[nb - 1]);
        for (int k = 1; k < nb - 1; k++) {
            double c, s;
            fc_vm_twiddle(k * n, n_fft, &c, &s);
            acc = __fma_rn(__dmul_rn(2.0, re[k]), c, acc);
            acc = __fma_rn(__dmul_rn(-2.0, im[k]), s, acc);
        }
        yw[n] = __dmul_rn(__ddiv_rn(acc, (double)n_fft), (double)window[n]);
    }
}

__global__ void fc_istft_ola(const double *frames, const float *window, float *out, int B,
                             int F, int n_fft, int hop, float out_clamp)
{
    int L = hop * (F - 1), pad = n_fft / 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * L)
        return;
    int t = (int)(idx % (size_t)L), b = (int)(idx / (size_t)L);
    int p = t + pad;
    int f_hi = p / hop < F - 1 ? p / hop : F - 1;
    int f_lo = p - n_fft + 1 <= 0 ? 0 : (p - n_fft + 1 + hop - 1) / hop;
#if FC_VOC_RED == 10
    f_hi--;   /* red: the last covering frame left out */
#endif
    const double *fb = frames + (size_t)b * F * n_fft;
    double num = 0.0, env = 0.0;
    for (int f = f_lo; f <= f_hi; f++) {
        int n = p - f * hop;
        num = __dadd_rn(num, fb[(size_t)f * n_fft + n]);
        env = __fma_rn((double)window[n], (double)window[n], env);
    }
    float o = env > 1e-11 ? (float)__ddiv_rn(num, env) : 0.0f;
    if (out_clamp > 0.0f)
        o = o > out_clamp ? out_clamp : o < -out_clamp ? -out_clamp : o;
    out[idx] = o;
}
