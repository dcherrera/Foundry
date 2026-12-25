/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_sinegen.cuh
 * @status complete
 * @issues None
 * @todo   None
 * @brief  harmonic source of an NSF vocoder: SineGen + the linear merge and
 * tanh of SourceModuleHnNSF (vocoder_ops.cu)
 *
 * Meaning: cuda_kernels/vocoder_shapes.h fc_sinegen_params. Two launches:
 *   fc_sinegen_scan (1 block of 32): FC_SINEGEN_KOKORO: thread h < n_harm sums
 *     frac((h+1) f0[i] / sr) over frames in double, cum[h][i] inclusive;
 *     FC_SINEGEN_HIFT: thread 0 writes inc[i] = round(f0[i] / sr * 2^40) and base[i] = the
 *     sum of up * inc over the frames before i (uint64, wraps mod 2^64, which keeps the
 *     low 40 bits exact). scratch: cum (n_harm * L_f doubles) or inc then base.
 *   fc_sinegen_apply (one thread per sample j): the phase in turns (Kokoro: up * linear
 *     interpolation of cum at (j + 0.5)/up - 0.5; HiFT: frac((h+1) (base + (j - i up + 1)
 *     inc) / 2^40), exact), + phase0[h]; s = float(sin 2 pi turns) * sine_amp; v = s uv +
 *     namp n; acc = fma(merge_w[h], v, acc) over h ascending; out = tanh(acc + merge_b).
 */

#define FC_SG_THREADS 256
#define FC_SG_FRAC_BITS 40
#define FC_SG_ONE 1099511627776.0   /* 2^FC_SG_FRAC_BITS */

__global__ void fc_sinegen_scan(const float *f0, void *scratch, int L_f, int up, int n_harm,
                                int mode, float sr)
{
    int h = threadIdx.x;
    if (mode == FC_SINEGEN_HIFT) {
        if (h != 0)
            return;
        unsigned long long *inc = (unsigned long long *)scratch, *base = inc + L_f;
        unsigned long long acc = 0;
        for (int i = 0; i < L_f; i++) {
            double v = __ddiv_rn((double)f0[i], (double)sr);
            unsigned long long q = v > 0.0 ? (unsigned long long)floor(
                                                 __dadd_rn(__dmul_rn(v, FC_SG_ONE), 0.5))
                                           : 0ull;
            inc[i] = q;
            base[i] = acc;
            acc += (unsigned long long)up * q;
        }
        return;
    }
    if (h >= n_harm)
        return;
    double *cum = (double *)scratch + (size_t)h * L_f;
    double acc = 0.0;
    for (int i = 0; i < L_f; i++) {
        double v = __ddiv_rn(__dmul_rn((double)f0[i], (double)(h + 1)), (double)sr);
        acc = __dadd_rn(acc, __dsub_rn(v, floor(v)));
        cum[i] = acc;
    }
}

/* Phase of harmonic h at sample j in turns. */
static __device__ double fc_sg_phase(const void *scratch, int h, long long j, int L_f, int up,
                                     int mode)
{
    int i = (int)(j / up);
    if (mode == FC_SINEGEN_HIFT) {
        const unsigned long long *inc = (const unsigned long long *)scratch, *base = inc + L_f;
#if FC_VOC_RED == 8
        unsigned long long sum = base[i] + (unsigned long long)(j - (long long)i * up) * inc[i];   /* red: exclusive */
#else
        unsigned long long sum = base[i] + (unsigned long long)(j - (long long)i * up + 1) * inc[i];
#endif
        unsigned long long mask = (1ull << FC_SG_FRAC_BITS) - 1;
        return __ddiv_rn((double)(((unsigned long long)(h + 1) * sum) & mask), FC_SG_ONE);
    }
    double src = __dsub_rn(__ddiv_rn(__dadd_rn((double)j, 0.5), (double)up), 0.5);
    if (src < 0.0)
        src = 0.0;
    int i0 = (int)floor(src);
    if (i0 > L_f - 1)
        i0 = L_f - 1;
    double lam = __dsub_rn(src, (double)i0);
    int i1 = i0 + 1 < L_f ? i0 + 1 : L_f - 1;
    const double *ch = (const double *)scratch + (size_t)h * L_f;
    double mix = __dadd_rn(__dmul_rn(__dsub_rn(1.0, lam), ch[i0]), __dmul_rn(lam, ch[i1]));
    return __dmul_rn((double)up, mix);
}

__global__ void fc_sinegen_apply(const float *f0, const void *scratch, const float *phase0,
                                 const float *noise, const float *merge_w, float *out, int L_f,
                                 int up, int n_harm, int mode, float sine_amp, float noise_std,
                                 float voiced_threshold, float merge_b)
{
    long long L = (long long)L_f * up;
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= L)
        return;
    float fv = f0[j / up];
    float uv = fv > voiced_threshold ? 1.0f : 0.0f;
    float namp = fv > voiced_threshold ? noise_std : __fdiv_rn(sine_amp, 3.0f);
    float acc = 0.0f;
    for (int h = 0; h < n_harm; h++) {
        double turns = fc_sg_phase(scratch, h, j, L_f, up, mode);
        if (phase0)
            turns = __dadd_rn(turns, (double)phase0[h]);
        double sd, cd;
        fc_vm_sincos_turns(turns, &sd, &cd);
        float v = __fmul_rn(__fmul_rn((float)sd, sine_amp), uv);
        if (noise)
            v = __fadd_rn(v, __fmul_rn(namp, noise[(size_t)h * L + j]));
        acc = __fmaf_rn(merge_w[h], v, acc);
    }
    out[j] = fc_vm_tanhf(__fadd_rn(acc, merge_b));
}
