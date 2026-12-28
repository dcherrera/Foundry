/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_shapes.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  shapes and parameters of the vocoder (TTS) kernels, shared by the
 * CUDA launches (cuda/fc_cuda_vocoder.h) and the C references (cuda/fc_vocoder_ref.h)
 *
 * Tensors are fp32, channel-first [B][C][T] (PyTorch's NCT, batches contiguous) unless a
 * struct says otherwise. Weights keep PyTorch's layouts.
 */
#ifndef FC_VOCODER_SHAPES_H
#define FC_VOCODER_SHAPES_H

/* 1-D convolution and transposed convolution.
 * conv1d:           y[b][co][t] = bias[co] + sum_ci sum_k w[co][ci][k] * x[b][g*Cin/G + ci][i],
 *                   i = t*stride - pad_left + k*dilation (zero outside [0, T_in)); w [Cout][Cin/G][K].
 * conv_transpose1d: y[b][co][t] = bias[co] + sum_ci sum_k w[g*Cin/G + ci][co % (Cout/G)][k] * x[b][..][s]
 *                   over the (s, k) with s*stride - pad_left + k*dilation = t, 0 <= s < T_in;
 *                   w [Cin][Cout/G][K] (PyTorch's ConvTranspose1d; its output_padding is T_out).
 * T_out is the caller's (asymmetric / causal padding is pad_left plus T_out). */
typedef struct {
    int B, Cin, Cout, T_in, T_out;
    int K, stride, dilation, groups;
    int pad_left;
} fc_voc_conv1d_shape;

/* Activation fused after instance_norm_adain. */
#define FC_VOC_ACT_NONE 0
#define FC_VOC_ACT_SNAKE 1   /* x + 1/alpha * sin^2(alpha x), alpha per channel */
#define FC_VOC_ACT_LEAKY 2   /* x > 0 ? x : slope x */

/* Standalone activation (fc_voc_act): y = f(x), y may be x. Numbering as a vocoder op table
 * enum; FC_VA_NONE copies. */
#define FC_VA_NONE 0
#define FC_VA_LEAKY_RELU 1   /* param = slope */
#define FC_VA_RELU 2
#define FC_VA_TANH 3
#define FC_VA_SIGMOID 4
#define FC_VA_MISH 5         /* x tanh(softplus(x)) */
#define FC_VA_GELU_ERF 6
#define FC_VA_GELU_TANH 7    /* PyTorch approximate = "tanh" */
#define FC_VA_EXP 8
#define FC_VA_SIN 9
#define FC_VA_SILU 10        /* x sigmoid(x) */
#define FC_VA_CLAMP 11       /* clamp to [-param, param] */

/* Snake over a [C][T] view: element (c, t) of batch b at x[b*sb + c*sc + t*st] (channel-first
 * [B][C][T]: sb = C*T, sc = T, st = 1; time-major [T][C] with row stride ld: sc = 1, st = ld).
 * logscale: a = exp(alpha[c]), b = exp(beta[c]); else a = alpha[c], b = beta[c]; beta NULL
 * means b = a. y = x + 1/(b + eps) * sin^2(a x). */
typedef struct {
    int B, C, T;
    long long sb, sc, st;
    int logscale;
    float eps;
} fc_snake_shape;

/* LSTM over a whole sequence, ndir = 1 (forward) or 2 (forward + reverse, one launch).
 * reverse = 1 with ndir = 1 runs the one direction from the end (its w_hh / b_hh / gx / y are
 * direction 0's).
 * gx: the input half of the gates, W_ih x_t + b_ih, row r of [4H] (i, f, g, o) at time t of
 *     direction d at gx[d*gx_ds + r*gx_rs + t*gx_ts]. w_hh [ndir][4H][H], b_hh [ndir][4H] or
 *     NULL. Output h_t of direction d, unit j at y[(d*H + j)*y_rs + t*y_ts]. h0 = c0 = 0. */
typedef struct {
    int T, H, ndir;
    long long gx_ds, gx_rs, gx_ts;
    long long y_rs, y_ts;
    int reverse;
} fc_lstm_shape;

/* Harmonic source (SineGen + SourceModuleHnNSF's linear merge and tanh) from frame-rate f0.
 * f0 frame i covers output samples [i*up, (i+1)*up) (nearest upsampling); L = L_f * up.
 * Harmonic h (0-based) runs at (h+1) f0. Phase in turns:
 *   FC_SINEGEN_KOKORO: r_h[i] = frac((h+1) f0[i] / sr); C_h = inclusive cumsum over frames;
 *                      phase(j) = up * linear-interp of C_h at (j + 0.5)/up - 0.5 (clamped
 *                      at 0; align_corners = false), as Kokoro's SineGen (its per-sample
 *                      random initial phase falls between the 1/up linear-downsample taps
 *                      and has no effect, so it is not an input).
 *   FC_SINEGEN_HIFT:   inc[i] = round(f0[i] / sr * 2^40) (fixed point); S(j) = inclusive
 *                      cumsum over samples of inc[frame(j)]; phase = frac((h+1) S(j) / 2^40)
 *                      (exact in any order), as CosyVoice's SineGen.
 * Then s_h = sin(2 pi (phase + phase0[h])) * sine_amp (phase0 in turns, NULL = 0); uv =
 * f0 > voiced_threshold; v_h = s_h uv + namp n_h(j), namp = uv ? noise_std : sine_amp / 3,
 * n = the injected normal stream [n_harm][L] (NULL = 0); out(j) = tanh(sum_h merge_w[h] v_h
 * + merge_b). */
#define FC_SINEGEN_KOKORO 0
#define FC_SINEGEN_HIFT 1
typedef struct {
    int L_f, up, n_harm, mode;
    float sr, sine_amp, noise_std, voiced_threshold;
    float merge_b;
} fc_sinegen_params;

/* Short-time Fourier transform with torch.stft(center = True, pad_mode = "reflect",
 * onesided) semantics for small n_fft (direct DFT): x [B][L] -> out [B][2*nb][F], nb =
 * n_fft/2 + 1, F = L/hop + 1; channels [0, nb) magnitude (re for FC_STFT_RE_IM), [nb, 2nb)
 * phase atan2(im, re) (im). window: n_fft floats. Needs L > n_fft/2. */
#define FC_STFT_MAG_PHASE 0
#define FC_STFT_RE_IM 1
typedef struct {
    int B, L, n_fft, hop, out_mode;
} fc_stft_shape;

/* Inverse STFT of a vocoder head: x [B][2*nb][F] -> out [B][L], L = hop * (F - 1).
 * mag_k = min(exp(x[k]), mag_max), phase_k = sin(x[nb + k]); S_k = mag (cos phase + i sin
 * phase); torch.istft(center = True, onesided, window) semantics: frame irfft (imaginary
 * parts of bins 0 and n_fft/2 ignored), times the window, overlap-add, divided by the
 * summed squared window. out_clamp > 0 clamps to [-out_clamp, out_clamp]. */
typedef struct {
    int B, F, n_fft, hop;
    float mag_max;    /* INFINITY: no clip */
    float out_clamp;  /* 0: no clamp */
} fc_istft_shape;

/* Relative-position attention of a conformer (ESPnet RelPositionMultiHeadedAttention with
 * rel_shift): q, k, v [T][ld_qkv] rows, head h = columns [64h, 64h + 64); p [2T-1][ld_p]
 * (linear_pos of the positional table, row m = relative position T-1-m); bias_u, bias_v
 * [n_heads][64]. score(i, j) = ((q_i + u) . k_j + (q_i + v) . p_{T-1-i+j}) * scale over all
 * j (no mask); softmax; out [T][ld_out]. Head dim 64. */
typedef struct {
    int T, n_heads;
    int ld_qkv, ld_p, ld_out;
    float scale;
} fc_attn_relpos_shape;

/* Classifier-free guidance: FC_CFG_LERP v = (1 + w) c - w u (flow matching velocity);
 * FC_CFG_DELTA v = c + w (c - u) (logits). */
#define FC_CFG_LERP 0
#define FC_CFG_DELTA 1

#endif /* FC_VOCODER_SHAPES_H */
