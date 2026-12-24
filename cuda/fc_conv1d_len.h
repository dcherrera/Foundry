/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_conv1d_len.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  1-D conv geometry shared by the dit_audio launches (fc_cuda_dit_audio.c)
 *         and their C references (fc_dit_audio_ref.c): output lengths and the input frames a
 *         ConvTranspose1d output window reads. Host only, header only.
 */
#ifndef FC_CONV1D_LEN_H
#define FC_CONV1D_LEN_H

/* Output length of a Conv1d / ConvTranspose1d (PyTorch's formulas, output_padding 0). */
static inline int fc_conv1d_out_len(int T_in, int K, int stride, int pad, int dil)
{
    return (T_in + 2 * pad - dil * (K - 1) - 1) / stride + 1;
}

static inline int fc_conv_transpose1d_out_len(int T_in, int K, int stride, int pad)
{
    return (T_in - 1) * stride - 2 * pad + K;
}

/* floor(a / b) for b > 0 and any a. */
static inline int fc_conv1d_floor_div(int a, int b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

/* The input frames that ConvTranspose1d output rows [t0, t0 + n_rows) read: [*first, *last],
 * clipped to [0, T_in - 1]; *first > *last when none. Input frame t_in reaches output
 * t_in * stride - pad + kk, kk in [0, K). */
static inline void fc_col2im_1d_rows(int t0, int n_rows, int T_in, int K, int stride, int pad,
                                     int *first, int *last)
{
    int lo = -fc_conv1d_floor_div(-(t0 + pad - K + 1), stride);   /* ceil */
    int hi = fc_conv1d_floor_div(t0 + n_rows - 1 + pad, stride);
#if defined(FC_REF_RED) && FC_REF_RED == 2
    hi--;   /* red (cuda/tests/test_dit_audio_ref.c): one input frame short */
#endif
    *first = lo < 0 ? 0 : lo;
    *last = hi > T_in - 1 ? T_in - 1 : hi;
}

#endif /* FC_CONV1D_LEN_H */
