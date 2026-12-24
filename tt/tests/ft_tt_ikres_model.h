/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ikres_model.h
 * @brief Host model of the Inkling residual-stream program (`ikres`, kernels/resident_ikres_compute.c): the short
 *   conv with its residual add, and the depth mix (attention over the block rows) with its optional RMS norm, in the
 *   card's arithmetic. The card test's reference, and the CPU forward's emulation of the card stream.
 * @status New 2026-12-24.
 * @issues None
 * @todo None
 *
 * THE STREAM. A residual-stream value x is held as three bf16 pieces h = bf16(x), m = bf16(x - h), l = x - h - m
 * (each exact; h + m + l == x), so the card's stream is the host's fp32 one bit for bit. ft_ikr_split3 is the split.
 *
 * THE CONV (exact): out = (x + sum_k hist_k w_k + x w_3) / sqrt(5), the CPU reference's order (acc from 0, the three
 * past inputs oldest first, then x), each step one IEEE fp32 multiply or add (the SFPU's: ft_ikm_mul / ft_ikm_add),
 * then + cur when a residual is added. x and the history are bf16 (a matmul's output), the taps fp32.
 *
 * THE MIX (not host-exact): rows x_r, queries q_j. The card takes x_r and q_j at hi / lo (h, m: 2^-17); G and D take
 * every product as hh + hl + lh (lo x lo dropped), summed by the FPU (its 16-term inner sums keep about 11 bits: not
 * modelled here, exact then rounded; tests/ft_tt_ikres_steps_model.h has the step model with the FPU's rules):
 *   G_r = x_r . x_r, D_jr = q_j . x_r, inv_r = 1 / sqrt(G_r / E + 1e-6), s_jr = D_jr inv_r / sqrt(E),
 *   p_jr = exp(s_jr - max_r s_jr) over the selected rows, c_jr = p_jr inv_r / sum_r p_jr (the sum in fp32, in order),
 *   O_j = sum_r c_jr x_r in fp32 in order, c at hi / lo and x at h then m (each product exact: the card's SFPU), and
 *   with a norm: out_j = (O_j inv_j) gamma, inv_j = 1 / sqrt(O_j . O_j / E + eps) with O_j and gamma at hi / lo and h3. That is the CPU's sum_r softmax_r(rms(x_r) . q_j / sqrt(E)) rms(x_r)
 *   reassociated (rms(x_r) = x_r inv_r): the card never forms the normed rows. The output is fp32; the card packs it
 *   bf16 nearest-even (ft_ikm_bf), where its consumers round it now.
 */
#ifndef FT_TT_IKRES_MODEL_H
#define FT_TT_IKRES_MODEL_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "ft_tt_ikattn_hilo_model.h"

/** x as three bf16 pieces whose sum is x exactly (finite x, no underflow). */
static inline void ft_ikr_split3(float x, float *h, float *m, float *l)
{
    const float r = ft_ikm_add(x, -ft_ikm_bf(x));

    *h = ft_ikm_bf(x);
    *m = ft_ikm_bf(r);
    *l = ft_ikm_add(r, -*m);
}

/** The short conv of one channel and its optional residual: (x + acc) * scale [+ cur]. */
static inline float ft_ikr_conv(float x, const float hist[3], const float w[4], float scale, const float *cur)
{
    float acc = 0.0f, out;

    for (int k = 0; k < 3; k++)
        acc = ft_ikm_add(acc, ft_ikm_mul(hist[k], w[k]));
    acc = ft_ikm_add(acc, ft_ikm_mul(x, w[3]));
    out = ft_ikm_mul(ft_ikm_add(x, acc), scale);
    return cur ? ft_ikm_add(*cur, out) : out;
}

/** a . b at hi / lo: sum of ah bh + ah bl + al bh over n, exact, rounded once to fp32. */
static inline float ft_ikr_dot(const float *a, const float *b, int n)
{
    double t = 0.0;

    for (int i = 0; i < n; i++) {
        const double ah = ft_ikm_bf(a[i]), al = ft_ikm_lo(a[i]), bh = ft_ikm_bf(b[i]), bl = ft_ikm_lo(b[i]);

        t += ah * bh + ah * bl + al * bh;
    }
    return (float)t;
}

/**
 * The mix of `nr` rows (rows[r], E values each) under nq queries (q, nq x E): out (nq x E). gamma NULL: no norm. The
 * card's row set is any subset of its pool; here the given rows, all selected.
 */
static inline void ft_ikr_mix(const float *const *rows, int nr, const float *q, int nq, int E, const float *gamma,
                              float eps, float *out)
{
    float inv[32], c[32];
    const float scale = 1.0f / sqrtf((float)E);

    if (nr < 1 || nr > 32)
        abort();
    for (int r = 0; r < nr; r++)
        inv[r] = 1.0f / sqrtf(ft_ikr_dot(rows[r], rows[r], E) / (float)E + 1e-6f);
    for (int j = 0; j < nq; j++) {
        float s[32], mx = -INFINITY, l = 0.0f;
        float *o = out + (size_t)j * (size_t)E;

        for (int r = 0; r < nr; r++) {
            s[r] = ft_ikm_mul(ft_ikm_mul(ft_ikr_dot(q + (size_t)j * (size_t)E, rows[r], E), inv[r]), scale);
            mx = fmaxf(mx, ft_ikm_bf(s[r]));
        }
        for (int r = 0; r < nr; r++) {
            s[r] = ft_ikm_exp(ft_ikm_add(s[r], -mx));
            l = ft_ikm_add(l, s[r]);
        }
        for (int r = 0; r < nr; r++)
            c[r] = ft_ikm_mul(ft_ikm_mul(s[r], inv[r]), ft_ikm_recip(l));
        for (int i = 0; i < E; i++) {
            float t = 0.0f;

            for (int r = 0; r < nr; r++) {
                const float cf = ft_ikm_add(ft_ikm_bf(c[r]), ft_ikm_lo(c[r]));

                t = ft_ikm_add(t, ft_ikm_mul(cf, ft_ikm_bf(rows[r][i])));
                t = ft_ikm_add(t, ft_ikm_mul(cf, ft_ikm_lo(rows[r][i])));
            }
            o[i] = t;
        }
        if (gamma) {
            double ss = 0.0;
            float io;

            for (int i = 0; i < E; i++) {
                const float v = ft_ikm_add(ft_ikm_bf(o[i]), ft_ikm_lo(o[i]));

                ss += (double)ft_ikm_mul(v, v);
            }
            io = 1.0f / sqrtf((float)ss / (float)E + eps);
            for (int i = 0; i < E; i++)
                o[i] = ft_ikm_mul(ft_ikm_mul(ft_ikm_add(ft_ikm_bf(o[i]), ft_ikm_lo(o[i])), io), gamma[i]);
        }
    }
}

#endif /* FT_TT_IKRES_MODEL_H */
