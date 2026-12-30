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
 * THE MIX (not host-exact): rows x_r at hi / lo (h + m: 16 bits), queries q_j at their three pieces (exact). G and D
 * are the card's SFPU fp32 dots in its order (ft_ikr_dot_card):
 *   G_r = x_r . x_r, D_jr = q_j . x_r, inv_r = 1 / sqrt(G_r / E + 1e-6), s_jr = D_jr inv_r / sqrt(E),
 *   p_jr = exp(s_jr - max_r s_jr) over the selected rows, c_jr = p_jr inv_r / sum_r p_jr (the sum in fp32, in order),
 *   O_j = sum_r c_jr x_r in fp32 in order, c at hi / lo and x at h then m (each product exact: the card's SFPU), and
 *   with a norm: out_j = (O_j inv_j) gamma, inv_j = 1 / sqrt(O_j . O_j / E + eps) with O_j and gamma at hi / lo and h3. That is the CPU's sum_r softmax_r(rms(x_r) . q_j / sqrt(E)) rms(x_r)
 *   reassociated (rms(x_r) = x_r inv_r): the card never forms the normed rows. The output is fp32; the card packs it
 *   bf16 nearest-even (ft_ikm_bf), where its consumers round it now.
 *
 * ft_ikr_mix_x carries any of the mix's hi / lo points in fp32 instead (FT_IKR_X_*): the rows in G and D (each element
 * x = h + m + l, then one fp32 multiply by q's sum and one add), the rows in O, c, and O into the norm. FT_IKR_X_ALL is
 * the mix with every value exact fp32 and every step one IEEE op (an fp32 order of the CPU's mix).
 */
#ifndef FT_TT_IKRES_MODEL_H
#define FT_TT_IKRES_MODEL_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ft_tt_ikattn_hilo_model.h"

/* -inf from its bits: the INFINITY macro is undefined under -ffast-math (finite-math-only). */
static inline float ft_ikr_neg_inf(void)
{
    const uint32_t bits = 0xff800000u;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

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

/**
 * THE CARD'S DOT (kernels/ft_tensix_sfpu_ikres.h ft_tensix_math_ikr_reduce_place, resident_ikres_compute.c step 1):
 * q . x (q NULL: x . x) over E values in the dense layout (value c at dense tile c / 1024, tile row (c / 32) % 32,
 * column c % 32). Per tile element, over the dense tiles in order: v = h + m of x (exact), then acc += v v (q NULL) or
 * acc += q_p v for q's three pieces h, m, l (each product exact), each one IEEE add. Then the reduce: lane L of the
 * SFPU's 32 sums its 32 registers in Dst order (register v = face v / 8, row group (v % 8) / 2, odd columns when v is
 * odd; lane L = row L / 8 of the group, column pair L % 8) from register 0's; t_c = ((s_c + s_8+c) + s_16+c) + s_24+c; then in
 * eight lanes u = t + ror1(t), u + ror2(u), u + ror4(u) (lane c takes lane c - k mod 8); lane `c` (the target
 * column / 2) is the total, placed as (u 2^-5) 32 added to +0. x32: 0 x at hi / lo and q's pieces each times it (the
 * hi / lo kernel); 1 x fp32 and one multiply by q's sum (ft_ikr_mix_x's FT_IKR_X_DOT); 2 x fp32 and q's pieces each
 * times it, each product one IEEE multiply (the kIrFlagMix32 kernel).
 */
enum { FT_IKR_X_DOT = 1u, FT_IKR_X_SUM = 2u, FT_IKR_X_C = 4u, FT_IKR_X_NORM = 8u, FT_IKR_X_ALL = 15u };

static inline float ft_ikr_dot_x(const float *q, const float *x, int E, int c, int x32)
{
    float acc[32][32]; /* 4 KB: callers may run it on several threads */
    float s[32], t[8], u[8], w[8];
    const int dt = (E + 1023) / 1024;

    for (int i = 0; i < 32; i++)
        for (int k = 0; k < 32; k++)
            acc[i][k] = 0.0f;
    for (int d = 0; d < dt; d++)
        for (int row = 0; row < 32; row++)
            for (int col = 0; col < 32; col++) {
                const int e = d * 1024 + row * 32 + col;
                const float xv = e < E ? (x32 ? x[e] : ft_ikm_add(ft_ikm_bf(x[e]), ft_ikm_lo(x[e]))) : 0.0f;

                if (!q) {
                    acc[row][col] = ft_ikm_add(acc[row][col], ft_ikm_mul(xv, xv));
                } else if (x32 == 1) {
                    acc[row][col] = ft_ikm_add(acc[row][col], ft_ikm_mul(e < E ? q[e] : 0.0f, xv));
                } else {
                    float h, m, l;

                    ft_ikr_split3(e < E ? q[e] : 0.0f, &h, &m, &l);
                    acc[row][col] = ft_ikm_add(acc[row][col], ft_ikm_mul(h, xv));
                    acc[row][col] = ft_ikm_add(acc[row][col], ft_ikm_mul(m, xv));
                    acc[row][col] = ft_ikm_add(acc[row][col], ft_ikm_mul(l, xv));
                }
            }
    for (int v = 0; v < 32; v++)
        for (int L = 0; L < 32; L++) {
            const int f = v / 8, i = v % 8;
            const int row = (f / 2) * 16 + 4 * (i / 2) + L / 8, col = (f % 2) * 16 + (L % 8) * 2 + (i % 2);

            s[L] = v == 0 ? acc[row][col] : ft_ikm_add(s[L], acc[row][col]);
        }
    for (int k = 0; k < 8; k++)
        t[k] = ft_ikm_add(ft_ikm_add(ft_ikm_add(s[k], s[8 + k]), s[16 + k]), s[24 + k]);
    for (int k = 0; k < 8; k++)
        u[k] = ft_ikm_add(t[k], t[(k + 7) % 8]);
    for (int k = 0; k < 8; k++)
        w[k] = ft_ikm_add(u[k], u[(k + 6) % 8]);
    for (int k = 0; k < 8; k++)
        u[k] = ft_ikm_add(w[k], w[(k + 4) % 8]);
    return ft_ikm_add(0.0f, ft_ikm_mul(ft_ikm_mul(u[c], 0.03125f), 32.0f));
}

/** The card's dot as the kernel forms it: x at hi / lo (h + m), q's three pieces each times it. */
static inline float ft_ikr_dot_card(const float *q, const float *x, int E, int c)
{
    return ft_ikr_dot_x(q, x, E, c, 0);
}

/**
 * The mix of `nr` rows (rows[r], E values each) under nq queries (q, nq x E): out (nq x E). gamma NULL: no norm. The
 * card's row set is any subset of its pool; here the given rows, all selected.
 */
static inline void ft_ikr_mix_x(const float *const *rows, int nr, const float *q, int nq, int E, const float *gamma,
                                float eps, unsigned x32, float *out)
{
    float inv[32], c[32];
    const int xd = (x32 & FT_IKR_X_DOT) != 0;
    const float scale = 1.0f / sqrtf((float)E);

    if (nr < 1 || nr > 32)
        abort();
    for (int r = 0; r < nr; r++)
        inv[r] = 1.0f / sqrtf(ft_ikr_dot_x(NULL, rows[r], E, r / 2, xd) / (float)E + 1e-6f);
    for (int j = 0; j < nq; j++) {
        float s[32], mx = ft_ikr_neg_inf(), l = 0.0f;
        float *o = out + (size_t)j * (size_t)E;

        for (int r = 0; r < nr; r++) {
            s[r] = ft_ikm_mul(ft_ikm_mul(ft_ikr_dot_x(q + (size_t)j * (size_t)E, rows[r], E, r / 2, xd), inv[r]), scale);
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
                const float cf = (x32 & FT_IKR_X_C) ? c[r] : ft_ikm_add(ft_ikm_bf(c[r]), ft_ikm_lo(c[r]));

                if (x32 & FT_IKR_X_SUM) {
                    t = ft_ikm_add(t, ft_ikm_mul(cf, rows[r][i]));
                    continue;
                }
                t = ft_ikm_add(t, ft_ikm_mul(cf, ft_ikm_bf(rows[r][i])));
                t = ft_ikm_add(t, ft_ikm_mul(cf, ft_ikm_lo(rows[r][i])));
            }
            o[i] = t;
        }
        if (gamma) {
            double ss = 0.0;
            float io;

            for (int i = 0; i < E; i++) {
                const float v = (x32 & FT_IKR_X_NORM) ? o[i] : ft_ikm_add(ft_ikm_bf(o[i]), ft_ikm_lo(o[i]));

                ss += (double)ft_ikm_mul(v, v);
            }
            io = 1.0f / sqrtf((float)ss / (float)E + eps);
            for (int i = 0; i < E; i++) {
                const float v = (x32 & FT_IKR_X_NORM) ? o[i] : ft_ikm_add(ft_ikm_bf(o[i]), ft_ikm_lo(o[i]));

                o[i] = ft_ikm_mul(ft_ikm_mul(v, io), gamma[i]);
            }
        }
    }
}

/** The card's mix as the kernel computes it (every hi / lo point at hi / lo). */
static inline void ft_ikr_mix(const float *const *rows, int nr, const float *q, int nq, int E, const float *gamma,
                              float eps, float *out)
{
    ft_ikr_mix_x(rows, nr, q, nq, E, gamma, eps, 0u, out);
}

#endif /* FT_TT_IKRES_MODEL_H */
