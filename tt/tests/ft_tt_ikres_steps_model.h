/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ikres_steps_model.h
 * @brief The depth mix of the Inkling residual-stream program (kernels/resident_ikres_compute.c) step by step at
 *   tile level, with every FPU matmul under a selectable inner-sum rule: the localiser of the card mix's residual
 *   over its model (tests/test_ikres_card.c, FT_TT_IKRES_RANK). Test-only.
 * @status New 2026-12-24 (build 15: the card mix to the model's precision).
 * @issues None
 * @todo None
 *
 * THE FPU. An MVMUL adds an 8x16 (SrcB) by 16x16 (SrcA) product to Dst: each output gets one 16-term sum a fidelity
 * phase (tt-isa-documentation MVMUL / MatrixUnit: phase bit 0 picks SrcA's top 5 or next 5 significand bits, bit 1
 * SrcB's top 7 or next 4), so a 32 x 32 x 32 tile matmul at HiFi4 adds 2 inner blocks x 4 phases = 8 partial sums to
 * each Dst element. The ISA leaves the precision of those 16-term sums open. A rule here says how one sum is formed
 * from its 16 exact partial products; Dst += is fp32 nearest-even. EXACT is the CPU model's assumption.
 *
 * THE STEPS mirror compute_mix: (1) G = A.A^T, D = Q.A^T over the strip tiles (hh + hl + lh), G's diagonal (KIND_DOT:
 * the SFPU dots, exact in the card's order), both split hi / lo; (2) the diagonal broadcast (ONES . diag: one nonzero term), inv = rsqrt(G / E + eps); (3) S = D inv
 * scale + mask; (4) m = rowmax(S hi); (5) P = exp((S hi - m) + S lo); (6) L = P . ONES (KIND_OLD) or one-hot
 * P . E_r summed in Dst (KIND_NEW), c = (P inv) / L; (7) O = C . A (KIND_OLD) or the SFPU's
 * sum_r c_r (x_h + x_m) in fp32 (KIND_NEW); (8-10) the norm. SFPU steps are the card's IEEE adds / multiplies
 * (ft_ikm_*), its exp, reciprocal and (optionally) rsqrt sequences. KIND_F32 is the kIrFlagMix32 kernel
 * (ft_iks_mix_f32): every value carried at three exact pieces, so each step is one IEEE op on fp32 values and no FPU
 * sum has more than one nonzero term (the rule moves nothing).
 */
#ifndef FT_TT_IKRES_STEPS_MODEL_H
#define FT_TT_IKRES_STEPS_MODEL_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ft_tt_ikres_model.h"

#define FT_IKS_DIM 32

/** Inner-sum rules. GRID: every partial product rounded to the largest one's grid at `bits` significant bits
 *  (half away from zero, or truncated toward zero), then summed exactly. SEQ: in order, the smaller-exponent
 *  operand rounded half away to the larger one's grid at `bits` significant bits (the measured ELWADD rule at 11). */
typedef enum { FT_IKS_EXACT = 0, FT_IKS_GRID = 1, FT_IKS_GRID_TRUNC = 2, FT_IKS_SEQ = 3 } ft_iks_rule_kind;

typedef struct {
    ft_iks_rule_kind kind;
    int bits;
} ft_iks_rule;

/** Which steps take the rule (the others EXACT). */
enum { FT_IKS_S1 = 1, FT_IKS_S6 = 2, FT_IKS_S7 = 4, FT_IKS_S9 = 8, FT_IKS_ALL = 15 };
/** The kernel's form: KIND_OLD build 14's, KIND_NEW build 15's first (steps 6 and 7), KIND_DOT its second (step 1
 *  too: the SFPU dots, ft_ikr_dot_card; the S1 rule then moves nothing). */
enum { FT_IKS_KIND_OLD = 0, FT_IKS_KIND_NEW = 1, FT_IKS_KIND_DOT = 2, FT_IKS_KIND_F32 = 3 };

typedef struct {
    ft_iks_rule rule;
    unsigned steps;     /* FT_IKS_S* the rule applies to */
    int kind;           /* FT_IKS_KIND_* */
    int sfpu_rsqrt;     /* 1: the card's rsqrt sequence; 0: 1 / sqrtf */
} ft_iks_config;

typedef float ft_iks_tile[FT_IKS_DIM][FT_IKS_DIM];

static inline double ft_iks_round_to(double v, double q, int trunc)
{
    const double n = v / q;

    if (trunc)
        return (n < 0 ? ceil(n) : floor(n)) * q;
    return (n < 0 ? -floor(-n + 0.5) : floor(n + 0.5)) * q;
}

/** One 16-term (or shorter) inner sum of exact partial products under a rule. */
static inline float ft_iks_block_sum(const double *p, int n, ft_iks_rule rule)
{
    double s = 0.0;

    if (rule.kind == FT_IKS_EXACT) {
        for (int k = 0; k < n; k++)
            s += p[k];
        return (float)s;
    }
    if (rule.kind == FT_IKS_SEQ) {
        int have = 0;

        for (int k = 0; k < n; k++) {
            int ea, eb;

            if (p[k] == 0.0)
                continue;
            if (!have) {
                s = p[k], have = 1;
                continue;
            }
            (void)frexp(s, &ea);
            (void)frexp(p[k], &eb);
            if (s == 0.0 || eb > ea)
                s = p[k] + ft_iks_round_to(s, ldexp(1.0, eb - rule.bits), 0);
            else
                s = s + ft_iks_round_to(p[k], ldexp(1.0, ea - rule.bits), 0);
        }
        return (float)s;
    }
    {
        double mx = 0.0, q;
        int e;

        for (int k = 0; k < n; k++)
            mx = fmax(mx, fabs(p[k]));
        if (mx == 0.0)
            return 0.0f;
        (void)frexp(mx, &e);
        q = ldexp(1.0, e - rule.bits);
        for (int k = 0; k < n; k++)
            s += ft_iks_round_to(p[k], q, rule.kind == FT_IKS_GRID_TRUNC);
        return (float)s;
    }
}

/** SrcA / SrcB fidelity slices (MatrixUnit.md SrcAFidelityBits / SrcBFidelityBits). */
static inline float ft_iks_slice_a(float x, int phase)
{
    const float top = ft_inksw_model_float(ft_inksw_model_bits(x) & 0xfff80000u);

    return (phase & 1) ? x - top : top;
}

static inline float ft_iks_slice_b(float x, int phase)
{
    const float top = ft_inksw_model_float(ft_inksw_model_bits(x) & 0xfffe0000u);

    return (phase & 2) ? x - top : top;
}

/** dst[i][j] += sum_k b[i][k] a[k][j] for i < rows, j < cols: 2 inner blocks x 4 phases, each a rule sum, each added
 *  to Dst in fp32. a_t: a is given transposed (a[j][k]). */
static inline void ft_iks_mm(ft_iks_tile dst, ft_iks_tile b, ft_iks_tile a, int a_t, int rows, int cols,
                             ft_iks_rule rule)
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            for (int blk = 0; blk < 2; blk++)
                for (int ph = 0; ph < 4; ph++) {
                    double p[16];

                    for (int k = 0; k < 16; k++) {
                        const int kk = 16 * blk + k;
                        const float av = a_t ? a[j][kk] : a[kk][j];

                        p[k] = (double)ft_iks_slice_b(b[i][kk], ph) * (double)ft_iks_slice_a(av, ph);
                    }
                    dst[i][j] = ft_ikm_add(dst[i][j], ft_iks_block_sum(p, 16, rule));
                }
}

/** The card's rsqrt (kernels/ft_tensix_sfpu_math.h ft_sfpu_reciprocal_sqrt), each step one IEEE op. */
static inline float ft_iks_rsqrt(float x)
{
    const uint32_t xb = ft_inksw_model_bits(x);
    float y = ft_inksw_model_float(0x5f1110a0u - (xb >> 1)), xy, c, omx;

    xy = ft_ikm_mul(x, y);
    c = ft_ikm_mul(-y, xy);
    y = ft_ikm_mul(y, ft_ikm_add(2.2825186f, ft_ikm_mul(c, ft_ikm_add(2.2533049f, c))));
    xy = ft_ikm_mul(x, y);
    omx = ft_ikm_add(ft_ikm_mul(-y, xy), 1.0f);
    return ft_ikm_add(ft_ikm_mul(omx, y * 0.5f), y);
}

static inline float ft_iks_inv_rms(float sum, float inv_e, float eps, int sfpu)
{
    const float v = ft_ikm_add(ft_ikm_mul(sum, inv_e), eps);

    return sfpu ? ft_iks_rsqrt(v) : 1.0f / sqrtf(v);
}

/** A scalar's three pieces summed back (load3 of a constant: exact). */
static inline float ft_iks_h3(float x)
{
    float h, m, l;

    ft_ikr_split3(x, &h, &m, &l);
    return ft_ikm_add(ft_ikm_add(h, m), l);
}

/**
 * KIND_F32 (resident_ikres_compute.c with kIrFlagMix32), in the kernel's order: G_r and D_jr the SFPU dots on the fp32
 * rows (D: q's three pieces each times x); inv_r = rsqrt(G / E + eps); s = (D inv) scale; m = max_r bf16(s);
 * p = exp(((s_h - m) + s_m) + s_l); L = sum_r p in r's order; c = (p inv) / L; O = sum_r c x_r in r's order; with the
 * norm inv_j = rsqrt(O . O / E + eps) (O . O as G's dot, placed at (0, 0)), out = bf16((O inv_j) gamma), else bf16(O).
 */
static inline void ft_iks_mix_f32(const ft_iks_config *cfg, const float *const *rows, int nr, const float *q, int nq,
                                  int E, const float *gamma, float eps_norm, float *out)
{
    const float inv_e = ft_iks_h3(1.0f / (float)E), scale = ft_iks_h3(1.0f / sqrtf((float)E)), eps_mix = ft_iks_h3(1e-6f),
                eps_n = ft_iks_h3(eps_norm);
    static float o[3072];
    float inv[8];

    if (nr < 1 || nr > 8 || E > 3072)
        abort();
    for (int r = 0; r < nr; r++)
        inv[r] = ft_iks_inv_rms(ft_ikr_dot_x(NULL, rows[r], E, r / 2, 2), inv_e, eps_mix, cfg->sfpu_rsqrt);
    for (int j = 0; j < nq; j++) {
        float sh[8], sm[8], sl[8], p[8], c[8], m = ft_ikr_neg_inf(), l = 0.0f;
        float *dst = out + (size_t)j * (size_t)E;

        for (int r = 0; r < nr; r++) {
            const float d = ft_ikr_dot_x(q + (size_t)j * (size_t)E, rows[r], E, r / 2, 2);

            ft_ikr_split3(ft_ikm_add(ft_ikm_mul(ft_ikm_mul(d, inv[r]), scale), 0.0f), &sh[r], &sm[r], &sl[r]);
            m = fmaxf(m, sh[r]);
        }
        for (int r = 0; r < nr; r++) {
            p[r] = ft_ikm_exp(ft_ikm_add(ft_ikm_add(ft_ikm_add(sh[r], -m), sm[r]), sl[r]));
            l = ft_ikm_add(l, p[r]);
        }
        for (int r = 0; r < nr; r++)
            c[r] = ft_ikm_mul(ft_ikm_mul(p[r], inv[r]), ft_ikm_recip(l));
        for (int i = 0; i < E; i++) {
            float acc = 0.0f;

            for (int r = 0; r < nr; r++)
                acc = ft_ikm_add(acc, ft_ikm_mul(c[r], rows[r][i]));
            o[i] = acc;
        }
        if (!gamma) {
            for (int i = 0; i < E; i++)
                dst[i] = ft_ikm_bf(o[i]);
            continue;
        }
        {
            const float inv_j = ft_iks_inv_rms(ft_ikr_dot_x(NULL, o, E, 0, 2), inv_e, eps_n, cfg->sfpu_rsqrt);

            for (int i = 0; i < E; i++)
                dst[i] = ft_ikm_bf(ft_ikm_mul(ft_ikm_mul(o[i], inv_j), ft_iks_h3(gamma[i])));
        }
    }
}

/**
 * The mix of nr rows (rows[r], E = 32 * T values each) under nq queries (q, nq x E), as the card does it, into out
 * (nq x E, the card's bf16 output values). gamma NULL: no norm.
 */
static inline void ft_iks_mix(const ft_iks_config *cfg, const float *const *rows, int nr, const float *q, int nq,
                              int E, const float *gamma, float eps_norm, float *out)
{
    const int T = E / FT_IKS_DIM;
    const ft_iks_rule exact = {FT_IKS_EXACT, 24};
    const ft_iks_rule r1 = (cfg->steps & FT_IKS_S1) ? cfg->rule : exact, r6 = (cfg->steps & FT_IKS_S6) ? cfg->rule : exact,
                      r7 = (cfg->steps & FT_IKS_S7) ? cfg->rule : exact, r9 = (cfg->steps & FT_IKS_S9) ? cfg->rule : exact;
    const float inv_e = ft_iks_h3(1.0f / (float)E), scale = ft_iks_h3(1.0f / sqrtf((float)E)), eps_mix = ft_iks_h3(1e-6f),
                eps_n = ft_iks_h3(eps_norm);
    static ft_iks_tile ah, al, qh, ql, g, d, s_h, s_l, p_h, p_l, lsum, c_h, c_l, o;
    static float oh[4][2304], ol[4][2304];
    float inv[8], m[4];

    if (cfg->kind == FT_IKS_KIND_F32) {
        ft_iks_mix_f32(cfg, rows, nr, q, nq, E, gamma, eps_norm, out);
        return;
    }
    memset(g, 0, sizeof(g));
    memset(d, 0, sizeof(d));
    /* 1. G, D: the SFPU dots (KIND_DOT), or over the strip tiles on the FPU */
    if (cfg->kind == FT_IKS_KIND_DOT) {
        for (int r = 0; r < nr; r++) {
            g[r][r] = ft_ikr_dot_card(NULL, rows[r], E, r / 2);
            for (int j = 0; j < nq; j++)
                d[j][r] = ft_ikr_dot_card(q + (size_t)j * (size_t)E, rows[r], E, r / 2);
        }
    }
    for (int t = 0; t < T && cfg->kind != FT_IKS_KIND_DOT; t++) {
        memset(ah, 0, sizeof(ah)), memset(al, 0, sizeof(al)), memset(qh, 0, sizeof(qh)), memset(ql, 0, sizeof(ql));
        for (int c = 0; c < FT_IKS_DIM; c++) {
            for (int r = 0; r < nr; r++) {
                const float x = rows[r][FT_IKS_DIM * t + c], h = ft_ikm_bf(x);

                ah[r][c] = h, al[r][c] = ft_ikm_bf(ft_ikm_add(x, -h));
            }
            for (int j = 0; j < nq; j++) {
                const float x = q[(size_t)j * (size_t)E + (size_t)(FT_IKS_DIM * t + c)];

                qh[j][c] = ft_ikm_bf(x), ql[j][c] = ft_ikm_lo(x);
            }
        }
        ft_iks_mm(g, ah, ah, 1, nr, nr, r1);
        ft_iks_mm(g, ah, al, 1, nr, nr, r1);
        ft_iks_mm(g, al, ah, 1, nr, nr, r1);
        ft_iks_mm(d, qh, ah, 1, nq, nr, r1);
        ft_iks_mm(d, qh, al, 1, nq, nr, r1);
        ft_iks_mm(d, ql, ah, 1, nq, nr, r1);
    }
    /* 2. inv_r from G's diagonal at hi / lo (the broadcast matmul has one nonzero term: exact) */
    for (int r = 0; r < nr; r++) {
        const float gh = ft_ikm_bf(g[r][r]), gl = ft_ikm_bf(ft_ikm_add(g[r][r], -gh));

        inv[r] = ft_iks_inv_rms(ft_ikm_add(gh, gl), inv_e, eps_mix, cfg->sfpu_rsqrt);
    }
    /* 3-5. S, m, P */
    for (int j = 0; j < nq; j++) {
        m[j] = -INFINITY;
        for (int r = 0; r < nr; r++) {
            const float dh = ft_ikm_bf(d[j][r]), dl = ft_ikm_bf(ft_ikm_add(d[j][r], -dh));
            const float ih = ft_ikm_bf(inv[r]), il = ft_ikm_bf(ft_ikm_add(inv[r], -ih));
            const float s = ft_ikm_mul(ft_ikm_mul(ft_ikm_add(dh, dl), ft_ikm_add(ih, il)), scale);

            s_h[j][r] = ft_ikm_bf(s), s_l[j][r] = ft_ikm_bf(ft_ikm_add(s, -s_h[j][r]));
            m[j] = fmaxf(m[j], s_h[j][r]);
        }
        for (int r = 0; r < nr; r++) {
            const float p = ft_ikm_exp(ft_ikm_add(ft_ikm_add(s_h[j][r], -m[j]), s_l[j][r]));

            p_h[j][r] = ft_ikm_bf(p), p_l[j][r] = ft_ikm_bf(ft_ikm_add(p, -p_h[j][r]));
        }
    }
    /* 6. L, c */
    memset(lsum, 0, sizeof(lsum));
    if (cfg->kind == FT_IKS_KIND_OLD) {
        static ft_iks_tile ones, ph_t, pl_t;

        for (int i = 0; i < FT_IKS_DIM; i++)
            for (int k = 0; k < FT_IKS_DIM; k++)
                ones[i][k] = 1.0f, ph_t[i][k] = (i < nq && k < nr) ? p_h[i][k] : 0.0f,
                pl_t[i][k] = (i < nq && k < nr) ? p_l[i][k] : 0.0f;
        ft_iks_mm(lsum, ph_t, ones, 0, nq, 1, r6);
        ft_iks_mm(lsum, pl_t, ones, 0, nq, 1, r6);
    } else {
        for (int j = 0; j < nq; j++)
            for (int r = 0; r < nr; r++) {
                lsum[j][0] = ft_ikm_add(lsum[j][0], p_h[j][r]);
                lsum[j][0] = ft_ikm_add(lsum[j][0], p_l[j][r]);
            }
    }
    for (int j = 0; j < nq; j++)
        for (int r = 0; r < nr; r++) {
            const float ih = ft_ikm_bf(inv[r]), il = ft_ikm_bf(ft_ikm_add(inv[r], -ih));
            const float c = ft_ikm_mul(ft_ikm_mul(ft_ikm_add(p_h[j][r], p_l[j][r]), ft_ikm_add(ih, il)),
                                       ft_ikm_recip(lsum[j][0]));

            c_h[j][r] = ft_ikm_bf(c), c_l[j][r] = ft_ikm_bf(ft_ikm_add(c, -c_h[j][r]));
        }
    /* 7. O */
    for (int t = 0; t < T; t++) {
        if (cfg->kind == FT_IKS_KIND_OLD) {
            static ft_iks_tile ch_t, cl_t;

            memset(o, 0, sizeof(o)), memset(ah, 0, sizeof(ah)), memset(al, 0, sizeof(al));
            memset(ch_t, 0, sizeof(ch_t)), memset(cl_t, 0, sizeof(cl_t));
            for (int j = 0; j < nq; j++)
                for (int r = 0; r < nr; r++)
                    ch_t[j][r] = c_h[j][r], cl_t[j][r] = c_l[j][r];
            for (int r = 0; r < nr; r++)
                for (int c = 0; c < FT_IKS_DIM; c++) {
                    const float x = rows[r][FT_IKS_DIM * t + c], h = ft_ikm_bf(x);

                    ah[r][c] = h, al[r][c] = ft_ikm_bf(ft_ikm_add(x, -h));
                }
            ft_iks_mm(o, ch_t, ah, 0, nq, FT_IKS_DIM, r7);
            ft_iks_mm(o, ch_t, al, 0, nq, FT_IKS_DIM, r7);
            ft_iks_mm(o, cl_t, ah, 0, nq, FT_IKS_DIM, r7);
        } else {
            for (int j = 0; j < nq; j++)
                for (int c = 0; c < FT_IKS_DIM; c++) {
                    float acc = 0.0f;

                    for (int r = 0; r < nr; r++) {
                        const float x = rows[r][FT_IKS_DIM * t + c], h = ft_ikm_bf(x),
                                    xm = ft_ikm_bf(ft_ikm_add(x, -h)), cf = ft_ikm_add(c_h[j][r], c_l[j][r]);

                        acc = ft_ikm_add(acc, ft_ikm_mul(cf, h));
                        acc = ft_ikm_add(acc, ft_ikm_mul(cf, xm));
                    }
                    o[j][c] = acc;
                }
        }
        for (int j = 0; j < nq; j++)
            for (int c = 0; c < FT_IKS_DIM; c++) {
                const size_t i = (size_t)(FT_IKS_DIM * t + c);

                if (gamma) {
                    oh[j][i] = ft_ikm_bf(o[j][c]), ol[j][i] = ft_ikm_bf(ft_ikm_add(o[j][c], -oh[j][i]));
                } else {
                    out[(size_t)j * (size_t)E + i] = ft_ikm_bf(o[j][c]);
                }
            }
    }
    if (!gamma)
        return;
    /* 8-10. The norm: Z per lane, the row sum (KIND_OLD: per strip-tile column over t, then ONES; KIND_NEW: per
     * dense lane over the dense tiles, then two ONES stages), inv_j, out. */
    for (int j = 0; j < nq; j++) {
        float inv_j;

        if (cfg->kind == FT_IKS_KIND_OLD) {
            static ft_iks_tile z_h, z_l, ones, rs;

            memset(z_h, 0, sizeof(z_h)), memset(z_l, 0, sizeof(z_l)), memset(rs, 0, sizeof(rs));
            for (int c = 0; c < FT_IKS_DIM; c++) {
                float z = 0.0f;

                for (int t = 0; t < T; t++) {
                    const float v = ft_ikm_add(oh[j][FT_IKS_DIM * t + c], ol[j][FT_IKS_DIM * t + c]);

                    z = ft_ikm_add(z, ft_ikm_mul(v, v));
                }
                z_h[0][c] = ft_ikm_bf(z), z_l[0][c] = ft_ikm_bf(ft_ikm_add(z, -z_h[0][c]));
            }
            for (int i = 0; i < FT_IKS_DIM; i++)
                for (int k = 0; k < FT_IKS_DIM; k++)
                    ones[i][k] = 1.0f;
            ft_iks_mm(rs, z_h, ones, 0, 1, 1, r9);
            ft_iks_mm(rs, z_l, ones, 0, 1, 1, r9);
            inv_j = ft_iks_inv_rms(rs[0][0], inv_e, eps_n, cfg->sfpu_rsqrt);
        } else {
            static ft_iks_tile z_h, z_l, ones, rs, rs_h, rs_l, tot;
            const int dt = (T + FT_IKS_DIM - 1) / FT_IKS_DIM;

            memset(rs, 0, sizeof(rs)), memset(tot, 0, sizeof(tot));
            for (int ln = 0; ln < FT_IKS_DIM * FT_IKS_DIM; ln++) {
                float z = 0.0f;

                for (int dd = 0; dd < dt; dd++) {
                    const int i = dd * FT_IKS_DIM * FT_IKS_DIM + ln;

                    if (i < E) {
                        const float v = ft_ikm_add(oh[j][i], ol[j][i]);

                        z = ft_ikm_add(z, ft_ikm_mul(v, v));
                    }
                }
                z_h[ln / FT_IKS_DIM][ln % FT_IKS_DIM] = ft_ikm_bf(z);
                z_l[ln / FT_IKS_DIM][ln % FT_IKS_DIM] = ft_ikm_bf(ft_ikm_add(z, -ft_ikm_bf(z)));
            }
            for (int i = 0; i < FT_IKS_DIM; i++)
                for (int k = 0; k < FT_IKS_DIM; k++)
                    ones[i][k] = 1.0f;
            ft_iks_mm(rs, z_h, ones, 0, FT_IKS_DIM, 1, r9); /* row sums, column 0 */
            ft_iks_mm(rs, z_l, ones, 0, FT_IKS_DIM, 1, r9);
            for (int i = 0; i < FT_IKS_DIM; i++)
                for (int k = 0; k < FT_IKS_DIM; k++)
                    rs_h[i][k] = ft_ikm_bf(rs[i][0]), rs_l[i][k] = ft_ikm_bf(ft_ikm_add(rs[i][0], -rs_h[i][k]));
            ft_iks_mm(tot, ones, rs_h, 0, 1, 1, r9); /* column sums */
            ft_iks_mm(tot, ones, rs_l, 0, 1, 1, r9);
            inv_j = ft_iks_inv_rms(tot[0][0], inv_e, eps_n, cfg->sfpu_rsqrt);
        }
        {
            const float ih = ft_ikm_bf(inv_j), il = ft_ikm_bf(ft_ikm_add(inv_j, -ih)), iv = ft_ikm_add(ih, il);

            for (int i = 0; i < E; i++)
                out[(size_t)j * (size_t)E + (size_t)i] =
                    ft_ikm_bf(ft_ikm_mul(ft_ikm_mul(ft_ikm_add(oh[j][i], ol[j][i]), iv), ft_iks_h3(gamma[i])));
        }
    }
}

/** The card's loop-controller tanh (kernels/ft_tensix_sfpu_ikres.h FT_IKC_TANH: cap 1). */
static inline float ft_iks_ctl_tanh(float x)
{
    return ft_inksw_model_float(ft_inksw_model_capped_tanh(ft_inksw_model_bits(x), FT_INKSW_K_ONE, FT_INKSW_K_ONE,
                                                           0xC0000000u));
}

/** v at the CTL op's pieces: three (exact fp32) or h + m. */
static inline float ft_iks_ctl_piece(float v, int pieces)
{
    float h, m, l;

    ft_ikr_split3(v, &h, &m, &l);
    return pieces == 3 ? ft_ikm_add(ft_ikm_add(h, m), l) : ft_ikm_add(h, m);
}

/**
 * CTL (resident_ikres_compute.c compute_ctl), in the kernel's order: x and msg at `pieces` (3 or 2), forget and gain
 * their bf16 values; ctl = (x - p) + tanh(gain) msg with p = tanh(forget) x (each step one IEEE op); the norm as
 * KIND_F32's (ctl . ctl as G's dot, the card's rsqrt): out = bf16((ctl inv) gamma). red_gain drops the gain gate.
 */
static inline void ft_iks_ctl(const ft_iks_config *cfg, const float *x, const float *msg, const float *forget,
                              const float *gain, int E, int pieces, const float *gamma, float eps_norm, int red_gain,
                              float *out)
{
    const float inv_e = ft_iks_h3(1.0f / (float)E), eps_n = ft_iks_h3(eps_norm);
    static float o[3072];
    float inv;

    if (E > 3072)
        abort();
    for (int i = 0; i < E; i++) {
        const float xv = ft_iks_ctl_piece(x[i], pieces), fv = ft_ikm_bf(forget[i]), gv = ft_ikm_bf(gain[i]);
        float c = ft_ikm_add(xv, -ft_ikm_mul(ft_iks_ctl_tanh(fv), xv));

        if (!red_gain)
            c = ft_ikm_add(c, ft_ikm_mul(ft_iks_ctl_tanh(gv), ft_iks_ctl_piece(msg[i], pieces)));
        o[i] = c;
    }
    inv = ft_iks_inv_rms(ft_ikr_dot_x(NULL, o, E, 0, 2), inv_e, eps_n, cfg->sfpu_rsqrt);
    for (int i = 0; i < E; i++)
        out[i] = ft_ikm_bf(ft_ikm_mul(ft_ikm_mul(o[i], inv), ft_iks_h3(gamma[i])));
}

#endif /* FT_TT_IKRES_STEPS_MODEL_H */
