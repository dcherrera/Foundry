/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ikattn_hilo_model.h
 * @brief Host models of one ikattn head (kernels/resident_ikattn_compute.c) for the card tests: the fp64 definition,
 *   the card's hi / lo arithmetic (resident_ikattn_protocol.h §5), and the bf16-point arithmetic of the kernel before
 *   it (build 10: Q x a bf16 scale, K / V, the scores and P packed bf16, the fp32 carry).
 * @status New 2026-12-23.
 * @issues None
 * @todo None
 *
 * THE HI / LO MODEL, step for step: qs = q x scale (fp32), every input x as hi = bf16(x), lo = bf16(x - hi);
 * S = sum qh.kh + qh.kl + ql.kh, then rh.bh + rh.bl + rl.bh, in fp32 (the FPU's Dst; its exact summation order is not
 * modelled: fp32 sequential, one dim tile's three passes at a time), hi / lo; m = max(sink hi, max S hi);
 * P = exp((S hi - m) + S lo) hi / lo; c = exp(m_old - m_new); the sum ph.1 + pl.1 and P . V = ph.vh + ph.vl + pl.vh in
 * fp32, merged onto the carried (hi + lo) x c and split again; out = bf16(O / l [x sigmoid(g)]). The SFPU steps (the
 * adds, multiplies, exp, reciprocal, FTZ) are tests/ft_tt_inkling_swiglu_model.h's, bit for bit. `with_lolo` adds the
 * three lo x lo products the card drops (the CPU probe's hi / lo form): about 2^-18 of each score and P . V term.
 * A position outside the window gets P = 0 (the card's exp of -1e30 is clamped to exp(-80) ~ 1.8e-35: invisible at a
 * bf16 output).
 */
#ifndef FT_TT_IKATTN_HILO_MODEL_H
#define FT_TT_IKATTN_HILO_MODEL_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ft_tt_inkling_swiglu_model.h"

#define FT_IKM_REL 16u

typedef struct {
    const float *q;        /**< [hd], unscaled */
    const float *r;        /**< [16] */
    const float *k, *v;    /**< row j at + j * hd */
    const float *rel_bias; /**< [rel_rows][16] */
    const float *gate;     /**< [hd] or NULL (ungated) */
    float sink;
    uint32_t n, hd, pos, window, rel_rows; /**< n live positions (cache j is absolute j), window 0 none */
    bool bias, sink_on;    /**< the fp64 reference's controls (the models always carry both) */
} ft_ikm_head;

static inline float ft_ikm_bf(float x)
{
    uint32_t u = ft_inksw_model_bits(x);

    if ((u & 0x7F800000u) == 0x7F800000u)
        return x;
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return ft_inksw_model_float(u);
}

static inline float ft_ikm_lo(float x)
{
    return ft_ikm_bf(x - ft_ikm_bf(x));
}

static inline float ft_ikm_add(float a, float b)
{
    return ft_inksw_model_float(ft_inksw_model_add(ft_inksw_model_bits(a), ft_inksw_model_bits(b)));
}

static inline float ft_ikm_mul(float a, float b)
{
    return ft_inksw_model_float(ft_inksw_model_mul(ft_inksw_model_bits(a), ft_inksw_model_bits(b)));
}

static inline float ft_ikm_exp(float a)
{
    return ft_inksw_model_float(ft_inksw_model_exp(ft_inksw_model_bits(a)));
}

static inline float ft_ikm_recip(float a)
{
    return ft_inksw_model_float(ft_inksw_model_reciprocal(ft_inksw_model_bits(a)));
}

/** The SFPU split: hi = bf16(x), lo = bf16(x - hi) as the packer rounds it. */
static inline void ft_ikm_split(float x, float *hi, float *lo)
{
    *hi = ft_ikm_bf(x);
    *lo = ft_ikm_bf(ft_ikm_add(x, -*hi));
}

static inline bool ft_ikm_masked(const ft_ikm_head *h, uint32_t j)
{
    return h->window != 0u && (int64_t)h->pos - (int64_t)j >= (int64_t)h->window;
}

static inline bool ft_ikm_biased(const ft_ikm_head *h, uint32_t j)
{
    const int64_t d = (int64_t)h->pos - (int64_t)j;

    return d >= 0 && d < (int64_t)h->rel_rows;
}

/** The definition in fp64 over the fp32 inputs (scale 1 / sqrt(hd) exact). */
static inline void ft_ikm_reference(const ft_ikm_head *h, float *out)
{
    double *s = malloc((size_t)h->n * sizeof(double)), mx, total;

    if (!s)
        abort();
    mx = h->sink_on ? (double)h->sink : -HUGE_VAL;
    for (uint32_t j = 0; j < h->n; j++) {
        double dot = 0.0;

        if (ft_ikm_masked(h, j)) {
            s[j] = -HUGE_VAL;
            continue;
        }
        for (uint32_t e = 0; e < h->hd; e++)
            dot += (double)h->q[e] * (double)h->k[(size_t)j * h->hd + e];
        dot /= sqrt((double)h->hd);
        if (h->bias && ft_ikm_biased(h, j))
            for (uint32_t t = 0; t < FT_IKM_REL; t++)
                dot += (double)h->r[t] * (double)h->rel_bias[((size_t)h->pos - j) * FT_IKM_REL + t];
        s[j] = dot;
        if (dot > mx)
            mx = dot;
    }
    total = h->sink_on ? exp((double)h->sink - mx) : 0.0;
    for (uint32_t j = 0; j < h->n; j++)
        total += s[j] == -HUGE_VAL ? 0.0 : exp(s[j] - mx);
    for (uint32_t e = 0; e < h->hd; e++) {
        double acc = 0.0;

        for (uint32_t j = 0; j < h->n; j++)
            if (s[j] != -HUGE_VAL)
                acc += exp(s[j] - mx) * (double)h->v[(size_t)j * h->hd + e];
        acc /= total;
        if (h->gate)
            acc /= 1.0 + exp(-(double)h->gate[e]);
        out[e] = (float)acc;
    }
    free(s);
}

/** The SFPU's normalise (ft_sfpu_ikx_normalise): bf16(O x 1/l [x sigmoid(g)]). */
static inline float ft_ikm_normalise(float o, float l, const float *gate, uint32_t e)
{
    float y = ft_ikm_mul(o, ft_ikm_recip(l));

    if (gate)
        y = ft_ikm_mul(y, ft_ikm_recip(ft_ikm_add(ft_ikm_exp(-ft_ikm_bf(gate[e])), 1.0f)));
    return ft_ikm_bf(y);
}

/** The card's hi / lo arithmetic over blocks of `block` positions (block_tiles x 32). out [hd]. */
static inline void ft_ikm_hilo(const ft_ikm_head *h, uint32_t block, bool with_lolo, float *out)
{
    const uint32_t hd = h->hd;
    const float scale = 1.0f / sqrtf((float)hd);
    float *qh = malloc(hd * sizeof(float)), *ql = malloc(hd * sizeof(float));
    float *oh = calloc(hd, sizeof(float)), *ol = calloc(hd, sizeof(float));
    float *sh = malloc(block * sizeof(float)), *sl = malloc(block * sizeof(float));
    bool *dead = malloc(block * sizeof(bool));
    float rh[FT_IKM_REL], rl[FT_IKM_REL], m, lh, ll;

    if (!qh || !ql || !oh || !ol || !sh || !sl || !dead)
        abort();
    for (uint32_t e = 0; e < hd; e++) {
        const float x = h->q[e] * scale;

        qh[e] = ft_ikm_bf(x), ql[e] = ft_ikm_lo(x);
    }
    for (uint32_t t = 0; t < FT_IKM_REL; t++)
        rh[t] = ft_ikm_bf(h->r[t]), rl[t] = ft_ikm_lo(h->r[t]);
    m = ft_ikm_bf(h->sink);
    ft_ikm_split(ft_ikm_exp(ft_ikm_lo(h->sink)), &lh, &ll);
    for (uint32_t b0 = 0; b0 < h->n; b0 += block) {
        const uint32_t nb = h->n - b0 < block ? h->n - b0 : block;
        float mb = m, c, ch, cl, lsum = 0.0f;

        for (uint32_t t = 0; t < nb; t++) {
            const uint32_t j = b0 + t;
            const float *kr = h->k + (size_t)j * hd;
            float acc = 0.0f;

            dead[t] = ft_ikm_masked(h, j);
            if (dead[t])
                continue;
            for (uint32_t d0 = 0; d0 < hd; d0 += 32u) {
                for (uint32_t e = d0; e < d0 + 32u; e++)
                    acc += qh[e] * ft_ikm_bf(kr[e]);
                for (uint32_t e = d0; e < d0 + 32u; e++)
                    acc += qh[e] * ft_ikm_lo(kr[e]);
                for (uint32_t e = d0; e < d0 + 32u; e++)
                    acc += ql[e] * ft_ikm_bf(kr[e]);
                if (with_lolo)
                    for (uint32_t e = d0; e < d0 + 32u; e++)
                        acc += ql[e] * ft_ikm_lo(kr[e]);
            }
            if (ft_ikm_biased(h, j)) {
                const float *br = h->rel_bias + ((size_t)h->pos - j) * FT_IKM_REL;

                for (uint32_t t2 = 0; t2 < FT_IKM_REL; t2++)
                    acc += rh[t2] * ft_ikm_bf(br[t2]);
                for (uint32_t t2 = 0; t2 < FT_IKM_REL; t2++)
                    acc += rh[t2] * ft_ikm_lo(br[t2]);
                for (uint32_t t2 = 0; t2 < FT_IKM_REL; t2++)
                    acc += rl[t2] * ft_ikm_bf(br[t2]);
                if (with_lolo)
                    for (uint32_t t2 = 0; t2 < FT_IKM_REL; t2++)
                        acc += rl[t2] * ft_ikm_lo(br[t2]);
            }
            ft_ikm_split(acc, &sh[t], &sl[t]);
            mb = fmaxf(mb, sh[t]);
        }
        for (uint32_t t = 0; t < nb; t++) {
            if (dead[t]) {
                sh[t] = sl[t] = 0.0f;
                continue;
            }
            ft_ikm_split(ft_ikm_exp(ft_ikm_add(ft_ikm_add(sh[t], -mb), sl[t])), &sh[t], &sl[t]);
            lsum += sh[t];
        }
        for (uint32_t t = 0; t < nb; t++)
            lsum += sl[t];
        ft_ikm_split(ft_ikm_exp(ft_ikm_add(m, -mb)), &ch, &cl);
        c = ft_ikm_add(ch, cl);
        ft_ikm_split(ft_ikm_add(ft_ikm_mul(ft_ikm_add(lh, ll), c), lsum), &lh, &ll);
        for (uint32_t e = 0; e < hd; e++) {
            float pv = 0.0f;

            for (uint32_t t = 0; t < nb; t++)
                pv += sh[t] * ft_ikm_bf(h->v[(size_t)(b0 + t) * hd + e]);
            for (uint32_t t = 0; t < nb; t++)
                pv += sh[t] * ft_ikm_lo(h->v[(size_t)(b0 + t) * hd + e]);
            for (uint32_t t = 0; t < nb; t++)
                pv += sl[t] * ft_ikm_bf(h->v[(size_t)(b0 + t) * hd + e]);
            if (with_lolo)
                for (uint32_t t = 0; t < nb; t++)
                    pv += sl[t] * ft_ikm_lo(h->v[(size_t)(b0 + t) * hd + e]);
            ft_ikm_split(ft_ikm_add(ft_ikm_mul(ft_ikm_add(oh[e], ol[e]), c), pv), &oh[e], &ol[e]);
        }
        m = mb;
    }
    for (uint32_t e = 0; e < hd; e++)
        out[e] = ft_ikm_normalise(ft_ikm_add(oh[e], ol[e]), ft_ikm_add(lh, ll), h->gate, e);
    free(qh), free(ql), free(oh), free(ol), free(sh), free(sl), free(dead);
}

/** The build-10 kernel's arithmetic (the bf16 points): bf16(bf16(q) x bf16(scale)), K / V / r / the table / the
 *  sink at bf16, the scores and P packed bf16, the fp32 carry (hi / lo), the same normalise. out [hd]. */
static inline void ft_ikm_points16(const ft_ikm_head *h, uint32_t block, float *out)
{
    const uint32_t hd = h->hd;
    const float scale = ft_ikm_bf((float)(1.0 / sqrt((double)hd)));
    float *qs = malloc(hd * sizeof(float)), *oh = calloc(hd, sizeof(float)), *ol = calloc(hd, sizeof(float));
    float *p = malloc(block * sizeof(float));
    bool *dead = malloc(block * sizeof(bool));
    float m, lh, ll;

    if (!qs || !oh || !ol || !p || !dead)
        abort();
    for (uint32_t e = 0; e < hd; e++)
        qs[e] = ft_ikm_bf(ft_ikm_bf(h->q[e]) * scale);
    m = ft_ikm_bf(h->sink);
    lh = 1.0f, ll = 0.0f;
    for (uint32_t b0 = 0; b0 < h->n; b0 += block) {
        const uint32_t nb = h->n - b0 < block ? h->n - b0 : block;
        float mb = m, c, ch, cl, lsum = 0.0f;

        for (uint32_t t = 0; t < nb; t++) {
            const uint32_t j = b0 + t;
            float acc = 0.0f;

            dead[t] = ft_ikm_masked(h, j);
            if (dead[t])
                continue;
            for (uint32_t e = 0; e < hd; e++)
                acc += qs[e] * ft_ikm_bf(h->k[(size_t)j * hd + e]);
            if (ft_ikm_biased(h, j))
                for (uint32_t t2 = 0; t2 < FT_IKM_REL; t2++)
                    acc += ft_ikm_bf(h->r[t2]) * ft_ikm_bf(h->rel_bias[((size_t)h->pos - j) * FT_IKM_REL + t2]);
            p[t] = ft_ikm_bf(acc);
            mb = fmaxf(mb, p[t]);
        }
        for (uint32_t t = 0; t < nb; t++) {
            p[t] = dead[t] ? 0.0f : ft_ikm_bf(expf(p[t] - mb));
            lsum += p[t];
        }
        ft_ikm_split(expf(m - mb), &ch, &cl);
        c = ch + cl;
        ft_ikm_split((lh + ll) * c + lsum, &lh, &ll);
        for (uint32_t e = 0; e < hd; e++) {
            float pv = 0.0f;

            for (uint32_t t = 0; t < nb; t++)
                pv += p[t] * ft_ikm_bf(h->v[(size_t)(b0 + t) * hd + e]);
            ft_ikm_split((oh[e] + ol[e]) * c + pv, &oh[e], &ol[e]);
        }
        m = mb;
    }
    for (uint32_t e = 0; e < hd; e++)
        out[e] = ft_ikm_normalise(oh[e] + ol[e], lh + ll, h->gate, e);
    free(qs), free(oh), free(ol), free(p), free(dead);
}

#endif /* FT_TT_IKATTN_HILO_MODEL_H */
