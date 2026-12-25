/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_ikattn_h3_model.h
 * @brief The host model of one ikattn head at three pieces with spread sums (kernels/resident_ikattn_compute.c since
 *   2026-12-24, resident_ikattn_protocol.h §5), for the card tests; Moltra's CPU probe form `attend_c3s` with the
 *   card's SFPU arithmetic.
 * @status New 2026-12-24 (Inkling p150 build 17).
 * @issues None
 * @todo None
 *
 * THE MODEL, step for step: qs = q x scale (fp32); every input x as three pieces p0 = bf16(x), p1 = bf16(x - p0),
 * p2 = bf16(x - p0 - p1). A dot product's term i goes onto residue i % 16: per 32-wide chunk, the six piece pairs
 * (00, 01, 10, 02, 11, 20) in turn, each pair's two 16-term halves in turn, each exact product added in fp32 (the FPU's
 * Dst add is within ~1.2 ulp of that, not bit for bit: tests/ft_tt_fpu_mm_probe.h); the bias dot onto the same
 * residues; S = the residues reduced in the SFPU's order (each lane row's four register groups, then the lane rows
 * ((0 + 1) + 2) + 3). m = max(sink p0, max bf16(S)); P = exp(((S p0 - m) + S p1) + S p2), three pieces; c =
 * exp(m_old - m_new); per residue acc = acc x c + the block's P . V (the same spread and order over the positions:
 * position t onto residue t % 16); the sum seeded exp(sink - sink p0) on residue 0; finally y = reduce(O) x
 * 1 / reduce(l) and out = bf16(y [x sigmoid(g)]). The SFPU steps are tests/ft_tt_inkling_swiglu_model.h's, bit for
 * bit (via ft_tt_ikattn_hilo_model.h's ft_ikm_* wrappers). A position outside the window gets P = 0.
 */
#ifndef FT_TT_IKATTN_H3_MODEL_H
#define FT_TT_IKATTN_H3_MODEL_H

#include "ft_tt_ikattn_hilo_model.h"

#define FT_IKM_RES 16u

/** x as three bf16 pieces. */
static inline void ft_ikm_split3(float x, float p[3])
{
    p[0] = ft_ikm_bf(x);
    p[1] = ft_ikm_bf(ft_ikm_add(x, -p[0]));
    p[2] = ft_ikm_add(ft_ikm_add(x, -p[0]), -p[1]);
}

/** The residue reduce (ft_sfpu_ikx_reduce16_*'s order). */
static inline float ft_ikm_reduce16(const float *res)
{
    float lr[4];

    for (uint32_t r = 0; r < 4u; r++) {
        lr[r] = res[r];
        for (uint32_t g = 1; g < 4u; g++)
            lr[r] = ft_ikm_add(lr[r], res[4u * g + r]);
    }
    return ft_ikm_add(ft_ikm_add(ft_ikm_add(lr[0], lr[1]), lr[2]), lr[3]);
}

/** The six piece pairs of a . b over n terms (a[3 i + p], b[(3 i + p) * stride]) onto res[i % 16], the card's order. */
static inline void ft_ikm_dot3(const float *a, const float *b, size_t stride, uint32_t n, float *res)
{
    static const uint32_t pa[6] = {0, 0, 1, 0, 1, 2}, pb[6] = {0, 1, 0, 2, 1, 0};

    for (uint32_t c0 = 0; c0 < n; c0 += 32u)
        for (uint32_t t = 0; t < 6u; t++)
            for (uint32_t i = c0; i < c0 + 32u && i < n; i++)
                res[i % FT_IKM_RES] = ft_ikm_add(res[i % FT_IKM_RES], a[3u * i + pa[t]] * b[(3u * i + pb[t]) * stride]);
}

/** The card's three-piece arithmetic over blocks of `block` positions (block_tiles x 32). out [hd]. */
static inline void ft_ikm_h3(const ft_ikm_head *h, uint32_t block, float *out)
{
    const uint32_t hd = h->hd;
    const float scale = 1.0f / sqrtf((float)hd);
    float *q3 = malloc((size_t)3u * hd * sizeof(float)), *k3 = malloc((size_t)3u * hd * sizeof(float));
    float *v3 = malloc((size_t)3u * block * sizeof(float)), *p3 = calloc((size_t)3u * block, sizeof(float));
    float *ores = calloc((size_t)hd * FT_IKM_RES, sizeof(float)), *one3 = calloc((size_t)3u * block, sizeof(float));
    float r3[3u * FT_IKM_REL], b3[3u * FT_IKM_REL], sk[3], lres[FT_IKM_RES] = {0}, m;
    bool *dead = malloc(block * sizeof(bool));
    float *s = malloc(block * sizeof(float));

    if (!q3 || !k3 || !v3 || !p3 || !ores || !one3 || !dead || !s)
        abort();
    for (uint32_t e = 0; e < hd; e++)
        ft_ikm_split3(h->q[e] * scale, q3 + 3u * e);
    for (uint32_t t = 0; t < FT_IKM_REL; t++)
        ft_ikm_split3(h->r[t], r3 + 3u * t);
    for (uint32_t t = 0; t < block; t++)
        one3[3u * t] = 1.0f;
    ft_ikm_split3(h->sink, sk);
    m = sk[0];
    lres[0] = ft_ikm_exp(ft_ikm_add(sk[1], sk[2]));
    for (uint32_t b0 = 0; b0 < h->n; b0 += block) {
        const uint32_t nb = h->n - b0 < block ? h->n - b0 : block;
        float mb = m, c, part[FT_IKM_RES];

        for (uint32_t t = 0; t < nb; t++) {
            const uint32_t j = b0 + t;
            float res[FT_IKM_RES] = {0};

            dead[t] = ft_ikm_masked(h, j);
            if (dead[t])
                continue;
            for (uint32_t e = 0; e < hd; e++)
                ft_ikm_split3(h->k[(size_t)j * hd + e], k3 + 3u * e);
            ft_ikm_dot3(q3, k3, 1u, hd, res);
            if (ft_ikm_biased(h, j)) {
                const float *br = h->rel_bias + ((size_t)h->pos - j) * FT_IKM_REL;

                for (uint32_t t2 = 0; t2 < FT_IKM_REL; t2++)
                    ft_ikm_split3(br[t2], b3 + 3u * t2);
                ft_ikm_dot3(r3, b3, 1u, FT_IKM_REL, res);
            }
            s[t] = ft_ikm_reduce16(res);
            mb = fmaxf(mb, ft_ikm_bf(s[t]));
        }
        for (uint32_t t = 0; t < nb; t++) {
            float sp[3];

            p3[3u * t] = p3[3u * t + 1u] = p3[3u * t + 2u] = 0.0f;
            if (dead[t])
                continue;
            ft_ikm_split3(s[t], sp);
            ft_ikm_split3(ft_ikm_exp(ft_ikm_add(ft_ikm_add(ft_ikm_add(sp[0], -mb), sp[1]), sp[2])), p3 + 3u * t);
        }
        c = ft_ikm_exp(ft_ikm_add(m, -mb));
        memset(part, 0, sizeof part);
        ft_ikm_dot3(p3, one3, 1u, nb, part);
        for (uint32_t k = 0; k < FT_IKM_RES; k++)
            lres[k] = ft_ikm_add(ft_ikm_mul(lres[k], c), part[k]);
        for (uint32_t e = 0; e < hd; e++) {
            for (uint32_t t = 0; t < nb; t++)
                ft_ikm_split3(h->v[(size_t)(b0 + t) * hd + e], v3 + 3u * t);
            memset(part, 0, sizeof part);
            ft_ikm_dot3(p3, v3, 1u, nb, part);
            for (uint32_t k = 0; k < FT_IKM_RES; k++)
                ores[e * FT_IKM_RES + k] = ft_ikm_add(ft_ikm_mul(ores[e * FT_IKM_RES + k], c), part[k]);
        }
        m = mb;
    }
    {
        const float l = ft_ikm_reduce16(lres);

        for (uint32_t e = 0; e < hd; e++)
            out[e] = ft_ikm_normalise(ft_ikm_reduce16(ores + e * FT_IKM_RES), l, h->gate, e);
    }
    free(q3), free(k3), free(v3), free(p3), free(ores), free(one3), free(dead), free(s);
}

#endif /* FT_TT_IKATTN_H3_MODEL_H */
