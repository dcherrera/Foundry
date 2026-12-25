/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_fpu_mm_probe.c
 * @brief The MVMUL inner-sum probe's inputs and rules (ft_tt_fpu_mm_probe.h).
 *
 * The fidelity phases for bf16 (tt-isa-documentation SrcASrcB.md): SrcA phase 0 / 2 the implicit 1 and the top four
 * mantissa bits, phase 1 / 3 the other three; SrcB phase 0 / 1 the implicit 1 and the top six, phase 2 / 3 the last bit.
 *
 * @status Added 2026-12-24 (Inkling p150 build 17).
 * @issues None
 * @todo None
 */
#include "ft_tt_fpu_mm_probe.h"

#include <math.h>
#include <string.h>

#define DIM 32u

unsigned ft_tt_fpu_mm_probe_index(unsigned row, unsigned column)
{
    return ((row / 16u) * 2u + column / 16u) * 256u + (row % 16u) * 16u + column % 16u;
}

static uint16_t bf16_word(double value)
{
    float f = (float)value;
    uint32_t bits;

    memcpy(&bits, &f, sizeof(bits));
    return (uint16_t)(bits >> 16); /* every crafted value is bf16-exact */
}

/* a full bf16 value from a hash of (s, a, b): 8 significant bits, a sign, an exponent in [-6, 1] */
static double full_bf16(unsigned s, unsigned a, unsigned b)
{
    unsigned h = s * 2654435761u ^ a * 2246822519u ^ b * 3266489917u;

    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return ((h & 1u) ? -1.0 : 1.0) * (128.0 + (double)((h >> 1) % 128u)) / 128.0 * ldexp(1.0, (int)((h >> 8) % 8u) - 6);
}

/* in0[i][k] and in1[k][j] as doubles (the definition the words are made from) */
static double in0_value(unsigned pair, unsigned i, unsigned k)
{
    const double sign = ((i + k) & 1u) ? -1.0 : 1.0;
    const unsigned kk = k % 16u;

#ifdef FT_TT_FPU_MM_PROBE_RED
    if (k != 0u)
        return 0.0; /* one term a sum: every rule agrees */
#endif

    if (pair >= 4u) /* one nonzero term a 16-term sum (pair 4: one in each block; 5: block 0 only), full bf16 x bf16 */
        return (k == i % 16u || (pair == 4u && k == 16u + (i * 7u) % 16u)) ? full_bf16(1u, i, k) : 0.0;
    if (pair == 3u) /* no dominant term: magnitudes 2^-(k + i % 8), signs mixed */
        return sign * (64.0 + (double)((i * 37u + k * 11u) % 64u)) / 64.0 * ldexp(1.0, -(int)(k + i % 8u));
    if (k >= 16u && pair != 2u)
        return 0.0;
    if (kk == 0u)
        return 1.0;
    if (pair == 1u)
        return sign * (128.0 + (double)((i * 29u + k * 13u) % 128u)) / 128.0 * ldexp(1.0, -(int)(1u + kk % 3u));
    return sign * (64.0 + (double)((i * 37u + k * 11u) % 64u)) / 64.0 * ldexp(1.0, -(int)(1u + kk % 3u));
}

static double in1_value(unsigned pair, unsigned k, unsigned j)
{
    if (pair >= 4u)
        return full_bf16(2u, k, j);
    if (pair == 3u)
        return 1.0;
    return (k % 16u) == 0u ? 1.0 : ldexp(1.0, -(int)j);
}

void ft_tt_fpu_mm_probe_inputs(unsigned pair, uint16_t *in0, uint16_t *in1)
{
    unsigned r, c;

    for (r = 0; r < DIM; r++)
        for (c = 0; c < DIM; c++) {
            in0[ft_tt_fpu_mm_probe_index(r, c)] = bf16_word(in0_value(pair, r, c));
            in1[ft_tt_fpu_mm_probe_index(r, c)] = bf16_word(in1_value(pair, r, c));
        }
}

/* the part of bf16 value v a fidelity phase consumes: `keep` significant bits from the top, or what is left below */
static double phase_part(double v, unsigned keep, int upper)
{
    int e;
    double m, top;

    if (v == 0.0)
        return 0.0;
    m = frexp(fabs(v), &e); /* [0.5, 1): 8 significant bits */
    top = floor(ldexp(m, (int)keep));
    top = ldexp(top, e - (int)keep);
    return (v < 0.0 ? -1.0 : 1.0) * (upper ? top : fabs(v) - top);
}

static double grid(double x, double g, int rne)
{
    return (rne ? nearbyint(x / g) : trunc(x / g)) * g;
}

/* one 16-term sum of `n` exact products under the rule */
static double rule_sum(const ft_tt_fpu_mm_rule *rule, const double *pr, unsigned n)
{
    double mx = 0.0, acc = 0.0;
    unsigned t;
    int e;

    for (t = 0; t < n; t++)
        mx = fmax(mx, fabs(pr[t]));
    if (rule->sum == FT_TT_FPU_MM_BLOCK || mx == 0.0) {
        for (t = 0; t < n; t++)
            acc += pr[t];
        return acc;
    }
    (void)frexp(mx, &e);
    for (t = 0; t < n; t++)
        acc += grid(pr[t], ldexp(1.0, e - (int)rule->bits), rule->sum == FT_TT_FPU_MM_RNE);
    return acc;
}

uint32_t ft_tt_fpu_mm_probe_predict(const ft_tt_fpu_mm_rule *rule, unsigned pair, unsigned out, unsigned row,
                                    unsigned column)
{
    const double start = out == 1u ? in1_value(pair, row, column) : 0.0;
    double exact = start, pr[16];
    float acc = (float)start;
    uint32_t bits;
    unsigned block, phase, k;

    if (rule->sum == FT_TT_FPU_MM_EXACT) {
        for (k = 0; k < DIM; k++)
            exact += in0_value(pair, row, k) * in1_value(pair, k, column);
        acc = (float)exact;
    } else {
        for (block = 0; block < 2u; block++)
            for (phase = 0; phase < (rule->phases ? 4u : 1u); phase++) {
                for (k = 0; k < 16u; k++) {
                    const double b = in0_value(pair, row, 16u * block + k), a = in1_value(pair, 16u * block + k, column);

                    pr[k] = rule->phases ? phase_part(a, 5u, !(phase & 1u)) * phase_part(b, 7u, !(phase & 2u)) : a * b;
                }
                acc = (float)((double)acc + rule_sum(rule, pr, 16u));
            }
    }
    memcpy(&bits, &acc, sizeof(bits));
    return bits;
}

unsigned ft_tt_fpu_mm_probe_score(const ft_tt_fpu_mm_rule *rule, unsigned pair, unsigned out, const uint32_t *tile)
{
    unsigned r, c, hits = 0;

    for (r = 0; r < DIM; r++)
        for (c = 0; c < DIM; c++)
            hits += ft_tt_fpu_mm_probe_predict(rule, pair, out, r, c) == tile[ft_tt_fpu_mm_probe_index(r, c)];
    return hits;
}
