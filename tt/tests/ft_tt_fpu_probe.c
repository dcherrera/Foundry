/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_fpu_probe.c
 * @brief The FPU precision probe's inputs and candidate rules (ft_tt_fpu_probe.h).
 *
 * @status Added 2026-11-27 (GDN state round bias diagnosis).
 * @issues None
 * @todo None
 */
#include "ft_tt_fpu_probe.h"

#include <math.h>
#include <string.h>

#define TF32_MASK 0xFFFFE000u
#define TF9_MASK 0xFFFFC000u

static float bits_float(uint32_t bits)
{
    float value;

    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t float_bits(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static uint32_t tf32(uint32_t bits) { return bits & TF32_MASK; }
static uint32_t tf9(uint32_t bits) { return bits & TF9_MASK; }

/** Round to nearest even at the Tf32 boundary (finite inputs). */
static uint32_t tf32_rne(uint32_t bits)
{
    return (bits + 0x0FFFu + ((bits >> 13) & 1u)) & TF32_MASK;
}

/** fp32 nearest to `value` toward zero. */
static uint32_t f32_toward_zero(double value)
{
    float near = (float)value;

    if (fabs((double)near) > fabs(value))
        near = nextafterf(near, 0.0f);
    return float_bits(near);
}

/* ---- Candidate rules ------------------------------------------------------------------- */

static uint32_t copy_tf32(uint32_t a, uint32_t b) { (void)b; return tf32(a); }
static uint32_t copy_tf9(uint32_t a, uint32_t b) { (void)b; return tf9(a); }
static uint32_t copy_rne(uint32_t a, uint32_t b) { (void)b; return tf32_rne(a); }
static uint32_t copy_exact(uint32_t a, uint32_t b) { (void)b; return a; }

static double sum_of(uint32_t a, uint32_t b) { return (double)bits_float(a) + (double)bits_float(b); }

static uint32_t add_rne(uint32_t a, uint32_t b) { return float_bits(bits_float(tf32(a)) + bits_float(tf32(b))); }
static uint32_t add_trunc(uint32_t a, uint32_t b) { return f32_toward_zero(sum_of(tf32(a), tf32(b))); }
static uint32_t add_out_tf32(uint32_t a, uint32_t b) { return tf32(f32_toward_zero(sum_of(tf32(a), tf32(b)))); }
static uint32_t add_out_rne(uint32_t a, uint32_t b) { return tf32_rne(add_rne(a, b)); }
static uint32_t add_a9(uint32_t a, uint32_t b) { return float_bits(bits_float(tf9(a)) + bits_float(tf32(b))); }

/* Products of two Tf32 (or 9-bit) significands fit fp32 exactly, so RNE == truncation here. */
static uint32_t mul_full(uint32_t a, uint32_t b) { return float_bits(bits_float(tf32(a)) * bits_float(tf32(b))); }
static uint32_t mul_srca9(uint32_t a, uint32_t b) { return float_bits(bits_float(tf9(a)) * bits_float(tf32(b))); }
static uint32_t mul_srcb9(uint32_t a, uint32_t b) { return float_bits(bits_float(tf32(a)) * bits_float(tf9(b))); }
static uint32_t mul_out_tf32(uint32_t a, uint32_t b) { return tf32(mul_full(a, b)); }
static uint32_t mul_ba_srca9(uint32_t a, uint32_t b) { return mul_srcb9(a, b); }
static uint32_t mul_ba_srcb9(uint32_t a, uint32_t b) { return mul_srca9(a, b); }

static const ft_tt_fpu_probe_rule g_rules[] = {
    {"copy keeps 10 bits, truncating", FT_TT_FPU_PROBE_COPY_A, copy_tf32},
    {"copy keeps 9 bits", FT_TT_FPU_PROBE_COPY_A, copy_tf9},
    {"copy rounds to 10 bits", FT_TT_FPU_PROBE_COPY_A, copy_rne},
    {"copy keeps fp32", FT_TT_FPU_PROBE_COPY_A, copy_exact},
    {"add: fp32 sum, nearest", FT_TT_FPU_PROBE_ADD, add_rne},
    {"add: fp32 sum, toward zero", FT_TT_FPU_PROBE_ADD, add_trunc},
    {"add: result truncated to Tf32", FT_TT_FPU_PROBE_ADD, add_out_tf32},
    {"add: result rounded to Tf32", FT_TT_FPU_PROBE_ADD, add_out_rne},
    {"add: SrcA at 9 bits", FT_TT_FPU_PROBE_ADD, add_a9},
    {"mul A*B: full 10x10 bits", FT_TT_FPU_PROBE_MUL_AB, mul_full},
    {"mul A*B: SrcA (A) at 9 bits", FT_TT_FPU_PROBE_MUL_AB, mul_srca9},
    {"mul A*B: SrcB (B) at 9 bits", FT_TT_FPU_PROBE_MUL_AB, mul_srcb9},
    {"mul A*B: result truncated to Tf32", FT_TT_FPU_PROBE_MUL_AB, mul_out_tf32},
    {"mul B*A: full 10x10 bits", FT_TT_FPU_PROBE_MUL_BA, mul_full},
    {"mul B*A: SrcA (B) at 9 bits", FT_TT_FPU_PROBE_MUL_BA, mul_ba_srca9},
    {"mul B*A: SrcB (A) at 9 bits", FT_TT_FPU_PROBE_MUL_BA, mul_ba_srcb9},
    {"mul B*A: result truncated to Tf32", FT_TT_FPU_PROBE_MUL_BA, mul_out_tf32},
    /* Scored against the card's own ADD tile (ft_tt_fpu_probe_score); `predict` is unused. */
    {"biased add: the add's bits + 0x1000", FT_TT_FPU_PROBE_ADD_BIASED, copy_exact},
};

const ft_tt_fpu_probe_rule *ft_tt_fpu_probe_rules(unsigned *out_count)
{
    *out_count = (unsigned)(sizeof(g_rules) / sizeof(g_rules[0]));
    return g_rules;
}

/* ---- Inputs ------------------------------------------------------------------------------- */

static uint32_t lcg(uint32_t *state)
{
    *state = *state * 1664525u + 1013904223u;
    return *state >> 8;
}

void ft_tt_fpu_probe_inputs(unsigned pair, uint32_t *a, uint32_t *b)
{
    uint32_t state = 0x9E3779B9u ^ (pair * 0x85EBCA6Bu);

    for (unsigned i = 0; i < FT_TT_FPU_PROBE_TILE_ELEMENTS; i++) {
        const uint32_t exponent = 126u + lcg(&state) % 3u;
        uint32_t ma = lcg(&state) & 0x3FFu, mb = lcg(&state) & 0x3FFu;
        const uint32_t gap = i % 24u;
        const uint32_t sign_b = (lcg(&state) & 1u) << 31;
#ifdef FT_TT_FPU_PROBE_RED
        /* RED: equal exponents, even mantissas, no low bits: the rules collapse together. */
        a[i] = (127u << 23) | ((ma & ~1u) << 13);
        b[i] = (127u << 23) | ((mb & ~1u) << 13);
        continue;
#endif
        if (pair == 2u) {
            ma |= 1u;
            mb |= 1u;
        }
        a[i] = (exponent << 23) | (ma << 13);
        b[i] = sign_b | ((exponent - (pair == 2u ? gap % 4u : gap)) << 23) | (mb << 13);
        if (pair == 1u)
            a[i] |= lcg(&state) & 0x1FFFu;
    }
}

unsigned ft_tt_fpu_probe_score(const ft_tt_fpu_probe_rule *rule, unsigned pair, const uint32_t *out,
                               const uint32_t *add_tile)
{
    uint32_t a[FT_TT_FPU_PROBE_TILE_ELEMENTS], b[FT_TT_FPU_PROBE_TILE_ELEMENTS];
    unsigned hits = 0;

    ft_tt_fpu_probe_inputs(pair, a, b);
    for (unsigned i = 0; i < FT_TT_FPU_PROBE_TILE_ELEMENTS; i++) {
        if (rule->output == FT_TT_FPU_PROBE_ADD_BIASED)
            hits += out[i] == add_tile[i] + 0x1000u;
        else
            hits += out[i] == rule->predict(a[i], b[i]);
    }
    return hits;
}
