/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file sfpmad_classify.c
 * @brief Classify the card's SFPMAD rounding from the epilogue stage's probe dump (test_inkling_moe_nvfp4.c,
 *   FT_TT_EPILOGUE_DUMP: 12 B a value, words g, u, card = SFPMAD(g, u, g)) against candidate rules: one rounding
 *   or two, in each IEEE rounding mode, with denormals flushed. Prints the match count of every rule and the
 *   first mismatches of the best one.
 *
 *   cc -std=c99 -O1 sfpmad_classify.c -lm -o build/sfpmad_classify && ./build/sfpmad_classify probe.0
 *
 * @status New 2026-12-16 (Inkling p150 plan 1.2, host-modelable epilogue).
 * @issues None
 * @todo None
 */
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FENV_ACCESS ON

static float f_of(uint32_t u)
{
    float f;

    memcpy(&f, &u, 4);
    return f;
}

static uint32_t u_of(float f)
{
    uint32_t u;

    memcpy(&u, &f, 4);
    return u;
}

static uint32_t flush(uint32_t u)
{
    return (u & 0x7F800000u) == 0u ? (u & 0x80000000u) : u;
}

static const int modes[4] = { FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD };
static const char *mode_names[4] = { "nearest", "toward zero", "up", "down" };

/** rule = mode * 2 + (two roundings ? 1 : 0). */
static uint32_t apply(int rule, uint32_t a, uint32_t b, uint32_t c)
{
    const float fa = f_of(flush(a)), fb = f_of(flush(b)), fc = f_of(flush(c));
    float r;

    fesetround(modes[rule / 2]);
    if ((rule & 1) == 0) {
        r = fmaf(fa, fb, fc);
    } else {
        volatile float p = fa * fb;

        r = f_of(flush(u_of(p))) + fc;
    }
    fesetround(FE_TONEAREST);
    return flush(u_of(r));
}

/** x (finite double) to `bits` significant bits: round to nearest even (truncate when `chop`). */
static double to_bits(double x, int bits, int chop)
{
    int e;
    double m, scaled;

    if (x == 0.0)
        return x;
    m = frexp(x, &e); /* |m| in [0.5, 1) */
    scaled = ldexp(m, bits);
    scaled = chop ? trunc(scaled) : nearbyint(scaled);
    return ldexp(scaled, e - bits);
}

/** Family P: the product held to `bits` (rounded or chopped), then added exactly and rounded RNE to fp32. */
static uint32_t family_product(uint32_t a, uint32_t b, uint32_t c, int bits, int chop)
{
    const double p = to_bits((double)f_of(flush(a)) * (double)f_of(flush(b)), bits, chop);

    return flush(u_of((float)(p + (double)f_of(flush(c)))));
}

/** Family A: the exact product; the addend chopped below the product's ulp / 2^`extra` (no sticky), then RNE. */
static uint32_t family_addend(uint32_t a, uint32_t b, uint32_t c, int extra)
{
    const double p = (double)f_of(flush(a)) * (double)f_of(flush(b));
    double fc = (double)f_of(flush(c)), q;
    int ep, ec;

    if (p == 0.0 || fc == 0.0)
        return flush(u_of((float)(p + fc)));
    (void)frexp(p, &ep);
    (void)frexp(fc, &ec);
    if (ec < ep) { /* the smaller operand is aligned to the larger one's 24 + extra bits */
        q = ldexp(1.0, ep - 24 - extra);
        fc = trunc(fc / q) * q;
    }
    return flush(u_of((float)(p + fc)));
}

/** Family I: input mantissas chopped (or rounded) to `bits` significant bits, then one exact MAD rounded RNE. */
static uint32_t family_inputs(uint32_t a, uint32_t b, uint32_t c, int bits, int which)
{
    const uint32_t mask = bits >= 24 ? 0xFFFFFFFFu : ~((1u << (24 - bits)) - 1u);
    const uint32_t ma = (which & 1) ? flush(a) & mask : flush(a), mb = (which & 2) ? flush(b) & mask : flush(b);
    const uint32_t mc = (which & 4) ? flush(c) & mask : flush(c);

    return flush(u_of((float)((double)f_of(ma) * (double)f_of(mb) + (double)f_of(mc))));
}

/** Family PA: the product to `pbits` (rounded or chopped), the smaller operand chopped below the larger's
 *  ulp / 2^extra, the sum rounded RNE. */
static uint32_t family_both(uint32_t a, uint32_t b, uint32_t c, int pbits, int pchop, int extra)
{
    double p = to_bits((double)f_of(flush(a)) * (double)f_of(flush(b)), pbits, pchop);
    double fc = (double)f_of(flush(c));
    int ep, ec;

    if (p != 0.0 && fc != 0.0) {
        (void)frexp(p, &ep);
        (void)frexp(fc, &ec);
        if (ec < ep)
            fc = trunc(fc / ldexp(1.0, ep - 24 - extra)) * ldexp(1.0, ep - 24 - extra);
        else if (ep < ec)
            p = trunc(p / ldexp(1.0, ec - 24 - extra)) * ldexp(1.0, ec - 24 - extra);
    }
    return flush(u_of((float)(p + fc)));
}

/** Family Q: the product quantised at 2^(ea + eb - frac) (an unnormalised [1, 4) significand kept to `frac`
 *  fraction bits; rounded or chopped), then added exactly and rounded RNE. */
static uint32_t family_quantum(uint32_t a, uint32_t b, uint32_t c, int frac, int chop)
{
    const uint32_t fa = flush(a), fb = flush(b);
    const int ea = (int)((fa >> 23) & 0xFFu) - 127, eb = (int)((fb >> 23) & 0xFFu) - 127;
    const double q = ldexp(1.0, ea + eb - frac);
    double p = (double)f_of(fa) * (double)f_of(fb) / q;

    p = (chop ? trunc(p) : nearbyint(p)) * q;
    return flush(u_of((float)(p + (double)f_of(flush(c)))));
}

int main(int argc, char **argv)
{
    FILE *in;
    uint32_t (*w)[3];
    size_t n, match[8] = { 0 }, best = 0;

    if (argc < 2 || (in = fopen(argv[1], "rb")) == NULL) {
        fprintf(stderr, "usage: %s probe-dump\n", argv[0]);
        return 2;
    }
    fseek(in, 0, SEEK_END);
    n = (size_t)ftell(in) / 12u;
    fseek(in, 0, SEEK_SET);
    w = malloc(n * 12u);
    if (!w || fread(w, 12u, n, in) != n)
        return 1;
    fclose(in);
    for (size_t i = 0; i < n; i++)
        for (int rule = 0; rule < 8; rule++)
            match[rule] += apply(rule, w[i][0], w[i][1], w[i][0]) == w[i][2];
    for (int rule = 0; rule < 8; rule++) {
        printf("%-12s %-14s %zu of %zu\n", mode_names[rule / 2], (rule & 1) ? "two roundings" : "one rounding",
               match[rule], n);
        if (match[rule] > match[best])
            best = (size_t)rule;
    }
    for (int chop = 0; chop < 2; chop++)
        for (int bits = 24; bits <= 34; bits++) {
            size_t m = 0;

            for (size_t i = 0; i < n; i++)
                m += family_product(w[i][0], w[i][1], w[i][0], bits, chop) == w[i][2];
            printf("product to %d bits (%s), add, RNE: %zu of %zu\n", bits, chop ? "chopped" : "rounded", m, n);
        }
    for (int extra = 0; extra <= 8; extra++) {
        size_t m = 0;

        for (size_t i = 0; i < n; i++)
            m += family_addend(w[i][0], w[i][1], w[i][0], extra) == w[i][2];
        printf("addend chopped at 24+%d bits of the product, RNE: %zu of %zu\n", extra, m, n);
    }
    for (int which = 1; which < 8; which++)
        for (int bits = 16; bits <= 23; bits++) {
            size_t m = 0;

            for (size_t i = 0; i < n; i++)
                m += family_inputs(w[i][0], w[i][1], w[i][0], bits, which) == w[i][2];
            if (m * 100u > n * 95u)
                printf("inputs %s%s%s chopped to %d bits: %zu of %zu\n", (which & 1) ? "a" : "", (which & 2) ? "b" : "",
                       (which & 4) ? "c" : "", bits, m, n);
        }
    for (int chop = 0; chop < 2; chop++)
        for (int frac = 22; frac <= 32; frac++) {
            size_t m = 0;

            for (size_t i = 0; i < n; i++)
                m += family_quantum(w[i][0], w[i][1], w[i][0], frac, chop) == w[i][2];
            printf("product quantised at 2^(ea+eb-%d) (%s), add, RNE: %zu of %zu\n", frac, chop ? "chopped" : "rounded",
                   m, n);
        }
    {
        size_t top = 0;
        int tp = 0, tc = 0, te = 0;

        for (int pchop = 0; pchop < 2; pchop++)
            for (int pbits = 24; pbits <= 32; pbits++)
                for (int extra = 0; extra <= 10; extra++) {
                    size_t m = 0;

                    for (size_t i = 0; i < n; i++)
                        m += family_both(w[i][0], w[i][1], w[i][0], pbits, pchop, extra) == w[i][2];
                    if (m > top) {
                        top = m;
                        tp = pbits;
                        tc = pchop;
                        te = extra;
                    }
                }
        printf("best product + alignment: product %d bits %s, smaller chopped at 24+%d: %zu of %zu\n", tp,
               tc ? "chopped" : "rounded", te, top, n);
    }
    {
        size_t histogram[10] = { 0 }, mism = 0;

        for (size_t i = 0; i < n; i++) {
            const double exact = (double)f_of(w[i][0]) * (double)f_of(w[i][1]) + (double)f_of(w[i][0]);
            const uint32_t rne = apply(0, w[i][0], w[i][1], w[i][0]);
            const double lo = (double)f_of(rne), ulp = fabs((double)nextafterf(f_of(rne), INFINITY) - lo);

            if (rne == w[i][2])
                continue;
            mism++;
            histogram[(int)fmin(9.0, floor(fabs(exact - lo) / ulp * 20.0))]++;
        }
        printf("mismatches vs fused RNE: %zu; |exact - RNE| in ulp, histogram of 0.05 bins:", mism);
        for (int k = 0; k < 10; k++)
            printf(" %zu", histogram[k]);
        printf("\n");
    }
    printf("best: %s, %s; first mismatches (g, u, card, rule, exact g*u+g):\n", mode_names[best / 2],
           (best & 1) ? "two roundings" : "one rounding");
    for (size_t i = 0, shown = 0; i < n && shown < 12; i++) {
        const uint32_t want = apply((int)best, w[i][0], w[i][1], w[i][0]);

        if (want != w[i][2]) {
            printf("  %08x %08x  card %08x  rule %08x  exact %.17g  (card - rule %d ulp)\n", w[i][0], w[i][1], w[i][2],
                   want, (double)f_of(w[i][0]) * (double)f_of(w[i][1]) + (double)f_of(w[i][0]),
                   (int)((int32_t)w[i][2] - (int32_t)want));
            shown++;
        }
    }
    free(w);
    return 0;
}
