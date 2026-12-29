/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_inkling_preop.c
 * @brief kernels/ft_tt_inkling_preop.h against the CPU reference's own pre-op code (Pantheon inkling2_ops.c
 *   pn_ik_conv / pn_ik_clip / pn_ik_rmsnorm, copied below verbatim but for the names), bit for bit, on random
 *   inputs at Inkling's shapes: 128 channels a group, conv 4, static and dynamic taps, the history's oldest rows
 *   missing at positions 0-2, clips with and without a scale, the RMS norm. Built with -ffp-contract=off: the
 *   reference runs on an x86 host with no FMA, and a fused multiply-add here would be a different reference.
 *   A red: one conv weight off by 0.01 must change the output bits. The integer fp32 add / multiply (ftp_fadd,
 *   ftp_fmul) against this host's IEEE ones on random bit patterns of every class and on rounding / cancellation cases.
 * @status New 2026-12-18.
 * @issues None
 * @todo None
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../kernels/ft_tt_inkling_preop.h"
#include "ft_tt_test_report.h"

/* ---- the reference (inkling2_ops.c), renamed ---- */
static void ref_rmsnorm(const float *x, const float *w, int n, float eps, float *out) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)(x[i] * x[i]);
    const float scale = 1.0f / sqrtf((float)(sum / n) + eps);
    for (int i = 0; i < n; i++)
        out[i] = w ? (x[i] * scale) * w[i] : x[i] * scale;
}

static void ref_clip(float *v, const float *scale, int n, float thr) {
    double sum = 0.0;
    if (scale)
        for (int i = 0; i < n; i++)
            v[i] *= scale[i];
    for (int i = 0; i < n; i++)
        sum += (double)(v[i] * v[i]);
    const float inv = 1.0f / fmaxf(sqrtf((float)sum), thr);
    for (int i = 0; i < n; i++)
        v[i] = (v[i] * inv) * thr;
}

static void ref_conv(const float *cur, const float *w, float *hist, int conv, int channels, const float *taps,
                     int heads, float *out) {
    const int past = conv - 1, per_head = taps ? channels / heads : 1;
    const float scale = 1.0f / sqrtf((float)((taps ? 2 : 1) * conv + 1));
    for (int c = 0; c < channels; c++) {
        float acc = 0.0f;
        for (int k = 0; k < past; k++)
            acc += hist[(size_t)k * (size_t)channels + (size_t)c] * w[(size_t)c * (size_t)conv + (size_t)k];
        acc += cur[c] * w[(size_t)c * (size_t)conv + (size_t)past];
        if (taps) {
            const float *t = taps + (size_t)(c / per_head) * (size_t)conv;
            for (int lag = 0; lag < conv; lag++) {
                const float x = lag == 0 ? cur[c] : hist[(size_t)(past - lag) * (size_t)channels + (size_t)c];
                acc += x * t[lag];
            }
        }
        out[c] = (cur[c] + acc) * scale;
    }
    memmove(hist, hist + channels, (size_t)(past - 1) * (size_t)channels * sizeof(float));
    memcpy(hist + (size_t)(past - 1) * (size_t)channels, cur, (size_t)channels * sizeof(float));
}

/* ---- the test ---- */
#define CH 128
#define CONV 4
#define STEPS 6

static uint64_t g_state = 0x9E3779B97F4A7C15ull;
static float rnd(float scale) {
    g_state = g_state * 6364136223846793005ull + 1442695040888963407ull;
    return scale * ((float)((double)(g_state >> 11) / 9007199254740992.0) * 2.0f - 1.0f);
}
/* values the card sees: bf16 */
static float bfr(float scale) { return ftp_from_bf16(ftp_to_bf16(rnd(scale))); }

static int same(const float *a, const float *b, int n) {
    return memcmp(a, b, (size_t)n * sizeof(float)) == 0;
}

static void run(int taps_on, int red, int *conv_ok, int *red_moved) {
    float w[CH * CONV], wr[CH * CONV], taps[CONV], hist_ref[(CONV - 1) * CH] = {0}, ring[CONV - 1][CH];
    float cur[CH], a[CH], b[CH];

    for (int i = 0; i < CH * CONV; i++)
        w[i] = wr[i] = rnd(0.5f);
    if (red)
        wr[7] += 0.01f;
    for (int i = 0; i < CONV; i++)
        taps[i] = bfr(0.7f);
    *conv_ok = 1;
    *red_moved = 0;
    for (int p = 0; p < STEPS; p++) {
        const float *hist[CONV - 1];

        for (int c = 0; c < CH; c++)
            cur[c] = bfr(3.0f);
        /* the ring of the card: logical k = position p - 3 + k, physical (p + k) % 3, absent before 0 */
        for (int k = 0; k < CONV - 1; k++)
            hist[k] = p - (CONV - 1) + k >= 0 ? ring[(p + k) % (CONV - 1)] : NULL;
        ftp_conv(cur, wr, hist, CONV, CH, taps_on ? taps : NULL, b);
        ref_conv(cur, w, hist_ref, CONV, CH, taps_on ? taps : NULL, 1, a);
        memcpy(ring[p % (CONV - 1)], cur, sizeof(cur));
        if (red)
            *red_moved |= !same(a, b, CH);
        else
            *conv_ok &= same(a, b, CH);
    }
}

/* the integer fp64 path against the host's double, on sums of squares */
static int dsum_ok(void) {
    int ok = 1;
    for (int t = 0; t < 20000; t++) {
        const int n = 1 + t % 200;
        double ref = 0.0;
        uint64_t sum = 0u;
        float r, c;
        for (int i = 0; i < n; i++) {
            const float v = rnd(t % 7 == 0 ? 1e-20f : t % 3 ? 30.0f : 1e-3f);
            ref += (double)(v * v);
            sum = ftp_dadd(sum, ftp_widen(v * v));
        }
        r = (float)ref;
        c = ftp_narrow(sum);
        ok &= memcmp(&r, &c, sizeof(r)) == 0;
        r = (float)(ref / 128);
        c = ftp_narrow(ftp_dscale_down(sum, 7u));
        ok &= memcmp(&r, &c, sizeof(r)) == 0;
    }
    return ok;
}

static uint32_t g_x = 2463534242u;

static uint32_t xs32(void) {
    g_x ^= g_x << 13;
    g_x ^= g_x >> 17;
    g_x ^= g_x << 5;
    return g_x;
}

static float from_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* both NaN, or the same bits */
static int same_bits(float a, float b) {
    return (isnan(a) && isnan(b)) || memcmp(&a, &b, sizeof a) == 0;
}

/* n operand pairs: kind 0 any bits, 1 near exponents (cancellation, sticky), 2 a near the other's half-ulp ties,
 * 3 small exponents (results near subnormal); counts the mismatches of fadd and fmul */
static long fp32_ops(long n, int kind, long *bad_add, long *bad_mul) {
    *bad_add = *bad_mul = 0;
    for (long i = 0; i < n; i++) {
        uint32_t ua = xs32(), ub = xs32();
        float a, b;

        if (kind == 1)
            ub = (ub & 0x807FFFFFu) | ((((ua >> 23) & 0xFFu) + (xs32() % 5u) - 2u) & 0xFFu) << 23;
        if (kind == 2)
            ub = (ua & 0xFF800000u) - (((xs32() % 30u) + 1u) << 23) + (xs32() & 0x7Fu); /* few bits: ties */
        if (kind == 3)
            ua = (ua & 0x80FFFFFFu) & ~0x7E000000u, ub = (ub & 0x80FFFFFFu) & ~0x7E000000u;
        if (kind == 4) /* 13-bit significands: the product has 26, so a quarter are exact ties */
            ua = (ua & 0xFFFFF800u & ~0x40000000u) | 0x3C000000u, ub = (ub & 0xFFFFF800u & ~0x40000000u) | 0x3C000000u;
        a = from_bits(ua);
        b = from_bits(ub);
        *bad_add += !same_bits(ftp_fadd(a, b), a + b) + !same_bits(ftp_fadd(b, a), b + a);
        *bad_mul += !same_bits(ftp_fmul(a, b), a * b);
    }
    return n;
}

int main(void) {
    int ok, moved, clip_ok = 1, norm_ok = 1;
    float x[CH], y[CH], s[CH];

    ft_tt_test_step("Inkling pre-ops: the header against the CPU reference, bit for bit");
    run(0, 0, &ok, &moved);
    ft_tt_test_check("static conv, 6 positions (the history ring from empty)", ok, "");
    run(1, 0, &ok, &moved);
    ft_tt_test_check("static + dynamic taps (a global layer's K / V)", ok, "");
    run(1, 1, &ok, &moved);
    ft_tt_test_check("red: one weight off by 0.01 moves the output", moved, "");
    for (int t = 0; t < 200; t++) {
        const int n = t % 2 ? 16 : 128;
        const float thr = t % 3 ? 8.0f : 1.0f;

        for (int i = 0; i < n; i++)
            x[i] = y[i] = bfr(t % 5 ? 2.0f : 0.01f), s[i] = rnd(1.5f);
        ref_clip(x, t % 4 ? s : NULL, n, thr);
        ftp_clip(y, t % 4 ? s : NULL, (uint32_t)n, thr);
        clip_ok &= same(x, y, n);
        for (int i = 0; i < n; i++)
            x[i] = y[i] = bfr(4.0f);
        ref_rmsnorm(x, NULL, n, 1e-6f, x);
        ftp_rmsnorm(y, (uint32_t)n, 1e-6f);
        norm_ok &= same(x, y, n);
    }
    ft_tt_test_check("200 clips (128 and 16 wide, with and without a scale, both sides of the threshold)", clip_ok, "");
    ft_tt_test_check("200 RMS norms (no weight)", norm_ok, "");
    ft_tt_test_check("20,000 fp64 sums of squares narrowed (and / 128) equal the host's double", dsum_ok(), "");
    for (int kind = 0; kind < 5; kind++) {
        static const char *const what[] = {"any bit patterns", "near exponents (cancellation)", "half-ulp ties",
                                           "small exponents (subnormal results)", "short significands (product ties)"};
        char name[128];
        long ba, bm;
        const long n = fp32_ops(kind ? 4000000 : 20000000, kind, &ba, &bm);

        snprintf(name, sizeof name, "fp32 add / multiply on %ld %s: %ld / %ld differ from IEEE", n, what[kind], ba, bm);
        ft_tt_test_check(name, ba == 0 && bm == 0, "");
    }
    return ft_tt_test_finish();
}
