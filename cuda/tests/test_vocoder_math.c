/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_vocoder_math.c — accuracy of the deterministic sin / cos / atan2 / sigmoid / Mish in
 * cuda_kernels/vocoder_math.h against libm (host only, no GPU)
 *
 * The vocoder kernels and their C references share these functions, so bit-exactness
 * between them says nothing about accuracy; this test does. Bounds: sin and cos of turns
 * and sin of radians within 4 double ulps of libm's value or 2^-53 absolute near a zero
 * (|x| <= 1e5 radians); atan2 within 4 ulps over every quadrant; twiddles exact at the
 * quarter turns; sigmoidf, mishf and gelu_tanhf within 1 float ulp of libm's double result rounded to
 * float over [-30, 30] at a stride (Mish also out to 1e4).
 *
 * Red proof: build with -DFC_VM_RED=1 (atan without its half-angle reductions), 2 (sin's
 * Cody-Waite reduction without its low part), 3 (Mish without the x >= 20 cutoff) or 4
 * (GELU-tanh with 0.0447 for 0.044715); each must fail.
 *
 * Build: make test-vocoder-math (compiled -fno-fast-math -ffp-contract=off).
 */

#if defined(FC_VM_RED) && FC_VM_RED == 1
#define FC_VM_ATAN_HALVINGS 0
#endif

#include "lib/test.h"
#include "cuda_kernels/vocoder_math.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Error in double ulps of ref, with an absolute floor of 2^-53 (results near a zero). */
static double err_ulps(double got, double ref)
{
    if (got == ref)
        return 0.0;
    double scale = fabs(ref) * DBL_EPSILON;
    if (scale < DBL_EPSILON / 2.0)
        scale = DBL_EPSILON / 2.0;
    return fabs(got - ref) / scale;
}

/* libm sin and cos of 2 pi (hi + lo) with the argument carried in double-double, so the
 * reference is not limited by the rounding of 2 pi x itself. */
#define TWO_PI_HI 6.283185307179586232
#define TWO_PI_LO 2.4492935982947064e-16
static void ref_sincos_2pi(double hi, double lo, double *s, double *c)
{
    double a = TWO_PI_HI * hi;
    double a_lo = fma(TWO_PI_HI, hi, -a) + (TWO_PI_HI * lo + TWO_PI_LO * hi);
    *s = sin(a) + cos(a) * a_lo;
    *c = cos(a) - sin(a) * a_lo;
}

static int32_t float_ordinal(float f)
{
    int32_t i;
    memcpy(&i, &f, sizeof i);
    return i < 0 ? (int32_t)0x80000000 - i : i;
}

static void test_sincos_turns_accuracy(void)
{
    double worst = 0.0, worst_x = 0.0;
    for (double x = -40.0; x <= 40.0; x += 0.000317) {
        double s, c;
        fc_vm_sincos_turns(x, &s, &c);
        double xr = x - floor(x);   /* libm on the reduced turn: exact reduction */
        double rs, rc;
        ref_sincos_2pi(xr, 0.0, &rs, &rc);
        double u = fmax(err_ulps(s, rs), err_ulps(c, rc));
        if (u > worst) { worst = u; worst_x = x; }
    }
    printf("  sincos_turns: worst %.2f ulp at x = %.6f\n", worst, worst_x);
    ASSERT_TRUE(worst <= 4.0);
    double s, c;
    fc_vm_sincos_turns(0.5, &s, &c);
    ASSERT_TRUE(s == 0.0 && c == -1.0);
    fc_vm_sincos_turns(-0.25, &s, &c);
    ASSERT_TRUE(s == -1.0 && c == 0.0);
}

static void test_twiddles_exact(void)
{
    const int sizes[] = { 16, 20, 400, 512, 1920 };
    double worst = 0.0;
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
        int n = sizes[i];
        for (int m = -n; m < 2 * n; m++) {
            double c, s;
            fc_vm_twiddle(m, n, &c, &s);
            long long r = ((long long)m % n + n) % n;
            if (4 * r % n == 0) {   /* quarter turn: exact */
                int q = (int)(4 * r / n);
                const double ec[4] = { 1, 0, -1, 0 }, es[4] = { 0, 1, 0, -1 };
                ASSERT_TRUE(c == ec[q] && s == es[q]);
            }
            double hi = (double)r / (double)n, lo = fma(-hi, (double)n, (double)r) / (double)n;
            double rs, rc;
            ref_sincos_2pi(hi, lo, &rs, &rc);
            worst = fmax(worst, fmax(err_ulps(c, rc), err_ulps(s, rs)));
        }
    }
    printf("  twiddle: worst %.2f ulp\n", worst);
    ASSERT_TRUE(worst <= 4.0);
}

static void test_sin_radians_accuracy(void)
{
    double worst = 0.0, worst_x = 0.0;
    for (double x = -1.0e5; x <= 1.0e5; x += 1.37) {
        double u = err_ulps(fc_vm_sin(x), sin(x));
        if (u > worst) { worst = u; worst_x = x; }
    }
    for (double x = -7.0; x <= 7.0; x += 0.0000913) {
        double u = err_ulps(fc_vm_sin(x), sin(x));
        if (u > worst) { worst = u; worst_x = x; }
    }
    printf("  sin: worst %.2f ulp at x = %.6f\n", worst, worst_x);
    ASSERT_TRUE(worst <= 4.0);
    ASSERT_TRUE(fc_vm_sin(0.0) == 0.0);
    ASSERT_TRUE(isnan(fc_vm_sin(INFINITY)) && isnan(fc_vm_sin(NAN)));
    ASSERT_TRUE(fc_vm_sin(1e300) == 0.0);
    double s, c;
    fc_vm_sincos(2.5, &s, &c);
    ASSERT_TRUE(err_ulps(c, cos(2.5)) <= 4.0 && err_ulps(s, sin(2.5)) <= 4.0);
}

static void test_atan2_accuracy(void)
{
    double worst = 0.0, wy = 0.0, wx = 0.0;
    for (double y = -3.0; y <= 3.0; y += 0.0117) {
        for (double x = -3.0; x <= 3.0; x += 0.0131) {
            double u = err_ulps(fc_vm_atan2(y, x), atan2(y, x));
            if (u > worst) { worst = u; wy = y; wx = x; }
        }
    }
    for (double t = -1e-6; t <= 1e-6; t += 1.3e-9) {   /* near the axes */
        worst = fmax(worst, err_ulps(fc_vm_atan2(t, 1.0), atan2(t, 1.0)));
        worst = fmax(worst, err_ulps(fc_vm_atan2(1.0, t), atan2(1.0, t)));
        worst = fmax(worst, err_ulps(fc_vm_atan2(t, -1.0), atan2(t, -1.0)));
    }
    printf("  atan2: worst %.2f ulp (y %.4f, x %.4f)\n", worst, wy, wx);
    ASSERT_TRUE(worst <= 4.0);
    ASSERT_TRUE(fc_vm_atan2(0.0, 1.0) == 0.0 && fc_vm_atan2(0.0, 0.0) == 0.0);
    ASSERT_TRUE(fc_vm_atan2(0.0, -1.0) == atan2(0.0, -1.0));
    ASSERT_TRUE(fc_vm_atan2(-0.0, -1.0) == atan2(-0.0, -1.0));
    ASSERT_TRUE(fc_vm_atan2(1.0, 0.0) == atan2(1.0, 0.0));
}

static float sigmoid_libm(float x) { return (float)(1.0 / (1.0 + exp(-(double)x))); }
static float mish_libm(float x) { return (float)((double)x * tanh(log1p(exp((double)x)))); }

/* Worst float-ulp distance of f from ref over [lo, hi], striding through the floats. */
static int worst_float_ulps(float (*f)(float), float (*ref)(float), float lo, float hi,
                            int stride)
{
    int worst = 0;
    for (float x = lo; x <= hi; x = nextafterf(x, INFINITY)) {
        int d = abs(float_ordinal(f(x)) - float_ordinal(ref(x)));
        if (d > worst)
            worst = d;
        for (int s = 0; s < stride && x <= hi; s++)
            x = nextafterf(x, INFINITY);
    }
    return worst;
}

static void test_sigmoid_mish_accuracy(void)
{
    int ws = worst_float_ulps(fc_vm_sigmoidf, sigmoid_libm, -30.0f, 30.0f, 2047);
    int wm = worst_float_ulps(fc_vm_mishf, mish_libm, -30.0f, 30.0f, 2047);
    int wm_far = worst_float_ulps(fc_vm_mishf, mish_libm, 30.0f, 1.0e4f, 65521);
    printf("  sigmoidf worst %d ulp, mishf worst %d ulp (to 1e4: %d)\n", ws, wm, wm_far);
    ASSERT_TRUE(ws <= 1 && wm <= 1 && wm_far <= 1);
    ASSERT_TRUE(fc_vm_sigmoidf(0.0f) == 0.5f && fc_vm_mishf(0.0f) == 0.0f);
    ASSERT_TRUE(fc_vm_mishf(-1000.0f) == 0.0f);   /* -0 or +0 */
}

/* libm in the tanh form (cancels below about -4) and in the sigmoid form (does not). */
static float gelu_tanh_libm(float x)
{
    double d = (double)x;
    return (float)(0.5 * d * (1.0 + tanh(0.79788456080286535588 * (d + 0.044715 * d * d * d))));
}

static float gelu_sigmoid_libm(float x)
{
    double d = (double)x;
    return (float)(d / (1.0 + exp(-2.0 * 0.79788456080286535588 * (d + 0.044715 * d * d * d))));
}

/* 1 ulp from the tanh form on [-3, 30], from the sigmoid form on [-30, 30]. */
static void test_gelu_tanh_accuracy(void)
{
    int wt = worst_float_ulps(fc_vm_gelu_tanhf, gelu_tanh_libm, -3.0f, 30.0f, 2047);
    int ws = worst_float_ulps(fc_vm_gelu_tanhf, gelu_sigmoid_libm, -30.0f, 30.0f, 2047);
    printf("  gelu_tanhf worst %d ulp (tanh form, [-3, 30]), %d ulp (sigmoid form)\n", wt, ws);
    ASSERT_TRUE(wt <= 1 && ws <= 1);
    ASSERT_TRUE(fc_vm_gelu_tanhf(0.0f) == 0.0f && fc_vm_gelu_tanhf(100.0f) == 100.0f);
    ASSERT_TRUE(fc_vm_gelu_tanhf(-1000.0f) == 0.0f);   /* -0 */
}

int main(void)
{
    printf("vocoder_math accuracy\n");
    RUN_TEST(sincos_turns_accuracy);
    RUN_TEST(twiddles_exact);
    RUN_TEST(sin_radians_accuracy);
    RUN_TEST(atan2_accuracy);
    RUN_TEST(sigmoid_mish_accuracy);
    RUN_TEST(gelu_tanh_accuracy);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
