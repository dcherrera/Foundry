/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_encoder_math.c — accuracy of the deterministic exp / erf / erfc / GELU(erf) in
 * cuda_kernels/encoder_math.h against libm (host only, no GPU)
 *
 * The kernels and their C references share these functions, so bit-exactness between them
 * says nothing about accuracy; this test does. Bounds: exp within 4 double ulps over
 * [-708, 709]; erf within 2e-15 absolute over [-6, 6]; erfc within 1e-13 relative over
 * [2, 26]; GELU within 1 float ulp of libm's double GELU rounded to float, over every float
 * in [-12, 12] at a stride and a dense grid near 0.
 *
 * Red proof: build with -DFC_EM_RED=1 (an erf series one term short), 2 (a continued
 * fraction 40 levels shallower) or 3 (the expm1 series of tanh cut to 10 terms); each must
 * fail.
 *
 * Build: make test-encoder-math (compiled -fno-fast-math -ffp-contract=off).
 */

#if defined(FC_EM_RED) && FC_EM_RED == 1
#define FC_EM_ERF_TERMS 9
#endif
#if defined(FC_EM_RED) && FC_EM_RED == 2
#define FC_EM_ERFC_DEPTH 20
#endif
#if defined(FC_EM_RED) && FC_EM_RED == 3
#define FC_EM_EXPM1_TERMS 10
#endif

#include "lib/test.h"
#include "cuda_kernels/encoder_math.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static double ulps_between(double a, double b)
{
    if (a == b)
        return 0.0;
    double scale = fabs(b) > DBL_MIN ? fabs(b) * DBL_EPSILON : DBL_MIN * DBL_EPSILON;
    return fabs(a - b) / scale;
}

static int32_t float_ordinal(float f)
{
    int32_t i;
    memcpy(&i, &f, sizeof i);
    return i < 0 ? (int32_t)0x80000000 - i : i;
}

static void test_exp_accuracy(void)
{
    double worst = 0.0, worst_x = 0.0;
    for (double x = -708.0; x <= 709.0; x += 0.0137) {
        double u = ulps_between(fc_em_exp(x), exp(x));
        if (u > worst) { worst = u; worst_x = x; }
    }
    printf("  exp: worst %.2f ulp at x = %.4f\n", worst, worst_x);
    ASSERT_TRUE(worst <= 4.0);
    ASSERT_TRUE(fc_em_exp(0.0) == 1.0);
    ASSERT_TRUE(fc_em_exp(-800.0) == 0.0);
    ASSERT_TRUE(isinf(fc_em_exp(800.0)));
    ASSERT_TRUE(fc_em_exp(-740.0) > 0.0);   /* subnormal range kept */
}

static void test_erf_accuracy(void)
{
    double worst = 0.0, worst_z = 0.0;
    for (double z = -6.0; z <= 6.0; z += 0.000731) {
        double e = fabs(fc_em_erf(z) - erf(z));
        if (e > worst) { worst = e; worst_z = z; }
    }
    printf("  erf: worst %.3g absolute at z = %.5f\n", worst, worst_z);
    ASSERT_TRUE(worst <= 2e-15);
}

static void test_erfc_tail_accuracy(void)
{
    double worst = 0.0, worst_z = 0.0;
    for (double z = 2.0; z <= 26.0; z += 0.00117) {
        double ref = erfc(z);
        double e = fabs(fc_em_erfc(z) - ref) / ref;
        if (e > worst) { worst = e; worst_z = z; }
    }
    printf("  erfc: worst %.3g relative at z = %.5f\n", worst, worst_z);
    ASSERT_TRUE(worst <= 1e-13);
}

static float gelu_libm(float x)
{
    return (float)(0.5 * (double)x * erfc(-(double)x * FC_EM_SQRT1_2));
}

static void check_gelu_at(float x, long *n, long *exact, int *worst)
{
    float got = fc_em_gelu_erf(x), ref = gelu_libm(x);
    int d = abs(float_ordinal(got) - float_ordinal(ref));
    if (d > *worst)
        *worst = d;
    if (d == 0)
        (*exact)++;
    (*n)++;
}

static void test_gelu_accuracy(void)
{
    long n = 0, exact = 0;
    int worst = 0;
    for (float x = -12.0f; x <= 12.0f; x = nextafterf(x, INFINITY)) {
        check_gelu_at(x, &n, &exact, &worst);
        for (int s = 0; s < 4093 && x <= 12.0f; s++)
            x = nextafterf(x, INFINITY);   /* stride through the floats */
    }
    for (float x = -1e-3f; x <= 1e-3f; x += 1.37e-7f)
        check_gelu_at(x, &n, &exact, &worst);
    printf("  gelu: %ld points, %.4f%% exactly libm's rounding, worst %d ulp\n", n,
           100.0 * (double)exact / (double)n, worst);
    ASSERT_TRUE(worst <= 1);
    ASSERT_TRUE(fc_em_gelu_erf(0.0f) == 0.0f);
    ASSERT_TRUE(fc_em_gelu_erf(-30.0f) == -0.0f || fc_em_gelu_erf(-30.0f) == 0.0f);
    ASSERT_TRUE(fc_em_gelu_erf(30.0f) == 30.0f);
}

static void test_tanh_accuracy(void)
{
    double worst = 0.0, worst_x = 0.0;
    for (double x = -25.0; x <= 25.0; x += 0.000913) {
        double u = ulps_between(fc_em_tanh(x), tanh(x));
        if (u > worst) { worst = u; worst_x = x; }
    }
    for (double x = -1e-6; x <= 1e-6; x += 1.37e-10) {   /* the series near 0 */
        double u = ulps_between(fc_em_tanh(x), tanh(x));
        if (u > worst) { worst = u; worst_x = x; }
    }
    printf("  tanh: worst %.2f ulp at x = %.6g\n", worst, worst_x);
    ASSERT_TRUE(worst <= 4.0);
    long n = 0, exact = 0;
    int worst_f = 0;
    for (float x = -12.0f; x <= 12.0f; x = nextafterf(x, INFINITY)) {
        int d = abs(float_ordinal(fc_em_tanhf(x)) - float_ordinal((float)tanh((double)x)));
        if (d > worst_f)
            worst_f = d;
        exact += d == 0;
        n++;
        for (int s = 0; s < 4093 && x <= 12.0f; s++)
            x = nextafterf(x, INFINITY);
    }
    printf("  tanhf: %ld points, %.4f%% exactly libm's rounding, worst %d ulp\n", n,
           100.0 * (double)exact / (double)n, worst_f);
    ASSERT_TRUE(worst_f <= 1);
    ASSERT_TRUE(fc_em_tanhf(30.0f) == 1.0f && fc_em_tanhf(-30.0f) == -1.0f);
    ASSERT_TRUE(fc_em_tanhf(0.0f) == 0.0f);
}

int main(void)
{
    printf("encoder_math accuracy\n");
    RUN_TEST(exp_accuracy);
    RUN_TEST(erf_accuracy);
    RUN_TEST(erfc_tail_accuracy);
    RUN_TEST(gelu_accuracy);
    RUN_TEST(tanh_accuracy);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
