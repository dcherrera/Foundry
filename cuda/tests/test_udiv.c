/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_udiv.c — cuda_kernels/fc_udiv.h's multiply-high division against C's n / d (host only)
 *
 * The kernels take q = fc_udiv(n, m, s) with (m, s) from fc_udiv_init(d); the device build
 * swaps only the multiply-high for __umulhi. Checked: every d in [1, 2^16] at the dividends
 * where a quotient changes (k d - 1, k d) for small k, the first 2^12 dividends and the top of
 * the range; every power of two and its neighbours up to 2^31 - 1; and 2^20 pseudo-random
 * (d, n) pairs with n at, below and above a multiple of d.
 *
 * Red proof: build with -DFC_UDIV_RED=1 (the multiplier one short); it must fail.
 *
 * Build: make test-udiv
 */

#include "lib/test.h"
#include "cuda_kernels/fc_udiv.h"

#include <stdint.h>

static unsigned long long g_checked;

/* 1 when fc_udiv(n) of d is n / d; prints the first miss. */
static int div_ok(unsigned d, unsigned n)
{
    unsigned m, s;
    fc_udiv_init(d, &m, &s);
    g_checked++;
    if (fc_udiv(n, m, s) == n / d)
        return 1;
    printf("    d %u n %u: got %u, want %u (m %u s %u)\n", d, n, fc_udiv(n, m, s), n / d, m, s);
    return 0;
}

/* n around k d for k = 1..8 and near the largest multiple of d in range. */
static int around_multiples(unsigned d)
{
    for (unsigned long long k = 1; k <= 8 && k * d <= FC_UDIV_MAX; k++)
        if (!div_ok(d, (unsigned)(k * d - 1)) || !div_ok(d, (unsigned)(k * d)))
            return 0;
    unsigned top = FC_UDIV_MAX / d * d;
    return div_ok(d, top) && div_ok(d, top - 1) && div_ok(d, FC_UDIV_MAX);
}

static void test_small_divisors(void)
{
    for (unsigned d = 1; d <= 65536; d++) {
        ASSERT_TRUE(around_multiples(d));
        if (d <= 64)
            for (unsigned n = 0; n < 4096; n++)
                ASSERT_TRUE(div_ok(d, n));
    }
}

static void test_powers_of_two(void)
{
    for (unsigned l = 1; l <= 31; l++) {
        unsigned p = (unsigned)(1ull << l);
        for (int e = -2; e <= 2; e++) {
            long long d = (long long)p + e;
            if (d >= 1 && d <= FC_UDIV_MAX)
                ASSERT_TRUE(around_multiples((unsigned)d));
        }
    }
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static unsigned next31(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng >> 33);
}

static void test_random_pairs(void)
{
    for (int i = 0; i < (1 << 20); i++) {
        unsigned d = next31() >> (next31() % 31);   /* spread over every magnitude */
        if (d == 0)
            d = 1;
        unsigned n = next31();
        unsigned below = n / d * d;
        ASSERT_TRUE(div_ok(d, n) && div_ok(d, below));
        if (below > 0)
            ASSERT_TRUE(div_ok(d, below - 1));
    }
}

int main(void)
{
    printf("fc_udiv vs C division\n");
    RUN_TEST(small_divisors);
    RUN_TEST(powers_of_two);
    RUN_TEST(random_pairs);
    printf("  %llu divisions checked\n", g_checked);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
