/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/** @file test_ingot_exact.c
 *  @brief Exact integer references for the v7 Q8_0 scale, given-base and grid rules.
 */
#include <stdint.h>
#include <string.h>

#include "lib/test.h"
#include "ingot/codec/ingot_q8.h"
#include "ingot/codec/ingot_q8grid.h"

__extension__ typedef unsigned __int128 wide;
typedef struct { int bits, bias; } format;
typedef struct { uint64_t m; int e; } dyadic; /* m * 2^e */
static const format bf16 = {7, 127}, fp16 = {10, 15}, f32 = {23, 127};
enum { INF16 = 0x7c00, INF32 = 0x7f800000 };
static unsigned checks;

#define CHECK(expected, actual) do { ++checks; ASSERT_INT_EQ(expected, actual); } while (0)

static dyadic magnitude(uint32_t bits, format f) {
    unsigned unit = 1u << f.bits;
    int e = (int)(bits >> f.bits);
    return (dyadic){bits % unit + (e ? unit : 0), (e ? e : 1) - f.bias - f.bits};
}

/* Round num/den * 2^e. At most two 24-bit significands enter a product and
 * den is positive and at most 24 bits. Normalizing to [1,2) brings the smaller
 * operand to at most 49 bits. Adding at most 23 fraction bits or doubling a
 * remainder therefore fits comfortably. Keep extreme powers in the exponent. */
static uint32_t encode(wide num, wide den, int e, format f) {
    if (!num) return 0;
    while (num < den) {
        num *= 2;
        --e;
    }
    while (num >= 2 * den) {
        den *= 2;
        ++e;
    }
    if (e > f.bias) return (uint32_t)(2 * f.bias + 1) << f.bits;
    int shift = f.bits;
    if (e < 1 - f.bias) {
        shift -= 1 - f.bias - e;
        e = 1 - f.bias;
    }
    if (shift < -1) return 0; /* strictly below half the smallest subnormal */
    if (shift == -1) den *= 2;
    else num <<= shift;
    uint32_t m = (uint32_t)(num / den);
    wide twice = 2 * (num % den);
    if (twice > den || (twice == den && (m & 1))) ++m;
    /* A carry can promote a subnormal or round the largest binade to infinity. */
    return ((uint32_t)(e + f.bias - 1) << f.bits) + m;
}

static uint32_t scale32(uint16_t a) {
    dyadic x = magnitude(a, bf16);
    return encode(x.m, 127, x.e, f32);
}

static uint16_t narrow(uint32_t bits, format f) {
    dyadic x = magnitude(bits, f32);
    return (uint16_t)encode(x.m, 1, x.e, f);
}

static uint16_t first[65536];

static void test_scales(void) {
    int zero = 0, subnormal = 0, infinite = 0, distinct = 0;
    memset(first, 0xff, sizeof first);
    for (int a = 0; a < 0x7f80; ++a) {
        uint16_t d = narrow(scale32(a), fp16);
        if (first[d] == UINT16_MAX) {
            first[d] = a;
            ++distinct;
        }
        zero += a != 0 && !d;
        subnormal += d && d < 0x400;
        infinite += d == INF16;
        CHECK(d, ingot_q8_scale_of_amax(a));
    }
    CHECK(13950, zero);
    CHECK(1407, subnormal);
    CHECK(13442, infinite);
    CHECK(4352, distinct);
    CHECK(28288, 0x7f80 - distinct);
    for (int d = 0; d < 65536; ++d) {
        uint16_t a = UINT16_MAX;
        int rc = ingot_q8_amax_of_scale(d, &a);
        CHECK(first[d] == UINT16_MAX ? -1 : 0, rc);
        if (!rc) CHECK(first[d], a);
    }
}

/* All finite half magnitudes are integers in units of 2^-24, below 2^40.
 * Multiplying by |q| <= 128 and doubling still takes at most 48 bits. */
static uint64_t units(unsigned bits) {
    dyadic x = magnitude(bits & 0x7fff, fp16);
    return x.m << (x.e + 24);
}

static int given_direct(int q, unsigned b, unsigned t) {
    if (b == t || (b & 0x7fff) >= INF16 || (t & 0x7fff) >= INF16) return q;
    uint64_t den = units(t);
    if (!den) return 0;
    uint64_t num = abs(q) * units(b);
    uint64_t r = num / den + (2 * (num % den) >= den);
    int result = r > 127 ? 127 : (int)r;
    if ((b ^ t) & 0x8000) result = -result;
    return q < 0 ? -result : result;
}

static int given_shift(int q, unsigned b, unsigned t) {
    int eb = (b & 0x7fff) >> 10, et = (t & 0x7fff) >> 10;
    if (b == t || !q || eb == 31 || et == 31) return q;
    uint64_t num = abs(q) * ((b & 1023) + (eb ? 1024 : 0));
    uint64_t den = (t & 1023) + (et ? 1024 : 0);
    if (!num || !den) return 0;
    int shift = (eb ? eb : 1) - (et ? et : 1);
    int result = 127;
    if (shift <= 20) {
        if (shift > 0) num <<= shift;
        else den <<= -shift;
        uint64_t r = (2 * num + den) / (2 * den);
        if (r < 127) result = (int)r;
    }
    return (q < 0) != !!((b ^ t) & 0x8000) ? -result : result;
}

/* MT19937 with the single-word array seed used by Random(777001).
 * All state operations wrap modulo 2^32. */
enum { N = 624 };
static uint32_t mt[N];
static unsigned index_mt;

static void seed_mt(void) {
    mt[0] = 19650218;
    for (unsigned i = 1; i < N; ++i)
        mt[i] = 1812433253u * (mt[i-1] ^ (mt[i-1] >> 30)) + i;
    unsigned i = 1;
    for (unsigned k = 0; k < 2 * N - 1; ++k) {
        uint32_t x = mt[i-1] ^ (mt[i-1] >> 30);
        if (k < N) mt[i] = (mt[i] ^ (x * 1664525u)) + 777001u;
        else mt[i] = (mt[i] ^ (x * 1566083941u)) - i;
        if (++i == N) {
            mt[0] = mt[N-1];
            i = 1;
        }
    }
    mt[0] = 0x80000000u;
    index_mt = N;
}

static uint32_t next_mt(void) {
    if (index_mt == N) {
        for (unsigned i = 0; i < N; ++i) {
            uint32_t x = (mt[i] & 0x80000000u) | (mt[(i+1)%N] & 0x7fffffffu);
            mt[i] = mt[(i+397)%N] ^ (x >> 1) ^ ((x & 1) ? 0x9908b0dfu : 0);
        }
        index_mt = 0;
    }
    uint32_t x = mt[index_mt++];
    x ^= x >> 11;
    x ^= (x << 7) & 0x9d2c5680u;
    x ^= (x << 15) & 0xefc60000u;
    return x ^ (x >> 18);
}

static void compare(int q, unsigned b, unsigned t) {
    int p = given_direct(q, b, t);
    CHECK(p, given_shift(q, b, t));
    CHECK(p, ingot_q8_given_predict(q, b, t));
}

static void test_predictions(void) {
    static const uint16_t edges[] = {
        0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x3555, 0x3c00, 0xbc00,
        0x7bff, 0x7c00, 0xfc00, 0x7e00, 0x4000, 0x0200, 0x7800, 0x7bf0,
        0x0040, 0x0100, 0x2c00, 0x6c00, 0x0c00, 0x3556, 0xfbff, 0x0401,
        0x07ff, 0x3bff
    };
    enum { count = sizeof edges / sizeof edges[0] };
    int distinct = 0;
    for (int i = 0; i < count; ++i) {
        int j = 0;
        while (j < i && edges[j] != edges[i]) ++j;
        distinct += j == i;
    }
    CHECK(27, distinct);
    for (int i = 0; i < count; ++i) {
        CHECK(-128, given_direct(-128, edges[i], edges[i]));
        for (int j = 0; j < count; ++j)
            for (int q = -128; q < 128; ++q) {
                compare(q, edges[i], edges[j]);
                if (__ft_current_failed) return;
            }
    }
    seed_mt();
    for (int i = 0; i < 40000; ++i) {
        int q;
        do { q = (int)(next_mt() >> 23); } while (q >= 256);
        unsigned b = next_mt() >> 16;
        unsigned t = next_mt() >> 16;
        compare(q - 128, b, t);
        if (__ft_current_failed) return;
    }
}

static uint16_t weight(uint32_t t, unsigned s, unsigned m) {
    static const unsigned twice_value[] = {0, 1, 2, 3, 4, 6, 8, 12};
    dyadic x = magnitude(t, f32);
    int e = s >> 3;
    unsigned scale = (s & 7) + (e ? 8 : 0);
    uint64_t num = x.m * scale * twice_value[m];
    return narrow(encode(num, 1, x.e + (e ? e : 1) - 11, f32), bf16);
}

static uint32_t reciprocal(uint32_t bits) {
    dyadic x = magnitude(bits, f32);
    return x.m ? encode(1, x.m, -x.e, f32) : INF32;
}

static uint64_t code(uint16_t a, uint32_t inverse) {
    dyadic x = magnitude(a, bf16), y = magnitude(inverse, f32);
    dyadic z = magnitude(encode(x.m * y.m, 1, x.e + y.e, f32), f32);
    /* Positive half ties round up. Even the largest candidate for the nonzero
     * scales is below 2^24 * 2^12 * 2^-15 = 2^21, so z.e must be negative. */
    if (z.e >= 0) abort();
    if (z.e < -24) return 0;
    return (z.m + (UINT64_C(1) << (-z.e - 1))) >> -z.e;
}

static void test_grid(void) {
    /* Adjacent S straddle the scale collapse and reciprocal overflow boundaries. */
    static const struct {
        uint32_t t;
        uint8_t s;
        uint16_t a;
        int scale, fit;
    } cases[] = {
        {0x4b000001, 34, 0x4af0, 0x7b8f, 1},
        {0x4b000001, 35, 0x4b04, INF16, 0},
        {0x00800000, 74, 0x02f0, -1, -1},
        {0x00800000, 75, 0x0304, 0, 0}
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        uint32_t t = cases[i].t;
        uint8_t s = cases[i].s;
        uint16_t a = cases[i].a;
        int scale = cases[i].scale;
        CHECK(a, weight(t, s, 7));
        uint32_t d = scale32(a), inverse = reciprocal(d);
        CHECK(scale < 0, inverse == INF32);
        if (inverse != INF32) {
            CHECK(scale, narrow(d, fp16));
            CHECK(127, code(a, inverse));
            uint16_t canonical = first[scale];
            if (scale == INF16) CHECK(0x4afe, canonical);
            uint32_t inv = scale ? reciprocal(scale32(canonical)) : 0;
            int matches = 0;
            for (unsigned sc = 1; sc < INGOT_Q8GRID_SCALES; ++sc)
                for (unsigned m = 1; m < 8; ++m)
                    matches |= code(weight(t, sc, m), inv) == 127;
            CHECK(cases[i].fit, matches);
        }

        ingot_q8grid_lut lut;
        _Static_assert(sizeof lut.t == sizeof t, "binary32 T");
        memcpy(&lut.t, &t, sizeof t);
        for (unsigned sc = 0; sc < INGOT_Q8GRID_SCALES; ++sc)
            for (unsigned m = 0; m < 8; ++m) lut.w[sc][m] = weight(t, sc, m);
        CHECK(a, lut.w[s][7]);
        uint8_t groups[2] = {s, 0}, values[32] = {7}, block[34] = {0};
        int rc = ingot_q8grid_rebuild(&lut, groups, values, block);
        CHECK(scale < 0 ? -1 : 0, rc);
        if (!rc) {
            uint8_t expected[34] = {(uint8_t)scale, (uint8_t)(scale >> 8), 127};
            for (unsigned j = 0; j < sizeof block; ++j) CHECK(expected[j], block[j]);
            CHECK(cases[i].fit, ingot_q8grid_fit_block(&lut, block, groups, values));
        }
    }
}

int main(void) {
    RUN_TEST(scales);
    RUN_TEST(grid);
    RUN_TEST(predictions);
    printf("  %u exact Q8_0 checks\n", checks);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
