/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_match_search.c
 * @brief  The encoder's match search is exact across its fast paths: sketches equal a direct
 *         reference of the projection (special values, ragged sizes, 1 and 3 threads); candidate
 *         lists equal a brute-force reference (ties, self pool, ragged tiles) on every dot-product
 *         path (SME2 where present, and with INGOT_NO_SME); a planted encode (search, fit, payload)
 *         hashes to the value recorded from the build before the fast paths.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lib/test.h"
#include "ingot/codec/ingot_match.h"
#include "ingot/core/ingot_bf16.h"
#include "ingot/core/ingot_hash.h"
#include "ingot/tests/ingot_test_files.h"

enum { DIM = INGOT_MATCH_SKETCH_DIM };

/* ---- Sketch reference: the projection written directly, one unit and one dimension at a time
 * (channel order h = 0, 1, ...; the same order the codec keeps per lane). */

static uint64_t ref_sign_word(uint64_t h, uint32_t word) {
    uint64_t x = h * 0x9E3779B97F4A7C15ull + ((uint64_t)word + 1) * 0xD1B54A32D192ED03ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static void ref_sketch(const uint16_t *units, uint64_t n, uint64_t len, int16_t *out) {
    float *acc = malloc(DIM * sizeof(*acc));
    uint64_t word[DIM / 64];
    for (uint64_t u = 0; u < n; u++) {
        const uint16_t *x = units + u * len;
        double norm = 0;
        memset(acc, 0, DIM * sizeof(*acc));
        for (uint64_t h = 0; h < len; h++) {
            float v = (x[h] & 0x7F80u) == 0x7F80u ? 0.0f : ingot_bf16_to_f32(x[h]);
            norm += (double)v * v;
            for (int k = 0; k < DIM / 64; k++)
                word[k] = ref_sign_word(h, (uint32_t)k);
            for (int d = 0; d < DIM; d++)
                acc[d] += (word[d / 64] >> (d % 64)) & 1 ? v : -v;
        }
        float scale = norm > 0 ? (float)(256.0 / sqrt(norm)) : 0.0f;
        for (int d = 0; d < DIM; d++) {
            float q = nearbyintf(acc[d] * scale);
            q = q > 2047 ? 2047 : q < -2047 ? -2047 : q;
            out[u * DIM + d] = (int16_t)q;
        }
    }
    free(acc);
}

/* n units of length len: Gaussian times 2^(-12..11) (float sums then round, so their order
 * shows), with zeros, -0, inf, NaN and one all-zero unit. */
static uint16_t *special_units(uint64_t n, uint64_t len) {
    uint16_t *w = malloc((size_t)(n * len) * sizeof(*w));
    for (uint64_t i = 0; i < n * len; i++) {
        uint64_t r = test_next() % 100;
        w[i] = r == 0 ? 0x0000 : r == 1 ? 0x8000 : r == 2 ? 0x7F80 : r == 3 ? 0xFFC1
                                                  : ingot_f32_to_bf16((float)ldexp(0.02 * test_gauss(),
                                                                   (int)(test_next() % 24) - 12));
    }
    memset(w + (n / 2) * len, 0, (size_t)len * sizeof(*w));
    return w;
}

static void check_sketch(uint64_t n, uint64_t len, int threads) {
    uint16_t *w = special_units(n, len);
    int16_t *got = malloc((size_t)(n * DIM) * sizeof(*got));
    int16_t *want = malloc((size_t)(n * DIM) * sizeof(*want));
    ASSERT_INT_EQ(0, ingot_match_sketch(w, n, len, threads, got));
    ref_sketch(w, n, len, want);
    ASSERT_INT_EQ(0, memcmp(got, want, (size_t)(n * DIM) * sizeof(*got)));
    free(w);
    free(got);
    free(want);
}

static void test_sketch_matches_reference(void) {
    /* channels span two passes; units not a multiple of 8; enough values that a changed
     * summation order moves some int16 across a rounding boundary */
    check_sketch(437, 1000, 1);
    check_sketch(70, 7, 3);     /* tiny units; two target tiles */
    check_sketch(9, 1536, 3);
}

/* ---- Search reference: every pool unit in order (source, index), kept per target as the m
 * largest |dot| with earlier entries first among equals. */

static void ref_search(const int16_t *t, uint64_t units, const ingot_match_pool *pool,
                       uint32_t pool_count, uint32_t m, uint8_t *src, uint64_t *idx) {
    int32_t *score = malloc(m * sizeof(*score));
    for (uint64_t u = 0; u < units; u++) {
        for (uint32_t j = 0; j < m; j++)
            score[j] = -1, src[u * m + j] = 0xFF, idx[u * m + j] = 0;
        for (uint32_t s = 0; s < pool_count; s++)
            for (uint64_t i = 0; i < pool[s].units && (!pool[s].self || i < u); i++) {
                int64_t dot = 0;
                for (int d = 0; d < DIM; d++)
                    dot += (int64_t)t[u * DIM + d] * pool[s].sketch[i * DIM + d];
                int32_t a = (int32_t)(dot < 0 ? -dot : dot);
                if (a <= score[m - 1])
                    continue;
                uint32_t at = m - 1;
                for (; at > 0 && score[at - 1] < a; at--) {
                    score[at] = score[at - 1];
                    src[u * m + at] = src[u * m + at - 1];
                    idx[u * m + at] = idx[u * m + at - 1];
                }
                score[at] = a, src[u * m + at] = (uint8_t)s, idx[u * m + at] = i;
            }
    }
    free(score);
}

/* Sketch values in [-2047, 2047]; every 5th unit copies (or negates) an earlier one: equal
 * |dot| ties for the tie order. */
static int16_t *random_sketches(uint64_t n) {
    int16_t *x = malloc((size_t)(n * DIM) * sizeof(*x));
    for (uint64_t u = 0; u < n; u++)
        for (int d = 0; d < DIM; d++) {
            int16_t v = (int16_t)((int)(test_next() % 4095) - 2047);
            if (u % 5 == 4)
                v = (int16_t)((u % 2 ? -1 : 1) * x[(u - 3) * DIM + d]);
            x[u * DIM + d] = v;
        }
    return x;
}

static void search_equals_reference(const char *label) {
    const uint64_t U = 150, N0 = 333, N1 = 17;
    const uint32_t M = 8;
    int16_t *t = random_sketches(U), *p0 = random_sketches(N0), *p1 = random_sketches(N1);
    memcpy(p0 + 100 * DIM, t + 7 * DIM, DIM * sizeof(*t)); /* an exact partner */
    ingot_match_pool pool[3] = {{p0, N0, 0}, {p1, N1, 0}, {t, U, 1}};
    ingot_match_candidates got = {M, malloc(U * M), malloc(U * M * sizeof(uint64_t))};
    uint8_t *src = malloc(U * M);
    uint64_t *idx = malloc(U * M * sizeof(uint64_t));
    ASSERT_INT_EQ(0, ingot_match_search(t, U, pool, 3, 3, &got));
    ref_search(t, U, pool, 3, M, src, idx);
    int same = 1;
    for (uint64_t k = 0; k < U * M; k++)
        same &= got.source[k] == src[k] && (src[k] == 0xFF || got.index[k] == idx[k]);
    if (!same)
        printf("    %s: candidate lists differ from the reference\n", label);
    ASSERT_TRUE(same);
    ASSERT_TRUE(got.source[7 * M] == 0 && got.index[7 * M] == 100);
    free(t);
    free(p0);
    free(p1);
    free(got.source);
    free(got.index);
    free(src);
    free(idx);
}

static void test_search_matches_reference(void) {
    unsetenv("INGOT_NO_SME");
    search_equals_reference("default path");
    setenv("INGOT_NO_SME", "1", 1);
    search_equals_reference("INGOT_NO_SME");
    unsetenv("INGOT_NO_SME");
}

/* ---- Whole planted encode against the build before the fast paths ---- */

/* Hash of the payload below, recorded from the encoder before the fast sketch, search and fit
 * paths (threads 3). */
#define GOLDEN_PLANTED_HASH 3397065195160655223ull

static uint64_t planted_encode_hash(uint64_t *with_partners) {
    const uint64_t U = 200, H = 640, N0 = 300;
    test_rng = 0x5EED5EED12345678ull; /* independent of the tests before */
    uint16_t *d = malloc((size_t)(U * H) * 2), *s0 = malloc((size_t)(N0 * H) * 2);
    for (uint64_t i = 0; i < N0 * H; i++)
        s0[i] = ingot_f32_to_bf16((float)(0.03 * test_gauss()));
    for (uint64_t u = 0; u < U; u++) {
        uint64_t a = (u * 37) % N0, b = (u * 11 + 5) % N0;
        for (uint64_t h = 0; h < H; h++) {
            double v = 0.7 * ingot_bf16_to_f32(s0[a * H + h]) -
                       0.4 * ingot_bf16_to_f32(s0[b * H + h]) + 0.01 * test_gauss();
            if (u > 3 && u % 4 == 0)
                v += 0.5 * ingot_bf16_to_f32(d[(u - 3) * H + h]);
            d[u * H + h] = ingot_f32_to_bf16((float)v);
        }
    }
    ingot_match_input src[2] = {{0, INGOT_PREDICT_ROWS, N0, s0, s0, 0},
                                {INGOT_MATCH_SELF_REF, INGOT_PREDICT_ROWS, U, d, d, 1}};
    int16_t *sk0 = malloc((size_t)(N0 * DIM) * 2), *skd = malloc((size_t)(U * DIM) * 2);
    ingot_match_sketch(s0, N0, H, 3, sk0);
    ingot_match_sketch(d, U, H, 3, skd);
    ingot_match_pool pool[2] = {{sk0, N0, 0}, {skd, U, 1}};
    ingot_match_candidates cand = {32, malloc(U * 32), malloc(U * 32 * sizeof(uint64_t))};
    ingot_match_plan *plan = NULL;
    ingot_sink sink = {.fd = INGOT_SINK_MEMORY};
    int rc = ingot_match_search(skd, U, pool, 2, 3, &cand);
    if (!rc)
        rc = ingot_match_plan_create(INGOT_PREDICT_ROWS, U, H, d, d, src, 2, &cand, 3, &plan);
    if (!rc)
        rc = ingot_match_encode(plan, 3, &sink);
    uint64_t h = rc ? 0 : ingot_hash64(sink.mem, (size_t)sink.pos);
    *with_partners = 0;
    for (uint64_t u = 0; !rc && u < U; u++)
        *with_partners += ingot_match_plan_params(plan)->k[u] > 0;
    ingot_match_plan_free(plan);
    free(sink.mem);
    free(cand.source);
    free(cand.index);
    free(sk0);
    free(skd);
    free(d);
    free(s0);
    return h;
}

static void test_planted_encode_golden_hash(void) {
    uint64_t with = 0, h = planted_encode_hash(&with);
    ASSERT_TRUE(with > 150); /* the fit really chose partners */
    if (h != GOLDEN_PLANTED_HASH)
        printf("    hash %llu\n", (unsigned long long)h);
    ASSERT_TRUE(h == GOLDEN_PLANTED_HASH);
}

int main(void) {
    RUN_TEST(sketch_matches_reference);
    RUN_TEST(search_matches_reference);
    RUN_TEST(planted_encode_golden_hash);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
