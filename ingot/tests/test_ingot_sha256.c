/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_sha256.c
 * @brief  SHA-256 as the stream decoder uses it (tt/convert/ft_sha256.c): the FIPS 180-4 example
 *         vectors and a 3 MiB message fed in uneven pieces, against digests from `shasum -a 256`.
 *         Built twice: the default build (the SHA-256 instructions on ARMv8) and with
 *         -DFT_SHA256_PORTABLE (the C rounds); both must give the same digests.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lib/test.h"
#include "tt/convert/ft_sha256.h"

static void check(const void *data, size_t n, const char *hex) {
    unsigned char d[FT_SHA256_BYTES];
    char got[2 * FT_SHA256_BYTES + 1];
    ft_sha256(data, n, d);
    ft_sha256_hex(d, got);
    ASSERT_STR_EQ(hex, got);
}

static void test_fips_vectors(void) {
    check("", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check("abc", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const char *two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    check(two, strlen(two), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    char *a = malloc(1000000);
    ASSERT_NOT_NULL(a);
    memset(a, 'a', 1000000);
    check(a, 1000000, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    free(a);
}

/* (3 << 20) + 37 bytes, b[i] = (i * 2654435761) >> 13, whole and in pieces of 1..300 bytes and
 * of whole blocks plus a tail: every split gives the shasum digest. */
static void test_long_message_any_split(void) {
    const size_t n = (3u << 20) + 37u;
    const char *want = "fa38174aed0d6d463efb0cfb047c7a7aff709a16e1231611b3f4cba632eb2ec8";
    unsigned char *b = malloc(n), d[FT_SHA256_BYTES];
    char got[2 * FT_SHA256_BYTES + 1];
    ASSERT_NOT_NULL(b);
    for (uint32_t i = 0; i < n; i++)
        b[i] = (unsigned char)((i * 2654435761u) >> 13);
    check(b, n, want);
    ft_sha256_ctx c;
    ft_sha256_init(&c);
    uint32_t rng = 7;
    for (size_t at = 0; at < n;) {
        rng = rng * 1664525u + 1013904223u;
        size_t step = 1 + (rng >> 8) % 300;
        step = step < n - at ? step : n - at;
        ft_sha256_update(&c, b + at, step);
        at += step;
    }
    ft_sha256_final(&c, d);
    ft_sha256_hex(d, got);
    ASSERT_STR_EQ(want, got);
    ft_sha256_init(&c);
    ft_sha256_update(&c, b, 5);
    ft_sha256_update(&c, b + 5, 64 * 1000);
    ft_sha256_update(&c, b + 5 + 64 * 1000, n - 5 - 64 * 1000);
    ft_sha256_final(&c, d);
    ft_sha256_hex(d, got);
    ASSERT_STR_EQ(want, got);
    free(b);
}

int main(void) {
#if defined(__ARM_FEATURE_SHA2) && !defined(FT_SHA256_PORTABLE)
    printf("  path: ARMv8 SHA-256 instructions\n");
#else
    printf("  path: portable C rounds\n");
#endif
    RUN_TEST(fips_vectors);
    RUN_TEST(long_message_any_split);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
