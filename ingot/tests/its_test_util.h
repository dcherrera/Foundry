/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_test_util.h
 * @brief  Helpers shared by the IngotTS v2 tests and test tool: a CHECK macro, whole-file I/O, a
 *         deterministic document generator, block cutting at document ends, and hex.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef FOUNDRY_ITS_TEST_UTIL_H
#define FOUNDRY_ITS_TEST_UTIL_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef ITS_TEST_NO_CHECK   /* tools that only use the helpers below define it */
static int failures;

#define CHECK(cond, ...)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            failures++;                                                                            \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                            \
            printf(__VA_ARGS__);                                                                   \
            printf("\n");                                                                          \
        }                                                                                          \
    } while (0)
#endif

static inline uint8_t *its_test_read(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    uint8_t *p = NULL;
    long n = 0;

    *len = 0;
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (p = malloc((size_t)n + 1)) && fread(p, 1, (size_t)n, f) == (size_t)n) {
        *len = (size_t)n;
    } else {
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

static inline int its_test_write(const char *path, const void *buf, size_t len)
{
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(buf, 1, len, f) == len;

    if (f && fclose(f) != 0)
        ok = 0;
    return ok ? 0 : -1;
}

static inline uint64_t its_test_rand(uint64_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

/* n bytes of word-like documents; each ends with sep (sep 256: no separators, plain text). */
static inline void its_test_docs(uint8_t *buf, size_t n, uint64_t seed, int sep)
{
    static const char *const words[] = {"the", "shard", "block", "frame", "index", "of", "and",
                                        "decode", "ratio", "text", "data", "a", "to", "in",
                                        "dictionary", "window", "match", "literal", "offset"};
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    size_t i = 0, doc_left = 0;

    while (i < n) {
        if (doc_left == 0)
            doc_left = 40 + its_test_rand(&s) % 900;
        const char *w = words[its_test_rand(&s) % (sizeof(words) / sizeof(words[0]))];
        for (size_t k = 0; w[k] && i < n; k++)
            buf[i++] = (uint8_t)w[k];
        if (i < n)
            buf[i++] = (its_test_rand(&s) % 11 == 0) ? '\n' : ' ';
        doc_left = doc_left > 8 ? doc_left - 8 : 0;
        if (doc_left == 0 && sep != 256 && i < n)
            buf[i++] = (uint8_t)sep;
    }
    if (sep != 256 && n)
        buf[n - 1] = (uint8_t)sep;
}

/* Length of the next block: whole documents up to target bytes (at least one document). */
static inline size_t its_test_cut(const uint8_t *buf, size_t len, size_t target, int sep)
{
    size_t end = len < target ? len : target, last = 0;

    if (sep == 256)
        return end;
    for (size_t i = 0; i < end; i++)
        if (buf[i] == (uint8_t)sep)
            last = i + 1;
    if (last)
        return last;
    for (size_t i = end; i < len; i++)
        if (buf[i] == (uint8_t)sep)
            return i + 1;
    return len;
}

static inline void its_test_hex(const uint8_t *p, size_t n, char *out)
{
    static const char hex[] = "0123456789abcdef";

    for (size_t i = 0; i < n; i++) {
        out[2 * i] = hex[p[i] >> 4];
        out[2 * i + 1] = hex[p[i] & 15];
    }
    out[2 * n] = 0;
}

#endif /* FOUNDRY_ITS_TEST_UTIL_H */
