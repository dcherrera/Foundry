/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_xxh64.c
 * @brief  XXH64, the hash behind the Zstandard content checksum (RFC 8878 §3.1.1: the low 32
 *         bits of XXH64 of the frame's content, seed 0).  Written from the published algorithm
 *         description: four 64-bit lanes over 32-byte stripes, merge, tail, avalanche.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_zstd_internal.h"

#define P1 0x9E3779B185EBCA87ULL
#define P2 0xC2B2AE3D27D4EB4FULL
#define P3 0x165667B19E3779F9ULL
#define P4 0x85EBCA77C2B2AE63ULL
#define P5 0x27D4EB2F165667C5ULL

static inline uint64_t rotl64(uint64_t x, unsigned r) { return (x << r) | (x >> (64 - r)); }

static inline uint64_t lane_round(uint64_t acc, uint64_t input)
{
    return rotl64(acc + input * P2, 31) * P1;
}

static inline uint64_t merge_lane(uint64_t acc, uint64_t lane)
{
    return (acc ^ lane_round(0, lane)) * P1 + P4;
}

uint64_t its_xxh64(const void *buf, size_t len, uint64_t seed)
{
    const uint8_t *p = buf, *end = p + len;
    uint64_t acc;

    if (len >= 32) {
        uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;

        for (; end - p >= 32; p += 32) {
            v1 = lane_round(v1, itz_rd64(p));
            v2 = lane_round(v2, itz_rd64(p + 8));
            v3 = lane_round(v3, itz_rd64(p + 16));
            v4 = lane_round(v4, itz_rd64(p + 24));
        }
        acc = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        acc = merge_lane(acc, v1);
        acc = merge_lane(acc, v2);
        acc = merge_lane(acc, v3);
        acc = merge_lane(acc, v4);
    } else {
        acc = seed + P5;
    }
    acc += (uint64_t)len;
    for (; end - p >= 8; p += 8)
        acc = rotl64(acc ^ lane_round(0, itz_rd64(p)), 27) * P1 + P4;
    if (end - p >= 4) {
        acc = rotl64(acc ^ (uint64_t)itz_rd32(p) * P1, 23) * P2 + P3;
        p += 4;
    }
    for (; p < end; p++)
        acc = rotl64(acc ^ *p * P5, 11) * P1;
    acc ^= acc >> 33;
    acc *= P2;
    acc ^= acc >> 29;
    acc *= P3;
    acc ^= acc >> 32;
    return acc;
}
