/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_pattern.h
 * @brief The memory test patterns: one definition for the device kernels and the host checks.
 * @status complete
 * @issues none
 * @todo none
 *
 * Every pattern is a pure function of (mode, a, b, word index), so a check kernel recomputes the
 * expected word instead of keeping a second copy of memory, and the host recomputes it to inject a
 * fault or to explain a mismatch. The word index is global over the test region (chunk base word +
 * index in the chunk), so a pattern does not restart at every chunk; mismatch records carry it too.
 *
 *   GH_PAT_CONST  a                                   (solid patterns, moving inversions)
 *   GH_PAT_WALK   rotl(1, (idx + a) & 31) ^ b         (walking 1s: b = 0; walking 0s: b = ~0)
 *   GH_PAT_ADDR   (lo32(idx) ^ hi32(idx) * 0x9E3779B9) ^ b   (own address; b = ~0 inverts)
 *   GH_PAT_RAND   gh_hash(a, idx) ^ b                 (seeded random; seed = a)
 */

#ifndef GH_PATTERN_H
#define GH_PATTERN_H

#ifdef __CUDACC__
#define GH_HD __host__ __device__ __forceinline__
typedef unsigned int gh_u32;
typedef unsigned long long gh_u64;
#else
#include <stdint.h>
#define GH_HD static inline
typedef uint32_t gh_u32;
typedef uint64_t gh_u64;
#endif

enum { GH_PAT_CONST = 0, GH_PAT_WALK = 1, GH_PAT_ADDR = 2, GH_PAT_RAND = 3 };

/* murmur3 fmix32: a bijection, so distinct inputs never collide within one 32-bit half. */
GH_HD gh_u32 gh_fmix32(gh_u32 h)
{
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

/* Seeded random word for index idx (counter-based: no state between words). */
GH_HD gh_u32 gh_hash(gh_u32 seed, gh_u64 idx)
{
    gh_u32 lo = (gh_u32)idx, hi = (gh_u32)(idx >> 32);
    return gh_fmix32(lo ^ gh_fmix32(hi ^ seed ^ 0x6a09e667u));
}

GH_HD gh_u32 gh_pattern(gh_u32 mode, gh_u32 a, gh_u32 b, gh_u64 idx)
{
    switch (mode) {
    case GH_PAT_WALK:
        return (1u << ((gh_u32)(idx + a) & 31u)) ^ b;
    case GH_PAT_ADDR:
        return ((gh_u32)idx ^ ((gh_u32)(idx >> 32) * 0x9E3779B9u)) ^ b;
    case GH_PAT_RAND:
        return gh_hash(a, idx) ^ b;
    default:
        return a;
    }
}

#endif /* GH_PATTERN_H */
