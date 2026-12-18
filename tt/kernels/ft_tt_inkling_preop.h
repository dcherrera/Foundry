/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_inkling_preop.h
 * @brief Inkling 2's attention pre-ops for ONE KV group, in IEEE fp32 (fp64 for the norms' sums) in the CPU
 *   reference's exact operation order (Pantheon inkling2_ops.c pn_ik_conv / pn_ik_clip / pn_ik_rmsnorm and
 *   inkling2_forward.c attention()): the short convs on K and V (static taps + a global layer's dynamic taps), the
 *   K L2 clip, the V RMS norm, the q and relative-query clips with their per-channel scales, and tau on a global
 *   layer. Compiled by the data-movement kernel (soft-float: every op is libgcc's correctly rounded one) and by the
 *   host test, which holds it against the reference bit for bit. Pure: no I/O, no globals.
 * @status New 2026-12-18 (Inkling p150 plan 5.3: the pre-ops on the card).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_INKLING_PREOP_H
#define FT_TT_INKLING_PREOP_H

#include <stdint.h>

#ifndef FTP_INLINE
#define FTP_INLINE static inline
#endif

/** Correctly rounded sqrt of a non-negative float (IEEE round to nearest; sqrt has no ties). x = M 2^E with M an
 *  integer, E made odd so N = M 2^23 has its root S = floor(sqrt N) in [2^23, 2^24); S rounds up iff the remainder
 *  N - S^2 exceeds S. +0, negatives, inf and nan pass through (callers pass sums of squares). */
FTP_INLINE float ftp_sqrtf(float x)
{
    union { float f; uint32_t u; } v;
    uint64_t n, s, rem, bit;
    int32_t e;
    uint32_t m;

    v.f = x;
    if ((v.u & 0x7FFFFFFFu) == 0u || (v.u >> 31) != 0u || (v.u >> 23) == 0xFFu)
        return x;
    e = (int32_t)(v.u >> 23);
    m = v.u & 0x7FFFFFu;
    if (e == 0) { /* subnormal */
        e = 1;
        while ((m & 0x800000u) == 0u) {
            m <<= 1;
            e--;
        }
    } else {
        m |= 0x800000u;
    }
    e -= 150; /* x = m 2^e */
    if ((e & 1) == 0) {
        m <<= 1;
        e--;
    }
    n = (uint64_t)m << 23;
    s = 0u;
    rem = n;
    bit = (uint64_t)1 << 62;
    while (bit > rem)
        bit >>= 2;
    while (bit != 0u) {
        if (rem >= s + bit) {
            rem -= s + bit;
            s = (s >> 1) + bit;
        } else {
            s >>= 1;
        }
        bit >>= 2;
    }
    if (rem > s)
        s++;
    e = (e + 23) / 2 + 127;
    if (s == ((uint64_t)1 << 24)) {
        s >>= 1;
        e++;
    }
    v.u = ((uint32_t)e << 23) | ((uint32_t)s & 0x7FFFFFu);
    return v.f;
}

/* Variable 64-bit shifts on 32-bit halves: a data-movement image links no runtime for __lshrdi3 / __ashldi3. */
FTP_INLINE uint64_t ftp_shr64(uint64_t x, uint32_t n)
{
    const uint32_t lo = (uint32_t)x, hi = (uint32_t)(x >> 32);

    if (n == 0u)
        return x;
    if (n >= 64u)
        return 0u;
    if (n >= 32u)
        return (uint64_t)(hi >> (n - 32u));
    return ((uint64_t)(hi >> n) << 32) | (uint64_t)((lo >> n) | (hi << (32u - n)));
}

FTP_INLINE uint64_t ftp_shl64(uint64_t x, uint32_t n)
{
    const uint32_t lo = (uint32_t)x, hi = (uint32_t)(x >> 32);

    if (n == 0u)
        return x;
    if (n >= 64u)
        return 0u;
    if (n >= 32u)
        return (uint64_t)(lo << (n - 32u)) << 32;
    return ((uint64_t)((hi << n) | (lo >> (32u - n))) << 32) | (uint64_t)(lo << n);
}

/* ===== The norms' fp64 sums, as integer code (no fp64 runtime on a data-movement core) ======================
 * Only what the sums of squares need: every term is a non-negative float widened exactly, every addition is of two
 * non-negative finite doubles rounded to nearest even, the sum is divided only by a power of two (exact) and narrowed
 * to float rounded to nearest even. A double below 2^-1022 never occurs (the smallest term is a float square). */

/** A non-negative float widened to a double's bits, exactly. */
FTP_INLINE uint64_t ftp_widen(float f)
{
    union { float f; uint32_t u; } v;
    uint64_t m;
    int32_t e;

    v.f = f;
    if ((v.u & 0x7FFFFFFFu) == 0u)
        return 0u;
    e = (int32_t)(v.u >> 23);
    m = v.u & 0x7FFFFFu;
    if (e == 0) { /* subnormal float: normal double */
        e = 1;
        while ((m & 0x800000u) == 0u) {
            m <<= 1;
            e--;
        }
        m &= 0x7FFFFFu;
    }
    return ((uint64_t)(e - 127 + 1023) << 52) | (m << 29);
}

/** a + b for non-negative finite doubles' bits, round to nearest even. */
FTP_INLINE uint64_t ftp_dadd(uint64_t a, uint64_t b)
{
    const uint64_t hidden = (uint64_t)1 << 52, frac = hidden - 1u;
    uint64_t ma, mb, sum, lost;
    int32_t ea, eb, d;

    if (a < b) {
        sum = a;
        a = b;
        b = sum;
    }
    if (b == 0u)
        return a;
    ea = (int32_t)(a >> 52);
    eb = (int32_t)(b >> 52);
    ma = ((a & frac) | hidden) << 3; /* 3 guard bits */
    mb = ((b & frac) | hidden) << 3;
    d = ea - eb;
    if (d > 60)
        mb = 1u; /* sticky only */
    else if (d > 0) {
        lost = mb & (ftp_shl64(1u, (uint32_t)d) - 1u);
        mb = ftp_shr64(mb, (uint32_t)d) | (lost != 0u);
    }
    sum = ma + mb;
    if (sum >= (hidden << 4)) { /* carried past the hidden bit */
        sum = (sum >> 1) | (sum & 1u);
        ea++;
    }
    /* round to nearest even on the 3 guard bits */
    lost = sum & 7u;
    sum >>= 3;
    if (lost > 4u || (lost == 4u && (sum & 1u)))
        sum++;
    if (sum >= (hidden << 1)) {
        sum >>= 1;
        ea++;
    }
    return ((uint64_t)ea << 52) | (sum & frac);
}

/** d / 2^k, exact (no underflow at these magnitudes). */
FTP_INLINE uint64_t ftp_dscale_down(uint64_t d, uint32_t k)
{
    return d == 0u ? 0u : d - ((uint64_t)k << 52);
}

/** A non-negative finite double's bits narrowed to float, round to nearest even (subnormal results too). */
FTP_INLINE float ftp_narrow(uint64_t d)
{
    union { float f; uint32_t u; } v;
    const uint64_t frac = ((uint64_t)1 << 52) - 1u;
    uint64_t m, lost, half;
    int32_t e, shift;

    if (d == 0u) {
        v.u = 0u;
        return v.f;
    }
    e = (int32_t)(d >> 52) - 1023 + 127;
    m = (d & frac) | ((uint64_t)1 << 52);
    shift = 29; /* 53 -> 24 bits */
    if (e <= 0) { /* subnormal float */
        shift += 1 - e;
        e = 0;
    }
    if (shift > 63) {
        v.u = 0u;
        return v.f;
    }
    lost = m & (ftp_shl64(1u, (uint32_t)shift) - 1u);
    half = ftp_shl64(1u, (uint32_t)(shift - 1));
    m = ftp_shr64(m, (uint32_t)shift);
    if (lost > half || (lost == half && (m & 1u)))
        m++;
    if (e == 0) {
        v.u = (uint32_t)m; /* may round up into the smallest normal: the bits say so */
    } else {
        if (m == ((uint64_t)1 << 24)) {
            m >>= 1;
            e++;
        }
        v.u = ((uint32_t)e << 23) | ((uint32_t)m & 0x7FFFFFu);
    }
    return v.f;
}

FTP_INLINE float ftp_fmaxf(float a, float b)
{
    return a > b ? a : b;
}

/** bf16 bits -> float, exact. */
FTP_INLINE float ftp_from_bf16(uint16_t b)
{
    union { uint32_t u; float f; } v;

    v.u = (uint32_t)b << 16;
    return v.f;
}

/** float -> bf16 bits, round to nearest even (the host's ft_bf16_from_float on finite values). */
FTP_INLINE uint16_t ftp_to_bf16(float f)
{
    union { float f; uint32_t u; } v;

    v.f = f;
    return (uint16_t)((v.u + 0x7FFFu + ((v.u >> 16) & 1u)) >> 16);
}

/**
 * pn_ik_conv for `channels` channels of one group: hist[k] = the k-th oldest of the conv - 1 past inputs (NULL rows
 * are zeros), w [channels][conv], taps [conv] (lag 0 = cur) or NULL. out = (cur + acc) * 1 / sqrt((taps ? 2 : 1) *
 * conv + 1).
 */
FTP_INLINE void ftp_conv(const float *cur, const float *w, const float *const *hist, uint32_t conv,
                         uint32_t channels, const float *taps, float *out)
{
    const uint32_t past = conv - 1u;
    const float scale = 1.0f / ftp_sqrtf((float)((taps ? 2u : 1u) * conv + 1u));

    for (uint32_t c = 0; c < channels; c++) {
        float acc = 0.0f;

        for (uint32_t k = 0; k < past; k++)
            acc += (hist[k] ? hist[k][c] : 0.0f) * w[c * conv + k];
        acc += cur[c] * w[c * conv + past];
        if (taps)
            for (uint32_t lag = 0; lag < conv; lag++) {
                const float x = lag == 0u ? cur[c] : (hist[past - lag] ? hist[past - lag][c] : 0.0f);
                acc += x * taps[lag];
            }
        out[c] = (cur[c] + acc) * scale;
    }
}

/** pn_ik_clip: v *= scale (when not NULL), then v = (v * (1 / max(|v|, thr))) * thr, |v| from a double sum. */
FTP_INLINE void ftp_clip(float *v, const float *scale, uint32_t n, float thr)
{
    uint64_t sum = 0u;
    float inv;

    if (scale)
        for (uint32_t i = 0; i < n; i++)
            v[i] *= scale[i];
    for (uint32_t i = 0; i < n; i++)
        sum = ftp_dadd(sum, ftp_widen(v[i] * v[i]));
    inv = 1.0f / ftp_fmaxf(ftp_sqrtf(ftp_narrow(sum)), thr);
    for (uint32_t i = 0; i < n; i++)
        v[i] = (v[i] * inv) * thr;
}

/** pn_ik_rmsnorm with no weight: out = x * (1 / sqrt(mean(x^2) + eps)), the mean of a double sum. `n` a power of
 *  two (128, 16): the mean is then exact. */
FTP_INLINE void ftp_rmsnorm(float *x, uint32_t n, float eps)
{
    uint64_t sum = 0u;
    uint32_t log2n = 0u;
    float scale;

    while ((1u << log2n) < n)
        log2n++;
    for (uint32_t i = 0; i < n; i++)
        sum = ftp_dadd(sum, ftp_widen(x[i] * x[i]));
    scale = 1.0f / ftp_sqrtf(ftp_narrow(ftp_dscale_down(sum, log2n)) + eps);
    for (uint32_t i = 0; i < n; i++)
        x[i] = x[i] * scale;
}

#endif /* FT_TT_INKLING_PREOP_H */
