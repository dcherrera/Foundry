/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_match_search.c
 * @brief  Match mode candidate search (encoder only): random-projection sketches of unit vectors
 *         and, per target unit, the pool units with the largest |sketch dot| (see ingot_match.h).
 *
 * @status Active
 * @issues None
 * @todo   None
 *
 * Nothing here is part of the format: the search only proposes candidates, and the plan keeps
 * what codes smallest. Sketches are int16 so the dot products run as 16-bit multiply-adds
 * (SSE2 pmaddwd, NEON vmlal, SME2 smopa; scalar elsewhere); every path gives the same integer
 * sums, so every path gives the same candidate lists.
 */
#include "ingot_match.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* SME2 path (int16 outer products into ZA): clang on AArch64 macOS or Linux, chosen at run time. */
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__clang__) && __clang_major__ >= 18 && \
    (defined(__APPLE__) || defined(__linux__)) && defined(__has_include)
#if __has_include(<arm_sme.h>)
#define SEARCH_SME 1
#include <arm_sme.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sys/auxv.h>
#endif
#endif
#endif

#include "ingot/core/ingot_bf16.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_parallel.h"

enum {
    DIM = INGOT_MATCH_SKETCH_DIM,
    VEC = 4,             /* floats per vector register (projection) */
    TARGET_TILE = 64,    /* target units per work item */
    NO_SOURCE = 0xFF,
    QUANT_ONE = 256,     /* a unit-variance sketch coordinate -> 256 */
    QUANT_MAX = 2047,    /* clip at 8 sigma: |sum| < DIM * 2047^2 < 2^31 */
};

typedef float v4f __attribute__((vector_size(16)));

/* Sign bits (dimensions 64 word .. 64 word + 63, channel h) of the fixed projection: the
 * splitmix64 finalizer of (h, word), so every bit is a well-mixed function of the channel (a
 * linear xorshift of h K left low bits periodic in h and the sketch blind to structured rows). */
static uint64_t sign_word(uint64_t h, uint32_t word) {
    uint64_t x = h * 0x9E3779B97F4A7C15ull + ((uint64_t)word + 1) * 0xD1B54A32D192ED03ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

/* Sign patterns of 4 dimensions (bit k set: dimension k is +1). */
static v4f sign_pattern(unsigned bits) {
    v4f p;
    for (int k = 0; k < VEC; k++)
        p[k] = (bits >> k) & 1 ? 1.0f : -1.0f;
    return p;
}

typedef struct {
    const uint16_t *units;
    uint64_t len;
    int16_t *out;
    const uint8_t *signs; /* [len][DIM / 8]: bit d of row h = sign of dimension d */
    uint64_t n;
} sketch_job;

enum {
    SKETCH_BLOCK = 8, /* units per work block */
    SKETCH_SUB = 4,   /* units whose accumulators sit in registers together */
    SKETCH_VECS = 4,  /* accumulator vectors per unit in registers (16 dimensions) */
    SKETCH_SPAN = 512 /* channels per pass (unit values and sign rows stay in L1) */
};

/* Accumulate units [u0, u0 + nb) of one block: acc[k][i] = sum over channels h, in increasing h,
 * of value(k, h) * sign pattern(h, i). Products with +-1 are exact, so a lane's sum depends only
 * on that order; the loops below keep it while holding 16 accumulators in registers. */
static void sketch_block(const sketch_job *job, uint64_t u0, uint32_t nb, v4f *acc,
                         double *norm, float *vals) {
    v4f pat[16];
    for (unsigned b = 0; b < 16; b++)
        pat[b] = sign_pattern(b);
    uint64_t len = job->len;
    for (uint32_t k = 0; k < SKETCH_BLOCK; k++) {
        norm[k] = 0;
        for (uint64_t h = 0; h < len; h++) {
            float v = 0.0f;
            if (k < nb) {
                uint16_t w = job->units[(u0 + k) * len + h];
                v = (w & 0x7F80u) == 0x7F80u ? 0.0f : ingot_bf16_to_f32(w);
            }
            vals[k * len + h] = v;
            norm[k] += (double)v * v;
        }
    }
    memset(acc, 0, (size_t)SKETCH_BLOCK * (DIM / VEC) * sizeof(*acc));
    for (uint64_t h0 = 0; h0 < len; h0 += SKETCH_SPAN) {
        uint64_t h1 = len - h0 < SKETCH_SPAN ? len : h0 + SKETCH_SPAN;
        for (int i = 0; i < DIM / VEC; i += SKETCH_VECS)
            for (uint32_t k0 = 0; k0 < nb; k0 += SKETCH_SUB) {
                v4f a[SKETCH_SUB][SKETCH_VECS];
                for (int k = 0; k < SKETCH_SUB; k++)
                    for (int j = 0; j < SKETCH_VECS; j++)
                        a[k][j] = acc[(k0 + k) * (DIM / VEC) + i + j];
                for (uint64_t h = h0; h < h1; h++) {
                    const uint8_t *row = job->signs + h * (DIM / 8) + i / 2;
                    v4f p0 = pat[row[0] & 15], p1 = pat[row[0] >> 4];
                    v4f p2 = pat[row[1] & 15], p3 = pat[row[1] >> 4];
                    for (int k = 0; k < SKETCH_SUB; k++) {
                        float v = vals[(k0 + k) * len + h];
                        v4f vv = {v, v, v, v};
                        a[k][0] += vv * p0;
                        a[k][1] += vv * p1;
                        a[k][2] += vv * p2;
                        a[k][3] += vv * p3;
                    }
                }
                for (int k = 0; k < SKETCH_SUB; k++)
                    for (int j = 0; j < SKETCH_VECS; j++)
                        acc[(k0 + k) * (DIM / VEC) + i + j] = a[k][j];
            }
    }
}

static int sketch_chunk(void *ctx, size_t chunk) {
    sketch_job *job = ctx;
    uint64_t u0 = (uint64_t)chunk * TARGET_TILE;
    uint64_t u1 = u0 + TARGET_TILE < job->n ? u0 + TARGET_TILE : job->n;
    v4f *acc = malloc((size_t)SKETCH_BLOCK * (DIM / VEC) * sizeof(*acc));
    float *vals = malloc((size_t)SKETCH_BLOCK * (job->len ? job->len : 1) * sizeof(*vals));
    if (!acc || !vals) {
        free(acc);
        free(vals);
        return -INGOT_ENOMEM;
    }
    double norm[SKETCH_BLOCK];
    for (uint64_t b = u0; b < u1; b += SKETCH_BLOCK) {
        uint32_t nb = (uint32_t)(u1 - b < SKETCH_BLOCK ? u1 - b : SKETCH_BLOCK);
        sketch_block(job, b, nb, acc, norm, vals);
        /* coordinate d ~ N(0, 1) for a unit vector; dot / (256^2 DIM) estimates the cosine */
        for (uint32_t k = 0; k < nb; k++) {
            float scale = norm[k] > 0 ? (float)(QUANT_ONE / sqrt(norm[k])) : 0.0f;
            for (int d = 0; d < DIM; d++) {
                float q = nearbyintf(acc[k * (DIM / VEC) + d / VEC][d % VEC] * scale);
                q = q > QUANT_MAX ? QUANT_MAX : q < -QUANT_MAX ? -QUANT_MAX : q;
                job->out[(b + k) * DIM + d] = (int16_t)q;
            }
        }
    }
    free(acc);
    free(vals);
    return 0;
}

int ingot_match_sketch(const uint16_t *unit_major, uint64_t n, uint64_t unit_len, int threads,
                       int16_t *out) {
    uint8_t *signs = calloc((size_t)unit_len * (DIM / 8), 1);
    if (!signs)
        return -INGOT_ENOMEM;
    for (uint64_t h = 0; h < unit_len; h++)
        for (int d = 0; d < DIM; d++)
            if ((sign_word(h, (uint32_t)(d / 64)) >> (d % 64)) & 1)
                signs[h * (DIM / 8) + d / 8] |= (uint8_t)(1u << (d % 8));
    sketch_job job = {unit_major, unit_len, out, signs, n};
    int rc = ingot_parallel_for((size_t)((n + TARGET_TILE - 1) / TARGET_TILE), threads,
                                sketch_chunk, &job);
    free(signs);
    return rc;
}

/* ---- Dot products: four targets against POOL_STEP pool units ----
 *
 * out[j * 4 + k] = target k . pool unit j. Every partial sum is an exact int32, so the block shape
 * and summation order change speed only, never a score. Independent accumulators per (target,
 * unit) pair keep the multiply-add units busy instead of waiting on one chain. */

#if defined(__SSE2__)
enum { POOL_STEP = 2 }; /* 8 accumulators + 6 operands fit the 16 xmm registers */

static inline int32_t hsum(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

static inline __m128i load8(const int16_t *q) {
    return _mm_loadu_si128((const __m128i *)(const void *)q);
}

static void dot_block(const int16_t *t, const int16_t *const *p, int32_t *out) {
    __m128i s[POOL_STEP][4];
    for (int j = 0; j < POOL_STEP; j++)
        for (int k = 0; k < 4; k++)
            s[j][k] = _mm_setzero_si128();
    for (int i = 0; i < DIM; i += 8) {
        __m128i a = load8(t + i), b = load8(t + DIM + i);
        __m128i c = load8(t + 2 * DIM + i), d = load8(t + 3 * DIM + i);
        for (int j = 0; j < POOL_STEP; j++) {
            __m128i x = load8(p[j] + i);
            s[j][0] = _mm_add_epi32(s[j][0], _mm_madd_epi16(x, a));
            s[j][1] = _mm_add_epi32(s[j][1], _mm_madd_epi16(x, b));
            s[j][2] = _mm_add_epi32(s[j][2], _mm_madd_epi16(x, c));
            s[j][3] = _mm_add_epi32(s[j][3], _mm_madd_epi16(x, d));
        }
    }
    for (int j = 0; j < POOL_STEP; j++)
        for (int k = 0; k < 4; k++)
            out[j * 4 + k] = hsum(s[j][k]);
}
#elif defined(__ARM_NEON)
enum { POOL_STEP = 4 }; /* 16 accumulators + 8 operands of the 32 vector registers */

static inline int32x4_t mla8(int32x4_t s, int16x8_t x, int16x8_t y) {
    return vmlal_high_s16(vmlal_s16(s, vget_low_s16(x), vget_low_s16(y)), x, y);
}

static void dot_block(const int16_t *t, const int16_t *const *p, int32_t *out) {
    int32x4_t s[POOL_STEP][4];
    for (int j = 0; j < POOL_STEP; j++)
        for (int k = 0; k < 4; k++)
            s[j][k] = vdupq_n_s32(0);
    for (int i = 0; i < DIM; i += 8) {
        int16x8_t a = vld1q_s16(t + i), b = vld1q_s16(t + DIM + i);
        int16x8_t c = vld1q_s16(t + 2 * DIM + i), d = vld1q_s16(t + 3 * DIM + i);
        for (int j = 0; j < POOL_STEP; j++) {
            int16x8_t x = vld1q_s16(p[j] + i);
            s[j][0] = mla8(s[j][0], x, a);
            s[j][1] = mla8(s[j][1], x, b);
            s[j][2] = mla8(s[j][2], x, c);
            s[j][3] = mla8(s[j][3], x, d);
        }
    }
    for (int j = 0; j < POOL_STEP; j++)
        for (int k = 0; k < 4; k++)
            out[j * 4 + k] = vaddvq_s32(s[j][k]);
}
#else
enum { POOL_STEP = 2 };

static void dot_block(const int16_t *t, const int16_t *const *p, int32_t *out) {
    int32_t s[POOL_STEP * 4] = {0};
    for (int i = 0; i < DIM; i++)
        for (int j = 0; j < POOL_STEP; j++)
            for (int k = 0; k < 4; k++)
                s[j * 4 + k] += (int32_t)t[k * DIM + i] * p[j][i];
    memcpy(out, s, sizeof(s));
}
#endif

/* ---- Top-M search ---- */

typedef struct {
    const int16_t *target;
    uint64_t units;
    const ingot_match_pool *pool;
    uint32_t pool_count;
    ingot_match_candidates *cand;
    const int16_t *target_pack;            /* SME path only (else NULL): packed target groups */
    int16_t *pool_pack[INGOT_MATCH_MAX_SOURCES]; /* packed pool groups, per source */
} search_job;

/* Insert (score, source, index) into a unit's list (sorted descending by score). */
static void list_insert(int32_t *score, uint8_t *src, uint64_t *idx, uint32_t m, int32_t s,
                        uint8_t source, uint64_t index) {
    uint32_t at = m - 1;
    while (at > 0 && score[at - 1] < s) {
        score[at] = score[at - 1];
        src[at] = src[at - 1];
        idx[at] = idx[at - 1];
        at--;
    }
    score[at] = s;
    src[at] = source;
    idx[at] = index;
}

static void consider(const search_job *job, int32_t *best, uint64_t u0, uint64_t u,
                     const ingot_match_pool *pl, uint32_t s, uint64_t i, int32_t dot) {
    uint32_t m = job->cand->per_unit;
    int32_t a = dot < 0 ? -dot : dot;
    if (a > best[(u - u0) * m + m - 1] && (!pl->self || i < u))
        list_insert(best + (u - u0) * m, job->cand->source + u * m, job->cand->index + u * m, m,
                    a, (uint8_t)s, i);
}

/* Target units [u0, u1) (padded to a multiple of 4 with zero sketches) against every pool unit. */
static void score_tile(const search_job *job, const int16_t *tile, uint64_t u0, uint64_t u1,
                       int32_t *best) {
    uint64_t n = u1 - u0;
    for (uint32_t s = 0; s < job->pool_count; s++) {
        const ingot_match_pool *pl = &job->pool[s];
        uint64_t limit = pl->self ? (u1 < pl->units ? u1 : pl->units) : pl->units;
        for (uint64_t i = 0; i < limit; i += POOL_STEP) {
            /* a short last step repeats its last unit; the repeats are not considered */
            uint64_t step = limit - i < POOL_STEP ? limit - i : POOL_STEP;
            const int16_t *pv[POOL_STEP];
            for (uint64_t j = 0; j < POOL_STEP; j++)
                pv[j] = pl->sketch + (i + (j < step ? j : step - 1)) * DIM;
            for (uint64_t k = 0; k < n; k += 4) {
                int32_t dot[POOL_STEP * 4];
                dot_block(tile + k * DIM, pv, dot);
                /* per target, pool units in increasing order: the order the lists expect */
                for (uint64_t t = 0; t < 4 && k + t < n; t++)
                    for (uint64_t j = 0; j < step; j++)
                        consider(job, best, u0, u0 + k + t, pl, s, i + j, dot[j * 4 + t]);
            }
        }
    }
}


/* ---- SME2 path ----
 *
 * ZA holds four 16 x 16 int32 tiles: 64 targets (one target tile) against 16 pool units per
 * pass. smopa (2-way, int16) adds t[2k] p[2k] + t[2k+1] p[2k+1] to every tile cell, so sketches
 * are packed per group of 16 units as [k][unit][2] (k = dimension pair); a target tile packs its
 * four groups side by side per k ([k][group][unit][2]) so one 4-vector load feeds four smopa.
 * The dot products land in a 64 x (16 * groups) buffer; a max-|dot| test per 16 cells skips the
 * cells no list can take, and the rest go through consider() in the scalar path's order. */

#if defined(SEARCH_SME)
enum {
    SME_ROWS = 16,                  /* int32 tile rows at a 512-bit streaming vector length */
    SME_PAIRS = DIM / 2,            /* dimension pairs */
    SME_GROUP = DIM * SME_ROWS,     /* int16 values per packed group */
    SME_BATCH = 16,                 /* pool groups per streaming call */
    SME_SCAN = 16,                  /* cells per threshold test */
};
_Static_assert(TARGET_TILE == 4 * SME_ROWS, "one target tile = four ZA tiles");

__attribute__((target("sme"))) static uint64_t sme_words(void) { return svcntsw(); }

/* SME2 present, streaming vector length 512 bits, and not switched off by INGOT_NO_SME. */
static int sme_usable(void) {
    if (getenv("INGOT_NO_SME"))
        return 0;
    int have = 0;
#if defined(__APPLE__)
    int v = 0;
    size_t n = sizeof(v);
    have = sysctlbyname("hw.optional.arm.FEAT_SME2", &v, &n, NULL, 0) == 0 && v;
#elif defined(HWCAP2_SME2)
    have = (getauxval(AT_HWCAP2) & HWCAP2_SME2) != 0;
#endif
    return have && sme_words() == SME_ROWS;
}

/* Dot products of the packed target tile at tp with pool groups [0, groups) at pp:
 * out[t * 16 * groups + 16 * g + j] = target t . unit j of group g. */
__attribute__((target("sme2"))) __arm_new("za") __arm_locally_streaming static void sme_dots(
    const int16_t *tp, const int16_t *pp, uint64_t groups, int32_t *out) {
    const uint64_t cols = groups * SME_ROWS, v = 2 * SME_ROWS;
    svbool_t h = svptrue_b16(), w = svptrue_b32();
    for (uint64_t g = 0; g < groups; g++) {
        const int16_t *p = pp + g * SME_GROUP;
        svzero_za();
        svcount_t c = svptrue_c16();
        for (uint64_t k = 0; k < SME_PAIRS; k++) {
            svint16_t y = svld1_s16(h, p + k * v);
            svint16x4_t t = svld1_s16_x4(c, tp + k * 4 * v);
            svmopa_za32_s16_m(0, h, h, svget4_s16(t, 0), y);
            svmopa_za32_s16_m(1, h, h, svget4_s16(t, 1), y);
            svmopa_za32_s16_m(2, h, h, svget4_s16(t, 2), y);
            svmopa_za32_s16_m(3, h, h, svget4_s16(t, 3), y);
        }
        svint32_t z = svdup_n_s32(0);
        for (uint32_t r = 0; r < SME_ROWS; r++) {
            int32_t *o = out + r * cols + g * SME_ROWS;
            svst1_s32(w, o, svread_hor_za32_s32_m(z, w, 0, r));
            svst1_s32(w, o + SME_ROWS * cols, svread_hor_za32_s32_m(z, w, 1, r));
            svst1_s32(w, o + 2 * SME_ROWS * cols, svread_hor_za32_s32_m(z, w, 2, r));
            svst1_s32(w, o + 3 * SME_ROWS * cols, svread_hor_za32_s32_m(z, w, 3, r));
        }
    }
}

typedef struct {
    const int16_t *sketch;
    uint64_t units;
    uint64_t side; /* groups side by side per dimension pair: 1 (pool) or 4 (target tile) */
    int16_t *out;  /* zeroed; whole target tiles */
} pack_job;

enum { PACK_CHUNK = 1024 }; /* units per work item */

static int pack_chunk(void *ctx, size_t chunk) {
    const pack_job *job = ctx;
    uint64_t run = job->side * SME_ROWS; /* units per side-by-side run */
    for (uint64_t u = (uint64_t)chunk * PACK_CHUNK;
         u < job->units && u < ((uint64_t)chunk + 1) * PACK_CHUNK; u++) {
        uint64_t g = (u % run) / SME_ROWS;
        int16_t *o = job->out + (u / run) * job->side * SME_GROUP + g * 2 * SME_ROWS +
                     (u % SME_ROWS) * 2;
        const int16_t *x = job->sketch + u * DIM;
        for (uint64_t k = 0; k < SME_PAIRS; k++) {
            o[k * 2 * run] = x[2 * k];
            o[k * 2 * run + 1] = x[2 * k + 1];
        }
    }
    return 0;
}

/* Sketches [units][DIM] -> zero-padded packed groups (whole target tiles), or NULL. */
static int16_t *sme_pack(const int16_t *sketch, uint64_t units, uint64_t side, int threads) {
    uint64_t tiles = (units + TARGET_TILE - 1) / TARGET_TILE;
    int16_t *out = calloc((size_t)(tiles ? tiles : 1) * (TARGET_TILE / SME_ROWS) * SME_GROUP,
                          sizeof(*out));
    pack_job job = {sketch, units, side, out};
    size_t chunks = (size_t)((units + PACK_CHUNK - 1) / PACK_CHUNK);
    if (out && ingot_parallel_for(chunks, threads, pack_chunk, &job)) {
        free(out);
        out = NULL;
    }
    return out;
}

/* Largest |x[j]| of 16 values. */
static inline int32_t max_abs16(const int32_t *x) {
    int32x4_t a = vmaxq_s32(vabsq_s32(vld1q_s32(x)), vabsq_s32(vld1q_s32(x + 4)));
    int32x4_t b = vmaxq_s32(vabsq_s32(vld1q_s32(x + 8)), vabsq_s32(vld1q_s32(x + 12)));
    return vmaxvq_s32(vmaxq_s32(a, b));
}

/* Cells [0, valid) of the n target rows (row stride cols) for pool units base + j. */
static void consider_rows(const search_job *job, int32_t *best, uint64_t u0, uint64_t n,
                          const ingot_match_pool *pl, uint32_t s, uint64_t base,
                          uint64_t valid, const int32_t *out, uint64_t cols) {
    uint32_t m = job->cand->per_unit;
    for (uint64_t t = 0; t < n; t++) {
        const int32_t *row = out + t * cols;
        for (uint64_t j0 = 0; j0 < valid; j0 += SME_SCAN) {
            uint64_t end = valid - j0 < SME_SCAN ? valid : j0 + SME_SCAN;
            int32_t threshold = best[t * m + m - 1];
            int hit = 0;
            if (end - j0 == SME_SCAN)
                hit = max_abs16(row + j0) > threshold;
            else
                for (uint64_t j = j0; j < end; j++)
                    hit |= (row[j] < 0 ? -row[j] : row[j]) > threshold;
            for (uint64_t j = j0; hit && j < end; j++)
                consider(job, best, u0, u0 + t, pl, s, base + j, row[j]);
        }
    }
}

static int score_tile_sme(const search_job *job, uint64_t u0, uint64_t u1, int32_t *best) {
    int32_t *out = malloc((size_t)TARGET_TILE * SME_BATCH * SME_ROWS * sizeof(*out));
    if (!out)
        return -INGOT_ENOMEM;
    const int16_t *tp = job->target_pack + (u0 / SME_ROWS) * SME_GROUP; /* u0: a tile start */
    for (uint32_t s = 0; s < job->pool_count; s++) {
        const ingot_match_pool *pl = &job->pool[s];
        uint64_t limit = pl->self ? (u1 < pl->units ? u1 : pl->units) : pl->units;
        uint64_t groups = (limit + SME_ROWS - 1) / SME_ROWS;
        for (uint64_t g = 0; g < groups; g += SME_BATCH) {
            uint64_t nb = groups - g < SME_BATCH ? groups - g : SME_BATCH;
            uint64_t base = g * SME_ROWS, cols = nb * SME_ROWS;
            sme_dots(tp, job->pool_pack[s] + g * SME_GROUP, nb, out);
            consider_rows(job, best, u0, u1 - u0, pl, s, base,
                          limit - base < cols ? limit - base : cols, out, cols);
        }
    }
    free(out);
    return 0;
}
#endif /* SEARCH_SME */

static int search_chunk(void *ctx, size_t chunk) {
    search_job *job = ctx;
    uint32_t m = job->cand->per_unit;
    uint64_t u0 = (uint64_t)chunk * TARGET_TILE;
    uint64_t u1 = u0 + TARGET_TILE < job->units ? u0 + TARGET_TILE : job->units;
    int32_t *best = malloc((size_t)TARGET_TILE * m * sizeof(*best));
    int16_t *tile = calloc((size_t)TARGET_TILE * DIM, sizeof(*tile));
    if (!best || !tile) {
        free(best);
        free(tile);
        return -INGOT_ENOMEM;
    }
    memcpy(tile, job->target + u0 * DIM, (size_t)(u1 - u0) * DIM * sizeof(*tile));
    for (size_t i = 0; i < (size_t)TARGET_TILE * m; i++)
        best[i] = -1;
    for (uint64_t u = u0; u < u1; u++)
        for (uint32_t j = 0; j < m; j++)
            job->cand->source[u * m + j] = NO_SOURCE;
    int rc = 0;
#if defined(SEARCH_SME)
    if (job->target_pack)
        rc = score_tile_sme(job, u0, u1, best);
    else
#endif
        score_tile(job, tile, u0, u1, best);
    free(best);
    free(tile);
    return rc;
}

int ingot_match_search(const int16_t *target_sketch, uint64_t units,
                       const ingot_match_pool *pool, uint32_t pool_count, int threads,
                       ingot_match_candidates *cand) {
    if (!cand || !cand->per_unit || (pool_count && !pool) ||
        pool_count > INGOT_MATCH_MAX_SOURCES)
        return -INGOT_EINVAL;
    search_job job = {target_sketch, units, pool, pool_count, cand, NULL, {NULL}};
    int rc = 0;
#if defined(SEARCH_SME)
    if (sme_usable()) {
        int16_t *target_pack = sme_pack(target_sketch, units, TARGET_TILE / SME_ROWS, threads);
        rc = target_pack ? 0 : -INGOT_ENOMEM;
        for (uint32_t s = 0; !rc && s < pool_count; s++) {
            job.pool_pack[s] = sme_pack(pool[s].sketch, pool[s].units, 1, threads);
            rc = job.pool_pack[s] ? 0 : -INGOT_ENOMEM;
        }
        job.target_pack = target_pack;
    }
#endif
    if (!rc)
        rc = ingot_parallel_for((size_t)((units + TARGET_TILE - 1) / TARGET_TILE), threads,
                                search_chunk, &job);
    free((void *)job.target_pack);
    for (uint32_t s = 0; s < pool_count; s++)
        free(job.pool_pack[s]);
    return rc;
}
