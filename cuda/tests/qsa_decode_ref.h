/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file qsa_decode_ref.h
 * @brief CPU reference for the QSA decode kernels (cuda_kernels/qsa_decode.cu), fp32.
 *
 * The block indexer, selection and gated GQA of sparse attention with a block indexer,
 * written in the same order of operations as the CPU reference forward it gates against:
 * pooled key = RoPE(rms_norm(mean of the block's raw keys) * gamma, first position of the
 * block); score = sum over indexer heads of relu(q . k) / sqrt(dim); the budget highest
 * scores, equal scores to the lower block index; plus the tail tokens; a plain softmax over
 * the selected rows. Also the fp16 conversions and the Q4_0 row decode the kernels use, so a
 * reference can read exactly the KV values the device reads. Header-only (static functions).
 *
 * @status Used by test_qsa_decode.c.
 * @issues None
 * @todo None
 */
#ifndef QSA_DECODE_REF_H
#define QSA_DECODE_REF_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define QSA_REF_Q4_BLK 32
#define QSA_REF_Q4_BLK_BYTES 18

/* fp32 -> binary16 bits, round to nearest even (as __float2half_rn). */
static inline uint16_t qsa_ref_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x7f800000u)
        return (uint16_t)(sign | 0x7c00u | (absx > 0x7f800000u ? 0x200u : 0u));
    if (absx >= 0x477ff000u)
        return (uint16_t)(sign | 0x7c00u);
    if (absx < 0x38800000u) {
        /* subnormal half (or zero): value = absx_float / 2^-24, rounded to nearest even */
        const int shift = 126 - (int)(absx >> 23);
        if (shift > 24)
            return (uint16_t)sign;
        const uint32_t mant = (absx & 0x7fffffu) | 0x800000u;
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u)))
            half++;
        return (uint16_t)(sign | half);
    }
    uint32_t h = ((absx >> 13) - (112u << 10));
    const uint32_t rem = absx & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
        h++;
    return (uint16_t)(sign | h);
}

static inline float qsa_ref_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            float f = (float)mant * 5.9604644775390625e-8f; /* 2^-24 */
            memcpy(&x, &f, sizeof(x));
            x |= sign;
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

static inline float qsa_ref_round_f16(float f) {
    return qsa_ref_f16_to_f32(qsa_ref_f32_to_f16(f));
}

/* Element e of a Q4_0 row (scale binary16 little-endian, then 16 code bytes: low nibble
 * element j, high nibble element j + 16; code c decodes to (c - 8) * d). */
static inline float qsa_ref_q4_elem(const unsigned char *row, int e) {
    const unsigned char *blk = row + (e / QSA_REF_Q4_BLK) * QSA_REF_Q4_BLK_BYTES;
    const float d = qsa_ref_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
    const int local = e % QSA_REF_Q4_BLK, half = QSA_REF_Q4_BLK / 2;
    const int code = local < half ? (blk[2 + local] & 0xF) : (blk[2 + local - half] >> 4);
    return (float)(code - 8) * d;
}

#define QSA_REF_Q8_BLK 32
#define QSA_REF_Q8_BLK_BYTES 34

/* One row of n values (n % 32 == 0) as Q8_0 blocks (kv_format.cuh): amax, d = amax / 127,
 * id = d ? 1 / d : 0, code = roundf(x * id), d stored binary16 little-endian. */
static inline void qsa_ref_q8_row(const float *x, int n, unsigned char *out) {
    for (int b = 0; b < n / QSA_REF_Q8_BLK; b++) {
        const float *v = x + (size_t)b * QSA_REF_Q8_BLK;
        unsigned char *blk = out + (size_t)b * QSA_REF_Q8_BLK_BYTES;
        float amax = 0.0f;
        for (int j = 0; j < QSA_REF_Q8_BLK; j++)
            amax = fmaxf(amax, fabsf(v[j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = qsa_ref_f32_to_f16(d);
        blk[0] = (unsigned char)(dh & 0xffu);
        blk[1] = (unsigned char)(dh >> 8);
        for (int j = 0; j < QSA_REF_Q8_BLK; j++)
            blk[2 + j] = (unsigned char)(signed char)(int)roundf(v[j] * id);
    }
}

/* Element e of a Q8_0 row. */
static inline float qsa_ref_q8_elem(const unsigned char *row, int e) {
    const unsigned char *blk = row + (e / QSA_REF_Q8_BLK) * QSA_REF_Q8_BLK_BYTES;
    const float d = qsa_ref_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
    return (float)(signed char)blk[2 + e % QSA_REF_Q8_BLK] * d;
}

/* RMS norm of one head in place, times gamma. */
static inline void qsa_ref_head_norm(float *x, int d, const float *gamma, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < d; i++)
        ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = 0; i < d; i++)
        x[i] = x[i] * inv * gamma[i];
}

/* NeoX rotate-half on dims [0, rope_dim) at position pos with the caller's frequency table. */
static inline void qsa_ref_rope(float *x, int rope_dim, const float *freq, int pos) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; i++) {
        const float ang = (float)pos * freq[i];
        const float c = cosf(ang), s = sinf(ang), a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/* Pooled key of block b from the raw keys raw[t][dim]. With idx_f16 the raw keys and the
 * result are rounded to binary16, as an f16 indexer cache stores them. */
static inline void qsa_ref_pool_key(const float *raw, int b, int dim, int rope_dim, int cr,
                                    const float *gamma, const float *freq, float eps,
                                    int idx_f16, float *out) {
    for (int i = 0; i < dim; i++) {
        float acc = 0.0f;
        for (int j = 0; j < cr; j++)
            acc += idx_f16 ? qsa_ref_round_f16(raw[(size_t)(b * cr + j) * dim + i])
                           : raw[(size_t)(b * cr + j) * dim + i];
        out[i] = acc / (float)cr;
    }
    qsa_ref_head_norm(out, dim, gamma, eps);
    qsa_ref_rope(out, rope_dim, freq, b * cr);
    if (idx_f16)
        for (int i = 0; i < dim; i++)
            out[i] = qsa_ref_round_f16(out[i]);
}

/* Normed + roped indexer query of position p, in place over qi[n_head][dim]. */
static inline void qsa_ref_index_query(float *qi, int n_head, int dim, int rope_dim,
                                const float *gamma, const float *freq, float eps, int p) {
    for (int h = 0; h < n_head; h++) {
        qsa_ref_head_norm(qi + (size_t)h * dim, dim, gamma, eps);
        qsa_ref_rope(qi + (size_t)h * dim, rope_dim, freq, p);
    }
}

static inline float qsa_ref_score(const float *qi, const float *key, int n_head, int dim) {
    float s = 0.0f;
    for (int h = 0; h < n_head; h++) {
        float dot = 0.0f;
        for (int i = 0; i < dim; i++)
            dot += qi[(size_t)h * dim + i] * key[i];
        s += dot > 0.0f ? dot : 0.0f;
    }
    return s / sqrtf((float)dim);
}

static const float *qsa_ref_sort_scores;

/* Descending score, then ascending block index. */
static inline int qsa_ref_rank_cmp(const void *a, const void *b) {
    const int ia = *(const int *)a, ib = *(const int *)b;
    const float sa = qsa_ref_sort_scores[ia], sb = qsa_ref_sort_scores[ib];
    if (sa != sb)
        return sa > sb ? -1 : 1;
    return ia < ib ? -1 : 1;
}

/* Block ids ranked best first into order[n_blocks] (not thread-safe: static comparator
 * state). */
static inline void qsa_ref_rank(const float *scores, int n_blocks, int *order) {
    for (int b = 0; b < n_blocks; b++)
        order[b] = b;
    qsa_ref_sort_scores = scores;
    qsort(order, (size_t)n_blocks, sizeof(*order), qsa_ref_rank_cmp);
}

/* Attended token rows of position p given the selected block ids (ascending) — identity
 * on the exact shortcut. Returns the row count. */
static inline int qsa_ref_rows(int p, int cr, int budget_blocks, const int *sel_blocks, int *rows) {
    const int n_blocks = (p + 1) / cr;
    int n = 0;
    if (n_blocks <= budget_blocks) {
        for (int t = 0; t <= p; t++)
            rows[n++] = t;
        return n;
    }
    for (int k = 0; k < budget_blocks; k++)
        for (int j = 0; j < cr; j++)
            rows[n++] = sel_blocks[k] * cr + j;
    for (int t = n_blocks * cr; t <= p; t++)
        rows[n++] = t;
    return n;
}

/* Gated GQA over rows: k_rows/v_rows [n_rows][n_head_kv][hd] (already the values the
 * device reads), z the gate; out [n_head][hd]. w: n_rows floats of scratch. */
static inline void qsa_ref_attend(const float *q, const float *z, const float *k_rows,
                           const float *v_rows, int n_rows, int n_head, int n_head_kv, int hd,
                           float *w, float *out) {
    const int group = n_head / n_head_kv;
    const float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < n_head; h++) {
        const int g = h / group;
        float mx = -FLT_MAX;
        for (int j = 0; j < n_rows; j++) {
            const float *k = k_rows + ((size_t)j * n_head_kv + g) * hd;
            float dot = 0.0f;
            for (int i = 0; i < hd; i++)
                dot += q[(size_t)h * hd + i] * k[i];
            w[j] = dot * scale;
            mx = fmaxf(mx, w[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < n_rows; j++) {
            w[j] = expf(w[j] - mx);
            sum += w[j];
        }
        float *o = out + (size_t)h * hd;
        memset(o, 0, (size_t)hd * sizeof(*o));
        for (int j = 0; j < n_rows; j++) {
            const float *v = v_rows + ((size_t)j * n_head_kv + g) * hd;
            for (int i = 0; i < hd; i++)
                o[i] += (w[j] / sum) * v[i];
        }
        for (int i = 0; i < hd; i++)
            o[i] *= 1.0f / (1.0f + expf(-z[(size_t)h * hd + i]));
    }
}

#endif /* QSA_DECODE_REF_H */
