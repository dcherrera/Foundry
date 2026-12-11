/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_qsa_prefill.c
 * @brief Gate for the Qwen4 QSA prefill kernels (qsa_prefill.cu) and the GDN
 *        sigmoid output gate (fc_ssm_gated_norm_gate) against an fp32 CPU reference.
 *
 * The reference is the decode-order CPU path (one token per step, every query its own
 * selection): head_norm / rope_neox / pooling / scoring / "fewer than budget beat it"
 * selection / two-pass softmax attention, transcribed op for op from Pantheon's
 * qwen4exp_qsa.c with the two f16 roundings of the llama.cpp indexer cache (74e7f44: raw
 * keys before the block mean, pooled keys after RoPE), and pn_qwen35moe_gated_norm
 * (pn_vrms_norm_f32, double sum of squares) for the GDN gate. Inputs are synthetic
 * (fixed seed) at the tiny-model shape (indexer 2 x 32, budget 2 blocks, head 32,
 * 4 q / 2 kv heads, rope 8) and the Qwen4 shape (indexer 4 x 128, budget 512 blocks,
 * head 256, 16 q / 2 kv heads, rope 64), an f16 indexer cache, plus the tiny shape with an fp32
 * one. RoPE angles come from one frequency table on both sides.
 *
 * Checks (each one counted, "FAIL" lines name it):
 *   pool     GPU pooled keys vs reference: unrotated dims bitwise, rotated rel <= 1.5e-3
 *            for f16 (a device cosf/sinf ulp can move an f16 rounding), 1e-5 for fp32
 *   sel      GPU end-to-end selection vs reference        identical, except rows whose
 *            reference rank-budget margin is < 1e-3 relative (reported, not counted)
 *   attn     GPU attention vs reference                   rel <= 1e-4 (sampled rows)
 *   chunk    chunks of 1/3/7/64/512 vs one shot           bit-identical pool, live ring, out
 *   score=   score kernel on the reference qi + pool       bit-identical scores
 *   topk=    top-k kernel on the reference scores          identical sets, ties included,
 *            plus tie-heavy rows and rows of 10k / 65k blocks
 *   gdn      fc_ssm_gated_norm_gate, both gates            rel <= 1e-5
 *   kv       f16 / Q8_0 KV caches (fc_qsa_kv_append_ctx): every cache row byte-identical to
 *            the host's rounding / Q8_0 quantization; the reference attends over those values.
 *            Q4 (fc_attn_kv_append_q4_ctx per chunk, as a forward appends): the Q4 body byte-
 *            identical to the host's quantizer; the reference reads key s of the query at p from
 *            fp16 when s < sink or s > p - win, else from the Q4 body (the decode rule); chunks
 *            longer than FC_QSA_Q4_MAX_ROWS(win) are refused. Q8W (fc_qsa_kv_append_sw_ctx per
 *            chunk): the same with a Q8_0 body
 * RED arms (each must FAIL): reversed tie rule, one wrong selected block, the raw-key
 * ring dropped between chunks, a 1-ulp pooled key, the silu gate against sigmoid.
 *
 * Build (from foundry/; no -ffast-math, no FMA contraction: the score checks are bitwise):
 *   make cuda/tests/test_qsa_prefill
 * Run:  CUDA_VISIBLE_DEVICES=<die> ./cuda/tests/test_qsa_prefill
 * Last line: "RESULT gate=PASS|FAIL red=FAIL|PASS" (red=FAIL: every red arm was caught).
 *
 * @status complete
 * @issues None
 * @todo None
 */
#define _POSIX_C_SOURCE 200809L   /* clock_gettime under -std=c11 */

#include "cuda/fc_cuda.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TOL_POOL_F16 1.5e-3f
#define TOL_POOL_F32 1e-5f
#define TOL_ATTN 1e-4f
#define TOL_GDN  1e-5f
#define TIE_MARGIN 1e-3f

static int g_fail, g_red_missed;
static double g_kernel_ms;   /* time in fc_qsa_prefill_chunk_ctx + sync, last gpu_run */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static uint32_t rng_state = 0x2545F491u;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
static float frand(void) { return ((float)(rng() & 0xFFFFFF) / 8388608.0f) - 1.0f; }
static void fill(float *x, size_t n, float scale) {
    for (size_t i = 0; i < n; i++)
        x[i] = frand() * scale;
}

static void check(int ok, const char *what) {
    if (!ok) {
        printf("FAIL %s\n", what);
        g_fail++;
    }
}
static void red(int caught, const char *what) {
    printf("red  %-44s %s\n", what, caught ? "FAIL (caught)" : "PASS (MISSED)");
    if (!caught)
        g_red_missed++;
}

/* ---- f16, the default indexer cache type (round to nearest even, subnormals included) ---- */

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u)
        return (uint16_t)(sign | (ax > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (ax >= 0x477ff000u)                       /* >= 65520 rounds to inf */
        return (uint16_t)(sign | 0x7c00u);
    if (ax < 0x38800000u) {                      /* below 2^-14: subnormal */
        if (ax < 0x33000000u)
            return (uint16_t)sign;
        const uint32_t m = (ax & 0x7fffffu) | 0x800000u, shift = 126u - (ax >> 23);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u)))
            h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = (ax >> 13) - (112u << 10);
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
        h++;
    return (uint16_t)(sign | h);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t x;
    if (e == 0) {
        const float f = ldexpf((float)m, -24);
        return sign ? -f : f;
    }
    x = e == 31 ? sign | 0x7f800000u | (m << 13) : sign | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static float f16_round(float f) { return f16_to_f32(f32_to_f16(f)); }

/* One row of n values as Q4_0 blocks of 18 bytes (kvq4_format.cuh: d = amax / -8 as binary16,
 * code = rint(x * (1 / d)) + 8 clamped to 0..15, low nibble element j, high j + 16), and the
 * values it decodes to, (code - 8) * d. */
static void q4_row_store(const float *x, int n, unsigned char *bytes, float *val) {
    for (int b = 0; b < n / 32; b++) {
        const float *v = x + b * 32;
        unsigned char *blk = bytes + b * 18;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++)
            amax = fmaxf(amax, fabsf(v[j]));
        const float d = amax / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        const float df = f16_to_f32(dh);
        blk[0] = (unsigned char)(dh & 0xffu);
        blk[1] = (unsigned char)(dh >> 8);
        int c[32];
        for (int j = 0; j < 32; j++) {
            c[j] = (int)rintf(v[j] * id) + 8;
            c[j] = c[j] < 0 ? 0 : c[j] > 15 ? 15 : c[j];
            val[b * 32 + j] = (float)(c[j] - 8) * df;
        }
        for (int j = 0; j < 16; j++)
            blk[2 + j] = (unsigned char)(c[j] | (c[j + 16] << 4));
    }
}

/* One KV row of n values as the cache of kv_type stores it (bytes) and reads it back (val):
 * f16, or Q8_0 blocks of 34 bytes (d = amax / 127 as binary16, code = roundf(x * (1 / d))). */
static void kv_row_store(int kv_type, const float *x, int n, unsigned char *bytes, float *val) {
    if (kv_type == FC_KV_F16) {
        for (int e = 0; e < n; e++) {
            const uint16_t h = f32_to_f16(x[e]);
            bytes[2 * e] = (unsigned char)(h & 0xffu);
            bytes[2 * e + 1] = (unsigned char)(h >> 8);
            val[e] = f16_to_f32(h);
        }
        return;
    }
    for (int b = 0; b < n / 32; b++) {
        const float *v = x + b * 32;
        unsigned char *blk = bytes + b * 34;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++)
            amax = fmaxf(amax, fabsf(v[j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        blk[0] = (unsigned char)(dh & 0xffu);
        blk[1] = (unsigned char)(dh >> 8);
        for (int j = 0; j < 32; j++) {
            const signed char c = (signed char)(int)roundf(v[j] * id);
            blk[2 + j] = (unsigned char)c;
            val[b * 32 + j] = (float)c * f16_to_f32(dh);
        }
    }
}

/* ---- CPU reference (qwen4exp_qsa.c, op for op, plus the indexer-cache roundings of
 * llama.cpp: with an f16 cache, raw keys before the mean and pooled keys after RoPE) ---- */

static void ref_head_norm(float *x, int d, const float *gamma, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < d; i++)
        ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = 0; i < d; i++)
        x[i] = x[i] * inv * gamma[i];
}

/* RoPE frequency table, the reference's own expression: powf(theta, -2i / rope_dim). */
#define T_THETA 1e7f
static void rope_freq_table(float *f, int rope_dim) {
    for (int i = 0; i < rope_dim / 2; i++)
        f[i] = powf(T_THETA, -2.0f * (float)i / (float)rope_dim);
}

static void ref_rope(float *x, int rope_dim, const float *freq, int pos) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; i++) {
        const float ang = (float)pos * freq[i];
        const float c = cosf(ang), s = sinf(ang), a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/* One synthetic layer: inputs, and the reference outputs. */
typedef struct {
    fc_qsa_shape s;
    int n;                       /* sequence length */
    float *raw, *qi_raw, *q, *k, *v, *qn, *kn, *freq;
    float *kq, *vq;              /* k / v as the cache of s.kv_type reads them back (Q4: the body) */
    float *kh, *vh;              /* Q4: k / v as the fp16 shadow holds them */
    unsigned char *kb, *vb;      /* k / v rows as that cache stores them [n][n_head_kv][row] */
    float *pool, *qi, *scores;   /* reference: pooled keys, prepped qi, scores [n][ld] */
    unsigned char *pool_bytes;   /* reference pooled keys as stored (f16 or f32) */
    size_t pb;                   /* bytes per pooled-key element */
    int *sel;                    /* reference selected block ids [n][budget] */
    float *margin;               /* relative rank-budget margin per row, 1 if none */
    float *out;                  /* reference attention [n][n_head][head_dim], sampled rows */
    unsigned char *checked;      /* rows whose out was computed */
    int ld;
} layer;

static float cache_round(const layer *L, float v) { return L->s.idx_f16 ? f16_round(v) : v; }

/* Element i of a pooled-key store as a float, and the store's element i bytes. */
static float pool_get(const unsigned char *p, size_t i, int f16) {
    if (f16) {
        uint16_t h;
        memcpy(&h, p + i * 2, 2);
        return f16_to_f32(h);
    }
    float f;
    memcpy(&f, p + i * 4, 4);
    return f;
}

static void ref_pool(layer *L) {
    const int D = L->s.idx_dim, C = L->s.compress;
    for (int b = 0; b < L->n / C; b++) {
        float *pk = L->pool + (size_t)b * D;
        for (int i = 0; i < D; i++) {
            float acc = 0.0f;
            for (int j = 0; j < C; j++)
                acc += cache_round(L, L->raw[(size_t)(b * C + j) * D + i]);
            pk[i] = acc * (1.0f / (float)C);
        }
        ref_head_norm(pk, D, L->kn, L->s.eps);
        ref_rope(pk, L->s.rope_dim, L->freq, b * C);
        for (int i = 0; i < D; i++) {
            pk[i] = cache_round(L, pk[i]);
            const size_t at = (size_t)b * D + i;
            if (L->s.idx_f16) {
                const uint16_t h = f32_to_f16(pk[i]);
                memcpy(L->pool_bytes + at * 2, &h, 2);
            } else {
                memcpy(L->pool_bytes + at * 4, &pk[i], 4);
            }
        }
    }
}

/* Selection by the reference rule: a block is in when fewer than budget blocks beat it
 * (higher score, or equal score and lower index; reversed_ties flips the index order). */
static int ref_select_rule(const float *score, int nb, int budget, int reversed_ties, int *out) {
    int n_sel = 0;
    for (int b = 0; b < nb; b++) {
        int above = 0;
        for (int c = 0; c < nb && above < budget; c++)
            above += score[c] > score[b] ||
                     (score[c] == score[b] && (reversed_ties ? c > b : c < b));
        if (above < budget)
            out[n_sel++] = b;
    }
    return n_sel;
}

static float rank_margin(const float *score, int nb, int budget) {
    float *tmp = malloc((size_t)nb * sizeof(*tmp));
    memcpy(tmp, score, (size_t)nb * sizeof(*tmp));
    /* partial selection: the budget-th and (budget+1)-th largest */
    for (int i = 0; i <= budget; i++)
        for (int j = i + 1; j < nb; j++)
            if (tmp[j] > tmp[i]) {
                float t = tmp[i];
                tmp[i] = tmp[j];
                tmp[j] = t;
            }
    const float a = tmp[budget - 1], b = tmp[budget];
    free(tmp);
    return a > 0.0f ? (a - b) / a : 0.0f;
}

static void ref_attend_row(const layer *L, int p, float *o) {
    const fc_qsa_shape *s = &L->s;
    const int C = s->compress, kb = s->budget_blocks, hd = s->head_dim, nkv = s->n_head_kv;
    const int nb = (p + 1) / C, group = s->n_head / nkv;
    int *tok = malloc((size_t)(p + 1) * sizeof(*tok));
    float *w = malloc((size_t)(p + 1) * sizeof(*w));
    int n_sel = 0;
    if (nb <= kb) {
        for (int t = 0; t <= p; t++)
            tok[n_sel++] = t;
    } else {
        for (int i = 0; i < kb; i++)
            for (int j = 0; j < C; j++)
                tok[n_sel++] = L->sel[(size_t)p * kb + i] * C + j;
        for (int t = nb * C; t <= p; t++)
            tok[n_sel++] = t;
    }
    for (int h = 0; h < s->n_head; h++) {
        const int g = h / group;
        const float *qh = L->q + ((size_t)p * s->n_head + h) * hd;
        float mx = -FLT_MAX;
        for (int j = 0; j < n_sel; j++) {
            const int sh = FC_KV_SHADOWED(s->kv_type) &&
                           (tok[j] < s->sink || (s->win > 0 && tok[j] > p - s->win));
            const float *kk = (sh ? L->kh : L->kq) + ((size_t)tok[j] * nkv + g) * hd;
            float dot = 0.0f;
            for (int i = 0; i < hd; i++)
                dot += qh[i] * kk[i];
            w[j] = dot * s->scale;
            mx = fmaxf(mx, w[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < n_sel; j++) {
            w[j] = expf(w[j] - mx);
            sum += w[j];
        }
        float *oh = o + (size_t)h * hd;
        memset(oh, 0, (size_t)hd * sizeof(*oh));
        for (int j = 0; j < n_sel; j++) {
            const int sh = FC_KV_SHADOWED(s->kv_type) &&
                           (tok[j] < s->sink || (s->win > 0 && tok[j] > p - s->win));
            const float *vv = (sh ? L->vh : L->vq) + ((size_t)tok[j] * nkv + g) * hd;
            for (int i = 0; i < hd; i++)
                oh[i] += (w[j] / sum) * vv[i];
        }
    }
    free(tok);
    free(w);
}

static int row_sampled(int p, int n) { return p % 17 == 0 || p >= n - 24 || p % 512 < 2; }

static void ref_run(layer *L) {
    const fc_qsa_shape *s = &L->s;
    const int H = s->idx_heads, D = s->idx_dim, C = s->compress, kb = s->budget_blocks;
    ref_pool(L);
    for (int p = 0; p < L->n; p++) {
        const int nb = (p + 1) / C;
        L->margin[p] = 1.0f;
        if (nb > kb) {
            float *qi = L->qi + (size_t)p * H * D;
            memcpy(qi, L->qi_raw + (size_t)p * H * D, (size_t)H * D * sizeof(*qi));
            for (int h = 0; h < H; h++) {
                ref_head_norm(qi + (size_t)h * D, D, L->qn, s->eps);
                ref_rope(qi + (size_t)h * D, s->rope_dim, L->freq, p);
            }
            float *sc = L->scores + (size_t)p * L->ld;
            for (int b = 0; b < nb; b++) {
                float sum = 0.0f;
                for (int h = 0; h < H; h++) {
                    float dot = 0.0f;
                    for (int i = 0; i < D; i++)
                        dot += qi[(size_t)h * D + i] * L->pool[(size_t)b * D + i];
                    sum += dot > 0.0f ? dot : 0.0f;
                }
                sc[b] = sum / sqrtf((float)D);
            }
            ref_select_rule(sc, nb, kb, 0, L->sel + (size_t)p * kb);
            L->margin[p] = rank_margin(sc, nb, kb);
        }
        if (row_sampled(p, L->n)) {
            ref_attend_row(L, p, L->out + (size_t)p * s->n_head * s->head_dim);
            L->checked[p] = 1;
        }
    }
}

static layer *layer_new(const fc_qsa_shape *s, int n) {
    layer *L = calloc(1, sizeof(*L));
    L->s = *s;
    L->n = n;
    L->ld = n / s->compress + 1;
    const size_t D = (size_t)s->idx_dim, HD = (size_t)s->idx_heads * D;
    const size_t qrow = (size_t)s->n_head * s->head_dim, kvrow = (size_t)s->n_head_kv * s->head_dim;
    L->raw = malloc((size_t)n * D * sizeof(float));
    L->qi_raw = malloc((size_t)n * HD * sizeof(float));
    L->q = malloc((size_t)n * qrow * sizeof(float));
    L->k = malloc((size_t)n * kvrow * sizeof(float));
    L->v = malloc((size_t)n * kvrow * sizeof(float));
    L->qn = malloc(D * sizeof(float));
    L->kn = malloc(D * sizeof(float));
    L->freq = malloc((size_t)(s->rope_dim / 2 + 1) * sizeof(float));
    rope_freq_table(L->freq, s->rope_dim);
    fill(L->raw, (size_t)n * D, 1.0f);
    fill(L->qi_raw, (size_t)n * HD, 1.0f);
    fill(L->q, (size_t)n * qrow, 2.0f);
    fill(L->k, (size_t)n * kvrow, 2.0f);
    fill(L->v, (size_t)n * kvrow, 1.0f);
    for (size_t i = 0; i < D; i++) {
        L->qn[i] = 1.0f + 0.5f * frand();
        L->kn[i] = 1.0f + 0.5f * frand();
    }
    L->kq = malloc((size_t)n * kvrow * sizeof(float));
    L->vq = malloc((size_t)n * kvrow * sizeof(float));
    memcpy(L->kq, L->k, (size_t)n * kvrow * sizeof(float));
    memcpy(L->vq, L->v, (size_t)n * kvrow * sizeof(float));
    if (s->kv_type != FC_KV_FP32) {
        const size_t rb = fc_kv_row_bytes(s->kv_type, s->head_dim);
        L->kb = malloc((size_t)n * s->n_head_kv * rb);
        L->vb = malloc((size_t)n * s->n_head_kv * rb);
        for (size_t r = 0; r < (size_t)n * s->n_head_kv; r++) {
            const float *kx = L->k + r * s->head_dim, *vx = L->v + r * s->head_dim;
            if (s->kv_type == FC_KV_Q4) {
                q4_row_store(kx, s->head_dim, L->kb + r * rb, L->kq + r * s->head_dim);
                q4_row_store(vx, s->head_dim, L->vb + r * rb, L->vq + r * s->head_dim);
            } else {
                kv_row_store(s->kv_type, kx, s->head_dim, L->kb + r * rb, L->kq + r * s->head_dim);
                kv_row_store(s->kv_type, vx, s->head_dim, L->vb + r * rb, L->vq + r * s->head_dim);
            }
        }
    }
    if (FC_KV_SHADOWED(s->kv_type)) {
        L->kh = malloc((size_t)n * kvrow * sizeof(float));
        L->vh = malloc((size_t)n * kvrow * sizeof(float));
        for (size_t i = 0; i < (size_t)n * kvrow; i++) {
            L->kh[i] = f16_round(L->k[i]);
            L->vh[i] = f16_round(L->v[i]);
        }
    }
    L->pool = calloc((size_t)L->ld * D, sizeof(float));
    L->pb = s->idx_f16 ? 2 : 4;
    L->pool_bytes = calloc((size_t)L->ld * D, L->pb);
    L->qi = calloc((size_t)n * HD, sizeof(float));
    L->scores = calloc((size_t)n * L->ld, sizeof(float));
    L->sel = calloc((size_t)n * s->budget_blocks, sizeof(int));
    L->margin = calloc((size_t)n, sizeof(float));
    L->out = calloc((size_t)n * qrow, sizeof(float));
    L->checked = calloc((size_t)n, 1);
    return L;
}

static void layer_free(layer *L) {
    free(L->raw);
    free(L->qi_raw);
    free(L->q);
    free(L->k);
    free(L->v);
    free(L->kq);
    free(L->vq);
    free(L->kb);
    free(L->vb);
    free(L->kh);
    free(L->vh);
    free(L->qn);
    free(L->kn);
    free(L->pool);
    free(L->pool_bytes);
    free(L->freq);
    free(L->qi);
    free(L->scores);
    free(L->sel);
    free(L->margin);
    free(L->out);
    free(L->checked);
    free(L);
}

/* ---- GPU side ---- */

typedef struct {
    fc_cuda_ctx *ctx;
    fc_buffer *raw, *qi, *q, *out;                  /* one chunk */
    fc_buffer *tail, *pool, *qn, *kn, *rf, *kc, *vc, *scores, *sel;
    fc_buffer *ks, *vs, *kw, *vw, *knew, *vnew;   /* Q4: shadow, and the fp32 rows appended
                                                     chunk by chunk */
    int scratch_rows, max_chunk;
} gpu;

static fc_buffer *up(fc_cuda_ctx *ctx, const void *src, size_t bytes) {
    fc_buffer *b = fc_buffer_alloc_ctx(ctx, bytes);
    if (b && src)
        fc_buffer_from_cpu_n(b, src, bytes);
    return b;
}

static gpu *gpu_new(fc_cuda_ctx *ctx, const layer *L, int max_chunk, int scratch_rows) {
    const fc_qsa_shape *s = &L->s;
    const size_t D = (size_t)s->idx_dim, HD = (size_t)s->idx_heads * D;
    const size_t qrow = (size_t)s->n_head * s->head_dim, kvrow = (size_t)s->n_head_kv * s->head_dim;
    gpu *g = calloc(1, sizeof(*g));
    g->ctx = ctx;
    g->max_chunk = max_chunk;
    g->scratch_rows = scratch_rows;
    g->raw = up(ctx, NULL, (size_t)max_chunk * D * 4);
    g->qi = up(ctx, NULL, (size_t)max_chunk * HD * 4);
    g->q = up(ctx, NULL, (size_t)max_chunk * qrow * 4);
    g->out = up(ctx, NULL, (size_t)max_chunk * qrow * 4);
    g->tail = up(ctx, NULL, (size_t)s->compress * D * L->pb);
    g->pool = up(ctx, NULL, (size_t)L->ld * D * L->pb);
    g->qn = up(ctx, L->qn, D * 4);
    g->kn = up(ctx, L->kn, D * 4);
    g->rf = up(ctx, L->freq, (size_t)(s->rope_dim / 2 + 1) * 4);
    g->scores = up(ctx, NULL, (size_t)scratch_rows * L->ld * 4);
    g->sel = up(ctx, NULL, (size_t)scratch_rows * s->budget_blocks * 4);
    /* KV cache [n_head_kv][max_seq][head_dim] from the [n][n_head_kv][head_dim] rows. */
    const size_t cache = (size_t)s->n_head_kv * s->max_seq * s->head_dim;
    float *kc = calloc(cache, sizeof(float)), *vc = calloc(cache, sizeof(float));
    for (int t = 0; t < L->n; t++)
        for (int h = 0; h < s->n_head_kv; h++)
            for (int e = 0; e < s->head_dim; e++) {
                const size_t dst = ((size_t)h * s->max_seq + t) * s->head_dim + e;
                kc[dst] = L->k[(size_t)t * kvrow + (size_t)h * s->head_dim + e];
                vc[dst] = L->v[(size_t)t * kvrow + (size_t)h * s->head_dim + e];
            }
    if (s->kv_type == FC_KV_FP32) {
        g->kc = up(ctx, kc, cache * 4);
        g->vc = up(ctx, vc, cache * 4);
    } else if (FC_KV_SHADOWED(s->kv_type)) {   /* appended per chunk in gpu_run */
        const size_t rb = fc_kv_row_bytes(s->kv_type, s->head_dim);
        g->kc = up(ctx, NULL, (size_t)s->n_head_kv * s->max_seq * rb);
        g->vc = up(ctx, NULL, (size_t)s->n_head_kv * s->max_seq * rb);
        g->ks = up(ctx, NULL, (size_t)s->n_head_kv * 8 * s->head_dim * 2);
        g->vs = up(ctx, NULL, (size_t)s->n_head_kv * 8 * s->head_dim * 2);
        g->kw = up(ctx, NULL, (size_t)s->n_head_kv * 256 * s->head_dim * 2);
        g->vw = up(ctx, NULL, (size_t)s->n_head_kv * 256 * s->head_dim * 2);
        g->knew = up(ctx, L->k, (size_t)L->n * kvrow * 4);
        g->vnew = up(ctx, L->v, (size_t)L->n * kvrow * 4);
    } else {   /* the append kernel writes the rows from the fp32 [n][n_head_kv][hd] inputs */
        const size_t rb = fc_kv_row_bytes(s->kv_type, s->head_dim);
        fc_buffer *kn = up(ctx, L->k, (size_t)L->n * kvrow * 4);
        fc_buffer *vn = up(ctx, L->v, (size_t)L->n * kvrow * 4);
        g->kc = up(ctx, NULL, (size_t)s->n_head_kv * s->max_seq * rb);
        g->vc = up(ctx, NULL, (size_t)s->n_head_kv * s->max_seq * rb);
        check(fc_qsa_kv_append_ctx(ctx, kn, vn, g->kc, g->vc, s->n_head_kv, s->head_dim,
                                   s->max_seq, 0, L->n, s->kv_type) == 0, "kv append launch");
        fc_sync_ctx(ctx);
        unsigned char *got = malloc((size_t)s->n_head_kv * s->max_seq * rb);
        int bad = 0;
        for (int kv = 0; kv < 2; kv++) {
            fc_buffer_to_cpu_n(kv ? g->vc : g->kc, got, (size_t)s->n_head_kv * s->max_seq * rb);
            for (int t = 0; t < L->n; t++)
                for (int h = 0; h < s->n_head_kv; h++)
                    bad += memcmp(got + ((size_t)h * s->max_seq + t) * rb,
                                  (kv ? L->vb : L->kb) + ((size_t)t * s->n_head_kv + h) * rb,
                                  rb) != 0;
        }
        printf("kv type %d: %d of %d cache rows differ from the host's\n", s->kv_type, bad,
               2 * L->n * s->n_head_kv);
        check(bad == 0, "kv cache rows differ from the host's");
        free(got);
        fc_buffer_free(kn);
        fc_buffer_free(vn);
    }
    free(kc);
    free(vc);
    return g;
}

static void gpu_free(gpu *g) {
    fc_buffer *all[] = { g->raw, g->qi, g->q, g->out, g->tail, g->pool, g->qn, g->kn,
                         g->rf, g->kc, g->vc, g->scores, g->sel, g->ks, g->vs, g->kw, g->vw,
                         g->knew, g->vnew };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        fc_buffer_free(all[i]);
    free(g);
}

/* Q4 / Q8W: append rows pos0 .. pos0 + npos - 1 (body + fp16 shadow), as a forward does. */
static void append_rows(gpu *g, const layer *L, int pos0, int npos) {
    const fc_qsa_shape *s = &L->s;
    const size_t off = (size_t)pos0 * s->n_head_kv * s->head_dim * 4;
    fc_buffer *kn = fc_buffer_offset_view(g->knew, off), *vn = fc_buffer_offset_view(g->vnew, off);
    if (s->kv_type == FC_KV_Q4)
        fc_attn_kv_append_q4_ctx(g->ctx, kn, vn, g->kc, g->vc, g->ks, g->vs, g->kw, g->vw,
                                 s->n_head_kv, s->head_dim, s->max_seq, pos0, npos, s->sink,
                                 s->win);
    else
        check(fc_qsa_kv_append_sw_ctx(g->ctx, kn, vn, g->kc, g->vc, g->ks, g->vs, g->kw, g->vw,
                                      s->n_head_kv, s->head_dim, s->max_seq, pos0, npos, s->sink,
                                      s->win, s->kv_type) == 0, "kv append (shadow) launch");
    fc_buffer_free_view(kn);
    fc_buffer_free_view(vn);
}

/* Run the sequence through in chunks of `chunk`; pool_out/tail_out/out_out get the end
 * state. drop_ring: zero the raw-key ring before every chunk (red arm). */
static int gpu_run(gpu *g, const layer *L, int chunk, int drop_ring, unsigned char *pool_out,
                   unsigned char *tail_out, float *out_out) {
    const fc_qsa_shape *s = &L->s;
    const size_t D = (size_t)s->idx_dim, HD = (size_t)s->idx_heads * D;
    const size_t qrow = (size_t)s->n_head * s->head_dim;
    float *zero = calloc((size_t)L->ld * D + (size_t)s->compress * D, sizeof(float));
    fc_buffer_from_cpu_n(g->pool, zero, (size_t)L->ld * D * L->pb);
    fc_buffer_from_cpu_n(g->tail, zero, (size_t)s->compress * D * L->pb);
    fc_qsa_prefill_bufs b = { g->raw, g->qi, g->tail, g->pool, g->qn, g->kn, g->rf, g->q,
                              g->kc, g->vc, g->out, g->scores, g->sel, g->scratch_rows,
                              L->ld, g->ks, g->vs, g->kw, g->vw };
    int rc = 0;
    g_kernel_ms = 0.0;
    for (int pos0 = 0; pos0 < L->n && rc == 0; pos0 += chunk) {
        const int npos = L->n - pos0 < chunk ? L->n - pos0 : chunk;
        if (drop_ring)
            fc_buffer_from_cpu_n(g->tail, zero, (size_t)s->compress * D * L->pb);
        fc_buffer_from_cpu_n(g->raw, L->raw + (size_t)pos0 * D, (size_t)npos * D * 4);
        fc_buffer_from_cpu_n(g->qi, L->qi_raw + (size_t)pos0 * HD, (size_t)npos * HD * 4);
        fc_buffer_from_cpu_n(g->q, L->q + (size_t)pos0 * qrow, (size_t)npos * qrow * 4);
        if (FC_KV_SHADOWED(s->kv_type))   /* this chunk's rows, as a forward appends them */
            append_rows(g, L, pos0, npos);
        const double t0 = now_ms();
        rc = fc_qsa_prefill_chunk_ctx(g->ctx, s, &b, pos0, npos);
        fc_sync_ctx(g->ctx);
        g_kernel_ms += now_ms() - t0;
        fc_buffer_to_cpu_n(g->out, out_out + (size_t)pos0 * qrow, (size_t)npos * qrow * 4);
    }
    fc_buffer_to_cpu_n(g->pool, pool_out, (size_t)L->ld * D * L->pb);
    fc_buffer_to_cpu_n(g->tail, tail_out, (size_t)s->compress * D * L->pb);
    free(zero);
    return rc;
}

/* Q4 / Q8W: append rows p - win + 1 .. p again (the same body bytes; the window ring takes them
 * back) so a single-row attention at p reads its own window after a run past the ring's WMAX
 * rows. */
static void q4_window_at(gpu *g, const layer *L, int p) {
    const fc_qsa_shape *s = &L->s;
    if (!FC_KV_SHADOWED(s->kv_type))
        return;
    const int lo = p - s->win + 1 > 0 ? p - s->win + 1 : 0;
    append_rows(g, L, lo, p - lo + 1);
}

static float max_rel(const float *a, const float *ref, size_t n) {
    float num = 0.0f, den = 0.0f;
    for (size_t i = 0; i < n; i++) {
        num = fmaxf(num, fabsf(a[i] - ref[i]));
        den = fmaxf(den, fabsf(ref[i]));
    }
    return den > 0.0f ? num / den : num;
}

/* GPU selection of every selecting row, from the GPU's own pool and qi (end to end). */
static int gpu_select_all(gpu *g, const layer *L, int *sel_out) {
    const fc_qsa_shape *s = &L->s;
    const int kb = s->budget_blocks, r_sel = (kb + 1) * s->compress - 1;
    const size_t HD = (size_t)s->idx_heads * s->idx_dim;
    int rc = 0;
    for (int p0 = r_sel; p0 < L->n && rc == 0; p0 += g->scratch_rows) {
        const int nrows = L->n - p0 < g->scratch_rows ? L->n - p0 : g->scratch_rows;
        fc_buffer_from_cpu_n(g->qi, L->qi_raw + (size_t)p0 * HD, (size_t)nrows * HD * 4);
        rc |= fc_qsa_pf_qprep_ctx(g->ctx, s, g->qi, g->qn, g->rf, p0, nrows);
        rc |= fc_qsa_pf_score_ctx(g->ctx, s, g->qi, g->pool, g->scores, L->ld, p0, 0, nrows);
        rc |= fc_qsa_pf_topk_ctx(g->ctx, s, g->scores, L->ld, g->sel, p0, 0, nrows);
        fc_sync_ctx(g->ctx);
        fc_buffer_to_cpu_n(g->sel, sel_out + (size_t)p0 * kb, (size_t)nrows * kb * 4);
    }
    return rc;
}

static void test_layer(fc_cuda_ctx *ctx, const char *name, const fc_qsa_shape *s, int n,
                       const int *chunks, int n_chunks, int scratch_rows) {
    layer *L = layer_new(s, n);
    ref_run(L);
    const size_t D = (size_t)s->idx_dim, HD = (size_t)s->idx_heads * D;
    const size_t qrow = (size_t)s->n_head * s->head_dim, kb = (size_t)s->budget_blocks;
    const int C = s->compress;
    gpu *g = gpu_new(ctx, L, n, scratch_rows);
    const size_t pool_bytes = (size_t)L->ld * D * L->pb;
    unsigned char *pool1 = calloc(pool_bytes, 1), *poolc = calloc(pool_bytes, 1);
    unsigned char *tail1 = calloc((size_t)C * D, 4);
    float *out1 = calloc((size_t)n * qrow, 4);
    unsigned char *tailc = calloc((size_t)C * D, 4);
    float *outc = calloc((size_t)n * qrow, 4);
    int *gsel = calloc((size_t)n * kb, sizeof(int));
    char what[160];

    /* one shot vs the reference (Q4: chunks of the most rows the window ring allows, after
     * a longer chunk is refused) */
    const int one = FC_KV_SHADOWED(s->kv_type) ? FC_QSA_Q4_MAX_ROWS(s->win) : n;
    if (FC_KV_SHADOWED(s->kv_type) && one < n)
        check(gpu_run(g, L, one + 1, 0, pool1, tail1, out1) != 0, "chunk past the window ring refused");
    check(gpu_run(g, L, one, 0, pool1, tail1, out1) == 0, "one-shot launch");
    printf("%s one shot n=%d (chunk %d): %.1f ms in kernels\n", name, n, one, g_kernel_ms);
    if (FC_KV_SHADOWED(s->kv_type)) {   /* the Q4 / Q8_0 body vs the host's quantizer */
        const size_t rb = fc_kv_row_bytes(s->kv_type, s->head_dim);
        unsigned char *got = malloc((size_t)s->n_head_kv * s->max_seq * rb);
        int bad = 0;
        for (int kv = 0; kv < 2; kv++) {
            fc_buffer_to_cpu_n(kv ? g->vc : g->kc, got, (size_t)s->n_head_kv * s->max_seq * rb);
            for (int t = 0; t < n; t++)
                for (int h = 0; h < s->n_head_kv; h++)
                    bad += memcmp(got + ((size_t)h * s->max_seq + t) * rb,
                                  (kv ? L->vb : L->kb) + ((size_t)t * s->n_head_kv + h) * rb, rb) != 0;
        }
        printf("%s %s body: %d of %d rows differ from the host's\n", name,
               s->kv_type == FC_KV_Q4 ? "Q4" : "Q8_0", bad, 2 * n * s->n_head_kv);
        check(bad == 0, "body rows differ from the host's");
        free(got);
    }
    /* Unrotated dims follow the reference op for op: bitwise. Rotated dims carry the
     * device cosf/sinf (a few ulp), which can move an f16 rounding by one f16 ulp. */
    const float tol_pool = s->idx_f16 ? TOL_POOL_F16 : TOL_POOL_F32;
    float e_pool = 0.0f, den = 0.0f;
    int pool_bits = 0;
    for (int b = 0; b < n / C; b++)
        for (size_t i = 0; i < D; i++) {
            const size_t at = (size_t)b * D + i;
            const float gv = pool_get(pool1, at, s->idx_f16), rv = L->pool[at];
            den = fmaxf(den, fabsf(rv));
            if (i < (size_t)s->rope_dim)
                e_pool = fmaxf(e_pool, fabsf(gv - rv));
            else
                pool_bits += memcmp(pool1 + at * L->pb, L->pool_bytes + at * L->pb, L->pb) != 0;
        }
    e_pool = den > 0.0f ? e_pool / den : e_pool;
    snprintf(what, sizeof(what), "%s pool rotated rel %.3g", name, (double)e_pool);
    check(e_pool <= tol_pool, what);
    snprintf(what, sizeof(what), "%s pool unrotated dims not bitwise: %d", name, pool_bits);
    check(pool_bits == 0, what);
    /* the ring ends holding the open block's raw keys, rounded to the cache type */
    int ring_bad = 0;
    for (int p = n / C * C; p < n; p++)
        for (size_t i = 0; i < D; i++)
            ring_bad += pool_get(tail1, (size_t)(p % C) * D + i, s->idx_f16) !=
                        cache_round(L, L->raw[(size_t)p * D + i]);
    snprintf(what, sizeof(what), "%s raw-key ring mismatched %d (open block %d keys)", name,
             ring_bad, n % C);
    check(ring_bad == 0 && n % C != 0, what);
    gpu_select_all(g, L, gsel);
    int sel_bad = 0, sel_tie = 0, rows_sel = 0;
    float e_attn = 0.0f;
    for (int p = 0; p < n; p++) {
        const int nb = (p + 1) / C, selecting = nb > (int)kb;
        int same = 1;
        if (selecting) {
            rows_sel++;
            same = !memcmp(gsel + (size_t)p * kb, L->sel + (size_t)p * kb, kb * sizeof(int));
            if (!same && L->margin[p] < TIE_MARGIN)
                sel_tie++;
            else if (!same)
                sel_bad++;
        }
        if (L->checked[p] && same)
            e_attn = fmaxf(e_attn, max_rel(out1 + (size_t)p * qrow, L->out + (size_t)p * qrow,
                                           qrow));
    }
    printf("%s n=%d: pool rel %.3g | selecting rows %d, sel mismatched %d (+%d near-tie) | "
           "attn rel %.3g\n", name, n, (double)e_pool, rows_sel, sel_bad, sel_tie,
           (double)e_attn);
    snprintf(what, sizeof(what), "%s sel mismatched %d", name, sel_bad);
    check(sel_bad == 0, what);
    snprintf(what, sizeof(what), "%s attn rel %.3g", name, (double)e_attn);
    check(e_attn <= TOL_ATTN, what);

    /* chunked == one shot, bitwise */
    for (int c = 0; c < n_chunks; c++) {
        check(gpu_run(g, L, chunks[c], 0, poolc, tailc, outc) == 0, "chunked launch");
        /* Ring slots past the open block hold keys already pooled: only slots
         * 0 .. n % C - 1 are state. */
        const int pool_same = !memcmp(poolc, pool1, pool_bytes);
        const int ring_same = !memcmp(tailc, tail1, (size_t)(n % C) * D * L->pb);
        const int out_same = !memcmp(outc, out1, (size_t)n * qrow * 4);
        const int same = pool_same && ring_same && out_same;
        printf("%s chunk %4d vs one shot: %s (pool %s, ring %s, out %s; %.1f ms in kernels)\n",
               name, chunks[c], same ? "identical" : "DIFFER", pool_same ? "=" : "x",
               ring_same ? "=" : "x", out_same ? "=" : "x", g_kernel_ms);
        snprintf(what, sizeof(what), "%s chunk %d differs from one shot", name, chunks[c]);
        check(same, what);
    }
    gpu_run(g, L, 7, 1, poolc, tailc, outc);   /* 7: blocks straddle chunks */
    red(memcmp(poolc, pool1, pool_bytes) || memcmp(outc, out1, (size_t)n * qrow * 4),
        "raw-key ring dropped between chunks");

    /* score / top-k on the reference's own inputs: bitwise */
    const int r_sel = (int)(kb + 1) * C - 1;
    if (r_sel < n) {
        fc_buffer_from_cpu_n(g->pool, L->pool_bytes, pool_bytes);
        const int nrows = n - r_sel < scratch_rows ? n - r_sel : scratch_rows;
        fc_buffer_from_cpu_n(g->qi, L->qi + (size_t)r_sel * HD, (size_t)nrows * HD * 4);
        float *gs = calloc((size_t)nrows * L->ld, 4);
        int score_bad = 0;
        check(fc_qsa_pf_score_ctx(ctx, s, g->qi, g->pool, g->scores, L->ld, r_sel, 0, nrows) == 0,
              "score launch");
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu_n(g->scores, gs, (size_t)nrows * L->ld * 4);
        for (int r = 0; r < nrows; r++)
            score_bad += memcmp(gs + (size_t)r * L->ld, L->scores + (size_t)(r_sel + r) * L->ld,
                                (size_t)((r_sel + r + 1) / C) * 4) != 0;
        printf("%s score= rows %d bitwise mismatched %d\n", name, nrows, score_bad);
        snprintf(what, sizeof(what), "%s score= mismatched %d", name, score_bad);
        check(score_bad == 0, what);

        unsigned char *pk = malloc(pool_bytes);   /* lowest mantissa bit of one element */
        memcpy(pk, L->pool_bytes, pool_bytes);
        pk[(D + 3) * L->pb] ^= 1u;
        fc_buffer_from_cpu_n(g->pool, pk, pool_bytes);
        fc_qsa_pf_score_ctx(ctx, s, g->qi, g->pool, g->scores, L->ld, r_sel, 0, nrows);
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu_n(g->scores, gs, (size_t)nrows * L->ld * 4);
        int red_bad = 0;
        for (int r = 0; r < nrows; r++)
            red_bad += memcmp(gs + (size_t)r * L->ld, L->scores + (size_t)(r_sel + r) * L->ld,
                              (size_t)((r_sel + r + 1) / C) * 4) != 0;
        red(red_bad > 0, "score on a 1-ulp pooled key");
        free(pk);

        int *gk = calloc((size_t)nrows * kb, sizeof(int));
        fc_buffer_from_cpu_n(g->scores, L->scores + (size_t)r_sel * L->ld,
                             (size_t)nrows * L->ld * 4);
        check(fc_qsa_pf_topk_ctx(ctx, s, g->scores, L->ld, g->sel, r_sel, 0, nrows) == 0,
              "topk launch");
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu_n(g->sel, gk, (size_t)nrows * kb * 4);
        int topk_bad = 0;
        for (int r = 0; r < nrows; r++)
            topk_bad += memcmp(gk + (size_t)r * kb, L->sel + (size_t)(r_sel + r) * kb,
                               kb * sizeof(int)) != 0;
        printf("%s topk= rows %d mismatched %d\n", name, nrows, topk_bad);
        snprintf(what, sizeof(what), "%s topk= mismatched %d", name, topk_bad);
        check(topk_bad == 0, what);

        /* red: one selected block of the last row swapped for an unselected one; the row
         * is compared against its own reference, computed here (it may be unsampled) */
        const int p = r_sel + nrows - 1, nb = (p + 1) / C;
        float *o = malloc(qrow * 4), *refo = malloc(qrow * 4);
        ref_attend_row(L, p, refo);
        int *rowsel = gk + (size_t)(nrows - 1) * kb;
        q4_window_at(g, L, p);
        fc_buffer_from_cpu_n(g->sel, rowsel, kb * sizeof(int));
        fc_buffer_from_cpu_n(g->q, L->q + (size_t)p * qrow, qrow * 4);
        fc_qsa_pf_attn_q4_ctx(ctx, s, g->q, g->kc, g->vc, g->ks, g->vs, g->kw, g->vw, g->sel,
                              g->out, p, 0, 1);
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu_n(g->out, o, qrow * 4);
        const float e_row = max_rel(o, refo, qrow);
        snprintf(what, sizeof(what), "%s attn row %d rel %.3g", name, p, (double)e_row);
        check(e_row <= TOL_ATTN, what);
        for (int cand = 0; cand < nb; cand++) {
            int used = 0;
            for (size_t i = 0; i < kb; i++)
                used |= rowsel[i] == cand;
            if (!used) {
                rowsel[kb / 2] = cand;
                break;
            }
        }
        fc_buffer_from_cpu_n(g->sel, rowsel, kb * sizeof(int));
        fc_buffer_from_cpu_n(g->q, L->q + (size_t)p * qrow, qrow * 4);
        fc_qsa_pf_attn_q4_ctx(ctx, s, g->q, g->kc, g->vc, g->ks, g->vs, g->kw, g->vw, g->sel,
                              g->out, p, 0, 1);
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu_n(g->out, o, qrow * 4);
        red(max_rel(o, refo, qrow) > TOL_ATTN, "attention with one wrong selected block");
        free(o);
        free(refo);
        free(gk);
        free(gs);
    }
    gpu_free(g);
    free(pool1);
    free(tail1);
    free(out1);
    free(poolc);
    free(tailc);
    free(outc);
    free(gsel);
    layer_free(L);
}

/* Top-k on synthetic score rows: tie-heavy rows vs the literal rule, long rows vs a sort
 * by (score desc, index asc), which is the same order the rule implies. */
static int cmp_desc(const void *a, const void *b, const float *sc) {
    const int i = *(const int *)a, j = *(const int *)b;
    if (sc[i] != sc[j])
        return sc[i] > sc[j] ? -1 : 1;
    return i < j ? -1 : 1;
}
static const float *g_sort_scores;
static int cmp_desc_q(const void *a, const void *b) { return cmp_desc(a, b, g_sort_scores); }
static int cmp_int(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}

static void ref_select_sort(const float *sc, int nb, int kb, int *out) {
    int *idx = malloc((size_t)nb * sizeof(*idx));
    for (int i = 0; i < nb; i++)
        idx[i] = i;
    g_sort_scores = sc;
    qsort(idx, (size_t)nb, sizeof(*idx), cmp_desc_q);
    memcpy(out, idx, (size_t)kb * sizeof(*out));
    qsort(out, (size_t)kb, sizeof(*out), cmp_int);
    free(idx);
}

static void test_topk_rows(fc_cuda_ctx *ctx, int nb, int quantized, int literal) {
    fc_qsa_shape s = { 4, 128, 4, 512, 64, 1e-6f, 1, 16, 2, 256, 0, 0.0625f, FC_KV_FP32, 0, 0 };
    const int kb = s.budget_blocks, rows = 4, ld = nb;
    const int pos0 = nb * s.compress - 1;   /* row r has nb + r/compress blocks: keep r < 4 */
    float *sc = malloc((size_t)rows * ld * sizeof(*sc));
    for (size_t i = 0; i < (size_t)rows * ld; i++)
        sc[i] = quantized ? (float)(rng() % 5) * 0.25f : fabsf(frand());
    int *ref = malloc((size_t)rows * kb * sizeof(*ref)), *rev = malloc((size_t)kb * sizeof(*rev));
    int *gk = malloc((size_t)rows * kb * sizeof(*gk));
    fc_buffer *bs = up(ctx, sc, (size_t)rows * ld * 4), *bk = up(ctx, NULL, (size_t)rows * kb * 4);
    check(fc_qsa_pf_topk_ctx(ctx, &s, bs, ld, bk, pos0, 0, rows) == 0, "topk rows launch");
    fc_sync_ctx(ctx);
    fc_buffer_to_cpu_n(bk, gk, (size_t)rows * kb * 4);
    int bad = 0, red_bad = 0;
    for (int r = 0; r < rows; r++) {
        const float *row = sc + (size_t)r * ld;
        int *rr = ref + (size_t)r * kb;
        if (literal) {
            ref_select_rule(row, nb, kb, 0, rr);
            ref_select_rule(row, nb, kb, 1, rev);
            red_bad += memcmp(gk + (size_t)r * kb, rev, (size_t)kb * sizeof(int)) != 0;
        } else {
            ref_select_sort(row, nb, kb, rr);
        }
        bad += memcmp(gk + (size_t)r * kb, rr, (size_t)kb * sizeof(int)) != 0;
    }
    char what[96];
    printf("topk rows nb=%d %s: mismatched %d of %d\n", nb, quantized ? "tie-heavy" : "random",
           bad, rows);
    snprintf(what, sizeof(what), "topk rows nb=%d mismatched %d", nb, bad);
    check(bad == 0, what);
    if (literal && quantized)
        red(red_bad > 0, "top-k vs the reversed tie rule");
    fc_buffer_free(bs);
    fc_buffer_free(bk);
    free(sc);
    free(ref);
    free(rev);
    free(gk);
}

/* GDN output gate: pn_qwen35moe_gated_norm (double sum of squares) vs the kernel. */
static void ref_gated_norm(const float *y, const float *w, const float *z, float *o, int nh,
                           int S, float eps, int sig) {
    for (int h = 0; h < nh; h++) {
        const float *yh = y + (size_t)h * S, *zh = z + (size_t)h * S;
        float *oh = o + (size_t)h * S;
        double ss = 0.0;
        for (int k = 0; k < S; k++)
            ss += (double)yh[k] * (double)yh[k];
        const float r = (float)(1.0 / sqrt(ss / (double)S + (double)eps));
        for (int d = 0; d < S; d++) {
            oh[d] = yh[d] * r * w[d];
            oh[d] *= sig ? 1.0f / (1.0f + expf(-zh[d])) : zh[d] / (1.0f + expf(-zh[d]));
        }
    }
}

static void test_gdn_gate(fc_cuda_ctx *ctx, int nh, int S) {
    const size_t n = (size_t)nh * S;
    float *y = malloc(n * 4), *z = malloc(n * 4), *w = malloc((size_t)S * 4);
    float *ref = malloc(n * 4), *got = malloc(n * 4);
    fill(y, n, 2.0f);
    fill(z, n, 4.0f);
    fill(w, (size_t)S, 1.0f);
    fc_buffer *by = up(ctx, y, n * 4), *bz = up(ctx, z, n * 4), *bw = up(ctx, w, (size_t)S * 4);
    fc_buffer *bo = up(ctx, NULL, n * 4);
    char what[96];
    for (int sig = 0; sig <= 1; sig++) {
        ref_gated_norm(y, w, z, ref, nh, S, 1e-6f, sig);
        check(fc_ssm_gated_norm_gate_ctx(ctx, by, bw, bz, bo, nh, S, 1e-6f, sig) == 0,
              "gdn gate launch");
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu_n(bo, got, n * 4);
        const float e = max_rel(got, ref, n);
        printf("gdn gate %s heads %d S %d: rel %.3g\n", sig ? "sigmoid" : "silu", nh, S,
               (double)e);
        snprintf(what, sizeof(what), "gdn gate %d S %d rel %.3g", sig, S, (double)e);
        check(e <= TOL_GDN, what);
    }
    ref_gated_norm(y, w, z, ref, nh, S, 1e-6f, 1);
    fc_ssm_gated_norm_gate_ctx(ctx, by, bw, bz, bo, nh, S, 1e-6f, 0);
    fc_sync_ctx(ctx);
    fc_buffer_to_cpu_n(bo, got, n * 4);
    red(max_rel(got, ref, n) > TOL_GDN, "silu gate against the sigmoid reference");
    fc_buffer_free(by);
    fc_buffer_free(bz);
    fc_buffer_free(bw);
    fc_buffer_free(bo);
    free(y);
    free(z);
    free(w);
    free(ref);
    free(got);
}

int main(void) {
    fc_cuda_ctx *ctx = fc_cuda_init_device(0);
    if (!ctx || !fc_qsa_prefill_available_ctx(ctx)) {
        printf("RESULT gate=FAIL red=PASS (no device or QSA module)\n");
        return 1;
    }
    /* tiny model shape; budget 2 blocks so selection starts at p = 11 */
    const fc_qsa_shape tiny = { 2, 32, 4, 2, 8, 1e-6f, 1, 4, 2, 32, 80, 0.17677669f, FC_KV_FP32, 0, 0 };
    fc_qsa_shape tiny32 = tiny;
    tiny32.idx_f16 = 0;
    const int tiny_chunks[] = { 1, 3, 7, 64 };
    test_layer(ctx, "tiny", &tiny, 66, tiny_chunks, 4, 16);
    test_layer(ctx, "tiny-f32idx", &tiny32, 66, tiny_chunks, 4, 16);
    /* Qwen4 shape; selection from p = 2051 */
    const fc_qsa_shape real = { 4, 128, 4, 512, 64, 1e-6f, 1, 16, 2, 256, 4608, 0.0625f, FC_KV_FP32, 0, 0 };
    const int real_chunks[] = { 512, 64, 7, 1 };
    test_layer(ctx, "qwen4", &real, 4502, real_chunks, 4, 256);
    /* f16 / Q8_0 KV caches (tiny: every row checked; Qwen4 shape: past the shortcut) */
    const int kv_chunks[] = { 512, 7 };
    fc_qsa_shape tiny8 = tiny, real16 = real, real8 = real;
    tiny8.kv_type = FC_KV_Q8;
    real16.kv_type = FC_KV_F16;
    real8.kv_type = FC_KV_Q8;
    fc_qsa_shape tiny4 = tiny, real4 = real;   /* Q4 + shadow: Qwen3.6's sink 4 / window 128 */
    tiny4.kv_type = real4.kv_type = FC_KV_Q4;
    tiny4.sink = 2;
    tiny4.win = 8;
    real4.sink = 4;
    real4.win = 128;
    const int q4_chunks[] = { 64, 7 };
    fc_qsa_shape tiny8w = tiny4, real8w = real4;   /* Q8_0 body + the same shadow */
    tiny8w.kv_type = real8w.kv_type = FC_KV_Q8W;
    if (!fc_qsa_kv_available_ctx(ctx, FC_KV_F16) || !fc_qsa_kv_available_ctx(ctx, FC_KV_Q8) ||
        !fc_qsa_kv_available_ctx(ctx, FC_KV_Q4) || !fc_qsa_kv_available_ctx(ctx, FC_KV_Q8W))
        check(0, "f16 / Q8_0 / Q4 / Q8W KV kernels missing from the PTX");
    else {
        test_layer(ctx, "tiny-kv8", &tiny8, 66, tiny_chunks, 4, 16);
        test_layer(ctx, "qwen4-kv16", &real16, 4502, kv_chunks, 2, 256);
        test_layer(ctx, "qwen4-kv8", &real8, 4502, kv_chunks, 2, 256);
        test_layer(ctx, "tiny-kv4", &tiny4, 66, tiny_chunks, 4, 16);
        test_layer(ctx, "qwen4-kv4", &real4, 4502, q4_chunks, 2, 256);
        test_layer(ctx, "tiny-kv8w", &tiny8w, 66, tiny_chunks, 4, 16);
        test_layer(ctx, "qwen4-kv8w", &real8w, 4502, q4_chunks, 2, 256);
    }
    test_topk_rows(ctx, 3000, 1, 1);
    test_topk_rows(ctx, 3000, 0, 1);
    test_topk_rows(ctx, 10000, 0, 0);
    test_topk_rows(ctx, 65536, 1, 0);
    test_gdn_gate(ctx, 32, 128);
    test_gdn_gate(ctx, 4, 16);
    fc_cuda_ctx_free(ctx);

    printf("RESULT gate=%s red=%s\n", g_fail ? "FAIL" : "PASS", g_red_missed ? "PASS" : "FAIL");
    return g_fail || g_red_missed ? 1 : 0;
}
