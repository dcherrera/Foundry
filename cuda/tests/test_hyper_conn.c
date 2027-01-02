/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_hyper_conn.c — hyper-connection mixer + combine vs a host reference (ONE K80 die)
 *
 * Reference: the mixer math written out plainly (per-stream RMS norm, [D;J] rows, silu,
 * U rows, sigmoid, stream mean, combine), dot products accumulated in double so the
 * measured error is the kernel's. Every array a call writes (combined X, Xn, lo, inject,
 * m) must sit within HC_TOL of it, as max |gpu - ref| / max |ref|; the worst error per case
 * is printed so the tolerance can be read against it.
 *
 * Shapes: Qwen4 (n_embd 2048, 4 streams, rank 256; BF16, F32 and Q8_0 weights; the merged
 * [D;J] tensor as two views), the tiny test model (64, 4, 8), and the CPU reference's
 * worked example (4, 4, 2; F32), whose expected values were computed independently in
 * float64. Batched calls must give each token the bits of a one-token call. The launch
 * census must show 2 launches per one-token mixer (combine fused), 3 per batched mixer and
 * 1 per standalone combine. A Q8_0 mixer must give exactly the bits of the same weights
 * widened to F32 (what a loader without the Q8_0 kernels uploads), decode and batched (partial
 * token tiles and a full prefill chunk included), and the lanes layout (fc_hc_q8l_pack) exactly
 * the bits of GGUF Q8_0, on every path and at 4, 2 and 1 rounds per group. Batches of FC_HC_BATCH_MIN_N tokens or more
 * (default 16) take the large-batch kernels: the "large batch" and "chunk" cases check their
 * bits against one-token calls; run the suite again with FC_HC_BATCH_MIN_N=2 to put every
 * batch through them, and with FC_HC_BATCH_MIN_N=0 for none.
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_HC_RED=1, 2, 3, 4 or 8 (hyper_conn.cu;
 * 8 = the batched norm by stream, fc_hc_norm_s);
 * each mutation must fail this test.
 *
 * Build: make USE_CUDA=1 test-hyper-conn. `test_hyper_conn --timing N` runs only the timing
 * at n = N (1, 2, 3, 4, 8, 16, 64 or 256). `--direct N` makes 20 direct Q8_0 mixer calls at
 * n = N and nothing else, for a profiler. `--dump FILE` writes every output of a fixed set of
 * calls (Q8_0, BF16, F32; n = 1 to 37) from a fixed seed, so two builds' files compare byte
 * for byte (a kernel change that must not move a bit); lanes layout included. A one-token Q8_0 /
 * lanes mixer runs the norm by stream + nx4 tile unless FC_HC_NX4_ONE=0: both dumps must be equal.
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define HC_TOL 1e-4f
#define HC_EPS 1e-6f
#define HC_GGUF_F32 0
#define HC_GGUF_BF16 30
#define HC_GGUF_Q80 8
#define HC_Q8L FC_HC_WTYPE_Q8_0_LANES
#define HC_FAIL 1e30f   /* finite: the build uses -ffast-math */

static fc_cuda_ctx *g_ctx;
static int g_timing_only;   /* --timing N: only the timing at n = N (for a profiler) */
static uint32_t g_rng = 0x9E3779B9u;

static float rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;   /* [-1, 1) */
}

static uint16_t bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_value(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

typedef struct {
    int e, hc, lr, wtype, inject;
} hc_shape;

/* Weights as the floats the device decodes (BF16-rounded / Q8_0-dequantized as wtype says) and
 * on the device; Q8_0 keeps its GGUF blocks too. */
typedef struct {
    hc_shape sh;
    float *gamma, *dj, *up;   /* dj [lr (+ hc)][hc * e], inject rows last; up [hc * e][lr] */
    uint8_t *dj_q, *up_q;     /* Q8_0 blocks of dj / up (wtype Q8_0) */
    fc_buffer *d_gamma, *d_dj, *d_up, *v_inj;
    fc_hc_weights w;
} hc_model;

static uint16_t f16_bits(float f) {   /* round to nearest even; |f| < 65504, normal or 0 */
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int)((u >> 23) & 0xFF) - 127 + 15;
    if (exp <= 0)
        return (uint16_t)sign;
    uint32_t m = u & 0x7FFFFFu, h = ((uint32_t)exp << 10) | (m >> 13);
    const uint32_t rest = m & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u)))
        h++;
    return (uint16_t)(sign | h);
}

static float f16_value(uint16_t h) {   /* normal or 0 */
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 31u, m = h & 0x3FFu;
    const uint32_t u = exp ? sign | ((exp - 15 + 127) << 23) | (m << 13) : sign;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* v (count a multiple of 32) to GGUF Q8_0 blocks in q, and v to the values they decode to
 * (d * code, one fp32 rounding: the host dequantization). */
static void q8_quantize(float *v, size_t count, uint8_t *q) {
    for (size_t b = 0; b < count / 32; b++) {
        float amax = 0.0f;
        for (int k = 0; k < 32; k++)
            amax = fabsf(v[b * 32 + k]) > amax ? fabsf(v[b * 32 + k]) : amax;
        const uint16_t d16 = f16_bits(amax / 127.0f);
        const float d = f16_value(d16), id = d ? 1.0f / d : 0.0f;
        uint8_t *blk = q + b * 34;
        blk[0] = (uint8_t)d16;
        blk[1] = (uint8_t)(d16 >> 8);
        for (int k = 0; k < 32; k++) {
            const int code = (int)roundf(v[b * 32 + k] * id);
            blk[2 + k] = (uint8_t)(int8_t)code;
            v[b * 32 + k] = d * (float)code;
        }
    }
}

static fc_buffer *upload_rows(const float *v, size_t count, int wtype) {
    if (wtype == HC_GGUF_F32)
        return fc_buffer_from_ptr_ctx(g_ctx, v, count * sizeof(float));
    uint16_t *b = malloc(count * sizeof(*b));
    for (size_t i = 0; i < count; i++)
        b[i] = bf16_bits(v[i]);
    fc_buffer *buf = fc_buffer_from_ptr_ctx(g_ctx, b, count * sizeof(*b));
    free(b);
    return buf;
}

static void fill_rows(float *v, size_t count, float scale, int wtype) {
    for (size_t i = 0; i < count; i++) {
        v[i] = rnd() * scale;
        if (wtype == HC_GGUF_BF16)
            v[i] = bf16_value(bf16_bits(v[i]));
    }
}

static int is_q8(int wtype) { return wtype == HC_GGUF_Q80 || wtype == HC_Q8L; }

/* Bytes of a row of cols weights of wtype. */
static size_t row_bytes(int wtype, size_t cols) {
    return is_q8(wtype) ? cols / 32 * 34 : cols * (wtype == HC_GGUF_F32 ? 4 : 2);
}

/* GGUF Q8_0 rows (q, in place) to the lanes layout. */
static void q8l_pack_rows(uint8_t *q, size_t rows, size_t cols) {
    const size_t stride = cols / 32 * 34;
    uint8_t *t = malloc(rows * stride);
    if (!t || fc_hc_q8l_pack(q, t, rows, cols, stride) != 0) {
        printf("    fc_hc_q8l_pack refused\n");
        free(t);
        return;
    }
    memcpy(q, t, rows * stride);
    free(t);
}

static void model_upload(hc_model *md) {
    const hc_shape *s = &md->sh;
    const size_t hcd = (size_t)s->hc * s->e, rows = (size_t)s->lr + (s->inject ? s->hc : 0);
    const size_t ds = row_bytes(s->wtype, hcd), us = row_bytes(s->wtype, (size_t)s->lr);
    md->d_gamma = fc_buffer_from_ptr_ctx(g_ctx, md->gamma, hcd * sizeof(float));
    if (is_q8(s->wtype)) {
        md->d_dj = fc_buffer_from_ptr_ctx(g_ctx, md->dj_q, rows * ds);
        md->d_up = fc_buffer_from_ptr_ctx(g_ctx, md->up_q, hcd * us);
    } else {
        md->d_dj = upload_rows(md->dj, rows * hcd, s->wtype);
        md->d_up = upload_rows(md->up, hcd * s->lr, s->wtype);
    }
    md->v_inj = s->inject ? fc_buffer_offset_view(md->d_dj, (size_t)s->lr * ds) : NULL;
    md->w = (fc_hc_weights){ md->d_gamma, md->d_dj, md->v_inj, md->d_up, s->wtype, (int)ds,
                             (int)us };
}

static void model_init(hc_model *md, const hc_shape *s) {
    const size_t hcd = (size_t)s->hc * s->e, rows = (size_t)s->lr + (s->inject ? s->hc : 0);
    memset(md, 0, sizeof(*md));
    md->sh = *s;
    md->gamma = malloc(hcd * sizeof(float));
    md->dj = malloc(rows * hcd * sizeof(float));
    md->up = malloc(hcd * s->lr * sizeof(float));
    for (size_t i = 0; i < hcd; i++)
        md->gamma[i] = 1.0f + 0.5f * rnd();
    fill_rows(md->dj, rows * hcd, 2.0f / sqrtf((float)hcd), s->wtype);
    fill_rows(md->up, hcd * s->lr, 3.0f / sqrtf((float)s->lr), s->wtype);
    if (is_q8(s->wtype)) {
        md->dj_q = malloc(rows * hcd / 32 * 34);
        md->up_q = malloc(hcd * s->lr / 32 * 34);
        q8_quantize(md->dj, rows * hcd, md->dj_q);
        q8_quantize(md->up, hcd * s->lr, md->up_q);
        if (s->wtype == HC_Q8L) {
            q8l_pack_rows(md->dj_q, rows, hcd);
            q8l_pack_rows(md->up_q, hcd, (size_t)s->lr);
        }
    }
    model_upload(md);
}

/* The same weights as F32 rows (the widening a loader without the Q8_0 kernels uploads). */
static void model_widen(const hc_model *src, hc_model *md) {
    const hc_shape *s = &src->sh;
    const size_t hcd = (size_t)s->hc * s->e, rows = (size_t)s->lr + (s->inject ? s->hc : 0);
    memset(md, 0, sizeof(*md));
    md->sh = *s;
    md->sh.wtype = HC_GGUF_F32;
    md->gamma = malloc(hcd * sizeof(float));
    md->dj = malloc(rows * hcd * sizeof(float));
    md->up = malloc(hcd * s->lr * sizeof(float));
    memcpy(md->gamma, src->gamma, hcd * sizeof(float));
    memcpy(md->dj, src->dj, rows * hcd * sizeof(float));
    memcpy(md->up, src->up, hcd * s->lr * sizeof(float));
    model_upload(md);
}

/* The same GGUF Q8_0 weights (src) in the lanes layout. */
static void model_lanes(const hc_model *src, hc_model *md) {
    const hc_shape *s = &src->sh;
    const size_t hcd = (size_t)s->hc * s->e, rows = (size_t)s->lr + (s->inject ? s->hc : 0);
    const size_t dq = rows * hcd / 32 * 34, uq = hcd * s->lr / 32 * 34;
    memset(md, 0, sizeof(*md));
    md->sh = *s;
    md->sh.wtype = HC_Q8L;
    md->gamma = malloc(hcd * sizeof(float));
    md->dj = malloc(rows * hcd * sizeof(float));
    md->up = malloc(hcd * s->lr * sizeof(float));
    md->dj_q = malloc(dq);
    md->up_q = malloc(uq);
    memcpy(md->gamma, src->gamma, hcd * sizeof(float));
    memcpy(md->dj, src->dj, rows * hcd * sizeof(float));
    memcpy(md->up, src->up, hcd * s->lr * sizeof(float));
    memcpy(md->dj_q, src->dj_q, dq);
    memcpy(md->up_q, src->up_q, uq);
    q8l_pack_rows(md->dj_q, rows, hcd);
    q8l_pack_rows(md->up_q, hcd, (size_t)s->lr);
    model_upload(md);
}

static void model_free(hc_model *md) {
    fc_buffer_free_view(md->v_inj);
    fc_buffer_free(md->d_gamma);
    fc_buffer_free(md->d_dj);
    fc_buffer_free(md->d_up);
    free(md->gamma);
    free(md->dj);
    free(md->up);
    free(md->dj_q);
    free(md->up_q);
}

/* One token: Xc = combine(X, y, injp) (or X), then the mixer on Xc. */
static void ref_mix(const hc_model *md, const float *X, const float *y, const float *injp,
                    float *Xc, float *m, float *inj, float *xn, float *lo) {
    const int e = md->sh.e, hc = md->sh.hc, lr = md->sh.lr, hcd = hc * e;
    const float inv_hc = 1.0f / (float)hc;
    memcpy(Xc, X, (size_t)hcd * sizeof(float));
    for (int s = 0; y && s < hc; s++) {
        const float w = 2.0f * sigm(injp[s]);
        for (int i = 0; i < e; i++)
            Xc[s * e + i] += w * y[i];
    }
    for (int s = 0; s < hc; s++) {
        double ss = 0.0;
        for (int i = 0; i < e; i++)
            ss += (double)Xc[s * e + i] * Xc[s * e + i];
        const float inv = 1.0f / sqrtf((float)ss / (float)e + HC_EPS);
        for (int i = 0; i < e; i++)
            xn[s * e + i] = Xc[s * e + i] * inv * md->gamma[s * e + i];
    }
    for (int r = 0; r < lr + (md->sh.inject ? hc : 0); r++) {
        double acc = 0.0;
        for (int k = 0; k < hcd; k++)
            acc += (double)md->dj[(size_t)r * hcd + k] * xn[k];
        const float v = (float)acc * inv_hc;
        if (r < lr)
            lo[r] = v * sigm(v);
        else
            inj[r - lr] = v;
    }
    for (int i = 0; i < e; i++) {
        float acc = 0.0f;
        for (int s = 0; s < hc; s++) {
            double g = 0.0;
            for (int c = 0; c < lr; c++)
                g += (double)md->up[(size_t)(s * e + i) * lr + c] * lo[c];
            acc += xn[s * e + i] * sigm((float)g);
        }
        m[i] = acc * inv_hc;
    }
}

/* NaN or inf by its bits: -ffast-math folds x != x away. */
static int bad_float(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static float rel_err(const float *got, const float *want, size_t n) {
    float diff = 0.0f, mag = 1e-30f;
    for (size_t i = 0; i < n; i++) {
        if (bad_float(got[i]))
            return HC_FAIL;
        const float d = fabsf(got[i] - want[i]);
        diff = d > diff ? d : diff;
        mag = fabsf(want[i]) > mag ? fabsf(want[i]) : mag;
    }
    return diff / mag;
}

/* Device side of one mixer call over n tokens; host copies of the outputs after run. */
typedef struct {
    int n;
    float *X, *y, *injp;                     /* inputs (y, injp NULL: no combine) */
    float *Xc, *m, *inj, *xn, *lo;           /* outputs read back */
    fc_buffer *dX, *dy, *dinjp, *dXo, *dm, *dinj, *dxn, *dlo;
} hc_call;

static void call_init(hc_call *c, const hc_shape *s, int n, int with_y) {
    const size_t hcd = (size_t)s->hc * s->e;
    memset(c, 0, sizeof(*c));
    c->n = n;
    c->X = malloc(n * hcd * sizeof(float));
    for (size_t i = 0; i < n * hcd; i++)
        c->X[i] = 2.0f * rnd() + 0.3f;
    c->dX = fc_buffer_from_ptr_ctx(g_ctx, c->X, n * hcd * sizeof(float));
    if (with_y) {
        c->y = malloc((size_t)n * s->e * sizeof(float));
        c->injp = malloc((size_t)n * s->hc * sizeof(float));
        for (size_t i = 0; i < (size_t)n * s->e; i++)
            c->y[i] = rnd();
        for (size_t i = 0; i < (size_t)n * s->hc; i++)
            c->injp[i] = 2.0f * rnd();
        c->dy = fc_buffer_from_ptr_ctx(g_ctx, c->y, (size_t)n * s->e * sizeof(float));
        c->dinjp = fc_buffer_from_ptr_ctx(g_ctx, c->injp, (size_t)n * s->hc * sizeof(float));
        c->dXo = fc_buffer_alloc_ctx(g_ctx, n * hcd * sizeof(float));
    }
    c->Xc = calloc(n * hcd, sizeof(float));
    c->m = calloc((size_t)n * s->e, sizeof(float));
    c->inj = calloc((size_t)n * s->hc, sizeof(float));
    c->xn = calloc(n * hcd, sizeof(float));
    c->lo = calloc((size_t)n * s->lr, sizeof(float));
    c->dm = fc_buffer_alloc_ctx(g_ctx, (size_t)n * s->e * sizeof(float));
    c->dinj = s->inject ? fc_buffer_alloc_ctx(g_ctx, (size_t)n * s->hc * sizeof(float)) : NULL;
    c->dxn = fc_buffer_alloc_ctx(g_ctx, n * hcd * sizeof(float));
    c->dlo = fc_buffer_alloc_ctx(g_ctx, (size_t)n * s->lr * sizeof(float));
}

static fc_hc_io call_io(const hc_call *c) {
    return (fc_hc_io){ c->dX, c->dy, c->dinjp, c->dXo, c->dm, c->dinj, c->dxn, c->dlo };
}

static int call_run(hc_call *c, const hc_model *md) {
    const fc_hc_dims d = { md->sh.e, md->sh.hc, md->sh.lr, HC_EPS };
    const fc_hc_io io = call_io(c);
    if (fc_hc_mix_ctx(g_ctx, &d, &md->w, &io, c->n) != 0)
        return -1;
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu(c->y ? c->dXo : c->dX, c->Xc);
    fc_buffer_to_cpu(c->dm, c->m);
    if (c->dinj)
        fc_buffer_to_cpu(c->dinj, c->inj);
    fc_buffer_to_cpu(c->dxn, c->xn);
    fc_buffer_to_cpu(c->dlo, c->lo);
    return 0;
}

static void call_free(hc_call *c) {
    fc_buffer *bufs[] = { c->dX, c->dy, c->dinjp, c->dXo, c->dm, c->dinj, c->dxn, c->dlo };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        fc_buffer_free(bufs[i]);
    free(c->X);
    free(c->y);
    free(c->injp);
    free(c->Xc);
    free(c->m);
    free(c->inj);
    free(c->xn);
    free(c->lo);
}

/* Worst error over the n tokens of every array the call writes, against ref_mix. */
static float call_check(const hc_call *c, const hc_model *md, const char *name) {
    const hc_shape *s = &md->sh;
    const size_t hcd = (size_t)s->hc * s->e;
    float *Xc = malloc(hcd * sizeof(float)), *m = malloc(s->e * sizeof(float));
    float *xn = malloc(hcd * sizeof(float)), *lo = malloc(s->lr * sizeof(float));
    float inj[4] = { 0 }, err[5] = { 0 };
    for (int t = 0; t < c->n; t++) {
        ref_mix(md, c->X + t * hcd, c->y ? c->y + (size_t)t * s->e : NULL,
                c->injp ? c->injp + (size_t)t * s->hc : NULL, Xc, m, inj, xn, lo);
        const float e5[5] = { rel_err(c->Xc + t * hcd, Xc, hcd), rel_err(c->xn + t * hcd, xn, hcd),
                              rel_err(c->lo + (size_t)t * s->lr, lo, s->lr),
                              s->inject ? rel_err(c->inj + (size_t)t * s->hc, inj, s->hc) : 0.0f,
                              rel_err(c->m + (size_t)t * s->e, m, s->e) };
        for (int k = 0; k < 5; k++)
            err[k] = e5[k] > err[k] ? e5[k] : err[k];
    }
    float worst = 0.0f;
    for (int k = 0; k < 5; k++)
        worst = err[k] > worst ? err[k] : worst;
    printf("    %-28s n=%-3d X %.2e  xn %.2e  lo %.2e  inj %.2e  m %.2e\n", name, c->n, err[0],
           err[1], err[2], err[3], err[4]);
    free(Xc);
    free(m);
    free(xn);
    free(lo);
    return worst;
}

/* Run and check one case; with check_tokens, each token alone must give the batched bits. */
static float run_case(const hc_shape *s, int n, int with_y, int check_tokens, const char *name) {
    hc_model md;
    hc_call c;
    model_init(&md, s);
    call_init(&c, s, n, with_y);
    float worst = call_run(&c, &md) == 0 ? call_check(&c, &md, name) : HC_FAIL;
    for (int t = 0; check_tokens && t < n && worst <= HC_TOL; t++) {
        const size_t hcd = (size_t)s->hc * s->e;
        hc_call one;
        call_init(&one, s, 1, with_y);
        memcpy(one.X, c.X + t * hcd, hcd * sizeof(float));
        fc_buffer_from_cpu(one.dX, one.X);
        if (with_y) {
            fc_buffer_from_cpu(one.dy, c.y + (size_t)t * s->e);
            fc_buffer_from_cpu(one.dinjp, c.injp + (size_t)t * s->hc);
        }
        if (call_run(&one, &md) != 0 ||
            memcmp(one.m, c.m + (size_t)t * s->e, s->e * sizeof(float)) ||
            memcmp(one.Xc, c.Xc + t * hcd, hcd * sizeof(float)) ||
            (s->inject && memcmp(one.inj, c.inj + (size_t)t * s->hc, s->hc * sizeof(float)))) {
            printf("    %s: token %d alone differs from the batched call\n", name, t);
            worst = HC_FAIL;
        }
        call_free(&one);
    }
    call_free(&c);
    model_free(&md);
    return worst;
}

static void test_qwen4_bf16_decode(void) {
    const hc_shape s = { 2048, 4, 256, HC_GGUF_BF16, 1 };
    ASSERT_TRUE(run_case(&s, 1, 1, 0, "qwen4 bf16 combine+mix") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 1, 0, 0, "qwen4 bf16 mix only") <= HC_TOL);
}

static void test_qwen4_bf16_batch_bits(void) {
    const hc_shape s = { 2048, 4, 256, HC_GGUF_BF16, 1 };
    ASSERT_TRUE(run_case(&s, 7, 1, 1, "qwen4 bf16 batch") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 3, 0, 1, "qwen4 bf16 batch < tile") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 37, 1, 1, "qwen4 bf16 large batch") <= HC_TOL);
}

static void test_qwen4_head_mixer(void) {
    const hc_shape s = { 2048, 4, 256, HC_GGUF_BF16, 0 };
    ASSERT_TRUE(run_case(&s, 1, 1, 0, "qwen4 head mixer") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 5, 1, 1, "qwen4 head mixer batch") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 21, 1, 1, "qwen4 head mixer large batch") <= HC_TOL);
}

static void test_qwen4_f32(void) {
    const hc_shape s = { 2048, 4, 256, HC_GGUF_F32, 1 };
    ASSERT_TRUE(run_case(&s, 6, 1, 1, "qwen4 f32") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 40, 0, 1, "qwen4 f32 large batch") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 256, 1, 1, "qwen4 f32 chunk") <= HC_TOL);
}

/* A Q8_0 mixer against its F32 widening on the same inputs: every output bit for bit. */
static int q80_matches_f32(const hc_shape *s, int n, int with_y, const char *name) {
    hc_model mq, mf;
    hc_call c;
    model_init(&mq, s);
    model_widen(&mq, &mf);
    call_init(&c, s, n, with_y);
    const size_t hcd = (size_t)s->hc * s->e;
    float *keep[5] = { malloc(n * hcd * 4), malloc((size_t)n * s->e * 4), malloc(n * hcd * 4),
                       malloc((size_t)n * s->lr * 4), malloc((size_t)n * s->hc * 4) };
    int same = call_run(&c, &mq) == 0;
    memcpy(keep[0], c.Xc, n * hcd * 4);
    memcpy(keep[1], c.m, (size_t)n * s->e * 4);
    memcpy(keep[2], c.xn, n * hcd * 4);
    memcpy(keep[3], c.lo, (size_t)n * s->lr * 4);
    memcpy(keep[4], c.inj, (size_t)n * s->hc * 4);
    same = same && call_run(&c, &mf) == 0 && !memcmp(keep[0], c.Xc, n * hcd * 4) &&
           !memcmp(keep[1], c.m, (size_t)n * s->e * 4) && !memcmp(keep[2], c.xn, n * hcd * 4) &&
           !memcmp(keep[3], c.lo, (size_t)n * s->lr * 4) &&
           !memcmp(keep[4], c.inj, (size_t)n * s->hc * 4);
    printf("    %-28s n=%-3d Q8_0 vs its F32 widening: %s\n", name, n,
           same ? "bit-identical" : "DIFFERENT");
    for (int k = 0; k < 5; k++)
        free(keep[k]);
    call_free(&c);
    model_free(&mq);
    model_free(&mf);
    return same;
}

/* Lanes layout against GGUF Q8_0 on the same weights and inputs: every output bit for bit. */
static int q8l_matches_q80(const hc_shape *s, int n, int with_y, const char *name) {
    hc_model mq, ml;
    hc_call c;
    model_init(&mq, s);
    model_lanes(&mq, &ml);
    call_init(&c, s, n, with_y);
    const size_t hcd = (size_t)s->hc * s->e;
    float *keep[5] = { malloc(n * hcd * 4), malloc((size_t)n * s->e * 4), malloc(n * hcd * 4),
                       malloc((size_t)n * s->lr * 4), malloc((size_t)n * s->hc * 4) };
    int same = call_run(&c, &mq) == 0;
    memcpy(keep[0], c.Xc, n * hcd * 4);
    memcpy(keep[1], c.m, (size_t)n * s->e * 4);
    memcpy(keep[2], c.xn, n * hcd * 4);
    memcpy(keep[3], c.lo, (size_t)n * s->lr * 4);
    memcpy(keep[4], c.inj, (size_t)n * s->hc * 4);
    same = same && call_run(&c, &ml) == 0 && !memcmp(keep[0], c.Xc, n * hcd * 4) &&
           !memcmp(keep[1], c.m, (size_t)n * s->e * 4) && !memcmp(keep[2], c.xn, n * hcd * 4) &&
           !memcmp(keep[3], c.lo, (size_t)n * s->lr * 4) &&
           !memcmp(keep[4], c.inj, (size_t)n * s->hc * 4);
    printf("    %-28s n=%-3d Q8_0 lanes vs Q8_0: %s\n", name, n,
           same ? "bit-identical" : "DIFFERENT");
    for (int k = 0; k < 5; k++)
        free(keep[k]);
    call_free(&c);
    model_free(&mq);
    model_free(&ml);
    return same;
}

static void test_qwen4_q8l(void) {
    if (!fc_hc_q8l_available_ctx(g_ctx)) {
        printf("    Q8_0 lanes HC kernels not in this PTX -- FAIL\n");
        ASSERT_TRUE(0);
        return;
    }
    const hc_shape s = { 2048, 4, 256, HC_GGUF_Q80, 1 }, h = { 2048, 4, 256, HC_GGUF_Q80, 0 };
    const hc_shape r2 = { 64, 4, 256, HC_GGUF_Q80, 1 };    /* hc * e 256: 2 rounds per group */
    const hc_shape r1 = { 96, 4, 128, HC_GGUF_Q80, 1 };    /* 384 and 128: 1 round */
    const int ns[8] = { 1, 2, 3, 4, 5, 9, 16, 37 };
    for (int k = 0; k < 8; k++) {
        ASSERT_TRUE(q8l_matches_q80(&s, ns[k], 1, "qwen4 q8l = q80"));
        ASSERT_TRUE(q8l_matches_q80(&h, ns[k], 0, "qwen4 q8l = q80, head"));
    }
    ASSERT_TRUE(q8l_matches_q80(&s, 256, 1, "qwen4 q8l = q80, chunk"));
    ASSERT_TRUE(q8l_matches_q80(&r2, 1, 1, "q8l = q80, 2 rounds"));
    ASSERT_TRUE(q8l_matches_q80(&r2, 7, 1, "q8l = q80, 2 rounds"));
    ASSERT_TRUE(q8l_matches_q80(&r1, 1, 1, "q8l = q80, 1 round"));
    ASSERT_TRUE(q8l_matches_q80(&r1, 6, 0, "q8l = q80, 1 round"));
    const hc_shape l = { 2048, 4, 256, HC_Q8L, 1 };
    ASSERT_TRUE(run_case(&l, 1, 1, 0, "qwen4 q8l combine+mix") <= HC_TOL);
    ASSERT_TRUE(run_case(&l, 7, 1, 1, "qwen4 q8l batch") <= HC_TOL);
    uint8_t a[272] = { 0 }, b[272];
    ASSERT_INT_EQ(fc_hc_q8l_pack(a, b, 1, 96, 272), -1);    /* not whole groups of 128 */
    ASSERT_INT_EQ(fc_hc_q8l_pack(a, b, 1, 256, 200), -1);   /* stride shorter than a row */
    ASSERT_INT_EQ(fc_hc_q8l_pack(a, a, 1, 256, 272), -1);   /* in place */
    ASSERT_INT_EQ(fc_hc_q8l_pack(a, b, 1, 256, 272), 0);
}

static void test_qwen4_q80(void) {
    if (!fc_hc_q80_available_ctx(g_ctx)) {
        printf("    Q8_0 HC kernels not in this PTX -- FAIL\n");
        ASSERT_TRUE(0);
        return;
    }
    const hc_shape s = { 2048, 4, 256, HC_GGUF_Q80, 1 }, h = { 2048, 4, 256, HC_GGUF_Q80, 0 };
    ASSERT_TRUE(run_case(&s, 1, 1, 0, "qwen4 q80 combine+mix") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 7, 1, 1, "qwen4 q80 batch") <= HC_TOL);
    ASSERT_TRUE(run_case(&h, 5, 1, 1, "qwen4 q80 head mixer batch") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 33, 1, 1, "qwen4 q80 large batch") <= HC_TOL);
    ASSERT_TRUE(q80_matches_f32(&s, 1, 1, "qwen4 q80 = f32, decode"));
    ASSERT_TRUE(q80_matches_f32(&s, 9, 1, "qwen4 q80 = f32, batch"));
    /* partial token tiles, a prefill chunk */
    ASSERT_TRUE(q80_matches_f32(&s, 37, 0, "qwen4 q80 = f32, batch"));
    ASSERT_TRUE(q80_matches_f32(&s, 256, 1, "qwen4 q80 = f32, chunk"));
    ASSERT_TRUE(q80_matches_f32(&h, 1, 0, "qwen4 q80 = f32, head"));
}

static void test_tiny_model_shape(void) {
    const hc_shape s = { 64, 4, 8, HC_GGUF_BF16, 1 }, h = { 64, 4, 8, HC_GGUF_BF16, 0 };
    ASSERT_TRUE(run_case(&s, 5, 1, 1, "tiny bf16") <= HC_TOL);
    ASSERT_TRUE(run_case(&h, 2, 0, 1, "tiny head mixer") <= HC_TOL);
    ASSERT_TRUE(run_case(&s, 17, 1, 1, "tiny bf16 large batch") <= HC_TOL);
}

/* The CPU reference's worked example (4 streams of 4, rank 2, F32), expected values from
 * float64: the mixer outputs and combine(X0, Y, INJ_WANT). */
static const float X0[16] = { -0.705f, -1.397f, 0.604f, -1.71f, 0.144f, -0.537f, -1.768f, 0.03f,
    -1.85f, -0.265f, -1.721f, -1.637f, -0.302f, 1.307f, -1.505f, -1.107f };
static const float G0[16] = { 1.051f, 1.179f, 1.031f, 0.959f, 1.191f, 0.819f, 1.143f, 0.916f,
    0.858f, 0.847f, 0.923f, 1.126f, 0.872f, 1.033f, 1.056f, 0.949f };
static const float DJ[96] = { 0.095f, -0.874f, -0.881f, -0.588f, 0.361f, -0.145f, -0.372f, 0.171f,
    -0.094f, -0.4f, 0.589f, 0.398f, -0.512f, 0.149f, 0.05f, 0.75f, 0.459f, -0.424f, 0.96f,
    -0.764f, -0.164f, 0.514f, -0.696f, -0.022f, -0.922f, 0.336f, 0.529f, 0.146f, 0.751f, -0.373f,
    0.391f, 0.189f, 0.16f, -0.088f, 0.68f, 0.889f, -0.052f, 0.328f, -0.879f, 0.403f, 0.294f,
    0.986f, 0.644f, -0.431f, -0.228f, 0.337f, -0.955f, -0.077f, -0.664f, -0.766f, -0.882f,
    0.536f, -0.741f, -0.505f, -0.218f, 0.743f, -0.839f, -0.102f, 0.099f, 0.767f, 0.639f, 0.728f,
    -0.443f, -0.169f, -0.282f, 0.768f, 0.915f, -0.698f, -0.648f, -0.536f, -0.533f, -0.03f, 0.178f,
    -0.475f, -0.992f, -0.162f, -0.261f, 0.133f, 0.906f, 0.381f, 0.031f, 0.235f, 0.352f, -0.892f,
    0.799f, 0.56f, 0.749f, 0.596f, -0.215f, -0.202f, -0.793f, 0.269f, -0.876f, -0.865f, -0.582f,
    -0.675f };
static const float UP[32] = { -0.32f, -0.895f, -1.0f, -0.697f, -0.797f, -0.273f, -0.949f, 0.749f,
    0.228f, -0.703f, -0.495f, -0.305f, -0.272f, -0.754f, 0.698f, 0.986f, -0.068f, -0.032f,
    -0.828f, -0.796f, -0.315f, -0.47f, 0.658f, -0.677f, -0.954f, 0.902f, 0.057f, -0.707f, 0.086f,
    -0.946f, 0.056f, 0.957f };
static const float Y[4] = { 0.727f, 0.392f, -0.478f, -0.267f };
static const float M_WANT[4] = { -0.20466159f, -0.0795639076f, -0.446217121f, -0.449455204f };
static const float INJ_WANT[4] = { 0.538280231f, 0.550842798f, 0.39630556f, 0.173994345f };
static const float XC_WANT[16] = { 0.213073434f, -0.901972784f, 0.000369874528f, -2.04717415f,
    1.06631743f, -0.0396844141f, -2.37442054f, -0.30873281f, -0.980799224f, 0.203674971f,
    -2.29249652f, -1.95622504f, 0.488087864f, 1.73301712f, -2.02448005f, -1.39716982f };

static void test_worked_example(void) {
    hc_model md;
    memset(&md, 0, sizeof(md));
    md.sh = (hc_shape){ 4, 4, 2, HC_GGUF_F32, 1 };
    md.gamma = malloc(sizeof(G0));
    md.dj = malloc(sizeof(DJ));
    md.up = malloc(sizeof(UP));
    memcpy(md.gamma, G0, sizeof(G0));
    memcpy(md.dj, DJ, sizeof(DJ));
    memcpy(md.up, UP, sizeof(UP));
    model_upload(&md);
    hc_call c;
    call_init(&c, &md.sh, 1, 0);
    memcpy(c.X, X0, sizeof(X0));
    fc_buffer_from_cpu(c.dX, c.X);
    const int rc = call_run(&c, &md);
    fc_buffer *dy = fc_buffer_from_ptr_ctx(g_ctx, Y, sizeof(Y));
    fc_buffer *dj = fc_buffer_from_ptr_ctx(g_ctx, INJ_WANT, sizeof(INJ_WANT));
    const fc_hc_dims d = { 4, 4, 2, HC_EPS };
    float xc[16] = { 0 };
    const int rc2 = fc_hc_combine_ctx(g_ctx, &d, c.dX, dy, dj, 1);
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu(c.dX, xc);
    float worst = 0.0f;
    for (int i = 0; i < 4; i++) {
        worst = fmaxf(worst, fabsf(c.m[i] - M_WANT[i]));
        worst = fmaxf(worst, fabsf(c.inj[i] - INJ_WANT[i]));
    }
    for (int i = 0; i < 16; i++)
        worst = fmaxf(worst, fabsf(xc[i] - XC_WANT[i]));
    printf("    worked example (float64 values): max abs err %.2e\n", worst);
    fc_buffer_free(dy);
    fc_buffer_free(dj);
    call_free(&c);
    model_free(&md);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(rc2, 0);
    ASSERT_TRUE(worst <= 2e-6f);
}

static void test_standalone_combine(void) {
    const int e = 2048, hc = 4, n = 3;
    const size_t total = (size_t)n * hc * e;
    float *X = malloc(total * sizeof(float)), *want = malloc(total * sizeof(float));
    float *got = malloc(total * sizeof(float)), y[3 * 2048], inj[12];
    for (size_t i = 0; i < total; i++)
        X[i] = 3.0f * rnd();
    for (int i = 0; i < n * e; i++)
        y[i] = rnd();
    for (int i = 0; i < n * hc; i++)
        inj[i] = 2.0f * rnd();
    for (size_t k = 0; k < total; k++) {
        const int t = (int)(k / ((size_t)hc * e)), s = (int)(k / e) % hc, i = (int)(k % e);
        want[k] = X[k] + 2.0f * sigm(inj[t * hc + s]) * y[t * e + i];
    }
    fc_buffer *dX = fc_buffer_from_ptr_ctx(g_ctx, X, total * sizeof(float));
    fc_buffer *dy = fc_buffer_from_ptr_ctx(g_ctx, y, sizeof(y));
    fc_buffer *dj = fc_buffer_from_ptr_ctx(g_ctx, inj, sizeof(inj));
    const fc_hc_dims d = { e, hc, 256, HC_EPS };
    const int rc = fc_hc_combine_ctx(g_ctx, &d, dX, dy, dj, n);
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu(dX, got);
    const float err = rel_err(got, want, total);
    printf("    standalone combine n=%d: %.2e\n", n, err);
    fc_buffer_free(dX);
    fc_buffer_free(dy);
    fc_buffer_free(dj);
    free(X);
    free(want);
    free(got);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_TRUE(err <= HC_TOL);
}

static unsigned long long launches_now(void) {
    fc_call_census cs;
    fc_call_census_read(&cs);
    return cs.launches;
}

/* A decoder layer is mix(attn) + block + mix(ffn) + MoE; a one-token mixer must cost 2
 * launches with the combine inside, a batched one 3, and the standalone combine 1. */
static void test_launch_count(void) {
    const hc_shape s = { 2048, 4, 256, HC_GGUF_BF16, 1 };
    hc_model md;
    hc_call c, b;
    model_init(&md, &s);
    call_init(&c, &s, 1, 1);
    call_init(&b, &s, 8, 1);
    const fc_hc_dims d = { s.e, s.hc, s.lr, HC_EPS };
    const fc_hc_io io = call_io(&c), iob = call_io(&b);
    fc_call_census_enable(1);
    const unsigned long long l0 = launches_now();
    const int rc = fc_hc_mix_ctx(g_ctx, &d, &md.w, &io, 1);
    const unsigned long long l1 = launches_now();
    const int rc2 = fc_hc_combine_ctx(g_ctx, &d, c.dX, c.dy, c.dinjp, 1);
    const unsigned long long l2 = launches_now();
    const int rc3 = fc_hc_mix_ctx(g_ctx, &d, &md.w, &iob, 8);
    const unsigned long long l3 = launches_now();
    fc_call_census_enable(0);
    fc_sync_ctx(g_ctx);
    printf("    launches: mixer (combine fused) %llu, per layer %llu; standalone combine %llu; "
           "8-token mixer %llu\n", l1 - l0, 2 * (l1 - l0), l2 - l1, l3 - l2);
    call_free(&c);
    call_free(&b);
    model_free(&md);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(rc2, 0);
    ASSERT_INT_EQ((long)(l1 - l0), 2);
    ASSERT_INT_EQ(rc3, 0);
    ASSERT_INT_EQ((long)(l2 - l1), 1);
    ASSERT_INT_EQ((long)(l3 - l2), 3);
}

/* One-token lanes mixer: 3 launches (norm by stream, nx4 [D;J], U); 2 with FC_HC_NX4_ONE=0. */
static void test_launch_count_q8l_one(void) {
    if (!fc_hc_q8l_available_ctx(g_ctx))
        return;
    const char *e = getenv("FC_HC_NX4_ONE");   /* fc_cuda.c reads it once per process */
    const long want = e && e[0] == '0' ? 2 : 3;
    const hc_shape s = { 2048, 4, 256, HC_GGUF_Q80, 1 };
    hc_model q, md;
    hc_call c;
    model_init(&q, &s);
    model_lanes(&q, &md);
    model_free(&q);
    call_init(&c, &s, 1, 1);
    const fc_hc_dims d = { s.e, s.hc, s.lr, HC_EPS };
    const fc_hc_io io = call_io(&c);
    fc_call_census_enable(1);
    const unsigned long long l0 = launches_now();
    const int rc = fc_hc_mix_ctx(g_ctx, &d, &md.w, &io, 1);
    const unsigned long long l1 = launches_now();
    fc_call_census_enable(0);
    fc_sync_ctx(g_ctx);
    printf("    launches: one-token lanes mixer %llu (want %ld)\n", l1 - l0, want);
    call_free(&c);
    model_free(&md);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ((long)(l1 - l0), want);
}

/* Bad shapes, types and buffers are refused before anything launches. */
static void test_refusals(void) {
    const hc_shape s = { 64, 4, 8, HC_GGUF_BF16, 1 };
    hc_model md;
    hc_call c;
    model_init(&md, &s);
    call_init(&c, &s, 1, 1);
    fc_hc_dims d = { s.e, s.hc, s.lr, HC_EPS };
    fc_hc_io io = call_io(&c);
    fc_hc_weights w = md.w;
    fc_call_census_enable(1);
    const unsigned long long l0 = launches_now();
    w.wtype = 1;                                   /* F16: not supported */
    ASSERT_INT_EQ(fc_hc_mix_ctx(g_ctx, &d, &w, &io, 1), -1);
    w = md.w;
    w.wtype = 8;                                   /* Q8_0 rows shorter than the shape's */
    w.up_stride = 34;
    ASSERT_INT_EQ(fc_hc_mix_ctx(g_ctx, &d, &w, &io, 1), -1);
    w = md.w;
    w.wtype = HC_Q8L;                              /* lanes layout: rows not whole groups */
    w.down_stride = w.up_stride = 34 * 8;
    ASSERT_INT_EQ(fc_hc_mix_ctx(g_ctx, &d, &w, &io, 1), -1);
    w = md.w;
    io.X_out = io.X;                               /* aliasing */
    ASSERT_INT_EQ(fc_hc_mix_ctx(g_ctx, &d, &w, &io, 1), -1);
    io = call_io(&c);
    io.inject = NULL;                              /* inject weights without an output */
    ASSERT_INT_EQ(fc_hc_mix_ctx(g_ctx, &d, &w, &io, 1), -1);
    io = call_io(&c);
    ASSERT_INT_EQ(fc_hc_mix_ctx(g_ctx, &d, &w, &io, 2), -1);   /* buffers hold 1 token */
    d.hc = 5;
    ASSERT_INT_EQ(fc_hc_mix_ctx(g_ctx, &d, &w, &io, 1), -1);
    ASSERT_INT_EQ(fc_hc_combine_ctx(g_ctx, &d, c.dX, c.dy, c.dinjp, 1), -1);
    const unsigned long long l1 = launches_now();
    fc_call_census_enable(0);
    call_free(&c);
    model_free(&md);
    ASSERT_INT_EQ((long)(l1 - l0), 0);
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

/* GPU time per call: k calls captured into one graph, replayed reps times between two timing
 * events, so the host's launch cost is out of the number. op 0 = mixer, 1 = standalone
 * combine (a one-kernel floor). -1 when graphs or timing events are unavailable. */
static double graph_us_per_call(int op, const fc_hc_dims *d, const fc_hc_weights *w,
                                const fc_hc_io *io, int n) {
    const int k = 20, reps = 10;
    if (fc_graph_begin_ctx(g_ctx) != 0)
        return -1.0;
    int rc = 0;
    for (int i = 0; i < k; i++)
        rc |= op ? fc_hc_combine_ctx(g_ctx, d, io->X, io->y, io->inject_prev, n)
                 : fc_hc_mix_ctx(g_ctx, d, w, io, n);
    fc_graph *g = fc_graph_end_ctx(g_ctx);
    fc_event *a = fc_tevent_create_ctx(g_ctx), *b = fc_tevent_create_ctx(g_ctx);
    float ms = -1.0f;
    if (g && rc == 0 && a && b && fc_graph_launch(g) == 0) {
        fc_sync_ctx(g_ctx);
        fc_tevent_record_ctx(g_ctx, a);
        for (int r = 0; r < reps; r++)
            fc_graph_launch(g);
        fc_tevent_record_ctx(g_ctx, b);
        fc_sync_ctx(g_ctx);
        if (fc_tevent_elapsed_ms(a, b, &ms) != 0)
            ms = -1.0f;
    }
    fc_event_free(a);
    fc_event_free(b);
    fc_graph_free(g);
    return ms < 0.0f ? -1.0 : (double)ms * 1e3 / (k * reps);
}

/* Not a gate: time per mixer at the Qwen4 shape, decode (n = 1) and prefill chunks. "gpu"
 * is the device time with launches back to back (a graph, as a captured forward runs);
 * "host" is one direct call after another, which on the bank host is bound by the
 * driver's launch cost, not the die. */
static void time_mixer(int wtype, const char *tname) {
    const hc_shape s = { 2048, 4, 256, wtype, 1 };
    const int ns[8] = { 1, 2, 3, 4, 8, 16, 64, 256 }, iters = 400;   /* host calls at n = 1 */
    hc_model md;
    model_init(&md, &s);
    const double wbytes = (double)(2 * s.lr + s.hc) * s.hc * s.e *
                          (is_q8(wtype) ? 34.0 / 32.0 : wtype == HC_GGUF_F32 ? 4.0 : 2.0);
    for (int k = 0; k < 8; k++) {
        if (g_timing_only && ns[k] != g_timing_only)
            continue;
        hc_call c;
        call_init(&c, &s, ns[k], 1);
        const fc_hc_dims d = { s.e, s.hc, s.lr, HC_EPS };
        const fc_hc_io io = call_io(&c);
        const int calls = iters / ns[k] > 20 ? iters / ns[k] : 20;
        int rc = 0;
        for (int i = 0; i < calls && rc == 0; i++)   /* warm-up: let the clocks ramp */
            rc = fc_hc_mix_ctx(g_ctx, &d, &md.w, &io, ns[k]);
        fc_sync_ctx(g_ctx);
        const double t0 = now_us();
        for (int i = 0; i < calls && rc == 0; i++)
            rc = fc_hc_mix_ctx(g_ctx, &d, &md.w, &io, ns[k]);
        fc_sync_ctx(g_ctx);
        const double host = (now_us() - t0) / calls;
        const double gpu = graph_us_per_call(0, &d, &md.w, &io, ns[k]);
        const double floor = graph_us_per_call(1, &d, &md.w, &io, ns[k]);
        printf("    timing %-4s n=%-3d gpu %7.1f us per mixer (%6.1f us/token, weights %.0f GB/s, "
               "x80 = %.2f ms/token) | host %7.1f us per call | combine node %.1f us\n",
               tname, ns[k], gpu, gpu / ns[k], wbytes / gpu / 1e3, 80.0 * gpu / ns[k] / 1e3,
               host, floor);
        call_free(&c);
        ASSERT_INT_EQ(rc, 0);
        ASSERT_TRUE(gpu > 0.0);
    }
    model_free(&md);
}

/* --dump: the outputs of a fixed list of calls, in order, to f. Inputs come from the fixed
 * seed, so the file depends only on the kernels and the host launcher. */
static int dump_calls(FILE *f) {
    const int wts[4] = { HC_GGUF_Q80, HC_Q8L, HC_GGUF_BF16, HC_GGUF_F32 };
    const int ns[9] = { 1, 2, 3, 4, 5, 8, 9, 16, 37 };
    int rc = 0;
    for (int w = 0; w < 4; w++) {
        if (wts[w] == HC_Q8L && !fc_hc_q8l_available_ctx(g_ctx))
            continue;
        for (int inject = 1; inject >= 0; inject--) {
            const hc_shape s = { 2048, 4, 256, wts[w] == HC_Q8L ? HC_GGUF_Q80 : wts[w], inject };
            const size_t hcd = (size_t)s.hc * s.e;
            hc_model md;
            model_init(&md, &s);
            if (wts[w] == HC_Q8L) {   /* the same Q8_0 weights in the lanes layout */
                hc_model q = md;
                model_lanes(&q, &md);
                model_free(&q);
            }
            for (int k = 0; k < 9; k++) {
                for (int with_y = 1; with_y >= 0; with_y--) {
                    const int n = ns[k];
                    hc_call c;
                    call_init(&c, &s, n, with_y);
                    rc |= call_run(&c, &md);
                    fwrite(c.Xc, sizeof(float), n * hcd, f);
                    fwrite(c.xn, sizeof(float), n * hcd, f);
                    fwrite(c.lo, sizeof(float), (size_t)n * s.lr, f);
                    fwrite(c.inj, sizeof(float), (size_t)n * s.hc, f);
                    fwrite(c.m, sizeof(float), (size_t)n * s.e, f);
                    call_free(&c);
                }
            }
            model_free(&md);
        }
    }
    return rc;
}

/* --direct: direct Q8_0 mixer calls at n, for a profiler (no graphs, no checks). */
static int direct_calls(int n) {
    const hc_shape s = { 2048, 4, 256, HC_GGUF_Q80, 1 };
    hc_model md;
    hc_call c;
    model_init(&md, &s);
    call_init(&c, &s, n, 1);
    const fc_hc_dims d = { s.e, s.hc, s.lr, HC_EPS };
    const fc_hc_io io = call_io(&c);
    int rc = 0;
    for (int i = 0; i < 20 && rc == 0; i++)
        rc = fc_hc_mix_ctx(g_ctx, &d, &md.w, &io, n);
    fc_sync_ctx(g_ctx);
    call_free(&c);
    model_free(&md);
    return rc;
}

static void test_report_timing(void) {
    time_mixer(HC_GGUF_BF16, "bf16");
    time_mixer(HC_GGUF_F32, "f32");
    if (fc_hc_q80_available_ctx(g_ctx))
        time_mixer(HC_GGUF_Q80, "q80");
    if (fc_hc_q8l_available_ctx(g_ctx))
        time_mixer(HC_Q8L, "q8l");
}

int main(int argc, char **argv) {
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_hc_available_ctx(g_ctx)) {
        printf("test_hyper_conn: hyper-connection kernels not available on device 0 -- FAIL\n");
        return 1;
    }
    if (argc == 3 && strcmp(argv[1], "--dump") == 0) {
        FILE *f = fopen(argv[2], "wb");
        const int rc = f ? dump_calls(f) : -1;
        if (f)
            fclose(f);
        printf("test_hyper_conn: dump %s rc %d\n", argv[2], rc);
        fc_cuda_ctx_free(g_ctx);
        return rc ? 1 : 0;
    }
    if (argc == 3 && strcmp(argv[1], "--direct") == 0) {
        const int rc = direct_calls(atoi(argv[2]));
        printf("test_hyper_conn: direct rc %d\n", rc);
        fc_cuda_ctx_free(g_ctx);
        return rc ? 1 : 0;
    }
    if (argc == 3 && strcmp(argv[1], "--timing") == 0) {
        g_timing_only = atoi(argv[2]);
        RUN_TEST(report_timing);
        fc_cuda_ctx_free(g_ctx);
        return __ft_failed > 0 ? 1 : 0;
    }
    printf("test_hyper_conn: tolerance %.0e (max |gpu - ref| / max |ref| per array)\n",
           (double)HC_TOL);
    RUN_TEST(worked_example);
    RUN_TEST(qwen4_bf16_decode);
    RUN_TEST(qwen4_bf16_batch_bits);
    RUN_TEST(qwen4_head_mixer);
    RUN_TEST(qwen4_f32);
    RUN_TEST(qwen4_q80);
    RUN_TEST(qwen4_q8l);
    RUN_TEST(tiny_model_shape);
    RUN_TEST(standalone_combine);
    RUN_TEST(launch_count);
    RUN_TEST(launch_count_q8l_one);
    RUN_TEST(refusals);
    RUN_TEST(report_timing);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed > 0 ? 1 : 0;
}
