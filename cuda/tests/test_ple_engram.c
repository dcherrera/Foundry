/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_ple_engram.c — Qwen4 PLE / engram kernels vs a CPU reference (ONE K80 die)
 *
 * The reference is the fp32 PLE math of the Qwen4 port spec (section 2.7), written
 * line for line like the Pantheon CPU path: dequantize, fp32 dot in order, group RMS,
 * signed-sqrt gate, dilated causal conv over a 9-token history kept oldest first.
 *
 * Gather and combine are compared BIT-EXACT (one f16 widen and one multiply per value,
 * then copies). The layer (Q8_0 K/V matvec + mix + conv) is compared to a tolerance
 * relative to the output scale, because the device sums in a different order.
 *
 * Shapes: tiny (hc 4, n_embd 64, 2 heads x 32) and real (hc 4, n_embd 2048, 16 heads x
 * 128). Shards: 1, 2 and 3 row ranges on this die. The layer runs a 24-token sequence
 * in chunks 1,1,5,13,1,3 (decode fused path, the conv kernel, a chunk longer than the
 * 9-token ring, ring_pos wrapping) and must match the reference token by token,
 * including the ring after the last chunk. Sharding errors (a head with two owners,
 * a head with none) must raise the combine flag.
 *
 * layer_dpos: the device-position entry (fc_ple_apply_dpos_ctx) against fc_ple_apply_ctx at the
 * same position, 20 decode tokens, BIT-EXACT outputs and rings; the position one ahead must differ.
 *
 * Red proof: rebuild the PTX with -DFC_PLE_POISON=1..4 (cuda_kernels/ple_engram.cu)
 * and this test must FAIL for each one.
 *
 * Build: make USE_CUDA=1 test-ple-engram
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PLE_MAX_HEADS 32
#define PLE_TOL       1e-4f   /* max |gpu - ref| / max(1, max |ref|) for the layer */

typedef struct {
    int hc, n_embd, n_heads, head_dim;
    int n_rows;               /* engram table rows */
} ple_shape;

static const ple_shape TINY = { 4, 64, 2, 32, 4096 };
static const ple_shape REAL = { 4, 2048, 16, 128, 6000 };

static fc_cuda_ctx *g_ctx;
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

static uint32_t rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}

static float rndf(float lo, float hi)
{
    return lo + (hi - lo) * (float)(rnd() & 0xffffff) / (float)0x1000000;
}

static float half_to_float(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {
            int e = -1;
            uint32_t m = man;
            do { e++; m <<= 1; } while (!(m & 0x400));
            u = sign | (uint32_t)(112 - e) << 23 | (m & 0x3ff) << 13;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | man << 13;
    } else {
        u = sign | (exp + 112) << 23 | man << 13;
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Random Q8_0 rows (34 B per 32 values): d in [2^-8, 2^-5), qs in [-127, 127]. */
static void fill_q80(uint8_t *dst, long rows, int cols)
{
    const long nblk = rows * (cols / 32);
    for (long b = 0; b < nblk; b++) {
        uint8_t *blk = dst + b * 34;
        const uint16_t d = (uint16_t)((7 + rnd() % 3) << 10 | (rnd() & 0x3ff));
        memcpy(blk, &d, 2);
        for (int i = 0; i < 32; i++)
            blk[2 + i] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127);
    }
}

static void dequant_q80_row(const uint8_t *src, int cols, float *out)
{
    for (int b = 0; b < cols / 32; b++) {
        uint16_t d;
        memcpy(&d, src + b * 34, 2);
        const float df = half_to_float(d);
        for (int i = 0; i < 32; i++)
            out[b * 32 + i] = df * (float)(int8_t)src[b * 34 + 2 + i];
    }
}

/* ---- CPU reference ---- */

static uint64_t ref_gather(const ple_shape *sh, const uint8_t *table, const uint64_t *rows,
                           uint64_t rb, uint64_t re, float *out)
{
    const size_t row_bytes = (size_t)sh->head_dim / 32 * 34;
    uint64_t mask = 0;
    for (int h = 0; h < sh->n_heads; h++) {
        float *dst = out + (size_t)h * sh->head_dim;
        if (rows[h] < rb || rows[h] >= re) {
            memset(dst, 0, (size_t)sh->head_dim * sizeof(float));
            continue;
        }
        dequant_q80_row(table + rows[h] * row_bytes, sh->head_dim, dst);
        mask |= 1ull << h;
    }
    return mask;
}

typedef struct {
    float *wk, *wv;           /* dequantized [hcd][e], [e][e] */
    float *gk, *gq, *gc;      /* [hcd] */
    float *conv;              /* [hcd][4] */
    float *hist;              /* [9][hcd], oldest first */
} ple_ref;

static void ref_group_rms(const ple_shape *sh, const float *x, const float *g, float *out)
{
    const int e = sh->n_embd;
    for (int s = 0; s < sh->hc; s++) {
        float ss = 0.0f;
        for (int i = 0; i < e; i++)
            ss += x[s * e + i] * x[s * e + i];
        const float inv = 1.0f / sqrtf(ss / (float)e + 1e-6f);
        for (int i = 0; i < e; i++)
            out[s * e + i] = x[s * e + i] * inv * g[s * e + i];
    }
}

static void ref_matvec(const float *w, const float *x, int rows, int cols, float *out)
{
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int c = 0; c < cols; c++)
            acc += w[(size_t)r * cols + c] * x[c];
        out[r] = acc;
    }
}

/* One token through the PLE layer, X updated in place. */
static void ref_ple_apply(const ple_shape *sh, ple_ref *m, const float *E, float *X)
{
    const int e = sh->n_embd, hcd = sh->hc * e;
    float *K = malloc(sizeof(float) * hcd), *Q = malloc(sizeof(float) * hcd);
    float *Gv = malloc(sizeof(float) * hcd), *N = malloc(sizeof(float) * hcd);
    float *V = malloc(sizeof(float) * e);
    ref_matvec(m->wk, E, hcd, e, K);
    ref_matvec(m->wv, E, e, e, V);
    ref_group_rms(sh, K, m->gk, K);
    ref_group_rms(sh, X, m->gq, Q);
    for (int s = 0; s < sh->hc; s++) {
        float dot = 0.0f;
        for (int i = 0; i < e; i++)
            dot += K[s * e + i] * Q[s * e + i];
        const float a = dot / sqrtf((float)e);
        const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
        const float sg = 1.0f / (1.0f + expf(-((a > 0.0f) - (a < 0.0f)) * mag));
        for (int i = 0; i < e; i++)
            Gv[s * e + i] = sg * V[i];
    }
    ref_group_rms(sh, Gv, m->gc, N);
    for (int c = 0; c < hcd; c++) {
        float acc = m->conv[c * 4 + 3] * N[c];
        for (int k = 0; k < 3; k++)
            acc += m->conv[c * 4 + k] * m->hist[(size_t)(3 * k) * hcd + c];
        X[c] += Gv[c] + acc / (1.0f + expf(-acc));
    }
    memmove(m->hist, m->hist + hcd, sizeof(float) * 8 * hcd);
    memcpy(m->hist + (size_t)8 * hcd, N, sizeof(float) * hcd);
    free(K); free(Q); free(Gv); free(N); free(V);
}

/* ---- helpers ---- */

static int bits_equal(const float *a, const float *b, size_t n)
{
    return memcmp(a, b, n * sizeof(float)) == 0;
}

static float rel_diff(const float *gpu, const float *ref, size_t n)
{
    float md = 0.0f, mr = 1.0f;
    for (size_t i = 0; i < n; i++) {
        const float d = fabsf(gpu[i] - ref[i]);
        if (!(d <= md))
            md = isnan(d) ? INFINITY : d;
        if (fabsf(ref[i]) > mr)
            mr = fabsf(ref[i]);
    }
    return md / mr;
}

static void random_rows(const ple_shape *sh, uint64_t *rows, int n)
{
    for (int i = 0; i < n * sh->n_heads; i++)
        rows[i] = rnd() % (uint32_t)sh->n_rows;
}


/* ---- device engram: one table slice + partial + mask per shard, all on this die ---- */

typedef struct {
    const ple_shape *sh;
    int n_shards;
    uint64_t begin[FC_PLE_MAX_SHARDS], end[FC_PLE_MAX_SHARDS];
    fc_buffer *table[FC_PLE_MAX_SHARDS], *part[FC_PLE_MAX_SHARDS], *mask[FC_PLE_MAX_SHARDS];
    fc_buffer *rows, *e, *err;
} dev_engram;

/* Shard s holds table rows [begin[s], end[s]). */
static int dev_engram_init(dev_engram *d, const ple_shape *sh, const uint8_t *table,
                           int n_shards, const uint64_t *begin, const uint64_t *end, int max_n)
{
    memset(d, 0, sizeof(*d));
    d->sh = sh;
    d->n_shards = n_shards;
    const size_t row_bytes = (size_t)sh->head_dim / 32 * 34, e = (size_t)sh->n_embd;
    for (int s = 0; s < n_shards; s++) {
        d->begin[s] = begin[s];
        d->end[s] = end[s];
        const size_t nb = (size_t)(end[s] - begin[s]) * row_bytes;
        d->table[s] = fc_buffer_from_ptr_ctx(g_ctx, table + begin[s] * row_bytes, nb);
        d->part[s] = fc_buffer_alloc_ctx(g_ctx, sizeof(float) * e * max_n);
        d->mask[s] = fc_buffer_alloc_ctx(g_ctx, sizeof(uint64_t) * max_n);
        if (!d->table[s] || !d->part[s] || !d->mask[s])
            return -1;
    }
    d->rows = fc_buffer_alloc_ctx(g_ctx, sizeof(uint64_t) * sh->n_heads * max_n);
    d->e = fc_buffer_alloc_ctx(g_ctx, sizeof(float) * e * max_n);
    d->err = fc_buffer_alloc_ctx(g_ctx, sizeof(int));
    return d->rows && d->e && d->err ? 0 : -1;
}

static void dev_engram_free(dev_engram *d)
{
    for (int s = 0; s < d->n_shards; s++) {
        fc_buffer_free(d->table[s]);
        fc_buffer_free(d->part[s]);
        fc_buffer_free(d->mask[s]);
    }
    fc_buffer_free(d->rows);
    fc_buffer_free(d->e);
    fc_buffer_free(d->err);
}

/* Gather on every shard, then combine into d->e. Returns the combine flag (0 = every
 * head had one owner), or -1 when a launch was refused. */
static int dev_engram_run(dev_engram *d, const uint64_t *rows, int n)
{
    const int zero = 0;
    fc_buffer_from_cpu_n(d->rows, rows, sizeof(uint64_t) * d->sh->n_heads * n);
    fc_buffer_from_cpu_n(d->err, &zero, sizeof(int));
    for (int s = 0; s < d->n_shards; s++)
        if (fc_ple_gather_q80_ctx(g_ctx, d->table[s], d->rows, d->part[s], d->mask[s], n,
                                  d->sh->n_heads, d->sh->head_dim, d->begin[s],
                                  d->end[s]) != 0)
            return -1;
    if (fc_ple_combine_ctx(g_ctx, d->part, d->mask, d->n_shards, d->e, d->err, n,
                           d->sh->n_heads, d->sh->head_dim) != 0)
        return -1;
    int flag = -1;
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(d->err, &flag, sizeof(int));
    return flag;
}

/* Contiguous near-equal shards over the whole table. */
static int dev_engram_init_split(dev_engram *d, const ple_shape *sh, const uint8_t *table,
                                 int n_shards, int max_n)
{
    uint64_t begin[FC_PLE_MAX_SHARDS], end[FC_PLE_MAX_SHARDS];
    for (int s = 0; s < n_shards; s++) {
        begin[s] = (uint64_t)sh->n_rows * (uint64_t)s / (uint64_t)n_shards;
        end[s] = (uint64_t)sh->n_rows * (uint64_t)(s + 1) / (uint64_t)n_shards;
    }
    return dev_engram_init(d, sh, table, n_shards, begin, end, max_n);
}

static uint8_t *make_table(const ple_shape *sh)
{
    uint8_t *t = malloc((size_t)sh->n_rows * (sh->head_dim / 32) * 34);
    if (t)
        fill_q80(t, sh->n_rows, sh->head_dim);
    return t;
}

/* ---- gather + combine: bit-exact partials, masks and combined E ---- */

static int check_gather_combine(const ple_shape *sh, int n_shards)
{
    enum { N = 7 };
    const size_t e = (size_t)sh->n_embd;
    uint8_t *table = make_table(sh);
    uint64_t rows[N * PLE_MAX_HEADS], masks[N];
    float *ref = malloc(sizeof(float) * e * N), *got = malloc(sizeof(float) * e * N);
    dev_engram d = { 0 };
    random_rows(sh, rows, N);
    int ok = table && ref && got && dev_engram_init_split(&d, sh, table, n_shards, N) == 0 &&
             dev_engram_run(&d, rows, N) == 0;
    for (int s = 0; ok && s < n_shards; s++) {
        fc_buffer_to_cpu_n(d.part[s], got, sizeof(float) * e * N);
        fc_buffer_to_cpu_n(d.mask[s], masks, sizeof(masks));
        for (int t = 0; t < N; t++)
            ok = ok && ref_gather(sh, table, rows + t * sh->n_heads, d.begin[s], d.end[s],
                                  ref + t * e) == masks[t];
        ok = ok && bits_equal(got, ref, e * N);
    }
    if (ok) {
        fc_buffer_to_cpu_n(d.e, got, sizeof(float) * e * N);
        for (int t = 0; t < N; t++)
            ref_gather(sh, table, rows + t * sh->n_heads, 0, (uint64_t)sh->n_rows, ref + t * e);
        ok = bits_equal(got, ref, e * N);
    }
    dev_engram_free(&d);
    free(table); free(ref); free(got);
    return ok;
}

static void test_gather_combine_tiny_1(void) { ASSERT_TRUE(check_gather_combine(&TINY, 1)); }
static void test_gather_combine_tiny_2(void) { ASSERT_TRUE(check_gather_combine(&TINY, 2)); }
static void test_gather_combine_real_2(void) { ASSERT_TRUE(check_gather_combine(&REAL, 2)); }
static void test_gather_combine_real_3(void) { ASSERT_TRUE(check_gather_combine(&REAL, 3)); }

/* ---- sharding errors: a head owned twice, or by nobody, raises the flag ---- */

/* Combine flag for one token whose head 0 reads row r / 2, two shards as given. */
static int combine_flag(const uint64_t *begin, const uint64_t *end)
{
    uint8_t *table = make_table(&REAL);
    uint64_t rows[PLE_MAX_HEADS];
    dev_engram d = { 0 };
    int flag = -2;
    random_rows(&REAL, rows, 1);
    rows[0] = (uint64_t)REAL.n_rows / 2;
    if (table && dev_engram_init(&d, &REAL, table, 2, begin, end, 1) == 0)
        flag = dev_engram_run(&d, rows, 1);
    dev_engram_free(&d);
    free(table);
    return flag;
}

static void test_combine_flags_overlap_and_gap(void)
{
    const uint64_t r = (uint64_t)REAL.n_rows;
    const uint64_t ob[2] = { 0, r * 4 / 10 }, oe[2] = { r * 6 / 10, r };   /* both own r / 2 */
    const uint64_t gb[2] = { 0, r * 6 / 10 }, ge[2] = { r * 4 / 10, r };   /* nobody owns it */
    const uint64_t cb[2] = { 0, r / 3 }, ce[2] = { r / 3, r };             /* contiguous */
    ASSERT_INT_EQ(1, combine_flag(ob, oe));
    ASSERT_INT_EQ(1, combine_flag(gb, ge));
    ASSERT_INT_EQ(0, combine_flag(cb, ce));
}

/* ---- the layer: rows -> gather -> combine -> K/V matvec -> mix -> conv, chunked ---- */

typedef struct {
    fc_ple_weights w;
    fc_buffer *ring, *scratch, *x;
} dev_layer;

static float bf16_round(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    u &= 0xffff0000u;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Random PLE weights into both the reference (dequantized) and the device (repacked). */
static int layer_init(const ple_shape *sh, ple_ref *m, dev_layer *dl, int max_n)
{
    const int e = sh->n_embd, hcd = sh->hc * e, kv_rows = hcd + e;
    const size_t raw_row = (size_t)e / 32 * 34, rp_row = fc_repack_row_bytes(8, e);
    uint8_t *raw = malloc(raw_row * kv_rows), *rp = malloc(rp_row * kv_rows);
    float *ring0 = calloc((size_t)FC_PLE_RING_TOKENS * hcd, sizeof(float));
    m->wk = malloc(sizeof(float) * (size_t)hcd * e);
    m->wv = malloc(sizeof(float) * (size_t)e * e);
    m->gk = malloc(sizeof(float) * hcd);
    m->gq = malloc(sizeof(float) * hcd);
    m->gc = malloc(sizeof(float) * hcd);
    m->conv = malloc(sizeof(float) * hcd * 4);
    m->hist = calloc((size_t)FC_PLE_RING_TOKENS * hcd, sizeof(float));
    if (!raw || !rp || !ring0 || !m->wk || !m->wv || !m->gk || !m->gq || !m->gc || !m->conv ||
        !m->hist || rp_row == 0)
        return -1;
    fill_q80(raw, kv_rows, e);
    if (fc_repack_weight(8, raw, rp, kv_rows, e) != 0)
        return -1;
    for (int r = 0; r < hcd; r++)
        dequant_q80_row(raw + r * raw_row, e, m->wk + (size_t)r * e);
    for (int r = 0; r < e; r++)
        dequant_q80_row(raw + (size_t)(hcd + r) * raw_row, e, m->wv + (size_t)r * e);
    for (int c = 0; c < hcd; c++) {
        m->gk[c] = rndf(0.5f, 1.5f);
        m->gq[c] = rndf(0.5f, 1.5f);
        m->gc[c] = rndf(0.5f, 1.5f);
        for (int k = 0; k < 4; k++)
            m->conv[c * 4 + k] = bf16_round(rndf(-0.6f, 0.6f));
    }
    dl->w.kv = fc_buffer_from_ptr_ctx(g_ctx, rp, rp_row * kv_rows);
    dl->w.norm_key = fc_buffer_from_ptr_ctx(g_ctx, m->gk, sizeof(float) * hcd);
    dl->w.norm_query = fc_buffer_from_ptr_ctx(g_ctx, m->gq, sizeof(float) * hcd);
    dl->w.norm_conv = fc_buffer_from_ptr_ctx(g_ctx, m->gc, sizeof(float) * hcd);
    dl->w.conv = fc_buffer_from_ptr_ctx(g_ctx, m->conv, sizeof(float) * hcd * 4);
    dl->w.hc = sh->hc;
    dl->w.n_embd = e;
    dl->w.eps = 1e-6f;
    dl->ring = fc_buffer_from_ptr_ctx(g_ctx, ring0, sizeof(float) * FC_PLE_RING_TOKENS * hcd);
    dl->scratch = fc_buffer_alloc_ctx(g_ctx, fc_ple_scratch_bytes(sh->hc, e, max_n));
    dl->x = fc_buffer_alloc_ctx(g_ctx, sizeof(float) * (size_t)hcd * max_n);
    free(raw); free(rp); free(ring0);
    return dl->w.kv && dl->w.norm_key && dl->w.norm_query && dl->w.norm_conv && dl->w.conv &&
           dl->ring && dl->scratch && dl->x ? 0 : -1;
}

static void layer_free(ple_ref *m, dev_layer *dl)
{
    free(m->wk); free(m->wv); free(m->gk); free(m->gq); free(m->gc); free(m->conv);
    free(m->hist);
    fc_buffer_free(dl->w.kv); fc_buffer_free(dl->w.norm_key); fc_buffer_free(dl->w.norm_query);
    fc_buffer_free(dl->w.norm_conv); fc_buffer_free(dl->w.conv);
    fc_buffer_free(dl->ring); fc_buffer_free(dl->scratch); fc_buffer_free(dl->x);
}

/* 24 tokens in chunks 1,1,5,13,1,3 vs the reference token by token. Returns the worst
 * relative difference over every chunk's X and the final ring, or INFINITY when a
 * launch was refused. */
static float run_layer(const ple_shape *sh, int n_shards)
{
    static const int chunks[] = { 1, 1, 5, 13, 1, 3 };
    enum { MAX_N = 13, T = 24 };
    const int e = sh->n_embd, hcd = sh->hc * e;
    uint8_t *table = make_table(sh);
    ple_ref m = { 0 };
    dev_layer dl = { 0 };
    dev_engram d = { 0 };
    uint64_t rows[MAX_N * PLE_MAX_HEADS];
    float *x = malloc(sizeof(float) * (size_t)hcd * MAX_N);
    float *xr = malloc(sizeof(float) * (size_t)hcd * MAX_N);
    float *E = malloc(sizeof(float) * e), *ring = malloc(sizeof(float) * 9 * (size_t)hcd);
    int done = 0;
    float worst = INFINITY;
    if (!table || !x || !xr || !E || !ring || layer_init(sh, &m, &dl, MAX_N) != 0 ||
        dev_engram_init_split(&d, sh, table, n_shards, MAX_N) != 0)
        goto out;
    worst = 0.0f;
    for (size_t ci = 0; ci < sizeof(chunks) / sizeof(chunks[0]); ci++) {
        const int n = chunks[ci];
        random_rows(sh, rows, n);
        for (int i = 0; i < n * hcd; i++)
            x[i] = xr[i] = rndf(-1.0f, 1.0f);
        fc_buffer_from_cpu_n(dl.x, x, sizeof(float) * (size_t)n * hcd);
        if (dev_engram_run(&d, rows, n) != 0 ||
            fc_ple_apply_ctx(g_ctx, &dl.w, d.e, dl.x, dl.ring, done % FC_PLE_RING_TOKENS,
                             dl.scratch, n) != 0) {
            worst = INFINITY;
            goto out;
        }
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(dl.x, x, sizeof(float) * (size_t)n * hcd);
        for (int t = 0; t < n; t++) {
            ref_gather(sh, table, rows + t * sh->n_heads, 0, (uint64_t)sh->n_rows, E);
            ref_ple_apply(sh, &m, E, xr + (size_t)t * hcd);
        }
        worst = fmaxf(worst, rel_diff(x, xr, (size_t)n * hcd));
        done += n;
    }
    /* reference hist[k] is token T - 9 + k; the device keeps it at slot (T - 9 + k) % 9 */
    fc_buffer_to_cpu_n(dl.ring, ring, sizeof(float) * 9 * (size_t)hcd);
    for (int k = 0; k < 9; k++)
        worst = fmaxf(worst, rel_diff(ring + (size_t)((T - 9 + k) % 9) * hcd,
                                      m.hist + (size_t)k * hcd, (size_t)hcd));
out:
    dev_engram_free(&d);
    layer_free(&m, &dl);
    free(table); free(x); free(xr); free(E); free(ring);
    return worst;
}

static float layer_worst(const char *name, const ple_shape *sh, int n_shards)
{
    const float worst = run_layer(sh, n_shards);
    printf("    %s: worst rel diff %.3g (tolerance %.0e)\n", name, (double)worst, (double)PLE_TOL);
    return worst;
}

/* The device-position entry: 20 decode tokens, each through fc_ple_apply_ctx (host ring_pos)
 * and fc_ple_apply_dpos_ctx (pos[0] = the token index on the device) on two copies of one ring,
 * the same engram vector and input: every output and the final rings byte for byte. Red: the
 * device position one ahead must differ. Returns differing tokens (+ rings), or -1. */
static int run_layer_dpos(const ple_shape *sh, int off)
{
    enum { T = 20 };
    const int e = sh->n_embd, hcd = sh->hc * e;
    uint8_t *table = make_table(sh);
    ple_ref m = { 0 };
    dev_layer dl = { 0 };
    dev_engram d = { 0 };
    uint64_t rows[PLE_MAX_HEADS];
    const size_t xb = sizeof(float) * (size_t)hcd, rb = 9 * xb;
    float *x = malloc(xb), *ya = malloc(xb), *yb = malloc(xb), *ra = malloc(rb), *rbuf = malloc(rb);
    fc_buffer *xb2 = NULL, *ring2 = NULL, *pos = NULL;
    int bad = -1;
    if (!table || !x || !ya || !yb || !ra || !rbuf || layer_init(sh, &m, &dl, 1) != 0 ||
        dev_engram_init_split(&d, sh, table, 1, 1) != 0 ||
        !(xb2 = fc_buffer_alloc_ctx(g_ctx, xb)) || !(ring2 = fc_buffer_alloc_ctx(g_ctx, rb)) ||
        !(pos = fc_buffer_alloc_ctx(g_ctx, sizeof(int))) || !fc_ple_dpos_available_ctx(g_ctx))
        goto out;
    fc_buffer_copy_d2d_ctx(g_ctx, ring2, 0, dl.ring, 0, rb);
    bad = 0;
    for (int t = 0; t < T; t++) {
        random_rows(sh, rows, 1);
        for (int i = 0; i < hcd; i++)
            x[i] = rndf(-1.0f, 1.0f);
        const int p = t + off;
        fc_buffer_from_cpu_n(dl.x, x, xb);
        fc_buffer_from_cpu_n(xb2, x, xb);
        fc_buffer_from_cpu_n(pos, &p, sizeof(int));
        if (dev_engram_run(&d, rows, 1) != 0 ||
            fc_ple_apply_ctx(g_ctx, &dl.w, d.e, dl.x, dl.ring, t % FC_PLE_RING_TOKENS, dl.scratch,
                             1) != 0 ||
            fc_ple_apply_dpos_ctx(g_ctx, &dl.w, d.e, xb2, ring2, pos, dl.scratch) != 0) {
            bad = -1;
            goto out;
        }
        fc_sync_ctx(g_ctx);
        fc_buffer_to_cpu_n(dl.x, ya, xb);
        fc_buffer_to_cpu_n(xb2, yb, xb);
        bad += memcmp(ya, yb, xb) != 0;
    }
    fc_buffer_to_cpu_n(dl.ring, ra, rb);
    fc_buffer_to_cpu_n(ring2, rbuf, rb);
    bad += memcmp(ra, rbuf, rb) != 0;
out:
    fc_buffer_free(xb2); fc_buffer_free(ring2); fc_buffer_free(pos);
    dev_engram_free(&d);
    layer_free(&m, &dl);
    free(table); free(x); free(ya); free(yb); free(ra); free(rbuf);
    return bad;
}

static void test_layer_dpos(void)
{
    const int same = run_layer_dpos(&REAL, 0), red = run_layer_dpos(&REAL, 1);
    printf("    dpos: %d of 21 differ (want 0); position one ahead: %d differ (want > 0)\n", same,
           red);
    ASSERT_TRUE(same == 0);
    ASSERT_TRUE(red > 0);
}

static void test_layer_tiny_2_shards(void) { ASSERT_TRUE(layer_worst("tiny", &TINY, 2) <= PLE_TOL); }
static void test_layer_real_2_shards(void) { ASSERT_TRUE(layer_worst("real", &REAL, 2) <= PLE_TOL); }
static void test_layer_real_3_shards(void) { ASSERT_TRUE(layer_worst("real", &REAL, 3) <= PLE_TOL); }

int main(void)
{
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx) {
        printf("test_ple_engram: no CUDA device\n");
        return 1;
    }
    printf("test_ple_engram\n");
    RUN_TEST(gather_combine_tiny_1);
    RUN_TEST(gather_combine_tiny_2);
    RUN_TEST(gather_combine_real_2);
    RUN_TEST(gather_combine_real_3);
    RUN_TEST(combine_flags_overlap_and_gap);
    RUN_TEST(layer_tiny_2_shards);
    RUN_TEST(layer_real_2_shards);
    RUN_TEST(layer_real_3_shards);
    RUN_TEST(layer_dpos);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed > 0 ? 1 : 0;
}
