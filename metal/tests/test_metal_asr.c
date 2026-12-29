/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_metal_asr.c — the audio-encoder family (fm_kernel_asr.h) against CPU
 * references, at an audio encoder's shapes (d 1024, 16 heads x 64, windows
 * of 104 tokens, a 480-channel 3x3 stride-2 stem).
 *
 * Bit-exact (no arithmetic, or one add): fm_im2col_3x3s2 (both row orders,
 * odd sizes), fm_add_rows_indexed. Bounded (worst |gpu - ref| over the
 * output RMS vs a double reference): fm_layer_norm_bias, fm_attn_window_bidir
 * (<= 1e-5); fm_gelu_erf, fm_swiglu (max abs error vs libm in double,
 * <= 1e-6 on [-8, 8]). Every bounded case prints what it measured.
 *
 * Exits 77 when no Metal device is present.
 */

#include "lib/test.h"
#include "metal/fm_metal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REL_TOL 1e-5
#define ABS_TOL 1e-6
#define BAD_ERR 1e30

static uint32_t rng = 0x6a09e667u;

static float urand(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return (float)((int32_t)rng) / 2147483648.0f;
}

static fm_buffer *floats(size_t n, float scale, float **host)
{
    fm_buffer *b = fm_buffer_alloc(n * sizeof(float));
    if (!b)
        return NULL;
    float *p = fm_buffer_data(b);
    for (size_t i = 0; i < n; i++)
        p[i] = urand() * scale;
    *host = p;
    return b;
}

static fm_bufref at0(fm_buffer *b)
{
    return fm_bufref_at(b, 0);
}

static double rel_err(const float *got, const double *ref, size_t n)
{
    double ss = 0.0, worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - ref[i]);
        if (!(d == d))
            return BAD_ERR;
        ss += ref[i] * ref[i];
        worst = d > worst ? d : worst;
    }
    double rms = sqrt(ss / (double)n);
    return rms > 0.0 ? worst / rms : worst;
}

static void test_layer_norm_bias(void)
{
    const int rows = 104, d = 1024;
    float *x, *g, *b, *y;
    fm_buffer *xb = floats((size_t)rows * d, 3.0f, &x), *gb = floats(d, 1.0f, &g), *bb = floats(d, 0.5f, &b);
    fm_buffer *yb = floats((size_t)rows * d, 1.0f, &y);
    double *ref = malloc((size_t)rows * d * sizeof(double));
    ASSERT_TRUE(xb && gb && bb && yb && ref);
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * d;
        double mean = 0.0, var = 0.0;
        for (int i = 0; i < d; i++)
            mean += xr[i];
        mean /= d;
        for (int i = 0; i < d; i++)
            var += (xr[i] - mean) * (xr[i] - mean);
        var /= d;
        for (int i = 0; i < d; i++)
            ref[(size_t)r * d + i] = (xr[i] - mean) / sqrt(var + 1e-5) * g[i] + b[i];
    }
    for (int i = 0; i < d; i++)   /* a row offset by a large mean: a one-pass variance would lose it */
        x[(size_t)7 * d + i] += 1000.0f;
    {
        const float *xr = x + (size_t)7 * d;
        double mean = 0.0, var = 0.0;
        for (int i = 0; i < d; i++)
            mean += xr[i];
        mean /= d;
        for (int i = 0; i < d; i++)
            var += (xr[i] - mean) * (xr[i] - mean);
        var /= d;
        for (int i = 0; i < d; i++)
            ref[(size_t)7 * d + i] = (xr[i] - mean) / sqrt(var + 1e-5) * g[i] + b[i];
    }
    ASSERT_INT_EQ(fm_layer_norm_bias(at0(xb), at0(gb), at0(bb), at0(yb), rows, d, 1e-5f), 0);
    fm_sync();
    double e = rel_err(y, ref, (size_t)rows * d);
    printf("    layer_norm_bias 104 x 1024: rel err %.3g\n", e);
    ASSERT_TRUE(e <= REL_TOL);
    free(ref);
    fm_buffer_free(xb);
    fm_buffer_free(gb);
    fm_buffer_free(bb);
    fm_buffer_free(yb);
}

static void test_gelu_and_swiglu(void)
{
    const size_t n = 1 << 20;
    float *x, *u, *o;
    fm_buffer *xb = floats(n, 8.0f, &x), *ub = floats(n, 2.0f, &u), *ob = floats(n, 1.0f, &o);
    float *x0 = malloc(n * sizeof(float));
    ASSERT_TRUE(xb && ub && ob && x0);
    memcpy(x0, x, n * sizeof(float));
    ASSERT_INT_EQ(fm_swiglu(at0(xb), at0(ub), at0(ob), n), 0);
    ASSERT_INT_EQ(fm_gelu_erf(at0(xb), n), 0);
    fm_sync();
    double eg = 0.0, es = 0.0, ec = 0.0;
    for (size_t i = 0; i < n; i++) {
        double v = x0[i];
        double gelu = 0.5 * v * (1.0 + erf(v / sqrt(2.0))), sw = v / (1.0 + exp(-v)) * u[i];
        eg = fmax(eg, fabs(x[i] - gelu));
        es = fmax(es, fabs(o[i] - sw) / fmax(1.0, fabs(sw)));
        ec = fmax(ec, fabs((double)fm_bf16_gelu_ref(x0[i]) - gelu));
    }
    printf("    gelu_erf: max abs err %.3g (its C reference: %.3g); swiglu: %.3g\n", eg, ec, es);
    ASSERT_TRUE(eg <= ABS_TOL);
    ASSERT_TRUE(es <= ABS_TOL);
    free(x0);
    fm_buffer_free(xb);
    fm_buffer_free(ub);
    fm_buffer_free(ob);
}

/* Bit-exact against the definition, for one shape and order. */
static int im2col_case(int n, int h, int w, int c, int order)
{
    int ho = (h + 1) / 2, wo = (w + 1) / 2, k = c * 9;
    size_t total = (size_t)n * ho * wo * k;
    float *in, *out;
    fm_buffer *ib = floats((size_t)n * h * w * c, 1.0f, &in), *ob = floats(total, 1.0f, &out);
    int bad = !ib || !ob || fm_im2col_3x3s2(at0(ib), at0(ob), n, h, w, c, order) != 0;
    fm_sync();
    for (size_t row = 0; !bad && row < (size_t)n * ho * wo; row++) {
        int s = (int)(row / ((size_t)ho * wo)), p = (int)(row % ((size_t)ho * wo));
        int oy = order == FM_IM2COL_ROWS_YX ? p / wo : p % ho, ox = order == FM_IM2COL_ROWS_YX ? p % wo : p / ho;
        for (int col = 0; col < k; col++) {
            int ic = col / 9, ky = col % 9 / 3, kx = col % 3, iy = 2 * oy - 1 + ky, ix = 2 * ox - 1 + kx;
            float want = iy >= 0 && iy < h && ix >= 0 && ix < w ? in[(((size_t)s * h + iy) * w + ix) * c + ic] : 0.0f;
            if (memcmp(&want, &out[row * k + col], sizeof(float)) != 0)
                bad = 1;
        }
    }
    fm_buffer_free(ib);
    fm_buffer_free(ob);
    return !bad;
}

static void test_im2col_bit_exact(void)
{
    ASSERT_TRUE(im2col_case(2, 128, 100, 1, FM_IM2COL_ROWS_YX));   /* conv1 on two mel chunks */
    ASSERT_TRUE(im2col_case(2, 64, 50, 480, FM_IM2COL_ROWS_YX));   /* conv2 */
    ASSERT_TRUE(im2col_case(2, 32, 25, 480, FM_IM2COL_ROWS_XY));   /* conv3, rows (time, freq) */
    ASSERT_TRUE(im2col_case(3, 13, 7, 5, FM_IM2COL_ROWS_XY));      /* odd sizes */
    ASSERT_TRUE(fm_im2col_3x3s2(fm_bufref_at(NULL, 0), fm_bufref_at(NULL, 0), 1, 1, 1, 1, 0) == -1);
}

static void test_attn_window_bidir(void)
{
    const int n_tok = 238, n_head = 16, hd = 64, dm = n_head * hd, n_win = 3;
    const int wl[4] = { 0, 104, 208, 238 };
    float *q, *k, *v, *o;
    fm_buffer *qb = floats((size_t)n_tok * dm, 1.0f, &q), *kb = floats((size_t)n_tok * dm, 1.0f, &k);
    fm_buffer *vb = floats((size_t)n_tok * dm, 1.0f, &v), *ob = floats((size_t)n_tok * dm, 1.0f, &o);
    fm_buffer *wb = fm_buffer_alloc(sizeof(wl));
    double *ref = malloc((size_t)n_tok * dm * sizeof(double)), p[128];
    ASSERT_TRUE(qb && kb && vb && ob && wb && ref);
    memcpy(fm_buffer_data(wb), wl, sizeof(wl));
    for (int w = 0; w < n_win; w++)
        for (int h = 0; h < n_head; h++)
            for (int t = wl[w]; t < wl[w + 1]; t++) {
                double mx = -1e300, sum = 0.0;
                for (int s = wl[w]; s < wl[w + 1]; s++) {
                    double dot = 0.0;
                    for (int i = 0; i < hd; i++)
                        dot += (double)q[(size_t)t * dm + h * hd + i] * k[(size_t)s * dm + h * hd + i];
                    p[s - wl[w]] = dot / 8.0;
                    mx = fmax(mx, p[s - wl[w]]);
                }
                for (int s = 0; s < wl[w + 1] - wl[w]; s++)
                    sum += (p[s] = exp(p[s] - mx));
                for (int i = 0; i < hd; i++) {
                    double acc = 0.0;
                    for (int s = wl[w]; s < wl[w + 1]; s++)
                        acc += p[s - wl[w]] * v[(size_t)s * dm + h * hd + i];
                    ref[(size_t)t * dm + h * hd + i] = acc / sum;
                }
            }
    ASSERT_INT_EQ(fm_attn_window_bidir(at0(qb), at0(kb), at0(vb), at0(ob), at0(wb), n_tok, n_head, hd, n_win), 0);
    fm_sync();
    double e = rel_err(o, ref, (size_t)n_tok * dm);
    printf("    attn_window_bidir 238 tokens (104 + 104 + 30): rel err %.3g\n", e);
    ASSERT_TRUE(e <= REL_TOL);
    /* A window longer than the limit, or a list that does not end at n_tok, is refused. */
    int bad[3] = { 0, 130, 238 };
    memcpy(fm_buffer_data(wb), bad, sizeof(bad));
    ASSERT_INT_EQ(fm_attn_window_bidir(at0(qb), at0(kb), at0(vb), at0(ob), at0(wb), n_tok, n_head, hd, 2), -1);
    int short_list[2] = { 0, 100 };
    memcpy(fm_buffer_data(wb), short_list, sizeof(short_list));
    ASSERT_INT_EQ(fm_attn_window_bidir(at0(qb), at0(kb), at0(vb), at0(ob), at0(wb), n_tok, n_head, hd, 1), -1);
    free(ref);
    fm_buffer_free(qb);
    fm_buffer_free(kb);
    fm_buffer_free(vb);
    fm_buffer_free(ob);
    fm_buffer_free(wb);
}

static void test_add_rows_indexed_bit_exact(void)
{
    const int rows = 39, d = 1024, tr = 13;
    float *x, *t;
    fm_buffer *xb = floats((size_t)rows * d, 1.0f, &x), *tb = floats((size_t)tr * d, 1.0f, &t);
    fm_buffer *ib = fm_buffer_alloc(rows * sizeof(int32_t));
    float *want = malloc((size_t)rows * d * sizeof(float));
    ASSERT_TRUE(xb && tb && ib && want);
    int32_t *idx = fm_buffer_data(ib);
    for (int r = 0; r < rows; r++)
        idx[r] = (r * 7) % tr;   /* not the identity: an un-indexed add fails */
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < d; c++)
            want[(size_t)r * d + c] = x[(size_t)r * d + c] + t[(size_t)idx[r] * d + c];
    ASSERT_INT_EQ(fm_add_rows_indexed(at0(xb), at0(tb), at0(ib), rows, d), 0);
    fm_sync();
    ASSERT_TRUE(memcmp(want, x, (size_t)rows * d * sizeof(float)) == 0);
    free(want);
    fm_buffer_free(xb);
    fm_buffer_free(tb);
    fm_buffer_free(ib);
}

int main(void)
{
    printf("\n  Metal audio-encoder kernel tests\n  ================================\n\n");
    if (fm_init() != 0 || !fm_available()) {
        fprintf(stderr, "  Metal unavailable — skipping.\n\n");
        return 77;
    }
    if (!fm_shaders_available()) {
        fprintf(stderr, "  shader library did not build\n");
        return 1;
    }
    RUN_TEST(layer_norm_bias);
    RUN_TEST(gelu_and_swiglu);
    RUN_TEST(im2col_bit_exact);
    RUN_TEST(attn_window_bidir);
    RUN_TEST(add_rows_indexed_bit_exact);
    fm_free();
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
