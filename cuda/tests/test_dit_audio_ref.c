/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_dit_audio_ref.c — the audio DiT / 1-D VAE C references (cuda/fc_dit_audio_ref.c)
 * compute the right thing (host only, no GPU)
 *
 * test_dit_audio.c proves the kernels equal these references bit for bit; this test proves
 * the references against plain definitions: col x W (im2col) equals a direct Conv1d sum
 * (stride, padding, dilation, chunks), col2im after Y = X W equals a direct ConvTranspose1d
 * scatter, the col2im row helper names every input frame a chunk reads, the Oobleck VAE length
 * chain, FSQ values (every one of 64,000 codes round-trips to its index), and f16 -> f32 over
 * all 65,536 bit patterns.
 *
 * Red proof: build with -DFC_REF_RED=1 (im2col ignores dilation), 2 (the col2im row helper is
 * one frame short) or 3 (f16 subnormal exponent off by one); each must fail.
 *
 * Build: make test-dit-audio-ref (compiled -fno-fast-math -ffp-contract=off).
 */

#include "lib/test.h"
#include "cuda/fc_dit_audio_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_rng = 0x3B9ACA07u;

static float rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;
}

static float *rnd_array(size_t n, float scale)
{
    float *a = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        a[i] = scale * rnd();
    return a;
}

/* ---- Conv1d: im2col x W^T vs a direct sum, same (c, kk) order, in double: exactly equal ---- */

static int conv1d_case(int T_in, int C, int C_out, int K, int stride, int pad, int dil, int chunk)
{
    int T_out = fc_conv1d_out_len(T_in, K, stride, pad, dil);
    int ld_x = C + 3;   /* a padded row stride */
    float *x = rnd_array((size_t)T_in * ld_x, 1.0f), *w = rnd_array((size_t)C_out * C * K, 0.1f);
    size_t width = (size_t)C * K;
    float *col = malloc((size_t)chunk * width * sizeof(float));
    int bad = 0;
    for (int t0 = 0; t0 < T_out && !bad; t0 += chunk) {
        int n = T_out - t0 < chunk ? T_out - t0 : chunk;
        fc_ref_im2col_1d(x, col, ld_x, T_in, C, K, stride, pad, dil, t0, n);
        for (int r = 0; r < n && !bad; r++)
            for (int co = 0; co < C_out; co++) {
                double g = 0.0, d = 0.0;
                for (size_t e = 0; e < width; e++)
                    g += (double)col[(size_t)r * width + e] * (double)w[(size_t)co * width + e];
                for (int c = 0; c < C; c++)
                    for (int kk = 0; kk < K; kk++) {
                        long long t = (long long)(t0 + r) * stride - pad + (long long)kk * dil;
                        if (t >= 0 && t < T_in)
                            d += (double)x[(size_t)t * ld_x + c] *
                                 (double)w[(size_t)co * width + (size_t)c * K + kk];
                        else
                            d += 0.0 * (double)w[(size_t)co * width + (size_t)c * K + kk];
                    }
                if (g != d) {
                    printf("    conv1d T %d C %d K %d s %d p %d d %d: row %d co %d: %.17g vs %.17g\n",
                           T_in, C, K, stride, pad, dil, t0 + r, co, g, d);
                    bad = 1;
                    break;
                }
            }
    }
    free(x); free(w); free(col);
    return bad;
}

static void test_conv1d_im2col(void)
{
    ASSERT_TRUE(conv1d_case(97, 6, 5, 7, 1, 3, 1, 97) == 0);     /* VAE k7 pad 3 */
    ASSERT_TRUE(conv1d_case(97, 6, 5, 7, 1, 9, 3, 40) == 0);     /* dilation 3, chunks */
    ASSERT_TRUE(conv1d_case(301, 4, 3, 7, 1, 27, 9, 64) == 0);   /* dilation 9 */
    ASSERT_TRUE(conv1d_case(41, 9, 4, 2, 2, 0, 1, 7) == 0);      /* DiT patchify, odd T */
    ASSERT_TRUE(conv1d_case(50, 5, 4, 1, 1, 0, 1, 50) == 0);     /* k1 */
    ASSERT_TRUE(conv1d_case(60, 3, 2, 12, 6, 3, 1, 9) == 0);     /* strided (encoder side) */
}

/* ---- ConvTranspose1d: col2im after Y = X W vs a direct scatter in double ---- */

static int convt1d_case(int T_in, int C_in, int C_out, int K, int stride, int pad, int chunk,
                        int with_bias)
{
    int T_out = fc_conv_transpose1d_out_len(T_in, K, stride, pad);
    size_t yw = (size_t)C_out * K;
    float *x = rnd_array((size_t)T_in * C_in, 1.0f), *w = rnd_array((size_t)C_in * yw, 0.1f);
    float *bias = with_bias ? rnd_array((size_t)C_out, 0.5f) : NULL;
    float *y = malloc((size_t)T_in * yw * sizeof(float));
    for (int t = 0; t < T_in; t++)
        for (size_t j = 0; j < yw; j++) {
            double s = 0.0;
            for (int ci = 0; ci < C_in; ci++)
                s += (double)x[(size_t)t * C_in + ci] * (double)w[(size_t)ci * yw + j];
            y[(size_t)t * yw + j] = (float)s;
        }
    double *direct = calloc((size_t)T_out * C_out, sizeof(double));
    for (int t = 0; t < T_in; t++)
        for (int co = 0; co < C_out; co++)
            for (int kk = 0; kk < K; kk++) {
                int to = t * stride - pad + kk;
                if (to >= 0 && to < T_out)
                    direct[(size_t)to * C_out + co] += (double)y[(size_t)t * yw + (size_t)co * K + kk];
            }
    float *out = malloc((size_t)T_out * C_out * sizeof(float));
    fc_ref_col2im_1d(y, bias, out, (int)yw, C_out, T_in, C_out, K, stride, pad, 0, T_out, 0);
    int bad = 0;
    for (size_t i = 0; i < (size_t)T_out * C_out && !bad; i++) {
        double want = direct[i] + (bias ? (double)bias[i % C_out] : 0.0);
        if (fabs((double)out[i] - want) > 1e-6 * (1.0 + fabs(want))) {
            printf("    convt1d K %d s %d p %d: element %zu: %.9g vs %.9g\n", K, stride, pad, i,
                   (double)out[i], want);
            bad = 1;
        }
    }
    /* Chunks: Y rows limited to what fc_col2im_1d_rows names, guarded by NaN rows. */
    float *chunk_out = malloc((size_t)T_out * C_out * sizeof(float));
    int guard = 4;
    for (int t0 = 0; t0 < T_out && !bad; t0 += chunk) {
        int n = T_out - t0 < chunk ? T_out - t0 : chunk, first, last;
        fc_col2im_1d_rows(t0, n, T_in, K, stride, pad, &first, &last);
        int rows = last - first + 1;
        float *buf = malloc((size_t)(rows + 2 * guard) * yw * sizeof(float));
        for (size_t i = 0; i < (size_t)(rows + 2 * guard) * yw; i++)
            buf[i] = NAN;
        if (rows > 0)
            memcpy(buf + (size_t)guard * yw, y + (size_t)first * yw,
                   (size_t)rows * yw * sizeof(float));
        fc_ref_col2im_1d(buf + (size_t)guard * yw, bias, chunk_out, (int)yw, C_out, T_in, C_out,
                         K, stride, pad, t0, n, first);
        free(buf);
    }
    if (!bad && memcmp(chunk_out, out, (size_t)T_out * C_out * sizeof(float)) != 0) {
        printf("    convt1d K %d s %d p %d: chunked col2im (chunk %d) differs from whole\n", K,
               stride, pad, chunk);
        bad = 1;
    }
    free(x); free(w); free(bias); free(y); free(direct); free(out); free(chunk_out);
    return bad;
}

static void test_conv_transpose1d_col2im(void)
{
    ASSERT_TRUE(convt1d_case(13, 5, 4, 20, 10, 5, 37, 1) == 0);   /* VAE block 0: x10 */
    ASSERT_TRUE(convt1d_case(17, 4, 3, 12, 6, 3, 11, 1) == 0);    /* x6 */
    ASSERT_TRUE(convt1d_case(29, 4, 3, 8, 4, 2, 13, 1) == 0);     /* x4 */
    ASSERT_TRUE(convt1d_case(31, 3, 3, 4, 2, 1, 5, 0) == 0);      /* x2, no bias */
    ASSERT_TRUE(convt1d_case(21, 6, 4, 2, 2, 0, 9, 1) == 0);      /* DiT proj_out */
    ASSERT_TRUE(convt1d_case(9, 3, 2, 7, 3, 2, 4, 1) == 0);       /* K not a multiple of s */
}

static void test_vae_length_chain(void)
{
    /* Oobleck decoder strides 10, 6, 4, 4, 2 (kernel 2s, pad ceil(s/2)): a 384-frame tile. */
    const int s[5] = { 10, 6, 4, 4, 2 };
    const int want[5] = { 3840, 23040, 92160, 368640, 737280 };
    int T = 384;
    for (int i = 0; i < 5; i++) {
        T = fc_conv_transpose1d_out_len(T, 2 * s[i], s[i], (s[i] + 1) / 2);
        ASSERT_TRUE(T == want[i]);
    }
    ASSERT_TRUE(fc_conv1d_out_len(737280, 7, 1, 3, 1) == 737280);
    ASSERT_TRUE(fc_conv1d_out_len(737280, 7, 1, 27, 9) == 737280);
    /* the bare formula drops an odd last frame; the DiT zero-pads instead: it asks im2col for
     * ceil(T / 2) rows, and the taps past T_in read 0 */
    ASSERT_TRUE(fc_conv1d_out_len(6001, 2, 2, 0, 1) == 3000);
}

/* ---- FSQ ---- */

static void test_fsq_values(void)
{
    fc_ref_fsq_params p = { 6, 0, { 8, 8, 8, 5, 5, 5 }, { 1, 1, 1, 1, 1, 1 } };
    int N = 64000;
    int32_t *idx = malloc((size_t)N * sizeof(int32_t));
    for (int i = 0; i < N; i++)
        idx[i] = i;
    float *v = malloc((size_t)N * 6 * sizeof(float));
    fc_ref_fsq_dequant(idx, N, NULL, NULL, v, 6, 0, &p);
    int bad = 0;
    for (int i = 0; i < N && !bad; i++) {
        long long back = 0, basis = 1;
        for (int d = 0; d < 6; d++) {
            int hw = p.levels[d] / 2;
            double l = (double)v[(size_t)i * 6 + d] * hw + hw;   /* _scale_and_shift */
            if (l != floor(l) || l < 0 || l >= p.levels[d])
                bad = 1;
            back += (long long)l * basis;
            basis *= p.levels[d];
        }
        if (back != i)
            bad = 1;
    }
    ASSERT_TRUE(!bad);
    /* the ends of each level: 8 -> -1 .. 0.75, 5 -> -1 .. 1 */
    ASSERT_TRUE(v[0] == -1.0f && v[5] == -1.0f);
    ASSERT_TRUE(v[(size_t)(N - 1) * 6 + 0] == 0.75f && v[(size_t)(N - 1) * 6 + 5] == 1.0f);
    ASSERT_TRUE(v[(size_t)1 * 6 + 0] == -0.75f && v[(size_t)8 * 6 + 1] == -0.75f);
    /* symmetric map: L = 8, digit 7 -> 1, digit 0 -> -1 */
    fc_ref_fsq_params ps = p;
    ps.symmetric = 1;
    int32_t ends[2] = { 0, 7 };
    float sv[12];
    fc_ref_fsq_dequant(ends, 2, NULL, NULL, sv, 6, 0, &ps);
    ASSERT_TRUE(sv[0] == -1.0f && sv[6] == 1.0f);
    /* out of range -> NaN row */
    int32_t oob[2] = { 64000, -1 };
    fc_ref_fsq_dequant(oob, 2, NULL, NULL, sv, 6, 0, &p);
    for (int j = 0; j < 12; j++)
        ASSERT_TRUE(isnan(sv[j]));
    free(idx); free(v);
}

static void test_fsq_projection(void)
{
    fc_ref_fsq_params p = { 6, 0, { 8, 8, 8, 5, 5, 5 }, { 1, 1, 1, 1, 1, 1 } };
    int N = 50, H = 64;
    int32_t idx[50];
    for (int i = 0; i < N; i++)
        idx[i] = (i * 1279) % 64000;
    float *w = rnd_array((size_t)H * 6, 0.5f), *b = rnd_array((size_t)H, 0.5f);
    float v[50 * 6], out[50 * 64];
    fc_ref_fsq_dequant(idx, N, NULL, NULL, v, 6, 0, &p);
    fc_ref_fsq_dequant(idx, N, w, b, out, H, H, &p);
    for (int n = 0; n < N; n++)
        for (int j = 0; j < H; j++) {
            double s = b[j];
            for (int d = 0; d < 6; d++)
                s += (double)w[j * 6 + d] * (double)v[n * 6 + d];
            ASSERT_TRUE(fabs((double)out[n * H + j] - s) <= 4e-7 * (1.0 + fabs(s)));
        }
    free(w); free(b);
}

/* ---- f16 -> f32 ---- */

static void test_f16_all_patterns(void)
{
    int bad = 0;
    for (uint32_t h = 0; h < 65536; h++) {
        int e = (h >> 10) & 0x1F, m = h & 0x3FF;
        double sign = (h & 0x8000) ? -1.0 : 1.0, want;
        float got = fc_ref_f16_to_f32((uint16_t)h);
        if (e == 31) {
            if (m == 0 ? !(isinf(got) && (got < 0) == (sign < 0)) : !isnan(got))
                bad++;
            continue;
        }
        want = e == 0 ? sign * ldexp((double)m, -24) : sign * ldexp((double)(1024 + m), e - 25);
        if ((double)got != want || (signbit(got) != 0) != (sign < 0))
            bad++;
    }
    if (bad)
        printf("    f16: %d of 65536 patterns wrong\n", bad);
    ASSERT_TRUE(bad == 0);
}

int main(void)
{
    printf("test_dit_audio_ref: references vs plain definitions\n");
    RUN_TEST(conv1d_im2col);
    RUN_TEST(conv_transpose1d_col2im);
    RUN_TEST(vae_length_chain);
    RUN_TEST(fsq_values);
    RUN_TEST(fsq_projection);
    RUN_TEST(f16_all_patterns);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
