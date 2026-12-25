/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_vocoder_seq.c — the vocoder's LSTM, harmonic source, small STFT / iSTFT and
 * relative-position attention kernels bit-exact against their C references
 * (cuda/fc_vocoder_ref_seq.c) at Kokoro-82M / HiFT / conformer shapes, on ONE K80 die
 *
 * Shapes: Kokoro's BiLSTM 640 -> 256 x 2 over a full 510-phoneme chunk, its input gates made
 * on the die by a 1x1 conv (bit-exact too), and a voice encoder's unidirectional LSTM 40 ->
 * 256 over 160 frames; the harmonic source for 1 s of audio (Kokoro: 80 frames x 300, HiFT:
 * 50 x 480, 9 harmonics, an unvoiced stretch); STFT n_fft 20 hop 5 (magnitude / phase) and
 * 16 / 4 (re / im) over 1 s at 24 kHz; the matching iSTFTs (HiFT's magnitude clip and output
 * clamp); conformer attention d 512 = 8 x 64 over 500 frames and an odd 37. Every output must
 * equal its reference bit for bit. Times print as @assay metric lines.
 *
 * Red proof: build the PTX with NVCCFLAGS_EXTRA=-DFC_VOC_RED=N (cuda_kernels/vocoder_ops.cu),
 * N = 7 .. 11 and 18 must fail a case here (1 .. 6: test_vocoder_ops.c, 12 .. 17:
 * test_vocoder_aux.c).
 *
 * Build: make USE_CUDA=1 test-vocoder-ops (compiled -fno-fast-math -ffp-contract=off).
 */

#include "cuda/tests/vocoder_gpu_util.h"

/* ---- LSTM ---- */

/* Input gates for ndir directions via a 1x1 conv each (x [Cin][T] -> gx [d][4H][T]), then the
 * recurrence; both on the die and in the references. */
static size_t lstm_case(int Cin, int T, int H, int ndir, int reverse, const char *timing_name)
{
    int G = 4 * H;
    float *x = rnd_array((size_t)Cin * T, 0.0f, 1.0f);
    float *w_ih = rnd_array((size_t)ndir * G * Cin, 0.0f, 0.05f);
    float *b_ih = rnd_array((size_t)ndir * G, 0.0f, 0.1f), *b_hh = rnd_array((size_t)ndir * G, 0.0f, 0.1f);
    float *w_hh = rnd_array((size_t)ndir * G * H, 0.0f, 0.06f);
    float *gx = malloc((size_t)ndir * G * T * 4), *ref = malloc((size_t)ndir * H * T * 4);
    fc_voc_conv1d_shape cs = { 1, Cin, G, T, T, 1, 1, 1, 1, 0 };
    for (int d = 0; d < ndir; d++)
        fc_ref_conv1d(x, w_ih + (size_t)d * G * Cin, b_ih + (size_t)d * G, NULL,
                      gx + (size_t)d * G * T, &cs);
    fc_lstm_shape s = { T, H, ndir, (long long)G * T, T, 1, T, 1, reverse };
    fc_ref_lstm_seq(gx, w_hh, b_hh, ref, &s);

    fc_buffer *dx = upload(x, (size_t)Cin * T * 4), *dwih = upload(w_ih, (size_t)ndir * G * Cin * 4);
    fc_buffer *dbih = upload(b_ih, (size_t)ndir * G * 4), *dbhh = upload(b_hh, (size_t)ndir * G * 4);
    fc_buffer *dwhh = upload(w_hh, (size_t)ndir * G * H * 4);
    fc_buffer *dgx = upload(NULL, (size_t)ndir * G * T * 4), *dy = upload(NULL, (size_t)ndir * H * T * 4);
    size_t bad = 0;
    for (int d = 0; d < ndir; d++) {
        fc_buffer *gw = fc_buffer_offset_view(dwih, (size_t)d * G * Cin * 4);
        fc_buffer *gb = fc_buffer_offset_view(dbih, (size_t)d * G * 4);
        fc_buffer *go = fc_buffer_offset_view(dgx, (size_t)d * G * T * 4);
        bad += fc_conv1d_ctx(g_ctx, dx, gw, gb, NULL, go, &cs) != 0;
        fc_buffer_free_view(gw); fc_buffer_free_view(gb); fc_buffer_free_view(go);
    }
    bad += check_buffer("lstm input gates (1x1 conv)", dgx, gx, (size_t)ndir * G * T);
    bad += fc_lstm_seq_ctx(g_ctx, dgx, dwhh, dbhh, dy, &s) != 0;
    bad += check_buffer("lstm_seq", dy, ref, (size_t)ndir * H * T);
    if (timing_name)
        TIME_CALL(timing_name, 0, 3, fc_lstm_seq_ctx(g_ctx, dgx, dwhh, dbhh, dy, &s));
    fc_buffer_free(dx); fc_buffer_free(dwih); fc_buffer_free(dbih); fc_buffer_free(dbhh);
    fc_buffer_free(dwhh); fc_buffer_free(dgx); fc_buffer_free(dy);
    free(x); free(w_ih); free(b_ih); free(b_hh); free(w_hh); free(gx); free(ref);
    return bad;
}

static void test_lstm_seq(void)
{
    ASSERT_TRUE(lstm_case(640, 510, 256, 2, 0, "lstm_bi_640_256_T510") == 0);
    ASSERT_TRUE(lstm_case(40, 160, 256, 1, 0, NULL) == 0);
    ASSERT_TRUE(lstm_case(512, 7, 64, 2, 0, NULL) == 0);
    ASSERT_TRUE(lstm_case(512, 300, 256, 1, 1, NULL) == 0);   /* one reverse direction */
}

/* ---- harmonic source ---- */

static size_t sinegen_case(const fc_sinegen_params *p, int with_phase0, const char *timing_name)
{
    long L = (long)p->L_f * p->up;
    float *f0 = malloc((size_t)p->L_f * 4);
    for (int i = 0; i < p->L_f; i++)   /* voiced 80-300 Hz, an unvoiced stretch */
        f0[i] = i >= p->L_f / 3 && i < p->L_f / 3 + 5 ? 0.0f : 190.0f + 110.0f * rnd();
    float *ph0 = rnd_array((size_t)p->n_harm, 0.0f, 0.5f), *noise = rnd_array((size_t)p->n_harm * L, 0.0f, 1.0f);
    float *mw = rnd_array((size_t)p->n_harm, 0.0f, 0.5f), *ref = malloc((size_t)L * 4);
    fc_ref_sinegen(f0, with_phase0 ? ph0 : NULL, noise, mw, ref, p);
    fc_buffer *df0 = upload(f0, (size_t)p->L_f * 4), *dph = upload(ph0, (size_t)p->n_harm * 4);
    fc_buffer *dn = upload(noise, (size_t)p->n_harm * L * 4), *dmw = upload(mw, (size_t)p->n_harm * 4);
    fc_buffer *dout = upload(NULL, (size_t)L * 4), *dsc = upload(NULL, fc_sinegen_scratch_bytes(p));
    int rc = fc_sinegen_ctx(g_ctx, df0, with_phase0 ? dph : NULL, dn, dmw, dout, dsc, p);
    size_t bad = rc != 0 ? 1 : check_buffer("sinegen", dout, ref, (size_t)L);
    if (timing_name && rc == 0)
        TIME_CALL(timing_name, (double)L / p->sr, 3,
                  fc_sinegen_ctx(g_ctx, df0, with_phase0 ? dph : NULL, dn, dmw, dout, dsc, p));
    fc_buffer_free(df0); fc_buffer_free(dph); fc_buffer_free(dn); fc_buffer_free(dmw);
    fc_buffer_free(dout); fc_buffer_free(dsc);
    free(f0); free(ph0); free(noise); free(mw); free(ref);
    return bad;
}

static void test_sinegen(void)
{
    const fc_sinegen_params kokoro = { 80, 300, 9, FC_SINEGEN_KOKORO, 24000.0f, 0.1f, 0.003f, 10.0f, 0.03f };
    const fc_sinegen_params hift = { 50, 480, 9, FC_SINEGEN_HIFT, 24000.0f, 0.1f, 0.003f, 10.0f, -0.02f };
    ASSERT_TRUE(sinegen_case(&kokoro, 0, "sinegen_kokoro") == 0);
    ASSERT_TRUE(sinegen_case(&hift, 1, "sinegen_hift") == 0);
}

/* ---- STFT / iSTFT ---- */

static size_t stft_case(int n_fft, int hop, int L, int mode, const char *timing_name)
{
    int nb = n_fft / 2 + 1, F = L / hop + 1;
    float *x = rnd_array((size_t)L, 0.0f, 0.5f), *w = malloc((size_t)n_fft * 4);
    float *ref = malloc((size_t)2 * nb * F * 4);
    fc_ref_hann_periodic(w, n_fft);
    fc_stft_shape s = { 1, L, n_fft, hop, mode };
    fc_ref_stft_small(x, w, ref, &s);
    fc_buffer *dx = upload(x, (size_t)L * 4), *dw = upload(w, (size_t)n_fft * 4);
    fc_buffer *dout = upload(NULL, (size_t)2 * nb * F * 4);
    int rc = fc_stft_small_ctx(g_ctx, dx, dw, dout, &s);
    size_t bad = rc != 0 ? 1 : check_buffer("stft_small", dout, ref, (size_t)2 * nb * F);
    if (timing_name && rc == 0)
        TIME_CALL(timing_name, (double)L / 24000.0, 3, fc_stft_small_ctx(g_ctx, dx, dw, dout, &s));
    fc_buffer_free(dx); fc_buffer_free(dw); fc_buffer_free(dout);
    free(x); free(w); free(ref);
    return bad;
}

static size_t istft_case(int n_fft, int hop, int F, float mag_max, float clamp,
                         const char *timing_name)
{
    int nb = n_fft / 2 + 1, L = hop * (F - 1);
    float *x = rnd_array((size_t)2 * nb * F, 0.0f, 2.5f), *w = malloc((size_t)n_fft * 4);
    float *ref = malloc((size_t)L * 4);
    fc_ref_hann_periodic(w, n_fft);
    fc_istft_shape s = { 1, F, n_fft, hop, mag_max, clamp };
    fc_ref_istft_small(x, w, ref, &s);
    fc_buffer *dx = upload(x, (size_t)2 * nb * F * 4), *dw = upload(w, (size_t)n_fft * 4);
    fc_buffer *dout = upload(NULL, (size_t)L * 4), *dsc = upload(NULL, fc_istft_scratch_bytes(&s));
    int rc = fc_istft_small_ctx(g_ctx, dx, dw, dout, dsc, &s);
    size_t bad = rc != 0 ? 1 : check_buffer("istft_small", dout, ref, (size_t)L);
    if (timing_name && rc == 0)
        TIME_CALL(timing_name, (double)L / 24000.0, 3, fc_istft_small_ctx(g_ctx, dx, dw, dout, dsc, &s));
    fc_buffer_free(dx); fc_buffer_free(dw); fc_buffer_free(dout); fc_buffer_free(dsc);
    free(x); free(w); free(ref);
    return bad;
}

static void test_stft_istft(void)
{
    ASSERT_TRUE(stft_case(20, 5, 24000, FC_STFT_MAG_PHASE, "stft_n20_h5") == 0);
    ASSERT_TRUE(stft_case(16, 4, 24000, FC_STFT_RE_IM, "stft_n16_h4") == 0);
    ASSERT_TRUE(stft_case(20, 5, 333, FC_STFT_MAG_PHASE, NULL) == 0);   /* L not a hop multiple */
    ASSERT_TRUE(istft_case(20, 5, 4801, INFINITY, 0.0f, "istft_n20_h5") == 0);
    ASSERT_TRUE(istft_case(16, 4, 6001, 100.0f, 0.99f, "istft_n16_h4") == 0);
}

/* ---- relative-position attention ---- */

static size_t relpos_case(int T, int H, const char *timing_name)
{
    int ld = H * 64, P = 2 * T - 1;
    float *q = rnd_array((size_t)T * ld, 0.0f, 1.0f), *k = rnd_array((size_t)T * ld, 0.0f, 1.0f);
    float *v = rnd_array((size_t)T * ld, 0.0f, 1.0f), *p = rnd_array((size_t)P * ld, 0.0f, 1.0f);
    float *bu = rnd_array((size_t)ld, 0.0f, 0.3f), *bv = rnd_array((size_t)ld, 0.0f, 0.3f);
    float *ref = malloc((size_t)T * ld * 4);
    fc_attn_relpos_shape s = { T, H, ld, ld, ld, 0.125f };
    fc_ref_attn_relpos(q, k, v, p, bu, bv, ref, &s);
    fc_buffer *dq = upload(q, (size_t)T * ld * 4), *dk = upload(k, (size_t)T * ld * 4);
    fc_buffer *dv = upload(v, (size_t)T * ld * 4), *dp = upload(p, (size_t)P * ld * 4);
    fc_buffer *dbu = upload(bu, (size_t)ld * 4), *dbv = upload(bv, (size_t)ld * 4);
    fc_buffer *dout = upload(NULL, (size_t)T * ld * 4);
    int rc = fc_attn_relpos_ctx(g_ctx, dq, dk, dv, dp, dbu, dbv, dout, &s);
    size_t bad = rc != 0 ? 1 : check_buffer("attn_relpos", dout, ref, (size_t)T * ld);
    if (timing_name && rc == 0)
        TIME_CALL(timing_name, 0, 3, fc_attn_relpos_ctx(g_ctx, dq, dk, dv, dp, dbu, dbv, dout, &s));
    fc_buffer_free(dq); fc_buffer_free(dk); fc_buffer_free(dv); fc_buffer_free(dp);
    fc_buffer_free(dbu); fc_buffer_free(dbv); fc_buffer_free(dout);
    free(q); free(k); free(v); free(p); free(bu); free(bv); free(ref);
    return bad;
}

static void test_attn_relpos(void)
{
    ASSERT_TRUE(relpos_case(500, 8, "attn_relpos_T500_8x64") == 0);
    ASSERT_TRUE(relpos_case(37, 2, NULL) == 0);
}

int main(void)
{
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_vocoder_available_ctx(g_ctx)) {
        printf("test_vocoder_seq: vocoder kernels not available on device 0 -- FAIL\n");
        return 1;
    }
    printf("test_vocoder_seq: kernels vs C references, bit for bit\n");
    RUN_TEST(lstm_seq);
    RUN_TEST(sinegen);
    RUN_TEST(stft_istft);
    RUN_TEST(attn_relpos);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed ? 1 : 0;
}
