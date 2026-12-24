/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_vocoder_seq.c
 * @status complete
 * @issues None
 * @todo   None
 * @brief  launches for the vocoder's LSTM, harmonic source, STFT / iSTFT and
 * relative-position attention (fc_cuda_vocoder.h). Included by fc_cuda_vocoder.c.
 */

int fc_lstm_seq_ctx(fc_cuda_ctx *ctx, fc_buffer *gx, fc_buffer *w_hh, fc_buffer *b_hh,
                    fc_buffer *y, const fc_lstm_shape *s)
{
    if (!fc_vocoder_available_ctx(ctx) || !gx || !w_hh || !y || !s || s->T <= 0 ||
        s->H <= 0 || s->H % 32 || s->H > FC_VOC_LSTM_THREADS || (s->ndir != 1 && s->ndir != 2) ||
        (s->reverse && s->ndir != 1))
        return fc_voc_refuse("lstm_seq");
    size_t G = 4 * (size_t)s->H;
    size_t gx_last = (size_t)((s->ndir - 1) * s->gx_ds + (long long)(G - 1) * s->gx_rs +
                              (long long)(s->T - 1) * s->gx_ts);
    size_t y_last = (size_t)((long long)(s->ndir * s->H - 1) * s->y_rs +
                             (long long)(s->T - 1) * s->y_ts);
    if (!fc_voc_fits(gx, gx_last + 1) || !fc_voc_fits(y, y_last + 1) ||
        !fc_voc_fits(w_hh, s->ndir * G * s->H) || !fc_voc_fits(b_hh, s->ndir * G))
        return fc_voc_refuse("lstm_seq");
    CUdeviceptr pb = fc_voc_ptr(b_hh);
    void *args[] = { &gx->dptr, &w_hh->dptr, &pb, &y->dptr, (void *)&s->T, (void *)&s->H,
                     (void *)&s->gx_ds, (void *)&s->gx_rs, (void *)&s->gx_ts, (void *)&s->y_rs,
                     (void *)&s->y_ts, (void *)&s->reverse };
    return fc_voc_launch(ctx, FC_VK_LSTM, "lstm_seq", (unsigned)s->ndir, 1, 1,
                         FC_VOC_LSTM_THREADS, (unsigned)(5 * s->H * sizeof(float)), args);
}

size_t fc_sinegen_scratch_bytes(const fc_sinegen_params *p)
{
    if (!p || p->L_f <= 0)
        return 0;
    return p->mode == FC_SINEGEN_HIFT ? 2 * (size_t)p->L_f * 8
                                      : (size_t)p->n_harm * p->L_f * 8;
}

int fc_sinegen_ctx(fc_cuda_ctx *ctx, fc_buffer *f0, fc_buffer *phase0, fc_buffer *noise,
                   fc_buffer *merge_w, fc_buffer *out, fc_buffer *scratch,
                   const fc_sinegen_params *p)
{
    if (!fc_vocoder_available_ctx(ctx) || !f0 || !merge_w || !out || !scratch || !p ||
        p->L_f <= 0 || p->up <= 0 || p->n_harm <= 0 || p->n_harm > 32 || !(p->sr > 0.0f) ||
        (p->mode != FC_SINEGEN_KOKORO && p->mode != FC_SINEGEN_HIFT))
        return fc_voc_refuse("sinegen");
    size_t L = (size_t)p->L_f * p->up;
    if (!fc_voc_fits(f0, (size_t)p->L_f) || !fc_voc_fits(phase0, (size_t)p->n_harm) ||
        !fc_voc_fits(noise, (size_t)p->n_harm * L) || !fc_voc_fits(merge_w, (size_t)p->n_harm) ||
        !fc_voc_fits(out, L) || scratch->size < fc_sinegen_scratch_bytes(p))
        return fc_voc_refuse("sinegen");
    void *scan_args[] = { &f0->dptr, &scratch->dptr, (void *)&p->L_f, (void *)&p->up,
                          (void *)&p->n_harm, (void *)&p->mode, (void *)&p->sr };
    if (fc_voc_launch(ctx, FC_VK_SG_SCAN, "sinegen_scan", 1, 1, 1, 32, 0, scan_args) != 0)
        return -1;
    CUdeviceptr pp = fc_voc_ptr(phase0), pn = fc_voc_ptr(noise);
    void *args[] = { &f0->dptr, &scratch->dptr, &pp, &pn, &merge_w->dptr, &out->dptr,
                     (void *)&p->L_f, (void *)&p->up, (void *)&p->n_harm, (void *)&p->mode,
                     (void *)&p->sine_amp, (void *)&p->noise_std, (void *)&p->voiced_threshold,
                     (void *)&p->merge_b };
    return fc_voc_launch(ctx, FC_VK_SG_APPLY, "sinegen_apply", fc_voc_blocks(L, FC_VOC_EW_THREADS),
                         1, 1, FC_VOC_EW_THREADS, 0, args);
}

static int fc_voc_fft_ok(int n_fft, int hop)
{
    return n_fft >= 2 && n_fft <= FC_VOC_STFT_MAX_FFT && n_fft % 2 == 0 && hop > 0;
}

int fc_stft_small_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *window, fc_buffer *out,
                      const fc_stft_shape *s)
{
    if (!fc_vocoder_available_ctx(ctx) || !x || !window || !out || !s || s->B <= 0 ||
        !fc_voc_fft_ok(s->n_fft, s->hop) || s->L <= s->n_fft / 2 ||
        (s->out_mode != FC_STFT_MAG_PHASE && s->out_mode != FC_STFT_RE_IM))
        return fc_voc_refuse("stft_small");
    size_t nb = (size_t)s->n_fft / 2 + 1, F = (size_t)s->L / s->hop + 1;
    if (!fc_voc_fits(x, (size_t)s->B * s->L) || !fc_voc_fits(window, (size_t)s->n_fft) ||
        !fc_voc_fits(out, (size_t)s->B * 2 * nb * F))
        return fc_voc_refuse("stft_small");
    void *args[] = { &x->dptr, &window->dptr, &out->dptr, (void *)&s->B, (void *)&s->L,
                     (void *)&s->n_fft, (void *)&s->hop, (void *)&s->out_mode };
    return fc_voc_launch(ctx, FC_VK_STFT, "stft_small",
                         fc_voc_blocks((size_t)s->B * nb * F, FC_VOC_STFT_THREADS), 1, 1,
                         FC_VOC_STFT_THREADS, 0, args);
}

size_t fc_istft_scratch_bytes(const fc_istft_shape *s)
{
    return s && s->B > 0 && s->F > 0 && s->n_fft > 0 ? (size_t)s->B * s->F * s->n_fft * 8 : 0;
}

int fc_istft_small_ctx(fc_cuda_ctx *ctx, fc_buffer *x, fc_buffer *window, fc_buffer *out,
                       fc_buffer *scratch, const fc_istft_shape *s)
{
    if (!fc_vocoder_available_ctx(ctx) || !x || !window || !out || !scratch || !s ||
        s->B <= 0 || s->F < 2 || !fc_voc_fft_ok(s->n_fft, s->hop) || !(s->mag_max > 0.0f))
        return fc_voc_refuse("istft_small");
    size_t nb = (size_t)s->n_fft / 2 + 1, L = (size_t)s->hop * (s->F - 1);
    if (!fc_voc_fits(x, (size_t)s->B * 2 * nb * s->F) || !fc_voc_fits(window, (size_t)s->n_fft) ||
        !fc_voc_fits(out, (size_t)s->B * L) || scratch->size < fc_istft_scratch_bytes(s))
        return fc_voc_refuse("istft_small");
    void *fargs[] = { &x->dptr, &window->dptr, &scratch->dptr, (void *)&s->B, (void *)&s->F,
                      (void *)&s->n_fft, (void *)&s->mag_max };
    if (fc_voc_launch(ctx, FC_VK_ISTFT_FRAMES, "istft_frames",
                      fc_voc_blocks((size_t)s->B * s->F, FC_VOC_STFT_THREADS), 1, 1,
                      FC_VOC_STFT_THREADS, 0, fargs) != 0)
        return -1;
    void *oargs[] = { &scratch->dptr, &window->dptr, &out->dptr, (void *)&s->B, (void *)&s->F,
                      (void *)&s->n_fft, (void *)&s->hop, (void *)&s->out_clamp };
    return fc_voc_launch(ctx, FC_VK_ISTFT_OLA, "istft_ola",
                         fc_voc_blocks((size_t)s->B * L, FC_VOC_EW_THREADS), 1, 1,
                         FC_VOC_EW_THREADS, 0, oargs);
}

int fc_attn_relpos_ctx(fc_cuda_ctx *ctx, fc_buffer *q, fc_buffer *k, fc_buffer *v,
                       fc_buffer *p, fc_buffer *bias_u, fc_buffer *bias_v, fc_buffer *out,
                       const fc_attn_relpos_shape *s)
{
    if (!fc_vocoder_available_ctx(ctx) || !q || !k || !v || !p || !bias_u || !bias_v ||
        !out || !s || s->T <= 0 || s->n_heads <= 0 || s->n_heads > 65535)
        return fc_voc_refuse("attn_relpos");
    size_t hd = (size_t)s->n_heads * FC_VOC_AR_HEAD_DIM, T = (size_t)s->T;
    if ((size_t)s->ld_qkv < hd || (size_t)s->ld_p < hd || (size_t)s->ld_out < hd ||
        !fc_voc_fits(q, (T - 1) * s->ld_qkv + hd) || !fc_voc_fits(k, (T - 1) * s->ld_qkv + hd) ||
        !fc_voc_fits(v, (T - 1) * s->ld_qkv + hd) || !fc_voc_fits(p, (2 * T - 2) * s->ld_p + hd) ||
        !fc_voc_fits(out, (T - 1) * s->ld_out + hd) || !fc_voc_fits(bias_u, hd) ||
        !fc_voc_fits(bias_v, hd))
        return fc_voc_refuse("attn_relpos");
    void *args[] = { &q->dptr, &k->dptr, &v->dptr, &p->dptr, &bias_u->dptr, &bias_v->dptr,
                     &out->dptr, (void *)&s->T, (void *)&s->ld_qkv, (void *)&s->ld_p,
                     (void *)&s->ld_out, (void *)&s->scale };
    return fc_voc_launch(ctx, FC_VK_ATTN_RELPOS, "attn_relpos",
                         fc_voc_blocks(T, FC_VOC_AR_THREADS), (unsigned)s->n_heads, 1,
                         FC_VOC_AR_THREADS, 0, args);
}
