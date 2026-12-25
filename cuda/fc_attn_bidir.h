/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_attn_bidir.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  the shape of a bidirectional (non-causal) attention call, shared by the
 * kernel launch (fc_attn_bidir_ctx, fc_cuda_encoder.h) and its C reference
 * (fc_ref_attn_bidir, fc_encoder_ref.h). Plain C, no CUDA types.
 *
 * Rows: q / out have n_q rows, k / v n_k rows (n_q != n_k: cross-attention over cached K/V).
 * Windows (varlen): window w is query rows [cu_q[w], cu_q[w+1]) against key rows
 * [cu_k[w], cu_k[w+1]); no cu arrays = one window over all rows. Head h reads q / out columns
 * [h*head_dim, (h+1)*head_dim) and k / v columns of kv head h / (n_heads / n_kv_heads) (GQA).
 * radius 0: every key of the window; R > 0: query at window offset i sees keys at window
 * offset j with |j - i| <= R. A key whose mask byte is 0 is skipped; a query with no visible
 * key gets 0.
 */
#ifndef FC_ATTN_BIDIR_H
#define FC_ATTN_BIDIR_H

typedef struct {
    int n_heads, n_kv_heads;   /* n_heads % n_kv_heads == 0 */
    int head_dim;              /* 64, 128 or 512 */
    int n_q, n_k;              /* rows of q / out and of k / v */
    int ld_q, ld_k, ld_v, ld_out;   /* row strides in floats (views of a fused buffer work) */
    int radius;                /* 0: full window; R > 0: |j - i| <= R */
    int max_q_win;             /* longest query window in rows (launch size); 0 = n_q */
    float scale;               /* score = (q . k) * scale */
} fc_attn_bidir_shape;

#endif /* FC_ATTN_BIDIR_H */
