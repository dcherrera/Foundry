/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_iq.h
 * @brief  IngotQuant weights on a die: the packed rows dequantized to f32, and the matvec y = W x reading them as
 *         stored (matvec_iq.ptx). Included by fc_cuda.h.
 *
 * A tensor at N bits (4..8): per row cols / sb superblocks (sb = 256; 128, 64 or 32 when cols is not a multiple),
 * each d fp16, nb = sb / 32 six-bit block scales ls (little-endian bit stream), then the codes: N < 8, sb / 2 bytes
 * of low nibbles (block b, byte i: weight i low, weight i + 16 high) and N - 4 bit planes of sb / 8 bytes; N = 8, sb
 * bytes. fc_iq_sb_bytes gives a superblock's size (8 + 32 N at sb = 256). Weight = g * ((d * ls) * T[q]), T the
 * tensor's 2^N levels as f32 on the die, each product rounded once (fc_iq_ref.c is the host reference).
 *
 * The matvec: one warp a row, lane l sums blocks l, l + 32, ... (weights in order, one fmaf each) then a shuffle tree
 * (fc_iq_ref_matvec replays it bit for bit). 32-bit code loads when every superblock is 4-byte aligned (sb = 256, w
 * and row_stride multiples of 4), else byte loads. Launches are async on ctx's stream: 0, or -1 with nothing queued
 * (kernels absent, or a shape outside the format: cols % sb, sb not 32..256 by 32, N outside 4..8, x not 16-byte
 * aligned, buffers too small).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef FC_CUDA_IQ_H
#define FC_CUDA_IQ_H

#include <stddef.h>

/** Bytes of one packed superblock of sb weights at N bits (0 when outside the format). */
size_t fc_iq_sb_bytes(int sb, int bits);

/** 1 when this context has the IngotQuant kernels. */
int fc_iq_available_ctx(fc_cuda_ctx *ctx);

/** y[rows] = W x: w the packed rows (row_stride bytes apart), table 2^bits f32 on the die, x cols f32. */
int fc_matvec_iq_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *table, float g, fc_buffer *x, fc_buffer *y, int rows,
                     int cols, int sb, int bits, int row_stride);

/** out[rows][cols] = the weights as f32. */
int fc_iq_dequant_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *table, float g, fc_buffer *out, int rows, int cols,
                      int sb, int bits, int row_stride);

#endif /* FC_CUDA_IQ_H */
