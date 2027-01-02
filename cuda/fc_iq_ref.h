/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_iq_ref.h
 * @brief  Host reference of the IngotQuant kernels (fc_cuda_iq.h): the superblock packer, the dequant, and the
 *         matvec in the kernel's rounding order. Built without -ffast-math and without FP contraction.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef FC_IQ_REF_H
#define FC_IQ_REF_H

#include <stddef.h>
#include <stdint.h>

/** Bytes of one packed superblock (fc_iq_sb_bytes). */
size_t fc_iq_ref_sb_bytes(int sb, int bits);

/** Pack one superblock: d_bits fp16, ls[sb / 32] (0..63), q[sb] (< 2^bits) into out (fc_iq_ref_sb_bytes bytes). */
void fc_iq_ref_pack_sb(uint16_t d_bits, const uint8_t *ls, const uint8_t *q, int sb, int bits, uint8_t *out);

/** IEEE half bits to float (exact, subnormals included). */
float fc_iq_ref_half(uint16_t h);

/** out[rows][cols] = g * ((d * ls) * table[q]) of every weight. */
void fc_iq_ref_dequant(const uint8_t *w, const float *table, float g, int rows, int cols, int sb, int bits,
                       int row_stride, float *out);

/** y = W x in the kernel's order: lane l of 32 sums blocks l, l + 32, ... (fmaf each), then the 16..1 tree. */
void fc_iq_ref_matvec(const uint8_t *w, const float *table, float g, const float *x, int rows, int cols, int sb,
                      int bits, int row_stride, float *y);

#endif /* FC_IQ_REF_H */
