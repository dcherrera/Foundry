/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_iq_ref.c
 * @brief  Host reference of the IngotQuant kernels (see fc_iq_ref.h and cuda_kernels/matvec_iq.cu).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "cuda/fc_iq_ref.h"

#include <math.h>
#include <string.h>

size_t fc_iq_ref_sb_bytes(int sb, int bits)
{
    if (bits < 4 || bits > 8 || sb < 32 || sb > 256 || sb % 32)
        return 0;
    size_t q = bits == 8 ? (size_t)sb : (size_t)sb / 2 + (size_t)(bits - 4) * (size_t)sb / 8;
    return 2 + (size_t)(6 * (sb / 32) + 7) / 8 + q;
}

void fc_iq_ref_pack_sb(uint16_t d_bits, const uint8_t *ls, const uint8_t *q, int sb, int bits, uint8_t *out)
{
    const int nb = sb / 32, lb = (6 * nb + 7) / 8;
    memset(out, 0, fc_iq_ref_sb_bytes(sb, bits));
    out[0] = (uint8_t)(d_bits & 0xff);
    out[1] = (uint8_t)(d_bits >> 8);
    for (int b = 0; b < nb; b++)
        for (int k = 0; k < 6; k++)
            if (ls[b] >> k & 1)
                out[2 + (6 * b + k) / 8] |= (uint8_t)(1u << ((6 * b + k) % 8));
    uint8_t *c = out + 2 + lb;
    if (bits == 8) {
        memcpy(c, q, (size_t)sb);
        return;
    }
    for (int b = 0; b < nb; b++)
        for (int i = 0; i < 16; i++)
            c[16 * b + i] = (uint8_t)((q[32 * b + i] & 15) | (q[32 * b + i + 16] & 15) << 4);
    for (int p = 0; p < bits - 4; p++)
        for (int j = 0; j < sb; j++)
            if (q[j] >> (4 + p) & 1)
                c[sb / 2 + p * (sb / 8) + j / 8] |= (uint8_t)(1u << (j % 8));
}

float fc_iq_ref_half(uint16_t h)
{
    const int e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m | 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

/* Block kb of row r: its scale d * ls and its 32 codes. */
static float block_codes(const uint8_t *r, int kb, int sb, int bits, uint8_t q[32])
{
    const int nb = sb / 32, lb = (6 * nb + 7) / 8, b = kb % nb;
    const uint8_t *s = r + (size_t)(kb / nb) * fc_iq_ref_sb_bytes(sb, bits);
    const float d = fc_iq_ref_half((uint16_t)(s[0] | s[1] << 8));
    unsigned ls = 0;
    for (int k = 0; k < 6; k++)
        ls |= (unsigned)(s[2 + (6 * b + k) / 8] >> ((6 * b + k) % 8) & 1) << k;
    const uint8_t *c = s + 2 + lb;
    for (int j = 0; j < 32; j++) {
        if (bits == 8) {
            q[j] = c[32 * b + j];
            continue;
        }
        const int i = j & 15;
        unsigned v = (unsigned)(c[16 * b + i] >> (j >= 16 ? 4 : 0)) & 15u;
        for (int p = 0; p < bits - 4; p++)
            v |= (unsigned)(c[sb / 2 + p * (sb / 8) + (32 * b + j) / 8] >> ((32 * b + j) % 8) & 1) << (4 + p);
        q[j] = (uint8_t)v;
    }
    return d * (float)ls;
}

void fc_iq_ref_dequant(const uint8_t *w, const float *table, float g, int rows, int cols, int sb, int bits,
                       int row_stride, float *out)
{
    for (int r = 0; r < rows; r++)
        for (int kb = 0; kb < cols / 32; kb++) {
            uint8_t q[32];
            const float s = block_codes(w + (size_t)r * (size_t)row_stride, kb, sb, bits, q);
            for (int j = 0; j < 32; j++)
                out[(size_t)r * (size_t)cols + 32 * kb + j] = g * (s * table[q[j]]);
        }
}

void fc_iq_ref_matvec(const uint8_t *w, const float *table, float g, const float *x, int rows, int cols, int sb,
                      int bits, int row_stride, float *y)
{
    for (int r = 0; r < rows; r++) {
        float p[32] = { 0 };
        for (int kb = 0; kb < cols / 32; kb++) {
            uint8_t q[32];
            const float s = block_codes(w + (size_t)r * (size_t)row_stride, kb, sb, bits, q);
            for (int j = 0; j < 32; j++)
                p[kb % 32] = fmaf(g * (s * table[q[j]]), x[32 * kb + j], p[kb % 32]);
        }
        for (int off = 16; off > 0; off >>= 1)
            for (int l = 0; l < off; l++)
                p[l] += p[l + off];
        y[r] = p[0];
    }
}
