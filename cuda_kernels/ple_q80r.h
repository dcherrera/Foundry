/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * ple_q80r.h — one row of an Ingot mode 3 Q8_0 row access table (ingot/FORMAT.md, mode 3, row
 * access), decoded from its group's one-lane rANS stream back to the row's ggml bytes. Shared by
 * the device gather (ple_engram.cu, nvcc) and the CPU reference test (plain C), so both run the
 * same integer code.
 *
 * Table image (ingot_q8_row_image, ingot/codec/ingot_q8.h): per context (12: 2 scale, fp16 step,
 * position, 8 codes) u8 coarse[1024] + u32 start[257]; then u16 scale_of[0x7F80]. The tables part
 * (Q80R_TABLES bytes) goes to shared memory on the device; scale_of stays in global memory.
 *
 * Per row of the group, in stream order: each block's scale (the step of its BF16 amax from the
 * previous amax, context 0 for the row's first block else 1; or escape 119 and an fp16-pattern
 * step in context 2), then per block the position of its first |code| = 127 (context 3, 32 =
 * none), that code's sign as 1 raw bit, and the other codes (code + 128) in context
 * 4 + clamp(floor((d - median) / 512) + 4, 0, 7). Raw bits are uniform symbols of <= 8 bits.
 *
 * Stream words are read with plain loads, so a group's stream may sit in shared memory (the
 * gather copies it there) or in global memory. The row's block scales go to a caller's scratch
 * (shared memory on the device), never a local array.
 *
 * Q80R_RED (test-only red proofs, never set in a shipped build): 1 the code context drops the
 * median term.
 */
#ifndef FC_PLE_Q80R_H
#define FC_PLE_Q80R_H

#ifdef __CUDACC__
#define Q80R_FN static __device__ __forceinline__
#define Q80R_LD(p) __ldg(p)
#else
#include <stdint.h>
#define Q80R_FN static inline
#define Q80R_LD(p) (*(p))
#endif

#ifndef Q80R_RED
#define Q80R_RED 0
#endif

#define Q80R_CONTEXTS  12
#define Q80R_COARSE    1024
#define Q80R_CTX_BYTES (Q80R_COARSE + 4 * 257)
#define Q80R_TABLES    (Q80R_CONTEXTS * Q80R_CTX_BYTES)
#define Q80R_SCALES    0x7F80
#define Q80R_ESCAPE    119
#define Q80R_MAX_BLK   8          /* row length up to 256 weights */
#define Q80R_HEADER    136        /* coded block header: raw_bytes, word_count, 32 states */

typedef struct {
    unsigned int x;
    const unsigned short *w, *end; /* next word, one past the group's last */
    int bad;                        /* a word wanted past the end */
} q80r_stream;

/* The next word of the group (0 past its end, marked bad: corrupt data never reads further). */
Q80R_FN unsigned int q80r_word(q80r_stream *s) {
    if (s->w < s->end)
        return *s->w++;
    s->bad = 1;
    return 0;
}

Q80R_FN unsigned int q80r_sym(q80r_stream *s, const unsigned char *tab, int ctx) {
    const unsigned char *coarse = tab + ctx * Q80R_CTX_BYTES;
    const unsigned int *start = (const unsigned int *)(coarse + Q80R_COARSE);
    unsigned int slot = s->x & 0xFFFFu, k = coarse[slot >> 6];
    while (start[k + 1] <= slot)
        k++;
    unsigned int lo = start[k], x = (start[k + 1] - lo) * (s->x >> 16) + slot - lo;
    if (x < 65536u)
        x = (x << 16) | q80r_word(s);
    s->x = x;
    return k;
}

/* n raw bits (<= 16) as uniform chunks of <= 8 bits, low chunk first. */
Q80R_FN unsigned int q80r_raw(q80r_stream *s, unsigned int n) {
    unsigned int out = 0;
    for (unsigned int at = 0; at < n; at += 8) {
        unsigned int k = n - at < 8 ? n - at : 8, low = 16 - k, slot = s->x & 0xFFFFu;
        unsigned int x = ((s->x >> 16) << low) + (slot & ((1u << low) - 1u));
        if (x < 65536u)
            x = (x << 16) | q80r_word(s);
        s->x = x;
        out |= (slot >> low) << at;
    }
    return out;
}

Q80R_FN unsigned int q80r_raw_bits(unsigned int sym) { return sym < 7 ? 0u : (sym - 7) / 8; }

/* Step code: d from its symbol and raw low bits. */
Q80R_FN int q80r_join(unsigned int sym, unsigned int raw) {
    unsigned int mag, sign;
    if (sym == 0)
        return 0;
    if (sym <= 2) {
        mag = 1;
        sign = sym - 1;
    } else if (sym <= 6) {
        sign = (sym - 3) >> 1;
        mag = 2 | ((sym - 3) & 1u);
    } else {
        unsigned int v = sym - 7;
        sign = (v >> 2) & 1u;
        mag = ((4u | (v & 3u)) << (v / 8)) | raw;
    }
    return sign ? -(int)mag : (int)mag;
}

/* fp16 / BF16 bit patterns as ordered integers (sign-magnitude), and back. */
Q80R_FN int q80r_ordered(unsigned int u) {
    int mag = (int)(u & 0x7FFFu);
    return (u & 0x8000u) ? -mag - 1 : mag;
}

Q80R_FN unsigned int q80r_from_ordered(int v) {
    return v < 0 ? (0x8000u | (unsigned int)(-(v + 1))) : (unsigned int)v;
}

Q80R_FN unsigned int q80r_code_context(unsigned int d16, unsigned int median) {
    int diff = Q80R_RED == 1 ? 0 : (int)d16 - (int)median;
    int k = diff >= 0 ? diff / 512 : -((-diff + 511) / 512);
    k += 4;
    return (unsigned int)(k < 0 ? 0 : k > 7 ? 7 : k);
}

/* The median of the row's block scales as the encoder takes it: the (nblk / 2)-th smallest. */
Q80R_FN unsigned int q80r_median(const unsigned int *d16, int nblk) {
    unsigned int median = 0;
    for (int b = 0; b < nblk; b++) {
        int lt = 0, le = 0;
        for (int c = 0; c < nblk; c++) {
            lt += d16[c] < d16[b];
            le += d16[c] <= d16[b];
        }
        if (lt <= nblk / 2 && nblk / 2 < le)
            median = d16[b];
    }
    return median;
}

/*
 * Decode rows 0..target of the group whose stream is [w, end) (state words first) and write
 * row `target` to out as nblk ggml Q8_0 blocks (34 bytes each); d16 is scratch for nblk scales.
 * Returns nonzero if the stream is corrupt (an amax or fp16 step out of range, or too short); it
 * never reads past end.
 */
Q80R_FN int q80r_row(const unsigned char *tab, const unsigned short *scale_of,
                     const unsigned short *w, const unsigned short *end, int target, int nblk,
                     unsigned int *d16, unsigned char *out) {
    q80r_stream s;
    s.bad = end - w < 2;
    s.x = s.bad ? 65536u : (unsigned int)w[0] | (unsigned int)w[1] << 16;
    s.w = w + 2;
    s.end = end;
    int ref_amax = 0, ref_fp16 = 0, bad = 0;
    for (int i = 0; i <= target; i++) {
        for (int b = 0; b < nblk; b++) {
            unsigned int sym = q80r_sym(&s, tab, b != 0);
            if (sym == Q80R_ESCAPE) {
                unsigned int s2 = q80r_sym(&s, tab, 2);
                int ord = ref_fp16 + q80r_join(s2, q80r_raw(&s, q80r_raw_bits(s2)));
                bad |= ord < -32768 || ord > 32767;
                ref_fp16 = ord;
                d16[b] = q80r_from_ordered(ord) & 0xFFFFu;
            } else {
                int a = ref_amax + q80r_join(sym, q80r_raw(&s, q80r_raw_bits(sym)));
                bad |= a < 0 || a >= Q80R_SCALES;
                a = a < 0 || a >= Q80R_SCALES ? 0 : a;
                ref_amax = a;
                d16[b] = Q80R_LD(scale_of + a);
                ref_fp16 = q80r_ordered(d16[b]);
            }
        }
        unsigned int median = q80r_median(d16, nblk);
        for (int b = 0; b < nblk; b++) {
            unsigned int ctx = 4 + q80r_code_context(d16[b], median);
            unsigned int pos = q80r_sym(&s, tab, 3);
            unsigned int neg = pos < 32 ? q80r_raw(&s, 1) : 0;
            unsigned char *blk = out + b * 34;
            if (i == target) {
                blk[0] = (unsigned char)d16[b];
                blk[1] = (unsigned char)(d16[b] >> 8);
            }
            for (unsigned int j = 0; j < 32; j++) {
                int code = j == pos ? (neg ? -127 : 127) : (int)q80r_sym(&s, tab, ctx) - 128;
                if (i == target)
                    blk[2 + j] = (unsigned char)(signed char)code;
            }
        }
    }
    return bad | s.bad;
}

/*
 * The group stream [w, *end) of local row r of a shard's block area (u64 offsets[blocks + 1]
 * relative to the first block, then the blocks), and r's row within its group. Group offsets
 * that do not fit the block give an empty stream (q80r_row reports it corrupt).
 */
Q80R_FN const unsigned short *q80r_locate(const unsigned char *area, unsigned long long blocks,
                                          unsigned long long r, unsigned long long rows_per_block,
                                          unsigned int group_rows, int *target,
                                          const unsigned short **end) {
    unsigned long long b = r / rows_per_block, in = r % rows_per_block;
    const unsigned char *blk = area + 8 * (blocks + 1) +
                               Q80R_LD((const unsigned long long *)area + b);
    unsigned int raw_bytes = Q80R_LD((const unsigned int *)blk);
    unsigned int words = Q80R_LD((const unsigned int *)blk + 1);
    unsigned int groups = raw_bytes / 4, g = (unsigned int)(in / group_rows);
    const unsigned int *offs = (const unsigned int *)(blk + Q80R_HEADER);
    const unsigned short *base =
        (const unsigned short *)(blk + Q80R_HEADER + ((raw_bytes + 1) & ~1u));
    unsigned int off = g < groups ? Q80R_LD(offs + g) : 0;
    unsigned int next = g + 1 < groups ? Q80R_LD(offs + g + 1) : words;
    *target = (int)(in % group_rows);
    *end = g < groups && off <= next && next <= words ? base + next : base + off;
    return base + off;
}

#endif /* FC_PLE_Q80R_H */
