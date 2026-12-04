/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_qsa_ref_f16.c
 * @brief Host check of qsa_decode_ref.h's binary16 conversions against the compiler's _Float16.
 *
 * Every binary16 pattern decodes like the compiler's conversion, and fp32 -> binary16 rounds
 * like it (round to nearest even) on all 2^32 / 509 strided fp32 patterns plus every
 * binary16 midpoint and its neighbours. Needs a compiler with _Float16 (clang on arm64).
 *
 * Build + run (Mac, from foundry/):
 *   cc -O2 -o build/test_qsa_ref_f16 cuda/tests/test_qsa_ref_f16.c -lm && build/test_qsa_ref_f16
 *
 * @status Working.
 * @issues None
 * @todo None
 */
#include <stdio.h>

#include "qsa_decode_ref.h"

static int check_one(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    const _Float16 h = (_Float16)f;
    uint16_t want;
    memcpy(&want, &h, sizeof(want));
    const uint16_t got = qsa_ref_f32_to_f16(f);
    if (f != f)
        return (got & 0x7c00u) != 0x7c00u || (got & 0x3ffu) == 0;
    if (got != want) {
        fprintf(stderr, "f32 %08x (%.9g): got %04x want %04x\n", bits, f, got, want);
        return 1;
    }
    return 0;
}

int main(void) {
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000u; h++) {
        const uint16_t hb = (uint16_t)h;
        _Float16 x;
        memcpy(&x, &hb, sizeof(x));
        const float want = (float)x, got = qsa_ref_f16_to_f32(hb);
        if (memcmp(&want, &got, sizeof(got)) != 0 && !(want != want && got != got)) {
            fprintf(stderr, "f16 %04x: got %.9g want %.9g\n", h, got, want);
            bad++;
        }
    }
    for (uint64_t b = 0; b < 0x100000000ull; b += 509)
        bad += check_one((uint32_t)b);
    for (uint32_t h = 0; h < 0x7c00u; h++) {
        /* midpoint between h and h + 1 in fp32, and its neighbours */
        const float lo = qsa_ref_f16_to_f32((uint16_t)h), hi = qsa_ref_f16_to_f32((uint16_t)(h + 1));
        const float mid = (float)(((double)lo + (double)hi) / 2.0);
        uint32_t mb;
        memcpy(&mb, &mid, sizeof(mb));
        bad += check_one(mb - 1) + check_one(mb) + check_one(mb + 1);
        bad += check_one(mb | 0x80000000u);
    }
    printf("%s: %d mismatches\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
