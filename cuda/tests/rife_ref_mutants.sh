#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# rife_ref_mutants.sh — red proof for cuda/tests/test_rife_ref.c: each mutant breaks one
# reference in cuda/fc_rife_ref.c; the test must fail on every one (the control mutant changes
# nothing and must pass). Host only. Run from the repo root: bash cuda/tests/rife_ref_mutants.sh
# (The blend's sigmoid source is the kernel red FC_RIFE_RED=9: a float exp stays inside this
# test's tolerance, and only the GPU comparison demands its bits.)
set -u
D=build/rife_ref_mutants
mkdir -p "$D"
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" cuda/fc_rife_ref.c > "$D/fc_rife_ref.c"
    if [ "$3" = fail ] && cmp -s cuda/fc_rife_ref.c "$D/fc_rife_ref.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/t"
    cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -I. -o "$D/t" cuda/tests/test_rife_ref.c "$D/fc_rife_ref.c" -lm \
        || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" > /dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control    's/x/x/' pass
mut corners    's/float s = ((float)o + 0.5f) \* scale - 0.5f;/float s = (float)o * scale;/' fail
mut edge       's/\*i1 = i < n_in - 1 ? i + 1 : i;/*i1 = i;/' fail
mut mul        's/dst\[ox\] = v \* mul;/dst[ox] = v;/' fail
mut border     's/(sx > (float)(W - 1) ? (float)(W - 1) : sx)/(sx > (float)(W - 2) ? (float)(W - 2) : sx)/' fail
mut warp_y     's/sy = (float)i + flow\[plane + at\];/sy = (float)i + flow[at];/' fail
mut warp_ne    's/ne = ax \* by,/ne = bx * by,/' fail
mut parity     's/for (int ky = (oy + 1) & 1; ky < 4; ky += 2) {/for (int ky = oy \& 1; ky < 4; ky += 2) {/' fail
mut col2im_b   's/= acc + (bias ? bias\[co\] : 0.0f);/= acc;/' fail
mut shuffle    's/(4 \* k + 2 \* a + b)/(4 * k + a + 2 * b)/' fail
mut beta       's/float pr = conv\[at\] \* beta\[c\];/float pr = conv[at];/' fail
mut slope      's/v \* 0.2f : v;/v * 0.1f : v;/' fail
mut bias       's/float v = y\[at\] + (bias ? bias\[c\] : 0.0f);/float v = y[at];/' fail
mut blend_r    's/float r = 1.0f - s;/float r = s;/' fail
mut rgb8_scale 's/rgb\[3 \* (size_t)p + c\] \/ 255.0f;/rgb[3 * (size_t)p + c] \/ 256.0f;/' fail
mut rgb8_order 's/= (float)rgb\[3 \* (size_t)p + c\]/= (float)rgb[3 * (size_t)p + (2 - c)]/' fail
mut rgb8_round 's/float v = t + 0.5f;/float v = t;/' fail
mut rgb8_clamp 's/ : v >= 255.0f ? 255 : / : /' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
