#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# C3, the public edge-case corpus of the E6 matrix (Ingot spec §17.13), generated into DIR as
# PART.eval (+ PART.dtrain where a dictionary row is run): empty, 1 byte, all-equal, random, runs,
# small integers, 3-byte tokens (> 32,512 sequences per block), documents (16 MiB, for 16 MiB
# blocks), matches near the maximum offset of 1 MiB and 4 MiB blocks, and blocks copying from the
# far end of an 8 MiB dictionary.  Deterministic: the same bytes on every machine.
# Prints the PART:DICTS list for its_e6_bench.sh.
#
# Usage: sh ingot/tests/its_e6_c3.sh DIR   (build first: make -C ingot its its2 build/its_enc_tool)
set -eu
cd "$(dirname "$0")/.."
Z=build/its_zstd_tool
T=build/its_v2_tool
E=build/its_enc_tool
D=$1
M=1048576
K=65536
mkdir -p "$D"
: > "$D/empty.eval"
printf 'x' > "$D/one.eval"
$Z gen zeros $((4 * M)) 1 "$D/zeros.eval"
$Z gen random $((4 * M)) 2 "$D/random.eval"
$Z gen runs $((4 * M)) 3 "$D/runs.eval"
$Z gen ints $((4 * M)) 4 "$D/ints.eval"
$Z gen tokens $((8 * M)) 5 "$D/tokens.eval"
$T gen-docs $((16 * M)) 6 0 "$D/docs.eval"
$T gen-docs $((4 * M)) 7 0 "$D/docs.dtrain"
# far: per block A | random filler | A, so A repeats at block size - 64 KiB
for b in 1 4; do
    : > "$D/far${b}m.eval"
    for k in 1 2 3 4; do
        $Z gen random $K $((100 + k)) "$D/far.a"
        $Z gen random $((b * M - 2 * K)) $((200 + k)) "$D/far.f"
        cat "$D/far.a" "$D/far.f" "$D/far.a" >> "$D/far${b}m.eval"
    done
done
rm -f "$D/far.a" "$D/far.f"
$Z gen random $((8 * M)) 11 "$D/dictfar.dtrain"
$E dictblock "$D/dictfar.dtrain" $((4 * M)) 12 "$D/dictfar.eval"
echo "empty:0 one:0 zeros:0 random:0 runs:0 ints:0 tokens:0 docs:0,4 far1m:0 far4m:0 dictfar:0,8"
