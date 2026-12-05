#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# IngotTS dictionaries in the encoder (E4, R5) against the zstd CLI (a test oracle only):
# 1. R1 round trip: level-1 frames with raw 1, 4 and 8 MiB dictionaries (random bytes, inputs that
#    copy from them up to the far end and off the end into the frame; also repository code with a
#    code dictionary) decode byte-identical in ours and in the CLI (-D).
# 2. CLI frames in ours: zstd -3 and -19 with the same dictionaries, each 1 MiB block its own frame,
#    decode in ours.
# 3. Ratio: code with a 1/4/8 MiB code dictionary vs `zstd -3 -D` on the same 1 MiB blocks (printed;
#    floor 0.9 x zstd -3), and every dictionary must shrink what copies it.
# 4. R8: sha256 of the generated frames equals tests/data/its_enc_dict_golden.sha256, and the -O0
#    tool writes the -O2 bytes.
#
# Usage (from the repo root or ingot/):  sh ingot/tests/test_its_enc_dict.sh
#   ITS_GOLDEN_WRITE=1  rewrite the golden list instead of comparing (only for a writer_version bump)
set -u
cd "$(dirname "$0")/.." || exit 2
E=${ITS_ENC_TOOL:-build/its_enc_tool}
E0=${ITS_ENC_TOOL_O0:-build/its_enc_tool_O0}
Z=${ITS_ZSTD_TOOL:-build/its_zstd_tool}
T=${ITS_V2_TOOL:-build/its_v2_tool}
C=${ITS_DICT_CORPUS:-build/its_dict_corpus}
G=tests/data/its_enc_dict_golden.sha256
TOP=$(git rev-parse --show-toplevel 2>/dev/null) || TOP=""
M=1048576
pass=0
fail=0
oracle=1

[ -x "$E" ] && [ -x "$E0" ] && [ -x "$Z" ] && [ -x "$T" ] ||
    { echo "test_its_enc_dict: build first (make -C ingot its its2 build/its_enc_tool build/its_enc_tool_O0)"; exit 2; }
command -v zstd >/dev/null || { oracle=0; echo "test_its_enc_dict: SKIP: zstd CLI not found, oracle half NOT run"; }
rm -rf "$C"
mkdir -p "$C/gen" "$C/in" "$C/out"

ok() { pass=$((pass + 1)); }
bad() { fail=$((fail + 1)); echo "FAIL: $*"; }
size() { wc -c < "$1" | tr -d ' '; }

decode2() {   # FRAMES ORIGINAL DICT
    if $Z d "$1" "$C/out/ours" "$3" 2>/dev/null && cmp -s "$C/out/ours" "$2"; then ok; else bad "ours: $1"; fi
    [ $oracle = 1 ] || return 0
    if zstd -q -d -f -D "$3" "$1" -o "$C/out/cli" 2>/dev/null && cmp -s "$C/out/cli" "$2"; then ok; else bad "cli: $1"; fi
}

# ---- inputs: generated (golden-hashed) and repository code (round trip and ratio only) ----
for k in 1 4 8; do
    $Z gen random $((k * M)) $((30 + k)) "$C/gen/d$k"
    $E dictblock "$C/gen/d$k" $((2 * M)) $((40 + k)) "$C/gen/copy$k"
done
$T gen-docs $((2 * M)) 51 256 "$C/gen/docs"
if [ -n "$TOP" ]; then
    git -C "$TOP" ls-files -z -- '*.c' '*.h' | (cd "$TOP" && xargs -0 cat 2>/dev/null) > "$C/in/all"
    head -c $((8 * M)) "$C/in/all" > "$C/in/d8"
    head -c $((4 * M)) "$C/in/d8" > "$C/in/d4"   # the same text the 8 MiB one starts with
    head -c $M "$C/in/d8" > "$C/in/d1"
    tail -c +$((8 * M + 1)) "$C/in/all" | head -c $((4 * M)) > "$C/in/code"
fi

# ---- 1. round trip, ours and the CLI ----
for k in 1 4 8; do
    for f in copy$k docs; do
        o=$C/gen/$f.d$k
        $E enc 1 "$C/gen/$f" "$o" $M "$C/gen/d$k" 2 || { bad "enc $o"; continue; }
        decode2 "$o" "$C/gen/$f" "$C/gen/d$k"
    done
    [ -s "$C/in/code" ] || continue
    $E enc 1 "$C/in/code" "$C/in/code.d$k" $M "$C/in/d$k" 2 || { bad "enc code d$k"; continue; }
    decode2 "$C/in/code.d$k" "$C/in/code" "$C/in/d$k"
done
for b in 131072 4194304; do
    o=$C/gen/copy8.b$b
    if $E enc 1 "$C/gen/copy8" "$o" $b "$C/gen/d8" 2; then decode2 "$o" "$C/gen/copy8" "$C/gen/d8"; else bad "enc $o"; fi
done

# ---- 2. CLI frames (same dictionaries, one frame per 1 MiB block) in ours ----
if [ $oracle = 1 ]; then
    $E cut "$C/gen/copy8" $M "$C/out/blk" || bad "cut copy8"
    for lv in 3 19; do
        rm -f "$C/out/cli.zst"
        for b in "$C"/out/blk.*; do zstd -q -c -$lv --single-thread -D "$C/gen/d8" "$b" >> "$C/out/cli.zst"; done
        if $Z d "$C/out/cli.zst" "$C/out/ours" "$C/gen/d8" 2>/dev/null && cmp -s "$C/out/ours" "$C/gen/copy8"; then ok
        else bad "CLI -$lv frames with an 8 MiB dictionary do not decode in ours"; fi
        echo "test_its_enc_dict: copy8: zstd -$lv -D $(size "$C/out/cli.zst"), ours $(size "$C/gen/copy8.d8")"
    done
    rm -f "$C"/out/blk.*
fi

# ---- 3. ratio ----
for k in 1 4 8; do
    $E enc 1 "$C/gen/copy$k" "$C/out/nodict" $M || bad "enc copy$k"
    if [ $(($(size "$C/gen/copy$k.d$k") * 10)) -lt $(($(size "$C/out/nodict") * 6)) ]; then ok
    else bad "copy$k: $(size "$C/gen/copy$k.d$k") bytes with the dictionary, $(size "$C/out/nodict") without"; fi
done
if [ $oracle = 1 ] && [ -s "$C/in/code" ]; then
    $E cut "$C/in/code" $M "$C/out/blk" || bad "cut code"
    $E enc 1 "$C/in/code" "$C/out/code.none" $M || bad "enc code"
    for k in 0 1 4 8; do
        rm -f "$C/out/cli3"
        for b in "$C"/out/blk.*; do
            if [ $k = 0 ]; then zstd -q -c -3 "$b" >> "$C/out/cli3"; else zstd -q -c -3 -D "$C/in/d$k" "$b" >> "$C/out/cli3"; fi
        done
        l1=$(size "$C/out/code.none")
        [ $k = 0 ] || l1=$(size "$C/in/code.d$k")
        echo "test_its_enc_dict: code, $([ $k = 0 ] && echo 'no dictionary' || echo "$k MiB dictionary"):" \
             "zstd -3 $(size "$C/out/cli3"), ours $l1"
        if [ $((l1 * 9)) -le $(($(size "$C/out/cli3") * 10)) ]; then ok; else bad "code d$k: ours $l1 > zstd -3 / 0.9"; fi
    done
    rm -f "$C"/out/blk.*
fi

# ---- 4. determinism ----
$E0 enc 1 "$C/gen/copy8" "$C/out/copy8.O0" $M "$C/gen/d8" 2 || bad "O0 enc"
if cmp -s "$C/out/copy8.O0" "$C/gen/copy8.d8"; then ok; else bad "-O0 and -O2 differ on copy8"; fi
TA="$(cd "$(dirname "$T")" && pwd)/$(basename "$T")"
(cd "$C/gen" && ls | grep -E '\.(d[148]|b[0-9]+)$' | sort | xargs "$TA" sha256) > "$C/hashes"
if [ "${ITS_GOLDEN_WRITE:-}" = 1 ]; then
    cp "$C/hashes" "$G"
    echo "test_its_enc_dict: wrote $G ($(wc -l < "$G") hashes)"
elif cmp -s "$C/hashes" "$G"; then
    ok
else
    bad "golden sha256 differ: diff $C/hashes $G"
fi

echo "test_its_enc_dict: $pass passed, $fail failed$([ $oracle = 0 ] && echo ' (oracle skipped)')"
[ $fail -eq 0 ]
