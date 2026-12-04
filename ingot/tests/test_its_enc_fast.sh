#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# IngotTS level 1 (fast) against the zstd CLI (a test oracle only):
# 1. R1 round trip: every input cut into 1 MiB blocks (also 128 KiB and 4 MiB for some), one level-1
#    frame per block, with no dictionary, a raw 1 MiB dictionary and a formatted one; the frames
#    decode byte-identical in ours and in the CLI.
# 2. Ratio floor: on text, code and documents, our level-1 bytes are at most 1/0.9 of `zstd -3`
#    on the same 1 MiB blocks (each its own frame, checksum on); every ratio is printed.
# 3. R8: the sha256 of every frame file from generated inputs equals tests/data/its_enc_fast_golden.sha256,
#    and an -O0 build of the tool writes the same bytes as the -O2 one.
#
# Usage (from the repo root or ingot/):  sh ingot/tests/test_its_enc_fast.sh
#   ITS_GOLDEN_WRITE=1  rewrite the golden list instead of comparing (only for a writer_version bump)
set -u
cd "$(dirname "$0")/.." || exit 2
E=${ITS_ENC_TOOL:-build/its_enc_tool}
E0=${ITS_ENC_TOOL_O0:-build/its_enc_tool_O0}
Z=${ITS_ZSTD_TOOL:-build/its_zstd_tool}
T=${ITS_V2_TOOL:-build/its_v2_tool}
C=${ITS_FAST_CORPUS:-build/its_fast_corpus}
G=tests/data/its_enc_fast_golden.sha256
FD=tests/data/its_golden_zstd.dict
TOP=$(git rev-parse --show-toplevel 2>/dev/null) || TOP=""
pass=0
fail=0
oracle=1

[ -x "$E" ] && [ -x "$E0" ] && [ -x "$Z" ] && [ -x "$T" ] ||
    { echo "test_its_enc_fast: build first (make -C ingot its its2 build/its_enc_tool build/its_enc_tool_O0)"; exit 2; }
command -v zstd >/dev/null || { oracle=0; echo "test_its_enc_fast: SKIP: zstd CLI not found, oracle half NOT run"; }
rm -rf "$C"
mkdir -p "$C/in" "$C/gen" "$C/out"

ok() { pass=$((pass + 1)); }
bad() { fail=$((fail + 1)); echo "FAIL: $*"; }

decode2() {
    if $Z d "$1" "$C/out/ours" ${3:-} 2>/dev/null && cmp -s "$C/out/ours" "$2"; then ok; else bad "ours: $1"; fi
    [ $oracle = 1 ] || return 0
    dflag=""
    [ -n "${3:-}" ] && dflag="-D $3"
    if zstd -q -d -f $dflag "$1" -o "$C/out/cli" 2>/dev/null && cmp -s "$C/out/cli" "$2"; then ok; else bad "cli: $1"; fi
}

# ---- inputs: generated (golden-hashed) and repository (round trip and ratio only) ----
$Z gen random 1048576 1 "$C/gen/random"
$Z gen zeros 1048576 2 "$C/gen/zeros"
$Z gen ints 2097152 3 "$C/gen/ints"
$Z gen runs 2097152 4 "$C/gen/runs"
$Z gen tokens 2097152 5 "$C/gen/tokens"
$T gen-docs 4194304 7 0 "$C/gen/docs"
$T gen-docs 16777216 9 256 "$C/gen/max"
: > "$C/gen/empty"
printf 'x' > "$C/gen/one"
printf 'hello hello hello hello\n' > "$C/gen/tiny"
$T gen-docs 1048576 8 256 "$C/in/dict1m"
sources() {
    if [ -n "$TOP" ]; then git -C "$TOP" ls-files -z -- "$@" | (cd "$TOP" && xargs -0 cat 2>/dev/null)
    else for p in "$@"; do find .. -name "$p" -type f; done | sort | tr '\n' '\0' | xargs -0 cat 2>/dev/null; fi
}
sources '*.md' | head -c 8000000 > "$C/in/text"
sources '*.c' '*.h' | head -c 8000000 > "$C/in/code"

# ---- 1. round trip, ours and the CLI ----
for f in "$C"/gen/random "$C"/gen/zeros "$C"/gen/ints "$C"/gen/runs "$C"/gen/tokens "$C"/gen/docs \
         "$C"/gen/empty "$C"/gen/one "$C"/gen/tiny "$C"/in/text "$C"/in/code; do
    for spec in "1048576 none" "1048576 raw" "1048576 fmt" "131072 none" "4194304 none"; do
        set -- $spec
        case "$f.$1" in *in/*.131072|*in/*.4194304) continue ;; esac
        o=$f.l1.$1.$2
        case $2 in
        none) $E enc 1 "$f" "$o" "$1" || { bad "enc $o"; continue; }; decode2 "$o" "$f" ;;
        raw)  $E enc 1 "$f" "$o" "$1" "$C/in/dict1m" 2 || { bad "enc $o"; continue; }; decode2 "$o" "$f" "$C/in/dict1m" ;;
        fmt)  $E enc 1 "$f" "$o" "$1" "$FD" 1 || { bad "enc $o"; continue; }; decode2 "$o" "$f" "$FD" ;;
        esac
    done
done
if $E enc 1 "$C/gen/max" "$C/gen/max.l1.16m" 16777216; then decode2 "$C/gen/max.l1.16m" "$C/gen/max"; else bad "enc 16 MiB"; fi

# ---- 2. ratio against zstd -3, same 1 MiB blocks ----
if [ $oracle = 1 ]; then
    for f in "$C"/in/text "$C"/in/code "$C"/gen/docs; do
        rm -f "$C/out/cli3"
        $E cut "$f" 1048576 "$C/out/blk" || { bad "cut $f"; continue; }
        for b in "$C"/out/blk.*; do zstd -q -c -3 "$b" >> "$C/out/cli3"; done
        rm -f "$C"/out/blk.*
        raw=$(wc -c < "$f" | tr -d ' '); cli3=$(wc -c < "$C/out/cli3" | tr -d ' ')
        l1=$(wc -c < "$f.l1.1048576.none" | tr -d ' ')
        echo "test_its_enc_fast: $(basename "$f"): raw $raw, zstd -3 $cli3, ours $l1" \
             "(ratio $(awk -v r="$raw" -v a="$l1" -v b="$cli3" 'BEGIN { printf "%.3f vs %.3f", r / a, r / b }'))"
        if [ $((l1 * 9)) -le $((cli3 * 10)) ]; then ok; else bad "$(basename "$f"): ours $l1 > zstd -3 $cli3 / 0.9"; fi
    done
fi

# ---- 3. determinism: golden sha256, and -O0 equals -O2 ----
for f in docs tokens ints; do
    $E0 enc 1 "$C/gen/$f" "$C/out/$f.O0" 1048576 || bad "O0 enc $f"
    if cmp -s "$C/out/$f.O0" "$C/gen/$f.l1.1048576.none"; then ok; else bad "-O0 and -O2 differ on $f"; fi
done
TA="$(cd "$(dirname "$T")" && pwd)/$(basename "$T")"
(cd "$C/gen" && ls | grep '\.l1\.' | sort | xargs "$TA" sha256) > "$C/hashes"
if [ "${ITS_GOLDEN_WRITE:-}" = 1 ]; then
    cp "$C/hashes" "$G"
    echo "test_its_enc_fast: wrote $G ($(wc -l < "$G") hashes)"
elif cmp -s "$C/hashes" "$G"; then
    ok
else
    bad "golden sha256 differ: diff $C/hashes $G"
fi

echo "test_its_enc_fast: $pass passed, $fail failed$([ $oracle = 0 ] && echo ' (oracle skipped)')"
[ $fail -eq 0 ]
