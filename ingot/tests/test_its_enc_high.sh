#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# IngotTS level 2 (high) against the zstd CLI (a test oracle only):
# 1. R1 round trip: generated inputs and repository text and code, one level-2 frame per 1 MiB block
#    (also 128 KiB and 4 MiB for some), with no dictionary, a raw 1 MiB dictionary and a formatted
#    one; the frames decode byte-identical in ours and in the CLI.
# 2. R2 ratio floor: on text, code and documents, and on code with a 4 MiB code dictionary, our
#    level-2 bytes are at most 1/0.97 of `zstd -19` on the same 1 MiB blocks (each its own frame,
#    same dictionary); every ratio is printed.
# 3. R9: peak RSS of one thread encoding 4 MiB blocks at level 2 with an 8 MiB raw dictionary stays
#    under the D1 caps (context 8 x 4 MiB + 16 MiB, index 5 x 8 MiB + 4 MiB) plus the tool's buffers.
# 4. R8: sha256 of the generated frames equals tests/data/its_enc_high_golden.sha256, and the -O0
#    tool writes the -O2 bytes.
#
# Usage (from the repo root or ingot/):  sh ingot/tests/test_its_enc_high.sh
#   ITS_GOLDEN_WRITE=1  rewrite the golden list instead of comparing (only for a writer_version bump)
set -u
cd "$(dirname "$0")/.." || exit 2
E=${ITS_ENC_TOOL:-build/its_enc_tool}
E0=${ITS_ENC_TOOL_O0:-build/its_enc_tool_O0}
Z=${ITS_ZSTD_TOOL:-build/its_zstd_tool}
T=${ITS_V2_TOOL:-build/its_v2_tool}
C=${ITS_HIGH_CORPUS:-build/its_high_corpus}
G=tests/data/its_enc_high_golden.sha256
FD=tests/data/its_golden_zstd.dict
TOP=$(git rev-parse --show-toplevel 2>/dev/null) || TOP=""
M=1048576
pass=0
fail=0
oracle=1

[ -x "$E" ] && [ -x "$E0" ] && [ -x "$Z" ] && [ -x "$T" ] ||
    { echo "test_its_enc_high: build first (make -C ingot its its2 build/its_enc_tool build/its_enc_tool_O0)"; exit 2; }
command -v zstd >/dev/null || { oracle=0; echo "test_its_enc_high: SKIP: zstd CLI not found, oracle half NOT run"; }
rm -rf "$C"
mkdir -p "$C/in" "$C/gen" "$C/out"

ok() { pass=$((pass + 1)); }
bad() { fail=$((fail + 1)); echo "FAIL: $*"; }
size() { wc -c < "$1" | tr -d ' '; }

decode2() {   # FRAMES ORIGINAL [DICT]
    if $Z d "$1" "$C/out/ours" ${3:-} 2>/dev/null && cmp -s "$C/out/ours" "$2"; then ok; else bad "ours: $1"; fi
    [ $oracle = 1 ] || return 0
    dflag=""
    [ -n "${3:-}" ] && dflag="-D $3"
    if zstd -q -d -f $dflag "$1" -o "$C/out/cli" 2>/dev/null && cmp -s "$C/out/cli" "$2"; then ok; else bad "cli: $1"; fi
}

# ---- inputs: generated (golden-hashed) and repository (round trip, ratio) ----
$Z gen random $M 1 "$C/gen/random"
$Z gen zeros $M 2 "$C/gen/zeros"
$Z gen ints $((2 * M)) 3 "$C/gen/ints"
$Z gen runs $((2 * M)) 4 "$C/gen/runs"
$Z gen tokens $((2 * M)) 5 "$C/gen/tokens"
$T gen-docs $((4 * M)) 7 0 "$C/gen/docs"
: > "$C/gen/empty"
printf 'x' > "$C/gen/one"
printf 'hello hello hello hello\n' > "$C/gen/tiny"
$T gen-docs $M 8 256 "$C/in/dict1m"
$Z gen random $((8 * M)) 9 "$C/in/d8"
$E dictblock "$C/in/d8" $((8 * M)) 10 "$C/in/copy8"
sources() {
    if [ -n "$TOP" ]; then git -C "$TOP" ls-files -z -- "$@" | (cd "$TOP" && xargs -0 cat 2>/dev/null)
    else for p in "$@"; do find .. -name "$p" -type f; done | sort | tr '\n' '\0' | xargs -0 cat 2>/dev/null; fi
}
sources '*.md' | head -c 2000000 > "$C/in/text"
sources '*.c' '*.h' > "$C/in/all"
head -c $((4 * M)) "$C/in/all" > "$C/in/cdict"
tail -c +$((4 * M + 1)) "$C/in/all" | head -c $((2 * M)) > "$C/in/code"

# ---- 1. round trip, ours and the CLI ----
for f in "$C"/gen/random "$C"/gen/zeros "$C"/gen/ints "$C"/gen/runs "$C"/gen/tokens "$C"/gen/docs \
         "$C"/gen/empty "$C"/gen/one "$C"/gen/tiny "$C"/in/text "$C"/in/code; do
    for spec in "1048576 none" "1048576 raw" "1048576 fmt" "131072 none" "4194304 none"; do
        set -- $spec
        case "$f.$1" in *in/*.131072|*in/*.4194304) continue ;; esac
        o=$f.l2.$1.$2
        case $2 in
        none) $E enc 2 "$f" "$o" "$1" || { bad "enc $o"; continue; }; decode2 "$o" "$f" ;;
        raw)  $E enc 2 "$f" "$o" "$1" "$C/in/dict1m" 2 || { bad "enc $o"; continue; }; decode2 "$o" "$f" "$C/in/dict1m" ;;
        fmt)  $E enc 2 "$f" "$o" "$1" "$FD" 1 || { bad "enc $o"; continue; }; decode2 "$o" "$f" "$FD" ;;
        esac
    done
done
$E enc 2 "$C/in/code" "$C/in/code.l2.cdict" $M "$C/in/cdict" 2 || bad "enc code with its dictionary"
decode2 "$C/in/code.l2.cdict" "$C/in/code" "$C/in/cdict"

# ---- 2. ratio against zstd -19, same 1 MiB blocks and dictionary ----
if [ $oracle = 1 ]; then
    for spec in "text" "code" "docs" "code cdict"; do
        set -- $spec
        f=$C/in/$1
        [ "$1" = docs ] && f=$C/gen/docs
        rm -f "$C/out/cli19"
        $E cut "$f" $M "$C/out/blk" || { bad "cut $f"; continue; }
        for b in "$C"/out/blk.*; do
            if [ $# = 2 ]; then zstd -q -c -19 --single-thread -D "$C/in/$2" "$b" >> "$C/out/cli19"
            else zstd -q -c -19 --single-thread "$b" >> "$C/out/cli19"; fi
        done
        rm -f "$C"/out/blk.*
        raw=$(size "$f"); cli=$(size "$C/out/cli19")
        l2=$(size "$f.l2.1048576.none")
        [ $# = 2 ] && l2=$(size "$C/in/code.l2.cdict")
        echo "test_its_enc_high: $1${2:+ + dictionary}: raw $raw, zstd -19 $cli, ours $l2" \
             "(ratio $(awk -v r="$raw" -v a="$l2" -v b="$cli" 'BEGIN { printf "%.3f vs %.3f", r / a, r / b }'))"
        if [ $((l2 * 97)) -le $((cli * 100)) ]; then ok; else bad "$1: ours $l2 > zstd -19 $cli / 0.97"; fi
    done
fi

# ---- 3. memory: 4 MiB blocks, 8 MiB dictionary ----
rss=$($E bench 2 "$C/in/copy8" $((4 * M)) 1 "$C/in/d8" 2 | sed -n 's/.*peak RSS \([0-9]*\) KiB.*/\1/p')
# context 48 MiB + index and content 44 MiB + the tool's input (8 MiB), frames (8 MiB) and file buffers
cap=$(((48 + 44 + 8 + 8 + 8) * 1024))
echo "test_its_enc_high: peak RSS ${rss:-?} KiB (cap $cap KiB)"
if [ -n "$rss" ] && [ "$rss" -le $cap ]; then ok; else bad "peak RSS ${rss:-?} KiB over $cap KiB"; fi

# ---- 4. determinism: golden sha256, and -O0 equals -O2 ----
for f in docs tokens; do
    $E0 enc 2 "$C/gen/$f" "$C/out/$f.O0" $M || bad "O0 enc $f"
    if cmp -s "$C/out/$f.O0" "$C/gen/$f.l2.1048576.none"; then ok; else bad "-O0 and -O2 differ on $f"; fi
done
TA="$(cd "$(dirname "$T")" && pwd)/$(basename "$T")"
(cd "$C/gen" && ls | grep '\.l2\.' | sort | xargs "$TA" sha256) > "$C/hashes"
if [ "${ITS_GOLDEN_WRITE:-}" = 1 ]; then
    cp "$C/hashes" "$G"
    echo "test_its_enc_high: wrote $G ($(wc -l < "$G" | tr -d ' ') hashes)"
elif cmp -s "$C/hashes" "$G"; then
    ok
else
    bad "golden sha256 differ: diff $C/hashes $G"
fi

echo "test_its_enc_high: $pass passed, $fail failed$([ $oracle = 0 ] && echo ' (oracle skipped)')"
[ $fail -eq 0 ]
