#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# IngotTS v2 level 0 against two decoders, ours and the zstd CLI (the CLI is a test oracle only):
# every level-0 frame and the frames of every level-0 shard must decode byte-identical in both,
# with no dictionary, raw-content dictionaries of 1, 4 and 8 MiB, and a formatted dictionary.
# Inputs: generated data (random, zeros, ints, runs, 3-byte tokens, documents), repository text and
# code, empty / 1-byte / tiny inputs, a 16 MiB block (the maximum) and 16 MiB + 1 (refused).
# Determinism: the sha256 of every frame and shard made from generated inputs must equal
# tests/data/its_v2_golden.sha256 (same bytes on every machine and compiler).  Planted bad frames
# (wrong checksum, wrong content size) must fail both decoders, or the harness itself is broken.
#
# Usage (from the repo root or ingot/):  sh ingot/tests/test_its_container.sh
#   ITS_GOLDEN_WRITE=1  rewrite the golden sha256 list instead of comparing (a deliberate format change)
set -u
cd "$(dirname "$0")/.." || exit 2
T=${ITS_V2_TOOL:-build/its_v2_tool}
Z=${ITS_ZSTD_TOOL:-build/its_zstd_tool}
C=${ITS2_CORPUS:-build/its2_corpus}
G=tests/data/its_v2_golden.sha256
TOP=$(git rev-parse --show-toplevel 2>/dev/null) || TOP=""   # a staged copy without .git uses find
pass=0
fail=0
oracle=1

[ -x "$T" ] && [ -x "$Z" ] || { echo "test_its_container: build first (make -C ingot its its2)"; exit 2; }
command -v zstd >/dev/null || { oracle=0; echo "test_its_container: SKIP: zstd CLI not found, oracle half NOT run"; }
rm -rf "$C"
mkdir -p "$C/in" "$C/gen" "$C/out"

ok() { pass=$((pass + 1)); }
bad() { fail=$((fail + 1)); echo "FAIL: $*"; }

# decode FRAMES ORIG [DICT]: our decoder, then the CLI; both must give ORIG
decode2() {
    if $Z d "$1" "$C/out/ours" ${3:-} 2>/dev/null && cmp -s "$C/out/ours" "$2"; then ok; else bad "ours: $1"; fi
    [ $oracle = 1 ] || return 0
    dflag=""
    [ -n "${3:-}" ] && dflag="-D $3"
    if zstd -q -d -f $dflag "$1" -o "$C/out/cli" 2>/dev/null && cmp -s "$C/out/cli" "$2"; then ok; else bad "cli: $1"; fi
}

# ---- inputs: generated (golden-hashed) and repository (round trip only) ----
$Z gen random 1048576 1 "$C/gen/random"
$Z gen zeros 1048576 2 "$C/gen/zeros"
$Z gen ints 4194304 3 "$C/gen/ints"
$Z gen runs 2097152 4 "$C/gen/runs"
$Z gen tokens 1048576 5 "$C/gen/tokens"
$Z gen random 16777216 6 "$C/gen/max"
$T gen-docs 3000000 7 0 "$C/gen/docs"
: > "$C/gen/empty"
printf 'x' > "$C/gen/one"
printf 'hello\n' > "$C/gen/tiny"
$T gen-docs 1048576 8 256 "$C/gen/dict1m"
$T gen-docs 4194304 9 256 "$C/gen/dict4m"
$T gen-docs 8388608 10 256 "$C/gen/dict8m"
# repository text and code (not golden-hashed: they change with every commit)
sources() {
    if [ -n "$TOP" ]; then git -C "$TOP" ls-files -z -- "$@" | (cd "$TOP" && xargs -0 cat 2>/dev/null)
    else for p in "$@"; do find .. -name "$p" -type f; done | sort | tr '\n' '\0' | xargs -0 cat 2>/dev/null; fi
}
sources '*.md' | head -c 8000000 > "$C/in/text"
sources '*.c' '*.h' | head -c 8000000 > "$C/in/code"
FD=tests/data/its_golden_zstd.dict

# ---- level-0 frames: no dictionary, raw 1/4/8 MiB, formatted ----
for f in "$C"/gen/random "$C"/gen/zeros "$C"/gen/ints "$C"/gen/runs "$C"/gen/tokens "$C"/gen/max \
         "$C"/gen/docs "$C"/gen/empty "$C"/gen/one "$C"/gen/tiny "$C"/in/text "$C"/in/code; do
    if $T enc0 "$f" "$f.l0"; then decode2 "$f.l0" "$f"; else bad "enc0 $f"; fi
    for d in dict1m dict4m dict8m; do
        case "$f" in *max|*ints|*text|*code) continue ;; esac   # keep the run short; raw dicts are inert at level 0
        if $T enc0 "$f" "$f.l0.$d" "$C/gen/$d" 2; then decode2 "$f.l0.$d" "$f" "$C/gen/$d"; else bad "enc0 $f $d"; fi
    done
    if $T enc0 "$f" "$f.l0.fmt" "$FD" 1; then decode2 "$f.l0.fmt" "$f" "$FD"; else bad "enc0 $f formatted"; fi
done
head -c 16777217 /dev/zero > "$C/in/over"
if $T enc0 "$C/in/over" "$C/in/over.l0" 2>/dev/null; then bad "16 MiB + 1 accepted"; else ok; fi

# ---- level-0 shards: the frames back to back decode to the input; unpack agrees ----
for spec in "docs 65536 0" "docs 1048576 0" "random 1048576 256" "tokens 131072 256" "max 16777216 256"; do
    set -- $spec
    f=$C/gen/$1
    s=$f.$2.its
    if $T pack0 "$f" "$s" "$2" "$3" && $T frames "$s" "$s.frames" && $T unpack "$s" "$C/out/unpacked"; then
        if cmp -s "$C/out/unpacked" "$f"; then ok; else bad "unpack $s"; fi
        decode2 "$s.frames" "$f"
    else
        bad "pack0 $s"
    fi
done
s=$C/gen/docs.raw4m.its
if $T pack0 "$C/gen/docs" "$s" 262144 0 "$C/gen/dict4m" 2 && $T frames "$s" "$s.frames" &&
   $T unpack "$s" "$C/out/unpacked" "$C/gen/dict4m" 2 && cmp -s "$C/out/unpacked" "$C/gen/docs"; then
    decode2 "$s.frames" "$C/gen/docs" "$C/gen/dict4m"
else
    bad "pack0 $s"
fi

# ---- planted bad frames must fail both decoders ----
cp "$C/gen/tiny.l0" "$C/out/plant1"
printf '\001' | dd of="$C/out/plant1" bs=1 seek=$(( $(wc -c < "$C/out/plant1") - 1 )) conv=notrunc 2>/dev/null
cp "$C/gen/tiny.l0" "$C/out/plant2"
printf '\007' | dd of="$C/out/plant2" bs=1 seek=5 conv=notrunc 2>/dev/null   # content size 6 -> 7
for p in plant1 plant2; do
    if $Z d "$C/out/$p" "$C/out/x" 2>/dev/null; then bad "our decoder accepted $p"; else ok; fi
    if [ $oracle = 1 ]; then
        if zstd -q -d -f "$C/out/$p" -o "$C/out/x" 2>/dev/null; then bad "CLI accepted $p"; else ok; fi
    fi
done

# ---- determinism: golden sha256 of everything made from generated inputs ----
TA="$(cd "$(dirname "$T")" && pwd)/$(basename "$T")"
(cd "$C/gen" && ls | grep -E '\.(l0|l0\..*|its)$' | sort | xargs "$TA" sha256) > "$C/hashes"
if [ "${ITS_GOLDEN_WRITE:-}" = 1 ]; then
    cp "$C/hashes" "$G"
    echo "test_its_container: wrote $G ($(wc -l < "$G") hashes)"
elif cmp -s "$C/hashes" "$G"; then
    ok
else
    bad "golden sha256 differ from $G:"
    diff "$G" "$C/hashes" | head -10
fi

echo "test_its_container.sh: $pass passed, $fail failed$( [ $oracle = 1 ] || echo ' (zstd CLI oracle SKIPPED)')"
[ $fail -eq 0 ]
