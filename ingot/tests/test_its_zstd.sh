#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# IngotTS Zstandard decoder: byte-identical round trip against the zstd CLI.
# The zstd CLI writes the frames (it is the encoder at import time); our decoder reads them.
# Corpus (built under ingot/build/its_corpus/): text, code, a binary, random, zeros, small-delta
# ints, runs, tokens (blocks of > 32512 sequences), empty, tiny; levels 1/3/19/22 and --fast; no checksum; no content size (stdin);
# long mode (27 and 31) on a large file with matches 48 MB apart; multi-threaded frames;
# concatenated and skippable frames; trained dictionaries (with and without dictID in the frame)
# and a raw-content dictionary.
#
# Usage (from the repo root or ingot/):  sh ingot/tests/test_its_zstd.sh
#   ITS_HUGE_MB=48  half-size of the long-mode file in MB (default 48; the file is ~2x this + text)
set -u
cd "$(dirname "$0")/.." || exit 2
T=build/its_zstd_tool
C=build/its_corpus
HUGE_MB=${ITS_HUGE_MB:-48}
TOP=$(git rev-parse --show-toplevel) || exit 2
pass=0
fail=0

command -v zstd >/dev/null || { echo "test_its_zstd: FAIL: zstd CLI not found (it writes the test frames)"; exit 1; }
[ -x "$T" ] || { echo "test_its_zstd: build $T first (make -C ingot its)"; exit 2; }
rm -rf "$C"
mkdir -p "$C/in" "$C/z" "$C/out" "$C/samples"

# check NAME ZST [DICT]: decode with our decoder and compare with in/NAME's original
check() {
    orig=$1; z=$2; dict=${3:-}
    if $T d "$z" "$C/out/cur" $dict 2>"$C/out/err" && cmp -s "$C/out/cur" "$orig"; then
        pass=$((pass + 1))
    else
        fail=$((fail + 1))
        echo "FAIL: $z ($(cat "$C/out/err"))"
    fi
}

# ---- inputs ----
git -C "$TOP" ls-files -z -- '*.md' | (cd "$TOP" && xargs -0 cat) > "$C/in/text"
git -C "$TOP" ls-files -z -- '*.c' '*.h' | (cd "$TOP" && xargs -0 cat) | head -c 33554432 > "$C/in/code"
cp "$T" "$C/in/binary"
$T gen random 1048576 1 "$C/in/random"
$T gen zeros 1048576 2 "$C/in/zeros"
$T gen ints 4194304 3 "$C/in/ints"
$T gen runs 2097152 4 "$C/in/runs"
$T gen tokens 1048576 5 "$C/in/tokens"
: > "$C/in/empty"
printf 'x' > "$C/in/one"
printf 'hello\n' > "$C/in/tiny"
printf 'abcabca' > "$C/in/tiny7"
for f in text code binary random zeros ints runs tokens empty one tiny tiny7; do
    [ -s "$C/in/$f" ] || [ "$f" = empty ] || { echo "test_its_zstd: FAIL: input $f is empty"; exit 1; }
done

# ---- levels, checksum off, content size unknown, long mode ----
for f in text code binary random zeros ints runs tokens empty one tiny tiny7; do
    for l in 1 3 19 22; do
        zstd -q -f --ultra -$l "$C/in/$f" -o "$C/z/$f.$l.zst" && check "$C/in/$f" "$C/z/$f.$l.zst"
    done
    zstd -q -f --fast=5 "$C/in/$f" -o "$C/z/$f.fast.zst" && check "$C/in/$f" "$C/z/$f.fast.zst"
    zstd -q -f -3 --no-check "$C/in/$f" -o "$C/z/$f.nocheck.zst" && check "$C/in/$f" "$C/z/$f.nocheck.zst"
    zstd -q -c -7 < "$C/in/$f" > "$C/z/$f.stdin.zst" && check "$C/in/$f" "$C/z/$f.stdin.zst"
done
for f in text code; do
    zstd -q -f -19 --long=27 "$C/in/$f" -o "$C/z/$f.long.zst" && check "$C/in/$f" "$C/z/$f.long.zst"
done

# ---- huge: random | text | the same random again (matches HUGE_MB apart: long mode only) ----
$T gen random $((HUGE_MB * 1048576)) 9 "$C/in/rnd_half"
cat "$C/in/rnd_half" "$C/in/code" "$C/in/rnd_half" "$C/in/text" > "$C/in/huge"
rm -f "$C/in/rnd_half"
zstd -q -f -1 "$C/in/huge" -o "$C/z/huge.1.zst" && check "$C/in/huge" "$C/z/huge.1.zst"
zstd -q -f -3 -T4 "$C/in/huge" -o "$C/z/huge.3mt.zst" && check "$C/in/huge" "$C/z/huge.3mt.zst"
zstd -q -f -19 -T4 --long=27 "$C/in/huge" -o "$C/z/huge.19long.zst" && check "$C/in/huge" "$C/z/huge.19long.zst"
zstd -q -f -3 --long=31 "$C/in/huge" -o "$C/z/huge.long31.zst" && check "$C/in/huge" "$C/z/huge.long31.zst"
zstd -q -f --ultra -22 --long=31 "$C/in/code" -o "$C/z/code.22long31.zst" && check "$C/in/code" "$C/z/code.22long31.zst"

# ---- small frames for test_its_zstd's must-fail sweeps ----
head -c 65536 "$C/in/text" > "$C/in/sw_text"
head -c 262144 "$C/in/ints" > "$C/in/sw_ints"
head -c 131072 "$C/in/runs" > "$C/in/sw_runs"
head -c 65536 "$C/in/random" > "$C/in/sw_random"
for f in sw_text:19 sw_ints:19 sw_runs:3 sw_random:1; do
    zstd -q -f -${f#*:} "$C/in/${f%:*}" -o "$C/z/${f%:*}.zst" && check "$C/in/${f%:*}" "$C/z/${f%:*}.zst"
done

# ---- concatenated and skippable frames ----
cat "$C/in/text" "$C/in/tiny" > "$C/in/cat"
cat "$C/z/text.3.zst" "$C/z/tiny.19.zst" > "$C/z/cat.zst" && check "$C/in/cat" "$C/z/cat.zst"
{ printf '\120\052\115\030\005\000\000\000skip!'; cat "$C/z/text.1.zst"; printf '\137\052\115\030\000\000\000\000'; } > "$C/z/skip.zst"
check "$C/in/text" "$C/z/skip.zst"

# ---- dictionaries: one sample per source file ----
n=0
for src in $(git -C "$TOP" ls-files -- '*.c' '*.h' | head -400); do
    n=$((n + 1))
    cp "$TOP/$src" "$C/samples/s$n"
done
zstd -q -f --train "$C"/samples/s* -o "$C/dict" || { echo "test_its_zstd: FAIL: dictionary training"; exit 1; }
head -c 65536 "$C/in/code" > "$C/rawdict"
i=0
for s in "$C"/samples/s*; do
    i=$((i + 1))
    [ $i -gt 60 ] && break
    for l in 1 3 19 22; do
        zstd -q -f --ultra -$l -D "$C/dict" "$s" -o "$s.d$l.zst" && check "$s" "$s.d$l.zst" "$C/dict"
    done
    zstd -q -f -3 --no-dictID -D "$C/dict" "$s" -o "$s.dnoid.zst" && check "$s" "$s.dnoid.zst" "$C/dict"
    zstd -q -f -19 -D "$C/rawdict" "$s" -o "$s.raw.zst" && check "$s" "$s.raw.zst" "$C/rawdict"
done
cat "$C"/samples/s1 "$C"/samples/s2 "$C"/samples/s3 > "$C/in/samples123"
zstd -q -f -19 -D "$C/dict" "$C/in/samples123" -o "$C/z/samples123.d.zst" && check "$C/in/samples123" "$C/z/samples123.d.zst" "$C/dict"

echo "test_its_zstd: $pass passed, $fail failed"
[ $fail -eq 0 ]
