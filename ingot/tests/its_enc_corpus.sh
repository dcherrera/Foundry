#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Level-1 check on any corpus files (R1 + R2 numbers on private data, run on a box): each FILE is cut
# into BLOCK-byte blocks, one level-1 frame per block; the frames must decode byte-identical in ours
# and in the zstd CLI; prints one line per file: bytes, ours vs `zstd -3` on the same blocks (each its
# own frame, checksum on), our encode MB/s (one thread, best of 3) and the sha256 of our frames
# (equal on every machine).  Exit 1 on any mismatch.
#
# Usage: sh ingot/tests/its_enc_corpus.sh BLOCK WORKDIR FILE...   (build first: make -C ingot its its2
#        build/its_enc_tool)
set -u
cd "$(dirname "$0")/.." || exit 2
E=build/its_enc_tool
Z=build/its_zstd_tool
T=build/its_v2_tool
[ $# -ge 3 ] || { echo "usage: its_enc_corpus.sh BLOCK WORKDIR FILE..."; exit 2; }
[ -x "$E" ] && [ -x "$Z" ] && [ -x "$T" ] || { echo "its_enc_corpus: build first"; exit 2; }
command -v zstd >/dev/null || { echo "its_enc_corpus: zstd CLI not found"; exit 2; }
B=$1
W=$2
shift 2
mkdir -p "$W"
fail=0
for f in "$@"; do
    n=$(basename "$f")
    $E enc 1 "$f" "$W/$n.l1" "$B" || { echo "FAIL: enc $f"; fail=1; continue; }
    $Z d "$W/$n.l1" "$W/out" && cmp -s "$W/out" "$f" || { echo "FAIL: ours $f"; fail=1; }
    zstd -q -d -f "$W/$n.l1" -o "$W/out" && cmp -s "$W/out" "$f" || { echo "FAIL: cli $f"; fail=1; }
    rm -f "$W/cli3" "$W"/blk.*
    $E cut "$f" "$B" "$W/blk"
    for b in "$W"/blk.*; do zstd -q -c -3 "$b" >> "$W/cli3"; done
    rm -f "$W"/blk.* "$W/out"
    raw=$(wc -c < "$f" | tr -d ' '); cli3=$(wc -c < "$W/cli3" | tr -d ' '); l1=$(wc -c < "$W/$n.l1" | tr -d ' ')
    speed=$($E bench 1 "$f" "$B" 3 | sed -E 's/.*, ([0-9.]+) MB\/s.*/\1/')
    sha=$($T sha256 "$W/$n.l1" | cut -c1-16)
    echo "$n: $raw B, ours $l1 (ratio $(awk -v r="$raw" -v a="$l1" 'BEGIN { printf "%.3f", r / a }')), zstd -3 $cli3" \
         "(ratio $(awk -v r="$raw" -v a="$cli3" 'BEGIN { printf "%.3f", r / a }')), ours/zstd-3 bytes" \
         "$(awk -v a="$l1" -v b="$cli3" 'BEGIN { printf "%.3f", a / b }'), $speed MB/s, sha256 $sha"
done
exit $fail
