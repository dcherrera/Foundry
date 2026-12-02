#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Differential check of the IngotTS Zstandard decoder against the zstd CLI over the fuzz corpus
# (run tests/fuzz_its_zstd.sh first).  Each input minus its setup byte is decoded by both, with the
# corpus dictionary when setup bit 0 is set.  Fails if one decodes and the other does not, or both
# decode to different bytes.
#
# Usage: sh ingot/tests/diff_its_zstd.sh
set -u
cd "$(dirname "$0")/.." || exit 2
T=build/its_zstd_tool
F=build/fuzz
D=build/its_corpus/dict
W=build/diff
[ -d "$F/corpus" ] || { echo "diff_its_zstd: run tests/fuzz_its_zstd.sh first"; exit 2; }
command -v zstd >/dev/null || { echo "diff_its_zstd: zstd CLI not found"; exit 2; }
mkdir -p "$W"
same_ok=0
same_fail=0
bad=0
for f in "$F"/corpus/*; do
    tail -c +2 "$f" > "$W/in"
    mode=$(od -An -tu1 -N1 "$f" | tr -d ' ')
    dict=
    [ $((mode & 1)) -eq 1 ] && dict=$D
    $T d "$W/in" "$W/ours" $dict 2>/dev/null
    ours=$?
    zstd -d -q -c --memory=2048MB ${dict:+-D "$dict"} < "$W/in" > "$W/cli" 2>/dev/null
    cli=$?
    if [ $ours -eq 0 ] && [ $cli -eq 0 ]; then
        if cmp -s "$W/ours" "$W/cli"; then same_ok=$((same_ok + 1)); else bad=$((bad + 1)); echo "DIFF bytes: $f"; fi
    elif [ $ours -ne 0 ] && [ $cli -ne 0 ]; then
        same_fail=$((same_fail + 1))
    else
        bad=$((bad + 1))
        echo "DIFF outcome: $f (ours $ours, cli $cli)"
    fi
done
echo "diff_its_zstd: $same_ok both decode identically, $same_fail both reject, $bad differ"
[ $bad -eq 0 ]
