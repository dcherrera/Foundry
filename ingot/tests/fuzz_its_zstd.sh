#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Fuzz the IngotTS Zstandard decoder for a fixed budget (libFuzzer + ASan + UBSan).
# Seeds: every round-trip corpus frame under 64 KB (run test_its_zstd.sh first), each with the
# setup bytes 0x00 (no dictionary), 0x01 (dictionary), 0x0a (4 KB buffer, 2^20 window).
# Any crash leaves a crash-* file in ingot/build/fuzz/ and makes this script fail.
#
# Usage: sh ingot/tests/fuzz_its_zstd.sh [SECONDS_PER_JOB] [JOBS]    (default 600 s x 4 jobs)
set -u
cd "$(dirname "$0")/.." || exit 2
SECS=${1:-600}
JOBS=${2:-4}
C=build/its_corpus
F=build/fuzz
[ -d "$C/z" ] || { echo "fuzz_its_zstd: run tests/test_its_zstd.sh first (seed frames)"; exit 2; }
make -s build/fuzz_its_zstd || exit 2
mkdir -p "$F/corpus" "$F/seed"
i=0
for z in $(find "$C" -name '*.zst' -size -64k); do
    i=$((i + 1))
    for m in 000 001 012; do
        { printf "\\$m"; cat "$z"; } > "$F/seed/s$i.$m"
    done
done
echo "fuzz_its_zstd: $i seed frames, $JOBS jobs x $SECS s"
(cd "$F" && ITS_FUZZ_DICT=../its_corpus/dict ../fuzz_its_zstd corpus seed -jobs="$JOBS" -workers="$JOBS" \
    -max_total_time="$SECS" -max_len=65536 -timeout=10 -rss_limit_mb=4096 > fuzz.log 2>&1)
crashes=$(ls "$F" | grep -cE '^(crash|leak|timeout|oom)-')
grep -h "DONE\|ERROR" "$F"/fuzz-*.log | tail -n "$((JOBS * 2))"
echo "fuzz_its_zstd: $crashes crash/leak/timeout/oom files, corpus $(ls "$F/corpus" | wc -l | tr -d ' ') inputs"
[ "$crashes" -eq 0 ]
