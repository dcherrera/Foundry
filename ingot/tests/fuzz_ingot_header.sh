#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Fuzz the .ingot header and directory parsers for a fixed budget (libFuzzer + ASan + UBSan,
# tests/fuzz_ingot_header.c). Any single allocation over 512 MiB counts as a crash, so a size taken
# from an unchecked field is caught. Seeds: the first 64 KB of the .ingot files `make test` leaves
# in build/test_data/. Any crash leaves a crash-* or oom-* file in ingot/build/fuzz_hdr/ and makes
# this script fail.
#
# Usage: sh ingot/tests/fuzz_ingot_header.sh [SECONDS_PER_JOB] [JOBS]    (default 600 s x 4 jobs)
set -u
cd "$(dirname "$0")/.." || exit 2
SECS=${1:-600}
JOBS=${2:-4}
F=build/fuzz_hdr
make -s build/fuzz_ingot_header || exit 2
mkdir -p "$F/corpus" "$F/seed"
for z in build/test_data/*.ingot; do
    [ -f "$z" ] && head -c 65536 "$z" > "$F/seed/$(basename "$z")"
done
[ -n "$(ls "$F/seed")" ] || { echo "fuzz_ingot_header: no seeds (run make test first)"; exit 2; }
echo "fuzz_ingot_header: $(ls "$F/seed" | wc -l | tr -d ' ') seeds, $JOBS jobs x $SECS s"
(cd "$F" && ../fuzz_ingot_header corpus seed -jobs="$JOBS" -workers="$JOBS" \
    -max_total_time="$SECS" -max_len=65536 -timeout=10 -malloc_limit_mb=512 -rss_limit_mb=2048 \
    > fuzz.log 2>&1)
crashes=$(ls "$F" | grep -cE '^(crash|leak|timeout|oom)-')
grep -h "DONE\|ERROR" "$F"/fuzz-*.log | tail -n "$((JOBS * 2))"
echo "fuzz_ingot_header: $crashes crash/leak/timeout/oom files, corpus $(ls "$F/corpus" | wc -l | tr -d ' ') inputs"
[ "$crashes" -eq 0 ]
