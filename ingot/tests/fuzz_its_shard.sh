#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Fuzz the IngotTS v2 container for a fixed budget (libFuzzer + ASan + UBSan): sealed v1/v2 shards,
# the open-shard recovery walk and single blocks (tests/fuzz_its_shard.c).  Seeds: the golden shards,
# and the first 64 KB of a few level-0 frames from test_its_container.sh if it has run.
# Any crash leaves a crash-* file in ingot/build/fuzz2/ and makes this script fail.
#
# Usage: sh ingot/tests/fuzz_its_shard.sh [SECONDS_PER_JOB] [JOBS]    (default 600 s x 4 jobs)
set -u
cd "$(dirname "$0")/.." || exit 2
SECS=${1:-600}
JOBS=${2:-4}
F=build/fuzz2
make -s build/fuzz_its_shard || exit 2
mkdir -p "$F/corpus" "$F/seed"
cp tests/data/its_golden_v*.its "$F/seed/"
for z in build/its2_corpus/gen/tiny.l0 build/its2_corpus/gen/one.l0.fmt build/its2_corpus/gen/docs.65536.its; do
    [ -f "$z" ] && head -c 65536 "$z" > "$F/seed/$(basename "$z")"
done
echo "fuzz_its_shard: $(ls "$F/seed" | wc -l | tr -d ' ') seeds, $JOBS jobs x $SECS s"
(cd "$F" && ITS_FUZZ_DATA=../../tests/data ../fuzz_its_shard corpus seed -jobs="$JOBS" -workers="$JOBS" \
    -max_total_time="$SECS" -max_len=65536 -timeout=10 -rss_limit_mb=4096 > fuzz.log 2>&1)
crashes=$(ls "$F" | grep -cE '^(crash|leak|timeout|oom)-')
grep -h "DONE\|ERROR" "$F"/fuzz-*.log | tail -n "$((JOBS * 2))"
echo "fuzz_its_shard: $crashes crash/leak/timeout/oom files, corpus $(ls "$F/corpus" | wc -l | tr -d ' ') inputs"
[ "$crashes" -eq 0 ]
