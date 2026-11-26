#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# test_run_guarded.sh — the guard must reach every process its command starts.
#
# A guarded wrapper script (bash round.sh -> a trainer) used to leave its children
# running: on a trip the guard kill -KILLed only its direct child, the grandchild was
# re-parented to launchd and kept eating memory unguarded, and "peak RSS" measured the
# 6 MiB wrapper instead of the 8 GB trainer. Each case below starts a grandchild under
# a wrapper and checks the guard reached it. No model is loaded, so the preflight
# minimums are zeroed; the kill caps and the timeout are the paths under test.
#
#   bash metal/tests/test_run_guarded.sh
#
# @status complete  @issues none  @todo none

cd "$(dirname "$0")/../.." || exit 2
G=metal/run_guarded.sh
D=build/test_run_guarded
rm -rf "$D" && mkdir -p "$D"
export GUARD_MIN_FREE_GB=0 GUARD_MIN_DISK_GB=0 GUARD_POLL_SEC=1
pass=0 fail=0

# gone <pid>: 0 once the process is gone (up to 3 s)
gone() {
    local i
    for i in 1 2 3 4 5 6; do kill -0 "$1" 2>/dev/null || return 0; sleep 0.5; done
    return 1
}
check() {   # check <name> <0 = pass> <detail>
    if [ "$2" = 0 ]; then echo "  $1  [PASS]  $3"; pass=$((pass + 1))
    else echo "  $1  [FAIL]  $3"; fail=$((fail + 1)); fi
}
reap() { [ -s "$1" ] && kill -KILL "$(cat "$1")" 2>/dev/null; }   # never leave a red run's orphan behind

# g1: a trip (wall-clock timeout, the same kill path as the RAM / swap caps) kills the grandchild
GUARD_TIMEOUT_SEC=2 $G bash -c "sleep 300 & echo \$! > $D/g1.pid; wait" > "$D/g1.log" 2>&1
rc=$?
gone "$(cat $D/g1.pid)"; r=$?
check g1_trip_kills_grandchild $(( rc == 137 && r == 0 ? 0 : 1 )) "guard rc $rc, grandchild $( [ $r = 0 ] && echo gone || echo ALIVE )"
reap $D/g1.pid

# g2: a TERM to the guard (an interrupted run) kills the grandchild too
$G bash -c "sleep 300 & echo \$! > $D/g2.pid; wait" > "$D/g2.log" 2>&1 &
gpid=$!
until [ -s $D/g2.pid ]; do sleep 0.2; done
kill -TERM $gpid; wait $gpid 2>/dev/null
gone "$(cat $D/g2.pid)"; r=$?
check g2_term_kills_grandchild $r "grandchild $( [ $r = 0 ] && echo gone || echo ALIVE )"
reap $D/g2.pid

# g3: peak RSS counts the grandchild (it holds ~200 MiB; the wrapper, kept alive by wait, holds a few)
$G bash -c "python3 -c 'import time; b = bytearray(200 << 20); b[::4096] = b\"x\" * len(b[::4096]); time.sleep(4)' & wait" \
    > "$D/g3.log" 2>&1
peak=$(sed -n 's/.*peak RSS \([0-9]*\) MiB.*/\1/p' "$D/g3.log" | tail -1)
check g3_peak_rss_counts_grandchild $(( ${peak:-0} >= 150 ? 0 : 1 )) "peak ${peak:-?} MiB (need >= 150)"

echo "  $((pass + fail)) total   $pass passed   $fail failed"
[ $fail = 0 ]
