#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Build gpu_health and test one die. A fault-injection self-test runs first: it flips one bit
# from the host before every memory test's check (and before the watch's first poll), and every
# flip must be found at its word and bit. That proves the tests can fail on this machine. Then the
# full run with the options given.
#
#   tools/gpu_health/run_health.sh -d 0           # full run (memory, 5 min retention, compute, 60 s burn)
#   tools/gpu_health/run_health.sh -d 0 --quick   # no retention wait, 10 s burn
#
# Exit: the full run's (0 PASS, 1 FAIL, 2 could not run); 3 when the self-test fails.
set -eu
cd "$(dirname "$0")/../.."
make -j1 -f tools/gpu_health/gpu_health.mk gpu-health
bin=build/gpu_health/gpu_health

die=0
prev=
for a in "$@"; do
    [ "$prev" = "-d" ] && die=$a
    prev=$a
done

st=build/gpu_health/selftest
echo "== self-test (fault injection), die $die"
if ! "$bin" -d "$die" --inject --mib 256 --no-compute --retention 0.05 --out "$st" ||
   ! "$bin" -d "$die" --inject --mib 64 --no-compute --tests none --watch 8192 --watch-min 0.05 \
        --watch-interval 0.5 --out "$st"; then
    echo "gpu_health self-test FAILED: a memory test did not see an injected fault" >&2
    exit 3
fi
echo "== full run"
exec "$bin" "$@"
