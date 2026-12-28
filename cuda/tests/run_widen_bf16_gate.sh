#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_widen_bf16_gate.sh — the fc_widen_bf16 kernel (elementwise) on a box with nvcc 11.4, ONE die
# (CUDA_VISIBLE_DEVICES from the caller):
# 1. run_ptx_block_check.sh rebuilds the elementwise block (twice, tmpxft ids masked), splices it into
#    the header (every other block unchanged), ptxas, and test-cuda under the committed header and the
#    rebuilt one;
# 2. test-widen-bf16 FAILS under the committed header (no fc_widen_bf16 in it: the red) and PASSES
#    under the rebuilt one.
#   bash cuda/tests/run_widen_bf16_gate.sh <out dir>
# Writes <out>/DONE or <out>/FAILED, <out>/summary.txt and <out>/fc_cuda_ptx.h (the header to commit).
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
cd "$FOUNDRY" || exit 1
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
fail() { cp "$OUT/committed.h" cuda/fc_cuda_ptx.h 2>/dev/null; note "FAILED: $1"; echo "$1" > "$OUT/FAILED"; exit 1; }
cp cuda/fc_cuda_ptx.h "$OUT/committed.h"

bash cuda/tests/run_ptx_block_check.sh "$OUT/check" elementwise test-cuda > "$OUT/check.txt" 2>&1
cat "$OUT/check/summary.txt" >> "$OUT/summary.txt"
[ -e "$OUT/check/DONE" ] || fail "the elementwise block check"
grep -q '^stale=1' "$OUT/check/summary.txt" || fail "the rebuilt elementwise block has no new kernel"

make -B USE_CUDA=1 CC=gcc test-widen-bf16 > "$OUT/widen.committed.txt" 2>&1
rc=$?
note "committed header: test-widen-bf16 rc=$rc (must fail): $(grep -E 'total' "$OUT/widen.committed.txt" | tail -1 | tr -s ' ')"
[ "$rc" != 0 ] || fail "test-widen-bf16 passed without the kernel"

cp "$OUT/check/fc_cuda_ptx.rebuilt.h" cuda/fc_cuda_ptx.h
make -B USE_CUDA=1 CC=gcc test-widen-bf16 > "$OUT/widen.rebuilt.txt" 2>&1
rc=$?
grep -E '65536 patterns|widen [0-9]' "$OUT/widen.rebuilt.txt" >> "$OUT/summary.txt"
note "rebuilt header: test-widen-bf16 rc=$rc: $(grep -E 'total' "$OUT/widen.rebuilt.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || fail "test-widen-bf16 under the rebuilt header"
cp "$OUT/check/fc_cuda_ptx.rebuilt.h" "$OUT/fc_cuda_ptx.h"
cp "$OUT/committed.h" cuda/fc_cuda_ptx.h
note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo DONE > "$OUT/DONE"
