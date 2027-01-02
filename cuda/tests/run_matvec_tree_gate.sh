#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2027 David (Corey) Herrera
#
# run_matvec_tree_gate.sh — the tree kernels of matvec_rows.cu (the block-per-row dense matvecs' bits, one warp a
# row) on a box with nvcc 11.4, ONE die (CUDA_VISIBLE_DEVICES from the caller):
# 1. builds matvec_rows.ptx twice (identical with nvcc's tmpxft ids masked), makes its MATVEC_ROWS block and
#    splices it into the committed header (every other block unchanged); ptxas -v on it;
# 2. test-matvec-tree FAILS under the committed header (no tree kernels) and with the block built with
#    -DFC_ROWS_RED=2 (the h = 16 halving step skipped), and PASSES with the real block;
# 3. test-matvec-rows and test-cuda pass under the new header.
#   bash cuda/tests/run_matvec_tree_gate.sh <out dir> [quick]
# Writes <out>/DONE or <out>/FAILED, <out>/summary.txt and <out>/fc_cuda_ptx.h (the header to commit). The
# committed header is restored at the end.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
ARG=${2:-}
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=${CUDA:-/usr/local/cuda-11.4}
ASM=$FOUNDRY/cuda/tests/ptx_header_assemble.sh
cd "$FOUNDRY" || exit 1
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cp cuda/fc_cuda_ptx.h "$OUT/committed.h"
fail() { cp "$OUT/committed.h" cuda/fc_cuda_ptx.h; note "FAILED: $1"; echo "$1" > "$OUT/FAILED"; exit 1; }
note "foundry $(git rev-parse --short HEAD 2>/dev/null), die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
mask() { sed -E 's/tmpxft_[0-9a-f]{8}_[0-9a-f]{8}/tmpxft_X/g'; }
# matvec_rows.ptx built with extra nvcc flags $2 -> its header block in $1.
block() {
    rm -f cuda_kernels/matvec_rows.ptx
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$2" matvec_rows.ptx > "$OUT/make_ptx.txt" 2>&1 ||
        { cat "$OUT/make_ptx.txt" >> "$OUT/summary.txt"; return 1; }
    { echo "#define FC_PTX_HAVE_MATVEC_ROWS 1"
      echo "static const char FC_PTX_MATVEC_ROWS[] ="
      sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$/\\n"/' cuda_kernels/matvec_rows.ptx
      echo '    ;'
      echo ''; } > "$1"
}
others=$(sed -n 's/^KERNELS = //p' cuda_kernels/Makefile | tr 'a-z' 'A-Z' | tr ' ' '\n' | grep -vx MATVEC_ROWS | tr '\n' ' ')
# header $1 with block $2 spliced in, every other block the committed one
splice() {
    bash "$ASM" "$OUT/committed.h" "$2" MATVEC_ROWS > "$1" || return 1
    cmp -s <(bash "$ASM" --blocks "$OUT/committed.h" "$others") <(bash "$ASM" --blocks "$1" "$others")
}
# test $1 (a make target) under header $2, output in $3; its rc
run_test() {
    cp "$2" cuda/fc_cuda_ptx.h
    make -B USE_CUDA=1 CC=gcc "$1" ARGS="$ARG" > "$3" 2>&1
}
block "$OUT/block.run1.h" "" || fail "nvcc run 1"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/matvec_rows.cubin" cuda_kernels/matvec_rows.ptx > "$OUT/ptxas.txt" 2>&1 ||
    fail ptxas
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
block "$OUT/block.run2.h" "" || fail "nvcc run 2"
cmp -s <(mask < "$OUT/block.run1.h") <(mask < "$OUT/block.run2.h") || fail "nvcc runs 1 and 2 differ with tmpxft masked"
note "nvcc run 1 vs run 2: identical with tmpxft masked"
block "$OUT/block.red.h" "-DFC_ROWS_RED=2" || fail "nvcc red build"
rm -f cuda_kernels/matvec_rows.ptx
splice "$OUT/fc_cuda_ptx.new.h" "$OUT/block.run1.h" || fail "the splice changed other blocks"
splice "$OUT/fc_cuda_ptx.red.h" "$OUT/block.red.h" || fail "red splice"

run_test test-matvec-tree "$OUT/committed.h" "$OUT/tree.committed.txt"
rc=$?
note "committed header (no tree kernels): test-matvec-tree rc=$rc (must fail): $(grep -E 'total' "$OUT/tree.committed.txt" | tail -1 | tr -s ' ')"
[ "$rc" != 0 ] || fail "test-matvec-tree passed without the kernels"
run_test test-matvec-tree "$OUT/fc_cuda_ptx.red.h" "$OUT/tree.red.txt"
rc=$?
note "red block (-DFC_ROWS_RED=2): test-matvec-tree rc=$rc (must fail): $(grep -E 'total' "$OUT/tree.red.txt" | tail -1 | tr -s ' ')"
[ "$rc" != 0 ] || fail "test-matvec-tree passed with the red kernels"
run_test test-matvec-tree "$OUT/fc_cuda_ptx.new.h" "$OUT/tree.new.txt"
rc=$?
grep -E 'outputs differ|^time|^@assay' "$OUT/tree.new.txt" >> "$OUT/summary.txt"
note "new header: test-matvec-tree rc=$rc: $(grep -E 'total' "$OUT/tree.new.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || { grep -E 'FAIL' "$OUT/tree.new.txt" | head -20 >> "$OUT/summary.txt"; fail "test-matvec-tree under the new header"; }
run_test test-matvec-rows "$OUT/fc_cuda_ptx.new.h" "$OUT/rows.new.txt"
rc=$?
note "new header: test-matvec-rows rc=$rc: $(grep -E 'total' "$OUT/rows.new.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || fail "test-matvec-rows under the new header"
run_test test-cuda "$OUT/fc_cuda_ptx.new.h" "$OUT/test_cuda.txt"
rc=$?
note "new header: test-cuda rc=$rc: $(grep -E 'total' "$OUT/test_cuda.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || fail "test-cuda under the new header"
cp "$OUT/fc_cuda_ptx.new.h" "$OUT/fc_cuda_ptx.h"
cp "$OUT/committed.h" cuda/fc_cuda_ptx.h
rm -f cuda/tests/test_matvec_tree cuda/tests/test_matvec_rows
note "PASS"
echo DONE > "$OUT/DONE"
