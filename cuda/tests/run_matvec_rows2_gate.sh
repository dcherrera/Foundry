#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_matvec_rows2_gate.sh — the two-row warp-per-row matvecs (fc_matvec_*_wr2, matvec_rows.cu) added to the
# committed MATVEC_ROWS block, on a box with nvcc 11.4, ONE die (CUDA_VISIBLE_DEVICES from the caller):
# 1. builds matvec_rows.ptx twice (identical with nvcc's tmpxft ids masked), splices it over the committed
#    MATVEC_ROWS block (every other block unchanged), and the one-row and tree entries (fc_matvec_*_wr, _wt*) are
#    the committed ones line for line; ptxas -v on it;
# 2. test-matvec-rows FAILS under the committed header (no _wr2: the red), FAILS with the block built with
#    -DFC_ROWS_RED=3 (the two-row kernels' last shuffle step skipped), and PASSES with the real block;
# 3. test-cuda and test-matvec-tree pass under the new header.
#   bash cuda/tests/run_matvec_rows2_gate.sh <out dir>
# Writes <out>/DONE or <out>/FAILED, <out>/summary.txt and <out>/fc_cuda_ptx.h (the header to commit).
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=${CUDA:-/usr/local/cuda-11.4}
ASM=$FOUNDRY/cuda/tests/ptx_header_assemble.sh
cd "$FOUNDRY" || exit 1
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
fail() { cp "$OUT/committed.h" cuda/fc_cuda_ptx.h 2>/dev/null; note "FAILED: $1"; echo "$1" > "$OUT/FAILED"; exit 1; }
cp cuda/fc_cuda_ptx.h "$OUT/committed.h"
note "foundry $(git rev-parse --short HEAD 2>/dev/null)"

mask() { sed -E 's/tmpxft_[0-9a-f]{8}_[0-9a-f]{8}/tmpxft_X/g'; }
# The text of entry $2 (through its closing brace) in header block file $1, tmpxft masked.
entry() { awk -v e=".entry $2(" 'index($0, e) { on = 1 } on { print } on && /^    "}\\n"$/ { exit }' "$1" | mask; }
# matvec_rows.ptx (NVCCFLAGS_EXTRA=$2) -> its header block in $1.
block() {
    rm -f cuda_kernels/matvec_rows.ptx
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$2" matvec_rows.ptx > "$OUT/make_ptx.txt" 2>&1 || return 1
    { echo "#define FC_PTX_HAVE_MATVEC_ROWS 1"
      echo "static const char FC_PTX_MATVEC_ROWS[] ="
      sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$/\\n"/' cuda_kernels/matvec_rows.ptx
      echo '    ;'
      echo ''; } > "$1"
}
# test-matvec-rows under header $1, output in $2; its rc
run_test() {
    cp "$1" cuda/fc_cuda_ptx.h
    make -B USE_CUDA=1 CC=gcc test-matvec-rows > "$2" 2>&1
}

bash "$ASM" --blocks "$OUT/committed.h" MATVEC_ROWS > "$OUT/block.committed.h"
[ -s "$OUT/block.committed.h" ] || fail "the committed header has no MATVEC_ROWS block"
! grep -q 'fc_matvec_bf16_wr2' "$OUT/block.committed.h" || fail "the committed block already has the two-row kernels"
block "$OUT/block.run1.h" "" || fail "nvcc run 1"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/matvec_rows.cubin" cuda_kernels/matvec_rows.ptx > "$OUT/ptxas.txt" 2>&1 || fail ptxas
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
block "$OUT/block.run2.h" "" || fail "nvcc run 2"
cmp -s <(mask < "$OUT/block.run1.h") <(mask < "$OUT/block.run2.h") || fail "nvcc runs 1 and 2 differ with tmpxft masked"
note "nvcc run 1 vs run 2: identical with tmpxft masked"
for k in fc_matvec_f32_wr fc_matvec_f16_wr fc_matvec_bf16_wr $(for t in f32 f16 bf16; do for s in "" _nx2 _nx _nx8; do
        echo fc_matvec_${t}_wt$s; done; done); do
    [ -n "$(entry "$OUT/block.committed.h" "$k")" ] || fail "no $k in the committed block"
    cmp -s <(entry "$OUT/block.committed.h" "$k") <(entry "$OUT/block.run1.h" "$k") || fail "$k changed"
done
note "the one-row and tree entries: the committed ones line for line"
block "$OUT/block.red.h" "-DFC_ROWS_RED=3" || fail "nvcc red build"
rm -f cuda_kernels/matvec_rows.ptx
! cmp -s <(mask < "$OUT/block.run1.h") <(mask < "$OUT/block.red.h") || fail "the red block is the real block"
bash "$ASM" "$OUT/committed.h" "$OUT/block.run1.h" MATVEC_ROWS > "$OUT/fc_cuda_ptx.new.h" || fail splice
bash "$ASM" "$OUT/committed.h" "$OUT/block.red.h" MATVEC_ROWS > "$OUT/fc_cuda_ptx.red.h" || fail "red splice"
others=$(sed -n 's/^KERNELS = //p' cuda_kernels/Makefile | tr 'a-z' 'A-Z' | tr ' ' '\n' | grep -vx MATVEC_ROWS | tr '\n' ' ')
cmp -s <(bash "$ASM" --blocks "$OUT/committed.h" "$others") \
       <(bash "$ASM" --blocks "$OUT/fc_cuda_ptx.new.h" "$others") || fail "the splice changed other blocks"
note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

run_test "$OUT/committed.h" "$OUT/test.committed.txt"
rc=$?
note "committed header (no _wr2): test-matvec-rows rc=$rc (must fail): $(grep -E 'total' "$OUT/test.committed.txt" | tail -1 | tr -s ' ')"
[ "$rc" != 0 ] || fail "test-matvec-rows passed without the two-row kernels"
run_test "$OUT/fc_cuda_ptx.red.h" "$OUT/test.red.txt"
rc=$?
note "red block (-DFC_ROWS_RED=3): test-matvec-rows rc=$rc (must fail): $(grep -E 'total' "$OUT/test.red.txt" | tail -1 | tr -s ' ')"
[ "$rc" != 0 ] || fail "test-matvec-rows passed with the red kernels"
run_test "$OUT/fc_cuda_ptx.new.h" "$OUT/test.new.txt"
rc=$?
grep -E ' x .* pad ' "$OUT/test.new.txt" >> "$OUT/summary.txt"
note "new header: test-matvec-rows rc=$rc: $(grep -E 'total' "$OUT/test.new.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || { grep -E 'FAIL' "$OUT/test.new.txt" | head -20 >> "$OUT/summary.txt"; fail "test-matvec-rows under the new header"; }
make -B USE_CUDA=1 CC=gcc test-cuda > "$OUT/test_cuda.txt" 2>&1
rc=$?
note "new header: test-cuda rc=$rc: $(grep -E 'total' "$OUT/test_cuda.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || fail "test-cuda under the new header"
make -B USE_CUDA=1 CC=gcc test-matvec-tree > "$OUT/test_tree.txt" 2>&1
rc=$?
note "new header: test-matvec-tree rc=$rc: $(grep -E 'total' "$OUT/test_tree.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || fail "test-matvec-tree under the new header"
cp "$OUT/fc_cuda_ptx.new.h" "$OUT/fc_cuda_ptx.h"
cp "$OUT/committed.h" cuda/fc_cuda_ptx.h
echo DONE > "$OUT/DONE"
