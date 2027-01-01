#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_gemm_rows_gate.sh — the gemm_rows module (row-invariant GEMM + query-tiled flash prefill) on a box with
# nvcc 11.4, ONE die (CUDA_VISIBLE_DEVICES from the caller):
# 1. builds cuda_kernels/gemm_rows.ptx twice (the differing lines noted: nvcc's vectorizer varies), makes its header block and
#    splices it into the header (every other block unchanged); ptxas -v on the module;
# 2. test-gemm-rows PASSES under the new header;
# 3. the reds: the PTX and the test rebuilt with -DFC_GEMM_RED=1 (a k step dropped) and =2 (the causal bound one
#    short): test-gemm-rows must FAIL under each.
#   bash cuda/tests/run_gemm_rows_gate.sh <out dir> [quick]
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
# gemm_rows.ptx built with extra nvcc flags $2 -> its header block in $1.
block() {
    rm -f cuda_kernels/gemm_rows.ptx
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$2" gemm_rows.ptx > "$OUT/make_ptx.txt" 2>&1 ||
        { cat "$OUT/make_ptx.txt" >> "$OUT/summary.txt"; return 1; }
    { echo "#define FC_PTX_HAVE_GEMM_ROWS 1"
      echo "static const char FC_PTX_GEMM_ROWS[] ="
      sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$/\\n"/' cuda_kernels/gemm_rows.ptx
      echo '    ;'
      echo ''; } > "$1"
}
others=$(sed -n 's/^KERNELS = //p' cuda_kernels/Makefile | tr 'a-z' 'A-Z' | tr ' ' '\n' | grep -vx GEMM_ROWS | tr '\n' ' ')
# header $1 with block $2 spliced in
splice() {
    bash "$ASM" "$OUT/committed.h" "$2" GEMM_ROWS > "$1" || return 1
    cmp -s <(bash "$ASM" --blocks "$OUT/committed.h" "$others") <(bash "$ASM" --blocks "$1" "$others")
}
block "$OUT/block.run1.h" "" || fail "nvcc run 1"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/gemm_rows.cubin" cuda_kernels/gemm_rows.ptx > "$OUT/ptxas.txt" 2>&1 ||
    fail ptxas
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
block "$OUT/block.run2.h" "" || fail "nvcc run 2"
d12=$(diff <(mask < "$OUT/block.run1.h") <(mask < "$OUT/block.run2.h") | grep -c '^[<>]')
# nvcc 11.4's load vectorizer does not always pick the same shared loads for this module (same arithmetic, other
# registers): the runs are noted, and the header is run 1's.
note "nvcc run 1 vs run 2: $d12 differing lines with tmpxft masked"
splice "$OUT/fc_cuda_ptx.h" "$OUT/block.run1.h" || fail "the splice changed other blocks"
cp "$OUT/fc_cuda_ptx.h" cuda/fc_cuda_ptx.h
make -B USE_CUDA=1 CC=gcc cuda/tests/test_gemm_rows > "$OUT/build.txt" 2>&1 || { tail -20 "$OUT/build.txt"; fail build; }
./cuda/tests/test_gemm_rows $ARG > "$OUT/test.txt" 2>&1
rc=$?
grep -E '^(ok|FAIL|time)' "$OUT/test.txt" >> "$OUT/summary.txt"
grep '^@assay' "$OUT/test.txt" >> "$OUT/summary.txt"
note "new header: test-gemm-rows rc=$rc: $(tail -1 "$OUT/test.txt")"
[ "$rc" = 0 ] || fail "test-gemm-rows under the new header"
for red in 1 2; do
    block "$OUT/block.red$red.h" "-DFC_GEMM_RED=$red" || fail "nvcc red $red"
    splice "$OUT/red$red.h" "$OUT/block.red$red.h" || fail "red $red splice"
    cp "$OUT/red$red.h" cuda/fc_cuda_ptx.h
    make -B USE_CUDA=1 CC="gcc -DFC_GEMM_RED=$red" cuda/tests/test_gemm_rows > "$OUT/build.red$red.txt" 2>&1 ||
        fail "red $red build"
    ./cuda/tests/test_gemm_rows quick > "$OUT/test.red$red.txt" 2>&1
    rc=$?
    note "red FC_GEMM_RED=$red: rc=$rc (must fail): $(grep -c '^FAIL' "$OUT/test.red$red.txt") FAIL lines"
    [ "$rc" != 0 ] || fail "red $red passed"
done
rm -f cuda_kernels/gemm_rows.ptx cuda/tests/test_gemm_rows
cp "$OUT/committed.h" cuda/fc_cuda_ptx.h
note "PASS"
echo DONE > "$OUT/DONE"
