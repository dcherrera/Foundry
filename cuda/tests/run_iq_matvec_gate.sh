#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_iq_matvec_gate.sh — the matvec_iq module (IngotQuant dequant + matvec) on a box with nvcc 11.4, ONE die
# (CUDA_VISIBLE_DEVICES from the caller):
# 1. builds cuda_kernels/matvec_iq.ptx, makes its header block and splices it into the header (every other block
#    unchanged); ptxas -v on the module;
# 2. test-iq-matvec PASSES under the new header (bit-exact vs fc_iq_ref.c, then GB/s);
# 3. the red: the PTX rebuilt with -DFC_IQ_RED=1 (bit plane 0 ignored): test-iq-matvec must FAIL.
#   bash cuda/tests/run_iq_matvec_gate.sh <out dir>
# Writes <out>/DONE or <out>/FAILED, <out>/summary.txt, <out>/fc_cuda_ptx.h (the header to commit) and, in the
# log, the block gzip + base64 between IQ_BLOCK_BEGIN / IQ_BLOCK_END (to splice into the header elsewhere). The
# committed header is restored at the end.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=${CUDA:-/usr/local/cuda-11.4}
ASM=$FOUNDRY/cuda/tests/ptx_header_assemble.sh
cd "$FOUNDRY" || exit 1
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cp cuda/fc_cuda_ptx.h "$OUT/committed.h"
fail() { cp "$OUT/committed.h" cuda/fc_cuda_ptx.h; note "FAILED: $1"; echo "$1" > "$OUT/FAILED"; exit 1; }
note "foundry $(git rev-parse --short HEAD 2>/dev/null), die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
# matvec_iq.ptx built with extra nvcc flags $2 -> its header block in $1.
block() {
    rm -f cuda_kernels/matvec_iq.ptx
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$2" matvec_iq.ptx > "$OUT/make_ptx.txt" 2>&1 ||
        { cat "$OUT/make_ptx.txt" >> "$OUT/summary.txt"; return 1; }
    { echo "#define FC_PTX_HAVE_MATVEC_IQ 1"
      echo "static const char FC_PTX_MATVEC_IQ[] ="
      sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$/\\n"/' cuda_kernels/matvec_iq.ptx
      echo '    ;'
      echo ''; } > "$1"
}
others=$(sed -n 's/^KERNELS = //p' cuda_kernels/Makefile | tr 'a-z' 'A-Z' | tr ' ' '\n' | grep -vx MATVEC_IQ | tr '\n' ' ')
# header $1 with block $2 spliced in
splice() {
    bash "$ASM" "$OUT/committed.h" "$2" MATVEC_IQ > "$1" || return 1
    cmp -s <(bash "$ASM" --blocks "$OUT/committed.h" "$others") <(bash "$ASM" --blocks "$1" "$others")
}
block "$OUT/block.h" "" || fail nvcc
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/matvec_iq.cubin" cuda_kernels/matvec_iq.ptx > "$OUT/ptxas.txt" 2>&1 ||
    fail ptxas
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
splice "$OUT/fc_cuda_ptx.h" "$OUT/block.h" || fail "the splice changed other blocks"
cp "$OUT/fc_cuda_ptx.h" cuda/fc_cuda_ptx.h
make -B USE_CUDA=1 CC=gcc cuda/tests/test_iq_matvec > "$OUT/build.txt" 2>&1 || { tail -20 "$OUT/build.txt"; fail build; }
grep -E 'fc_(cuda_)?iq[a-z_]*\.c:[0-9]+:[0-9]+: warning|test_iq_matvec\.c:[0-9]+:[0-9]+: warning' "$OUT/build.txt" |
    sort -u >> "$OUT/summary.txt"
./cuda/tests/test_iq_matvec > "$OUT/test.txt" 2>&1
rc=$?
grep -E 'GB/s|gbs |N=|PASS|FAIL|passed|failed' "$OUT/test.txt" >> "$OUT/summary.txt"
note "new header: test-iq-matvec rc=$rc: $(tail -1 "$OUT/test.txt")"
[ "$rc" = 0 ] || fail "test-iq-matvec under the new header"
block "$OUT/block.red1.h" "-DFC_IQ_RED=1" || fail "nvcc red"
splice "$OUT/red1.h" "$OUT/block.red1.h" || fail "red splice"
cp "$OUT/red1.h" cuda/fc_cuda_ptx.h
make -B USE_CUDA=1 CC=gcc cuda/tests/test_iq_matvec > "$OUT/build.red1.txt" 2>&1 || fail "red build"
FC_IQ_NO_BENCH=1 ./cuda/tests/test_iq_matvec > "$OUT/test.red1.txt" 2>&1
rc=$?
note "red FC_IQ_RED=1: rc=$rc (must fail): $(grep -c 'differ' "$OUT/test.red1.txt") shapes differ"
[ "$rc" != 0 ] || fail "red passed"
rm -f cuda_kernels/matvec_iq.ptx cuda/tests/test_iq_matvec
cp "$OUT/committed.h" cuda/fc_cuda_ptx.h
echo "IQ_BLOCK_BEGIN $(sha256sum "$OUT/block.h" | cut -c1-64)"
gzip -9c "$OUT/block.h" | base64 -w 0
echo
echo "IQ_BLOCK_END"
note "PASS"
echo DONE > "$OUT/DONE"
