#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_im2col_cf_gate.sh — the channel-first im2col (fc_im2col_1d_cf, dit_audio_im2col_cf.cuh) added to the committed
# DIT_AUDIO block, on a box with nvcc 11.4, ONE die (CUDA_VISIBLE_DEVICES from the caller):
# 1. builds dit_audio.ptx twice (identical with nvcc's tmpxft ids masked), splices it over the committed
#    DIT_AUDIO block (every other block unchanged), and the block without the new entry (the last one) is the
#    committed one line for line, blank lines aside (every other dit_audio kernel unchanged); ptxas -v on it;
# 2. test-dit-audio FAILS under the committed header (no fc_im2col_1d_cf: the red; skipped when the committed block
#    has an older fc_im2col_1d_cf, which is then replaced and left out of the compare), FAILS with the block built
#    with -DFC_DA_RED=7 (its dilation dropped), and PASSES with the real block (the channel-first conv the same bits);
# 3. test-cuda passes under the new header.
#   bash cuda/tests/run_im2col_cf_gate.sh <out dir>
# Writes <out>/DONE or <out>/FAILED, <out>/summary.txt and <out>/fc_cuda_ptx.h (the header to commit).
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=${CUDA:-/usr/local/cuda-11.4}
ASM=$FOUNDRY/cuda/tests/ptx_header_assemble.sh
NEW=fc_im2col_1d_cf
cd "$FOUNDRY" || exit 1
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
fail() { cp "$OUT/committed.h" cuda/fc_cuda_ptx.h 2>/dev/null; note "FAILED: $1"; echo "$1" > "$OUT/FAILED"; exit 1; }
cp cuda/fc_cuda_ptx.h "$OUT/committed.h"
note "foundry $(git rev-parse --short HEAD 2>/dev/null)"

mask() { sed -E 's/tmpxft_[0-9a-f]{8}_[0-9a-f]{8}/tmpxft_X/g'; }
noblank() { grep -v '^    "\\n"$'; }   # blank PTX lines dropped (the entry removed leaves one)
# Header block file $1 without entry $NEW (its .globl line and its body through the closing brace), masked.
without_new() {
    awk -v g="// .globl\t$NEW" -v e=".entry $NEW(" 'index($0, g) { next } index($0, e) { on = 1 }
        on { if ($0 ~ /^    "}\\n"$/) on = 0; next } { print }' "$1" | mask
}
# dit_audio.ptx (NVCCFLAGS_EXTRA=$2) -> its header block in $1.
block() {
    rm -f cuda_kernels/dit_audio.ptx
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$2" dit_audio.ptx > "$OUT/make_ptx.txt" 2>&1 || return 1
    { echo "#define FC_PTX_HAVE_DIT_AUDIO 1"
      echo "static const char FC_PTX_DIT_AUDIO[] ="
      sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$/\\n"/' cuda_kernels/dit_audio.ptx
      echo '    ;'
      echo ''; } > "$1"
}
run_test() {
    cp "$1" cuda/fc_cuda_ptx.h
    make -B USE_CUDA=1 CC=gcc test-dit-audio > "$2" 2>&1
}

bash "$ASM" --blocks "$OUT/committed.h" DIT_AUDIO > "$OUT/block.committed.h"
[ -s "$OUT/block.committed.h" ] || fail "the committed header has no DIT_AUDIO block"
replace=0   # the committed block has an older $NEW: it is replaced, the other kernels compared without it
grep -q "$NEW" "$OUT/block.committed.h" && replace=1 && note "the committed block has $NEW: replacing it"
block "$OUT/block.run1.h" "" || fail "nvcc run 1"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/dit_audio.cubin" cuda_kernels/dit_audio.ptx > "$OUT/ptxas.txt" 2>&1 ||
    fail ptxas
grep -A1 "$NEW" "$OUT/ptxas.txt" | grep -E 'Used|stack frame|spill' >> "$OUT/summary.txt"
block "$OUT/block.run2.h" "" || fail "nvcc run 2"
cmp -s <(mask < "$OUT/block.run1.h") <(mask < "$OUT/block.run2.h") || fail "nvcc runs 1 and 2 differ with tmpxft masked"
note "nvcc run 1 vs run 2: identical with tmpxft masked"
grep -q "$NEW" "$OUT/block.run1.h" || fail "the rebuilt block has no $NEW"
cmp -s <(without_new "$OUT/block.committed.h" | noblank) <(without_new "$OUT/block.run1.h" | noblank) ||
    fail "the rebuilt block without $NEW is not the committed one (another kernel changed)"
note "without $NEW the rebuilt block is the committed one line for line"
block "$OUT/block.red.h" "-DFC_DA_RED=7" || fail "nvcc red build"
rm -f cuda_kernels/dit_audio.ptx
! cmp -s <(mask < "$OUT/block.run1.h") <(mask < "$OUT/block.red.h") || fail "the red block is the real block"
bash "$ASM" "$OUT/committed.h" "$OUT/block.run1.h" DIT_AUDIO > "$OUT/fc_cuda_ptx.new.h" || fail splice
bash "$ASM" "$OUT/committed.h" "$OUT/block.red.h" DIT_AUDIO > "$OUT/fc_cuda_ptx.red.h" || fail "red splice"
others=$(sed -n 's/^KERNELS = //p' cuda_kernels/Makefile | tr 'a-z' 'A-Z' | tr ' ' '\n' | grep -vx DIT_AUDIO | tr '\n' ' ')
cmp -s <(bash "$ASM" --blocks "$OUT/committed.h" "$others") \
       <(bash "$ASM" --blocks "$OUT/fc_cuda_ptx.new.h" "$others") || fail "the splice changed other blocks"
note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

if [ "$replace" = 0 ]; then   # a replaced kernel passes under the committed header: the red build alone proves the test
    run_test "$OUT/committed.h" "$OUT/test.committed.txt"
    rc=$?
    note "committed header (no $NEW): test-dit-audio rc=$rc (must fail): $(grep -E 'total' "$OUT/test.committed.txt" | tail -1 | tr -s ' ')"
    [ "$rc" != 0 ] || fail "test-dit-audio passed without $NEW"
fi
run_test "$OUT/fc_cuda_ptx.red.h" "$OUT/test.red.txt"
rc=$?
note "red block (-DFC_DA_RED=7): test-dit-audio rc=$rc (must fail): $(grep -E 'total' "$OUT/test.red.txt" | tail -1 | tr -s ' ')"
[ "$rc" != 0 ] || fail "test-dit-audio passed with the red kernel"
run_test "$OUT/fc_cuda_ptx.new.h" "$OUT/test.new.txt"
rc=$?
grep -E 'conv|channel-first|cf ' "$OUT/test.new.txt" >> "$OUT/summary.txt"
note "new header: test-dit-audio rc=$rc: $(grep -E 'total' "$OUT/test.new.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || { grep -E 'FAIL' "$OUT/test.new.txt" | head -20 >> "$OUT/summary.txt"; fail "test-dit-audio under the new header"; }
make -B USE_CUDA=1 CC=gcc test-cuda > "$OUT/test_cuda.txt" 2>&1
rc=$?
note "new header: test-cuda rc=$rc: $(grep -E 'total' "$OUT/test_cuda.txt" | tail -1 | tr -s ' ')"
[ "$rc" = 0 ] || fail "test-cuda under the new header"
cp "$OUT/fc_cuda_ptx.new.h" "$OUT/fc_cuda_ptx.h"
cp "$OUT/committed.h" cuda/fc_cuda_ptx.h
echo DONE > "$OUT/DONE"
