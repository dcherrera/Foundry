#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_ptx_block_check.sh — is one module's block in cuda/fc_cuda_ptx.h what nvcc 11.4 builds from the
# current sources? Runs on a box with nvcc; the tests run on ONE die (CUDA_VISIBLE_DEVICES from the caller).
#
# 1. rebuilds cuda_kernels/<module>.ptx twice and makes each its header block (the cuda_kernels/Makefile
#    embedding). nvcc names internal symbols after its per-run temp file (tmpxft_<8 hex>_<8 hex>), so
#    every rebuild differs from the last in those ids; blocks are compared with the id masked: run 1 vs
#    run 2, then the rebuild vs the committed block. The masked compare is proven able to fail: the
#    committed block with one PTX line changed must differ;
# 2. splices the rebuilt block into the header (ptx_header_assemble.sh; every other block must stay
#    the same) and runs ptxas on the module;
# 3. each <make target> (e.g. test-audio-encoder) is built with -B and run with the committed header,
#    then with the rebuilt one: both must PASS.
#
#   bash cuda/tests/run_ptx_block_check.sh <out dir> <module> [<make target>...]
#       e.g. <module> audio_encoder (block FC_PTX_AUDIO_ENCODER)
# Writes <out>/DONE (stale=0 or stale=1 in <out>/summary.txt) or <out>/FAILED; <out>/fc_cuda_ptx.rebuilt.h
# is the committed header with only that block replaced (the header to commit when stale=1).
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
MOD=${2:?module, e.g. audio_encoder}
shift 2
NAME=$(echo "$MOD" | tr 'a-z' 'A-Z')
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=${CUDA:-/usr/local/cuda-11.4}
ASM=$FOUNDRY/cuda/tests/ptx_header_assemble.sh
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$FOUNDRY" || fail cd
note "foundry $(git rev-parse --short HEAD 2>/dev/null), module $MOD"
order=$(sed -n 's/^KERNELS = //p' cuda_kernels/Makefile | tr 'a-z' 'A-Z')
echo " $order " | grep -q " $NAME " || fail "$MOD is not in cuda_kernels/Makefile KERNELS"
others=$(echo "$order" | tr ' ' '\n' | grep -vx "$NAME" | tr '\n' ' ')
cp cuda/fc_cuda_ptx.h "$OUT/committed.h"

mask() { sed -E 's/tmpxft_[0-9a-f]{8}_[0-9a-f]{8}/tmpxft_X/g'; }
# <module>.ptx -> its header block in $1.
rebuild() {
    rm -f "cuda_kernels/$MOD.ptx"
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" "$MOD.ptx" > "$OUT/make_ptx.txt" 2>&1 || return 1
    { echo "#define FC_PTX_HAVE_$NAME 1"
      echo "static const char FC_PTX_$NAME[] ="
      sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$/\\n"/' "cuda_kernels/$MOD.ptx"
      echo '    ;'
      echo ''; } > "$1"
}
# restore the committed header, then fail
tfail() { cp "$OUT/committed.h" cuda/fc_cuda_ptx.h; fail "$1"; }

bash "$ASM" --blocks "$OUT/committed.h" "$NAME" > "$OUT/block.committed.h"
[ -s "$OUT/block.committed.h" ] || fail "no $NAME block in the committed header"
rebuild "$OUT/block.run1.h" || fail "nvcc run 1"
rebuild "$OUT/block.run2.h" || fail "nvcc run 2"
raw12=$(diff "$OUT/block.run1.h" "$OUT/block.run2.h" | grep -c '^[<>]')
cmp -s <(mask < "$OUT/block.run1.h") <(mask < "$OUT/block.run2.h") || fail "nvcc runs 1 and 2 differ with tmpxft masked"
note "nvcc run 1 vs run 2: $raw12 raw diff lines, identical with tmpxft masked"
awk 'NR == 3 { $0 = $0 "x" } 1' "$OUT/block.committed.h" > "$OUT/block.red.h"
! cmp -s <(mask < "$OUT/block.committed.h") <(mask < "$OUT/block.red.h") || fail "masked compare cannot fail"
raw=$(diff "$OUT/block.committed.h" "$OUT/block.run1.h" | grep -c '^[<>]')
if cmp -s <(mask < "$OUT/block.committed.h") <(mask < "$OUT/block.run1.h"); then
    note "committed vs rebuild: $raw raw diff lines (tmpxft ids), IDENTICAL with tmpxft masked: not stale"
    stale=0
else
    note "committed vs rebuild: $raw raw diff lines, DIFFERENT with tmpxft masked: stale"
    diff <(mask < "$OUT/block.committed.h") <(mask < "$OUT/block.run1.h") | head -40 >> "$OUT/summary.txt"
    stale=1
fi
bash "$ASM" "$OUT/committed.h" "$OUT/block.run1.h" "$NAME" > "$OUT/fc_cuda_ptx.rebuilt.h" || fail splice
cmp -s <(bash "$ASM" --blocks "$OUT/committed.h" "$others") \
       <(bash "$ASM" --blocks "$OUT/fc_cuda_ptx.rebuilt.h" "$others") || fail "the splice changed other blocks"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/$MOD.cubin" "cuda_kernels/$MOD.ptx" > "$OUT/ptxas.txt" 2>&1 || fail ptxas
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
rm -f "cuda_kernels/$MOD.ptx"

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
for h in committed rebuilt; do
    src=$OUT/committed.h
    [ $h = committed ] || src=$OUT/fc_cuda_ptx.rebuilt.h
    cp "$src" cuda/fc_cuda_ptx.h
    for t in "$@"; do
        make -B USE_CUDA=1 CC=gcc "$t" > "$OUT/$t.$h.txt" 2>&1
        rc=$?
        note "$h header: $t rc=$rc: $(grep -E 'total' "$OUT/$t.$h.txt" | tail -1 | tr -s ' ')"
        [ "$rc" = 0 ] || { grep -E 'FAIL|mismatch|differ|rror' "$OUT/$t.$h.txt" | head -20 >> "$OUT/summary.txt"
                           tfail "$h header: $t"; }
    done
done
cp "$OUT/committed.h" cuda/fc_cuda_ptx.h
note "stale=$stale"
echo DONE > "$OUT/DONE"
