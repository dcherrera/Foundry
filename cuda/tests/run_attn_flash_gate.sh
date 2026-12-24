#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_attn_flash_gate.sh — the fp32 flash attention fix on ONE die (CUDA 11.4, sm_37).
#
# 1. rebuilds attention.ptx and splices ONLY its block into the committed cuda/fc_cuda_ptx.h
#    (nvcc 11.4 emits different PTX for attention.cu from run to run, so the other modules stay
#    as committed); ptxas -v for the two fixed kernels;
# 2. test-attn-flash-hd must PASS (head_dim 64 / 128 / 256 vs a double host attention, two runs
#    bit-identical);
# 3. head_dim 256 unchanged: the same test on the BASE header (git BASE_REF's fc_cuda_ptx.h) must
#    give byte-identical head_dim 256 outputs (FC_ATTN_DUMP);
# 4. red: attention.ptx rebuilt with -DFC_ATTN_RED=1 (one scoring pass per tile) must FAIL at
#    head_dim 64 and 128 and still pass at 256; then the green header again.
#
#   BASE_REF=<commit> bash cuda/tests/run_attn_flash_gate.sh <out dir>
# Writes <out>/DONE or <out>/FAILED; <out>/summary.txt; <out>/fc_cuda_ptx.h is the header to commit.
# <out>/attention_block.green.h is its attention block alone (splice it into the committed header).
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=/usr/local/cuda-11.4
BASE_REF=${BASE_REF:?the commit before the fix}
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$FOUNDRY" || fail cd
git show "$BASE_REF:cuda/fc_cuda_ptx.h" > "$OUT/base_ptx.h" || fail "base header"

# attention.ptx with extra nvcc flags $1, spliced into the committed header -> cuda/fc_cuda_ptx.h.
splice() {
    rm -f cuda_kernels/attention.ptx
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$1" attention.ptx > "$OUT/make_ptx.txt" 2>&1 ||
        return 1
    { echo '#define FC_PTX_HAVE_ATTENTION 1'
      echo 'static const char FC_PTX_ATTENTION[] ='
      sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$/\\n"/' cuda_kernels/attention.ptx
      echo '    ;'
      echo ''; } > "$OUT/attention_block.h"
    awk -v blk="$OUT/attention_block.h" '
        /^#define FC_PTX_HAVE_ATTENTION 1/ { while ((getline l < blk) > 0) print l; skip = 1; next }
        skip && /^#define FC_PTX_HAVE_/ { skip = 0 }
        !skip' "$OUT/base_ptx.h" > cuda/fc_cuda_ptx.h
}
build_test() {
    rm -f cuda/tests/test_attn_flash_hd
    make USE_CUDA=1 CC=gcc cuda/tests/test_attn_flash_hd > "$OUT/make_test.txt" 2>&1
}

splice "" || fail "green attention.ptx"
cp cuda/fc_cuda_ptx.h "$OUT/fc_cuda_ptx.h"
cp "$OUT/attention_block.h" "$OUT/attention_block.green.h"
other=$(awk '/^#define FC_PTX_HAVE_ATTENTION 1/{s=1;next} s&&/^#define FC_PTX_HAVE_/{s=0} !s' "$OUT/base_ptx.h" | md5sum | cut -d' ' -f1)
mine=$(awk '/^#define FC_PTX_HAVE_ATTENTION 1/{s=1;next} s&&/^#define FC_PTX_HAVE_/{s=0} !s' cuda/fc_cuda_ptx.h | md5sum | cut -d' ' -f1)
[ "$other" = "$mine" ] || fail "modules outside attention changed in the spliced header"
note "header: attention block replaced, every other module byte-identical (md5 $mine)"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/attention.cubin" cuda_kernels/attention.ptx > "$OUT/ptxas.txt" 2>&1 ||
    fail ptxas
grep -A2 -E "Compiling entry function '(fc_attn_flash_prefill|fc_attn_flash_decode_dev|fc_attn_flash_decode)'" \
    "$OUT/ptxas.txt" | grep -E 'Compiling|Used|stack|spill' >> "$OUT/summary.txt"

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
build_test || fail "test build"
FC_ATTN_DUMP="$OUT/hd256_green.bin" ./cuda/tests/test_attn_flash_hd > "$OUT/green.txt" 2>&1
rc=$?
note "green rc=$rc: $(grep -E 'PASS|FAIL|total' "$OUT/green.txt" | tr -s ' ' | tr '\n' ';')"
[ "$rc" = 0 ] || { grep -E 'rel err' "$OUT/green.txt" | sort -t: -k2 | tail -8 >> "$OUT/summary.txt"; fail "green"; }

cp "$OUT/base_ptx.h" cuda/fc_cuda_ptx.h
build_test || fail "base test build"
FC_ATTN_DUMP="$OUT/hd256_base.bin" ./cuda/tests/test_attn_flash_hd > "$OUT/base.txt" 2>&1
note "base kernel: $(grep -E 'PASS|FAIL\]' "$OUT/base.txt" | tr -s ' ' | tr '\n' ';')"
cmp -s "$OUT/hd256_green.bin" "$OUT/hd256_base.bin" || fail "head_dim 256 outputs differ from the base kernel"
note "head_dim 256: $(wc -c < "$OUT/hd256_green.bin") output bytes identical to the base kernel"

splice "-DFC_ATTN_RED=1" || fail "red attention.ptx"
build_test || fail "red test build"
./cuda/tests/test_attn_flash_hd > "$OUT/red.txt" 2>&1
rrc=$?
note "red rc=$rrc: $(grep -E 'PASS|FAIL\]' "$OUT/red.txt" | tr -s ' ' | tr '\n' ';')"
[ "$rrc" = 1 ] || fail "red did not fail"
grep -q 'hd64.*FAIL' "$OUT/red.txt" && grep -q 'hd128.*FAIL' "$OUT/red.txt" && grep -q 'hd256.*PASS' "$OUT/red.txt" ||
    fail "red: expected hd64 + hd128 FAIL, hd256 PASS"

cp "$OUT/fc_cuda_ptx.h" cuda/fc_cuda_ptx.h
build_test || fail "restore build"
./cuda/tests/test_attn_flash_hd > "$OUT/restore.txt" 2>&1 || fail "restored header fails"
note "restored green header passes"
echo DONE > "$OUT/DONE"
