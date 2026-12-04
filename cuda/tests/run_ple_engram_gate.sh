#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_ple_engram_gate.sh — Qwen4 PLE / engram kernels: green run + red proofs on ONE die.
#
#   1. regenerate cuda/fc_cuda_ptx.h (nvcc 11.4, sm_37) and report ptxas usage of the
#      PLE kernels (registers, stack frame, spills)
#   2. cuda/tests/test_ple_engram (synthetic tiny + real shapes) must pass
#   3. with PANTHEON=<checkout>, its tests/test_qwen4exp_ple_cuda (the tiny model vs the
#      engine's CPU reference) must pass too
#   4. red proofs: the PTX rebuilt with -DFC_PLE_POISON=1..4, every test above must FAIL
#   5. the clean header is rebuilt and must hash the same as in step 1
#
# Usage: [PANTHEON=/path/to/pantheon] cuda/tests/run_ple_engram_gate.sh   (from the foundry
# root; the die comes from CUDA_VISIBLE_DEVICES). Writes build/ple_gate/; exit 0 = gate passed.
set -u
FOUNDRY=$(pwd)
OUT=$FOUNDRY/build/ple_gate
mkdir -p "$OUT"
export CC=${CC:-gcc}
NVCC=${NVCC:-/usr/local/cuda-11.4/bin/nvcc}
fail=0

build_tests() {
    rm -f cuda/tests/test_ple_engram
    make -s USE_CUDA=1 cuda/tests/test_ple_engram || return 1
    if [ -n "${PANTHEON:-}" ]; then
        rm -f "$PANTHEON/tests/test_qwen4exp_ple_cuda"
        make -s -C "$PANTHEON" USE_CUDA=1 FOUNDRY="$FOUNDRY" -j"${JOBS:-4}" \
            tests/test_qwen4exp_ple_cuda || return 1
    fi
}

# run_tests TAG: runs every test, logs to $OUT/TAG.*.log, prints "TAG name rc"
run_tests() {
    ./cuda/tests/test_ple_engram > "$OUT/$1.foundry.log" 2>&1
    echo "$1 test_ple_engram rc=$?"
    if [ -n "${PANTHEON:-}" ]; then
        (cd "$PANTHEON" && ./tests/test_qwen4exp_ple_cuda) > "$OUT/$1.pantheon.log" 2>&1
        echo "$1 test_qwen4exp_ple_cuda rc=$?"
    fi
}

regen_ptx() {
    rm -f cuda_kernels/ple_engram.ptx
    make -s -C cuda_kernels NVCCFLAGS_EXTRA="$1" > "$OUT/regen.log" 2>&1
}

echo "== 1. regenerate PTX"
regen_ptx "" || { echo "PTX build failed"; cat "$OUT/regen.log"; exit 1; }
GREEN_MD5=$(md5sum cuda/fc_cuda_ptx.h | cut -d' ' -f1)
echo "fc_cuda_ptx.h md5 $GREEN_MD5"
cp cuda_kernels/ple_engram.ptx "$OUT/ple_engram.ptx"
(cd cuda_kernels && "$NVCC" -cubin -arch=sm_37 -ccbin gcc-11 -Wno-deprecated-gpu-targets \
    -isystem nvcc_shim -Xptxas -v -o "$OUT/ple_engram.cubin" ple_engram.cu) 2>&1 |
    grep -E 'Compiling|registers|stack|spill' | tee "$OUT/ptxas.txt"

echo "== 2-3. green"
build_tests || { echo "test build failed"; exit 1; }
run_tests green | tee "$OUT/green.txt"
grep -q 'rc=[^0]' "$OUT/green.txt" && fail=1
grep -h 'worst rel diff\|PASS\|FAIL' "$OUT"/green.*.log

echo "== 4. red proofs"
for k in 1 2 3 4; do
    regen_ptx "-DFC_PLE_POISON=$k" || { echo "poison $k PTX build failed"; fail=1; continue; }
    build_tests || { echo "poison $k test build failed"; fail=1; continue; }
    run_tests "poison$k" | tee "$OUT/poison$k.txt"
    grep -q 'rc=0' "$OUT/poison$k.txt" && { echo "poison $k: a test still PASSED"; fail=1; }
    grep -h -c '\[FAIL\]' "$OUT"/poison$k.*.log | paste -sd' ' | sed "s/^/poison $k failing tests per binary: /"
done

echo "== 5. restore"
regen_ptx "" || { echo "clean PTX rebuild failed"; exit 1; }
[ "$(md5sum cuda/fc_cuda_ptx.h | cut -d' ' -f1)" = "$GREEN_MD5" ] || { echo "restored header differs"; fail=1; }
build_tests && run_tests restored | tee "$OUT/restored.txt"
grep -q 'rc=[^0]' "$OUT/restored.txt" && fail=1

[ $fail -eq 0 ] && echo "PLE GATE: PASS" || echo "PLE GATE: FAIL"
exit $fail
