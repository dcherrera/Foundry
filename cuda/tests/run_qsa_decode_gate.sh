#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_qsa_decode_gate.sh — QSA decode kernel gate on ONE die (bank, CUDA 11.4).
#
# 1. attention.cu at BASE_REF and in this tree compile to the same PTX (the Q4 KV format
#    helpers moved to kvq4_format.cuh, nothing else may change);
# 2. regenerates cuda/fc_cuda_ptx.h in this tree (make -C cuda_kernels) and records
#    ptxas -v for qsa_decode (registers, stack frame, spills);
# 3. on the die (CUDA_VISIBLE_DEVICES from the scheduler): make test-qsa-decode must PASS;
#    each red-proof mutation (qsa_decode.ptx rebuilt with -DFC_QSA_RED_*) must FAIL; the
#    clean header is rebuilt and must match the first one; an n = 40k timing sweep over
#    split_len and the score grid.
# The tree must be writable (it rebuilds cuda_kernels/*.ptx, cuda/fc_cuda_ptx.h and the test).
#
#   [BASE_REF=89ab7dac]
#   bash cuda/tests/run_qsa_decode_gate.sh <out dir> [build]
# Writes <out>/DONE (or BUILT for "build", which touches no GPU) or <out>/FAILED with the step;
# <out>/summary.txt has one line per step.
#
# @status complete  @issues none  @todo none
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
MODE=${2:-run}
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=/usr/local/cuda-11.4
BASE_REF=${BASE_REF:-89ab7dac}
REDS="FC_QSA_RED_POOL_POS FC_QSA_RED_NO_RELU FC_QSA_RED_TIE_HIGH FC_QSA_RED_DROP_TAIL FC_QSA_RED_NO_SHADOW"
NVFLAGS=(-ptx -arch=sm_37 -ccbin gcc-11 -Wno-deprecated-gpu-targets
         -isystem "$FOUNDRY/cuda_kernels/nvcc_shim" -I "$FOUNDRY/cuda_kernels")
rm -f "$OUT/DONE" "$OUT/BUILT" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$FOUNDRY" || fail cd

# Rebuild qsa_decode.ptx (extra nvcc flags in $1), the embedded header and the test.
build() {
    rm -f cuda_kernels/qsa_decode.ptx cuda/tests/test_qsa_decode
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$1" > "$OUT/make_ptx.txt" 2>&1 &&
        make USE_CUDA=1 CC=gcc cuda/tests/test_qsa_decode > "$OUT/make_test.txt" 2>&1
}

note "foundry $(git rev-parse --short HEAD) base $BASE_REF"
git show "$BASE_REF:cuda_kernels/attention.cu" > "$OUT/attention_base.cu" || fail base-source
"$CUDA/bin/nvcc" "${NVFLAGS[@]}" -o "$OUT/attention_base.ptx" "$OUT/attention_base.cu" || fail nvcc-attention-base
"$CUDA/bin/nvcc" "${NVFLAGS[@]}" -o "$OUT/attention.ptx" cuda_kernels/attention.cu || fail nvcc-attention
cmp -s "$OUT/attention_base.ptx" "$OUT/attention.ptx" || fail "attention.ptx differs from $BASE_REF"
note "attention.ptx identical to $BASE_REF"

build "" || fail "green build (see make_ptx.txt / make_test.txt)"
GREEN_MD5=$(md5sum cuda/fc_cuda_ptx.h | cut -d' ' -f1)
note "fc_cuda_ptx.h md5 $GREEN_MD5"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/qsa_decode.cubin" cuda_kernels/qsa_decode.ptx \
    > "$OUT/ptxas.txt" 2>&1 || fail ptxas-qsa
note "ptxas: $(grep -c 'Used' "$OUT/ptxas.txt") kernels; stack/spill lines:"
grep -E 'stack frame|spill' "$OUT/ptxas.txt" | sort | uniq -c >> "$OUT/summary.txt"
if grep -q warning "$OUT/make_test.txt"; then note "gcc warnings: see make_test.txt"; fi
if [ "$MODE" = build ]; then
    echo BUILT > "$OUT/BUILT"
    exit 0
fi

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
./cuda/tests/test_qsa_decode > "$OUT/gate.txt" 2>&1
rc=$?
note "gate rc=$rc: $(grep -E "^(PASS|FAIL):" "$OUT/gate.txt")"
[ "$rc" = 0 ] || fail "gate rc=$rc"
for arm in "64 104" "64 208" "32 104" "128 104"; do
    set -- $arm
    QSA_SPLIT_LEN=$1 QSA_SCORE_GRID=$2 QSA_CASE=real-n40k ./cuda/tests/test_qsa_decode \
        > "$OUT/sweep_$1_$2.txt" 2>&1
    note "sweep split_len $1 score_grid $2 rc=$?: $(grep 'p=39999' "$OUT/sweep_$1_$2.txt")"
done

for red in $REDS; do
    build "-D$red" || fail "red build $red"
    ./cuda/tests/test_qsa_decode > "$OUT/red_$red.txt" 2>&1
    rrc=$?
    note "red $red rc=$rrc: $(grep -E "^(PASS|FAIL):" "$OUT/red_$red.txt")"
    [ "$rrc" = 1 ] || fail "red $red did not fail (rc=$rrc)"
done

build "" || fail "restore build"
[ "$(md5sum cuda/fc_cuda_ptx.h | cut -d' ' -f1)" = "$GREEN_MD5" ] || fail "restored header differs"
note "restored header matches"
echo DONE > "$OUT/DONE"
