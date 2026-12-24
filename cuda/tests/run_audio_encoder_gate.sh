#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_audio_encoder_gate.sh — audio encoder kernel gate on ONE die (CUDA 11.4, sm_37).
#
# 1. regenerates cuda/fc_cuda_ptx.h (make -C cuda_kernels); every module but audio_encoder
#    must come out byte-identical to BASE_HEADER (the header before audio_encoder.cu);
#    ptxas -v for audio_encoder (registers, stack frame, spills);
# 2. host tests: test-encoder-math, test-encoder-ref;
# 3. on the die (CUDA_VISIBLE_DEVICES from the scheduler): test-audio-encoder must PASS;
#    each red mutation (audio_encoder.ptx rebuilt with -DFC_ENC_RED=1..5) must FAIL; the clean
#    header is rebuilt and must match the first build. The green header is copied to <out>.
# The tree must be writable (it rebuilds cuda_kernels/*.ptx, cuda/fc_cuda_ptx.h and the tests).
#
#   BASE_HEADER=<path> bash cuda/tests/run_audio_encoder_gate.sh <out dir> [build]
# Writes <out>/DONE (or BUILT for "build", which touches no GPU) or <out>/FAILED with the step;
# <out>/summary.txt has one line per step.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
MODE=${2:-run}
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=/usr/local/cuda-11.4
BASE_HEADER=${BASE_HEADER:?path to the fc_cuda_ptx.h before audio_encoder.cu}
rm -f "$OUT/DONE" "$OUT/BUILT" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$FOUNDRY" || fail cd

# Rebuild audio_encoder.ptx (extra nvcc flags in $1), the embedded header and the GPU test.
build() {
    rm -f cuda_kernels/audio_encoder.ptx cuda/tests/test_audio_encoder
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$1" > "$OUT/make_ptx.txt" 2>&1 &&
        make USE_CUDA=1 CC=gcc cuda/tests/test_audio_encoder > "$OUT/make_test.txt" 2>&1
}

build "" || fail "green build (see make_ptx.txt / make_test.txt)"
GREEN_MD5=$(md5sum cuda/fc_cuda_ptx.h | cut -d' ' -f1)
cp cuda/fc_cuda_ptx.h "$OUT/fc_cuda_ptx.h"
note "fc_cuda_ptx.h md5 $GREEN_MD5"
# The header without the audio_encoder block must be the base header.
awk '/^#define FC_PTX_HAVE_AUDIO_ENCODER/{skip=1} /^#endif \/\* FC_CUDA_PTX_H \*\//{skip=0} !skip' \
    cuda/fc_cuda_ptx.h > "$OUT/header_without_encoder.h"
# nvcc 11.4 numbers virtual registers differently from run to run in some existing kernels
# (attention.cu): equal up to register numbering is the same code.
regs() { sed -E 's/%(f|fd|r|rd|p|h|rs)[0-9]+/%\1#/g; s/%(f|fd|r|rd|p|h|rs)<[0-9]+>/%\1<#>/g' "$1"; }
if cmp -s "$OUT/header_without_encoder.h" "$BASE_HEADER"; then
    note "every other module byte-identical to the base header"
elif cmp -s <(regs "$OUT/header_without_encoder.h") <(regs "$BASE_HEADER"); then
    note "every other module identical to the base header up to nvcc register numbering"
else
    diff "$BASE_HEADER" "$OUT/header_without_encoder.h" | head -40 >> "$OUT/summary.txt"
    fail "other modules' PTX changed"
fi
# The header to commit: the base header's modules as they are, plus the new block.
{ sed '/^#endif \/\* FC_CUDA_PTX_H \*\//d' "$BASE_HEADER"
  awk '/^#define FC_PTX_HAVE_AUDIO_ENCODER/{on=1} on' cuda/fc_cuda_ptx.h; } > "$OUT/fc_cuda_ptx.commit.h"
note "commit header md5 $(md5sum "$OUT/fc_cuda_ptx.commit.h" | cut -d' ' -f1)"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/audio_encoder.cubin" cuda_kernels/audio_encoder.ptx \
    > "$OUT/ptxas.txt" 2>&1 || fail ptxas-audio-encoder
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
if grep -q warning "$OUT/make_test.txt"; then note "gcc warnings: see make_test.txt"; fi

for t in encoder-math encoder-ref; do
    make CC=gcc test-$t > "$OUT/$t.txt" 2>&1 || { tail -30 "$OUT/$t.txt" >> "$OUT/summary.txt"; fail "test-$t"; }
done
note "host: $(grep -h 'total' "$OUT/encoder-math.txt" "$OUT/encoder-ref.txt" | tr -s ' ' | tr '\n' ';')"
if [ "$MODE" = build ]; then
    echo BUILT > "$OUT/BUILT"
    exit 0
fi

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
./cuda/tests/test_audio_encoder > "$OUT/gate.txt" 2>&1
rc=$?
note "gate rc=$rc: $(grep -E 'total' "$OUT/gate.txt" | tr -s ' ')"
grep -E 'sgemm' "$OUT/gate.txt" >> "$OUT/summary.txt"
[ "$rc" = 0 ] || { grep -E "FAIL|mismatch|differ|Expected" "$OUT/gate.txt" | head -30 >> "$OUT/summary.txt"; fail "gate rc=$rc"; }

for red in 1 2 3 4 5; do
    build "-DFC_ENC_RED=$red" || fail "red build $red"
    ./cuda/tests/test_audio_encoder > "$OUT/red_$red.txt" 2>&1
    rrc=$?
    note "red $red rc=$rrc: $(grep -E 'FAIL\]' "$OUT/red_$red.txt" | tr -s ' ' | tr '\n' ';')"
    [ "$rrc" = 1 ] || fail "red $red did not fail (rc=$rrc)"
done

build "" || fail "restore build"
cmp -s <(regs cuda/fc_cuda_ptx.h) <(regs "$OUT/fc_cuda_ptx.h") || fail "restored header differs"
note "restored header matches (up to nvcc register numbering)"
echo DONE > "$OUT/DONE"
