#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_dit_audio_gate.sh — audio DiT / 1-D VAE kernel gate on ONE die (CUDA 11.4, sm_37).
#
# 1. the base header is the checked-in cuda/fc_cuda_ptx.h (every module but dit_audio) unless
#    BASE_HEADER names one; regenerates cuda/fc_cuda_ptx.h (make -C cuda_kernels); with BASE_REF
#    set (a tree with git), no kernel source outside dit_audio may differ from BASE_REF; writes
#    <out>/fc_cuda_ptx.commit.h (the base as it is plus the dit_audio block); ptxas -v for
#    dit_audio (registers, stack frame, spills);
# 2. host test: test-dit-audio-ref;
# 3. on the die (CUDA_VISIBLE_DEVICES from the scheduler): test-dit-audio must PASS; each red
#    mutation (dit_audio.ptx rebuilt with -DFC_DA_RED=1..6) must FAIL; the clean header is
#    rebuilt and its dit_audio block must match the first build (up to register numbering).
# The tree must be writable (it rebuilds cuda_kernels/*.ptx, cuda/fc_cuda_ptx.h and the tests).
#
#   [BASE_HEADER=<path>] [BASE_REF=<commit>] bash cuda/tests/run_dit_audio_gate.sh <out dir> [build]
# Writes <out>/DONE (or BUILT for "build", which touches no GPU) or <out>/FAILED with the step;
# <out>/summary.txt has one line per step.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
MODE=${2:-run}
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=/usr/local/cuda-11.4
rm -f "$OUT/DONE" "$OUT/BUILT" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$FOUNDRY" || fail cd

if [ -z "${BASE_HEADER:-}" ]; then
    grep -q '^#define FC_PTX_HAVE_DIT_AUDIO' cuda/fc_cuda_ptx.h &&
        fail "the checked-in header already has dit_audio: pass BASE_HEADER"
    cp cuda/fc_cuda_ptx.h "$OUT/base_fc_cuda_ptx.h"
    BASE_HEADER="$OUT/base_fc_cuda_ptx.h"
fi
# nvcc 11.4 numbers virtual registers differently from run to run in some existing kernels:
# equal up to register numbering is the same code.
regs() { sed -E 's/%(f|fd|r|rd|p|h|rs)[0-9]+/%\1#/g; s/%(f|fd|r|rd|p|h|rs)<[0-9]+>/%\1<#>/g' "$1"; }

# Rebuild dit_audio.ptx (extra nvcc flags in $1), the embedded header and the GPU test.
build() {
    rm -f cuda_kernels/dit_audio.ptx cuda/fc_cuda_ptx.h cuda/tests/test_dit_audio
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$1" > "$OUT/make_ptx.txt" 2>&1 &&
        make USE_CUDA=1 CC=gcc cuda/tests/test_dit_audio > "$OUT/make_test.txt" 2>&1
}

build "" || fail "green build (see make_ptx.txt / make_test.txt)"
cp cuda/fc_cuda_ptx.h "$OUT/fc_cuda_ptx.h"
# Other kernels unchanged: proven on the SOURCES (git, BASE_REF). Their PTX cannot be compared:
# nvcc 11.4 emits different PTX for attention.cu from run to run.
if [ -n "${BASE_REF:-}" ]; then
    changed=$(git diff --name-only "$BASE_REF" HEAD -- cuda_kernels | grep -vE '/(dit_audio[a-z0-9_]*\.(cu|cuh)|Makefile)$')
    [ -z "$changed" ] || fail "kernel sources outside dit_audio changed: $changed"
    note "kernel sources changed since $BASE_REF: the dit_audio files only"
fi
# The header to commit: the base header's modules as they are, plus the new block.
{ sed '/^#endif \/\* FC_CUDA_PTX_H \*\//d' "$BASE_HEADER"
  awk '/^#define FC_PTX_HAVE_DIT_AUDIO/{on=1} on' cuda/fc_cuda_ptx.h; } > "$OUT/fc_cuda_ptx.commit.h"
note "commit header md5 $(md5sum "$OUT/fc_cuda_ptx.commit.h" | cut -d' ' -f1)"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/dit_audio.cubin" cuda_kernels/dit_audio.ptx \
    > "$OUT/ptxas.txt" 2>&1 || fail ptxas-dit-audio
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
if grep -q warning "$OUT/make_test.txt"; then note "gcc warnings: see make_test.txt"; fi

make CC=gcc test-dit-audio-ref > "$OUT/dit_audio_ref.txt" 2>&1 || fail "test-dit-audio-ref"
note "host: $(grep -h 'total' "$OUT/dit_audio_ref.txt" | tr -s ' ')"
if [ "$MODE" = build ]; then
    echo BUILT > "$OUT/BUILT"
    exit 0
fi

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
./cuda/tests/test_dit_audio > "$OUT/gate.txt" 2>&1
rc=$?
note "gate rc=$rc: $(grep -E 'total' "$OUT/gate.txt" | tr -s ' ')"
grep -E 'sgemm|blk4 k7' "$OUT/gate.txt" >> "$OUT/summary.txt"
[ "$rc" = 0 ] || fail "gate rc=$rc"

for red in 1 2 3 4 5 6; do
    build "-DFC_DA_RED=$red" || fail "red build $red"
    ./cuda/tests/test_dit_audio > "$OUT/red_$red.txt" 2>&1
    rrc=$?
    note "red $red rc=$rrc: $(grep -E 'FAIL\]' "$OUT/red_$red.txt" | tr -s ' ' | tr '\n' ';')"
    [ "$rrc" = 1 ] || fail "red $red did not fail (rc=$rrc)"
done

build "" || fail "restore build"
block() { awk '/^#define FC_PTX_HAVE_DIT_AUDIO/{on=1} on' "$1" > "$2"; }
block cuda/fc_cuda_ptx.h "$OUT/restored_block.h"
block "$OUT/fc_cuda_ptx.h" "$OUT/green_block.h"
cmp -s <(regs "$OUT/restored_block.h") <(regs "$OUT/green_block.h") || fail "restored dit_audio PTX differs"
note "restored dit_audio PTX matches the first build (up to nvcc register numbering)"
echo DONE > "$OUT/DONE"
