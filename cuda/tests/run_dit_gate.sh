#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_dit_gate.sh — DiT / VAE kernel gate on ONE die (CUDA 11.4, sm_37).
#
# 1. regenerates cuda/fc_cuda_ptx.h (make -C cuda_kernels); no kernel source outside audio_encoder
#    and dit_ops (and headers only they include) may differ from BASE_REF; the header
#    to commit (base modules + the new blocks) goes to <out>/fc_cuda_ptx.commit.h and, on DONE,
#    gzip + base64 into the log; ptxas -v for both (registers, stack frame, spills);
# 2. host tests: test-encoder-math, test-encoder-ref, test-dit-ref;
# 3. on the die (CUDA_VISIBLE_DEVICES from the scheduler): test_audio_encoder (the head-dim-64
#    attention and stem im2col unchanged), test_dit_ops, test_dit_gemm, test_dit_attn must
#    PASS; every red must FAIL: dit_ops.ptx with -DFC_DIT_RED=1..8, audio_encoder.ptx with
#    -DFC_ENC_RED=1..9 (each against the test that covers it), test_dit_gemm "red"; the clean
#    header is rebuilt and must match the first build. The green header is copied to <out>.
# The tree must be writable (it rebuilds cuda_kernels/*.ptx, cuda/fc_cuda_ptx.h and the tests).
#
#   BASE_REF=<commit> bash cuda/tests/run_dit_gate.sh <out dir> [build]
# Writes <out>/DONE (or BUILT for "build", which touches no GPU) or <out>/FAILED with the step;
# <out>/summary.txt has one line per step; <out>/metrics.txt the @assay lines of the green run.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
MODE=${2:-run}
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=/usr/local/cuda-11.4
rm -f "$OUT/DONE" "$OUT/BUILT" "$OUT/FAILED" "$OUT/summary.txt" "$OUT/metrics.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; echo "@assay done"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$FOUNDRY" || fail cd
BASE_REF=${BASE_REF:?the commit the branch starts from}
[ -f "$OUT/base_header.h" ] || cp cuda/fc_cuda_ptx.h "$OUT/base_header.h"

TESTS="cuda/tests/test_audio_encoder cuda/tests/test_dit_ops cuda/tests/test_dit_gemm cuda/tests/test_dit_attn"
NEW="AUDIO_ENCODER DIT_OPS"   # the modules this gate rebuilds
# Rebuild the named .ptx files (extra nvcc flags in $1), the embedded header and the GPU tests.
build() {
    local flags=$1; shift
    for p in "$@"; do rm -f "cuda_kernels/$p.ptx"; done
    rm -f $TESTS
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$flags" > "$OUT/make_ptx.txt" 2>&1 &&
        make USE_CUDA=1 CC=gcc $TESTS > "$OUT/make_test.txt" 2>&1
}

build "" audio_encoder dit_ops || fail "green build (see make_ptx.txt / make_test.txt)"
cp cuda/fc_cuda_ptx.h "$OUT/fc_cuda_ptx.h"
note "fc_cuda_ptx.h md5 $(md5sum cuda/fc_cuda_ptx.h | cut -d' ' -f1)"
strip_new() {
    awk '/^#define FC_PTX_HAVE_(AUDIO_ENCODER|DIT_OPS)/{skip=1}
         skip && /^    ;$/{skip=0; getline; next} !skip' "$1"
}
# nvcc 11.4 numbers virtual registers differently from run to run in some existing kernels,
# and names a template body's static __shared__ arrays after its temp file (tmpxft_<id>_):
# equal up to both is the same code.
regs() {
    sed -E 's/%(f|fd|r|rd|p|h|rs)[0-9]+/%\1#/g; s/%(f|fd|r|rd|p|h|rs)<[0-9]+>/%\1<#>/g;
            s/tmpxft_[0-9a-f]+_/tmpxft_#_/g' "$1"
}
strip_new cuda/fc_cuda_ptx.h > "$OUT/header_without_new.h"
strip_new "$OUT/base_header.h" > "$OUT/base_without_new.h"
# Other modules unchanged: proven on the SOURCES (git, BASE_REF), as nvcc 11.4 emits different
# PTX for attention.cu from run to run; the headers changed here must be ours alone.
changed=$(git diff --name-only "$BASE_REF" HEAD -- cuda_kernels |
    grep -vE '/((dit_[a-z0-9_]*|encoder_[a-z0-9_]*)\.(cuh|h)|audio_encoder\.cu|dit_ops\.cu|Makefile)$')
[ -z "$changed" ] || fail "kernel sources outside audio_encoder / dit_ops changed: $changed"
for h in $(git diff --name-only "$BASE_REF" HEAD -- 'cuda_kernels/*.h' 'cuda_kernels/*.cuh'); do
    users=$(grep -l "#include \"$(basename "$h")\"" cuda_kernels/*.cu cuda_kernels/*.cuh |
        grep -vE '/(audio_encoder|dit_ops)\.cu$|/(dit|encoder)_[a-z0-9_]*\.(cuh|h)$')
    [ -z "$users" ] || fail "$h is included by another module: $users"
done
note "kernel sources changed since $BASE_REF: audio_encoder / dit_ops and their headers only"
if cmp -s <(regs "$OUT/header_without_new.h") <(regs "$OUT/base_without_new.h"); then
    note "every other module's PTX equals the base header (up to nvcc register numbering)"
else
    note "other modules' PTX differs from the base header in" \
        "$(diff <(regs "$OUT/base_without_new.h") <(regs "$OUT/header_without_new.h") | grep -c '^[<>]')" \
        "lines (nvcc run to run); the commit header keeps the base's"
fi
# The header to commit: the base header's other modules as they are, the new blocks in place.
bash cuda/tests/ptx_header_assemble.sh "$OUT/base_header.h" cuda/fc_cuda_ptx.h "$NEW" \
    > "$OUT/fc_cuda_ptx.commit.h" || fail "assemble the commit header"
note "commit header md5 $(md5sum "$OUT/fc_cuda_ptx.commit.h" | cut -d' ' -f1)"
for m in audio_encoder dit_ops; do
    "$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/$m.cubin" "cuda_kernels/$m.ptx" > "$OUT/ptxas_$m.txt" 2>&1 ||
        fail "ptxas $m"
    grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas_$m.txt" >> "$OUT/summary.txt"
done
if grep -q warning "$OUT/make_test.txt"; then note "gcc warnings: see make_test.txt"; fi

for t in test-encoder-math test-encoder-ref test-dit-ref; do
    make CC=gcc "$t" > "$OUT/$t.txt" 2>&1 || { tail -30 "$OUT/$t.txt" >> "$OUT/summary.txt"; fail "$t"; }
done
note "host: $(grep -h 'total' "$OUT"/test-*.txt | tr -s ' ' | tr '\n' ';')"
if [ "$MODE" = build ]; then
    echo BUILT > "$OUT/BUILT"
    exit 0
fi

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
for t in $TESTS; do
    n=$(basename "$t")
    "./$t" > "$OUT/gate_$n.txt" 2>&1
    rc=$?
    note "gate $n rc=$rc: $(tail -1 "$OUT/gate_$n.txt")"
    grep -E '^FAIL' "$OUT/gate_$n.txt" >> "$OUT/summary.txt"
    grep '^@assay metric' "$OUT/gate_$n.txt" | tee -a "$OUT/metrics.txt"
    [ "$rc" = 0 ] || fail "gate $n rc=$rc"
done

# One red: rebuild module $1 with $2, run test $3 (args $4), it must exit 1.
red() {
    build "$2" "$1" || fail "red build $1 $2"
    "./cuda/tests/$3" ${4:-} > "$OUT/red_$1_$2.txt" 2>&1
    local rrc=$?
    note "red $1 $2 ($3 ${4:-}) rc=$rrc: $(grep -E '^FAIL|FAIL\]' "$OUT/red_$1_$2.txt" | head -3 | tr -s ' ' | tr '\n' ';')"
    [ "$rrc" = 1 ] || fail "red $1 $2 did not fail (rc=$rrc)"
}
for n in 1 2 3 4 5 6 8; do red dit_ops "-DFC_DIT_RED=$n" test_dit_ops quick; done
red dit_ops "-DFC_DIT_RED=7" test_dit_gemm quick
for n in 1 2 3 4 5; do red audio_encoder "-DFC_ENC_RED=$n" test_audio_encoder; done
for n in 3 9; do red audio_encoder "-DFC_ENC_RED=$n" test_dit_ops quick; done
for n in 4 6 7 8; do red audio_encoder "-DFC_ENC_RED=$n" test_dit_attn quick; done

build "" audio_encoder dit_ops || fail "restore build"
cmp -s <(regs cuda/fc_cuda_ptx.h) <(regs "$OUT/fc_cuda_ptx.h") || fail "restored header differs"
note "restored header matches (up to nvcc register numbering)"
./cuda/tests/test_dit_gemm red > "$OUT/red_gemm_check.txt" 2>&1
rrc=$?
note "red test_dit_gemm red rc=$rrc"
[ "$rrc" = 1 ] || fail "test_dit_gemm red did not fail"
# The new header blocks, gzip + base64, for the commit (ptx_header_assemble.sh <base> <them>).
echo "--- new header blocks (gzip, base64) ---"
bash cuda/tests/ptx_header_assemble.sh --blocks "$OUT/fc_cuda_ptx.commit.h" "$NEW" | gzip -9 | base64 -w0
echo
echo "--- end ---"
echo DONE > "$OUT/DONE"
echo "@assay done"
