#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_vocoder_gate.sh — vocoder (TTS) kernel gate on ONE die (CUDA 11.4, sm_37).
#
# 1. regenerates cuda/fc_cuda_ptx.h (make -C cuda_kernels); every kernel source but vocoder_*
#    must be unchanged since BASE_REF (default: the merge base with origin/main; their PTX is
#    compared for information only: nvcc 11.4 varies attention.cu run to run); ptxas -v for
#    vocoder_ops (registers, stack frame, spills);
# 1b. vocoder_ops.cu preprocesses from a copy of cuda_kernels/ alone (as consumers build it);
# 2. host tests: test-vocoder-math, test-vocoder-ref, test-vocoder-aux-ref, test-vocoder-codec-ref;
# 3. on the die (CUDA_VISIBLE_DEVICES from the scheduler): test_vocoder_ops, test_vocoder_seq
#    test_vocoder_aux and test_vocoder_codec must PASS; vocoder_ops.ptx rebuilt with -DFC_VOC_RED=1..6
#    must fail test_vocoder_ops, 7..11 and 18 test_vocoder_seq, 12..17 test_vocoder_aux, 19..25
#    test_vocoder_codec; the clean
#    header is rebuilt and must match the first build. The green header is copied to <out>,
#    and <out>/fc_cuda_ptx.commit.h is the one to commit (the base header's modules as they
#    are, plus the new blocks).
# The tree must be writable (it rebuilds cuda_kernels/*.ptx, cuda/fc_cuda_ptx.h and the tests).
#
#   bash cuda/tests/run_vocoder_gate.sh <out dir> [build]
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
[ -f "$OUT/base_header.h" ] || cp cuda/fc_cuda_ptx.h "$OUT/base_header.h"

TESTS="cuda/tests/test_vocoder_ops cuda/tests/test_vocoder_seq cuda/tests/test_vocoder_aux cuda/tests/test_vocoder_codec"
# Rebuild the named .ptx files (extra nvcc flags in $1), the embedded header and the GPU tests
# ($BUILD_TESTS: all of them unless a red names its one test).
build() {
    local flags=$1; shift
    local tests=${BUILD_TESTS:-$TESTS}
    for p in "$@"; do rm -f "cuda_kernels/$p.ptx"; done
    rm -f $TESTS
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$flags" > "$OUT/make_ptx.txt" 2>&1 &&
        make USE_CUDA=1 CC=gcc $tests > "$OUT/make_test.txt" 2>&1
}

# The kernels build from cuda_kernels/ alone (a consumer copies just that directory):
# make must find every prerequisite of vocoder_ops.ptx and nvcc must preprocess it there.
rm -rf "$OUT/kcopy" && cp -R cuda_kernels "$OUT/kcopy" && rm -f "$OUT/kcopy"/*.ptx || fail "copy cuda_kernels"
make -C "$OUT/kcopy" -n NVCC="$CUDA/bin/nvcc" vocoder_ops.ptx > "$OUT/iso.txt" 2>&1 &&
    iso_cmd=$(grep -- '-o vocoder_ops.ptx' "$OUT/iso.txt") && iso_cmd=${iso_cmd/ -ptx / -E } &&
    iso_cmd=${iso_cmd/-o vocoder_ops.ptx/-o /dev/null} &&
    (cd "$OUT/kcopy" && eval "$iso_cmd") >> "$OUT/iso.txt" 2>&1 ||
    { tail -5 "$OUT/iso.txt" >> "$OUT/summary.txt"; fail "vocoder_ops.cu needs files outside cuda_kernels/"; }
rm -rf "$OUT/kcopy"
note "vocoder_ops builds from cuda_kernels/ alone"
build "" vocoder_ops || fail "green build (see make_ptx.txt / make_test.txt)"
cp cuda/fc_cuda_ptx.h "$OUT/fc_cuda_ptx.h"
note "fc_cuda_ptx.h md5 $(md5sum cuda/fc_cuda_ptx.h | cut -d' ' -f1)"
strip_new() {
    awk '/^#define FC_PTX_HAVE_(VOCODER_OPS)/{skip=1}
         skip && /^    ;$/{skip=0; getline; next} !skip' "$1"
}
strip_new cuda/fc_cuda_ptx.h > "$OUT/header_without_new.h"
strip_new "$OUT/base_header.h" > "$OUT/base_without_new.h"
# nvcc 11.4 numbers virtual registers differently from run to run in some existing kernels:
# equal up to register numbering is the same code.
regs() { sed -E 's/%(f|fd|r|rd|p|h|rs)[0-9]+/%\1#/g; s/%(f|fd|r|rd|p|h|rs)<[0-9]+>/%\1<#>/g' "$1"; }
# Other modules unchanged: proven on the sources (nvcc 11.4 emits different PTX for attention.cu
# from run to run, so their PTX is compared for information only). BASE_REF (default: the merge
# base with origin/main): no kernel source outside vocoder_* may differ (cuda_kernels/Makefile
# may: it lists the module).
BASE_REF=${BASE_REF:-$(git merge-base HEAD origin/main 2>/dev/null)}
[ -n "$BASE_REF" ] || fail "no BASE_REF (and no origin/main to take the merge base with)"
changed=$(git diff --name-only "$BASE_REF" HEAD -- cuda_kernels third_party/ingot |
          grep -v -E '^cuda_kernels/(vocoder_[^/]*|Makefile)$' | tr '\n' ' ')
[ -z "$changed" ] || fail "kernel sources outside vocoder_* changed since $BASE_REF: $changed"
note "kernel sources changed since $(git rev-parse --short "$BASE_REF"): vocoder_* only"
if cmp -s "$OUT/header_without_new.h" "$OUT/base_without_new.h"; then
    note "every other module's PTX byte-identical to the base header"
elif cmp -s <(regs "$OUT/header_without_new.h") <(regs "$OUT/base_without_new.h"); then
    note "every other module's PTX identical up to nvcc register numbering"
else
    note "other modules' PTX differs from the base header (nvcc run-to-run; sources unchanged)"
fi
# The header to commit: the base header's modules as they are, the vocoder_ops block from this build.
bash cuda/tests/ptx_header_assemble.sh "$OUT/base_header.h" cuda/fc_cuda_ptx.h VOCODER_OPS \
    > "$OUT/fc_cuda_ptx.commit.h" || fail "assemble the commit header"
have() { grep -E '^#define FC_PTX_HAVE_' "$1" | sort; }
[ -z "$(have "$OUT/fc_cuda_ptx.commit.h" | uniq -d)" ] || fail "commit header defines a module twice"
cmp -s <(have "$OUT/fc_cuda_ptx.commit.h") <(have cuda/fc_cuda_ptx.h) ||
    fail "commit header's modules differ from the regenerated header's"
note "commit header md5 $(md5sum "$OUT/fc_cuda_ptx.commit.h" | cut -d' ' -f1)"
# The tree's header (as checked out) against this build, vocoder_ops block only.
vblock() { awk '/^#define FC_PTX_HAVE_VOCODER_OPS/{on=1} on{print; if (/^    ;$/) exit}' "$1"; }
if cmp -s <(vblock "$OUT/base_header.h" | regs /dev/stdin) <(vblock cuda/fc_cuda_ptx.h | regs /dev/stdin); then
    note "the tree's vocoder_ops block matches this build (up to nvcc register numbering)"
else
    note "the tree's vocoder_ops block differs from this build: commit fc_cuda_ptx.commit.h"
fi
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/vocoder_ops.cubin" cuda_kernels/vocoder_ops.ptx \
    > "$OUT/ptxas_vocoder_ops.txt" 2>&1 || fail "ptxas vocoder_ops"
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas_vocoder_ops.txt" >> "$OUT/summary.txt"
if grep -q warning "$OUT/make_test.txt"; then note "gcc warnings: see make_test.txt"; fi

for t in test-vocoder-math test-vocoder-ref test-vocoder-aux-ref test-vocoder-codec-ref; do
    make CC=gcc "$t" > "$OUT/$t.txt" 2>&1 || fail "$t"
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
    note "gate $n rc=$rc: $(grep -E 'total' "$OUT/gate_$n.txt" | tr -s ' ')"
    grep -E 'FAIL\]|first mismatch' "$OUT/gate_$n.txt" >> "$OUT/summary.txt"
    grep '^@assay metric' "$OUT/gate_$n.txt" | tee -a "$OUT/metrics.txt"
    [ "$rc" = 0 ] || fail "gate $n rc=$rc"
done

# One red: rebuild vocoder_ops with -DFC_VOC_RED=$1, run test $2, it must exit 1.
red() {
    BUILD_TESTS="cuda/tests/$2" build "-DFC_VOC_RED=$1" vocoder_ops || fail "red build $1"
    "./cuda/tests/$2" > "$OUT/red_$1.txt" 2>&1
    local rrc=$?
    note "red $1 ($2) rc=$rrc: $(grep -E 'FAIL\]' "$OUT/red_$1.txt" | head -3 | tr -s ' ' | tr '\n' ';')"
    [ "$rrc" = 1 ] || fail "red $1 did not fail (rc=$rrc)"
}
for n in 1 2 3 4 5 6; do red "$n" test_vocoder_ops; done
for n in 7 8 9 10 11 18; do red "$n" test_vocoder_seq; done
for n in 12 13 14 15 16 17; do red "$n" test_vocoder_aux; done
for n in 19 20 21 22 23 24 25; do red "$n" test_vocoder_codec; done

build "" vocoder_ops || fail "restore build"
cmp -s <(vblock cuda/fc_cuda_ptx.h | regs /dev/stdin) <(vblock "$OUT/fc_cuda_ptx.h" | regs /dev/stdin) ||
    fail "restored vocoder_ops block differs"
note "restored vocoder_ops block matches (up to nvcc register numbering)"
echo DONE > "$OUT/DONE"
echo "@assay done"
