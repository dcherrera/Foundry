#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_rife_gate.sh — frame-interpolation kernel gate on ONE die (CUDA 11.4, sm_37).
#
# 1. regenerates cuda/fc_cuda_ptx.h (make -C cuda_kernels); every module the tree's header
#    holds, but the ones in NEW (rife_ops), must come out equal (up to nvcc register numbering),
#    or this branch changes no kernel source but rife_* against origin/main (the block was stale
#    on main already: noted, kept as committed). The header to commit (the other modules as they
#    are + the NEW blocks) goes to <out>/fc_cuda_ptx.commit.h and, on DONE, the NEW blocks gzip +
#    base64 into the log; ptxas -v for rife_ops (registers, stack frame, spills);
# 2. host: test-encoder-math, test-rife-ref and its mutants (cuda/tests/rife_ref_mutants.sh); skipped in
#    "die" mode, for a GPU host that only drives the die (step 2 then runs on a CPU box);
# 3. on the die (CUDA_VISIBLE_DEVICES from the scheduler): test_rife_ops must PASS; every red
#    must FAIL: rife_ops.ptx with -DFC_RIFE_RED=1..13 against test_rife_ops quick; the clean
#    header is rebuilt and must match the first build.
# The tree must be writable (it rebuilds cuda_kernels/*.ptx, cuda/fc_cuda_ptx.h and the test).
#
#   bash cuda/tests/run_rife_gate.sh <out dir> [run|die|build]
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

TEST=cuda/tests/test_rife_ops
NEW="RIFE_OPS"
# Rebuild the named .ptx files (extra nvcc flags in $1), the embedded header and the GPU test.
build() {
    local flags=$1; shift
    for p in "$@"; do rm -f "cuda_kernels/$p.ptx"; done
    rm -f $TEST
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" NVCCFLAGS_EXTRA="$flags" > "$OUT/make_ptx.txt" 2>&1 &&
        make USE_CUDA=1 CC=gcc $TEST > "$OUT/make_test.txt" 2>&1
}
# The block of module $2 (upper case) in header $1: its #define line through its closing "    ;".
block() { awk -v m="#define FC_PTX_HAVE_$2 1" '$0 == m {on=1} on {print} on && /^    ;$/ {exit}' "$1"; }
# nvcc 11.4 numbers virtual registers and names its temp files (tmpxft_<id>_<id> in internal symbols)
# differently from run to run: equal up to those is the same code.
regs() { sed -E 's/%(f|fd|r|rd|p|h|rs)[0-9]+/%\1#/g; s/%(f|fd|r|rd|p|h|rs)<[0-9]+>/%\1<#>/g; s/tmpxft_[0-9a-f]+_[0-9a-f]+/tmpxft_#/g'; }
# 0 when this branch changes no kernel source but rife_* against origin/main: in cuda_kernels/Makefile only
# comments, rife_ops added to KERNELS and the rife_ops.ptx dependency line.
only_rife_sources() {
    git rev-parse -q --verify origin/main > /dev/null || return 1
    git diff --quiet origin/main HEAD -- cuda_kernels ':(exclude)cuda_kernels/rife_*' ':(exclude)cuda_kernels/Makefile' ||
        return 1
    local d
    d=$(git diff -U0 origin/main HEAD -- cuda_kernels/Makefile | grep -E '^[-+][^-+]')
    [ -z "$(grep -v -E '^[-+]#|^\+rife_ops\.ptx:|^[-+]KERNELS = ' <<< "$d")" ] || return 1
    [ "$(grep -E '^[-+]KERNELS = ' <<< "$d" | sed -E 's/^[-+]KERNELS = //' | tr ' ' '\n' | sort | uniq -u)" = rife_ops ]
}

build "" rife_ops || fail "green build (see make_ptx.txt / make_test.txt)"
cp cuda/fc_cuda_ptx.h "$OUT/fc_cuda_ptx.h"
note "fc_cuda_ptx.h md5 $(md5sum cuda/fc_cuda_ptx.h | cut -d' ' -f1)"
mods=$(sed -n 's/^#define FC_PTX_HAVE_\([A-Z0-9_]*\) 1$/\1/p' "$OUT/base_header.h" | grep -vxF -f <(tr ' ' '\n' <<< "$NEW"))
for m in $mods; do
    if ! cmp -s <(block "$OUT/base_header.h" "$m") <(block cuda/fc_cuda_ptx.h "$m"); then
        if cmp -s <(block "$OUT/base_header.h" "$m" | regs) <(block cuda/fc_cuda_ptx.h "$m" | regs); then
            note "module $m identical up to nvcc register numbering and temp-file ids"
        elif only_rife_sources; then
            note "module $m: committed block predates main's sources (no source of it changed here); kept"
        else
            fail "module $m's PTX changed"
        fi
    fi
done
note "other modules unchanged: $(echo $mods | wc -w)"
: > "$OUT/new_blocks.h"
for m in $NEW; do
    block cuda/fc_cuda_ptx.h "$m" > "$OUT/block_$m.h"
    [ -s "$OUT/block_$m.h" ] || fail "no $m block in the header"
    { cat "$OUT/block_$m.h"; echo; } >> "$OUT/new_blocks.h"
done
# The header to commit: the base header's other modules as they are, plus the NEW blocks.
{ for m in $NEW; do echo "$m"; done > "$OUT/new.txt"
  awk -v list="$OUT/new.txt" 'BEGIN { while ((getline l < list) > 0) skip["#define FC_PTX_HAVE_" l " 1"] = 1 }
       $0 in skip {on=1} on {if (/^    ;$/) {on=0; getline}; next} /^#endif \/\* FC_CUDA_PTX_H \*\//{next} {print}' \
      "$OUT/base_header.h"
  cat "$OUT/new_blocks.h"; echo '#endif /* FC_CUDA_PTX_H */'; } > "$OUT/fc_cuda_ptx.commit.h"
note "commit header md5 $(md5sum "$OUT/fc_cuda_ptx.commit.h" | cut -d' ' -f1)"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/rife_ops.cubin" cuda_kernels/rife_ops.ptx > "$OUT/ptxas.txt" 2>&1 ||
    fail "ptxas rife_ops"
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
if grep -q warning "$OUT/make_test.txt"; then note "gcc warnings: see make_test.txt"; fi

if [ "$MODE" != die ]; then
    for t in test-encoder-math test-rife-ref; do
        make CC=gcc "$t" > "$OUT/$t.txt" 2>&1 || { tail -30 "$OUT/$t.txt" >> "$OUT/summary.txt"; fail "$t"; }
        note "host $t: $(tail -1 "$OUT/$t.txt")"
    done
    bash cuda/tests/rife_ref_mutants.sh > "$OUT/rife_ref_mutants.txt" 2>&1 || fail "rife_ref_mutants"
    note "host rife_ref_mutants: $(tail -1 "$OUT/rife_ref_mutants.txt")"
fi
if [ "$MODE" = build ]; then
    echo BUILT > "$OUT/BUILT"
    exit 0
fi

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
./$TEST > "$OUT/gate_test_rife_ops.txt" 2>&1
rc=$?
note "gate test_rife_ops rc=$rc: $(tail -1 "$OUT/gate_test_rife_ops.txt")"
grep -E '^FAIL|of the bound' "$OUT/gate_test_rife_ops.txt" >> "$OUT/summary.txt"
grep '^@assay metric' "$OUT/gate_test_rife_ops.txt" | tee -a "$OUT/metrics.txt"
[ "$rc" = 0 ] || fail "gate test_rife_ops rc=$rc"

for n in 1 2 3 4 5 6 7 8 9 10 11 12 13; do
    build "-DFC_RIFE_RED=$n" rife_ops || fail "red build $n"
    ./$TEST quick > "$OUT/red_$n.txt" 2>&1
    rrc=$?
    note "red FC_RIFE_RED=$n rc=$rrc: $(grep -E '^FAIL' "$OUT/red_$n.txt" | head -2 | tr -s ' ' | tr '\n' ';')"
    [ "$rrc" = 1 ] || fail "red $n did not fail (rc=$rrc)"
done

build "" rife_ops || fail "restore build"
cmp -s <(regs < cuda/fc_cuda_ptx.h) <(regs < "$OUT/fc_cuda_ptx.h") || fail "restored header differs"
note "restored header matches (up to nvcc register numbering)"
echo "--- new header blocks (gzip, base64) ---"
gzip -9 < "$OUT/new_blocks.h" | base64 -w0
echo
echo "--- end ---"
echo DONE > "$OUT/DONE"
echo "@assay done"
