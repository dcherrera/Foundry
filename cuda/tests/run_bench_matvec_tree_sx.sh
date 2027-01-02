#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2027 David (Corey) Herrera
#
# run_bench_matvec_tree_sx.sh — build and run cuda/tests/bench_matvec_tree_sx.cu (the tree matvec with x staged in
# shared vs as shipped) on a box with nvcc 11.4, ONE die (CUDA_VISIBLE_DEVICES from the caller).
#   bash cuda/tests/run_bench_matvec_tree_sx.sh <out dir>
# Writes <out>/summary.txt, <out>/ptxas.txt and <out>/DONE or <out>/FAILED.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=${CUDA:-/usr/local/cuda-11.4}
cd "$FOUNDRY" || exit 1
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" | tee -a "$OUT/summary.txt"; echo "$1" > "$OUT/FAILED"; exit 1; }
echo "foundry $(git rev-parse --short HEAD 2>/dev/null), die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" |
    tee "$OUT/summary.txt"
"$CUDA/bin/nvcc" -O3 -arch=sm_37 -ccbin "${HOST_CC:-gcc-11}" -std=c++14 -isystem cuda_kernels/nvcc_shim -Xptxas -v \
    -o "$OUT/bench_matvec_tree_sx" cuda/tests/bench_matvec_tree_sx.cu > "$OUT/ptxas.txt" 2>&1 ||
    { tail -30 "$OUT/ptxas.txt"; fail nvcc; }
grep -E 'Function properties|Used|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"
"$OUT/bench_matvec_tree_sx" >> "$OUT/summary.txt" 2>&1 || fail "bench (a variant differs or a call failed)"
echo DONE > "$OUT/DONE"
