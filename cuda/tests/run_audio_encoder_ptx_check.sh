#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_audio_encoder_ptx_check.sh — is cuda/fc_cuda_ptx.h's AUDIO_ENCODER block what nvcc 11.4 builds
# from the current sources? On ONE die (CUDA_VISIBLE_DEVICES from the caller), sm_37.
#
# 1. rebuilds audio_encoder.ptx twice and makes each its header block; nvcc names internal symbols
#    after its per-run temp file (tmpxft_<8 hex>_<8 hex>), so blocks are compared with that id
#    masked: run 1 vs run 2, then the rebuild vs the committed block. The masked compare can fail:
#    the committed block with one PTX line changed must differ;
# 2. host tests: test-encoder-math, test-encoder-ref;
# 3. test-audio-encoder (each kernel bit-exact against its C reference at the model's shapes) on
#    the die with the committed header, then with the rebuilt block spliced in: both must PASS.
#
#   bash cuda/tests/run_audio_encoder_ptx_check.sh <out dir>
# Writes <out>/DONE or <out>/FAILED; <out>/summary.txt; <out>/fc_cuda_ptx.rebuilt.h is the committed
# header with only the AUDIO_ENCODER block replaced (to commit when the masked compare differs).
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
CUDA=/usr/local/cuda-11.4
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$FOUNDRY" || fail cd
note "foundry $(git rev-parse --short HEAD 2>/dev/null)"
cp cuda/fc_cuda_ptx.h "$OUT/committed.h"

block() { awk '/^#define FC_PTX_HAVE_AUDIO_ENCODER 1/{s=1} s&&/^#define FC_PTX_HAVE_/&&!/AUDIO_ENCODER/{s=0} s' "$1"; }
mask() { sed -E 's/tmpxft_[0-9a-f]{8}_[0-9a-f]{8}/tmpxft_X/g'; }
# audio_encoder.ptx -> its header block (the cuda_kernels/Makefile embedding) in $1.
rebuild() {
    rm -f cuda_kernels/audio_encoder.ptx
    make -C cuda_kernels NVCC="$CUDA/bin/nvcc" audio_encoder.ptx > "$OUT/make_ptx.txt" 2>&1 || return 1
    { echo '#define FC_PTX_HAVE_AUDIO_ENCODER 1'
      echo 'static const char FC_PTX_AUDIO_ENCODER[] ='
      sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$/\\n"/' cuda_kernels/audio_encoder.ptx
      echo '    ;'
      echo ''; } > "$1"
}
build_test() {
    rm -f cuda/tests/test_audio_encoder
    make USE_CUDA=1 CC=gcc cuda/tests/test_audio_encoder > "$OUT/make_test.txt" 2>&1
}

block "$OUT/committed.h" > "$OUT/block.committed.h"
[ -s "$OUT/block.committed.h" ] || fail "no AUDIO_ENCODER block in the committed header"
rebuild "$OUT/block.run1.h" || fail "nvcc run 1"
rebuild "$OUT/block.run2.h" || fail "nvcc run 2"
raw12=$(diff "$OUT/block.run1.h" "$OUT/block.run2.h" | grep -c '^[<>]')
cmp -s <(mask < "$OUT/block.run1.h") <(mask < "$OUT/block.run2.h") || fail "nvcc runs 1 and 2 differ with tmpxft masked"
note "nvcc run 1 vs run 2: $raw12 raw diff lines, identical with tmpxft masked"
awk 'NR == 40 { $0 = $0 "x" } 1' "$OUT/block.committed.h" > "$OUT/block.red.h"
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
awk -v blk="$OUT/block.run1.h" '
    /^#define FC_PTX_HAVE_AUDIO_ENCODER 1/ { while ((getline l < blk) > 0) print l; skip = 1; next }
    skip && /^#define FC_PTX_HAVE_/ { skip = 0 }
    !skip' "$OUT/committed.h" > "$OUT/fc_cuda_ptx.rebuilt.h"
other() { awk '/^#define FC_PTX_HAVE_AUDIO_ENCODER 1/{s=1;next} s&&/^#define FC_PTX_HAVE_/{s=0} !s' "$1" |
    md5sum | cut -d' ' -f1; }
[ "$(other "$OUT/committed.h")" = "$(other "$OUT/fc_cuda_ptx.rebuilt.h")" ] || fail "the splice changed other modules"
"$CUDA/bin/ptxas" -arch=sm_37 -v -o "$OUT/audio_encoder.cubin" cuda_kernels/audio_encoder.ptx > "$OUT/ptxas.txt" 2>&1 ||
    fail ptxas
grep -E 'Compiling|Used|stack frame|spill' "$OUT/ptxas.txt" >> "$OUT/summary.txt"

for t in encoder-math encoder-ref; do
    make CC=gcc test-$t > "$OUT/$t.txt" 2>&1 || { tail -30 "$OUT/$t.txt" >> "$OUT/summary.txt"; fail "test-$t"; }
done
note "host: $(grep -h 'total' "$OUT/encoder-math.txt" "$OUT/encoder-ref.txt" | tr -s ' ' | tr '\n' ';')"

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
for h in committed rebuilt; do
    src=$OUT/committed.h
    [ $h = committed ] || src=$OUT/fc_cuda_ptx.rebuilt.h
    cp "$src" cuda/fc_cuda_ptx.h
    build_test || fail "$h test build"
    ./cuda/tests/test_audio_encoder > "$OUT/gate.$h.txt" 2>&1
    rc=$?
    note "$h header: test-audio-encoder rc=$rc: $(grep -E 'total' "$OUT/gate.$h.txt" | tr -s ' ')"
    [ "$rc" = 0 ] ||
        { grep -E "FAIL|mismatch|differ" "$OUT/gate.$h.txt" | head -20 >> "$OUT/summary.txt"; fail "$h header gate"; }
done
cp "$OUT/committed.h" cuda/fc_cuda_ptx.h
note "stale=$stale"
echo DONE > "$OUT/DONE"
