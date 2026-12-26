#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Ingot through fc_cuda on one K80 die (scheduler job, --k80 1): the submodule's PTX and red PTX,
# the fc_cuda adapter tests (each must pass on the shipped PTX and fail on its red), the engram
# row access gather, then cuda/fc_cuda_ptx.h regenerated from source: the FC_PTX_INGOT_DECODE and
# FC_PTX_PLE_ENGRAM blocks must equal those built from CUT_SRC (an older tree's cuda_kernels/ and
# ingot/cuda/, e.g. before the submodule; without it, the checked-in header's), and a change
# planted in the submodule's kernels and q80r decoder must change both blocks.
#   [CUT_SRC=DIR] [SKIP_PTX=1] bash cuda/tests/k80_ingot_fc_check.sh OUT_DIR [FILE.ingot MODEL]
# Run from the foundry root (with the third_party/ingot submodule). MODEL: the source directory
# or file of FILE.ingot (test_ingot_cuda_fc_file, embedded PTX; skipped without it).
# OUT_DIR/result.txt has one line per check; OUT_DIR/DONE (all passed) or OUT_DIR/FAILED at the end.
set -u
out=$1 ingot_file=${2:-} model=${3:-}
mkdir -p "$out"
rm -f "$out/DONE" "$out/FAILED" "$out/result.txt"
export PATH=/usr/local/cuda-11.4/bin:$PATH
fails=0
note() { echo "$*" | tee -a "$out/result.txt"; }
# check NAME WANT CMD...: WANT is pass (rc 0) or fail (a red run: rc 1, the tests' own failure;
# rc 2 is a setup error and counts as BAD either way); the log goes to OUT_DIR/NAME.log
check() {
    local name=$1 want=$2
    shift 2
    "$@" > "$out/$name.log" 2>&1
    local rc=$?
    if { [ "$want" = pass ] && [ $rc -eq 0 ]; } || { [ "$want" = fail ] && [ $rc -eq 1 ]; }; then
        note "ok    $name (rc $rc, want $want)"
    else
        note "BAD   $name (rc $rc, want $want)"
        fails=$((fails + 1))
    fi
}
# block HEADER NAME: one module's embedded PTX block
block() { awk -v n="static const char FC_PTX_$2[] =" '$0 == n {on = 1} on {print} on && /^    ;$/ {exit}' "$1"; }

nvidia-smi --query-gpu=index,name,clocks.sm,clocks.applications.graphics --format=csv > "$out/clocks.txt" 2>&1
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} host $(hostname)" >> "$out/clocks.txt"

I=third_party/ingot/ingot/build B=build/ingot_fc
if ! { make -j1 -C third_party/ingot/ingot CC=gcc cuda cuda-red && make -j1 CC=gcc ingot-fc-gpu &&
       make -j1 CC=gcc USE_CUDA=1 cuda/tests/test_ple_q80r; } > "$out/build.log" 2>&1; then
    note "BAD   build (see build.log)"
    touch "$out/FAILED"
    exit 1
fi
note "ok    build"
mkdir -p build/test_data # the synthetic match file (test_ingot_cuda_fc_match)
check fc pass $B/test_ingot_cuda_fc $I/ingot_cuda.ptx
check fc_red fail $B/test_ingot_cuda_fc $I/red/ingot_cuda.ptx
check fc_match_batch pass $B/test_ingot_cuda_fc_match $I/ingot_cuda.ptx synthetic 6 batch
check fc_match_layer pass $B/test_ingot_cuda_fc_match $I/ingot_cuda.ptx synthetic 6 layer
check fc_match_embedded pass $B/test_ingot_cuda_fc_match embedded synthetic 6 layer
check fc_match_red fail $B/test_ingot_cuda_fc_match $I/red/ingot_cuda_nowait.ptx synthetic 0 layer
check ple_q80r pass cuda/tests/test_ple_q80r
if [ -n "$ingot_file" ] && [ -e "$ingot_file" ] && [ -e "$model" ]; then
    check fc_file_embedded pass $B/test_ingot_cuda_fc_file embedded "$ingot_file" "$model"
    # The red PTX breaks Q8_0 entries only: a red for a file with Q8_0 entries, information otherwise.
    $B/test_ingot_cuda_fc_file $I/red/ingot_cuda.ptx "$ingot_file" "$model" > "$out/fc_file_red.log" 2>&1
    note "info  fc_file_red rc $? ($(tail -1 "$out/fc_file_red.log"))"
else
    note "skip  fc_file (no FILE.ingot + MODEL given or found)"
fi

if [ -n "${SKIP_PTX:-}" ]; then
    note "skip  ptx (SKIP_PTX)"
    note "fails $fails"
    if [ $fails -eq 0 ]; then touch "$out/DONE"; else touch "$out/FAILED"; fi
    exit 0
fi
# The embedded PTX from source, then again with a planted change in the submodule's kernels.
# Both builds run in copies, so the tree's header is untouched.
regen() {
    local dir=$1
    rm -rf "$dir" && mkdir -p "$dir/cuda" "$dir/third_party/ingot/ingot" &&
    cp -Rp cuda_kernels "$dir/" && cp -Rp third_party/ingot/ingot/cuda "$dir/third_party/ingot/ingot/" &&
    rm -f "$dir"/cuda_kernels/*.ptx
}
# The reference blocks: built from CUT_SRC, or the checked-in header's
C=build/ptx_check/cut ref=cuda/fc_cuda_ptx.h
if [ -n "${CUT_SRC:-}" ]; then
    rm -rf $C && mkdir -p $C/cuda $C/ingot && cp -Rp "$CUT_SRC/cuda_kernels" $C/ &&
    cp -Rp "$CUT_SRC/ingot/cuda" $C/ingot/ && rm -f $C/cuda_kernels/*.ptx &&
    if make -j1 -C $C/cuda_kernels > "$out/ptx_cut.log" 2>&1; then
        ref=$C/cuda/fc_cuda_ptx.h
        cp $ref "$out/fc_cuda_ptx_cut.h"
        note "ok    ptx_cut build (reference: CUT_SRC)"
    else
        note "BAD   ptx_cut build (see ptx_cut.log)"
        fails=$((fails + 1))
    fi
fi
G=build/ptx_check/green R=build/ptx_check/red
if regen $G && make -j1 -C $G/cuda_kernels > "$out/ptx_green.log" 2>&1; then
    cp $G/cuda/fc_cuda_ptx.h "$out/fc_cuda_ptx.h"
    for m in INGOT_DECODE PLE_ENGRAM; do
        block $ref $m > "$out/ref_$m.txt"
        block $G/cuda/fc_cuda_ptx.h $m > "$out/green_$m.txt"
        if [ -s "$out/ref_$m.txt" ] && cmp -s "$out/ref_$m.txt" "$out/green_$m.txt"; then
            note "ok    ptx_$m byte-identical to the reference ($(wc -c < "$out/green_$m.txt") bytes)"
        else
            note "BAD   ptx_$m differs from the reference"
            fails=$((fails + 1))
        fi
        block cuda/fc_cuda_ptx.h $m > "$out/tree_$m.txt"
        if cmp -s "$out/tree_$m.txt" "$out/green_$m.txt"; then
            note "info  ptx_$m equals the checked-in header's"
        else
            note "info  ptx_$m differs from the checked-in header's (the header is stale)"
        fi
    done
    if cmp -s cuda/fc_cuda_ptx.h $G/cuda/fc_cuda_ptx.h; then
        note "info  whole header byte-identical to the checked-in one"
    else
        note "info  whole header differs: $(diff cuda/fc_cuda_ptx.h $G/cuda/fc_cuda_ptx.h | grep -c '^[<>]') lines"
    fi
    # Red: planted kernels in the submodule's copy; the green PTX is reused for everything else.
    regen $R && cp -p $G/cuda_kernels/*.ptx $R/cuda_kernels/ && sleep 1 &&
    printf '\nextern "C" __global__ void ingot_red_planted(int *p) { *p = 7; }\n' \
        >> $R/third_party/ingot/ingot/cuda/ingot_cuda_kernels.cu &&
    sed -i 's|^#endif /\* INGOT_Q80R_H \*/|#ifdef __CUDACC__\nextern "C" __global__ void ingot_q80r_red_planted(int *p) { *p = 7; }\n#endif\n&|' \
        $R/third_party/ingot/ingot/cuda/ingot_q80r.h
    if make -j1 -C $R/cuda_kernels > "$out/ptx_red.log" 2>&1; then
        for m in INGOT_DECODE PLE_ENGRAM; do
            block $R/cuda/fc_cuda_ptx.h $m > "$out/red_$m.txt"
            if [ -s "$out/red_$m.txt" ] && ! cmp -s "$out/green_$m.txt" "$out/red_$m.txt"; then
                note "ok    ptx_red_$m: the planted change shows"
            else
                note "BAD   ptx_red_$m: the planted change does not show"
                fails=$((fails + 1))
            fi
        done
    else
        note "BAD   ptx_red build (see ptx_red.log)"
        fails=$((fails + 1))
    fi
else
    note "BAD   ptx_green build (see ptx_green.log)"
    fails=$((fails + 1))
fi
rm -rf build/ptx_check
note "fails $fails"
if [ $fails -eq 0 ]; then touch "$out/DONE"; else touch "$out/FAILED"; fi
