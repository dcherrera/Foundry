#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_inkling_moe_nvfp4.sh — Inkling-2-Mini on p150, plan 1.1 (gate G2) + 1.2 (epilogue) + 1.3 (MXFP8 experts)
#   on the card host: build the stock bf16 rtriad (the reference arm), rtriad_nvfp4, its two NVFP4 and two MXFP8
#   red builds and its Float32-output control, the card binary, probe the cores, run the NVFP4 pass and the
#   --mxfp8 pass, probe again, and check every core is idle. The caller holds the card (a scheduler --tt job); this script takes none.
#
#   OUT=<dir> FD=<foundry checkout> PROG=<dir> [CORE_INDEX=75] [PROBE_CORES=all] bash run_inkling_moe_nvfp4.sh
#
# Result: $OUT/result.txt (ALLDONE last), $OUT/moe.txt and $OUT/moe_mx.txt the full card logs.
# status: new 2026-12-16.  issues: none known.  todo: none.
set -u
FD=${FD:?foundry checkout}
OUT=${OUT:?output directory}
PROG=${PROG:?program directory}
CORE_INDEX=${CORE_INDEX:-75}
PROBE_CORES=${PROBE_CORES:-all}
K=$FD/tt/kernels
T=$FD/tt/tools/build/ft_tt_core
rm -rf "$OUT"; mkdir -p "$OUT" "$PROG"
RES=$OUT/result.txt; : > "$RES"
say () { echo "$@" >> "$RES"; }
stop () { say "$@"; say ALLDONE; exit 1; }
say "=== Inkling NVFP4 expert matmul, gate G2 (plan 1.1)  $(date -Is)"

build () { # name reader-ct compute-ct writer-ct cbtable defines
  rm -rf "$PROG/$1"
  RELOCATE_KERNEL_TEXT=1 READER_CTARGS=$2 COMPUTE_CTARGS=$3 WRITER_CTARGS=$4 KERNEL_DEFINES="$6" \
    CB_TABLE=$K/cb_tables/$5.cbtable \
    bash "$FD/tt/build_tensix_program.sh" "$K/resident_matmul_reader.c" "$K/resident_matmul_compute.c" \
    "$K/resident_matmul_writer.c" "$PROG/$1" > "$OUT/build_$1.log" 2>&1
  local rc=$?
  say "program $1 rc=$rc $(ls "$PROG/$1"/*.elf 2>/dev/null | wc -l) elf"
  [ $rc = 0 ] || { tail -12 "$OUT/build_$1.log" | sed 's/^/   /' >> "$RES"; stop "PROGRAM BUILD FAILED"; }
}
NV="-DFT_RTRIAD_MOE=1 -DFT_RTRIAD_NVFP4=1"
build rtriad 0,1,2048,2048,1 0,1,16,1 16,2048,1 matmul_float16b ""
build rtriad_nvfp4 0,1,2048,576,1 0,1,16,1 16,2048,1 matmul_nvfp4 "$NV"
build rtriad_nvfp4_lutred 0,1,2048,576,1 0,1,16,1 16,2048,1 matmul_nvfp4 "$NV -DFT_E2M1_LUT_RED"
build rtriad_nvfp4_scalered 0,1,2048,576,1 0,1,16,1 16,2048,1 matmul_nvfp4 "$NV -DFT_NVFP4_DECODE_RED_SCALE"
build rtriad_nvfp4_mxrebias 0,1,2048,576,1 0,1,16,1 16,2048,1 matmul_nvfp4 "$NV -DFT_MXFP8_DECODE_RED_REBIAS"
build rtriad_nvfp4_mxsubnorm 0,1,2048,576,1 0,1,16,1 16,2048,1 matmul_nvfp4 "$NV -DFT_MXFP8_DECODE_RED_SUBNORMAL"
# plan 1.2's control: the same program packing Float32 (the card's own gate / up sums for the epilogue gate).
build rtriad_nvfp4_f32out 0,1,2048,576,1 0,1,16,1 16,4096,1 matmul_nvfp4_f32out "$NV"
for r in rtriad_nvfp4_lutred rtriad_nvfp4_scalered rtriad_nvfp4_mxrebias rtriad_nvfp4_mxsubnorm; do
  cmp -s "$PROG/rtriad_nvfp4/trisc1.elf" "$PROG/$r/trisc1.elf" && stop "RED BUILD $r IDENTICAL TO THE REAL ONE"
done
for f in fw_brisc.elf fw_ncrisc.elf fw_trisc0.elf fw_trisc1.elf fw_trisc2.elf; do
  cmp -s "$PROG/rtriad/$f" "$PROG/rtriad_nvfp4/$f" || say "FIRMWARE DIFFERS: $f"
done
grep -h "text=" "$OUT"/build_rtriad_nvfp4.log | sed 's/^/   /' >> "$RES"
# ft_tt_core's health probe runs its own vector_add triad (the builder's default program).
rm -rf "$PROG/vector_add"
bash "$FD/tt/build_tensix_program.sh" "$K/vector_add_reader.c" "$K/vector_add_compute.c" "$K/vector_add_writer.c" \
  "$PROG/vector_add" > "$OUT/build_vector_add.log" 2>&1 || stop "VECTOR_ADD BUILD FAILED"

cd "$FD/tt/tests" && rm -rf build-inkmoe && make -f Makefile.inkmoe PHASE1B=1 all > "$OUT/test_build.log" 2>&1 ||
  stop "TEST BUILD FAILED"
make -C "$FD/tt/tools" PHASE1B=1 -j2 > "$OUT/tools.log" 2>&1 || stop "TOOLS DID NOT BUILD"
cc -std=c99 -O2 -I.. test_inkling_swiglu_model.c -lm -o build-inkmoe/test_inkling_swiglu_model > "$OUT/model_build.log" 2>&1 ||
  stop "EPILOGUE MODEL TEST DID NOT BUILD"
./build-inkmoe/test_inkling_swiglu_model > "$OUT/model.txt" 2>&1
say "epilogue model test rc=$? $(tail -1 "$OUT/model.txt")"
grep -a "FAIL" "$OUT/model.txt" | sed "s/^/   /" >> "$RES"

VA="--program $PROG/vector_add --i-know-this-must-be-a-vector-add-triad"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_before.txt" 2>&1
say "cores before: $(grep -a '^probe:' "$OUT/cores_before.txt" | tail -1)"
FT_TT_EPILOGUE_DUMP=$OUT/probe FT_TT_DRIVER=udrv FT_TT_FIRMWARE_DIR=$PROG/rtriad FT_TT_TENSIX_INDEX=$CORE_INDEX \
  timeout 1500 ./build-inkmoe/test_inkling_moe_nvfp4 "$PROG/rtriad" "$PROG/rtriad_nvfp4" \
  "$PROG/rtriad_nvfp4_lutred" "$PROG/rtriad_nvfp4_scalered" "$PROG/rtriad_nvfp4_f32out" > "$OUT/moe.txt" 2>&1
say "moe rc=$?"
grep -a "ok \|FAIL\|PRICE\|EPILOGUE\|PACKER\|MODEL\|DIAG\|^==\|^--\|checks," "$OUT/moe.txt" | cut -c1-260 | sed 's/^/   /' >> "$RES"
FT_TT_EPILOGUE_DUMP=$OUT/probe_mx FT_TT_DRIVER=udrv FT_TT_FIRMWARE_DIR=$PROG/rtriad FT_TT_TENSIX_INDEX=$CORE_INDEX \
  timeout 1500 ./build-inkmoe/test_inkling_moe_nvfp4 --mxfp8 "$PROG/rtriad" "$PROG/rtriad_nvfp4" \
  "$PROG/rtriad_nvfp4_mxrebias" "$PROG/rtriad_nvfp4_mxsubnorm" "$PROG/rtriad_nvfp4_f32out" > "$OUT/moe_mx.txt" 2>&1
say "moe --mxfp8 rc=$?"
grep -a "ok \|FAIL\|PRICE\|EPILOGUE\|PACKER\|MODEL\|DIAG\|^==\|^--\|checks," "$OUT/moe_mx.txt" | cut -c1-260 | sed 's/^/   /' >> "$RES"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_after.txt" 2>&1
say "cores after: $(grep -a '^probe:' "$OUT/cores_after.txt" | tail -1)"
FT_TT_DRIVER=udrv "$T" status all --driver udrv > "$OUT/status_after.txt" 2>&1
say "status all: $(tail -3 "$OUT/status_after.txt" | tr '\n' ' ')"
say "finished $(date -Is)"
say ALLDONE
