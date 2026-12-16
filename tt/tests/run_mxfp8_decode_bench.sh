#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_mxfp8_decode_bench.sh — Inkling-2-Mini on p150, plan 0.4 on the card host: build the MXFP8 software decode
#   programs (the decode bf16 and Float32, the raw unpack, the no-decode floor, two red builds), the host model and
#   the card bench, probe the cores, run, probe again. The caller holds the card (a scheduler --tt job); this script
#   takes none.
#
#   OUT=<dir> FD=<foundry checkout> PROG=<dir> [CORE_INDEX=76] [PROBE_CORES=all] bash run_mxfp8_decode_bench.sh
#
# Result: $OUT/result.txt (ALLDONE last), $OUT/bench.txt the full card log.
# status: new 2026-12-16.  issues: none known.  todo: none.
set -u
FD=${FD:?foundry checkout}
OUT=${OUT:?output directory}
PROG=${PROG:?program directory}
CORE_INDEX=${CORE_INDEX:-76}
PROBE_CORES=${PROBE_CORES:-all}
K=$FD/tt/kernels
T=$FD/tt/tools/build/ft_tt_core
rm -rf "$OUT"; mkdir -p "$OUT" "$PROG"
RES=$OUT/result.txt; : > "$RES"
say () { echo "$@" >> "$RES"; }
stop () { say "$@"; say ALLDONE; exit 1; }
say "=== MXFP8 software decode bench (plan 0.4)  $(date -Is)  foundry $(cat "$FD/.commit" 2>/dev/null)"

build () { # name cbtable writer-ct [defines]
  rm -rf "${PROG:?}/$1"
  RELOCATE_KERNEL_TEXT=1 READER_CTARGS=1,2 COMPUTE_CTARGS=1,2,16 WRITER_CTARGS=$3 KERNEL_DEFINES="${4:-}" \
    CB_TABLE=$K/cb_tables/$2.cbtable \
    bash "$FD/tt/build_tensix_program.sh" "$K/mxfp8_decode_reader.c" "$K/mxfp8_decode_compute.c" \
    "$K/nvfp4_decode_writer.c" "$PROG/$1" > "$OUT/build_$1.log" 2>&1
  local rc=$?
  say "program $1 rc=$rc $(ls "$PROG/$1"/*.elf 2>/dev/null | wc -l) elf"
  [ $rc = 0 ] || { tail -15 "$OUT/build_$1.log" | sed 's/^/   /' >> "$RES"; stop "PROGRAM BUILD FAILED"; }
}
build mxdec mxfp8_decode 16,2048
build mxdec_f32 mxfp8_decode_f32 16,4096
build mxdec_raw mxfp8_decode_f32 16,4096 -DFT_MXFP8_DECODE_RAW
build mxdec_floor mxfp8_decode 16,2048 -DFT_MXFP8_DECODE_RAW
build mxdec_rebias mxfp8_decode 16,2048 -DFT_MXFP8_DECODE_RED_REBIAS
build mxdec_subred mxfp8_decode 16,2048 -DFT_MXFP8_DECODE_RED_SUBNORMAL
for r in mxdec_rebias mxdec_subred mxdec_floor; do
  cmp -s "$PROG/mxdec/trisc1.elf" "$PROG/$r/trisc1.elf" && stop "BUILD $r IDENTICAL TO THE REAL ONE"
done
grep -h "text=" "$OUT"/build_mxdec.log | sed 's/^/   /' >> "$RES"
# ft_tt_core's health probe runs its own vector_add triad (the builder's default program).
rm -rf "$PROG/vector_add"
bash "$FD/tt/build_tensix_program.sh" "$K/vector_add_reader.c" "$K/vector_add_compute.c" "$K/vector_add_writer.c" \
  "$PROG/vector_add" > "$OUT/build_vector_add.log" 2>&1 || stop "VECTOR_ADD BUILD FAILED"

cd "$FD/tt/tests" && rm -rf build-mxfp8dec && make -f Makefile.mxfp8dec model > "$OUT/model_build.log" 2>&1 &&
  make -f Makefile.mxfp8dec PHASE1B=1 card >> "$OUT/model_build.log" 2>&1 || stop "BENCH BUILD FAILED"
./build-mxfp8dec/test_mxfp8_decode_model > "$OUT/model.txt" 2>&1
say "host model rc=$? $(tail -1 "$OUT/model.txt")"
make -C "$FD/tt/tools" PHASE1B=1 -j2 > "$OUT/tools.log" 2>&1 || stop "TOOLS DID NOT BUILD"

VA="--program $PROG/vector_add --i-know-this-must-be-a-vector-add-triad"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_before.txt" 2>&1
say "cores before: $(grep -a '^probe:' "$OUT/cores_before.txt" | tail -1)"
FT_TT_DRIVER=udrv FT_TT_FIRMWARE_DIR=$PROG/mxdec FT_TT_PROGRAM_DIR=$PROG FT_TT_TENSIX_INDEX=$CORE_INDEX \
  timeout 900 ./build-mxfp8dec/test_mxfp8_decode_card > "$OUT/bench.txt" 2>&1
say "bench rc=$?"
grep -a "ok \|FAIL\|FACT\|PRICE" "$OUT/bench.txt" | cut -c1-240 | sed 's/^/   /' >> "$RES"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_after.txt" 2>&1
say "cores after: $(grep -a '^probe:' "$OUT/cores_after.txt" | tail -1)"
FT_TT_DRIVER=udrv "$T" status all --driver udrv > "$OUT/status_after.txt" 2>&1
say "status all: $(tail -3 "$OUT/status_after.txt" | tr '\n' ' ')"
say "finished $(date -Is)"
say ALLDONE
