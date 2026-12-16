#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_inkling_router.sh — Inkling-2-Mini on p150, plan 1.5 on the card host: build the router program
#   (rtriad_router, the shipped recipe), the card binary, probe the cores, run test_inkling_router on one core,
#   probe again, and check every core is idle. The caller holds the card (a scheduler --tt job); this script
#   takes none. Reds are runtime writer bits, so there is no red build.
#
#   OUT=<dir> FD=<foundry checkout> PROG=<dir> [CORE_INDEX=76] [PROBE_CORES=all] bash run_inkling_router.sh
#
# Result: $OUT/result.txt (ALLDONE last), $OUT/router.txt the full card log.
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
say "=== Inkling sigmoid router, plan 1.5  $(date -Is)"

# The shipped rtriad_router recipe (tt/ft_tt_programs.h): reader 0,1,2048,2048,1; compute 0,1,16,1 with
# matmul_router.cbtable; writer 16,4096,1; -DFT_RTRIAD_ROUTER=1 on all three.
rm -rf "$PROG/rtriad_router"
RELOCATE_KERNEL_TEXT=1 READER_CTARGS=0,1,2048,2048,1 COMPUTE_CTARGS=0,1,16,1 WRITER_CTARGS=16,4096,1 \
  KERNEL_DEFINES="-DFT_RTRIAD_ROUTER=1" CB_TABLE=$K/cb_tables/matmul_router.cbtable \
  bash "$FD/tt/build_tensix_program.sh" "$K/resident_matmul_reader.c" "$K/resident_matmul_compute.c" \
  "$K/resident_matmul_writer.c" "$PROG/rtriad_router" > "$OUT/build_rtriad_router.log" 2>&1
rc=$?
say "program rtriad_router rc=$rc $(ls "$PROG/rtriad_router"/*.elf 2>/dev/null | wc -l) elf"
[ $rc = 0 ] || { tail -12 "$OUT/build_rtriad_router.log" | sed 's/^/   /' >> "$RES"; stop "PROGRAM BUILD FAILED"; }
grep -h "text=" "$OUT/build_rtriad_router.log" | sed 's/^/   /' >> "$RES"
rm -rf "$PROG/vector_add"
bash "$FD/tt/build_tensix_program.sh" "$K/vector_add_reader.c" "$K/vector_add_compute.c" "$K/vector_add_writer.c" \
  "$PROG/vector_add" > "$OUT/build_vector_add.log" 2>&1 || stop "VECTOR_ADD BUILD FAILED"

cd "$FD/tt/tests" && rm -rf build-inkmoe && make -f Makefile.inkmoe PHASE1B=1 all > "$OUT/test_build.log" 2>&1 ||
  { tail -20 "$OUT/test_build.log" | sed 's/^/   /' >> "$RES"; stop "TEST BUILD FAILED"; }
cc -std=c99 -O2 -I../kernels test_moe_route.c -lm -o build-inkmoe/test_moe_route > "$OUT/host_build.log" 2>&1 ||
  stop "HOST ROUTE TEST DID NOT BUILD"
./build-inkmoe/test_moe_route > "$OUT/host_route.txt" 2>&1
say "host route test rc=$? $(tail -1 "$OUT/host_route.txt")"
make -C "$FD/tt/tools" PHASE1B=1 -j2 > "$OUT/tools.log" 2>&1 || stop "TOOLS DID NOT BUILD"

VA="--program $PROG/vector_add --i-know-this-must-be-a-vector-add-triad"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_before.txt" 2>&1
say "cores before: $(grep -a '^probe:' "$OUT/cores_before.txt" | tail -1)"
FT_TT_DRIVER=udrv FT_TT_FIRMWARE_DIR=$PROG/rtriad_router FT_TT_TENSIX_INDEX=$CORE_INDEX \
  timeout 900 ./build-inkmoe/test_inkling_router "$PROG/rtriad_router" > "$OUT/router.txt" 2>&1
say "router rc=$?"
grep -a "ok \|FAIL\|PRICE\|^==\|^--" "$OUT/router.txt" | cut -c1-260 | sed 's/^/   /' >> "$RES"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_after.txt" 2>&1
say "cores after: $(grep -a '^probe:' "$OUT/cores_after.txt" | tail -1)"
FT_TT_DRIVER=udrv "$T" status all --driver udrv > "$OUT/status_after.txt" 2>&1
say "status all: $(tail -3 "$OUT/status_after.txt" | tr '\n' ' ')"
say "finished $(date -Is)"
say ALLDONE
