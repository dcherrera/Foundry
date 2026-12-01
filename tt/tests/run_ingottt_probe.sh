#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_ingottt_probe.sh — IngotTT P2 on the card host: build the two probe programs (real and red
#   rebuild), build test_ingottt_probe, take the card, probe the cores, run, probe again, and
#   check every core is idle. Detached and polled:
#
#   OUT=<dir> FD=<foundry checkout> PROG=<dir> CARD_LOCK=<card_lock.sh> \
#     setsid nohup bash run_ingottt_probe.sh > <dir>.nohup 2>&1 < /dev/null &
#
# status: new 2026-12-01.  issues: none known.  todo: none.
set -u
FD=${FD:?foundry checkout}
OUT=${OUT:?output directory}
PROG=${PROG:?program directory}
CARD_LOCK=${CARD_LOCK:?card lock script defining take_card}
CORE_INDEX=${CORE_INDEX:-75}
BX_CORES=${BX_CORES:-}
STAGES=${STAGES:-gate,l1,stream,multi}
PROBE_CORES=${PROBE_CORES:-71-87,90-139}
K=$FD/tt/kernels
T=$FD/tt/tools/build/ft_tt_core
rm -rf "$OUT"; mkdir -p "$OUT" "$PROG"
RES=$OUT/result.txt; : > "$RES"
say () { echo "$@" >> "$RES"; }
say "=== IngotTT P2 probe  $(date -Is)"
say "foundry $(git -C "$FD" rev-parse --short HEAD) dirty [$(git -C "$FD" status --porcelain | tr '\n' ';')]"

build () { # name ctarg
  rm -rf "$PROG/$1"
  RELOCATE_KERNEL_TEXT=1 READER_CTARGS=$2 COMPUTE_CTARGS=$2 WRITER_CTARGS=$2 \
    CB_TABLE=$K/cb_tables/vector_add_float16b.cbtable \
    bash "$FD/tt/build_tensix_program.sh" "$K/ingottt_probe_dataflow.c" "$K/ingottt_probe_compute.c" \
    "$K/ingottt_probe_dataflow.c" "$PROG/$1" > "$OUT/build_$1.log" 2>&1
  local rc=$?
  say "program $1 rc=$rc $(ls "$PROG/$1"/*.elf 2>/dev/null | wc -l) elf"
  [ $rc = 0 ] || { tail -8 "$OUT/build_$1.log" | sed 's/^/   /' >> "$RES"; say ALLDONE; exit 1; }
  for e in brisc ncrisc trisc0 trisc1 trisc2; do
    say "   $1 $e text $(size -A "$PROG/$1/$e.elf" 2>/dev/null | awk '/^\.text/{print $2}') B"
  done
}
build itt_probe 0
build itt_probe_red 1
for f in fw_brisc.elf fw_ncrisc.elf fw_trisc0.elf fw_trisc1.elf fw_trisc2.elf; do
  cmp -s "$PROG/itt_probe/$f" "$PROG/itt_probe_red/$f" || say "FIRMWARE DIFFERS: $f"
done

cd "$FD/tt/tests" && rm -rf build-ingotttprobe && make -f Makefile.ingotttprobe PHASE1B=1 all > "$OUT/probe_build.log" 2>&1
say "probe build rc=$?"
[ -x build-ingotttprobe/test_ingottt_probe ] || { say "NO PROBE BINARY"; say ALLDONE; exit 1; }
make -C "$FD/tt/tools" PHASE1B=1 -j2 > "$OUT/tools.log" 2>&1 || { say "TOOLS DID NOT BUILD"; say ALLDONE; exit 1; }

# shellcheck source=/dev/null
. "$CARD_LOCK"
take_card
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv > "$OUT/cores_before.txt" 2>&1
say "cores before: $(grep -a '^probe:' "$OUT/cores_before.txt" | tail -1)"
FT_TT_DRIVER=udrv FT_TT_FIRMWARE_DIR=$PROG/itt_probe FT_TT_PROGRAM_DIR=$PROG FT_TT_TENSIX_INDEX=$CORE_INDEX \
  BX_CORES=$BX_CORES BX_STAGES=$STAGES BX_DEPTH=${BX_DEPTH:-4} BX_BLOCK=${BX_BLOCK:-9} BX_COUNTS=${BX_COUNTS:-16,48} timeout 1800 \
  ./build-ingotttprobe/test_ingottt_probe > "$OUT/probe.txt" 2>&1
say "probe rc=$?"
grep -a "PASS\|FAIL\|PRICE\|clock:\|verify\|passed\|failed" "$OUT/probe.txt" | cut -c1-300 | sed 's/^/   /' >> "$RES"
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv > "$OUT/cores_after.txt" 2>&1
say "cores after: $(grep -a '^probe:' "$OUT/cores_after.txt" | tail -1)"
FT_TT_DRIVER=udrv "$T" status all --driver udrv > "$OUT/status_after.txt" 2>&1
say "status all: $(tail -3 "$OUT/status_after.txt" | tr '\n' ' ')"
flock -u 9
say "finished $(date -Is)"
say ALLDONE
