#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# E6 decode on a box that does not encode (bank class, Ingot spec §17.13): R6 = our decoder on
# our frames, 1 MiB blocks, levels 1 and 2, no dictionary and a 4 MiB raw one.  Our frames are
# byte-identical on every machine (R8), so they are made once elsewhere and only decoded here.
#
#   make OUT PATH.eval...   per part: the first 16 MiB of PATH.eval (PART.raw), the first 4 MiB of
#                           PATH.dtrain (PART.d4), PART.l{1,2}.d{0,4}.frames and, as a
#                           control, PART.lz19.d{0,4}.frames (the CLI, -19, one frame per block)
#   run RESULT MACHINE DIR  each frames file decoded by its_bench_tool dec (checked against
#                           PART.raw once, then best of 10); RESULT: machine part level dict_mib
#                           frame_bytes dec_mbps (level z19: the control); the load average before and
#                           after on stdout.  Exit 1 if any decode fails.
#
# Usage: sh ingot/tests/its_e6_dec.sh make OUT PATH.eval... | run RESULT MACHINE DIR
#        (build first: make -C ingot build/its_bench_tool)
set -u
cd "$(dirname "$0")/.." || exit 2
B=build/its_bench_tool
M=1048576
[ -x $B ] || { echo "its_e6_dec: build first"; exit 2; }
case "${1-}" in
make)
    [ $# -ge 3 ] || { echo "usage: its_e6_dec.sh make OUT PATH.eval..."; exit 2; }
    OUT=$2
    shift 2
    mkdir -p "$OUT"
    for e in "$@"; do
        p=$(basename "$e" .eval)
        head -c $((16 * M)) "$e" > "$OUT/$p.raw"
        head -c $((4 * M)) "${e%.eval}.dtrain" > "$OUT/$p.d4"
        for l in 1 2; do
            for d in 0 4; do
                dict=-
                [ $d = 0 ] || dict=$OUT/$p.d4
                $B ours $l "$OUT/$p.raw" $M "$dict" 1 "$OUT/$p.shard" "$OUT/$p.l$l.d$d.frames" > /dev/null ||
                    { echo "its_e6_dec: encode $p level $l d$d failed"; exit 1; }
                rm -f "$OUT/$p.shard"
            done
        done
        # control: the CLI's -19 frames of the same blocks (E0 decoded these on every box)
        rm -rf "$OUT/blk"
        mkdir "$OUT/blk"
        split -b $M "$OUT/$p.raw" "$OUT/blk/b."
        for d in 0 4; do
            dflag=
            [ $d = 0 ] || dflag="-D $OUT/$p.d4"
            for b in "$OUT"/blk/b.*; do
                zstd -q -19 -T1 --check $dflag -c "$b" || exit 1
            done > "$OUT/$p.lz19.d$d.frames" || { echo "its_e6_dec: zstd -19 $p d$d failed"; exit 1; }
        done
        rm -rf "$OUT/blk"
    done
    ;;
run)
    [ $# -eq 4 ] || { echo "usage: its_e6_dec.sh run RESULT MACHINE DIR"; exit 2; }
    RES=$2
    MACH=$3
    DIR=$4
    rc=0
    printf 'machine\tpart\tlevel\tdict_mib\tframe_bytes\tdec_mbps\n' > "$RES"
    echo "its_e6_dec: load before: $(cat /proc/loadavg 2>/dev/null || uptime)"
    for raw in "$DIR"/*.raw; do
        p=$(basename "$raw" .raw)
        for l in 1 2 z19; do
            for d in 0 4; do
                dict=-
                [ $d = 0 ] || dict=$DIR/$p.d4
                if r=$($B dec "$DIR/$p.l$l.d$d.frames" "$dict" "$raw" 10); then
                    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$MACH" "$p" $l $d "$(echo "$r" | cut -f2)" \
                        "$(echo "$r" | cut -f3)" >> "$RES"
                else
                    echo "FAIL: its_e6_dec: $p level $l d$d"
                    rc=1
                fi
            done
        done
    done
    echo "its_e6_dec: load after: $(cat /proc/loadavg 2>/dev/null || uptime)"
    exit $rc
    ;;
*)
    echo "usage: its_e6_dec.sh make OUT PATH.eval... | run RESULT MACHINE DIR"
    exit 2
    ;;
esac
