#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# E6 matrix (Ingot spec §17.13) on this machine: per corpus part, block size and dictionary, four
# rows: ours level 1, `zstd -3`, ours level 2, `zstd -19`.  Every block is its own frame; the CLI
# compresses each block file with the same raw dictionary (-D), checksum on, one thread.  Ours:
# frames in a sealed v2 shard (ratio from shard bytes), encode best of 3 (level 1) or 1 (level 2),
# decode best of 5 and 256 random blocks (its_bench_tool ours); R1: our frames decode
# byte-identical in the CLI.  CLI rows: our decoder on the CLI's frames (best of 5) and the CLI's
# own encode (one process over all block files) and decode (best of 3), process start included.
#
# Usage: sh ingot/tests/its_e6_bench.sh RESULT WORK MACHINE CORPUS DIR PART:DICTS...
#   DIR/PART.eval is measured; dictionaries are the first DICT MiB of DIR/PART.dtrain (0 = none),
#   e.g. code:0,4,8.  BLOCKS (MiB, default "1 4") picks the block sizes.  Rows append to RESULT
#   (tab-separated; header written when RESULT is new).  Build first: make -C ingot its2
#   build/its_enc_tool build/its_bench_tool.  Exit 1 if any row failed.
set -u
cd "$(dirname "$0")/.." || exit 2
E=$PWD/build/its_enc_tool
BT=$PWD/build/its_bench_tool
[ $# -ge 6 ] || { echo "usage: its_e6_bench.sh RESULT WORK MACHINE CORPUS DIR PART:DICTS..."; exit 2; }
[ -x "$E" ] && [ -x "$BT" ] || { echo "its_e6_bench: build first"; exit 2; }
command -v zstd >/dev/null || { echo "its_e6_bench: zstd CLI not found"; exit 2; }
RES=$1
W=$2
MACH=$3
CORP=$4
DIR=$5
shift 5
M=1048576
fail=0
mkdir -p "$W"
if [ ! -s "$RES" ]; then
    {
        echo "# host $(uname -n) $(uname -m); cpu $( (grep -m1 'model name' /proc/cpuinfo 2>/dev/null ||
            sysctl -n machdep.cpu.brand_string) | sed 's/.*: //'); cc $(${CC:-cc} --version | head -1); $(zstd -V)"
        printf 'machine\tcorpus\tpart\tblock_mib\tdict_mib\tcoder\tlevel\traw\tframe_bytes\tshard_bytes\t'
        printf 'enc_mbps\tprep_ms\tdec_mbps\tcli_dec_mbps\trand_ms\topen_ms\trss_kib\tsha16\tr1\n'
    } > "$RES"
fi

mbps() { awk -v b="$1" -v s="$2" 'BEGIN { if (s > 0) printf "%.2f", b / s / 1e6; else print "-" }'; }
size() { wc -c < "$1" | tr -d ' '; }

# ours LEVEL REPS IN BLOCK DICT|- KEY: one row of our encoder, with the CLI oracle on its frames.
ours() {
    out=$("$BT" ours "$1" "$3" "$4" "$5" "$2" "$W/shard" "$W/ours.frames") ||
        { echo "$KEY	ours	$1	FAIL" >> "$RES"; echo "FAIL: ours $KEY L$1"; fail=1; return; }
    dflag=""
    [ "$5" = - ] || dflag="-D $5"
    r1=ok
    zstd -q -d -c $dflag "$W/ours.frames" | cmp -s - "$3" || { r1=FAIL; fail=1; echo "FAIL: cli oracle $KEY L$1"; }
    raw=$(printf '%s' "$out" | cut -f1)
    cw=$("$BT" wall 3 - zstd -q -d -c $dflag "$W/ours.frames" | cut -f1)
    # tool: raw frame shard enc prep dec rand open rss sha; the CLI decode goes after dec
    printf "%s\n" "$out" | awk -F"\t" -v OFS="\t" -v k="$KEY" -v l="$1" -v cd="$(mbps "$raw" "$cw")" -v r1="$r1" \
        "{ print k, \"ours\", l, \$1, \$2, \$3, \$4, \$5, \$6, cd, \$7, \$8, \$9, \$10, r1 }" >> "$RES"
}

# cli LEVEL IN DICT|- KEY: the CLI on the block files in $W/blk.*
cli() {
    dflag=""
    [ "$3" = - ] || dflag="-D $3"
    rm -f "$W"/blk.*.zst "$W/cli.frames"
    enc=$("$BT" wall 1 - zstd -q -f -T1 --check "-$1" $dflag "$W"/blk.??????) ||
        { echo "$KEY	zstd	$1	FAIL" >> "$RES"; echo "FAIL: zstd $KEY -$1"; fail=1; return; }
    cat "$W"/blk.*.zst > "$W/cli.frames"
    raw=$(size "$2")
    dec=$("$BT" dec "$W/cli.frames" "$3" "$2" 5) ||
        { echo "$KEY	zstd	$1	FAIL" >> "$RES"; echo "FAIL: our decode of zstd -$1 $KEY"; fail=1; return; }
    cw=$("$BT" wall 3 - zstd -q -d -c $dflag "$W/cli.frames" | cut -f1)
    printf '%s\tzstd\t%s\t%s\t%s\t-\t%s\t-\t%s\t%s\t-\t-\t%s\t-\t-\n' "$KEY" "$1" "$raw" "$(size "$W/cli.frames")" \
        "$(mbps "$raw" "$(printf '%s' "$enc" | cut -f1)")" "$(printf '%s' "$dec" | cut -f3)" "$(mbps "$raw" "$cw")" \
        "$(printf '%s' "$enc" | cut -f2)" >> "$RES"
}

for pd in "$@"; do
    part=${pd%%:*}
    in=$DIR/$part.eval
    [ -f "$in" ] || { echo "FAIL: no $in"; fail=1; continue; }
    for b in ${BLOCKS:-1 4}; do
        rm -f "$W"/blk.*
        "$E" cut "$in" $((b * M)) "$W/blk"
        [ -f "$W/blk.000000" ] || : > "$W/blk.000000"   # an empty part is one empty block
        for dm in $(echo "${pd#*:}" | tr ',' ' '); do
            d=-
            if [ "$dm" != 0 ]; then
                d=$W/dict.$dm
                head -c $((dm * M)) "$DIR/$part.dtrain" > "$d"
            fi
            KEY=$(printf '%s\t%s\t%s\t%s\t%s' "$MACH" "$CORP" "$part" "$b" "$dm")
            ours 1 3 "$in" $((b * M)) "$d"
            cli 3 "$in" "$d"
            ours 2 1 "$in" $((b * M)) "$d"
            cli 19 "$in" "$d"
            echo "its_e6_bench: $MACH $CORP $part ${b}MiB dict ${dm}MiB done"
        done
    done
done
rm -f "$W"/blk.* "$W"/dict.* "$W/shard" "$W/ours.frames" "$W/cli.frames" "$W/row"
exit $fail
