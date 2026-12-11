#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Prove the header bound tests can fail: build test_ingot_header against each mutant of the header
# and stream code (one check removed) in a scratch copy (ingot/build/mut_hdr/); every mutant must
# make the suite fail.
#   Usage: sh ingot/tests/ingot_header_mutants.sh
set -u
cd "$(dirname "$0")/.." || exit 2
M=build/mut_hdr

# file@old@new  (fixed strings; each must occur in the file)
MUTANTS='container/ingot_header.c@ || h->dir_size > INGOT_MAX_DIR_BYTES@
container/ingot_header.c@ ||\n        h->entry_count > h->dir_size / INGOT_ENTRY_FIXED_BYTES)@)
container/ingot_header.c@h->dir_size > h->file_size - h->dir_offset ||@
container/ingot_header.c@    if (count > size / INGOT_ENTRY_FIXED_BYTES)@    if (0)
container/ingot_stream.c@uint64_t cap = size < COPY_CHUNK ? size : COPY_CHUNK, have = cap;@uint64_t cap = size, have = cap;'

fresh() {
    rm -rf "$M/root"
    mkdir -p "$M/root/ingot" "$M/root/tt"
    cp -R ../lib ../safetensors "$M/root/"
    cp -R ../tt/convert "$M/root/tt/"
    for d in Makefile core codec container cli tests; do cp -R "$d" "$M/root/ingot/"; done
    mkdir -p "$M/root/ingot/build/test_data"
}

caught=0
total=0
IFS='
'
for m in $MUTANTS; do
    file=${m%%@*}
    rest=${m#*@}
    old=${rest%%@*}
    new=${rest#*@}
    total=$((total + 1))
    fresh
    OLD="$old" NEW="$new" perl -0pi -e 'BEGIN { ($o, $n) = ($ENV{OLD}, $ENV{NEW});
        s/\\n/\n/g for $o, $n } $c = s/\Q$o\E/$n/; END { exit($c ? 0 : 3) }' \
        "$M/root/ingot/$file" || { echo "MISSING  $file: $old"; continue; }
    if ! make -s -C "$M/root/ingot" build/test_ingot_header > "$M/build.log" 2>&1; then
        echo "BUILD    $file: $old"
        continue
    fi
    if (cd "$M/root/ingot" && ./build/test_ingot_header > ../../out.log 2>&1); then
        echo "SURVIVED $file: $old"
    else
        echo "caught   $file: $old"
        caught=$((caught + 1))
    fi
done
echo "ingot_header_mutants: $caught of $total caught"
[ "$caught" -eq "$total" ]
