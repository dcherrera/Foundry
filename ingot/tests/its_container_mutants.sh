#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Prove the IngotTS v2 container tests can fail: build each mutant of the container, encoder and
# sha256 code in a scratch copy (ingot/build/mut2/), then run the C suites (container, shard
# read/write, a short crash run) and the CLI-oracle / golden-hash script.  Every mutant must be
# caught by at least one of them.
#   Usage: sh ingot/tests/its_container_mutants.sh
set -u
cd "$(dirname "$0")/.." || exit 2
M=build/mut2
CC=${CC:-cc}
CFLAGS="-std=c11 -O2 -I$M/root -D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE"
[ -x build/its_zstd_tool ] || { echo "its_container_mutants: build first (make -C ingot its its2)"; exit 2; }

# file@old@new  (fixed strings; each must occur in the file)
MUTANTS='its_container_format.c@if ((fhd & 0x10u) || !((fhd >> 5) & 1u)@if (!((fhd >> 5) & 1u)
its_container_format.c@its_zstd_frame_bytes(src, csize, &bytes) != 0 || bytes != csize@its_zstd_frame_bytes(src, csize, &bytes) != 0
its_container_format.c@if (len < ITS_V2_HEADER_BYTES || its_get32(buf + 76) != its_check32(buf, 76))@if (len < ITS_V2_HEADER_BYTES)
its_container_format.c@        return dict_kind == ITS_DICT_ZSTD ? ITS_EFRAME : 0;@        return 0;
its_container_format.c@    its_put32(out + 44, ITS_INDEX_ENTRY);@    its_put32(out + 44, 0);
its_container_format.c@    if (len > 0 && buf[len - 1] != (uint8_t)sep)@    if (0)
its_enc.c@unsigned fcs = len < 256 ? 0 : len < 65792 ? 1 : 2;@unsigned fcs = len < 255 ? 0 : len < 65792 ? 1 : 2;
its_enc.c@(uint32_t)its_xxh64(src, len, 0)@(uint32_t)its_xxh64(src, len, 1)
its_enc.c@len - at < ITS_FORMAT_BLOCK ? len - at : ITS_FORMAT_BLOCK;@len - at < ITS_FORMAT_BLOCK ? len - at : ITS_FORMAT_BLOCK - 1;
its_shard_read.c@if (its_xxh64(s->buf + f.index_offset, index_len, 0) != f.index_xxh64)@if (0)
its_shard_read.c@        if ((rc = its_block_docs_check(scratch, e->usize, s->h.sep, e->ndocs)) != 0)@        if (0)
its_shard_read.c@    if (total != its_get64(f + 24))@    if (0)
its_dict.c@if (kind == ITS_DICT_RAW && len >= 4 && its_get32(buf) == ITS_ZSTD_DICT_MAGIC)@if (0)
its_dict.c@    if (d->kind != kind || d->id != id)@    if (0)
its_shard_write.c@    if (!rc && w->end < len)@    if (0)
its_shard_write.c@    if (w->h.sep == ITS_SEP_NONE && ndocs != 0)@    if (0)
its_shard_write.c@        f.index_xxh64 = its_xxh64(tail, index_len, 0);@        f.index_xxh64 = its_xxh64(tail, index_len, 1);
its_block.c@    if (rc)\n        return rc;\n    rc = its_zstd_decompress@    rc = its_zstd_decompress
its_sha256.c@0x428a2f98, 0x71374491@0x428a2f98, 0x71374492
its_sha256.c@tail_len = rest < 56 ? 64 : 128@tail_len = rest < 55 ? 64 : 128'

SRC="$M/root/ingot/ingotts/its_sha256.c $M/root/ingot/ingotts/its_container_format.c
     $M/root/ingot/ingotts/its_dict.c $M/root/ingot/ingotts/its_enc.c $M/root/ingot/ingotts/its_block.c
     $M/root/ingot/ingotts/its_shard_read.c $M/root/ingot/ingotts/its_shard_write.c
     $M/root/ingot/ingotts/its_zstd_frame.c $M/root/ingot/ingotts/its_zstd_entropy.c
     $M/root/ingot/ingotts/its_zstd_literals.c $M/root/ingot/ingotts/its_zstd_seq.c
     $M/root/ingot/ingotts/its_xxh64.c"

fresh() {
    rm -rf "$M/root"
    mkdir -p "$M/root/ingot/tests" "$M/work"
    cp -R ingotts "$M/root/ingot/"
    cp tests/its_test_util.h "$M/root/ingot/tests/"
}

build() {
    rm -f "$M"/bin_*
    for t in its_v2_tool test_its_container test_its_shard_rw test_its_crash; do
        $CC $CFLAGS -o "$M/bin_$t" "tests/$t.c" $SRC -lpthread 2>/dev/null || return 1
    done
}

# Prints the number of suites that failed (0 = mutant survived).
suites() {
    n=0
    "$M/bin_test_its_container" tests/data "$M/work" >/dev/null 2>&1 || n=$((n + 1))
    "$M/bin_test_its_shard_rw" tests/data "$M/work" >/dev/null 2>&1 || n=$((n + 1))
    "$M/bin_test_its_crash" "$M/work" 2 2 >/dev/null 2>&1 || n=$((n + 1))
    ITS_V2_TOOL="$M/bin_its_v2_tool" ITS2_CORPUS="$M/corpus" sh tests/test_its_container.sh >/dev/null 2>&1 ||
        n=$((n + 1))
    echo $n
}

caught=0
total=0
rm -rf "$M"
fresh
build || { echo "its_container_mutants: the unmutated code does not build"; exit 2; }
base=$(suites)
[ "$base" -eq 0 ] || { echo "its_container_mutants: unmutated code fails $base suites"; exit 1; }
printf '%s\n' "$MUTANTS" > "$M/list"
while IFS='@' read -r file old new; do
    total=$((total + 1))
    fresh
    OLD=$old NEW=$new perl -0pi -e '$o = $ENV{OLD}; $o =~ s/\\n/\n/g; $w = $ENV{NEW}; $w =~ s/\\n/\n/g;
        $n = s/\Q$o\E/$w/; die "pattern not found\n" unless $n' "$M/root/ingot/ingotts/$file" ||
        { echo "mutant $total: pattern not found in $file"; continue; }
    if ! build; then echo "mutant $total ($file): does not build"; continue; fi
    f=$(suites)
    if [ "$f" -gt 0 ]; then caught=$((caught + 1)); v=caught; else v=MISSED; fi
    echo "mutant $total ($file): $v ($f suites failed)"
done < "$M/list"
echo "its_container_mutants: $caught of $total caught"
[ "$caught" -eq "$total" ]
