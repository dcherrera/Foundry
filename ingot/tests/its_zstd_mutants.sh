#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Prove the IngotTS Zstandard decoder tests can fail: build each mutant of the decoder in a
# scratch copy (ingot/build/mut/), then run the round-trip check over the existing corpus and the
# must-fail suite.  Every mutant must be caught by at least one of them.
# Needs the corpus from tests/test_its_zstd.sh.   Usage: sh ingot/tests/its_zstd_mutants.sh
set -u
cd "$(dirname "$0")/.." || exit 2
C=build/its_corpus
M=build/mut
CC=${CC:-cc}
CFLAGS="-std=c11 -O2 -I$M/root"
[ -d "$C/z" ] || { echo "its_zstd_mutants: run tests/test_its_zstd.sh first"; exit 2; }

# file@old@new  (fixed strings; each must occur in the file)
MUTANTS='its_zstd_seq.c@unsigned idx = ofv - 1 + (ll == 0);@unsigned idx = ofv - 1;
its_zstd_seq.c@128, 256, 512, 1024, 2048, 4096@128, 256, 512, 1024, 2049, 4096
its_zstd_seq.c@        if (idx >= 2)@        if (idx >= 3)
its_zstd_seq.c@memcpy(op, out->dict + out->dict_len - back, n);@memcpy(op, out->dict + out->dict_len - back + 1, n - 1);
its_zstd_seq.c@    if (b->left != 0)@    if (b->left < 0)
its_zstd_entropy.c@    uint32_t step = (size >> 1) + (size >> 3) + 3, mask = size - 1;@    uint32_t step = (size >> 1) + (size >> 3) + 5, mask = size - 1;
its_zstd_entropy.c@                count -= max;@                count -= max + 1;
its_zstd_entropy.c@        if (rep != 3)@        if (rep != 2)
its_zstd_literals.c@    return b.left == 0 ? 0 : ITS_ZSTD_ELITERALS;@    return 0;
its_zstd_literals.c@    count[3] = regen - 3 * seg;@    count[3] = regen - 3 * seg + 1;
its_zstd_frame.c@        if ((uint32_t)h != itz_rd32(src + pos))@        if (0)
its_zstd_frame.c@    if (info->window_size > (1ULL << ctx->window_log_max))@    if (0)
its_zstd_frame.c@        if (d->entropy.rep[k] == 0 || d->entropy.rep[k] > *content_len)@        if (d->entropy.rep[k] == 0)
its_xxh64.c@#define P5 0x27D4EB2F165667C5ULL@#define P5 0x27D4EB2F165667C4ULL'

# Decode every corpus frame with $1 and compare; prints the number of mismatches.
roundtrip() {
    bad=0
    for z in "$C"/z/*.zst; do
        b=$(basename "$z" .zst)
        case "$b" in skip) o=text ;; cat) o=cat ;; code.*) o=code ;; huge.*) o=huge ;; *) o=${b%%.*} ;; esac
        d=; case "$b" in samples123.*) d=$C/dict ;; esac
        "$1" d "$z" "$M/out" $d 2>/dev/null && cmp -s "$M/out" "$C/in/$o" || bad=$((bad + 1))
    done
    for z in "$C"/samples/s*.zst; do
        case "$z" in *.raw.zst) d=$C/rawdict ;; *) d=$C/dict ;; esac
        "$1" d "$z" "$M/out" "$d" 2>/dev/null && cmp -s "$M/out" "${z%%.*}" || bad=$((bad + 1))
    done
    echo $bad
}

caught=0
total=0
rm -rf "$M"
mkdir -p "$M/root/ingot"
cp -R ingotts "$M/root/ingot/"
SRC="$M/root/ingot/ingotts/its_zstd_frame.c $M/root/ingot/ingotts/its_zstd_entropy.c
     $M/root/ingot/ingotts/its_zstd_literals.c $M/root/ingot/ingotts/its_zstd_seq.c $M/root/ingot/ingotts/its_xxh64.c"
$CC $CFLAGS -o "$M/tool" tests/its_zstd_tool.c $SRC || exit 2
base=$(roundtrip "$M/tool")
[ "$base" -eq 0 ] || { echo "its_zstd_mutants: unmutated decoder fails $base round trips"; exit 1; }
printf '%s\n' "$MUTANTS" > "$M/list"
while IFS='@' read -r file old new; do
    total=$((total + 1))
    rm -rf "$M/root/ingot/ingotts"
    cp -R ingotts "$M/root/ingot/"
    f="$M/root/ingot/ingotts/$file"
    OLD=$old NEW=$new perl -0pi -e '$n = s/\Q$ENV{OLD}\E/$ENV{NEW}/; die "pattern not found\n" unless $n' "$f" ||
        { echo "mutant $total: pattern not found in $file"; continue; }
    rm -f "$M/tool" "$M/test"
    $CC $CFLAGS -o "$M/tool" tests/its_zstd_tool.c $SRC 2>/dev/null &&
        $CC $CFLAGS -o "$M/test" tests/test_its_zstd.c $SRC 2>/dev/null || { echo "mutant $total: does not build"; continue; }
    rt=$(roundtrip "$M/tool")
    mf=$("$M/test" "$C" 2>/dev/null | sed -n 's/.*(\([0-9]*\) failures).*/\1/p')
    [ -n "$mf" ] || mf=crash
    if [ "$rt" != 0 ] || [ "$mf" != 0 ]; then caught=$((caught + 1)); v=caught; else v=MISSED; fi
    echo "mutant $total ($file): $v  round-trip mismatches $rt, must-fail failures $mf"
done < "$M/list"
echo "its_zstd_mutants: $caught of $total caught"
[ "$caught" -eq "$total" ]
