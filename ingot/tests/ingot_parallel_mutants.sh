#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Prove the parallel decode tests can fail: build each mutant (one planted bug in the run, output
# thread, decode_many or SHA-256 code) in a scratch copy (ingot/build/mut_par/) and run the named
# suite (the parallel suite under ASan+UBSan, so a buffer freed too early is caught too); every
# mutant must make it fail.
#   Usage: sh ingot/tests/ingot_parallel_mutants.sh
set -u
cd "$(dirname "$0")/.." || exit 2
M=build/mut_par

# target@file@old@new  (fixed strings; each must occur once in the file). Targets: par = the
# parallel suite (ASan), sha = the SHA-256 suite (default build: the ARMv8 path where there is one).
MUTANTS='par@codec/ingot_tensor_codec.c@o->serial = ingot_tensor_decoder_serial(o->dec);@o->serial = 0;
par@container/ingot_stream.c@    if (*bytes + need > s->ahead_limit)@    if (0)
par@container/ingot_stream.c@        int out = s->held[i].emitted, in_order@        int out = 0, in_order
par@container/ingot_stream.c@        o->r_got += piece.in_ring ? piece.n : 0;@        o->r_got += piece.n;
par@container/ingot_stream.c@    if (s->out && h->queued_end)\n        out_free_late@    if (0)\n        out_free_late
par@container/ingot_stream.c@    while (o->pos < pos)\n        pthread_cond_wait(&o->done, &o->mu);@    while (0)\n        pthread_cond_wait(&o->done, &o->mu);
par@container/ingot_reader.c@            !m->done[m->pos[index[j]]])\n            return 0;@            !m->done[m->pos[index[j]]])\n            return 1;
par@container/ingot_reader.c@            *failed = members[k];@            *failed = members[k] + 1;
sha@../tt/convert/ft_sha256.c@            if (g < 12u)@            if (g < 11u)
sha@../tt/convert/ft_sha256.c@    bytes %= sizeof(ctx->block);@    bytes %= sizeof(ctx->block) - 1;'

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
    target=${m%%@*}
    rest=${m#*@}
    file=${rest%%@*}
    rest=${rest#*@}
    old=${rest%%@*}
    new=${rest#*@}
    total=$((total + 1))
    fresh
    OLD="$old" NEW="$new" perl -0pi -e 'BEGIN { ($o, $n) = ($ENV{OLD}, $ENV{NEW});
        s/\\n/\n/g for $o, $n } $c = s/\Q$o\E/$n/; END { exit($c ? 0 : 3) }' \
        "$M/root/ingot/$file" || { echo "MISSING  $file: $old"; continue; }
    bin=build/test_ingot_parallel_asan
    [ "$target" = sha ] && bin=build/test_ingot_sha256
    if ! make -s -C "$M/root/ingot" "$bin" > "$M/build.log" 2>&1; then
        echo "BUILD    $file: $old"
        continue
    fi
    if (cd "$M/root/ingot" && "./$bin" > ../../out.log 2>&1); then
        echo "SURVIVED $file: $old"
    else
        echo "caught   $file: $old"
        caught=$((caught + 1))
    fi
done
echo "ingot_parallel_mutants: $caught of $total caught"
[ "$caught" -eq "$total" ]
