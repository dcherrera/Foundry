#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# One scheduler job of E6 (Ingot spec §17.13) on a box: build the IngotTS tools with this box's
# compiler (CC, default gcc; ARCH, default -march=core2 as the G5 build), then either the encoder
# suites (R1 + R8 golden hashes on this box: `suites`) or one slice of the matrix
# (its_e6_bench.sh), with @assay metric lines from the result rows.  Results go to OUT.
#
# Usage: sh ingot/tests/its_e6_job.sh OUT suites
#        sh ingot/tests/its_e6_job.sh OUT MACHINE CORPUS DIR PART:DICTS...   (DIR = c3: generated here)
#        sh ingot/tests/its_e6_job.sh OUT dec MACHINE DIR   (decode only: its_e6_dec.sh run)
set -u
cd "$(dirname "$0")/.." || exit 2
OUT=$1
shift
mkdir -p "$OUT"
CC=${CC:-gcc}
export CC
FLAGS="-std=c11 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Wstrict-prototypes -Wformat=2 -I.. \
-D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE ${ARCH--march=core2}"
echo "its_e6_job: $(uname -n), $($CC --version | head -1), flags: $FLAGS"
# jobs on a box share one staged copy: one build at a time (flock where the box has it)
mkdir -p build
LOCK=
command -v flock > /dev/null && LOCK="flock build/.e6_build.lock"
$LOCK make -s CC="$CC" CFLAGS="$FLAGS" its its2 build/its_enc_tool build/its_enc_tool_O0 build/its_bench_tool ||
    { echo "its_e6_job: build failed"; exit 1; }
if [ "$1" = suites ]; then
    # the suites read repository files through `git ls-files`: a staged copy of the whole tree
    # (`git archive HEAD`) gets an index of its own, so they read the same files as a checkout;
    # the staged copy may belong to another user than the job, so git is told it is safe (this job only)
    GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=$(cd .. && pwd)
    export GIT_CONFIG_COUNT GIT_CONFIG_KEY_0 GIT_CONFIG_VALUE_0
    if [ -z "$(git -C .. ls-files LICENSE 2>/dev/null)" ]; then   # no index yet (or an empty one)
        [ -f ../LICENSE ] || { echo "its_e6_job: suites need the whole tree staged (git archive HEAD)"; exit 1; }
        (cd .. && git init -q && git add -A) || { echo "its_e6_job: git index failed"; exit 1; }
    fi
    rc=0
    make CC="$CC" CFLAGS="$FLAGS" its-test > "$OUT/its-test.log" 2>&1 || rc=1
    make CC="$CC" CFLAGS="$FLAGS" its2-test > "$OUT/its2-test.log" 2>&1 || rc=1
    make CC="$CC" CFLAGS="$FLAGS" its-enc-test > "$OUT/its-enc-test.log" 2>&1 || rc=1
    tail -n 5 "$OUT"/*.log
    echo "its_e6_job: suites exit $rc"
    exit $rc
fi
if [ "$1" = dec ]; then
    RES=$OUT/e6_dec_$2.tsv
    sh tests/its_e6_dec.sh run "$RES" "$2" "$3"
    rc=$?
    awk -F'\t' '$1 != "machine" { printf "@assay metric step=0 %s_l%s_d%s_dec_mbps=%s\n", $2, $3, $4, $6 }' "$RES"
    cat "$RES"
    echo "@assay done"
    echo "its_e6_job: dec exit $rc"
    exit $rc
fi
MACH=$1
CORP=$2
DIR=$3
shift 3
C3=
if [ "$DIR" = c3 ]; then             # generated here; only this job removes it
    C3=build/e6_c3_$MACH
    DIR=$C3
    sh tests/its_e6_c3.sh "$DIR" || exit 1
fi
RES=$OUT/e6_${MACH}_$(echo "$CORP" | tr 'A-Z' 'a-z')_$(echo "$1" | cut -d: -f1).tsv
WORK=build/e6_work_$(basename "$RES" .tsv)
rm -f "$RES"
sh tests/its_e6_bench.sh "$RES" "$WORK" "$MACH" "$CORP" "$DIR" "$@"
rc=$?
# @assay lines: per row ratio (CLI frame bytes / ours for our rows), encode and decode MB/s
awk -F'\t' '!/^#/ && $1 != "machine" && $8 != "FAIL" {
    k = $3 "_b" $4 "_d" $5; c = $6 $7
    fb[k, c] = $9
    printf "@assay metric step=0 %s_%s_ratio=%.4f\n", k, c, ($9 > 0 ? $8 / $9 : 0)
    printf "@assay metric step=0 %s_%s_enc_mbps=%s\n", k, c, $11
    printf "@assay metric step=0 %s_%s_dec_mbps=%s\n", k, c, $13
    if (c == "zstd19" && fb[k, "ours2"] > 0)
        printf "@assay metric step=0 %s_high_ratio_vs_zstd19=%.4f\n", k, $9 / fb[k, "ours2"]
    if (c == "zstd3" && fb[k, "ours1"] > 0)
        printf "@assay metric step=0 %s_fast_ratio_vs_zstd3=%.4f\n", k, $9 / fb[k, "ours1"]
}' "$RES"
cat "$RES"
rm -rf "$WORK"
[ -z "$C3" ] || rm -rf "$C3"
echo "@assay done"
echo "its_e6_job: matrix exit $rc"
exit $rc
