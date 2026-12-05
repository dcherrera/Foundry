#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# IngotTS entropy stage (E2) against the zstd CLI (a test oracle only):
# 1. Sequence replay: CLI frames (levels 1, 3, 9, 19, 22; no dictionary, a raw 1 MiB dictionary, a
#    formatted dictionary) are read back into their own parse with our decoder's internals and
#    re-encoded by our entropy stage, same block boundaries.  Every replayed frame must decode
#    byte-identical in ours and in the CLI, and our block bytes may not exceed the CLI's for the
#    same parse: per file by more than 1% + 16 B, and in total not at all (the ratio floor).
# 2. Generated parses (every kind, 1 B .. 2 MiB, with and without dictionaries): frames decode in
#    both; their sha256s must equal tests/data/its_enc_golden.sha256 (same bytes on every machine).
# 3. Planted bad frames (a flipped checksum bit, a flipped sequence-section bit) fail our decoder.
#
# Usage (from the repo root or ingot/):  sh ingot/tests/test_its_enc.sh
#   ITS_GOLDEN_WRITE=1  rewrite the golden list instead of comparing (only for a writer_version bump)
set -u
cd "$(dirname "$0")/.." || exit 2
E=${ITS_ENC_TOOL:-build/its_enc_tool}
Z=${ITS_ZSTD_TOOL:-build/its_zstd_tool}
T=${ITS_V2_TOOL:-build/its_v2_tool}
C=${ITS_ENC_CORPUS:-build/its_enc_corpus}
G=tests/data/its_enc_golden.sha256
FD=tests/data/its_golden_zstd.dict
TOP=$(git rev-parse --show-toplevel 2>/dev/null) || TOP=""
pass=0
fail=0
oracle=1

[ -x "$E" ] && [ -x "$Z" ] && [ -x "$T" ] || { echo "test_its_enc: build first (make -C ingot its its2)"; exit 2; }
command -v zstd >/dev/null || { oracle=0; echo "test_its_enc: SKIP: zstd CLI not found, replay and oracle halves NOT run"; }
rm -rf "$C"
mkdir -p "$C/in" "$C/z" "$C/syn" "$C/out"

ok() { pass=$((pass + 1)); }
bad() { fail=$((fail + 1)); echo "FAIL: $*"; }

# decode FRAME ORIG [DICT]: ours, then the CLI; both must give ORIG
decode2() {
    if $Z d "$1" "$C/out/ours" ${3:-} 2>/dev/null && cmp -s "$C/out/ours" "$2"; then ok; else bad "ours: $1"; fi
    [ $oracle = 1 ] || return 0
    dflag=""
    [ -n "${3:-}" ] && dflag="-D $3"
    if zstd -q -d -f $dflag "$1" -o "$C/out/cli" 2>/dev/null && cmp -s "$C/out/cli" "$2"; then ok; else bad "cli: $1"; fi
}

# ---- inputs ----
$Z gen random 300000 1 "$C/in/random"
$Z gen ints 1048576 3 "$C/in/ints"
$Z gen runs 1048576 4 "$C/in/runs"
$Z gen tokens 1048576 5 "$C/in/tokens"
$T gen-docs 2000000 7 0 "$C/in/docs"
$T gen-docs 1048576 8 256 "$C/in/dict1m"
printf 'x' > "$C/in/one"
printf 'hello hello hello\n' > "$C/in/tiny"
sources() {
    if [ -n "$TOP" ]; then git -C "$TOP" ls-files -z -- "$@" | (cd "$TOP" && xargs -0 cat 2>/dev/null)
    else for p in "$@"; do find .. -name "$p" -type f; done | sort | tr '\n' '\0' | xargs -0 cat 2>/dev/null; fi
}
sources '*.md' | head -c 3000000 > "$C/in/text"
sources '*.c' '*.h' | head -c 4000000 > "$C/in/code"

# ---- 1. sequence replay ----
cli_total=0
ours_total=0
if [ $oracle = 1 ]; then
    for f in random ints runs tokens docs one tiny text code; do
        for spec in "1" "3" "9" "19" "22" "3 raw" "19 raw" "3 fmt" "19 fmt"; do
            set -- $spec
            lv=$1
            d=""
            k=""
            case "${2:-}" in raw) d=$C/in/dict1m; k=2 ;; fmt) d=$FD; k=1 ;; esac
            case "$f.$lv.${2:-}" in random.22.*|ints.22.*|runs.22.*|*.9.raw|*.9.fmt) continue ;; esac
            z=$C/z/$f.$lv.${2:-none}
            if [ -n "$d" ]; then zstd -q -f --ultra -$lv -D "$d" "$C/in/$f" -o "$z.zst"
            else zstd -q -f --ultra -$lv "$C/in/$f" -o "$z.zst"; fi
            line=$($E replay "$z.zst" "$z.ours" $d $k) || { bad "replay $z.zst"; continue; }
            echo "$line" | sed "s|$C/z/||"
            cli=$(echo "$line" | sed -E 's/.*: cli ([0-9]+) ours ([0-9]+) block bytes.*/\1/')
            ours=$(echo "$line" | sed -E 's/.*: cli ([0-9]+) ours ([0-9]+) block bytes.*/\2/')
            cli_total=$((cli_total + cli))
            ours_total=$((ours_total + ours))
            if [ "$ours" -le $((cli + cli / 100 + 16)) ]; then ok; else bad "replay $z: ours $ours > cli $cli"; fi
            decode2 "$z.ours" "$C/in/$f" $d
        done
    done
    echo "test_its_enc: replay total: cli $cli_total, ours $ours_total block bytes"
    if [ "$ours_total" -le "$cli_total" ]; then ok; else bad "replay total: ours $ours_total > cli $cli_total"; fi
fi

# ---- 2. generated parses: decode in both, golden sha256 ----
for kind in -1 0 1 2 3 4 5; do
    for spec in "1 1" "200 2" "131072 3" "131073 4" "600000 5" "2100000 6"; do
        set -- $spec
        case "$kind.$1" in 1.2100000|4.2100000) continue ;; esac   # keep the run short
        for dk in none raw fmt; do
            o=$C/syn/k$kind.$1.$dk
            case $dk in
            none) $E synth $kind $1 $2 "$o" || { bad "synth $o"; continue; }; decode2 "$o" "$o.orig" ;;
            raw)  $E synth $kind $1 $2 "$o" "$C/in/dict1m" 2 || { bad "synth $o"; continue; }
                  decode2 "$o" "$o.orig" "$C/in/dict1m" ;;
            fmt)  $E synth $kind $1 $2 "$o" "$FD" 1 || { bad "synth $o"; continue; }; decode2 "$o" "$o.orig" "$FD" ;;
            esac
        done
    done
done

# ---- 3. planted bad frames ----
s=$C/syn/k0.600000.none
cp "$s" "$C/out/plant1"
last=$(($(wc -c < "$s") - 1))
printf '\001' | dd of="$C/out/plant1" bs=1 seek=$last conv=notrunc 2>/dev/null
cp "$s" "$C/out/plant2"
b=$(od -An -tu1 -j$((last / 2)) -N1 "$s" | tr -d ' ')
printf "$(printf '\\%03o' $((b ^ 16)))" | dd of="$C/out/plant2" bs=1 seek=$((last / 2)) conv=notrunc 2>/dev/null
for p in plant1 plant2; do
    if $Z d "$C/out/$p" "$C/out/x" 2>/dev/null && cmp -s "$C/out/x" "$s.orig"; then bad "our decoder accepted $p"; else ok; fi
done

# ---- determinism ----
TA="$(cd "$(dirname "$T")" && pwd)/$(basename "$T")"
(cd "$C/syn" && ls | grep -v '\.orig$' | sort | xargs "$TA" sha256) > "$C/hashes"
if [ "${ITS_GOLDEN_WRITE:-}" = 1 ]; then
    cp "$C/hashes" "$G"
    echo "test_its_enc: wrote $G ($(wc -l < "$G") hashes)"
elif cmp -s "$C/hashes" "$G"; then
    ok
else
    bad "golden sha256 differ: diff $C/hashes $G"
fi

echo "test_its_enc: $pass passed, $fail failed$([ $oracle = 0 ] && echo ' (oracle and replay skipped)')"
[ $fail -eq 0 ]
