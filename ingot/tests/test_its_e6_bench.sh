#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# The E6 bench can fail: on 2 MiB of generated documents (one row set, 1 MiB blocks, no and a 1 MiB
# dictionary) it must pass with every R1 check ok; with a `zstd` on PATH whose decode drops a byte
# the CLI oracle must fail the run; our decoder against the wrong RAW must fail; and the tables
# must mark a planted row under the R2 floor as failing and count a repeated run with other bytes;
# frames made for a decode-only box decode there, one changed byte fails the run, and its table
# flags a decode under 100 MB/s.
#
# Usage: sh ingot/tests/test_its_e6_bench.sh   (build first: make -C ingot its its2
#        build/its_enc_tool build/its_bench_tool; needs the zstd CLI)
set -u
cd "$(dirname "$0")/.." || exit 2
command -v zstd >/dev/null || { echo "test_its_e6_bench: SKIP: zstd CLI not found, NOT run"; exit 0; }
[ -x build/its_bench_tool ] && [ -x build/its_v2_tool ] || { echo "test_its_e6_bench: build first"; exit 2; }
C=$PWD/build/its_e6_test
rm -rf "$C"
mkdir -p "$C/in" "$C/shim"
pass=0
fail=0
ok() { pass=$((pass + 1)); }
bad() { fail=$((fail + 1)); echo "FAIL: $*"; }

build/its_v2_tool gen-docs 2097152 3 0 "$C/in/docs.eval"
build/its_v2_tool gen-docs 1048576 4 0 "$C/in/docs.dtrain"

# 1. green: exit 0, 8 rows, every R1 ok
if BLOCKS=1 sh tests/its_e6_bench.sh "$C/r.tsv" "$C/w" t T "$C/in" docs:0,1 > "$C/log" 2>&1; then ok; else bad "green run"; fi
[ "$(grep -c '	ours	' "$C/r.tsv")" = 4 ] && [ "$(grep -c '	zstd	' "$C/r.tsv")" = 4 ] && ok || bad "rows"
[ "$(awk -F'\t' '$6 == "ours" && $19 == "ok"' "$C/r.tsv" | wc -l | tr -d ' ')" = 4 ] && ok || bad "R1 ok on our rows"

# 2. red: a CLI whose decode output loses its first byte fails the oracle
real=$(command -v zstd)
cat > "$C/shim/zstd" <<EOF
#!/bin/sh
case " \$* " in *" -d "*) "$real" "\$@" | tail -c +2 ;; *) exec "$real" "\$@" ;; esac
EOF
chmod +x "$C/shim/zstd"
if PATH="$C/shim:$PATH" BLOCKS=1 sh tests/its_e6_bench.sh "$C/red.tsv" "$C/w" t T "$C/in" docs:0 > "$C/red.log" 2>&1; then
    bad "red run passed"
else
    ok
fi
grep -q 'FAIL: cli oracle' "$C/red.log" && ok || bad "oracle failure not reported"

# 3. red: our decoder against the wrong RAW
build/its_enc_tool enc 1 "$C/in/docs.eval" "$C/f" 1048576
if build/its_bench_tool dec "$C/f" - "$C/in/docs.dtrain" 1 > /dev/null 2>&1; then bad "dec wrong RAW"; else ok; fi
if build/its_bench_tool dec "$C/f" - "$C/in/docs.eval" 1 > /dev/null 2>&1; then ok; else bad "dec right RAW"; fi

# 4. tables: the green rows pass R2 ratio; a planted ours-2 row 5% over zstd -19 fails it
sh tests/its_e6_tables.sh "$C/r.tsv" > "$C/t.md"
grep 'high ratio' "$C/t.md" | grep -q '| yes |' && ok || bad "green high ratio"
awk -F'\t' -v OFS='\t' '$6 == "ours" && $7 == 2 && $5 == 0 { $9 = int($9 * 1.05) } { print }' "$C/r.tsv" > "$C/p.tsv"
sh tests/its_e6_tables.sh "$C/p.tsv" | grep 'high ratio' | grep -q '\*\*no\*\*' && ok || bad "planted row not flagged"
# a repeated run whose bytes differ is counted; the same run twice is not
sh tests/its_e6_tables.sh "$C/r.tsv" "$C/r.tsv" | grep -q 'other bytes: 0\.' && ok || bad "repeat of one run"
sh tests/its_e6_tables.sh "$C/r.tsv" "$C/p.tsv" | grep -q 'other bytes: 1\.' && ok || bad "changed bytes not counted"

# 5. decode-only boxes: frames made here decode on a run (6 rows, 2 of them the CLI control); a
#    frames file with one byte changed fails it
cp "$C/in/docs.dtrain" "$C/in/one.dtrain"
head -c 1048576 "$C/in/docs.eval" > "$C/in/one.eval"
sh tests/its_e6_dec.sh make "$C/dec" "$C/in/one.eval" > /dev/null 2>&1 || bad "dec make"
if sh tests/its_e6_dec.sh run "$C/dec.tsv" t "$C/dec" > /dev/null 2>&1; then ok; else bad "dec run"; fi
[ "$(grep -c '^t	one	' "$C/dec.tsv")" = 6 ] && ok || bad "dec rows"
# its decode table passes R6 here; the same rows with one level-2 decode at 50 MB/s fail it
sh tests/its_e6_tables.sh "$C/dec.tsv" | grep -A2 'R6 worst' | grep -q '| t | .* | yes |' && ok || bad "dec table"
awk -F'\t' -v OFS='\t' '$3 == 2 && $4 == 4 { $6 = 50.0 } { print }' "$C/dec.tsv" > "$C/decp.tsv"
sh tests/its_e6_tables.sh "$C/decp.tsv" | grep -A2 'R6 worst' | grep -q '| t | 50.0 | one L2 d4 | \*\*no\*\* |' && ok ||
    bad "slow decode not flagged"
printf 'Z' | dd of="$C/dec/one.l2.d4.frames" bs=1 seek=300 conv=notrunc 2> /dev/null
if sh tests/its_e6_dec.sh run "$C/dec.tsv" t "$C/dec" > /dev/null 2>&1; then bad "changed frames passed"; else ok; fi

echo "test_its_e6_bench: $pass passed, $fail failed"
[ $fail -eq 0 ] && rm -rf "$C"
exit $((fail > 0))
