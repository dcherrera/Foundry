#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Markdown tables and the R2 / R6 verdicts from its_e6_bench.sh results (Ingot spec §17.13).
# One table per machine and corpus: per part, block (MiB) and dictionary (MiB): ratio of ours
# (shard bytes) and the CLI (frame bytes), ours vs the CLI as a ratio of frame bytes (CLI / ours:
# >= 0.9 at fast and >= 0.97 at high pass R2), encode MB/s, our decode MB/s of our frames, 256
# random 1-block reads (ms) and peak RSS at level 2.  Then, per machine, the worst case of each
# target.  R2 speed targets (>= 20 MB/s fast, >= 1 MB/s high) apply to the G5 (machine g5); R6
# (decode >= 100 MB/s) to 1 MiB blocks without and with a 4 MiB dictionary, on every machine.
#
# Rows repeated across RESULT files (several runs of one machine) give the best speeds of the runs;
# our frame bytes and sha256 must be equal in every run (counted if not).
#
# Decode-only results (its_e6_dec.sh run: header machine part level dict_mib ...) get their own
# table: our level-1 and level-2 frames and the CLI -19 control, no dictionary / 4 MiB, MB/s; then
# the R6 worst case of ours and of the control.
#
# Usage: sh ingot/tests/its_e6_tables.sh RESULT.tsv...
set -eu
MAT=
DEC=
for f in "$@"; do
    if head -n 1 "$f" | grep -q "^machine	part	level	dict_mib"; then DEC="$DEC $f"; else MAT="$MAT $f"; fi
done
[ -z "$MAT" ] || awk -F'\t' '
/^#/ || $1 == "machine" { next }
$8 == "FAIL" { failed[$1 " " $2 " " $3 " " $4 " " $5 " " $6 $7] = 1; nfail++; next }
{
    k = $1 SUBSEP $2 SUBSEP $3 SUBSEP $4 SUBSEP $5
    if (!(k in seen)) { seen[k] = 1; order[++n] = k }
    c = $6 $7                      # ours1 zstd3 ours2 zstd19
    if (!((k, c) in fb)) {
        raw[k] = $8; fb[k, c] = $9; sb[k, c] = $10; enc[k, c] = $11; dec[k, c] = $13
        rnd[k, c] = $15; rss[k, c] = $17
    } else {                       # a repeated run: speeds best of the runs, our bytes must match
        if ($6 == "ours" && ($9 != fb[k, c] || $18 != sha[k, c])) nondet++
        if ($11 + 0 > enc[k, c] + 0) enc[k, c] = $11
        if ($13 + 0 > dec[k, c] + 0) dec[k, c] = $13
        if ($15 != "-" && $15 + 0 < rnd[k, c] + 0) rnd[k, c] = $15
        if ($17 + 0 > rss[k, c] + 0) rss[k, c] = $17
    }
    sha[k, c] = $18
    if ($19 != "" && $19 != "-" && $19 != "ok") bad1++
}
function rt(r, b) { return b > 0 ? sprintf("%.2f", r / b) : "-" }
function mb(v) { return v != "" ? sprintf("%.0f", v / 1024) : "-" }
function rel(a, b) { return (a != "" && b > 0) ? sprintf("%.3f", a / b) : "-" }
function upd(name, v, ctx) { if (!(name in worst) || v < worst[name]) { worst[name] = v; wctx[name] = ctx } }
END {
    for (i = 1; i <= n; i++) {
        split(order[i], f, SUBSEP)
        t = f[1] SUBSEP f[2]
        if (!(t in tseen)) { tseen[t] = 1; torder[++nt] = t }
        rows[t] = rows[t] "\n" order[i]
    }
    for (j = 1; j <= nt; j++) {
        split(torder[j], g, SUBSEP)
        m = g[1]
        printf "\n**%s, %s**\n\n", m, g[2]
        print "| Part | B | D | ratio L1 / -3 | -3 / L1 | ratio L2 / -19 | -19 / L2 | enc MB/s L1 / -3 / L2 / -19 | dec MB/s L1 / L2 | rand ms L2 | RSS MB L2 |"
        print "|---|---|---|---|---|---|---|---|---|---|---|"
        nr = split(substr(rows[torder[j]], 2), rk, "\n")
        for (r = 1; r <= nr; r++) {
            k = rk[r]; split(k, f, SUBSEP)
            ctx = f[2] " " f[3] " " f[4] "M d" f[5]
            printf "| %s | %s | %s | %s / %s | %s | %s / %s | %s | %s / %s / %s / %s | %s / %s | %s | %s |\n", \
                f[3], f[4], f[5], rt(raw[k], sb[k, "ours1"]), rt(raw[k], fb[k, "zstd3"]), \
                rel(fb[k, "zstd3"], fb[k, "ours1"]), rt(raw[k], sb[k, "ours2"]), rt(raw[k], fb[k, "zstd19"]), \
                rel(fb[k, "zstd19"], fb[k, "ours2"]), enc[k, "ours1"], enc[k, "zstd3"], enc[k, "ours2"], \
                enc[k, "zstd19"], dec[k, "ours1"], dec[k, "ours2"], rnd[k, "ours2"], \
                mb(rss[k, "ours2"])
            if (raw[k] < 65536) continue   # tiny parts: frame overhead, not the coder
            if (fb[k, "ours1"] > 0 && fb[k, "zstd3"] != "") upd(m " fast ratio", fb[k, "zstd3"] / fb[k, "ours1"], ctx)
            if (fb[k, "ours2"] > 0 && fb[k, "zstd19"] != "") upd(m " high ratio", fb[k, "zstd19"] / fb[k, "ours2"], ctx)
            upd(m " fast enc", enc[k, "ours1"] + 0, ctx)
            upd(m " high enc", enc[k, "ours2"] + 0, ctx)
            if (f[4] == 1 && (f[5] == 0 || f[5] == 4)) {
                upd(m " dec fast", dec[k, "ours1"] + 0, ctx)
                upd(m " dec high", dec[k, "ours2"] + 0, ctx)
            }
        }
    }
    print "\n**Worst cases (parts of 64 KiB or more)**\n"
    print "| Machine | target | worst | where | pass |"
    print "|---|---|---|---|---|"
    for (j = 1; j <= nt; j++) {
        split(torder[j], g, SUBSEP); m = g[1]
        if (m in mdone) continue
        mdone[m] = 1
        line(m, "fast ratio", ">= 0.9 x zstd -3", 0.9, 1)
        line(m, "high ratio", ">= 0.97 x zstd -19", 0.97, 1)
        line(m, "fast enc", ">= 20 MB/s (G5)", 20, m == "g5")
        line(m, "high enc", ">= 1 MB/s (G5)", 1, m == "g5")
        line(m, "dec fast", "R6 >= 100 MB/s, L1 frames", 100, 1)
        line(m, "dec high", "R6 >= 100 MB/s, L2 frames", 100, 1)
    }
    printf "\nRows failed: %d; R1 oracle failures: %d; repeated runs with other bytes: %d.\n", nfail + 0, bad1 + 0, nondet + 0
}
function line(m, name, target, floor, applies,    w) {
    if (!((m " " name) in worst)) return
    w = worst[m " " name]
    printf "| %s | %s %s | %s | %s | %s |\n", m, name, target, (w < 10 ? sprintf("%.3f", w) : sprintf("%.1f", w)), \
        wctx[m " " name], applies ? (w >= floor ? "yes" : "**no**") : "(reference)"
}
' $MAT
[ -z "$DEC" ] || awk -F'\t' '
$1 == "machine" { next }
{
    k = $1 SUBSEP $2
    if (!(k in seen)) { seen[k] = 1; order[++n] = k }
    v[k, $3, $4] = $6
}
function w(m, name, val, ctx) { if (!((m, name) in lo) || val < lo[m, name]) { lo[m, name] = val; at[m, name] = ctx } }
END {
    print "\n**Decode only (MB/s, 1 MiB blocks, none / 4 MiB dictionary)**\n"
    print "| Machine | Part | ours L1 | ours L2 | CLI -19 (control) |"
    print "|---|---|---|---|---|"
    for (i = 1; i <= n; i++) {
        split(order[i], f, SUBSEP); k = order[i]
        printf "| %s | %s | %s / %s | %s / %s | %s / %s |\n", f[1], f[2], v[k, 1, 0], v[k, 1, 4], \
            v[k, 2, 0], v[k, 2, 4], v[k, "z19", 0], v[k, "z19", 4]
        if (!(f[1] in mseen)) { mseen[f[1]] = 1; mo[++nm] = f[1] }
        for (d = 0; d <= 4; d += 4) {
            w(f[1], "ours", v[k, 1, d] + 0, f[2] " L1 d" d)
            w(f[1], "ours", v[k, 2, d] + 0, f[2] " L2 d" d)
            if ((k, "z19", d) in v) w(f[1], "cli", v[k, "z19", d] + 0, f[2] " d" d)
        }
    }
    print "\n| Machine | R6 worst, ours | where | pass | control worst | where |"
    print "|---|---|---|---|---|---|"
    for (j = 1; j <= nm; j++)
        printf "| %s | %.1f | %s | %s | %s | %s |\n", mo[j], lo[mo[j], "ours"], at[mo[j], "ours"], \
            (lo[mo[j], "ours"] >= 100 ? "yes" : "**no**"), \
            ((mo[j], "cli") in lo) ? sprintf("%.1f", lo[mo[j], "cli"]) : "-", at[mo[j], "cli"]
}
' $DEC
