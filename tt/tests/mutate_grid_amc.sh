#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# mutate_grid_amc.sh MUTANT IN OUT — write IN (kernels/resident_matmul_amc.h or its protocol
# header) to OUT, mutated when MUTANT targets that file and copied unchanged otherwise, for
# Makefile.gridamc's `mutants` target. Refuses (exit 2) when the edit did not apply, so a
# mutant that silently became the original can never pass as "vacuous".
set -eu
mutant=$1 in=$2 out=$3
case "$mutant" in
announce_early | no_flush | no_ready_wait | no_ring_check | no_tag | areuse_refused) ;;
*) echo "unknown mutant $mutant" >&2; exit 2 ;;
esac
python3 - "$mutant" "$in" "$out" <<'PY'
import os, sys
mutant, src, dst = sys.argv[1:4]
# Each mutant is a list of (from, to) edits; every one must apply exactly once.
edits = {
    # a receiver announces block b+1 BEFORE it has waited for its compute to free the chunk
    "announce_early": [
        ("        if (ok && more) {\n",
         "        if (ok && more && !leader)\n            ftamc_receiver_announce(link);\n"
         "        if (ok && more) {\n"),
        ("                if (!leader)\n                    ftamc_receiver_announce(link);\n", ""),
    ],
    "no_flush": [("    ft_tensix_noc_writes_flushed_barrier();\n    link->arrivals++;",
                  "    link->arrivals++;")],
    "no_ready_wait": [("link->ready_need, false);", "0u, false);")],
    "no_ring_check": [("if (!ftamc_ring_is_aligned(a_pages)) {", "if (0) {")],
    "no_tag": [("code = ftamc_wait_word(link, link->tag_address, tag, true);",
                "code = FT_TENSIX_MULTICAST_OK;")],
    # the reader refuses BYTES A-REUSE outright (what refused every grid descriptor on the card)
    "areuse_refused": [("FTAMC_FLAG_ROW0 | FTAMC_FLAG_PROBE_NO_READ | FTAMC_FLAG_A_REUSE_RED)",
                        "FTAMC_FLAG_ROW0 | FTAMC_FLAG_PROBE_NO_READ | FTAMC_FLAG_A_REUSE_RED | FTAMC_FLAG_A_REUSE)")],
}[mutant]
target = "resident_matmul_amc_protocol.h" if mutant == "areuse_refused" else "resident_matmul_amc.h"
text = open(src).read()
if os.path.basename(src) != target:
    edits = []
for frm, to in edits:
    if text.count(frm) != 1:
        sys.exit("mutant %s: pattern found %d times: %r" % (mutant, text.count(frm), frm))
    text = text.replace(frm, to)
open(dst, "w").write(text)
PY