#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# ptx_header_assemble.sh — the fc_cuda_ptx.h to commit after rebuilding some modules.
#
# Writes to stdout: <base>'s preamble, then one block per module in cuda_kernels/Makefile's
# KERNELS order (the generator's order), taking the named modules' blocks from <new> and every
# other block from <base> as it is; exits 1 when a block is missing. <new> may be a whole
# header or just the new blocks (as run_dit_gate.sh prints them).
#
#   bash cuda/tests/ptx_header_assemble.sh <base header> <new> "AUDIO_ENCODER DIT_OPS" > out.h
#   bash cuda/tests/ptx_header_assemble.sh --blocks <header> "AUDIO_ENCODER DIT_OPS"
#       (prints only those blocks, for <new>)
set -euo pipefail
FOUNDRY=$(cd "$(dirname "$0")/../.." && pwd)
if [ "${1:-}" = --blocks ]; then
    awk -v new="$3" '
        BEGIN { m = split(new, nw, " "); for (i = 1; i <= m; i++) want[nw[i]] = 1 }
        /^#define FC_PTX_HAVE_/ { cur = $2; sub(/^FC_PTX_HAVE_/, "", cur) }
        /^#endif \/\* FC_CUDA_PTX_H \*\/$/ { cur = "" }
        cur in want' "$2"
    exit 0
fi
order=$(sed -n 's/^KERNELS = //p' "$FOUNDRY/cuda_kernels/Makefile" | tr 'a-z' 'A-Z')
awk -v order="$order" -v new="$3" '
    FNR == 1 { f++; cur = "" }
    /^#define FC_PTX_HAVE_/ { cur = $2; sub(/^FC_PTX_HAVE_/, "", cur); if (f == 1) inblocks = 1 }
    /^#endif \/\* FC_CUDA_PTX_H \*\/$/ { cur = ""; next }
    cur != "" { c = ++n[f, cur]; L[f, cur, c] = $0; next }
    f == 1 && !inblocks { pre[++np] = $0 }
    END {
        for (i = 1; i <= np; i++) print pre[i]
        m = split(new, nw, " "); for (i = 1; i <= m; i++) isnew[nw[i]] = 1
        k = split(order, o, " ")
        for (i = 1; i <= k; i++) {
            s = (o[i] in isnew) ? 2 : 1
            c = n[s, o[i]]
            if (!c) { print "ptx_header_assemble: no block " o[i] > "/dev/stderr"; exit 1 }
            for (j = 1; j <= c; j++) print L[s, o[i], j]
        }
        print "#endif /* FC_CUDA_PTX_H */"
    }' "$1" "$2"
