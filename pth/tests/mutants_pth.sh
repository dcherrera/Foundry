#!/bin/sh
# Red-proof for test_pth_fixture: each mutant removes one check from pth.c; the fixture test must
# fail on every one. Run from the foundry root: sh pth/tests/mutants_pth.sh
set -u
CC=${CC:-cc}
D=build/scratch/pth_mutants
mkdir -p "$D"
fail=0
mutant() {  # name sed-expression
    sed "$2" pth/pth.c > "$D/pth.c"
    if cmp -s pth/pth.c "$D/pth.c"; then echo "mutant $1: did not apply"; fail=1; return; fi
    if ! $CC -std=c11 -O2 -I. -Ipth -o "$D/t" pth/tests/test_pth_fixture.c "$D/pth.c" safetensors/safetensors.c -lm; then
        echo "mutant $1: does not build"; fail=1; return
    fi
    if "$D/t" >/dev/null 2>&1; then echo "mutant $1: SURVIVED"; fail=1; else echo "mutant $1: killed"; fi
}
mutant stored-only   's/if (e->method != 0) {/if (0) {/'
mutant bounds        's/pt->data_size > ze->data_size - (size_t)ti->offset \* elem_size/0/'
mutant row-major     's/(pt->shape\[d\] > 1 \&\& pt->stride\[d\] != (int64_t)n_elements)/0/'
mutant strict-op     's/if ((s->flags \& PT_OPEN_STRICT) \&\& !pk_strict_op(op)) {/if (0) {/'
mutant strict-global 's/(s->flags \& PT_OPEN_STRICT) ? !pk_strict_global(g.sval)/0 ? 0/'
mutant naming        's/if (key->type != PK_T_STRING || val->type != PK_T_TENSOR) return;/return;/'
mutant passthrough   's/r = args.seq.items\[0\];/;/'
mutant memo-grow     's/if (idx >= PK_MEMO_LIMIT) return -1;/if (idx >= 1024) return -1;/'
mutant memoize      's/if (pk_memo_put(s, idx) != 0) return -1;/;/'
mutant bare-strict  's/(pkl->n_tensors > 1 || (flags \& PT_OPEN_STRICT))/(pkl->n_tensors > 1)/'
mutant bare-two     's/(pkl->n_tensors > 1 || (flags \& PT_OPEN_STRICT))/(flags \& PT_OPEN_STRICT)/'
mutant bare-none    's/(pkl->n_tensors > 1 || (flags \& PT_OPEN_STRICT))/1/'
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants killed" || { echo "MUTANTS FAILED"; exit 1; }
