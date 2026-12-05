#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Prove the IngotTS encoder tests can fail: build each mutant of the entropy stage, the level-1
# match finder, the dictionary index or level 2 in a scratch copy (ingot/build/mut_enc/), then run
# the C suites (test_its_enc, test_its_enc_fast, test_its_enc_dict, test_its_enc_high) and the CLI
# scripts (test_its_enc.sh: replay / oracle / golden; test_its_enc_{fast,dict,high}.sh: oracle /
# ratio floor / golden / -O0).  Every mutant must be caught: a broken stream fails a round trip, a changed tie
# rule fails the golden hashes, a mutant that only loses ratio fails the ratio floor.
#   Usage: sh ingot/tests/its_enc_mutants.sh   (ITS_MUT_ONLY="its_enc_fast.c its_enc_dict.c": only
#          those files' mutants; space-separated globs)
set -u
cd "$(dirname "$0")/.." || exit 2
M=build/mut_enc
CC=${CC:-cc}
CFLAGS="-std=c11 -O2 -I$M/root -D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE"
[ -x build/its_zstd_tool ] && [ -x build/its_v2_tool ] || { echo "its_enc_mutants: build first (make -C ingot its its2)"; exit 2; }

# file@old@new  (fixed strings; each must occur in the file).  Comments say which check should fail.
MUTANTS='its_enc_fse.c@if (ok[s] && (best < 0 || key[s] > key[best]))@if (ok[s] && (best < 0 || key[s] >= key[best]))
its_enc_fse.c@        return nbits - 1;@        return nbits;
its_enc_fse.c@            for (; run >= 3; run -= 3)@            for (; run > 3; run -= 3)
its_enc_fse.c@e->dnb[s] = c ? (m << 16) - (c << m) : 0;@e->dnb[s] = c ? (m << 16) - (c << m) - 1 : 0;
its_enc_internal.h@    return e->cell[e->start[s]];@    return e->cell[e->start[s] + e->count[s] - 1];
its_enc_huf.c@(i < n && count[leaf[i]] <= pk)@(i < n && count[leaf[i]] < pk)
its_enc_huf.c@        e->code[x->symbol] = (uint16_t)(i >> (t->log - x->bits));@        e->code[x->symbol] = (uint16_t)(i >> (t->log - x->bits + 1));
its_enc_literals.c@    itse_huf_lengths(counts, ITZ_HUF_LOG_MAX, bits);@    itse_huf_lengths(counts, 8, bits);
its_enc_literals.c@    *four = !(one && (!all4 || one < all4));@    *four = all4 != 0;
its_enc_literals.c@    x[(nw - 2) & 1] = itse_fse_first(&e, w[nw - 2]);@    x[(nw - 2) & 1] = e.cell[e.start[w[nw - 2]] + e.count[w[nw - 2]] - 1];
its_enc_literals.c@    for (size_t i = n; i-- > 0;)       /* read backward@    for (size_t i = 0; i < n; i++)       /* read backward
its_enc_seq.c@    } else if (off == rep[0] - 1) {@    } else if (off == rep[0] + 1) {
its_enc_seq.c@static const int order[3] = {ITSE_OF, ITSE_ML, ITSE_LL};@static const int order[3] = {ITSE_LL, ITSE_ML, ITSE_OF};
its_enc_seq.c@    if (!*have || cand->cost < best->cost) {@    if (!*have || cand->cost <= best->cost) {
its_enc_seq.c@itz_highbit32(ll) + 19;@itz_highbit32(ll) + 18;
its_enc_seq.c@    if (prev->valid) {@    if (0) {
its_enc_seq.c@    uint64_t bits = (uint64_t)desc_len * 8 * 256;@    uint64_t bits = 0;
its_enc_seq.c@        if (y >= 2u << 16) {@        if (y >= 3u << 16) {
its_enc_block.c@        if (c->fresh.valid)\n            memcpy(&c->trial.huf, &c->fresh, sizeof(c->trial.huf));@
its_enc_block.c@itse_sequences(c, seq, nseq, &c->trial, c->body + nl, blen - 1 - nl)@itse_sequences(c, seq, nseq, &c->ent, c->body + nl, blen - 1 - nl)
its_enc_block.c@    if (all_equal(blk, blen)) {@    if (0) {
its_enc_fast.c@#define FAST_DEPTH   4@#define FAST_DEPTH   1
its_enc_fast.c@    f->base = f->next;@    f->base = 1;
its_enc_fast.c@gain(n2.len, n2.off) > gain(m.len, m.off) + 4@gain(n2.len, n2.off) > gain(m.len, m.off)
its_enc_fast.c@        itse_rep_update(rep, m.off, (uint32_t)(at - anchor));@
its_enc_fast.c@for (size_t p = pos + 1; p < at + m.len && p <= last; p++)@for (size_t p = at + 2; p < at + m.len && p <= last; p++)
its_enc_internal.h@    return (uint32_t)((v << 24) * ITSE_HASH_PRIME >> (64 - log));@    return (uint32_t)((v << 16) * ITSE_HASH_PRIME >> (64 - log));
its_enc_fast.c@    if ((uint64_t)f->next + (uint64_t)len + 1 >= UINT32_MAX) {@    if (0) {
its_enc_fast.c@        if (n > m.len) {@        if (n >= m.len) {
its_enc_fast.c@            pos += 1 + ((pos - anchor) >> FAST_SKIP);@            pos += 2 + ((pos - anchor) >> FAST_SKIP);
its_enc.c@    itse_fast_frame(e->fast, len);@
its_enc_fast.c@#define FAST_DICT_BELOW 8 @#define FAST_DICT_BELOW 5 
its_enc_fast.c@gain(dm[i].len, dm[i].off) > gain(m.len, m.off)@dm[i].len > m.len
its_enc_fast.c@            m = (fast_match){dm[i].len, dm[i].off};@            m = (fast_match){dm[i].len, dm[i].off + 1};
its_enc_fast.c@    f->hash_log = len <= (1u << 20) ? 17 : 18;@
its_enc_dict.c@    return key[k] < x->content[dp + k] ? -1 : 1;@    return key[k] < x->content[dp + k] ? 1 : -1;
its_enc_dict.c@        out[k++] = (itse_match){top, (uint32_t)(pos + x->len - near)};@        out[k++] = (itse_match){top, (uint32_t)(pos + x->len - near + 1)};
its_enc_dict.c@if (len_at[i] >= top && dp_at[i] >= near)@if (len_at[i] >= top && near == 0)
its_enc_dict.c@    for (size_t i = lo; i > first && lo - i < scan; i--)@    for (size_t i = lo; i > first && lo - i < 0; i--)
its_enc_sais.c@    sa[bkt[chr(t, cs, n - 1)]++] = n - 1;@
its_enc_sais.c@        if (prev == EMPTY || !lms_equal(t, cs, ty, n, prev, pos)) {@        if (prev == EMPTY) {
its_enc_sais.c@    if (names < n1) {@    if (0) {
its_enc_internal.h@    return k == n && n < room ? k + itse_common(src + pos + k, src, room - k) : k;@    return k;
its_enc_internal.h@k + itse_common(src + pos + k, src, room - k)@k + itse_common(src + pos + k, src + 1, room - k)
its_enc_internal.h@    return itse_dict_common(src, pos, x, x->len - (off - pos), room);@    return itse_dict_common(src, pos, x, x->len - (off - pos) + 1, room);
its_enc_internal.h@src[p] == x->content[x->len - (off - p)]@src[p] == x->content[x->len - (off - p) - 1]
its_dict.c@    if (max_level >= ITS_LEVEL_FAST) {@    if (max_level > ITS_LEVEL_FAST) {
its_enc_high.c@    if (price < nd[j].price) {@    if (price <= nd[j].price) {
its_enc_high.c@                    itse_ll_price(pr, 0);@                    0;
its_enc_high.c@    offs[2] = at->litlen ? at->rep[2] : at->rep[0] - 1;@    offs[2] = at->litlen ? at->rep[2] : at->rep[0];
its_enc_high.c@            m = next[1];@            m = next[0];
its_enc_high.c@(uint32_t)(pos + j - nd[j].mlen), nd[j].mlen@(uint32_t)(pos + j - nd[j].mlen + 1), nd[j].mlen
its_enc_high.c@#define HIGH_COMPARES   64@#define HIGH_COMPARES   8
its_enc_high.c@        p += 1 + (top > HIGH_SKIP_FROM@        p += 2 + (top > HIGH_SKIP_FROM
its_enc_high.c@    h->base = h->next;@    h->base = 1;
its_enc_price.c@        prices[s] = lt - itse_log2_q8(count[s] + 1);@        prices[s] = lt;
its_enc_price.c@        if (y >= 2u << 16) {@        if (y > 2u << 16) {
its_enc_price.c@        s->lit[i] >>= 1;@
its_enc_price.c@        p->ml_small[v] = p->ml[c] + 256u * itz_ml_bits[c];@        p->ml_small[v] = p->ml[c];
its_enc.c@    if (bs == 0) {@    if (0) {
its_enc.c@ ||\n        (dict && level >= ITS_LEVEL_FAST && level > dict->max_level))@)'

SRC="$M/root/ingot/ingotts/its_sha256.c $M/root/ingot/ingotts/its_container_format.c
     $M/root/ingot/ingotts/its_dict.c $M/root/ingot/ingotts/its_enc.c $M/root/ingot/ingotts/its_block.c
     $M/root/ingot/ingotts/its_enc_fse.c $M/root/ingot/ingotts/its_enc_huf.c
     $M/root/ingot/ingotts/its_enc_literals.c $M/root/ingot/ingotts/its_enc_seq.c
     $M/root/ingot/ingotts/its_enc_block.c $M/root/ingot/ingotts/its_enc_fast.c
     $M/root/ingot/ingotts/its_enc_dict.c $M/root/ingot/ingotts/its_enc_sais.c
     $M/root/ingot/ingotts/its_enc_price.c $M/root/ingot/ingotts/its_enc_high.c
     $M/root/ingot/ingotts/its_shard_read.c
     $M/root/ingot/ingotts/its_shard_write.c $M/root/ingot/ingotts/its_zstd_frame.c $M/root/ingot/ingotts/its_zstd_entropy.c
     $M/root/ingot/ingotts/its_zstd_literals.c $M/root/ingot/ingotts/its_xxh64.c"
SEQ="$M/root/ingot/ingotts/its_zstd_seq.c"

fresh() {
    rm -rf "$M/root"
    mkdir -p "$M/root/ingot/tests"
    cp -R ingotts "$M/root/ingot/"
    cp tests/its_test_util.h tests/its_enc_test_util.h "$M/root/ingot/tests/"
}

build() {
    rm -f "$M"/bin_*
    $CC $CFLAGS -o "$M/bin_test_its_enc" tests/test_its_enc.c $SRC $SEQ 2>/dev/null &&
        $CC $CFLAGS -o "$M/bin_test_its_enc_fast" tests/test_its_enc_fast.c $SRC $SEQ -lpthread 2>/dev/null &&
        $CC $CFLAGS -o "$M/bin_test_its_enc_dict" tests/test_its_enc_dict.c $SRC $SEQ -lpthread 2>/dev/null &&
        $CC $CFLAGS -o "$M/bin_test_its_enc_high" tests/test_its_enc_high.c $SRC $SEQ -lpthread 2>/dev/null &&
        $CC $CFLAGS -o "$M/bin_its_enc_tool" tests/its_enc_tool.c $SRC 2>/dev/null &&
        $CC $(echo "$CFLAGS" | sed 's/-O2/-O0/') -o "$M/bin_its_enc_tool_O0" tests/its_enc_tool.c $SRC 2>/dev/null
}

# Prints the number of suites that failed (0 = mutant survived).
suites() {
    n=0
    "$M/bin_test_its_enc" tests/data >/dev/null 2>&1 || n=$((n + 1))
    "$M/bin_test_its_enc_fast" tests/data >/dev/null 2>&1 || n=$((n + 1))
    mkdir -p "$M/work"
    "$M/bin_test_its_enc_dict" tests/data "$M/work" >/dev/null 2>&1 || n=$((n + 1))
    "$M/bin_test_its_enc_high" tests/data >/dev/null 2>&1 || n=$((n + 1))
    ITS_ENC_TOOL="$M/bin_its_enc_tool" ITS_ENC_CORPUS="$M/corpus" sh tests/test_its_enc.sh \
        > "$M/last.log" 2>&1 || n=$((n + 1))
    ITS_ENC_TOOL="$M/bin_its_enc_tool" ITS_ENC_TOOL_O0="$M/bin_its_enc_tool_O0" \
        ITS_FAST_CORPUS="$M/fcorpus" sh tests/test_its_enc_fast.sh >> "$M/last.log" 2>&1 || n=$((n + 1))
    ITS_ENC_TOOL="$M/bin_its_enc_tool" ITS_ENC_TOOL_O0="$M/bin_its_enc_tool_O0" \
        ITS_DICT_CORPUS="$M/dcorpus" sh tests/test_its_enc_dict.sh >> "$M/last.log" 2>&1 || n=$((n + 1))
    ITS_ENC_TOOL="$M/bin_its_enc_tool" ITS_ENC_TOOL_O0="$M/bin_its_enc_tool_O0" \
        ITS_HIGH_CORPUS="$M/hcorpus" sh tests/test_its_enc_high.sh >> "$M/last.log" 2>&1 || n=$((n + 1))
    echo $n
}

caught=0
total=0
rm -rf "$M"
fresh
build || { echo "its_enc_mutants: the unmutated code does not build"; exit 2; }
base=$(suites)
[ "$base" -eq 0 ] || { echo "its_enc_mutants: unmutated code fails $base suites"; exit 1; }
printf '%s\n' "$MUTANTS" > "$M/list"
while IFS='@' read -r file old new; do
    total=$((total + 1))
    keep=0
    set -f
    for g in ${ITS_MUT_ONLY:-*}; do case "$file" in $g) keep=1 ;; esac; done
    set +f
    [ $keep = 1 ] || { total=$((total - 1)); continue; }
    fresh
    OLD=$old NEW=$new perl -0pi -e '$o = $ENV{OLD}; $o =~ s/\\n/\n/g; $w = $ENV{NEW}; $w =~ s/\\n/\n/g;
        $n = s/\Q$o\E/$w/; die "pattern not found\n" unless $n' "$M/root/ingot/ingotts/$file" ||
        { echo "mutant $total: pattern not found in $file"; continue; }
    if ! build; then echo "mutant $total ($file): does not build"; continue; fi
    f=$(suites)
    cp "$M/last.log" "$M/log.$total"
    why=$(grep -m1 -oE 'FAIL: (golden|replay total|replay [^:]*: ours|ours|cli|synth|our decoder)' "$M/last.log")
    if [ "$f" -gt 0 ]; then caught=$((caught + 1)); v=caught; else v=MISSED; fi
    echo "mutant $total ($file): $v ($f suites failed${why:+; first script failure: $why})"
done < "$M/list"
echo "its_enc_mutants: $caught of $total caught"
[ "$caught" -eq "$total" ]
