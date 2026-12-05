/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_enc_high.c
 * @brief  Level 2 (high): binary-tree match finder over the frame plus the dictionary's suffix
 *         array, and a forward price-based optimal parse in windows of up to 4,096 positions.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
/*
 * Match finder at a position: the three offsets the repeat codes name there (rep0-2, or rep1,
 * rep2, rep0 - 1 after a match); then the frame's binary tree for the position's 4-byte hash
 * bucket (suffixes in byte order, HIGH_COMPARES nodes at most; the position is inserted as the new
 * root on the way down); then the dictionary (its_enc_dict.c, HIGH_DICT_SCAN suffix-array
 * neighbours each side).  Each candidate kept is strictly longer than every one before it.  Hash
 * chains (spec §17.7's first choice) stayed 5% over `zstd -19` even 1,024 deep, so the spec's
 * binary-tree fallback is used (8 B per position; §17.17 E5).  Positions skipped by the parser are
 * inserted later without a search, and inside a repeat longer than HIGH_SKIP_FROM bytes up to
 * HIGH_SKIP_MAX of them are left out.
 *
 * Parser: node i of a window is the cheapest way found to reach window start + i.  Each node in
 * order relaxes a literal edge (literal price + the change in literal-length price) and, for every
 * candidate, a match edge per length (offset code through the node's repeat offsets + match-length
 * price + the next sequence's zero literal length).  Lengths up to a repeat candidate's use it;
 * longer ones use the shortest other candidate that reaches them.  A strictly lower price replaces
 * a node; ties keep the earlier edge (literal, then repeats, then the others in order).  The window
 * ends at HIGH_WINDOW positions (backtracked from its furthest node) or at the block end; a
 * candidate of HIGH_SUFFICIENT bytes or more is committed at once.  After each window the committed
 * sequences are counted into the running statistics and the prices recomputed (its_enc_price.c).
 * Integers only.
 */
#include "ingot/ingotts/its_enc_internal.h"

#include <stdlib.h>

#define HIGH_HASH_LOG   20
#define HIGH_COMPARES   64
#define HIGH_BT_MAX     4096       /* suffixes are ordered on at most this many bytes */
#define HIGH_SKIP_FROM  384
#define HIGH_SKIP_MAX   192
#define HIGH_DICT_SCAN  8           /* dictionary suffix-array neighbours measured each side */
#define HIGH_MIN        3
#define HIGH_WINDOW     4096
#define HIGH_SUFFICIENT 256
#define HIGH_NODES      (HIGH_WINDOW + HIGH_SUFFICIENT + 1)
#define HIGH_CAND       (sizeof(((itse_high *)0)->cand) / sizeof(itse_match))
#define PRICE_INF       UINT32_MAX

itse_high *itse_high_new(size_t block_max)
{
    itse_high *h = calloc(1, sizeof(*h));

    if (!h)
        return NULL;
    h->tree_len = block_max ? block_max : 1;
    h->head = calloc((size_t)1 << HIGH_HASH_LOG, sizeof(*h->head));
    h->tree = calloc(2 * h->tree_len, sizeof(*h->tree));
    h->node = calloc(HIGH_NODES, sizeof(*h->node));
    h->path = calloc(HIGH_NODES / HIGH_MIN + 1, sizeof(*h->path));
    h->base = h->next = 1;
    if (!h->head || !h->tree || !h->node || !h->path) {
        itse_high_free(h);
        return NULL;
    }
    return h;
}

void itse_high_free(itse_high *h)
{
    if (!h)
        return;
    free(h->head);
    free(h->tree);
    free(h->node);
    free(h->path);
    free(h);
}

void itse_high_frame(itse_high *h, size_t len)
{
    if ((uint64_t)h->next + (uint64_t)len + 1 >= UINT32_MAX) {
        memset(h->head, 0, ((size_t)1 << HIGH_HASH_LOG) * sizeof(*h->head));
        h->next = 1;
    }
    h->base = h->next;
    h->next = h->base + (uint32_t)len + 1;
    h->inserted = 0;
}

/* Hash of the 4 bytes at p, assembled little-endian. */
static inline uint32_t hash4(const uint8_t *p)
{
    uint64_t v = (uint64_t)p[0] | (uint64_t)p[1] << 8 | (uint64_t)p[2] << 16 | (uint64_t)p[3] << 24;

    return (uint32_t)((v << 32) * ITSE_HASH_PRIME >> (64 - HIGH_HASH_LOG));
}

/*
 * Insert frame position p (4 bytes left) as the root of its hash bucket's binary tree: suffixes
 * ordered byte-wise on at most HIGH_BT_MAX bytes, at most HIGH_COMPARES nodes visited.  A node
 * that ties on all compared bytes, and its subtrees, are dropped (they cannot be ordered).  With c,
 * every match longer than *best (capped at room bytes) is appended to c[*k..].
 * @return the longest common prefix met
 */
static size_t tree_insert(itse_high *h, const uint8_t *src, size_t len, size_t p, itse_match *c,
                          size_t *k, uint32_t *best, size_t room)
{
    uint32_t x = hash4(src + p), m = h->head[x];
    uint32_t *smaller = &h->tree[2 * p], *larger = &h->tree[2 * p + 1];
    size_t lsm = 0, llg = 0, limit = len - p < HIGH_BT_MAX ? len - p : HIGH_BT_MAX, top = 0;

    h->head[x] = h->base + (uint32_t)p;
    for (int n = 0; n < HIGH_COMPARES && m >= h->base; n++) {
        size_t mp = m - h->base, l = lsm < llg ? lsm : llg;
        uint32_t *next = &h->tree[2 * mp];

        if (mp >= p)                  /* only earlier positions (never another level's entries) */
            break;
        l += itse_common(src + p + l, src + mp + l, limit - l);
        if (l > top)
            top = l;
        if (c) {
            uint32_t r = (uint32_t)(l < room ? l : room);

            if (r > *best && *k < HIGH_CAND) {
                c[(*k)++] = (itse_match){r, (uint32_t)(p - mp)};
                *best = r;
            }
        }
        if (l == limit)
            break;
        if (src[mp + l] < src[p + l]) {
            *smaller = m;
            lsm = l;
            smaller = next + 1;
            m = next[1];
        } else {
            *larger = m;
            llg = l;
            larger = next;
            m = next[0];
        }
    }
    *smaller = *larger = 0;
    return top;
}

/* Insert the frame positions below upto that are not yet in the trees; inside a repeat longer than
 * HIGH_SKIP_FROM bytes the next min(HIGH_SKIP_MAX, length - HIGH_SKIP_FROM) are left out. */
static void insert_to(itse_high *h, const uint8_t *src, size_t len, size_t upto)
{
    size_t p = h->inserted;

    while (p < upto && p + 4 <= len) {
        size_t top = tree_insert(h, src, len, p, NULL, NULL, NULL, 0);

        size_t skip = top > HIGH_SKIP_FROM ? top - HIGH_SKIP_FROM : 0;

        p += 1 + (skip < HIGH_SKIP_MAX ? skip : HIGH_SKIP_MAX);
    }
    if (p > h->inserted)
        h->inserted = p > upto ? p : upto;
}

/* Candidates at pos (at most room bytes) for a path at node at: repeats into h->cand[0..*nrep),
 * then strictly longer tree and dictionary candidates up to *n.  @return the longest (0 if none) */
static uint32_t find_matches(itse_high *h, const uint8_t *src, size_t len, size_t pos, size_t room,
                             const itse_node *at, const itse_dindex *dx, size_t *nrep, size_t *n)
{
    itse_match *c = h->cand;
    uint32_t offs[3], best = HIGH_MIN - 1;
    size_t k = 0;

    offs[0] = at->litlen ? at->rep[0] : at->rep[1];
    offs[1] = at->litlen ? at->rep[1] : at->rep[2];
    offs[2] = at->litlen ? at->rep[2] : at->rep[0] - 1;
    for (int i = 0; i < 3; i++) {
        if (offs[i] == 0 || (i > 0 && offs[i] == offs[0]) || (i > 1 && offs[i] == offs[1]))
            continue;
        uint32_t l = (uint32_t)itse_hist_common(src, pos, offs[i], room, dx);

        if (l >= HIGH_MIN) {
            c[k++] = (itse_match){l, offs[i]};
            if (l > best)
                best = l;
        }
    }
    *nrep = k;
    if (pos + 4 <= len) {          /* the frame's tree (pos becomes its bucket's root) */
        tree_insert(h, src, len, pos, c, &k, &best, room);
        if (h->inserted < pos + 1)
            h->inserted = pos + 1;
    }
    if (dx && best < HIGH_SUFFICIENT) {
        size_t nd = itse_dict_matches(dx, src, pos, room, best, HIGH_DICT_SCAN, c + k,
                                      HIGH_CAND - k);

        if (nd)
            best = c[k + nd - 1].len;
        k += nd;
    }
    *n = k;
    return best >= HIGH_MIN ? best : 0;
}

/* Node j as reached by an edge, if strictly cheaper; nodes past *last start unreached. */
static inline void relax(itse_node *nd, size_t *last, size_t j, uint32_t price, uint32_t mlen,
                         uint32_t off, uint32_t litlen, const uint32_t *rep)
{
    while (*last < j)
        nd[++*last].price = PRICE_INF;
    if (price < nd[j].price) {
        nd[j] = (itse_node){price, mlen, off, litlen, {rep[0], rep[1], rep[2]}};
    }
}

/* Match edges from node cur (at position pos) for lengths lo..hi of offset off. */
static void relax_match(itse_node *nd, size_t *last, size_t cur, const itse_prices *pr,
                        uint32_t off, uint32_t lo, uint32_t hi)
{
    uint32_t rep[3] = {nd[cur].rep[0], nd[cur].rep[1], nd[cur].rep[2]};
    uint32_t base = nd[cur].price + itse_of_price(pr, itse_rep_update(rep, off, nd[cur].litlen)) +
                    itse_ll_price(pr, 0);

    for (uint32_t ml = lo; ml <= hi; ml++)
        relax(nd, last, cur + ml, base + itse_ml_price(pr, ml), ml, off, 0, rep);
}

/* Sequences of the path ending at node end (window starting at pos) into seq from *ns; *anchor
 * moves past each match. */
static void emit_path(itse_high *h, size_t pos, size_t end, size_t *anchor, its_seq *seq,
                      size_t *ns)
{
    const itse_node *nd = h->node;
    itse_path_match *pm = h->path;
    size_t np = 0, j = end;

    while (j > 0) {
        if (nd[j].mlen) {
            pm[np++] = (itse_path_match){(uint32_t)(pos + j - nd[j].mlen), nd[j].mlen, nd[j].off};
            j -= nd[j].mlen;
        } else {
            j--;
        }
    }
    while (np-- > 0) {
        seq[(*ns)++] = (its_seq){(uint32_t)(pm[np].start - *anchor), pm[np].len, pm[np].off};
        *anchor = pm[np].start + pm[np].len;
    }
}

/* Count seq[from..to) (starting at frame position *at, offsets coded through rep) into st and
 * reprice: the parser learns from its own output as it goes. */
static void learn(itse_stats *st, itse_prices *pr, const uint8_t *src, const its_seq *seq,
                  size_t from, size_t to, size_t *at, uint32_t *rep)
{
    size_t covered = 0;

    if (from == to)
        return;
    for (size_t i = from; i < to; i++)
        covered += seq[i].lit_len + seq[i].match_len;
    itse_stats_add(st, src + *at, covered, seq + from, to - from, rep);
    for (size_t i = from; i < to; i++)
        itse_rep_update(rep, seq[i].offset, seq[i].lit_len);
    *at += covered;
    itse_prices_from_stats(pr, st);
}

size_t itse_high_parse(itse_high *h, const uint8_t *src, size_t len, size_t bs, size_t be,
                       const uint32_t *rep_in, const itse_dindex *dx, itse_stats *st,
                       itse_prices *pr, its_seq *seq)
{
    itse_node *nd = h->node;
    size_t pos = bs, anchor = bs, ns = 0, learned = 0, at = bs;
    uint32_t lrep[3] = {rep_in[0], rep_in[1], rep_in[2]};

    nd[0] = (itse_node){0, 0, 0, 0, {rep_in[0], rep_in[1], rep_in[2]}};
    while (pos < be) {
        size_t last = 0, cur = 0, nrep = 0, n = 0;
        int committed = 0;

        nd[0].litlen = (uint32_t)(pos - anchor);
        nd[0].price = itse_ll_price(pr, nd[0].litlen);
        nd[0].mlen = 0;
        for (; cur <= last && cur < HIGH_WINDOW && pos + cur < be; cur++) {
            size_t p = pos + cur, room = be - p;

            insert_to(h, src, len, p);
            relax(nd, &last, cur + 1,
                  nd[cur].price + pr->lit[src[p]] + itse_ll_price(pr, nd[cur].litlen + 1) -
                      itse_ll_price(pr, nd[cur].litlen),
                  0, 0, nd[cur].litlen + 1, nd[cur].rep);
            if (room < HIGH_MIN)
                continue;
            uint32_t longest = find_matches(h, src, len, p, room, &nd[cur], dx, &nrep, &n);

            if (longest >= HIGH_SUFFICIENT) {   /* commit the path to cur, then this match */
                size_t k = 0;

                while (h->cand[k].len != longest)
                    k++;
                emit_path(h, pos, cur, &anchor, seq, &ns);
                uint32_t rep[3] = {nd[cur].rep[0], nd[cur].rep[1], nd[cur].rep[2]};

                itse_rep_update(rep, h->cand[k].off, nd[cur].litlen);
                seq[ns++] = (its_seq){(uint32_t)(p - anchor), longest, h->cand[k].off};
                anchor = pos = p + longest;
                nd[0] = (itse_node){0, 0, 0, 0, {rep[0], rep[1], rep[2]}};
                committed = 1;
                if (st)
                    learn(st, pr, src, seq, learned, ns, &at, lrep);
                learned = ns;
                break;
            }
            for (size_t k = 0; k < nrep; k++)
                relax_match(nd, &last, cur, pr, h->cand[k].off, HIGH_MIN, h->cand[k].len);
            for (size_t k = nrep, lo = HIGH_MIN; k < n; lo = h->cand[k++].len + 1)
                relax_match(nd, &last, cur, pr, h->cand[k].off, (uint32_t)lo, h->cand[k].len);
        }
        if (committed)
            continue;
        size_t end = pos + cur >= be ? be - pos : last;

        emit_path(h, pos, end, &anchor, seq, &ns);
        if (st)
            learn(st, pr, src, seq, learned, ns, &at, lrep);
        learned = ns;
        nd[0] = nd[end];
        pos += end;
    }
    insert_to(h, src, len, be);
    return ns;
}
