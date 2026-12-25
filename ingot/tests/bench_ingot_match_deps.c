/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_ingot_match_deps.c
 * @brief  The dependency shape of a model's match (mode 7) tensors, the numbers that bound an
 *         on-device decode at load: byte and weight share per mode; partners per unit, self
 *         partner distances, source fan-in; the critical path and the makespan on P chains of a
 *         schedule in which a half-warp decodes one 2^18-weight block (16 weights a step) and a
 *         row waits for its partner rows; and the BF16 bytes that must stay resident as sources
 *         when the files decode in payload order. Reads only directories and match prefixes.
 *   Usage: build/bench_ingot_match_deps [--model strict|relaxed] [--chains P] [--barrier] [-v]
 *          FILE.ingot [FILE.ingot ...]   (shards in decode order; external refs by name)
 *   Models: strict = a self tensor's blocks in order (one chain a tensor, as the format says);
 *          relaxed = every block its own chain, each row waiting only for the rows it reads.
 *          P = 0 (default): unlimited chains (the critical path). Chains are taken in payload
 *          order by the first free of P workers, which wait (spin) on the rows they need.
 *          --barrier: one tensor at a time (a loader that decodes tensor by tensor);
 *          --barrier-layer: one walk per layer (runs of ".layers.N.").
 *          --stages N (<= 8): bytes of partner rows each stage of an even layer split reads from
 *          other stages (a multi-die load copies them into the reading die's pool).
 *   Out:   "#"-free tab lines: mode / match / selfdist / fanin / resident / path; with -v one
 *          "tensor" line per match entry. Times are in steps (16 weights).
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/codec/ingot_match.h"
#include "ingot/codec/ingot_tensor_codec.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_error.h"

enum { BLOCK = 1u << 18, STEP = 16, MODES = 16, DIST_BUCKETS = 6 };

/** One directory entry of any file, in global payload order. */
typedef struct {
    const char *name;
    int mode;
    uint64_t rows, cols, bytes;
    float *row_done; /* [rows]: step at which each row is decoded (NULL: available at 0) */
    float done;      /* the last row */
    double tdone;    /* tensor-level model: whole sources first */
    long last_use;   /* last global position of an entry reading it, or -1 */
    long whole_last; /* last reader of the whole tensor (column units), or -1 */
    int32_t *row_last; /* [rows]: last reader of each row unit (NULL: none yet; -1 none) */
    int stage;         /* --stages: the pipeline stage of its layer, -1 outside the layers */
    uint8_t *xmask;    /* [rows]: bit t = stage t (another stage) reads this row */
    uint32_t xwhole;   /* bit t = stage t reads it by columns (the whole tensor) */
} tens;

static tens *all;
static long all_count;

/* Workers of a P-chain schedule: free times, a binary min-heap. */
static double *heap;
static long heap_n;

static void heap_push(double t) {
    long i = heap_n++;
    while (i > 0 && heap[(i - 1) / 2] > t) {
        heap[i] = heap[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    heap[i] = t;
}

static double heap_pop(void) {
    double top = heap[0], last = heap[--heap_n];
    long i = 0;
    for (;;) {
        long c = 2 * i + 1;
        if (c >= heap_n)
            break;
        if (c + 1 < heap_n && heap[c + 1] < heap[c])
            c++;
        if (heap[c] >= last)
            break;
        heap[i] = heap[c];
        i = c;
    }
    if (heap_n)
        heap[i] = last;
    return top;
}

static long chains_p;
static int barrier_mode;   /* 1: one tensor at a time; 2: one layer at a time (a walk per layer) */
static long barrier_layer = -2;
static double barrier_next;  /* layer mode: when the current layer's walk ends */
static double barrier_t;
static double chain_start(void) {
    double t = chains_p ? heap_pop() : 0.0;
    return t > barrier_t ? t : barrier_t;
}
static void chain_end(double t) {
    if (chains_p)
        heap_push(t);
}

static float row_done_of(const tens *s, uint64_t r) { return s->row_done ? s->row_done[r] : 0.f; }

/** A match target's sources resolved to global tensors. */
typedef struct {
    const ingot_match_params *p;
    tens *t;
    tens *src[INGOT_MATCH_MAX_SOURCES]; /* self: t */
    float *col_prefix[INGOT_MATCH_MAX_SOURCES]; /* column sources: prefix max of row_done */
    float *unit_dep; /* [U]: latest row-unit partner row */
    float unit_full; /* max of unit_dep (a column target's full row) */
    uint32_t col_mask_unit_any; /* column sources used by any unit */
} target;

/* Dependency of the segment [c0, c1) of D's row r. */
static float segment_dep(const target *g, uint64_t r, uint64_t c0, uint64_t c1) {
    const ingot_match_params *p = g->p;
    float dep = 0.f;
    if (p->axis == INGOT_PREDICT_ROWS) {
        dep = g->unit_dep[r];
        for (uint32_t s = 0; s < p->source_count; s++)
            if ((g->col_mask_unit_any >> s & 1) && g->col_prefix[s]) {
                /* the unit reads rows c0..c1-1 of a column source: conservative prefix max */
                float v = g->col_prefix[s][c1 - 1];
                dep = v > dep ? v : dep;
            }
        return dep;
    }
    if (c0 == 0 && c1 == g->t->cols)
        dep = g->unit_full;
    else
        for (uint64_t u = c0; u < c1; u++)
            dep = g->unit_dep[u] > dep ? g->unit_dep[u] : dep;
    for (uint32_t s = 0; s < p->source_count; s++)
        if (g->col_mask_unit_any >> s & 1) {
            float v = row_done_of(g->src[s], r);
            dep = v > dep ? v : dep;
        }
    return dep;
}

/* Walk block b from time t; the time it ends. */
static double walk_block(target *g, uint64_t b, double t) {
    tens *d = g->t;
    uint64_t total = d->rows * d->cols, lo = b * BLOCK, hi = lo + BLOCK < total ? lo + BLOCK : total;
    for (uint64_t pos = lo; pos < hi;) {
        uint64_t r = pos / d->cols, c0 = pos % d->cols;
        uint64_t c1 = d->cols - c0 > hi - pos ? c0 + (hi - pos) : d->cols;
        float dep = segment_dep(g, r, c0, c1);
        t = (t > dep ? t : dep) + (double)(c1 - c0) / STEP;
        if ((float)t > d->row_done[r])
            d->row_done[r] = (float)t;
        pos += c1 - c0;
    }
    return t;
}

typedef struct {
    uint64_t entries[MODES], weights[MODES], src_bytes[MODES], pay_bytes[MODES];
    uint64_t match_self, match_self_weights, units, partners, unit_weights_k;
    uint64_t part_self, part_entry, part_ext, part_plain_src;
    uint64_t dist[DIST_BUCKETS], fanin_max, fanin_sum;
    double cp, tcp;
    const char *cp_name, *tcp_name;
} totals;

static int dist_bucket(uint64_t d) {
    return d <= 1 ? 0 : d <= 3 ? 1 : d <= 15 ? 2 : d <= 63 ? 3 : d <= 255 ? 4 : 5;
}

static tens *find_name(const char *name, long before) {
    for (long i = before - 1; i >= 0; i--)
        if (all[i].name && !strcmp(all[i].name, name))
            return &all[i];
    return NULL;
}

/* Row r of s is read by the entry at gpos. @return 0 or -1 (no memory) */
static int mark_row(tens *s, uint64_t r, long gpos) {
    if (!s->row_last) {
        if (!(s->row_last = malloc((s->rows ? s->rows : 1) * sizeof(int32_t))))
            return -1;
        for (uint64_t k = 0; k < s->rows; k++)
            s->row_last[k] = -1;
    }
    s->row_last[r] = (int32_t)gpos;
    return 0;
}

static int stages; /* --stages N: rows read across an even split of the layers into N stages */

static long name_layer(const char *name) {
    const char *at = strstr(name, ".layers.");
    return at ? strtol(at + 8, NULL, 10) : -1;
}

/* Stage t reads row r of s (r = -1: the whole tensor). @return 0 or -1 (no memory) */
static int mark_cross(tens *s, int t, int64_t r) {
    if (!stages || s->stage < 0 || t < 0 || s->stage == t)
        return 0;
    if (r < 0) {
        s->xwhole |= 1u << t;
        return 0;
    }
    if (!s->xmask && !(s->xmask = calloc(s->rows ? s->rows : 1, 1)))
        return -1;
    s->xmask[r] |= (uint8_t)(1u << t);
    return 0;
}

static int strict_model;
static int verbose;

/* One match entry at global position gpos: stats, resolve, schedule. */
static int do_match(ingot_reader *r, size_t i, long gpos, long first, totals *tt) {
    const ingot_entry *e = ingot_reader_entry(r, i);
    uint64_t size = 0;
    const uint8_t *pay = ingot_reader_payload(r, i, &size);
    if (!pay || size < INGOT_PAYLOAD_FRAME_BYTES)
        return -INGOT_EFORMAT;
    uint64_t rows, cols, used = 0;
    ingot_entry_rows_cols(e, &rows, &cols);
    ingot_match_decoder *dec = NULL;
    int rc = ingot_match_decoder_open(rows, cols, pay + INGOT_PAYLOAD_FRAME_BYTES,
                                      size - INGOT_PAYLOAD_FRAME_BYTES, &dec, &used);
    if (rc)
        return rc;
    const ingot_match_params *p = ingot_match_decoder_params(dec);
    if (barrier_mode == 2) {
        const char *at = strstr(e->name, ".layers.");
        long layer = at ? strtol(at + 8, NULL, 10) : -1;
        if (layer != barrier_layer)
            barrier_t = barrier_next; /* a new walk starts when the last one ended */
        barrier_layer = layer;
    }
    target g = {.p = p, .t = &all[gpos]};
    tens *d = g.t;
    d->row_done = calloc(rows ? rows : 1, sizeof(float));
    g.unit_dep = calloc(p->units ? p->units : 1, sizeof(float));
    if (!d->row_done || !g.unit_dep)
        rc = -INGOT_ENOMEM;
    int self = 0;
    uint32_t fanin = 0;
    double tstart = 0;
    for (uint32_t s = 0; !rc && s < p->source_count; s++) {
        uint32_t ref = p->source[s].ref;
        if (p->source[s].self) {
            g.src[s] = d;
            self = 1;
        } else if (ref < ingot_reader_count(r)) {
            g.src[s] = &all[first + ref];
        } else {
            const ingot_entry *x = ingot_reader_ref(r, ref - ingot_reader_count(r));
            g.src[s] = x ? find_name(x->name, first) : NULL;
            if (!g.src[s]) {
                fprintf(stderr, "%s: external ref %s not in the earlier files (taken as ready)\n",
                        e->name, x ? x->name : "?");
            }
        }
        if (g.src[s] && g.src[s] != d) {
            fanin++;
            g.src[s]->last_use = gpos;
            if (p->source[s].axis != INGOT_PREDICT_ROWS) {
                g.src[s]->whole_last = gpos;
                mark_cross(g.src[s], d->stage, -1);
            }
            tstart = g.src[s]->tdone > tstart ? g.src[s]->tdone : tstart;
            if (p->source[s].axis != INGOT_PREDICT_ROWS && g.src[s]->row_done) {
                uint64_t n = g.src[s]->rows;
                if (!(g.col_prefix[s] = malloc(n * sizeof(float)))) {
                    rc = -INGOT_ENOMEM;
                    break;
                }
                float m = 0.f;
                for (uint64_t k = 0; k < n; k++) {
                    m = g.src[s]->row_done[k] > m ? g.src[s]->row_done[k] : m;
                    g.col_prefix[s][k] = m;
                }
            }
        }
    }
    /* per-unit stats and the row-unit dependency */
    uint64_t units = p->units, ksum = 0;
    for (uint64_t u = 0; !rc && u < units; u++) {
        uint32_t k = p->k[u];
        tt->units++;
        tt->partners += k;
        tt->unit_weights_k += (uint64_t)k * p->unit_len;
        float dep = 0.f;
        for (uint32_t j = 0; j < k; j++) {
            uint32_t s = p->link[u * INGOT_MATCH_MAX_K + j];
            uint64_t idx = p->index[u * INGOT_MATCH_MAX_K + j];
            tens *src = g.src[s];
            if (p->source[s].self) {
                tt->part_self++;
                tt->dist[dist_bucket(u - idx)]++;
            } else if (p->source[s].ref < ingot_reader_count(r)) {
                tt->part_entry++;
            } else {
                tt->part_ext++;
            }
            if (src && src->mode != INGOT_MODE_MATCH && src != d)
                tt->part_plain_src++;
            if (p->source[s].axis == INGOT_PREDICT_ROWS) {
                float v = src ? row_done_of(src, idx) : 0.f;
                dep = v > dep ? v : dep;
                if (src && src != d && (mark_row(src, idx, gpos) || mark_cross(src, d->stage, (int64_t)idx))) {
                    rc = -INGOT_ENOMEM;
                    break;
                }
            } else {
                g.col_mask_unit_any |= 1u << s;
            }
        }
        if (rc)
            break;
        g.unit_dep[u] = dep;
        g.unit_full = dep > g.unit_full ? dep : g.unit_full;
        ksum += k;
    }
    if (rc)
        goto out;
    /* schedule: the format's order (strict self) or data dependencies only (relaxed) */
    uint64_t total = rows * cols, blocks = (total + BLOCK - 1) / BLOCK;
    if (self && strict_model) {
        double t = chain_start();
        for (uint64_t b = 0; b < blocks; b++)
            t = walk_block(&g, b, t);
        chain_end(t);
    } else {
        for (uint64_t b = 0; b < blocks; b++)
            chain_end(walk_block(&g, b, chain_start()));
    }
    for (uint64_t k = 0; k < rows; k++)
        d->done = d->row_done[k] > d->done ? d->row_done[k] : d->done;
    if (barrier_mode == 1)
        barrier_t = d->done;
    if (barrier_mode == 2)
        barrier_next = d->done > barrier_next ? d->done : barrier_next;
    double dur = self ? (double)total / STEP : (double)(total < BLOCK ? total : BLOCK) / STEP;
    d->tdone = tstart + dur;
    if (d->done > tt->cp) {
        tt->cp = d->done;
        tt->cp_name = d->name;
    }
    if (d->tdone > tt->tcp) {
        tt->tcp = d->tdone;
        tt->tcp_name = d->name;
    }
    tt->match_self += self;
    tt->match_self_weights += self ? total : 0;
    tt->fanin_sum += fanin;
    tt->fanin_max = fanin > tt->fanin_max ? fanin : tt->fanin_max;
    if (verbose) {
        printf("srcs\t%s", e->name);
        for (uint32_t s = 0; s < p->source_count; s++)
            printf("\t%s%s", g.src[s] == d ? "SELF" : g.src[s] ? g.src[s]->name : "?",
                   p->source[s].axis == INGOT_PREDICT_ROWS ? "" : "(cols)");
        printf("\n");
    }
    if (verbose)
        printf("tensor\t%s\t%s\t%" PRIu64 "x%" PRIu64 "\tNS %u\tself %d\tfanin %u\tkbar %.2f"
               "\tsteps %.0f\tdone %.0f\ttdone %.0f\n",
               e->name, p->axis == INGOT_PREDICT_ROWS ? "rows" : "cols", rows, cols,
               p->source_count, self, fanin, (double)ksum / (double)(units ? units : 1), (double)total / STEP,
               (double)d->done, d->tdone);
out:
    for (uint32_t s = 0; s < INGOT_MATCH_MAX_SOURCES; s++)
        free(g.col_prefix[s]);
    free(g.unit_dep);
    ingot_match_decoder_close(dec);
    return rc;
}

static const char *mode_name(int m) {
    static const char *const N[] = {"raw",         "plain",       "delta",   "quant",
                                    "quant-delta", "block-delta", "predict", "match",
                                    "quant-given", "quant-grid"};
    return m >= 0 && m < (int)(sizeof(N) / sizeof(N[0])) ? N[m] : "?";
}

int main(int argc, char **argv) {
    int a = 1;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--model") && a + 1 < argc)
            strict_model = !strcmp(argv[++a], "strict");
        else if (!strcmp(argv[a], "--chains") && a + 1 < argc)
            chains_p = atol(argv[++a]);
        else if (!strcmp(argv[a], "--barrier"))
            barrier_mode = 1;
        else if (!strcmp(argv[a], "--barrier-layer"))
            barrier_mode = 2;
        else if (!strcmp(argv[a], "--stages") && a + 1 < argc)
            stages = atoi(argv[++a]) > 8 ? 8 : atoi(argv[a]);
        else if (!strcmp(argv[a], "-v"))
            verbose = 1;
        else
            break;
    }
    if (a >= argc) {
        fprintf(stderr, "usage: %s [--model strict|relaxed] [--chains P] [-v] FILE.ingot...\n",
                argv[0]);
        return 2;
    }
    int nfiles = argc - a;
    ingot_reader **rd = calloc((size_t)nfiles, sizeof(*rd));
    long *first = calloc((size_t)nfiles, sizeof(long));
    for (int f = 0; f < nfiles; f++) {
        int rc = ingot_reader_open(argv[a + f], &rd[f]);
        if (rc) {
            fprintf(stderr, "%s: %s\n", argv[a + f], ingot_error_name(rc));
            return 1;
        }
        first[f] = all_count;
        all_count += (long)ingot_reader_count(rd[f]);
    }
    all = calloc((size_t)(all_count ? all_count : 1), sizeof(tens));
    if (chains_p) {
        heap = malloc((size_t)chains_p * sizeof(double));
        for (long w = 0; w < chains_p; w++)
            heap_push(0.0);
    }
    long max_layer = -1;
    for (int f = 0; stages && f < nfiles; f++)
        for (size_t i = 0; i < ingot_reader_count(rd[f]); i++) {
            long l = name_layer(ingot_reader_entry(rd[f], i)->name);
            max_layer = l > max_layer ? l : max_layer;
        }
    totals tt = {0};
    for (int f = 0; f < nfiles; f++)
        for (size_t i = 0; i < ingot_reader_count(rd[f]); i++) {
            const ingot_entry *e = ingot_reader_entry(rd[f], i);
            tens *t = &all[first[f] + (long)i];
            t->name = e->name;
            t->mode = e->mode;
            t->bytes = e->source_size;
            t->last_use = -1;
            t->whole_last = -1;
            long layer = name_layer(e->name);
            t->stage = stages && layer >= 0 ? (int)(layer * stages / (max_layer + 1)) : -1;
            ingot_entry_rows_cols(e, &t->rows, &t->cols);
            int m = (int)e->mode < MODES ? (int)e->mode : MODES - 1;
            tt.entries[m]++;
            tt.weights[m] += e->dtype == INGOT_DTYPE_BF16 ? e->source_size / 2 : 0;
            tt.src_bytes[m] += e->source_size;
            tt.pay_bytes[m] += e->payload_size;
            if (e->mode == INGOT_MODE_MATCH) {
                int rc = do_match(rd[f], i, first[f] + (long)i, first[f], &tt);
                if (rc) {
                    fprintf(stderr, "%s: %s: %s\n", argv[a + f], e->name, ingot_error_name(rc));
                    return 1;
                }
            }
        }
    uint64_t sb = 0, pb = 0;
    for (int m = 0; m < MODES; m++)
        sb += tt.src_bytes[m], pb += tt.pay_bytes[m];
    for (int m = 0; m < MODES; m++)
        if (tt.entries[m])
            printf("mode\t%s\tentries %" PRIu64 "\tbf16_weights %" PRIu64 "\tsource %" PRIu64
                   " (%.1f%%)\tpayload %" PRIu64 " (%.1f%%)\n",
                   mode_name(m), tt.entries[m], tt.weights[m], tt.src_bytes[m],
                   100.0 * (double)tt.src_bytes[m] / (double)(sb ? sb : 1), tt.pay_bytes[m],
                   100.0 * (double)tt.pay_bytes[m] / (double)(pb ? pb : 1));
    uint64_t mt = tt.entries[INGOT_MODE_MATCH], mw = tt.weights[INGOT_MODE_MATCH];
    printf("match\ttensors %" PRIu64 "\tself %" PRIu64 " (%" PRIu64 " weights)\tunits %" PRIu64
           "\tkbar %.2f\tkbar_w %.2f\tpartners self %" PRIu64 " entry %" PRIu64 " ext %" PRIu64
           " (from non-match %" PRIu64 ")\n",
           mt, tt.match_self, tt.match_self_weights, tt.units,
           (double)tt.partners / (double)(tt.units ? tt.units : 1),
           (double)tt.unit_weights_k / (double)(mw ? mw : 1), tt.part_self, tt.part_entry,
           tt.part_ext, tt.part_plain_src);
    printf("selfdist\t1 %" PRIu64 "\t2-3 %" PRIu64 "\t4-15 %" PRIu64 "\t16-63 %" PRIu64
           "\t64-255 %" PRIu64 "\t256+ %" PRIu64 "\n",
           tt.dist[0], tt.dist[1], tt.dist[2], tt.dist[3], tt.dist[4], tt.dist[5]);
    printf("fanin\tmean %.2f\tmax %" PRIu64 "\n", (double)tt.fanin_sum / (double)(mt ? mt : 1),
           tt.fanin_max);
    /* sources held as BF16 from their decode to their last reader, payload order */
    uint64_t alive = 0, peak = 0;
    long peak_at = -1;
    uint64_t *drop = calloc((size_t)(all_count ? all_count : 1), sizeof(uint64_t));
    for (long g = 0; g < all_count; g++) {
        if (all[g].last_use >= 0) {
            alive += all[g].bytes;
            drop[all[g].last_use] += all[g].bytes;
        }
        if (alive > peak) {
            peak = alive;
            peak_at = g;
        }
        alive -= drop[g];
    }
    /* the same at row granularity: only the rows (row units) that later entries read */
    memset(drop, 0, (size_t)(all_count ? all_count : 1) * sizeof(uint64_t));
    uint64_t ralive = 0, rpeak = 0;
    long rpeak_at = -1;
    for (long g = 0; g < all_count; g++) {
        tens *t = &all[g];
        for (uint64_t k = 0; (t->row_last || t->whole_last >= 0) && k < t->rows; k++) {
            long end = t->row_last && t->row_last[k] > t->whole_last ? t->row_last[k] : t->whole_last;
            if (end > g) {
                ralive += 2 * t->cols;
                drop[end] += 2 * t->cols;
            }
        }
        if (ralive > rpeak) {
            rpeak = ralive;
            rpeak_at = g;
        }
        ralive -= drop[g];
    }
    /* per source tensor, a compact copy of the rows anything reads, held to its last reader */
    memset(drop, 0, (size_t)(all_count ? all_count : 1) * sizeof(uint64_t));
    uint64_t calive = 0, cpeak = 0;
    for (long g = 0; g < all_count; g++) {
        tens *t = &all[g];
        if (t->last_use > g) {
            uint64_t n = 0;
            for (uint64_t k = 0; k < t->rows; k++)
                n += t->whole_last >= 0 || (t->row_last && t->row_last[k] >= 0);
            calive += 2 * t->cols * n;
            drop[t->last_use] += 2 * t->cols * n;
        }
        cpeak = calive > cpeak ? calive : cpeak;
        calive -= drop[g];
    }
    printf("compact\tpeak_read_rows_per_tensor %" PRIu64 " (%.2f GiB)\n", cpeak,
           (double)cpeak / (double)(1ull << 30));
    printf("resident\tpeak_bf16_sources %" PRIu64 " (%.2f GiB)\tat %s\trows_read %" PRIu64
           " (%.2f GiB)\tat %s\n", peak, (double)peak / (double)(1ull << 30),
           peak_at >= 0 ? all[peak_at].name : "-", rpeak, (double)rpeak / (double)(1ull << 30),
           rpeak_at >= 0 ? all[rpeak_at].name : "-");
    printf("path\tmodel %s%s\tchains %ld\ttotal_steps %.0f\trow_level %.0f (%s)\ttensor_level %.0f"
           " (%s)\tparallelism %.1f\n",
           strict_model ? "strict" : "relaxed",
           barrier_mode == 2 ? "+layer" : barrier_mode ? "+barrier" : "", chains_p, (double)mw / STEP, tt.cp,
           tt.cp_name ? tt.cp_name : "-", tt.tcp, tt.tcp_name ? tt.tcp_name : "-",
           tt.cp > 0 ? (double)mw / STEP / tt.cp : 0.0);
    if (stages) {
        double in[8] = {0}, whole[8] = {0};
        for (long g = 0; g < all_count; g++) {
            const tens *t = &all[g];
            for (int st = 0; st < stages; st++) {
                if (t->xwhole >> st & 1) {
                    whole[st] += (double)t->bytes;
                    continue;
                }
                for (uint64_t r = 0; t->xmask && r < t->rows; r++)
                    in[st] += (t->xmask[r] >> st & 1) ? 2.0 * (double)t->cols : 0.0;
            }
        }
        printf("stages\t%d (layers 0..%ld split evenly)", stages, max_layer);
        for (int st = 0; st < stages; st++)
            printf("\tstage %d in %.3f GiB (+ whole %.3f)", st, in[st] / (1ull << 30),
                   whole[st] / (1ull << 30));
        printf("\n");
    }
    for (long g = 0; g < all_count; g++) {
        free(all[g].row_done);
        free(all[g].row_last);
        free(all[g].xmask);
    }
    for (int f = 0; f < nfiles; f++)
        ingot_reader_close(rd[f]);
    free(drop);
    free(all);
    free(rd);
    free(first);
    free(heap);
    return 0;
}
