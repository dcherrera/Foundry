/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_main.c
 * @brief  `ingot` CLI: exact compression of safetensors and GGUF model files.
 *   ingot encode [opts] SRC [DST]     DST defaults to SRC.ingot; SRC "-" reads stdin
 *   ingot decode [opts] SRC [DST]     byte-identical rebuild; DST defaults to SRC minus .ingot
 *   ingot verify [opts] SRC [ORIG]    decode without writing; every hash + the sha256 (+ ORIG)
 *   ingot info SRC | st-ls HEADER | st-wrap NAME DTYPE AxB NBYTES
 *   opts: -j N, --base PATH (repeatable), --base-sha256 HEX, --check-base, --self-check, --measure,
 *         --policy auto|plain|delta, --no-predict, --max-version 3|4, --refs PATH (repeatable),
 *         --pool-layers LIST, --candidates N, --tensor-log FILE, -q
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "ingot/cli/ingot_cli.h"
#include "ingot/codec/ingot_plain.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/container/ingot_layout.h"
#include "ingot/container/ingot_base.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_stream.h"
#include "ingot/container/ingot_writer.h"
#include "ingot/core/ingot_error.h"

enum {
    MAX_BASES = 64,
    MAX_ARGS = 4,
    COMPARE_CHUNK = 1 << 20,
    MAX_POOL_LAYERS = 8,
    MAX_ROW_ACCESS = 8,
    ROW_GROUP_DEFAULT = 16,
    ROW_COUNT_ROWS = 1 << 16, /* rowcount: rows per read */
};

/* Row access counts file (ingot rowcount): "IRWC", u32 version 1, u32 dtype, u32 group_rows,
 * u64 cols, u64 cells, u64 counts[cells], little-endian. */
#define ROWCOUNT_MAGIC "IRWC"

typedef struct {
    int threads;
    const char *bases[MAX_BASES];
    size_t base_count;
    const char *refs[MAX_BASES];
    size_t ref_count;
    int pool_layers[MAX_POOL_LAYERS];
    int pool_layer_count; /* -1: none given (defaults) */
    int max_version;
    int candidates;
    long twin_offset;
    int no_self;
    int expert_pool;
    long search_layers;
    int expert_block_log2;
    const char *row_names[MAX_ROW_ACCESS];
    int row_name_count;
    int row_group;
    const char *row_counts; /* counts file for the first --row-access tensor */
    uint8_t base_sha256[32];
    int has_base_sha256;
    int check_base;
    int self_check;
    int measure;
    int no_predict;
    const char *tensor_log;
    int quiet;
    ingot_policy policy;
    const char *args[MAX_ARGS];
    int arg_count;
} cli_options;

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int parse_hex32(const char *s, uint8_t out[32]) {
    if (strlen(s) != 64)
        return -1;
    for (int i = 0; i < 64; i++) {
        char ch = s[i];
        int v = ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : -1;
        if (v < 0)
            return -1;
        out[i / 2] = (uint8_t)(i % 2 ? (out[i / 2] | v) : v << 4);
    }
    return 0;
}

/* "1,16" -> pool layer offsets (each 1..1024; "0" or "" gives none). */
static int parse_layers(const char *s, cli_options *o) {
    o->pool_layer_count = 0;
    while (*s) {
        char *end = NULL;
        long v = strtol(s, &end, 10);
        if (end == s || v < 0 || v > 1024 || o->pool_layer_count == MAX_POOL_LAYERS)
            return -1;
        if (v > 0)
            o->pool_layers[o->pool_layer_count++] = (int)v;
        s = *end == ',' ? end + 1 : end;
        if (*end && *end != ',')
            return -1;
    }
    return 0;
}

static int parse_options(int argc, char **argv, cli_options *o) {
    *o = (cli_options){.threads = 4, .pool_layer_count = -1};
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        int has_value = i + 1 < argc;
        if (!strcmp(a, "-j") && has_value) {
            o->threads = atoi(argv[++i]);
        } else if (!strcmp(a, "--base") && has_value && o->base_count < MAX_BASES) {
            o->bases[o->base_count++] = argv[++i];
        } else if (!strcmp(a, "--refs") && has_value && o->ref_count < MAX_BASES) {
            o->refs[o->ref_count++] = argv[++i];
        } else if (!strcmp(a, "--pool-layers") && has_value) {
            if (parse_layers(argv[++i], o))
                return -1;
        } else if (!strcmp(a, "--max-version") && has_value) {
            o->max_version = atoi(argv[++i]);
            if (o->max_version != 3 && o->max_version != 4 && o->max_version != 5)
                return -1;
        } else if (!strcmp(a, "--search-layers") && has_value) {
            o->search_layers = atol(argv[++i]);
        } else if (!strcmp(a, "--no-self-partners")) {
            o->no_self = 1;
        } else if (!strcmp(a, "--expert-pool")) {
            o->expert_pool = 1;
        } else if (!strcmp(a, "--expert-block-log2") && has_value) {
            o->expert_block_log2 = atoi(argv[++i]);
            if (o->expert_block_log2 < INGOT_PLAIN_BLOCK_LOG2_MIN ||
                o->expert_block_log2 > INGOT_BLOCK_LOG2)
                return -1;
        } else if (!strcmp(a, "--row-access") && has_value &&
                   o->row_name_count < MAX_ROW_ACCESS) {
            o->row_names[o->row_name_count++] = argv[++i];
        } else if (!strcmp(a, "--row-group") && has_value) {
            o->row_group = atoi(argv[++i]);
            if (o->row_group < 1 || o->row_group > INGOT_QTENSOR_MAX_GROUP_ROWS)
                return -1;
        } else if (!strcmp(a, "--row-counts") && has_value) {
            o->row_counts = argv[++i];
        } else if (!strcmp(a, "--twin-offset") && has_value) {
            o->twin_offset = atol(argv[++i]);
            if (o->twin_offset < 0)
                return -1;
        } else if (!strcmp(a, "--candidates") && has_value) {
            o->candidates = atoi(argv[++i]);
            if (o->candidates < 1 || o->candidates > 64)
                return -1;
        } else if (!strcmp(a, "--base-sha256") && has_value) {
            if (parse_hex32(argv[++i], o->base_sha256))
                return -1;
            o->has_base_sha256 = 1;
        } else if (!strcmp(a, "--check-base")) {
            o->check_base = 1;
        } else if (!strcmp(a, "--self-check")) {
            o->self_check = 1;
        } else if (!strcmp(a, "--measure")) {
            o->measure = 1;
        } else if (!strcmp(a, "--no-predict")) {
            o->no_predict = 1;
        } else if (!strcmp(a, "--tensor-log") && has_value) {
            o->tensor_log = argv[++i];
        } else if (!strcmp(a, "-q")) {
            o->quiet = 1;
        } else if (!strcmp(a, "--policy") && has_value) {
            const char *p = argv[++i];
            o->policy = !strcmp(p, "plain") ? INGOT_POLICY_PLAIN
                        : !strcmp(p, "delta") ? INGOT_POLICY_DELTA : INGOT_POLICY_AUTO;
        } else if ((a[0] == '-' && a[1]) || o->arg_count == MAX_ARGS) {
            return -1;
        } else {
            o->args[o->arg_count++] = a;
        }
    }
    return o->threads > 0 ? 0 : -1;
}

static int open_refs(const cli_options *o, ingot_base_set **refs) {
    *refs = NULL;
    if (!o->ref_count)
        return 0;
    int rc = ingot_base_set_open(o->refs, o->ref_count, o->threads, refs);
    if (rc)
        fprintf(stderr, "ingot: cannot open refs: %s\n", ingot_error_name(rc));
    return rc;
}

static int open_bases(const cli_options *o, ingot_base_set **base) {
    *base = NULL;
    if (!o->base_count)
        return 0;
    int rc = ingot_base_set_open(o->bases, o->base_count, o->threads, base);
    if (rc)
        fprintf(stderr, "ingot: cannot open base: %s\n", ingot_error_name(rc));
    return rc;
}

/* Default output name: SRC + ".ingot" (encode) or SRC minus ".ingot" (decode). NULL if SRC
 * does not end in ".ingot" when stripping, or on allocation failure. Caller frees. */
static char *default_output(const char *src, int strip) {
    size_t n = strlen(src), m = strlen(INGOT_SUFFIX);
    if (strip && (n <= m || strcmp(src + n - m, INGOT_SUFFIX)))
        return NULL;
    char *out = malloc(n + m + 1);
    if (!out)
        return NULL;
    memcpy(out, src, n);
    if (strip)
        out[n - m] = '\0';
    else
        memcpy(out + n, INGOT_SUFFIX, m + 1);
    return out;
}

/* Resolve DST: the given one, or the default, which must not exist yet (never overwrite the
 * original by accident). Returns 0 and sets *dst (and *owned when allocated), else 2. */
static int output_path(const cli_options *o, const char *cmd, int strip, const char **dst,
                       char **owned) {
    *owned = NULL;
    if (o->arg_count == 2) {
        *dst = o->args[1];
        return 0;
    }
    *owned = strcmp(o->args[0], "-") ? default_output(o->args[0], strip) : NULL;
    if (!*owned) {
        fprintf(stderr, "ingot %s: %s: cannot derive an output name (needs a %s suffix, not "
                        "stdin); give DST\n", cmd, o->args[0], strip ? INGOT_SUFFIX : "file");
        return 2;
    }
    if (access(*owned, F_OK) == 0) {
        fprintf(stderr, "ingot %s: %s exists; give DST to overwrite\n", cmd, *owned);
        free(*owned);
        *owned = NULL;
        return 2;
    }
    *dst = *owned;
    return 0;
}

static void print_encode_stats(const char *src, const ingot_encode_stats *st, double dt) {
    char hex[65];
    ingot_cli_hex(st->source_sha256, hex);
    double per = st->elements ? 8.0 / (double)st->elements : 0.0;
    printf("encoded\t%s\tsource_bytes %" PRIu64 "\toutput_bytes %" PRIu64 "\tratio %.4f"
           "\tbits_per_element %.4f\tv2_output_bytes %" PRIu64 "\tv2_bits_per_element %.4f"
           "\tsha256 %s\tseconds %.1f\n",
           src, st->source_bytes, st->output_bytes,
           st->source_bytes ? (double)st->output_bytes / (double)st->source_bytes : 0.0,
           per * (double)st->output_bytes, st->v2_output_bytes,
           per * (double)st->v2_output_bytes, hex, dt);
    for (int m = 0; m < INGOT_MODE_COUNT; m++)
        if (st->tensors[m])
            printf("mode\t%s\ttensors %u\telements %" PRIu64 "\tpayload_bytes %" PRIu64
                   "\tbits_per_element %.4f\n", ingot_cli_mode_name((ingot_mode)m), st->tensors[m],
                   st->coded_elements[m],
                   st->payload_bytes[m],
                   st->coded_elements[m] ? 8.0 * (double)st->payload_bytes[m] /
                                               (double)st->coded_elements[m] : 0.0);
}

enum { ROWCOUNT_HEADER = 32, ROWCOUNT_MAX_CELLS = 1 << 20 };

/* A counts file (ROWCOUNT_MAGIC) into *counts (malloc). 0 or -1. */
static int read_counts(const char *path, uint32_t *group, uint64_t *cells, uint64_t **counts) {
    FILE *f = fopen(path, "rb");
    uint8_t h[ROWCOUNT_HEADER];
    *counts = NULL;
    if (f && fread(h, 1, sizeof(h), f) == sizeof(h) && !memcmp(h, ROWCOUNT_MAGIC, 4) &&
        ingot_load_u32(h + 4) == 1) {
        *group = ingot_load_u32(h + 12);
        *cells = ingot_load_u64(h + 24);
        if (*cells && *cells <= ROWCOUNT_MAX_CELLS)
            *counts = malloc((size_t)*cells * 8);
    }
    for (uint64_t i = 0; *counts && i < *cells; i++) {
        uint8_t b[8];
        if (fread(b, 1, 8, f) != 8) {
            free(*counts);
            *counts = NULL;
            break;
        }
        (*counts)[i] = ingot_load_u64(b);
    }
    if (f)
        fclose(f);
    return *counts ? 0 : -1;
}

/* ingot rowcount SRC NAME OUT: the row access histograms of tensor NAME, read once front to
 * back (SRC may be "-"), for `encode --row-access NAME --row-counts OUT` from a pipe. */
static int cmd_rowcount(const cli_options *o) {
    if (o->arg_count != 3)
        return 2;
    uint32_t group = o->row_group ? (uint32_t)o->row_group : ROW_GROUP_DEFAULT;
    ingot_input *in = NULL;
    ingot_layout *l = NULL;
    size_t at = 0, cells = 0;
    uint64_t *counts = NULL, rows = 0, cols = 0;
    uint8_t *buf = NULL;
    int rc = ingot_input_open_path(o->args[0], &in);
    if (!rc)
        rc = ingot_layout_read(in, &l);
    if (!rc)
        rc = ingot_layout_find(l, o->args[1], &at);
    const ingot_layout_tensor *t = rc ? NULL : ingot_layout_tensor_at(l, at);
    if (t) {
        cols = t->shape[t->ndim - 1];
        rows = cols ? ingot_layout_elements(t) / cols : 0;
        rc = rows ? ingot_qtensor_row_cells(t->dtype, cols, group, &cells) : -INGOT_EINVAL;
    }
    uint64_t row_bytes = t && rows ? t->size / rows : 0;
    if (!rc && !(counts = calloc(cells, sizeof(*counts))))
        rc = -INGOT_ENOMEM;
    if (!rc && !(buf = malloc((size_t)(ROW_COUNT_ROWS * row_bytes))))
        rc = -INGOT_ENOMEM;
    if (!rc)
        rc = ingot_input_skip(in, t->offset - ingot_input_pos(in));
    for (uint64_t r = 0; !rc && r < rows; r += ROW_COUNT_ROWS) {
        uint64_t n = rows - r < ROW_COUNT_ROWS ? rows - r : ROW_COUNT_ROWS;
        rc = ingot_input_read(in, buf, (size_t)(n * row_bytes));
        if (!rc)
            rc = ingot_qtensor_row_count(t->dtype, buf, n, cols, group, counts);
        if (!rc && !o->quiet)
            ingot_cli_progress((void *)"rowcount", r + n, rows);
    }
    ingot_cli_progress_end();
    FILE *f = rc ? NULL : fopen(o->args[2], "wb");
    if (!rc && f) {
        uint8_t h[ROWCOUNT_HEADER] = {0};
        memcpy(h, ROWCOUNT_MAGIC, 4);
        ingot_store_u32(h + 4, 1);
        ingot_store_u32(h + 8, (uint32_t)t->dtype);
        ingot_store_u32(h + 12, group);
        ingot_store_u64(h + 16, cols);
        ingot_store_u64(h + 24, cells);
        int ok = fwrite(h, 1, sizeof(h), f) == sizeof(h);
        for (size_t i = 0; ok && i < cells; i++) {
            uint8_t b[8];
            ingot_store_u64(b, counts[i]);
            ok = fwrite(b, 1, 8, f) == 8;
        }
        rc = fclose(f) || !ok ? -INGOT_EIO : 0;
    } else if (!rc) {
        rc = -INGOT_EIO;
    }
    if (rc)
        ingot_cli_error("rowcount", o->args[0], rc);
    else
        printf("rowcount\t%s\t%s\trows %" PRIu64 "\tcols %" PRIu64 "\tgroup %u\tcells %zu\n",
               o->args[0], o->args[1], rows, cols, group, cells);
    free(buf);
    free(counts);
    ingot_layout_free(l);
    ingot_input_close(in);
    return rc ? 1 : 0;
}

static int cmd_encode(const cli_options *o) {
    ingot_base_set *base = NULL, *refs = NULL;
    const char *dst = NULL;
    char *owned = NULL;
    if (o->arg_count < 1 || o->arg_count > 2)
        return 2;
    ingot_row_access rows[MAX_ROW_ACCESS];
    uint64_t *counts = NULL, cells = 0;
    uint32_t counts_group = 0;
    if (o->row_counts && (!o->row_name_count ||
                          read_counts(o->row_counts, &counts_group, &cells, &counts))) {
        fprintf(stderr, "ingot encode: %s: not a row counts file (or no --row-access)\n",
                o->row_counts);
        return 2;
    }
    uint32_t group = o->row_group ? (uint32_t)o->row_group : ROW_GROUP_DEFAULT;
    if (counts && counts_group != group) {
        fprintf(stderr, "ingot encode: %s counts groups of %u rows, not %u\n", o->row_counts,
                counts_group, group);
        free(counts);
        return 2;
    }
    for (int k = 0; k < o->row_name_count; k++)
        rows[k] = (ingot_row_access){o->row_names[k], group, k == 0 ? counts : NULL};
    if (strcmp(o->args[0], "-") && ingot_reader_probe(o->args[0], NULL) == 1) {
        fprintf(stderr, "ingot encode: %s is already an .ingot file\n", o->args[0]);
        return 2;
    }
    if ((!o->measure && output_path(o, "encode", 0, &dst, &owned)) || open_bases(o, &base) ||
        open_refs(o, &refs)) {
        ingot_base_set_close(base);
        free(owned);
        free(counts);
        return 2;
    }
    ingot_encode_options opt = {.threads = o->threads, .base = base, .policy = o->policy,
                                .base_sha256 = o->has_base_sha256 ? o->base_sha256 : NULL,
                                .self_check = o->self_check,
                                .no_predict = o->no_predict,
                                .max_version = o->max_version,
                                .refs = refs,
                                .pool_layers = o->pool_layer_count >= 0 ? o->pool_layers : NULL,
                                .pool_layer_count = o->pool_layer_count,
                                .match_candidates = o->candidates,
                                .match_twin_offset = o->twin_offset,
                                .match_no_self = o->no_self,
                                .match_expert_pool = o->expert_pool,
                                .match_search_layers = o->search_layers,
                                .expert_block_log2 = o->expert_block_log2,
                                .row_access = rows,
                                .row_access_count = o->row_name_count,
                                .exact_v2 = o->measure || o->tensor_log != NULL,
                                .progress = o->quiet ? NULL : ingot_cli_progress,
                                .progress_ctx = (void *)"encode"};
    FILE *log = o->tensor_log ? fopen(o->tensor_log, "w") : NULL;
    if (o->tensor_log && !log) {
        fprintf(stderr, "ingot encode: cannot write %s\n", o->tensor_log);
        ingot_base_set_close(base);
        ingot_base_set_close(refs);
        free(owned);
        free(counts);
        return 2;
    }
    if (log) {
        fprintf(log, "#name\tdtype\tshape\tmode\tpayload_bytes\tv2_bytes\tprefix_bytes\n");
        opt.entry_done = ingot_cli_log_entry;
        opt.entry_ctx = log;
    }
    ingot_encode_stats st;
    double t0 = now_seconds();
    int rc = ingot_encode_file(o->args[0], dst, &opt, &st);
    if (log && fclose(log) && !rc)
        rc = -INGOT_EIO;
    ingot_cli_progress_end();
    if (rc)
        ingot_cli_error("encode", o->args[0], rc);
    else
        print_encode_stats(o->args[0], &st, now_seconds() - t0);
    ingot_base_set_close(base);
    ingot_base_set_close(refs);
    free(owned);
    free(counts);
    return rc ? 1 : 0;
}

/* Version 1 files keep their directory at the end: rebuild by random access. */
static int decode_v1(const cli_options *o, const char *dst, ingot_base_set *base) {
    ingot_reader *r = NULL;
    int rc = ingot_reader_open(o->args[0], &r);
    if (!rc)
        rc = ingot_reader_rebuild(r, dst, base, o->threads);
    ingot_reader_close(r);
    return rc;
}

static int stream_to(const cli_options *o, ingot_base_set *base, const char *dst,
                     ingot_write_fn write, void *ctx, ingot_stream_result *res) {
    ingot_input *in = NULL;
    ingot_base_set *refs = NULL;
    if (open_refs(o, &refs))
        return -INGOT_EBASE;
    ingot_stream_options opt = {.threads = o->threads, .base = base, .refs = refs,
                                .check_base_sha256 = o->check_base,
                                .progress = o->quiet ? NULL : ingot_cli_progress,
                                .progress_ctx = (void *)(dst ? "decode" : "verify")};
    int rc = ingot_input_open_path(o->args[0], &in);
    if (!rc)
        rc = dst ? ingot_stream_decode_to_file(in, dst, &opt, res)
                 : ingot_stream_decode(in, write, ctx, &opt, res);
    ingot_cli_progress_end();
    ingot_input_close(in);
    ingot_base_set_close(refs);
    return rc;
}

static int cmd_decode(const cli_options *o) {
    ingot_base_set *base = NULL;
    const char *dst = NULL;
    char *owned = NULL;
    if (o->arg_count < 1 || o->arg_count > 2 || output_path(o, "decode", 1, &dst, &owned))
        return 2;
    if (open_bases(o, &base)) {
        free(owned);
        return 2;
    }
    uint32_t version = 0;
    ingot_stream_result res = {0};
    int rc = 0;
    if (strcmp(o->args[0], "-") && ingot_reader_probe(o->args[0], &version) == 1 && version == 1)
        rc = decode_v1(o, dst, base);
    else
        rc = stream_to(o, base, dst, NULL, NULL, &res);
    char hex[65];
    ingot_cli_hex(res.sha256, hex);
    if (rc)
        ingot_cli_error("decode", o->args[0], rc);
    else if (version != 1)
        printf("decoded\t%s\tbytes %" PRIu64 "\tsha256 %s\n", dst, res.source_bytes, hex);
    ingot_base_set_close(base);
    free(owned);
    return rc ? 1 : 0;
}

/* Verify sink: compare the rebuilt bytes with ORIG (if given) as they stream past. */
typedef struct {
    ingot_input *orig;
    uint8_t *chunk;
} compare_sink;

static int compare_write(void *ctx, const void *buf, size_t n) {
    compare_sink *c = ctx;
    const uint8_t *p = buf;
    while (c->orig && n) {
        size_t step = n < COMPARE_CHUNK ? n : COMPARE_CHUNK;
        int rc = ingot_input_read(c->orig, c->chunk, step);
        if (rc == -INGOT_ETRUNCATED || (!rc && memcmp(c->chunk, p, step)))
            return -INGOT_ECORRUPT;
        if (rc)
            return rc;
        p += step;
        n -= step;
    }
    return 0;
}

/* Version 1: decode every entry by random access (+ compare with ORIG). */
static int verify_v1(const cli_options *o, ingot_base_set *base, ingot_input *orig) {
    ingot_reader *r = NULL;
    int rc = ingot_reader_open(o->args[0], &r);
    uint8_t *buf = NULL, *ref = NULL;
    for (size_t i = 0; !rc && i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        free(buf);
        free(ref);
        buf = malloc((size_t)(e->source_size ? e->source_size : 1));
        ref = malloc((size_t)(e->source_size ? e->source_size : 1));
        rc = (buf && ref) ? ingot_reader_decode(r, i, base, o->threads, buf) : -INGOT_ENOMEM;
        if (!rc && orig)
            rc = ingot_input_read_at(orig, e->source_offset, ref, (size_t)e->source_size);
        if (!rc && orig && memcmp(buf, ref, (size_t)e->source_size))
            rc = -INGOT_ECORRUPT;
    }
    free(buf);
    free(ref);
    ingot_reader_close(r);
    return rc;
}

static int cmd_verify(const cli_options *o) {
    ingot_base_set *base = NULL;
    if (o->arg_count < 1 || o->arg_count > 2 || open_bases(o, &base))
        return 2;
    compare_sink sink = {NULL, malloc(COMPARE_CHUNK)};
    int rc = sink.chunk ? 0 : -INGOT_ENOMEM;
    if (!rc && o->arg_count == 2)
        rc = ingot_input_open_path(o->args[1], &sink.orig);
    uint32_t version = 0;
    ingot_stream_result res = {0};
    double t0 = now_seconds();
    if (!rc && strcmp(o->args[0], "-") && ingot_reader_probe(o->args[0], &version) == 1 &&
        version == 1)
        rc = verify_v1(o, base, sink.orig);
    else if (!rc)
        rc = stream_to(o, base, NULL, compare_write, &sink, &res);
    uint8_t extra = 0;
    if (!rc && sink.orig && version != 1 && ingot_input_read(sink.orig, &extra, 1) == 0)
        rc = -INGOT_ECORRUPT; /* ORIG is longer than what the file rebuilds */
    double dt = now_seconds() - t0;
    char hex[65];
    ingot_cli_hex(res.sha256, hex);
    if (rc)
        ingot_cli_error("verify", o->args[0], rc);
    else
        printf("verify\t%s\tOK\tbytes %" PRIu64 "\tsha256 %s\tcompared_to_source %s"
               "\tseconds %.1f\tmb_per_s %.1f\n", o->args[0], res.source_bytes,
               version == 1 ? "(v1)" : hex, sink.orig ? "yes" : "no", dt,
               dt > 0 ? 1e-6 * (double)res.source_bytes / dt : 0.0);
    ingot_input_close(sink.orig);
    free(sink.chunk);
    ingot_base_set_close(base);
    return rc ? 1 : 0;
}

static void usage(void) {
    fprintf(stderr,
            "usage: ingot encode [opts] SRC [DST]   SRC: .safetensors or .gguf, or - (stdin)\n"
            "       ingot decode [opts] SRC [DST]   rebuild the exact original file\n"
            "       ingot verify [opts] SRC [ORIG]  decode without writing; check every hash,\n"
            "                                       the sha256, and ORIG byte for byte if given\n"
            "       ingot info SRC                  header and per-tensor sizes\n"
            "       ingot rowcount [opts] SRC NAME OUT  row access histograms of tensor NAME\n"
            "                                       (one pass; SRC may be -) for --row-counts\n"
            "opts:  -j N                 threads (default 4)\n"
            "       --base PATH          base model for delta files (file, dir, .ingot; repeat)\n"
            "       --base-sha256 HEX    encode: the base file's known sha256 (skips hashing)\n"
            "       --check-base         decode/verify: also check the base file's sha256\n"
            "       --self-check         encode: decode every coded tensor back and compare\n"
            "       --measure            encode: sizes only, no output file (with --self-check:\n"
            "                            a full round-trip check that needs no disk)\n"
            "       --policy auto|plain|delta   encode mode policy (default auto)\n"
            "       --no-predict         encode: no cross-tensor prediction (a version 2 file)\n"
            "       --max-version 3|4|5  encode: newest format (default 5: match mode with 3-D tensors)\n"
            "       --refs PATH          earlier files of the model (match sources outside this\n"
            "                            file; encode and decode; repeat)\n"
            "       --pool-layers LIST   encode: match pool layer offsets (default 1,16)\n"
            "       --candidates N       encode: searched partner candidates per unit (32)\n"
            "       --twin-offset N      encode: also try units u -+ N (grown models; Qwen3.5-27B\n"
            "                            lineage: 12288)\n"
            "       --search-layers N    encode: sketch-search only pool layers up to offset N\n"
            "                            (farther ones: same-index and twin candidates only)\n"
            "       --expert-block-log2 N  encode: plain blocks of 2^N weights in per-expert\n"
            "                            tensors (10..18, default 18; device decode profile)\n"
            "       --no-self-partners   encode: no partners from the tensor's own rows (every\n"
            "                            tensor decodes in parallel; slightly larger)\n"
            "       --expert-pool        encode: per-expert tensors also pool the earlier experts\n"
            "                            of the same layer (default: their own expert's only)\n"
            "       --row-access NAME    encode: code tensor NAME (Q8_0 / K-quant) with row access:\n"
            "                            each row decodes alone (gathered tables; repeat)\n"
            "       --row-group N        rows per row access group (default 16)\n"
            "       --row-counts FILE    encode: the first --row-access tensor's histograms (from\n"
            "                            rowcount): from a pipe it is then never held whole\n"
            "       --tensor-log FILE    encode: one line per entry (mode, payload, v2 bytes)\n"
            "       -q                   no progress line\n"
            "Encode writes SRC.ingot and decode strips .ingot unless DST is given; an existing\n"
            "default output is never overwritten. Files are recognised by magic, not by name.\n");
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "info"))
        return ingot_cli_info(argv[2]);
    if (argc == 3 && !strcmp(argv[1], "st-ls"))
        return ingot_cli_st_ls(argv[2]);
    if (argc == 6 && !strcmp(argv[1], "st-wrap"))
        return ingot_cli_st_wrap(argv[2], argv[3], argv[4], argv[5]);
    cli_options o;
    if (argc < 2 || parse_options(argc, argv, &o)) {
        usage();
        return 2;
    }
    if (!strcmp(argv[1], "encode"))
        return cmd_encode(&o);
    if (!strcmp(argv[1], "decode"))
        return cmd_decode(&o);
    if (!strcmp(argv[1], "verify"))
        return cmd_verify(&o);
    if (!strcmp(argv[1], "rowcount"))
        return cmd_rowcount(&o);
    usage();
    return 2;
}
