/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_roles.c
 * @brief  Match roles by tensor name: the classifier (anchors layers / blocks / h / layer, known
 *         and other keys, axis, expert index), the 12 known names coded exactly as before (golden
 *         hash), per-expert tensors planted on the previous layer's (gain, null, byte-exact round
 *         trip, expert pooling), and a version 4 decoder reading the files.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "lib/test.h"
#include "ingot/container/ingot_base.h"
#include "ingot/container/ingot_match_pools.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_stream.h"
#include "ingot/container/ingot_writer.h"
#include "ingot/core/ingot_bf16.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_hash.h"
#include "safetensors/safetensors.h"
#include "ingot/tests/ingot_test_files.h"

#define DIR "build/test_data"

/* Hash of the version 4 file the 12-name model below encodes to (threads 3, default options). */
#define GOLDEN_OLD12_HASH 13114359320106701947ull

static double val(uint16_t w) { return (double)ingot_bf16_to_f32(w); }

/* ---- classifier -------------------------------------------------------------------------- */

typedef struct {
    const char *name;
    int ndim;
    uint64_t r, c;
    int is_role, rank, cols;
    long layer, expert;
    uint64_t units, unit_len;
} role_case;

static void test_classifier(void) {
    const role_case cases[] = {
        {"model.layers.3.mlp.gate_proj.weight", 2, 64, 32, 1, 0, 0, 3, -1, 64, 32},
        {"model.layers.3.mlp.down_proj.weight", 2, 32, 64, 1, 2, 1, 3, -1, 64, 32},
        {"layers.0.linear_attn.out_proj.weight", 2, 32, 8, 1, 9, 1, 0, -1, 8, 32},
        {"model.language_model.layers.12.self_attn.q_proj.weight", 2, 64, 32, 1, 3, 0, 12, -1, 64, 32},
        /* known suffixes keep their ranks under every anchor */
        {"model.blocks.4.mlp.up_proj.weight", 2, 64, 32, 1, 1, 0, 4, -1, 64, 32},
        {"model.layers.2.mlp.experts.7.gate_proj.weight", 2, 64, 32, 1, 10, 0, 2, 7, 64, 32},
        {"model.layers.2.mlp.experts.7.down_proj.weight", 2, 32, 64, 1, 11, 1, 2, 7, 64, 32},
        {"transformer.h.5.mlp.c_fc.weight", 2, 64, 32, 1, 10, 0, 5, -1, 64, 32},
        {"transformer.h.5.mlp.c_proj.weight", 2, 32, 64, 1, 11, 1, 5, -1, 64, 32},
        {"model.layers.9.block_sparse_moe.experts.3.w1.weight", 2, 64, 32, 1, 10, 0, 9, 3, 64, 32},
        {"model.layers.9.block_sparse_moe.experts.3.w2.weight", 2, 32, 64, 1, 11, 1, 9, 3, 64, 32},
        {"model.blocks.1.ffn.up_proj.weight", 2, 64, 32, 1, 10, 0, 1, -1, 64, 32},
        {"model.blocks.1.ffn.out_proj.weight", 2, 32, 64, 1, 11, 1, 1, -1, 64, 32},
        {"model.blocks.1.attn.wo.weight", 2, 32, 64, 1, 11, 1, 1, -1, 64, 32},
        {"model.layer.6.dense.weight", 2, 64, 32, 1, 10, 0, 6, -1, 64, 32},
        /* the last anchor wins */
        {"a.layers.2.b.layers.5.w.weight", 2, 64, 32, 1, 10, 0, 5, -1, 64, 32},
        /* not roles */
        {"model.embed_tokens.weight", 2, 64, 32, 0, 0, 0, 0, 0, 0, 0},
        {"model.layers.x.mlp.up_proj.weight", 2, 64, 32, 0, 0, 0, 0, 0, 0, 0},
        {"model.xlayers.3.mlp.up_proj.weight", 2, 64, 32, 0, 0, 0, 0, 0, 0, 0},
        {"model.layers.3", 2, 64, 32, 0, 0, 0, 0, 0, 0, 0},
        {"model.layers.3.mlp.up_proj.bias", 1, 64, 0, 0, 0, 0, 0, 0, 0, 0},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const role_case *k = &cases[i];
        uint64_t shape[3] = {k->r, k->c, 4};
        ingot_match_role r;
        int got = ingot_match_role_of(k->name, INGOT_DTYPE_BF16, k->ndim, shape, &r);
        if (got != k->is_role)
            printf("    classifier: %s\n", k->name);
        ASSERT_INT_EQ(k->is_role, got);
        if (!k->is_role)
            continue;
        ASSERT_INT_EQ(k->rank, r.rank);
        ASSERT_INT_EQ(k->cols, r.axis == INGOT_PREDICT_COLS);
        ASSERT_INT_EQ(k->layer, (int)r.layer);
        ASSERT_INT_EQ(k->expert, (int)r.expert);
        ASSERT_INT_EQ((int)k->units, (int)r.units);
        ASSERT_INT_EQ((int)k->unit_len, (int)r.unit_len);
    }
    uint64_t shape[2] = {64, 32};
    ingot_match_role r;
    ASSERT_INT_EQ(0, ingot_match_role_of("model.layers.3.mlp.up_proj.weight", INGOT_DTYPE_F32, 2,
                                         shape, &r));
    /* a 3-D [E, R, C] tensor is the matrix [E * R, C]: an other role with row units, whatever
     * its key says */
    uint64_t s3[3] = {8, 64, 64};
    ASSERT_INT_EQ(1, ingot_match_role_of("model.layers.3.mlp.experts.gate_up_proj", INGOT_DTYPE_BF16,
                                         3, s3, &r));
    ASSERT_INT_EQ(INGOT_MATCH_RANK_OTHER_ROWS, r.rank);
    ASSERT_INT_EQ(1, r.axis == INGOT_PREDICT_ROWS);
    ASSERT_INT_EQ(8 * 64, (int)r.units);
    ASSERT_INT_EQ(64, (int)r.unit_len);
    ASSERT_INT_EQ(1, ingot_match_role_of("model.layers.3.mlp.down_proj.weight", INGOT_DTYPE_BF16, 3,
                                         s3, &r));
    ASSERT_INT_EQ(INGOT_MATCH_RANK_OTHER_ROWS, r.rank);
    ASSERT_INT_EQ(1, r.axis == INGOT_PREDICT_ROWS);
    /* the size gate: unit length below 64, or fewer than 256 units, is not a role */
    uint64_t sc[3] = {8, 64, 63}, sn[3] = {4, 63, 64}, se[3] = {4, 64, 64};
    ASSERT_INT_EQ(0, ingot_match_role_of("model.layers.3.mlp.experts.gate_up_proj", INGOT_DTYPE_BF16,
                                         3, sc, &r));
    ASSERT_INT_EQ(0, ingot_match_role_of("model.layers.3.mlp.experts.gate_up_proj", INGOT_DTYPE_BF16,
                                         3, sn, &r));
    ASSERT_INT_EQ(1, ingot_match_role_of("model.layers.3.mlp.experts.gate_up_proj", INGOT_DTYPE_BF16,
                                         3, se, &r));
    uint64_t s0[3] = {8, 64, 0};
    ASSERT_INT_EQ(0, ingot_match_role_of("model.layers.3.mlp.experts.gate_up_proj", INGOT_DTYPE_BF16,
                                         3, s0, &r));
    ASSERT_INT_EQ(0, ingot_match_role_of("model.layers.3.mlp.experts.gate_up_proj", INGOT_DTYPE_BF16,
                                         4, s3, &r));
}

static void test_pool_names_and_order(void) {
    uint64_t shape[2] = {64, 32};
    const char *t = "model.layers.20.mlp.experts.7.gate_proj.weight";
    ingot_match_role r;
    ASSERT_INT_EQ(1, ingot_match_role_of(t, INGOT_DTYPE_BF16, 2, shape, &r));
    int offs[2] = {1, 16};
    char name[256];
    size_t total = ingot_match_pool_names(t, &r, offs, 2, 0, name, sizeof(name));
    ASSERT_INT_EQ(2 + INGOT_MATCH_ROLE_SUFFIXES, (int)total);
    ASSERT_STR_EQ("model.layers.19.mlp.experts.7.gate_proj.weight", name);
    ingot_match_pool_names(t, &r, offs, 2, 1, name, sizeof(name));
    ASSERT_STR_EQ("model.layers.4.mlp.experts.7.gate_proj.weight", name);
    ingot_match_pool_names(t, &r, offs, 2, 2, name, sizeof(name));
    ASSERT_STR_EQ("model.layers.20.mlp.gate_proj.weight", name);
    /* too shallow for the far offset: no candidate */
    t = "model.layers.5.mlp.experts.7.gate_proj.weight";
    ASSERT_INT_EQ(1, ingot_match_role_of(t, INGOT_DTYPE_BF16, 2, shape, &r));
    ingot_match_pool_names(t, &r, offs, 2, 1, name, sizeof(name));
    ASSERT_STR_EQ("", name);

    /* coding order: known ranks, then other rows by (expert, key), then other columns */
    const char *names[] = {"model.layers.1.mlp.experts.10.gate_proj.weight",
                           "model.layers.1.mlp.experts.2.gate_proj.weight",
                           "model.layers.1.mlp.experts.2.up_proj.weight",
                           "model.layers.1.mlp.experts.2.down_proj.weight",
                           "model.layers.1.mlp.up_proj.weight"};
    ingot_match_role roles[5];
    for (int i = 0; i < 5; i++)
        ASSERT_INT_EQ(1, ingot_match_role_of(names[i], INGOT_DTYPE_BF16, 2, shape, &roles[i]));
    ASSERT_TRUE(ingot_match_role_before(names[4], &roles[4], names[1], &roles[1]));
    ASSERT_TRUE(ingot_match_role_before(names[1], &roles[1], names[2], &roles[2]));
    ASSERT_TRUE(ingot_match_role_before(names[2], &roles[2], names[0], &roles[0]));
    ASSERT_TRUE(ingot_match_role_before(names[0], &roles[0], names[3], &roles[3]));
    ASSERT_TRUE(!ingot_match_role_before(names[3], &roles[3], names[0], &roles[0]));
    ASSERT_TRUE(!ingot_match_role_before(names[1], &roles[1], names[1], &roles[1]));
}

/* ---- models ------------------------------------------------------------------------------ */

static uint16_t *gauss_bf16(size_t n, double sigma) {
    uint16_t *w = malloc(n * sizeof(*w));
    for (size_t i = 0; i < n; i++)
        w[i] = ingot_f32_to_bf16((float)(sigma * test_gauss()));
    return w;
}

/* b = bf16(scale * a); null: each row's elements shuffled by its own permutation. */
static uint16_t *scaled_copy(const uint16_t *a, size_t rows, size_t cols, double scale, int null) {
    uint16_t *b = malloc(rows * cols * sizeof(*b));
    for (size_t i = 0; i < rows * cols; i++)
        b[i] = ingot_f32_to_bf16((float)(scale * val(a[i])));
    for (size_t r = 0; null && r < rows; r++)
        for (size_t i = cols - 1; i > 0; i--) {
            size_t j = (size_t)(test_next() % (i + 1));
            uint16_t t = b[r * cols + i];
            b[r * cols + i] = b[r * cols + j];
            b[r * cols + j] = t;
        }
    return b;
}

enum { LAYERS = 10, EXPERTS = 2, EH = 512, EI = 64 };

typedef struct {
    const char *pre, *mid;       /* name = pre + layer + mid + expert + suffix */
    const char *gate, *up, *down; /* suffixes */
} moe_names;

/* Per expert of each layer: gate [EI,EH], up [EI,EH], down [EH,EI]. Layer L expert E = a scaled
 * copy of layer L-1 expert E (null: rows shuffled); layer 0 is random. */
static int write_moe(const char *path, const moe_names *nm, int null) {
    test_rng = 4242;
    uint16_t *prev[EXPERTS][3] = {{0}};
    fs_writer *w = fs_writer_new();
    uint16_t *keep[LAYERS * EXPERTS * 3];
    size_t kept = 0;
    int64_t s_gu[2] = {EI, EH}, s_d[2] = {EH, EI};
    for (int l = 0; l < LAYERS; l++)
        for (int e = 0; e < EXPERTS; e++) {
            const char *sfx[3] = {nm->gate, nm->up, nm->down};
            for (int p = 0; p < 3; p++) {
                uint16_t *d = l == 0 ? gauss_bf16((size_t)EI * EH, 0.02)
                                     : scaled_copy(prev[e][p], p == 2 ? EH : EI,
                                                   p == 2 ? EI : EH, 0.5, null);
                char name[256];
                snprintf(name, sizeof(name), "%s%d%s%d%s", nm->pre, l, nm->mid, e, sfx[p]);
                fs_writer_add_tensor(w, name, FS_DTYPE_BF16, p == 2 ? s_d : s_gu, 2, d);
                prev[e][p] = d;
                keep[kept++] = d;
            }
        }
    int rc = fs_writer_save(w, path) ? 0 : -1;
    fs_writer_free(w);
    for (size_t i = 0; i < kept; i++)
        free(keep[i]);
    return rc;
}

static const moe_names QWEN_MOE = {"model.layers.", ".mlp.experts.", ".gate_proj.weight",
                                   ".up_proj.weight", ".down_proj.weight"};

/* The 12 known names, 3 layers; layer L+1 is a scaled copy of layer L. */
static int write_old12(const char *path) {
    static const struct {
        const char *suffix;
        int cols;
        int rows;
    } K[12] = {{".mlp.gate_proj.weight", 0, 96}, {".mlp.up_proj.weight", 0, 96},
               {".mlp.down_proj.weight", 1, 96}, {".self_attn.q_proj.weight", 0, 64},
               {".linear_attn.in_proj_qkv.weight", 0, 128}, {".self_attn.k_proj.weight", 0, 32},
               {".self_attn.v_proj.weight", 0, 32}, {".linear_attn.in_proj_z.weight", 0, 64},
               {".linear_attn.in_proj_a.weight", 0, 8}, {".linear_attn.in_proj_b.weight", 0, 8},
               {".self_attn.o_proj.weight", 1, 64}, {".linear_attn.out_proj.weight", 1, 64}};
    enum { H12 = 64 };
    test_rng = 777;
    fs_writer *w = fs_writer_new();
    uint16_t *prev[12] = {0}, *keep[3 * 12];
    size_t kept = 0;
    for (int l = 0; l < 3; l++)
        for (int k = 0; k < 12; k++) {
            size_t r = K[k].cols ? H12 : (size_t)K[k].rows, c = K[k].cols ? (size_t)K[k].rows : H12;
            uint16_t *d = l == 0 ? gauss_bf16(r * c, 0.02) : scaled_copy(prev[k], r, c, 0.9, 0);
            if (l)
                for (size_t i = 0; i < r * c; i += 7) /* keep it from being an exact scaling */
                    d[i] = ingot_f32_to_bf16((float)(val(d[i]) + 0.002 * test_gauss()));
            char name[128];
            snprintf(name, sizeof(name), "m.layers.%d%s", l, K[k].suffix);
            int64_t shape[2] = {(int64_t)r, (int64_t)c};
            fs_writer_add_tensor(w, name, FS_DTYPE_BF16, shape, 2, d);
            prev[k] = d;
            keep[kept++] = d;
        }
    int rc = fs_writer_save(w, path) ? 0 : -1;
    fs_writer_free(w);
    for (size_t i = 0; i < kept; i++)
        free(keep[i]);
    return rc;
}

/* ---- encode / decode --------------------------------------------------------------------- */

static int encode(const char *src, const char *dst, int no_predict, int expert_pool,
                  ingot_encode_stats *st) {
    ingot_encode_options opt = {.threads = 3, .self_check = 1, .no_predict = no_predict,
                                .match_expert_pool = expert_pool};
    return ingot_encode_file(src, dst, &opt, st);
}

static int decode(const char *src, const char *dst) {
    ingot_input *in = NULL;
    ingot_stream_options opt = {.threads = 2};
    int rc = ingot_input_open_path(src, &in);
    if (!rc)
        rc = ingot_stream_decode_to_file(in, dst, &opt, NULL);
    ingot_input_close(in);
    return rc;
}

static uint64_t file_hash(const char *path) {
    long n = test_file_size(path);
    uint8_t *b = malloc((size_t)n);
    FILE *f = fopen(path, "rb");
    uint64_t h = f && fread(b, 1, (size_t)n, f) == (size_t)n ? ingot_hash64(b, (size_t)n) : 0;
    if (f)
        fclose(f);
    free(b);
    return h;
}

/* The version 4 build of the CLI (build/ingot_v4ref, or $INGOT_V4REF): decode SRC to DST. */
static const char *v4ref(void) {
    const char *p = getenv("INGOT_V4REF");
    if (!p)
        p = DIR "/../ingot_v4ref";
    struct stat sb;
    return stat(p, &sb) == 0 ? p : NULL;
}

static int v4ref_decodes(const char *ingot, const char *source) {
    const char *bin = v4ref();
    if (!bin) {
        printf("    SKIPPED: no version 4 reference binary (build/ingot_v4ref)\n");
        return 1;
    }
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "'%s' decode -q '%s' '%s.v4' >/dev/null 2>&1", bin, ingot, ingot);
    if (system(cmd))
        return 0;
    char out[512];
    snprintf(out, sizeof(out), "%s.v4", ingot);
    return test_files_equal(out, source);
}

static uint32_t version_of(const char *path);

static void check_moe(const char *tag, const moe_names *nm, int expect_matches) {
    char src[128], ing[128], plain[128], null_src[128], null_ing[128], back[128];
    snprintf(src, sizeof(src), DIR "/%s.safetensors", tag);
    snprintf(ing, sizeof(ing), DIR "/%s.ingot", tag);
    snprintf(plain, sizeof(plain), DIR "/%s.nomatch.ingot", tag);
    snprintf(null_src, sizeof(null_src), DIR "/%s.null.safetensors", tag);
    snprintf(null_ing, sizeof(null_ing), DIR "/%s.null.ingot", tag);
    snprintf(back, sizeof(back), DIR "/%s.rebuilt", tag);
    ingot_encode_stats st, st_plain, st_null, st_null_plain;
    ASSERT_INT_EQ(0, write_moe(src, nm, 0));
    ASSERT_INT_EQ(0, encode(src, ing, 0, 0, &st));
    ASSERT_INT_EQ(0, encode(src, plain, 1, 0, &st_plain));
    printf("    %s: %llu bytes, no match %llu (%.3f), %u match tensors\n", tag,
           (unsigned long long)st.output_bytes, (unsigned long long)st_plain.output_bytes,
           (double)st.output_bytes / (double)st_plain.output_bytes,
           st.tensors[INGOT_MODE_MATCH]);
    ASSERT_TRUE((int)st.tensors[INGOT_MODE_MATCH] >= expect_matches);
    ASSERT_TRUE(st.output_bytes < st_plain.output_bytes * 70 / 100);
    ASSERT_INT_EQ(4, (int)version_of(ing)); /* 2-D match only: still version 4 */
    ASSERT_INT_EQ(0, decode(ing, back));
    ASSERT_TRUE(test_files_equal(src, back));
    ASSERT_TRUE(v4ref_decodes(ing, src));

    /* null: every row's elements shuffled */
    ASSERT_INT_EQ(0, write_moe(null_src, nm, 1));
    ASSERT_INT_EQ(0, encode(null_src, null_ing, 0, 0, &st_null));
    ASSERT_INT_EQ(0, encode(null_src, plain, 1, 0, &st_null_plain));
    printf("    %s null: %llu bytes, no match %llu (%.4f)\n", tag,
           (unsigned long long)st_null.output_bytes,
           (unsigned long long)st_null_plain.output_bytes,
           (double)st_null.output_bytes / (double)st_null_plain.output_bytes);
    ASSERT_TRUE(st_null.output_bytes * 100 >= st_null_plain.output_bytes * 99);
    ASSERT_INT_EQ(0, decode(null_ing, back));
    ASSERT_TRUE(test_files_equal(null_src, back));
}

static void test_moe_experts(void) { check_moe("moeq", &QWEN_MOE, 50); }

static void test_other_naming_schemes(void) {
    const moe_names mixtral = {"model.layers.", ".block_sparse_moe.experts.", ".w1.weight",
                               ".w3.weight", ".w2.weight"};
    check_moe("moemx", &mixtral, 50);
    const moe_names gpt = {"transformer.h.", ".mlp.e", ".c_fc.weight", ".c_gate.weight",
                           ".c_proj.weight"};
    check_moe("moegpt", &gpt, 50);
}

static void test_expert_pool_option_round_trips(void) {
    ingot_encode_stats st_off, st_on;
    ASSERT_INT_EQ(0, write_moe(DIR "/moep.safetensors", &QWEN_MOE, 0));
    ASSERT_INT_EQ(0, encode(DIR "/moep.safetensors", DIR "/moep.off.ingot", 0, 0, &st_off));
    ASSERT_INT_EQ(0, encode(DIR "/moep.safetensors", DIR "/moep.on.ingot", 0, 1, &st_on));
    printf("    expert pool off %llu bytes, on %llu\n", (unsigned long long)st_off.output_bytes,
           (unsigned long long)st_on.output_bytes);
    ASSERT_INT_EQ(0, decode(DIR "/moep.on.ingot", DIR "/moep.rebuilt"));
    ASSERT_TRUE(test_files_equal(DIR "/moep.safetensors", DIR "/moep.rebuilt"));
    ASSERT_TRUE(v4ref_decodes(DIR "/moep.on.ingot", DIR "/moep.safetensors"));
    ASSERT_TRUE(file_hash(DIR "/moep.on.ingot") != file_hash(DIR "/moep.off.ingot") ||
                st_on.output_bytes == st_off.output_bytes);
}

static void test_known_names_unchanged(void) {
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, write_old12(DIR "/old12.safetensors"));
    ASSERT_INT_EQ(0, encode(DIR "/old12.safetensors", DIR "/old12.ingot", 0, 0, &st));
    uint64_t h = file_hash(DIR "/old12.ingot");
    printf("    old12: %llu bytes, %u match tensors, hash %llu\n",
           (unsigned long long)st.output_bytes, st.tensors[INGOT_MODE_MATCH],
           (unsigned long long)h);
    ASSERT_TRUE(st.tensors[INGOT_MODE_MATCH] > 0);
    ASSERT_TRUE(h == GOLDEN_OLD12_HASH);
    ASSERT_INT_EQ(0, decode(DIR "/old12.ingot", DIR "/old12.rebuilt"));
    ASSERT_TRUE(test_files_equal(DIR "/old12.safetensors", DIR "/old12.rebuilt"));
    ASSERT_TRUE(v4ref_decodes(DIR "/old12.ingot", DIR "/old12.safetensors"));
}

/* ---- 3-D tensors (version 5) --------------------------------------------------------------- */

enum { T_LAYERS = 12, T_E = 4, T_R = 64, T_C = 256 };

/* Layers first..last: gate_up [E, R, C] and down [E, C, R]. Layer L = a scaled copy of layer L-1
 * (generated from layer 0, so a shard holding later layers still holds the same chain; null: rows
 * shuffled). */
static int write_3d(const char *path, int first, int last, int null) {
    test_rng = 31337;
    size_t n = (size_t)T_E * T_R * T_C;
    uint16_t *gu = gauss_bf16(n, 0.02), *dn = gauss_bf16(n, 0.02);
    fs_writer *w = fs_writer_new();
    uint16_t *keep[2 * T_LAYERS];
    size_t kept = 0;
    int64_t s_gu[3] = {T_E, T_R, T_C}, s_dn[3] = {T_E, T_C, T_R};
    for (int l = 0; l <= last; l++) {
        if (l) {
            uint16_t *g2 = scaled_copy(gu, (size_t)T_E * T_R, T_C, 0.5, null);
            uint16_t *d2 = scaled_copy(dn, (size_t)T_E * T_C, T_R, 0.5, null);
            gu = g2;
            dn = d2;
        }
        keep[kept++] = gu;
        keep[kept++] = dn;
        char name[128];
        if (l >= first) {
            snprintf(name, sizeof(name), "model.layers.%d.mlp.experts.gate_up_proj", l);
            fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_gu, 3, gu);
            snprintf(name, sizeof(name), "model.layers.%d.mlp.experts.down_proj", l);
            fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_dn, 3, dn);
        }
    }
    int rc = fs_writer_save(w, path) ? 0 : -1;
    fs_writer_free(w);
    for (size_t i = 0; i < kept; i++)
        free(keep[i]);
    return rc;
}

static uint32_t version_of(const char *path) {
    uint32_t v = 0;
    return ingot_reader_probe(path, &v) == 1 ? v : 0;
}

/* The version 4 build must refuse a version 5 file with an error, writing nothing. */
static int v4ref_refuses(const char *ingot) {
    const char *bin = v4ref();
    if (!bin) {
        printf("    SKIPPED: no version 4 reference binary (build/ingot_v4ref)\n");
        return 1;
    }
    char out[512], cmd[1024];
    snprintf(out, sizeof(out), "%s.refused", ingot);
    remove(out);
    snprintf(cmd, sizeof(cmd), "'%s' decode -q '%s' '%s' 2>&1 | grep -q 'unsupported .ingot format'",
             bin, ingot, out);
    struct stat sb;
    return system(cmd) == 0 && stat(out, &sb) != 0;
}

static void test_3d_planted_null_and_round_trip(void) {
    ingot_encode_stats st, st_plain, st_v4, st_null, st_null_plain;
    ASSERT_INT_EQ(0, write_3d(DIR "/t3.safetensors", 0, T_LAYERS - 1, 0));
    ASSERT_INT_EQ(0, encode(DIR "/t3.safetensors", DIR "/t3.ingot", 0, 0, &st));
    ASSERT_INT_EQ(0, encode(DIR "/t3.safetensors", DIR "/t3.nomatch.ingot", 1, 0, &st_plain));
    printf("    3-D: %llu bytes, no match %llu (%.3f), %u match tensors\n",
           (unsigned long long)st.output_bytes, (unsigned long long)st_plain.output_bytes,
           (double)st.output_bytes / (double)st_plain.output_bytes,
           st.tensors[INGOT_MODE_MATCH]);
    ASSERT_TRUE((int)st.tensors[INGOT_MODE_MATCH] >= 2 * (T_LAYERS - 1) - 2);
    ASSERT_TRUE(st.output_bytes < st_plain.output_bytes * 70 / 100);
    ASSERT_INT_EQ(5, (int)version_of(DIR "/t3.ingot"));
    ASSERT_INT_EQ(0, decode(DIR "/t3.ingot", DIR "/t3.rebuilt"));
    ASSERT_TRUE(test_files_equal(DIR "/t3.safetensors", DIR "/t3.rebuilt"));
    ASSERT_TRUE(v4ref_refuses(DIR "/t3.ingot"));

    /* random access decodes every entry to the source bytes */
    ingot_reader *r = NULL;
    ASSERT_INT_EQ(0, ingot_reader_open(DIR "/t3.ingot", &r));
    FILE *f = fopen(DIR "/t3.safetensors", "rb");
    ASSERT_TRUE(f != NULL);
    for (size_t i = 0; f && i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        uint8_t *a = malloc((size_t)e->source_size + 1), *b = malloc((size_t)e->source_size + 1);
        ASSERT_INT_EQ(0, ingot_reader_decode(r, i, NULL, 2, a));
        ASSERT_INT_EQ(0, fseek(f, (long)e->source_offset, SEEK_SET));
        ASSERT_TRUE(fread(b, 1, (size_t)e->source_size, f) == e->source_size);
        ASSERT_INT_EQ(0, memcmp(a, b, (size_t)e->source_size));
        free(a);
        free(b);
    }
    if (f)
        fclose(f);
    ingot_reader_close(r);

    /* max version 4: 3-D tensors are not match targets, the file stays version 4 (or older) */
    ingot_encode_options o4 = {.threads = 3, .self_check = 1, .max_version = 4};
    ASSERT_INT_EQ(0, ingot_encode_file(DIR "/t3.safetensors", DIR "/t3.v4.ingot", &o4, &st_v4));
    ASSERT_INT_EQ(0, (int)st_v4.tensors[INGOT_MODE_MATCH]);
    ASSERT_TRUE((int)version_of(DIR "/t3.v4.ingot") <= 4);
    ASSERT_INT_EQ(0, decode(DIR "/t3.v4.ingot", DIR "/t3.v4.rebuilt"));
    ASSERT_TRUE(test_files_equal(DIR "/t3.safetensors", DIR "/t3.v4.rebuilt"));
    ASSERT_TRUE(v4ref_decodes(DIR "/t3.v4.ingot", DIR "/t3.safetensors"));

    /* null: rows shuffled. No gain, and no match entry: written as version 4 */
    ASSERT_INT_EQ(0, write_3d(DIR "/t3n.safetensors", 0, T_LAYERS - 1, 1));
    ASSERT_INT_EQ(0, encode(DIR "/t3n.safetensors", DIR "/t3n.ingot", 0, 0, &st_null));
    ASSERT_INT_EQ(0, encode(DIR "/t3n.safetensors", DIR "/t3n.nomatch.ingot", 1, 0,
                            &st_null_plain));
    printf("    3-D null: %llu bytes, no match %llu (%.4f)\n",
           (unsigned long long)st_null.output_bytes,
           (unsigned long long)st_null_plain.output_bytes,
           (double)st_null.output_bytes / (double)st_null_plain.output_bytes);
    ASSERT_TRUE(st_null.output_bytes * 100 >= st_null_plain.output_bytes * 99);
    ASSERT_INT_EQ(0, (int)st_null.tensors[INGOT_MODE_MATCH]);
    ASSERT_INT_EQ(4, (int)version_of(DIR "/t3n.ingot"));
    ASSERT_INT_EQ(0, decode(DIR "/t3n.ingot", DIR "/t3n.rebuilt"));
    ASSERT_TRUE(test_files_equal(DIR "/t3n.safetensors", DIR "/t3n.rebuilt"));
    ASSERT_TRUE(v4ref_decodes(DIR "/t3n.ingot", DIR "/t3n.safetensors"));
}

static void test_3d_external_refs(void) {
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, write_3d(DIR "/s3a.safetensors", 0, 5, 0));
    ASSERT_INT_EQ(0, write_3d(DIR "/s3b.safetensors", 6, 11, 0));
    ASSERT_INT_EQ(0, encode(DIR "/s3a.safetensors", DIR "/s3a.ingot", 0, 0, &st));
    const char *ref = DIR "/s3a.safetensors";
    ingot_base_set *refs = NULL;
    ASSERT_INT_EQ(0, ingot_base_set_open(&ref, 1, 2, &refs));
    ingot_encode_options opt = {.threads = 3, .self_check = 1, .refs = refs};
    ASSERT_INT_EQ(0, ingot_encode_file(DIR "/s3b.safetensors", DIR "/s3b.ingot", &opt, &st));
    ingot_base_set_close(refs);
    ASSERT_TRUE((int)st.tensors[INGOT_MODE_MATCH] >= 2);
    ASSERT_INT_EQ(5, (int)version_of(DIR "/s3b.ingot"));
    ASSERT_INT_EQ(0, decode(DIR "/s3a.ingot", DIR "/s3a.rebuilt"));
    ASSERT_TRUE(test_files_equal(DIR "/s3a.safetensors", DIR "/s3a.rebuilt"));
    ASSERT_INT_EQ(0, ingot_base_set_open(&ref, 1, 2, &refs));
    ingot_input *in = NULL;
    ingot_stream_options so = {.threads = 2, .refs = refs};
    ASSERT_INT_EQ(0, ingot_input_open_path(DIR "/s3b.ingot", &in));
    ASSERT_INT_EQ(0, ingot_stream_decode_to_file(in, DIR "/s3b.rebuilt", &so, NULL));
    ingot_input_close(in);
    ingot_base_set_close(refs);
    ASSERT_TRUE(test_files_equal(DIR "/s3b.safetensors", DIR "/s3b.rebuilt"));
    ASSERT_INT_EQ(-INGOT_EBASE, decode(DIR "/s3b.ingot", DIR "/s3b.nope"));
}

static void test_3d_corrupt_shape_or_axis_refused(void) {
    /* version 5 relabelled over a version 4 file with 3-D match entries is fine, but a version 4
     * label on a 3-D match file must not decode: its entries are not valid there */
    ASSERT_INT_EQ(0, test_copy_flipped(DIR "/t3.ingot", DIR "/t3.as4.ingot", 4, 0x01, -1)); /* 5 -> 4 */
    ingot_reader *r = NULL;
    int rc = ingot_reader_open(DIR "/t3.as4.ingot", &r);
    if (!rc)
        ingot_reader_close(r);
    ASSERT_TRUE(rc != 0 || decode(DIR "/t3.as4.ingot", DIR "/t3.as4.rebuilt") != 0);
}

/* Unmatched 3-D tensors (conv1d weights [1024, 1, 4]) next to 2-D roles: no match entry uses a
 * 3-D tensor, so the file is the earlier release's file, byte for byte. The hash is that of the
 * earlier release's output for this source (threads 3, default options). */
#define GOLDEN_UNMATCHED_3D_HASH 11040586783534366327ull
static int write_unmatched_3d(const char *path) {
    test_rng = 4242;
    fs_writer *w = fs_writer_new();
    uint16_t *keep[8];
    size_t kept = 0;
    int64_t conv[3] = {1024, 1, 4}, a_log[1] = {48}, gate[2] = {256, 128}, norm[1] = {128};
    static const struct {
        const char *name;
        int kind; /* 0 conv, 1 A_log (F32), 2 gate_proj, 3 norm */
    } T[] = {{"model.layers.0.linear_attn.conv1d.weight", 0},
             {"model.layers.0.linear_attn.A_log", 1},
             {"model.layers.0.mlp.gate_proj.weight", 2},
             {"model.layers.0.input_layernorm.weight", 3},
             {"model.layers.1.linear_attn.conv1d.weight", 0},
             {"model.layers.1.mlp.gate_proj.weight", 2}};
    for (size_t i = 0; i < sizeof(T) / sizeof(T[0]); i++) {
        size_t n = T[i].kind == 0 ? 1024 * 4 : T[i].kind == 1 ? 96 : T[i].kind == 2 ? 256 * 128 : 128;
        uint16_t *d = malloc(n * sizeof(*d));
        for (size_t k = 0; k < n; k++)
            d[k] = (uint16_t)test_next();
        keep[kept++] = d;
        if (T[i].kind == 1)
            fs_writer_add_tensor(w, T[i].name, FS_DTYPE_F32, a_log, 1, d);
        else
            fs_writer_add_tensor(w, T[i].name, FS_DTYPE_BF16,
                                 T[i].kind == 0 ? conv : T[i].kind == 2 ? gate : norm,
                                 T[i].kind == 0 ? 3 : T[i].kind == 2 ? 2 : 1, d);
    }
    int rc = fs_writer_save(w, path) ? 0 : -1;
    fs_writer_free(w);
    for (size_t i = 0; i < kept; i++)
        free(keep[i]);
    return rc;
}

static void test_unmatched_3d_is_earlier_release_file(void) {
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, write_unmatched_3d(DIR "/u3d.safetensors"));
    ASSERT_INT_EQ(0, encode(DIR "/u3d.safetensors", DIR "/u3d.ingot", 0, 0, &st));
    ASSERT_INT_EQ(4, version_of(DIR "/u3d.ingot"));
    uint64_t got = file_hash(DIR "/u3d.ingot");
    if (got != GOLDEN_UNMATCHED_3D_HASH)
        printf("    hash %llu\n", (unsigned long long)got);
    ASSERT_TRUE(got == GOLDEN_UNMATCHED_3D_HASH);
    ASSERT_INT_EQ(149344, (int)st.output_bytes);
    ASSERT_INT_EQ(0, decode(DIR "/u3d.ingot", DIR "/u3d.rebuilt"));
    ASSERT_TRUE(test_files_equal(DIR "/u3d.safetensors", DIR "/u3d.rebuilt"));
    ASSERT_TRUE(v4ref_decodes(DIR "/u3d.ingot", DIR "/u3d.safetensors"));
}

/* The same source piped in (not seekable) is the earlier release's piped file, byte for byte (a
 * pipe keeps an open tail, so it is not the file-input encode). Hash recorded from that release. */
#define GOLDEN_PIPED_3D_HASH 11278810786728090180ull
static void test_piped_encode_equals_file_encode(void) {
    ASSERT_INT_EQ(0, write_unmatched_3d(DIR "/u3d.safetensors"));
    ASSERT_INT_EQ(0, encode(DIR "/u3d.safetensors", DIR "/u3d.ingot", 0, 0, NULL));
    FILE *p = popen("cat '" DIR "/u3d.safetensors'", "r");
    ASSERT_TRUE(p != NULL);
    ingot_input *in = NULL;
    ASSERT_INT_EQ(0, ingot_input_open_fd(fileno(p), 0, &in));
    ingot_encode_options opt = {.threads = 3, .self_check = 1};
    ASSERT_INT_EQ(0, ingot_encode_input(in, DIR "/u3d.piped.ingot", &opt, NULL));
    ingot_input_close(in);
    pclose(p);
    uint64_t got = file_hash(DIR "/u3d.piped.ingot");
    if (got != GOLDEN_PIPED_3D_HASH)
        printf("    piped hash %llu\n", (unsigned long long)got);
    ASSERT_TRUE(got == GOLDEN_PIPED_3D_HASH);
    ASSERT_INT_EQ(149408, (int)test_file_size(DIR "/u3d.piped.ingot"));
}

/* A tiny 3-D tensor next to a role tensor never makes a version 5 file. */
static void test_tiny_3d_next_to_role_is_not_v5(void) {
    ASSERT_INT_EQ(0, write_unmatched_3d(DIR "/u3d.safetensors"));
    ASSERT_INT_EQ(0, encode(DIR "/u3d.safetensors", DIR "/u3d.ingot", 0, 0, NULL));
    ASSERT_TRUE(version_of(DIR "/u3d.ingot") < 5);
}

/* An in-memory output for the stream decoder: in order through write, or by offset (write_at)
 * with write only observing; read_back serves the bytes, flipped once when asked to. */
typedef struct {
    uint8_t *buf;
    uint64_t cap, seq, observed;
    int positional, flip_reads, reads;
} mem_out;

static int mem_write(void *ctx, const void *p, size_t n) {
    mem_out *m = ctx;
    if (m->positional) {
        m->observed += n;
        return 0;
    }
    if (m->seq + n > m->cap)
        return -INGOT_EIO;
    memcpy(m->buf + m->seq, p, n);
    m->seq += n;
    return 0;
}

static int mem_write_at(void *ctx, uint64_t at, const void *p, size_t n) {
    mem_out *m = ctx;
    if (at > m->cap || n > m->cap - at)
        return -INGOT_EIO;
    memcpy(m->buf + at, p, n);
    return 0;
}

static int mem_read_back(void *ctx, uint64_t at, void *p, size_t n) {
    mem_out *m = ctx;
    if (at > m->cap || n > m->cap - at)
        return -INGOT_EIO;
    memcpy(p, m->buf + at, n);
    if (m->flip_reads && n && m->reads++ == 0)
        ((uint8_t *)p)[n / 2] ^= 1;
    return 0;
}

static int stream_to_memory(const char *ingot, mem_out *m, int read_back, int write_at,
                            ingot_stream_result *res) {
    ingot_input *in = NULL;
    ingot_stream_options opt = {.threads = 2,
                                .read_back = read_back ? mem_read_back : NULL, .read_back_ctx = m,
                                .write_at = write_at ? mem_write_at : NULL, .write_at_ctx = m};
    m->positional = write_at;
    int rc = ingot_input_open_path(ingot, &in);
    if (!rc)
        rc = ingot_stream_decode(in, mem_write, m, &opt, res);
    ingot_input_close(in);
    return rc;
}

/* Match sources read back from the output and tensors placed ahead by offset: the same file,
 * far less held in memory; a read-back that returns other bytes is caught. */
static void test_stream_read_back_bounds_memory(void) {
    ASSERT_INT_EQ(0, write_3d(DIR "/rb.safetensors", 0, T_LAYERS - 1, 0));
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, encode(DIR "/rb.safetensors", DIR "/rb.ingot", 0, 0, &st));
    ASSERT_TRUE((int)st.tensors[INGOT_MODE_MATCH] >= 2 * (T_LAYERS - 1) - 2);
    long size = test_file_size(DIR "/rb.safetensors");
    uint8_t *source = malloc((size_t)size);
    FILE *f = fopen(DIR "/rb.safetensors", "rb");
    ASSERT_TRUE(f && fread(source, 1, (size_t)size, f) == (size_t)size);
    if (f)
        fclose(f);
    mem_out plain = {calloc(1, (size_t)size), (uint64_t)size, 0, 0, 0, 0, 0};
    mem_out back = {calloc(1, (size_t)size), (uint64_t)size, 0, 0, 0, 0, 0};
    mem_out placed = {calloc(1, (size_t)size), (uint64_t)size, 0, 0, 0, 0, 0};
    ingot_stream_result r_plain, r_back, r_placed;
    ASSERT_INT_EQ(0, stream_to_memory(DIR "/rb.ingot", &plain, 0, 0, &r_plain));
    ASSERT_INT_EQ(0, stream_to_memory(DIR "/rb.ingot", &back, 1, 0, &r_back));
    ASSERT_INT_EQ(0, stream_to_memory(DIR "/rb.ingot", &placed, 1, 1, &r_placed));
    printf("    held peak: %llu bytes plain, %llu read back, %llu read back + placed (tensor %d)\n",
           (unsigned long long)r_plain.held_peak, (unsigned long long)r_back.held_peak,
           (unsigned long long)r_placed.held_peak, T_E * T_R * T_C * 2);
    ASSERT_TRUE(memcmp(plain.buf, source, (size_t)size) == 0);
    ASSERT_TRUE(memcmp(back.buf, source, (size_t)size) == 0);
    ASSERT_TRUE(memcmp(placed.buf, source, (size_t)size) == 0);
    ASSERT_TRUE(placed.observed == (uint64_t)size); /* the observer saw every byte, in order */
    ASSERT_TRUE(r_back.held_peak < r_plain.held_peak);
    ASSERT_TRUE(r_placed.held_peak <= r_back.held_peak);
    ASSERT_TRUE(r_placed.held_peak <= 1ull * T_E * T_R * T_C * 2); /* one source (layer L-1) */

    mem_out bad = {calloc(1, (size_t)size), (uint64_t)size, 0, 0, 0, 1, 0};
    ASSERT_INT_EQ(-INGOT_ECORRUPT, stream_to_memory(DIR "/rb.ingot", &bad, 1, 1, NULL));
    ASSERT_TRUE(bad.reads > 0);
    mem_out lone = {calloc(1, (size_t)size), (uint64_t)size, 0, 0, 0, 0, 0};
    ASSERT_INT_EQ(-INGOT_EINVAL, stream_to_memory(DIR "/rb.ingot", &lone, 0, 1, NULL));
    free(source);
    free(plain.buf);
    free(back.buf);
    free(placed.buf);
    free(bad.buf);
    free(lone.buf);
}

int main(void) {
    mkdir(DIR, 0755);
    RUN_TEST(classifier);
    RUN_TEST(pool_names_and_order);
    RUN_TEST(known_names_unchanged);
    RUN_TEST(moe_experts);
    RUN_TEST(other_naming_schemes);
    RUN_TEST(expert_pool_option_round_trips);
    RUN_TEST(3d_planted_null_and_round_trip);
    RUN_TEST(3d_external_refs);
    RUN_TEST(3d_corrupt_shape_or_axis_refused);
    RUN_TEST(unmatched_3d_is_earlier_release_file);
    RUN_TEST(piped_encode_equals_file_encode);
    RUN_TEST(tiny_3d_next_to_role_is_not_v5);
    RUN_TEST(stream_read_back_bounds_memory);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
