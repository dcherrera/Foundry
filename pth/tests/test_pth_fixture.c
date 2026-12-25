/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * pth reader on generated torch.save-style files: a good state_dict (values, offsets, names,
 * strict and lax) and corrupted ones that must be refused with a reason.
 * Fixtures are written under build/scratch/ (run from the foundry root).
 */

#include "lib/test.h"
#include "pth/pth.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define FIX_DIR "build/scratch"
#define FIX_PATH FIX_DIR "/pth_fixture.pth"

typedef struct { uint8_t *p; size_t n, cap; } buf;

static void put(buf *b, const void *src, size_t n) {
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 64;
        b->p = realloc(b->p, b->cap);
    }
    memcpy(b->p + b->n, src, n);
    b->n += n;
}
static void put1(buf *b, uint8_t v) { put(b, &v, 1); }
static void put_le(buf *b, uint32_t v, int bytes) {
    for (int i = 0; i < bytes; i++) put1(b, (uint8_t)(v >> (8 * i)));
}

/* ---- pickle pieces (protocol 2, the opcodes torch.save writes) ---- */
static void pk_str(buf *b, const char *s) { put1(b, 'X'); put_le(b, (uint32_t)strlen(s), 4); put(b, s, strlen(s)); }
static void pk_int(buf *b, int v) { put1(b, 'K'); put1(b, (uint8_t)v); }
static void pk_global(buf *b, const char *mod, const char *cls) {
    put1(b, 'c'); put(b, mod, strlen(mod)); put1(b, '\n'); put(b, cls, strlen(cls)); put1(b, '\n');
}

typedef struct {
    const char *name, *key;
    int offset, ndim, shape[2], stride[2], numel;
} fx_tensor;

typedef struct {
    int compress_storage;      /* mark storage "1" as deflate in the directory */
    int short_storage;         /* storage "1" one element short */
    int bad_stride;            /* a.weight with transposed strides */
    int bad_opcode;            /* an opcode no pickle has, before STOP */
    int evil_global;           /* os.system instead of OrderedDict */
    int list_op;               /* EMPTY_LIST + POP: valid pickle, not a state_dict */
    int wrap_param;            /* b wrapped in torch._utils._rebuild_parameter */
    int odd_global;            /* a torch class as a metadata value: valid pickle, not a state_dict */
    int memo_base;             /* memo indices from here (LONG_BINPUT); c reuses a.weight's storage by LONG_BINGET */
    int bare;                  /* 1: b alone is the pickle (torch.save(tensor)); 2: the tuple (b, a.weight) */
} fx_opts;

static const fx_tensor FX[3] = {
    { "a.weight", "0", 0, 2, {2, 3}, {3, 1}, 6 },
    { "b",        "1", 0, 1, {4, 0}, {1, 0}, 4 },
    { "c",        "0", 2, 1, {2, 0}, {1, 0}, 6 },  /* view into storage 0 at element 2 */
};

/* Memoize the top of the stack at the next index: BINPUT, or LONG_BINPUT from memo_base; the index. */
static int pk_put(buf *b, const fx_opts *o, int *memo) {
    const int idx = o->memo_base + (*memo)++;
    if (o->memo_base) { put1(b, 'r'); put_le(b, (uint32_t)idx, 4); }
    else { put1(b, 'q'); put1(b, (uint8_t)idx); }
    return idx;
}

static int fx_storage_memo;  /* the memo index of a.weight's storage */

static void pk_tensor(buf *b, const fx_tensor *t, const fx_opts *o, int *memo) {
    pk_global(b, "torch._utils", "_rebuild_tensor_v2");
    put1(b, '(');
    if (o->memo_base && t == &FX[2]) {             /* the storage again, as torch.save writes it */
        put1(b, 'j'); put_le(b, (uint32_t)fx_storage_memo, 4);
    } else {
        put1(b, '(');                              /* persistent id tuple */
        pk_str(b, "storage");
        pk_global(b, "torch", "FloatStorage");
        pk_str(b, t->key);
        pk_str(b, "cpu");
        pk_int(b, t->numel);
        put1(b, 't');
        put1(b, 'Q');
        const int idx = pk_put(b, o, memo);
        if (t == &FX[0]) fx_storage_memo = idx;
    }
    pk_int(b, t->offset);
    for (int i = 0; i < t->ndim; i++) pk_int(b, t->shape[i]);
    put1(b, (uint8_t)(0x84 + t->ndim));
    int swap = o->bad_stride && t->ndim == 2;
    for (int i = 0; i < t->ndim; i++) pk_int(b, t->stride[swap ? t->ndim - 1 - i : i]);
    put1(b, (uint8_t)(0x84 + t->ndim));
    put1(b, 0x89);                                 /* requires_grad False */
    pk_global(b, "collections", "OrderedDict");
    put1(b, ')'); put1(b, 'R');                    /* backward hooks */
    put1(b, 't');
    put1(b, 'R');
}

static void build_pickle(buf *b, const fx_opts *o) {
    int memo = 0;
    put1(b, 0x80); put1(b, 2);
    if (o->bare) {
        pk_tensor(b, &FX[1], o, &memo);
        if (o->bare == 2) { pk_tensor(b, &FX[0], o, &memo); put1(b, 0x86); }
        put1(b, '.');
        return;
    }
    if (o->evil_global) pk_global(b, "os", "system");
    else pk_global(b, "collections", "OrderedDict");
    pk_put(b, o, &memo);
    put1(b, ')'); put1(b, 'R');
    pk_put(b, o, &memo);
    put1(b, '(');
    for (int i = 0; i < 3; i++) {
        pk_str(b, FX[i].name);
        if (o->wrap_param && i == 1) {
            pk_global(b, "torch._utils", "_rebuild_parameter");
            pk_tensor(b, &FX[i], o, &memo);
            put1(b, 0x89); put1(b, 0x86); put1(b, 'R');
        } else {
            pk_tensor(b, &FX[i], o, &memo);
        }
    }
    put1(b, 'u');
    if (o->list_op) { put1(b, ']'); put1(b, '0'); }
    /* _metadata state, as torch writes it: {'_metadata': {'': {'version': 1}}} via BUILD */
    put1(b, '}');
    if (o->odd_global) { pk_str(b, "x"); pk_global(b, "torch.nn", "Linear"); put1(b, 's'); }
    pk_str(b, "_metadata"); put1(b, '}'); pk_str(b, ""); put1(b, '}');
    pk_str(b, "version"); pk_int(b, 1); put1(b, 's'); put1(b, 's'); put1(b, 's'); put1(b, 'b');
    if (o->bad_opcode) put1(b, 0xff);
    put1(b, '.');
}

static uint32_t crc32_of(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

/* A stored zip with the given members; method_of[i] goes into the directory entry. */
static int write_zip(const char *path, int n, const char **names, buf *data, const int *method_of) {
    buf z = {0}, cd = {0};
    for (int i = 0; i < n; i++) {
        uint32_t off = (uint32_t)z.n, crc = crc32_of(data[i].p, data[i].n);
        uint16_t nl = (uint16_t)strlen(names[i]);
        put_le(&z, 0x04034b50, 4); put_le(&z, 20, 2); put_le(&z, 0, 2); put_le(&z, 0, 2);
        put_le(&z, 0, 4); put_le(&z, crc, 4); put_le(&z, (uint32_t)data[i].n, 4);
        put_le(&z, (uint32_t)data[i].n, 4); put_le(&z, nl, 2); put_le(&z, 0, 2);
        put(&z, names[i], nl); put(&z, data[i].p, data[i].n);
        put_le(&cd, 0x02014b50, 4); put_le(&cd, 20, 2); put_le(&cd, 20, 2); put_le(&cd, 0, 2);
        put_le(&cd, (uint32_t)method_of[i], 2); put_le(&cd, 0, 4); put_le(&cd, crc, 4);
        put_le(&cd, (uint32_t)data[i].n, 4); put_le(&cd, (uint32_t)data[i].n, 4); put_le(&cd, nl, 2);
        put_le(&cd, 0, 2); put_le(&cd, 0, 2); put_le(&cd, 0, 2); put_le(&cd, 0, 2); put_le(&cd, 0, 4);
        put_le(&cd, off, 4); put(&cd, names[i], nl);
    }
    uint32_t cd_off = (uint32_t)z.n;
    put(&z, cd.p, cd.n);
    put_le(&z, 0x06054b50, 4); put_le(&z, 0, 2); put_le(&z, 0, 2); put_le(&z, (uint32_t)n, 2);
    put_le(&z, (uint32_t)n, 2); put_le(&z, (uint32_t)cd.n, 4); put_le(&z, cd_off, 4); put_le(&z, 0, 2);
    FILE *fp = fopen(path, "wb");
    int ok = fp && fwrite(z.p, 1, z.n, fp) == z.n;
    if (fp) fclose(fp);
    free(z.p); free(cd.p);
    return ok;
}

static int write_fixture(const fx_opts *o) {
    mkdir("build", 0755);
    mkdir(FIX_DIR, 0755);
    buf d[4] = {{0}, {0}, {0}, {0}};
    build_pickle(&d[0], o);
    put(&d[1], "3", 1);                              /* archive/version */
    for (int i = 0; i < 6; i++) { float v = (float)i + 0.5f; put(&d[2], &v, 4); }
    int nb = o->short_storage ? 3 : 4;
    for (int i = 0; i < nb; i++) { float v = -(float)i; put(&d[3], &v, 4); }
    const char *names[4] = { "archive/data.pkl", "archive/version", "archive/data/0", "archive/data/1" };
    int method[4] = { 0, 0, 0, o->compress_storage ? 8 : 0 };
    int ok = write_zip(FIX_PATH, 4, names, d, method);
    for (int i = 0; i < 4; i++) free(d[i].p);
    return ok;
}

static const pt_tensor *find(const pt_file *f, const char *name) {
    for (int i = 0; i < pt_tensor_count(f); i++)
        if (strcmp(pt_tensor_at(f, i)->name, name) == 0) return pt_tensor_at(f, i);
    return NULL;
}

/* ---- tests ---- */

static void test_good_strict(void) {
    fx_opts o = {0};
    ASSERT_TRUE(write_fixture(&o));
    char err[256];
    pt_file *f = pt_open_ex(FIX_PATH, PT_OPEN_STRICT, err, sizeof(err));
    if (!f) printf("    err: %s\n", err);
    ASSERT_NOT_NULL(f);
    ASSERT_INT_EQ(pt_tensor_count(f), 3);
    const pt_tensor *a = find(f, "a.weight"), *b = find(f, "b"), *c = find(f, "c");
    ASSERT_NOT_NULL(a); ASSERT_NOT_NULL(b); ASSERT_NOT_NULL(c);
    ASSERT_INT_EQ(a->ndim, 2);
    ASSERT_TRUE(a->shape[0] == 2 && a->shape[1] == 3 && a->stride[0] == 3 && a->stride[1] == 1);
    ASSERT_TRUE(a->dtype == FS_DTYPE_F32 && a->data_size == 24);
    const float *av = a->data, *bv = b->data, *cv = c->data;
    for (int i = 0; i < 6; i++) ASSERT_TRUE(av[i] == (float)i + 0.5f);
    for (int i = 0; i < 4; i++) ASSERT_TRUE(bv[i] == -(float)i);
    ASSERT_TRUE(c->storage_offset == 2 && cv[0] == 2.5f && cv[1] == 3.5f);
    pt_close(f);
    f = pt_open(FIX_PATH);                           /* the old entry point reads it too */
    ASSERT_NOT_NULL(f);
    ASSERT_INT_EQ(pt_tensor_count(f), 3);
    pt_close(f);
}

/* torch.save memoizes every object, so a real checkpoint's memo indices run into the thousands (RIFE 4.25's
 * flownet.pkl reads memo 1792): LONG_BINPUT from 4000, and c's storage by LONG_BINGET; strict reads it all. */
static void test_high_memo(void) {
    fx_opts o = {0};
    o.memo_base = 4000;
    ASSERT_TRUE(write_fixture(&o));
    char err[256] = "";
    pt_file *f = pt_open_ex(FIX_PATH, PT_OPEN_STRICT, err, sizeof(err));
    if (!f) printf("    err: %s\n", err);
    ASSERT_NOT_NULL(f);
    if (!f) return;
    ASSERT_INT_EQ(pt_tensor_count(f), 3);
    const pt_tensor *a = find(f, "a.weight"), *c = find(f, "c");
    ASSERT_NOT_NULL(a); ASSERT_NOT_NULL(c);
    if (a && c) {
        const float *av = a->data, *cv = c->data;
        ASSERT_TRUE(av[5] == 5.5f && c->storage_offset == 2 && cv[0] == 2.5f && cv[1] == 3.5f);
    }
    pt_close(f);
}

/* Must fail in both modes, with a reason naming `want`. */
static void refused(const fx_opts *o, const char *want, int *ok) {
    *ok = 0;
    if (!write_fixture(o)) return;
    char err[256];
    for (int strict = 0; strict < 2; strict++) {
        err[0] = '\0';
        pt_file *f = pt_open_ex(FIX_PATH, strict ? PT_OPEN_STRICT : 0, err, sizeof(err));
        if (f) { pt_close(f); printf("    opened (strict=%d), expected refusal\n", strict); return; }
        if (!strstr(err, want)) { printf("    err \"%s\" lacks \"%s\"\n", err, want); return; }
    }
    *ok = 1;
}

static void test_refuse_compressed(void) {
    fx_opts o = {0}; o.compress_storage = 1; int ok; refused(&o, "compressed", &ok); ASSERT_TRUE(ok);
}
static void test_refuse_short_storage(void) {
    fx_opts o = {0}; o.short_storage = 1; int ok; refused(&o, "past its storage", &ok); ASSERT_TRUE(ok);
}
static void test_refuse_strided(void) {
    fx_opts o = {0}; o.bad_stride = 1; int ok; refused(&o, "contiguous", &ok); ASSERT_TRUE(ok);
}
static void test_refuse_bad_opcode(void) {
    fx_opts o = {0}; o.bad_opcode = 1; int ok; refused(&o, "opcode 0xff", &ok); ASSERT_TRUE(ok);
}
static void test_refuse_evil_global(void) {
    fx_opts o = {0}; o.evil_global = 1; int ok; refused(&o, "blocked GLOBAL os.system", &ok); ASSERT_TRUE(ok);
}

/* Valid pickle content that is not a plain state_dict: lax reads it, strict refuses. */
static void strict_only(const fx_opts *o, const char *want, int *ok) {
    *ok = 0;
    if (!write_fixture(o)) return;
    char err[256];
    pt_file *f = pt_open_ex(FIX_PATH, 0, err, sizeof(err));
    if (!f) { printf("    lax refused: %s\n", err); return; }
    int n = pt_tensor_count(f);
    pt_close(f);
    if (n != 3) { printf("    lax read %d tensors\n", n); return; }
    f = pt_open_ex(FIX_PATH, PT_OPEN_STRICT, err, sizeof(err));
    if (f) { pt_close(f); printf("    strict opened it\n"); return; }
    if (!strstr(err, want)) { printf("    err \"%s\" lacks \"%s\"\n", err, want); return; }
    *ok = 1;
}

static void test_strict_list_op(void) {
    fx_opts o = {0}; o.list_op = 1; int ok; strict_only(&o, "opcode 0x5d", &ok); ASSERT_TRUE(ok);
}
static void test_strict_param_wrapper(void) {
    fx_opts o = {0}; o.wrap_param = 1; int ok; strict_only(&o, "_rebuild_parameter", &ok); ASSERT_TRUE(ok);
}

static void test_strict_odd_global(void) {
    fx_opts o = {0}; o.odd_global = 1; int ok; strict_only(&o, "blocked GLOBAL torch.nn.Linear", &ok); ASSERT_TRUE(ok);
}

/* torch.save(tensor): lax reads the one tensor, named ""; strict refuses it; two unnamed tensors are refused. */
static void test_bare_tensor(void) {
    fx_opts o = {0};
    o.bare = 1;
    ASSERT_TRUE(write_fixture(&o));
    char err[256] = "";
    pt_file *f = pt_open_ex(FIX_PATH, 0, err, sizeof(err));
    if (!f) printf("    err: %s\n", err);
    ASSERT_NOT_NULL(f);
    if (f) {
        ASSERT_INT_EQ(pt_tensor_count(f), 1);
        const pt_tensor *t = pt_tensor_at(f, 0);
        const float *v = t->data;
        ASSERT_TRUE(t->name[0] == '\0' && t->ndim == 1 && t->shape[0] == 4 && t->dtype == FS_DTYPE_F32);
        for (int i = 0; i < 4; i++) ASSERT_TRUE(v[i] == -(float)i);
        pt_close(f);
    }
    f = pt_open_ex(FIX_PATH, PT_OPEN_STRICT, err, sizeof(err));
    if (f) pt_close(f);
    ASSERT_TRUE(!f && strstr(err, "has no name"));
    o.bare = 2;
    ASSERT_TRUE(write_fixture(&o));
    err[0] = '\0';
    f = pt_open_ex(FIX_PATH, 0, err, sizeof(err));
    if (f) pt_close(f);
    ASSERT_TRUE(!f && strstr(err, "has no name"));
}

int main(void) {
    printf("\n  pth fixture tests\n\n");
    RUN_TEST(good_strict);
    RUN_TEST(high_memo);
    RUN_TEST(refuse_compressed);
    RUN_TEST(refuse_short_storage);
    RUN_TEST(refuse_strided);
    RUN_TEST(refuse_bad_opcode);
    RUN_TEST(refuse_evil_global);
    RUN_TEST(strict_list_op);
    RUN_TEST(strict_param_wrapper);
    RUN_TEST(strict_odd_global);
    RUN_TEST(bare_tensor);
    unlink(FIX_PATH);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
