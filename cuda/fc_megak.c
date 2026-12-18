/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_megak.c
 * @brief  Decode megakernel host side (API in fc_megak.h): kernel map, record mode, op
 *         tables, replay, abort check.
 * @status None
 * @issues Compiled as part of fc_cuda.c (included at its end): it uses fc_cuda.c's driver
 *         table, context struct, embedded PTX and launch wrappers, and needs no build change
 *         in users.
 * @todo   None
 *
 * A recording is a list of items replayed in order on the context's stream:
 *   - a megakernel run: consecutive launches of kernels with a body (megak_reg.h) and
 *     device copies, as one op table;
 *   - a launch: a kernel without a body, or one at a block shape the megakernel cannot run,
 *     launched as recorded (same function, grid, block, shared bytes and argument values).
 * So any chain of launches and device copies on the stream records exactly; registered
 * bodies only decide how much of it runs inside megakernels.
 *
 * Argument layouts come from the kernels' PTX .param lists (CUDA 11.4 has no
 * cuFuncGetParamInfo): at first use every .entry of every loaded module is mapped to its
 * CUfunction and parameter sizes, and every registered body is checked against its entry.
 */

#include "cuda/fc_megak.h"
#include "cuda_kernels/megak_abi.h"

typedef CUresult (*pfn_cuOccupancyMaxActiveBlocksPerMultiprocessor)(int *, CUfunction, int,
                                                                   size_t);
typedef CUresult (*pfn_cuFuncGetAttribute)(int *, int, CUfunction);
static pfn_cuOccupancyMaxActiveBlocksPerMultiprocessor p_cuOccupancyMaxActiveBlocksPerMultiprocessor;
static pfn_cuFuncGetAttribute p_cuFuncGetAttribute;

#define FC_MK_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES 1
#define FC_MK_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES 3
#define FC_MK_CU_FUNC_ATTRIBUTE_NUM_REGS 4
#define FC_MK_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
/* ~2 s at the K80's 875 MHz: a wait this long is a deadlock, not a slow die. */
#define FC_MK_DEFAULT_SPIN_CLOCKS 1750000000LL
/* Virtual blocks of a recorded device copy (16-byte units, 256 threads each, grid-strided). */
#define FC_MK_COPY_MAX_VB 64

static const char *const fc_mk_entry_names[FC_MK_BAR_VARIANTS] = { "fc_megak_run_counter",
                                                                  "fc_megak_run_flags" };

/* ---------------------------------------------------------------------------------------
 * Kernel map: every .entry of the loaded modules, with its parameter layout
 * ------------------------------------------------------------------------------------- */

#define FC_MK_MAX_PAR 32

typedef struct fc_mk_fn {
    CUfunction fn;
    const char *stem;
    char name[80];
    int n_par;
    unsigned short size[FC_MK_MAX_PAR], align[FC_MK_MAX_PAR];
    int body;   /* FC_MK_BODY_*, or 0: replayed as a launch */
} fc_mk_fn;

/* The modules of a context, by source stem (the FC_MK_REG stems). */
static int fc_mk_modules(fc_cuda_ctx *ctx, const char **stem, CUmodule *mod, const char **ptx,
                         int max)
{
    int n = 0;
#define FC_MK_MOD(S, M, P)                                                                 \
    do {                                                                                   \
        if (n < max && (M)) {                                                              \
            stem[n] = (S);                                                                 \
            mod[n] = (M);                                                                  \
            ptx[n] = (P);                                                                  \
            n++;                                                                           \
        }                                                                                  \
    } while (0)
#ifdef FC_PTX_HAVE_ELEMENTWISE
    FC_MK_MOD("elementwise", ctx->mod_elem, FC_PTX_ELEMENTWISE);
#endif
#ifdef FC_PTX_HAVE_NORMALIZATION
    FC_MK_MOD("normalization", ctx->mod_norm, FC_PTX_NORMALIZATION);
#endif
#ifdef FC_PTX_HAVE_MATVEC_Q8
    FC_MK_MOD("matvec_q8", ctx->mod_q8, FC_PTX_MATVEC_Q8);
#endif
#ifdef FC_PTX_HAVE_MATVEC_Q3K
    FC_MK_MOD("matvec_q3k", ctx->mod_q3k, FC_PTX_MATVEC_Q3K);
#endif
#ifdef FC_PTX_HAVE_MATVEC_KQUANTS
    FC_MK_MOD("matvec_kquants", ctx->mod_kq, FC_PTX_MATVEC_KQUANTS);
#endif
#ifdef FC_PTX_HAVE_ROPE
    FC_MK_MOD("rope", ctx->mod_rope, FC_PTX_ROPE);
#endif
#ifdef FC_PTX_HAVE_MOE_ROUTING
    FC_MK_MOD("moe_routing", ctx->mod_moe, FC_PTX_MOE_ROUTING);
#endif
#ifdef FC_PTX_HAVE_MOE_EXPERT_GROUP
    FC_MK_MOD("moe_expert_group", ctx->mod_moegrp, FC_PTX_MOE_EXPERT_GROUP);
#endif
#ifdef FC_PTX_HAVE_MOE_Q80H
    FC_MK_MOD("moe_q80h", ctx->mod_moe_q80h, FC_PTX_MOE_Q80H);
#endif
#ifdef FC_PTX_HAVE_SSM_GATED_DELTA
    FC_MK_MOD("ssm_gated_delta", ctx->mod_ssm, FC_PTX_SSM_GATED_DELTA);
#endif
#ifdef FC_PTX_HAVE_FUSED_LAYER
    FC_MK_MOD("fused_layer", ctx->mod_fused, FC_PTX_FUSED_LAYER);
#endif
#ifdef FC_PTX_HAVE_TOPK_LOGITS
    FC_MK_MOD("topk_logits", ctx->mod_topk, FC_PTX_TOPK_LOGITS);
#endif
#ifdef FC_PTX_HAVE_ATTENTION
    FC_MK_MOD("attention", ctx->mod_attn, FC_PTX_ATTENTION);
#endif
#ifdef FC_PTX_HAVE_PLE_ENGRAM
    FC_MK_MOD("ple_engram", ctx->mod_ple, FC_PTX_PLE_ENGRAM);
#endif
#ifdef FC_PTX_HAVE_QSA_DECODE
    FC_MK_MOD("qsa_decode", ctx->mod_qsa, FC_PTX_QSA_DECODE);
#endif
#ifdef FC_PTX_HAVE_QSA_PREFILL
    FC_MK_MOD("qsa_prefill", ctx->mod_qsa_pf, FC_PTX_QSA_PREFILL);
#endif
#ifdef FC_PTX_HAVE_HYPER_CONN
    FC_MK_MOD("hyper_conn", ctx->mod_hc, FC_PTX_HYPER_CONN);
#endif
#undef FC_MK_MOD
    return n;
}

/* One PTX parameter declaration (".param .u64 name" / ".param .align 8 .b8 name[24]"): its
 * size and alignment in bytes. 0 if not understood. */
static int fc_mk_ptx_param(const char *p, const char *end, unsigned *size, unsigned *align)
{
    unsigned al = 0;   /* .align counts for a byte array (a struct by value) only */
    const char *a = strstr(p, ".align ");
    if (a && a < end && memchr(p, '[', (size_t)(end - p)))
        al = (unsigned)strtoul(a + 7, NULL, 10);
    static const struct {
        const char *t;
        unsigned sz;
    } ty[] = { { ".u64", 8 }, { ".s64", 8 }, { ".b64", 8 }, { ".f64", 8 },
               { ".u32", 4 }, { ".s32", 4 }, { ".b32", 4 }, { ".f32", 4 },
               { ".u16", 2 }, { ".s16", 2 }, { ".b16", 2 }, { ".f16", 2 },
               { ".u8", 1 },  { ".s8", 1 },  { ".b8", 1 } };
    for (size_t i = 0; i < sizeof(ty) / sizeof(ty[0]); i++) {
        const size_t tl = strlen(ty[i].t);
        for (const char *q = p; q + tl < end; q++) {
            if (memcmp(q, ty[i].t, tl) || q[tl] != ' ')
                continue;
            unsigned n = 1;
            const char *br = memchr(q, '[', (size_t)(end - q));
            if (br)
                n = (unsigned)strtoul(br + 1, NULL, 10);
            *size = ty[i].sz * n;
            *align = al ? al : ty[i].sz;
            return *size != 0;
        }
    }
    return 0;
}

/* Parse ".entry name(params)" blocks of one module's PTX into the map. */
static void fc_mk_map_module(fc_mk_state *st, const char *stem, CUmodule mod, const char *ptx);

/* At most this many contexts (dies) in one recording: a stage's tensor-parallel ranks. */
#define FC_MK_SET_MAX 8

typedef struct fc_mk_item {
    int kind;   /* FC_MK_ITEM_* */
    int part;   /* which of the recording's contexts it runs on */
    /* MK: one megakernel run over table bytes [off, off + bytes) of its context's table */
    size_t off, bytes;
    int n_ops, n_bar;
    unsigned rec0, shm;
    /* LAUNCH */
    CUfunction fn;
    unsigned g[3], b[3], lshm;
    unsigned char *args;   /* packed values */
    void *argp[FC_MK_MAX_PAR];
    /* EVENT_RECORD / EVENT_WAIT */
    CUevent ev;
    /* COPY (bodies off): a device-to-device copy */
    CUdeviceptr dst, src;
    size_t n;
} fc_mk_item;

enum { FC_MK_ITEM_MK = 1, FC_MK_ITEM_LAUNCH, FC_MK_ITEM_EVENT_RECORD, FC_MK_ITEM_EVENT_WAIT,
       FC_MK_ITEM_COPY };

/* One context's side of a recording. */
typedef struct fc_mk_part {
    fc_cuda_ctx *ctx;
    unsigned char *tab;   /* its MK items' records, each item padded by FC_MK_REC_MAX */
    size_t n_tab, cap_tab, last;   /* last: offset of the last record of the open MK item */
    long open;            /* index of its open MK item (still taking ops), or -1 */
    int group, group_ops; /* inside fc_megak_group_begin/end; ops recorded in it so far */
} fc_mk_part;

/* A recording (one per thread at a time): its contexts and every item in issue order. */
struct fc_mk_rec {
    const char *failed;   /* first reason the recording cannot be replayed; NULL = fine */
    int n_parts;
    fc_mk_part part[FC_MK_SET_MAX];
    fc_mk_item *items;
    size_t n_items, cap_items;
};
static _Thread_local struct fc_mk_rec fc_mk_rec_store;

struct fc_mk_state {
    int tried, ok;
    CUmodule mod;
    CUfunction fn[FC_MK_BAR_VARIANTS];
    CUdeviceptr sync;      /* fc_mk_sync */
    unsigned epoch;        /* the last barrier epoch any launch was given */
    int need_reset;        /* an abort left arrive / abort set */
    volatile int *abort_host;   /* pinned: the abort word, copied after each replay (poll) */
    int sms;
    int refused_logged;
    fc_megak_cfg cfg;
    fc_mk_fn *map;
    int n_map, cap_map, mapped_mods;
    int body_ok[FC_MK_BODY_COUNT];   /* registered body found and checked against its PTX */
};

struct fc_megak_tab {
    int n_parts;
    fc_cuda_ctx *ctx[FC_MK_SET_MAX];
    CUdeviceptr tab[FC_MK_SET_MAX];
    size_t bytes[FC_MK_SET_MAX];
    unsigned shm[FC_MK_SET_MAX];   /* largest dynamic shared bytes of the part's MK items */
    int part_ops[FC_MK_SET_MAX];
    fc_mk_item *items;
    int n_items;
    int n_ops, n_bar, n_launch, n_runs;
};

static void fc_mk_map_module(fc_mk_state *st, const char *stem, CUmodule mod, const char *ptx)
{
    for (const char *p = ptx; (p = strstr(p, ".entry ")) != NULL;) {
        p += 7;
        const char *nb = p, *ne = p;
        while (*ne && *ne != '(' && *ne != '\n' && *ne != ' ')
            ne++;
        const char *open = strchr(ne, '(');
        const char *close = open ? strchr(open, ')') : NULL;
        if (!open || !close || (size_t)(ne - nb) >= sizeof(st->map[0].name))
            continue;
        if (st->n_map == st->cap_map) {
            int cap = st->cap_map ? 2 * st->cap_map : 512;
            fc_mk_fn *m = (fc_mk_fn *)realloc(st->map, (size_t)cap * sizeof(*m));
            if (!m)
                return;
            st->map = m;
            st->cap_map = cap;
        }
        fc_mk_fn *f = &st->map[st->n_map];
        memset(f, 0, sizeof(*f));
        memcpy(f->name, nb, (size_t)(ne - nb));
        f->stem = stem;
        int ok = 1;
        for (const char *q = open + 1; q < close && ok;) {
            const char *d = strstr(q, ".param");
            if (!d || d >= close)
                break;
            const char *de = d + 6;
            while (de < close && *de != ',')
                de++;
            unsigned sz = 0, al = 0;
            if (f->n_par == FC_MK_MAX_PAR || !fc_mk_ptx_param(d + 6, de, &sz, &al))
                ok = 0;
            else {
                f->size[f->n_par] = (unsigned short)sz;
                f->align[f->n_par] = (unsigned short)al;
                f->n_par++;
            }
            q = de;
        }
        p = close;
        if (!ok || p_cuModuleGetFunction(&f->fn, mod, f->name) != CUDA_SUCCESS || !f->fn)
            continue;
        for (int b = 1; b < FC_MK_BODY_COUNT; b++)
            if (!strcmp(fc_mk_reg[b].entry, f->name) && !strcmp(fc_mk_reg[b].stem, stem))
                f->body = b;
        st->n_map++;
    }
}

/* Map every module ctx has loaded (again, if one was loaded since: moe_q80h is lazy), and
 * check each registered body against its entry's parameters. ctx current. */
static void fc_mk_map_build(fc_cuda_ctx *ctx, fc_mk_state *st)
{
    const char *stem[24], *ptx[24];
    CUmodule mod[24];
    const int n = fc_mk_modules(ctx, stem, mod, ptx, 24);
    if (n == st->mapped_mods)
        return;
    st->n_map = 0;
    for (int i = 0; i < n; i++)
        fc_mk_map_module(st, stem[i], mod[i], ptx[i]);
    st->mapped_mods = n;
    for (int b = 1; b < FC_MK_BODY_COUNT; b++) {
        const fc_mk_reg_entry *r = &fc_mk_reg[b];
        st->body_ok[b] = 0;
        if (!strcmp(r->stem, "megak_interp")) {   /* the interpreter's own ops */
            st->body_ok[b] = 1;
            continue;
        }
        int found = 0;
        for (int i = 0; i < st->n_map; i++) {
            fc_mk_fn *f = &st->map[i];
            if (f->body != b)
                continue;
            found = 1;
            int ok = f->n_par == r->n_par;
            for (int k = 0; ok && k < r->n_par; k++)
                ok = !r->size[k] || r->size[k] == f->size[k];
            if (!ok) {
                fprintf(stderr, "[fc_megak] %s: registered parameters differ from its PTX; "
                                "it replays as a launch\n", r->entry);
                f->body = 0;
            }
            st->body_ok[b] = ok;
        }
        if (!found && getenv("FC_MEGAK_VERBOSE"))
            fprintf(stderr, "[fc_megak] %s (%s) not loaded on this context\n", r->entry,
                    r->stem);
    }
}

static const fc_mk_fn *fc_mk_map_find(fc_mk_state *st, CUfunction f)
{
    for (int i = 0; i < st->n_map; i++)
        if (st->map[i].fn == f)
            return &st->map[i];
    return NULL;
}

/* ---------------------------------------------------------------------------------------
 * Record mode hooks (declared ahead of fc_cuda.c's wrappers)
 * ------------------------------------------------------------------------------------- */

static CUresult fc_mk_rec_refuse(const char *why)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    if (!r->failed)
        r->failed = why;
    return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
}

static int fc_mk_grow(void **p, size_t *cap, size_t need, size_t unit)
{
    if (need <= *cap)
        return 0;
    size_t n = *cap ? *cap : 64;
    while (n < need)
        n *= 2;
    void *q = realloc(*p, n * unit);
    if (!q)
        return -1;
    *p = q;
    *cap = n;
    return 0;
}

/* The part of the recording whose context issues on stream (or is ctx), or -1. */
static int fc_mk_part_of(const struct fc_mk_rec *r, const fc_cuda_ctx *ctx, CUstream stream)
{
    for (int i = 0; i < r->n_parts; i++)
        if (r->part[i].ctx == ctx || (stream && r->part[i].ctx->stream == stream))
            return i;
    return -1;
}

static fc_mk_item *fc_mk_item_new(struct fc_mk_rec *r, int kind, int part)
{
    if (fc_mk_grow((void **)&r->items, &r->cap_items, r->n_items + 1, sizeof(fc_mk_item)) != 0)
        return NULL;
    fc_mk_item *it = &r->items[r->n_items++];
    memset(it, 0, sizeof(*it));
    it->kind = kind;
    it->part = part;
    return it;
}

/* Close the part's open MK item: its last op needs no barrier (the launch's end orders it),
 * and the table is padded by one record (the megakernel prefetches FC_MK_REC_MAX bytes past
 * every record). */
static int fc_mk_close(struct fc_mk_rec *r, int part)
{
    fc_mk_part *p = &r->part[part];
    if (p->open < 0)
        return 0;
    fc_mk_item *it = &r->items[p->open];
    p->open = -1;
    fc_mk_op last;
    memcpy(&last, p->tab + p->last, sizeof(last));
    if (last.flags & FC_MK_OP_BARRIER) {
        last.flags &= ~FC_MK_OP_BARRIER;
        it->n_bar--;
    }
    memcpy(p->tab + p->last, &last, sizeof(last));
    if (fc_mk_grow((void **)&p->tab, &p->cap_tab, p->n_tab + FC_MK_REC_MAX, 1) != 0)
        return -1;
    memset(p->tab + p->n_tab, 0, FC_MK_REC_MAX);
    p->n_tab += FC_MK_REC_MAX;
    it->bytes = p->n_tab - it->off;
    return 0;
}

/* Append one op (body, grid, block threads, dynamic shared bytes, packed arguments) to the
 * part's open MK item, opening one if needed. 1 = the arguments do not fit a record. */
static CUresult fc_mk_rec_op(struct fc_mk_rec *r, int part, int body, unsigned gx, unsigned gy,
                             unsigned gz, unsigned bd, unsigned shm, const unsigned char *args,
                             size_t n_args)
{
    fc_mk_part *p = &r->part[part];
    const size_t end = (sizeof(fc_mk_op) + n_args + 15) & ~(size_t)15;
    if (end > FC_MK_REC_MAX)
        return 1;
    if (p->open < 0) {
        fc_mk_item *it = fc_mk_item_new(r, FC_MK_ITEM_MK, part);
        if (!it)
            return fc_mk_rec_refuse("out of host memory");
        it->off = p->n_tab;
        p->open = (long)(r->n_items - 1);
        p->group_ops = 0;
    }
    fc_mk_item *it = &r->items[p->open];
    if (fc_mk_grow((void **)&p->tab, &p->cap_tab, p->n_tab + end, 1) != 0)
        return fc_mk_rec_refuse("out of host memory");
    if (p->group && p->group_ops > 0) {
        /* an independent group: no barrier between its ops */
        fc_mk_op prev;
        memcpy(&prev, p->tab + p->last, sizeof(prev));
        if (prev.flags & FC_MK_OP_BARRIER) {
            prev.flags &= ~FC_MK_OP_BARRIER;
            it->n_bar--;
        }
        memcpy(p->tab + p->last, &prev, sizeof(prev));
    }
    unsigned char *rec = p->tab + p->n_tab;
    memset(rec, 0, end);
    memcpy(rec + sizeof(fc_mk_op), args, n_args);
    fc_mk_op op;
    op.body = (unsigned)body;
    op.flags = p->ctx->mk->cfg.drop_barriers ? 0u : FC_MK_OP_BARRIER;
    op.gx = gx;
    op.gy = gy;
    op.gz = gz;
    op.bd = bd;
    op.shm = shm;
    op.size = (unsigned)end;
    memcpy(rec, &op, sizeof(op));
    p->last = p->n_tab;
    p->n_tab += end;
    it->n_ops++;
    it->n_bar += (op.flags & FC_MK_OP_BARRIER) != 0;
    if (shm > it->shm)
        it->shm = shm;
    if (p->group)
        p->group_ops++;
    return CUDA_SUCCESS;
}

/* FC_MEGAK_VERBOSE (read once): 1 = refusals and unloaded bodies, 2 = also every launch a
 * recording replays as a launch, with the reason. */
static int fc_mk_verbose(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("FC_MEGAK_VERBOSE");
        v = e && e[0] ? atoi(e) : 0;
    }
    return v;
}

static CUresult fc_mk_rec_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shm,
                                 CUstream stream, void **args, void **extra)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    if (r->failed)
        return CUDA_SUCCESS;   /* already unrecordable: the caller re-issues everything */
    const int part = fc_mk_part_of(r, NULL, stream);
    if (part < 0)
        return fc_mk_rec_refuse("launch on a stream outside the recording");
    fc_mk_part *p = &r->part[part];
    fc_mk_state *st = p->ctx->mk;
    if (extra || !args)
        return fc_mk_rec_refuse("launch with extra parameters");
    const fc_mk_fn *fn = fc_mk_map_find(st, f);
    if (!fn) {
        fc_mk_map_build(p->ctx, st);   /* a module loaded since the map was built */
        fn = fc_mk_map_find(st, f);
    }
    if (!fn)
        return fc_mk_rec_refuse("kernel not in any loaded module");
    unsigned char packed[1024];
    size_t at = 0;
    unsigned off[FC_MK_MAX_PAR];
    for (int i = 0; i < fn->n_par; i++) {
        at = (at + fn->align[i] - 1) & ~((size_t)fn->align[i] - 1);
        if (at + fn->size[i] > sizeof(packed))
            return fc_mk_rec_refuse("arguments too large");
        memcpy(packed + at, args[i], fn->size[i]);
        off[i] = (unsigned)at;
        at += fn->size[i];
    }
    /* a HEAVY body is not in this build's interpreter: it replays as a launch */
    const int body = fn->body && st->body_ok[fn->body] && !fc_mk_reg[fn->body].heavy ? fn->body : 0;
    const int shape_ok = by == 1 && bz == 1 && bx >= 1 && bx <= FC_MK_THREADS &&
                         (!fc_mk_reg[body].sync || bx % 32 == 0) && gx && gy && gz;
    if (body && shape_ok && !st->cfg.no_bodies) {
        CUresult rc = fc_mk_rec_op(r, part, body, gx, gy, gz, bx, shm, packed, at);
        if (rc != 1)
            return rc;
    }
    /* replay as a launch */
    if (fc_mk_verbose() >= 2)
        fprintf(stderr, "[fc_megak] launch item %s (%u x %u x %u, %u threads): %s\n", fn->name, gx,
                gy, gz, bx, !fn->body ? "no body" : !st->body_ok[fn->body] ? "body not checked"
                : fc_mk_reg[fn->body].heavy ? "heavy body" : st->cfg.no_bodies ? "bodies off"
                : !shape_ok ? "block shape" : "arguments too large");
    if (fc_mk_close(r, part) != 0)
        return fc_mk_rec_refuse("out of host memory");
    fc_mk_item *it = fc_mk_item_new(r, FC_MK_ITEM_LAUNCH, part);
    if (!it || !(it->args = (unsigned char *)malloc(at ? at : 1)))
        return fc_mk_rec_refuse("out of host memory");
    memcpy(it->args, packed, at);
    for (int i = 0; i < fn->n_par; i++)
        it->argp[i] = it->args + off[i];
    it->fn = f;
    it->g[0] = gx;
    it->g[1] = gy;
    it->g[2] = gz;
    it->b[0] = bx;
    it->b[1] = by;
    it->b[2] = bz;
    it->lshm = shm;
    return CUDA_SUCCESS;
}

/* A device-to-device copy on a recorded stream: the copy op. */
static CUresult fc_mk_rec_copy(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream stream)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    if (r->failed)
        return CUDA_SUCCESS;
    const int part = fc_mk_part_of(r, NULL, stream);
    if (part < 0)
        return fc_mk_rec_refuse("device copy on a stream outside the recording");
    if (!n)
        return CUDA_SUCCESS;
    if (r->part[part].ctx->mk->cfg.no_bodies) {   /* replayed as the copy itself */
        if (fc_mk_close(r, part) != 0)
            return fc_mk_rec_refuse("out of host memory");
        fc_mk_item *it = fc_mk_item_new(r, FC_MK_ITEM_COPY, part);
        if (!it)
            return fc_mk_rec_refuse("out of host memory");
        it->dst = d;
        it->src = s;
        it->n = n;
        return CUDA_SUCCESS;
    }
    unsigned char packed[24];
    const unsigned long long nn = (unsigned long long)n;
    memcpy(packed, &s, 8);
    memcpy(packed + 8, &d, 8);
    memcpy(packed + 16, &nn, 8);
    unsigned long long units = (nn + 15) / 16;
    unsigned vb = (unsigned)((units + FC_MK_THREADS - 1) / FC_MK_THREADS);
    if (vb > FC_MK_COPY_MAX_VB)
        vb = FC_MK_COPY_MAX_VB;
    if (vb < 1)
        vb = 1;
    CUresult rc =
        fc_mk_rec_op(r, part, FC_MK_BODY_MK_COPY, vb, 1, 1, FC_MK_THREADS, 0, packed, 24);
    return rc == 1 ? fc_mk_rec_refuse("copy op") : rc;
}

/* cuEventRecord on ctx's stream (wait = 0) or cuStreamWaitEvent of ctx's stream (wait = 1):
 * an item, replayed in issue order between the megakernel runs and launches. */
static CUresult fc_mk_rec_event(fc_cuda_ctx *ctx, CUevent e, int wait)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    if (r->failed)
        return CUDA_SUCCESS;
    const int part = fc_mk_part_of(r, ctx, NULL);
    if (part < 0)
        return fc_mk_rec_refuse("event on a context outside the recording");
    if (fc_mk_close(r, part) != 0)
        return fc_mk_rec_refuse("out of host memory");
    fc_mk_item *it =
        fc_mk_item_new(r, wait ? FC_MK_ITEM_EVENT_WAIT : FC_MK_ITEM_EVENT_RECORD, part);
    if (!it)
        return fc_mk_rec_refuse("out of host memory");
    it->ev = e;
    return CUDA_SUCCESS;
}

/* ---------------------------------------------------------------------------------------
 * Module, state
 * ------------------------------------------------------------------------------------- */

static int fc_mk_load_module(fc_cuda_ctx *ctx, fc_mk_state *st, const char *ptx)
{
    CUmodule mod = NULL;
    CUfunction fn[FC_MK_BAR_VARIANTS];
    if (!ptx || !ptx[0]) {
        fprintf(stderr, "[fc_megak] no megakernel PTX in this build\n");
        return -1;
    }
    CUresult err = p_cuModuleLoadData(&mod, ptx);
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_megak] megakernel module load failed: %d\n", (int)err);
        return -1;
    }
    for (int i = 0; i < FC_MK_BAR_VARIANTS; i++)
        if (p_cuModuleGetFunction(&fn[i], mod, fc_mk_entry_names[i]) != CUDA_SUCCESS) {
            fprintf(stderr, "[fc_megak] no entry %s\n", fc_mk_entry_names[i]);
            p_cuModuleUnload(mod);
            return -1;
        }
    (void)ctx;
    if (st->mod)
        p_cuModuleUnload(st->mod);
    st->mod = mod;
    memcpy(st->fn, fn, sizeof(fn));
    return 0;
}

static fc_mk_state *fc_mk_state_get(fc_cuda_ctx *ctx)
{
    if (!ctx->mk) {
        ctx->mk = (fc_mk_state *)calloc(1, sizeof(fc_mk_state));
        if (!ctx->mk)
            return NULL;
    }
    fc_mk_state *st = ctx->mk;
    if (st->tried)
        return st->ok ? st : NULL;
    st->tried = 1;
    if (!p_cuOccupancyMaxActiveBlocksPerMultiprocessor)
        p_cuOccupancyMaxActiveBlocksPerMultiprocessor =
            (pfn_cuOccupancyMaxActiveBlocksPerMultiprocessor)dlsym(
                _fc_libcuda, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    if (!p_cuFuncGetAttribute)
        p_cuFuncGetAttribute = (pfn_cuFuncGetAttribute)dlsym(_fc_libcuda, "cuFuncGetAttribute");
    if (!p_cuOccupancyMaxActiveBlocksPerMultiprocessor || !p_cuDeviceGetAttribute) {
        fprintf(stderr, "[fc_megak] driver lacks the occupancy / attribute calls\n");
        return NULL;
    }
    if (fc_ctx_enter(ctx) != 0)
        return NULL;
#ifdef FC_PTX_HAVE_MEGAK_INTERP
    const char *ptx = FC_PTX_MEGAK_INTERP;
#else
    const char *ptx = "";
#endif
    fc_mk_sync zero;
    memset(&zero, 0, sizeof(zero));
    int ok = fc_mk_load_module(ctx, st, ptx) == 0 &&
             p_cuDeviceGetAttribute(&st->sms, FC_MK_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                    ctx->device) == CUDA_SUCCESS &&
             p_cuMemAlloc(&st->sync, sizeof(fc_mk_sync)) == CUDA_SUCCESS &&
             p_cuMemcpyHtoD(st->sync, &zero, sizeof(zero)) == CUDA_SUCCESS;
    if (ok)
        fc_mk_map_build(ctx, st);
    void *ah = NULL;   /* optional: without it fc_megak_poll reports nothing */
    if (ok && p_cuMemHostAlloc && p_cuMemFreeHost && p_cuMemcpyDtoHAsync &&
        p_cuMemHostAlloc(&ah, sizeof(int), FC_CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS) {
        st->abort_host = (volatile int *)ah;
        *st->abort_host = 0;
    }
    fc_ctx_leave();
    if (!ok)
        fprintf(stderr, "[fc_megak] megakernel unavailable on device %d\n", ctx->device_id);
    st->ok = ok;
    return ok ? st : NULL;
}

static void fc_mk_items_free(fc_mk_item *items, size_t n)
{
    for (size_t i = 0; i < n; i++)
        free(items[i].args);
}

static void fc_mk_state_free(fc_cuda_ctx *ctx)
{
    fc_mk_state *st = ctx->mk;
    if (!st)
        return;
    if (st->sync && p_cuMemFree)
        p_cuMemFree(st->sync);
    if (st->abort_host && p_cuMemFreeHost)
        p_cuMemFreeHost((void *)st->abort_host);
    if (st->mod && p_cuModuleUnload)
        p_cuModuleUnload(st->mod);
    free(st->map);
    free(st);
    ctx->mk = NULL;
}

int fc_megak_available_ctx(fc_cuda_ctx *ctx)
{
    return fc_cuda_ctx_available(ctx) && fc_mk_state_get(ctx) != NULL;
}

int fc_megak_load_ptx_ctx(fc_cuda_ctx *ctx, const char *ptx)
{
    fc_mk_state *st = fc_cuda_ctx_available(ctx) ? fc_mk_state_get(ctx) : NULL;
    if (!st || fc_ctx_enter(ctx) != 0)
        return -1;
    int rc = fc_mk_load_module(ctx, st, ptx);
    fc_ctx_leave();
    return rc;
}

void fc_megak_config_ctx(fc_cuda_ctx *ctx, const fc_megak_cfg *cfg)
{
    fc_mk_state *st = fc_cuda_ctx_available(ctx) ? fc_mk_state_get(ctx) : NULL;
    if (st && cfg)
        st->cfg = *cfg;
}

void fc_megak_get_config_ctx(fc_cuda_ctx *ctx, fc_megak_cfg *cfg)
{
    fc_mk_state *st = fc_cuda_ctx_available(ctx) ? fc_mk_state_get(ctx) : NULL;
    if (cfg)
        *cfg = st ? st->cfg : (fc_megak_cfg){ 0 };
}

int fc_megak_has_body_ctx(fc_cuda_ctx *ctx, const char *entry)
{
    fc_mk_state *st = fc_cuda_ctx_available(ctx) ? fc_mk_state_get(ctx) : NULL;
    if (!st || !entry)
        return 0;
    for (int b = 1; b < FC_MK_BODY_COUNT; b++)
        if (!strcmp(fc_mk_reg[b].entry, entry))
            return st->body_ok[b];
    return 0;
}

/* ---------------------------------------------------------------------------------------
 * Recording
 * ------------------------------------------------------------------------------------- */

int fc_megak_record_begin_set(fc_cuda_ctx *const *ctx, int n)
{
    if (fc_mk_rec_cur || n < 1 || n > FC_MK_SET_MAX || !ctx)
        return -1;
    struct fc_mk_rec *r = &fc_mk_rec_store;
    for (int i = 0; i < n; i++) {
        fc_mk_state *st = fc_cuda_ctx_available(ctx[i]) ? fc_mk_state_get(ctx[i]) : NULL;
        if (!st)
            return -1;
        for (int j = 0; j < i; j++)
            if (ctx[j] == ctx[i])
                return -1;
        if (fc_ctx_enter(ctx[i]) == 0) {
            fc_mk_map_build(ctx[i], st);
            fc_ctx_leave();
        }
    }
    fc_mk_items_free(r->items, r->n_items);
    r->n_items = 0;
    r->failed = NULL;
    r->n_parts = n;
    for (int i = 0; i < n; i++) {
        fc_mk_part *p = &r->part[i];
        p->ctx = ctx[i];
        p->n_tab = 0;
        p->open = -1;
        p->group = 0;
        p->group_ops = 0;
    }
    fc_mk_rec_cur = r;
    return 0;
}

int fc_megak_record_begin(fc_cuda_ctx *ctx)
{
    return fc_megak_record_begin_set(&ctx, 1);
}

void fc_megak_group_begin(fc_cuda_ctx *ctx)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    const int part = r ? fc_mk_part_of(r, ctx, NULL) : -1;
    if (part >= 0) {
        r->part[part].group = 1;
        r->part[part].group_ops = 0;
    }
}

void fc_megak_group_end(fc_cuda_ctx *ctx)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    const int part = r ? fc_mk_part_of(r, ctx, NULL) : -1;
    if (part >= 0)
        r->part[part].group = 0;
}

fc_megak_tab *fc_megak_record_end_set(void)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    if (!r)
        return NULL;
    fc_mk_rec_cur = NULL;
    for (int i = 0; i < r->n_parts && !r->failed; i++)
        if (fc_mk_close(r, i) != 0)
            r->failed = "out of host memory";
    if (r->failed || r->n_items == 0) {
        if (r->failed && getenv("FC_MEGAK_VERBOSE"))
            fprintf(stderr, "[fc_megak] recording not replayable: %s\n", r->failed);
        return NULL;
    }
    fc_megak_tab *t = (fc_megak_tab *)calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    t->items = (fc_mk_item *)malloc(r->n_items * sizeof(fc_mk_item));
    if (!t->items) {
        free(t);
        return NULL;
    }
    /* the items (and their argument copies) move to the tab */
    memcpy(t->items, r->items, r->n_items * sizeof(fc_mk_item));
    t->n_items = (int)r->n_items;
    r->n_items = 0;
    t->n_parts = r->n_parts;
    for (int i = 0; i < t->n_items; i++) {
        fc_mk_item *it = &t->items[i];
        if (it->kind == FC_MK_ITEM_MK) {
            fc_mk_op first;
            memcpy(&first, r->part[it->part].tab + it->off, sizeof(first));
            it->rec0 = first.size;
            t->n_ops += it->n_ops;
            t->part_ops[it->part] += it->n_ops;
            t->n_bar += it->n_bar;
            t->n_runs++;
            if (it->shm > t->shm[it->part])
                t->shm[it->part] = it->shm;
        } else if (it->kind == FC_MK_ITEM_LAUNCH) {
            t->n_launch++;
        }
    }
    for (int i = 0; i < r->n_parts; i++) {
        fc_mk_part *p = &r->part[i];
        t->ctx[i] = p->ctx;
        t->bytes[i] = p->n_tab;
        if (!p->n_tab)
            continue;
        if (fc_ctx_enter(p->ctx) != 0) {
            fc_megak_tab_free(t);
            return NULL;
        }
        int ok = p_cuMemAlloc(&t->tab[i], p->n_tab) == CUDA_SUCCESS &&
                 p_cuMemcpyHtoD(t->tab[i], p->tab, p->n_tab) == CUDA_SUCCESS;
        fc_ctx_leave();
        if (!ok) {
            fc_megak_tab_free(t);
            return NULL;
        }
    }
    return t;
}

fc_megak_tab *fc_megak_record_end(fc_cuda_ctx *ctx)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    if (!r || r->part[0].ctx != ctx)
        return NULL;
    return fc_megak_record_end_set();
}

void fc_megak_tab_free(fc_megak_tab *t)
{
    if (!t)
        return;
    for (int i = 0; i < t->n_parts; i++)
        if (t->tab[i] && fc_ctx_enter(t->ctx[i]) == 0) {
            p_cuMemFree(t->tab[i]);
            fc_ctx_leave();
        }
    fc_mk_items_free(t->items, (size_t)t->n_items);
    free(t->items);
    free(t);
}

int fc_megak_tab_ops(const fc_megak_tab *t) { return t ? t->n_ops : 0; }
int fc_megak_tab_barriers(const fc_megak_tab *t) { return t ? t->n_bar : 0; }
int fc_megak_tab_launches(const fc_megak_tab *t) { return t ? t->n_launch : 0; }
int fc_megak_tab_runs(const fc_megak_tab *t) { return t ? t->n_runs : 0; }
size_t fc_megak_tab_bytes(const fc_megak_tab *t)
{
    size_t b = 0;
    for (int i = 0; t && i < t->n_parts; i++)
        b += t->bytes[i];
    return b;
}

/* ---------------------------------------------------------------------------------------
 * Launch, check, info
 * ------------------------------------------------------------------------------------- */

/* Resident blocks per SM of entry `bar` at dyn_shared bytes (ctx current). */
static int fc_mk_blocks_per_sm(fc_mk_state *st, int bar, unsigned dyn_shared)
{
    int n = 0;
    if (p_cuOccupancyMaxActiveBlocksPerMultiprocessor(&n, st->fn[bar], FC_MK_THREADS,
                                                       dyn_shared) != CUDA_SUCCESS)
        return 0;
    return n;
}

int fc_megak_info_ctx(fc_cuda_ctx *ctx, int barrier, unsigned dyn_shared, fc_megak_info *out)
{
    fc_mk_state *st = fc_cuda_ctx_available(ctx) ? fc_mk_state_get(ctx) : NULL;
    if (!st || !out || barrier < 0 || barrier >= FC_MK_BAR_VARIANTS || !p_cuFuncGetAttribute ||
        fc_ctx_enter(ctx) != 0)
        return -1;
    CUfunction f = st->fn[barrier];
    int ok = p_cuFuncGetAttribute(&out->regs, FC_MK_CU_FUNC_ATTRIBUTE_NUM_REGS, f) == 0 &&
             p_cuFuncGetAttribute(&out->local_bytes, FC_MK_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                                  f) == 0 &&
             p_cuFuncGetAttribute(&out->static_shared,
                                  FC_MK_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f) == 0;
    out->blocks_per_sm = fc_mk_blocks_per_sm(st, barrier, dyn_shared);
    out->sms = st->sms;
    fc_ctx_leave();
    return ok ? 0 : -1;
}

/* The part's grid at its largest shared size, its sync words reset after an abort. -1 = not
 * resident (nothing may launch). ctx current. */
static int fc_mk_part_grid(fc_mk_state *st, int bar, unsigned shm)
{
    const int resident = fc_mk_blocks_per_sm(st, bar, shm) * st->sms;
    const int grid = st->cfg.grid > 0 ? st->cfg.grid : resident;
    if (grid < 1 || grid > resident || grid > FC_MK_MAX_GRID || st->cfg.extra_arrivals < 0 ||
        st->cfg.extra_arrivals > 8) {
        if (!st->refused_logged++)
            fprintf(stderr, "[fc_megak] launch refused: grid %d, %d resident\n", grid, resident);
        return -1;
    }
    if (st->need_reset) {
        /* every word back to zero: an aborted launch can leave flags past the release epoch */
        fc_mk_sync zero;
        memset(&zero, 0, sizeof(zero));
        if (p_cuMemcpyHtoD(st->sync, &zero, sizeof(zero)) != CUDA_SUCCESS)
            return -1;
        st->epoch = 0;
        st->need_reset = 0;
    }
    return grid;
}

static int fc_mk_bar_of(const fc_mk_state *st)
{
    return st->cfg.barrier == FC_MK_BAR_FLAGS ? FC_MK_BAR_FLAGS : FC_MK_BAR_COUNTER;
}

int fc_megak_launch(fc_megak_tab *t)
{
    if (!t || fc_mk_rec_cur)
        return -1;
    int grid[FC_MK_SET_MAX];
    /* every part's grid is checked before anything is issued: all or nothing */
    for (int i = 0; i < t->n_parts; i++) {
        fc_mk_state *st = t->ctx[i]->mk;
        grid[i] = 0;
        if (!t->part_ops[i])
            continue;
        if (fc_ctx_enter(t->ctx[i]) != 0)
            return -1;
        grid[i] = fc_mk_part_grid(st, fc_mk_bar_of(st), t->shm[i]);
        fc_ctx_leave();
        if (grid[i] < 0)
            return -1;
    }
    CUresult err = CUDA_SUCCESS;
    for (int i = 0; i < t->n_items && err == CUDA_SUCCESS; i++) {
        fc_mk_item *it = &t->items[i];
        fc_cuda_ctx *ctx = t->ctx[it->part];
        fc_mk_state *st = ctx->mk;
        if (fc_ctx_enter(ctx) != 0)
            return -1;
        switch (it->kind) {
        case FC_MK_ITEM_LAUNCH:
            err = fcw_cuLaunchKernel(it->fn, it->g[0], it->g[1], it->g[2], it->b[0], it->b[1],
                                     it->b[2], it->lshm, ctx->stream, it->argp, NULL);
            break;
        case FC_MK_ITEM_EVENT_RECORD:
            err = p_cuEventRecord(it->ev, ctx->stream);
            break;
        case FC_MK_ITEM_EVENT_WAIT:
            err = p_cuStreamWaitEvent(ctx->stream, it->ev, 0);
            break;
        case FC_MK_ITEM_COPY:
            err = p_cuMemcpyDtoDAsync(it->dst, it->src, it->n, ctx->stream);
            break;
        default: {
            CUdeviceptr tab = t->tab[it->part] + it->off;
            unsigned base = st->cfg.device_epoch ? FC_MK_BASE_DEVICE : st->epoch;
            unsigned extra = (unsigned)st->cfg.extra_arrivals;
            long long budget =
                st->cfg.spin_clocks > 0 ? st->cfg.spin_clocks : FC_MK_DEFAULT_SPIN_CLOCKS;
            int n_ops = it->n_ops;
            void *args[] = { &tab, &n_ops, &it->rec0, &st->sync, &base, &extra, &budget };
            err = fcw_cuLaunchKernel(st->fn[fc_mk_bar_of(st)], (unsigned)grid[it->part], 1, 1,
                                     FC_MK_THREADS, 1, 1, t->shm[it->part], ctx->stream, args,
                                     NULL);
            if (err == CUDA_SUCCESS)
                st->epoch += (unsigned)it->n_bar;
            break;
        }
        }
        fc_ctx_leave();
    }
    /* each part's abort word to the host after its items (sticky until a check or poll
     * sees it, so one copy per launch covers every run before it) */
    for (int i = 0; i < t->n_parts && err == CUDA_SUCCESS; i++) {
        fc_mk_state *st = t->ctx[i]->mk;
        if (!t->part_ops[i] || !st->abort_host)
            continue;
        if (fc_ctx_enter(t->ctx[i]) != 0)
            return -1;
        err = p_cuMemcpyDtoHAsync((void *)st->abort_host, st->sync + 12, 4, t->ctx[i]->stream);
        fc_ctx_leave();
    }
    return err == CUDA_SUCCESS ? 0 : -1;
}

int fc_megak_check(fc_cuda_ctx *ctx)
{
    fc_mk_state *st = fc_cuda_ctx_available(ctx) ? ctx->mk : NULL;
    if (!st || !st->ok || fc_ctx_enter(ctx) != 0)
        return 0;
    int abort_word = 0;
    if (fcw_cuStreamSynchronize(ctx->stream) != CUDA_SUCCESS ||
        p_cuMemcpyDtoH(&abort_word, st->sync + 12, 4) != CUDA_SUCCESS)
        abort_word = -1;
    fc_ctx_leave();
    if (abort_word)
        st->need_reset = 1;
    if (st->abort_host)
        *st->abort_host = 0;
    return abort_word < 0 ? 1 : abort_word;
}

int fc_megak_poll(fc_cuda_ctx *ctx)
{
    fc_mk_state *st = fc_cuda_ctx_available(ctx) ? ctx->mk : NULL;
    if (!st || !st->ok || !st->abort_host)
        return 0;
    const int abort_word = *st->abort_host;
    if (abort_word) {
        st->need_reset = 1;
        *st->abort_host = 0;
    }
    return abort_word;
}
