/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_megak.c
 * @brief  Decode megakernel host side (API in fc_megak.h): record mode, op tables, launch,
 *         abort check.
 * @status None
 * @issues Compiled as part of fc_cuda.c (included at its end): it uses fc_cuda.c's driver
 *         table, context struct and launch wrappers, and needs no build change in users.
 * @todo   None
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

static const char *const fc_mk_entry_names[FC_MK_BAR_VARIANTS] = { "fc_megak_run_counter",
                                                                  "fc_megak_run_flags" };

/* Per body: argument sizes in kernel-signature order (0 ends), and whether the body has
 * __syncthreads (then it must be launched with FC_MK_THREADS threads, one-dimensional). */
static const struct {
    signed char size[16];
    int sync;
} fc_mk_bodies[FC_MK_BODY_COUNT] = {
    [FC_MK_BODY_ADD] = { { 8, 8, 8, 4 }, 0 },
    [FC_MK_BODY_MATVEC_Q80] = { { 8, 8, 8, 4, 4, 4 }, 1 },
};

struct fc_mk_rec {
    fc_cuda_ctx *ctx;
    const char *failed;   /* first reason the recording cannot be replayed; NULL = fine */
    unsigned char *tab;   /* records: fc_mk_op header + packed arguments each */
    size_t n_tab, cap_tab, last;   /* last: offset of the last record */
    int n_ops;
    unsigned max_shm;
};

struct fc_mk_state {
    int tried, ok;
    CUmodule mod;
    CUfunction fn[FC_MK_BAR_VARIANTS];
    CUdeviceptr sync;      /* fc_mk_sync */
    unsigned epoch;        /* the last barrier epoch any launch was given */
    int need_reset;        /* an abort left arrive / abort set */
    int sms;
    int refused_logged;
    fc_megak_cfg cfg;
    struct fc_mk_rec rec;
};

struct fc_megak_tab {
    fc_cuda_ctx *ctx;
    CUdeviceptr tab;
    int n_ops, n_bar;
    unsigned rec0;   /* bytes of the first record */
    unsigned shm;
    size_t bytes;
};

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

static int fc_mk_body_of(const fc_cuda_ctx *ctx, CUfunction f)
{
    if (!f)
        return 0;
    if (f == ctx->kern_add)
        return FC_MK_BODY_ADD;
    if (f == ctx->kern_matvec_q80)
        return FC_MK_BODY_MATVEC_Q80;
    return 0;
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

static CUresult fc_mk_rec_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shm,
                                 CUstream st, void **args, void **extra)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    if (r->failed)
        return CUDA_SUCCESS;   /* already unrecordable: the caller re-issues everything */
    if (st != r->ctx->stream)
        return fc_mk_rec_refuse("launch on another stream");
    if (extra || !args)
        return fc_mk_rec_refuse("launch with extra parameters");
    const int body = fc_mk_body_of(r->ctx, f);
    if (!body)
        return fc_mk_rec_refuse("kernel without a megakernel body");
    if (by != 1 || bz != 1 || bx > FC_MK_THREADS || !gx || !gy || !gz)
        return fc_mk_rec_refuse("block shape the megakernel cannot run");
    if (fc_mk_bodies[body].sync && bx != FC_MK_THREADS)
        return fc_mk_rec_refuse("synchronising body at another block size");
    if (body == FC_MK_BODY_MATVEC_Q80 && (gy != 1 || gz != 1))
        return fc_mk_rec_refuse("matvec_q80 grid with columns");

    size_t end = sizeof(fc_mk_op);
    for (int i = 0; fc_mk_bodies[body].size[i]; i++) {
        size_t sz = (size_t)fc_mk_bodies[body].size[i];
        end = ((end + sz - 1) & ~(sz - 1)) + sz;
    }
    end = (end + 15) & ~(size_t)15;
    if (end > FC_MK_REC_MAX)
        return fc_mk_rec_refuse("arguments larger than a record");
    if (fc_mk_grow((void **)&r->tab, &r->cap_tab, r->n_tab + end, 1) != 0)
        return fc_mk_rec_refuse("out of host memory");
    unsigned char *rec = r->tab + r->n_tab;
    memset(rec, 0, end);
    size_t at = sizeof(fc_mk_op);
    for (int i = 0; fc_mk_bodies[body].size[i]; i++) {
        size_t sz = (size_t)fc_mk_bodies[body].size[i];
        at = (at + sz - 1) & ~(sz - 1);
        memcpy(rec + at, args[i], sz);
        at += sz;
    }
    fc_mk_op op;
    op.body = (unsigned)body;
    op.flags = r->ctx->mk->cfg.drop_barriers ? 0u : FC_MK_OP_BARRIER;
    op.gx = gx;
    op.gy = gy;
    op.gz = gz;
    op.bd = bx;
    op.shm = shm;
    op.size = (unsigned)end;
    memcpy(rec, &op, sizeof(op));
    r->last = r->n_tab;
    r->n_tab += end;
    r->n_ops++;
    if (shm > r->max_shm)
        r->max_shm = shm;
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
    fc_ctx_leave();
    if (!ok)
        fprintf(stderr, "[fc_megak] megakernel unavailable on device %d\n", ctx->device_id);
    st->ok = ok;
    return ok ? st : NULL;
}

static void fc_mk_state_free(fc_cuda_ctx *ctx)
{
    fc_mk_state *st = ctx->mk;
    if (!st)
        return;
    if (st->sync && p_cuMemFree)
        p_cuMemFree(st->sync);
    if (st->mod && p_cuModuleUnload)
        p_cuModuleUnload(st->mod);
    free(st->rec.tab);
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

/* ---------------------------------------------------------------------------------------
 * Recording
 * ------------------------------------------------------------------------------------- */

int fc_megak_record_begin(fc_cuda_ctx *ctx)
{
    fc_mk_state *st = fc_cuda_ctx_available(ctx) ? fc_mk_state_get(ctx) : NULL;
    if (!st || fc_mk_rec_cur)
        return -1;
    struct fc_mk_rec *r = &st->rec;
    r->ctx = ctx;
    r->failed = NULL;
    r->n_ops = 0;
    r->n_tab = 0;
    r->max_shm = 0;
    fc_mk_rec_cur = r;
    return 0;
}

fc_megak_tab *fc_megak_record_end(fc_cuda_ctx *ctx)
{
    struct fc_mk_rec *r = fc_mk_rec_cur;
    if (!r || r->ctx != ctx)
        return NULL;
    fc_mk_rec_cur = NULL;
    if (r->failed || r->n_ops == 0) {
        if (r->failed && getenv("FC_MEGAK_VERBOSE"))
            fprintf(stderr, "[fc_megak] recording not replayable: %s\n", r->failed);
        return NULL;
    }
    /* the launch's end orders the last op */
    fc_mk_op last;
    memcpy(&last, r->tab + r->last, sizeof(last));
    last.flags &= ~FC_MK_OP_BARRIER;
    memcpy(r->tab + r->last, &last, sizeof(last));
    int n_bar = 0;
    for (size_t off = 0; off < r->n_tab;) {
        fc_mk_op op;
        memcpy(&op, r->tab + off, sizeof(op));
        n_bar += (op.flags & FC_MK_OP_BARRIER) != 0;
        off += op.size;
    }
    /* padded by one record: the megakernel prefetches FC_MK_REC_MAX bytes past every record */
    if (fc_mk_grow((void **)&r->tab, &r->cap_tab, r->n_tab + FC_MK_REC_MAX, 1) != 0)
        return NULL;
    memset(r->tab + r->n_tab, 0, FC_MK_REC_MAX);
    const size_t bytes = r->n_tab + FC_MK_REC_MAX;
    fc_megak_tab *t = (fc_megak_tab *)calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    if (fc_ctx_enter(ctx) != 0) {
        free(t);
        return NULL;
    }
    int ok = p_cuMemAlloc(&t->tab, bytes) == CUDA_SUCCESS &&
             p_cuMemcpyHtoD(t->tab, r->tab, bytes) == CUDA_SUCCESS;
    fc_ctx_leave();
    fc_mk_op first;
    memcpy(&first, r->tab, sizeof(first));
    t->ctx = ctx;
    t->n_ops = r->n_ops;
    t->n_bar = n_bar;
    t->rec0 = first.size;
    t->shm = r->max_shm;
    t->bytes = bytes;
    if (!ok) {
        fc_megak_tab_free(t);
        return NULL;
    }
    return t;
}

void fc_megak_tab_free(fc_megak_tab *t)
{
    if (!t)
        return;
    if (t->tab && fc_ctx_enter(t->ctx) == 0) {
        p_cuMemFree(t->tab);
        fc_ctx_leave();
    }
    free(t);
}

int fc_megak_tab_ops(const fc_megak_tab *t) { return t ? t->n_ops : 0; }
int fc_megak_tab_barriers(const fc_megak_tab *t) { return t ? t->n_bar : 0; }
size_t fc_megak_tab_bytes(const fc_megak_tab *t) { return t ? t->bytes : 0; }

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

int fc_megak_launch(fc_megak_tab *t)
{
    if (!t || fc_mk_rec_cur)
        return -1;
    fc_cuda_ctx *ctx = t->ctx;
    fc_mk_state *st = ctx->mk;
    const int bar = st->cfg.barrier == FC_MK_BAR_FLAGS ? FC_MK_BAR_FLAGS : FC_MK_BAR_COUNTER;
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    const int resident = fc_mk_blocks_per_sm(st, bar, t->shm) * st->sms;
    const int grid = st->cfg.grid > 0 ? st->cfg.grid : resident;
    if (grid < 1 || grid > resident || grid > FC_MK_MAX_GRID ||
        st->cfg.extra_arrivals < 0 || st->cfg.extra_arrivals > 8) {
        fc_ctx_leave();
        if (!st->refused_logged++)
            fprintf(stderr, "[fc_megak] launch refused: grid %d, %d resident\n", grid, resident);
        return -1;
    }
    if (st->need_reset) {
        /* arrive (offset 0) and abort (offset 12); gen / release / flags keep their epochs */
        const unsigned zero = 0;
        if (p_cuMemcpyHtoD(st->sync, &zero, 4) != CUDA_SUCCESS ||
            p_cuMemcpyHtoD(st->sync + 12, &zero, 4) != CUDA_SUCCESS) {
            fc_ctx_leave();
            return -1;
        }
        st->need_reset = 0;
    }
    unsigned base = st->epoch;
    unsigned extra = (unsigned)st->cfg.extra_arrivals;
    long long budget = st->cfg.spin_clocks > 0 ? st->cfg.spin_clocks : FC_MK_DEFAULT_SPIN_CLOCKS;
    int n_ops = t->n_ops;
    void *args[] = { &t->tab, &n_ops, &t->rec0, &st->sync, &base, &extra, &budget };
    CUresult err = fcw_cuLaunchKernel(st->fn[bar], (unsigned)grid, 1, 1, FC_MK_THREADS, 1, 1,
                                      t->shm, ctx->stream, args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS)
        return -1;
    st->epoch = base + (unsigned)t->n_bar;
    return 0;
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
    return abort_word < 0 ? 1 : abort_word;
}
