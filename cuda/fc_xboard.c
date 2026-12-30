/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_xboard.c
 * @brief  Row gathers over dies on several boards (fc_xboard.h). Included at the end of fc_cuda.c: it uses the
 *         context struct, fc_ctx_enter / fc_ctx_leave and the driver function table there.
 *
 * @status complete
 * @issues None
 * @todo   None
 */

#define FC_XB_THREADS 512
#define FC_XB_FLAG_STRIDE 32         /* unsigned per host flag (xboard.cu) */
#define FC_XB_SYNC_BYTES 16          /* per site per rank: calls done, partner done, partner started */

/* The kernel's argument block (xboard.cu struct fc_xb_args; same order, same sizes). */
typedef struct {
    CUdeviceptr own, dst, peer_dst, hslot, hflag, sync, peer_sync;
    int me, n_rank, height, src_pitch16, dst_pitch16, part16;
    unsigned int read_mask;
    int w16[FC_XB_MAX_RANK], off16[FC_XB_MAX_RANK];
} fc_xb_kargs;

struct fc_xb_group {
    int n, n_site, boards;
    int board[FC_XB_MAX_RANK], partner[FC_XB_MAX_RANK];
    unsigned int read_mask[FC_XB_MAX_RANK];
    fc_cuda_ctx *ctx[FC_XB_MAX_RANK];
    fc_buffer *sync[FC_XB_MAX_RANK];  /* n_site x FC_XB_SYNC_BYTES each */
    size_t part16;                    /* slot capacity per rank, 16-byte units */
    size_t site_slot_bytes;           /* 2 x n x part bytes per site */
    unsigned char *host;              /* slots for every site, then flags for every site */
    CUdeviceptr host_dev[FC_XB_MAX_RANK];
};

static void fc_xb_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_XBOARD
    const char *names[] = { "fc_xb_gather" };
    CUfunction *funcs[] = { &ctx->kern_xb_gather };
    if (fc_load_ptx_module(FC_PTX_XBOARD, &ctx->mod_xboard, names, funcs, 1) != 0) {
        fprintf(stderr, "[fc_cuda] xboard PTX load failed (cross-board gathers unavailable)\n");
        ctx->kern_xb_gather = NULL;
    }
#else
    (void)ctx;
#endif
}

static size_t fc_xb_flags_bytes(const fc_xb_group *g)
{
    return (size_t)g->n_site * (size_t)g->n * FC_XB_FLAG_STRIDE * 4u;
}

/* A peer copy a -> b lands the bytes it should (inside a board it does; between boards it may not). */
static int fc_xb_link_moves_bytes(fc_cuda_ctx *a, fc_cuda_ctx *b)
{
    enum { N = 64 };
    uint32_t probe[N], back[N];
    for (int i = 0; i < N; i++) {
        probe[i] = 0x5A000000u + (uint32_t)i * 2654435761u;
        back[i] = 0;
    }
    fc_buffer *s = fc_buffer_from_ptr_ctx(a, probe, sizeof(probe));
    fc_buffer *d = fc_buffer_from_ptr_ctx(b, back, sizeof(back));
    int ok = s && d && fc_buffer_copy_peer(d, s, sizeof(probe)) == 0;
    if (ok) {
        fc_buffer_to_cpu_n(d, back, sizeof(back));
        ok = memcmp(probe, back, sizeof(probe)) == 0;
    }
    fc_buffer_free(s);
    fc_buffer_free(d);
    return ok;
}

void fc_xb_group_free(fc_xb_group *g)
{
    if (!g)
        return;
    for (int r = 0; r < g->n; r++)
        fc_buffer_free(g->sync[r]);
    if (g->host && p_cuMemFreeHost && fc_ctx_enter(g->ctx[0]) == 0) {
        p_cuMemFreeHost(g->host);
        fc_ctx_leave();
    }
    free(g);
}

int fc_xb_reset(fc_xb_group *g)
{
    if (!g)
        return -1;
    void *zero = calloc(1, (size_t)g->n_site * FC_XB_SYNC_BYTES);
    if (!zero)
        return -1;
    for (int r = 0; r < g->n; r++)
        fc_buffer_from_cpu_n(g->sync[r], zero, (size_t)g->n_site * FC_XB_SYNC_BYTES);
    free(zero);
    memset(g->host + (size_t)g->n_site * g->site_slot_bytes, 0, fc_xb_flags_bytes(g));
    return 0;
}

fc_xb_group *fc_xb_group_new(fc_cuda_ctx *const *ctx, int n_rank, int n_site, size_t part_bytes)
{
    if (!ctx || n_rank < 2 || n_rank > FC_XB_MAX_RANK || n_site < 1 || part_bytes == 0 || part_bytes % 16)
        return NULL;
    if (!p_cuMemHostAlloc || !p_cuMemFreeHost || !p_cuMemHostGetDevicePointer) {
        fprintf(stderr, "[fc_xboard] no mapped host memory in this driver\n");
        return NULL;
    }
    fc_xb_group *g = calloc(1, sizeof(*g));
    if (!g)
        return NULL;
    g->n = n_rank;
    g->n_site = n_site;
    g->part16 = part_bytes / 16;
    g->site_slot_bytes = 2u * (size_t)n_rank * part_bytes;
    for (int r = 0; r < n_rank; r++) {
        if (!fc_cuda_ctx_available(ctx[r]) || !ctx[r]->kern_xb_gather) {
            fprintf(stderr, "[fc_xboard] rank %d: no context or no fc_xb_gather kernel\n", r);
            fc_xb_group_free(g);
            return NULL;
        }
        g->ctx[r] = ctx[r];
        g->partner[r] = -1;
        g->board[r] = -1;
    }
    for (int r = 0; r < n_rank; r++) {   /* boards: first appearance order */
        for (int q = 0; q < r && g->board[r] < 0; q++)
            if (fc_cuda_devices_same_board(ctx[q]->device_id, ctx[r]->device_id) == 1) {
                if (g->partner[q] >= 0) {
                    fprintf(stderr, "[fc_xboard] more than two ranks on one board (rank %d)\n", r);
                    fc_xb_group_free(g);
                    return NULL;
                }
                g->board[r] = g->board[q];
                g->partner[r] = q;
                g->partner[q] = r;
            }
        if (g->board[r] < 0)
            g->board[r] = g->boards++;
    }
    for (int r = 0; r < n_rank; r++) {
        const int q = g->partner[r];
        if (q > r && (fc_cuda_enable_peer(ctx[r], ctx[q]) != 0 || !fc_xb_link_moves_bytes(ctx[r], ctx[q]) ||
                      !fc_xb_link_moves_bytes(ctx[q], ctx[r]))) {
            fprintf(stderr, "[fc_xboard] ranks %d and %d: the board's peer link does not move bytes\n", r, q);
            fc_xb_group_free(g);
            return NULL;
        }
    }
    /* Who reads whom from the host: each other board's ranks are split between this board's dies. */
    for (int r = 0; r < n_rank; r++) {
        const int q = g->partner[r], mine = q < 0 || r < q ? 0 : 1, members = q < 0 ? 1 : 2;
        int k = 0;
        for (int j = 0; j < n_rank; j++)
            if (g->board[j] != g->board[r] && k++ % members == mine)
                g->read_mask[r] |= 1u << j;
    }
    const size_t bytes = (size_t)n_site * g->site_slot_bytes + fc_xb_flags_bytes(g);
    if (fc_ctx_enter(ctx[0]) != 0) {
        fc_xb_group_free(g);
        return NULL;
    }
    void *h = NULL;
    CUresult err = p_cuMemHostAlloc(&h, bytes, FC_CU_MEMHOSTALLOC_PORTABLE | FC_CU_MEMHOSTALLOC_DEVICEMAP);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_xboard] cuMemHostAlloc(%zu, mapped) failed: %d\n", bytes, (int)err);
        fc_xb_group_free(g);
        return NULL;
    }
    g->host = h;
    memset(g->host, 0, bytes);
    for (int r = 0; r < n_rank; r++) {
        if (fc_ctx_enter(ctx[r]) != 0) {
            fc_xb_group_free(g);
            return NULL;
        }
        err = p_cuMemHostGetDevicePointer(&g->host_dev[r], g->host, 0);
        fc_ctx_leave();
        g->sync[r] = fc_buffer_alloc_ctx(ctx[r], (size_t)n_site * FC_XB_SYNC_BYTES);
        if (err != CUDA_SUCCESS || !g->sync[r]) {
            fprintf(stderr, "[fc_xboard] rank %d: no device view of the host arena (%d) or no counters\n", r,
                    (int)err);
            fc_xb_group_free(g);
            return NULL;
        }
    }
    if (fc_xb_reset(g) != 0) {
        fc_xb_group_free(g);
        return NULL;
    }
    return g;
}

int fc_xb_group_boards(const fc_xb_group *g)
{
    return g ? g->boards : 0;
}

int fc_xb_group_partner(const fc_xb_group *g, int rank)
{
    return g && rank >= 0 && rank < g->n ? g->partner[rank] : -1;
}

int fc_xb_gather_async(fc_xb_group *g, int rank, int site, fc_buffer *const *dst_of, fc_buffer *src,
                       size_t src_pitch, const size_t *width, const size_t *off, size_t dst_pitch, int height)
{
    if (!g || rank < 0 || rank >= g->n || site < 0 || site >= g->n_site || !dst_of || !src || !width || !off ||
        height < 1 || height > 65535 || (src_pitch | dst_pitch) % 16)
        return -1;
    fc_cuda_ctx *ctx = g->ctx[rank];
    const int q = g->partner[rank];
    fc_buffer *dst = dst_of[rank], *pdst = q >= 0 ? dst_of[q] : NULL;
    if (!fc_cuda_ctx_available(ctx) || !ctx->kern_xb_gather || !dst || dst->owner != ctx ||
        src->owner != ctx || (q >= 0 && (!pdst || pdst->owner != g->ctx[q])) ||
        ((dst->dptr | src->dptr | (pdst ? pdst->dptr : 0)) & 15))
        return -1;
    fc_xb_kargs a;
    memset(&a, 0, sizeof(a));
    for (int r = 0; r < g->n; r++) {
        if ((width[r] | off[r]) % 16 || off[r] + width[r] > dst_pitch ||
            width[r] * (size_t)height > g->part16 * 16 ||
            off[r] + (size_t)(height - 1) * dst_pitch + width[r] > dst->size ||
            (pdst && off[r] + (size_t)(height - 1) * dst_pitch + width[r] > pdst->size))
            return -1;
        for (int s = 0; s < r; s++)
            if (width[r] && width[s] && off[r] < off[s] + width[s] && off[s] < off[r] + width[r])
                return -1;   /* overlapping runs */
        a.w16[r] = (int)(width[r] / 16);
        a.off16[r] = (int)(off[r] / 16);
    }
    if (width[rank] > src_pitch || (size_t)(height - 1) * src_pitch + width[rank] > src->size)
        return -1;
    a.own = src->dptr;
    a.dst = dst->dptr;
    a.peer_dst = pdst ? pdst->dptr : 0;
    if (g->boards > 1) {
        a.hslot = g->host_dev[rank] + (CUdeviceptr)((size_t)site * g->site_slot_bytes);
        a.hflag = g->host_dev[rank] + (CUdeviceptr)((size_t)g->n_site * g->site_slot_bytes +
                                                    (size_t)site * g->n * FC_XB_FLAG_STRIDE * 4u);
    }
    a.sync = g->sync[rank]->dptr + (CUdeviceptr)((size_t)site * FC_XB_SYNC_BYTES);
    a.peer_sync = q >= 0 ? g->sync[q]->dptr + (CUdeviceptr)((size_t)site * FC_XB_SYNC_BYTES) : 0;
    a.me = rank;
    a.n_rank = g->n;
    a.height = height;
    a.src_pitch16 = (int)(src_pitch / 16);
    a.dst_pitch16 = (int)(dst_pitch / 16);
    a.part16 = (int)g->part16;
    a.read_mask = g->read_mask[rank];
    if (fc_ctx_enter(ctx) != 0)
        return -1;
    void *args[] = { &a };
    CUresult err = fcw_cuLaunchKernel(ctx->kern_xb_gather, 1, 1, 1, FC_XB_THREADS, 1, 1, 0, ctx->stream, args,
                                      NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_xboard] gather launch failed: %d\n", (int)err);
        return -1;
    }
    return 0;
}
