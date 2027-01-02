/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_cuda_iq.c
 * @brief  Launches for the IngotQuant kernels (fc_cuda_iq.h). Included at the end of fc_cuda.c: it uses the context
 *         struct, fc_ctx_enter / fc_ctx_leave and the driver function table there.
 *
 * @status complete
 * @issues None
 * @todo   None
 */

#define FC_IQ_THREADS 256
#define FC_IQ_ROWS_PER_BLOCK (FC_IQ_THREADS / 32)

size_t fc_iq_sb_bytes(int sb, int bits)
{
    if (bits < 4 || bits > 8 || sb < 32 || sb > 256 || sb % 32)
        return 0;
    size_t q = bits == 8 ? (size_t)sb : (size_t)sb / 2 + (size_t)(bits - 4) * (size_t)sb / 8;
    return 2 + (size_t)(6 * (sb / 32) + 7) / 8 + q;
}

static void fc_iq_load_kernels(fc_cuda_ctx *ctx)
{
#ifdef FC_PTX_HAVE_MATVEC_IQ
    const char *names[15] = {
        "fc_matvec_iq4_a", "fc_matvec_iq4_u", "fc_matvec_iq5_a", "fc_matvec_iq5_u", "fc_matvec_iq6_a",
        "fc_matvec_iq6_u", "fc_matvec_iq7_a", "fc_matvec_iq7_u", "fc_matvec_iq8_a", "fc_matvec_iq8_u",
        "fc_iq_dequant4", "fc_iq_dequant5", "fc_iq_dequant6", "fc_iq_dequant7", "fc_iq_dequant8",
    };
    CUfunction *funcs[15];
    for (int n = 0; n < 5; n++) {
        funcs[2 * n] = &ctx->kern_iq_mv[n][0];
        funcs[2 * n + 1] = &ctx->kern_iq_mv[n][1];
        funcs[10 + n] = &ctx->kern_iq_dq[n];
    }
    if (fc_load_ptx_module(FC_PTX_MATVEC_IQ, &ctx->mod_iq, names, funcs, 15) != 0) {
        fprintf(stderr, "[fc_cuda] matvec_iq PTX load failed (kernels unavailable)\n");
        for (int i = 0; i < 15; i++)
            *funcs[i] = NULL;
    }
#else
    (void)ctx;
#endif
}

int fc_iq_available_ctx(fc_cuda_ctx *ctx)
{
    if (!fc_cuda_ctx_available(ctx))
        return 0;
    for (int n = 0; n < 5; n++)
        if (!ctx->kern_iq_mv[n][0] || !ctx->kern_iq_mv[n][1] || !ctx->kern_iq_dq[n])
            return 0;
    return 1;
}

/* The shape checks both launches share. */
static int fc_iq_shape_ok(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *table, int rows, int cols, int sb, int bits,
                          int row_stride)
{
    size_t sbb = fc_iq_sb_bytes(sb, bits);
    return fc_cuda_ctx_available(ctx) && sbb && w && table && rows > 0 && cols > 0 && cols % sb == 0 &&
           (size_t)row_stride >= (size_t)(cols / sb) * sbb &&
           w->size >= (size_t)(rows - 1) * (size_t)row_stride + (size_t)(cols / sb) * sbb &&
           table->size >= ((size_t)1 << bits) * sizeof(float);
}

static int fc_iq_launch(fc_cuda_ctx *ctx, CUfunction f, const char *what, void **args, unsigned blocks)
{
    if (!f || fc_ctx_enter(ctx) != 0)
        return -1;
    CUresult err = fcw_cuLaunchKernel(f, blocks, 1, 1, FC_IQ_THREADS, 1, 1, 0, ctx->stream, args, NULL);
    fc_ctx_leave();
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[fc_cuda] %s launch failed: %d\n", what, err);
        return -1;
    }
    return 0;
}

int fc_matvec_iq_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *table, float g, fc_buffer *x, fc_buffer *y, int rows,
                     int cols, int sb, int bits, int row_stride)
{
    if (!fc_iq_shape_ok(ctx, w, table, rows, cols, sb, bits, row_stride) || !x || !y || (x->dptr & 15) ||
        x->size < (size_t)cols * sizeof(float) || y->size < (size_t)rows * sizeof(float))
        return -1;
    int aligned = sb == 256 && (w->dptr & 3) == 0 && row_stride % 4 == 0;
    void *args[] = { &w->dptr, &table->dptr, &g, &x->dptr, &y->dptr, &rows, &cols, &sb, &row_stride };
    unsigned blocks = (unsigned)((rows + FC_IQ_ROWS_PER_BLOCK - 1) / FC_IQ_ROWS_PER_BLOCK);
    return fc_iq_launch(ctx, ctx->kern_iq_mv[bits - 4][aligned ? 0 : 1], "matvec_iq", args, blocks);
}

int fc_iq_dequant_ctx(fc_cuda_ctx *ctx, fc_buffer *w, fc_buffer *table, float g, fc_buffer *out, int rows, int cols,
                      int sb, int bits, int row_stride)
{
    if (!fc_iq_shape_ok(ctx, w, table, rows, cols, sb, bits, row_stride) || !out ||
        out->size < (size_t)rows * (size_t)cols * sizeof(float))
        return -1;
    void *args[] = { &w->dptr, &table->dptr, &g, &out->dptr, &rows, &cols, &sb, &row_stride };
    size_t threads = (size_t)rows * (size_t)(cols / 32);
    unsigned blocks = (unsigned)((threads + FC_IQ_THREADS - 1) / FC_IQ_THREADS);
    return fc_iq_launch(ctx, ctx->kern_iq_dq[bits - 4], "iq_dequant", args, blocks);
}
