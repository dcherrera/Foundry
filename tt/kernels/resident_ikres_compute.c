/* SPDX-License-Identifier: AGPL-3.0-or-later */
/**
 * @file resident_ikres_compute.c
 * @brief Compute third of the Inkling residual-stream program (`ikres`, resident_ikres_protocol.h).
 * @status New 2026-12-24 (Inkling p150: the residual stream on the card).
 * @issues None
 * @todo None
 *
 * CONV / ADD, per dense tile: every operand into Dst (bf16 -> fp32 exactly; a three-piece value summed back to its fp32
 * exactly), the CPU's steps one IEEE multiply or add each (ft_tensix_sfpu_ikres.h), the result split into its three
 * pieces: the host's fp32 bit for bit.
 * MIX: the rows' dense h / m pieces in CB_STAGE (the reader's), the queries' dense three pieces in CB_Q, C one tile:
 *   1. G_r = x_r . x_r and D_jr = q_j . x_r as SFPU fp32 dot products: per dense tile, x = h + m (exact), G's lanes
 *   += x x, D's += q_p x for the query's pieces h, m, l (each product exact); each tile of partial sums reduced in the
 *   tile (ft_tensix_math_ikr_reduce_place's fixed order) and placed at (r, r) / (j, r) by ROW . ROW^T; both split
 *   2. inv = rsqrt(ONES . diag / E + eps_mix): column r of every row holds row r's (the diagonal broadcast down)
 *   3. S = D inv / sqrt(E) + MASK_nr, hi / lo        4. m = rowmax(S hi) (column 0)
 *   5. P = exp((S hi - m) + S lo), hi / lo
 *   6. L = sum_r P . ROW_r (hi then lo, summed in Dst), C = P inv / L, hi / lo; Y_r = C . ROW_r (hi, lo) for every r
 *   7. per output j, dense tile d: O = sum_r F_jr (x_r h + x_r m) on the SFPU in fp32, F_jr = COL_j . Y_r (c_jr in
 *   every element); without the norm out = bf16(O); with it, O at hi / lo, then 8. Z = sum_d O_d^2 (SFPU, per
 *   element), 9. inv_j = rsqrt(ONES . (Z . ONES) / E + eps_norm), 10. out_d = bf16((O_d inv) gamma_d).
 *   Every FPU matmul but step 9's has one nonzero term in each 16-term inner sum (ROW / COL / ONES . diag), so it is
 *   exact: the FPU's multi-term sums keep about 11-13 bits (the step model's ranking); the sums of many terms are SFPU
 *   fp32 adds. Step 9's ONES sums are of positive terms (Z >= 0). The mask red mixes in every pool row (r < 8).
 *   MIX + kIrFlagMix32 (resident_ikres_protocol.h): every value at its three pieces (h + m + l) where the steps above
 *   carry hi / lo, each matmul's pieces into their own Dst tiles and summed on the SFPU (exact); D's dot is q's pieces
 *   each times the fp32 row value; L the SFPU sum of the p_r; steps 8-9 are G's dot of O and a two-stage broadcast.
 *   Each MIX value is a block of 3 pages in its CB in both forms (hi / lo: the third pushed unpacked, never read).
 *   MIX + kIrFlagPool: each output's three pieces pushed (the reader writes h to the strip, all three to the pool).
 *   CTL (build 19): compute_mix without steps 1-6, step 7's O the loop controller's gates, then MIX32's norm.
 *   Dst: four fp32 tiles a section (half sync, 32-bit accumulation), never more.
 *
 *   Compiled three times (FT_TRISC_UNPACK / MATH / PACK); every hardware statement sits in one FT_TENSIX_<thread>(...)
 *   wrapper. Control flow, waits and the queue protocol run on all.
 *
 * Compile-time args: 0 cb_const 1 cb_x 2 cb_h 3 cb_w 4 cb_cur 5 cb_a 6 cb_q 7 cb_g 8 cb_out 9 wait_mode 10 cb_t0
 *   (value A) 11 unused 12 cb_t2 (value B) 13 unused 14 cb_inv 15 cb_c 16 unused 17 cb_max 18 cb_o (O a dense tile
 *   at a time) 19 cb_y (Y_r, every r) 20 cb_stage (the rows' dense pieces).
 *
 * Build:
 *   CTARGS=0,1,2,3,4,5,6,7,16,1,8,9,10,11,12,14,17,18,19,20,15 CB_TABLE=kernels/cb_tables/ikres_float16b.cbtable \
 *       bash foundry/tt/build_tensix_kernel.sh foundry/tt/kernels/resident_ikres_compute.c out/ttk_ikres
 */
#include <stdbool.h>
#include <stdint.h>

#include "ft_tensix_cb_formats.h"
#include "ft_tensix_compute.h"
#include "ft_tensix_compute_broadcast.h"
#include "ft_tensix_compute_cb.h"
#include "ft_tensix_compute_matmul.h"
#include "ft_tensix_compute_reduce.h"
#include "ft_tensix_kernel_args.h"
#ifdef FT_TRISC_MATH
#include "ft_tensix_compute_math.h"
#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_math_eltwise_sfpu.h"
#include "ft_tensix_sfpu_ikattn.h"
#include "ft_tensix_sfpu_ikres.h"
#endif
#ifdef FT_TRISC_UNPACK
#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_compute_unpack.h"
#endif
#ifdef FT_TRISC_PACK
#include "ft_tensix_compute_pack.h"
#endif

#include "resident_queue_protocol.h"
#include "resident_ikres_protocol.h"

FTQ_STATIC_ASSERT(FT_CB_ANY_32BIT_UNPACK == 0, "ikres has only the unpack-then-datacopy path");

#define cb_const ft_tensix_compile_time_arg(0)
#define cb_x ft_tensix_compile_time_arg(1)
#define cb_h ft_tensix_compile_time_arg(2)
#define cb_w ft_tensix_compile_time_arg(3)
#define cb_cur ft_tensix_compile_time_arg(4)
#define cb_a ft_tensix_compile_time_arg(5)
#define cb_q ft_tensix_compile_time_arg(6)
#define cb_g ft_tensix_compile_time_arg(7)
#define cb_out ft_tensix_compile_time_arg(8)
#define wait_mode ft_tensix_compile_time_arg(9)
#define cb_t0 ft_tensix_compile_time_arg(10)
#define cb_t2 ft_tensix_compile_time_arg(12)
#define cb_inv ft_tensix_compile_time_arg(14)
#define cb_c ft_tensix_compile_time_arg(15)
#define cb_max ft_tensix_compile_time_arg(17)
#define cb_o ft_tensix_compile_time_arg(18)
#define cb_y ft_tensix_compile_time_arg(19)
#define cb_stage ft_tensix_compile_time_arg(20)

/* Progress in the status slot's state word while a descriptor runs (a stuck core says where). */
#define IKR_MARK(ctx, n) ftq_status_set((ctx), 0x5101B000u + (n))

/* CB_CONST's pages as resident_ikres_reader.c pushes them (resident_ikres_protocol.h kIrCb*). */
#define kStreamZero kIrCbZero
#define kStreamConvScale kIrCbScalar(kIrScalarConv)
#define kMixOnes kIrCbOnes
#define kMixZero kIrCbZero
#define kMixIdent kIrCbIdent
#define kMixMask kIrCbMask
#define kMixInvE kIrCbScalar(kIrScalarInvE)
#define kMixScale kIrCbScalar(kIrScalarScale)
#define kMixEpsMix kIrCbScalar(kIrScalarEpsMix)
#define kMixEpsNorm kIrCbScalar(kIrScalarEpsNorm)
#define kMixRow(r) (kIrCbRows + (r))
#define kMixCol(j) (kIrCbCols + (j))

#ifdef FT_TRISC_MATH
#define MATMUL_HIGH_FIDELITY (FT_CB_MATH_FIDELITY != 0)
#define MATMUL_INNER_LOOPS (MATMUL_HIGH_FIDELITY ? (uint32_t)FT_CB_MATH_FIDELITY : 1u)
#define MATMUL_FIDELITY_INCREMENT (MATMUL_HIGH_FIDELITY ? 1u : 0u)
#endif

/* ===== Waits and the unit verbs (resident_ikattn_compute.c's) =========================== */

static __attribute__((noinline)) bool wait_front(ftq_context *ctx, uint32_t cb, uint32_t pages)
{
    return ftq_cb_wait_front_stoppable(ctx, (int32_t)cb, (int32_t)pages, wait_mode);
}

static __attribute__((noinline)) bool reserve_back(ftq_context *ctx, uint32_t cb, uint32_t pages)
{
    return ftq_cb_reserve_back_stoppable(ctx, (int32_t)cb, (int32_t)pages, wait_mode);
}

static __attribute__((noinline)) void pop(uint32_t cb, uint32_t pages)
{
    (void)cb;
    (void)pages;
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb, pages));
}

/** Matmul init; in0 feeds SrcB and in1 feeds SrcA (every CB here has one geometry and format). */
static __attribute__((noinline)) void matmul_init(uint32_t in0, uint32_t in1, uint32_t transpose)
{
    (void)in0;
    (void)in1;
    (void)transpose;
    FT_TENSIX_MATH(ft_tensix_math_matmul_init(transpose, MATMUL_FIDELITY_INCREMENT, MATMUL_INNER_LOOPS,
                                              MATMUL_HIGH_FIDELITY));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul_init(
        transpose,
        (uint32_t)ft_cb_unpack_tile_num_faces[in1] * ft_cb_unpack_tile_face_rows[in1] * FT_TENSIX_FACE_C_DIM - 1u,
        (uint32_t)ft_cb_unpack_tile_num_faces[in0] * ft_cb_unpack_tile_face_rows[in0] * FT_TENSIX_FACE_C_DIM - 1u,
        1u /* kt_dim */));
}

/** Accumulate in0[i0] . in1[i1] into Dst tile `dst`. */
static __attribute__((noinline)) void mm(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst)
{
    (void)in0;
    (void)in1;
    (void)i0;
    (void)i1;
    (void)dst;
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul(in0, in1, i0, i1, 1 /* ct_dim */));
    FT_TENSIX_MATH(ft_tensix_math_matmul(dst));
}

static __attribute__((noinline)) void copy_init(uint32_t cb)
{
    (void)cb;
    FT_TENSIX_UNPACK(ft_tensix_unpack_a_init(ft_cb_unpack_tile_face_rows[cb],
                                             (uint32_t)ft_cb_unpack_num_face_rows[cb] * ft_cb_unpack_num_face_cols[cb]));
    FT_TENSIX_MATH(ft_tensix_math_datacopy_init((uint32_t)ft_cb_unpack_num_face_rows[cb] *
                                                ft_cb_unpack_num_face_cols[cb]));
}

/** Tile `index` of the front of `cb` into Dst tile `dst` (after copy_init). */
static __attribute__((noinline)) void cp(uint32_t cb, uint32_t index, uint32_t dst)
{
    (void)cb;
    (void)index;
    (void)dst;
    FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb, index));
    FT_TENSIX_MATH(ft_tensix_math_datacopy(dst));
}

#ifdef FT_TRISC_MATH
/* noinline: the SFPU's init once in the MATH image, however many call sites (its text slab is 12 KB) */
static __attribute__((noinline)) void sfpu_init(void)
{
    ft_tensix_math_ikx_init();
}
#define SFPU(op)                                                                                     \
    do {                                                                                             \
        sfpu_init();                                                                                 \
        op;                                                                                          \
    } while (0)
#else
#define SFPU(op)                                                                                     \
    do {                                                                                             \
    } while (0)
#endif

/** Three tiles of `cb` (a three-piece value or constant: `first`, `first + stride`, `first + 2 stride`) into Dst 1-3,
 *  summed into Dst 1. */
static void load3(uint32_t cb, uint32_t first, uint32_t stride)
{
    copy_init(cb);
    cp(cb, first, 1);
    cp(cb, first + stride, 2);
    cp(cb, first + 2u * stride, 3);
    SFPU(ft_tensix_math_ikr_sum3());
}

/** A hi / lo pair (tiles `first`, `first + stride` of `cb`, or of cb and cb2) into Dst 1-2, summed into Dst 1. */
static void load2(uint32_t cb, uint32_t first, uint32_t cb2, uint32_t second)
{
    copy_init(cb);
    cp(cb, first, 1);
    cp(cb2, second, 2);
    SFPU(ft_tensix_math_ikr_sum2());
}


static void begin(void)
{
    FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
}

/** Dst tiles 0 .. n - 1 to the backs of cbs[0 .. n - 1] (distinct CBs, one page each). */
static void commit(ftq_context *ctx, const uint32_t *cbs, uint32_t n)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    for (uint32_t i = 0; i < n; i++)
        (void)reserve_back(ctx, cbs[i], 1);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    for (uint32_t i = 0; i < n; i++) {
        (void)i;
        FT_TENSIX_PACK(ft_tensix_pack_tile(i, cbs[i]));
        FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cbs[i], 1));
    }
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
}

static void commit1(ftq_context *ctx, uint32_t cb)
{
    const uint32_t cbs[1] = {cb};

    commit(ctx, cbs, 1);
}

/** Dst tiles 0 .. n - 1 to the back of `cb`, in order (a three-piece value, a hi / lo pair). */
static void commit_same(ftq_context *ctx, uint32_t cb, uint32_t n)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    (void)reserve_back(ctx, cb, n);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    for (uint32_t i = 0; i < n; i++) {
        (void)i;
        FT_TENSIX_PACK(ft_tensix_pack_tile(i, cb));
        FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb, 1));
    }
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
}

/* One-line head and column-0 braces so check_tensix_reduce_exit_state.py sees the wrapper. */
static void mix_reduce_uninit(void)
{
    FT_TENSIX_MATH(ft_tensix_math_reduce_uninit());
    FT_TENSIX_PACK(ft_tensix_pack_reduce_mask_clear());
}

/* ===== CONV / ADD ======================================================================= */

static bool compute_stream(ftq_context *ctx, const fir_shape *s)
{
    const uint32_t dt = s->dense_tiles, vt = kIrVectorTiles(dt);
    const bool conv = s->mode == kIrModeConv, cur = !conv || (s->flags & kIrFlagResidual);

    IKR_MARK(ctx, 1);
    (void)wait_front(ctx, cb_const, kIrConstPushed);
    IKR_MARK(ctx, 2);
    if (conv) {
        (void)wait_front(ctx, cb_h, 3u * dt);
        (void)wait_front(ctx, cb_x, dt);
        (void)wait_front(ctx, cb_w, 12u * dt);
    } else {
        (void)wait_front(ctx, cb_h, vt);
    }
    IKR_MARK(ctx, 3);
    if (cur)
        (void)wait_front(ctx, cb_cur, vt);
    for (uint32_t d = 0; d < dt; d++) {
        IKR_MARK(ctx, 0x10u + d);
        begin();
        copy_init(cb_const);
        cp(cb_const, kStreamZero, 0);
        if (conv) {
            for (uint32_t k = 0; k < 4u; k++) {
                if (k == 3u && (s->red & kIrRedNoTap3))
                    break;
                load3(cb_w, 3u * k * dt + d, dt);
                copy_init(k < 3u ? cb_h : cb_x);
                cp(k < 3u ? cb_h : cb_x, k < 3u ? k * dt + d : d, 2);
                SFPU(ft_tensix_math_ikr_mac());
            }
            copy_init(cb_x);
            cp(cb_x, d, 1);
            SFPU(ft_tensix_math_ikr_add());
            load3(cb_const, kStreamConvScale, 1u);
            SFPU(ft_tensix_math_ikr_mul());
        }
        if (cur) {
            load3(cb_cur, d, dt);
            SFPU(ft_tensix_math_ikr_add());
        }
        if (!conv) {
            load3(cb_h, d, dt);
            SFPU(ft_tensix_math_ikr_add());
        }
        SFPU(ft_tensix_math_ikr_split3());
        IKR_MARK(ctx, 0x20u + d);
        commit_same(ctx, cb_out, 3);
    }
    if (!s->const_resident) /* kIrTilesConstResident: pushed once a residency, never popped */
        pop(cb_const, kIrConstPushed);
    pop(cb_h, 3u * dt);
    if (conv) {
        pop(cb_x, dt);
        pop(cb_w, 12u * dt);
    }
    if (cur)
        pop(cb_cur, vt);
    return !ctx->aborting;
}

/* ===== MIX ============================================================================== */

/* Row r's piece p, dense tile d in CB_STAGE (the reader's layout: (3 r + p) dt + d). */
#define STAGE(r, p, d, dt) ((3u * (r) + (p)) * (dt) + (d))

/** Dst 0 += the total of Dst 1's partial sums at element (a, b) (ft_tensix_math_ikr_reduce_place): Dst 3 = ROW_a .
 *  ROW_b^T, 32 there and 0 elsewhere (each output one nonzero term: exact). */
static void place(uint32_t a, uint32_t b)
{
    copy_init(cb_const);
    cp(cb_const, kMixZero, 3);
    matmul_init(cb_const, cb_const, 1u /* in1 transposed */);
    mm(cb_const, cb_const, kMixRow(a), kMixRow(b), 3);
    SFPU(ft_tensix_math_ikr_reduce_place());
}

/** Dst 2 = row r's value at dense tile d: h + m, or (f32) h + m + l (each add exact); Dst 3 scratch. */
static void row_value(uint32_t r, uint32_t d, uint32_t dt, bool f32)
{
    copy_init(cb_stage);
    cp(cb_stage, STAGE(r, 0u, d, dt), 2);
    cp(cb_stage, STAGE(r, 1u, d, dt), 3);
    SFPU(ft_tensix_math_ikr_x23());
    if (f32) {
        cp(cb_stage, STAGE(r, 2u, d, dt), 3);
        SFPU(ft_tensix_math_ikr_x23());
    }
}

/** Dst 0 split: hi / lo into Dst 0 / 1, or (f32) its three pieces into Dst 0 / 1 / 2. */
static void split_value(bool f32)
{
    if (f32)
        SFPU(ft_tensix_math_ikx_split3());
    else
        SFPU(ft_tensix_math_ikx_split());
}

/** Dst 0 .. n - 1 to the back of `cb` as one 3-page block (n == 2: the third page pushed unpacked, never read). */
static void commit3(ftq_context *ctx, uint32_t cb, uint32_t n)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    (void)reserve_back(ctx, cb, 3);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    for (uint32_t i = 0; i < 3u; i++) {
        (void)i;
        (void)n;
        FT_TENSIX_PACK(if (i < n) ft_tensix_pack_tile(i, cb));
        FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb, 1));
    }
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
}

/** Dst 0 = the value at the front of `cb` (pages 0, 1 [, 2]: hi + lo or h + m + l, exact). */
static void load_value0(uint32_t cb, bool f32)
{
    copy_init(cb);
    cp(cb, 0, 0);
    cp(cb, 1, 1);
    if (f32) {
        cp(cb, 2, 2);
        SFPU(ft_tensix_math_ikx_sum3());
    } else {
        SFPU(ft_tensix_math_ikr_add());
    }
}

/** Dst 1 = the inverse rms at cb_inv's front (Dst 2 / 3 scratch). */
static void load_inv(bool f32)
{
    if (f32)
        load3(cb_inv, 0, 1u);
    else
        load2(cb_inv, 0, cb_inv, 1);
}

/** Dst 0 = rsqrt(Dst 0 / E + the eps at CB_CONST page `eps`), split, to cb_inv. */
static void inverse_rms(ftq_context *ctx, uint32_t eps, bool f32)
{
    load3(cb_const, kMixInvE, 1u);
    SFPU(ft_tensix_math_ikr_mul());
    load3(cb_const, eps, 1u);
    SFPU(ft_tensix_math_ikr_add());
    SFPU(ft_tensix_math_ikr_rsqrt());
    split_value(f32);
    commit3(ctx, cb_inv, f32 ? 3u : 2u);
    (void)wait_front(ctx, cb_inv, 3);
}

/** Dst tiles first .. first + n - 1 zeroed (a matmul adds into its target). */
static void zero_tiles(uint32_t first, uint32_t n)
{
    copy_init(cb_const);
    for (uint32_t t = first; t < first + n; t++)
        cp(cb_const, kMixZero, t);
}

/** The norm's 1 / rms of one output (O at cb_o's front, 3 pages a dense tile) to cb_inv. */
static void norm_inverse(ftq_context *ctx, uint32_t dt, bool f32)
{
    (void)wait_front(ctx, cb_o, 3u * dt);
    begin();
    zero_tiles(0, f32 ? 2u : 1u);
    if (f32) {
        /* 8. O . O as G's dot (per element in fp32, then the SFPU reduce placed at (0, 0)) */
        for (uint32_t d = 0; d < dt; d++) {
            copy_init(cb_o);
            cp(cb_o, 3u * d, 2);
            cp(cb_o, 3u * d + 1u, 3);
            SFPU(ft_tensix_math_ikr_x23());
            cp(cb_o, 3u * d + 2u, 3);
            SFPU(ft_tensix_math_ikr_x23());
            SFPU(ft_tensix_math_ikr_gacc());
        }
        place(0, 0);
        SFPU(ft_tensix_math_ikx_split3());
        commit3(ctx, cb_t0, 3);
        /* 9. the total to every element, a piece a tile: T . ONES (row 0), then ONES . that (one nonzero term each) */
        (void)wait_front(ctx, cb_t0, 3);
        begin();
        zero_tiles(0, 3);
        matmul_init(cb_t0, cb_const, 0u);
        for (uint32_t p = 0; p < 3u; p++)
            mm(cb_t0, cb_const, p, kMixOnes, p);
        commit3(ctx, cb_t2, 3);
        pop(cb_t0, 3);
        (void)wait_front(ctx, cb_t2, 3);
        begin();
        zero_tiles(0, 3);
        matmul_init(cb_const, cb_t2, 0u);
        for (uint32_t p = 0; p < 3u; p++)
            mm(cb_const, cb_t2, kMixOnes, p, p);
        SFPU(ft_tensix_math_ikx_sum3());
        inverse_rms(ctx, kMixEpsNorm, true);
        pop(cb_t2, 3);
        return;
    }
    /* 8. Z = sum_d O_d^2, per element. */
    for (uint32_t d = 0; d < dt; d++) {
        copy_init(cb_o);
        cp(cb_o, 3u * d, 1);
        cp(cb_o, 3u * d + 1u, 2);
        SFPU(ft_tensix_math_ikr_sqacc());
    }
    SFPU(ft_tensix_math_ikx_split());
    commit3(ctx, cb_t0, 2);
    /* 9. the row sums (Z . ONES), then their column sum (ONES . R): Z's total in every element; inv_j. */
    (void)wait_front(ctx, cb_t0, 3);
    begin();
    matmul_init(cb_t0, cb_const, 0u);
    mm(cb_t0, cb_const, 0, kMixOnes, 0);
    mm(cb_t0, cb_const, 1, kMixOnes, 0);
    SFPU(ft_tensix_math_ikx_split());
    commit3(ctx, cb_t2, 2);
    pop(cb_t0, 3);
    (void)wait_front(ctx, cb_t2, 3);
    begin();
    matmul_init(cb_const, cb_t2, 0u);
    mm(cb_const, cb_t2, kMixOnes, 0, 0);
    mm(cb_const, cb_t2, kMixOnes, 1, 0);
    inverse_rms(ctx, kMixEpsNorm, false);
    pop(cb_t2, 3);
}

/** Dst 1 = the pool vector at `cb`'s front, dense tile d: h + m + l (three) or h + m (Dst 2 / 3 scratch). */
static void piece_value(uint32_t cb, uint32_t d, uint32_t dt, bool three)
{
    if (three)
        load3(cb, d, dt);
    else
        load2(cb, d, cb, d + dt);
}

/* CTL (resident_ikres_protocol.h §2) runs here too, so the norm's steps 8-10 are one copy in the MATH image (its text
 * slab is 12 KB): no steps 1-6; step 7's O is ctl = (x - tanh(forget) x) + tanh(gain) msg per dense tile (x at cb_cur,
 * msg at cb_h: pool vectors; forget at cb_x, gain at cb_w), then MIX32's norm. */
static bool compute_mix(ftq_context *ctx, const fir_shape *s)
{
    const uint32_t dt = s->dense_tiles, vt = kIrVectorTiles(dt);
    const bool ctl = s->mode == kIrModeCtl, three = (s->flags & kIrFlagMix32) != 0u;
    const bool norm = ctl || (s->flags & kIrFlagNorm) != 0u, f32 = ctl || three;
    const uint32_t n = f32 ? 3u : 2u, nq = ctl ? 1u : s->nq; /* pages a value; outputs */
    /* the mask red mixes every pool row in (CB_STAGE's rows past nr are stale) */
    const uint32_t nr = (s->red & kIrRedMask) ? (uint32_t)kIrMaxRows : s->nr;

    IKR_MARK(ctx, 0x40);
    (void)wait_front(ctx, cb_const, kIrConstPushed);
    if (ctl) {
        (void)wait_front(ctx, cb_cur, vt);
        (void)wait_front(ctx, cb_h, vt);
        (void)wait_front(ctx, cb_x, dt);
        (void)wait_front(ctx, cb_w, 12u * dt); /* gain in its first dt pages: CONV's block (one size a CB) */
        goto values;
    }
    (void)wait_front(ctx, cb_stage, 3u * dt * kIrMaxRows);
    (void)wait_front(ctx, cb_q, 3u * dt * kIrMaxQueries);
    IKR_MARK(ctx, 0x41);

    /* 1. G_r (at (r, r)) and D_jr (at (j, r)): SFPU fp32 dot products over the dense tiles, each reduced in the tile
     * and placed by ROW_j . ROW_r^T (32 at one element: one nonzero term a sum); both split. */
    begin();
    zero_tiles(0, 1);
    for (uint32_t r = 0; r < nr; r++) {
        zero_tiles(1, 1);
        for (uint32_t d = 0; d < dt; d++) {
            row_value(r, d, dt, f32);
            SFPU(ft_tensix_math_ikr_gacc());
        }
        place(r, r);
    }
    split_value(f32);
    commit3(ctx, cb_t0, n);
    begin();
    zero_tiles(0, 1);
    for (uint32_t j = 0; j < s->nq; j++)
        for (uint32_t r = 0; r < nr; r++) {
            zero_tiles(1, 1);
            for (uint32_t d = 0; d < dt; d++) {
                row_value(r, d, dt, f32);
                copy_init(cb_q);
                for (uint32_t p = 0; p < 3u; p++) {
                    cp(cb_q, (3u * j + p) * dt + d, 3);
                    SFPU(ft_tensix_math_ikr_dacc());
                }
            }
            place(j, r);
        }
    split_value(f32);
    commit3(ctx, cb_t2, n);
    pop(cb_q, 3u * dt * kIrMaxQueries);

    IKR_MARK(ctx, 0x42);
    /* 2. inv, the diagonal broadcast down every column (f32: a piece a tile, then summed exactly). */
    (void)wait_front(ctx, cb_t0, 3);
    begin();
    if (f32)
        zero_tiles(0, 3);
    matmul_init(cb_const, cb_t0, 0u);
    for (uint32_t p = 0; p < n; p++)
        mm(cb_const, cb_t0, kMixOnes, p, f32 ? p : 0u);
    if (f32)
        SFPU(ft_tensix_math_ikx_sum3());
    inverse_rms(ctx, kMixEpsMix, f32);
    pop(cb_t0, 3);

    /* 3. S = D inv / sqrt(E) + the mask. */
    (void)wait_front(ctx, cb_t2, 3);
    begin();
    load_value0(cb_t2, f32);
    load_inv(f32);
    SFPU(ft_tensix_math_ikr_mul());
    load3(cb_const, kMixScale, 1u);
    SFPU(ft_tensix_math_ikr_mul());
    copy_init(cb_const);
    cp(cb_const, kMixMask, 1);
    SFPU(ft_tensix_math_ikr_add());
    split_value(f32);
    commit3(ctx, cb_t0, n);
    pop(cb_t2, 3);

    IKR_MARK(ctx, 0x44);
    /* 4. m = rowmax(S hi), column 0. */
    (void)wait_front(ctx, cb_t0, 3);
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_reduce_row_max_init((uint32_t)ft_cb_unpack_tile_num_faces[cb_t0],
                                                             (uint32_t)ft_cb_unpack_tile_face_rows[cb_t0]));
    FT_TENSIX_MATH(ft_tensix_math_reduce_row_max_init(FT_CB_MATH_FIDELITY != 0 ? 1u : 0u, FT_CB_MATH_FIDELITY));
    FT_TENSIX_PACK(ft_tensix_pack_reduce_row_mask_config((uint32_t)ft_cb_pack_tile_face_rows[cb_max]));
    begin();
    FT_TENSIX_MATH(ft_tensix_math_reduce_row_max(0, (uint32_t)ft_cb_unpack_num_face_rows[cb_t0],
                                                 (uint32_t)ft_cb_unpack_num_face_cols[cb_t0]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_reduce_row_max(cb_t0, cb_const, 0, kMixOnes));
    mix_reduce_uninit();
    commit1(ctx, cb_max);
    (void)wait_front(ctx, cb_max, 1);

    /* 5. P = exp((S hi - m) + S lo) [f32: ((S h - m) + S m) + S l], split. */
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul_broadcast_col_init(FT_CB_MATH_FIDELITY,
                                                                        (uint32_t)ft_cb_unpack_tile_face_rows[cb_const]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_broadcast_col_init(ft_cb_unpack_tile_face_rows[cb_const],
                                                            ft_cb_unpack_num_face_rows[cb_const],
                                                            ft_cb_unpack_num_face_cols[cb_const]));
    begin();
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab(cb_const, cb_max, kMixOnes, 0));
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul_broadcast_col(
        0, FT_CB_MATH_FIDELITY, (uint32_t)ft_cb_unpack_num_face_rows[cb_const],
        (uint32_t)ft_cb_unpack_num_face_cols[cb_const], (uint32_t)ft_cb_unpack_tile_face_rows[cb_const]));
    copy_init(cb_t0);
    cp(cb_t0, 0, 1);
    cp(cb_t0, 1, 2);
    if (f32) {
        cp(cb_t0, 2, 3);
        SFPU(ft_tensix_math_ikx_exp3());
        SFPU(ft_tensix_math_ikx_split3());
    } else {
        SFPU(ft_tensix_math_ikx_exp_split());
    }
    commit3(ctx, cb_t2, n);
    pop(cb_t0, 3);
    pop(cb_max, 1);

    IKR_MARK(ctx, 0x46);
    /* 6. L = sum_r P . ROW_r (one nonzero term a sum; f32: each p_r summed exactly, then added on the SFPU in r's
     * order), C = P inv / L. */
    (void)wait_front(ctx, cb_t2, 3);
    begin();
    if (f32) {
        zero_tiles(0, 1);
        for (uint32_t r = 0; r < nr; r++) {
            zero_tiles(1, 3);
            matmul_init(cb_t2, cb_const, 0u);
            for (uint32_t p = 0; p < 3u; p++)
                mm(cb_t2, cb_const, p, kMixRow(r), 1u + p);
            SFPU(ft_tensix_math_ikx_sum3_1());
            SFPU(ft_tensix_math_ikx_add_1_to_0());
        }
        load3(cb_t2, 0, 1u);
        copy_init(cb_inv);
        cp(cb_inv, 0, 2);
        cp(cb_inv, 1, 3);
        SFPU(ft_tensix_math_ikr_sum_2_3());
        cp(cb_inv, 2, 3);
        SFPU(ft_tensix_math_ikr_sum_2_3());
        SFPU(ft_tensix_math_ikr_coef());
        SFPU(ft_tensix_math_ikx_split3());
    } else {
        matmul_init(cb_t2, cb_const, 0u);
        for (uint32_t r = 0; r < nr; r++) {
            mm(cb_t2, cb_const, 0, kMixRow(r), 0);
            mm(cb_t2, cb_const, 1, kMixRow(r), 0);
        }
        load2(cb_t2, 0, cb_t2, 1);
        copy_init(cb_inv);
        cp(cb_inv, 0, 2);
        cp(cb_inv, 1, 3);
        SFPU(ft_tensix_math_ikr_sum_2_3());
        SFPU(ft_tensix_math_ikr_coef_split());
    }
    commit3(ctx, cb_c, n);
    pop(cb_t2, 3);
    pop(cb_inv, 3);

    /* Y_r = C . ROW_r a piece a tile (column r of C in every column), every r: one block of the CB's size. */
    (void)wait_front(ctx, cb_c, 3);
    for (uint32_t r = 0; r < kIrMaxRows; r++) {
        begin();
        matmul_init(cb_c, cb_const, 0u);
        for (uint32_t p = 0; p < n; p++)
            mm(cb_c, cb_const, p, kMixRow(r), p);
        commit3(ctx, cb_y, n);
    }
    pop(cb_c, 3);
    (void)wait_front(ctx, cb_y, 3u * kIrMaxRows);

    /* 7-10, a query at a time. */
values:
    IKR_MARK(ctx, 0x47);
    for (uint32_t j = 0; j < nq; j++) {
        for (uint32_t d = 0; d < dt; d++) {
            begin();
            zero_tiles(0, 1);
            if (ctl) { /* x, then x - tanh(f) x, then + msg tanh(g): each step one IEEE op after the tanh */
                piece_value(cb_cur, d, dt, three);
                SFPU(ft_tensix_math_ikr_add());
                copy_init(cb_x);
                cp(cb_x, d, 2);
                SFPU(ft_tensix_math_ikc_tanh2());
                SFPU(ft_tensix_math_ikc_msub());
                if (!(s->red & kIrRedCtlGain)) {
                    piece_value(cb_h, d, dt, three);
                    copy_init(cb_w);
                    cp(cb_w, d, 2);
                    SFPU(ft_tensix_math_ikc_tanh2());
                    SFPU(ft_tensix_math_ikr_mac());
                }
            }
            for (uint32_t r = 0; r < (ctl ? 0u : nr); r++) {
                if (f32) {
                    /* c_jr = COL_j . Y_r, a piece a tile, summed exactly into Dst 1; x into Dst 2; O += c x */
                    zero_tiles(1, 3);
                    matmul_init(cb_const, cb_y, 0u);
                    for (uint32_t p = 0; p < 3u; p++)
                        mm(cb_const, cb_y, kMixCol(j), 3u * r + p, 1u + p);
                    SFPU(ft_tensix_math_ikx_sum3_1());
                    row_value(r, d, dt, true);
                    SFPU(ft_tensix_math_ikr_mac());
                    continue;
                }
                /* F_jr = COL_j . Y_r into Dst 2 / 3 (zeroed: the matmul adds) */
                zero_tiles(2, 2);
                matmul_init(cb_const, cb_y, 0u);
                mm(cb_const, cb_y, kMixCol(j), 3u * r, 2);
                mm(cb_const, cb_y, kMixCol(j), 3u * r + 1u, 3);
                /* O += F (x h), then F (x m): each product exact, each add one IEEE add */
                copy_init(cb_stage);
                cp(cb_stage, STAGE(r, 0u, d, dt), 1);
                SFPU(ft_tensix_math_ikr_mac23());
                cp(cb_stage, STAGE(r, 1u, d, dt), 1);
                SFPU(ft_tensix_math_ikr_mac23());
            }
            if (norm) {
                split_value(f32);
                commit3(ctx, cb_o, n);
            } else if (s->flags & kIrFlagPool) { /* the three pieces: h to the strip, all three to the pool */
                SFPU(ft_tensix_math_ikx_split3());
                commit_same(ctx, cb_out, 3);
            } else {
                SFPU(ft_tensix_math_ikr_rne());
                commit1(ctx, cb_out);
            }
        }
        if (!norm)
            continue;
        norm_inverse(ctx, dt, f32);
        /* 10. out_d = bf16((O_d inv) gamma_d). */
        for (uint32_t d = 0; d < dt; d++) {
            (void)wait_front(ctx, cb_g, 3);
            begin();
            copy_init(cb_o);
            cp(cb_o, 3u * d, 0);
            cp(cb_o, 3u * d + 1u, 1);
            if (f32) {
                cp(cb_o, 3u * d + 2u, 2);
                SFPU(ft_tensix_math_ikx_sum3());
            } else {
                SFPU(ft_tensix_math_ikr_add());
            }
            load_inv(f32);
            SFPU(ft_tensix_math_ikr_mul());
            load3(cb_g, 0, 1u);
            SFPU(ft_tensix_math_ikr_mul());
            SFPU(ft_tensix_math_ikr_rne());
            commit1(ctx, cb_out);
            pop(cb_g, 3);
        }
        pop(cb_inv, 3);
        pop(cb_o, 3u * dt);
    }
    if (ctl) {
        pop(cb_cur, vt);
        pop(cb_h, vt);
        pop(cb_x, dt);
        pop(cb_w, 12u * dt);
    } else {
        pop(cb_y, 3u * kIrMaxRows);
        pop(cb_stage, 3u * dt * kIrMaxRows);
    }
    if (!s->const_resident) /* kIrTilesConstResident: pushed once a residency, never popped */
        pop(cb_const, kIrConstPushed);
    return !ctx->aborting;
}

void kernel_main(void)
{
    ftq_context ctx;
    bool running = true;

    ftq_context_init(&ctx);
    ftq_status_set(&ctx, kStateBoot);
    if (!ftq_check_control(&ctx)) {
        ftq_status_set(&ctx, kStateExit);
        return;
    }

    /* Once, the matmul's source order (in0 -> SrcB, in1 -> SrcA), the packer for cb_out's format (all one). */
    FT_TENSIX_UNPACK(ft_tensix_unpack_hw_configure_ab(
        ft_cb_unpack_src_format[cb_a], ft_cb_unpack_src_format[cb_q], ft_cb_unpack_dst_format[cb_a],
        ft_cb_unpack_dst_format[cb_q], ft_cb_unpack_tile_face_rows[cb_a], ft_cb_unpack_tile_face_rows[cb_q],
        ft_cb_unpack_tile_num_faces[cb_a], ft_cb_unpack_tile_num_faces[cb_q], ft_tensix_cb(cb_a)->fifo_page_size,
        ft_tensix_cb(cb_q)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_pack_sync_init());
    FT_TENSIX_MATH(ft_tensix_math_hw_configure(ft_cb_unpack_dst_format[cb_a], ft_cb_unpack_dst_format[cb_q],
                                               FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_hw_configure(ft_cb_pack_src_format[cb_out], ft_cb_pack_dst_format[cb_out],
                                               ft_tensix_cb(cb_out)->fifo_page_size, ft_cb_pack_tile_num_faces[cb_out],
                                               ft_cb_pack_partial_face[cb_out], 0 /* relu */, FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_init(ft_cb_pack_src_format[cb_out], ft_cb_pack_tile_face_rows[cb_out],
                                       ft_cb_pack_tile_num_faces[cb_out], 1));
    FT_TENSIX_PACK(ft_tensix_pack_dest_init());
    matmul_init(cb_a, cb_q, 0u);

    ctx.cursor = ctx.control[kFieldCompletedCount];
    while (running) {
        volatile FTQ_L1_PTR uint32_t *descriptor;
        uint32_t opcode;

        if (!ftq_wait_for_work(&ctx, kFieldHead))
            break;
        ctx.aborting = false;
        ftq_status_set(&ctx, kStateExec);

        descriptor = ftq_descriptor(&ctx);
        opcode = descriptor[kDescOpcode];
        ftq_status_opcode(&ctx, opcode);
        if (opcode == kOpAttention) {
            const fir_shape s = fir_decode(ftq_parameters(descriptor));

            ftq_status_set(&ctx, kStateCbWaitFront);
            if (!fir_shape_is_valid(&s))
                ftq_abort(&ctx, kErrBadParameters);
            else if (s.mode == kIrModeMix || s.mode == kIrModeCtl)
                (void)compute_mix(&ctx, &s);
            else
                (void)compute_stream(&ctx, &s);
            ftq_status_set(&ctx, kStateExec);
            if (ctx.aborting)
                running = false;
        } else if (opcode == kOpStop) {
            running = false;
        }
        if (!ctx.aborting)
            ctx.cursor++;
    }
    ftq_status_set(&ctx, kStateExit);
}
