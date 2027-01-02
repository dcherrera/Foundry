/* SPDX-License-Identifier: AGPL-3.0-or-later */
/**
 * @file resident_ikattn_compute.c
 * @brief Compute third of the BIASED, SINKED flash-decode attention triad (`ikattn`,
 *   resident_ikattn_protocol.h). resident_attention_compute.c's online softmax, bf16 KV, with:
 * @status New 2026-12-18 (Inkling p150 attention on the card); 2026-12-19 the running state in fp32
 *   (an fp32 carry, ft_tensix_sfpu_ikattn.h) and the output gate fused; 2026-12-23 every input, the
 *   scores and P at hi / lo; 2026-12-24 three pieces and spread sums: the state fp32 throughout
 *   (resident_ikattn_protocol.h §5).
 * @issues None
 * @todo None
 *
 *     S      = Qs . K_block^T + R . B_block^T     the bias: one more matmul into the score tile
 *     m, l, O start at (sink, exp(sink - sink h), 0) the sink: every block takes the merge path
 *
 *   Every input arrives as three bf16 pieces and every dot product is SPREAD (resident_ikattn_protocol.h §5):
 *   head h's rows of spread tile t = h / 2 are its 16 residues, each 16-term MVMUL sum holds one nonzero product (exact)
 *   and Dst accumulates them in fp32. Per position tile and spread tile: S = the six piece pairs (hh, hm, mh, hl, mm,
 *   lh) of Q_t . K^T over the dim tiles, then of R_t . B^T, in one fp32 Dst tile; the residues reduced in place
 *   (ft_tensix_math_ikx_reduce16_0); the tail / dead mask added; packed as three pieces. Per block:
 *   m_new = max(m_old, rowmax(S h)) (bf16, exact), P = exp(((S h - m_new) + S m) + S l) x the residue mask, three
 *   pieces; c = exp(m_old - m_new), three pieces; for each output tile o and the sum (o = dim_tiles: V replaced by a
 *   ONES tile), acc_o = c * acc_o + the six pairs of P_t . V_o (three for the sum) over the block's position tiles, in
 *   pure SFPU adds / multiplies (IEEE fp32), three pieces. Finally per output tile: the residues of O and l reduced,
 *   y = O / l, split, each piece moved to row h by the selector matmul (one nonzero product a sum), y summed back,
 *   out = bf16_rne(y [x sigmoid(gate)]). Dst: four fp32 tiles a section (half sync, 32-bit accumulation), never more.
 *
 *   Compiled three times (FT_TRISC_UNPACK / MATH / PACK); every hardware statement sits in one
 *   FT_TENSIX_<thread>(...) wrapper. Control flow, waits and the queue protocol run on all.
 *
 * Compile-time args: 0 cb_q, 1 cb_k, 2 cb_v, 3 cb_const, 4 cb_s (S, then P: three pieces), 5 unused, 6 cb_m_a,
 *   7 cb_m_b, 8 unused, 9 unused, 10 cb_c (c, three pieces), 11 cb_acc (the carried output and sum), 12 cb_y (one
 *   output tile's normalised pieces), 13 cb_out, 14 unused, 15 wait_mode, 16 cb_r, 17 cb_b, 18 cb_seed.
 *
 * Build:
 *   CTARGS=0,1,2,3,4,5,6,7,8,9,10,11,12,16,14,1,17,18,19 \
 *       CB_TABLE=kernels/cb_tables/ikattn_float16b.cbtable \
 *       bash foundry/tt/build_tensix_kernel.sh \
 *           foundry/tt/kernels/resident_ikattn_compute.c out/ttk_ikattn
 *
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
#endif
#ifdef FT_TRISC_UNPACK
#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_compute_unpack.h"
#endif
#ifdef FT_TRISC_PACK
#include "ft_tensix_compute_pack.h"
#endif

#include "resident_queue_protocol.h"
#include "resident_ikattn_protocol.h"

FTQ_STATIC_ASSERT(FT_CB_ANY_32BIT_UNPACK == 0,
                  "a CB with 32-bit unpack needs an unpack-to-DST copy path; this kernel only "
                  "has the unpack-then-datacopy path");

#define cb_q ft_tensix_compile_time_arg(0)
#define cb_k ft_tensix_compile_time_arg(1)
#define cb_v ft_tensix_compile_time_arg(2)
#define cb_const ft_tensix_compile_time_arg(3)
#define cb_s ft_tensix_compile_time_arg(4)
#define cb_m_a ft_tensix_compile_time_arg(6)
#define cb_m_b ft_tensix_compile_time_arg(7)
#define cb_c ft_tensix_compile_time_arg(10)
#define cb_acc ft_tensix_compile_time_arg(11)
#define cb_y ft_tensix_compile_time_arg(12)
#define cb_out ft_tensix_compile_time_arg(13)
#define wait_mode ft_tensix_compile_time_arg(15)
#define cb_r ft_tensix_compile_time_arg(16)
#define cb_b ft_tensix_compile_time_arg(17)
#define cb_seed ft_tensix_compile_time_arg(18)

enum { dst_register = 0, dst_previous = 1, dst_values = 3 };

/* The six piece pairs of a split product, (a, b): the terms above 2^-24 (§5). */
static const uint8_t kPairA[6] = {0, 0, 1, 0, 1, 2};
static const uint8_t kPairB[6] = {0, 1, 0, 2, 1, 0};

#ifdef FT_TRISC_MATH
#define MATMUL_HIGH_FIDELITY (FT_CB_MATH_FIDELITY != 0)
#define MATMUL_INNER_LOOPS (MATMUL_HIGH_FIDELITY ? (uint32_t)FT_CB_MATH_FIDELITY : 1u)
#define MATMUL_FIDELITY_INCREMENT (MATMUL_HIGH_FIDELITY ? 1u : 0u)
#endif

/* ===== Out-of-line waits (noinline keeps the UNPACK image inside its slab) =============== */

static __attribute__((noinline)) bool attention_wait_front(ftq_context *ctx, uint32_t cb,
                                                           uint32_t pages)
{
    return ftq_cb_wait_front_stoppable(ctx, (int32_t)cb, (int32_t)pages, wait_mode);
}

static __attribute__((noinline)) bool attention_reserve_back(ftq_context *ctx, uint32_t cb,
                                                             uint32_t pages)
{
    return ftq_cb_reserve_back_stoppable(ctx, (int32_t)cb, (int32_t)pages, wait_mode);
}

/* ===== Verbs (resident_attention_compute.c's, bf16 operands only) ======================== */

/** Matmul init; in0 feeds SrcB and in1 feeds SrcA. */
static FT_BH_INLINE void attention_matmul_init(uint32_t in0, uint32_t in1, uint32_t transpose)
{
    (void)in0;
    (void)in1;
    (void)transpose;
    FT_TENSIX_MATH(ft_tensix_math_matmul_init(transpose, MATMUL_FIDELITY_INCREMENT,
                                              MATMUL_INNER_LOOPS, MATMUL_HIGH_FIDELITY));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul_init(
        transpose,
        (uint32_t)ft_cb_unpack_tile_num_faces[in1] * ft_cb_unpack_tile_face_rows[in1] *
                FT_TENSIX_FACE_C_DIM -
            1u,
        (uint32_t)ft_cb_unpack_tile_num_faces[in0] * ft_cb_unpack_tile_face_rows[in0] *
                FT_TENSIX_FACE_C_DIM -
            1u,
        1u /* kt_dim */));
}

/** Accumulate in0[index0] . in1[index1] into DST. */
static FT_BH_INLINE void attention_matmul_apply(uint32_t in0, uint32_t in1, uint32_t index0,
                                                uint32_t index1)
{
    (void)in0;
    (void)in1;
    (void)index0;
    (void)index1;
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul(in0, in1, index0, index1, 1 /* ct_dim */));
    FT_TENSIX_MATH(ft_tensix_math_matmul(dst_register));
}

/** Accumulate in0[index0] . in1[index1] into Dst tile `dst`. */
static FT_BH_INLINE void attention_matmul_apply_to(uint32_t in0, uint32_t in1, uint32_t index0,
                                                   uint32_t index1, uint32_t dst)
{
    (void)in0;
    (void)in1;
    (void)index0;
    (void)index1;
    (void)dst;
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul(in0, in1, index0, index1, 1 /* ct_dim */));
    FT_TENSIX_MATH(ft_tensix_math_matmul(dst));
}

static FT_BH_INLINE void attention_mul_bcast_col_init(uint32_t a)
{
    (void)a;
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul_broadcast_col_init(
        FT_CB_MATH_FIDELITY, (uint32_t)ft_cb_unpack_tile_face_rows[a]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_broadcast_col_init(ft_cb_unpack_tile_face_rows[a],
                                                            ft_cb_unpack_num_face_rows[a],
                                                            ft_cb_unpack_num_face_cols[a]));
}

/** Dst tile `dst` = a[index_a] x column 0 of b[index_b] broadcast across the columns. */
static FT_BH_INLINE void attention_mul_bcast_col_to(uint32_t a, uint32_t b, uint32_t index_a,
                                                    uint32_t index_b, uint32_t dst)
{
    (void)a;
    (void)b;
    (void)index_a;
    (void)index_b;
    (void)dst;
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab(a, b, index_a, index_b));
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul_broadcast_col(
        dst, FT_CB_MATH_FIDELITY, (uint32_t)ft_cb_unpack_num_face_rows[a],
        (uint32_t)ft_cb_unpack_num_face_cols[a], (uint32_t)ft_cb_unpack_tile_face_rows[a]));
}

static FT_BH_INLINE void attention_copy_init(uint32_t cb)
{
    (void)cb;
    FT_TENSIX_UNPACK(ft_tensix_unpack_a_init(
        ft_cb_unpack_tile_face_rows[cb],
        (uint32_t)ft_cb_unpack_num_face_rows[cb] * ft_cb_unpack_num_face_cols[cb]));
    FT_TENSIX_MATH(ft_tensix_math_datacopy_init((uint32_t)ft_cb_unpack_num_face_rows[cb] *
                                                ft_cb_unpack_num_face_cols[cb]));
}

/** Copy tile `index` of the front of `cb` into DST slot `dst_index`. */
static FT_BH_INLINE void attention_copy_apply(uint32_t cb, uint32_t index, uint32_t dst_index)
{
    (void)cb;
    (void)index;
    (void)dst_index;
    FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb, index));
    FT_TENSIX_MATH(ft_tensix_math_datacopy(dst_index));
}

/* One-line head and column-0 braces so check_tensix_reduce_exit_state.py sees the wrapper. */
static FT_BH_INLINE void attention_reduce_uninit(void)
{
    FT_TENSIX_MATH(ft_tensix_math_reduce_uninit());
    FT_TENSIX_PACK(ft_tensix_pack_reduce_mask_clear());
}

/* ===== DST commits ====================================================================== */

static void commit_dst_to(ftq_context *ctx, uint32_t cb)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    (void)attention_reserve_back(ctx, cb, 1);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    FT_TENSIX_PACK(ft_tensix_pack_tile(dst_register, cb));
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb, 1));
}

/** Dst tiles 0, 1, 2 (a value's three pieces) to the back of `cb`; `in_place` pops the front three first (an
 *  in-place update of a rotating set). */
static void commit_three(ftq_context *ctx, uint32_t cb, bool in_place)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    if (in_place)
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb, kIkPieces));
    (void)attention_reserve_back(ctx, cb, kIkPieces);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    FT_TENSIX_PACK(ft_tensix_pack_tile(0, cb));
    FT_TENSIX_PACK(ft_tensix_pack_tile(1, cb));
    FT_TENSIX_PACK(ft_tensix_pack_tile(2, cb));
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb, kIkPieces));
}

/** Copy the three pieces of `cb` from index `first` into Dst tiles `dst` .. `dst` + 2. */
static void copy_three(uint32_t cb, uint32_t first, uint32_t dst)
{
    attention_copy_init(cb);
    attention_copy_apply(cb, first, dst);
    attention_copy_apply(cb, first + 1u, dst + 1u);
    attention_copy_apply(cb, first + 2u, dst + 2u);
}

/* ===== Steps ============================================================================ */

/** The first running max of each spread tile (seed pages 0 .. T - 1) into `previous`, and the carried output and sum
 *  at (0, the sink's first sum): every acc value three zero pieces but the sum's, exp(sink m + sink l) on each head's
 *  residue-0 row (the row-0 page masks the rest). The seed CB stays. */
static void seed_from_sinks(ftq_context *ctx, const fta_shape *shape, uint32_t spread, uint32_t previous)
{
    uint32_t t;
    uint32_t o;

    (void)attention_wait_front(ctx, cb_seed, fik_seed_pages(shape->q_rows));
    for (t = 0; t < spread; t++) {
        attention_copy_init(cb_seed);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        attention_copy_apply(cb_seed, t, dst_register);
        commit_dst_to(ctx, previous);
        for (o = 0; o <= shape->dim_tiles; o++) {
            attention_copy_init(cb_seed);
            FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
            if (o < shape->dim_tiles) {
                attention_copy_apply(cb_seed, fik_seed_zero(spread), 0);
            } else {
                attention_copy_apply(cb_seed, fik_seed_sink(spread, t, 0u), 0);
                attention_copy_apply(cb_seed, fik_seed_sink(spread, t, 1u), 1);
                attention_copy_apply(cb_seed, fik_seed_row0(spread), 2);
                FT_TENSIX_MATH(ft_tensix_math_ikx_init());
                FT_TENSIX_MATH(ft_tensix_math_ikx_seed_sum());
            }
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_split3());
            commit_three(ctx, cb_acc, false);
        }
    }
    (void)attention_wait_front(ctx, previous, spread);
    (void)attention_wait_front(ctx, cb_acc, kIkPieces * spread * (shape->dim_tiles + 1u));
}

/** cb_s <- S for every position tile and spread tile of the block, three pieces ([t][pt][piece]). */
static void score_block(ftq_context *ctx, const fta_shape *shape, uint32_t spread, uint32_t block)
{
    const uint32_t dims = shape->dim_tiles, tiles = shape->block_tiles;
    uint32_t t;
    uint32_t pt;
    uint32_t dt;
    uint32_t pair;

    for (t = 0; t < spread; t++)
        for (pt = 0; pt < tiles; pt++) {
            const uint32_t mask = fta_mask_for_tile(shape, block * tiles + pt);
            const uint32_t k0 = pt * kIkPieces * dims;

            /* (cb_q, cb_k) and (cb_r, cb_b) are the same tile geometry and format, so one init serves both: the bias
             * is the head dimension's dims + 1st term. */
            attention_matmul_init(cb_q, cb_k, 1u /* transpose B */);
            FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
            for (dt = 0; dt < dims; dt++)
                for (pair = 0; pair < 6u; pair++)
                    attention_matmul_apply(cb_q, cb_k, (t * dims + dt) * kIkPieces + kPairA[pair],
                                           k0 + kPairB[pair] * dims + dt);
            for (pair = 0; pair < 6u; pair++)
                attention_matmul_apply(cb_r, cb_b, t * kIkPieces + kPairA[pair], kPairB[pair] * tiles + pt);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_reduce16_0());
            if (mask < (uint32_t)kAttnCbConstPages) {
                attention_copy_init(cb_const);
                attention_copy_apply(cb_const, mask, 1);
                FT_TENSIX_MATH(ft_tensix_math_ikx_init());
                FT_TENSIX_MATH(ft_tensix_math_ikx_add_1_to_0());
            }
            FT_TENSIX_MATH(ft_tensix_math_ikx_split3());
            commit_three(ctx, cb_s, false);
        }
}

/** destination's page t <- max(rowmax(S h) over the block, previous page t), for each spread tile. */
static void running_max(ftq_context *ctx, const fta_shape *shape, uint32_t spread, uint32_t destination,
                        uint32_t previous)
{
    uint32_t t;
    uint32_t pt;

    for (t = 0; t < spread; t++) {
        FT_TENSIX_UNPACK(ft_tensix_unpack_ab_reduce_row_max_init(
            (uint32_t)ft_cb_unpack_tile_num_faces[cb_s], (uint32_t)ft_cb_unpack_tile_face_rows[cb_s]));
        FT_TENSIX_MATH(
            ft_tensix_math_reduce_row_max_init(FT_CB_MATH_FIDELITY != 0 ? 1u : 0u, FT_CB_MATH_FIDELITY));
        FT_TENSIX_PACK(
            ft_tensix_pack_reduce_row_mask_config((uint32_t)ft_cb_pack_tile_face_rows[destination]));
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        for (pt = 0; pt < shape->block_tiles; pt++) {
            FT_TENSIX_MATH(ft_tensix_math_reduce_row_max(dst_register,
                                                         (uint32_t)ft_cb_unpack_num_face_rows[cb_s],
                                                         (uint32_t)ft_cb_unpack_num_face_cols[cb_s]));
            FT_TENSIX_UNPACK(ft_tensix_unpack_ab_reduce_row_max(
                cb_s, cb_const, (t * shape->block_tiles + pt) * kIkPieces, kAttnCbConstScaler));
        }
        /* The uninit must precede the copy below. */
        attention_reduce_uninit();
        attention_copy_init(previous);
        attention_copy_apply(previous, t, dst_previous);
        FT_TENSIX_MATH(ft_tensix_math_binary_max_tile_init());
        FT_TENSIX_MATH(ft_tensix_math_binary_max_tile(dst_register, dst_previous, dst_register));
        commit_dst_to(ctx, destination);
    }
    (void)attention_wait_front(ctx, destination, spread);
}

/** cb_s <- P = exp(((S h - m) + S m) + S l) x the residue mask, three pieces, in place: Dst 0 the max (ONES x it,
 *  broadcast exact), 1-3 S's pieces. */
static void exponentiate_block(ftq_context *ctx, const fta_shape *shape, uint32_t spread, uint32_t maximum)
{
    uint32_t t;
    uint32_t pt;

    for (t = 0; t < spread; t++)
        for (pt = 0; pt < shape->block_tiles; pt++) {
            attention_mul_bcast_col_init(cb_seed);
            FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
            attention_mul_bcast_col_to(cb_seed, maximum, fik_seed_ones(spread), t, 0);
            copy_three(cb_s, 0, 1);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_exp3());
            attention_copy_init(cb_seed);
            attention_copy_apply(cb_seed, fik_seed_residue(spread), 1);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_mul_1());
            FT_TENSIX_MATH(ft_tensix_math_ikx_split3());
            commit_three(ctx, cb_s, true);
        }
    (void)attention_wait_front(ctx, cb_s, kIkPieces * spread * shape->block_tiles);
}

/** cb_c <- c = exp(m_old - m_new) on every column (ONES x each max broadcast, exact), three pieces a spread tile. */
static void rescale_factor(ftq_context *ctx, uint32_t spread, uint32_t maximum, uint32_t previous)
{
    uint32_t t;

    for (t = 0; t < spread; t++) {
        attention_mul_bcast_col_init(cb_seed);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        attention_mul_bcast_col_to(cb_seed, previous, fik_seed_ones(spread), t, 0);
        attention_mul_bcast_col_to(cb_seed, maximum, fik_seed_ones(spread), t, 1);
        FT_TENSIX_MATH(ft_tensix_math_ikx_init());
        FT_TENSIX_MATH(ft_tensix_math_ikx_rescale());
        FT_TENSIX_MATH(ft_tensix_math_ikx_split3());
        commit_three(ctx, cb_c, false);
    }
    (void)attention_wait_front(ctx, cb_c, kIkPieces * spread);
}

/** acc_(t, o) = c_t * acc_(t, o) + P_t . V_o for o < dim_tiles (the six pairs) and the sum (o = dim_tiles, P_t's
 *  pieces . ONES), in fp32: Dst 3 the block's product, 0 the carried value, 1 c. */
static void accumulate_block(ftq_context *ctx, const fta_shape *shape, uint32_t spread)
{
    const uint32_t dims = shape->dim_tiles, tiles = shape->block_tiles;
    uint32_t t;
    uint32_t o;
    uint32_t pt;
    uint32_t pair;

    for (t = 0; t < spread; t++)
        for (o = 0; o <= dims; o++) {
            const uint32_t values = o < dims ? cb_v : cb_seed;

            attention_matmul_init(cb_s, values, 0u);
            FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
            for (pt = 0; pt < tiles; pt++) {
                const uint32_t p0 = (t * tiles + pt) * kIkPieces;

                if (o < dims)
                    for (pair = 0; pair < 6u; pair++)
                        attention_matmul_apply_to(cb_s, cb_v, p0 + kPairA[pair],
                                                  pt * kIkPieces * dims + kPairB[pair] * dims + o, dst_values);
                else
                    for (pair = 0; pair < kIkPieces; pair++)
                        attention_matmul_apply_to(cb_s, cb_seed, p0 + pair, fik_seed_ones(spread), dst_values);
            }
            copy_three(cb_acc, 0, 0);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_sum3());
            attention_copy_init(cb_c);
            attention_copy_apply(cb_c, t * kIkPieces, 1);
            attention_copy_apply(cb_c, t * kIkPieces + 1u, 2);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_add_2_to_1());
            attention_copy_init(cb_c);
            attention_copy_apply(cb_c, t * kIkPieces + 2u, 2);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_add_2_to_1());
            FT_TENSIX_MATH(ft_tensix_math_ikx_merge());
            FT_TENSIX_MATH(ft_tensix_math_ikx_split3());
            commit_three(ctx, cb_acc, true);
        }
    (void)attention_wait_front(ctx, cb_acc, kIkPieces * spread * (dims + 1u));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_c, kIkPieces * spread));
}

/** For each output tile: per spread tile the residues of O and l reduced, y = O / l split into cb_y; the selectors
 *  move each piece to row h (Dst 0-2); y summed back, out = bf16_rne(y [x sigmoid(gate)]) (Dst 1 the gate). Then
 *  release every per-descriptor CB. */
static void normalise_and_emit(ftq_context *ctx, const fta_shape *shape, uint32_t spread, uint32_t maximum,
                               bool gated)
{
    const uint32_t dims = shape->dim_tiles, qp = fik_q_pages(shape->q_rows, dims);
    uint32_t dt;
    uint32_t t;
    uint32_t p;

    (void)attention_wait_front(ctx, cb_q, qp); /* Q's pieces, then the gate or an empty push */
    for (dt = 0; dt < dims; dt++) {
        for (t = 0; t < spread; t++) {
            FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
            copy_three(cb_acc, (t * (dims + 1u) + dt) * kIkPieces, 0);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_sum3());
            FT_TENSIX_MATH(ft_tensix_math_ikx_reduce16_0());
            copy_three(cb_acc, (t * (dims + 1u) + dims) * kIkPieces, 1);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
            FT_TENSIX_MATH(ft_tensix_math_ikx_sum3_1());
            FT_TENSIX_MATH(ft_tensix_math_ikx_reduce16_1());
            FT_TENSIX_MATH(ft_tensix_math_ikx_divide());
            FT_TENSIX_MATH(ft_tensix_math_ikx_split3());
            commit_three(ctx, cb_y, false);
        }
        (void)attention_wait_front(ctx, cb_y, kIkPieces * spread);
        attention_matmul_init(cb_seed, cb_y, 0u);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        for (p = 0; p < kIkPieces; p++)
            for (t = 0; t < spread; t++)
                attention_matmul_apply_to(cb_seed, cb_y, fik_seed_select(spread, t), t * kIkPieces + p, p);
        FT_TENSIX_MATH(ft_tensix_math_ikx_init());
        FT_TENSIX_MATH(ft_tensix_math_ikx_sum3());
        if (gated) {
            attention_copy_init(cb_q);
            attention_copy_apply(cb_q, qp - dims + dt, 1);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
        }
        FT_TENSIX_MATH(ft_tensix_math_ikx_finish(gated ? 1 : 0));
        commit_dst_to(ctx, cb_out);
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_y, kIkPieces * spread));
    }
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_acc, kIkPieces * spread * (dims + 1u)));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(maximum, spread));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_q, qp));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_r, kIkPieces * spread));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_const, kAttnCbConstPages));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_seed, fik_seed_pages(shape->q_rows)));
}

/** Run one descriptor; the two max CBs ping-pong between blocks, cb_m_b holding the sinks first. */
static bool compute_one_attention(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *parameters)
{
    const fik_shape ik = fik_decode(parameters);
    const fta_shape *shape = &ik.base;
    const uint32_t spread = fik_spread_tiles(shape->q_rows);
    const uint32_t depth = kIkPieces * shape->block_tiles * shape->dim_tiles; /* a K / V block, three pieces */
    uint32_t maximum = cb_m_a;
    uint32_t previous = cb_m_b;
    uint32_t block;

    if (!fik_shape_is_valid(&ik)) {
        ftq_abort(ctx, kErrBadParameters);
        return false;
    }
    (void)attention_wait_front(ctx, cb_q, kIkPieces * spread * shape->dim_tiles);
    (void)attention_wait_front(ctx, cb_r, kIkPieces * spread);
    (void)attention_wait_front(ctx, cb_const, kAttnCbConstPages);
    seed_from_sinks(ctx, shape, spread, previous);

    for (block = 0; block < shape->blocks; block++) {
        const uint32_t swap = maximum;

        (void)attention_wait_front(ctx, cb_k, depth);
        (void)attention_wait_front(ctx, cb_b, kIkPieces * shape->block_tiles);
        score_block(ctx, shape, spread, ik.block0 + block); /* the window's block: its masks */
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_k, depth));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_b, kIkPieces * shape->block_tiles));
        (void)attention_wait_front(ctx, cb_s, kIkPieces * spread * shape->block_tiles);
        running_max(ctx, shape, spread, maximum, previous);
        exponentiate_block(ctx, shape, spread, maximum);
        rescale_factor(ctx, spread, maximum, previous);
        (void)attention_wait_front(ctx, cb_v, depth);
        accumulate_block(ctx, shape, spread);
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_v, depth));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_s, kIkPieces * spread * shape->block_tiles));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(previous, spread));
        maximum = previous;
        previous = swap;
    }
    /* After the loop the final max is in `previous`. */
    normalise_and_emit(ctx, shape, spread, previous, ik.gated);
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

    /* Once, with the source order reversed for the dominant matmul (in0 -> SrcB, in1 ->
     * SrcA): the unpacker pair is cb_k as A, cb_q as B. */
    FT_TENSIX_UNPACK(ft_tensix_unpack_hw_configure_ab(
        ft_cb_unpack_src_format[cb_k], ft_cb_unpack_src_format[cb_q],
        ft_cb_unpack_dst_format[cb_k], ft_cb_unpack_dst_format[cb_q],
        ft_cb_unpack_tile_face_rows[cb_k], ft_cb_unpack_tile_face_rows[cb_q],
        ft_cb_unpack_tile_num_faces[cb_k], ft_cb_unpack_tile_num_faces[cb_q],
        ft_tensix_cb(cb_k)->fifo_page_size, ft_tensix_cb(cb_q)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_pack_sync_init());
    FT_TENSIX_MATH(ft_tensix_math_hw_configure(ft_cb_unpack_dst_format[cb_k],
                                               ft_cb_unpack_dst_format[cb_q],
                                               FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_hw_configure(
        ft_cb_pack_src_format[cb_s], ft_cb_pack_dst_format[cb_s],
        ft_tensix_cb(cb_s)->fifo_page_size, ft_cb_pack_tile_num_faces[cb_s],
        ft_cb_pack_partial_face[cb_s], 0 /* relu */, FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_init(ft_cb_pack_src_format[cb_s], ft_cb_pack_tile_face_rows[cb_s],
                                       ft_cb_pack_tile_num_faces[cb_s], 1));
    FT_TENSIX_PACK(ft_tensix_pack_dest_init());
    attention_matmul_init(cb_q, cb_k, 0u);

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
            ftq_status_set(&ctx, kStateCbWaitFront);
            (void)compute_one_attention(&ctx, ftq_parameters(descriptor));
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
