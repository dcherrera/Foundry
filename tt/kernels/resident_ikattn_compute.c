/* SPDX-License-Identifier: AGPL-3.0-or-later */
/**
 * @file resident_ikattn_compute.c
 * @brief Compute third of the BIASED, SINKED flash-decode attention triad (`ikattn`,
 *   resident_ikattn_protocol.h). resident_attention_compute.c's online softmax, bf16 KV, with:
 * @status New 2026-12-18 (Inkling p150 attention on the card); 2026-12-19 the running state in fp32
 *   (an fp32 carry, ft_tensix_sfpu_ikattn.h) and the output gate fused.
 * @issues None
 * @todo None
 *
 *     S      = Qs . K_block^T + R . B_block^T     the bias: one more matmul into the score tile
 *     m, l, O start at (sink, 1, 0)               the sink: every block takes the merge path
 *
 *   Per block: S (+ the tail / dead mask), m_new = max(m_old, rowmax(S)), P = exp(S - m_new) (bf16),
 *   c = exp(m_old - m_new), then for each output tile t and the sum (t = dim_tiles, V replaced by a
 *   ONES tile, so the row sum is one more column of P . V): acc_t = c * acc_t + P . V_t; finally
 *   out = O / l [* sigmoid(gate)], rounded to bf16 nearest-even.
 *   The scores, m and P are packed Float16_b as in the plain op. c, l and O are fp32 in Dst and
 *   cross steps as an fp32 carry: hi = bf16_rne(x) and lo = x - hi in two bf16 tiles (2^-17
 *   relative); P . V and P . ONES accumulate in Dst onto nothing, then x = (hi + lo) * c + that in
 *   pure SFPU adds / multiplies (IEEE fp32). With kIkFlagGate the output is multiplied by
 *   sigmoid(gate) in fp32 before its one rounding: the reader packs the gate's tiles as Q's, into
 *   cb_q after Q's own (indices dim_tiles ..; cb_q cycles 2 * dim_tiles pages a descriptor either way).
 *   Dst: four fp32 tiles a section (half sync, 32-bit accumulation), never more.
 *
 *   Compiled three times (FT_TRISC_UNPACK / MATH / PACK); every hardware statement sits in one
 *   FT_TENSIX_<thread>(...) wrapper. Control flow, waits and the queue protocol run on all.
 *
 * Compile-time args: 0 cb_q, 1 cb_k, 2 cb_v, 3 cb_const, 4 cb_s, 5 cb_scratch, 6 cb_m_a, 7 cb_m_b,
 *   8 cb_c_lo, 9 unused, 10 cb_c_hi, 11 cb_acc_hi, 12 cb_acc_lo, 13 cb_out, 14 cb_qs, 15 wait_mode,
 *   16 cb_r, 17 cb_b, 18 cb_seed.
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
#define cb_scratch ft_tensix_compile_time_arg(5)
#define cb_m_a ft_tensix_compile_time_arg(6)
#define cb_m_b ft_tensix_compile_time_arg(7)
#define cb_c_lo ft_tensix_compile_time_arg(8)
#define cb_c_hi ft_tensix_compile_time_arg(10)
#define cb_acc_hi ft_tensix_compile_time_arg(11)
#define cb_acc_lo ft_tensix_compile_time_arg(12)
#define cb_out ft_tensix_compile_time_arg(13)
#define cb_qs ft_tensix_compile_time_arg(14)
#define wait_mode ft_tensix_compile_time_arg(15)
#define cb_r ft_tensix_compile_time_arg(16)
#define cb_b ft_tensix_compile_time_arg(17)
#define cb_seed ft_tensix_compile_time_arg(18)

enum { dst_register = 0, dst_previous = 1, dst_values = 3 };

#ifdef FT_TRISC_MATH
#define MATMUL_HIGH_FIDELITY (FT_CB_MATH_FIDELITY != 0)
#define MATMUL_INNER_LOOPS (MATMUL_HIGH_FIDELITY ? (uint32_t)FT_CB_MATH_FIDELITY : 1u)
#define MATMUL_FIDELITY_INCREMENT (MATMUL_HIGH_FIDELITY ? 1u : 0u)
#endif

#define ATTENTION_ADD_WORD                                                                     \
    FT_BH_ENC_ELWADD(0, 0, FT_BH_ELWADD_SRCB_NO_BCAST, FT_BH_ADDR_MOD_0, 0)
#define ATTENTION_SUB_WORD                                                                     \
    FT_BH_ENC_ELWSUB(0, 0, FT_BH_ELWADD_SRCB_NO_BCAST, FT_BH_ADDR_MOD_0, 0)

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

static FT_BH_INLINE void attention_mul_init(uint32_t a)
{
    (void)a;
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul_init(FT_CB_MATH_FIDELITY,
                                                          ft_cb_unpack_tile_face_rows[a]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_init(ft_cb_unpack_tile_face_rows[a],
                                              ft_cb_unpack_num_face_rows[a],
                                              ft_cb_unpack_num_face_cols[a]));
}

static FT_BH_INLINE void attention_mul_apply(uint32_t a, uint32_t b, uint32_t index_a,
                                             uint32_t index_b)
{
    (void)a;
    (void)b;
    (void)index_a;
    (void)index_b;
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab(a, b, index_a, index_b));
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul(
        dst_register, (uint32_t)ft_cb_unpack_tile_num_faces[a], ft_cb_unpack_tile_face_rows[a]));
}

static FT_BH_INLINE void attention_addsub_init(uint32_t binary_op_word, uint32_t a)
{
    (void)binary_op_word;
    (void)a;
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_addsub_init(
        binary_op_word, (uint32_t)ft_cb_unpack_tile_num_faces[a],
        (uint32_t)ft_cb_unpack_tile_face_rows[a]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_init(ft_cb_unpack_tile_face_rows[a],
                                              ft_cb_unpack_num_face_rows[a],
                                              ft_cb_unpack_num_face_cols[a]));
}

static FT_BH_INLINE void attention_addsub_apply(uint32_t a, uint32_t b, uint32_t index_a,
                                                uint32_t index_b)
{
    (void)a;
    (void)b;
    (void)index_a;
    (void)index_b;
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab(a, b, index_a, index_b));
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_addsub(dst_register));
}

static FT_BH_INLINE void attention_sub_bcast_col_init(uint32_t a)
{
    (void)a;
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_sub_broadcast_col_init(
        (uint32_t)ft_cb_unpack_num_face_cols[a], (uint32_t)ft_cb_unpack_tile_face_rows[a]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_broadcast_col_init(ft_cb_unpack_tile_face_rows[a],
                                                            ft_cb_unpack_num_face_rows[a],
                                                            ft_cb_unpack_num_face_cols[a]));
}

static FT_BH_INLINE void attention_sub_bcast_col_apply(uint32_t a, uint32_t b)
{
    (void)a;
    (void)b;
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab(a, b, 0, 0));
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_sub_broadcast_col(
        dst_register, (uint32_t)ft_cb_unpack_num_face_rows[a]));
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

static FT_BH_INLINE void attention_mul_bcast_col_apply(uint32_t a, uint32_t b)
{
    (void)a;
    (void)b;
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab(a, b, 0, 0));
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul_broadcast_col(
        dst_register, FT_CB_MATH_FIDELITY, (uint32_t)ft_cb_unpack_num_face_rows[a],
        (uint32_t)ft_cb_unpack_num_face_cols[a], (uint32_t)ft_cb_unpack_tile_face_rows[a]));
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

static void commit_dst_in_place(ftq_context *ctx, uint32_t cb)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb, 1));
    (void)attention_reserve_back(ctx, cb, 1);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    FT_TENSIX_PACK(ft_tensix_pack_tile(dst_register, cb));
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb, 1));
}

/** Dst tiles 0 and 1 to the backs of `hi` and `lo` (a carried value's two halves). */
static void commit_pair_to(ftq_context *ctx, uint32_t hi, uint32_t lo)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    (void)attention_reserve_back(ctx, hi, 1);
    (void)attention_reserve_back(ctx, lo, 1);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    FT_TENSIX_PACK(ft_tensix_pack_tile(0, hi));
    FT_TENSIX_PACK(ft_tensix_pack_tile(1, lo));
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(hi, 1));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(lo, 1));
}

/** As commit_pair_to, the pair's front tiles popped first (an in-place update of a rotating pair). */
static void commit_pair_in_place(ftq_context *ctx, uint32_t hi, uint32_t lo)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(hi, 1));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(lo, 1));
    (void)attention_reserve_back(ctx, hi, 1);
    (void)attention_reserve_back(ctx, lo, 1);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    FT_TENSIX_PACK(ft_tensix_pack_tile(0, hi));
    FT_TENSIX_PACK(ft_tensix_pack_tile(1, lo));
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(hi, 1));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(lo, 1));
}

/* ===== Steps ============================================================================ */

static void scale_query(ftq_context *ctx, const fta_shape *shape)
{
    uint32_t dt;

    for (dt = 0; dt < shape->dim_tiles; dt++) {
        attention_mul_init(cb_q);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        attention_mul_apply(cb_q, cb_const, dt, kAttnCbConstScale);
        commit_dst_to(ctx, cb_qs);
    }
    (void)attention_wait_front(ctx, cb_qs, shape->dim_tiles);
}

/** The first running max (the sinks), and the carried output and sum at (0, 1): acc tiles 0 ..
 *  dim_tiles - 1 zero, tile dim_tiles ONES, every lo zero. The seed CB stays (ONES is used again). */
static void seed_from_sinks(ftq_context *ctx, const fta_shape *shape, uint32_t previous)
{
    uint32_t t;

    (void)attention_wait_front(ctx, cb_seed, kIkSeedPages);
    attention_copy_init(cb_seed);
    FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
    attention_copy_apply(cb_seed, kIkSeedMax, dst_register);
    commit_dst_to(ctx, previous);
    for (t = 0; t <= shape->dim_tiles; t++) {
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        attention_copy_apply(cb_seed, t < shape->dim_tiles ? kIkSeedZero : kIkSeedOnes, 0);
        attention_copy_apply(cb_seed, kIkSeedZero, 1);
        commit_pair_to(ctx, cb_acc_hi, cb_acc_lo);
    }
    (void)attention_wait_front(ctx, previous, 1);
    (void)attention_wait_front(ctx, cb_acc_hi, shape->dim_tiles + 1u);
    (void)attention_wait_front(ctx, cb_acc_lo, shape->dim_tiles + 1u);
}

/** cb_s <- Qs . K_block^T + R . B_block^T (+ mask where the position tile is not entirely live). */
static void score_block(ftq_context *ctx, const fta_shape *shape, uint32_t block)
{
    uint32_t pt;
    uint32_t dt;

    for (pt = 0; pt < shape->block_tiles; pt++) {
        const uint32_t mask = fta_mask_for_tile(shape, block * shape->block_tiles + pt);

        /* (cb_qs, cb_k) and (cb_r, cb_b) are the same tile geometry and format, so one init
         * serves both: the bias is the head dimension's dim_tiles + 1st term. */
        attention_matmul_init(cb_qs, cb_k, 1u /* transpose B */);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        for (dt = 0; dt < shape->dim_tiles; dt++)
            attention_matmul_apply(cb_qs, cb_k, dt, pt * shape->dim_tiles + dt);
        attention_matmul_apply(cb_r, cb_b, 0, pt);
        if (mask >= (uint32_t)kAttnCbConstPages) {
            commit_dst_to(ctx, cb_s);
            continue;
        }
        commit_dst_to(ctx, cb_scratch);
        (void)attention_wait_front(ctx, cb_scratch, 1);
        attention_addsub_init(ATTENTION_ADD_WORD, cb_scratch);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        attention_addsub_apply(cb_scratch, cb_const, 0, mask);
        commit_dst_to(ctx, cb_s);
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_scratch, 1));
    }
}

/** destination <- max(rowmax(S), previous). */
static void running_max(ftq_context *ctx, const fta_shape *shape, uint32_t destination,
                        uint32_t previous)
{
    uint32_t pt;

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
        FT_TENSIX_UNPACK(ft_tensix_unpack_ab_reduce_row_max(cb_s, cb_const, pt,
                                                            kAttnCbConstScaler));
    }
    /* The uninit must precede the copy below. */
    attention_reduce_uninit();
    attention_copy_init(previous);
    attention_copy_apply(previous, 0, dst_previous);
    FT_TENSIX_MATH(ft_tensix_math_binary_max_tile_init());
    FT_TENSIX_MATH(ft_tensix_math_binary_max_tile(dst_register, dst_previous, dst_register));
    commit_dst_to(ctx, destination);
    (void)attention_wait_front(ctx, destination, 1);
}

/** cb_s <- exp(S - column(maximum)), in place. */
static void exponentiate_block(ftq_context *ctx, const fta_shape *shape, uint32_t maximum)
{
    uint32_t pt;

    for (pt = 0; pt < shape->block_tiles; pt++) {
        attention_sub_bcast_col_init(cb_s);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        attention_sub_bcast_col_apply(cb_s, maximum);
        FT_TENSIX_MATH(ft_tensix_math_exp_tile_init());
        FT_TENSIX_MATH(ft_tensix_math_exp_tile(dst_register));
        commit_dst_in_place(ctx, cb_s);
    }
    (void)attention_wait_front(ctx, cb_s, shape->block_tiles);
}

/** c = exp(m_old - m_new) on every column (ONES x each max broadcast, exact), carried in c_hi / c_lo. */
static void rescale_factor(ftq_context *ctx, uint32_t maximum, uint32_t previous)
{
    attention_mul_bcast_col_init(cb_seed);
    FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
    attention_mul_bcast_col_to(cb_seed, previous, kIkSeedOnes, 0, 0);
    attention_mul_bcast_col_to(cb_seed, maximum, kIkSeedOnes, 0, 1);
    FT_TENSIX_MATH(ft_tensix_math_ikx_init());
    FT_TENSIX_MATH(ft_tensix_math_ikx_rescale_split());
    commit_pair_to(ctx, cb_c_hi, cb_c_lo);
    (void)attention_wait_front(ctx, cb_c_hi, 1);
    (void)attention_wait_front(ctx, cb_c_lo, 1);
}

/** acc_t = c * acc_t + P . V_t for t < dim_tiles, and the sum (t = dim_tiles, P . ONES), in fp32:
 *  Dst 3 the block's product, 0 / 1 the carried acc_t, 2 the carried c. */
static void accumulate_block(ftq_context *ctx, const fta_shape *shape)
{
    uint32_t t;
    uint32_t pt;

    for (t = 0; t <= shape->dim_tiles; t++) {
        const uint32_t values = t < shape->dim_tiles ? cb_v : cb_seed;

        attention_matmul_init(cb_s, values, 0u);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        for (pt = 0; pt < shape->block_tiles; pt++)
            attention_matmul_apply_to(cb_s, values, pt,
                                      t < shape->dim_tiles ? pt * shape->dim_tiles + t : kIkSeedOnes,
                                      dst_values);
        attention_copy_init(cb_acc_hi);
        attention_copy_apply(cb_acc_hi, 0, 0);
        attention_copy_apply(cb_acc_lo, 0, 1);
        attention_copy_apply(cb_c_hi, 0, 2);
        FT_TENSIX_MATH(ft_tensix_math_ikx_init());
        FT_TENSIX_MATH(ft_tensix_math_ikx_add_1_to_0());
        attention_copy_init(cb_c_lo);
        attention_copy_apply(cb_c_lo, 0, 1);
        FT_TENSIX_MATH(ft_tensix_math_ikx_init());
        FT_TENSIX_MATH(ft_tensix_math_ikx_add_1_to_2());
        FT_TENSIX_MATH(ft_tensix_math_ikx_merge_split());
        commit_pair_in_place(ctx, cb_acc_hi, cb_acc_lo);
    }
    (void)attention_wait_front(ctx, cb_acc_hi, shape->dim_tiles + 1u);
    (void)attention_wait_front(ctx, cb_acc_lo, shape->dim_tiles + 1u);
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_c_hi, 1));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_c_lo, 1));
}

/** out_t = bf16_rne(O_t / l [x sigmoid(gate_t)]), then release every per-descriptor CB. Dst 0 O_t,
 *  2 l, 1 the gate. */
static void normalise_and_emit(ftq_context *ctx, const fta_shape *shape, uint32_t maximum, bool gated)
{
    const uint32_t sum = shape->dim_tiles;
    uint32_t t;

    (void)attention_wait_front(ctx, cb_q, 2u * shape->dim_tiles); /* Q, then the gate or an empty half */
    for (t = 0; t < shape->dim_tiles; t++) {
        attention_copy_init(cb_acc_hi);
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        attention_copy_apply(cb_acc_hi, t, 0);
        attention_copy_apply(cb_acc_lo, t, 1);
        FT_TENSIX_MATH(ft_tensix_math_ikx_init());
        FT_TENSIX_MATH(ft_tensix_math_ikx_add_1_to_0());
        attention_copy_init(cb_acc_hi);
        attention_copy_apply(cb_acc_hi, sum, 2);
        attention_copy_apply(cb_acc_lo, sum, 1);
        FT_TENSIX_MATH(ft_tensix_math_ikx_init());
        FT_TENSIX_MATH(ft_tensix_math_ikx_add_1_to_2());
        if (gated) {
            attention_copy_init(cb_q);
            attention_copy_apply(cb_q, shape->dim_tiles + t, 1);
            FT_TENSIX_MATH(ft_tensix_math_ikx_init());
        }
        FT_TENSIX_MATH(ft_tensix_math_ikx_normalise(gated ? 1 : 0));
        commit_dst_to(ctx, cb_out);
    }
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_acc_hi, sum + 1u));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_acc_lo, sum + 1u));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(maximum, 1));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_qs, shape->dim_tiles));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_q, 2u * shape->dim_tiles));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_r, 1));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_const, kAttnCbConstPages));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_seed, kIkSeedPages));
}

/** Run one descriptor; the two max CBs ping-pong between blocks, cb_m_b holding the sinks first. */
static bool compute_one_attention(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *parameters)
{
    const fik_shape ik = fik_decode(parameters);
    const fta_shape *shape = &ik.base;
    const uint32_t depth = shape->block_tiles * shape->dim_tiles;
    uint32_t maximum = cb_m_a;
    uint32_t previous = cb_m_b;
    uint32_t block;

    if (!fik_shape_is_valid(&ik)) {
        ftq_abort(ctx, kErrBadParameters);
        return false;
    }
    (void)attention_wait_front(ctx, cb_q, shape->dim_tiles);
    (void)attention_wait_front(ctx, cb_r, 1);
    (void)attention_wait_front(ctx, cb_const, kAttnCbConstPages);
    scale_query(ctx, shape);
    seed_from_sinks(ctx, shape, previous);

    for (block = 0; block < shape->blocks; block++) {
        const uint32_t swap = maximum;

        (void)attention_wait_front(ctx, cb_k, depth);
        (void)attention_wait_front(ctx, cb_b, shape->block_tiles);
        score_block(ctx, shape, block);
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_k, depth));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_b, shape->block_tiles));
        (void)attention_wait_front(ctx, cb_s, shape->block_tiles);
        running_max(ctx, shape, maximum, previous);
        exponentiate_block(ctx, shape, maximum);
        rescale_factor(ctx, maximum, previous);
        (void)attention_wait_front(ctx, cb_v, depth);
        accumulate_block(ctx, shape);
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_v, depth));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_s, shape->block_tiles));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(previous, 1));
        maximum = previous;
        previous = swap;
    }
    /* After the loop the final max is in `previous`. */
    normalise_and_emit(ctx, shape, previous, ik.gated);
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
     * SrcA): the unpacker pair is cb_k as A, cb_qs as B. */
    FT_TENSIX_UNPACK(ft_tensix_unpack_hw_configure_ab(
        ft_cb_unpack_src_format[cb_k], ft_cb_unpack_src_format[cb_qs],
        ft_cb_unpack_dst_format[cb_k], ft_cb_unpack_dst_format[cb_qs],
        ft_cb_unpack_tile_face_rows[cb_k], ft_cb_unpack_tile_face_rows[cb_qs],
        ft_cb_unpack_tile_num_faces[cb_k], ft_cb_unpack_tile_num_faces[cb_qs],
        ft_tensix_cb(cb_k)->fifo_page_size, ft_tensix_cb(cb_qs)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_pack_sync_init());
    FT_TENSIX_MATH(ft_tensix_math_hw_configure(ft_cb_unpack_dst_format[cb_k],
                                               ft_cb_unpack_dst_format[cb_qs],
                                               FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_hw_configure(
        ft_cb_pack_src_format[cb_s], ft_cb_pack_dst_format[cb_s],
        ft_tensix_cb(cb_s)->fifo_page_size, ft_cb_pack_tile_num_faces[cb_s],
        ft_cb_pack_partial_face[cb_s], 0 /* relu */, FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_init(ft_cb_pack_src_format[cb_s], ft_cb_pack_tile_face_rows[cb_s],
                                       ft_cb_pack_tile_num_faces[cb_s], 1));
    FT_TENSIX_PACK(ft_tensix_pack_dest_init());
    attention_matmul_init(cb_qs, cb_k, 0u);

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
