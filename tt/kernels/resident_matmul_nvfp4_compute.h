/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file resident_matmul_nvfp4_compute.h
 * @brief The compute half of the NVFP4 expert matmul (`rtriad_nvfp4`, Inkling p150 plan 1.1, spec §15):
 *   resident_matmul_compute.c built with `-DFT_RTRIAD_MOE=1 -DFT_RTRIAD_NVFP4=1`. Included by that file only.
 *
 * PER COLUMN-BLOCK PASS, TWO PHASES, BECAUSE THEY CANNOT SHARE DST. The matmul holds one fp32 Dst section
 * for the whole K loop; an R1 decode (ft_tensix_sfpu_nvfp4_decode.h) needs a packed section of its own.
 *   D: the pass's Kt x NB weight tiles, block by block as the reader pushes them (codes in cb_in1, scales
 *      in FTNV_CB_SCALES, the 0.3 bench's decode_tile per tile), each packed bf16 into FTNV_CB_W. A ragged
 *      last block decodes its real columns and pushes pad pages for the rest, so every block keeps the
 *      reader's `depth * NB` chunk.
 *   M: the stock K loop of resident_matmul_compute.c over FTNV_CB_W with the SrcA in-face transpose (the
 *      weights are IN tiles: rows = output, columns = K; spec §4), one Dst section, MVMULs in the same order
 *      as the stock bf16 rtriad over host-transposed tiles. That is what makes G2 a byte comparison.
 * FTNV_CB_W must hold a whole pass (Kt * NB pages): M pops what D pushed. The reader pushes a pass's B
 * blocks before its A blocks, so CB_IN0 needs only its two chunks (resident_matmul_reader.c NVFP4 path).
 *
 * Rule 1-3 of resident_matmul_compute.c hold: trip counts come from the descriptor only; every unpack,
 * MVMUL, pop, Dst handshake and push is issued even while aborting.
 *
 * Fixed CB indices (the CB table is matmul_nvfp4.cbtable): 0 activation, 1 codes (compile-time arg 1),
 * 2 scales, 3 decoded weights, 16 output; 4 / 5 the MXFP8 codes and scales.
 *
 * MXFP8 (plan 1.3, column-block word bit FT_TT_MXFP8_FLAG): phase D reads cb 4 / cb 5 (Bfp8_b) and decodes
 * with the plan 0.4 software decode (ft_tensix_sfpu_mxfp8_decode.h) into the same FTNV_CB_W; phase M, the
 * EPILOGUE and the pack are the NVFP4 ones. Phase D reconfigures SrcA for its codes CB every pass, so a
 * residency may mix NVFP4 and MXFP8 descriptors.
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 1.1).
 * @issues None
 * @todo None
 */
#ifndef RESIDENT_MATMUL_NVFP4_COMPUTE_H
#define RESIDENT_MATMUL_NVFP4_COMPUTE_H

#include <stdint.h>

#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_sfpu_inkling_swiglu.h"
#include "ft_tensix_sfpu_mxfp8_decode.h"
#include "ft_tensix_sfpu_nvfp4_decode.h"

#include "resident_matmul_moe_protocol.h"

#define FTNV_CB_SCALES FT_TT_NVFP4_CB_SCALES
#define FTNV_CB_W FT_TT_NVFP4_CB_W

#ifdef FT_TRISC_PACK
/**
 * Point the packer at `cb`'s format. The triad configures it once for the output CB; the decode packs bf16
 * pages into FTNV_CB_W, so an output CB of another format (the Float32 control of plan 1.2's gate,
 * matmul_nvfp4_f32out.cbtable) switches around every decode pass. Waits for the packer to go idle first.
 * When the two formats agree (every shipped table) the callers' condition is false at compile time.
 */
static void ftnv_pack_format(uint32_t cb)
{
    FT_BH_TTINSN_STALLWAIT(FT_BH_STALLWAIT_BLOCK_CFG, FT_BH_STALLWAIT_COND_PACK);
    ft_tensix_pack_hw_configure(ft_cb_pack_src_format[cb], ft_cb_pack_dst_format[cb], ft_tensix_cb(cb)->fifo_page_size,
                                ft_cb_pack_tile_num_faces[cb], ft_cb_pack_partial_face[cb], 0 /*relu_config*/,
                                FT_CB_DST_ACCUM_FP32);
    ft_tensix_pack_init(ft_cb_pack_src_format[cb], ft_cb_pack_tile_face_rows[cb], ft_cb_pack_tile_num_faces[cb],
                        1 /*num_tiles*/);
}
#endif

/** The output CB and FTNV_CB_W pack alike (the shipped case: no switch). PACK thread only. */
#define FTNV_PACK_SAME(cb_out) (ft_cb_pack_dst_format[cb_out] == ft_cb_pack_dst_format[FTNV_CB_W])

/** Decode tile `index` of the waited codes / scales chunk (NVFP4, or MXFP8 when `mx`) into the next page of
 *  FTNV_CB_W. */
static void ftnv_decode_tile(ftq_context *ctx, uint32_t cb_codes, uint32_t cb_scales, bool mx, uint32_t index,
                             uint32_t wait_mode)
{
    (void)cb_codes; /* each thread uses only some arguments */
    (void)cb_scales;
    (void)mx;
    (void)index;
    FT_TENSIX_MATH(ft_tensix_math_datacopy_init((uint32_t)ft_cb_unpack_num_face_rows[cb_codes] *
                                                ft_cb_unpack_num_face_cols[cb_codes]));
    FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
    FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb_codes, index));
    FT_TENSIX_MATH(ft_tensix_math_datacopy(0));
    FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb_scales, index));
    FT_TENSIX_MATH(ft_tensix_math_datacopy(1));
    if (mx) {
        FT_TENSIX_MATH(ft_tensix_math_mxfp8_decode_tile_init());
        FT_TENSIX_MATH(ft_tensix_math_mxfp8_decode_tile());
    } else {
        FT_TENSIX_MATH(ft_tensix_math_nvfp4_decode_tile_init());
        FT_TENSIX_MATH(ft_tensix_math_nvfp4_decode_tile());
    }
    FT_TENSIX_MATH(ftmm_math_dest_section_done());
    (void)ftq_cb_reserve_back_stoppable(ctx, (int32_t)FTNV_CB_W, 1, wait_mode);
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    FT_TENSIX_PACK(ft_tensix_pack_tile(0, FTNV_CB_W));
    FT_TENSIX_PACK(ftmm_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(FTNV_CB_W, 1));
}

/** Phase D of one pass: every K block's `columns * depth` real tiles decoded, pad pages after. */
static void ftnv_decode_pass(ftq_context *ctx, bool mx, uint32_t cb_in1, uint32_t tile_inner, uint32_t depth,
                             uint32_t column_block, uint32_t columns, uint32_t wait_mode)
{
    const uint32_t chunk = depth * column_block;
    const uint32_t cb_codes = mx ? FT_TT_MXFP8_CB_CODES : cb_in1;
    const uint32_t cb_scales = mx ? FT_TT_MXFP8_CB_SCALES : FTNV_CB_SCALES;

    FT_TENSIX_UNPACK(ft_tensix_unpack_reconfigure_srca_format(ft_cb_unpack_src_format[cb_codes],
                                                              ft_cb_unpack_dst_format[cb_codes],
                                                              ft_tensix_cb(cb_codes)->fifo_page_size));
    FT_TENSIX_UNPACK(ft_tensix_unpack_a_init(ft_cb_unpack_tile_face_rows[cb_codes],
                                             (uint32_t)ft_cb_unpack_num_face_rows[cb_codes] *
                                                 ft_cb_unpack_num_face_cols[cb_codes]));
    for (uint32_t kt = 0; kt < tile_inner; kt += depth) {
        (void)ftq_cb_wait_front_stoppable(ctx, (int32_t)cb_codes, (int32_t)chunk, wait_mode);
        (void)ftq_cb_wait_front_stoppable(ctx, (int32_t)cb_scales, (int32_t)chunk, wait_mode);
        for (uint32_t t = 0; t < columns * depth; t++)
            ftnv_decode_tile(ctx, cb_codes, cb_scales, mx, t, wait_mode);
        for (uint32_t t = columns * depth; t < chunk; t++) {
            (void)ftq_cb_reserve_back_stoppable(ctx, (int32_t)FTNV_CB_W, 1, wait_mode);
            FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(FTNV_CB_W, 1));
        }
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_codes, chunk));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_scales, chunk));
    }
}

/** Put SrcA back on the decoded weights and both matmul MOPs on the transposed weight operand. */
static void ftnv_matmul_restore(uint32_t cb_in0, uint32_t depth, uint32_t column_block, uint32_t transpose)
{
    (void)cb_in0; /* each thread uses only some arguments */
    (void)depth;
    (void)column_block;
    (void)transpose;
    FT_TENSIX_UNPACK(ft_tensix_unpack_reconfigure_srca_format(ft_cb_unpack_src_format[FTNV_CB_W],
                                                              ft_cb_unpack_dst_format[FTNV_CB_W],
                                                              ft_tensix_cb(FTNV_CB_W)->fifo_page_size));
    FT_TENSIX_UNPACK(if (column_block > 1u) ft_tensix_unpack_matmul_set_srca_tile_stride(
                         depth * ft_tensix_cb(FTNV_CB_W)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_matmul_init(transpose, MATMUL_FIDELITY_INCREMENT, MATMUL_INNER_LOOPS,
                                              MATMUL_HIGH_FIDELITY));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul_init(
        transpose,
        (uint32_t)ft_cb_unpack_tile_num_faces[FTNV_CB_W] * ft_cb_unpack_tile_face_rows[FTNV_CB_W] *
                FT_TENSIX_FACE_C_DIM - 1u,
        (uint32_t)ft_cb_unpack_tile_num_faces[cb_in0] * ft_cb_unpack_tile_face_rows[cb_in0] * FT_TENSIX_FACE_C_DIM -
            1u,
        1u /*kt_dim*/));
}

#ifdef FT_TRISC_MATH
/**
 * The EPILOGUE over the pass's fp32 Dst section (row 0, `columns` tiles = columns / 2 pairs): T from the
 * reader's ring slot of this descriptor, then act into each pair's gate tile. Runs after the K loop's last
 * MVMUL (the SFPU start waits on the FPU) and before the section is handed to the packer.
 */
static void ftnv_epilogue(ftq_context *ctx, uint32_t columns, uint32_t probe)
{
    const volatile uint32_t *ring = (const volatile uint32_t *)(uintptr_t)((uint32_t)(uintptr_t)ctx->control +
                                                                         (uint32_t)FT_TT_NVFP4_T_RING_OFFSET);
    uint32_t t_bits;

    ft_bh_l1_cache_invalidate();
    t_bits = ring[ctx->cursor & FT_TT_NVFP4_T_RING_MASK];
    ft_tensix_math_inkling_swiglu_init();
    for (uint32_t pair = 0u; pair + 1u < columns; pair += 2u)
        ft_tensix_math_inkling_swiglu_tile(DST_REGISTER + pair, t_bits, probe);
}
#endif

/**
 * One NVFP4 expert descriptor. Word 13 bit 30 (FT_TT_NVFP4_FLAG_NO_TRANSPOSE) is the ORIENTATION red: the
 * decoded IN tiles go to SrcA untransposed, so the product is act x W instead of act x W^T and must DIFFER.
 */
static void compute_one_nvfp4(ftq_context *ctx, volatile FTQ_L1_PTR uint32_t *parameters, uint32_t cb_in0,
                              uint32_t cb_in1, uint32_t cb_out, uint32_t wait_mode)
{
    const uint32_t tile_rows = parameters[kMatmulTileRows];
    const uint32_t tile_inner = parameters[kMatmulTileInner];
    const uint32_t tile_cols = parameters[kMatmulTileCols];
    const uint32_t requested_depth = parameters[kMatmulDepth];
    const uint32_t block_word = parameters[kMatmulColumnBlock];
    const uint32_t depth = (requested_depth > 0u && tile_inner % requested_depth == 0u) ? requested_depth : 1u;
    const uint32_t column_block = ftmm_column_block(block_word);
    const uint32_t row_block = ftmm_row_block(block_word);
    const uint32_t chunk = depth * column_block;
    const uint32_t a_chunk = depth * row_block;
    const uint32_t transpose = (parameters[kMatmulBNMajor] & FT_TT_NVFP4_FLAG_NO_TRANSPOSE) != 0u ? 0u : 1u;
    /* EPILOGUE (plan 1.2): pairs (g_j, u_j) -> act_j, one bf16 tile a pair; the reader refuses other shapes. */
    const bool pairs = (block_word & FT_TT_NVFP4_SWIGLU) != 0u;
    const bool mx = (block_word & FT_TT_MXFP8_FLAG) != 0u;

    for (uint32_t mt = 0; mt < tile_rows; mt += row_block) {
        const uint32_t rows = (tile_rows - mt) < row_block ? (tile_rows - mt) : row_block;

        for (uint32_t nt = 0; nt < tile_cols; nt += column_block) {
            const uint32_t columns = (tile_cols - nt) < column_block ? (tile_cols - nt) : column_block;

            FT_TENSIX_PACK(if (!FTNV_PACK_SAME(cb_out)) ftnv_pack_format(FTNV_CB_W));
            ftnv_decode_pass(ctx, mx, cb_in1, tile_inner, depth, column_block, columns, wait_mode);
            FT_TENSIX_PACK(if (!FTNV_PACK_SAME(cb_out)) ftnv_pack_format(cb_out));
            ftnv_matmul_restore(cb_in0, depth, column_block, transpose);

            FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
            for (uint32_t kt = 0; kt < tile_inner; kt += depth) {
                (void)ftq_cb_wait_front_stoppable(ctx, (int32_t)cb_in0, (int32_t)a_chunk, wait_mode);
                (void)ftq_cb_wait_front_stoppable(ctx, (int32_t)FTNV_CB_W, (int32_t)chunk, wait_mode);
                for (uint32_t step = 0; step < depth; step++) {
                    for (uint32_t row = 0; row < rows; row++) {
                        FT_TENSIX_UNPACK(
                            ft_tensix_unpack_ab_matmul(cb_in0, FTNV_CB_W, row * depth + step, step, columns));
                        FT_TENSIX_MATH(ft_tensix_math_matmul_block(DST_REGISTER + row * columns, columns));
                    }
                }
                FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_in0, a_chunk));
                FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(FTNV_CB_W, chunk));
            }
            if (pairs) {
                FT_TENSIX_MATH(ftnv_epilogue(ctx, columns, (block_word & FT_TT_NVFP4_PROBE_MAD) != 0u ? 1u : 0u));
            }
            FT_TENSIX_MATH(ftmm_math_dest_section_done());

            FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
            for (uint32_t row = 0; row < rows; row++) {
                for (uint32_t column = 0; column < columns; column += pairs ? 2u : 1u) {
                    (void)ftq_cb_reserve_back_stoppable(ctx, (int32_t)cb_out, 1, wait_mode);
                    FT_TENSIX_PACK(ft_tensix_pack_tile(DST_REGISTER + row * columns + column, cb_out));
                    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb_out, 1));
                }
            }
            FT_TENSIX_PACK(ftmm_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
        }
    }
}

#endif /* RESIDENT_MATMUL_NVFP4_COMPUTE_H */
