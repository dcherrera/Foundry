/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file fpu_probe_compute.c
 * @brief Compute third of the FPU precision probe: for every Float32 tile pair (A from cb_in0,
 *   B from cb_in1) it packs 5 Float32 tiles to cb_out, in this order:
 *     0  A + B          ELWADD, A in SrcA, B in SrcB
 *     1  A * B          ELWMUL, A in SrcA, B in SrcB
 *     2  B * A          ELWMUL, B in SrcA, A in SrcB
 *     3  A              datacopy through SrcA
 *     4  A + B, biased  output 0 with ft_tensix_math_tf32_round_bias_tile applied before the pack
 *   with fp32 Dst at the table's fidelity, so the host can read off how many mantissa bits each
 *   unpack, each FPU result and the pack keep (tests/test_fpu_probe_card.c).
 *
 * Compile-time args: 0 cb_in0, 1 cb_in1, 2 cb_out. Runtime arg 0: tile pairs.
 * Build (the reader and writer are vector_add's; the writer drains 5 tiles a pair):
 *   READER_CTARGS=0,1,4096 COMPUTE_CTARGS=0,1,16 WRITER_CTARGS=16,4096 \
 *     CB_TABLE=kernels/cb_tables/fpu_probe_float32.cbtable \
 *     bash build_tensix_program.sh kernels/vector_add_reader.c kernels/fpu_probe_compute.c \
 *       kernels/vector_add_writer.c programs/fpu_probe
 *
 * @status Added 2026-11-27 (GDN state round bias diagnosis).
 * @issues None
 * @todo None
 */

#include <stdbool.h>
#include <stdint.h>

#include "ft_tensix_cb_formats.h"
#include "ft_tensix_compute.h"
#include "ft_tensix_compute_cb.h"
#include "ft_tensix_kernel_args.h"
#ifdef FT_TRISC_MATH
#include "ft_tensix_compute_math.h"
#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_math_eltwise_sfpu.h"
#include "ft_tensix_sfpu_tf32_round.h"
#endif
#ifdef FT_TRISC_UNPACK
#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_compute_unpack.h"
#endif
#ifdef FT_TRISC_PACK
#include "ft_tensix_compute_pack.h"
#endif

#define CB_IN0 ft_tensix_compile_time_arg(0)
#define CB_IN1 ft_tensix_compile_time_arg(1)
#define CB_OUT ft_tensix_compile_time_arg(2)

#define DST0 0u

#define ADD_WORD FT_BH_ENC_ELWADD(0u, 0u, FT_BH_ELWADD_SRCB_NO_BCAST, 0u, 0u)

static FT_BH_INLINE void probe_hw_startup(void)
{
    FT_TENSIX_UNPACK(ft_tensix_unpack_hw_configure_ab(
        ft_cb_unpack_src_format[CB_IN0], ft_cb_unpack_src_format[CB_IN1],
        ft_cb_unpack_dst_format[CB_IN0], ft_cb_unpack_dst_format[CB_IN1],
        ft_cb_unpack_tile_face_rows[CB_IN0], ft_cb_unpack_tile_face_rows[CB_IN1],
        ft_cb_unpack_tile_num_faces[CB_IN0], ft_cb_unpack_tile_num_faces[CB_IN1],
        ft_tensix_cb(CB_IN0)->fifo_page_size, ft_tensix_cb(CB_IN1)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_pack_sync_init());
    FT_TENSIX_MATH(ft_tensix_math_hw_configure(ft_cb_unpack_dst_format[CB_IN0],
                                               ft_cb_unpack_dst_format[CB_IN1],
                                               FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_hw_configure(
        ft_cb_pack_src_format[CB_OUT], ft_cb_pack_dst_format[CB_OUT],
        ft_tensix_cb(CB_OUT)->fifo_page_size, ft_cb_pack_tile_num_faces[CB_OUT],
        ft_cb_pack_partial_face[CB_OUT], 0, FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_init(ft_cb_pack_src_format[CB_OUT],
                                       ft_cb_pack_tile_face_rows[CB_OUT],
                                       ft_cb_pack_tile_num_faces[CB_OUT], 1));
    FT_TENSIX_PACK(ft_tensix_pack_dest_init());
}

/** Dst tile 0 -> one page of cb_out. */
static void probe_commit(void)
{
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    FT_TENSIX_PACK(ft_tensix_compute_cb_reserve_back(CB_OUT, 1));
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    FT_TENSIX_PACK(ft_tensix_pack_tile(DST0, CB_OUT));
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(CB_OUT, 1));
}

/** a + b into Dst 0; `bias` applies the SFPU round bias before the commit. */
static void probe_add(uint32_t a, uint32_t b, bool bias)
{
    (void)a;
    (void)b;
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_addsub_init(
        ADD_WORD, (uint32_t)ft_cb_unpack_tile_num_faces[CB_IN0],
        (uint32_t)ft_cb_unpack_tile_face_rows[CB_IN0]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_init(ft_cb_unpack_tile_face_rows[CB_IN0],
                                              ft_cb_unpack_num_face_rows[CB_IN0],
                                              ft_cb_unpack_num_face_cols[CB_IN0]));
    FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab(a, b, 0, 0));
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_addsub(DST0));
    if (bias) {
        FT_TENSIX_MATH(ft_tensix_math_tf32_round_bias_tile_init());
        FT_TENSIX_MATH(ft_tensix_math_tf32_round_bias_tile(DST0));
    }
    probe_commit();
}

/** a * b into Dst 0: a in SrcA, b in SrcB. */
static void probe_mul(uint32_t a, uint32_t b)
{
    (void)a;
    (void)b;
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul_init(FT_CB_MATH_FIDELITY,
                                                          ft_cb_unpack_tile_face_rows[CB_IN0]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_init(ft_cb_unpack_tile_face_rows[CB_IN0],
                                              ft_cb_unpack_num_face_rows[CB_IN0],
                                              ft_cb_unpack_num_face_cols[CB_IN0]));
    FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab(a, b, 0, 0));
    FT_TENSIX_MATH(ft_tensix_math_eltwise_binary_mul(
        DST0, (uint32_t)ft_cb_unpack_tile_num_faces[CB_IN0], ft_cb_unpack_tile_face_rows[CB_IN0]));
    probe_commit();
}

/** a through SrcA into Dst 0. */
static void probe_copy(uint32_t a)
{
    (void)a;
    FT_TENSIX_UNPACK(ft_tensix_unpack_a_init(
        ft_cb_unpack_tile_face_rows[CB_IN0],
        (uint32_t)ft_cb_unpack_num_face_rows[CB_IN0] * ft_cb_unpack_num_face_cols[CB_IN0]));
    FT_TENSIX_MATH(ft_tensix_math_datacopy_init((uint32_t)ft_cb_unpack_num_face_rows[CB_IN0] *
                                                ft_cb_unpack_num_face_cols[CB_IN0]));
    FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
    FT_TENSIX_UNPACK(ft_tensix_unpack_a(a, 0));
    FT_TENSIX_MATH(ft_tensix_math_datacopy(DST0));
    probe_commit();
}

void kernel_main(void)
{
    const uint32_t pairs = ft_tensix_runtime_arg(0);

    probe_hw_startup();
    for (uint32_t pair = 0; pair < pairs; pair++) {
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(CB_IN0, 1));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(CB_IN1, 1));
        probe_add(CB_IN0, CB_IN1, false);
        probe_mul(CB_IN0, CB_IN1);
        probe_mul(CB_IN1, CB_IN0);
        probe_copy(CB_IN0);
        probe_add(CB_IN0, CB_IN1, true);
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(CB_IN0, 1));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(CB_IN1, 1));
    }
}
