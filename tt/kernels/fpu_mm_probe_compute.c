/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file fpu_mm_probe_compute.c
 * @brief Compute third of the MVMUL inner-sum probe: for every bf16 tile pair (in0 from cb_in0, in1 from cb_in1) it
 *   packs 2 Float32 tiles to cb_out, in this order:
 *     0  in0 . in1           one 32x32x32 matmul onto a clear Dst (in0 feeds SrcB, in1 SrcA, as ikattn's)
 *     1  in1 + in0 . in1     in1 copied into Dst through SrcA first, then the same matmul onto it
 *   with fp32 Dst at HiFi4 (fpu_mm_probe.cbtable), so the host can read off how MVMUL forms its 16-term sums and adds
 *   them to Dst (tests/ft_tt_fpu_mm_probe.h).
 *
 * Compile-time args: 0 cb_in0, 1 cb_in1, 2 cb_out. Runtime arg 0: tile pairs.
 * Build (the reader and writer are vector_add's; the writer drains 2 tiles a pair):
 *   READER_CTARGS=0,1,2048 COMPUTE_CTARGS=0,1,16 WRITER_CTARGS=16,4096 \
 *     CB_TABLE=kernels/cb_tables/fpu_mm_probe.cbtable \
 *     bash build_tensix_program.sh kernels/vector_add_reader.c kernels/fpu_mm_probe_compute.c \
 *       kernels/vector_add_writer.c programs/fpu_mm_probe
 *
 * @status Added 2026-12-24 (Inkling p150 build 17: does ikattn's FPU keep fp32 sums).
 * @issues None
 * @todo None
 */

#include <stdbool.h>
#include <stdint.h>

#include "ft_tensix_cb_formats.h"
#include "ft_tensix_compute.h"
#include "ft_tensix_compute_cb.h"
#include "ft_tensix_compute_matmul.h"
#include "ft_tensix_kernel_args.h"
#ifdef FT_TRISC_MATH
#include "ft_tensix_compute_math.h"
#include "ft_tensix_compute_sfpu.h"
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

#ifdef FT_TRISC_MATH
#define MATMUL_HIGH_FIDELITY (FT_CB_MATH_FIDELITY != 0)
#define MATMUL_INNER_LOOPS (MATMUL_HIGH_FIDELITY ? (uint32_t)FT_CB_MATH_FIDELITY : 1u)
#define MATMUL_FIDELITY_INCREMENT (MATMUL_HIGH_FIDELITY ? 1u : 0u)
#endif

static FT_BH_INLINE void probe_hw_startup(void)
{
    /* the source order of the matmul: in1 as A, in0 as B (resident_ikattn_compute.c's) */
    FT_TENSIX_UNPACK(ft_tensix_unpack_hw_configure_ab(
        ft_cb_unpack_src_format[CB_IN1], ft_cb_unpack_src_format[CB_IN0],
        ft_cb_unpack_dst_format[CB_IN1], ft_cb_unpack_dst_format[CB_IN0],
        ft_cb_unpack_tile_face_rows[CB_IN1], ft_cb_unpack_tile_face_rows[CB_IN0],
        ft_cb_unpack_tile_num_faces[CB_IN1], ft_cb_unpack_tile_num_faces[CB_IN0],
        ft_tensix_cb(CB_IN1)->fifo_page_size, ft_tensix_cb(CB_IN0)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_pack_sync_init());
    FT_TENSIX_MATH(ft_tensix_math_hw_configure(ft_cb_unpack_dst_format[CB_IN1],
                                               ft_cb_unpack_dst_format[CB_IN0],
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

/** Dst 0 += in0 . in1 (ikattn's attention_matmul_init / _apply, no transpose). */
static void probe_matmul(void)
{
    FT_TENSIX_MATH(ft_tensix_math_matmul_init(0u, MATMUL_FIDELITY_INCREMENT, MATMUL_INNER_LOOPS,
                                              MATMUL_HIGH_FIDELITY));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul_init(
        0u,
        (uint32_t)ft_cb_unpack_tile_num_faces[CB_IN1] * ft_cb_unpack_tile_face_rows[CB_IN1] * FT_TENSIX_FACE_C_DIM -
            1u,
        (uint32_t)ft_cb_unpack_tile_num_faces[CB_IN0] * ft_cb_unpack_tile_face_rows[CB_IN0] * FT_TENSIX_FACE_C_DIM -
            1u,
        1u));
    FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul(CB_IN0, CB_IN1, 0, 0, 1));
    FT_TENSIX_MATH(ft_tensix_math_matmul(DST0));
}

/** in1 through SrcA into Dst 0. */
static void probe_copy_in1(void)
{
    FT_TENSIX_UNPACK(ft_tensix_unpack_a_init(
        ft_cb_unpack_tile_face_rows[CB_IN1],
        (uint32_t)ft_cb_unpack_num_face_rows[CB_IN1] * ft_cb_unpack_num_face_cols[CB_IN1]));
    FT_TENSIX_MATH(ft_tensix_math_datacopy_init((uint32_t)ft_cb_unpack_num_face_rows[CB_IN1] *
                                                ft_cb_unpack_num_face_cols[CB_IN1]));
    FT_TENSIX_UNPACK(ft_tensix_unpack_a(CB_IN1, 0));
    FT_TENSIX_MATH(ft_tensix_math_datacopy(DST0));
}

void kernel_main(void)
{
    const uint32_t pairs = ft_tensix_runtime_arg(0);

    probe_hw_startup();
    for (uint32_t pair = 0; pair < pairs; pair++) {
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(CB_IN0, 1));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(CB_IN1, 1));
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        probe_matmul();
        probe_commit();
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        probe_copy_in1();
        probe_matmul();
        probe_commit();
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(CB_IN0, 1));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(CB_IN1, 1));
    }
}
