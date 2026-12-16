/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file mxfp8_decode_compute.c
 * @brief Compute of the MXFP8 software decode bench (Inkling p150 plan 0.4): per tile, unpack the codes tile
 *   (BFP8_B, cb_codes) into Dst tile 0 and the scale tile (BFP8_B, cb_scales) into Dst tile 1, decode on the SFPU
 *   (ft_tensix_sfpu_mxfp8_decode.h), pack Dst tile 0 into cb_out (bf16, or Float32 by the CB table). Both inputs
 *   are one format, so the unpacker is configured once (nvfp4_decode_compute.c's loop).
 *
 * Compile-time args: 0 cb_codes  1 cb_scales  2 cb_out
 * Runtime args: 0 tiles
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 0.4).
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_cb_formats.h"
#include "ft_tensix_compute.h"
#include "ft_tensix_compute_cb.h"
#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_sfpu_mxfp8_decode.h"
#include "ft_tensix_kernel_args.h"
#ifdef FT_TRISC_MATH
#include "ft_tensix_compute_math.h"
#endif
#ifdef FT_TRISC_UNPACK
#include "ft_tensix_compute_unpack.h"
#endif
#ifdef FT_TRISC_PACK
#include "ft_tensix_compute_pack.h"
#endif

void kernel_main(void)
{
    const uint32_t cb_codes = ft_tensix_compile_time_arg(0);
    const uint32_t cb_scales = ft_tensix_compile_time_arg(1);
    const uint32_t cb_out = ft_tensix_compile_time_arg(2);
    const uint32_t tiles = ft_tensix_runtime_arg(0);

    FT_TENSIX_UNPACK(ft_tensix_unpack_hw_configure_ab(
        ft_cb_unpack_src_format[cb_codes], ft_cb_unpack_src_format[cb_codes], ft_cb_unpack_dst_format[cb_codes],
        ft_cb_unpack_dst_format[cb_codes], ft_cb_unpack_tile_face_rows[cb_codes],
        ft_cb_unpack_tile_face_rows[cb_codes], ft_cb_unpack_tile_num_faces[cb_codes],
        ft_cb_unpack_tile_num_faces[cb_codes], ft_tensix_cb(cb_codes)->fifo_page_size,
        ft_tensix_cb(cb_codes)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_pack_sync_init());
    FT_TENSIX_MATH(ft_tensix_math_hw_configure(ft_cb_unpack_dst_format[cb_codes], ft_cb_unpack_dst_format[cb_codes],
                                               FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_hw_configure(ft_cb_pack_src_format[cb_out], ft_cb_pack_dst_format[cb_out],
                                               ft_tensix_cb(cb_out)->fifo_page_size,
                                               ft_cb_pack_tile_num_faces[cb_out], ft_cb_pack_partial_face[cb_out],
                                               0, FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_init(ft_cb_pack_src_format[cb_out], ft_cb_pack_tile_face_rows[cb_out],
                                       ft_cb_pack_tile_num_faces[cb_out], 1));
    FT_TENSIX_PACK(ft_tensix_pack_dest_init());
    FT_TENSIX_UNPACK(ft_tensix_unpack_a_init(ft_cb_unpack_tile_face_rows[cb_codes],
                                             (uint32_t)ft_cb_unpack_num_face_rows[cb_codes] *
                                                 ft_cb_unpack_num_face_cols[cb_codes]));

    for (uint32_t t = 0; t < tiles; t++) {
        FT_TENSIX_MATH(ft_tensix_math_datacopy_init((uint32_t)ft_cb_unpack_num_face_rows[cb_codes] *
                                                    ft_cb_unpack_num_face_cols[cb_codes]));
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(cb_codes, 1));
        FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb_codes, 0));
        FT_TENSIX_MATH(ft_tensix_math_datacopy(0));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(cb_scales, 1));
        FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb_scales, 0));
        FT_TENSIX_MATH(ft_tensix_math_datacopy(1));
        FT_TENSIX_MATH(ft_tensix_math_mxfp8_decode_tile_init());
        FT_TENSIX_MATH(ft_tensix_math_mxfp8_decode_tile());
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_codes, 1));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_scales, 1));
        FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
        FT_TENSIX_PACK(ft_tensix_compute_cb_reserve_back(cb_out, 1));
        FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
        FT_TENSIX_PACK(ft_tensix_pack_tile(0, cb_out));
        FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
        FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb_out, 1));
    }
}
