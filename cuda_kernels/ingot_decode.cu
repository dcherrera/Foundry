/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_decode.cu
 * @brief  Ingot's decode kernels, embedded in fc_cuda_ptx.h as FC_PTX_INGOT_DECODE
 *         (fc_ptx_ingot_decode) so a loader on fc_cuda decodes .ingot tensors on a die without a PTX
 *         file. The kernels live in the Ingot submodule: third_party/ingot/ingot/cuda/ingot_cuda_kernels.cu.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../third_party/ingot/ingot/cuda/ingot_cuda_kernels.cu"
