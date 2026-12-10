/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   moe_q80h.cu
 * @brief  The Q8_0 expert kernels over the half-scale super-block ([8 x f16 d][256 x s8 q],
 *         272 B: the file's bytes), as their own module.
 *
 * Same source as moe_expert_group.cu (FC_Q80_SB_HALF, FC_MOE_Q80_ONLY): the same kernel
 * names and the same arithmetic, so a Q8_0 expert gives the bits of the 288-B layout with
 * 5.6% fewer device bytes. A context loads this module only when asked
 * (fc_moe_q80h_available_ctx).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#define FC_Q80_SB_HALF 1
#define FC_MOE_Q80_ONLY 1
#include "moe_expert_group.cu"
