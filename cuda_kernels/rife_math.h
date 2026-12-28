/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_math.h
 * @brief  The deterministic sigmoid of the frame-interpolation blend (rife_ops.cu).
 *
 * @status None
 * @issues None
 * @todo   None
 */
/*
 * rife_math.h — the deterministic sigmoid of the frame-interpolation blend (rife_ops.cu) and
 * its C reference (cuda/fc_rife_ref.c)
 *
 * Built on encoder_math.h's exp for the same reason as dit_math.h: the CUDA math library and
 * libm differ, so a kernel that calls expf cannot be bit-exact against a C reference. The host
 * build needs -fno-fast-math -ffp-contract=off.
 *
 *   fc_rife_sigmoid(x)   1 / (1 + exp(-x)) in double, rounded once to float.
 */
#ifndef FC_RIFE_MATH_H
#define FC_RIFE_MATH_H

#include "encoder_math.h"

FC_EM_FN float fc_rife_sigmoid(float xf)
{
    double x = (double)xf;
    return (float)FC_EM_DDIV(1.0, FC_EM_DADD(1.0, fc_em_exp(-x)));
}

#endif /* FC_RIFE_MATH_H */
