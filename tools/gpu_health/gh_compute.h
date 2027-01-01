/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_compute.h
 * @brief Compute checks: SGEMM (cuBLAS), Foundry's Q8_0 matvec and softmax against a CPU
 *        reference in double on fixed seeds, each repeated and required to be bit-identical
 *        across reps; an optional SGEMM burn that keeps the die busy and checks every result.
 *
 * Bars: each element's |gpu - ref| over a forward-error bound (n * 2^-24 * sum|terms| for the
 * dot products, a per-element relative bound for softmax). max_err <= 1 passes.
 *
 * @status complete
 * @issues none
 * @todo none
 */

#ifndef GH_COMPUTE_H
#define GH_COMPUTE_H

#include "cuda/fc_cuda.h"
#include "gh_report.h"

/* Run the checks into r->comp. burn_s > 0 adds the SGEMM burn. 0, or -1 (r->error). */
int gh_compute_run(fc_cuda_ctx *ctx, uint32_t seed, int reps, double burn_s, gh_report *r);

#endif /* GH_COMPUTE_H */
