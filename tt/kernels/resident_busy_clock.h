/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file resident_busy_clock.h
 * @brief The card-busy clock a residency's writer keeps in control words 12-15 (resident_matmul_writer.c's M1 clock,
 *   for writers that had none): 12 the last end stamp (wall clock, raw), 13 busy cycles >> 4, 14 idle cycles >> 4
 *   between descriptors (and before a descriptor's S2 precondition was met), 15 descriptors. One writer per word: the
 *   writer alone stores them; a host reads deltas, so the 32-bit wrap never bites. Data and completion unchanged.
 * @status New 2026-12-29 (Inkling p150: the visit census, plan 5.4a).
 * @issues None
 * @todo None
 */
#ifndef RESIDENT_BUSY_CLOCK_H
#define RESIDENT_BUSY_CLOCK_H

#include <stdint.h>

#include "resident_precondition_protocol.h"
#include "resident_queue_protocol.h"

/** At pickup: the gap since the last end goes to idle. Returns the busy start. */
FTQ_INLINE uint32_t ftq_busy_pickup(ftq_context *ctx)
{
    const uint32_t now = ft_bh_wall_clock_low();

    if (ctx->control[15] != 0u)
        ctx->control[14] += (now - ctx->control[12]) >> 4;
    return now;
}

/** Before the completion is published (ctx->cursor already past the descriptor): a wait for its S2 precondition goes
 *  to idle, the rest to busy. */
FTQ_INLINE void ftq_busy_publish(ftq_context *ctx, uint32_t started)
{
    const volatile FTQ_L1_PTR uint32_t *stamps =
        (const volatile FTQ_L1_PTR uint32_t *)(uintptr_t)((uint32_t)(uintptr_t)ctx->control + (uint32_t)kPreStampOffset);
    const uint32_t met = stamps[(ctx->cursor - 1u) & ((uint32_t)kPreStampSlots - 1u)];
    const uint32_t now = ft_bh_wall_clock_low();

    if ((int32_t)(met - started) > 0) {
        ctx->control[14] += (met - started) >> 4;
        started = met;
    }
    ctx->control[13] += (now - started) >> 4;
    ctx->control[12] = now;
    ctx->control[15] += 1u;
}

#endif /* RESIDENT_BUSY_CLOCK_H */
