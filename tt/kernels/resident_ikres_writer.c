/* SPDX-License-Identifier: AGPL-3.0-or-later */
/**
 * @file resident_ikres_writer.c
 * @brief Writer third of the Inkling residual-stream program (`ikres`, resident_ikres_protocol.h): completion only.
 *   The reader does every DRAM read and write of a descriptor (so the next one's reads see this one's writes); this
 *   processor publishes each descriptor's completion once the reader has finished it (resident_ikattn_writer.c's
 *   publishing, without its scatter).
 *
 * Compile-time args: 0 unused  1 tile size in bytes  2 wait mode
 * Runtime args: the ten of resident_queue_protocol.h, identical on all five processors
 *
 * @status New 2026-12-24 (Inkling p150: the residual stream on the card).
 * @issues None
 * @todo None
 */

#include <stdbool.h>
#include <stdint.h>

#include "ft_tensix_dataflow.h"
#include "resident_busy_clock.h"
#include "resident_group_pull.h"
#include "resident_queue_protocol.h"

void kernel_main(void)
{
    ftq_context ctx;
    uint32_t completed;
    bool running = true;

    ftq_context_init(&ctx);
    ftq_status_set(&ctx, kStateBoot);

    if (!ftq_check_control(&ctx)) {
        ftq_status_set(&ctx, kStateExit);
        return;
    }

    completed = ctx.control[kFieldCompletedCount];
    ctx.cursor = completed;

    while (running) {
        if (!ftq_wait_for_work(&ctx, kFieldHead))
            break;

        ctx.aborting = false;
        ftq_status_set(&ctx, kStateExec);
        const uint32_t busy_started = ftq_busy_pickup(&ctx);

        volatile FTQ_L1_PTR uint32_t *descriptor = ftq_descriptor(&ctx);
        const uint32_t opcode = descriptor[kDescOpcode];
        const uint32_t token = descriptor[kDescToken];
        const uint32_t group_sequence = descriptor[kDescA5];

        ftq_status_opcode(&ctx, opcode);
        if (opcode == kOpStop)
            running = false;

        // The reader must have finished this descriptor (its writes barriered) before its completion is published.
        if (!ftq_wait_until_reaches(&ctx, kFieldTail, ctx.cursor + 1u)) {
            running = false;
            continue;
        }

        ctx.cursor++;
        ctx.control[kFieldGroupDone] = group_sequence;
        ftq_busy_publish(&ctx, busy_started); /* control words 12-15 (resident_busy_clock.h) */
        // Token before count: a host that sees the count is entitled to trust the token it reads next.
        ctx.control[kFieldCompletedToken] = token;
        ctx.control[kFieldCompletedCount] = ++completed;
        ftq_group_post(&ctx, group_sequence, token);
    }

    ftq_status_set(&ctx, kStateExit);
}
