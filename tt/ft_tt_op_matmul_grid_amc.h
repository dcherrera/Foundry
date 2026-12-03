/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_op_matmul_grid_amc.h
 * @brief The HOST half of the prefill grid's pipelined A-multicast (program `rtriad_grid_amc`,
 *   kernels/resident_matmul_amc_protocol.h): which grid cores form a group, each core's
 *   runtime-arg tail, and the pre-launch reset of the words the protocol counts in.
 *
 * GROUPS ARE ROW RUNS. A multicast writes every node of a closed box, and Blackhole's Tensix
 *   columns are NoC x 1..7 and 10..16, so a box may not cross x = 8..9. The grid's cores are
 *   cut into runs of consecutive x on one y, each run into ceil(run / max_group) balanced
 *   pieces; a piece's leftmost core leads, the rest receive, and the existing partition
 *   (ft_tt_group_broadcast_partition.h) sends them at most four destinations a packet. A
 *   piece of one core is SOLO: it reads its own A, as every grid core does today.
 *
 * L1. The arrival and counter words are the cooperative ones (ft_tt_op_matmul_cooperative.h);
 *   the AMC words sit after them in the same unowned gap below the CB arena: the descriptor
 *   tag and its staging word, and one ready word per receiver on the leader.
 *
 * @status New (plan 3F.7 / U.3). Off hardware except the reset writes.
 * @issues None
 * @todo None
 */
#ifndef FT_TT_OP_MATMUL_GRID_AMC_H
#define FT_TT_OP_MATMUL_GRID_AMC_H

#include <stdint.h>

#include "ft_tt_coord.h"
#include "ft_tt_launch.h"
#include "ft_tt_op_matmul_resident_multicast.h"
#include "kernels/resident_matmul_amc_protocol.h"

/** Grid cores one plan describes (Pantheon's grid holds at most 128, U.3 full grid). */
#define FT_TT_GRID_AMC_MAX_CORES 128u
/** Groups one plan holds: 128 cores in groups of at least two. */
#define FT_TT_GRID_AMC_MAX_GROUPS 64u
/** A core in no group (a run's leftover single core, or past the plan). */
#define FT_TT_GRID_AMC_SOLO 0xFFFFFFFFu

/** Offsets of the AMC words from FT_TT_OP_COOP_CONTROL_BASE (the cooperative words end at
 *  0x80). The ready array holds FT_TT_RESIDENT_AMC_MAX_RECEIVERS words. */
#define FT_TT_GRID_AMC_TAG_OFFSET 0x080u
#define FT_TT_GRID_AMC_TAG_STAGING_OFFSET 0x090u
#define FT_TT_GRID_AMC_READY_OFFSET 0x100u

/** Every grid core's group, its place in it, and each group's multicast plan. */
typedef struct ft_tt_grid_amc_plan {
    uint32_t core_count;
    uint32_t group_count;
    uint32_t group_of[FT_TT_GRID_AMC_MAX_CORES]; /**< FT_TT_GRID_AMC_SOLO or a group index */
    uint32_t place[FT_TT_GRID_AMC_MAX_CORES];    /**< index in the group's plan; 0 leads */
    ft_tt_op_matmul_resident_multicast group[FT_TT_GRID_AMC_MAX_GROUPS];
} ft_tt_grid_amc_plan;

/** Where the descriptor tag lands on every member. */
uint32_t ft_tt_grid_amc_tag_address(void);
/** The leader's staged tag. */
uint32_t ft_tt_grid_amc_tag_staging_address(void);
/** The leader's first ready word (receiver i at + i * FT_TT_RESIDENT_AMC_READY_STRIDE). */
uint32_t ft_tt_grid_amc_ready_address(void);

/**
 * Group the grid's cores.
 *
 * @param cores       TRANSLATED coordinates, grid index order
 * @param core_count  1..FT_TT_GRID_AMC_MAX_CORES
 * @param max_group   most cores a group holds, 2..1 + FT_TT_RESIDENT_AMC_MAX_RECEIVERS
 * @param spin_limit  a rendezvous wait's bound (never 0)
 * @param out         written only on success
 * @return FT_TT_OK; FT_TT_EINVAL for a NULL or out-of-range argument; the partition's error
 *         for a group it cannot send to
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: no (logs on failure)
 */
int ft_tt_grid_amc_plan_build(const ft_tt_noc_coord *cores, uint32_t core_count,
                              uint32_t max_group, uint32_t spin_limit, ft_tt_grid_amc_plan *out);

/**
 * Grow a plan: group cores [plan->core_count, core_count) among THEMSELVES (row runs, as
 * ft_tt_grid_amc_plan_build()) and append those groups. The plan's cores keep their groups and
 * places, so cores already running with their args are untouched (a grid extend).
 *
 * @param cores       TRANSLATED coordinates of every grid core, grid index order
 * @param core_count  plan->core_count + 1 .. FT_TT_GRID_AMC_MAX_CORES
 * @return FT_TT_OK; FT_TT_EINVAL out of range; the partition's error. `plan` is changed only
 *         on success.
 *
 * Thread-safe: no    Reentrant: no    Signal-safe: no (logs on failure)
 */
int ft_tt_grid_amc_plan_append(const ft_tt_noc_coord *cores, uint32_t core_count,
                               uint32_t max_group, uint32_t spin_limit, ft_tt_grid_amc_plan *plan);

/**
 * Shrink a plan to its first `core_count` cores (a grid retract): the cores past it and their
 * groups go. FT_TT_EINVAL, plan unchanged, if a kept group holds a dropped core.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
int ft_tt_grid_amc_plan_truncate(ft_tt_grid_amc_plan *plan, uint32_t core_count);

/**
 * Fill grid core `core`'s reader tail, args kArgCoopRole..kArgAmcReceiverIndex, beside the
 * queue's ten words already in `out_args`. A SOLO core gets zeroes (role SOLO).
 *
 * @return FT_TT_OK or FT_TT_EINVAL
 */
int ft_tt_grid_amc_args(const ft_tt_grid_amc_plan *plan, uint32_t core,
                        uint32_t out_args[kArgAmcCount]);

/**
 * Zero grid core `core`'s own protocol words before its launch: the arrival and tag words on
 * every member; on a leader also the counter, the staged tag and every receiver's ready word.
 * Called on every arm: the kernel's counters restart at zero, and a stale word would satisfy a
 * first wait. Nothing for a SOLO core.
 *
 * @return FT_TT_OK, FT_TT_EINVAL, or the first failing write's code
 */
int ft_tt_grid_amc_reset_core(const ft_tt_noc_access *noc, const ft_tt_grid_amc_plan *plan,
                              uint32_t core);

#endif /* FT_TT_OP_MATMUL_GRID_AMC_H */
