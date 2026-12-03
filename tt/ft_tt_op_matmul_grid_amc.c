/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_op_matmul_grid_amc.c
 * @brief Implementation of ft_tt_op_matmul_grid_amc.h.
 *
 * @status New (plan 3F.7 / U.3).
 * @issues None
 * @todo None
 */

#include "ft_tt_op_matmul_grid_amc.h"

#include "ft_tt_device.h"
#include "ft_tt_op_matmul_cooperative.h"

/* C99: a negative array size is the compile-time refusal. */
#define GRID_AMC_STATIC_ASSERT(cond, tag) typedef char ft_tt_grid_amc_assert_##tag[(cond) ? 1 : -1]

/* The AMC words overlap neither the cooperative ones nor each other... */
GRID_AMC_STATIC_ASSERT(FT_TT_GRID_AMC_TAG_OFFSET >= FT_TT_OP_COOP_CONTROL_BYTES &&
                           FT_TT_GRID_AMC_READY_OFFSET >= FT_TT_GRID_AMC_TAG_STAGING_OFFSET + 16u,
                       words_disjoint);
/* ...and stop short of the CB arena. */
GRID_AMC_STATIC_ASSERT(FT_TT_OP_COOP_CONTROL_BASE + FT_TT_GRID_AMC_READY_OFFSET +
                               FT_TT_RESIDENT_AMC_MAX_RECEIVERS * FT_TT_RESIDENT_AMC_READY_STRIDE <=
                           FT_TT_OP_CB_ARENA_BASE,
                       below_cb_arena);

uint32_t ft_tt_grid_amc_tag_address(void)
{
    return FT_TT_OP_COOP_CONTROL_BASE + FT_TT_GRID_AMC_TAG_OFFSET;
}

uint32_t ft_tt_grid_amc_tag_staging_address(void)
{
    return FT_TT_OP_COOP_CONTROL_BASE + FT_TT_GRID_AMC_TAG_STAGING_OFFSET;
}

uint32_t ft_tt_grid_amc_ready_address(void)
{
    return FT_TT_OP_COOP_CONTROL_BASE + FT_TT_GRID_AMC_READY_OFFSET;
}

/** Grid indices sorted by (y, x): insertion sort, at most 128 entries. */
static void sort_by_row(const ft_tt_noc_coord *cores, uint32_t count, uint32_t *order)
{
    for (uint32_t i = 0; i < count; i++) {
        uint32_t j = i;

        order[i] = i;
        while (j > 0u && (cores[order[j - 1u]].y > cores[i].y ||
                          (cores[order[j - 1u]].y == cores[i].y &&
                           cores[order[j - 1u]].x > cores[i].x))) {
            order[j] = order[j - 1u];
            j--;
        }
        order[j] = i;
    }
}

/** Make cores order[first .. first+size) one group (leftmost leads). */
static int add_group(const ft_tt_noc_coord *cores, const uint32_t *order, uint32_t first,
                     uint32_t size, uint32_t spin_limit, ft_tt_grid_amc_plan *plan)
{
    ft_tt_noc_coord members[FT_TT_RESIDENT_MULTICAST_MAX_MEMBERS];
    const uint32_t g = plan->group_count;
    int rc;

    if (g >= FT_TT_GRID_AMC_MAX_GROUPS)
        return FT_TT_EINVAL;
    for (uint32_t m = 0; m < size; m++)
        members[m] = cores[order[first + m]];
    rc = ft_tt_op_matmul_resident_multicast_plan(members, size, 0u, spin_limit, &plan->group[g]);
    if (rc != FT_TT_OK)
        return rc;
    plan->group[g].ready_semaphore_address = ft_tt_grid_amc_ready_address();
    for (uint32_t m = 0; m < size; m++) {
        plan->group_of[order[first + m]] = g;
        plan->place[order[first + m]] = m;
    }
    plan->group_count++;
    return FT_TT_OK;
}

/** Cut one run of `length` cores (order[first..]) into balanced groups of <= max_group. */
static int add_run(const ft_tt_noc_coord *cores, const uint32_t *order, uint32_t first,
                   uint32_t length, uint32_t max_group, uint32_t spin_limit,
                   ft_tt_grid_amc_plan *plan)
{
    const uint32_t pieces = (length + max_group - 1u) / max_group;
    uint32_t at = first;

    for (uint32_t p = 0; p < pieces; p++) {
        const uint32_t size = length / pieces + (p < length % pieces ? 1u : 0u);

        if (size >= 2u) {
            const int rc = add_group(cores, order, at, size, spin_limit, plan);

            if (rc != FT_TT_OK)
                return rc;
        }
        at += size;
    }
    return FT_TT_OK;
}

/** Group cores [plan->core_count, core_count) among themselves into `plan` (in place). */
static int plan_add_cores(const ft_tt_noc_coord *cores, uint32_t core_count, uint32_t max_group,
                          uint32_t spin_limit, ft_tt_grid_amc_plan *plan)
{
    uint32_t order[FT_TT_GRID_AMC_MAX_CORES];
    const uint32_t first = plan->core_count, count = core_count - first;
    uint32_t run_first = 0u;

    sort_by_row(cores + first, count, order);
    for (uint32_t i = 0; i < count; i++)
        order[i] += first;
    for (uint32_t i = 1; i <= count; i++) {
        const bool ends = i == count || cores[order[i]].y != cores[order[i - 1u]].y ||
                          cores[order[i]].x != cores[order[i - 1u]].x + 1u;

        if (ends) {
            const int rc = add_run(cores, order, run_first, i - run_first, max_group,
                                   spin_limit, plan);

            if (rc != FT_TT_OK)
                return rc;
            run_first = i;
        }
    }
    plan->core_count = core_count;
    return FT_TT_OK;
}

/** The arguments both entry points take, in range. */
static bool plan_args_ok(const ft_tt_noc_coord *cores, uint32_t core_count, uint32_t max_group,
                         uint32_t spin_limit)
{
    if (cores != NULL && core_count != 0u && core_count <= FT_TT_GRID_AMC_MAX_CORES &&
        max_group >= 2u && max_group <= 1u + FT_TT_RESIDENT_AMC_MAX_RECEIVERS && spin_limit != 0u)
        return true;
    ft_tt_log_error("grid amc: %u cores, groups of %u, spin limit %u is out of range", core_count,
                    max_group, spin_limit);
    return false;
}

int ft_tt_grid_amc_plan_build(const ft_tt_noc_coord *cores, uint32_t core_count,
                              uint32_t max_group, uint32_t spin_limit, ft_tt_grid_amc_plan *out)
{
    static ft_tt_grid_amc_plan plan; /* ~80 KiB: not on a caller's stack */
    int rc;

    if (out == NULL || !plan_args_ok(cores, core_count, max_group, spin_limit))
        return FT_TT_EINVAL;
    plan.core_count = 0u;
    plan.group_count = 0u;
    for (uint32_t i = 0; i < FT_TT_GRID_AMC_MAX_CORES; i++) {
        plan.group_of[i] = FT_TT_GRID_AMC_SOLO;
        plan.place[i] = 0u;
    }
    rc = plan_add_cores(cores, core_count, max_group, spin_limit, &plan);
    if (rc == FT_TT_OK)
        *out = plan;
    return rc;
}

int ft_tt_grid_amc_plan_append(const ft_tt_noc_coord *cores, uint32_t core_count,
                               uint32_t max_group, uint32_t spin_limit, ft_tt_grid_amc_plan *plan)
{
    static ft_tt_grid_amc_plan grown; /* written back only on success */
    int rc;

    if (plan == NULL || !plan_args_ok(cores, core_count, max_group, spin_limit) ||
        core_count <= plan->core_count)
        return FT_TT_EINVAL;
    grown = *plan;
#ifdef FT_TT_GRID_AMC_PLAN_RED_REGROUP
    grown.core_count = 0u; /* RED: regroup every core, the running ones too */
    grown.group_count = 0u;
#endif
    rc = plan_add_cores(cores, core_count, max_group, spin_limit, &grown);
    if (rc == FT_TT_OK)
        *plan = grown;
    return rc;
}

int ft_tt_grid_amc_plan_truncate(ft_tt_grid_amc_plan *plan, uint32_t core_count)
{
    uint32_t groups = 0u;

    if (plan == NULL || core_count > plan->core_count)
        return FT_TT_EINVAL;
    for (uint32_t i = 0; i < core_count; i++)
        if (plan->group_of[i] != FT_TT_GRID_AMC_SOLO && plan->group_of[i] + 1u > groups)
            groups = plan->group_of[i] + 1u;
    /* A kept group with a dropped member would multicast to a core outside the grid. */
    for (uint32_t i = core_count; i < plan->core_count; i++)
        if (plan->group_of[i] != FT_TT_GRID_AMC_SOLO && plan->group_of[i] < groups)
            return FT_TT_EINVAL;
    for (uint32_t i = core_count; i < plan->core_count; i++) {
        plan->group_of[i] = FT_TT_GRID_AMC_SOLO;
        plan->place[i] = 0u;
    }
    plan->core_count = core_count;
    plan->group_count = groups;
    return FT_TT_OK;
}

int ft_tt_grid_amc_args(const ft_tt_grid_amc_plan *plan, uint32_t core,
                        uint32_t out_args[kArgAmcCount])
{
    const ft_tt_op_matmul_resident_multicast *group;
    int rc;

    if (plan == NULL || out_args == NULL || core >= plan->core_count)
        return FT_TT_EINVAL;
    for (uint32_t a = kArgCoopRole; a < (uint32_t)kArgAmcCount; a++)
        out_args[a] = 0u;
    if (plan->group_of[core] == FT_TT_GRID_AMC_SOLO)
        return FT_TT_OK;
    group = &plan->group[plan->group_of[core]];
    rc = ft_tt_op_matmul_resident_multicast_args(group, plan->place[core], out_args);
    if (rc != FT_TT_OK)
        return rc;
    out_args[kArgAmcTagWord] = ft_tt_grid_amc_tag_address();
    out_args[kArgAmcTagStaging] = ft_tt_grid_amc_tag_staging_address();
    /* The leader is member 0, so receiver i is member i + 1. */
    out_args[kArgAmcReceiverIndex] = plan->place[core] == 0u ? 0u : plan->place[core] - 1u;
    return FT_TT_OK;
}

/** Zero one word on core (x, y). */
static int zero_word(const ft_tt_noc_access *noc, const ft_tt_noc_coord *core, uint32_t address)
{
    const uint32_t zero = 0u;
    const int rc = noc->write(noc->user, (uint16_t)core->x, (uint16_t)core->y, address, &zero,
                              sizeof(zero));

    if (rc != FT_TT_OK)
        ft_tt_log_error("grid amc: zeroing 0x%x on (%u,%u) failed: rc=%d (%s)", address, core->x,
                        core->y, rc, ft_tt_error_string(rc));
    return rc;
}

int ft_tt_grid_amc_reset_core(const ft_tt_noc_access *noc, const ft_tt_grid_amc_plan *plan,
                              uint32_t core)
{
    const ft_tt_op_matmul_resident_multicast *group;
    const ft_tt_noc_coord *self;
    int rc;

    if (noc == NULL || noc->write == NULL || plan == NULL || core >= plan->core_count)
        return FT_TT_EINVAL;
    if (plan->group_of[core] == FT_TT_GRID_AMC_SOLO)
        return FT_TT_OK;
    group = &plan->group[plan->group_of[core]];
    self = &group->member[plan->place[core]];
    rc = zero_word(noc, self, group->arrival_semaphore_address);
    if (rc == FT_TT_OK)
        rc = zero_word(noc, self, ft_tt_grid_amc_tag_address());
    if (rc != FT_TT_OK || plan->place[core] != 0u)
        return rc;
    rc = zero_word(noc, self, group->counter_word_address);
    if (rc == FT_TT_OK)
        rc = zero_word(noc, self, ft_tt_grid_amc_tag_staging_address());
    for (uint32_t r = 0; rc == FT_TT_OK && r < group->receiver_count; r++)
        rc = zero_word(noc, self, group->ready_semaphore_address +
                                      r * FT_TT_RESIDENT_AMC_READY_STRIDE);
    return rc;
}
