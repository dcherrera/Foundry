/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * test_grid_amc_plan.c — the prefill grid A-multicast's host half (ft_tt_op_matmul_grid_amc.h),
 * OFF HARDWARE, on the p150's real grid geometry (Tensix x 1..7 and 10..16, y 2..11; the grid
 * is live indices 0..47, and up to 128 cores for the U.3 full grid).
 *
 * What a wrong plan costs on silicon, and so what is checked:
 *  - a group that crosses x = 8..9, or a rectangle holding a core outside its group, writes a
 *    multicast into another residency's L1 (or hangs the NoC);
 *  - a packet of more than four destinations wedged cores at the next boot (measured);
 *  - a receiver given the wrong ready-word index makes its leader wait on the wrong word;
 *  - a reset that misses a word lets a first wait pass on the previous run's count.
 *
 *   make -f Makefile.gridamc plan
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <string.h>

#include "ft_tt_op_matmul_grid_amc.h"
#include "ft_tt_test_report.h"

static const uint32_t g_x[14] = { 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16 };

/** Live index -> translated coordinate on a full 14-column p150. */
static ft_tt_noc_coord p150_core(uint32_t index)
{
    ft_tt_noc_coord c;

    c.x = g_x[index % 14u];
    c.y = 2u + index / 14u;
    return c;
}

typedef struct recorder {
    uint32_t x[64], y[64];
    uint64_t address[64];
    uint32_t count;
} recorder;

static int record(void *user, uint16_t x, uint16_t y, uint64_t address, const void *src,
                  size_t bytes)
{
    recorder *r = (recorder *)user;

    (void)src;
    if (r->count == 64u || bytes != 4u)
        return FT_TT_ERROR;
    r->x[r->count] = x;
    r->y[r->count] = y;
    r->address[r->count++] = address;
    return FT_TT_OK;
}

/** Every group: one row run, leftmost leads, rectangles inside the group, <= 4 a packet. */
static void check_groups(const char *what, const ft_tt_grid_amc_plan *plan,
                         const ft_tt_noc_coord *cores, uint32_t count)
{
    uint32_t bad = 0, grouped = 0;

    for (uint32_t g = 0; g < plan->group_count; g++) {
        const ft_tt_op_matmul_resident_multicast *group = &plan->group[g];
        uint32_t destinations = 0;

        for (uint32_t m = 1; m < group->member_count; m++)
            if (group->member[m].y != group->member[0].y ||
                group->member[m].x != group->member[0].x + m)
                bad++;
        for (uint32_t p = 0; p < group->partition.rectangle_count; p++) {
            const ft_tt_multicast_rectangle *r = &group->partition.rectangle[p];
            uint32_t inside = 0;

            if (r->destination_count > 4u || (r->x_low <= 9u && r->x_high >= 8u))
                bad++;
            for (uint32_t i = 0; i < count; i++)
                if (cores[i].x >= r->x_low && cores[i].x <= r->x_high && cores[i].y >= r->y_low &&
                    cores[i].y <= r->y_high) {
                    inside++;
                    if (plan->group_of[i] != g || plan->place[i] == 0u)
                        bad++; /* a core outside the group, or the leader, would be written */
                }
            if (inside != r->destination_count)
                bad++;
            destinations += r->destination_count;
        }
        if (destinations != group->member_count - 1u ||
            group->ready_semaphore_address != ft_tt_grid_amc_ready_address())
            bad++;
    }
    for (uint32_t i = 0; i < count; i++)
        if (plan->group_of[i] != FT_TT_GRID_AMC_SOLO) {
            const ft_tt_op_matmul_resident_multicast *group = &plan->group[plan->group_of[i]];

            grouped++;
            if (group->member[plan->place[i]].x != cores[i].x ||
                group->member[plan->place[i]].y != cores[i].y)
                bad++;
        }
    ft_tt_test_check_fmt(what, bad == 0, "%u groups, %u of %u cores grouped, %u violations",
                         plan->group_count, grouped, count, bad);
}

static void case_p150_grid(void)
{
    static ft_tt_grid_amc_plan plan;
    ft_tt_noc_coord cores[48];
    uint32_t sizes[8] = { 0 };

    for (uint32_t i = 0; i < 48u; i++)
        cores[i] = p150_core(i);
    ft_tt_test_check("48-core grid, groups of 4: planned",
                     ft_tt_grid_amc_plan_build(cores, 48u, 4u, 1000u, &plan) == FT_TT_OK, NULL);
    check_groups("48-core grid, groups of 4: row runs, <= 4 a packet, nothing outside", &plan,
                 cores, 48u);
    for (uint32_t g = 0; g < plan.group_count; g++)
        sizes[plan.group[g].member_count]++;
    /* Six 7-runs -> 4 + 3 each; the 6-run of row 3 -> 3 + 3. */
    ft_tt_test_check_fmt("48-core grid, groups of 4: 6 groups of 4, 8 of 3",
                         plan.group_count == 14u && sizes[4] == 6u && sizes[3] == 8u,
                         "%u groups (%u of 4, %u of 3)", plan.group_count, sizes[4], sizes[3]);
    ft_tt_test_check("48-core grid, groups of 7: planned",
                     ft_tt_grid_amc_plan_build(cores, 48u, 7u, 1000u, &plan) == FT_TT_OK, NULL);
    check_groups("48-core grid, groups of 7: row runs, two packets, nothing outside", &plan,
                 cores, 48u);
    ft_tt_test_check_fmt("48-core grid, groups of 7: 7 groups", plan.group_count == 7u, "%u",
                         plan.group_count);
}

/* U.3 full grid: the 48 grid cores plus the lent GDN cores and decode members 1-15 (79), and a
 * 128-core grid; past 64 cores the plan must still be row runs with nothing outside a group. */
static void case_full_grid(void)
{
    static const uint32_t lent[31] = { 90,  133, 134, 135, 136, 137, 138, 139, 50,  51, 52,
                                       53,  54,  55,  56,  57,  96,  97,  98,  99,  100, 101,
                                       102, 103, 104, 105, 106, 107, 108, 109, 110 };
    static ft_tt_grid_amc_plan plan;
    ft_tt_noc_coord cores[129];
    uint32_t grouped = 0u;

    for (uint32_t i = 0; i < 48u; i++)
        cores[i] = p150_core(i);
    for (uint32_t i = 0; i < 31u; i++)
        cores[48u + i] = p150_core(lent[i]);
    ft_tt_test_check("79-core grid, groups of 4: planned",
                     ft_tt_grid_amc_plan_build(cores, 79u, 4u, 1000u, &plan) == FT_TT_OK, NULL);
    check_groups("79-core grid, groups of 4: row runs, <= 4 a packet, nothing outside", &plan,
                 cores, 79u);
    for (uint32_t i = 0; i < 79u; i++)
        grouped += plan.group_of[i] != FT_TT_GRID_AMC_SOLO;
    /* Live 90 (x 7) joins no run (89 and 91 are not grid cores): the only SOLO core. */
    ft_tt_test_check_fmt("79-core grid, groups of 4: 78 grouped, live 90 SOLO",
                         grouped == 78u && plan.group_of[48] == FT_TT_GRID_AMC_SOLO, "%u grouped",
                         grouped);
    for (uint32_t i = 0; i < 129u; i++)
        cores[i] = p150_core(i);
    /* Each 7-run -> 2 + 2 + 2 + SOLO: nine rows of 6 groups and the last 2-run, 55 (> the old 32). */
    ft_tt_test_check_fmt("128-core grid, groups of 2: planned, 55 groups",
                         ft_tt_grid_amc_plan_build(cores, 128u, 2u, 1000u, &plan) == FT_TT_OK &&
                             plan.group_count == 55u,
                         "%u groups", plan.group_count);
    check_groups("128-core grid, groups of 2: row runs, nothing outside", &plan, cores, 128u);
    ft_tt_test_check("128-core grid, groups of 4: planned",
                     ft_tt_grid_amc_plan_build(cores, 128u, 4u, 1000u, &plan) == FT_TT_OK, NULL);
    check_groups("128-core grid, groups of 4: row runs, <= 4 a packet, nothing outside", &plan,
                 cores, 128u);
    ft_tt_test_check("129 cores refused",
                     ft_tt_grid_amc_plan_build(cores, 129u, 4u, 1000u, &plan) == FT_TT_EINVAL,
                     NULL);
}

/* A grid extend appends: running cores keep their groups and places, even beside a new core. */
static void case_append(void)
{
    static ft_tt_grid_amc_plan base, plan;
    ft_tt_noc_coord cores[11];
    uint32_t bad = 0u;

    /* Running: live 14..16 (x 1..3) and 21..23 (x 10..12) on row 1. New: live 17..20 (x 4..7),
     * which would join 14..16 in one 7-run if the plan were built afresh, and live 0..0. */
    for (uint32_t i = 0; i < 3u; i++) {
        cores[i] = p150_core(14u + i);
        cores[3u + i] = p150_core(21u + i);
    }
    for (uint32_t i = 0; i < 4u; i++)
        cores[6u + i] = p150_core(17u + i);
    cores[10] = p150_core(0u);
    (void)ft_tt_grid_amc_plan_build(cores, 6u, 4u, 1000u, &base);
    plan = base;
    ft_tt_test_check("append 6 -> 11: planned",
                     ft_tt_grid_amc_plan_append(cores, 11u, 4u, 1000u, &plan) == FT_TT_OK, NULL);
    for (uint32_t i = 0; i < 6u; i++)
        if (plan.group_of[i] != base.group_of[i] || plan.place[i] != base.place[i])
            bad++;
    for (uint32_t i = 6u; i < 10u; i++)
        if (plan.group_of[i] < base.group_count || plan.group_of[i] == FT_TT_GRID_AMC_SOLO)
            bad++;
    ft_tt_test_check_fmt("append: running cores keep group and place, new run its own group",
                         bad == 0u && plan.group_count == base.group_count + 1u &&
                             plan.group_of[10] == FT_TT_GRID_AMC_SOLO && plan.core_count == 11u,
                         "%u wrong, %u groups (base %u)", bad, plan.group_count, base.group_count);
    check_groups("append: row runs, nothing outside", &plan, cores, 11u);
    ft_tt_test_check("truncate 11 -> 6: back to the base plan",
                     ft_tt_grid_amc_plan_truncate(&plan, 6u) == FT_TT_OK &&
                         plan.group_count == base.group_count && plan.core_count == 6u &&
                         memcmp(plan.group_of, base.group_of, sizeof(plan.group_of)) == 0 &&
                         memcmp(plan.place, base.place, sizeof(plan.place)) == 0,
                     NULL);
    ft_tt_test_check("truncate inside a group refused",
                     ft_tt_grid_amc_plan_truncate(&plan, 2u) == FT_TT_EINVAL &&
                         plan.core_count == 6u,
                     NULL);
    ft_tt_test_check("append of no new core refused",
                     ft_tt_grid_amc_plan_append(cores, 6u, 4u, 1000u, &plan) == FT_TT_EINVAL,
                     NULL);
}

static void case_args_and_reset(void)
{
    static ft_tt_grid_amc_plan plan;
    ft_tt_noc_coord cores[15];
    uint32_t args[kArgAmcCount];
    recorder rec = { { 0 }, { 0 }, { 0 }, 0 };
    ft_tt_noc_access noc;

    for (uint32_t i = 0; i < 15u; i++)
        cores[i] = p150_core(i); /* row 0, and core 14 alone on row 1 */
    (void)ft_tt_grid_amc_plan_build(cores, 15u, 4u, 1000u, &plan);
    ft_tt_test_check_fmt("a run's lone core is SOLO", plan.group_of[14] == FT_TT_GRID_AMC_SOLO,
                         "group %u", plan.group_of[14]);

    memset(args, 0xAB, sizeof(args));
    (void)ft_tt_grid_amc_args(&plan, 0u, args);
    ft_tt_test_check_fmt("leader args: role, receivers, tag words",
                         args[kArgCoopRole] == FT_TT_RESIDENT_COOP_ROLE_LEADER &&
                             args[kArgCoopReceiverCount] == 3u && args[kArgCoopGroupCount] == 1u &&
                             args[kArgAmcTagWord] == ft_tt_grid_amc_tag_address() &&
                             args[kArgAmcTagStaging] == ft_tt_grid_amc_tag_staging_address() &&
                             args[kArgCoopReadySemaphore] == ft_tt_grid_amc_ready_address(),
                         "role %u receivers %u packets %u", args[kArgCoopRole],
                         args[kArgCoopReceiverCount], args[kArgCoopGroupCount]);
    (void)ft_tt_grid_amc_args(&plan, 2u, args);
    ft_tt_test_check_fmt("receiver args: role, ready-word index, no geometry",
                         args[kArgCoopRole] == FT_TT_RESIDENT_COOP_ROLE_RECEIVER &&
                             args[kArgAmcReceiverIndex] == 1u && args[kArgCoopGroupCount] == 0u &&
                             args[kArgCoopLeaderX] == 1u && args[kArgCoopLeaderY] == 2u,
                         "role %u index %u", args[kArgCoopRole], args[kArgAmcReceiverIndex]);
    memset(args, 0xAB, sizeof(args));
    (void)ft_tt_grid_amc_args(&plan, 14u, args);
    ft_tt_test_check_fmt("solo args: all zero (role SOLO)",
                         args[kArgCoopRole] == 0u && args[kArgAmcTagWord] == 0u &&
                             args[kArgCoopSpinLimit] == 0u,
                         "role %u", args[kArgCoopRole]);

    noc.user = &rec;
    noc.write = record;
    (void)ft_tt_grid_amc_reset_core(&noc, &plan, 0u);
    ft_tt_test_check_fmt("leader reset: arrival, tag, counter, staging, 3 ready words, all on itself",
                         rec.count == 7u && rec.x[0] == 1u && rec.x[6] == 1u &&
                             rec.address[6] == ft_tt_grid_amc_ready_address() +
                                                   2u * FT_TT_RESIDENT_AMC_READY_STRIDE,
                         "%u writes", rec.count);
    rec.count = 0;
    (void)ft_tt_grid_amc_reset_core(&noc, &plan, 3u);
    ft_tt_test_check_fmt("receiver reset: arrival and tag on itself",
                         rec.count == 2u && rec.x[0] == 4u && rec.x[1] == 4u, "%u writes",
                         rec.count);
    rec.count = 0;
    (void)ft_tt_grid_amc_reset_core(&noc, &plan, 14u);
    ft_tt_test_check_fmt("solo reset: nothing", rec.count == 0u, "%u writes", rec.count);
}

static void case_refusals(void)
{
    static ft_tt_grid_amc_plan plan;
    ft_tt_noc_coord cores[4] = { { 1, 2 }, { 2, 2 }, { 3, 2 }, { 4, 2 } };

    ft_tt_test_check("groups of 1 refused",
                     ft_tt_grid_amc_plan_build(cores, 4u, 1u, 1000u, &plan) == FT_TT_EINVAL, NULL);
    ft_tt_test_check("an unbounded spin refused",
                     ft_tt_grid_amc_plan_build(cores, 4u, 4u, 0u, &plan) == FT_TT_EINVAL, NULL);
    ft_tt_test_check("groups of 18 refused (17 receivers)",
                     ft_tt_grid_amc_plan_build(cores, 4u, 18u, 1000u, &plan) == FT_TT_EINVAL, NULL);
}

int main(void)
{
    ft_tt_test_step("grid A-multicast plan");
    case_p150_grid();
    case_full_grid();
    case_append();
    case_args_and_reset();
    case_refusals();
    return ft_tt_test_finish();
}
