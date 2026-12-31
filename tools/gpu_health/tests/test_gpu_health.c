/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_gpu_health.c
 * @brief Host tests for the GPU health tool: patterns, verdict (incl. fault-injection runs),
 *        JSON report -> summary round trip, report comparison, nvidia-smi -q parsing.
 *
 * Build + run: make test-gpu-health
 *
 * @status complete
 * @issues none
 * @todo none
 */

#include "lib/test.h"
#include "tools/gpu_health/gh_pattern.h"
#include "tools/gpu_health/gh_report.h"
#include "tools/gpu_health/gh_smi.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- patterns ---- */

static int popcount32(uint32_t x)
{
    int n = 0;
    for (; x; x &= x - 1)
        n++;
    return n;
}

void test_pattern_walk(void)
{
    for (uint64_t i = 0; i < 200; i++) {
        uint32_t one = gh_pattern(GH_PAT_WALK, 3, 0, i), zero = gh_pattern(GH_PAT_WALK, 3, ~0u, i);
        ASSERT_INT_EQ(popcount32(one), 1);
        ASSERT_INT_EQ(one, 1u << ((i + 3) & 31));
        ASSERT_INT_EQ(zero, ~one);
    }
    /* neighbours differ, and the 32 shifts put a 1 in every bit of one word */
    ASSERT_INT_NE(gh_pattern(GH_PAT_WALK, 0, 0, 10), gh_pattern(GH_PAT_WALK, 0, 0, 11));
    uint32_t all = 0;
    for (uint32_t s = 0; s < 32; s++)
        all |= gh_pattern(GH_PAT_WALK, s, 0, 77);
    ASSERT_INT_EQ(all, 0xffffffffu);
}

void test_pattern_addr_and_rand(void)
{
    /* own address: distinct over a 64 Ki-word span, and across the 4 G-word boundary */
    static uint8_t seen[1 << 16];
    memset(seen, 0, sizeof(seen));
    for (uint64_t i = 0; i < (1u << 16); i++) {
        uint32_t v = gh_pattern(GH_PAT_ADDR, 0, 0, i);
        ASSERT_TRUE(v < (1u << 16) && !seen[v]);
        seen[v] = 1;
    }
    ASSERT_INT_NE(gh_pattern(GH_PAT_ADDR, 0, 0, 5), gh_pattern(GH_PAT_ADDR, 0, 0, 5 + (1ull << 32)));
    ASSERT_INT_EQ(gh_pattern(GH_PAT_ADDR, 0, ~0u, 9), ~gh_pattern(GH_PAT_ADDR, 0, 0, 9));
    /* random: deterministic per seed, different across seeds, roughly balanced bits */
    ASSERT_INT_EQ(gh_pattern(GH_PAT_RAND, 42, 0, 1234), gh_pattern(GH_PAT_RAND, 42, 0, 1234));
    ASSERT_INT_NE(gh_pattern(GH_PAT_RAND, 42, 0, 1234), gh_pattern(GH_PAT_RAND, 43, 0, 1234));
    ASSERT_INT_NE(gh_pattern(GH_PAT_RAND, 42, 0, 1234), gh_pattern(GH_PAT_RAND, 42, 0, 1235));
    long ones = 0;
    for (uint64_t i = 0; i < 4096; i++)
        ones += popcount32(gh_pattern(GH_PAT_RAND, 7, 0, i));
    ASSERT_TRUE(ones > 4096 * 15 && ones < 4096 * 17);
    ASSERT_INT_EQ(gh_pattern(GH_PAT_CONST, 0x55555555u, 0, 99), 0x55555555u);
}

/* ---- verdict ---- */

static gh_report *clean_report(void)
{
    static gh_report r;
    gh_report_init(&r);
    r.die = 0;
    snprintf(r.id.name, sizeof(r.id.name), "Test GPU");
    r.id.ecc_current = 1;
    r.id.ecc_sbe_vol = r.id.ecc_dbe_vol = r.id.ecc_sbe_agg = r.id.ecc_dbe_agg = 0;
    r.id.retired_sbe = r.id.retired_dbe = 0;
    r.id.retired_pending = 0;
    r.n_mem = 2;
    snprintf(r.mem[0].name, sizeof(r.mem[0].name), "walk1");
    snprintf(r.mem[1].name, sizeof(r.mem[1].name), "random");
    r.mem[0].ran = r.mem[1].ran = 1;
    r.n_comp = 1;
    snprintf(r.comp[0].name, sizeof(r.comp[0].name), "sgemm");
    r.comp[0].ran = r.comp[0].pass = r.comp[0].deterministic = 1;
    return &r;
}

static void add_mismatch(gh_mem_result *m, uint64_t off, uint32_t want, uint32_t got)
{
    m->mismatches++;
    m->kept[m->n_kept].offset = off;
    m->kept[m->n_kept].expected = want;
    m->kept[m->n_kept].got = got;
    m->n_kept++;
}

void test_verdict_clean_and_failures(void)
{
    gh_report *r = clean_report();
    ASSERT_INT_EQ(gh_verdict(r), 0);
    ASSERT_STR_EQ(r->verdict, "PASS");
    ASSERT_STR_EQ(r->reasons, "");

    add_mismatch(&r->mem[1], 4096, 0x1, 0x3);
    ASSERT_INT_EQ(gh_verdict(r), 1);
    ASSERT_STR_EQ(r->verdict, "FAIL");
    ASSERT_TRUE(strstr(r->reasons, "random: 1 mismatches") != NULL);

    r = clean_report();
    r->comp[0].deterministic = 0;
    r->comp[0].pass = 0;
    ASSERT_INT_EQ(gh_verdict(r), 1);
    ASSERT_TRUE(strstr(r->reasons, "not deterministic") != NULL);

    r = clean_report();
    r->id.ecc_dbe_vol = 2;   /* since boot: fails */
    ASSERT_INT_EQ(gh_verdict(r), 1);
    r = clean_report();
    r->id.ecc_dbe_agg = 2;   /* lifetime, and a page already retired: warn only */
    r->id.retired_dbe = 1;
    ASSERT_INT_EQ(gh_verdict(r), 0);
    ASSERT_TRUE(strstr(r->warnings, "lifetime") != NULL);
    ASSERT_TRUE(strstr(r->warnings, "1 pages retired for double-bit") != NULL);
    r = clean_report();
    r->id.retired_pending = 1;
    ASSERT_INT_EQ(gh_verdict(r), 1);
    r = clean_report();
    snprintf(r->error, sizeof(r->error), "device sync failed");
    ASSERT_INT_EQ(gh_verdict(r), 1);
    r = clean_report();
    r->events_total = 1;   /* a watched word changed */
    ASSERT_INT_EQ(gh_verdict(r), 1);
}

void test_verdict_warnings_only(void)
{
    gh_report *r = clean_report();
    r->id.ecc_current = 0;
    r->id.ecc_sbe_vol = 3;
    r->load.throttle_seen = GH_THR_GPU_IDLE | GH_THR_HW_THERMAL;
    r->load.temp_max = 90;
    ASSERT_INT_EQ(gh_verdict(r), 0);
    ASSERT_TRUE(strstr(r->warnings, "ECC is off") != NULL);
    ASSERT_TRUE(strstr(r->warnings, "single-bit") != NULL);
    ASSERT_TRUE(strstr(r->warnings, "hw_thermal") != NULL);
    ASSERT_TRUE(strstr(r->warnings, "gpu_idle") == NULL);
    ASSERT_TRUE(strstr(r->warnings, "hot: 90 C") != NULL);
}

void test_verdict_inject(void)
{
    gh_report *r = clean_report();
    r->inject = 1;
    for (int i = 0; i < 2; i++) {
        r->mem[i].injected = 1;
        r->mem[i].inject_offset = 1024u * (i + 1);
        r->mem[i].inject_mask = 1u << (5 + i);
        add_mismatch(&r->mem[i], 1024u * (i + 1), 0xf0f0f0f0u, 0xf0f0f0f0u ^ (1u << (5 + i)));
    }
    ASSERT_INT_EQ(gh_verdict(r), 0);   /* every flip found: the tests can fail */
    r->id.ecc_dbe_vol = 1;             /* card state is a warning in an inject run */
    r->n_comp = 1;
    r->comp[0].pass = 0;
    ASSERT_INT_EQ(gh_verdict(r), 0);
    ASSERT_TRUE(strstr(r->warnings, "since boot") != NULL);

    r->mem[1].kept[0].got ^= 1u << 9;  /* found, but with the wrong bits */
    ASSERT_INT_EQ(gh_verdict(r), 1);
    r->mem[1].kept[0].got ^= 1u << 9;
    r->mem[1].kept[0].offset += 4;     /* wrong word */
    ASSERT_INT_EQ(gh_verdict(r), 1);
    r->mem[1].kept[0].offset -= 4;
    r->mem[1].mismatches = 0;          /* the test saw nothing: it cannot fail */
    r->mem[1].n_kept = 0;
    ASSERT_INT_EQ(gh_verdict(r), 1);
    ASSERT_TRUE(strstr(r->reasons, "random: injected flip not found") != NULL);

    r = clean_report();
    r->inject = 1;
    r->n_mem = 0;
    r->watch_ran = 1;
    r->watch_offset = 64;
    ASSERT_INT_EQ(gh_verdict(r), 1);   /* watch never saw the flip */
    r->events_total = r->n_events = 1;
    r->events[0].offset = 64;
    ASSERT_INT_EQ(gh_verdict(r), 0);
}

void test_bits_and_throttle_strings(void)
{
    char b[160];
    gh_bits_str(1u << 5, b, sizeof(b));
    ASSERT_STR_EQ(b, "bit 5");
    gh_bits_str((1u << 3) | (1u << 17) | (1u << 31), b, sizeof(b));
    ASSERT_STR_EQ(b, "bits 3,17,31");
    gh_bits_str(0, b, sizeof(b));
    ASSERT_STR_EQ(b, "none");
    gh_throttle_str(0, b, sizeof(b));
    ASSERT_STR_EQ(b, "none");
    gh_throttle_str(GH_THR_SW_POWER_CAP | GH_THR_HW_SLOWDOWN, b, sizeof(b));
    ASSERT_STR_EQ(b, "sw_power_cap,hw_slowdown");
}

void test_load_ignores_idle_clocks(void)
{
    gh_load l;
    memset(&l, 0, sizeof(l));
    gh_sample busy = { 875, 2505, 40, 140000, GH_THR_SW_POWER_CAP };
    gh_sample idle = { 324, 324, 35, 30000, GH_THR_GPU_IDLE };
    gh_sample slow = { 562, 2505, 45, 149000, GH_THR_SW_POWER_CAP };
    gh_load_add(&l, &idle);
    gh_load_add(&l, &busy);
    gh_load_add(&l, &slow);
    ASSERT_INT_EQ(l.samples, 3);
    ASSERT_INT_EQ(l.busy_samples, 2);
    ASSERT_INT_EQ(l.sm_min, 562);
    ASSERT_INT_EQ(l.sm_max, 875);
    ASSERT_INT_EQ(l.mem_min, 2505);
    ASSERT_INT_EQ(l.temp_max, 45);
    ASSERT_TRUE(l.power_max_w == 149.0);
    ASSERT_INT_EQ(l.throttle_seen, GH_THR_GPU_IDLE | GH_THR_SW_POWER_CAP);
}

/* ---- JSON round trip and compare ---- */

static char *to_json(const gh_report *r)
{
    char *buf = NULL;
    size_t n = 0;
    FILE *f = open_memstream(&buf, &n);
    if (!f)
        return NULL;
    gh_report_write_json(r, f);
    fclose(f);
    return buf;
}

void test_json_summary_round_trip(void)
{
    gh_report *r = clean_report();
    snprintf(r->id.uuid, sizeof(r->id.uuid), "GPU-quote\"and\\slash");
    snprintf(r->timestamp, sizeof(r->timestamp), "20260101T000000Z");
    r->h2d_gbs = 10.5;
    r->mem[0].read_gbs = 150.25;
    add_mismatch(&r->mem[1], 8, 1, 0);
    gh_verdict(r);
    char *json = to_json(r);
    ASSERT_NOT_NULL(json);
    ASSERT_TRUE(strstr(json, "\"bits\": \"bit 0\"") != NULL);
    gh_summary s;
    ASSERT_INT_EQ(gh_summary_parse(json, &s), 0);
    int i = gh_summary_find(&s, "uuid");
    ASSERT_TRUE(i >= 0);
    ASSERT_STR_EQ(s.str[i], "GPU-quote\"and\\slash");
    i = gh_summary_find(&s, "mismatches_total");
    ASSERT_TRUE(i >= 0 && s.is_num[i] && s.num[i] == 1);
    i = gh_summary_find(&s, "h2d_gbs");
    ASSERT_TRUE(i >= 0 && s.num[i] == 10.5);
    i = gh_summary_find(&s, "dev_read_gbs");
    ASSERT_TRUE(i >= 0 && s.num[i] == 150.25);
    i = gh_summary_find(&s, "verdict");
    ASSERT_STR_EQ(s.str[i], "FAIL");
    ASSERT_INT_EQ(gh_summary_find(&s, "no_such_key"), -1);
    free(json);
    ASSERT_INT_EQ(gh_summary_parse("{\"run\": {}}", &s), -1);
    ASSERT_INT_EQ(gh_summary_parse("{\"summary\": {\"a\": }}", &s), -1);
}

static int compare_json(const char *a, const char *b, int force)
{
    gh_summary sa, sb;
    if (gh_summary_parse(a, &sa) || gh_summary_parse(b, &sb))
        return -99;
    FILE *devnull = fopen("/dev/null", "w");
    int n = gh_compare(&sa, &sb, force, devnull);
    fclose(devnull);
    return n;
}

void test_compare_rules(void)
{
    const char *base = "{\"summary\": {\"uuid\": \"GPU-1\", \"pass\": 1, \"mismatches_total\": 0,"
                       " \"ecc_sbe_aggregate\": -1, \"retired_dbe\": 0, \"dev_read_gbs\": 150,"
                       " \"h2d_gbs\": 10, \"temp_max_c\": 70}}";
    ASSERT_INT_EQ(compare_json(base, base, 0), 0);
    const char *errs = "{\"summary\": {\"uuid\": \"GPU-1\", \"pass\": 0, \"mismatches_total\": 3,"
                       " \"ecc_sbe_aggregate\": -1, \"retired_dbe\": 1, \"dev_read_gbs\": 150,"
                       " \"h2d_gbs\": 10, \"temp_max_c\": 70}}";
    ASSERT_INT_EQ(compare_json(base, errs, 0), 3);   /* pass, mismatches, retired */
    const char *slow = "{\"summary\": {\"uuid\": \"GPU-1\", \"pass\": 1, \"mismatches_total\": 0,"
                       " \"ecc_sbe_aggregate\": -1, \"retired_dbe\": 0, \"dev_read_gbs\": 120,"
                       " \"h2d_gbs\": 9.5, \"temp_max_c\": 80}}";
    ASSERT_INT_EQ(compare_json(base, slow, 0), 1);   /* 20% read drop yes, 5% H2D no, temp no */
    const char *other = "{\"summary\": {\"uuid\": \"GPU-2\", \"pass\": 1}}";
    ASSERT_INT_EQ(compare_json(base, other, 0), -1);
    ASSERT_INT_EQ(compare_json(base, other, 1), 0);
    /* ECC off (-1) on both: not a regression; -1 -> 0 neither */
    const char *ecc0 = "{\"summary\": {\"uuid\": \"GPU-1\", \"ecc_sbe_aggregate\": 0}}";
    ASSERT_INT_EQ(compare_json(base, ecc0, 0), 0);
}

/* ---- nvidia-smi -q ---- */

static const char *smi_text =
    "\n==============NVSMI LOG==============\n\n"
    "Timestamp                                 : Thu Jan  1 00:00:00 2026\n"
    "Driver Version                            : 470.0.01\n"
    "CUDA Version                              : 11.4\n\n"
    "Attached GPUs                             : 2\n"
    "GPU 00000000:0A:00.0\n"
    "    Product Name                          : Tesla K80\n"
    "    Product Brand                         : Tesla\n"
    "    Serial Number                         : 0000000000001\n"
    "    GPU UUID                              : GPU-00000000-1111-2222-3333-444444444444\n"
    "    VBIOS Version                         : 80.21.00.00.01\n"
    "    PCI\n"
    "        Bus                               : 0x0A\n"
    "        Bus Id                            : 00000000:0A:00.0\n"
    "    Ecc Mode\n"
    "        Current                           : Disabled\n"
    "        Pending                           : Enabled\n"
    "    ECC Errors\n"
    "        Volatile\n"
    "            Single Bit            \n"
    "                Device Memory             : N/A\n"
    "                Total                     : N/A\n"
    "            Double Bit            \n"
    "                Device Memory             : N/A\n"
    "                Total                     : N/A\n"
    "        Aggregate\n"
    "            Single Bit            \n"
    "                Device Memory             : 12\n"
    "                Total                     : 14\n"
    "            Double Bit            \n"
    "                Total                     : 1\n"
    "    Retired Pages\n"
    "        Single Bit ECC                    : 2\n"
    "        Double Bit ECC                    : 0\n"
    "        Pending Page Blacklist            : No\n"
    "    Power Readings\n"
    "        Power Draw                        : 30.00 W\n"
    "        Power Limit                       : 149.00 W\n"
    "GPU 00000000:0B:00.0\n"
    "    Product Name                          : Other GPU\n"
    "    Serial Number                         : 9999\n";

void test_smi_parse(void)
{
    gh_identity id;
    gh_identity_init(&id);
    ASSERT_INT_EQ(gh_smi_parse(smi_text, &id), 0);
    ASSERT_STR_EQ(id.source, "nvidia-smi");
    ASSERT_STR_EQ(id.name, "Tesla K80");                  /* the first GPU only */
    ASSERT_STR_EQ(id.serial, "0000000000001");
    ASSERT_STR_EQ(id.pci, "00000000:0A:00.0");
    ASSERT_STR_EQ(id.uuid, "GPU-00000000-1111-2222-3333-444444444444");
    ASSERT_STR_EQ(id.vbios, "80.21.00.00.01");
    ASSERT_STR_EQ(id.driver, "470.0.01");
    ASSERT_INT_EQ(id.ecc_current, 0);
    ASSERT_INT_EQ(id.ecc_pending, 1);
    ASSERT_INT_EQ(id.ecc_sbe_vol, -1);
    ASSERT_INT_EQ(id.ecc_dbe_vol, -1);
    ASSERT_INT_EQ(id.ecc_sbe_agg, 14);                    /* Total, not Device Memory */
    ASSERT_INT_EQ(id.ecc_dbe_agg, 1);
    ASSERT_INT_EQ(id.retired_sbe, 2);
    ASSERT_INT_EQ(id.retired_dbe, 0);
    ASSERT_INT_EQ(id.retired_pending, 0);
    ASSERT_INT_EQ(id.power_limit_mw, 149000);
    gh_identity_init(&id);
    ASSERT_INT_EQ(gh_smi_parse("No devices were found\n", &id), -1);
}

int main(void)
{
    printf("gpu_health host tests\n");
    RUN_TEST(pattern_walk);
    RUN_TEST(pattern_addr_and_rand);
    RUN_TEST(verdict_clean_and_failures);
    RUN_TEST(verdict_warnings_only);
    RUN_TEST(verdict_inject);
    RUN_TEST(bits_and_throttle_strings);
    RUN_TEST(load_ignores_idle_clocks);
    RUN_TEST(json_summary_round_trip);
    RUN_TEST(compare_rules);
    RUN_TEST(smi_parse);
    TEST_REPORT();
    return __ft_failed ? 1 : 0;
}
