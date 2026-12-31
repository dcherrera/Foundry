/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_report.h
 * @brief GPU health results: the report struct, the PASS/FAIL verdict, the JSON report and the
 *        comparison of two saved reports. Host only (no CUDA), so all of it is unit-tested.
 *
 * @status complete
 * @issues none
 * @todo none
 */

#ifndef GH_REPORT_H
#define GH_REPORT_H

#include <stdint.h>
#include <stdio.h>

#define GH_VERSION "1.0"
#define GH_MAX_KEPT 64      /* mismatches kept per test in the report (the count is exact) */
#define GH_MAX_MEM 8
#define GH_MAX_COMP 8
#define GH_MAX_EVENTS 64    /* --watch change events kept */

/* NVML throttle-reason bits (nvmlClocksThrottleReason*). */
#define GH_THR_GPU_IDLE        0x1ull
#define GH_THR_APP_CLOCKS      0x2ull
#define GH_THR_SW_POWER_CAP    0x4ull
#define GH_THR_HW_SLOWDOWN     0x8ull
#define GH_THR_SYNC_BOOST      0x10ull
#define GH_THR_SW_THERMAL      0x20ull
#define GH_THR_HW_THERMAL      0x40ull
#define GH_THR_HW_POWER_BRAKE  0x80ull
#define GH_THR_DISPLAY_CLOCKS  0x100ull

typedef struct {
    uint64_t offset;       /* byte offset in the tested region */
    uint64_t addr;         /* device (virtual) address of the word */
    uint32_t expected, got;
} gh_mismatch;

typedef struct {
    char name[24];
    int ran;
    uint32_t seed;         /* random patterns only */
    uint64_t bytes;        /* bytes per pass */
    int passes;
    uint64_t mismatches;   /* exact count */
    int n_kept;
    gh_mismatch kept[GH_MAX_KEPT];
    double seconds;
    double write_gbs, read_gbs;   /* best pass, 0 when not measured */
    int injected;                 /* --inject: one bit flipped from the host before the check */
    uint64_t inject_offset;
    uint32_t inject_mask;
    int no_inject;                /* takes no injection of its own (the watch window holds it) */
} gh_mem_result;

typedef struct {
    char name[24];
    int ran, pass;
    double max_err;        /* worst |gpu - ref| over the element's bound (pass when <= 1) */
    int reps, deterministic;     /* every rep bit-identical to the first */
    char shape[48];
} gh_comp_result;

typedef struct {
    double t_s;            /* seconds since the write */
    uint64_t offset;
    uint32_t expected, got;
} gh_watch_event;

typedef struct {
    char source[16];       /* "nvml", "nvidia-smi" or "none" */
    char name[96], uuid[96], serial[64], vbios[64], driver[32], pci[32];
    int ecc_current, ecc_pending;               /* 1 on, 0 off, -1 unknown */
    long long ecc_sbe_vol, ecc_dbe_vol, ecc_sbe_agg, ecc_dbe_agg;   /* -1 n/a */
    long long retired_sbe, retired_dbe;         /* -1 n/a */
    int retired_pending;                        /* 1 yes, 0 no, -1 n/a */
    int other_procs;                            /* compute processes on the die before we started, -1 unknown */
    unsigned power_limit_mw;
} gh_identity;

typedef struct {
    int samples, busy_samples;   /* busy: without the gpu_idle reason; clocks come from these */
    unsigned sm_min, sm_max, mem_min, mem_max, temp_max;
    double power_max_w, power_mean_w;
    unsigned long long throttle_seen;           /* OR of every sample's reasons */
} gh_load;

typedef struct {
    char timestamp[32];    /* UTC, 20261231T120000Z */
    int die;               /* CUDA ordinal tested */
    char host_index[32];   /* NVIDIA_VISIBLE_DEVICES when set, for logs */
    int inject;            /* fault-injection run: the verdict asks that every flip was found */
    gh_identity id;
    uint64_t total_bytes, free_bytes, tested_bytes, region_base;
    int n_mem;
    gh_mem_result mem[GH_MAX_MEM];
    int n_comp;
    gh_comp_result comp[GH_MAX_COMP];
    int watch_ran;
    uint64_t watch_offset;
    double watch_minutes;
    int n_events, events_total;
    gh_watch_event events[GH_MAX_EVENTS];
    gh_load load;
    double h2d_gbs, d2h_gbs;
    char error[160];       /* a device or setup error: always FAIL */
    char verdict[8];
    char reasons[512], warnings[512];
} gh_report;

/* Initialise to "nothing known" (-1 for counters). */
void gh_report_init(gh_report *r);
void gh_identity_init(gh_identity *id);

/* Total memory mismatches over all tests (and watch events). */
uint64_t gh_report_mismatches(const gh_report *r);

/* Fill r->verdict ("PASS"/"FAIL"), reasons and warnings. 0 on PASS, 1 on FAIL. In an inject run,
 * every memory test that ran must have found exactly one mismatch (the flipped bit) at the
 * injected offset; finding none is a FAIL (the test cannot see a fault). */
int gh_verdict(gh_report *r);

/* "bit 5" / "bits 3,17" for an xor mask. */
void gh_bits_str(uint32_t x, char *buf, size_t n);

/* "hw_slowdown,sw_thermal" for throttle bits ("none" for 0). */
void gh_throttle_str(unsigned long long t, char *buf, size_t n);

/* The full report as JSON (a "summary" object of flat keys first, then details). */
void gh_report_write_json(const gh_report *r, FILE *f);

/* One line: "GPU-HEALTH die 0 Tesla K80 (pci ...): PASS ..." */
void gh_report_line(const gh_report *r, FILE *f);

/* ---- comparing saved reports ---- */

#define GH_SUM_MAX 48
typedef struct {
    int n;
    char key[GH_SUM_MAX][32];
    char str[GH_SUM_MAX][96];   /* the value as text (strings unquoted) */
    double num[GH_SUM_MAX];
    int is_num[GH_SUM_MAX];
} gh_summary;

/* Parse the "summary" object of a report. 0, or -1 when there is none or it is malformed. */
int gh_summary_parse(const char *json, gh_summary *s);

/* Look up a key: its index, or -1. */
int gh_summary_find(const gh_summary *s, const char *key);

/* Print old -> new for every summary key and flag regressions (more errors, ECC counters up,
 * retired pages up, bandwidth down more than 10%, PASS -> FAIL). Returns the regression count,
 * or -1 when the two reports are of different cards (uuid differs) and force is 0. */
int gh_compare(const gh_summary *old_s, const gh_summary *new_s, int force, FILE *out);

#endif /* GH_REPORT_H */
