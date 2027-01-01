/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_smi.h
 * @brief Read-only card identity and sensors: NVML (dlopen'd) when present, else `nvidia-smi -q`.
 *
 * Nothing here sets anything: no clocks, ECC mode, power limit or persistence. Only NVML getters
 * are resolved, and the nvidia-smi fallback runs `nvidia-smi -q -i <pci>` (a query).
 *
 * @status complete
 * @issues none
 * @todo none
 */

#ifndef GH_SMI_H
#define GH_SMI_H

#include "gh_report.h"

/* Identity of the die at PCI bus id `pci` ("0000:05:00.0"): NVML first, else nvidia-smi.
 * Fills id (source "none" when neither works). 0 when something was read. */
int gh_identity_read(const char *pci, gh_identity *id);

/* Parse `nvidia-smi -q` text for one GPU into id (source set to "nvidia-smi"). 0 when a GPU
 * section was found. Exposed for the host tests. */
int gh_smi_parse(const char *text, gh_identity *id);

/* One sensor reading of the die (NVML only). */
typedef struct {
    unsigned sm_mhz, mem_mhz, temp_c, power_mw;
    unsigned long long throttle;
} gh_sample;

/* Open NVML for sampling the die at `pci`. 0, or -1 (no NVML: no load samples). */
int gh_sampler_open(const char *pci);
int gh_sample_read(gh_sample *s);
void gh_sampler_close(void);

/* Fold one sample into the running load summary. */
void gh_load_add(gh_load *l, const gh_sample *s);

#endif /* GH_SMI_H */
