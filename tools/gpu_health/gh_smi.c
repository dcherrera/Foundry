/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_smi.c
 * @brief NVML (dlopen'd, getters only) and `nvidia-smi -q` parsing for the GPU health tool.
 *
 * @status complete
 * @issues none
 * @todo none
 */

#include "gh_smi.h"

#include <ctype.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

/* ---- NVML: only the read-only calls, resolved by name ---- */

typedef void *nvml_dev;
typedef struct {
    char bus_id_legacy[16];
    unsigned domain, bus, device, pci_device_id, pci_subsystem_id;
    char bus_id[32];
} nvml_pci;

static struct {
    void *lib;
    int ok;
    nvml_dev dev;
    int (*init)(void);
    int (*shutdown)(void);
    int (*by_pci)(const char *, nvml_dev *);
    int (*count)(unsigned *);
    int (*by_index)(unsigned, nvml_dev *);
    int (*pci_info)(nvml_dev, nvml_pci *);
    int (*name)(nvml_dev, char *, unsigned);
    int (*uuid)(nvml_dev, char *, unsigned);
    int (*serial)(nvml_dev, char *, unsigned);
    int (*vbios)(nvml_dev, char *, unsigned);
    int (*driver)(char *, unsigned);
    int (*ecc_mode)(nvml_dev, int *, int *);
    int (*ecc_total)(nvml_dev, int, int, unsigned long long *);
    int (*retired)(nvml_dev, int, unsigned *, unsigned long long *);
    int (*retired_pending)(nvml_dev, int *);
    int (*procs)(nvml_dev, unsigned *, void *);
    int (*power_limit)(nvml_dev, unsigned *);
    int (*temp)(nvml_dev, int, unsigned *);
    int (*clock)(nvml_dev, int, unsigned *);
    int (*power)(nvml_dev, unsigned *);
    int (*throttle)(nvml_dev, unsigned long long *);
} nv;

#define NVML_OK 0
#define NVML_INSUFFICIENT_SIZE 7

static void *sym(const char *a, const char *b)
{
    void *p = dlsym(nv.lib, a);
    return p || !b ? p : dlsym(nv.lib, b);
}

/* Parse "dddd:bb:dd.f" (any domain width) into its numbers. */
static int pci_split(const char *pci, unsigned *dom, unsigned *bus, unsigned *dev)
{
    unsigned fn;
    return sscanf(pci, "%x:%x:%x.%x", dom, bus, dev, &fn) == 4 ? 0 : -1;
}

static int nvml_open(const char *pci)
{
    if (nv.ok)
        return 0;
    nv.lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!nv.lib)
        return -1;
    *(void **)&nv.init = sym("nvmlInit_v2", "nvmlInit");
    *(void **)&nv.shutdown = sym("nvmlShutdown", NULL);
    *(void **)&nv.by_pci = sym("nvmlDeviceGetHandleByPciBusId_v2", "nvmlDeviceGetHandleByPciBusId");
    *(void **)&nv.count = sym("nvmlDeviceGetCount_v2", "nvmlDeviceGetCount");
    *(void **)&nv.by_index = sym("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
    *(void **)&nv.pci_info = sym("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2");
    *(void **)&nv.name = sym("nvmlDeviceGetName", NULL);
    *(void **)&nv.uuid = sym("nvmlDeviceGetUUID", NULL);
    *(void **)&nv.serial = sym("nvmlDeviceGetSerial", NULL);
    *(void **)&nv.vbios = sym("nvmlDeviceGetVbiosVersion", NULL);
    *(void **)&nv.driver = sym("nvmlSystemGetDriverVersion", NULL);
    *(void **)&nv.ecc_mode = sym("nvmlDeviceGetEccMode", NULL);
    *(void **)&nv.ecc_total = sym("nvmlDeviceGetTotalEccErrors", NULL);
    *(void **)&nv.retired = sym("nvmlDeviceGetRetiredPages", NULL);
    *(void **)&nv.retired_pending = sym("nvmlDeviceGetRetiredPagesPendingStatus", NULL);
    *(void **)&nv.procs = sym("nvmlDeviceGetComputeRunningProcesses", NULL);
    *(void **)&nv.power_limit = sym("nvmlDeviceGetPowerManagementLimit", NULL);
    *(void **)&nv.temp = sym("nvmlDeviceGetTemperature", NULL);
    *(void **)&nv.clock = sym("nvmlDeviceGetClockInfo", NULL);
    *(void **)&nv.power = sym("nvmlDeviceGetPowerUsage", NULL);
    *(void **)&nv.throttle = sym("nvmlDeviceGetCurrentClocksThrottleReasons", NULL);
    if (!nv.init || nv.init() != NVML_OK) {
        dlclose(nv.lib);
        memset(&nv, 0, sizeof(nv));
        return -1;
    }
    int found = nv.by_pci && nv.by_pci(pci, &nv.dev) == NVML_OK;
    unsigned dom, bus, dev, n = 0;
    if (!found && nv.count && nv.by_index && nv.pci_info && pci_split(pci, &dom, &bus, &dev) == 0 &&
        nv.count(&n) == NVML_OK) {
        for (unsigned i = 0; i < n && !found; i++) {
            nvml_pci info;
            nvml_dev d;
            if (nv.by_index(i, &d) == NVML_OK && nv.pci_info(d, &info) == NVML_OK &&
                info.domain == dom && info.bus == bus && info.device == dev) {
                nv.dev = d;
                found = 1;
            }
        }
    }
    if (!found) {
        if (nv.shutdown)
            nv.shutdown();
        dlclose(nv.lib);
        memset(&nv, 0, sizeof(nv));
        return -1;
    }
    nv.ok = 1;
    return 0;
}

static void nvml_close(void)
{
    if (!nv.ok)
        return;
    if (nv.shutdown)
        nv.shutdown();
    dlclose(nv.lib);
    memset(&nv, 0, sizeof(nv));
}

/* Pages retired for `cause`, or -1. A real buffer: a NULL one with count 0 is refused by some
 * drivers when there are no pages (seen: -1 for SBE while nvidia-smi said 0). */
static long long retired_count(int cause)
{
    unsigned long long addrs[64];
    unsigned cnt = 64;
    if (!nv.retired)
        return -1;
    int rc = nv.retired(nv.dev, cause, &cnt, addrs);
    return rc == NVML_OK || rc == NVML_INSUFFICIENT_SIZE ? (long long)cnt : -1;
}

static void nvml_identity(gh_identity *id)
{
    snprintf(id->source, sizeof(id->source), "nvml");
    if (nv.name)
        nv.name(nv.dev, id->name, sizeof(id->name));
    if (nv.uuid)
        nv.uuid(nv.dev, id->uuid, sizeof(id->uuid));
    if (nv.serial)
        nv.serial(nv.dev, id->serial, sizeof(id->serial));
    if (nv.vbios)
        nv.vbios(nv.dev, id->vbios, sizeof(id->vbios));
    if (nv.driver)
        nv.driver(id->driver, sizeof(id->driver));
    int cur, pend;
    if (nv.ecc_mode && nv.ecc_mode(nv.dev, &cur, &pend) == NVML_OK) {
        id->ecc_current = cur != 0;
        id->ecc_pending = pend != 0;
    }
    unsigned long long v;
    long long *ecc[4] = { &id->ecc_sbe_vol, &id->ecc_sbe_agg, &id->ecc_dbe_vol, &id->ecc_dbe_agg };
    for (int k = 0; k < 4 && nv.ecc_total; k++)
        if (nv.ecc_total(nv.dev, k / 2, k % 2, &v) == NVML_OK)
            *ecc[k] = (long long)v;
    id->retired_sbe = retired_count(0);   /* multiple single-bit errors */
    id->retired_dbe = retired_count(1);   /* double-bit error */
    int p;
    if (nv.retired_pending && nv.retired_pending(nv.dev, &p) == NVML_OK)
        id->retired_pending = p != 0;
    unsigned cnt = 0;
    int rc = nv.procs ? nv.procs(nv.dev, &cnt, NULL) : -1;   /* count only: no struct layout */
    if (rc == NVML_OK || rc == NVML_INSUFFICIENT_SIZE)
        id->other_procs = (int)cnt;
    unsigned mw;
    if (nv.power_limit && nv.power_limit(nv.dev, &mw) == NVML_OK)
        id->power_limit_mw = mw;
}

/* ---- nvidia-smi -q ---- */

static long long smi_num(const char *v)
{
    if (!*v || !isdigit((unsigned char)*v))
        return -1;
    return strtoll(v, NULL, 10);
}

static int smi_state(const char *v)
{
    if (strncmp(v, "Enabled", 7) == 0 || strncmp(v, "Yes", 3) == 0)
        return 1;
    if (strncmp(v, "Disabled", 8) == 0 || strncmp(v, "No", 2) == 0)
        return 0;
    return -1;
}

static void trim(char *s)
{
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n - 1]))
        s[--n] = '\0';
}

int gh_smi_parse(const char *text, gh_identity *id)
{
    enum { DEPTH = 6 };
    char head[DEPTH][48] = { { 0 } };
    int head_ind[DEPTH] = { 0 };
    int depth = 0, gpus = 0;
    const char *p = text;
    while (p && *p) {
        const char *eol = strchr(p, '\n');
        size_t len = eol ? (size_t)(eol - p) : strlen(p);
        char line[256];
        snprintf(line, sizeof(line), "%.*s", (int)(len < 255 ? len : 255), p);
        p = eol ? eol + 1 : NULL;
        trim(line);
        int ind = 0;
        while (line[ind] == ' ')
            ind++;
        if (!line[ind])
            continue;
        /* "Key   : Value" (the value may hold colons, e.g. a bus id); a line without " : " is a
         * section header ("ECC Errors", "GPU 00000000:05:00.0"). */
        char *key = line + ind, *colon = strstr(key, " : "), *val = NULL;
        size_t kl = strlen(key);
        if (colon) {
            *colon = '\0';
            val = colon + 3;
        } else if (kl >= 2 && strcmp(key + kl - 2, " :") == 0) {
            key[kl - 2] = '\0';
            val = key + kl - 1;   /* empty value */
            *val = '\0';
        }
        if (val) {
            while (*val == ' ')
                val++;
            trim(key);
        }
        while (depth > 0 && head_ind[depth - 1] >= ind)
            depth--;
        if (!val) {
            if (strncmp(key, "GPU ", 4) == 0 && ind == 0) {
                if (gpus++)
                    break;   /* one GPU: the first section */
                snprintf(id->pci, sizeof(id->pci), "%s", key + 4);
                depth = 0;
                continue;
            }
            if (depth < DEPTH) {
                snprintf(head[depth], sizeof(head[depth]), "%s", key);
                head_ind[depth++] = ind;
            }
            continue;
        }
        char path[256];
        size_t pl = 0;
        path[0] = '\0';
        for (int d = 0; d < depth; d++)
            pl += (size_t)snprintf(path + pl, sizeof(path) - pl, "%s/", head[d]);
        snprintf(path + pl, sizeof(path) - pl, "%s", key);

        if (strcmp(path, "Driver Version") == 0)
            snprintf(id->driver, sizeof(id->driver), "%s", val);
        else if (strcmp(path, "Product Name") == 0)
            snprintf(id->name, sizeof(id->name), "%s", val);
        else if (strcmp(path, "Serial Number") == 0)
            snprintf(id->serial, sizeof(id->serial), "%s", val);
        else if (strcmp(path, "GPU UUID") == 0)
            snprintf(id->uuid, sizeof(id->uuid), "%s", val);
        else if (strcmp(path, "VBIOS Version") == 0)
            snprintf(id->vbios, sizeof(id->vbios), "%s", val);
        else if (strcmp(path, "Ecc Mode/Current") == 0)
            id->ecc_current = smi_state(val);
        else if (strcmp(path, "Ecc Mode/Pending") == 0)
            id->ecc_pending = smi_state(val);
        else if (strcmp(path, "ECC Errors/Volatile/Single Bit/Total") == 0)
            id->ecc_sbe_vol = smi_num(val);
        else if (strcmp(path, "ECC Errors/Volatile/Double Bit/Total") == 0)
            id->ecc_dbe_vol = smi_num(val);
        else if (strcmp(path, "ECC Errors/Aggregate/Single Bit/Total") == 0)
            id->ecc_sbe_agg = smi_num(val);
        else if (strcmp(path, "ECC Errors/Aggregate/Double Bit/Total") == 0)
            id->ecc_dbe_agg = smi_num(val);
        else if (strcmp(path, "Retired Pages/Single Bit ECC") == 0)
            id->retired_sbe = smi_num(val);
        else if (strcmp(path, "Retired Pages/Double Bit ECC") == 0)
            id->retired_dbe = smi_num(val);
        else if (strcmp(path, "Retired Pages/Pending Page Blacklist") == 0 ||
                 strcmp(path, "Retired Pages/Pending Page Retirement") == 0 ||
                 strcmp(path, "Retired Pages/Pending") == 0)
            id->retired_pending = smi_state(val);
        else if (strcmp(path, "Power Readings/Power Limit") == 0 && smi_num(val) >= 0)
            id->power_limit_mw = (unsigned)(strtod(val, NULL) * 1000.0);
    }
    if (!gpus)
        return -1;
    snprintf(id->source, sizeof(id->source), "nvidia-smi");
    return 0;
}

/* Only hex digits, ':' and '.': safe to place in a command line. */
static int pci_safe(const char *pci)
{
    if (!*pci || strlen(pci) > 20)
        return 0;
    for (const char *c = pci; *c; c++)
        if (!isxdigit((unsigned char)*c) && *c != ':' && *c != '.')
            return 0;
    return 1;
}

static int smi_identity(const char *pci, gh_identity *id)
{
    if (!pci_safe(pci))
        return -1;
    char cmd[96];
    snprintf(cmd, sizeof(cmd), "nvidia-smi -q -i %s 2>/dev/null", pci);
    FILE *f = popen(cmd, "r");
    if (!f)
        return -1;
    size_t cap = 1 << 16, n = 0;
    char *buf = malloc(cap + 1);
    while (buf && n < cap) {
        size_t got = fread(buf + n, 1, cap - n, f);
        if (!got)
            break;
        n += got;
    }
    pclose(f);
    if (!buf)
        return -1;
    buf[n] = '\0';
    int rc = gh_smi_parse(buf, id);
    free(buf);
    return rc;
}

int gh_identity_read(const char *pci, gh_identity *id)
{
    if (nvml_open(pci) == 0) {
        nvml_identity(id);
        nvml_close();
        if (!id->pci[0])
            snprintf(id->pci, sizeof(id->pci), "%s", pci);
        return 0;
    }
    int rc = smi_identity(pci, id);
    if (!id->pci[0])
        snprintf(id->pci, sizeof(id->pci), "%s", pci);
    return rc;
}

int gh_sampler_open(const char *pci)
{
    return nvml_open(pci);
}

int gh_sample_read(gh_sample *s)
{
    memset(s, 0, sizeof(*s));
    if (!nv.ok)
        return -1;
    int got = 0;
    got += nv.clock && nv.clock(nv.dev, 1, &s->sm_mhz) == NVML_OK;
    got += nv.clock && nv.clock(nv.dev, 2, &s->mem_mhz) == NVML_OK;
    got += nv.temp && nv.temp(nv.dev, 0, &s->temp_c) == NVML_OK;
    got += nv.power && nv.power(nv.dev, &s->power_mw) == NVML_OK;
    got += nv.throttle && nv.throttle(nv.dev, &s->throttle) == NVML_OK;
    return got ? 0 : -1;
}

void gh_sampler_close(void)
{
    nvml_close();
}

void gh_load_add(gh_load *l, const gh_sample *s)
{
    /* Clocks only while busy: an idle die (the retention wait) drops to its idle clock. */
    if (!(s->throttle & GH_THR_GPU_IDLE)) {
        if (!l->busy_samples || s->sm_mhz < l->sm_min)
            l->sm_min = s->sm_mhz;
        if (s->sm_mhz > l->sm_max)
            l->sm_max = s->sm_mhz;
        if (!l->busy_samples || s->mem_mhz < l->mem_min)
            l->mem_min = s->mem_mhz;
        if (s->mem_mhz > l->mem_max)
            l->mem_max = s->mem_mhz;
        l->busy_samples++;
    }
    if (s->temp_c > l->temp_max)
        l->temp_max = s->temp_c;
    double w = s->power_mw / 1000.0;
    if (w > l->power_max_w)
        l->power_max_w = w;
    l->power_mean_w = (l->power_mean_w * l->samples + w) / (l->samples + 1);
    l->throttle_seen |= s->throttle;
    l->samples++;
}
