/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_main.c
 * @brief gpu_health: one command tells one GPU die's health (identity + ECC, memory, retention,
 *        compute, sensors under load, transfer bandwidth) and saves a JSON report.
 *
 * Read only towards the card's settings: never sets clocks, ECC, power limits or persistence.
 * Refuses a die that other processes hold unless --allow-busy.
 *
 * Exit: 0 PASS, 1 FAIL, 2 could not run (usage, no driver, die busy).
 *
 * @status complete
 * @issues none
 * @todo none
 */

#include "gh_compute.h"
#include "gh_mem.h"
#include "gh_report.h"
#include "gh_smi.h"

#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    int die;
    const char *out_dir;
    uint64_t max_mib, reserve_mib, chunk_mib;
    uint32_t seed;
    int seed_set;
    char tests[128];
    double retention_min;
    int watch;
    uint64_t watch_off;
    double watch_min, watch_interval;
    int reps;
    double burn_s;
    int compute;
    int inject;
    int allow_busy;
} gh_opts;

static void usage(FILE *f)
{
    fprintf(f,
        "usage: gpu_health [-d N] [options]           test one die (CUDA ordinal N, default 0)\n"
        "       gpu_health compare OLD.json NEW.json [--force]\n"
        "       gpu_health smi-parse FILE              parse a saved `nvidia-smi -q`\n"
        "options:\n"
        "  --out DIR           report directory (default gpu_health_reports)\n"
        "  --mib N             test at most N MiB (default: all free memory minus --reserve)\n"
        "  --reserve MIB       leave this much device memory free (default 192)\n"
        "  --chunk MIB         allocation chunk (default 256)\n"
        "  --seed S            random seed (default: from the clock; always reported)\n"
        "  --tests LIST        memory tests, comma separated, or none\n"
        "                      (default walk1,walk0,own_addr,random,mov_inv)\n"
        "  --retention MIN     write, wait MIN minutes, re-read (default 5; 0 skips)\n"
        "  --watch OFF         restore-and-watch the words around byte OFF of the region\n"
        "                      (replaces the retention test)\n"
        "  --watch-min MIN     watch time (default 5)\n"
        "  --watch-interval S  seconds between polls (default 1)\n"
        "  --reps N            compute repetitions, all must be bit-identical (default 20)\n"
        "  --burn S            seconds of SGEMM load (default 60; 0 skips)\n"
        "  --no-compute        skip the compute checks\n"
        "  --quick             --retention 0 --burn 10 --reps 5\n"
        "  --inject            fault injection: flip one bit before each test's check;\n"
        "                      PASS means every test found its flip\n"
        "  --allow-busy        run even when other processes hold the die\n"
        "exit: 0 PASS, 1 FAIL, 2 could not run\n");
}

static int parse_u64(const char *s, uint64_t *v)
{
    char *end;
    errno = 0;
    unsigned long long x = strtoull(s, &end, 0);
    if (errno || end == s || *end)
        return -1;
    *v = x;
    return 0;
}

static int parse_dbl(const char *s, double *v)
{
    char *end;
    *v = strtod(s, &end);
    return end == s || *end || *v < 0 ? -1 : 0;
}

static int parse_args(int argc, char **argv, gh_opts *o)
{
    memset(o, 0, sizeof(*o));
    o->out_dir = "gpu_health_reports";
    o->reserve_mib = 192;
    o->chunk_mib = 256;
    snprintf(o->tests, sizeof(o->tests), "walk1,walk0,own_addr,random,mov_inv");
    o->retention_min = 5;
    o->watch_min = 5;
    o->watch_interval = 1;
    o->reps = 20;
    o->burn_s = 60;
    o->compute = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        uint64_t u;
        int used = 1;
        if (strcmp(a, "-d") == 0 && v && parse_u64(v, &u) == 0 && u < 64)
            o->die = (int)u;
        else if (strcmp(a, "--out") == 0 && v)
            o->out_dir = v;
        else if (strcmp(a, "--mib") == 0 && v && parse_u64(v, &o->max_mib) == 0)
            ;
        else if (strcmp(a, "--reserve") == 0 && v && parse_u64(v, &o->reserve_mib) == 0)
            ;
        else if (strcmp(a, "--chunk") == 0 && v && parse_u64(v, &o->chunk_mib) == 0 && o->chunk_mib)
            ;
        else if (strcmp(a, "--seed") == 0 && v && parse_u64(v, &u) == 0 && u <= 0xffffffffu) {
            o->seed = (uint32_t)u;
            o->seed_set = 1;
        } else if (strcmp(a, "--tests") == 0 && v)
            snprintf(o->tests, sizeof(o->tests), "%s", v);
        else if (strcmp(a, "--retention") == 0 && v && parse_dbl(v, &o->retention_min) == 0)
            ;
        else if (strcmp(a, "--watch") == 0 && v && parse_u64(v, &o->watch_off) == 0)
            o->watch = 1;
        else if (strcmp(a, "--watch-min") == 0 && v && parse_dbl(v, &o->watch_min) == 0)
            ;
        else if (strcmp(a, "--watch-interval") == 0 && v && parse_dbl(v, &o->watch_interval) == 0 &&
                 o->watch_interval > 0)
            ;
        else if (strcmp(a, "--reps") == 0 && v && parse_u64(v, &u) == 0 && u >= 1 && u <= 10000)
            o->reps = (int)u;
        else if (strcmp(a, "--burn") == 0 && v && parse_dbl(v, &o->burn_s) == 0)
            ;
        else {
            used = 0;
            if (strcmp(a, "--no-compute") == 0)
                o->compute = 0;
            else if (strcmp(a, "--quick") == 0) {
                o->retention_min = 0;
                o->burn_s = 10;
                o->reps = 5;
            } else if (strcmp(a, "--inject") == 0)
                o->inject = 1;
            else if (strcmp(a, "--allow-busy") == 0)
                o->allow_busy = 1;
            else
                return -1;
        }
        i += used;
    }
    return 0;
}

/* ---- sensor sampling thread ---- */

static gh_load g_load;
static int g_stop;

static void *sampler(void *arg)
{
    (void)arg;
    while (!__atomic_load_n(&g_stop, __ATOMIC_ACQUIRE)) {
        gh_sample s;
        if (gh_sample_read(&s) == 0)
            gh_load_add(&g_load, &s);
        usleep(250000);
    }
    return NULL;
}

/* ---- helpers ---- */

static int pci_of(int die, char *pci, size_t n)
{
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!lib)
        lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib)
        return -1;
    int (*get)(int *, int) = NULL;
    int (*bus)(char *, int, int) = NULL;
    int (*count)(int *) = NULL;
    *(void **)&get = dlsym(lib, "cuDeviceGet");
    *(void **)&bus = dlsym(lib, "cuDeviceGetPCIBusId");
    *(void **)&count = dlsym(lib, "cuDeviceGetCount");
    int dev = 0, cnt = 0, rc = -1;
    if (get && bus && count && count(&cnt) == 0 && die < cnt && get(&dev, die) == 0 &&
        bus(pci, (int)n, dev) == 0)
        rc = 0;
    dlclose(lib);
    return rc;
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

/* Pinned host <-> device copy bandwidth, best of 5 over 256 MiB. */
static void transfer_bw(fc_cuda_ctx *ctx, gh_report *r)
{
    const size_t n = (size_t)256 << 20;
    void *h = fc_host_alloc(ctx, n);
    fc_buffer *d = h ? fc_buffer_alloc_ctx(ctx, n) : NULL;
    if (h && d) {
        memset(h, 0x5a, n);
        for (int k = 0; k < 5; k++) {
            double t0 = now_s();
            fc_buffer_from_cpu_n(d, h, n);
            double t1 = now_s();
            fc_buffer_to_cpu_n(d, h, n);
            double t2 = now_s(), up = n / (t1 - t0) / 1e9, down = n / (t2 - t1) / 1e9;
            if (up > r->h2d_gbs)
                r->h2d_gbs = up;
            if (down > r->d2h_gbs)
                r->d2h_gbs = down;
        }
    }
    fc_buffer_free(d);
    if (h)
        fc_host_free(ctx, h);
}

static int has_test(const char *list, const char *name)
{
    size_t n = strlen(name);
    for (const char *p = list; (p = strstr(p, name)) != NULL; p += n)
        if ((p == list || p[-1] == ',') && (p[n] == ',' || p[n] == '\0'))
            return 1;
    return 0;
}

static void print_mem(const gh_mem_result *m)
{
    printf("  %-10s %8.1f s  write %6.1f GB/s  read %6.1f GB/s  passes %3d  mismatches %" PRIu64 "\n",
           m->name, m->seconds, m->write_gbs, m->read_gbs, m->passes, m->mismatches);
    for (int k = 0; k < m->n_kept && k < 16; k++) {
        char bits[160];
        gh_bits_str(m->kept[k].expected ^ m->kept[k].got, bits, sizeof(bits));
        printf("    offset %" PRIu64 " (addr 0x%" PRIx64 ") expected 0x%08x got 0x%08x %s\n",
               m->kept[k].offset, m->kept[k].addr, m->kept[k].expected, m->kept[k].got, bits);
    }
    fflush(stdout);
}

static int save_report(const gh_report *r, const char *dir, char *path, size_t n)
{
    if (mkdir(dir, 0755) != 0 && errno != EEXIST)
        return -1;
    char who[64];
    const char *src = r->id.serial[0] ? r->id.serial : r->id.pci;
    size_t k = 0;
    for (const char *c = src; *c && k + 1 < sizeof(who); c++)
        who[k++] = (*c == ':' || *c == '.' || *c == '/' || *c == ' ') ? '-' : *c;
    who[k] = '\0';
    snprintf(path, n, "%s/gpu_health_%s_%s.json", dir, k ? who : "unknown", r->timestamp);
    FILE *f = fopen(path, "w");
    if (!f)
        return -1;
    gh_report_write_json(r, f);
    return fclose(f);
}

static char *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    size_t cap = 1 << 20, n = 0;
    char *buf = malloc(cap + 1);
    if (buf)
        n = fread(buf, 1, cap, f);
    fclose(f);
    if (buf)
        buf[n] = '\0';
    return buf;
}

static int cmd_compare(int argc, char **argv)
{
    if (argc < 4) {
        usage(stderr);
        return 2;
    }
    int force = argc > 4 && strcmp(argv[4], "--force") == 0;
    char *a = read_file(argv[2]), *b = read_file(argv[3]);
    gh_summary sa, sb;
    int rc = 2;
    if (!a || !b || gh_summary_parse(a, &sa) || gh_summary_parse(b, &sb))
        fprintf(stderr, "gpu_health: cannot read the summary of %s or %s\n", argv[2], argv[3]);
    else {
        int n = gh_compare(&sa, &sb, force, stdout);
        rc = n < 0 ? 2 : n > 0;
    }
    free(a);
    free(b);
    return rc;
}

/* Parse a saved `nvidia-smi -q` and print what the fallback path would read. */
static int cmd_smi_parse(const char *path)
{
    char *text = read_file(path);
    gh_identity id;
    gh_identity_init(&id);
    int rc = text ? gh_smi_parse(text, &id) : -1;
    free(text);
    if (rc) {
        fprintf(stderr, "gpu_health: no GPU section in %s\n", path);
        return 2;
    }
    printf("name %s\npci %s\nserial %s\nuuid %s\nvbios %s\ndriver %s\n", id.name, id.pci,
           id.serial, id.uuid, id.vbios, id.driver);
    printf("ecc current %d pending %d\nsbe volatile %lld aggregate %lld\ndbe volatile %lld aggregate %lld\n",
           id.ecc_current, id.ecc_pending, id.ecc_sbe_vol, id.ecc_sbe_agg, id.ecc_dbe_vol,
           id.ecc_dbe_agg);
    printf("retired sbe %lld dbe %lld pending %d\npower limit %u mW\n", id.retired_sbe,
           id.retired_dbe, id.retired_pending, id.power_limit_mw);
    return 0;
}

/* ---- the run ---- */

static void run_memory(const gh_opts *o, fc_cuda_ctx *ctx, gh_report *r)
{
    gh_mem m;
    int ok = gh_mem_open(&m, ctx, o->max_mib << 20, o->reserve_mib << 20, o->chunk_mib << 20) == 0;
    m.inject = o->inject;
    m.inject_seed = o->seed ^ 0xa5a5a5a5u;
    r->tested_bytes = m.total_words * 4;
    r->region_base = m.n_chunks ? m.addr[0] : 0;
    printf("memory: %" PRIu64 " MiB in %d chunks (base 0x%" PRIx64 ")%s\n", r->tested_bytes >> 20,
           m.n_chunks, r->region_base, o->inject ? ", fault injection on" : "");
    fflush(stdout);
    for (int t = 0; ok && t < gh_mem_n_tests && r->n_mem < GH_MAX_MEM; t++) {
        if (!has_test(o->tests, gh_mem_tests[t]))
            continue;
        gh_mem_result *res = &r->mem[r->n_mem++];
        ok = gh_mem_run(&m, gh_mem_tests[t], o->seed, res) == 0;
        print_mem(res);
    }
    if (ok && o->watch && r->n_mem < GH_MAX_MEM) {
        printf("watch: offset %" PRIu64 " for %.1f min, every %.1f s\n", o->watch_off, o->watch_min,
               o->watch_interval);
        fflush(stdout);
        gh_mem_result *res = &r->mem[r->n_mem++];
        ok = gh_mem_watch(&m, o->seed + 1, o->watch_off, 4096, o->watch_min, o->watch_interval, r,
                          res) == 0;
        print_mem(res);
    } else if (ok && o->retention_min > 0 && r->n_mem < GH_MAX_MEM) {
        printf("retention: waiting %.1f min\n", o->retention_min);
        fflush(stdout);
        gh_mem_result *res = &r->mem[r->n_mem++];
        ok = gh_mem_retention(&m, o->seed + 1, o->retention_min, res) == 0;
        print_mem(res);
    }
    if (!ok && !r->error[0])
        snprintf(r->error, sizeof(r->error), "%s", m.error[0] ? m.error : "memory test failed");
    gh_mem_close(&m);
}

static int run(const gh_opts *o)
{
    gh_report r;
    gh_report_init(&r);
    r.die = o->die;
    r.inject = o->inject;
    const char *nvd = getenv("NVIDIA_VISIBLE_DEVICES");
    snprintf(r.host_index, sizeof(r.host_index), "%s", nvd ? nvd : "");
    time_t now = time(NULL);
    struct tm tm;
    gmtime_r(&now, &tm);
    strftime(r.timestamp, sizeof(r.timestamp), "%Y%m%dT%H%M%SZ", &tm);
    gh_opts opt = *o;
    if (!opt.seed_set)
        opt.seed = (uint32_t)now ^ (uint32_t)getpid() * 2654435761u;

    char pci[32] = "";
    if (!fc_driver_available() || pci_of(o->die, pci, sizeof(pci)) != 0) {
        fprintf(stderr, "gpu_health: no CUDA driver or no die %d\n", o->die);
        return 2;
    }
    gh_identity_read(pci, &r.id);
    printf("die %d: %s, pci %s, serial %s, vbios %s, driver %s (%s)\n", o->die, r.id.name,
           r.id.pci, r.id.serial, r.id.vbios, r.id.driver, r.id.source);
    printf("ECC: current %d pending %d (1 on, 0 off, -1 unknown); retired pages sbe %lld dbe %lld"
           " pending %d; seed %u\n", r.id.ecc_current, r.id.ecc_pending, r.id.retired_sbe,
           r.id.retired_dbe, r.id.retired_pending, opt.seed);
    fflush(stdout);
    if (r.id.other_procs > 0 && !o->allow_busy) {
        fprintf(stderr, "gpu_health: %d other processes hold die %d; not testing it (--allow-busy)\n",
                r.id.other_procs, o->die);
        return 2;
    }

    fc_cuda_ctx *ctx = fc_cuda_init_device(o->die);
    if (!ctx) {
        fprintf(stderr, "gpu_health: could not open die %d\n", o->die);
        return 2;
    }
    size_t free_b = 0, total_b = 0;
    fc_mem_info_ctx(ctx, &free_b, &total_b);
    r.free_bytes = free_b;
    r.total_bytes = total_b;

    pthread_t th;
    int sampling = gh_sampler_open(pci) == 0 && pthread_create(&th, NULL, sampler, NULL) == 0;

    transfer_bw(ctx, &r);
    printf("transfer: H2D %.2f GB/s, D2H %.2f GB/s (pinned)\n", r.h2d_gbs, r.d2h_gbs);
    fflush(stdout);
    if (o->compute) {
        gh_compute_run(ctx, opt.seed, o->reps, o->burn_s, &r);
        for (int i = 0; i < r.n_comp; i++)
            printf("  %-10s %-22s %s  max err %.3g of the bar, %d reps%s\n", r.comp[i].name,
                   r.comp[i].shape, r.comp[i].pass ? "ok  " : "FAIL", r.comp[i].max_err,
                   r.comp[i].reps, r.comp[i].deterministic ? "" : ", NOT bit-identical");
        fflush(stdout);
    }
    if (!r.error[0] && (strcmp(o->tests, "none") != 0 || o->watch || o->retention_min > 0))
        run_memory(&opt, ctx, &r);

    if (sampling) {
        __atomic_store_n(&g_stop, 1, __ATOMIC_RELEASE);
        pthread_join(th, NULL);
        r.load = g_load;
    }
    gh_sampler_close();
    fc_cuda_ctx_free(ctx);

    /* ECC counters and retired pages again: errors during the run count. */
    gh_identity after;
    gh_identity_init(&after);
    if (gh_identity_read(pci, &after) == 0) {
        r.id.ecc_sbe_vol = after.ecc_sbe_vol;
        r.id.ecc_dbe_vol = after.ecc_dbe_vol;
        r.id.ecc_sbe_agg = after.ecc_sbe_agg;
        r.id.ecc_dbe_agg = after.ecc_dbe_agg;
        r.id.retired_sbe = after.retired_sbe;
        r.id.retired_dbe = after.retired_dbe;
        r.id.retired_pending = after.retired_pending;
    }

    char thr[160];
    gh_throttle_str(r.load.throttle_seen, thr, sizeof(thr));
    printf("load: %d samples, SM %u-%u MHz, mem %u-%u MHz, max %u C, max %.1f W, throttle %s\n",
           r.load.samples, r.load.sm_min, r.load.sm_max, r.load.mem_min, r.load.mem_max,
           r.load.temp_max, r.load.power_max_w, thr);
    int failed = gh_verdict(&r);
    char path[512];
    if (save_report(&r, o->out_dir, path, sizeof(path)) == 0)
        printf("report: %s\n", path);
    else
        fprintf(stderr, "gpu_health: could not write the report in %s\n", o->out_dir);
    gh_report_line(&r, stdout);
    return failed;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "compare") == 0)
        return cmd_compare(argc, argv);
    if (argc > 2 && strcmp(argv[1], "smi-parse") == 0)
        return cmd_smi_parse(argv[2]);
    if (argc > 1 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0)) {
        usage(stdout);
        return 0;
    }
    gh_opts o;
    if (parse_args(argc, argv, &o) != 0) {
        usage(stderr);
        return 2;
    }
    return run(&o);
}
