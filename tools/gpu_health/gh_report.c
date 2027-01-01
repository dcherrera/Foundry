/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_report.c
 * @brief Verdict, JSON report, one-line result and report comparison for the GPU health tool.
 *
 * @status complete
 * @issues none
 * @todo none
 */

#include "gh_report.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

void gh_identity_init(gh_identity *id)
{
    memset(id, 0, sizeof(*id));
    snprintf(id->source, sizeof(id->source), "none");
    id->ecc_current = id->ecc_pending = -1;
    id->ecc_sbe_vol = id->ecc_dbe_vol = id->ecc_sbe_agg = id->ecc_dbe_agg = -1;
    id->retired_sbe = id->retired_dbe = -1;
    id->retired_pending = -1;
    id->other_procs = -1;
}

void gh_report_init(gh_report *r)
{
    memset(r, 0, sizeof(*r));
    r->die = -1;
    gh_identity_init(&r->id);
}

uint64_t gh_report_mismatches(const gh_report *r)
{
    uint64_t n = r->inject ? 0 : (uint64_t)r->events_total;
    for (int i = 0; i < r->n_mem; i++)
        n += r->mem[i].mismatches;
    return n;
}

/* Append "; text" to a fixed buffer (truncating, never overflowing). */
static void add(char *buf, size_t n, const char *fmt, ...)
{
    size_t len = strlen(buf);
    if (len + 3 >= n)
        return;
    if (len) {
        memcpy(buf + len, "; ", 3);
        len += 2;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf + len, n - len, fmt, ap);
    va_end(ap);
}

int gh_verdict(gh_report *r)
{
    r->reasons[0] = r->warnings[0] = '\0';
    const gh_identity *id = &r->id;
    if (r->error[0])
        add(r->reasons, sizeof(r->reasons), "error: %s", r->error);
    for (int i = 0; i < r->n_mem; i++) {
        const gh_mem_result *m = &r->mem[i];
        if (!m->ran)
            continue;
        if (r->inject && !m->no_inject) {
            int found = m->mismatches == 1 && m->n_kept == 1 &&
                        m->kept[0].offset == m->inject_offset &&
                        (m->kept[0].expected ^ m->kept[0].got) == m->inject_mask;
            if (!m->injected)
                add(r->reasons, sizeof(r->reasons), "%s: no fault injected", m->name);
            else if (!found)
                add(r->reasons, sizeof(r->reasons),
                    "%s: injected flip not found (%" PRIu64 " mismatches)", m->name,
                    m->mismatches);
        } else if (m->mismatches) {
            add(r->reasons, sizeof(r->reasons), "%s: %" PRIu64 " mismatches", m->name,
                m->mismatches);
        }
    }
    if (r->inject && r->watch_ran) {
        if (r->events_total != 1 || r->n_events != 1 || r->events[0].offset != r->watch_offset)
            add(r->reasons, sizeof(r->reasons), "watch: injected flip not seen (%d changes)",
                r->events_total);
    } else if (r->events_total) {
        add(r->reasons, sizeof(r->reasons), "watch: %d changes", r->events_total);
    }
    /* Card faults outside the memory tests: an inject run only proves the tests see a fault, so
     * there they are warnings. ECC errors since boot fail; lifetime counts and pages already
     * retired warn. */
    char *hard = r->inject ? r->warnings : r->reasons;
    size_t hard_n = r->inject ? sizeof(r->warnings) : sizeof(r->reasons);
    for (int i = 0; i < r->n_comp; i++) {
        const gh_comp_result *c = &r->comp[i];
        if (c->ran && !c->pass)
            add(hard, hard_n, "%s: %s", c->name,
                c->deterministic ? "over the error bar" : "not deterministic");
    }
    if (id->ecc_dbe_vol > 0)
        add(hard, hard_n, "%lld ECC double-bit errors since boot", id->ecc_dbe_vol);
    if (id->retired_pending == 1)
        add(hard, hard_n, "page retirement pending (needs a reset)");
    if (id->ecc_dbe_agg > 0)
        add(r->warnings, sizeof(r->warnings), "%lld ECC double-bit errors in the card's lifetime",
            id->ecc_dbe_agg);
    if (id->retired_dbe > 0)
        add(r->warnings, sizeof(r->warnings),
            "%lld pages retired for double-bit errors (an earlier uncorrectable error)",
            id->retired_dbe);

    if (id->ecc_current == 0)
        add(r->warnings, sizeof(r->warnings), "ECC is off: bit flips are neither corrected nor counted");
    if (id->ecc_sbe_vol > 0 || id->ecc_sbe_agg > 0)
        add(r->warnings, sizeof(r->warnings), "ECC single-bit errors (volatile %lld, aggregate %lld)",
            id->ecc_sbe_vol, id->ecc_sbe_agg);
    if (id->retired_sbe > 0)
        add(r->warnings, sizeof(r->warnings), "%lld pages retired for single-bit errors",
            id->retired_sbe);
    unsigned long long bad = r->load.throttle_seen &
        (GH_THR_HW_SLOWDOWN | GH_THR_SW_THERMAL | GH_THR_HW_THERMAL | GH_THR_HW_POWER_BRAKE);
    if (bad) {
        char t[128];
        gh_throttle_str(bad, t, sizeof(t));
        add(r->warnings, sizeof(r->warnings), "throttled: %s", t);
    }
    if (r->load.temp_max >= 85)
        add(r->warnings, sizeof(r->warnings), "hot: %u C", r->load.temp_max);
    if (id->other_procs > 0)
        add(r->warnings, sizeof(r->warnings), "%d other processes on the die", id->other_procs);

    int fail = r->reasons[0] != '\0';
    snprintf(r->verdict, sizeof(r->verdict), "%s", fail ? "FAIL" : "PASS");
    return fail;
}

void gh_bits_str(uint32_t x, char *buf, size_t n)
{
    int count = 0;
    size_t len = 0;
    buf[0] = '\0';
    for (int b = 0; b < 32; b++)
        count += (x >> b) & 1u;
    len = (size_t)snprintf(buf, n, count == 1 ? "bit " : "bits ");
    int first = 1;
    for (int b = 0; b < 32 && len < n; b++) {
        if (!((x >> b) & 1u))
            continue;
        len += (size_t)snprintf(buf + len, n - len, first ? "%d" : ",%d", b);
        first = 0;
    }
    if (!count)
        snprintf(buf, n, "none");
}

void gh_throttle_str(unsigned long long t, char *buf, size_t n)
{
    static const struct { unsigned long long bit; const char *name; } k[] = {
        { GH_THR_GPU_IDLE, "gpu_idle" },       { GH_THR_APP_CLOCKS, "app_clocks" },
        { GH_THR_SW_POWER_CAP, "sw_power_cap" }, { GH_THR_HW_SLOWDOWN, "hw_slowdown" },
        { GH_THR_SYNC_BOOST, "sync_boost" },   { GH_THR_SW_THERMAL, "sw_thermal" },
        { GH_THR_HW_THERMAL, "hw_thermal" },   { GH_THR_HW_POWER_BRAKE, "hw_power_brake" },
        { GH_THR_DISPLAY_CLOCKS, "display_clocks" },
    };
    size_t len = 0;
    buf[0] = '\0';
    for (size_t i = 0; i < sizeof(k) / sizeof(k[0]) && len < n; i++)
        if (t & k[i].bit)
            len += (size_t)snprintf(buf + len, n - len, len ? ",%s" : "%s", k[i].name);
    if (!buf[0])
        snprintf(buf, n, "none");
}

/* ---- JSON ---- */

static void jstr(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\')
            fprintf(f, "\\%c", c);
        else if (c < 0x20)
            fprintf(f, "\\u%04x", c);
        else
            fputc(c, f);
    }
    fputc('"', f);
}

static void kstr(FILE *f, const char *k, const char *v, int comma)
{
    fprintf(f, "    \"%s\": ", k);
    jstr(f, v);
    fputs(comma ? ",\n" : "\n", f);
}

static void knum(FILE *f, const char *k, double v, int comma)
{
    fprintf(f, "    \"%s\": %.6g%s\n", k, v, comma ? "," : "");
}

static double best(const gh_report *r, int read)
{
    double b = 0;
    for (int i = 0; i < r->n_mem; i++) {
        double v = read ? r->mem[i].read_gbs : r->mem[i].write_gbs;
        if (v > b)
            b = v;
    }
    return b;
}

static int comp_fails(const gh_report *r)
{
    int n = 0;
    for (int i = 0; i < r->n_comp; i++)
        n += r->comp[i].ran && !r->comp[i].pass;
    return n;
}

static void write_mem(const gh_mem_result *m, FILE *f, int comma)
{
    fprintf(f, "    {\"name\": ");
    jstr(f, m->name);
    fprintf(f, ", \"seed\": %u, \"bytes\": %" PRIu64 ", \"passes\": %d, \"seconds\": %.3f,"
               " \"write_gbs\": %.2f, \"read_gbs\": %.2f, \"mismatches\": %" PRIu64,
            m->seed, m->bytes, m->passes, m->seconds, m->write_gbs, m->read_gbs, m->mismatches);
    if (m->injected)
        fprintf(f, ", \"inject_offset\": %" PRIu64 ", \"inject_mask\": %u", m->inject_offset,
                m->inject_mask);
    fprintf(f, ", \"kept\": [");
    for (int k = 0; k < m->n_kept; k++) {
        char bits[160];
        gh_bits_str(m->kept[k].expected ^ m->kept[k].got, bits, sizeof(bits));
        fprintf(f, "%s{\"offset\": %" PRIu64 ", \"addr\": \"0x%" PRIx64 "\", \"expected\": \"0x%08x\", \"got\": \"0x%08x\", \"bits\": \"%s\"}",
                k ? ", " : "", m->kept[k].offset, m->kept[k].addr, m->kept[k].expected, m->kept[k].got, bits);
    }
    fprintf(f, "]}%s\n", comma ? "," : "");
}

void gh_report_write_json(const gh_report *r, FILE *f)
{
    const gh_identity *id = &r->id;
    char thr[160];
    gh_throttle_str(r->load.throttle_seen, thr, sizeof(thr));
    fprintf(f, "{\n  \"tool\": \"foundry gpu_health\",\n  \"version\": \"%s\",\n", GH_VERSION);
    fprintf(f, "  \"summary\": {\n");
    kstr(f, "verdict", r->verdict, 1);
    kstr(f, "timestamp", r->timestamp, 1);
    kstr(f, "name", id->name, 1);
    kstr(f, "uuid", id->uuid, 1);
    kstr(f, "serial", id->serial, 1);
    kstr(f, "pci", id->pci, 1);
    kstr(f, "vbios", id->vbios, 1);
    kstr(f, "driver", id->driver, 1);
    knum(f, "inject", r->inject, 1);
    knum(f, "pass", strcmp(r->verdict, "PASS") == 0, 1);
    knum(f, "mismatches_total", (double)gh_report_mismatches(r), 1);
    knum(f, "compute_fail", comp_fails(r), 1);
    knum(f, "ecc_current", id->ecc_current, 1);
    knum(f, "ecc_sbe_volatile", (double)id->ecc_sbe_vol, 1);
    knum(f, "ecc_dbe_volatile", (double)id->ecc_dbe_vol, 1);
    knum(f, "ecc_sbe_aggregate", (double)id->ecc_sbe_agg, 1);
    knum(f, "ecc_dbe_aggregate", (double)id->ecc_dbe_agg, 1);
    knum(f, "retired_sbe", (double)id->retired_sbe, 1);
    knum(f, "retired_dbe", (double)id->retired_dbe, 1);
    knum(f, "retired_pending", id->retired_pending, 1);
    knum(f, "tested_mib", (double)(r->tested_bytes >> 20), 1);
    knum(f, "dev_write_gbs", best(r, 0), 1);
    knum(f, "dev_read_gbs", best(r, 1), 1);
    knum(f, "h2d_gbs", r->h2d_gbs, 1);
    knum(f, "d2h_gbs", r->d2h_gbs, 1);
    knum(f, "sm_clock_min_mhz", r->load.sm_min, 1);
    knum(f, "temp_max_c", r->load.temp_max, 1);
    knum(f, "power_max_w", r->load.power_max_w, 0);
    fprintf(f, "  },\n");

    fprintf(f, "  \"run\": {\n");
    knum(f, "die", r->die, 1);
    kstr(f, "host_index", r->host_index, 1);
    kstr(f, "identity_source", id->source, 1);
    knum(f, "ecc_pending", id->ecc_pending, 1);
    knum(f, "other_procs", id->other_procs, 1);
    knum(f, "power_limit_w", id->power_limit_mw / 1000.0, 1);
    knum(f, "total_mib", (double)(r->total_bytes >> 20), 1);
    knum(f, "free_mib", (double)(r->free_bytes >> 20), 1);
    fprintf(f, "    \"region_base\": \"0x%" PRIx64 "\",\n", r->region_base);
    kstr(f, "error", r->error, 1);
    kstr(f, "reasons", r->reasons, 1);
    kstr(f, "warnings", r->warnings, 0);
    fprintf(f, "  },\n");

    fprintf(f, "  \"memory\": [\n");
    for (int i = 0; i < r->n_mem; i++)
        write_mem(&r->mem[i], f, i + 1 < r->n_mem);
    fprintf(f, "  ],\n  \"compute\": [\n");
    for (int i = 0; i < r->n_comp; i++) {
        const gh_comp_result *c = &r->comp[i];
        fprintf(f, "    {\"name\": ");
        jstr(f, c->name);
        fprintf(f, ", \"shape\": ");
        jstr(f, c->shape);
        fprintf(f, ", \"pass\": %d, \"max_err_over_bar\": %.4g, \"reps\": %d, \"deterministic\": %d}%s\n",
                c->pass, c->max_err, c->reps, c->deterministic, i + 1 < r->n_comp ? "," : "");
    }
    fprintf(f, "  ],\n  \"watch\": {\"ran\": %d, \"offset\": %" PRIu64 ", \"minutes\": %.2f,"
               " \"changes\": %d, \"events\": [",
            r->watch_ran, r->watch_offset, r->watch_minutes, r->events_total);
    for (int i = 0; i < r->n_events; i++)
        fprintf(f, "%s{\"t_s\": %.1f, \"offset\": %" PRIu64 ", \"expected\": \"0x%08x\", \"got\": \"0x%08x\"}",
                i ? ", " : "", r->events[i].t_s, r->events[i].offset, r->events[i].expected,
                r->events[i].got);
    fprintf(f, "]},\n  \"load\": {\"samples\": %d, \"busy_samples\": %d, \"sm_mhz\": [%u, %u], \"mem_mhz\": [%u, %u],"
               " \"temp_max_c\": %u, \"power_max_w\": %.1f, \"power_mean_w\": %.1f,"
               " \"throttle_seen\": \"%s\"}\n}\n",
            r->load.samples, r->load.busy_samples, r->load.sm_min, r->load.sm_max, r->load.mem_min, r->load.mem_max,
            r->load.temp_max, r->load.power_max_w, r->load.power_mean_w, thr);
}

void gh_report_line(const gh_report *r, FILE *f)
{
    fprintf(f, "GPU-HEALTH die %d %s (pci %s, serial %s): %s", r->die,
            r->id.name[0] ? r->id.name : "?", r->id.pci[0] ? r->id.pci : "?",
            r->id.serial[0] ? r->id.serial : "?", r->verdict);
    if (r->reasons[0])
        fprintf(f, " [%s]", r->reasons);
    if (r->warnings[0])
        fprintf(f, " warnings: %s", r->warnings);
    fputc('\n', f);
}

/* ---- summary parse + compare ---- */

static const char *skip_ws(const char *p)
{
    while (*p && isspace((unsigned char)*p))
        p++;
    return p;
}

/* A JSON string at p (p at the opening quote) into out; returns the char after it, or NULL. */
static const char *read_str(const char *p, char *out, size_t n)
{
    if (*p != '"')
        return NULL;
    size_t len = 0;
    for (p++; *p && *p != '"'; p++) {
        char c = *p;
        if (c == '\\') {
            p++;
            if (!*p)
                return NULL;
            c = *p == 'n' ? '\n' : *p == 'u' ? '?' : *p;
            if (*p == 'u') {
                for (int k = 0; k < 4 && p[1]; k++)
                    p++;
            }
        }
        if (len + 1 < n)
            out[len++] = c;
    }
    if (*p != '"')
        return NULL;
    out[len] = '\0';
    return p + 1;
}

int gh_summary_parse(const char *json, gh_summary *s)
{
    memset(s, 0, sizeof(*s));
    const char *p = json ? strstr(json, "\"summary\"") : NULL;
    if (!p)
        return -1;
    p = skip_ws(p + 9);
    if (*p++ != ':')
        return -1;
    p = skip_ws(p);
    if (*p++ != '{')
        return -1;
    for (;;) {
        p = skip_ws(p);
        if (*p == '}')
            return 0;
        if (s->n >= GH_SUM_MAX)
            return -1;
        int i = s->n;
        p = read_str(p, s->key[i], sizeof(s->key[i]));
        if (!p)
            return -1;
        p = skip_ws(p);
        if (*p++ != ':')
            return -1;
        p = skip_ws(p);
        if (*p == '"') {
            p = read_str(p, s->str[i], sizeof(s->str[i]));
            if (!p)
                return -1;
        } else {
            char *end;
            s->num[i] = strtod(p, &end);
            if (end == p)
                return -1;
            snprintf(s->str[i], sizeof(s->str[i]), "%.*s", (int)(end - p), p);
            s->is_num[i] = 1;
            p = end;
        }
        s->n++;
        p = skip_ws(p);
        if (*p == ',')
            p++;
        else if (*p != '}')
            return -1;
    }
}

int gh_summary_find(const gh_summary *s, const char *key)
{
    for (int i = 0; i < s->n; i++)
        if (strcmp(s->key[i], key) == 0)
            return i;
    return -1;
}

/* How a key is judged: UP = any rise is a regression, DROP10 = a fall of more than 10%, PASS = 1 -> 0. */
enum { RULE_NONE, RULE_UP, RULE_DROP10, RULE_PASS };

static int rule_of(const char *k)
{
    static const char *up[] = { "mismatches_total", "compute_fail", "ecc_sbe_volatile",
                                "ecc_dbe_volatile", "ecc_sbe_aggregate", "ecc_dbe_aggregate",
                                "retired_sbe", "retired_dbe", "retired_pending" };
    static const char *drop[] = { "dev_write_gbs", "dev_read_gbs", "h2d_gbs", "d2h_gbs" };
    for (size_t i = 0; i < sizeof(up) / sizeof(up[0]); i++)
        if (strcmp(k, up[i]) == 0)
            return RULE_UP;
    for (size_t i = 0; i < sizeof(drop) / sizeof(drop[0]); i++)
        if (strcmp(k, drop[i]) == 0)
            return RULE_DROP10;
    return strcmp(k, "pass") == 0 ? RULE_PASS : RULE_NONE;
}

int gh_compare(const gh_summary *o, const gh_summary *n, int force, FILE *out)
{
    int io = gh_summary_find(o, "uuid"), in = gh_summary_find(n, "uuid");
    if (io >= 0 && in >= 0 && strcmp(o->str[io], n->str[in]) != 0) {
        fprintf(out, "different cards: uuid %s vs %s\n", o->str[io], n->str[in]);
        if (!force)
            return -1;
    }
    int regress = 0;
    for (int i = 0; i < n->n; i++) {
        int j = gh_summary_find(o, n->key[i]);
        const char *was = j >= 0 ? o->str[j] : "-";
        int bad = 0;
        if (j >= 0 && n->is_num[i] && o->is_num[j]) {
            double a = o->num[j], b = n->num[i];
            switch (rule_of(n->key[i])) {
            case RULE_UP:     bad = b > a && b > 0; break;
            case RULE_DROP10: bad = a > 0 && b < a * 0.9; break;
            case RULE_PASS:   bad = a == 1 && b == 0; break;
            default:          break;
            }
        }
        regress += bad;
        fprintf(out, "  %-20s %-24s -> %-24s%s\n", n->key[i], was, n->str[i],
                bad ? "  REGRESSION" : "");
    }
    fprintf(out, "%d regression%s\n", regress, regress == 1 ? "" : "s");
    return regress;
}
