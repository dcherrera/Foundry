/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_mem.c
 * @brief Host side of the GPU health memory tests (kernels in gh_kernels.cu).
 * @status complete
 * @issues none
 * @todo none
 *
 * A pass is a fill (timed: write GB/s) and a check (timed: read GB/s) of every chunk, or a
 * moving-inversion step (read, check, write the complement). The check kernels count every
 * mismatch and keep the first GH_DEV_RECS; the report keeps GH_MAX_KEPT per test.
 *
 * Fault injection (--inject): after a test's first fill the host reads one word, flips one bit
 * and writes it back, so the following check must report exactly that word and bit. That is the
 * proof each test can fail.
 */

#include "gh_mem.h"
#include "gh_pattern.h"
#include "gh_kernels_ptx.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define GH_DEV_RECS 4096u
#define GH_BLOCK 256u
#define GH_GRID 1024u

const char *const gh_mem_tests[] = { "walk1", "walk0", "own_addr", "random", "mov_inv" };
const int gh_mem_n_tests = (int)(sizeof(gh_mem_tests) / sizeof(gh_mem_tests[0]));

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

static int fail(gh_mem *m, const char *what)
{
    if (!m->error[0])
        snprintf(m->error, sizeof(m->error), "%s", what);
    return -1;
}

static int sync_dev(gh_mem *m)
{
    if (fc_event_record_ctx(m->ctx, m->ev) != 0 || fc_event_sync(m->ev) != 0)
        return fail(m, "device sync failed (kernel fault?)");
    return 0;
}

int gh_mem_open(gh_mem *m, fc_cuda_ctx *ctx, uint64_t max_bytes, uint64_t reserve_bytes,
                uint64_t chunk_bytes)
{
    memset(m, 0, sizeof(*m));
    m->ctx = ctx;
    m->mod = fc_module_load_ctx(ctx, gh_kernels_ptx);
    m->ev = fc_event_create_ctx(ctx);
    if (!m->mod || !fc_module_has(m->mod, "gh_fill") || !fc_module_has(m->mod, "gh_check") ||
        !fc_module_has(m->mod, "gh_mi_step"))
        return fail(m, "could not load the test kernels");
    if (!m->ev)
        return fail(m, "no CUDA events");
    m->cnt = fc_buffer_alloc_ctx(ctx, 4);
    m->rec = fc_buffer_alloc_ctx(ctx, (size_t)GH_DEV_RECS * 16);
    if (!m->cnt || !m->rec)
        return fail(m, "could not allocate the error buffers");

    size_t free_b = 0, total_b = 0;
    if (fc_mem_info_ctx(ctx, &free_b, &total_b) != 0)
        return fail(m, "cuMemGetInfo failed");
    uint64_t want = free_b > reserve_bytes ? free_b - reserve_bytes : 0;
    if (max_bytes && want > max_bytes)
        want = max_bytes;
    want &= ~(uint64_t)((1 << 20) - 1);
    uint64_t got = 0, cb = chunk_bytes;
    while (got < want && m->n_chunks < GH_MAX_CHUNKS && cb >= (1u << 20)) {
        uint64_t sz = want - got < cb ? want - got : cb;
        fc_buffer *b = fc_buffer_alloc_ctx(ctx, (size_t)sz);
        if (!b) {
            cb /= 2;    /* fragmented or the estimate was high: try smaller pieces */
            continue;
        }
        int i = m->n_chunks++;
        m->chunk[i] = b;
        m->words[i] = sz / 4;
        m->base_word[i] = m->total_words;
        m->addr[i] = fc_buffer_device_address(b);
        m->total_words += sz / 4;
        got += sz;
    }
    if (!m->n_chunks)
        return fail(m, "no device memory could be allocated");
    return 0;
}

void gh_mem_close(gh_mem *m)
{
    for (int i = 0; i < m->n_chunks; i++)
        fc_buffer_free(m->chunk[i]);
    fc_buffer_free(m->cnt);
    fc_buffer_free(m->rec);
    if (m->ev)
        fc_event_free(m->ev);
    fc_module_free(m->mod);
    m->n_chunks = 0;
}

/* Chunk of global word w (binary search over base_word). */
static int chunk_of(const gh_mem *m, uint64_t w)
{
    int lo = 0, hi = m->n_chunks - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (m->base_word[mid] <= w)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

/* One word through a view (host <-> device, blocking). */
static int word_io(gh_mem *m, uint64_t w, uint32_t *v, int write)
{
    int c = chunk_of(m, w);
    fc_buffer *view = fc_buffer_offset_view(m->chunk[c], (size_t)(w - m->base_word[c]) * 4);
    if (!view)
        return fail(m, "bad word offset");
    if (write)
        fc_buffer_from_cpu_n(view, v, 4);
    else
        fc_buffer_to_cpu_n(view, v, 4);
    fc_buffer_free_view(view);
    return 0;
}

static int launch_fill(gh_mem *m, int c, uint32_t mode, uint32_t a, uint32_t b)
{
    uint64_t p = m->addr[c], n = m->words[c], base = m->base_word[c];
    void *args[] = { &p, &n, &mode, &a, &b, &base };
    return fc_module_launch(m->mod, "gh_fill", GH_GRID, 1, GH_BLOCK, 0, args) ? fail(m, "fill launch failed") : 0;
}

static int launch_check(gh_mem *m, int c, uint32_t mode, uint32_t a, uint32_t b)
{
    uint64_t p = m->addr[c], n = m->words[c], base = m->base_word[c];
    uint64_t cnt = fc_buffer_device_address(m->cnt), rec = fc_buffer_device_address(m->rec);
    uint32_t cap = GH_DEV_RECS;
    void *args[] = { &p, &n, &mode, &a, &b, &base, &cnt, &rec, &cap };
    return fc_module_launch(m->mod, "gh_check", GH_GRID, 1, GH_BLOCK, 0, args) ? fail(m, "check launch failed") : 0;
}

static int launch_mi(gh_mem *m, int c, uint32_t mode, uint32_t a, uint32_t b, uint32_t down)
{
    uint64_t p = m->addr[c], n = m->words[c], base = m->base_word[c];
    uint64_t cnt = fc_buffer_device_address(m->cnt), rec = fc_buffer_device_address(m->rec);
    uint32_t cap = GH_DEV_RECS, inv = 0xffffffffu;
    void *args[] = { &p, &n, &mode, &a, &b, &inv, &down, &base, &cnt, &rec, &cap };
    return fc_module_launch(m->mod, "gh_mi_step", GH_GRID, 1, GH_BLOCK, 0, args) ? fail(m, "mi launch failed") : 0;
}

static void reset_count(gh_mem *m)
{
    uint32_t z = 0;
    fc_buffer_from_cpu_n(m->cnt, &z, 4);
}

/* Read the pass's mismatch count and records into out. */
static int collect(gh_mem *m, gh_mem_result *out)
{
    if (sync_dev(m))
        return -1;
    uint32_t n = 0;
    fc_buffer_to_cpu_n(m->cnt, &n, 4);
    out->mismatches += n;
    uint32_t keep = n < GH_DEV_RECS ? n : GH_DEV_RECS;
    if (!keep || out->n_kept >= GH_MAX_KEPT)
        return 0;
    uint32_t *rec = malloc((size_t)keep * 16);
    if (!rec)
        return fail(m, "out of host memory");
    fc_buffer_to_cpu_n(m->rec, rec, (size_t)keep * 16);
    for (uint32_t k = 0; k < keep && out->n_kept < GH_MAX_KEPT; k++) {
        uint64_t w = rec[4 * k] | (uint64_t)rec[4 * k + 1] << 32;
        int c = chunk_of(m, w);
        gh_mismatch *x = &out->kept[out->n_kept++];
        x->offset = w * 4;
        x->addr = m->addr[c] + (w - m->base_word[c]) * 4;
        x->expected = rec[4 * k + 2];
        x->got = rec[4 * k + 3];
    }
    free(rec);
    return 0;
}

/* Flip one bit of one word from the host (fault injection), once per test. */
static int inject(gh_mem *m, gh_mem_result *out, uint64_t force_word, int use_force)
{
    if (!m->inject || out->injected)
        return 0;
    uint32_t h = gh_hash(m->inject_seed, (uint64_t)m->inject_no++);
    uint64_t w = use_force ? force_word : (((uint64_t)h << 20) ^ gh_hash(h, 7)) % m->total_words;
    uint32_t mask = 1u << (gh_hash(h, 11) & 31u), v;
    if (sync_dev(m) || word_io(m, w, &v, 0))
        return -1;
    v ^= mask;
    if (word_io(m, w, &v, 1))
        return -1;
    out->injected = 1;
    out->inject_offset = w * 4;
    out->inject_mask = mask;
    return 0;
}

static double gbs(uint64_t words, double s)
{
    return s > 0 ? (double)words * 4 / s / 1e9 : 0;
}

/* Fill every chunk with the pattern, timed. */
static int fill_all(gh_mem *m, uint32_t mode, uint32_t a, uint32_t b, gh_mem_result *out)
{
    double t0 = now_s();
    for (int c = 0; c < m->n_chunks; c++)
        if (launch_fill(m, c, mode, a, b))
            return -1;
    if (sync_dev(m))
        return -1;
    double g = gbs(m->total_words, now_s() - t0);
    if (g > out->write_gbs)
        out->write_gbs = g;
    return 0;
}

static int check_all(gh_mem *m, uint32_t mode, uint32_t a, uint32_t b, gh_mem_result *out)
{
    reset_count(m);
    double t0 = now_s();
    for (int c = 0; c < m->n_chunks; c++)
        if (launch_check(m, c, mode, a, b))
            return -1;
    if (sync_dev(m))
        return -1;
    double g = gbs(m->total_words, now_s() - t0);
    if (g > out->read_gbs)
        out->read_gbs = g;
    return collect(m, out);
}

static int pass(gh_mem *m, uint32_t mode, uint32_t a, uint32_t b, gh_mem_result *out)
{
    if (fill_all(m, mode, a, b, out) || inject(m, out, 0, 0) || check_all(m, mode, a, b, out))
        return -1;
    out->passes++;
    return 0;
}

static int mi_step(gh_mem *m, uint32_t mode, uint32_t a, uint32_t b, uint32_t down,
                   gh_mem_result *out)
{
    reset_count(m);
    for (int c = 0; c < m->n_chunks; c++) {
        int cc = down ? m->n_chunks - 1 - c : c;
        if (launch_mi(m, cc, mode, a, b, down))
            return -1;
    }
    if (collect(m, out))
        return -1;
    out->passes++;
    return 0;
}

int gh_mem_run(gh_mem *m, const char *name, uint32_t seed, gh_mem_result *out)
{
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", name);
    out->ran = 1;
    out->bytes = m->total_words * 4;
    double t0 = now_s();
    int rc = 0;
    if (strcmp(name, "walk1") == 0 || strcmp(name, "walk0") == 0) {
        uint32_t b = name[4] == '0' ? 0xffffffffu : 0;
        for (uint32_t s = 0; s < 32 && !rc; s++)
            rc = pass(m, GH_PAT_WALK, s, b, out);
    } else if (strcmp(name, "own_addr") == 0) {
        rc = pass(m, GH_PAT_ADDR, 0, 0, out);
        if (!rc)
            rc = pass(m, GH_PAT_ADDR, 0, 0xffffffffu, out);
    } else if (strcmp(name, "random") == 0) {
        out->seed = seed;
        rc = pass(m, GH_PAT_RAND, seed, 0, out);
        if (!rc)
            rc = pass(m, GH_PAT_RAND, seed, 0xffffffffu, out);
    } else if (strcmp(name, "mov_inv") == 0) {
        /* MemTest86 moving inversions: fill p; up: check p, write ~p; down: check ~p, write p;
         * then a final check of p. Patterns: all 0, 0x55555555 and seeded random. */
        static const uint32_t mode[3] = { GH_PAT_CONST, GH_PAT_CONST, GH_PAT_RAND };
        const uint32_t a[3] = { 0, 0x55555555u, seed };
        out->seed = seed;
        for (int k = 0; k < 3 && !rc; k++) {
            rc = fill_all(m, mode[k], a[k], 0, out) || inject(m, out, 0, 0) ||
                 mi_step(m, mode[k], a[k], 0, 0, out) ||
                 mi_step(m, mode[k], a[k], 0xffffffffu, 1, out) ||
                 check_all(m, mode[k], a[k], 0, out);
        }
    } else {
        snprintf(m->error, sizeof(m->error), "unknown memory test %s", name);
        return -1;
    }
    out->seconds = now_s() - t0;
    return rc ? -1 : 0;
}

int gh_mem_retention(gh_mem *m, uint32_t seed, double minutes, gh_mem_result *out)
{
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "retention");
    out->ran = 1;
    out->seed = seed;
    out->bytes = m->total_words * 4;
    double t0 = now_s();
    if (fill_all(m, GH_PAT_RAND, seed, 0, out) || inject(m, out, 0, 0))
        return -1;
    while (now_s() - t0 < minutes * 60.0)
        usleep(200000);
    if (check_all(m, GH_PAT_RAND, seed, 0, out))
        return -1;
    out->passes = 1;
    out->seconds = now_s() - t0;
    return 0;
}

int gh_mem_watch(gh_mem *m, uint32_t seed, uint64_t offset, uint64_t window_bytes,
                 double minutes, double interval_s, gh_report *r, gh_mem_result *out)
{
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "watch_full");
    out->ran = 1;
    out->no_inject = 1;
    out->seed = seed;
    out->bytes = m->total_words * 4;
    uint64_t w0 = offset / 4;
    if (w0 >= m->total_words)
        return fail(m, "watch offset is past the tested region");
    int c = chunk_of(m, w0);
    uint64_t lo = m->base_word[c], hi = lo + m->words[c], half = window_bytes / 8;
    uint64_t a = w0 > lo + half ? w0 - half : lo, b = w0 + half + 1 < hi ? w0 + half + 1 : hi;
    size_t n = (size_t)(b - a);
    uint32_t *buf = malloc(n * 4);
    if (!buf)
        return fail(m, "out of host memory");
    r->watch_ran = 1;
    r->watch_offset = offset;
    r->watch_minutes = minutes;
    double t0 = now_s();
    gh_mem_result scratch;
    memset(&scratch, 0, sizeof(scratch));
    int rc = fill_all(m, GH_PAT_RAND, seed, 0, out);
    if (!rc && m->inject)
        rc = inject(m, &scratch, w0, 1);   /* the watched word itself: the first poll must see it */
    fc_buffer *view = rc ? NULL : fc_buffer_offset_view(m->chunk[c], (size_t)(a - lo) * 4);
    if (!rc && !view)
        rc = fail(m, "bad watch window");
    while (!rc) {
        if (sync_dev(m)) {
            rc = -1;
            break;
        }
        fc_buffer_to_cpu_n(view, buf, n * 4);
        double t = now_s() - t0;
        for (size_t i = 0; i < n; i++) {
            uint32_t want = gh_pattern(GH_PAT_RAND, seed, 0, a + i);
            if (buf[i] == want)
                continue;
            if (r->n_events < GH_MAX_EVENTS) {
                gh_watch_event *e = &r->events[r->n_events++];
                e->t_s = t;
                e->offset = (a + i) * 4;
                e->expected = want;
                e->got = buf[i];
            }
            r->events_total++;
            printf("watch: t=%.1fs offset %" PRIu64 " expected 0x%08x got 0x%08x (restored)\n", t,
                   (a + i) * 4, want, buf[i]);
            fflush(stdout);
            if (word_io(m, a + i, &want, 1)) {
                rc = -1;
                break;
            }
        }
        if (rc || t >= minutes * 60.0)
            break;
        usleep((useconds_t)(interval_s * 1e6));
    }
    if (view)
        fc_buffer_free_view(view);
    free(buf);
    if (!rc)
        rc = check_all(m, GH_PAT_RAND, seed, 0, out);
    out->passes = 1;
    out->seconds = now_s() - t0;
    return rc ? -1 : 0;
}
