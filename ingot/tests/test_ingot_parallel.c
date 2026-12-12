/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_parallel.c
 * @brief  Decoding across tensors (threads > 1): runs of serial and small tensors decoded side by
 *         side, the output thread (SHA-256, write, progress), and ingot_reader_decode_many. Every
 *         thread count and output mode rebuilds the source bytes; runs stay inside ahead_bytes; a
 *         corrupt payload in a run, a failed write on the output thread and a bad read-back fail;
 *         decode_many equals ingot_reader_decode on whole sets, subsets and shuffled orders.
 *         tests/ingot_parallel_mutants.sh proves these checks fail on planted bugs.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "lib/test.h"
#include "ingot/codec/ingot_tensor_codec.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_stream.h"
#include "ingot/container/ingot_writer.h"
#include "ingot/core/ingot_bf16.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_ggml.h"
#include "safetensors/safetensors.h"
#include "ingot/tests/ingot_test_files.h"

#define DIR "build/test_data"
#define BF16_SRC DIR "/par_model.safetensors"
#define BF16_ING DIR "/par_model.safetensors.ingot"
#define Q8_SRC DIR "/par_q8.gguf"
#define Q8_ING DIR "/par_q8.gguf.ingot"

/* gate / up are I x H = 2^19 weights: two blocks, the second half's rows planted on the first
 * half's, so a serial tensor decoded as parallel blocks would read rows not yet decoded. */
enum { LAYERS = 4, H = 256, I = 2048, V = 4096 };

static double val(uint16_t w) { return (double)ingot_bf16_to_f32(w); }

static uint16_t *gauss_bf16(size_t n, double sigma) {
    uint16_t *w = malloc(n * sizeof(*w));
    for (size_t i = 0; w && i < n; i++)
        w[i] = ingot_f32_to_bf16((float)(sigma * test_gauss()));
    return w;
}

/* rows x cols: the first half of the rows planted on `prev` (the previous layer's tensor, rows
 * shifted), the second half on this tensor's own first half (a self source), plus noise. */
static uint16_t *planted(const uint16_t *prev, size_t rows, size_t cols, double sigma) {
    uint16_t *w = malloc(rows * cols * sizeof(*w));
    for (size_t r = 0; w && r < rows; r++)
        for (size_t c = 0; c < cols; c++) {
            double base = r < rows / 2 ? 0.8 * val(prev[((r + 3) % rows) * cols + c])
                                       : 0.6 * val(w[(r - rows / 2) * cols + c]);
            w[r * cols + c] = ingot_f32_to_bf16((float)(base + sigma * test_gauss()));
        }
    return w;
}

/* A small decoder-only model: per layer gate / up / down / q planted as above (match tensors,
 * serial, in a chain; gate and up two blocks), a norm each (small), and an embedding (plain). */
static int write_model(const char *path) {
    test_rng = 4242;
    uint16_t *keep[4 * LAYERS + LAYERS + 1];
    size_t kept = 0;
    uint16_t *g = gauss_bf16((size_t)I * H, 0.02), *u = gauss_bf16((size_t)I * H, 0.02);
    uint16_t *d = gauss_bf16((size_t)H * I, 0.02), *q = gauss_bf16((size_t)H * H, 0.02);
    fs_writer *w = fs_writer_new();
    int64_t s_gu[2] = {I, H}, s_d[2] = {H, I}, s_q[2] = {H, H}, s_n[1] = {H}, s_e[2] = {V, H};
    uint16_t *emb = gauss_bf16((size_t)V * H, 0.02);
    keep[kept++] = emb;
    fs_writer_add_tensor(w, "model.embed_tokens.weight", FS_DTYPE_BF16, s_e, 2, emb);
    for (int l = 0; l < LAYERS; l++) {
        if (l) {
            g = planted(g, I, H, 0.002);
            u = planted(u, I, H, 0.002);
            d = planted(d, H, I, 0.002);
            q = planted(q, H, H, 0.002);
        }
        uint16_t *nrm = gauss_bf16(H, 0.5);
        keep[kept++] = g;
        keep[kept++] = u;
        keep[kept++] = d;
        keep[kept++] = q;
        keep[kept++] = nrm;
        char name[96];
        snprintf(name, sizeof(name), "model.layers.%d.input_layernorm.weight", l);
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_n, 1, nrm);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.gate_proj.weight", l);
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_gu, 2, g);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.up_proj.weight", l);
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_gu, 2, u);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.down_proj.weight", l);
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_d, 2, d);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_proj.weight", l);
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, s_q, 2, q);
    }
    int rc = fs_writer_save(w, path) ? 0 : -1;
    fs_writer_free(w);
    for (size_t k = 0; k < kept; k++)
        free(keep[k]);
    return rc;
}

/* A Q8_0 GGUF: many small tensors (fewer blocks than threads) and one large. */
static int write_q8(const char *path) {
    enum { SMALL = 24, R = 256, C = 1024, BR = 2048, BC = 4096 };
    test_rng = 777;
    test_gguf_tensor t[SMALL + 1];
    uint8_t *data[SMALL + 1];
    char names[SMALL + 1][40];
    for (int i = 0; i <= SMALL; i++) {
        size_t rows = i == SMALL / 2 ? BR : R, cols = i == SMALL / 2 ? BC : C;
        data[i] = test_q8_tensor(rows, cols, 0.02);
        snprintf(names[i], sizeof(names[i]), "blk.%d.attn_q.weight", i);
        t[i] = (test_gguf_tensor){names[i], INGOT_GGML_Q8_0, 2, {cols, rows}, data[i],
                                  rows * cols / 32 * 34};
    }
    int rc = test_write_gguf(path, t, SMALL + 1, 0);
    for (int i = 0; i <= SMALL; i++)
        free(data[i]);
    return rc;
}

static uint8_t *read_all(const char *path, size_t *size) {
    long n = test_file_size(path);
    FILE *f = fopen(path, "rb");
    uint8_t *b = n > 0 && f ? malloc((size_t)n) : NULL;
    if (b && fread(b, 1, (size_t)n, f) != (size_t)n) {
        free(b);
        b = NULL;
    }
    if (f)
        fclose(f);
    *size = b ? (size_t)n : 0;
    return b;
}

/* Fixtures, made once. */
static int fixtures_ready;
static void fixtures(void) {
    if (fixtures_ready)
        return;
    ingot_encode_options opt = {.threads = 4};
    if (write_model(BF16_SRC) || ingot_encode_file(BF16_SRC, BF16_ING, &opt, NULL) ||
        write_q8(Q8_SRC) || ingot_encode_file(Q8_SRC, Q8_ING, &opt, NULL))
        return;
    fixtures_ready = 1;
}

/* The output, in memory: sequential writes (or only observed, with write_at), positional writes,
 * read-back; optional failure after `fail_after` bytes written. */
typedef struct {
    uint8_t *buf;
    uint64_t cap, seq, observed, fail_after;
    int positional, fail;
} mem_out;

static int mem_write(void *ctx, const void *p, size_t n) {
    mem_out *m = ctx;
    if (m->fail && m->observed + n > m->fail_after)
        return -INGOT_EIO;
    m->observed += n;
    if (m->positional)
        return 0;
    if (m->seq + n > m->cap)
        return -INGOT_EIO;
    memcpy(m->buf + m->seq, p, n);
    m->seq += n;
    return 0;
}

static int mem_write_at(void *ctx, uint64_t at, const void *p, size_t n) {
    mem_out *m = ctx;
    if (at > m->cap || n > m->cap - at)
        return -INGOT_EIO;
    memcpy(m->buf + at, p, n);
    return 0;
}

static int mem_read_back(void *ctx, uint64_t at, void *p, size_t n) {
    mem_out *m = ctx;
    if (at > m->cap || n > m->cap - at)
        return -INGOT_EIO;
    memcpy(p, m->buf + at, n);
    return 0;
}

/* A writer slower than the decoder, even under ASan (1 ms per 8 KiB, ~8 MB/s): the output
 * thread's ring fills and wraps. */
static int slow_write(void *ctx, const void *p, size_t n) {
    struct timespec ts = {(time_t)((n >> 13) / 1000), (long)((n >> 13) % 1000) * 1000000L + 100000L};
    nanosleep(&ts, NULL);
    return mem_write(ctx, p, n);
}

static uint64_t progress_last, progress_calls, progress_backwards;
static void on_progress(void *ctx, uint64_t done, uint64_t total) {
    (void)ctx;
    (void)total;
    progress_backwards += done < progress_last;
    progress_last = done;
    progress_calls++;
}

enum { MODE_WRITE, MODE_READ_BACK, MODE_PLACED, MODE_FILE, MODE_PIPE, MODE_COUNT };
static const char *MODE_NAMES[MODE_COUNT] = {"write", "read_back", "placed", "file", "pipe"};

/* A read fd fed by a child copying `path` into a pipe. */
static int pipe_from(const char *path, pid_t *pid) {
    int fds[2];
    if (pipe(fds))
        return -1;
    *pid = fork();
    if (*pid == 0) {
        close(fds[0]);
        int in = open(path, O_RDONLY);
        char b[1 << 16];
        ssize_t n = 0;
        while (in >= 0 && (n = read(in, b, sizeof(b))) > 0)
            if (write(fds[1], b, (size_t)n) != n)
                break;
        _exit(0);
    }
    close(fds[1]);
    return fds[0];
}

/* Decode `ingot` in one mode; the rebuilt bytes in *out (caller frees). */
static int decode_mode(const char *ingot, int mode, int threads, uint64_t ahead, size_t size,
                       uint8_t **out, ingot_stream_result *res) {
    mem_out m = {calloc(1, size ? size : 1), size, 0, 0, 0, mode == MODE_PLACED, 0};
    ingot_stream_options opt = {.threads = threads, .ahead_bytes = ahead,
                                .progress = on_progress};
    if (mode == MODE_READ_BACK || mode == MODE_PLACED) {
        opt.read_back = mem_read_back;
        opt.read_back_ctx = &m;
    }
    if (mode == MODE_PLACED) {
        opt.write_at = mem_write_at;
        opt.write_at_ctx = &m;
    }
    progress_last = progress_calls = progress_backwards = 0;
    ingot_input *in = NULL;
    pid_t pid = -1;
    int rc = 0;
    if (mode == MODE_PIPE) {
        int fd = pipe_from(ingot, &pid);
        rc = fd >= 0 ? ingot_input_open_fd(fd, 1, &in) : -INGOT_EIO;
    } else {
        rc = ingot_input_open_path(ingot, &in);
    }
    if (!rc && mode == MODE_FILE) {
        rc = ingot_stream_decode_to_file(in, DIR "/par.out", &opt, res);
        free(m.buf);
        size_t n = 0;
        m.buf = rc ? NULL : read_all(DIR "/par.out", &n);
        rc = rc ? rc : n == size ? 0 : -INGOT_EFORMAT;
        remove(DIR "/par.out");
    } else if (!rc) {
        rc = ingot_stream_decode(in, mem_write, &m, &opt, res);
    }
    ingot_input_close(in);
    if (pid > 0)
        waitpid(pid, NULL, 0);
    if (!rc && mode == MODE_PLACED && m.observed != size)
        rc = -INGOT_EFORMAT; /* the observer must see every byte, in order */
    *out = m.buf;
    return rc;
}

/* Every mode at 1, 2, 3, 4 and 8 threads, default and tight run budgets, rebuilds the source. */
static void check_all_modes(const char *src, const char *ingot) {
    size_t size = 0;
    uint8_t *source = read_all(src, &size);
    ASSERT_NOT_NULL(source);
    const int threads[] = {1, 2, 3, 4, 8};
    const uint64_t aheads[] = {0, 1 << 20};
    int ok = 0, total = 0;
    for (size_t a = 0; a < 2; a++)
        for (size_t t = 0; t < 5; t++)
            for (int mode = 0; mode < MODE_COUNT; mode++) {
                uint8_t *out = NULL;
                ingot_stream_result res = {0};
                int rc = decode_mode(ingot, mode, threads[t], aheads[a], size, &out, &res);
                int same = !rc && out && !memcmp(out, source, size) && res.source_bytes == size &&
                           progress_last == size && !progress_backwards;
                if (!same)
                    printf("    %s: %s threads %d ahead %llu: rc %d\n", ingot, MODE_NAMES[mode],
                           threads[t], (unsigned long long)aheads[a], rc);
                ok += same;
                total++;
                free(out);
            }
    ASSERT_INT_EQ(total, ok);
    free(source);
}

/* The model file holds serial (self source) match tensors, the case runs exist for; *multi = how
 * many of them span more than one block. */
static int serial_entries(const char *ingot, int *multi) {
    ingot_reader *r = NULL;
    int serial = 0;
    if (ingot_reader_open(ingot, &r))
        return -1;
    for (size_t i = 0; i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        uint64_t size = 0, used = 0;
        const uint8_t *p = ingot_reader_payload(r, i, &size);
        ingot_tensor_decoder *d = NULL;
        if (e->mode == INGOT_MODE_MATCH &&
            !ingot_tensor_decoder_open(e, p + INGOT_PAYLOAD_FRAME_BYTES,
                                       size - INGOT_PAYLOAD_FRAME_BYTES, &d, &used))
        {
            serial += ingot_tensor_decoder_serial(d);
            *multi += ingot_tensor_decoder_serial(d) && ingot_tensor_decoder_blocks(d) > 1;
        }
        ingot_tensor_decoder_close(d);
    }
    ingot_reader_close(r);
    return serial;
}

static void test_fixture_has_serial_match_tensors(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    int multi = 0, serial = serial_entries(BF16_ING, &multi);
    printf("    %d serial match tensors, %d of more than one block\n", serial, multi);
    ASSERT_TRUE(serial >= LAYERS);
    ASSERT_TRUE(multi >= 2);
}

static void test_bf16_match_every_mode_and_thread_count(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    check_all_modes(BF16_SRC, BF16_ING);
}

static void test_q8_every_mode_and_thread_count(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    check_all_modes(Q8_SRC, Q8_ING);
}

/* Runs happen at threads > 1 and stay inside ahead_bytes; none at 1 thread. */
static void test_runs_bounded_by_ahead_bytes(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    size_t size = 0;
    uint8_t *source = read_all(BF16_SRC, &size), *out = NULL;
    const uint64_t budgets[] = {256 << 10, 1 << 20, 4 << 20};
    for (size_t b = 0; b < 3; b++) {
        ingot_stream_result res = {0};
        ASSERT_INT_EQ(0, decode_mode(BF16_ING, MODE_WRITE, 4, budgets[b], size, &out, &res));
        ASSERT_TRUE(!memcmp(out, source, size));
        printf("    ahead_bytes %llu: ahead_peak %llu, held_peak %llu\n",
               (unsigned long long)budgets[b], (unsigned long long)res.ahead_peak,
               (unsigned long long)res.held_peak);
        ASSERT_TRUE(res.ahead_peak > 0);
        ASSERT_TRUE(res.ahead_peak <= budgets[b]);
        free(out);
    }
    ingot_stream_result one = {0};
    ASSERT_INT_EQ(0, decode_mode(BF16_ING, MODE_WRITE, 1, 0, size, &out, &one));
    ASSERT_TRUE(one.ahead_peak == 0);
    free(out);
    free(source);
}

/* Byte `at` of the file flipped: every thread count fails (never rebuilds other bytes). */
static void check_flip_fails(const char *ingot, uint64_t at, uint8_t flip) {
    ASSERT_INT_EQ(0, test_copy_flipped(ingot, DIR "/par_bad.ingot", (long)at, flip, -1));
    long size = test_file_size(BF16_SRC);
    for (int t = 1; t <= 4; t++) {
        uint8_t *out = NULL;
        int rc = decode_mode(DIR "/par_bad.ingot", MODE_WRITE, t, 0, (size_t)size, &out, NULL);
        ASSERT_TRUE(rc != 0);
        free(out);
    }
    remove(DIR "/par_bad.ingot");
}

/* A flipped byte inside a run member's coded data, in each kind of member (not at the end: a
 * payload may end in alignment padding no decoder reads). */
static void test_corrupt_run_member_fails(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    ingot_reader *r = NULL;
    ASSERT_INT_EQ(0, ingot_reader_open(BF16_ING, &r));
    int kinds[INGOT_MODE_COUNT] = {0};
    for (size_t i = 0; i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        if (kinds[e->mode]++)
            continue;
        check_flip_fails(BF16_ING, e->payload_offset + e->payload_size / 2, 0x10);
        check_flip_fails(BF16_ING, e->payload_offset + e->payload_size / 3, 0x01);
    }
    ingot_reader_close(r);
    ASSERT_TRUE(kinds[INGOT_MODE_MATCH] > 0);
}

/* A slow writer: decoded pieces wait in the ring (copies) and in place (held entries) and wrap
 * the ring; the output is still the source. */
static void test_slow_writer_wraps_the_ring(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    const char *src[2] = {Q8_SRC, BF16_SRC}, *ing[2] = {Q8_ING, BF16_ING};
    for (int f = 0; f < 2; f++) {
        size_t size = 0;
        uint8_t *source = read_all(src[f], &size);
        ASSERT_TRUE(size > (8u << 20)); /* larger than the ring */
        mem_out m = {calloc(1, size), size, 0, 0, 0, 0, 0};
        ingot_stream_options opt = {.threads = 4};
        ingot_input *in = NULL;
        ASSERT_INT_EQ(0, ingot_input_open_path(ing[f], &in));
        ASSERT_INT_EQ(0, ingot_stream_decode(in, slow_write, &m, &opt, NULL));
        ingot_input_close(in);
        ASSERT_TRUE(m.seq == size && !memcmp(m.buf, source, size));
        free(m.buf);
        free(source);
    }
}

/* The write callback fails on the output thread: the decode returns its error, no hang. */
static void test_write_failure_on_output_thread(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    size_t size = (size_t)test_file_size(BF16_SRC);
    const uint64_t after[] = {0, 1000, (uint64_t)size / 2, (uint64_t)size - 1};
    for (size_t k = 0; k < 4; k++)
        for (int t = 1; t <= 4; t += 3) {
            mem_out m = {calloc(1, size), size, 0, 0, after[k], 0, 1};
            ingot_stream_options opt = {.threads = t};
            ingot_input *in = NULL;
            ASSERT_INT_EQ(0, ingot_input_open_path(BF16_ING, &in));
            ASSERT_INT_EQ(-INGOT_EIO, ingot_stream_decode(in, mem_write, &m, &opt, NULL));
            ingot_input_close(in);
            free(m.buf);
        }
}

/* ---- ingot_reader_decode_many ------------------------------------------------------------- */

static int many_equals_single(const char *ingot, int threads, int subset, uint32_t shuffle) {
    ingot_reader *r = NULL;
    if (ingot_reader_open(ingot, &r))
        return -1;
    size_t count = ingot_reader_count(r), n = 0;
    size_t *index = malloc(count * sizeof(size_t));
    uint8_t **got = calloc(count, sizeof(uint8_t *));
    for (size_t i = 0; i < count; i++)
        if (!subset || i % 2 == 1)
            index[n++] = i;
    for (size_t k = n; shuffle && k > 1; k--) { /* Fisher-Yates */
        shuffle = shuffle * 1664525u + 1013904223u;
        size_t j = (shuffle >> 8) % k, tmp = index[k - 1];
        index[k - 1] = index[j];
        index[j] = tmp;
    }
    for (size_t k = 0; k < n; k++)
        got[k] = malloc((size_t)ingot_reader_entry(r, index[k])->source_size + 1);
    int rc = ingot_reader_decode_many(r, n, index, got, NULL, threads, NULL);
    for (size_t k = 0; !rc && k < n; k++) {
        const ingot_entry *e = ingot_reader_entry(r, index[k]);
        uint8_t *want = malloc((size_t)e->source_size + 1);
        rc = ingot_reader_decode(r, index[k], NULL, 1, want);
        if (!rc && memcmp(want, got[k], (size_t)e->source_size))
            rc = -INGOT_ECORRUPT;
        free(want);
    }
    for (size_t k = 0; k < n; k++)
        free(got[k]);
    free(got);
    free(index);
    ingot_reader_close(r);
    return rc;
}

static void test_decode_many_equals_single(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    const char *files[] = {BF16_ING, Q8_ING};
    for (int f = 0; f < 2; f++)
        for (int t = 1; t <= 8; t *= 2)
            for (int subset = 0; subset < 2; subset++) {
                ASSERT_INT_EQ(0, many_equals_single(files[f], t, subset, 0));
                ASSERT_INT_EQ(0, many_equals_single(files[f], t, subset, 99u + (uint32_t)t));
            }
}

static void test_decode_many_rejects_and_reports(void) {
    fixtures();
    ASSERT_TRUE(fixtures_ready);
    ingot_reader *r = NULL;
    ASSERT_INT_EQ(0, ingot_reader_open(BF16_ING, &r));
    size_t i0 = 1;
    const ingot_entry *e = ingot_reader_entry(r, i0);
    uint8_t *a = malloc((size_t)e->source_size), *b = malloc((size_t)e->source_size);
    size_t dup[2] = {i0, i0}, bad[1] = {ingot_reader_count(r)};
    uint8_t *outs[2] = {a, b};
    ASSERT_INT_EQ(-INGOT_EINVAL, ingot_reader_decode_many(r, 2, dup, outs, NULL, 2, NULL));
    ASSERT_INT_EQ(-INGOT_EINVAL, ingot_reader_decode_many(r, 1, bad, outs, NULL, 2, NULL));
    ASSERT_INT_EQ(0, ingot_reader_decode_many(r, 0, NULL, NULL, NULL, 2, NULL));
    ingot_reader_close(r);
    free(a);
    free(b);

    /* A corrupt match payload: the failure names its set position. */
    ASSERT_INT_EQ(0, ingot_reader_open(BF16_ING, &r));
    size_t target = SIZE_MAX;
    for (size_t i = ingot_reader_count(r); i-- > 0 && target == SIZE_MAX;)
        if (ingot_reader_entry(r, i)->mode == INGOT_MODE_MATCH)
            target = i;
    ASSERT_TRUE(target != SIZE_MAX);
    e = ingot_reader_entry(r, target);
    uint64_t at = e->payload_offset + e->payload_size / 2;
    ingot_reader_close(r);
    ASSERT_INT_EQ(0, test_copy_flipped(BF16_ING, DIR "/par_bad.ingot", (long)at, 0x01, -1));
    ASSERT_INT_EQ(0, ingot_reader_open(DIR "/par_bad.ingot", &r));
    size_t count = ingot_reader_count(r), failed = SIZE_MAX;
    size_t *index = malloc(count * sizeof(size_t));
    uint8_t **outs2 = calloc(count, sizeof(uint8_t *));
    for (size_t k = 0; k < count; k++) {
        index[k] = count - 1 - k;
        outs2[k] = malloc((size_t)ingot_reader_entry(r, index[k])->source_size + 1);
    }
    ASSERT_TRUE(ingot_reader_decode_many(r, count, index, outs2, NULL, 4, &failed) != 0);
    ASSERT_TRUE(failed < count && index[failed] == target);
    for (size_t k = 0; k < count; k++)
        free(outs2[k]);
    free(outs2);
    free(index);
    ingot_reader_close(r);
    remove(DIR "/par_bad.ingot");
}

int main(void) {
    RUN_TEST(fixture_has_serial_match_tensors);
    RUN_TEST(bf16_match_every_mode_and_thread_count);
    RUN_TEST(q8_every_mode_and_thread_count);
    RUN_TEST(runs_bounded_by_ahead_bytes);
    RUN_TEST(corrupt_run_member_fails);
    RUN_TEST(slow_writer_wraps_the_ring);
    RUN_TEST(write_failure_on_output_thread);
    RUN_TEST(decode_many_equals_single);
    RUN_TEST(decode_many_rejects_and_reports);
    remove(BF16_SRC);
    remove(BF16_ING);
    remove(Q8_SRC);
    remove(Q8_ING);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
