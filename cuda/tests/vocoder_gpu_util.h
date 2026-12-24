/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * vocoder_gpu_util.h — helpers shared by the vocoder kernel tests (test_vocoder_ops.c,
 * test_vocoder_seq.c): a fixed xorshift stream, upload / download, the bitwise compare and
 * a launch timer that prints @assay metric lines (ms per call, milliseconds per audio
 * second where the test gives one).
 */
#ifndef VOCODER_GPU_UTIL_H
#define VOCODER_GPU_UTIL_H

#include "lib/test.h"
#include "cuda/fc_cuda.h"
#include "cuda/fc_vocoder_ref.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static fc_cuda_ctx *g_ctx;
static uint32_t g_rng = 0x2545F491u;

static float rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;   /* [-1, 1) */
}

static float *rnd_array(size_t n, float offset, float scale)
{
    float *a = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        a[i] = offset + scale * rnd();
    return a;
}

static fc_buffer *upload(const void *host, size_t bytes)
{
    fc_buffer *b = fc_buffer_alloc_ctx(g_ctx, bytes);
    if (b && host)
        fc_buffer_from_cpu(b, host);
    return b;
}

static float *download(fc_buffer *b, size_t n)
{
    float *h = malloc(n * sizeof(float));
    fc_buffer_to_cpu_n(b, h, n * sizeof(float));
    return h;
}

/* Bitwise compare; prints the first mismatch. Returns the mismatch count. */
static size_t count_bit_mismatches(const char *what, const float *gpu, const float *ref,
                                   size_t n)
{
    size_t bad = 0;
    for (size_t i = 0; i < n; i++)
        if (memcmp(&gpu[i], &ref[i], sizeof(float)) != 0) {
            if (bad == 0)
                printf("    %s: first mismatch at %zu: gpu %.9g ref %.9g\n", what, i,
                       (double)gpu[i], (double)ref[i]);
            bad++;
        }
    if (bad)
        printf("    %s: %zu of %zu differ\n", what, bad, n);
    return bad;
}

/* Download n floats of b and compare them with ref bit for bit. */
static size_t check_buffer(const char *what, fc_buffer *b, const float *ref, size_t n)
{
    float *got = download(b, n);
    size_t bad = count_bit_mismatches(what, got, ref, n);
    free(got);
    return bad;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Time call over reps launches after one warm-up; audio_s > 0 adds ms per audio second. */
#define TIME_CALL(name, audio_s, reps, call)                                               \
    do {                                                                                  \
        call;                                                                             \
        fc_sync_ctx(g_ctx);                                                               \
        double t0_ = now_s();                                                             \
        for (int r_ = 0; r_ < (reps); r_++)                                               \
            call;                                                                         \
        fc_sync_ctx(g_ctx);                                                               \
        double ms_ = (now_s() - t0_) * 1e3 / (reps);                                      \
        printf("@assay metric step=0 %s_ms=%.4f\n", name, ms_);                           \
        if ((audio_s) > 0)                                                                \
            printf("@assay metric step=0 %s_ms_per_audio_s=%.4f\n", name, ms_ / (audio_s)); \
    } while (0)

#endif /* VOCODER_GPU_UTIL_H */
