/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_ingot_plain_blocks.c
 * @brief  Plain-mode size against block size on real MoE experts: the first E experts of a 3-D
 *         BF16 safetensors tensor, coded with one table per expert at every block_log2 from 18
 *         down to 10. Prints bits/weight, the cost over 2^18 blocks, and encode (plan + encode)
 *         and decode speed. Every payload is decoded and checked.
 *
 *   bench_ingot_plain_blocks FILE.safetensors TENSOR [experts (8)] [threads (2)]
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/codec/ingot_plain.h"
#include "safetensors/safetensors.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s FILE.safetensors TENSOR [experts] [threads]\n", argv[0]);
        return 2;
    }
    long experts = argc > 3 ? atol(argv[3]) : 8;
    int threads = argc > 4 ? atoi(argv[4]) : 2;
    fs_file *f = fs_open(argv[1]);
    fs_tensor_info *info = f ? fs_get_info(f, argv[2]) : NULL;
    if (!info || info->dtype != FS_DTYPE_BF16 || info->ndim != 3 || experts < 1 ||
        (uint64_t)experts > (uint64_t)info->shape[0]) {
        fprintf(stderr, "%s: need a 3-D BF16 tensor %s with >= %ld experts\n", argv[0], argv[2],
                experts);
        return 2;
    }
    uint64_t per = (uint64_t)info->shape[1] * (uint64_t)info->shape[2];
    uint64_t n = per * (uint64_t)experts;
    const uint16_t *w = fs_get_data(f, argv[2]);
    uint16_t *out = malloc(n * sizeof(*out));
    if (!w || !out)
        return 2;
    printf("tensor %s  experts %ld x %llu weights  threads %d\n", argv[2], experts,
           (unsigned long long)per, threads);
    printf("block_log2\tblocks\tbytes\tbits_per_weight\tvs_18\tencode_Mw_s\tdecode_Mw_s\tdecode\n");
    double base = 0;
    int bad = 0;
    for (int b = INGOT_BLOCK_LOG2; b >= INGOT_PLAIN_BLOCK_LOG2_MIN; b--) {
        ingot_plain_plan *plan = NULL;
        ingot_sink s = {.fd = INGOT_SINK_MEMORY};
        double t0 = now_s();
        int rc = ingot_plain_plan_create(w, n, (uint32_t)experts, (uint32_t)b, threads, &plan);
        if (!rc)
            rc = ingot_plain_encode(plan, threads, &s);
        size_t blocks = plan ? ingot_plain_plan_blocks(plan) : 0;
        ingot_plain_plan_free(plan);
        double t1 = now_s();
        if (!rc)
            rc = ingot_plain_decode(s.mem, s.pos, n, threads, out);
        double t2 = now_s();
        int same = !rc && !memcmp(out, w, n * sizeof(*w));
        bad += !same;
        double bpw = 8.0 * (double)s.pos / (double)n;
        if (b == INGOT_BLOCK_LOG2)
            base = bpw;
        printf("%d\t%zu\t%llu\t%.4f\t%+.4f\t%.1f\t%.1f\t%s\n", b, blocks,
               (unsigned long long)s.pos, bpw, bpw - base, (double)n / 1e6 / (t1 - t0),
               (double)n / 1e6 / (t2 - t1), same ? "identical" : "FAILED");
        free(s.mem);
    }
    free(out);
    fs_free_info(info);
    fs_close(f);
    return bad ? 1 : 0;
}
