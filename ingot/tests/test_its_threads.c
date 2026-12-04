/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_threads.c
 * @brief  IngotTS v2 R4: random access by block from 8 threads at once.  One sealed shard (read
 *         through its_shard_decode) and one open shard (read by position with its_block_decode on a
 *         shared mmap) are decoded concurrently, one decode context per thread, one dictionary
 *         shared by all.  Build with -fsanitize=thread (`make its-tsan`): no reports allowed.
 *
 *   test_its_threads WORK_DIR
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "ingot/ingotts/ingotts.h"
#include "ingot/tests/its_test_util.h"

#define THREADS 8
#define BLOCKS  64
#define BLOCK   30000
#define DECODES 1500

static its_shard *sealed;
static const uint8_t *open_map;
static its_dict *dict;
static uint64_t open_off[BLOCKS];
static uint32_t open_cs[BLOCKS];
static int bad[THREADS];

static void content(int shard, uint32_t k, uint8_t *buf)
{
    its_test_docs(buf, BLOCK, (uint64_t)shard * 1000 + k, 0);
}

static void *worker(void *arg)
{
    int id = (int)(intptr_t)arg;
    its_zstd_ctx *ctx = its_zstd_ctx_new();
    uint8_t *want = malloc(BLOCK), *got = malloc(BLOCK);
    uint64_t s = (uint64_t)id + 99;

    for (int i = 0; i < DECODES && ctx && want && got; i++) {
        uint32_t k = (uint32_t)(its_test_rand(&s) % BLOCKS);
        int use_open = (int)(its_test_rand(&s) & 1), rc = 0;
        content(use_open, k, want);
        if (use_open)
            rc = its_block_decode(ctx, open_map + open_off[k], open_cs[k], dict, got, BLOCK);
        else
            rc = its_shard_decode(sealed, ctx, k, got, BLOCK);
        if (rc || memcmp(got, want, BLOCK) != 0)
            bad[id]++;
    }
    its_zstd_ctx_free(ctx);
    free(want);
    free(got);
    return NULL;
}

static int build(const char *path, int shard, int seal)
{
    its_wshard *w = NULL;
    its_enc *e = its_enc_new(0, BLOCK);
    uint8_t *buf = malloc(BLOCK);
    int rc = its_shard_create(path, 0, dict, BLOCK, &w);

    for (uint32_t k = 0; k < BLOCKS && rc == 0; k++) {
        content(shard, k, buf);
        rc = its_shard_add(w, e, buf, BLOCK, 0, ITS_SYNC_NONE, &open_off[k], &open_cs[k]);
    }
    if (w && seal)
        rc = rc ? rc : its_shard_seal(w);
    else
        its_shard_abandon(w);
    its_enc_free(e);
    free(buf);
    return rc;
}

int main(int argc, char **argv)
{
    char sp[1024], op[1024], err[256];
    uint8_t raw[8192];
    pthread_t th[THREADS];
    int fd = -1, total = 0;
    size_t map_len = 0;

    if (argc != 2) {
        fprintf(stderr, "usage: test_its_threads WORK_DIR\n");
        return 2;
    }
    its_test_docs(raw, sizeof(raw), 4242, 256);
    CHECK(its_dict_new(raw, sizeof(raw), ITS_DICT_RAW, -1, &dict) == 0, "dictionary");
    snprintf(sp, sizeof(sp), "%s/threads_sealed.its", argv[1]);
    snprintf(op, sizeof(op), "%s/threads_open.its", argv[1]);
    remove(sp);
    remove(op);
    CHECK(build(sp, 0, 1) == 0, "sealed shard");
    CHECK(its_shard_open(sp, &dict, 1, &sealed, err, sizeof(err)) == 0, "open: %s", err);
    CHECK(build(op, 1, 0) == 0, "open shard");
    fd = open(op, O_RDONLY);
    map_len = (size_t)lseek(fd, 0, SEEK_END);
    open_map = fd >= 0 ? mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    CHECK(open_map != MAP_FAILED, "mmap the open shard");
    if (failures)
        return 1;
    for (int i = 0; i < THREADS; i++)
        pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i);
    for (int i = 0; i < THREADS; i++) {
        pthread_join(th[i], NULL);
        total += bad[i];
    }
    CHECK(total == 0, "%d of %d concurrent decodes wrong", total, THREADS * DECODES);
    munmap((void *)open_map, map_len);
    close(fd);
    its_shard_close(sealed);
    its_dict_free(dict);
    printf("test_its_threads: %s (%d failures; %d threads x %d decodes)\n",
           failures ? "FAIL" : "ok", failures, THREADS, DECODES);
    return failures ? 1 : 0;
}
