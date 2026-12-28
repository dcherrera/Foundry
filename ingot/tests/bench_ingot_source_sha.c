/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_ingot_source_sha.c
 * @brief  SHA-256 of every coded tensor's bytes in the source file a .ingot was made from (by
 *         the directory's source offsets), to compare a decoder's per-tensor digests with the
 *         original. Each tensor's ingot_hash64 is checked against the directory too.
 *   Usage: build/bench_ingot_source_sha FILE.ingot SOURCE [match]   (match: mode 7 entries only)
 *   Out:   "tensor\tNAME\tok|BAD\tsha256 HEX" per entry (the GPU tests' format), then a total
 */
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_hash.h"
#include "tt/convert/ft_sha256.h"

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s FILE.ingot SOURCE [match]\n", argv[0]);
        return 2;
    }
    int only_match = argc > 3 && !strcmp(argv[3], "match");
    ingot_reader *r = NULL;
    int fd = open(argv[2], O_RDONLY);
    struct stat st;
    if (ingot_reader_open(argv[1], &r) || fd < 0 || fstat(fd, &st)) {
        fprintf(stderr, "open failed\n");
        return 2;
    }
    const uint8_t *src = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (src == MAP_FAILED || (uint64_t)st.st_size != ingot_reader_source_size(r)) {
        fprintf(stderr, "source size differs from the .ingot's\n");
        return 2;
    }
    int bad = 0, n = 0;
    for (size_t i = 0; i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        if (!e->name[0] || (only_match && e->mode != INGOT_MODE_MATCH))
            continue;
        const uint8_t *t = src + e->source_offset;
        int ok = ingot_hash64(t, e->source_size) == e->hash;
        unsigned char d[FT_SHA256_BYTES];
        char hex[2 * FT_SHA256_BYTES + 1];
        ft_sha256(t, e->source_size, d);
        ft_sha256_hex(d, hex);
        printf("tensor\t%s\t%s\tsha256 %s\n", e->name, ok ? "ok" : "BAD", hex);
        bad += !ok, n++;
    }
    printf("%s: %d tensors, %d hash mismatches\n", bad ? "FAILED" : "PASSED", n, bad);
    ingot_reader_close(r);
    return bad ? 1 : 0;
}
