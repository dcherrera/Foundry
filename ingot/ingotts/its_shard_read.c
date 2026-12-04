/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_shard_read.c
 * @brief  IngotTS sealed shards, v1 and v2: map, check header / footer / index / every frame
 *         header, pick the dictionary, then decode blocks by index.  Read-only after open, so any
 *         number of threads may decode from one shard (each with its own decode context).
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_container_internal.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct its_shard {
    const uint8_t  *buf;
    size_t          len;
    int             mapped;    /* buf is our mmap */
    its_header      h;
    its_shard_meta  meta;
    its_entry      *entries;
    const its_dict *dict;
    uint32_t        max_usize;
};

static int fail(char *err, size_t cap, int rc, const char *fmt, ...)
    __attribute__((format(printf, 4, 5)));

static int fail(char *err, size_t cap, int rc, const char *fmt, ...)
{
    va_list ap;

    if (err && cap) {
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt, ap);
        va_end(ap);
    }
    return rc;
}

/* Index entries from buf[index_offset]: gapless from first, sizes in range, sums returned. */
static int read_index(its_shard *s, uint64_t first, uint64_t index_offset, uint64_t *total,
                      uint64_t *docs)
{
    uint64_t end = first;

    *total = *docs = 0;
    s->entries = calloc(s->meta.n_blocks ? s->meta.n_blocks : 1, sizeof(*s->entries));
    if (!s->entries)
        return ITS_ENOMEM;
    for (uint32_t i = 0; i < s->meta.n_blocks; i++) {
        const uint8_t *p = s->buf + index_offset + (uint64_t)i * ITS_INDEX_ENTRY;
        its_entry *e = &s->entries[i];
        e->offset = its_get64(p);
        e->csize = its_get32(p + 8);
        e->usize = its_get32(p + 12);
        e->ndocs = its_get32(p + 16);
        if (e->offset != end || e->csize < 5 || e->csize > index_offset - end ||
            e->usize > ITS_BLOCK_MAX || its_get32(p + 20) != 0)
            return ITS_EINDEX;
        if (s->h.sep == ITS_SEP_NONE && e->ndocs != 0)
            return ITS_EINDEX;
        end += e->csize;
        *total += e->usize;
        *docs += e->ndocs;
        if (e->usize > s->max_usize)
            s->max_usize = e->usize;
    }
    return end == index_offset ? 0 : ITS_EINDEX;
}

static int open_v1(its_shard *s, its_dict *const *dicts, int n_dicts, char *err, size_t cap)
{
    const uint8_t *f = s->buf + s->len - ITS_V1_FOOTER_BYTES;
    uint64_t index_offset = 0, total = 0, docs = 0;
    int rc = 0;

    if (s->len < ITS_V1_HEADER_BYTES + ITS_V1_FOOTER_BYTES || memcmp(f, its_magic_footer1, 8) != 0)
        return fail(err, cap, ITS_EFOOTER, "v1 footer magic");
    index_offset = its_get64(f + 8);
    s->meta.n_blocks = its_get32(f + 16);
    s->meta.dict_id = its_get32(f + 20);
    if (s->meta.n_blocks == 0 || index_offset < ITS_V1_HEADER_BYTES || index_offset > s->len ||
        index_offset + (uint64_t)s->meta.n_blocks * ITS_INDEX_ENTRY + ITS_V1_FOOTER_BYTES != s->len)
        return fail(err, cap, ITS_EFOOTER, "v1 index size does not match the file");
    if ((rc = read_index(s, ITS_V1_HEADER_BYTES, index_offset, &total, &docs)) != 0)
        return fail(err, cap, rc, "v1 index");
    if (total != its_get64(f + 24))
        return fail(err, cap, ITS_EINDEX, "v1 block sizes do not sum to the footer's total");
    s->meta.total = total;
    s->meta.docs = docs;
    s->meta.dict_kind = s->meta.dict_id ? ITS_DICT_ZSTD : ITS_DICT_NONE;
    for (int k = 0; k < n_dicts && s->meta.dict_id && !s->dict; k++)
        if (dicts[k] && dicts[k]->kind == ITS_DICT_ZSTD && dicts[k]->id == s->meta.dict_id)
            s->dict = dicts[k];
    if (s->meta.dict_id && !s->dict)
        return fail(err, cap, ITS_EDICT_MISSING, "needs zstd dictionary ID %u", s->meta.dict_id);
    if (s->dict) {
        s->meta.flags |= ITS_FLAG_DICT;
        memcpy(s->meta.dict_sha256, s->dict->sha256, 32);
    }
    for (uint32_t i = 0; i < s->meta.n_blocks; i++) {
        const its_entry *e = &s->entries[i];
        its_zstd_frame_info fi;
        size_t bytes = 0;
        if (its_zstd_frame_header(s->buf + e->offset, e->csize, &fi) != 0 || fi.skippable ||
            fi.content_size != e->usize || fi.dict_id != s->meta.dict_id ||
            its_zstd_frame_bytes(s->buf + e->offset, e->csize, &bytes) != 0 || bytes != e->csize)
            return fail(err, cap, ITS_EFRAME, "v1 block %u frame disagrees with the index", i);
    }
    return 0;
}

/* v2 dictionary: by sha256 among dicts, kind and ID as the header says. */
static int pick_dict_v2(its_shard *s, its_dict *const *dicts, int n_dicts, char *err, size_t cap)
{
    if (s->h.dict_kind == ITS_DICT_NONE)
        return 0;
    for (int k = 0; k < n_dicts; k++) {
        if (!dicts[k] || memcmp(dicts[k]->sha256, s->h.dict_sha256, 32) != 0)
            continue;
        int rc = its_dict_match(dicts[k], s->h.dict_kind, s->h.dict_id, s->h.dict_sha256);
        if (rc)
            return fail(err, cap, rc, "dictionary kind %d differs from the header's %d",
                        dicts[k]->kind, s->h.dict_kind);
        s->dict = dicts[k];
        return 0;
    }
    return fail(err, cap, ITS_EDICT_MISSING, "needs the dictionary the header names (kind %d)",
                s->h.dict_kind);
}

static int open_v2(its_shard *s, its_dict *const *dicts, int n_dicts, char *err, size_t cap)
{
    its_footer f;
    uint64_t total = 0, docs = 0;
    int rc = 0;

    if (s->len < ITS_V2_HEADER_BYTES + ITS_V2_FOOTER_BYTES ||
        its_footer_parse(s->buf + s->len - ITS_V2_FOOTER_BYTES, s->h.minor, &f) != 0)
        return fail(err, cap, ITS_EFOOTER, "no valid v2 footer (open or damaged shard)");
    if (f.dict_kind != s->h.dict_kind || f.dict_id != s->h.dict_id ||
        memcmp(f.dict_sha256, s->h.dict_sha256, 32) != 0)
        return fail(err, cap, ITS_EFOOTER, "footer and header name different dictionaries");
    s->meta.n_blocks = f.n_blocks;
    if (f.index_offset < ITS_V2_HEADER_BYTES || f.index_offset > s->len ||
        f.index_offset + (uint64_t)f.n_blocks * ITS_INDEX_ENTRY + ITS_V2_FOOTER_BYTES != s->len)
        return fail(err, cap, ITS_EFOOTER, "index size does not match the file");
    size_t index_len = (size_t)f.n_blocks * ITS_INDEX_ENTRY;
    if (its_xxh64(s->buf + f.index_offset, index_len, 0) != f.index_xxh64)
        return fail(err, cap, ITS_EINDEX, "index checksum");
    if ((rc = read_index(s, ITS_V2_HEADER_BYTES, f.index_offset, &total, &docs)) != 0)
        return fail(err, cap, rc, "index entries");
    if (total != f.total || docs != f.docs)
        return fail(err, cap, ITS_EINDEX, "index sums differ from the footer");
    s->meta.total = total;
    s->meta.docs = docs;
    s->meta.dict_kind = s->h.dict_kind;
    s->meta.dict_id = s->h.dict_id;
    memcpy(s->meta.dict_sha256, s->h.dict_sha256, 32);
    if ((rc = pick_dict_v2(s, dicts, n_dicts, err, cap)) != 0)
        return rc;
    for (uint32_t i = 0; i < f.n_blocks; i++) {
        const its_entry *e = &s->entries[i];
        rc = its_frame_check(s->buf + e->offset, e->csize, e->usize, s->h.dict_kind, s->h.dict_id);
        if (rc)
            return fail(err, cap, rc, "block %u: %s", i, its_error_name(rc));
    }
    return 0;
}

int its_shard_open_mem(const uint8_t *buf, size_t len, its_dict *const *dicts, int n_dicts,
                       its_shard **out, char *err, size_t errcap)
{
    its_shard *s = NULL;
    int rc = 0;

    if (!out || (!buf && len) || n_dicts < 0 || (n_dicts && !dicts))
        return fail(err, errcap, ITS_EARG, "bad argument");
    *out = NULL;
    s = calloc(1, sizeof(*s));
    if (!s)
        return fail(err, errcap, ITS_ENOMEM, "out of memory");
    s->buf = buf;
    s->len = len;
    rc = buf ? its_header_parse(buf, len, &s->h) : ITS_EHEADER;
    if (rc) {
        fail(err, errcap, rc, "%s", rc == ITS_EVERSION ? "unknown major version" : "bad header");
    } else {
        s->meta.major = s->h.major;
        s->meta.minor = s->h.minor;
        s->meta.sep = s->h.sep;
        s->meta.flags = s->h.flags;
        rc = s->h.major == 1 ? open_v1(s, dicts, n_dicts, err, errcap)
                             : open_v2(s, dicts, n_dicts, err, errcap);
    }
    if (rc) {
        its_shard_close(s);
        return rc;
    }
    *out = s;
    return 0;
}

int its_shard_open(const char *path, its_dict *const *dicts, int n_dicts, its_shard **out,
                   char *err, size_t errcap)
{
    struct stat st;
    void *map = MAP_FAILED;
    int fd = -1, rc = 0;

    if (!path || !out)
        return fail(err, errcap, ITS_EARG, "bad argument");
    *out = NULL;
    fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) {
        if (fd >= 0)
            close(fd);
        return fail(err, errcap, ITS_EIO, "%s: cannot open or empty", path);
    }
    map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED)
        return fail(err, errcap, ITS_EIO, "%s: cannot map", path);
    rc = its_shard_open_mem(map, (size_t)st.st_size, dicts, n_dicts, out, err, errcap);
    if (rc) {
        munmap(map, (size_t)st.st_size);
        return rc;
    }
    (*out)->mapped = 1;
    return 0;
}

void its_shard_info(const its_shard *s, its_shard_meta *m)
{
    *m = s->meta;
}

int its_shard_block(const its_shard *s, uint32_t i, its_block_ref *b)
{
    if (!s || !b || i >= s->meta.n_blocks)
        return ITS_EARG;
    b->offset = s->entries[i].offset;
    b->csize = s->entries[i].csize;
    b->usize = s->entries[i].usize;
    b->ndocs = s->entries[i].ndocs;
    b->frame = s->buf + b->offset;
    return 0;
}

int its_shard_decode(const its_shard *s, its_zstd_ctx *dctx, uint32_t i, void *dst, size_t cap)
{
    size_t got = 0;
    int rc = 0;

    if (!s || !dctx || i >= s->meta.n_blocks)
        return ITS_EARG;
    const its_entry *e = &s->entries[i];
    if (cap < e->usize)
        return ITS_EDST;
    if (s->h.major == 2)
        return its_block_decode(dctx, s->buf + e->offset, e->csize, s->dict, dst, e->usize);
    rc = its_zstd_decompress(dctx, dst, e->usize, s->buf + e->offset, e->csize,
                             s->dict ? s->dict->zd : NULL, &got);
    return rc ? rc : got == e->usize ? 0 : ITS_EFRAME;
}

int its_shard_verify(const its_shard *s, its_zstd_ctx *dctx, void *scratch, size_t cap)
{
    if (!s || !dctx || (!scratch && s->max_usize))
        return ITS_EARG;
    if (cap < s->max_usize)
        return ITS_EDST;
    for (uint32_t i = 0; i < s->meta.n_blocks; i++) {
        const its_entry *e = &s->entries[i];
        int rc = its_shard_decode(s, dctx, i, scratch, cap);
        if (rc)
            return rc;
        if ((rc = its_block_docs_check(scratch, e->usize, s->h.sep, e->ndocs)) != 0)
            return rc;
    }
    return 0;
}

void its_shard_close(its_shard *s)
{
    if (!s)
        return;
    if (s->mapped)
        munmap((void *)s->buf, s->len);
    free(s->entries);
    free(s);
}
