/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * PyTorch .pth file reader
 *
 * Reads PyTorch state_dict files (ZIP + pickle format).
 * Zero-copy: tensor data points into mmap'd storage files.
 *
 * Supports: BFloat16Storage, FloatStorage, HalfStorage
 */

#ifndef FOUNDRY_PTH_H
#define FOUNDRY_PTH_H

#include "safetensors/safetensors.h"  /* for fs_dtype */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char name[256];        /* e.g. "blocks.0.att.x_r" */
    fs_dtype dtype;        /* FS_DTYPE_BF16, FS_DTYPE_F32, etc. */
    int64_t shape[8];
    int ndim;
    const void *data;      /* pointer into mmap'd storage (zero-copy) */
    size_t data_size;      /* total bytes */
    int64_t stride[8];     /* element strides as stored (always row-major: others are refused) */
    int64_t storage_offset;/* element offset into the storage */
} pt_tensor;

typedef struct pt_file pt_file;

/* Open a .pth file (mmap'd, zero-copy). Errors print to stderr. */
pt_file*          pt_open(const char *path);

/* PT_OPEN_STRICT: accept only a plain state_dict: the opcodes torch.save emits for one, GLOBALs
 * collections.OrderedDict / torch._utils._rebuild_tensor_v2 / torch.*Storage, and REDUCE only on those.
 * Any other pickle content is refused. */
#define PT_OPEN_STRICT 1u

/* Open with flags; on failure returns NULL and writes the reason to err (when err_cap > 0, else
 * stderr). Always refused: compressed or zip64 entries, tensors outside their storage, non-row-major
 * strides, unknown storage types, unnamed or duplicate tensors. Outside PT_OPEN_STRICT, a file that holds one
 * tensor and no names (a bare torch.save(tensor)) reads as that tensor with the name "". */
pt_file*          pt_open_ex(const char *path, unsigned flags, char *err, size_t err_cap);

/* Number of tensors in the file */
int               pt_tensor_count(const pt_file *f);

/* Get tensor by index (0-based) */
const pt_tensor*  pt_tensor_at(const pt_file *f, int index);

/* Get all tensor names (caller frees the array, not the strings) */
const char**      pt_tensor_names(const pt_file *f, int *count);

/* Close and free all resources */
void              pt_close(pt_file *f);

#ifdef __cplusplus
}
#endif

#endif /* FOUNDRY_PTH_H */
