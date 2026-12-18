/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   megak_abi.h
 * @brief  Op table and sync words shared by the megakernel (megak_interp.cu) and its host
 *         side (cuda/fc_megak.c). C and CUDA.
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef FC_MEGAK_ABI_H
#define FC_MEGAK_ABI_H

/* Body ids (FC_MK_BODY_*), generated from the FC_MK_REG lines of the kernel files. */
#include "megak_reg.h"

/* Threads per physical block of the megakernel. An op launched with fewer runs on the first
 * bd threads; one launched with more is not recorded as an op (it stays a launch). */
#define FC_MK_THREADS 256
/* Largest grid the sync words serve (13 SMs x at most 16 resident blocks). */
#define FC_MK_MAX_GRID 208

/* op flags */
#define FC_MK_OP_BARRIER 1u   /* every block waits here until all blocks finished the op */

/* One recorded launch is one record of the table: this header, then its packed kernel
 * arguments (each at its natural alignment, as cuLaunchKernel's parameter buffer), padded to
 * 16 bytes. Header: body, grid (gx * gy * gz virtual blocks), block threads, dynamic shared
 * bytes and the record's size in bytes (header + arguments). */
typedef struct fc_mk_op {
    unsigned body;
    unsigned flags;
    unsigned gx, gy, gz;
    unsigned bd;
    unsigned shm;
    unsigned size;
} fc_mk_op;

/* Largest record (header + arguments); the megakernel stages two in shared memory. */
#define FC_MK_REC_MAX 256

/* Barrier variants (one megakernel entry each). */
#define FC_MK_BAR_COUNTER 0   /* one atomic arrival counter; the last arrival releases */
#define FC_MK_BAR_FLAGS 1     /* a flag word per block; block 0 gathers, one release word */
#define FC_MK_BAR_VARIANTS 2

/* A launch's base epoch argument meaning "read it from the sync words at entry" (a replay inside
 * a captured graph, whose arguments are fixed at capture). */
#define FC_MK_BASE_DEVICE 0xffffffffu

/* Per-die sync words in device memory. Barrier k of a launch releases at epoch base + k
 * (base from the host, which advances it by the table's barrier count every launch), so
 * nothing is reset between launches; after an abort the host zeroes arrive and abort. */
typedef struct fc_mk_sync {
    unsigned arrive;     /* COUNTER: arrivals at the current barrier */
    unsigned gen;        /* COUNTER: epoch of the last released barrier */
    unsigned release;    /* FLAGS: epoch of the last released barrier */
    int abort;           /* 0, or 1 + the op index whose barrier timed out */
    unsigned pad[4];
    unsigned flag[FC_MK_MAX_GRID + 8];   /* FLAGS: epoch each block reached (+8: the red's extra arrivals) */
} fc_mk_sync;

#endif /* FC_MEGAK_ABI_H */
