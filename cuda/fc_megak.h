/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_megak.h
 * @brief  Decode megakernel host API: record a chain of launches on one die, replay it in
 *         one persistent kernel (cuda_kernels/megak_interp.cu).
 * @status None
 * @issues None
 * @todo   None
 *
 * Use:
 *   fc_megak_record_begin(ctx);          launches on ctx from this thread become ops
 *   ... issue the chain as usual ...
 *   fc_megak_tab *t = fc_megak_record_end(ctx);    NULL: not recordable (nothing ran;
 *                                                   issue the chain directly)
 *   fc_megak_launch(t);                  async on ctx's stream, like a graph launch
 *   fc_sync_ctx(ctx); fc_megak_check(ctx)   0, or the op whose barrier timed out
 *   (or fc_megak_poll(ctx) after a sync the caller does anyway: no extra sync)
 *
 * While recording, launches and device copies on ctx's stream are recorded: a kernel with a
 * registered body (cuda_kernels/megak_reg.h) becomes an op of a megakernel run, any other
 * launch is replayed as a launch between runs. A launch on another stream, a host copy or a
 * sync fails the recording (the call returns an error and does nothing). Recording never
 * runs anything, as graph capture.
 *
 * The megakernel is off unless a caller uses this API; the launched kernels are unchanged.
 */
#ifndef FC_MEGAK_H
#define FC_MEGAK_H

#include <stddef.h>
#include "cuda/fc_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fc_megak_tab fc_megak_tab;

/* Launch knobs. Zero fields take the default. */
typedef struct fc_megak_cfg {
    int grid;             /* physical blocks; 0 = every resident block (occupancy x SMs) */
    int barrier;          /* FC_MK_BAR_COUNTER (0, default) or FC_MK_BAR_FLAGS (1) */
    long long spin_clocks;   /* bound on any wait; 0 = ~2 s (1.75e9 clocks) */
    int extra_arrivals;   /* red only: arrivals expected beyond the grid (the barrier times out) */
    int drop_barriers;    /* red only: record no barriers */
    int no_bodies;        /* test only: replay every launch and copy as itself (no megakernel ops) */
    int device_epoch;     /* each run reads its barrier epoch from the device: a replay may be
                           * captured into a graph and the graph launched many times */
} fc_megak_cfg;

/* 1 if ctx can run the megakernel (module loaded, occupancy known). Loads the module on
 * the first call. */
int fc_megak_available_ctx(fc_cuda_ctx *ctx);

/* Replace ctx's megakernel module with this PTX (tests: a red build). 0 on success. */
int fc_megak_load_ptx_ctx(fc_cuda_ctx *ctx, const char *ptx);

void fc_megak_config_ctx(fc_cuda_ctx *ctx, const fc_megak_cfg *cfg);
void fc_megak_get_config_ctx(fc_cuda_ctx *ctx, fc_megak_cfg *cfg);

/* 1 if entry (a kernel name) has a body checked against its PTX on ctx. */
int fc_megak_has_body_ctx(fc_cuda_ctx *ctx, const char *entry);

/* Start recording ctx's launches on this thread. 0, or -1 (unavailable, or already
 * recording). */
int fc_megak_record_begin(fc_cuda_ctx *ctx);

/* Record n contexts at once (a stage's tensor-parallel ranks, issued from one thread): each
 * launch, copy and event goes to its stream's context; the replay issues every item in the
 * order it was recorded, each die's megakernel runs on its own stream. */
int fc_megak_record_begin_set(fc_cuda_ctx *const *ctx, int n);
fc_megak_tab *fc_megak_record_end_set(void);

/* Ops recorded between these two calls are independent (no op reads what another writes):
 * no barrier between them, so their virtual blocks share the grid. */
void fc_megak_group_begin(fc_cuda_ctx *ctx);
void fc_megak_group_end(fc_cuda_ctx *ctx);

/* Stop recording and upload the table. NULL if the recording failed or was empty. */
fc_megak_tab *fc_megak_record_end(fc_cuda_ctx *ctx);

/* Replay t on its ctx's stream. 0, or -1 (the grid is not resident, or a launch error:
 * nothing ran). */
int fc_megak_launch(fc_megak_tab *t);

/* After the stream is idle (this call syncs it): 0, or 1 + the index of the op whose
 * barrier timed out (the launch stopped there; its results are partial). Clears the abort
 * so the next launch starts clean. */
int fc_megak_check(fc_cuda_ctx *ctx);

/* Without a sync: 0, or 1 + the op whose barrier timed out in a replay on ctx that finished
 * before the caller's last sync of ctx's stream (each replay copies the abort word to host
 * memory after its items; an abort stays set until a check or poll reports it). A replay
 * still running is not seen yet: poll again after the next sync. Clears it as
 * fc_megak_check does. */
int fc_megak_poll(fc_cuda_ctx *ctx);

void fc_megak_tab_free(fc_megak_tab *t);
int fc_megak_tab_ops(const fc_megak_tab *t);
int fc_megak_tab_barriers(const fc_megak_tab *t);
int fc_megak_tab_launches(const fc_megak_tab *t);   /* items replayed as launches */
int fc_megak_tab_runs(const fc_megak_tab *t);       /* megakernel launches per replay */
size_t fc_megak_tab_bytes(const fc_megak_tab *t);   /* device bytes (ops + arguments) */

/* The megakernel entry a launch with this config uses: registers per thread, local
 * (stack) bytes per thread, static shared bytes, resident blocks per SM at the largest
 * dynamic shared size recorded so far, SM count. 0, or -1 if unavailable. */
typedef struct fc_megak_info {
    int regs, local_bytes, static_shared, blocks_per_sm, sms;
} fc_megak_info;
int fc_megak_info_ctx(fc_cuda_ctx *ctx, int barrier, unsigned dyn_shared, fc_megak_info *out);

#ifdef __cplusplus
}
#endif

#endif /* FC_MEGAK_H */
