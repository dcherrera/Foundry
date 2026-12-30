/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fc_xboard.h
 * @brief  Tensor-parallel row gathers over a group of dies on one or more boards (xboard.cu).
 *
 * A group is 2..FC_XB_MAX_RANK contexts in rank order, at most two per board (the dies of a K80). Inside a
 * board the dies write each other's memory (peer access, enabled and proven by moving bytes at group
 * creation). Between boards every byte goes through one page-locked, mapped host arena: the source die writes
 * its runs there and posts a flag; one die of each other board reads them and forwards them to its partner.
 * Peer copies between boards are never used (they can report success and deliver wrong bytes).
 *
 * A call is one kernel per rank, ordered by device counters (no events, no host values), so it can be issued
 * back to back and captured in a graph. Every rank must call every site in the same order. The bits of the
 * gathered rows are the bits of the sources (a copy), whatever the layout.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef FC_XBOARD_H
#define FC_XBOARD_H

#include <stddef.h>

#define FC_XB_MAX_RANK 8

typedef struct fc_xb_group fc_xb_group;

/* A group over ctx[0..n_rank-1] with n_site exchange sites, each rank contributing at most part_bytes per
 * call (16-byte multiple). Boards come from fc_cuda_devices_same_board; a board with more than two ranks, a
 * board pair whose peer link does not move bytes, or a missing driver symbol refuses (NULL, reason on
 * stderr). Allocates the host arena (2 x n_rank x part_bytes + flags per site) and per-rank counters, zeroed. */
fc_xb_group *fc_xb_group_new(fc_cuda_ctx *const *ctx, int n_rank, int n_site, size_t part_bytes);
void fc_xb_group_free(fc_xb_group *g);

/** Boards the group spans; the other rank on rank's board, or -1. */
int fc_xb_group_boards(const fc_xb_group *g);
int fc_xb_group_partner(const fc_xb_group *g, int rank);

/* Zero every counter and flag (after a failed step; every rank's stream must be idle). 0 or -1. */
int fc_xb_reset(fc_xb_group *g);

/* Rank `rank`'s call for `site`, queued on ctx[rank]'s stream. src holds `height` runs of width[rank] bytes,
 * src_pitch apart; afterwards every rank's dst holds rank r's run h at off[r] + h * dst_pitch, for every r.
 * dst_of[r] is rank r's dst (owned by ctx[r]; the partner's is written over the peer link). width, off,
 * src_pitch, dst_pitch in 16-byte multiples (a width may be 0: that rank contributes nothing); runs must not
 * overlap and must fit dst_pitch; height <= 65535;
 * width[r] * height <= part_bytes. Every rank passes the same width / off / dst_pitch / height for a call.
 * Returns -1 with nothing queued on a bad shape, wrong owners or a PTX without the kernel. */
int fc_xb_gather_async(fc_xb_group *g, int rank, int site, fc_buffer *const *dst_of, fc_buffer *src,
                       size_t src_pitch, const size_t *width, const size_t *off, size_t dst_pitch, int height);

#endif /* FC_XBOARD_H */
