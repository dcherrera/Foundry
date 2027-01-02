/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file resident_ikattn_pre.h
 * @brief The `ikattn_pre` program's pre-ops shared by its two data-movement processors (resident_ikattn_protocol.h
 *   §4b): the staging layout both compute from the same descriptor, the bf16 tile reads, split3, the sync words at the
 *   end of CB_BSTAGE and the bounded wait on them, and the V path the writer (NCRISC) runs beside the reader's K, Q
 *   and R. Include it only under IKATTN_PRE, inside the reader's / writer's no-fast-math region, after
 *   ft_tt_inkling_preop.h.
 * @status New 2026-12-31 (the pre-ops split over the core's two data-movement processors).
 * @issues None
 * @todo None
 */
#ifndef RESIDENT_IKATTN_PRE_H
#define RESIDENT_IKATTN_PRE_H

#include <stdbool.h>
#include <stdint.h>

#include "ft_tensix_dataflow.h"
#include "resident_queue_protocol.h"
#include "resident_ikattn_protocol.h"

/** Where a descriptor's PRE inputs and work rows sit (the reader's pre_ops layout, computed the same way on both
 *  processors from the CB write pointers, which never move: nothing is pushed to CB_QSTAGE / CB_BSTAGE here). */
typedef struct fik_pre_layout {
    uint32_t hd, rows, r_first, r_tiles;
    /* CB_QSTAGE tiles */
    uint32_t t_q, t_k, t_v, t_r, t_sink, t_tk, t_tv;
    /* CB_BSTAGE */
    float *hdr, *kw, *vw, *qs, *rs, *ring, *kp, *vp, *ko, *vo, *q, *r;
    uint16_t *row16; /* k, v: piece 0, then 1, then 2 */
    uint16_t *qp;    /* fik_pre_q's pieces: q x scale, piece p of head h at (p rows + h) hd, then r's at rp */
    uint16_t *rp;
    uint32_t end;    /* the first byte past rp */
    uint32_t sync;   /* the four sync words (§4b, §4c): the last kIkPreSyncBytes of CB_BSTAGE */
    uint32_t qstage_bytes, bstage_bytes;
} fik_pre_layout;

FTQ_INLINE fik_pre_layout fik_pre_layout_of(const fik_shape *shape, uint32_t qst, uint32_t qstage_bytes, uint32_t bst,
                                            uint32_t bstage_bytes, uint32_t tile_bytes)
{
    const uint32_t D = shape->base.dim_tiles, rows = shape->base.q_rows, conv = kIkConv;
    fik_pre_layout l;

    l.hd = D * kAttnTileRows;
    l.rows = rows;
    l.r_first = shape->q_first / 2u;
    l.r_tiles = (shape->q_first + rows - 1u) / 2u - l.r_first + 1u;
    l.t_q = qst;
    l.t_k = l.t_q + rows * D * tile_bytes;
    l.t_v = l.t_k + D * tile_bytes;
    l.t_r = l.t_v + D * tile_bytes;
    l.t_sink = l.t_r + l.r_tiles * tile_bytes;
    l.t_tk = l.t_sink + tile_bytes;
    l.t_tv = l.t_tk + tile_bytes;
    l.hdr = (float *)(uintptr_t)bst;
    l.kw = l.hdr + kIkPreHeaderBytes / 4u;
    l.vw = l.kw + l.hd * conv;
    l.qs = l.vw + l.hd * conv;
    l.rs = l.qs + rows * l.hd;
    l.ring = l.rs + rows * kIkRelDim;
    l.kp = l.ring + 6u * l.hd;
    l.vp = l.kp + l.hd;
    l.ko = l.vp + l.hd;
    l.vo = l.ko + l.hd;
    l.q = l.vo + l.hd;
    l.r = l.q + rows * l.hd;
    l.row16 = (uint16_t *)(uintptr_t)(l.r + rows * kIkRelDim);
    l.qp = l.row16 + 6u * l.hd;
    l.rp = l.qp + kIkPieces * rows * l.hd;
    l.end = (uint32_t)(uintptr_t)(l.rp + kIkPieces * rows * kIkRelDim);
    l.sync = bst + bstage_bytes - (uint32_t)kIkPreSyncBytes;
    l.qstage_bytes = qstage_bytes;
    l.bstage_bytes = bstage_bytes;
    return l;
}

/** Does the layout fit its two CBs (the work rows below the poll scratch and the sync words)? */
FTQ_INLINE bool fik_pre_layout_fits(const fik_pre_layout *l, uint32_t qst, uint32_t tile_bytes)
{
    return l->end + (uint32_t)kIkPreSyncBytes <= l->sync && l->t_tv + tile_bytes - qst <= l->qstage_bytes;
}

FTQ_INLINE uint32_t fik_pre_get_bf16(uint32_t tile, uint32_t row, uint32_t col, uint32_t tile_bytes)
{
    return *(volatile uint16_t *)(uintptr_t)(tile + fik_element_offset(row, col, tile_bytes));
}

/** Logical row 0's element `col` of a staged bf16 tile row, as fp32. */
FTQ_INLINE float fik_pre_tile_value(uint32_t tile, uint32_t col, uint32_t tile_bytes)
{
    return ftp_from_bf16((uint16_t)fik_pre_get_bf16(tile, 0u, col, tile_bytes));
}

/** x as three bf16 pieces, nearest-even each (ft_tt_op_ikattn_split3's arithmetic). */
FTQ_INLINE void fik_pre_split3(float x, uint16_t p[kIkPieces])
{
    const float r1 = ftp_fadd(x, -ftp_from_bf16(p[0] = ftp_to_bf16(x)));

    p[1] = ftp_to_bf16(r1);
    p[2] = ftp_to_bf16(ftp_fadd(r1, -ftp_from_bf16(p[1])));
}

/**
 * §4c: wait until sync word `word` of the member at coordinate word `coord` (its sync block at this member's own
 * address) reaches `ticket`, each poll a 16-byte NoC read of the block into the scratch below this member's sync words
 * (the read barrier drops stale cached lines). Stoppable and bounded as fik_pre_wait: false (the descriptor aborted)
 * on a stop request or the bound.
 */
FTQ_INLINE bool fik_pre_wait_peer(ftq_context *ctx, const fik_pre_layout *l, uint32_t coord, uint32_t word,
                                  uint32_t ticket)
{
    const uint32_t scratch = l->sync - (uint32_t)kIkPreSyncBytes;
    uint32_t spins = 0u;

    for (;;) {
        ft_tensix_noc_read(ft_tensix_noc_address(fta_coord_x(coord), fta_coord_y(coord), l->sync), scratch,
                           (uint32_t)kIkPreSyncBytes);
        ft_tensix_noc_read_barrier();
        if (*(volatile uint32_t *)(uintptr_t)(scratch + 4u * word) >= ticket)
            return true;
        if ((++spins & 63u) != 0u)
            continue;
        if (ftq_stop_requested(ctx)) {
            ftq_abort(ctx, kErrNone);
            return false;
        }
        if (spins >= ctx->cb_spin_limit) {
            ftq_abort(ctx, kErrCbWaitTimeout);
            return false;
        }
    }
}

/** Post `value` in sync word `word` (0 the reader's staged sequence, 1 the writer's V-done sequence). */
FTQ_INLINE void fik_pre_post(const fik_pre_layout *l, uint32_t word, uint32_t value)
{
    *(volatile uint32_t *)(uintptr_t)(l->sync + 4u * word) = value;
}

/**
 * Wait until sync word `word` (the other data-movement processor's) reaches `value` (its abort bit ignored in the
 * comparison); `*seen` is what it read. The data cache is invalidated on every pass (Blackhole's RISC-V data cache:
 * the other processor's store lands in L1). Stoppable and bounded by the CB spin limit: false (the descriptor
 * aborted) on a stop request or the bound.
 */
FTQ_INLINE bool fik_pre_wait(ftq_context *ctx, const fik_pre_layout *l, uint32_t word, uint32_t value, uint32_t *seen)
{
    uint32_t spins = 0u;

    for (;;) {
        uint32_t v;

        ft_bh_l1_cache_invalidate();
        v = *(volatile uint32_t *)(uintptr_t)(l->sync + 4u * word);
        if ((v & ~kIkPreSyncAbort) >= value) {
            *seen = v;
            return true;
        }
        if ((++spins & 1023u) != 0u)
            continue;
        if (ftq_stop_requested(ctx)) {
            ftq_abort(ctx, kErrNone);
            return false;
        }
        if (spins >= ctx->cb_spin_limit) {
            ftq_abort(ctx, kErrCbWaitTimeout);
            return false;
        }
    }
}

/**
 * The V path of one PRE descriptor (the writer's half, §4b), on the inputs the reader staged: v widened, the conv
 * (+ a global layer's dynamic taps), the RMS norm; v into the history ring; this position's V row, three pieces,
 * into the cache; every write acked before it returns. Bit for bit the reader's former V path: the same values,
 * the same operations in the same order, the same bytes at the same addresses.
 */
FTQ_INLINE void fik_pre_v(const fik_pre_layout *l, const fik_shape *shape, volatile FTQ_L1_PTR uint32_t *parameters,
                          uint32_t tile_bytes)
{
    volatile FTQ_L1_PTR uint32_t *ext = parameters + kIkWords;
    const uint32_t hd = l->hd, D = shape->base.dim_tiles, conv = kIkConv, g = ext[kIkxGroup];
    const uint32_t pos = ext[kIkxPos], global = ext[kIkxFlags] & (uint32_t)kIkFlagGlobal;
    const uint32_t h_x = fta_coord_x(ext[kIkxHistCoord]), h_y = fta_coord_y(ext[kIkxHistCoord]);
    const uint32_t hist_base = ext[kIkxHistBase], rel = shape->base.kv_positions - 1u;
    const uint32_t v_x = fta_coord_x(parameters[kIkVCoord]), v_y = fta_coord_y(parameters[kIkVCoord]);
    const uint32_t phys = pos % (conv - 1u), chunk = fta_chunk_bytes(tile_bytes);
    const float eps = l->hdr[2];
    const float *hv[kIkConv - 1];
    float tv[kIkConv];

    for (uint32_t c = 0; c < hd; c++)
        l->vp[c] = fik_pre_tile_value(l->t_v + (c / kAttnTileRows) * tile_bytes, c % kAttnTileRows, tile_bytes);
    for (uint32_t lag = 0; lag < conv; lag++)
        tv[lag] = global ? fik_pre_tile_value(l->t_tv, g * conv + lag, tile_bytes) : 0.0f;
    for (uint32_t k = 0; k < conv - 1u; k++) {
        const uint32_t p = (pos + k) % (conv - 1u);

        hv[k] = pos + k >= conv - 1u ? l->ring + (conv - 1u + p) * hd : 0;
    }
    ftp_conv(l->vp, l->vw, hv, conv, hd, global ? tv : 0, l->vo);
    ftp_rmsnorm(l->vo, hd, eps);
    ft_tensix_noc_write((uint32_t)(uintptr_t)l->vp,
                        ft_tensix_noc_address(h_x, h_y, hist_base + (conv - 1u + phys) * hd * 4u), hd * 4u);
    for (uint32_t c = 0; c < hd; c++) {
        uint16_t pv[kIkPieces];

        fik_pre_split3(l->vo[c], pv);
        for (uint32_t p = 0; p < kIkPieces; p++)
            l->row16[(2u * p + 1u) * hd + c] = pv[p];
    }
    for (uint32_t p = 0; p < kIkPieces; p++)
        for (uint32_t d = 0; d < D; d++)
            for (uint32_t half = 0; half < 2u; half++) {
                const uint32_t at = ((rel / kAttnTileRows) * kIkPieces * D + p * D + d) * tile_bytes +
                                    fta_chunk_offset(rel % kAttnTileRows, half, tile_bytes);
                const uint32_t from = 2u * p * hd + d * kAttnTileRows + half * (kAttnTileRows / 2u);

                ft_tensix_noc_write((uint32_t)(uintptr_t)(l->row16 + hd + from),
                                    ft_tensix_noc_address(v_x, v_y, parameters[kIkVBase] + at), chunk);
            }
    ft_tensix_noc_write_barrier();
}

/**
 * One member's Q / R pre-ops on the staged inputs (§4): q and r widened, clipped with their per-channel scales [x tau
 * on a global layer], then q x the header's scale and r as three pieces each into l->qp / l->rp. The reader's own
 * path and, under §4c, the K member's writer: the same values, the same operations in the same order.
 */
FTQ_INLINE void fik_pre_q(const fik_pre_layout *l, const fik_shape *shape, volatile FTQ_L1_PTR uint32_t *parameters,
                          uint32_t tile_bytes)
{
    volatile FTQ_L1_PTR uint32_t *ext = parameters + kIkWords;
    const uint32_t hd = l->hd, D = shape->base.dim_tiles, rows = l->rows;
    const uint32_t global = ext[kIkxFlags] & (uint32_t)kIkFlagGlobal;
    const float qk_clip = l->hdr[0], rel_clip = l->hdr[1], scale = l->hdr[4];
    union { uint32_t u; float f; } tau;

    tau.u = ext[kIkxTau];
    for (uint32_t h = 0; h < rows; h++) {
        const uint32_t head = shape->q_first + h, rt = l->t_r + (head / 2u - l->r_first) * tile_bytes;
        float *const q = l->q + h * hd, *const r = l->r + h * kIkRelDim;

        for (uint32_t i = 0; i < hd; i++)
            q[i] = fik_pre_tile_value(l->t_q + (h * D + i / kAttnTileRows) * tile_bytes, i % kAttnTileRows,
                                      tile_bytes);
        for (uint32_t i = 0; i < kIkRelDim; i++)
            r[i] = fik_pre_tile_value(rt, (head % 2u) * kIkRelDim + i, tile_bytes);
        ftp_clip(q, l->qs + h * hd, hd, qk_clip);
        ftp_clip(r, l->rs + h * kIkRelDim, kIkRelDim, rel_clip);
        if (global) {
            for (uint32_t i = 0; i < hd; i++)
                q[i] = ftp_fmul(q[i], tau.f);
            for (uint32_t i = 0; i < kIkRelDim; i++)
                r[i] = ftp_fmul(r[i], tau.f);
        }
        for (uint32_t i = 0; i < hd; i++) {
            uint16_t p3[kIkPieces];

            fik_pre_split3(ftp_fmul(q[i], scale), p3);
            for (uint32_t p = 0; p < kIkPieces; p++)
                l->qp[(p * rows + h) * hd + i] = p3[p];
        }
        for (uint32_t i = 0; i < kIkRelDim; i++) {
            uint16_t p3[kIkPieces];

            fik_pre_split3(r[i], p3);
            for (uint32_t p = 0; p < kIkPieces; p++)
                l->rp[(p * rows + h) * kIkRelDim + i] = p3[p];
        }
    }
}

#endif /* RESIDENT_IKATTN_PRE_H */
