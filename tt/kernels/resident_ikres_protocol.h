// SPDX-License-Identifier: AGPL-3.0-or-later
/**
 * @file resident_ikres_protocol.h
 * @brief The device half of ft_tt_op_ikres.h: the Inkling residual-stream program's words (`ikres`): the short convs
 *   with their residual adds, and the depth mixes (attention over the block rows) with their RMS norms.
 * @status New 2026-12-24 (Inkling p150: the residual stream on the card).
 * @issues None
 * @todo None
 */
//
// ===========================================================================
// 1. THE STREAM AND ITS LAYOUTS
// ===========================================================================
// A STREAM VECTOR (E fp32 values, E = 32 * strip_tiles) is three bf16 pieces h = bf16(x), m = bf16(x - h),
// l = x - h - m (each exact, h + m + l == x: the host's fp32 bit for bit) in the DENSE layout: value i at dense tile
// i / 1024, row (i % 1024) / 32, column i % 32, dense_tiles = ceil(E / 1024) tiles a piece. A vector is 3 * dense_tiles
// tiles, piece-major (tile p * dense_tiles + d), kIrVectorTiles(dense_tiles) * TILE_BYTES bytes, in the POOL: vector v
// at pool base + v * that. A ROW-0 STRIP (a matmul's input or output) is strip_tiles tiles with the values in row 0.
// The CONV's history: three dense bf16 vectors (dense_tiles tiles each, the past inputs). The taps: four dense h3
// vectors (tap k, piece p, tile d at (k * 3 + p) * dense_tiles + d). The queries (MIX): dense h3 vectors, query j's
// piece p tile d at (3 j + p) * dense_tiles + d; gamma (MIX + norm): one dense h3 vector.
//
// ===========================================================================
// 2. THE MODES (word 0 byte 0)
// ===========================================================================
// CONV  out = (x + acc) * conv_scale [+ cur], acc = 0 + h_0 w_0 + h_1 w_1 + h_2 w_2 + x w_3 (the CPU's order, each step
//       one IEEE fp32 multiply or add): x a row-0 strip (word 8 / 9; bf16, gathered into the dense layout), the
//       history oldest first (word 14's bytes 0-2: the rows), the taps (word 10 / 11), cur the pool vector of word 6
//       byte 0 (with kIrFlagResidual), out the pool vector of word 6 byte 1. The reader then writes x over the oldest
//       history row (word 14 byte 0): the caller rotates the order.
// ADD   out = cur + v: v a dense h3 vector (word 8 / 9), cur / out as CONV.
// Every circular buffer takes one block a descriptor (or a block size that divides it), so no block straddles a CB's
// end (the unpacker's tile indices do not wrap).
// MIX pushes nq * dense_tiles output tiles, a multiple of 3 (CONV's block): at Inkling's E, dense_tiles is 3.
// MIX   out_j = sum_r c_jr x_r over the pool vectors of words 6-7 (nr rows, word 0 byte 3), j < nq (byte 2):
//       G_r = x_r . x_r and D_jr = q_j . x_r as SFPU fp32 dots over the dense tiles (x = h + m, q at h3), inv_r =
//       rsqrt(G_r / E + eps_mix), s = D inv / sqrt(E) (+ the mask past nr), p = exp(s - rowmax), c = p inv / sum p
//       (the sum one-hot: P . ROW_r summed in Dst), O_j = sum_r c_jr x_r on the SFPU over the rows' DENSE pieces
//       (h + m) in fp32, c_jr broadcast to a whole tile by COL_j . (C . ROW_r); with kIrFlagNorm out_j =
//       (O_j inv_j) gamma, inv_j = rsqrt(O_j . O_j / E + eps_norm), gamma DENSE h3. Every FPU matmul but the norm's
//       positive row sums has one nonzero term in each inner sum (the FPU's multi-term sums are not fp32).
//       Output j (bf16 nearest-even) in row 0 of the strip at word 12 / 13 + j * word 14 bytes.
// MIX + kIrFlagMix32: every hi / lo point at three exact pieces (an fp32 value end to end): the rows (h + m + l) in
//       G, D and O, G / D / inv / S / P / c / Y / O as h3, D_jr = sum q_p x over q's three pieces (x fp32, each product
//       one IEEE multiply), L = sum_r p_r as SFPU adds, and the norm's O . O as G's dot (the SFPU reduce, placed at
//       (0, 0)) broadcast to every element by two one-term matmuls a piece. tests/ft_tt_ikres_steps_model.h
//       FT_IKS_KIND_F32 is its order.
// MIX + kIrFlagPool (no norm): output j also as a stream vector, its three pieces at pool vector P + j (P: word 15
//       bits 8-15); the strip gets the h piece (bf16 nearest-even of O: the same bytes as without the flag).
// CTL   a loop visit's FFN controller gates and the FFN norm (build 19, plan 5.3e/f-6d): x = pool vector of word 6
//       byte 0 (the FFN mix's output, kIrFlagPool), msg = pool vector of word 6 byte 1 (the message), forget and gain
//       two bf16 row-0 strips at word 8 / 9 (forget, then gain at + strip_tiles tiles; gain in CB_W as CONV's 12 dt
//       block, the one block size a CB keeps), gamma (word 10 / 11) dense
//       h3: ctl = (x - tanh(forget) x) + tanh(gain) msg per element in fp32 (each step one IEEE op; the tanh is
//       ft_tensix_sfpu_inkling_ctrl.h's, cap 1), x and msg at three pieces (kIrFlagMix32) or h + m;
//       out = bf16((ctl inv) gamma), inv = rsqrt(ctl . ctl / E + eps_norm) as MIX32's norm, in row 0 of the strip at
//       word 12 / 13 (and its mirrors). tests/ft_tt_ikres_steps_model.h ft_iks_ctl is its order.
//
// ===========================================================================
// 3. THE WORDS
// ===========================================================================
#ifndef FOUNDRY_RESIDENT_IKRES_PROTOCOL_H
#define FOUNDRY_RESIDENT_IKRES_PROTOCOL_H

#include <stdint.h>

/** byte 0 the mode, byte 1 flags, byte 2 nq (MIX, 1..kIrMaxQueries), byte 3 nr (MIX, 1..kIrMaxRows). */
enum { kIrMode = 0 };
enum { kIrModeConv = 1, kIrModeAdd = 2, kIrModeMix = 3, kIrModeCtl = 4 };
enum { kIrFlagResidual = 1, kIrFlagNorm = 2, kIrFlagMix32 = 4, kIrFlagPool = 8 };
/** byte 0 strip_tiles, byte 1 dense_tiles, byte 2 bit 0 kIrTilesConstResident: CB_CONST is read and pushed by the
 *  first descriptor alone and never popped (the same on every descriptor of a residency); a later MIX whose mask
 *  differs rewrites that one page in place (the compute has used the earlier mask before its outputs, which the
 *  reader waits for). */
enum { kIrTiles = 1 };
enum { kIrTilesConstResident = 1 << 16 };
/** byte 2 bit 1: the conv x gather's 32-byte row copies (CB_STAGE to the dense rows) as L1 NoC reads over this core's
 *  own coordinate (word kIrRed bits 16-31), issued together and barriered once, in place of the RISC-V's copies: the
 *  same bytes to the same places. */
enum { kIrTilesGatherNoc = 1 << 17 };
/** The constants operand (part 4 below). */
enum { kIrConstCoord = 2, kIrConstBase = 3 };
/** The pool of stream vectors. */
enum { kIrPoolCoord = 4, kIrPoolBase = 5 };
/** CONV / ADD: byte 0 cur, byte 1 out (pool vectors). MIX: the rows' pool vectors, bytes of words 6 then 7. CTL:
 *  byte 0 x, byte 1 msg. */
enum { kIrRows = 6, kIrRows2 = 7 };
/** CONV: x (row-0 strip); ADD: v (dense h3); MIX: the queries (dense h3 vectors); CTL: forget then gain (row-0). */
enum { kIrACoord = 8, kIrABase = 9 };
/** CONV: the taps; MIX + norm, CTL: gamma. */
enum { kIrBCoord = 10, kIrBBase = 11 };
/** CONV: the history; MIX, CTL: output 0's strip. */
enum { kIrCCoord = 12, kIrCBase = 13 };
/** CONV: the history rows oldest first (bytes 0-2); MIX: the output strips' stride in bytes. */
enum { kIrOrder = 14 };
/** Bits 0-7: test-only reds (kIrRed*); bits 8-15 MIX + kIrFlagPool: output 0's pool vector; bits 16-31 this core's
 *  own NoC coordinate (x | y << 8): MIX copies the rows' dense lines L1 to L1 over it (DRAM reads stay 64-byte
 *  aligned). */
enum { kIrRed = 15 };
enum { kIrRedNoLo = 1 };   /* MIX: the rows' pieces past h read as zero (A at bf16) */
enum { kIrRedNoTap3 = 2 }; /* CONV: x's tap dropped */
enum { kIrRedMask = 4 };   /* MIX: the mask of kIrMaxRows rows whatever nr (the stale rows past nr mixed in) */
enum { kIrRedNoL = 8 };    /* MIX + kIrFlagMix32: the rows' l pieces read as zero (A at hi / lo) */
enum { kIrRedCtlGain = 16 }; /* CTL: the gain gate dropped (ctl = x - tanh(forget) x) */
enum { kIrRedStaleMask = 32 }; /* kIrTilesConstResident: the mask page never rewritten (the first descriptor's) */
enum { kIrRedGatherHalf = 64 }; /* kIrTilesGatherNoc: each row's two halves swapped */
enum { kIrWords = 16 };

enum { kIrMaxRows = 8, kIrMaxQueries = 4 };
enum { kIrMaxStripTiles = 96, kIrMaxDenseTiles = 3 };

static inline uint32_t kIrVectorTiles(uint32_t dense_tiles) { return 3u * dense_tiles; }

// ===========================================================================
// 4. THE CONSTANTS OPERAND (host-built, ft_tt_op_ikres_build_constants)
// ===========================================================================
// Tiles: ONES, ZERO, IDENT (1.0 on the diagonal), MASK_r for r = 1 .. kIrMaxRows (0 in columns < r, -1e30 from r),
// five scalars, each three tiles (h, m, l) holding the value in every element: 1 / E, 1 / sqrt(E), eps_mix,
// eps_norm, conv_scale; then ROW_r for r < kIrMaxRows (1.0 in row r) and COL_j for j < kIrMaxQueries (1.0 in column j),
// the one-hot selectors (X . ROW_r: column r of X in every column; COL_j . Y: row j of Y in every row).
enum { kIrConstOnes = 0, kIrConstZero = 1, kIrConstIdent = 2, kIrConstMask = 3 /* + r - 1 */ };
enum { kIrConstScalars = kIrConstMask + kIrMaxRows };
enum { kIrScalarInvE = 0, kIrScalarScale = 1, kIrScalarEpsMix = 2, kIrScalarEpsNorm = 3, kIrScalarConv = 4 };
enum { kIrScalarCount = 5 };
enum { kIrConstRows = kIrConstScalars + 3 * kIrScalarCount /* + r */ };
enum { kIrConstCols = kIrConstRows + kIrMaxRows /* + j */ };
enum { kIrConstTiles = kIrConstCols + kIrMaxQueries };

static inline uint32_t kIrConstScalarTile(uint32_t scalar) { return (uint32_t)kIrConstScalars + 3u * scalar; }

/** CB_CONST's pages, every descriptor: ONES, ZERO, IDENT, the descriptor's MASK, the scalars' pieces in order, then
 *  ROW_0 .. ROW_7, COL_0 .. COL_3. */
enum { kIrCbOnes = 0, kIrCbZero = 1, kIrCbIdent = 2, kIrCbMask = 3, kIrCbScalars = 4 };
enum { kIrCbRows = kIrCbScalars + 3 * kIrScalarCount, kIrCbCols = kIrCbRows + kIrMaxRows };
enum { kIrConstPushed = kIrCbCols + kIrMaxQueries };
static inline uint32_t kIrCbScalar(uint32_t scalar) { return (uint32_t)kIrCbScalars + 3u * scalar; }

typedef struct {
    uint32_t mode, flags, nq, nr, strip_tiles, dense_tiles, red, pool_out, self_x, self_y, const_resident, gather_noc;
} fir_shape;

static inline fir_shape fir_decode(volatile const uint32_t *w)
{
    fir_shape s;

    s.mode = w[kIrMode] & 0xFFu;
    s.flags = (w[kIrMode] >> 8) & 0xFFu;
    s.nq = (w[kIrMode] >> 16) & 0xFFu;
    s.nr = (w[kIrMode] >> 24) & 0xFFu;
    s.strip_tiles = w[kIrTiles] & 0xFFu;
    s.dense_tiles = (w[kIrTiles] >> 8) & 0xFFu;
    s.const_resident = (w[kIrTiles] & (uint32_t)kIrTilesConstResident) != 0u ? 1u : 0u;
    s.gather_noc = (w[kIrTiles] & (uint32_t)kIrTilesGatherNoc) != 0u ? 1u : 0u;
    s.red = w[kIrRed] & 0xFFu;
    s.pool_out = (w[kIrRed] >> 8) & 0xFFu;
    s.self_x = (w[kIrRed] >> 16) & 0xFFu;
    s.self_y = (w[kIrRed] >> 24) & 0xFFu;
    return s;
}

static inline int fir_shape_is_valid(const fir_shape *s)
{
    if (s->strip_tiles == 0u || s->strip_tiles > kIrMaxStripTiles || s->dense_tiles == 0u ||
        s->dense_tiles > kIrMaxDenseTiles || (s->strip_tiles + 31u) / 32u != s->dense_tiles)
        return 0;
    if (s->mode == kIrModeMix)
        return s->nq >= 1u && s->nq <= kIrMaxQueries && s->nr >= 1u && s->nr <= kIrMaxRows &&
               (s->flags & ~(uint32_t)(kIrFlagNorm | kIrFlagMix32 | kIrFlagPool)) == 0u &&
               (s->flags & (kIrFlagNorm | kIrFlagPool)) != (uint32_t)(kIrFlagNorm | kIrFlagPool) &&
               (s->nq * s->dense_tiles) % 3u == 0u;
    if (s->mode == kIrModeCtl)
        return (s->flags & ~(uint32_t)kIrFlagMix32) == 0u;
    if (s->mode == kIrModeConv)
        return (s->flags & ~(uint32_t)kIrFlagResidual) == 0u;
    return s->mode == kIrModeAdd && s->flags == 0u;
}

/** The pool vector of row r (MIX) from words 6 / 7. */
static inline uint32_t fir_row(volatile const uint32_t *w, uint32_t r)
{
    return (w[r < 4u ? kIrRows : kIrRows2] >> (8u * (r & 3u))) & 0xFFu;
}

/** Byte offset of row `row` (< 32), half `half` (columns 0-15 / 16-31) in a bf16 32 x 32 tile in face layout. */
static inline uint32_t fir_row_offset(uint32_t row, uint32_t half)
{
    return (row < 16u ? 0u : 1024u) + half * 512u + (row & 15u) * 32u;
}

#endif /* FOUNDRY_RESIDENT_IKRES_PROTOCOL_H */
