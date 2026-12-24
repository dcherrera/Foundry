// SPDX-License-Identifier: AGPL-3.0-or-later
/**
 * @file resident_ikattn_protocol.h
 * @brief The device half of ft_tt_op_ikattn.h: the biased, sinked flash-decode attention's words.
 * @status New 2026-12-18 (Inkling p150 attention on the card); 2026-12-23 every input at hi / lo (§5).
 * @issues None
 * @todo None
 */
//
// resident_ikattn_protocol.h
//   The device half of ft_tt_op_ikattn.h: the parameter words of the BIASED, SINKED flash-decode
//   attention (`ikattn`, Inkling 2's attention), and the bias-table arithmetic its reader and the
//   host share. Everything not stated here is resident_attention_protocol.h's: the K/V layout
//   (ft_tt_op_memory.h PART 1), the Q / output layout and its face-row pack, the constants
//   operand's first 66 tiles, the tail and dead masks, the block-prefetch invariant (§5) and the
//   zero-length refusal (§6). tests/test_ikattn_ops.c pins the host half against this one.
//
// ===========================================================================
// 1. WHAT IS DIFFERENT FROM THE PLAIN DECODE DESCRIPTOR
// ===========================================================================
// Per Q head h of the group, position j of the cache:
//
//     s_hj = (q_h * scale) . k_j  +  r_h . B[w_j]          w_j = bias_row0 + j
//     out_h = sum_j exp(s_hj) v_j / (exp(sink_h) + sum_j exp(s_hj))
//
// - THE BIAS is one more accumulation into the score tile: R . B_t^T, after the head
//   dimension's. R is the packed relative query (row h = r_h in columns 0..15, 1.0 in column
//   16, zero elsewhere); B_t is the bias table's 32 rows for position tile t, each row
//   [16 relative weights, the mask column, 15 zeros]. The mask column carries 0 or -1e30, so a
//   sliding window is a table property, not a kernel branch. The table is ROW-MAJOR, 128 B a
//   row (that row's hi, then its lo: §5), in the constants operand after its kIkConstTiles
//   standard tiles; the reader stages block_tiles * 32 rows with ONE read and scatters them into
//   face layout (two face rows a half row). The host makes `bias_row0 + j` the row of position j's distance, so one table serves
//   every position of a visit.
// - THE SINK is the softmax's first block: the running max starts at sink_h, the running sum
//   at 1 and the output at 0, so every block takes the merge path. That is the CPU's
//   `max(0, s - sink)` / `+ exp(0 - max)` rewritten unshifted (they are the same softmax).
// - Q heads are q_first .. q_first + q_rows - 1 (q_rows <= 32): the reader finds each one's
//   relative query and sink in the AUX operand by that index.
// - EVERY INPUT IS HI / LO (§5): two bf16 values whose sum carries the fp32 value to 2^-17.
//
// ===========================================================================
// 2. THE AUX OPERAND (on Q's DRAM coordinate)
// ===========================================================================
// Logical tile 0: the sinks, logical row 0, column h = head h (h < 32). Logical tiles 1..: the
// relative queries, logical row 0, head h's 16 values at columns 16h .. 16h + 15 of the flat row,
// i.e. logical tile 1 + h / 2, face column half h % 2: one 32-byte face row each. Logical tile i
// is the PAIR of tiles 2i (hi) and 2i + 1 (lo) (§5).
//
// ===========================================================================
// 3. THE WORDS
// ===========================================================================
#ifndef FOUNDRY_RESIDENT_IKATTN_PROTOCOL_H
#define FOUNDRY_RESIDENT_IKATTN_PROTOCOL_H

#include "resident_attention_protocol.h"

/** byte 0 q_rows (1..32), byte 1 query_row (position % 32), byte 2 q_first (the group's first
 *  Q head), byte 3 flags (kIkFlagGate; no other bit defined, must be 0). */
enum { kIkHeads = 0 };
/** Flag: the output gate fused. out = sigmoid(gate) x attention in fp32 before the one rounding;
 *  the gate's strip (Q's layout: head h's dims at flat columns h * head_dim ..) is at the
 *  extension block's kIkxGateCoord / kIkxGateBase (§4's block, written in either mode), and the
 *  reader packs the group's gate tiles as Q's (row query_row), into CB_Q after Q's. CB_Q cycles
 *  2 * dim_tiles pages a descriptor, gated or not (an ungated one pushes an empty half). */
enum { kIkFlagGate = 1 };
/** byte 0 dim_tiles, byte 1 block_tiles. */
enum { kIkTiles = 1 };
enum { kIkKvPositions = 2 };
enum { kIkCapacityTiles = 3 };
/** The bias table's row for cache position 0 of this descriptor (table rows of kIkBiasRowBytes). */
enum { kIkBiasRow0 = 4 };
/** Byte address of the AUX operand (§2), on Q's coordinate. */
enum { kIkAuxBase = 5 };
enum { kIkQCoord = 6 };
enum { kIkQBase = 7 };
enum { kIkKCoord = 8 };
enum { kIkKBase = 9 };
enum { kIkVCoord = 10 };
enum { kIkVBase = 11 };
/** The constants operand: resident_attention_protocol.h's kAttnConstTiles tiles, then the bias
 *  table. */
enum { kIkConstCoord = 12 };
enum { kIkConstBase = 13 };
enum { kIkOutCoord = 14 };
enum { kIkOutBase = 15 };
enum { kIkWords = 16 };

/** Standard constant tiles before the bias table (scaler, scale, the 32 tail masks, the 32
 *  causal tiles: the plain op's builder, unchanged). */
enum { kIkConstTiles = kAttnConstTiles };
/** Bytes of one bias-table row: its hi half (32 bf16: 16 weights, the mask column, zeros), then its lo half (the
 *  16 weights' lo, zeros). */
enum { kIkBiasRowBytes = 128 };
enum { kIkBiasHalfBytes = 64 };
/** Relative weights a head carries, and the column of the mask weight. */
enum { kIkRelDim = 16 };
enum { kIkMaskColumn = 16 };
/** The seed CB's pages: the sinks as the first running max (column 0), a ONES tile (the first sum,
 *  the row sum's "values" and the broadcast multiplier), a zero tile. Held for the whole descriptor. */
enum { kIkSeedMax = 0 };
enum { kIkSeedOnes = 1 };
enum { kIkSeedZero = 2 };
/** Row h = sink_h - bf16(sink_h) (the sink's lo) in every column: the first sum is exp of it (§5). */
enum { kIkSeedLo = 3 };
enum { kIkSeedPages = 4 };

// ===========================================================================
// 4. PRE MODE (the `ikattn_pre` program, -DIKATTN_PRE): the group's pre-ops in the reader
// ===========================================================================
// Q base (word 7) is then the visit's RAW strip: the projections as the matmuls wrote them (row 0), q at tile 0
// and the others at the extension's tile offsets. The reader computes, in IEEE fp32 in the CPU reference's order
// (ft_tt_inkling_preop.h): K = conv(k, hist) [+ dynamic taps] then the L2 clip, V = conv(v, hist) then the RMS norm,
// q and r clipped with their per-channel scales [* tau on a global layer], writes this position's K and V rows
// (bf16, nearest even) into the cache and its k, v inputs into the history ring, then packs Q, R and the sinks
// from its own values. The aux operand (word 5) is unused. The PRE constants live in the constants operand at
// byte offset kIkxPreOff: kIkPreHeaderBytes of header (fp32 qk_clip, fp32 rel_clip, fp32 eps, u32 conv), then
// k_conv [kd][conv], v_conv [kd][conv], q_clip [qd], rel_clip [n_head * 16], all fp32. Header word 4 is the fp32
// score scale (1 / sqrt(head_dim)), folded into q in fp32 before q is split (§5).
// The 16 extension words follow the descriptor's own 16 (the next parameter slot):
enum { kIkxK = 0, kIkxV = 1, kIkxR = 2, kIkxSink = 3, kIkxTk = 4, kIkxTv = 5 }; /* raw-strip tile offsets */
enum { kIkxGroup = 6 };      /* the KV head */
enum { kIkxHistCoord = 7, kIkxHistBase = 8 }; /* this slot's ring for this group: k rows 0-2, then v rows 0-2 (fp32) */
enum { kIkxPreOff = 9 };     /* bytes from the constants base */
enum { kIkxKd = 10, kIkxQd = 11 };
enum { kIkxTau = 12 };       /* fp32 bits */
enum { kIkxPos = 13 };       /* the absolute position */
enum { kIkxFlags = 14 };     /* bit 0: a global layer (dynamic taps, tau); bits 16-31 the gate's coordinate (x | y << 8) */
enum { kIkxGateBase = 15 };  /* the gate strip's tile 0 (kIkFlagGate) */
enum { kIkxWords = 16 };
enum { kIkPreHeaderBytes = 64 };
enum { kIkFlagGlobal = 1 };
enum { kIkConv = 4 };        /* the short conv's length (3 past inputs + this one) */

// ===========================================================================
// 5. HI / LO (2026-12-23)
// ===========================================================================
// Every attention input reaches the compute as hi = bf16_rne(x) and lo = bf16_rne(x - hi):
// - K / V: a cache position tile holds 2 * dim_tiles tiles, its dim tiles' hi then their lo
//   (ft_tt_op_memory.h's layout at twice the head dim); a block is 2 * block_tiles * dim_tiles tiles.
// - Q: the compute takes Qs = q x scale (the scale folded in fp32), CB_Q pages 0 .. dim_tiles - 1
//   its hi and dim_tiles .. 2 dim_tiles - 1 its lo, the gate (or an empty push) after: CB_Q cycles
//   3 * dim_tiles pages a descriptor. In the plain program the host folds the scale: the Q strip
//   holds 2 * dim_tiles tiles a head (hi, then lo) and the Q base is the group's first head's.
//   In PRE mode the reader folds the header's scale.
// - R and the bias: CB_R holds R's hi then lo (lo's mask column 0); a bias block is block_tiles
//   hi tiles then block_tiles lo tiles (each table row's two halves).
// - The sink: the first max is its hi, and the first sum is exp(lo) (kIkSeedLo), exact.
// The compute then forms S = qh.kh + qh.kl + ql.kh + rh.bh + rh.bl + rl.bh in fp32 Dst and packs it
// hi / lo; m = max(sink hi, rowmax S hi) (bf16, exact); P = exp((S hi - m) + S lo) packed hi / lo;
// P . V = ph.vh + ph.vl + pl.vh and the sum ph.1 + pl.1, onto the fp32 carry. The lo x lo products
// (about 2^-18) are the only terms dropped.

typedef struct fik_shape {
    fta_shape base; /**< in the plain op's terms: flags 0, positions 1 */
    uint32_t q_first;
    uint32_t bias_row0;
    bool gated;     /**< kIkFlagGate */
} fik_shape;

/** The gate's NoC x / y from the extension's flags word. */
FTQ_INLINE uint32_t fik_gate_x(uint32_t flags_word)
{
    return (flags_word >> 16) & 0xFFu;
}

FTQ_INLINE uint32_t fik_gate_y(uint32_t flags_word)
{
    return (flags_word >> 24) & 0xFFu;
}

FTQ_INLINE fik_shape fik_decode(volatile FTQ_L1_PTR uint32_t *parameters)
{
    const uint32_t heads = parameters[kIkHeads];
    const uint32_t tiles = parameters[kIkTiles];
    fik_shape shape;

    shape.base.q_rows = fta_byte(heads, 0);
    shape.base.query_row = fta_byte(heads, 1);
    shape.q_first = fta_byte(heads, 2);
    shape.base.flags = fta_byte(heads, 3) & ~(uint32_t)kIkFlagGate;
    shape.gated = (fta_byte(heads, 3) & (uint32_t)kIkFlagGate) != 0u;
    shape.base.positions = 1u;
    shape.base.dim_tiles = fta_byte(tiles, 0);
    shape.base.block_tiles = fta_byte(tiles, 1);
    shape.base.kv_positions = parameters[kIkKvPositions];
    shape.base.capacity_tiles = parameters[kIkCapacityTiles];
    shape.base.live_tiles = (shape.base.kv_positions + kAttnTileRows - 1u) / kAttnTileRows;
    shape.base.tail = shape.base.kv_positions % kAttnTileRows;
    shape.base.padded_tiles = shape.base.block_tiles == 0u
                                  ? 0u
                                  : fta_round_up(shape.base.live_tiles, 2u * shape.base.block_tiles);
    shape.base.blocks =
        shape.base.block_tiles == 0u ? 0u : shape.base.padded_tiles / shape.base.block_tiles;
    shape.bias_row0 = parameters[kIkBiasRow0];
    return shape;
}

/** The plain decode descriptor's validity (no flags but kIkFlagGate), plus the group's heads
 *  inside the aux operand's one sink tile. */
FTQ_INLINE bool fik_shape_is_valid(const fik_shape *shape)
{
    return shape->base.flags == 0u && shape->q_first + shape->base.q_rows <= kAttnTileRows &&
           fta_shape_is_valid(&shape->base);
}

/** Byte offset, in the aux operand, of head h's relative query: the face row of logical row 0,
 *  column half h % 2, of tile 1 + h / 2. */
FTQ_INLINE uint32_t fik_rel_offset(uint32_t head, uint32_t tile_bytes)
{
    return (1u + head / 2u) * tile_bytes + fta_chunk_offset(0u, head % 2u, tile_bytes);
}

/** Byte offset, inside a tile, of element (row, col): face (row/16, col/16), row-major in the
 *  face. */
FTQ_INLINE uint32_t fik_element_offset(uint32_t row, uint32_t col, uint32_t tile_bytes)
{
    return fta_chunk_offset(row, col / kAttnFaceRows, tile_bytes) +
           (col % kAttnFaceRows) * (tile_bytes / 1024u);
}

#endif // FOUNDRY_RESIDENT_IKATTN_PROTOCOL_H
