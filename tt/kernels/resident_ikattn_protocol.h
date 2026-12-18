// SPDX-License-Identifier: AGPL-3.0-or-later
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
//   sliding window is a table property, not a kernel branch. The table is ROW-MAJOR, 64 B a
//   row, in the constants operand after its kIkConstTiles standard tiles; the reader stages
//   block_tiles * 32 rows with ONE read and scatters them into face layout (two face rows a
//   row). The host makes `bias_row0 + j` the row of position j's distance, so one table serves
//   every position of a visit.
// - THE SINK is the softmax's first block: the running max starts at sink_h, the running sum
//   at 1 and the output at 0, so every block takes the merge path. That is the CPU's
//   `max(0, s - sink)` / `+ exp(0 - max)` rewritten unshifted (they are the same softmax).
// - Q heads are q_first .. q_first + q_rows - 1 (q_rows <= 32): the reader finds each one's
//   relative query and sink in the AUX operand by that index.
//
// ===========================================================================
// 2. THE AUX OPERAND (on Q's DRAM coordinate)
// ===========================================================================
// Tile 0: the sinks, logical row 0, column h = head h (h < 32). Tiles 1..: the relative
// queries, logical row 0, head h's 16 values at columns 16h .. 16h + 15 of the flat row, i.e.
// tile 1 + h / 2, face column half h % 2: one 32-byte face row each.
//
// ===========================================================================
// 3. THE WORDS
// ===========================================================================
#ifndef FOUNDRY_RESIDENT_IKATTN_PROTOCOL_H
#define FOUNDRY_RESIDENT_IKATTN_PROTOCOL_H

#include "resident_attention_protocol.h"

/** byte 0 q_rows (1..32), byte 1 query_row (position % 32), byte 2 q_first (the group's first
 *  Q head), byte 3 flags (none defined; must be 0). */
enum { kIkHeads = 0 };
/** byte 0 dim_tiles, byte 1 block_tiles. */
enum { kIkTiles = 1 };
enum { kIkKvPositions = 2 };
enum { kIkCapacityTiles = 3 };
/** The bias table's row for cache position 0 of this descriptor (table rows of 64 B). */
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
/** Bytes of one bias-table row: 32 bf16 (16 weights, the mask column, zeros). */
enum { kIkBiasRowBytes = 64 };
/** Relative weights a head carries, and the column of the mask weight. */
enum { kIkRelDim = 16 };
enum { kIkMaskColumn = 16 };
/** The seed CB's pages: the sink as the first running max, 1 as the first sum, a zero tile. */
enum { kIkSeedMax = 0 };
enum { kIkSeedSum = 1 };
enum { kIkSeedZero = 2 };
enum { kIkSeedPages = 3 };

typedef struct fik_shape {
    fta_shape base; /**< in the plain op's terms: flags 0, positions 1 */
    uint32_t q_first;
    uint32_t bias_row0;
} fik_shape;

FTQ_INLINE fik_shape fik_decode(volatile FTQ_L1_PTR uint32_t *parameters)
{
    const uint32_t heads = parameters[kIkHeads];
    const uint32_t tiles = parameters[kIkTiles];
    fik_shape shape;

    shape.base.q_rows = fta_byte(heads, 0);
    shape.base.query_row = fta_byte(heads, 1);
    shape.q_first = fta_byte(heads, 2);
    shape.base.flags = fta_byte(heads, 3);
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

/** The plain decode descriptor's validity (no flags), plus the group's heads inside the aux
 *  operand's one sink tile. */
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
