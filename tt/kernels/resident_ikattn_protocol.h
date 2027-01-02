// SPDX-License-Identifier: AGPL-3.0-or-later
/**
 * @file resident_ikattn_protocol.h
 * @brief The device half of ft_tt_op_ikattn.h: the biased, sinked flash-decode attention's words.
 * @status New 2026-12-18 (Inkling p150 attention on the card); 2026-12-23 every input at hi / lo; 2026-12-24 three pieces and spread
 *   sums (§5).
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
// - EVERY INPUT IS THREE BF16 PIECES (§5), whose sum is the fp32 value, and every dot product is spread.
//
// ===========================================================================
// 2. THE AUX OPERAND (on Q's DRAM coordinate)
// ===========================================================================
// Logical tile 0: the sinks, logical row 0, column h = head h (h < 32). Logical tiles 1..: the
// relative queries, logical row 0, head h's 16 values at columns 16h .. 16h + 15 of the flat row,
// i.e. logical tile 1 + h / 2, face column half h % 2: one 32-byte face row each. Logical tile i
// is the triple of tiles 3i + p, piece p (§5).
//
// ===========================================================================
// 3. THE WORDS
// ===========================================================================
#ifndef FOUNDRY_RESIDENT_IKATTN_PROTOCOL_H
#define FOUNDRY_RESIDENT_IKATTN_PROTOCOL_H

#include "resident_attention_protocol.h"

/** byte 0 q_rows (1..32), byte 1 query_row (position % 32), byte 2 q_first (the group's first
 *  Q head), byte 3 flags (kIkFlag*; any other bit is refused). */
enum { kIkHeads = 0 };
/** Flag: the output gate fused. out = sigmoid(gate) x attention in fp32 before the one rounding;
 *  the gate's strip (Q's layout: head h's dims at flat columns h * head_dim ..) is at the
 *  extension block's kIkxGateCoord / kIkxGateBase (§4's block, written in either mode), and the
 *  reader packs the group's gate tiles as the plain Q pack (row h), into CB_Q after the Q pieces. CB_Q
 *  cycles fik_q_pages pages a descriptor, gated or not (an ungated one pushes an empty gate). */
enum { kIkFlagGate = 1 };
/** Flag: only the blocks that hold a live position tile run, blocks = ceil(live_tiles / block_tiles): the padded
 *  window's trailing all-dead blocks are neither read nor computed. Exact: such a block's scores sit at the dead mask,
 *  so it leaves the running max, the sum and the output as they were (exp gives 0, the rescale exp(0) = 1); measured
 *  byte-identical (build 28). CB_K / CB_V / CB_B hold whole blocks, so an odd block count keeps every ring aligned. */
enum { kIkFlagLive = 2 };
/** Flag (PRE): the pre-ops' input reads issued together under one barrier, and the constants' three likewise. */
enum { kIkFlagBatch = 4 };
/** Flag (PRE): CB_Q's and CB_R's zeros and CB_SEED's constant pages written by the residency's first such descriptor
 *  only. Each of the three cycles exactly one descriptor's pages, so a descriptor's pages are the same L1 every time,
 *  and every later descriptor writes the same positions (Q's and R's pieces, R's mask column, the sinks) with its own
 *  values; nothing else writes them. */
enum { kIkFlagOnce = 8 };
/** Flag (PRE): the group's pre-ops split by role (§4c): the second extension block (the parameter slot after the
 *  extension) names this member's role, the run's ticket and its group's K, V and Q members. */
enum { kIkFlagRoles = 16 };
/** Test-only reds, in byte 2 of word kIkTiles (zero otherwise): kIkRedLive reads the window one block late (the live
 *  block's place taken by the next, all-dead one, when the padded window has one past the live blocks); kIkRedOnce
 *  writes the sinks once with the constants (a per-descriptor value taken for a constant); kIkRedRoles (§4c): the K
 *  member does not write its K row into the cache (every member reads the stale row). */
enum { kIkRedLive = 1, kIkRedOnce = 2, kIkRedRoles = 4 };
enum { kIkFlagsKnown = 31, kIkRedsKnown = 7 };
/** byte 0 dim_tiles, byte 1 block_tiles, byte 2 the test-only reds (kIkRed*). */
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
/** Bytes of one bias-table row: three pieces (§5) of 32 bf16 each (16 weights, the mask column in piece 0, zeros). */
enum { kIkBiasRowBytes = 192 };
enum { kIkBiasPieceBytes = 64 };
/** Relative weights a head carries, and the column of the mask weight. */
enum { kIkRelDim = 16 };
enum { kIkMaskColumn = 16 };
/* The seed CB's pages: fik_seed_pages and its index functions (§5). Held for the whole descriptor. */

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
// 4b. THE PRE SPLIT (2026-12-31): the V path (conv, RMS norm, its ring input, its cache row) runs on the WRITER (NCRISC)
// beside the reader's K, Q and R, on the inputs the reader staged. Two sync words, the last kIkPreSyncBytes of
// CB_BSTAGE, zeroed by the host before the residency boots (ft_tt_op_ikattn_pre_sync_address): [0] the reader's staged
// sequence (its cursor + 1 once the descriptor's inputs are in L1; | kIkPreSyncAbort when the descriptor aborted
// first: no V work), [1] the writer's V-done sequence (its writes acked). The reader waits for [1] before its
// descriptor goes on (CB_QSTAGE is reused by the gate's read), so the two stay in lockstep. CB_BSTAGE is one page
// longer than the bias staging (3 block_tiles pages), so the sync words and §4c's poll scratch (the 16 bytes below
// them) sit in a page nothing else writes.
enum { kIkPreSyncBytes = 16 };
#define kIkPreSyncAbort 0x80000000u
// 4c. THE ROLES (kIkFlagRoles, build 28): a group's three members split its pre-ops so the K and V rows are computed
// once a group, not once a member. The K member's reader runs K (its ring's k rows, this position's K row) and its
// writer the member's own Q / R (fik_pre_q); the V member's writer runs V (as §4b, its ring's v rows) and its reader
// its Q / R; the Q member's reader its Q / R and its writer nothing. Sync words 2 and 3 (after §4b's two, zeroed by
// the host before the boot like them): [2] the K row's ticket, posted by the K member's reader in its own L1 once
// its row is acked, [3] the V row's, posted likewise by the V member's writer. A reader that needs a row polls the
// writer's sync words by NoC reads (as a precondition gate polls a producer), so no member writes another's L1 and
// no member reads a block before both rows are in the cache. The ticket is the host's, nonzero and rising a
// residency, the same for the group's three descriptors; a posted ticket stays until the next. Every member is armed
// with the same residency shape, so the sync words sit at the same L1 address on each.
// The second extension block:
enum { kIkyRole = 0, kIkyTicket = 1, kIkyKCoord = 2, kIkyVCoord = 3, kIkyQCoord = 4, kIkyWords = 16 };
enum { kIkRoleAll = 0, kIkRoleK = 1, kIkRoleV = 2, kIkRoleQ = 3 };

// ===========================================================================
// 5. THREE PIECES, SPREAD SUMS (2026-12-24, Inkling p150 build 17)
// ===========================================================================
// Every attention input reaches the compute as three bf16 pieces h = bf16(x), m = bf16(x - h), l = bf16(x - h - m)
// (h + m + l == x for a normal fp32 x), and every value the compute carries between steps (S, P, c, l, O) leaves Dst
// the same way, so the state is fp32 throughout. MVMUL's 16-term inner sums keep about 11 bits below their largest
// product (foundry tests/ft_tt_fpu_mm_probe.h, measured 2026-12-24), while one nonzero product a 16-term sum is exact and
// Dst accumulates such sums at fp32; so every dot product is SPREAD: term i of a 16-term sum goes to output row residue
// i % 16 and the 16 residues are reduced on the SFPU in fp32.
// - Spread tiles: head h of the group lives in tile h / 2 (kIkHeadsPerTile), rows 16 (h % 2) + k (k < 16, the
//   residue); a group of q_rows heads has fik_spread_tiles(q_rows) of them (T).
// - Q: CB_Q page (t * dim_tiles + dt) * 3 + p is piece p of spread Q tile t, dim tile dt: row 16 (h % 2) + k holds
//   head h's piece at the columns c == k (mod 16) (c = k and k + 16), zeros elsewhere; then the gate's dim_tiles pages
//   (rows h, the plain pack). CB_Q cycles fik_q_pages pages a descriptor. Qs = q x scale is folded in fp32 first.
// - K / V: a cache position tile is 3 * dim_tiles tiles, piece p's dim tile dt at p * dim_tiles + dt
//   (ft_tt_op_memory.h's layout at three times the head dim); a block is 3 * block_tiles * dim_tiles tiles.
// - R: CB_R page t * 3 + p, spread as Q (the 16 relative values and the mask column 16: 1.0 in piece 0).
// - The bias table: kIkBiasRowBytes = 192 a row, piece p's 32 bf16 (16 weights, the mask column in piece 0, zeros) at
//   64 p; a bias block is CB_B pages p * block_tiles + t.
// - The seed CB (fik_seed_pages): [0, T) the first running max of each spread tile (column 0 of every row of head h
//   = sink_h's piece 0); ONES; ZERO; the residue mask (1.0 where column % 16 == row % 16); the residue-0 rows (1.0
//   in every column of rows 0 and 16); [T + 4, 3T + 4) two pages a tile, the sink's pieces 1 and 2 at row 16 (h % 2) in
//   every column (the first sum is exp of their sum there, exact); [3T + 4, 4T + 4) the output selectors (tile t: 1.0
//   at (h, 16 (h % 2)) for each head h of tile t).
// The compute then forms, per spread tile and position tile, S = sum over dim tiles and the six piece pairs (hh, hm,
// mh, hl, mm, lh) of Q_t . K^T, then R_t . B^T, in Dst; reduces the 16 residues in place (every row of the head ends
// with the head's score); adds the tail / dead mask; packs S as three pieces. m = max(previous, rowmax S h) (bf16,
// exact); P = exp(((S h - m) + S m) + S l) x the residue mask (so P is spread for P . V), three pieces; c = exp(m_old -
// m_new) three pieces; acc_o = acc_o x c + sum over positions and the six pairs of P_t . V_o (o = dim_tiles: V = ONES,
// three pairs, the sum), carried as three pieces a residue. At the end each residue set is reduced, O / l split, the
// selectors move head h's row to row h (one nonzero product a sum, each piece on its own), and out = bf16_rne(y
// [x sigmoid(gate)]).
enum { kIkPieces = 3 };
enum { kIkHeadsPerTile = 2 };
enum { kIkResidues = 16 };

/** Spread tiles a group of `q_rows` heads needs. */
FTQ_INLINE uint32_t fik_spread_tiles(uint32_t q_rows)
{
    return (q_rows + kIkHeadsPerTile - 1u) / kIkHeadsPerTile;
}

/** CB_Q pages a descriptor: the three pieces of each spread tile and dim tile, then the gate's dim tiles. */
FTQ_INLINE uint32_t fik_q_pages(uint32_t q_rows, uint32_t dim_tiles)
{
    return kIkPieces * fik_spread_tiles(q_rows) * dim_tiles + dim_tiles;
}

/** Seed CB pages (§5): T maxima, ONES, ZERO, the residue mask, the residue-0 rows, 2T sink pieces, T selectors. */
FTQ_INLINE uint32_t fik_seed_pages(uint32_t q_rows)
{
    return 4u * fik_spread_tiles(q_rows) + 4u;
}

/** Seed page indices (§5). */
FTQ_INLINE uint32_t fik_seed_ones(uint32_t spread) { return spread; }
FTQ_INLINE uint32_t fik_seed_zero(uint32_t spread) { return spread + 1u; }
FTQ_INLINE uint32_t fik_seed_residue(uint32_t spread) { return spread + 2u; }
FTQ_INLINE uint32_t fik_seed_row0(uint32_t spread) { return spread + 3u; }
/** Piece 1 + q (q < 2) of the sinks of spread tile t. */
FTQ_INLINE uint32_t fik_seed_sink(uint32_t spread, uint32_t t, uint32_t q) { return spread + 4u + 2u * t + q; }
FTQ_INLINE uint32_t fik_seed_select(uint32_t spread, uint32_t t) { return 3u * spread + 4u + t; }

/** A head's spread tile and its first row. */
FTQ_INLINE uint32_t fik_head_tile(uint32_t h) { return h / kIkHeadsPerTile; }
FTQ_INLINE uint32_t fik_head_row(uint32_t h) { return kIkResidues * (h % kIkHeadsPerTile); }

typedef struct fik_shape {
    fta_shape base; /**< in the plain op's terms: flags 0, positions 1 */
    uint32_t q_first;
    uint32_t bias_row0;
    bool gated;     /**< kIkFlagGate */
    bool live;      /**< kIkFlagLive: base.blocks counts the live blocks only */
    bool batch;     /**< kIkFlagBatch */
    bool once;      /**< kIkFlagOnce */
    uint32_t reds;  /**< kIkRed* (test only) */
    bool roles;     /**< kIkFlagRoles (§4c) */
    bool red_once, red_roles;
    uint32_t block0; /**< the window's first block read (0; 1 under kIkRedLive) */
} fik_shape;

/** This member's role (§4c) from the second extension block; kIkRoleAll without kIkFlagRoles. */
FTQ_INLINE uint32_t fik_pre_role(const fik_shape *shape, volatile FTQ_L1_PTR uint32_t *parameters)
{
    return shape->roles ? parameters[2u * kIkWords + kIkyRole] : (uint32_t)kIkRoleAll;
}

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
    shape.base.flags = fta_byte(heads, 3) & ~(uint32_t)kIkFlagsKnown;
    shape.gated = (fta_byte(heads, 3) & (uint32_t)kIkFlagGate) != 0u;
    shape.live = (fta_byte(heads, 3) & (uint32_t)kIkFlagLive) != 0u;
    shape.batch = (fta_byte(heads, 3) & (uint32_t)kIkFlagBatch) != 0u;
    shape.once = (fta_byte(heads, 3) & (uint32_t)kIkFlagOnce) != 0u;
    shape.reds = fta_byte(tiles, 2);
    shape.red_once = (shape.reds & (uint32_t)kIkRedOnce) != 0u;
    shape.roles = (fta_byte(heads, 3) & (uint32_t)kIkFlagRoles) != 0u;
    shape.red_roles = (shape.reds & (uint32_t)kIkRedRoles) != 0u;
    shape.block0 = 0u;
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
    if (shape.live && shape.base.block_tiles != 0u) {
        const uint32_t window = shape.base.blocks;

        shape.base.blocks = (shape.base.live_tiles + shape.base.block_tiles - 1u) / shape.base.block_tiles;
        if ((shape.reds & (uint32_t)kIkRedLive) != 0u && shape.base.blocks < window) /* RED: one block late */
            shape.block0 = 1u;
    }
    shape.bias_row0 = parameters[kIkBiasRow0];
    return shape;
}

/** The plain decode descriptor's validity (no flags but kIkFlagsKnown), plus the group's heads
 *  inside the aux operand's one sink tile. */
FTQ_INLINE bool fik_shape_is_valid(const fik_shape *shape)
{
    return shape->base.flags == 0u && (shape->reds & ~(uint32_t)kIkRedsKnown) == 0u &&
           shape->q_first + shape->base.q_rows <= kAttnTileRows &&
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
