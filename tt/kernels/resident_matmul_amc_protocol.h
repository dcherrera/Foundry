/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file resident_matmul_amc_protocol.h
 * @brief The PIPELINED A-MULTICAST descriptor of the prefill grid (program `rtriad_grid_amc`,
 *   built with -DFT_RTRIAD_GRID_AMC=1): the cooperate-word values and the wrap-safe counter
 *   compare both sides use.
 *
 *   Included by BOTH sides verbatim (the reader and the host that writes the word), like
 *   resident_matmul_multicast_protocol.h, whose roles, runtime-arg tail and rendezvous words
 *   this mode reuses unchanged. Only the AMC build and its host include it, so every shipped
 *   image preprocesses to the tokens it had before this file existed.
 *
 * WHAT IS DIFFERENT FROM THE DECODE COOPERATIVE PATH. That path is unpipelined, refuses
 *   NB > 1 and MB > 1, and is all-or-nothing for a residency. A prefill grid core sweeps the
 *   WHOLE activation (Mt x Kt) for every column piece it computes, so 48 cores read the same
 *   A from DRAM 48 times a projection (down: 6.8 GB a call, read-bound). Here one leader per
 *   group reads A and multicasts each block; receivers read only their own B. Differences:
 *    - PIPELINED: the read of block b+1 is in flight while block b is multicast and pushed,
 *      on the same two-chunk rings and transaction ids as the solo pipelined reader;
 *    - NB > 1 is legal (the block counts must agree across the group: the host checks);
 *    - PER DESCRIPTOR, not per residency: a leader or receiver also runs SOLO descriptors
 *      (row-split and unsplit pieces, whose A differs per core). That is safe because every
 *      AMC descriptor must START with CB_IN0's write pointer at the ring base on every
 *      member, checked by each member before it takes part (kErrCoopWritePointer); the host
 *      tracks each core's ring position and only issues AMC where it holds;
 *    - CUMULATIVE COUNTERS: the ready words and the arrival word only grow inside a residency
 *      (the host zeroes them at every arm), so a receiver may announce block b+1 before it has
 *      seen block b arrive, and an arrival of b+1 also satisfies a wait for b;
 *    - ONE READY WORD PER RECEIVER on the leader (FT_TT_RESIDENT_AMC_READY_STRIDE apart from
 *      the cooperative ready address): a single shared count is a SUM, and with announcements
 *      running ahead one receiver's early count would cover another's still-busy chunk.
 *
 * EXACTNESS. The compute thread sees the same bytes at the same CB positions in the same
 *   order as from the solo pipelined reader: same block order (mt, nt, kt), same chunk sizes,
 *   same pushes. Only the source of A's bytes changes. tests/test_grid_amc.c runs this
 *   protocol's own code (resident_matmul_amc.h) on simulated cores and checks every chunk.
 *
 * @status Wire contract for resident_matmul_amc.h.
 * @issues None
 * @todo None
 */
#ifndef RESIDENT_MATMUL_AMC_PROTOCOL_H
#define RESIDENT_MATMUL_AMC_PROTOCOL_H

#include <stdint.h>

/** The leader reads A and multicasts it, pipelined (word kMatmulCooperative). Values 0..2
 *  are resident_matmul_multicast_protocol.h's and keep their meaning. */
#define FT_TT_RESIDENT_AMC_DESCRIPTOR_PIPELINED 3u
/** RED PROOF: as PIPELINED, but the leader SKIPS the payload and still announces every
 *  arrival, so receivers compute from whatever their A chunk held. Must DIFFER by bytes. */
#define FT_TT_RESIDENT_AMC_DESCRIPTOR_RED_SKIP_PAYLOAD 4u

/** Is `word` one of the two AMC values? */
static inline int ftamc_descriptor_is_amc(uint32_t word)
{
    return word == FT_TT_RESIDENT_AMC_DESCRIPTOR_PIPELINED ||
           word == FT_TT_RESIDENT_AMC_DESCRIPTOR_RED_SKIP_PAYLOAD;
}

/** Has the cumulative counter `value` reached `target`? Wrap-safe: the difference is read
 *  as signed, so it holds across 2^32 as long as the two are within 2^31 of each other (a
 *  28k prefill moves the busiest counter ~7.5e7). */
static inline int ftamc_counter_reached(uint32_t value, uint32_t target)
{
    return (int32_t)(value - target) >= 0;
}

/**
 * The tag a leader multicasts at the start of an AMC descriptor and every receiver waits for
 * (resident_matmul_amc.h, ftamc_agree_descriptor): the AMC descriptor number in this residency
 * (1-based, low 8 bits), its column blocks (low 4 bits) and its block total (low 20 bits). The
 * total fixes Mt for a given Kt and column-block count, so two cores that would sweep A
 * differently disagree here. Never 0 for a first descriptor (the host's zeroed word).
 */
static inline uint32_t ftamc_descriptor_tag(uint32_t descriptor, uint32_t column_blocks,
                                            uint32_t total)
{
    return ((descriptor & 0xFFu) << 24) | ((column_blocks & 0xFu) << 20) | (total & 0xFFFFFu);
}

/* Word-13 flags (resident_queue_protocol.h kMatmul*, equality checked where both are seen). */
#define FTAMC_FLAG_ROW0 (1u << 10)
#define FTAMC_FLAG_PROBE_NO_READ (1u << 12)
#define FTAMC_FLAG_A_REUSE (1u << 18)
#define FTAMC_FLAG_A_REUSE_RED (1u << 19)

/**
 * Does word 13 refuse an AMC descriptor? Row-0, the no-read probe and the A-reuse RED change
 * what the reader reads, so they are refused. BYTES A-REUSE rides on every pipelined
 * descriptor the host builds (grid ones too) and the solo reader acts on it only when CB_IN0's
 * ring is exactly Kt pages; so it is refused only then, and otherwise ignored exactly as the
 * solo reader ignores it. Measured: refusing the bit outright refused every grid descriptor.
 */
static inline int ftamc_flags_refused(uint32_t flags, uint32_t in0_ring_pages,
                                      uint32_t tile_inner)
{
    return (flags & (FTAMC_FLAG_ROW0 | FTAMC_FLAG_PROBE_NO_READ | FTAMC_FLAG_A_REUSE_RED)) != 0u ||
           ((flags & FTAMC_FLAG_A_REUSE) != 0u && in0_ring_pages == tile_inner);
}

/** Bytes between two receivers' ready words on the leader (one L1 line each). */
#define FT_TT_RESIDENT_AMC_READY_STRIDE 16u
/** Most receivers one leader serves: four packets of four. */
#define FT_TT_RESIDENT_AMC_MAX_RECEIVERS 16u

/* ---- Runtime args the AMC reader reads beyond the cooperative tail (DM0 only) ---- */
/** On every member: where the descriptor tag lands. */
enum { kArgAmcTagWord = 23 };
/** On the leader: the word the tag is multicast from. */
enum { kArgAmcTagStaging = 24 };
/** On a receiver: its index among the leader's receivers (its ready word). */
enum { kArgAmcReceiverIndex = 25 };
enum { kArgAmcCount = 26 };

#endif /* RESIDENT_MATMUL_AMC_PROTOCOL_H */
