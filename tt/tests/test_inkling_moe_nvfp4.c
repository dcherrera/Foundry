/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_inkling_moe_nvfp4.c
 * @brief Inkling-2-Mini on p150, plan 1.1 (gate G2, spec §10 / §15) on the card: the resident matmul triad
 *   reading a ROUTED NVFP4 EXPERT (`rtriad_nvfp4`: NVFP4_IN stack in DRAM, expert chosen on the card from the
 *   routing slot, decoded on the core by route R1, multiplied with the SrcA transpose).
 *
 * THE GATE IS BYTE IDENTITY. The decode is exact (plan 0.3, G1) and the transposed matmul equals the plain
 * one over host-transposed tiles (plan 0.2), so the NVFP4 arm must write the SAME BYTES as the stock bf16
 * `rtriad` (HiFi4, fp32 Dst) reading host-expanded, host-transposed bf16 tiles of the chosen experts at
 * host-computed addresses. The reference arm is also checked against a host fp64 product (a sanity bar, not
 * the gate), so a reference that computes the wrong thing cannot pass by agreeing with a wrong kernel.
 *
 * One core (FT_TT_TENSIX_INDEX, default 75). Shapes are Inkling's (spec §2): gate/up Kt = 72 (2304 in), a
 * member's slice of Nt = 16 columns at column offset 24 of the 72; the routed down Kt = 36 (1152 in) per
 * expert. Stacks of 8 random NVFP4 experts (every e2m1 code, S uniform over the normal e4m3 range
 * 0x08..0x7e; T is the epilogue's, plan 1.2, not here). Stages:
 *   rounds   8 descriptors (one a slot rank, each to its own output block), 3 rounds of fresh experts,
 *            activations and routing (one repeats an expert), output poisoned before every arm
 *   nb2      round 0 again at column block NB = 2 (the SrcA tile stride over decoded pages)
 *   reds     idx_shift, stride_off, nvfp4_lut_bit (rtriad_nvfp4_lutred), nvfp4_scale_off
 *            (rtriad_nvfp4_scalered), orientation (no SrcA transpose): each DIFFERS; idx_bound: REFUSED with
 *            kErrMoeExpertIndex, then the good path again IDENTICAL on the same core
 *   kexp     the routed down + weighted sum as ONE descriptor (K = 8 experts x 36), vs the bf16 arm over a
 *            host-built K-concatenation; red idx_shift DIFFERS
 *   list     LIST gate/up over cells 96..207 of a 3-entry list (crosses an expert boundary and the list end),
 *            LIST K-concat down (5 blocks, 2 past the list end), each vs the dense equivalent; red entry shift
 *   epilogue (plan 1.2, with the 5th program) gate/up PAIRS with the softcapped SwiGLU and T13 on the SFPU:
 *            the act vs the exact function of the card's own fp32 sums (the Float32-output control program),
 *            within 1 bf16 ulp everywhere and >= 99 % identical; the packer's rounding measured first; vs
 *            Pantheon's float act (sanity); reds t13_off and pair_swap DIFFER. Two rounds (max |T g| 6, 40).
 * Price: host wall around each arm (the decode is the difference).
 *
 * --mxfp8 (plan 1.3): the same stages with MXFP8 stacks (FT_TT_MXFP8_FLAG descriptors, the artifact's per-column
 * grouping, random e4m3 bytes incl. every subnormal, ue8m0 100..140) on the same rtriad_nvfp4 with the MXFP8 rings
 * placed beside the NVFP4 ones (the member layout Pantheon uses), gate/up depth 18 (the 72-page MXFP8 rings hold
 * two chunks). kArgMoeExpertStride holds a decoy, so a reader that took the NVFP4 stride would DIFFER. The red
 * programs are the MXFP8 decode reds (rebias, subnormal path off). One more stage, mixed: one residency running
 * MXFP8 and NVFP4 descriptors alternately from two stacks, each IDENTICAL to its reference.
 *
 * Usage (run_inkling_moe_nvfp4.sh builds the programs and probes the cores):
 *   FT_TT_FIRMWARE_DIR=<prog>/rtriad FT_TT_TENSIX_INDEX=75 ./build-inkmoe/test_inkling_moe_nvfp4 \
 *     <prog>/rtriad <prog>/rtriad_nvfp4 <prog>/rtriad_nvfp4_lutred <prog>/rtriad_nvfp4_scalered [<prog>/rtriad_nvfp4_f32out]
 *   ... --mxfp8 <prog>/rtriad <prog>/rtriad_nvfp4 <prog>/rtriad_nvfp4_mxrebias <prog>/rtriad_nvfp4_mxsubnorm [f32out]
 *
 * @status New 2026-12-16 (Inkling-2-Mini on p150, plan 1.1); --mxfp8 2026-12-16 (plan 1.3).
 * @issues None
 * @todo None
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../convert/ft_mxfp8.h"
#include "../convert/ft_nvfp4.h"
#include "../kernels/resident_matmul_block_protocol.h"
#include "../kernels/resident_matmul_moe_protocol.h"
#include "../kernels/resident_matmul_multicast_protocol.h"
#include "ft_tt_group.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_inkling_swiglu_model.h"
#include "ft_tt_nvfp4_decode.h"
#include "ft_tt_op_dispatch.h"
#include "ft_tt_op_l1_layout.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_queue.h"
#include "ft_tt_test_report.h"
#include "ft_tt_watchdog.h"

#define TILE_VALUES 1024u
#define BF16_TILE 2048u
#define NV_TILE FT_NVFP4_TILE_BYTES
#define MX_TILE FT_TT_MXFP8_DRAM_TILE_BYTES
/** --mxfp8: the B stacks are MXFP8 (plan 1.3), else NVFP4. */
static bool g_mx;
/** DRAM bytes a B tile takes in the run's format (MXFP8: per column, kc x 1056 B). */
#define B_TILE (g_mx ? MX_TILE : NV_TILE)
#define FMT (g_mx ? "MXFP8" : "NVFP4")
/** A check's label in the run's format. */
#define LABEL(nvfp4_text, mxfp8_text) (g_mx ? (mxfp8_text) : (nvfp4_text))
#define EXPERTS 8u
#define RANKS 8u
/* Gate/up (w13): 2304 out (gate rows then up rows) x 2304 in; a member's slice of NT columns at C0. */
#define KT 72u
#define NT_FULL 72u
#define NT 16u
#define C0 24u
#define DEPTH (g_mx ? 18u : 24u) /* MXFP8: two chunks of NB 2 in the 72-page rings */
#define EXPERT_TILES (KT * NT_FULL)
#define STRIDE (EXPERT_TILES * B_TILE) /* 2,985,984 B NVFP4, 5,474,304 B MXFP8 */
#define NV_STRIDE (EXPERT_TILES * NV_TILE)
/* Down (w2): 2304 out x 1152 in, per expert Kt 36; the same NT slice at C0D. */
#define DOWN_KT 36u
#define C0D 40u
#define DOWN_TILES (DOWN_KT * NT_FULL)
#define DOWN_STRIDE (DOWN_TILES * B_TILE) /* 1,492,992 B NVFP4, 2,737,152 B MXFP8 */
/* LIST mode. */
#define LIST_N 3u
#define LIST_CELL0 96u
#define LIST_NT 112u   /* cells 96..207: entry 1 (96..143), entry 2 (144..207) */
#define LIST_END_NT 48u /* a second descriptor, cells 192..239: entry 2 then 3 past n */
#define LIST_BLOCKS 5u /* K-concat: entries 0..2 real, 3..4 past n */

#define OUT_TILES 128u
#define C_BYTES (OUT_TILES * BF16_TILE)
/* Rings: every chunk (24, 48, 36) divides them; the decoded-weight ring holds the longest pass (288). */
#define RING_IN 144u
#define RING_W 288u
#define RING_MX 72u /* the MXFP8 rings (Bfp8_b pages): chunks 18, 36 */

#define BANK_A 0u
#define BANK_B 1u
#define BANK_R 2u
#define BANK_C 3u
#define BANK_SLOT 0u
#define DRAM_BASE 0x00200000u
#define A_DOWN_BASE (DRAM_BASE + 0x00080000u)
#define SLOT_ADDRESS (DRAM_BASE + 0x00400000u)
#define DOWN_BASE (DRAM_BASE + (g_mx ? 0x04000000u : 0x02000000u)) /* past the gate/up stack */
#define MIX_NV_BASE (DRAM_BASE + 0x08000000u) /* the mixed stage's NVFP4 stack */
#define R_KEXP_BASE (DRAM_BASE + 0x02000000u)
#define R_LIST_BASE (DRAM_BASE + 0x03000000u)
#define R_LISTD_BASE (DRAM_BASE + 0x04800000u)

#define CB_IN0 0u
#define CB_IN1 1u
#define CB_OUT 16u
#define CB_SCRATCH 31u
#define QUEUE_CAPACITY 64u
#define TIMEOUT_MS 60000u
#define IDLE_SPIN_LIMIT 400000000u
#define CB_SPIN_LIMIT 400000000u
#define POISON 0x5Au
#define MAX_DESCRIPTORS 8u
#define TRIAD_MASK                                                                                                 \
    ((1u << FT_TT_PROC_DM0) | (1u << FT_TT_PROC_DM1) | (1u << FT_TT_PROC_MATH0) | (1u << FT_TT_PROC_MATH1) |    \
     (1u << FT_TT_PROC_MATH2))

typedef struct {
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    ft_tt_noc_coord dram[8];
    uint32_t index;
    ft_tt_launch_core_placement placement[1];
    ft_tt_queue queue[1];
    ft_tt_core_group group;
    ft_tt_program_directory bf16, nvfp4, lutred, scalered, f32out; /* f32out: rtriad_nvfp4, Float32 output */
    ft_tt_launch_config config;
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    uint32_t scratch;
    unsigned char *stack;   /* EXPERTS x EXPERT_TILES NVFP4_IN tiles */
    uint16_t *expanded;     /* the same, bf16, IN orientation */
    uint16_t *a;            /* KT activation tiles (all 32 rows random) */
    unsigned char *reference, *observed;
    uint32_t idx[RANKS];
} moe_test;

typedef struct {
    const ft_tt_program_directory *program;
    bool nvfp4;                /* the CB layout of rtriad_nvfp4 (else the stock bf16 rtriad's) */
    uint32_t stride, count;    /* the residency's kArgMoeExpertStride / kArgMoeExpertCount (MXFP8 runs:
                                  kArgMoeMxfp8Stride) */
    uint32_t nv_stride;        /* MXFP8 runs: kArgMoeExpertStride; 0 = a decoy (half the stride) */
    uint32_t descriptors;
    uint32_t words[MAX_DESCRIPTORS][FT_TT_QUEUE_MATMUL_WORDS];
    uint32_t a1[MAX_DESCRIPTORS];
    uint32_t a2[MAX_DESCRIPTORS];
    uint32_t out_tile;         /* CB_OUT page and C tile bytes; 0 = bf16 (the Float32 control: 4096) */
    uint64_t microseconds;     /* out: host wall clock, enqueue to completion */
    uint32_t error;            /* out: the queue's error field */
    bool completed;            /* out */
} moe_arm;

static uint32_t g_random = 1u;

static uint32_t random_u32(void)
{
    g_random ^= g_random << 13;
    g_random ^= g_random >> 17;
    g_random ^= g_random << 5;
    return g_random;
}

static float random_value(void)
{
    return ((float)(random_u32() >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
}

static uint64_t now_us(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u;
}

static uint16_t bf16_of(float value)
{
    uint32_t u;

    memcpy(&u, &value, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static float float_of_bf16(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;

    memcpy(&f, &u, 4);
    return f;
}

static int dram_io(moe_test *t, uint32_t bank, uint32_t address, void *bytes, size_t count, bool write)
{
    size_t offset = 0;

    while (offset < count) {
        size_t chunk = count - offset > 0x10000u ? 0x10000u : count - offset;
        int rc = write ? t->session.noc.write(t->session.noc.user, (uint16_t)t->dram[bank].x,
                                              (uint16_t)t->dram[bank].y, (uint64_t)address + offset,
                                              (unsigned char *)bytes + offset, chunk)
                       : t->session.noc.read(t->session.noc.user, (uint16_t)t->dram[bank].x,
                                             (uint16_t)t->dram[bank].y, (uint64_t)address + offset,
                                             (unsigned char *)bytes + offset, chunk);
        if (rc != FT_TT_OK)
            return rc;
        offset += chunk;
    }
    return FT_TT_OK;
}

/** MXFP8: `tiles` (whole columns of `kt`) of random e4m3 bytes (every code but the NaNs 0x7f / 0xff, so every
 *  subnormal) and ue8m0 scales uniform over 100..140, in the artifact's per-column grouping. */
static void random_mxfp8(unsigned char *out, size_t tiles, uint32_t kt)
{
    for (size_t c = 0; c < tiles / kt; c++) {
        unsigned char *column = out + c * kt * MX_TILE;

        for (size_t b = 0; b < (size_t)kt * FT_MXFP8_TILE_DATA_BYTES; b++) {
            unsigned char v = (unsigned char)random_u32();

            column[b] = (v & 0x7Fu) == 0x7Fu ? (unsigned char)(v ^ 1u) : v;
        }
        for (size_t b = 0; b < (size_t)kt * FT_MXFP8_TILE_SCALE_BYTES; b++)
            column[(size_t)kt * FT_MXFP8_TILE_DATA_BYTES + b] = (unsigned char)(100u + random_u32() % 41u);
    }
}

/** `tiles` random tiles of the format (`kt` tiles a column): NVFP4_IN (random nibbles, S uniform over the
 *  normal e4m3 range) or MXFP8 (random_mxfp8). */
static void random_stack(bool mx, unsigned char *out, size_t tiles, uint32_t kt)
{
    if (mx) {
        random_mxfp8(out, tiles, kt);
        return;
    }
    for (size_t t = 0; t < tiles; t++) {
        unsigned char *tile = out + t * NV_TILE;

        for (uint32_t s = 0; s < FT_NVFP4_TILE_SCALE_BYTES; s++)
            tile[s] = (unsigned char)(0x08u + random_u32() % (0x7Fu - 0x08u));
        for (uint32_t b = FT_NVFP4_TILE_SCALE_BYTES; b < NV_TILE; b++)
            tile[b] = (unsigned char)random_u32();
    }
}

/** bf16 IN tiles of `count` tiles of the format from a column start (`kt` tiles a column). */
static int expand_tiles(bool mx, const unsigned char *tiles, size_t count, uint32_t kt, uint16_t *out)
{
    if (!mx)
        return ft_nvfp4_expand_tiles(tiles, count, out) == FT_NVFP4_OK ? 0 : -1;
    for (size_t c = 0; c < count / kt; c++) {
        const unsigned char *column = tiles + c * kt * MX_TILE;

        if (ft_mxfp8_expand_tiles(column, column + (size_t)kt * FT_MXFP8_TILE_DATA_BYTES, kt,
                                  out + c * kt * TILE_VALUES) != FT_MXFP8_OK)
            return -1;
    }
    return count % kt == 0u ? 0 : -1;
}

/** bf16 tiles of `count` tiles of the format, transposed into the stock rtriad's orientation (rows = K). */
static int expand_transposed(bool mx, const unsigned char *tiles, size_t count, uint32_t kt, uint16_t *out)
{
    uint16_t *in = malloc(count * BF16_TILE);
    int rc = -1;

    if (in && expand_tiles(mx, tiles, count, kt, in) == 0) {
        ft_tt_nvfp4_decode_transpose_tiles(in, (uint32_t)count, out);
        rc = 0;
    }
    free(in);
    return rc;
}

/** Fresh activations and a fresh gate/up stack (NVFP4 + its bf16 IN expansion), uploaded. */
static int upload_gate_up(moe_test *t, uint32_t seed)
{
    int rc;

    g_random = seed;
    for (size_t i = 0; i < (size_t)KT * TILE_VALUES; i++)
        t->a[i] = bf16_of(random_value());
    random_stack(g_mx, t->stack, (size_t)EXPERTS * EXPERT_TILES, KT);
    rc = expand_tiles(g_mx, t->stack, (size_t)EXPERTS * EXPERT_TILES, KT, t->expanded) == 0 ? FT_TT_OK : FT_TT_ERROR;
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_A, DRAM_BASE, t->a, (size_t)KT * BF16_TILE, true);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_B, DRAM_BASE, t->stack, (size_t)EXPERTS * STRIDE, true);
    return rc;
}

/** The reference B for rank r: expert idx[r]'s columns C0..C0+NT-1, transposed, at DRAM_BASE + r * slice. */
static int upload_rank_reference(moe_test *t)
{
    uint16_t *ref = malloc((size_t)RANKS * NT * KT * BF16_TILE);
    int rc = FT_TT_ENOMEM;

    if (ref) {
        rc = FT_TT_OK;
        for (uint32_t r = 0; r < RANKS && rc == FT_TT_OK; r++)
            if (expand_transposed(g_mx, t->stack + ((size_t)t->idx[r] * EXPERT_TILES + (size_t)C0 * KT) * B_TILE,
                                  (size_t)NT * KT, KT, ref + (size_t)r * NT * KT * TILE_VALUES) != 0)
                rc = FT_TT_ERROR;
        if (rc == FT_TT_OK)
            rc = dram_io(t, BANK_R, DRAM_BASE, ref, (size_t)RANKS * NT * KT * BF16_TILE, true);
    }
    free(ref);
    return rc;
}

static int write_slot(moe_test *t, const uint32_t *idx, uint32_t count, uint32_t list_n)
{
    uint32_t slot[FT_TT_MOE_SLOT_ENTRIES];

    memset(slot, list_n != 0u ? 0xEE : 0, sizeof(slot)); /* LIST: entries past n are garbage, never read */
    memcpy(slot, idx, count * sizeof(uint32_t));
    if (list_n != 0u)
        slot[FT_TT_MOE_LIST_COUNT_ENTRY] = list_n;
    return dram_io(t, BANK_SLOT, SLOT_ADDRESS, slot, sizeof(slot), true);
}

static int place_cbs(moe_test *t, bool nvfp4, uint32_t out_tile)
{
    ft_tt_op_cb_request bf16[4] = {
        { CB_IN0, BF16_TILE, RING_IN },
        { CB_IN1, BF16_TILE, RING_IN },
        { CB_OUT, BF16_TILE, 2u },
        { CB_SCRATCH, FT_TT_MOE_SCRATCH_BYTES, 1u },
    };
    ft_tt_op_cb_request nv[6] = {
        { CB_IN0, BF16_TILE, RING_IN },
        { CB_IN1, NV_TILE, RING_IN },
        { FT_TT_NVFP4_CB_SCALES, NV_TILE, RING_IN },
        { FT_TT_NVFP4_CB_W, BF16_TILE, RING_W },
        { CB_OUT, out_tile, 2u },
        { CB_SCRATCH, FT_TT_MOE_SCRATCH_BYTES, 1u },
    };
    /* MXFP8 runs: the NVFP4 member's CBs and the MXFP8 rings, the layout a Pantheon member holds. */
    ft_tt_op_cb_request mx[8] = {
        { CB_IN0, BF16_TILE, RING_IN },
        { CB_IN1, NV_TILE, RING_IN },
        { FT_TT_NVFP4_CB_SCALES, NV_TILE, RING_IN },
        { FT_TT_NVFP4_CB_W, BF16_TILE, RING_W },
        { FT_TT_MXFP8_CB_CODES, FT_TT_MXFP8_PAGE_BYTES, RING_MX },
        { FT_TT_MXFP8_CB_SCALES, FT_TT_MXFP8_PAGE_BYTES, RING_MX },
        { CB_OUT, out_tile, 2u },
        { CB_SCRATCH, FT_TT_MOE_SCRATCH_BYTES, 1u },
    };
    ft_tt_launch_cb_entry placed[8];
    const unsigned count = !nvfp4 ? 4u : g_mx ? 8u : 6u;
    int rc = ft_tt_op_cb_place(!nvfp4 ? bf16 : g_mx ? mx : nv, count, placed, t->cb_buffer, sizeof(t->cb_buffer),
                               &t->config.local_cb_mask);

    t->scratch = placed[count - 1u].address;
    t->config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    t->config.brisc_noc_id = 0u;
    return rc != FT_TT_OK ? rc : ((t->scratch & 63u) != 0u ? FT_TT_EINVAL : FT_TT_OK);
}

/** Descriptor words: Mt 1, pipelined, N-major; A in bank A, C block `c_tile` in bank C. */
static void base_words(moe_test *t, uint32_t *w, uint32_t kt, uint32_t nt, uint32_t depth, uint32_t a_base,
                       uint32_t b_bank, uint32_t b_base, uint32_t c_tile, uint32_t flags, uint32_t column_block)
{
    memset(w, 0, FT_TT_QUEUE_MATMUL_WORDS * sizeof(uint32_t));
    w[FT_TT_QUEUE_MATMUL_TILE_ROWS] = 1u;
    w[FT_TT_QUEUE_MATMUL_TILE_INNER] = kt;
    w[FT_TT_QUEUE_MATMUL_TILE_COLS] = nt;
    w[FT_TT_QUEUE_MATMUL_A_X] = t->dram[BANK_A].x;
    w[FT_TT_QUEUE_MATMUL_A_Y] = t->dram[BANK_A].y;
    w[FT_TT_QUEUE_MATMUL_A_BASE] = a_base;
    w[FT_TT_QUEUE_MATMUL_B_X] = t->dram[b_bank].x;
    w[FT_TT_QUEUE_MATMUL_B_Y] = t->dram[b_bank].y;
    w[FT_TT_QUEUE_MATMUL_B_BASE] = b_base;
    w[FT_TT_QUEUE_MATMUL_C_X] = t->dram[BANK_C].x;
    w[FT_TT_QUEUE_MATMUL_C_Y] = t->dram[BANK_C].y;
    w[FT_TT_QUEUE_MATMUL_C_BASE] = DRAM_BASE + c_tile * BF16_TILE;
    w[FT_TT_QUEUE_MATMUL_DEPTH] = depth;
    w[FT_TT_QUEUE_MATMUL_B_N_MAJOR] = 1u | (1u << 8) | flags;
    w[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] = ftmm_block_word(1u, column_block);
    if (g_mx && (flags & FT_TT_MOE_FLAG_INDIRECT) != 0u)
        w[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] |= FT_TT_MXFP8_FLAG;
}

/** The 8 rank descriptors of the gate/up slice: NVFP4 (indirect, constant B base) or bf16 (host address). */
static void rank_arm(moe_test *t, moe_arm *arm, const ft_tt_program_directory *program, bool nvfp4, uint32_t flags,
                     uint32_t column_block)
{
    memset(arm, 0, sizeof(*arm));
    arm->program = program;
    arm->nvfp4 = nvfp4;
    arm->stride = STRIDE;
    arm->count = EXPERTS;
    arm->descriptors = RANKS;
    for (uint32_t r = 0; r < RANKS; r++) {
        if (nvfp4)
            base_words(t, arm->words[r], KT, NT, DEPTH, DRAM_BASE, BANK_B, DRAM_BASE + C0 * KT * B_TILE, r * NT,
                       ftmoe_flags(r) | flags, column_block);
        else
            base_words(t, arm->words[r], KT, NT, DEPTH, DRAM_BASE, BANK_R, DRAM_BASE + r * NT * KT * BF16_TILE,
                       r * NT, 0u, 1u);
    }
}

/** Load, stage and kick one triad with the reader's MoE tail; then the arm's descriptors. */
static int run_arm(moe_test *t, moe_arm *arm)
{
    static const unsigned processors[5] = { FT_TT_PROC_DM0, FT_TT_PROC_DM1, FT_TT_PROC_MATH0, FT_TT_PROC_MATH1,
                                            FT_TT_PROC_MATH2 };
    const ft_tt_launch_core_placement *core = &t->placement[0];
    uint32_t args[5][kArgMoeCount];
    ft_tt_op_args blocks[5];
    uint32_t completed = 0u;
    const uint32_t out_tile = arm->out_tile != 0u ? arm->out_tile : BF16_TILE;
    const size_t out_bytes = (size_t)OUT_TILES * out_tile;
    uint64_t started;
    int rc;

    memset(args, 0, sizeof(args));
    memset(t->observed, POISON, out_bytes);
    rc = dram_io(t, BANK_C, DRAM_BASE, t->observed, out_bytes, true);
    if (rc == FT_TT_OK)
        rc = ft_tt_op_program_load(&t->session.noc, core->x, core->y, &arm->program->program, NULL, &t->config);
    if (rc == FT_TT_OK)
        rc = place_cbs(t, arm->nvfp4, out_tile);
    if (rc == FT_TT_OK)
        rc = ft_tt_queue_init(&t->session.noc, core->x, core->y, FT_TT_OP_QUEUE_BASE, QUEUE_CAPACITY,
                              ft_tt_queue_make_nonce(), &t->queue[0]);
    for (unsigned p = 0; p < 5u && rc == FT_TT_OK; p++) {
        ft_tt_queue_kernel_binding binding;

        rc = ft_tt_group_kernel_binding(&t->group, 0u, processors[p], FT_TT_PROC_DM1, IDLE_SPIN_LIMIT,
                                        CB_SPIN_LIMIT, &binding);
        if (rc == FT_TT_OK)
            rc = ft_tt_queue_kernel_args(&t->queue[0], &binding, args[p]);
        blocks[p].processor = processors[p];
        blocks[p].values = args[p];
        blocks[p].count = p == 0u ? kArgMoeCount : FT_TT_QUEUE_KERNEL_ARG_COUNT;
    }
    args[0][kArgCoopRole] = FT_TT_RESIDENT_COOP_ROLE_SOLO;
    args[0][kArgMoeSlotX] = t->dram[BANK_SLOT].x;
    args[0][kArgMoeSlotY] = t->dram[BANK_SLOT].y;
    args[0][kArgMoeSlotAddress] = SLOT_ADDRESS;
    args[0][kArgMoeExpertStride] = arm->stride;
    if (g_mx && arm->nvfp4) {
        args[0][kArgMoeMxfp8Stride] = arm->stride;
        args[0][kArgMoeExpertStride] = arm->nv_stride != 0u ? arm->nv_stride : (arm->stride / 2u) & ~63u;
    }
    args[0][kArgMoeExpertCount] = arm->count;
    args[0][kArgMoeScratch] = t->scratch;
    if (rc == FT_TT_OK) {
        const uint32_t zeros[FT_TT_MOE_MAILBOX_BYTES / 4u] = { 0u };

        rc = t->session.noc.write(t->session.noc.user, core->x, core->y,
                                  FT_TT_OP_QUEUE_BASE + FT_TT_MOE_MAILBOX_OFFSET, zeros, sizeof(zeros));
    }
    if (rc == FT_TT_OK)
        rc = ft_tt_op_stage(&t->session.noc, core->x, core->y, &t->config, t->cb_buffer, sizeof(t->cb_buffer),
                            blocks, 5u);
    if (rc == FT_TT_OK)
        rc = ft_tt_launch_send_go(&t->session.noc, core->x, core->y);
    if (rc != FT_TT_OK)
        return rc;

    started = now_us();
    for (uint32_t k = 0; k < arm->descriptors && rc == FT_TT_OK; k++) {
        ft_tt_queue_descriptor descriptor;
        uint32_t address = 0u;

        rc = ft_tt_queue_write_matmul_parameters(&t->session.noc, &t->queue[0], k, arm->words[k], &address);
        memset(&descriptor, 0, sizeof(descriptor));
        descriptor.opcode = FT_TT_QUEUE_OP_MATMUL;
        descriptor.a0 = address;
        descriptor.a1 = arm->a1[k];
        descriptor.a2 = arm->a2[k];
        if (rc == FT_TT_OK)
            rc = ft_tt_queue_enqueue(&t->session.noc, &t->queue[0], &descriptor, 1u);
    }
    arm->completed = rc == FT_TT_OK && ft_tt_queue_wait_completed(&t->session.noc, &t->queue[0], arm->descriptors,
                                                                  TIMEOUT_MS, &completed) == FT_TT_OK;
    arm->microseconds = now_us() - started;
    (void)ft_tt_queue_read_field(&t->session.noc, &t->queue[0], FT_TT_QUEUE_FIELD_ERROR, &arm->error);
    {
        ft_tt_core_group solo = t->group;
        uint32_t unstopped = 0u;

        solo.cores.count = 1u;
        rc = ft_tt_watchdog_shutdown(&t->session.noc, &solo, TIMEOUT_MS, &unstopped);
        ft_tt_test_check_fmt("the triad retires when asked", rc == FT_TT_OK && unstopped == 0u, "rc=%d unstopped=%u",
                             rc, unstopped);
    }
    return dram_io(t, BANK_C, DRAM_BASE, t->observed, out_bytes, false);
}

static size_t differing_bytes(const unsigned char *a, const unsigned char *b, size_t count)
{
    size_t n = 0;

    for (size_t i = 0; i < count; i++)
        n += a[i] != b[i];
    return n;
}

static size_t poison_bytes(const unsigned char *a, size_t count)
{
    size_t n = 0;

    for (size_t i = 0; i < count; i++)
        n += a[i] == POISON;
    return n;
}

/**
 * The SANITY bar on a gate/up output: out[r][n] vs the fp64 product of the activation rows and the release
 * values of expert idx[rank]'s column C0 + n (IN tiles: W[n][k]), over all 32 rows. Returns the worst
 * |card - host| / max |host| of the block.
 */
static double rank_error(const moe_test *t, const unsigned char *out, uint32_t rank)
{
    double worst = 0.0, scale = 0.0;
    double *host = malloc((size_t)32u * NT * 32u * sizeof(double));

    if (!host)
        return 1.0;
    for (uint32_t n = 0; n < NT; n++) {
        for (uint32_t c = 0; c < 32u; c++) {
            for (uint32_t r = 0; r < 32u; r++) {
                double sum = 0.0;

                for (uint32_t kt = 0; kt < KT; kt++) {
                    const size_t tile = (size_t)t->idx[rank] * EXPERT_TILES + (size_t)(C0 + n) * KT + kt;

                    for (uint32_t kc = 0; kc < 32u; kc++)
                        sum += (double)float_of_bf16(t->a[(size_t)kt * TILE_VALUES +
                                                          ft_tt_nvfp4_decode_face_index(r, kc)]) *
                               (double)float_of_bf16(
                                   t->expanded[tile * TILE_VALUES + ft_tt_nvfp4_decode_face_index(c, kc)]);
                }
                host[((size_t)n * 32u + c) * 32u + r] = sum;
                if (fabs(sum) > scale)
                    scale = fabs(sum);
            }
        }
    }
    for (uint32_t n = 0; n < NT; n++) {
        const uint16_t *tile = (const uint16_t *)(const void *)(out + ((size_t)rank * NT + n) * BF16_TILE);

        for (uint32_t c = 0; c < 32u; c++)
            for (uint32_t r = 0; r < 32u; r++) {
                const double d = fabs((double)float_of_bf16(tile[ft_tt_nvfp4_decode_face_index(r, c)]) -
                                      host[((size_t)n * 32u + c) * 32u + r]);
                if (d > worst)
                    worst = d;
            }
    }
    free(host);
    return scale > 0.0 ? worst / scale : 1.0;
}

static void stage_rounds(moe_test *t)
{
    static const uint32_t routes[3][RANKS] = {
        { 5u, 2u, 7u, 0u, 3u, 6u, 1u, 4u },
        { 1u, 1u, 6u, 3u, 7u, 0u, 2u, 5u },
        { 7u, 4u, 0u, 2u, 6u, 5u, 3u, 1u },
    };
    uint64_t ref_us = 0u, nv_us = 0u;
    moe_arm arm;

    for (uint32_t round = 0; round < 3u; round++) {
        double worst = 0.0;
        int rc;

        ft_tt_test_step("round %u: experts %u %u %u %u %u %u %u %u (Kt %u, Nt %u at column %u)", round,
                        routes[round][0], routes[round][1], routes[round][2], routes[round][3], routes[round][4],
                        routes[round][5], routes[round][6], routes[round][7], KT, NT, C0);
        memcpy(t->idx, routes[round], sizeof(t->idx));
        rc = upload_gate_up(t, 0x1F400000u + round);
        if (rc == FT_TT_OK)
            rc = upload_rank_reference(t);
        if (rc == FT_TT_OK)
            rc = write_slot(t, t->idx, RANKS, 0u);
        ft_tt_test_check_fmt("operands, reference and routing slot uploaded", rc == FT_TT_OK, "rc=%d", rc);
        if (rc != FT_TT_OK)
            return;

        rank_arm(t, &arm, &t->bf16, false, 0u, 1u);
        rc = run_arm(t, &arm);
        memcpy(t->reference, t->observed, C_BYTES);
        ft_tt_test_check_fmt("REFERENCE arm (stock bf16 rtriad, host-expanded transposed experts) completes",
                             rc == FT_TT_OK && arm.completed && arm.error == 0u, "rc=%d completed=%d error=%u", rc,
                             arm.completed, arm.error);
        ref_us += arm.microseconds;
        for (uint32_t r = 0; r < RANKS; r++) {
            const double e = rank_error(t, t->reference, r);

            if (e > worst)
                worst = e;
        }
        ft_tt_test_check_fmt("SANITY: the reference arm == host fp64 act x W^T (max err / max |out| < 2^-7)",
                             worst < 1.0 / 128.0, "worst %.3g", worst);

        rank_arm(t, &arm, &t->nvfp4, true, 0u, 1u);
        rc = run_arm(t, &arm);
        ft_tt_test_check_fmt(LABEL("NVFP4 arm (rtriad_nvfp4, NVFP4 stack, expert from the slot) completes",
                                   "MXFP8 arm (rtriad_nvfp4, MXFP8 stack, expert from the slot) completes"),
                             rc == FT_TT_OK && arm.completed && arm.error == 0u, "rc=%d completed=%d error=%u", rc,
                             arm.completed, arm.error);
        ft_tt_test_check_fmt(LABEL("GATE G2: NVFP4 output BYTE-IDENTICAL to the reference (8 ranks x 16 tiles)",
                                   "GATE G2: MXFP8 output BYTE-IDENTICAL to the reference (8 ranks x 16 tiles)"),
                             differing_bytes(t->observed, t->reference, (size_t)RANKS * NT * BF16_TILE) == 0u,
                             "%zu of %u bytes differ",
                             differing_bytes(t->observed, t->reference, (size_t)RANKS * NT * BF16_TILE),
                             RANKS * NT * BF16_TILE);
        ft_tt_test_check_fmt("...and wrote over the poison",
                             poison_bytes(t->observed, (size_t)RANKS * NT * BF16_TILE) * 100u <
                                 (size_t)RANKS * NT * BF16_TILE,
                             "%zu poison bytes", poison_bytes(t->observed, (size_t)RANKS * NT * BF16_TILE));
        nv_us += arm.microseconds;
    }
    printf("PRICE: 8 descriptors (Mt=1 Kt=%u Nt=%u), mean of 3 rounds, host wall: bf16 %.1f us, %s %.1f us "
           "(%.4f us a weight tile more; %.4f us a weight tile %s)\n",
           KT, NT, (double)ref_us / 3.0, FMT, (double)nv_us / 3.0,
           ((double)nv_us - (double)ref_us) / 3.0 / (RANKS * NT * KT), (double)nv_us / 3.0 / (RANKS * NT * KT), FMT);
}

/** Round 2's operands are still on the card: NB = 2 and the reds against its reference. */
static void stage_nb2_and_reds(moe_test *t)
{
    uint32_t shifted[RANKS], bound[RANKS];
    const size_t bytes = (size_t)RANKS * NT * BF16_TILE;
    moe_arm arm;
    int rc;

    ft_tt_test_step("column block NB = 2 (SrcA tile stride over decoded pages)");
    rank_arm(t, &arm, &t->nvfp4, true, 0u, 2u);
    rc = run_arm(t, &arm);
    ft_tt_test_check_fmt("GATE: NB = 2 BYTE-IDENTICAL to the reference", rc == FT_TT_OK && arm.completed &&
                             arm.error == 0u && differing_bytes(t->observed, t->reference, bytes) == 0u,
                         "rc=%d completed=%d error=%u, %zu bytes differ", rc, arm.completed, arm.error,
                         differing_bytes(t->observed, t->reference, bytes));

    ft_tt_test_step("reds: each must DIFFER from the reference, or be refused");
    for (uint32_t k = 0; k < RANKS; k++)
        shifted[k] = (t->idx[k] + 1u) % EXPERTS;
    rank_arm(t, &arm, &t->nvfp4, true, 0u, 1u);
    rc = write_slot(t, shifted, RANKS, 0u);
    if (rc == FT_TT_OK)
        rc = run_arm(t, &arm);
    ft_tt_test_check_fmt("RED idx_shift: completes and DIFFERS",
                         rc == FT_TT_OK && arm.completed && differing_bytes(t->observed, t->reference, bytes) > 0u,
                         "rc=%d completed=%d, %zu bytes differ", rc, arm.completed,
                         differing_bytes(t->observed, t->reference, bytes));

    rc = write_slot(t, t->idx, RANKS, 0u);
    rank_arm(t, &arm, &t->nvfp4, true, 0u, 1u);
    arm.stride = STRIDE + (g_mx ? 2u * MX_TILE : NV_TILE); /* one tile (MXFP8: two, to stay 64 B aligned) */
    if (rc == FT_TT_OK)
        rc = run_arm(t, &arm);
    ft_tt_test_check_fmt("RED stride_off: completes and DIFFERS",
                         rc == FT_TT_OK && arm.completed && differing_bytes(t->observed, t->reference, bytes) > 0u,
                         "rc=%d completed=%d, %zu bytes differ", rc, arm.completed,
                         differing_bytes(t->observed, t->reference, bytes));

    rank_arm(t, &arm, &t->lutred, true, 0u, 1u);
    rc = run_arm(t, &arm);
    ft_tt_test_check_fmt(LABEL("RED nvfp4_lut_bit (rtriad_nvfp4_lutred): completes and DIFFERS",
                               "RED mxfp8_rebias (rtriad_nvfp4_mxrebias): completes and DIFFERS"),
                         rc == FT_TT_OK && arm.completed && differing_bytes(t->observed, t->reference, bytes) > 0u,
                         "rc=%d completed=%d, %zu bytes differ", rc, arm.completed,
                         differing_bytes(t->observed, t->reference, bytes));

    rank_arm(t, &arm, &t->scalered, true, 0u, 1u);
    rc = run_arm(t, &arm);
    ft_tt_test_check_fmt(LABEL("RED nvfp4_scale_off (rtriad_nvfp4_scalered): completes and DIFFERS",
                               "RED mxfp8_subnormal_off (rtriad_nvfp4_mxsubnorm): completes and DIFFERS"),
                         rc == FT_TT_OK && arm.completed && differing_bytes(t->observed, t->reference, bytes) > 0u,
                         "rc=%d completed=%d, %zu bytes differ", rc, arm.completed,
                         differing_bytes(t->observed, t->reference, bytes));

    rank_arm(t, &arm, &t->nvfp4, true, FT_TT_NVFP4_FLAG_NO_TRANSPOSE, 1u);
    rc = run_arm(t, &arm);
    ft_tt_test_check_fmt("RED orientation (no SrcA transpose): completes and DIFFERS",
                         rc == FT_TT_OK && arm.completed && differing_bytes(t->observed, t->reference, bytes) > 0u,
                         "rc=%d completed=%d, %zu bytes differ", rc, arm.completed,
                         differing_bytes(t->observed, t->reference, bytes));

    /* idx_bound: ONE descriptor naming expert EXPERTS. The refusal ends the reader (q36 test's note). */
    memcpy(bound, t->idx, sizeof(bound));
    bound[0] = EXPERTS;
    rank_arm(t, &arm, &t->nvfp4, true, 0u, 1u);
    arm.descriptors = 1u;
    rc = write_slot(t, bound, RANKS, 0u);
    if (rc == FT_TT_OK)
        rc = run_arm(t, &arm);
    ft_tt_test_check_fmt("RED idx_bound: REFUSED with kErrMoeExpertIndex, nothing retired",
                         rc == FT_TT_OK && !arm.completed && arm.error == (uint32_t)kErrMoeExpertIndex,
                         "rc=%d completed=%d error=%u", rc, arm.completed, arm.error);
    ft_tt_test_check_fmt("...and nothing outside its own block was written",
                         poison_bytes(t->observed + NT * BF16_TILE, C_BYTES - NT * BF16_TILE) ==
                             C_BYTES - NT * BF16_TILE,
                         "%zu of %u bytes poison", poison_bytes(t->observed + NT * BF16_TILE, C_BYTES - NT * BF16_TILE),
                         C_BYTES - NT * BF16_TILE);

    rank_arm(t, &arm, &t->nvfp4, true, 0u, 1u);
    rc = write_slot(t, t->idx, RANKS, 0u);
    if (rc == FT_TT_OK)
        rc = run_arm(t, &arm);
    ft_tt_test_check_fmt("after the refusal the arm runs again on the same core, IDENTICAL",
                         rc == FT_TT_OK && arm.completed && arm.error == 0u &&
                             differing_bytes(t->observed, t->reference, bytes) == 0u,
                         "rc=%d completed=%d error=%u, %zu bytes differ", rc, arm.completed, arm.error,
                         differing_bytes(t->observed, t->reference, bytes));
}

/**
 * Plan 1.3, MXFP8 runs: ONE residency running MXFP8 (even ranks) and NVFP4 (odd ranks) descriptors from two
 * stacks with their own strides, the way a member serves layers 20-23 between the NVFP4 ones: every block
 * IDENTICAL to its reference. Red: the NVFP4 stride arg wrong, the NVFP4 blocks DIFFER and the MXFP8 ones stay
 * IDENTICAL (the stride is chosen per descriptor).
 */
static void stage_mixed(moe_test *t)
{
    static const uint32_t route[RANKS] = { 4u, 1u, 6u, 3u, 0u, 7u, 2u, 5u };
    const size_t block = (size_t)NT * BF16_TILE, bytes = (size_t)RANKS * block;
    unsigned char *nv = malloc((size_t)EXPERTS * NV_STRIDE);
    uint16_t *ref = malloc((size_t)RANKS * NT * KT * BF16_TILE);
    size_t diff[2] = { 0u, 0u };
    moe_arm arm;
    int rc = nv && ref ? FT_TT_OK : FT_TT_ENOMEM;

    ft_tt_test_step("mixed: one residency, MXFP8 (even ranks) and NVFP4 (odd ranks) descriptors alternating");
    memcpy(t->idx, route, sizeof(t->idx));
    if (rc == FT_TT_OK)
        rc = upload_gate_up(t, 0x3C000000u);
    if (rc == FT_TT_OK) {
        random_stack(false, nv, (size_t)EXPERTS * EXPERT_TILES, KT);
        rc = dram_io(t, BANK_B, MIX_NV_BASE, nv, (size_t)EXPERTS * NV_STRIDE, true);
    }
    for (uint32_t r = 0; r < RANKS && rc == FT_TT_OK; r++) {
        const bool mx = (r & 1u) == 0u;
        const unsigned char *stack = mx ? t->stack : nv;
        const size_t first = ((size_t)t->idx[r] * EXPERT_TILES + (size_t)C0 * KT) * (mx ? MX_TILE : NV_TILE);

        if (expand_transposed(mx, stack + first, (size_t)NT * KT, KT, ref + (size_t)r * NT * KT * TILE_VALUES) != 0)
            rc = FT_TT_ERROR;
    }
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_R, DRAM_BASE, ref, (size_t)RANKS * NT * KT * BF16_TILE, true);
    if (rc == FT_TT_OK)
        rc = write_slot(t, t->idx, RANKS, 0u);
    ft_tt_test_check_fmt("both stacks, the reference and the slot uploaded", rc == FT_TT_OK, "rc=%d", rc);
    free(ref);
    if (rc != FT_TT_OK) {
        free(nv);
        return;
    }
    rank_arm(t, &arm, &t->bf16, false, 0u, 1u);
    rc = run_arm(t, &arm);
    memcpy(t->reference, t->observed, bytes);
    ft_tt_test_check_fmt("REFERENCE arm over both formats' expansions completes",
                         rc == FT_TT_OK && arm.completed && arm.error == 0u, "rc=%d", rc);
    for (uint32_t pass = 0; pass < 2u && rc == FT_TT_OK; pass++) {
        rank_arm(t, &arm, &t->nvfp4, true, 0u, 1u);
        arm.nv_stride = pass == 0u ? NV_STRIDE : NV_STRIDE + NV_TILE;
        for (uint32_t r = 1u; r < RANKS; r += 2u) {
            arm.words[r][FT_TT_QUEUE_MATMUL_B_BASE] = MIX_NV_BASE + C0 * KT * NV_TILE;
            arm.words[r][FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] &= ~FT_TT_MXFP8_FLAG;
        }
        rc = run_arm(t, &arm);
        diff[0] = diff[1] = 0u;
        for (uint32_t r = 0; r < RANKS; r++)
            diff[r & 1u] += differing_bytes(t->observed + r * block, t->reference + r * block, block);
        if (pass == 0u)
            ft_tt_test_check_fmt("GATE: mixed MXFP8 / NVFP4 descriptors, every block BYTE-IDENTICAL",
                                 rc == FT_TT_OK && arm.completed && arm.error == 0u && diff[0] == 0u && diff[1] == 0u,
                                 "rc=%d completed=%d error=%u, MXFP8 blocks %zu, NVFP4 blocks %zu bytes differ", rc,
                                 arm.completed, arm.error, diff[0], diff[1]);
        else
            ft_tt_test_check_fmt("RED nvfp4 stride_off in the mixed residency: NVFP4 blocks DIFFER, MXFP8 IDENTICAL",
                                 rc == FT_TT_OK && arm.completed && diff[0] == 0u && diff[1] > 0u,
                                 "rc=%d completed=%d, MXFP8 blocks %zu, NVFP4 blocks %zu bytes differ", rc,
                                 arm.completed, diff[0], diff[1]);
    }
    free(nv);
}

/** A down stack of EXPERTS experts (the run's format) uploaded; the K-concatenation of `blocks` entries of `list`
 *  (columns C0D.., transposed bf16; entries >= n zero) at `ref_base` in bank R; A of `blocks` x 36 tiles. */
static int upload_down(moe_test *t, uint32_t seed, const uint32_t *list, uint32_t n, uint32_t blocks,
                       uint32_t ref_base, unsigned char *stack)
{
    const size_t a_tiles = (size_t)blocks * DOWN_KT;
    uint16_t *a = malloc(a_tiles * BF16_TILE);
    uint16_t *cat = calloc((size_t)NT * blocks * DOWN_KT, BF16_TILE);
    uint16_t *column = malloc((size_t)DOWN_KT * BF16_TILE);
    int rc = FT_TT_ENOMEM;

    if (a && cat && column) {
        g_random = seed;
        for (size_t i = 0; i < a_tiles * TILE_VALUES; i++)
            a[i] = bf16_of(random_value());
        random_stack(g_mx, stack, (size_t)EXPERTS * DOWN_TILES, DOWN_KT);
        rc = FT_TT_OK;
        for (uint32_t c = 0; c < NT && rc == FT_TT_OK; c++)
            for (uint32_t b = 0; b < n && rc == FT_TT_OK; b++) {
                if (expand_transposed(g_mx,
                                      stack + ((size_t)list[b] * DOWN_TILES + (size_t)(C0D + c) * DOWN_KT) * B_TILE,
                                      DOWN_KT, DOWN_KT, column) != 0)
                    rc = FT_TT_ERROR;
                else
                    memcpy(cat + ((size_t)c * blocks * DOWN_KT + (size_t)b * DOWN_KT) * TILE_VALUES, column,
                           (size_t)DOWN_KT * BF16_TILE);
            }
    }
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_A, A_DOWN_BASE, a, a_tiles * BF16_TILE, true);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_B, DOWN_BASE, stack, (size_t)EXPERTS * DOWN_STRIDE, true);
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_R, ref_base, cat, (size_t)NT * blocks * DOWN_KT * BF16_TILE, true);
    free(a);
    free(cat);
    free(column);
    return rc;
}

static void kexp_arm(moe_test *t, moe_arm *arm, bool nvfp4, uint32_t blocks, uint32_t ref_base, uint32_t a1)
{
    memset(arm, 0, sizeof(*arm));
    arm->program = nvfp4 ? &t->nvfp4 : &t->bf16;
    arm->nvfp4 = nvfp4;
    arm->stride = DOWN_STRIDE;
    arm->count = EXPERTS;
    arm->descriptors = 1u;
    arm->a1[0] = a1;
    if (nvfp4)
        base_words(t, arm->words[0], blocks * DOWN_KT, NT, DOWN_KT, A_DOWN_BASE, BANK_B,
                   DOWN_BASE + C0D * DOWN_KT * B_TILE, 0u, ftmoe_flags(0u) | FT_TT_MOE_FLAG_K_EXPERTS, 1u);
    else
        base_words(t, arm->words[0], blocks * DOWN_KT, NT, DOWN_KT, A_DOWN_BASE, BANK_R, ref_base, 0u, 0u, 1u);
}

static void stage_k_experts(moe_test *t)
{
    unsigned char *stack = malloc((size_t)EXPERTS * DOWN_STRIDE);
    uint32_t shifted[RANKS];
    const size_t bytes = (size_t)NT * BF16_TILE;
    moe_arm arm;
    int rc;

    ft_tt_test_step("K-concatenated experts: the routed down + weighted sum as one descriptor (Kt = 8 x %u)",
                    DOWN_KT);
    rc = stack ? upload_down(t, 0xD0000000u, t->idx, RANKS, RANKS, R_KEXP_BASE, stack) : FT_TT_ENOMEM;
    if (rc == FT_TT_OK)
        rc = write_slot(t, t->idx, RANKS, 0u);
    ft_tt_test_check_fmt("down operands uploaded", rc == FT_TT_OK, "rc=%d", rc);
    if (rc == FT_TT_OK) {
        kexp_arm(t, &arm, false, RANKS, R_KEXP_BASE, 0u);
        rc = run_arm(t, &arm);
        memcpy(t->reference, t->observed, bytes);
        ft_tt_test_check_fmt("REFERENCE K-concatenation (bf16 rtriad, Kt = 288) completes",
                             rc == FT_TT_OK && arm.completed && poison_bytes(t->reference, bytes) * 100u < bytes,
                             "rc=%d completed=%d", rc, arm.completed);
        kexp_arm(t, &arm, true, RANKS, 0u, 0u);
        rc = run_arm(t, &arm);
        ft_tt_test_check_fmt(LABEL("GATE G2: K-experts NVFP4 descriptor BYTE-IDENTICAL to the reference K-concat",
                                   "GATE G2: K-experts MXFP8 descriptor BYTE-IDENTICAL to the reference K-concat"),
                             rc == FT_TT_OK && arm.completed && differing_bytes(t->observed, t->reference, bytes) == 0u,
                             "rc=%d completed=%d error=%u, %zu bytes differ", rc, arm.completed, arm.error,
                             differing_bytes(t->observed, t->reference, bytes));
        printf("PRICE: K-experts down (Kt=%u Nt=%u, %u %s tiles) %.1f us host wall\n", RANKS * DOWN_KT, NT,
               RANKS * DOWN_KT * NT, FMT, (double)arm.microseconds);
        for (uint32_t k = 0; k < RANKS; k++)
            shifted[k] = (t->idx[k] + 1u) % EXPERTS;
        rc = write_slot(t, shifted, RANKS, 0u);
        if (rc == FT_TT_OK)
            rc = run_arm(t, &arm);
        ft_tt_test_check_fmt("RED idx_shift on the K-experts descriptor: DIFFERS",
                             rc == FT_TT_OK && arm.completed && differing_bytes(t->observed, t->reference, bytes) > 0u,
                             "rc=%d, %zu bytes differ", rc, differing_bytes(t->observed, t->reference, bytes));
    }
    free(stack);
}

/** One LIST gate/up descriptor over cells cell0..cell0+nt-1 and its dense equivalent at R_LIST_BASE. */
static int list_gate_up(moe_test *t, const uint32_t *list, uint32_t cell0, uint32_t nt, unsigned char *reference)
{
    uint16_t *dense = calloc((size_t)nt * KT, BF16_TILE);
    moe_arm arm;
    int rc = dense ? FT_TT_OK : FT_TT_ENOMEM;

    for (uint32_t j = 0; j < nt && rc == FT_TT_OK; j++) {
        const uint32_t cell = cell0 + j, s = cell / NT_FULL, col = cell % NT_FULL;

        if (s < LIST_N &&
            expand_transposed(g_mx, t->stack + ((size_t)list[s] * EXPERT_TILES + (size_t)col * KT) * B_TILE, KT, KT,
                              dense + (size_t)j * KT * TILE_VALUES) != 0)
            rc = FT_TT_ERROR;
    }
    if (rc == FT_TT_OK)
        rc = dram_io(t, BANK_R, R_LIST_BASE, dense, (size_t)nt * KT * BF16_TILE, true);
    free(dense);
    memset(&arm, 0, sizeof(arm));
    arm.program = &t->bf16;
    arm.descriptors = 1u;
    base_words(t, arm.words[0], KT, nt, DEPTH, DRAM_BASE, BANK_R, R_LIST_BASE, 0u, 0u, 1u);
    if (rc == FT_TT_OK)
        rc = run_arm(t, &arm);
    memcpy(reference, t->observed, C_BYTES);
    ft_tt_test_check_fmt("dense LIST reference completes", rc == FT_TT_OK && arm.completed, "rc=%d", rc);
    memset(&arm, 0, sizeof(arm));
    arm.program = &t->nvfp4;
    arm.nvfp4 = true;
    arm.descriptors = 1u;
    arm.stride = STRIDE;
    arm.count = EXPERTS;
    arm.a1[0] = ftmoe_list_a1(0u, cell0, NT_FULL);
    base_words(t, arm.words[0], KT, nt, DEPTH, DRAM_BASE, BANK_B, DRAM_BASE, 0u, ftmoe_flags(0u), 1u);
    if (rc == FT_TT_OK)
        rc = run_arm(t, &arm);
    ft_tt_test_check_fmt("GATE G2: LIST gate/up BYTE-IDENTICAL to the dense equivalent",
                         rc == FT_TT_OK && arm.completed &&
                             differing_bytes(reference, t->observed, (size_t)nt * BF16_TILE) == 0u,
                         "cells %u..%u: rc=%d completed=%d error=%u, %zu bytes differ", cell0, cell0 + nt - 1u, rc,
                         arm.completed, arm.error, differing_bytes(reference, t->observed, (size_t)nt * BF16_TILE));
    return rc;
}

static void stage_list(moe_test *t)
{
    static const uint32_t list[LIST_N] = { 3u, 0u, 6u };
    static const uint32_t shifted[LIST_N] = { 3u, 0u, 7u };
    static const uint32_t down_list[LIST_N] = { 2u, 7u, 1u };
    unsigned char *reference = malloc(C_BYTES);
    unsigned char *stack = malloc((size_t)EXPERTS * DOWN_STRIDE);
    moe_arm arm;
    int rc;

    ft_tt_test_step("LIST mode: gate/up over cells %u..%u and %u..%u of list {3, 0, 6} (n = %u); K-concat %u blocks",
                    LIST_CELL0, LIST_CELL0 + LIST_NT - 1u, 192u, 192u + LIST_END_NT - 1u, LIST_N, LIST_BLOCKS);
    if (!reference || !stack || upload_gate_up(t, 0xA1000000u) != FT_TT_OK) {
        free(reference);
        free(stack);
        return;
    }
    rc = write_slot(t, list, LIST_N, LIST_N);
    if (rc == FT_TT_OK)
        rc = list_gate_up(t, list, 192u, LIST_END_NT, reference);
    if (rc == FT_TT_OK)
        rc = list_gate_up(t, list, LIST_CELL0, LIST_NT, reference);
    if (rc == FT_TT_OK && write_slot(t, shifted, LIST_N, LIST_N) == FT_TT_OK) {
        memset(&arm, 0, sizeof(arm));
        arm.program = &t->nvfp4;
        arm.nvfp4 = true;
        arm.descriptors = 1u;
        arm.stride = STRIDE;
        arm.count = EXPERTS;
        arm.a1[0] = ftmoe_list_a1(0u, LIST_CELL0, NT_FULL);
        base_words(t, arm.words[0], KT, LIST_NT, DEPTH, DRAM_BASE, BANK_B, DRAM_BASE, 0u, ftmoe_flags(0u), 1u);
        if (run_arm(t, &arm) == FT_TT_OK)
            ft_tt_test_check_fmt("RED list_entry_shift: completes and DIFFERS",
                                 arm.completed &&
                                     differing_bytes(reference, t->observed, (size_t)LIST_NT * BF16_TILE) > 0u,
                                 "%zu bytes differ", differing_bytes(reference, t->observed, (size_t)LIST_NT * BF16_TILE));
    }

    rc = upload_down(t, 0xA2000000u, down_list, LIST_N, LIST_BLOCKS, R_LISTD_BASE, stack);
    if (rc == FT_TT_OK)
        rc = write_slot(t, down_list, LIST_N, LIST_N);
    if (rc == FT_TT_OK) {
        kexp_arm(t, &arm, false, LIST_BLOCKS, R_LISTD_BASE, 0u);
        rc = run_arm(t, &arm);
        memcpy(reference, t->observed, C_BYTES);
        kexp_arm(t, &arm, true, LIST_BLOCKS, 0u, ftmoe_list_a1(0u, 0u, NT_FULL));
        if (rc == FT_TT_OK)
            rc = run_arm(t, &arm);
        ft_tt_test_check_fmt("GATE G2: LIST K-concat down BYTE-IDENTICAL to the dense K-concatenation (2 blocks past n)",
                             rc == FT_TT_OK && arm.completed &&
                                 differing_bytes(reference, t->observed, (size_t)NT * BF16_TILE) == 0u,
                             "rc=%d completed=%d error=%u, %zu bytes differ", rc, arm.completed, arm.error,
                             differing_bytes(reference, t->observed, (size_t)NT * BF16_TILE));
    }
    free(reference);
    free(stack);
}

/* ---- plan 1.2: the gate/up EPILOGUE (resident_matmul_moe_protocol.h "NVFP4 gate/up EPILOGUE") ---- */
#define EP_PAIRS 8u      /* a member's slice: gate columns EP_C0..EP_C0+7 and their up columns */
#define EP_C0 10u
#define EP_UP_COLUMN 36u /* up column j is gate column j + 36 (1152 / 32) */
#define EP_UP_OFFSET (EP_UP_COLUMN * KT * B_TILE)
#define FP32_TILE 4096u

static float float_of_bits(uint32_t u)
{
    float f;

    memcpy(&f, &u, 4);
    return f;
}

static uint32_t bits_of_float(float f)
{
    uint32_t u;

    memcpy(&u, &f, 4);
    return u;
}

/** fp32 value (row, col) of control tile `tile` (Float32 tiles: the bf16 face order, 4 B a datum). */
static float control_value(const unsigned char *control, uint32_t tile, uint32_t row, uint32_t col)
{
    uint32_t u;

    memcpy(&u, control + (size_t)tile * FP32_TILE + (size_t)ft_tt_nvfp4_decode_face_index(row, col) * 4u, 4);
    return float_of_bits(u);
}

/** The exact act of the card's own fp32 sums (g' = T g, u' = T u in fp32, as the SFPU does), in double. */
static double exact_act(float g, float u, float t)
{
    const double gp = (double)(g * t), up = (double)(u * t);

    return 4.0 * tanh(gp / 4.0) * (1.0 / (1.0 + exp(-gp))) * 25.0 * tanh(up / 25.0);
}

/** Pantheon inkling2_forward.c moe()'s act, in its own float arithmetic. */
static float cpu_act(float g, float u)
{
    return (4.0f * tanhf(g / 4.0f)) * (1.0f / (1.0f + expf(-g))) * (25.0f * tanhf(u / 25.0f));
}

static uint16_t bf16_truncate(float value)
{
    return (uint16_t)(bits_of_float(value) >> 16);
}

/** bf16 ulps between two bf16 values of the same sign (else a large number). */
static uint32_t bf16_ulps(uint16_t a, uint16_t b)
{
    if ((a ^ b) & 0x8000u)
        return ((a | b) & 0x7FFFu) == 0u ? 0u : 0xFFFFu;
    return a > b ? (uint32_t)(a - b) : (uint32_t)(b - a);
}

/** Descriptors of one arm over the slice: pair mode (8, one a rank) or the plain gate / up pairs (16). */
static void epilogue_arm(moe_test *t, moe_arm *arm, const ft_tt_program_directory *program, bool pairs,
                         uint32_t red, uint32_t out_tile)
{
    memset(arm, 0, sizeof(*arm));
    arm->program = program;
    arm->nvfp4 = true;
    arm->stride = STRIDE;
    arm->count = EXPERTS;
    arm->out_tile = out_tile;
    if (pairs) {
        arm->descriptors = RANKS;
        for (uint32_t r = 0; r < RANKS; r++) {
            base_words(t, arm->words[r], KT, 2u * EP_PAIRS, DEPTH, DRAM_BASE, BANK_B,
                       DRAM_BASE + EP_C0 * KT * B_TILE, r * EP_PAIRS, ftmoe_flags(r), 2u);
            arm->words[r][FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] |= FT_TT_NVFP4_SWIGLU | red;
            arm->words[r][FT_TT_QUEUE_MATMUL_C_BASE] =
                DRAM_BASE + r * EP_PAIRS * (out_tile != 0u ? out_tile : BF16_TILE);
            arm->a2[r] = EP_UP_OFFSET;
        }
        return;
    }
    /* Plain: per rank the gate slice to C tiles 16r.., the up slice to 16r + 8.. (out_tile bytes each). */
    arm->descriptors = MAX_DESCRIPTORS;
    for (uint32_t d = 0; d < MAX_DESCRIPTORS; d++) {
        const uint32_t r = d / 2u, up = d % 2u;

        base_words(t, arm->words[d], KT, EP_PAIRS, DEPTH, DRAM_BASE, BANK_B,
                   DRAM_BASE + (EP_C0 + up * EP_UP_COLUMN) * KT * B_TILE, 0u, ftmoe_flags(r), 1u);
        arm->words[d][FT_TT_QUEUE_MATMUL_C_BASE] = DRAM_BASE + (r * 2u * EP_PAIRS + up * EP_PAIRS) * out_tile;
    }
}

/** Run a plain arm over ranks `r0`, `r0 + 1`, ... `r0 + 3` (8 descriptors = 4 ranks), into `out`. */
static int epilogue_plain(moe_test *t, const ft_tt_program_directory *program, uint32_t out_tile, uint32_t r0,
                          unsigned char *out, uint64_t *microseconds)
{
    moe_arm arm;
    int rc;

    epilogue_arm(t, &arm, program, false, 0u, out_tile);
    for (uint32_t d = 0; d < arm.descriptors; d++) {
        arm.words[d][FT_TT_QUEUE_MATMUL_B_N_MAJOR] =
            (arm.words[d][FT_TT_QUEUE_MATMUL_B_N_MAJOR] & ~(FT_TT_MOE_FLAG_RANK_MASK << FT_TT_MOE_FLAG_RANK_SHIFT)) |
            ftmoe_flags(r0 + d / 2u);
        arm.words[d][FT_TT_QUEUE_MATMUL_C_BASE] =
            DRAM_BASE + ((r0 + d / 2u) * 2u * EP_PAIRS + (d % 2u) * EP_PAIRS) * out_tile;
    }
    rc = run_arm(t, &arm);
    *microseconds += arm.microseconds;
    if (rc == FT_TT_OK && (!arm.completed || arm.error != 0u))
        rc = FT_TT_ERROR;
    if (rc == FT_TT_OK)
        memcpy(out + (size_t)r0 * 2u * EP_PAIRS * out_tile, t->observed + (size_t)r0 * 2u * EP_PAIRS * out_tile,
               (size_t)4u * 2u * EP_PAIRS * out_tile);
    return rc;
}

static void stage_epilogue(moe_test *t)
{
    static const uint32_t route[RANKS] = { 3u, 6u, 0u, 5u, 1u, 7u, 2u, 4u };
    static const float spans[2] = { 6.0f, 40.0f }; /* max |g'|: tanh(g/4) mid-range; then saturated */
    const size_t values = (size_t)RANKS * EP_PAIRS * TILE_VALUES;
    unsigned char *control = malloc((size_t)RANKS * 2u * EP_PAIRS * FP32_TILE);
    unsigned char *plain = malloc((size_t)RANKS * 2u * EP_PAIRS * BF16_TILE);
    unsigned char *green = malloc((size_t)RANKS * EP_PAIRS * BF16_TILE);
    uint64_t plain_us = 0u, pair_us = 0u;

    if (!control || !plain || !green) {
        ft_tt_test_check_fmt("epilogue buffers", false, "%s", "out of memory");
        free(control);
        free(plain);
        free(green);
        return;
    }
    for (uint32_t round = 0; round < 2u; round++) {
        uint32_t slot[FT_TT_MOE_SLOT_ENTRIES];
        float t_rank[RANKS];
        size_t rne = 0u, trunc = 0u, equal = 0u, within1 = 0u, differ = 0u, ties = 0u, tie_away = 0u, off = 0u;
        uint32_t worst_ulps = 0u;
        double cpu_worst = 0.0, cpu_scale = 0.0;
        moe_arm arm;
        int rc;

        ft_tt_test_step("epilogue round %u: %u pairs (gate columns %u.., up +%u) x 8 ranks, max |T g| ~ %.0f",
                        round, EP_PAIRS, EP_C0, EP_UP_COLUMN, (double)spans[round]);
        memcpy(t->idx, route, sizeof(t->idx));
        rc = upload_gate_up(t, 0x2E000000u + round);
        if (rc == FT_TT_OK)
            rc = write_slot(t, t->idx, RANKS, 0u);
        /* The card's own fp32 sums (Float32 control) and the bf16-packed plain path over the same tiles. */
        for (uint32_t r0 = 0; r0 < RANKS && rc == FT_TT_OK; r0 += 4u)
            rc = epilogue_plain(t, &t->f32out, FP32_TILE, r0, control, &plain_us);
        plain_us = 0u;
        for (uint32_t r0 = 0; r0 < RANKS && rc == FT_TT_OK; r0 += 4u)
            rc = epilogue_plain(t, &t->nvfp4, BF16_TILE, r0, plain, &plain_us);
        ft_tt_test_check_fmt("control arms (Float32 and bf16 gate / up slices) complete", rc == FT_TT_OK, "rc=%d",
                             rc);
        if (rc != FT_TT_OK)
            break;
        /* Both control arms vs the host fp64 product (rank 0, gate and up tile 0): which of them is right. */
        for (uint32_t half = 0; half < 2u; half++) {
            double worst_f32 = 0.0, worst_bf16 = 0.0, scale = 0.0;
            static double host_tile[TILE_VALUES]; /* face order */
            const uint32_t column = EP_C0 + half * EP_UP_COLUMN, tile = half * EP_PAIRS;

            for (uint32_t row = 0; row < 32u; row++)
                for (uint32_t col = 0; col < 32u; col++) {
                    double sum = 0.0;
                    uint16_t b;

                    for (uint32_t kt = 0; kt < KT; kt++) {
                        const size_t w = (size_t)t->idx[0] * EXPERT_TILES + (size_t)column * KT + kt;

                        for (uint32_t kc = 0; kc < 32u; kc++)
                            sum += (double)float_of_bf16(t->a[(size_t)kt * TILE_VALUES +
                                                              ft_tt_nvfp4_decode_face_index(row, kc)]) *
                                   (double)float_of_bf16(
                                       t->expanded[w * TILE_VALUES + ft_tt_nvfp4_decode_face_index(col, kc)]);
                    }
                    memcpy(&b, plain + (size_t)tile * BF16_TILE + ft_tt_nvfp4_decode_face_index(row, col) * 2u, 2);
                    host_tile[ft_tt_nvfp4_decode_face_index(row, col)] = sum;
                    scale = fabs(sum) > scale ? fabs(sum) : scale;
                    worst_f32 = fmax(worst_f32, fabs((double)control_value(control, tile, row, col) - sum));
                    worst_bf16 = fmax(worst_bf16, fabs((double)float_of_bf16(b) - sum));
                    if (row == 0u && col < 3u)
                        printf("  DIAG %s (0,%u): host %.6g  f32 control %.6g  bf16 plain %.6g\n", half ? "up" : "gate",
                               col, sum, (double)control_value(control, tile, row, col), (double)float_of_bf16(b));
                }
            printf("  DIAG %s tile 0 rank 0: max |f32 control - host| / max |host| %.3g, bf16 plain %.3g\n",
                   half ? "up" : "gate", scale > 0.0 ? worst_f32 / scale : 1.0, scale > 0.0 ? worst_bf16 / scale : 1.0);
            /* Where the Float32 words land: raw word i of the control tile -> the face-order index of the
             * host value it equals (to 1e-4 of the scale), or -1. */
            {
                static const uint32_t probes[] = { 0u, 1u, 2u, 15u, 16u, 17u, 31u, 32u, 255u, 256u, 257u, 511u, 512u,
                                                   768u, 1023u };

                printf("  DIAG %s control layout:", half ? "up" : "gate");
                for (size_t p = 0; p < sizeof(probes) / sizeof(probes[0]); p++) {
                    uint32_t u;
                    int found = -1;

                    memcpy(&u, control + (size_t)tile * FP32_TILE + probes[p] * 4u, 4);
                    for (uint32_t j = 0; j < TILE_VALUES && found < 0; j++)
                        if (fabs((double)float_of_bits(u) - host_tile[j]) <= 1e-4 * scale)
                            found = (int)j;
                    printf(" %u->%d", probes[p], found);
                }
                printf("\n");
            }
        }
        /* The packer's fp32 -> bf16 rounding, measured on the plain path: the epilogue's model below. */
        for (uint32_t tile = 0; tile < RANKS * 2u * EP_PAIRS; tile++)
            for (uint32_t row = 0; row < 32u; row++)
                for (uint32_t col = 0; col < 32u; col++) {
                    const float v = control_value(control, tile, row, col);
                    uint16_t b;

                    memcpy(&b, plain + (size_t)tile * BF16_TILE + ft_tt_nvfp4_decode_face_index(row, col) * 2u, 2);
                    rne += b == bf16_of(v);
                    trunc += b == bf16_truncate(v);
                    if ((bits_of_float(v) & 0xFFFFu) == 0x8000u) { /* an exact half: the tie rule */
                        ties++;
                        tie_away += b == (uint16_t)(bf16_truncate(v) + 1u);
                    } else {
                        off += b != bf16_of(v);
                    }
                }
        printf("PACKER: %zu of %zu == RNE, %zu == truncation; %zu exact halves, %zu of them rounded away from zero\n",
               rne, 2u * values, trunc, ties, tie_away);
        ft_tt_test_check_fmt("the packer rounds fp32 -> bf16 to nearest (plain bf16 == round-to-nearest of the Float32 "
                             "control on every non-tie value)", off == 0u, "%zu non-tie values off, %zu ties", off, ties);
        /* T per rank: max |T g| = the round's span. */
        memset(slot, 0, sizeof(slot));
        memcpy(slot, t->idx, sizeof(t->idx));
        for (uint32_t r = 0; r < RANKS; r++) {
            float gmax = 0.0f;

            for (uint32_t j = 0; j < EP_PAIRS; j++)
                for (uint32_t row = 0; row < 32u; row++)
                    for (uint32_t col = 0; col < 32u; col++) {
                        const float g = fabsf(control_value(control, r * 2u * EP_PAIRS + j, row, col));

                        gmax = g > gmax ? g : gmax;
                    }
            t_rank[r] = gmax > 0.0f ? spans[round] / gmax : 1.0f;
            slot[FT_TT_MOE_SLOT_T13_0 + r] = bits_of_float(t_rank[r]);
        }
        rc = dram_io(t, BANK_SLOT, SLOT_ADDRESS, slot, sizeof(slot), true);
        epilogue_arm(t, &arm, &t->nvfp4, true, 0u, 0u);
        if (rc == FT_TT_OK)
            rc = run_arm(t, &arm);
        pair_us = arm.microseconds;
        ft_tt_test_check_fmt("EPILOGUE arm (pairs, T13 from the slot, act packed bf16) completes",
                             rc == FT_TT_OK && arm.completed && arm.error == 0u, "rc=%d completed=%d error=%u", rc,
                             arm.completed, arm.error);
        memcpy(green, t->observed, (size_t)RANKS * EP_PAIRS * BF16_TILE);
        {
            /* MODEL GATES (David 12-16, option (a)): the SFPMAD rounding probed, then the act bit for bit. */
            size_t probe_match[FT_INKSW_MAD_MODES] = { 0u, 0u }, act_match = 0u, bf16_match = 0u;
            size_t kind_match[4][FT_INKSW_MAD_MODES] = { { 0u } };
            uint32_t probe_slot[FT_TT_MOE_SLOT_ENTRIES];
            ft_inksw_mad_mode mode = FT_INKSW_MAD_FUSED;
            unsigned char *act32 = malloc((size_t)RANKS * EP_PAIRS * FP32_TILE);
            moe_arm probe_arm;
            int prc;

            /* Probe kinds by rank (the slot's T word, unused by a probe): ranks 2k, 2k + 1 run kind k. */
            memcpy(probe_slot, slot, sizeof(probe_slot));
            for (uint32_t r = 0; r < RANKS; r++)
                probe_slot[FT_TT_MOE_SLOT_T13_0 + r] = r / 2u;
            prc = act32 ? dram_io(t, BANK_SLOT, SLOT_ADDRESS, probe_slot, sizeof(probe_slot), true) : FT_TT_ENOMEM;
            epilogue_arm(t, &probe_arm, &t->f32out, true, FT_TT_NVFP4_PROBE_MAD, FP32_TILE);
            if (prc == FT_TT_OK)
                prc = run_arm(t, &probe_arm);
            if (prc == FT_TT_OK)
                prc = dram_io(t, BANK_SLOT, SLOT_ADDRESS, slot, sizeof(slot), true);
            for (uint32_t r = 0; prc == FT_TT_OK && r < RANKS; r++)
                for (uint32_t j = 0; j < EP_PAIRS; j++)
                    for (uint32_t row = 0; row < 32u; row++)
                        for (uint32_t col = 0; col < 32u; col++) {
                            const uint32_t g = bits_of_float(control_value(control, r * 2u * EP_PAIRS + j, row, col));
                            const uint32_t u =
                                bits_of_float(control_value(control, r * 2u * EP_PAIRS + EP_PAIRS + j, row, col));
                            const uint32_t got = bits_of_float(control_value(t->observed, r * EP_PAIRS + j, row, col));

                            for (int m = 0; m < FT_INKSW_MAD_MODES; m++) {
                                const int hit = got == ft_inksw_model_probe(g, u, r / 2u, (ft_inksw_mad_mode)m);

                                probe_match[m] += (size_t)hit;
                                kind_match[r / 2u][m] += (size_t)hit;
                            }
                        }
            printf("MODEL: SFPMAD probe, matches fused / two roundings of %zu each: g*u+g %zu / %zu, g*1+0 %zu / %zu, "
                   "g*u+0 %zu / %zu, g*1+u %zu / %zu\n",
                   values / 4u, kind_match[0][0], kind_match[0][1], kind_match[1][0], kind_match[1][1],
                   kind_match[2][0], kind_match[2][1], kind_match[3][0], kind_match[3][1]);
            /* Raw (g, u, card) words of the probe, for classifying a rule neither model matches: a file named by
             * FT_TT_EPILOGUE_DUMP (round number appended), 12 B a value in tile order. */
            if (prc == FT_TT_OK && getenv("FT_TT_EPILOGUE_DUMP") != NULL) {
                char path[512];
                FILE *dump;

                snprintf(path, sizeof(path), "%s.%u", getenv("FT_TT_EPILOGUE_DUMP"), round);
                dump = fopen(path, "wb");
                for (uint32_t r = 0; dump && r < RANKS; r++)
                    for (uint32_t j = 0; j < EP_PAIRS; j++)
                        for (uint32_t row = 0; row < 32u; row++)
                            for (uint32_t col = 0; col < 32u; col++) {
                                const uint32_t w[3] = {
                                    bits_of_float(control_value(control, r * 2u * EP_PAIRS + j, row, col)),
                                    bits_of_float(control_value(control, r * 2u * EP_PAIRS + EP_PAIRS + j, row, col)),
                                    bits_of_float(control_value(t->observed, r * EP_PAIRS + j, row, col)) };

                                (void)fwrite(w, sizeof(w), 1u, dump);
                            }
                if (dump)
                    fclose(dump);
            }
            /* The sequence uses only kinds 1-3's operations (load, pure multiply, pure add); kind 0, the combined
             * SFPMAD it avoids, is reported (not IEEE-fused, j-20261216-6562). */
            ft_tt_test_check_fmt("SFPU load, pure multiply and pure add are IEEE RNE on every probe value (the "
                                 "model's only operations)",
                                 prc == FT_TT_OK && kind_match[1][0] == values / 4u && kind_match[2][0] == values / 4u &&
                                     kind_match[3][0] == values / 4u,
                                 "%zu / %zu / %zu of %zu", kind_match[1][0], kind_match[2][0], kind_match[3][0],
                                 values / 4u);
            (void)probe_match;
            (void)mode;
            epilogue_arm(t, &probe_arm, &t->f32out, true, 0u, FP32_TILE);
            prc = prc == FT_TT_OK ? run_arm(t, &probe_arm) : prc;
            if (prc == FT_TT_OK)
                memcpy(act32, t->observed, (size_t)RANKS * EP_PAIRS * FP32_TILE);
            for (uint32_t r = 0; prc == FT_TT_OK && r < RANKS; r++)
                for (uint32_t j = 0; j < EP_PAIRS; j++)
                    for (uint32_t row = 0; row < 32u; row++)
                        for (uint32_t col = 0; col < 32u; col++) {
                            const uint32_t g = bits_of_float(control_value(control, r * 2u * EP_PAIRS + j, row, col));
                            const uint32_t u =
                                bits_of_float(control_value(control, r * 2u * EP_PAIRS + EP_PAIRS + j, row, col));
                            const uint32_t want = ft_inksw_model_act(g, u, bits_of_float(t_rank[r]));
                            const uint32_t got = bits_of_float(control_value(act32, r * EP_PAIRS + j, row, col));
                            /* The packer: to nearest, ties away from zero (measured above and in j-20261216-6542). */
                            const uint16_t want16 = (uint16_t)((want + 0x8000u) >> 16);
                            uint16_t got16;

                            memcpy(&got16, green + ((size_t)r * EP_PAIRS + j) * BF16_TILE +
                                               ft_tt_nvfp4_decode_face_index(row, col) * 2u, 2);
                            act_match += got == want;
                            bf16_match += got16 == want16;
                        }
            printf("MODEL: act fp32 %zu, act bf16 %zu of %zu bit-identical to the host model\n", act_match, bf16_match,
                   values);
            ft_tt_test_check_fmt("GATE 1.2 (model): the card's fp32 act BIT-IDENTICAL to the host model on the card's "
                                 "own fp32 sums, every value", prc == FT_TT_OK && act_match == values,
                                 "%zu of %zu", act_match, values);
            ft_tt_test_check_fmt("GATE 1.2 (model): the shipped bf16 act BIT-IDENTICAL to the model rounded to "
                                 "nearest, ties away", prc == FT_TT_OK && bf16_match == values, "%zu of %zu",
                                 bf16_match, values);
            free(act32);
        }
        for (uint32_t r = 0; r < RANKS; r++)
            for (uint32_t j = 0; j < EP_PAIRS; j++)
                for (uint32_t row = 0; row < 32u; row++)
                    for (uint32_t col = 0; col < 32u; col++) {
                        const float g = control_value(control, r * 2u * EP_PAIRS + j, row, col);
                        const float u = control_value(control, r * 2u * EP_PAIRS + EP_PAIRS + j, row, col);
                        const uint16_t want = bf16_of((float)exact_act(g, u, t_rank[r]));
                        const float cpu = cpu_act(g * t_rank[r], u * t_rank[r]);
                        uint16_t got;
                        uint32_t ulps;

                        memcpy(&got, green + ((size_t)r * EP_PAIRS + j) * BF16_TILE +
                                         ft_tt_nvfp4_decode_face_index(row, col) * 2u, 2);
                        ulps = bf16_ulps(got, want);
                        equal += ulps == 0u;
                        within1 += ulps <= 1u;
                        worst_ulps = ulps > worst_ulps ? ulps : worst_ulps;
                        cpu_scale = fabs((double)cpu) > cpu_scale ? fabs((double)cpu) : cpu_scale;
                        if (fabs((double)float_of_bf16(got) - (double)cpu) > cpu_worst)
                            cpu_worst = fabs((double)float_of_bf16(got) - (double)cpu);
                    }
        {
            /* Independent of the control: pair 0 of rank 0 vs the exact act of the host's fp64 sums. The bound is
             * the card matmul's own error (bf16-level, the plain arm's DIAG above) carried through the act. */
            double worst = 0.0, scale = 0.0;

            for (uint32_t row = 0; row < 32u; row++)
                for (uint32_t col = 0; col < 32u; col++) {
                    double g = 0.0, u = 0.0, exact;
                    uint16_t got;

                    for (uint32_t kt = 0; kt < KT; kt++) {
                        const size_t wg = (size_t)t->idx[0] * EXPERT_TILES + (size_t)EP_C0 * KT + kt;
                        const size_t wu = wg + (size_t)EP_UP_COLUMN * KT;

                        for (uint32_t kc = 0; kc < 32u; kc++) {
                            const double x = (double)float_of_bf16(
                                t->a[(size_t)kt * TILE_VALUES + ft_tt_nvfp4_decode_face_index(row, kc)]);

                            g += x * (double)float_of_bf16(
                                         t->expanded[wg * TILE_VALUES + ft_tt_nvfp4_decode_face_index(col, kc)]);
                            u += x * (double)float_of_bf16(
                                         t->expanded[wu * TILE_VALUES + ft_tt_nvfp4_decode_face_index(col, kc)]);
                        }
                    }
                    exact = exact_act((float)g, (float)u, t_rank[0]);
                    memcpy(&got, green + ft_tt_nvfp4_decode_face_index(row, col) * 2u, 2);
                    scale = fabs(exact) > scale ? fabs(exact) : scale;
                    worst = fmax(worst, fabs((double)float_of_bf16(got) - exact));
                    if (row == 0u && col < 3u)
                        printf("  DIAG act (0,%u): exact-of-host-sums %.6g  card %.6g\n", col, exact,
                               (double)float_of_bf16(got));
                }
            printf("EPILOGUE round %u: rank 0 pair 0 vs the exact act of host fp64 sums: max err / max |act| %.3g\n",
                   round, scale > 0.0 ? worst / scale : 1.0);
            ft_tt_test_check_fmt("SANITY: rank 0 pair 0 vs the exact act of host fp64 sums (< 2^-6 of max |act|)",
                                 scale > 0.0 && worst / scale < 1.0 / 64.0, "%.3g", scale > 0.0 ? worst / scale : 1.0);
        }
        printf("EPILOGUE round %u: %zu of %zu == bf16(exact act of the card's fp32 sums), %zu within 1 ulp, worst %u "
               "ulp; vs the CPU's float act on the same sums max err / max |act| %.3g\n",
               round, equal, values, within1, worst_ulps, cpu_scale > 0.0 ? cpu_worst / cpu_scale : 1.0);
        ft_tt_test_check_fmt("GATE 1.2: act within 1 bf16 ulp of the exact function of the card's own fp32 g, u "
                             "(every value), >= 99%% identical", within1 == values && equal * 100u >= values * 99u,
                             "%zu equal, %zu within 1 ulp of %zu, worst %u", equal, within1, values, worst_ulps);
        ft_tt_test_check_fmt("SANITY: vs Pantheon's float act (max err / max |act| < 2^-7)",
                             cpu_scale > 0.0 && cpu_worst / cpu_scale < 1.0 / 128.0, "%.3g",
                             cpu_scale > 0.0 ? cpu_worst / cpu_scale : 1.0);
        printf("PRICE: epilogue arm (8 ranks x %u pairs) %" PRIu64 " us vs the plain bf16 gate + up arms %" PRIu64
               " us host wall\n",
               EP_PAIRS, pair_us, plain_us);
        if (round != 0u)
            continue;
        {
            static const struct {
                uint32_t bit;
                const char *name;
            } reds[2] = { { FT_TT_NVFP4_RED_T_OFF, "t13_off" }, { FT_TT_NVFP4_RED_PAIR_SWAP, "pair_swap" } };

            for (uint32_t i = 0; i < 2u; i++) {
                epilogue_arm(t, &arm, &t->nvfp4, true, reds[i].bit, 0u);
                rc = run_arm(t, &arm);
                differ = 0u;
                for (size_t v = 0; v < values; v++) {
                    uint16_t a, b;

                    memcpy(&a, green + v * 2u, 2);
                    memcpy(&b, t->observed + v * 2u, 2);
                    differ += a != b;
                }
                ft_tt_test_check_fmt("RED: act DIFFERS from the green act (most values)",
                                     rc == FT_TT_OK && arm.completed && differ * 2u > values, "%s: %zu of %zu differ",
                                     reds[i].name, differ, values);
            }
        }
    }
    free(control);
    free(plain);
    free(green);
}

int main(int argc, char **argv)
{
    static moe_test t;
    int rc;

    const char *program[5] = { NULL, NULL, NULL, NULL, NULL };
    int programs = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mxfp8") == 0)
            g_mx = true;
        else if (programs < 5)
            program[programs++] = argv[i];
    }
    if (programs < 4) {
        fprintf(stderr, "usage: %s [--mxfp8] <rtriad> <rtriad_nvfp4> <red program 1> <red program 2> "
                        "[<rtriad_nvfp4_f32out>]\n  reds: rtriad_nvfp4_lutred, rtriad_nvfp4_scalered (NVFP4) or "
                        "rtriad_nvfp4_mxrebias, rtriad_nvfp4_mxsubnorm (--mxfp8)\n",
                argv[0]);
        return 2;
    }
    t.index = 75u;
    t.stack = malloc((size_t)EXPERTS * STRIDE);
    t.expanded = malloc((size_t)EXPERTS * EXPERT_TILES * BF16_TILE);
    t.a = malloc((size_t)KT * BF16_TILE);
    t.reference = malloc(2u * C_BYTES);
    t.observed = malloc(2u * C_BYTES); /* the Float32 control arm writes 4096 B tiles */
    if (!t.stack || !t.expanded || !t.a || !t.reference || !t.observed)
        return 1;

    rc = ft_tt_hardware_session_open(&t.session);
    ft_tt_test_check_fmt("card opens", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        return ft_tt_test_finish();
    (void)ft_tt_tensix_index_from_environment(&t.index);
    rc = ft_tt_hardware_session_claim_cores(&t.session, &t.index, 1u,
                                            g_mx ? "inkling p150 1.3 mxfp8 moe" : "inkling p150 1.1 nvfp4 moe", NULL,
                                            NULL);
    ft_tt_test_step("format %s (B tile %u B a column tile, stride %u B, gate/up depth %u)", FMT, B_TILE, STRIDE,
                    DEPTH);
    for (uint32_t bank = 0; bank < 8u && rc == FT_TT_OK; bank++)
        rc = ft_tt_coord_dram_bank(&t.session.grid, bank, FT_TT_COORD_TRANSLATED, &t.dram[bank]);
    if (rc == FT_TT_OK)
        rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &t.firmware);
    if (rc == FT_TT_OK)
        rc = ft_tt_program_directory_load(program[0], TRIAD_MASK, &t.bf16);
    if (rc == FT_TT_OK)
        rc = ft_tt_program_directory_load(program[1], TRIAD_MASK, &t.nvfp4);
    if (rc == FT_TT_OK)
        rc = ft_tt_program_directory_load(program[2], TRIAD_MASK, &t.lutred);
    if (rc == FT_TT_OK)
        rc = ft_tt_program_directory_load(program[3], TRIAD_MASK, &t.scalered);
    if (rc == FT_TT_OK && programs > 4)
        rc = ft_tt_program_directory_load(program[4], TRIAD_MASK, &t.f32out);
    if (rc == FT_TT_OK) {
        memset(&t.group, 0, sizeof(t.group));
        t.group.first_tensix_index = t.index;
        t.group.tensix_index_count = 1u;
        t.group.queues = t.queue;
        t.group.resident_processor_mask = TRIAD_MASK;
        rc = ft_tt_launch_core_set_init(&t.group.cores, t.placement, 1u);
        if (rc == FT_TT_OK)
            rc = ft_tt_launch_core_set_add_tensix(&t.group.cores, &t.session.grid, t.index, NULL);
    }
    if (rc == FT_TT_OK)
        rc = ft_tt_core_boot_firmware(&t.session.noc, t.placement[0].x, t.placement[0].y, &t.firmware, NULL);
    ft_tt_test_check_fmt("core claimed, programs loaded, firmware up", rc == FT_TT_OK, "index %u at (%u,%u): %s",
                         t.index, t.placement[0].x, t.placement[0].y, ft_tt_error_string(rc));
    if (rc == FT_TT_OK) {
        stage_rounds(&t);
        stage_nb2_and_reds(&t);
        if (g_mx)
            stage_mixed(&t);
        stage_k_experts(&t);
        stage_list(&t);
        if (programs > 4)
            stage_epilogue(&t);
    }
    ft_tt_hardware_session_close(&t.session);
    return ft_tt_test_finish();
}
