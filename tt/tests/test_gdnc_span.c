/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_gdnc_span.c
 * @brief S.1 / S.2: a gdnc SPAN descriptor against the per-band descriptors it replaces, over an
 *        emulated DRAM, byte for byte — plus the encoder's span words and refusals.
 *
 * The kernels are not host code, so this runs a MODEL of each kernel's dataflow: the reader's
 * reads (q/k/v of a sub-chunk's band, the state once a span, the window from the planes or from
 * band b-1's input), the compute thread's per-sub-chunk arithmetic as a deterministic function
 * of the operands it unpacks (Tf32-truncated, as the unpacker does), and the writer's writes
 * (y suffix at the sub-chunk's first row and band, the state once, the roll from the last band
 * only). Every address and loop bound comes from the protocol's own helpers
 * (ftgc_span_sub, ftgc_span_*_stride_tiles, ftgc_span_window_row, ftgc_y_write_offset_at,
 * ftgc_out_tiles), the ones the three kernels use. The per-band arm is the shipped sequence: one
 * descriptor per band (DELTA: one per sub-chunk), state and window through DRAM.
 *
 * Reds (each must DIFFER from the per-band answer):
 *   no_carry       a span sub-chunk reads the state from DRAM (never written mid-span)
 *   window_planes  a span band b > 0 takes its window from the planes, not band b-1's input
 *   window_self    band b > 0 takes the rows of its own band
 *   band_stride    a span reads every sub-chunk's q/k/v at band 0
 *
 * Build: make -f Makefile.gdnc span
 * @status S.1 / S.2.
 * @issues None
 * @todo None
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ft_tt_op_gdnc.h"
/* The device header's L1 pointer attribute means nothing on the host (as in ft_tt_op_gdnc.c). */
#define FTQ_L1_PTR
#include "kernels/resident_gdnc_protocol.h"

#define TB 4096u
#define TROWS 32u

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
        g_failed++;
}

/* ---- tile element addressing (Float32, four 16x16 faces) ---- */

static uint32_t elem(uint32_t row, uint32_t col)
{
    return ((row / 16u) * 2u + col / 16u) * 1024u + (row % 16u) * 64u + (col % 16u) * 4u;
}

static float tf32(float x)
{
    uint32_t bits;

    memcpy(&bits, &x, 4);
    bits &= 0xFFFFE000u;
    memcpy(&x, &bits, 4);
    return x;
}

static float rd(const uint8_t *dram, uint32_t tile_address, uint32_t row, uint32_t col)
{
    float v;

    memcpy(&v, dram + tile_address + elem(row, col), 4);
    return v;
}

static void wr(uint8_t *dram, uint32_t tile_address, uint32_t row, uint32_t col, float v)
{
    memcpy(dram + tile_address + elem(row, col), &v, 4);
}

static uint32_t g_seed = 0x2545F491u;

static float rnd(void)
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)((double)(g_seed >> 8) / 8388608.0 - 1.0);
}

/* ======================================================================================
 * PHASE DELTA
 * ====================================================================================== */

/* Shape: T = 2 (S = 64), 4 v-heads over 2 k-heads, C = 16, 3 bands, the last 21 rows. */
enum { kT = 2, kVH = 4, kKH = 2, kC = 16, kBands = 3, kLast = 21 };

typedef struct delta_dram {
    uint8_t *mem;
    uint32_t in;    /* band-major q|k|v strip */
    uint32_t out;   /* band-major y strip */
    uint32_t state; /* [vh, S, S] */
    uint32_t gate;  /* per (band, row, head): the decay the TABLE front end would build */
} delta_dram;

static ftgc_shape delta_shape(uint32_t span)
{
    ftgc_shape s;

    memset(&s, 0, sizeof(s));
    s.phase = kGdncPhaseDelta;
    s.chunk_rows = kC;
    s.state_tiles = kT;
    s.v_heads = kVH;
    s.k_heads = kKH;
    s.head_first = 0u;
    s.head_count = kVH;
    s.tile_bytes = TB;
    s.span = span;
    s.span_bands = span ? kBands : 0u;
    s.span_last_rows = span ? kLast : 0u;
    return s;
}

static float gate_of(const delta_dram *d, uint32_t band, uint32_t row, uint32_t head)
{
    float v;

    memcpy(&v, d->mem + d->gate + ((band * TROWS + row) * kVH + head) * 4u, 4);
    return v;
}

/**
 * The compute thread's sub-chunk, modelled: rows [first, first + live) of q/k/v (tiles at
 * `qkv[3][T]`), the state `N` [S][S] as unpacked (Tf32), gates by row. Writes y rows of the
 * sub-chunk (every other row of the y tile 0, as the kernel's dead rows are) and the new state.
 */
static void delta_sub_compute(const uint8_t *mem, const uint32_t q[kT], const uint32_t k[kT],
                              const uint32_t v[kT], float N[kT * 32][kT * 32],
                              float y[TROWS][kT * 32], uint32_t first, uint32_t live,
                              const float decay[TROWS])
{
    const uint32_t S = kT * 32u;

    for (uint32_t t = 0; t < TROWS; t++)
        for (uint32_t j = 0; j < S; j++)
            y[t][j] = 0.0f;
    for (uint32_t i = 0; i < S; i++)
        for (uint32_t j = 0; j < S; j++)
            N[i][j] = tf32(N[i][j]);
    for (uint32_t t = first; t < first + live; t++) {
        for (uint32_t i = 0; i < S; i++)
            for (uint32_t j = 0; j < S; j++) {
                const float kk = tf32(rd(mem, k[i / 32u], t, i % 32u));
                const float vv = tf32(rd(mem, v[j / 32u], t, j % 32u));

                N[i][j] = N[i][j] * decay[t] + kk * vv;
            }
        for (uint32_t j = 0; j < S; j++) {
            float acc = 0.0f;

            for (uint32_t i = 0; i < S; i++)
                acc += N[i][j] * tf32(rd(mem, q[i / 32u], t, i % 32u));
            y[t][j] = acc;
        }
    }
}

typedef struct delta_red {
    int no_carry;
    int band_stride;
} delta_red;

/** One DELTA descriptor (per-band: `span` 0, band `pb`, sub-chunk at `pfirst`/`plive`). */
static void delta_descriptor(delta_dram *d, const ftgc_shape *sh, uint32_t pb, uint32_t pfirst,
                             uint32_t plive, const delta_red *red)
{
    const uint32_t S = kT * 32u;
    const uint32_t subs = sh->span ? ftgc_span_sub_count(sh) : 1u;
    static float N[kT * 32][kT * 32];
    static float y[TROWS][kT * 32];

    for (uint32_t h = 0; h < sh->head_count; h++) {
        const uint32_t head = sh->head_first + h;

        for (uint32_t s = 0; s < subs; s++) {
            uint32_t band = pb, first = pfirst, live = plive;
            uint32_t q[kT], k[kT], v[kT];
            float decay[TROWS];
            uint32_t in_band;

            if (sh->span)
                ftgc_span_sub(sh, s, &band, &first, &live);
            in_band = d->in + (red->band_stride ? 0u : band) * ftgc_span_in_stride_tiles(sh) * TB;
            for (uint32_t i = 0; i < kT; i++) {
                q[i] = in_band + (ftgc_delta_head_tile(sh, kGdncStreamQ, head) + i) * TB;
                k[i] = in_band + (ftgc_delta_head_tile(sh, kGdncStreamK, head) + i) * TB;
                v[i] = in_band + (ftgc_delta_head_tile(sh, kGdncStreamV, head) + i) * TB;
            }
            for (uint32_t t = 0; t < TROWS; t++)
                decay[t] = gate_of(d, band, t, head);
            /* The state: the reader's DRAM read on the first sub-chunk (every per-band
             * descriptor), else the carry the sub-chunk before packed. */
            if (s == 0u || red->no_carry)
                for (uint32_t i = 0; i < S; i++)
                    for (uint32_t j = 0; j < S; j++)
                        N[i][j] = rd(d->mem,
                                     d->state + ftgc_state_tile(sh, head, i / 32u, j / 32u) * TB,
                                     i % 32u, j % 32u);
            delta_sub_compute(d->mem, q, k, v, N, y, first, live, decay);
            /* The writer: y from the sub-chunk's first row down, in its band. */
            for (uint32_t j = 0; j < S; j++) {
                const uint32_t tile = d->out + band * ftgc_span_out_stride_tiles(sh) * TB +
                                      ftgc_y_tile(sh, head, j / 32u) * TB;
                const uint32_t from = ftgc_y_write_offset_at(sh, first);

                for (uint32_t t = 0; t < TROWS; t++)
                    if (elem(t, j % 32u) >= from)
                        wr(d->mem, tile, t, j % 32u, y[t][j]);
            }
            /* The state: out once a span (its last sub-chunk), every per-band descriptor. */
            if (s + 1u == subs)
                for (uint32_t i = 0; i < S; i++)
                    for (uint32_t j = 0; j < S; j++)
                        wr(d->mem, d->state + ftgc_state_tile(sh, head, i / 32u, j / 32u) * TB,
                           i % 32u, j % 32u, N[i][j]);
        }
    }
}

static delta_dram delta_dram_new(void)
{
    delta_dram d;
    const ftgc_shape sh = delta_shape(1u);
    const uint32_t in_tiles = kBands * ftgc_span_in_stride_tiles(&sh);
    const uint32_t out_tiles = kBands * ftgc_span_out_stride_tiles(&sh);
    const uint32_t state_tiles = ftgc_delta_state_tiles(&sh);
    const uint32_t gate_bytes = kBands * TROWS * kVH * 4u;

    d.in = 0u;
    d.out = d.in + in_tiles * TB;
    d.state = d.out + out_tiles * TB;
    d.gate = d.state + state_tiles * TB;
    d.mem = calloc(1, d.gate + gate_bytes);
    return d;
}

static void delta_fill(delta_dram *d)
{
    const ftgc_shape sh = delta_shape(1u);

    g_seed = 0x2545F491u;
    for (uint32_t b = 0; b < kBands; b++)
        for (uint32_t tile = 0; tile < ftgc_span_in_stride_tiles(&sh); tile++)
            for (uint32_t r = 0; r < ftgc_span_band_rows(&sh, b); r++)
                for (uint32_t c = 0; c < 32u; c++)
                    wr(d->mem, d->in + (b * ftgc_span_in_stride_tiles(&sh) + tile) * TB, r, c,
                       0.25f * rnd());
    for (uint32_t tile = 0; tile < ftgc_delta_state_tiles(&sh); tile++)
        for (uint32_t r = 0; r < 32u; r++)
            for (uint32_t c = 0; c < 32u; c++)
                wr(d->mem, d->state + tile * TB, r, c, 0.1f * rnd());
    for (uint32_t i = 0; i < kBands * TROWS * kVH; i++) {
        const float g = 0.80f + 0.19f * (0.5f + 0.5f * rnd());

        memcpy(d->mem + d->gate + i * 4u, &g, 4);
    }
}

static size_t delta_bytes(const delta_dram *d)
{
    return d->gate;
}

/** The shipped sequence: per band, one descriptor per sub-chunk (pn gdn_delta_card_gate). */
static void delta_per_band(delta_dram *d)
{
    const ftgc_shape sh = delta_shape(0u);
    const ftgc_shape span = delta_shape(1u);
    const delta_red none = { 0, 0 };

    for (uint32_t b = 0; b < kBands; b++) {
        const uint32_t rows = ftgc_span_band_rows(&span, b);

        for (uint32_t first = 0; first < rows; first += kC)
            delta_descriptor(d, &sh, b, first, rows - first < kC ? rows - first : kC, &none);
    }
}

static int delta_span_vs_per_band(const delta_red *red)
{
    delta_dram a = delta_dram_new(), b = delta_dram_new();
    const ftgc_shape span = delta_shape(1u);
    int same;

    delta_fill(&a);
    delta_fill(&b);
    delta_per_band(&a);
    delta_descriptor(&b, &span, 0u, 0u, 0u, red);
    same = memcmp(a.mem, b.mem, delta_bytes(&a)) == 0;
    free(a.mem);
    free(b.mem);
    return same;
}

static void stage_delta(void)
{
    const ftgc_shape span = delta_shape(1u);
    const delta_red none = { 0, 0 }, no_carry = { 1, 0 }, stride = { 0, 1 };
    uint32_t band, first, live, rows = 0;

    printf("\nstage 1 — PHASE DELTA span vs per-band descriptors (T=2, 4/2 heads, C=16, "
           "3 bands, last 21 rows)\n");
    check(ftgc_span_sub_count(&span) == 2u + 2u + 2u, "sub-chunks: 2 + 2 + 2 (21 rows -> 16 + 5)");
    ftgc_span_sub(&span, 5u, &band, &first, &live);
    check(band == 2u && first == 16u && live == 5u, "sub-chunk 5 = band 2, rows 16..20");
    for (uint32_t s = 0; s < ftgc_span_sub_count(&span); s++) {
        ftgc_span_sub(&span, s, &band, &first, &live);
        rows += live;
    }
    check(rows == 2u * 32u + kLast, "sub-chunks cover every row once");
    check(delta_span_vs_per_band(&none), "span == per-band: y and state, byte for byte");
    check(!delta_span_vs_per_band(&no_carry), "RED no_carry (DRAM state each sub-chunk) DIFFERS");
    check(!delta_span_vs_per_band(&stride), "RED band_stride (band 0's q/k/v) DIFFERS");
}

/* ======================================================================================
 * PHASE CONV
 * ====================================================================================== */

enum { kTaps = 4, kCols = 3, kCB = 3, kCLast = 7 };

typedef struct conv_dram {
    uint8_t *mem;
    uint32_t in, out, window, weight;
} conv_dram;

typedef struct conv_red {
    int window_planes;
    int window_self;
} conv_red;

static ftgc_shape conv_shape(uint32_t span, uint32_t rows)
{
    ftgc_shape s;

    memset(&s, 0, sizeof(s));
    s.phase = kGdncPhaseConv;
    s.chunk_rows = span ? TROWS : rows;
    s.conv_taps = kTaps;
    s.conv_tile_cols = kCols;
    s.first_col = 0u;
    s.col_count = kCols;
    s.tile_bytes = TB;
    s.span = span;
    s.span_bands = span ? kCB : 0u;
    s.span_last_rows = span ? kCLast : 0u;
    return s;
}

static float silu(float x)
{
    return x / (1.0f + expf(-x));
}

/**
 * One CONV descriptor, modelled: per column block, per band (one band outside a span) — the
 * reader's X and window rows, the compute's SiLU(sum of taps) over Tf32 operands, the writer's
 * conv_out and (last band) the roll of the Tf32 copy.
 */
static void conv_descriptor(conv_dram *d, const ftgc_shape *sh, uint32_t pb, const conv_red *red)
{
    const uint32_t bands = sh->span ? sh->span_bands : 1u;
    const uint32_t stride = ftgc_span_in_stride_tiles(sh) * TB;

    for (uint32_t col = 0; col < sh->col_count; col++) {
        for (uint32_t b = 0; b < bands; b++) {
            const uint32_t band = sh->span ? b : pb;
            const uint32_t rows = sh->span ? ftgc_span_band_rows(sh, b) : sh->chunk_rows;
            const uint32_t x = d->in + band * stride + col * TB;
            float win[kTaps - 1][32];

            /* The reader's window: the planes, or (span band b > 0) band b-1's input rows. */
            for (uint32_t p = 0; p + 1u < kTaps; p++)
                for (uint32_t c = 0; c < 32u; c++)
                    win[p][c] =
                        (!sh->span || b == 0u || red->window_planes)
                            ? rd(d->mem, d->window + ftgc_plane_tile(sh, p, col) * TB, 0u, c)
                            : rd(d->mem, x - (red->window_self ? 0u : stride),
                                 ftgc_span_window_row(sh, b, p), c);
            for (uint32_t t = 0; t < TROWS; t++)
                for (uint32_t c = 0; c < 32u; c++) {
                    float acc = 0.0f;

                    for (uint32_t tau = 0; tau < kTaps; tau++) {
                        const int src = (int)t + (int)tau - (int)(kTaps - 1u);
                        const float w = tf32(rd(d->mem,
                                                d->weight + ftgc_plane_tile(sh, tau, col) * TB,
                                                t, c));
                        const float in = src >= 0 ? rd(d->mem, x, (uint32_t)src, c)
                                                  : win[(uint32_t)(src + (int)kTaps - 1)][c];

                        acc += tf32(in) * w;
                    }
                    wr(d->mem, d->out + band * stride + col * TB, t, c, silu(acc));
                }
            /* The roll: the last band's (every per-band descriptor's), from the Tf32 copy. */
            if (b + 1u == bands)
                for (uint32_t p = 0; p + 1u < kTaps; p++)
                    for (uint32_t c = 0; c < 32u; c++)
                        wr(d->mem, d->window + ftgc_plane_tile(sh, p, col) * TB, 0u, c,
                           tf32(rd(d->mem, x, rows - (kTaps - 1u) + p, c)));
        }
    }
}

static conv_dram conv_dram_new(void)
{
    conv_dram d;
    const uint32_t band_tiles = kCols;

    d.in = 0u;
    d.out = d.in + kCB * band_tiles * TB;
    d.window = d.out + kCB * band_tiles * TB;
    d.weight = d.window + (kTaps - 1u) * kCols * TB;
    d.mem = calloc(1, d.weight + kTaps * kCols * TB);
    g_seed = 0x9E3779B9u;
    for (uint32_t b = 0; b < kCB; b++)
        for (uint32_t col = 0; col < kCols; col++)
            for (uint32_t r = 0; r < (b + 1u == kCB ? (uint32_t)kCLast : TROWS); r++)
                for (uint32_t c = 0; c < 32u; c++)
                    wr(d.mem, d.in + (b * band_tiles + col) * TB, r, c, rnd());
    for (uint32_t tile = 0; tile < (kTaps - 1u) * kCols; tile++)
        for (uint32_t c = 0; c < 32u; c++)
            wr(d.mem, d.window + tile * TB, 0u, c, tf32(rnd()));
    for (uint32_t tile = 0; tile < kTaps * kCols; tile++)
        for (uint32_t c = 0; c < 32u; c++) {
            const float w = rnd();

            for (uint32_t r = 0; r < 32u; r++)
                wr(d.mem, d.weight + tile * TB, r, c, w);
        }
    return d;
}

static int conv_span_vs_per_band(const conv_red *red)
{
    conv_dram a = conv_dram_new(), b = conv_dram_new();
    const ftgc_shape span = conv_shape(1u, 0u);
    int same;

    for (uint32_t band = 0; band < kCB; band++) {
        const ftgc_shape one = conv_shape(0u, ftgc_span_band_rows(&span, band));

        conv_descriptor(&a, &one, band, red);
    }
    conv_descriptor(&b, &span, 0u, red);
    same = memcmp(a.mem, b.mem, a.weight) == 0;
    free(a.mem);
    free(b.mem);
    return same;
}

static void stage_conv(void)
{
    const conv_red none = { 0, 0 }, planes = { 1, 0 }, self = { 0, 1 };

    printf("\nstage 2 — PHASE CONV span vs per-band descriptors (taps 4, 3 columns, 3 bands, "
           "last 7 rows)\n");
    check(conv_span_vs_per_band(&none), "span == per-band: conv_out and window, byte for byte");
    check(!conv_span_vs_per_band(&planes), "RED window_planes (planes for every band) DIFFERS");
    check(!conv_span_vs_per_band(&self), "RED window_self (band b's own rows) DIFFERS");
}

/* ======================================================================================
 * The encoder: span words, the device's view of them, and the refusals
 * ====================================================================================== */

static ft_tt_op_gdnc_request delta_request(void)
{
    ft_tt_op_gdnc_request r;

    memset(&r, 0, sizeof(r));
    r.phase = FT_TT_OP_GDNC_PHASE_DELTA;
    r.chunk_rows = 16u;
    r.conv_dim = 10240u;
    r.conv_taps = 4u;
    r.state_tiles = 4u;
    r.v_heads = 48u;
    r.k_heads = 16u;
    r.first_col = 6u;
    r.col_count = 6u;
    r.activation_in = (ft_tt_op_operand){ 1u, 2u, 0x100000u, TB };
    r.activation_out = (ft_tt_op_operand){ 1u, 2u, 0x900000u, TB };
    r.constant = (ft_tt_op_operand){ 3u, 4u, 0x200000u, TB };
    r.state_conv = (ft_tt_op_operand){ 5u, 6u, 0x300000u, TB };
    r.gate_address = 0x280000u;
    r.gate_band = 7u;
    r.delta_flags = FT_TT_OP_GDNC_DELTA_FLAG_TABLE | FT_TT_OP_GDNC_DELTA_FLAG_COMPACT;
    r.span_bands = 4u;
    r.span_last_rows = 9u;
    return r;
}

static int encodes(const ft_tt_op_gdnc_request *r, ftgc_shape *out)
{
    uint32_t words[FT_TT_OP_GDNC_WORDS];

    if (ft_tt_op_gdnc_parameters(r, words) != FT_TT_OK)
        return 0;
    *out = ftgc_decode(words);
    return 1;
}

static void stage_encoder(void)
{
    ft_tt_op_gdnc_request r = delta_request(), bad;
    ftgc_shape sh;

    printf("\nstage 3 — the encoder's span words and refusals\n");
    check(encodes(&r, &sh) && sh.span == 1u && sh.span_bands == 4u && sh.span_last_rows == 9u &&
              sh.first_row == 0u && ftgc_shape_is_supported(&sh),
          "DELTA span encodes; the device decodes and accepts it");
    check(sh.tile_count == 6u * 4u * (ftgc_span_sub_count(&sh) + 4u) &&
              ftgc_span_sub_count(&sh) == 3u * 2u + 1u,
          "DELTA span tile count: 6 heads x 4 x (7 sub-chunks + 4)");
    bad = r;
    bad.delta_flags = FT_TT_OP_GDNC_DELTA_FLAG_COMPACT;
    check(!encodes(&bad, &sh), "refused: a DELTA span without TABLE gates");
    bad = r;
    bad.first_row = 16u;
    check(!encodes(&bad, &sh), "refused: a span with first_row");
    bad = r;
    bad.span_bands = 33u;
    check(!encodes(&bad, &sh), "refused: 33 bands");
    bad = r;
    bad.span_last_rows = 0u;
    check(!encodes(&bad, &sh), "refused: a span with no last rows");
    bad = r;
    bad.span_bands = 0u;
    check(!encodes(&bad, &sh), "refused: last rows without a span");
    bad = r;
    bad.chunk_rows = 8u;
    check(!encodes(&bad, &sh), "refused: a DELTA span at C = 8");
    {
        ft_tt_op_gdnc_request c = r;
        ft_tt_op_gdnc_request cb;

        c.phase = FT_TT_OP_GDNC_PHASE_CONV;
        c.chunk_rows = 32u;
        c.first_col = 40u;
        c.col_count = 40u;
        c.gate_address = 0u;
        c.gate_band = 0u;
        c.delta_flags = 0u;
        c.span_last_rows = 3u;
        check(encodes(&c, &sh) && sh.span == 1u && ftgc_shape_is_supported(&sh) &&
                  sh.tile_count == 2u * 40u * 4u,
              "CONV span encodes; tile count 2 x 40 columns x 4 bands");
        cb = c;
        cb.chunk_rows = 16u;
        check(!encodes(&cb, &sh), "refused: a CONV span below 32 rows a band");
        cb = c;
        cb.span_last_rows = 2u;
        check(!encodes(&cb, &sh), "refused: a CONV span's last band below taps - 1");
    }
    {
        ft_tt_op_gdnc_request plain = r;
        uint32_t words[FT_TT_OP_GDNC_WORDS];

        plain.span_bands = 0u;
        plain.span_last_rows = 0u;
        plain.first_row = 16u;
        check(ft_tt_op_gdnc_parameters(&plain, words) == FT_TT_OK &&
                  words[FT_TT_OP_GDNC_FIRST_ROW] == 16u &&
                  (words[FT_TT_OP_GDNC_FLAGS] & FT_TT_OP_GDNC_FLAG_SPAN) == 0u,
              "not a span: word 14 is the first row alone, no span flag (shipped encoding)");
        words[FT_TT_OP_GDNC_FIRST_ROW] |= 4u << 8;
        sh = ftgc_decode(words);
        check(!ftgc_shape_is_supported(&sh), "device refuses span bytes without the span flag");
    }
    {
        uint32_t pages[FT_TT_OP_GDNC_CB_COUNT];

        check(ft_tt_op_gdnc_cb_pages_at_depth(4u, 4u, 1u, pages) == FT_TT_OK &&
                  pages[4] >= 2u * 16u && pages[4] % 16u == 0u && pages[4] % 8u == 0u,
              "CB_PROD holds two carried states (2 x 16 pages) on the CONV grid too");
    }
}

int main(void)
{
    stage_delta();
    stage_conv();
    stage_encoder();
    printf("\n%d checks failed\n", g_failed);
    return g_failed ? 1 : 0;
}
