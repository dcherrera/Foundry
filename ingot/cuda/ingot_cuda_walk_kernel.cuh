/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ingot_cuda_walk_kernel.cuh
 * @brief  The match walk on the device (ingot_cuda_walk.h): many match payloads in one launch.
 *         Included at the end of ingot_cuda_kernels.cu (its match helpers, one PTX module).
 *
 * @status Active
 * @issues None
 * @todo   None
 *
 * Each half-warp holds one item (tensor, block) and decodes it with ingot_cuda_match's step.
 * The two halves of a warp run different items, so nothing may let one half spin while the
 * other waits on it (pre-Volta warps do not schedule divergent halves independently): the loop
 * is warp-uniform, and each iteration a half that is not ready (its rows' partners undecoded)
 * simply does no work and polls again. Collectives (ballot, shuffle) run on every iteration by
 * every lane, each half reading its own 16 bits.
 *
 * Publication. After the step that ends a row's part in this block, the half fences
 * (__threadfence: its stores reach L2 before the counter) and the ending lane adds 1 to the
 * row's part counter; the row's last part also adds 1 to the tensor's rows_done. Readers poll
 * the counters with volatile loads and read partner values with ld.global.cg (L2; Kepler's L1
 * and read-only caches are not coherent within a launch).
 */

enum { WALK_THREADS = INGOT_CUDA_THREADS, WALK_HALVES = WALK_THREADS / 16 };

/* Per-half tables (sign-agree f0 and symbol offsets) of the half's current tensor. */
static __device__ void walk_tables_to_half(const ingot_cuda_params *__restrict__ p,
                                           uint32_t *sign_f0, uint32_t *sym_off, uint32_t j) {
    for (uint32_t z = j; z < p->zcount; z += 16) {
        const uint8_t *t = ingot_cuda_table(p, z);
        unsigned long long e =
            t ? __ldg((const unsigned long long *)(t + INGOT_CUDA_TABLE_HEADER)) : 0;
        uint32_t freq = (uint32_t)((e >> 16) & 0xFFFFu) + 1u, sym = (uint32_t)(e >> 32);
        sign_f0[z] = !t ? INGOT_CUDA_TABLE_EMPTY : freq < 65536u ? freq : sym ? 0u : 65536u;
    }
    for (uint32_t c = j; c < 2 * p->zcount; c += 16)
        sym_off[c] = __ldg((const uint32_t *)(uintptr_t)p->table_offsets + p->zcount + c);
    __threadfence_block();
}

/* Unit u's partners into c (as unit_load; source descriptors from global). */
static __device__ __forceinline__ void walk_unit_load(const ingot_cuda_params *__restrict__ p,
                                                      uint64_t u, unit_partners *c) {
    c->unit = u;
    c->rec = __ldg((const uint32_t *)(uintptr_t)p->unit_records + u);
    c->k = ingot_cuda_unit_k(c->rec);
    c->self_mask = 0;
    const unsigned long long *part = (const unsigned long long *)(uintptr_t)p->partners +
                                     __ldg((const uint32_t *)(uintptr_t)p->partner_offsets + u);
#pragma unroll
    for (uint32_t k = 0; k < INGOT_CUDA_MAX_K; k++) {
        if (k >= c->k)
            continue;
        unsigned long long pr = __ldg(part + k);
        const ingot_cuda_source *src = &p->source[(uint32_t)(pr >> 48)];
        c->ptr[k] = (const uint16_t *)(uintptr_t)src->ptr + (uint32_t)pr * src->unit_stride;
        c->pos_stride[k] = src->pos_stride;
        c->q[k] = (int32_t)(int16_t)(uint16_t)(pr >> 32);
        c->shift[k] = src->shift;
    }
}

/* The first partner row of row unit u not yet decoded (a row-read source in the walk): its
 * counter in *poll and the parts it needs in *need. false: every partner row is decoded. */
static __device__ __forceinline__ bool walk_unit_blocked(const ingot_cuda_walk *__restrict__ w,
                                                         const ingot_cuda_walk_tensor *__restrict__ wt,
                                                         const ingot_cuda_params *__restrict__ p,
                                                         uint64_t u,
                                                         const volatile uint32_t **poll,
                                                         uint32_t *need) {
#ifndef INGOT_CUDA_RED_NOWAIT
    const uint32_t k = ingot_cuda_unit_k(__ldg((const uint32_t *)(uintptr_t)p->unit_records + u));
    const unsigned long long *part = (const unsigned long long *)(uintptr_t)p->partners +
                                     __ldg((const uint32_t *)(uintptr_t)p->partner_offsets + u);
    for (uint32_t j = 0; j < k; j++) {
        const unsigned long long pr = __ldg(part + j);
        const uint32_t s = (uint32_t)(pr >> 48), at = wt->src_wait[s];
        if (at == INGOT_CUDA_WALK_READY || ((wt->col_sources >> s) & 1))
            continue;
        const ingot_cuda_walk_tensor *st = (const ingot_cuda_walk_tensor *)(uintptr_t)w->tensors + at;
        const volatile uint32_t *c = (const volatile uint32_t *)(uintptr_t)st->row_parts + (uint32_t)pr;
        const uint32_t want = ingot_cuda_walk_row_parts((uint32_t)pr, st->cols, st->block_weights);
        if (*c < want) {
            *poll = c;
            *need = want;
            return true;
        }
    }
#endif
    return false;
}

/* The block's whole-source waits (every walk source of a column-unit target, the column-read
 * sources of a row-unit target), lanes splitting the sources: the first unfinished source of
 * this lane's share (its rows_done in *poll, its rows in *need), or false. */
static __device__ __forceinline__ bool walk_whole_blocked(const ingot_cuda_walk *__restrict__ w,
                                                          const ingot_cuda_walk_tensor *__restrict__ wt,
                                                          uint32_t j, const volatile uint32_t **poll,
                                                          uint32_t *need) {
#ifndef INGOT_CUDA_RED_NOWAIT
    for (uint32_t s = j; s < wt->source_count; s += 16) {
        const uint32_t at = wt->src_wait[s];
        if (at == INGOT_CUDA_WALK_READY || !(wt->axis || ((wt->col_sources >> s) & 1)))
            continue;
        const ingot_cuda_walk_tensor *st = (const ingot_cuda_walk_tensor *)(uintptr_t)w->tensors + at;
        const volatile uint32_t *c = (const volatile uint32_t *)(uintptr_t)st->rows_done;
        if (*c < st->rows) {
            *poll = c;
            *need = (uint32_t)st->rows;
            return true;
        }
    }
#endif
    return false;
}

extern "C" __global__ void __launch_bounds__(WALK_THREADS)
ingot_cuda_match_walk(const ingot_cuda_walk *__restrict__ w) {
    __shared__ uint8_t cells[INGOT_CUDA_BUCKET_SETS * INGOT_CUDA_BUCKET_CELLS];
    __shared__ uint32_t bases[INGOT_CUDA_BUCKET_SETS * 12];
    __shared__ uint32_t sign_f0_all[WALK_HALVES][INGOT_CUDA_MAX_Z];
    __shared__ uint32_t sym_off_all[WALK_HALVES][2 * INGOT_CUDA_MAX_Z];
    ingot_cuda_bucket_tables(cells, bases, threadIdx.x, blockDim.x);
    __syncthreads();
    const uint32_t j = threadIdx.x & 15, shift = threadIdx.x & 16, hs = threadIdx.x >> 4;
    uint32_t *sign_f0 = sign_f0_all[hs], *sym_off = sym_off_all[hs];
    const uint32_t *items = (const uint32_t *)(uintptr_t)w->items;
    /* the half's item */
    bool has = false, done = false, whole = false, forced = false;
    const ingot_cuda_walk_tensor *wt = 0;
    const ingot_cuda_params *p = 0;
    uint64_t b = 0, lo = 0, hi = 0, cols = 1;
    uint32_t n = 0, step = 0, x0 = 0, x1 = 0, status = 0, raw_word = 0, raw_bit = 0;
    long long wait_from = 0;
    ingot_cuda_block v = {0, 0, 0, 0, 0};
    half_window hw = {0, 0, 0, 0, 0, 0, 0};
    lane_rows lr = {0.0f, 0, 0};
    unit_partners cache;
    cache.unit = ~(uint64_t)0;
    /* waits poll one counter per iteration, read the iteration after (no stall on the load) */
    bool unit_ok = false, whole_ok = false;
    const volatile uint32_t *poll = 0, *wpoll = 0;
    uint32_t poll_need = 0, poll_val = 0, wpoll_need = 0, wpoll_val = 0;
    /* a row unit's partner values for the lane's next step, loaded a step ahead */
    uint32_t pre[INGOT_CUDA_MAX_K] = {0};
    uint32_t pre_h = 0;
    bool pre_ok = false;
#ifdef INGOT_CUDA_WALK_PROFILE
    unsigned long long pf[INGOT_CUDA_WALK_PROF] = {0};
    long long pf_take = 0, pf_last = 0;
    uint32_t pf_item = 0;
#endif
    for (;;) {
        /* take the next item (lane 0 of a half without one), in topological order */
        const bool take = !has && !done;
        if (__any_sync(FULL, take)) {
            uint32_t it = 0;
            if (take && j == 0)
                it = atomicAdd((unsigned int *)(uintptr_t)w->next, 1u);
            it = __shfl_sync(FULL, it, 0, 16);
            if (take && it >= w->item_count)
                done = true;
            else if (take) {
                wt = (const ingot_cuda_walk_tensor *)(uintptr_t)w->tensors + items[2 * it];
                p = (const ingot_cuda_params *)(uintptr_t)wt->params;
                b = items[2 * it + 1];
                ingot_cuda_block_range(p, b, &lo, &hi);
                n = (uint32_t)(hi - lo);
                cols = p->cols;
                v = ingot_cuda_block_at(p, b);
                x0 = v.states[2 * j], x1 = v.states[2 * j + 1];
                half_window_begin(&hw, v.words, v.word_count, j);
                raw_word = (5 * j) >> 5, raw_bit = (5 * j) & 31;
                lane_rows_begin(&lr, lo + j, cols);
                step = 0, status = 0, whole = false, forced = false, wait_from = 0;
                cache.unit = ~(uint64_t)0, unit_ok = false, whole_ok = false, pre_ok = false;
                poll = 0, wpoll = 0;
                walk_tables_to_half(p, sign_f0, sym_off, j);
                has = true;
#ifdef INGOT_CUDA_WALK_PROFILE
                for (int q = 0; q < INGOT_CUDA_WALK_PROF; q++)
                    pf[q] = 0;
                pf_take = pf_last = clock64(), pf_item = it;
#endif
            }
        }
        if (__all_sync(FULL, done))
            break;
        /* readiness: the block's whole-source waits, then this step's row units */
        if (has && !whole && !forced && !whole_ok && (!wpoll || wpoll_val >= wpoll_need))
            whole_ok = !walk_whole_blocked(w, wt, j, &wpoll, &wpoll_need);
        const uint32_t wb = (__ballot_sync(FULL, has && !whole && !whole_ok) >> shift) & 0xFFFFu;
        whole = has && (whole || forced || !wb);
        const uint32_t i = step + j;
        const bool lane_in = has && whole && i < n;
        uint64_t u = 0, hpos = 0;
        if (lane_in) {
            u = p->axis ? lr.col : lr.row;
            hpos = p->axis ? lr.row : lr.col;
            if (u != cache.unit) {
                walk_unit_load(p, u, &cache);
                unit_ok = p->axis != 0, poll = 0, pre_ok = false;
            }
            if (!unit_ok && (!poll || poll_val >= poll_need)) {
                unit_ok = !walk_unit_blocked(w, wt, p, u, &poll, &poll_need);
#ifdef INGOT_CUDA_WALK_PROFILE
                pf[INGOT_CUDA_PROF_UNIT_CHECKS]++;
#endif
            }
            unit_ok = unit_ok || forced;
        }
        const bool lane_wait = lane_in && !unit_ok;
        const uint32_t ub = (__ballot_sync(FULL, lane_wait) >> shift) & 0xFFFFu;
        const bool ready = has && whole && !ub;
        /* watchdog: a wait past wait_limit SM cycles gives up (flagged), so a launch ends */
        if (has && !ready) {
            const long long now = clock64();
            if (!wait_from)
                wait_from = now;
            else if ((unsigned long long)(now - wait_from) > w->wait_limit) {
                status |= INGOT_CUDA_BAD_WAIT;
                forced = true; /* for the rest of this block: one give-up per broken block */
            }
        }
        /* one step of the block (ingot_cuda_match's, STORE only) */
        const bool active = ready && i < n;
        uint32_t word = 0;
        if (active) {
            uint32_t xs[INGOT_CUDA_MAX_K];
            const bool have_pre = pre_ok && pre_h == (uint32_t)hpos;
#pragma unroll
            for (uint32_t k = 0; k < INGOT_CUDA_MAX_K; k++)
                xs[k] = k < cache.k && !have_pre
                            ? __ldcg(cache.ptr[k] + (uint32_t)hpos * cache.pos_stride[k])
                            : pre[k];
            /* the next step's values of the same row unit, in flight during this step's decode */
            pre_ok = !p->axis && lr.col + 16 < cols && i + 16 < n;
            pre_h = (uint32_t)hpos + 16;
#pragma unroll
            for (uint32_t k = 0; k < INGOT_CUDA_MAX_K; k++)
                if (pre_ok && k < cache.k)
                    pre[k] = __ldcg(cache.ptr[k] + pre_h * cache.pos_stride[k]);
            int64_t acc = 0;
#pragma unroll
            for (uint32_t k = 0; k < INGOT_CUDA_MAX_K; k++)
                if (k < cache.k)
                    acc += ingot_cuda_partner_term(xs[k], cache.shift[k], cache.q[k]);
            uint32_t neg = 0;
            const uint32_t z = ingot_cuda_context_of(acc, cache.rec, cells, bases, &neg);
            word = match_symbols(p, sign_f0, sym_off, z, neg, &x0, &x1, &status);
        }
        half_renorm(&x0, &x1, active && x0 < LOW, active && x1 < LOW, &hw, v.words, v.word_count,
                    j, &status);
        bool ends_row = false;
        if (active) {
            word |= __funnelshift_r(__ldg((const uint32_t *)v.raw + raw_word),
                                    __ldg((const uint32_t *)v.raw + raw_word + 1), raw_bit) &
                    0x1Fu;
            ((uint16_t *)(uintptr_t)p->out)[lo + i] = (uint16_t)word;
            ends_row = lr.col + 1 == cols || i + 1 == n;
        }
        const uint64_t row_now = lr.row;
        if (ready) {
            raw_bit += 80;
            raw_word += raw_bit >> 5;
            raw_bit &= 31;
            step += 16;
            wait_from = 0;
            lane_rows_advance(&lr, 16, cols);
        }
        /* publish rows whose part in this block ended in this step */
        const uint32_t fin = (__ballot_sync(FULL, ends_row) >> shift) & 0xFFFFu;
        if (fin) {
            __threadfence();
            if (ends_row) {
                const uint64_t r = row_now;
                uint32_t *parts = (uint32_t *)(uintptr_t)wt->row_parts;
                if (atomicAdd(parts + r, 1u) + 1 ==
                    ingot_cuda_walk_row_parts(r, cols, wt->block_weights))
                    atomicAdd((unsigned int *)(uintptr_t)wt->rows_done, 1u);
            }
        }
#ifdef INGOT_CUDA_WALK_PROFILE
        if (has) {
            const long long now = clock64();
            pf[INGOT_CUDA_PROF_ITERS]++;
            if (!ready) {
                pf[INGOT_CUDA_PROF_WAIT_ITERS]++;
                pf[INGOT_CUDA_PROF_WAIT_CYCLES] += (unsigned long long)(now - pf_last);
            }
            pf_last = now;
        }
#endif
        /* the counters awaited, read next iteration */
        const bool whole_wait = has && !whole && !whole_ok && wpoll;
        if (lane_wait && poll)
            poll_val = *poll;
        if (whole_wait)
            wpoll_val = *wpoll;
        /* Neither half can step: wait in a tight loop that blocks on the counters' loads, so a
         * waiting warp issues a few instructions per memory latency instead of a whole iteration
         * (spinning warps take issue slots from the warp that can step). Bounded, so the
         * watchdog and the next item still run. */
        if (__all_sync(FULL, !ready && has)) { /* both halves hold an item and wait */
            for (int spin = 0; spin < 64; spin++) {
                bool go = false;
                if (lane_wait && poll) {
                    poll_val = *poll;
                    go = poll_val >= poll_need;
                } else if (whole_wait) {
                    wpoll_val = *wpoll;
                    go = wpoll_val >= wpoll_need;
                }
                if (__any_sync(FULL, go))
                    break;
            }
        }
        /* block end: the end checks, the status, then the next item */
        const bool ending = ready && step >= n;
        if (__any_sync(FULL, ending)) {
            uint32_t st = status;
            st |= (__ballot_sync(FULL, ending && (x0 != LOW || x1 != LOW)) >> shift) & 0xFFFFu
                      ? INGOT_CUDA_BAD_STATE
                      : 0;
            st |= ending && hw.base + hw.r != v.word_count ? INGOT_CUDA_BAD_WORD_COUNT : 0;
            st |= ending && v.raw_bytes != (5ull * n + 7) / 8 ? INGOT_CUDA_BAD_RAW : 0;
            st = group_or(st, 16);
            if (ending && j == 0)
                ((uint32_t *)(uintptr_t)p->status)[b] = st;
#ifdef INGOT_CUDA_WALK_PROFILE
            if (ending && j == 0 && w->profile) {
                unsigned long long *o = (unsigned long long *)(uintptr_t)w->profile +
                                        (uint64_t)pf_item * INGOT_CUDA_WALK_PROF;
                uint32_t smid;
                asm("mov.u32 %0, %%smid;" : "=r"(smid));
                pf[INGOT_CUDA_PROF_CYCLES] = (unsigned long long)(clock64() - pf_take);
                pf[INGOT_CUDA_PROF_SMID] = smid;
                for (int q = 0; q < INGOT_CUDA_WALK_PROF; q++)
                    o[q] = pf[q];
            }
#endif
            if (ending)
                has = false;
        }
    }
}
