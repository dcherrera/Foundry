/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file   fused_router_topk.cuh
 * @brief  fc_fused_multi's router top-k epilogue (ep 5): the rank router in the router's last block.
 *
 * Included by fused_layer.cu inside its extern "C" block. fc_fu_router_topk is
 * moe_routing.cu's fc_moe_router_topk_rank body, duplicated (PTX modules are standalone) with
 * the same operations in the same order, so top_idx, top_wt and the rewritten logits are that
 * kernel's bits. It runs on one 256-thread block over n_expert = 256 logits (the host admits
 * ep 5 only then), the block the fused launch's router segment finishes on: every router block
 * stores its row, fences and takes a ticket; the block that takes the last ticket sees every row
 * and selects, then resets the ticket word for the next launch (graph replays included).
 *
 * FC_FU_TOPK_RED (test-only): the block with the first ticket selects, before most rows have
 * landed: the fused test's bit check must fail.
 *
 * @status Working.
 * @issues None
 * @todo   None
 */

#ifndef FC_FUSED_ROUTER_TOPK_CUH
#define FC_FUSED_ROUTER_TOPK_CUH

#define FC_FU_TOPK_EXPERT 256   /* n_expert == blockDim.x == 256 */
#define FC_FU_TOPK_MAX 32       /* k <= 32, as fc_moe_router_rank_ok */
/* Floats of the launch's dynamic shared memory the epilogue carves (no static shared: that
 * would cost every fused block occupancy); fc_cuda.c gives an ep 5 launch at least this. */
#define FC_FU_TOPK_SHARED_FLOATS 600

/* moe_routing.cu fc_moe_router_beats. */
__device__ __forceinline__ int fc_fu_router_beats(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai >= 0 && (bi < 0 || ai < bi));
}

/* fc_moe_router_topk_rank's body for one token (n_expert = blockDim.x = 256), its shared
 * arrays carved from sm (FC_FU_TOPK_SHARED_FLOATS). lg is read volatile: the other blocks'
 * rows, fenced before their tickets. */
__device__ __forceinline__ void fc_fu_router_topk(float *sm, float *lg, int *ti, float *tw,
                                                  int n_expert, int k,
                                                  float expert_weights_scale) {
    float *sp = sm;                                          /* [256] */
    int *ssi = (int *)(sm + FC_FU_TOPK_EXPERT);              /* [256] */
    float *swv = sm + 2 * FC_FU_TOPK_EXPERT;                 /* [8] */
    int *swi = (int *)(swv + 8);                             /* [8] */
    float *selv = swv + 16;                                  /* [32] */
    int *seli = (int *)(selv + FC_FU_TOPK_MAX);              /* [32] */
    float *sbc = selv + 2 * FC_FU_TOPK_MAX;                  /* [2] */
    float &st_v = sbc[2];
    int &st_i = *(int *)(sbc + 3);
    int &s_nsurv = *(int *)(sbc + 4);

    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int nwarp = blockDim.x >> 5;
    int live = tid < n_expert;

    float x = live ? *(volatile float *)&lg[tid] : 0.0f;
    if (tid < k) { selv[tid] = -1.0f; seli[tid] = -1; }

    /* Softmax pass 1: max */
    float mx = live ? (x > -1e30f ? x : -1e30f) : -1e30f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor(mx, off);
        if (o > mx) mx = o;
    }
    if (lane == 0) swv[warp] = mx;
    __syncthreads();
    mx = swv[0];
    for (int w = 1; w < nwarp; w++)
        if (swv[w] > mx) mx = swv[w];

    /* Softmax pass 2: exp(x - max), the block kernel's sum tree */
    float ev = live ? expf(x - mx) : 0.0f;
    sp[tid] = ev;
    for (int st = n_expert / 2; st >= 32; st >>= 1) {
        __syncthreads();
        if (tid < st)
            sp[tid] = sp[tid] + sp[tid + st];
    }
    __syncthreads();
    if (warp == 0) {
        float sum = sp[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_down(sum, off);
        if (lane == 0) sbc[0] = 1.0f / sum;
    }
    __syncthreads();
    float p = ev * sbc[0];

    /* Selection by rank among survivors (see fc_moe_router_topk_rank). */
    float cv = (live && p == p) ? p : -1.0f;
    int ci = (live && p == p) ? tid : -1;
    float wv = cv;
    int wi = ci;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(wv, off);
        int oi = __shfl_xor(wi, off);
        if (fc_fu_router_beats(ov, oi, wv, wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) { swv[warp] = wv; swi[warp] = wi; }
    if (tid == 0) { st_v = -1.0f; st_i = -1; s_nsurv = 0; }
    __syncthreads();
    if (tid < nwarp && k <= nwarp) {
        int rank = 0;
        for (int w = 0; w < nwarp; w++)
            rank += fc_fu_router_beats(swv[w], swi[w], swv[tid], swi[tid]);
        if (rank == k - 1) { st_v = swv[tid]; st_i = swi[tid]; }
    }
    __syncthreads();
    int keep = ci >= 0 && !fc_fu_router_beats(st_v, st_i, cv, ci);
    if (keep) {
        int pos = atomicAdd(&s_nsurv, 1);
        sp[pos] = cv;
        ssi[pos] = ci;
    }
    __syncthreads();
    int chosen = 0;
    if (keep) {
        int ns = s_nsurv, rank = 0;
        for (int j = 0; j < ns; j++)
            rank += fc_fu_router_beats(sp[j], ssi[j], cv, ci);
        if (rank < k) { selv[rank] = cv; seli[rank] = ci; chosen = 1; }
    }
    if (live)
        lg[tid] = chosen ? -1.0f : p;
    __syncthreads();

    /* norm_topk_prob + expert_weights_scale. */
    if (tid == 0) {
        float wt_sum = 0.0f;
        for (int s = 0; s < k; s++)
            wt_sum += selv[s];
        float inv_wt = (wt_sum > 0.0f) ? (1.0f / wt_sum) : 0.0f;
        sbc[1] = expert_weights_scale * inv_wt;
    }
    __syncthreads();
    if (tid < k) {
        ti[tid] = seli[tid];
        tw[tid] = selv[tid] * sbc[1];
    }
}

/* After a router row block stored its row (ep 5): the ticket, and in the last block the
 * selection. aux0 = the ticket word (int, 0 between launches), aux1 = top_idx[k],
 * aux2 = top_wt[k], k = flags >> 8, expert_weights_scale 1. */
__device__ __forceinline__ void fc_fu_router_tail(float *sm, float *logits, int rows, int k,
                                                  unsigned long long ticket_word,
                                                  unsigned long long top_idx,
                                                  unsigned long long top_wt) {
    int &s_last = *(int *)(sm + FC_FU_TOPK_SHARED_FLOATS - 1);
    int *ticket = (int *)(size_t)ticket_word;
    if (threadIdx.x == 0) {
#ifdef FC_FU_TOPK_RED
        const int t = atomicAdd(ticket, 1);
        s_last = t == 0;   /* selects on the first ticket: most rows not stored yet */
        if (t == rows - 1)
            *ticket = 0;
#else
        __threadfence();   /* this block's row before its ticket */
        s_last = atomicAdd(ticket, 1) == rows - 1;
#endif
    }
    __syncthreads();
    if (!s_last)
        return;
#ifndef FC_FU_TOPK_RED
    __threadfence();
#endif
    fc_fu_router_topk(sm, logits, (int *)(size_t)top_idx, (float *)(size_t)top_wt, rows, k, 1.0f);
#ifndef FC_FU_TOPK_RED
    if (threadIdx.x == 0)
        *ticket = 0;
#endif
}

#endif /* FC_FUSED_ROUTER_TOPK_CUH */
