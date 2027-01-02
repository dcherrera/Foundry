/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   ssm_gdn_fused.cuh
 * @brief  The one-token Gated DeltaNet chain in one launch (included by ssm_gated_delta.cu,
 *         inside its extern "C").
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * fc_ssm_gdn_fused_w8 runs, for one token, what these launches run one after another:
 *   fc_sigmoid (beta), fc_ssm_decay_gate (alpha), fc_ssm_conv1d_silu (k = 4), fc_ssm_qknorm_gqa,
 *   fc_ssm_recurrence_seq_warp8 (n = 1) and fc_ssm_gated_norm_gate (S threads).
 * Every value is computed by the same expression as in the kernel it replaces, so every output
 * (the gated output, y, the recurrent state, the conv state) has the same bits.
 *
 * Grid (S / 16, n_v_heads, rows), block 128 = S (S == FC_SSM_WARP_S). Block (bx, h) owns state columns
 * j = 16 bx .. 16 bx + 15 of V head h (the warp8 mapping), and K head kh = h % n_k_heads (GQA
 * interleaved: vh = r * n_k_heads + kh).
 *   1. Gates of head h (thread 0): beta = sigmoid(beta_raw), decay = expf(ssm_a * softplus(.)).
 *   2. Conv: thread i computes q channel kh S + i and k channel key_dim + kh S + i from the conv
 *      state (every block of kh does, the same values); threads i < 16 compute, and roll, the v
 *      channels of the block's columns (no other block reads them). The q / k channels of kh are
 *      read by (S / 16) * (n_v_heads / n_k_heads) blocks: each counts itself in cnt[kh] after
 *      its reads, and the last one rolls them and resets the count.
 *   3. q / k L2 norm of kh in shared memory (fc_ssm_qknorm_gqa's tree over S threads).
 *   4. The warp8 recurrence with q, k, v from shared memory; y to global.
 *   5. The last of the S / 16 blocks of head h (count cnt[n_k_heads + h]) runs the gated norm
 *      over the head's S values of y and resets its count.
 * cnt: n_k_heads + n_v_heads unsigned ints per row, zero before the first call; every call
 * leaves them zero, so graph replays see the same. FC_SSM_GDN_FUSE_RED (red build only): 1 = q divided by its
 * norm instead of multiplied by the reciprocal (a rounding-only change).
 */

#define FC_SSM_GDN_FUSE_COLS 16   /* = FC_SSM_W8_COLS */
#ifndef FC_SSM_GDN_FUSE_RED
#define FC_SSM_GDN_FUSE_RED 0
#endif

__device__ __forceinline__ float fc_ssm_gdn_conv4(const float *qkv, const float *weight,
                                                  const float *conv_state, int c) {
    const float *cw = weight + (size_t)c * 4;
    const float *cs = conv_state + (size_t)c * 3;
    float acc = qkv[c] * cw[3];   /* fc_ssm_conv1d_silu: mul, then the fmas in t order */
    acc = __fmaf_rn(cs[0], cw[0], acc);
    acc = __fmaf_rn(cs[1], cw[1], acc);
    acc = __fmaf_rn(cs[2], cw[2], acc);
    return fc_ssm_silu(acc);
}

__device__ __forceinline__ void fc_ssm_gdn_roll4(const float *qkv, float *conv_state, int c) {
    float *cs = conv_state + (size_t)c * 3;
    cs[0] = cs[1];
    cs[1] = cs[2];
    cs[2] = qkv[c];
}

/* Up to FC_SSM_GDN_ROWS_MAX tokens of different sequences (row r = blockIdx.z): each its own
 * recurrent and conv state; qkv, alpha, beta_raw, z, y and gated hold the rows one after another,
 * and cnt a set of counters per row. Passed by value (a graph records it). */
#define FC_SSM_GDN_ROWS_MAX 4
typedef struct {
    float *s[FC_SSM_GDN_ROWS_MAX], *conv[FC_SSM_GDN_ROWS_MAX];
} fc_ssm_gdn_states;

/* FC_MK_REG is not used: a megakernel does not run this (the host keeps the separate kernels
 * there). */
__global__ void fc_ssm_gdn_fused_w8(fc_ssm_gdn_states states, const float *qkv,
                                    const float *conv_w, const float *alpha,
                                    const float *ssm_dt, const float *ssm_a,
                                    const float *beta_raw, const float *z,
                                    const float *norm_w, float *y, float *gated,
                                    unsigned *cnt, int n_k_heads, int n_v_heads,
                                    float scale, float eps, int gate_sigmoid) {
    __shared__ float sh_q[FC_SSM_WARP_S], sh_k[FC_SSM_WARP_S];
    __shared__ float4 sh_qn[FC_SSM_WARP_S / 4], sh_kn[FC_SSM_WARP_S / 4];
    __shared__ float sh_v[FC_SSM_GDN_FUSE_COLS], sh_gate[2];
    __shared__ int sh_last;
    const int S = FC_SSM_WARP_S;
    const int i = (int)threadIdx.x;
    const int h = blockIdx.y, kh = h % n_k_heads;
    const int key_dim = n_k_heads * S;
    const int j0 = blockIdx.x * FC_SSM_GDN_FUSE_COLS;
    const int ri = blockIdx.z;   /* this block's row (token) */
    const size_t val = (size_t)n_v_heads * S, conv_dim = 2 * (size_t)key_dim + val;
    float *s = states.s[ri], *conv_state = states.conv[ri];
    qkv += ri * conv_dim;
    alpha += (size_t)ri * n_v_heads;
    beta_raw += (size_t)ri * n_v_heads;
    z += ri * val;
    y += ri * val;
    gated += ri * val;
    cnt += (size_t)ri * (n_k_heads + n_v_heads);

    /* 1. gates (fc_sigmoid; fc_ssm_decay_gate, then the recurrence's expf) */
    if (i == 0) {
        sh_gate[1] = 1.0f / (1.0f + expf(-beta_raw[h]));
        float v = alpha[h] + ssm_dt[h];
        float sp = (v > 20.0f) ? v : log1pf(expf(v));
        float g = ssm_a[h] * sp;
        sh_gate[0] = expf(g);
    }
    /* 2. conv of this K head's q / k channels, and of this block's v channels */
    const float qv = fc_ssm_gdn_conv4(qkv, conv_w, conv_state, kh * S + i);
    const float kv = fc_ssm_gdn_conv4(qkv, conv_w, conv_state, key_dim + kh * S + i);
    if (i < FC_SSM_GDN_FUSE_COLS) {
        const int c = 2 * key_dim + h * S + j0 + i;
        sh_v[i] = fc_ssm_gdn_conv4(qkv, conv_w, conv_state, c);
        fc_ssm_gdn_roll4(qkv, conv_state, c);
    }
    /* 3. q / k L2 norm (fc_ssm_qknorm_gqa: squares in shared, then the tree) */
    sh_q[i] = qv * qv;
    sh_k[i] = kv * kv;
    __syncthreads();
    if (i == 0) {
        const unsigned readers = (unsigned)(gridDim.x * (n_v_heads / n_k_heads));
        sh_last = atomicAdd(&cnt[kh], 1u) == readers - 1u;
    }
    for (int stride = S >> 1; stride > 0; stride >>= 1) {
        if (i < stride) {
            sh_q[i] += sh_q[i + stride];
            sh_k[i] += sh_k[i + stride];
        }
        __syncthreads();
    }
    if (sh_last) {   /* every reader of kh's q / k conv state is past its reads */
        fc_ssm_gdn_roll4(qkv, conv_state, kh * S + i);
        fc_ssm_gdn_roll4(qkv, conv_state, key_dim + kh * S + i);
        if (i == 0)
            cnt[kh] = 0u;
    }
    float inv_q = 1.0f / fmaxf(sqrtf(sh_q[0]), eps);
    float inv_k = 1.0f / fmaxf(sqrtf(sh_k[0]), eps);
#if FC_SSM_GDN_FUSE_RED == 1
    ((float *)sh_qn)[i] = qv / fmaxf(sqrtf(sh_q[0]), eps);
#else
    ((float *)sh_qn)[i] = qv * inv_q;
#endif
    ((float *)sh_kn)[i] = kv * inv_k;
    __syncthreads();

    /* 4. fc_ssm_recurrence_seq_warp8 at one position, q / k / v from shared memory */
    const int lane = (int)(threadIdx.x & 31u);
    const int l = lane & (FC_SSM_W8_LANES - 1);
    const int jl = (int)(threadIdx.x >> 5) * 4 + (lane >> 3);
    const int j = j0 + jl;
    const float decay = sh_gate[0];
    const float beta_h = sh_gate[1];
    const size_t row_off = ((size_t)h * S + j) * S;
    float *row = s + row_off + 4 * l;
    float4 r[4], kq[4], qq[4];
    fc_ssm_w8_load(r, row);
#pragma unroll
    for (int e = 0; e < 4; e++) {
        kq[e] = sh_kn[l + 8 * e];
        qq[e] = sh_qn[l + 8 * e];
    }
#pragma unroll
    for (int e = 0; e < 4; e++)
        r[e] = fc_ssm_f4_scale(r[e], decay);
    const float pred = fc_ssm_w8_tree_dot(r, kq);
    const float delta = __fmul_rn(__fsub_rn(sh_v[jl], pred), beta_h);
#pragma unroll
    for (int e = 0; e < 4; e++)
        r[e] = fc_ssm_f4_update(kq[e], delta, r[e]);
    const float out = fc_ssm_w8_tree_dot(r, qq);
    fc_ssm_w8_store(row, r);
    if (l == 0)
        y[(size_t)h * S + j] = __fmul_rn(out, scale);

    /* 5. the last block of head h: fc_ssm_gated_norm_gate over the head (S threads) */
    __threadfence();
    __syncthreads();
    if (i == 0)
        sh_last = atomicAdd(&cnt[n_k_heads + h], 1u) == gridDim.x - 1u;
    __syncthreads();
    if (!sh_last)
        return;
    __threadfence();
    const volatile float *yh = y + (size_t)h * S;
    const float yv = yh[i];
    float sum_sq = 0.0f;
    sum_sq += yv * yv;
    sh_q[i] = sum_sq;
    __syncthreads();
    for (int stride = S >> 1; stride > 0; stride >>= 1) {
        if (i < stride)
            sh_q[i] += sh_q[i + stride];
        __syncthreads();
    }
    float inv_rms = 1.0f / sqrtf(sh_q[0] / (float)S + eps);
    const float zd = z[(size_t)h * S + i];
    float g = gate_sigmoid ? 1.0f / (1.0f + expf(-zd)) : fc_ssm_silu(zd);
    gated[(size_t)h * S + i] = yv * inv_rms * norm_w[i] * g;
    if (i == 0)
        cnt[n_k_heads + h] = 0u;
}
