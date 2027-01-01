/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gemm_rows.cu
 * @brief  sm_37 row-invariant kernels for batched prefill: every output row is a function of that row's
 *         inputs alone, bit for bit, whatever else shares the launch (row count, row order, tile place).
 *         fc_gemm_nt_{f32,bf16}: C[M][N] = A[M][K] . W[N][K]^T (A f32, W f32 or BF16 read as stored, no widen
 *         pass). fc_attn_prefill_qt: causal GQA flash prefill over the f32 device KV, QT query rows a block.
 *
 * @status complete
 * @issues None
 * @todo   None
 *
 * GEMM. A 64 x 64 output tile a 256-thread block, 4 x 4 outputs a thread, K in steps of 16 staged in shared
 * (double buffered). Rounding order (fixed): C[m][n] = fmaf over k = 0, 1, ..., K - 1 in order from 0.0f, one
 * accumulator; the same as the C reference fc_ref_gemm_nt (cuda/fc_gemm_ref.c), so the kernel equals it bit for
 * bit. Rows past M and columns past N read zeros and are not written. The host (fc_cuda_gemm.c) needs K % 16 == 0
 * and N % 4 == 0, 16-byte aligned A / C rows and 8-byte aligned W rows.
 *
 * Attention. Grid (ceil(npos / QT), n_head_kv), block head_dim (128) threads; QT = 32 / G query rows, so the
 * block holds 32 query heads (G = n_head / n_head_kv of them per row). Keys are visited in tiles of 16 from key
 * 0 up to the block's last query; a query's math (fixed): score = fmaf over d in order, times scale; per tile an
 * fmaxf fold, corr = expf(m_old - m_new), p_j = expf(s_j - m_new) (0 past the query's position), l = l * corr +
 * (p_0 + p_1 + ...); acc = acc * corr at the tile's first key, then acc += p_j * v_j in key order; out = acc / l.
 * A tile wholly past a query's position leaves its m, l and acc as they were (corr = 1, p = 0), so every query
 * gets the bits of a launch that held it alone.
 *
 * FC_GEMM_RED (build flag, gate only): 1 = the GEMM drops the last k step of every tile; 2 = the attention's
 * causal bound one key short.
 */

#define FC_GEMM_BM 64
#define FC_GEMM_BN 64
#define FC_GEMM_BK 16
#define FC_GEMM_PAD 4   /* shared row pad (floats): keeps the float4 reads aligned, halves bank conflicts */
#define FC_GEMM_THREADS 256

#define FC_GEMM_F32 0
#define FC_GEMM_BF16 1

/* One thread's share of a tile load: A row (t / 4), k (t % 4) * 4 .. + 3; the same for W. */
template <int WTYPE>
__device__ __forceinline__ void fc_gemm_load(const float *A, const unsigned char *W, int M, int N, int K,
                                             int w_stride, int m0, int n0, int k0, float4 *ra, float4 *rw)
{
    const int t = threadIdx.x, r = t >> 2, kk = k0 + ((t & 3) << 2);
    const int m = m0 + r, n = n0 + r;
    *ra = m < M ? *(const float4 *)(A + (size_t)m * K + kk) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (n >= N) {
        *rw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else if (WTYPE == FC_GEMM_BF16) {
        const uint2 u = *(const uint2 *)(W + (size_t)n * w_stride + (size_t)kk * 2);
        *rw = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                          __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    } else {
        *rw = *(const float4 *)(W + (size_t)n * w_stride + (size_t)kk * 4);
    }
}

__device__ __forceinline__ void fc_gemm_store(float (*As)[FC_GEMM_BM + FC_GEMM_PAD],
                                              float (*Ws)[FC_GEMM_BN + FC_GEMM_PAD], float4 ra, float4 rw)
{
    const int t = threadIdx.x, r = t >> 2, kk = (t & 3) << 2;
    As[kk][r] = ra.x;
    As[kk + 1][r] = ra.y;
    As[kk + 2][r] = ra.z;
    As[kk + 3][r] = ra.w;
    Ws[kk][r] = rw.x;
    Ws[kk + 1][r] = rw.y;
    Ws[kk + 2][r] = rw.z;
    Ws[kk + 3][r] = rw.w;
}

template <int WTYPE>
__device__ __forceinline__ void fc_gemm_body(const float *A, const unsigned char *W, float *C, int M, int N, int K,
                                             int w_stride)
{
    __shared__ __align__(16) float As[2][FC_GEMM_BK][FC_GEMM_BM + FC_GEMM_PAD];
    __shared__ __align__(16) float Ws[2][FC_GEMM_BK][FC_GEMM_BN + FC_GEMM_PAD];
    const int m0 = blockIdx.y * FC_GEMM_BM, n0 = blockIdx.x * FC_GEMM_BN;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0f;
    float4 ra, rw;
    fc_gemm_load<WTYPE>(A, W, M, N, K, w_stride, m0, n0, 0, &ra, &rw);
    fc_gemm_store(As[0], Ws[0], ra, rw);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += FC_GEMM_BK) {
        const int more = k0 + FC_GEMM_BK < K;
        if (more)   /* the next step's loads in flight under this step's FMAs */
            fc_gemm_load<WTYPE>(A, W, M, N, K, w_stride, m0, n0, k0 + FC_GEMM_BK, &ra, &rw);
#if defined(FC_GEMM_RED) && FC_GEMM_RED == 1
        const int kend = FC_GEMM_BK - 1;
#else
        const int kend = FC_GEMM_BK;
#endif
#pragma unroll
        for (int k = 0; k < kend; k++) {
            const float4 a = *(const float4 *)&As[buf][k][ty << 2];
            const float4 w = *(const float4 *)&Ws[buf][k][tx << 2];
            const float av[4] = { a.x, a.y, a.z, a.w }, wv[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = fmaf(av[i], wv[j], acc[i][j]);
        }
        if (more) {
            fc_gemm_store(As[buf ^ 1], Ws[buf ^ 1], ra, rw);
            __syncthreads();
            buf ^= 1;
        }
    }
    const int n = n0 + (tx << 2);
    if (n >= N)
        return;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int m = m0 + (ty << 2) + i;
        if (m < M)
            *(float4 *)(C + (size_t)m * N + n) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

/* FC_MK_REG(fc_gemm_nt_f32, NOSYNC, ...) grid (ceil(N / 64), ceil(M / 64)), block 256 */
extern "C" __global__ void __launch_bounds__(FC_GEMM_THREADS)
fc_gemm_nt_f32(const float *A, const unsigned char *W, float *C, int M, int N, int K, int w_stride)
{
    fc_gemm_body<FC_GEMM_F32>(A, W, C, M, N, K, w_stride);
}

extern "C" __global__ void __launch_bounds__(FC_GEMM_THREADS)
fc_gemm_nt_bf16(const float *A, const unsigned char *W, float *C, int M, int N, int K, int w_stride)
{
    fc_gemm_body<FC_GEMM_BF16>(A, W, C, M, N, K, w_stride);
}

/* ---- Causal flash prefill, QT query rows a block ---- */

#define FC_QT_HD 128    /* head_dim (one thread a dim) */
#define FC_QT_QH 32     /* query heads a block: QT rows x G */
#define FC_QT_TK 16     /* keys a tile */
#define FC_QT_KSTR (FC_QT_HD + 4)

/* q [n][n_head][128], k/v [n_head_kv][kv_cap][128] (rows [0, pos0 + n) live), out as q. G = n_head / n_head_kv
 * divides 32. Dynamic shared: fc_attn_prefill_qt_shared_bytes (fc_cuda_gemm.c). */
extern "C" __global__ void __launch_bounds__(FC_QT_HD)
fc_attn_prefill_qt(const float *q, const float *k_cache, const float *v_cache, float *out, int n, int G,
                   int kv_cap, int pos0, float scale)
{
    extern __shared__ __align__(16) float qt_sh[];
    float *q_s = qt_sh;                               /* [32][128]: query head h = row (h / G), group (h % G) */
    float *k_s = q_s + FC_QT_QH * FC_QT_HD;           /* [16][132] */
    float *v_s = k_s + FC_QT_TK * FC_QT_KSTR;         /* [16][128] */
    float *p_s = v_s + FC_QT_TK * FC_QT_HD;           /* [16][32]: p of key j for head h */
    float *m_s = p_s + FC_QT_TK * FC_QT_QH;           /* [32] running max */
    float *l_s = m_s + FC_QT_QH;                      /* [32] running sum */
    float *c_s = l_s + FC_QT_QH;                      /* [32] this tile's rescale */
    float *s_s = c_s + FC_QT_QH;                      /* [32][16] scores */
    const int tid = threadIdx.x, kvh = blockIdx.y, QT = FC_QT_QH / G, t0 = blockIdx.x * QT;
    const int n_head = gridDim.y * G;
    const int rows = n - t0 < QT ? n - t0 : QT;       /* query rows this block holds */
    const int live = rows * G;

    for (int h = 0; h < FC_QT_QH; h++) {
        const int r = h / G, g = h - r * G;
        q_s[h * FC_QT_HD + tid] =
            r < rows ? q[((size_t)(t0 + r) * n_head + (size_t)kvh * G + g) * FC_QT_HD + tid] : 0.0f;
    }
    if (tid < FC_QT_QH) {
        m_s[tid] = -__int_as_float(0x7f800000);
        l_s[tid] = 0.0f;
    }
    float acc[FC_QT_QH];
#pragma unroll
    for (int h = 0; h < FC_QT_QH; h++)
        acc[h] = 0.0f;
    const float *k_head = k_cache + (size_t)kvh * kv_cap * FC_QT_HD;
    const float *v_head = v_cache + (size_t)kvh * kv_cap * FC_QT_HD;
    const int last = pos0 + t0 + rows;                /* keys [0, last) are visible to some row */
    /* Score mapping: thread -> heads 2 * (tid / 8) + {0, 1}, keys 2 * (tid % 8) + {0, 1}. */
    const int sh = (tid >> 3) << 1, sk = (tid & 7) << 1;
    __syncthreads();
    for (int j0 = 0; j0 < last; j0 += FC_QT_TK) {
        const int tk = last - j0 < FC_QT_TK ? last - j0 : FC_QT_TK;
        for (int j = 0; j < FC_QT_TK; j++) {
            const int key = j0 + j;
            k_s[j * FC_QT_KSTR + tid] = j < tk ? k_head[(size_t)key * FC_QT_HD + tid] : 0.0f;
            v_s[j * FC_QT_HD + tid] = j < tk ? v_head[(size_t)key * FC_QT_HD + tid] : 0.0f;
        }
        __syncthreads();
        float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
        const float *qa = q_s + sh * FC_QT_HD, *qb = qa + FC_QT_HD;
        const float *ka = k_s + sk * FC_QT_KSTR, *kb = ka + FC_QT_KSTR;
        for (int d = 0; d < FC_QT_HD; d += 4) {
            const float4 a = *(const float4 *)(qa + d), b = *(const float4 *)(qb + d);
            const float4 x = *(const float4 *)(ka + d), y = *(const float4 *)(kb + d);
            d00 = fmaf(a.x, x.x, d00); d00 = fmaf(a.y, x.y, d00); d00 = fmaf(a.z, x.z, d00); d00 = fmaf(a.w, x.w, d00);
            d01 = fmaf(a.x, y.x, d01); d01 = fmaf(a.y, y.y, d01); d01 = fmaf(a.z, y.z, d01); d01 = fmaf(a.w, y.w, d01);
            d10 = fmaf(b.x, x.x, d10); d10 = fmaf(b.y, x.y, d10); d10 = fmaf(b.z, x.z, d10); d10 = fmaf(b.w, x.w, d10);
            d11 = fmaf(b.x, y.x, d11); d11 = fmaf(b.y, y.y, d11); d11 = fmaf(b.z, y.z, d11); d11 = fmaf(b.w, y.w, d11);
        }
        s_s[sh * FC_QT_TK + sk] = d00 * scale;
        s_s[sh * FC_QT_TK + sk + 1] = d01 * scale;
        s_s[(sh + 1) * FC_QT_TK + sk] = d10 * scale;
        s_s[(sh + 1) * FC_QT_TK + sk + 1] = d11 * scale;
        __syncthreads();
        if (tid < FC_QT_QH) {   /* one thread a query head: this tile's fold */
            const int h = tid, pos = pos0 + t0 + h / G;   /* the head's query position */
#if defined(FC_GEMM_RED) && FC_GEMM_RED == 2
            const int bound = pos - 1;
#else
            const int bound = pos;
#endif
            const float *sc = s_s + h * FC_QT_TK;
            float m_new = m_s[h];
            for (int j = 0; j < tk; j++)
                if (j0 + j <= bound)
                    m_new = fmaxf(m_new, sc[j]);
            const float corr = h < live ? expf(m_s[h] - m_new) : 1.0f;
            float sum = 0.0f;
            for (int j = 0; j < FC_QT_TK; j++) {
                const float pj = h < live && j < tk && j0 + j <= bound ? expf(sc[j] - m_new) : 0.0f;
                p_s[j * FC_QT_QH + h] = pj;
                sum += pj;
            }
            l_s[h] = l_s[h] * corr + sum;
            m_s[h] = m_new;
            c_s[h] = corr;
        }
        __syncthreads();
        for (int j = 0; j < tk; j++) {
            const float vv = v_s[j * FC_QT_HD + tid];
            const float *pj = p_s + j * FC_QT_QH;
#pragma unroll
            for (int h = 0; h < FC_QT_QH; h++) {
                if (j == 0)
                    acc[h] *= c_s[h];
                acc[h] += pj[h] * vv;
            }
        }
        __syncthreads();   /* the next tile overwrites k_s, v_s, s_s and p_s */
    }
#pragma unroll
    for (int h = 0; h < FC_QT_QH; h++) {
        const int r = h / G, g = h - r * G;
        if (r < rows)
            out[((size_t)(t0 + r) * n_head + (size_t)kvh * G + g) * FC_QT_HD + tid] = acc[h] / l_s[h];
    }
}
