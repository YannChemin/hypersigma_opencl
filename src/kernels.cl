/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      OpenCL kernels for HyperSIGMA inference (P2). Embedded
 *               into the library at build time (cmake/embed_kernels.cmake,
 *               symbol kernels_cl). This file carries the GEMM family:
 *               gemm (64 x 64 tile), gemm_big (128 x 128 tile, float4
 *               register blocks) and the CPU-profile variants without
 *               local memory, all with the fused epilogue
 *               act(alpha * A op B + bias) + R.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

/* Tensor layout convention: activations are token-major (row = spatial
 * position or token, column = channel), which makes every nn.Linear and
 * 1x1 convolution a plain row-major GEMM against the PyTorch [out, in]
 * weight matrix.
 *
 * Storage type T of every tensor operand (weights and activations):
 * IEEE half when built with -DHSCL_F16 (precision=fp16), float
 * otherwise. Arithmetic is always float: half operands are loaded with
 * vload_half (core OpenCL, needs no cl_khr_fp16) and implicitly
 * converted to float (half -> float is the one implicit numeric
 * promotion of OpenCL C; convert_half4 does not exist portably), the
 * accumulation stays float, results are stored back with vstore_half
 * (round to nearest even).
 *
 * Element-wise kernels index with 32-bit integers where the size allows:
 * 64-bit division is emulated on GPUs. The host keeps every tensor
 * below 2^31 elements. */

#ifdef HSCL_F16
#define T half
#define LDF(p, i) vload_half(0, (p) + (i))
#define LDF4(p) vload_half4(0, (p))
#define LDF8(p) vload_half8(0, (p))
#define STF(p, v) vstore_half((v), 0, (p))
#define STF4(p, v) vstore_half4((v), 0, (p))
#else
#define T float
#define LDF(p, i) ((p)[i])
#define LDF4(p) vload4(0, (p))
#define LDF8(p) vload8(0, (p))
#define STF(p, v) ((p)[0] = (v))
#define STF4(p, v) vstore4((v), 0, (p))
#endif

#define ACT_NONE 0
#define ACT_GELU 1
#define ACT_RELU 2

float gelu_erf(float x)
{
    return 0.5f * x * (1.0f + erf(x * 0.70710678118654752f));
}

float apply_act(float v, int act)
{
    if (act == ACT_GELU)
        return gelu_erf(v);
    if (act == ACT_RELU)
        return fmax(v, 0.0f);
    return v;
}

/* Batched GEMM: C = act(alpha * A * op(B) + bias) + R.
 *
 * A is M x K row-major (lda). With transb != 0, B is stored N x K (the
 * PyTorch Linear weight layout, B(k, n) = B[n * ldb + k]); otherwise B
 * is K x N (B(k, n) = B[k * ldb + n]). Batch index b = get_group_id(2)
 * is split into (b / nb1, b % nb1), each part with its own element
 * stride per operand; a stride of 0 shares an operand across that batch
 * axis. Element offsets aoff/boff/coff/roff select sub-matrices of the
 * buffers. R, when used, has C's layout and may alias C for in-place
 * residual updates.
 *
 * Generic version: 64 x 64 output tile per work-group of 16 x 16 items,
 * each item computing a 4 x 4 register block. */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
gemm(const int M, const int N, const int K, __global const T *A,
     const long aoff, const int lda, const long sa0, const long sa1,
     __global const T *B, const long boff, const int ldb, const long sb0,
     const long sb1, const int transb, __global T *C, const long coff,
     const int ldc, const long sc0, const long sc1, const int nb1,
     __global const T *bias, __global const T *R, const long roff,
     const float alpha, const int act)
{
    __local float As[16][65];
    __local float Bs[16][65];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 64;
    const int b = get_group_id(2);
    const long b0 = b / nb1, b1 = b % nb1;
    float acc[4][4];
    int i, j, k, l;

    A += aoff + b0 * sa0 + b1 * sa1;
    B += boff + b0 * sb0 + b1 * sb1;
    C += coff + b0 * sc0 + b1 * sc1;
    if (R)
        R += roff + b0 * sc0 + b1 * sc1;

    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        for (l = 0; l < 4; l++) {
            const int idx = tid + l * 256;
            const int r = idx >> 4, c = idx & 15;
            const int gm = m0 + r, gk = k0 + c;

            As[c][r] =
                (gm < M && gk < K) ? LDF(A + (long)gm * lda + gk, 0) : 0.0f;
            if (transb) {
                const int gn = n0 + r;

                Bs[c][r] =
                    (gn < N && gk < K) ? LDF(B + (long)gn * ldb + gk, 0) : 0.0f;
            }
            else {
                const int kk = idx >> 6, nn = idx & 63;
                const int gk2 = k0 + kk, gn = n0 + nn;

                Bs[kk][nn] = (gn < N && gk2 < K)
                                 ? LDF(B + (long)gk2 * ldb + gn, 0)
                                 : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (k = 0; k < 16; k++) {
            float a[4], bb[4];

            for (i = 0; i < 4; i++)
                a[i] = As[k][ty + 16 * i];
            for (j = 0; j < 4; j++)
                bb[j] = Bs[k][tx + 16 * j];
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    acc[i][j] = mad(a[i], bb[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (i = 0; i < 4; i++) {
        const int m = m0 + ty + 16 * i;

        if (m >= M)
            continue;
        for (j = 0; j < 4; j++) {
            const int n = n0 + tx + 16 * j;
            float v;

            if (n >= N)
                continue;
            v = alpha * acc[i][j];
            if (bias)
                v += LDF(bias + n, 0);
            v = apply_act(v, act);
            if (R)
                v += LDF(R + (long)m * ldc + n, 0);
            STF(C + (long)m * ldc + n, v);
        }
    }
}

/* Epilogue of gemm_big: one row of an 8 x 8 register block. */
void store_row8(__global T *C, __global const T *R, __global const T *bias,
                const int m, const int n, const int M, const int N,
                const int ldc, const float alpha, const int act,
                const float4 lo, const float4 hi)
{
    const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};

    if (m >= M)
        return;
    for (int j = 0; j < 8; j++) {
        float x;

        if (n + j >= N)
            return;
        x = alpha * v[j];
        if (bias)
            x += LDF(bias + n + j, 0);
        x = apply_act(x, act);
        if (R)
            x += LDF(R + (long)m * ldc + n + j, 0);
        STF(C + (long)m * ldc + n + j, x);
    }
}

/* Rank-1 update of the 8 x 8 block row r from A column value s. */
#define ROW_FMA(r, s)                                                          \
    c##r##0 = mad((float4)(s), b0, c##r##0);                                   \
    c##r##1 = mad((float4)(s), b1, c##r##1)

/* Same contract as gemm, for large operands whose row starts are at
 * least 8-byte (fp16) or 16-byte (fp32) aligned, i.e. lda, ldb, K and
 * all offsets/strides multiples of 4 elements (checked by the host):
 * 128 x 128 output tile per 16 x 16 work-group, 8 x 8 register block
 * per item held in explicit float4 accumulators (private arrays of that
 * size end up in scratch memory with Mesa, costing a factor of 70),
 * vector loads. */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
gemm_big(const int M, const int N, const int K, __global const T *A,
         const long aoff, const int lda, const long sa0, const long sa1,
         __global const T *B, const long boff, const int ldb, const long sb0,
         const long sb1, const int transb, __global T *C, const long coff,
         const int ldc, const long sc0, const long sc1, const int nb1,
         __global const T *bias, __global const T *R, const long roff,
         const float alpha, const int act)
{
    __local float As[16][132];
    __local float Bs[16][132];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int n0 = get_group_id(0) * 128, m0 = get_group_id(1) * 128;
    const int b = get_group_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float4 c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    float4 c20 = 0.0f, c21 = 0.0f, c30 = 0.0f, c31 = 0.0f;
    float4 c40 = 0.0f, c41 = 0.0f, c50 = 0.0f, c51 = 0.0f;
    float4 c60 = 0.0f, c61 = 0.0f, c70 = 0.0f, c71 = 0.0f;

    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int l = 0; l < 2; l++) {
            const int idx = tid + l * 256;
            const int r = idx >> 2, kq = (idx & 3) * 4;
            const int gm = m0 + r, gk = k0 + kq;
            float4 v = 0.0f;

            if (gm < M && gk < K)
                v = LDF4(A + (long)gm * lda + gk);
            As[kq][r] = v.x;
            As[kq + 1][r] = v.y;
            As[kq + 2][r] = v.z;
            As[kq + 3][r] = v.w;

            if (transb) {
                const int gn = n0 + r;

                v = 0.0f;
                if (gn < N && gk < K)
                    v = LDF4(B + (long)gn * ldb + gk);
                Bs[kq][r] = v.x;
                Bs[kq + 1][r] = v.y;
                Bs[kq + 2][r] = v.z;
                Bs[kq + 3][r] = v.w;
            }
            else {
                const int kk = idx >> 5, nq = (idx & 31) * 4;
                const int gk2 = k0 + kk, gn = n0 + nq;

                v = 0.0f;
                if (gk2 < K) {
                    __global const T *bp = B + (long)gk2 * ldb + gn;

                    if (gn + 3 < N)
                        v = LDF4(bp);
                    else {
                        if (gn < N)
                            v.x = LDF(bp, 0);
                        if (gn + 1 < N)
                            v.y = LDF(bp, 1);
                        if (gn + 2 < N)
                            v.z = LDF(bp, 2);
                    }
                }
                vstore4(v, 0, &Bs[kk][nq]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 16; k++) {
            const float4 a0 = vload4(0, &As[k][ty * 8]);
            const float4 a1 = vload4(0, &As[k][ty * 8 + 4]);
            const float4 b0 = vload4(0, &Bs[k][tx * 8]);
            const float4 b1 = vload4(0, &Bs[k][tx * 8 + 4]);

            ROW_FMA(0, a0.x);
            ROW_FMA(1, a0.y);
            ROW_FMA(2, a0.z);
            ROW_FMA(3, a0.w);
            ROW_FMA(4, a1.x);
            ROW_FMA(5, a1.y);
            ROW_FMA(6, a1.z);
            ROW_FMA(7, a1.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    store_row8(C, R, bias, m0 + ty * 8 + 0, n0 + tx * 8, M, N, ldc, alpha, act,
               c00, c01);
    store_row8(C, R, bias, m0 + ty * 8 + 1, n0 + tx * 8, M, N, ldc, alpha, act,
               c10, c11);
    store_row8(C, R, bias, m0 + ty * 8 + 2, n0 + tx * 8, M, N, ldc, alpha, act,
               c20, c21);
    store_row8(C, R, bias, m0 + ty * 8 + 3, n0 + tx * 8, M, N, ldc, alpha, act,
               c30, c31);
    store_row8(C, R, bias, m0 + ty * 8 + 4, n0 + tx * 8, M, N, ldc, alpha, act,
               c40, c41);
    store_row8(C, R, bias, m0 + ty * 8 + 5, n0 + tx * 8, M, N, ldc, alpha, act,
               c50, c51);
    store_row8(C, R, bias, m0 + ty * 8 + 6, n0 + tx * 8, M, N, ldc, alpha, act,
               c60, c61);
    store_row8(C, R, bias, m0 + ty * 8 + 7, n0 + tx * 8, M, N, ldc, alpha, act,
               c70, c71);
}

/* Epilogue shared by the CPU GEMMs: one output element. */
void store_one(__global T *C, __global const T *R, __global const T *bias,
               const int m, const int n, const int ldc, const float alpha,
               const int act, const float v)
{
    float x = alpha * v;

    if (bias)
        x += LDF(bias + n, 0);
    x = apply_act(x, act);
    if (R)
        x += LDF(R + (long)m * ldc + n, 0);
    STF(C + (long)m * ldc + n, x);
}

float hsum8(const float8 v)
{
    const float4 s = v.lo + v.hi;

    return s.x + s.y + s.z + s.w;
}

/* CPU GEMMs (profile=cpu), same contract as gemm. No local memory and no
 * barriers, which PoCL turns into slow scalar loops: each work-item owns
 * a register block and streams the contiguous axis with float8 loads.
 *
 * transb != 0 (B stored N x K, the Linear weight layout): work-item
 * (n / 4, m / 2) computes 2 x 4 outputs, dot products along K. */
__kernel void gemm_cpu_t(const int M, const int N, const int K,
                         __global const T *A, const long aoff, const int lda,
                         const long sa0, const long sa1, __global const T *B,
                         const long boff, const int ldb, const long sb0,
                         const long sb1, const int transb, __global T *C,
                         const long coff, const int ldc, const long sc0,
                         const long sc1, const int nb1, __global const T *bias,
                         __global const T *R, const long roff,
                         const float alpha, const int act)
{
    const int n0 = get_global_id(0) * 4, m0 = get_global_id(1) * 2;
    const int b = get_global_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float8 s[2][4];
    float t[2][4];
    int i, j, k;

    if (m0 >= M || n0 >= N)
        return;
    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++)
            s[i][j] = 0.0f;
    if (m0 + 1 < M && n0 + 3 < N) {
        for (k = 0; k + 8 <= K; k += 8) {
            const float8 a0 = LDF8(A + (long)m0 * lda + k);
            const float8 a1 = LDF8(A + (long)(m0 + 1) * lda + k);

            for (j = 0; j < 4; j++) {
                const float8 bv = LDF8(B + (long)(n0 + j) * ldb + k);

                s[0][j] = mad(a0, bv, s[0][j]);
                s[1][j] = mad(a1, bv, s[1][j]);
            }
        }
    }
    else
        k = 0;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++) {
            const int m = m0 + i, n = n0 + j;
            float v = hsum8(s[i][j]);
            int kk;

            if (m >= M || n >= N)
                continue;
            for (kk = k; kk < K; kk++)
                v = mad(LDF(A + (long)m * lda + kk, 0),
                        LDF(B + (long)n * ldb + kk, 0), v);
            t[i][j] = v;
            store_one(C, R, bias, m, n, ldc, alpha, act, t[i][j]);
        }
}

/* transb == 0 (B stored K x N): work-item (n / 8, m / 4) computes 4 x 8
 * outputs, one float8 row of B per step of K. */
__kernel void gemm_cpu_n(const int M, const int N, const int K,
                         __global const T *A, const long aoff, const int lda,
                         const long sa0, const long sa1, __global const T *B,
                         const long boff, const int ldb, const long sb0,
                         const long sb1, const int transb, __global T *C,
                         const long coff, const int ldc, const long sc0,
                         const long sc1, const int nb1, __global const T *bias,
                         __global const T *R, const long roff,
                         const float alpha, const int act)
{
    const int n0 = get_global_id(0) * 8, m0 = get_global_id(1) * 4;
    const int b = get_global_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float8 c[4];
    int i, j, k;

    if (m0 >= M || n0 >= N)
        return;
    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (i = 0; i < 4; i++)
        c[i] = 0.0f;
    if (n0 + 7 < N) {
        for (k = 0; k < K; k++) {
            const float8 bv = LDF8(B + (long)k * ldb + n0);

            for (i = 0; i < 4; i++)
                if (m0 + i < M)
                    c[i] = mad((float8)LDF(A + (long)(m0 + i) * lda + k, 0), bv,
                               c[i]);
        }
        for (i = 0; i < 4 && m0 + i < M; i++) {
            const float v[8] = {c[i].s0, c[i].s1, c[i].s2, c[i].s3,
                                c[i].s4, c[i].s5, c[i].s6, c[i].s7};

            for (j = 0; j < 8; j++)
                store_one(C, R, bias, m0 + i, n0 + j, ldc, alpha, act, v[j]);
        }
        return;
    }
    for (i = 0; i < 4 && m0 + i < M; i++)
        for (j = 0; j < 8 && n0 + j < N; j++) {
            float v = 0.0f;

            for (k = 0; k < K; k++)
                v = mad(LDF(A + (long)(m0 + i) * lda + k, 0),
                        LDF(B + (long)k * ldb + n0 + j, 0), v);
            store_one(C, R, bias, m0 + i, n0 + j, ldc, alpha, act, v);
        }
}

/* LayerNorm over rows of length C (PyTorch nn.LayerNorm semantics:
 * biased variance, eps inside the sqrt). W and B are the affine
 * parameters (NULL: none); R, when used, is added after the affine
 * step (the fused residual add of TODO P2). One work-group per row,
 * two local-memory reductions (sum, then sum of squares). */
__kernel __attribute__((reqd_work_group_size(256, 1, 1))) void
layernorm(__global T *Y, __global const T *X, __global const T *W,
          __global const T *B, __global const T *R, const long row_stride,
          const int rows, const int C, const float eps)
{
    __local float red[256];
    const int row = get_group_id(0);
    const int tid = get_local_id(0);
    const int nw = 256;
    __global const T *x = X + (long)row * row_stride;
    float s = 0.0f, s2 = 0.0f;
    int i;

    if (row >= rows)
        return;
    for (i = tid; i < C; i += nw) {
        const float v = LDF(x + i, 0);

        s += v;
        s2 += v * v;
    }
    red[tid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st)
            red[tid] += red[tid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = red[0] / (float)C;
    barrier(CLK_LOCAL_MEM_FENCE);
    red[tid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st)
            red[tid] += red[tid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float var = red[0] / (float)C - mean * mean;
    const float inv = rsqrt(var + eps);

    for (i = tid; i < C; i += nw) {
        float v = (LDF(x + i, 0) - mean) * inv;

        if (W)
            v *= LDF(W + i, 0);
        if (B)
            v += LDF(B + i, 0);
        if (R)
            v += LDF(R + (long)row * row_stride + i, 0);
        STF(Y + (long)row * row_stride + i, v);
    }
}

/* CPU layernorm (profile=cpu), same contract as layernorm. One work
 * item per row, no local memory and no barriers: PoCL turns the
 * barrier pattern of the GPU kernel into slow scalar loops (and its
 * small-grid path crashes on it), and a row of <= 768 floats is cheap
 * to reduce serially. Two-pass variance, as PyTorch. */
__kernel void layernorm_cpu(__global T *Y, __global const T *X,
                            __global const T *W, __global const T *B,
                            __global const T *R, const long row_stride,
                            const int rows, const int C, const float eps)
{
    const int row = get_global_id(0);
    __global const T *x = X + (long)row * row_stride;
    float s = 0.0f, mean, var = 0.0f, inv;
    int i;

    if (row >= rows)
        return;
    for (i = 0; i < C; i++)
        s += LDF(x + i, 0);
    mean = s / (float)C;
    for (i = 0; i < C; i++) {
        const float d = LDF(x + i, 0) - mean;

        var += d * d;
    }
    var /= (float)C;
    inv = rsqrt(var + eps);
    for (i = 0; i < C; i++) {
        float v = (LDF(x + i, 0) - mean) * inv;

        if (W)
            v *= LDF(W + i, 0);
        if (B)
            v += LDF(B + i, 0);
        if (R)
            v += LDF(R + (long)row * row_stride + i, 0);
        STF(Y + (long)row * row_stride + i, v);
    }
}

/* Bilinear upsample of [planes, H, W] -> [planes, OH, OW] with
 * align_corners=True (the denoising decoder's F.interpolate): source
 * coordinate = dest * (in - 1) / (out - 1), clamped; an axis of length
 * 1 maps everything to element 0. One work-item per output pixel. */
__kernel void upsample_bilinear(__global T *Y, __global const T *X,
                                const int planes, const int H, const int W,
                                const int OH, const int OW)
{
    const int ox = get_global_id(0), oy = get_global_id(1);
    const int p = get_global_id(2);
    __global const T *x;
    __global T *y;
    float sy, sx;
    int y0, x0, y1, x1;
    float fy, fx;

    if (ox >= OW || oy >= OH || p >= planes)
        return;
    x = X + (long)p * H * W;
    y = Y + (long)p * OH * OW;
    sy = OH > 1 ? (float)oy * (float)(H - 1) / (float)(OH - 1) : 0.0f;
    sx = OW > 1 ? (float)ox * (float)(W - 1) / (float)(OW - 1) : 0.0f;
    y0 = (int)floor(sy);
    x0 = (int)floor(sx);
    if (y0 > H - 2)
        y0 = H - 2;
    if (y0 < 0)
        y0 = 0;
    if (x0 > W - 2)
        x0 = W - 2;
    if (x0 < 0)
        x0 = 0;
    y1 = y0 + 1 < H ? y0 + 1 : y0;
    x1 = x0 + 1 < W ? x0 + 1 : x0;
    fy = H > 1 ? sy - (float)y0 : 0.0f;
    fx = W > 1 ? sx - (float)x0 : 0.0f;
    {
        const float v00 = LDF(x + (long)y0 * W + x0, 0);
        const float v01 = LDF(x + (long)y0 * W + x1, 0);
        const float v10 = LDF(x + (long)y1 * W + x0, 0);
        const float v11 = LDF(x + (long)y1 * W + x1, 0);
        const float top = v00 + (v01 - v00) * fx;
        const float bot = v10 + (v11 - v10) * fx;

        STF(y + (long)oy * OW + ox, top + (bot - top) * fy);
    }
}

/* Adaptive average pooling over the last axis, exact PyTorch bins:
 * output i averages sources [floor(i * L / O), ceil((i + 1) * L / O)).
 * X is [planes, L], Y is [planes, O]. One work-item per output. */
__kernel void adaptive_pool1d(__global T *Y, __global const T *X,
                              const int planes, const int L, const int O)
{
    const int o = get_global_id(0), p = get_global_id(1);
    const int start = (int)((long)o * L / O);
    const int end = (int)(((long)(o + 1) * L + O - 1) / O);
    float s = 0.0f;
    int i;

    if (o >= O || p >= planes)
        return;
    for (i = start; i < end; i++)
        s += LDF(X + (long)p * L + i, 0);
    STF(Y + (long)p * O + o, s / (float)(end - start));
}

/* Direct 3x3 convolution, stride 1, padding 1, NCHW (the denoising
 * reconstructor's conv3_reconstruct / conv_tail). Weight layout
 * PyTorch Conv2d: [Cout, Cin, 3, 3]. B is the bias (NULL: none). One
 * work-item per output pixel; the x axis is the fastest global axis so
 * neighbouring items read neighbouring inputs. */
__kernel void conv3x3(__global T *Y, __global const T *X, __global const T *Wt,
                      __global const T *B, const int Cin, const int Cout,
                      const int H, const int W)
{
    const int x = get_global_id(0), y = get_global_id(1);
    const int bc = get_global_id(2);
    const int b = bc / Cout, co = bc % Cout;
    __global const T *xb = X + (long)b * Cin * H * W;
    float s = B ? LDF(B + co, 0) : 0.0f;
    int ci, ky, kx;

    for (ci = 0; ci < Cin; ci++) {
        for (ky = 0; ky < 3; ky++) {
            const int iy = y + ky - 1;
            __global const T *row;

            if (iy < 0 || iy >= H)
                continue;
            row = xb + ((long)ci * H + iy) * W;
            for (kx = 0; kx < 3; kx++) {
                const int ix = x + kx - 1;

                if (ix < 0 || ix >= W)
                    continue;
                s = mad(LDF(row + ix, 0),
                        LDF(Wt + (((long)co * Cin + ci) * 3 + ky) * 3 + kx, 0),
                        s);
            }
        }
    }
    STF(Y + ((long)b * Cout + co) * H * W + (long)y * W + x, s);
}

/* ConvTranspose2d with kernel 2, stride 2 (the spatial encoder's up1:
 * 768 -> 768, 32x32 -> 64x64). PyTorch layout weight [Cin, Cout, 2,
 * 2]: out[b, co, y, x] = bias[co] + sum_ci w[ci, co, y & 1, x & 1] *
 * in[b, ci, y >> 1, x >> 1]. One work-item per output pixel. */
__kernel void conv_transpose2x2(__global T *Y, __global const T *X,
                                __global const T *Wt, __global const T *B,
                                const int Cin, const int Cout, const int H,
                                const int W, const int OH, const int OW)
{
    const int x = get_global_id(0), y = get_global_id(1);
    const int bc = get_global_id(2);
    const int b = bc / Cout, co = bc % Cout;
    const int i = y & 1, j = x & 1;
    __global const T *xb = X + (long)b * Cin * H * W;
    float s = B ? LDF(B + co, 0) : 0.0f;
    int ci;

    for (ci = 0; ci < Cin; ci++) {
        const float wv = LDF(Wt + (((long)ci * Cout + co) * 2 + i) * 2 + j, 0);
        const float xv = LDF(xb + ((long)ci * H + (y >> 1)) * W + (x >> 1), 0);

        s = mad(wv, xv, s);
    }
    STF(Y + ((long)b * Cout + co) * OH * OW + (long)y * OW + x, s);
}

/* Forward Conv2d with kernel 2, stride 2, padding 0, NCHW (the spatial
 * encoder's patch embed: 191 -> 768, 64x64 -> 32x32). PyTorch layout
 * weight [Cout, Cin, 2, 2]: out[b, co, y, x] = bias[co] + sum_ci
 * w[co, ci, ky, kx] * in[b, ci, 2y + ky, 2x + kx]. H and W must be
 * even. One work-item per output pixel. */
__kernel void conv2x2s2(__global T *Y, __global const T *X,
                        __global const T *Wt, __global const T *B,
                        const int Cin, const int Cout, const int H, const int W)
{
    const int x = get_global_id(0), y = get_global_id(1);
    const int bc = get_global_id(2);
    const int b = bc / Cout, co = bc % Cout;
    const int OH = H / 2, OW = W / 2;
    __global const T *xb = X + (long)b * Cin * H * W;
    float s = B ? LDF(B + co, 0) : 0.0f;
    int ci, ky, kx;

    for (ci = 0; ci < Cin; ci++) {
        for (ky = 0; ky < 2; ky++) {
            __global const T *row =
                xb + ((long)ci * H + 2 * y + ky) * W + 2 * x;
            const __global T *wrow = Wt + (((long)co * Cin + ci) * 2 + ky) * 2;

            for (kx = 0; kx < 2; kx++)
                s = mad(LDF(row + kx, 0), LDF(wrow + kx, 0), s);
        }
    }
    STF(Y + ((long)b * Cout + co) * OH * OW + (long)y * OW + x, s);
}

/* Cosine similarity of corresponding rows of A and B ([rows, D] ->
 * [rows]): dot(a, b) / (|a| |b|). One work-item per row. */
__kernel void cosine_sim(__global T *Out, __global const T *A,
                         __global const T *Bm, const int rows, const int D)
{
    const int r = get_global_id(0);
    __global const T *a = A + (long)r * D, *b = Bm + (long)r * D;
    float da = 0.0f, db = 0.0f, dab = 0.0f;
    int i;

    if (r >= rows)
        return;
    for (i = 0; i < D; i++) {
        const float x = LDF(a + i, 0), y = LDF(b + i, 0);

        da += x * x;
        db += y * y;
        dab += x * y;
    }
    STF(Out + r, dab / (sqrt(da) * sqrt(db)));
}

float dot4(float4 a, float4 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

/* Small global attention (the pretraining encoders): one work-group per
 * (tile, head). QKV is the qkv GEMM output [B, N, 3 * heads * head_dim]
 * (torch qkv.reshape(B, N, 3, heads, -1): part 0/1/2 = q/k/v, then
 * head-major); Y is the per-head concatenation [B, N, heads * head_dim]
 * that feeds the proj GEMM. scale = head_dim ^ -0.5, applied to the
 * scores.
 *
 * Local memory holds only the N x N score matrix of this (tile, head)
 * (16 KiB at N = 64, 40 KiB at N = 100; keeping Q, K and V there as
 * well would not fit the 64 KiB iGPU limit). Each work-item owns query
 * rows i = lid, lid + lsz, ...: it loads its Q row once, streams K from
 * global (cached: one head's K is N * head_dim * 4 B), softmaxes its
 * row in place, then streams V for the weighted sum. Rows are never
 * shared between work-items, so the kernel needs no barriers.
 *
 * head_dim must be a multiple of 4 (64 and 80 in the checkpoints) so
 * the float4/half4 loads stay aligned; N may be anything up to the
 * local-memory limit (N <= 128 in practice). */
__kernel void attention_small(__global T *Y, __global const T *QKV,
                              const float scale, const int N, const int heads,
                              const int head_dim, __local float *S)
{
    const int wg = get_group_id(0);
    const int b = wg / heads;
    const int h = wg - b * heads;
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    const int AHD = heads * head_dim;
    const long base = (long)b * N * 3 * AHD;
    int i;

    for (i = lid; i < N; i += lsz) {
        __global const T *q = QKV + base + (long)i * 3 * AHD + h * head_dim;
        __local float *srow = S + (long)i * N;
        float mx = -INFINITY;
        int j, c;

        for (j = 0; j < N; j++) {
            __global const T *k =
                QKV + base + (long)j * 3 * AHD + AHD + h * head_dim;
            float d = 0.0f;

            for (c = 0; c < head_dim; c += 4) {
                const float4 qv = LDF4(q + c), kv = LDF4(k + c);

                d += dot4(qv, kv);
            }
            d *= scale;
            srow[j] = d;
            mx = max(mx, d);
        }
        {
            float sum = 0.0f;

            for (j = 0; j < N; j++) {
                const float e = exp(srow[j] - mx);

                srow[j] = e;
                sum += e;
            }
            {
                const float inv = 1.0f / sum;

                for (j = 0; j < N; j++)
                    srow[j] *= inv;
            }
        }
        {
            __global T *y =
                Y + (long)b * N * AHD + (long)i * AHD + h * head_dim;

            for (c = 0; c < head_dim; c += 4) {
                float4 acc = (float4)(0.0f);

                for (j = 0; j < N; j++) {
                    __global const T *v =
                        QKV + base + (long)j * 3 * AHD + 2 * AHD + h * head_dim;
                    const float4 vv = LDF4(v + c);

                    acc += srow[j] * vv;
                }
                STF4(y + c, acc);
            }
        }
    }
}

/* Deformable sample attention of the fusion models (denoise graph 2.4):
 * one work-group per (tile, token, head), lws = head_dim.
 *
 * Inputs (all token-major):
 *   QKV      [B, N, 3 * heads * head_dim]  (qkv GEMM output, as in
 *            attention_small; part 0/1/2 = q/k/v, head-major)
 *   Offsets  [B, N, heads, P, 2]           (sampling_offsets GEMM
 *            output reshaped; order (x, y), in grid units)
 *   RefPts   [B, N, 2]                     (normalised (x, y) token
 *            centre, ((x + 0.5) / Wp, (y + 0.5) / Hp))
 *   scale    head_dim ^ -0.5
 * Output Y [B, N, heads * head_dim] feeds the proj GEMM.
 *
 * Per (token, head): location = ref + offset / (Wp, Hp), then
 * 2 * loc - 1; k and v are bilinearly gathered at the P points from
 * the Hp x Wp token grid (token n sits at (y = n / Wp, x = n % Wp),
 * N = Hp * Wp), with PyTorch grid_sample semantics
 * (align_corners=False, padding_mode=zeros): src = (g + 1) * size / 2
 * - 0.5 and per-corner zeroing (an out-of-bounds corner contributes
 * weight * 0 while the other corners still count - verified against
 * torch). attn[p] = scale * dot(q, k_s[p]), softmax over p, then the
 * weighted v sum. Local memory: q (head_dim) + k_s, v_s (P * head_dim
 * each) + attn (P) floats; four barriers. */
__kernel void sample_attention(__global T *Y, __global const T *QKV,
                               __global const T *Offsets,
                               __global const T *RefPts, const float scale,
                               const int N, const int heads, const int head_dim,
                               const int Hp, const int Wp, const int P,
                               __local float *S)
{
    __local float *q_s = S;                  /* head_dim */
    __local float *ks = S + head_dim;        /* P * head_dim */
    __local float *vs = ks + P * head_dim;   /* P * head_dim */
    __local float *attn = vs + P * head_dim; /* P */

    const int wg = get_group_id(0);
    const int h = wg % heads;
    const int bn = wg / heads;
    const int n = bn % N;
    const int b = bn / N;
    const int c = get_local_id(0); /* channel: lws == head_dim */
    const int AHD = heads * head_dim;
    const long row = (long)b * N + n;

    {
        __global const T *q = QKV + row * 3 * AHD + h * head_dim;

        q_s[c] = LDF(q, c);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        /* The k/v grid is the tile's own N tokens (token (y, x) sits at
         * b * N + y * Wp + x), not relative to the current token. */
        __global const T *kbase =
            QKV + (long)b * N * 3 * AHD + AHD + h * head_dim;
        __global const T *vbase = kbase + AHD;
        __global const T *off = Offsets + row * heads * P * 2 + h * P * 2;
        __global const T *ref = RefPts + row * 2;
        const float rx = LDF(ref, 0), ry = LDF(ref, 1);
        int p;

        for (p = 0; p < P; p++) {
            const float ox = LDF(off + p * 2, 0), oy = LDF(off + p * 2 + 1, 0);
            /* src = (2 * loc - 1 + 1) * size / 2 - 0.5 = loc * size - 0.5 */
            const float sx = (rx + ox / (float)Wp) * Wp - 0.5f;
            const float sy = (ry + oy / (float)Hp) * Hp - 0.5f;
            const int x0 = (int)floor(sx), y0 = (int)floor(sy);
            const float fx = sx - x0, fy = sy - y0;
            const int x1 = x0 + 1, y1 = y0 + 1;
            float kv = 0.0f, vv = 0.0f;

            if (x0 >= 0 && x0 < Wp && y0 >= 0 && y0 < Hp) {
                const long t = (long)(y0 * Wp + x0) * 3 * AHD + c;
                const float w = (1.0f - fx) * (1.0f - fy);

                kv += w * LDF(kbase + t, 0);
                vv += w * LDF(vbase + t, 0);
            }
            if (x1 >= 0 && x1 < Wp && y0 >= 0 && y0 < Hp) {
                const long t = (long)(y0 * Wp + x1) * 3 * AHD + c;
                const float w = fx * (1.0f - fy);

                kv += w * LDF(kbase + t, 0);
                vv += w * LDF(vbase + t, 0);
            }
            if (x0 >= 0 && x0 < Wp && y1 >= 0 && y1 < Hp) {
                const long t = (long)(y1 * Wp + x0) * 3 * AHD + c;
                const float w = (1.0f - fx) * fy;

                kv += w * LDF(kbase + t, 0);
                vv += w * LDF(vbase + t, 0);
            }
            if (x1 >= 0 && x1 < Wp && y1 >= 0 && y1 < Hp) {
                const long t = (long)(y1 * Wp + x1) * 3 * AHD + c;
                const float w = fx * fy;

                kv += w * LDF(kbase + t, 0);
                vv += w * LDF(vbase + t, 0);
            }
            ks[p * head_dim + c] = kv;
            vs[p * head_dim + c] = vv;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (c < P) { /* P <= head_dim; one work-item per point */
        float d = 0.0f;
        int j;

        for (j = 0; j < head_dim; j++)
            d += q_s[j] * ks[c * head_dim + j];
        attn[c] = d * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (c == 0) { /* softmax over the P points */
        float mx = attn[0], sum = 0.0f;
        int j;

        for (j = 1; j < P; j++)
            mx = max(mx, attn[j]);
        for (j = 0; j < P; j++) {
            attn[j] = exp(attn[j] - mx);
            sum += attn[j];
        }
        for (j = 0; j < P; j++)
            attn[j] /= sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        float acc = 0.0f;
        int j;

        for (j = 0; j < P; j++)
            acc += attn[j] * vs[j * head_dim + c];
        STF(Y + row * AHD + h * head_dim + c, acc);
    }
}

/* ------------------------------------------------------------------ */
/* Denoising graph (P8) support kernels.                               */

/* Softmax over the last axis of a [rows, cols] matrix, in place:
 * X[r, :] <- softmax(X[r, :]), the row max subtracted first. One
 * work-group per row (launch gws = rows * lsz, lsz items); the row is
 * processed strided across the work-items and the two reductions
 * (max, sum) go through local memory, each item redundantly reducing
 * the lsz partial results. The large-N global attention of the
 * denoising graph scores its N x N matrix with GEMMs (the matrix does
 * not fit in local memory: 4 MB at N = 1024, 64 MB at N = 4096), so
 * the softmax cannot live inside attention_small. */
__kernel void softmax_rows(__global T *X, const int rows, const int cols,
                           __local float *red)
{
    const int r = get_group_id(0);
    const int lid = get_local_id(0), lsz = get_local_size(0);
    __global T *x = X + (long)r * cols;
    float mx = -INFINITY, m, s;
    int i;

    if (r >= rows)
        return;
    for (i = lid; i < cols; i += lsz)
        mx = max(mx, LDF(x + i, 0));
    red[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    m = red[0];
    for (i = 1; i < lsz; i++)
        m = max(m, red[i]);
    s = 0.0f;
    for (i = lid; i < cols; i += lsz) {
        const float e = exp(LDF(x + i, 0) - m);

        STF(x + i, e);
        s += e;
    }
    /* Every item must have finished reading red[] for the max above
     * before any item overwrites it with its partial sum (without this
     * barrier a fast item's sum can land in a slow item's max read). */
    barrier(CLK_LOCAL_MEM_FENCE);
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    s = 0.0f;
    for (i = 0; i < lsz; i++)
        s += red[i];
    {
        const float inv = 1.0f / s;

        for (i = lid; i < cols; i += lsz)
            STF(x + i, LDF(x + i, 0) * inv);
    }
}

/* Y[i] = X[i] + P[i] over n elements (the pos_embed additions of the
 * denoising graph; every operand has the same [tokens, channels]
 * layout). One work-item per element. */
__kernel void eltadd(__global T *Y, __global const T *X, __global const T *P,
                     const long n)
{
    const long i = (long)get_global_id(0);

    if (i < n)
        STF(Y + i, LDF(X + i, 0) + LDF(P + i, 0));
}

/* Token-major <-> NCHW transposes of the denoising graph: X is
 * [N, C] token-major (token n = pixel (n / Wp, n % Wp)), Y is the
 * channel-major [C, N] view (the Conv2d / ConvTranspose2d layout);
 * img_to_tok runs the other direction. The token-major side carries
 * its own row stride (padded channel counts, e.g. 192 for the
 * 191-channel adapter), the image side is exactly [C, N].
 * One work-item per element. */
__kernel void tok_to_img(__global T *Y, __global const T *X, const int N,
                         const int C, const int xstride)
{
    const int n = get_global_id(0), c = get_global_id(1);

    if (n < N && c < C)
        STF(Y + (long)c * N + n, LDF(X + (long)n * xstride + c, 0));
}

__kernel void img_to_tok(__global T *Y, __global const T *X, const int N,
                         const int C, const int ystride)
{
    const int n = get_global_id(0), c = get_global_id(1);

    if (n < N && c < C)
        STF(Y + (long)n * ystride + c, LDF(X + (long)c * N + n, 0));
}

/* The fusion step (1 + w) * img of the denoising graph: X is the
 * adapter output [C, HW] NCHW, S the [C] sigmoid weights, Y receives
 * X * (1 + S[c]) at element offset ooff (the second half of the
 * [2C, HW] concat buffer). One work-item per element. */
__kernel void ss_scale(__global T *Y, __global const T *X, __global const T *S,
                       const long ooff, const int HW, const long n)
{
    const long i = (long)get_global_id(0);

    if (i < n)
        STF(Y + ooff + i, LDF(X + i, 0) * (1.0f + LDF(S + (int)(i / HW), 0)));
}

/* In-place sigmoid, one work-item per element: X[i] <- 1 / (1 +
 * exp(-X[i])). The denoising graph's fusion band weights pass through
 * nn.Sigmoid() after the last fc_spec Linear (no gemm epilogue exists
 * for it). */
__kernel void sigmoid_k(__global T *X, const long n)
{
    const long i = (long)get_global_id(0);

    if (i < n)
        STF(X + i, 1.0f / (1.0f + exp(-LDF(X + i, 0))));
}
