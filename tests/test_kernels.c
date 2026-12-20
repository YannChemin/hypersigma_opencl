/****************************************************************************
 *
 * MODULE:       hscl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P2 unit-test binary for the OpenCL kernels. Every
 *               kernel is run on the device selected by --profile
 *               (default: env HSCL_PROFILE or auto) and compared
 *               against a double-precision host reference on the same
 *               (quantised) inputs:
 *                 gemm / gemm_big / gemm_cpu_t / gemm_cpu_n  (fused
 *                 epilogue: alpha, bias, GELU-erf / ReLU, residual)
 *                 layernorm (with and without affine + residual)
 *                 upsample_bilinear (align_corners=True, incl. 1-pixel
 *                 axes and non-integer ratios)
 *                 adaptive_pool1d (exact PyTorch bins: 191->100,
 *                 128->1, 7->3)
 *                 conv3x3 (direct, padding 1, NCHW, with bias)
 *                 conv_transpose2x2 (k2 s2, PyTorch [Cin, Cout, 2, 2])
 *                 cosine_sim
 *                 attention_small (global MHSA, qkv layout
 *                 [B, N, 3 * heads * head_dim], N = 64 / 100 / 48)
 *                 sample_attention (deformable bilinear gather with
 *                 per-corner zero padding, softmax over P = 8)
 *               Usage: test_kernels [--profile P] [--precision fp32|fp16]
 *               In fp16 mode every host input is quantised to IEEE half
 *               first (hscl_float_to_half), so the reference sees the
 *               same values the kernel loads. Tolerances (TODO.md
 *               section 6): <= 1e-5 * max(1, max|ref|) in fp32, 2e-3 in
 *               fp16. One line per check; exit 1 on any failure.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convert.h"
#include "hscl.h"
#include "ocl.h"

static int g_fp16;             /* Precision of the tensor storage type. */
static int g_checks;           /* Checks run. */
static int g_fails;            /* Checks failed. */
static const char *g_dump_dir; /* --emit-gemm: dump inputs/results. */

/* ------------------------------------------------------------------ */
/* Deterministic inputs.                                               */

static uint32_t rs;

static void seed(uint32_t s) { rs = s ? s : 16545u; }

/* xorshift32 -> uniform in [-1, 1). */
static float rnd(void)
{
    rs ^= rs << 13;
    rs ^= rs >> 17;
    rs ^= rs << 5;
    return (float)((int32_t)rs) * (1.0f / 2147483648.0f);
}

/* Quantise a buffer to the storage precision (no-op in fp32), so host
 * references and the kernel see identical values. */
static void quantize(float *a, size_t n)
{
    size_t i;

    if (!g_fp16)
        return;
    for (i = 0; i < n; i++)
        a[i] = hscl_half_to_float(hscl_float_to_half(a[i]));
}

static float *fill(float *a, size_t n, uint32_t s)
{
    seed(s);
    for (size_t i = 0; i < n; i++)
        a[i] = rnd();
    quantize(a, n);
    return a;
}

static float *zcalloc(size_t n)
{
    float *a = calloc(n, sizeof(*a));

    if (!a) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return a;
}

static double *dcalloc(size_t n)
{
    double *a = calloc(n, sizeof(*a));

    if (!a) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return a;
}

/* Read count elements of the tensor storage type back as floats (in
 * fp16 mode the buffer holds IEEE halves). */
static int read_f32(struct hscl_ocl *o, cl_mem src, float *dst, size_t count)
{
    if (!g_fp16)
        return hscl_ocl_read(o, src, 0, dst, count * sizeof(float));
    {
        uint16_t *h = malloc(count * sizeof(*h));
        size_t i;
        int rc;

        if (!h)
            return HSCL_E_MEM;
        rc = hscl_ocl_read(o, src, 0, h, count * sizeof(*h));
        if (rc == HSCL_OK)
            for (i = 0; i < count; i++)
                dst[i] = hscl_half_to_float(h[i]);
        free(h);
        return rc;
    }
}

/* ------------------------------------------------------------------ */
/* Check helper.                                                       */

static void check(const char *name, const float *got, const double *ref,
                  size_t n)
{
    double maxabs = 0.0, maxerr = 0.0;
    double tol, at = 0.0;
    size_t i, worst = 0;
    const char *verdict;

    for (i = 0; i < n; i++) {
        double e = fabs((double)got[i] - ref[i]);

        if (e > maxerr) {
            maxerr = e;
            at = (double)got[i];
            worst = i;
        }
        if (fabs(ref[i]) > maxabs)
            maxabs = fabs(ref[i]);
    }
    tol = (g_fp16 ? 2e-3 : 1e-5) * fmax(1.0, maxabs);
    g_checks++;
    verdict = maxerr <= tol ? "ok" : "FAIL";
    if (maxerr > tol)
        g_fails++;
    printf("%-44s %s  max|err|=%.3g tol=%.3g max|v|=%.3g\n", name, verdict,
           maxerr, tol, maxabs);
    if (maxerr > tol)
        printf("    worst value %.6g at index %zu\n", at, worst);
}

/* ------------------------------------------------------------------ */
/* GEMM: runner and double-precision reference.                        */

struct gemm_args {
    int M, N, K;
    int lda, ldb, ldc;
    long sa0, sa1, sb0, sb1, sc0, sc1;
    int transb, nb, nb1;
    int use_bias, use_r;
    float alpha;
    int act;
    long roff;
    long nbA_elems, nbB_elems, nbC_elems;
};

static int run_gemm(struct hscl_ocl *o, const char *kname,
                    const struct gemm_args *g, const float *A, const float *B,
                    const float *bias, const float *R, float *C)
{
    cl_kernel k = hscl_ocl_kernel(o, kname);
    cl_int cM = g->M, cN = g->N, cK = g->K, clda = g->lda, cldb = g->ldb,
           cldc = g->ldc, ctransb = g->transb, cnb1 = g->nb1, cact = g->act;
    cl_long caoff = 0, cboff = 0, ccoff = 0, croff = 0, csa0 = g->sa0,
            csa1 = g->sa1, csb0 = g->sb0, csb1 = g->sb1, csc0 = g->sc0,
            csc1 = g->sc1;
    cl_float calpha = g->alpha;
    cl_mem nullmem = NULL;
    cl_mem bufA, bufB, bufBias, bufR, bufC;
    size_t gws[3], lws[3] = {16, 16, 1};
    int rc = HSCL_OK;
    cl_int err;

    if (!k)
        return HSCL_E_NOTFOUND;

    rc = hscl_ocl_upload_f32(o, &bufA, A, (size_t)g->nbA_elems, "A");
    if (rc != HSCL_OK)
        return rc;
    rc = hscl_ocl_upload_f32(o, &bufB, B, (size_t)g->nbB_elems, "B");
    if (rc != HSCL_OK) {
        hscl_ocl_release(&bufA);
        return rc;
    }
    rc = hscl_ocl_upload_f32(o, &bufBias, bias ? bias : (float[1]){0.0f},
                             bias ? (size_t)g->N : 1, "bias");
    if (rc != HSCL_OK)
        goto fail;
    rc = hscl_ocl_upload_f32(o, &bufR, R ? R : (float[1]){0.0f},
                             g->use_r ? (size_t)g->nbC_elems : 1, "R");
    if (rc != HSCL_OK)
        goto fail;
    rc = hscl_ocl_alloc_f32(o, &bufC, (size_t)g->nbC_elems, "C");
    if (rc != HSCL_OK)
        goto fail;

#define ARG(i, v)                                                              \
    do {                                                                       \
        err = clSetKernelArg(k, i, sizeof(*(v)), (v));                         \
        if (err != CL_SUCCESS)                                                 \
            return hscl_ocl_check(err, "clSetKernelArg " #i);                  \
    } while (0)

    ARG(0, &cM);
    ARG(1, &cN);
    ARG(2, &cK);
    ARG(3, &bufA);
    ARG(4, &caoff);
    ARG(5, &clda);
    ARG(6, &csa0);
    ARG(7, &csa1);
    ARG(8, &bufB);
    ARG(9, &cboff);
    ARG(10, &cldb);
    ARG(11, &csb0);
    ARG(12, &csb1);
    ARG(13, &ctransb);
    ARG(14, &bufC);
    ARG(15, &ccoff);
    ARG(16, &cldc);
    ARG(17, &csc0);
    ARG(18, &csc1);
    ARG(19, &cnb1);
    if (g->use_bias)
        ARG(20, &bufBias);
    else
        ARG(20, &nullmem);
    if (g->use_r)
        ARG(21, &bufR);
    else
        ARG(21, &nullmem);
    ARG(22, &croff);
    ARG(23, &calpha);
    ARG(24, &cact);
#undef ARG

    if (strcmp(kname, "gemm") == 0) {
        gws[0] = (size_t)((g->N + 63) / 64) * 16;
        gws[1] = (size_t)((g->M + 63) / 64) * 16;
        gws[2] = (size_t)g->nb;
        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, lws, 0, NULL,
                                     NULL);
    }
    else if (strcmp(kname, "gemm_big") == 0) {
        gws[0] = (size_t)((g->N + 127) / 128) * 16;
        gws[1] = (size_t)((g->M + 127) / 128) * 16;
        gws[2] = (size_t)g->nb;
        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, lws, 0, NULL,
                                     NULL);
    }
    else if (strcmp(kname, "gemm_cpu_t") == 0) {
        gws[0] = (size_t)(g->N + 3) / 4;
        gws[1] = (size_t)(g->M + 1) / 2;
        gws[2] = (size_t)g->nb;
        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, NULL, 0, NULL,
                                     NULL);
    }
    else { /* gemm_cpu_n */
        gws[0] = (size_t)(g->N + 7) / 8;
        gws[1] = (size_t)(g->M + 3) / 4;
        gws[2] = (size_t)g->nb;
        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, NULL, 0, NULL,
                                     NULL);
    }
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, kname);
        goto fail;
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto fail;
    }
    rc = read_f32(o, bufC, C, (size_t)g->nbC_elems);

fail:
    if (rc != HSCL_OK)
        printf("    %s\n", hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufA);
    hscl_ocl_release(&bufB);
    hscl_ocl_release(&bufBias);
    hscl_ocl_release(&bufR);
    hscl_ocl_release(&bufC);
    return rc;
}

/* Double-precision reference of the same batched contract. */
static void ref_gemm(const struct gemm_args *g, const float *A, const float *B,
                     const float *bias, const float *R, double *C)
{
    int b, m, n, k;

    for (b = 0; b < g->nb; b++) {
        const int bb0 = b / g->nb1, bb1 = b % g->nb1;
        const float *ap = A + bb0 * g->sa0 + bb1 * g->sa1;
        const float *bp = B + bb0 * g->sb0 + bb1 * g->sb1;
        const float *rp = R ? R + g->roff + bb0 * g->sc0 + bb1 * g->sc1 : NULL;
        double *cp = C + bb0 * g->sc0 + bb1 * g->sc1;

        for (m = 0; m < g->M; m++) {
            for (n = 0; n < g->N; n++) {
                double s = 0.0;

                for (k = 0; k < g->K; k++) {
                    const double a = ap[(long)m * g->lda + k];
                    const double bv = g->transb ? bp[(long)n * g->ldb + k]
                                                : bp[(long)k * g->ldb + n];

                    s += a * bv;
                }
                s *= g->alpha;
                if (bias)
                    s += bias[n];
                if (g->act == 1)
                    s = 0.5 * s * (1.0 + erf(s * 0.70710678118654752));
                else if (g->act == 2)
                    s = fmax(s, 0.0);
                if (rp)
                    s += rp[(long)m * g->ldc + n];
                cp[(long)m * g->ldc + n] = s;
            }
        }
    }
}

/* One GEMM case: allocate, fill, run, compare. Strides follow the
 * convention of run_gemm: A is shared across bb1 (sa1 = 0), B across
 * bb0 (sb0 = 0), C and R are [nb, M, N] contiguous. */
static void case_gemm(struct hscl_ocl *o, const char *kname, const char *label,
                      int M, int N, int K, int transb, int nb, int nb1,
                      int use_bias, int use_r, float alpha, int act, int lda,
                      int ldb, int ldc)
{
    struct gemm_args g;
    const int na = nb / nb1; /* Distinct A parts (per bb0). */
    const int nbn = nb1;     /* Distinct B parts (per bb1). */
    long a_elems = (long)na * M * K,
         b_elems = (long)nbn * (transb ? (long)N * K : (long)K * N),
         c_elems = (long)nb * M * N;
    float *A = zcalloc(a_elems), *B = zcalloc(b_elems);
    float *bias = use_bias ? zcalloc(N) : NULL;
    float *R = use_r ? zcalloc(c_elems) : NULL;
    float *C = zcalloc(c_elems);
    double *ref = dcalloc(c_elems);
    char name[128];

    memset(&g, 0, sizeof(g));
    g.M = M;
    g.N = N;
    g.K = K;
    g.lda = lda;
    g.ldb = ldb;
    g.ldc = ldc;
    g.transb = transb;
    g.nb = nb;
    g.nb1 = nb1;
    g.use_bias = use_bias;
    g.use_r = use_r;
    g.alpha = alpha;
    g.act = act;
    g.sa0 = (long)M * K;
    g.sa1 = 0;
    g.sb0 = 0;
    g.sb1 = (long)(transb ? N * K : K * N);
    /* C and R are [nb, M, N] packed (ldc = N at every call site; the
     * kernels only need A/B alignment, C/R are accessed scalar): batch
     * b then sits at b * M * N. */
    g.sc1 = (long)M * ldc;
    g.sc0 = g.nb1 * g.sc1;
    g.nbA_elems = a_elems;
    g.nbB_elems = b_elems;
    g.nbC_elems = c_elems;

    fill(A, (size_t)a_elems, 0xA1100u + M * 31 + N * 7 + K);
    fill(B, (size_t)b_elems, 0xB0000u + M * 13 + N * 3 + K * 5);
    if (bias)
        fill(bias, (size_t)N, 0xB1A5Eu + N);
    if (R)
        fill(R, (size_t)c_elems, 0xB0000u + M * 17 + N);

    if (run_gemm(o, kname, &g, A, B, bias, R, C) != HSCL_OK) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    ref_gemm(&g, A, B, bias, R, ref);
    snprintf(name, sizeof(name), "%s", label);
    check(name, C, ref, (size_t)c_elems);
    if (g_dump_dir) {
        char path[512];
        FILE *f;

/* Dump the exact inputs and kernel results of this case so the Python
 * driver can recompute the reference independently with numpy. */
#define DUMP(file, data, elems)                                                \
    do {                                                                       \
        snprintf(path, sizeof(path), "%s/" file, g_dump_dir);                  \
        f = fopen(path, "wb");                                                 \
        if (!f) {                                                              \
            fprintf(stderr, "cannot write %s\n", path);                        \
            exit(2);                                                           \
        }                                                                      \
        if (fwrite(data, sizeof(float), (size_t)(elems), f) !=                 \
            (size_t)(elems))                                                   \
            exit(2);                                                           \
        fclose(f);                                                             \
    } while (0)

        DUMP("A.f32", A, a_elems);
        DUMP("B.f32", B, b_elems);
        DUMP("C.f32", C, c_elems);
        if (bias)
            DUMP("bias.f32", bias, N);
        else
            DUMP("bias.f32", (float[1]){0.0f}, 1);
        if (R)
            DUMP("R.f32", R, c_elems);
        else
            DUMP("R.f32", (float[1]){0.0f}, 1);
        snprintf(path, sizeof(path), "%s/meta.txt", g_dump_dir);
        f = fopen(path, "w");
        if (!f)
            exit(2);
        fprintf(f, "%d %d %d %d %d %d %d %d %d %.9g %d %d %d %ld\n", M, N, K,
                transb, nb, nb1, lda, ldb, ldc, (double)alpha, act, use_bias,
                use_r, g.sa0);
        fclose(f);
#undef DUMP
    }
    free(A);
    free(B);
    free(bias);
    free(R);
    free(C);
    free(ref);
}

/* ------------------------------------------------------------------ */
/* LayerNorm.                                                          */

static void case_layernorm(struct hscl_ocl *o, const char *label,
                           const char *kname, int rows, int C, int use_affine,
                           int use_r)
{
    cl_kernel k = hscl_ocl_kernel(o, kname);
    float eps = 1e-6f;
    long x_elems = (long)rows * C;
    float *X = zcalloc(x_elems), *W = NULL, *B = NULL, *R = NULL,
          *Y = zcalloc(x_elems);
    double *ref = dcalloc(x_elems);
    cl_mem bufX = NULL, bufW = NULL, bufB = NULL, bufR = NULL, bufY = NULL;
    cl_int err;
    size_t i;
    int rc;

    if (!k) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    fill(X, (size_t)x_elems, 0xC0000u + rows * 7 + C);
    if (use_affine) {
        W = zcalloc(C);
        B = zcalloc(C);
        fill(W, (size_t)C, 0xC1000u + C);
        fill(B, (size_t)C, 0xC2000u + C);
    }
    if (use_r) {
        R = zcalloc(x_elems);
        fill(R, (size_t)x_elems, 0xC3000u + rows * 3 + C);
    }

    rc = hscl_ocl_upload_f32(o, &bufX, X, (size_t)x_elems, "X");
    if (rc == HSCL_OK && use_affine)
        rc = hscl_ocl_upload_f32(o, &bufW, W, (size_t)C, "W");
    if (rc == HSCL_OK && use_affine)
        rc = hscl_ocl_upload_f32(o, &bufB, B, (size_t)C, "B");
    if (rc == HSCL_OK && use_r)
        rc = hscl_ocl_upload_f32(o, &bufR, R, (size_t)x_elems, "R");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufY, (size_t)x_elems, "Y");
    if (rc != HSCL_OK) {
        g_checks++;
        g_fails++;
        goto done;
    }

    {
        cl_mem nullmem = NULL;
        cl_int aC = C, arows = rows;
        cl_float aeps = eps;
        cl_long astride = C;

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufY);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufX);
        err |=
            clSetKernelArg(k, 2, sizeof(cl_mem), use_affine ? &bufW : &nullmem);
        err |=
            clSetKernelArg(k, 3, sizeof(cl_mem), use_affine ? &bufB : &nullmem);
        err |= clSetKernelArg(k, 4, sizeof(cl_mem), use_r ? &bufR : &nullmem);
        err |= clSetKernelArg(k, 5, sizeof(cl_long), &astride);
        err |= clSetKernelArg(k, 6, sizeof(cl_int), &arows);
        err |= clSetKernelArg(k, 7, sizeof(cl_int), &aC);
        err |= clSetKernelArg(k, 8, sizeof(cl_float), &aeps);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "clSetKernelArg layernorm");
            goto done;
        }
    }
    {
        /* GPU kernel: one work-group of 256 items per row. CPU kernel:
         * one work-item per row, no local memory. */
        if (strcmp(kname, "layernorm") == 0) {
            size_t gws[3] = {(size_t)rows * 256, 1, 1};
            size_t lws[3] = {256, 1, 1};

            err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, lws, 0,
                                         NULL, NULL);
        }
        else {
            size_t gws[1] = {(size_t)rows};

            err = clEnqueueNDRangeKernel(o->queue, k, 1, NULL, gws, NULL, 0,
                                         NULL, NULL);
        }
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, kname);
            goto done;
        }
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto done;
    }
    rc = read_f32(o, bufY, Y, (size_t)x_elems);
    if (rc != HSCL_OK)
        goto done;

    for (i = 0; i < (size_t)rows; i++) {
        double mean = 0.0, var = 0.0;
        int j;

        for (j = 0; j < C; j++)
            mean += X[(long)i * C + j];
        mean /= C;
        for (j = 0; j < C; j++) {
            const double d = X[(long)i * C + j] - mean;

            var += d * d;
        }
        var /= C;
        for (j = 0; j < C; j++) {
            double v = (X[(long)i * C + j] - mean) / sqrt(var + eps);

            if (use_affine)
                v = v * W[j] + B[j];
            if (use_r)
                v += R[(long)i * C + j];
            ref[(long)i * C + j] = v;
        }
    }
    check(label, Y, ref, (size_t)x_elems);

done:
    if (rc != HSCL_OK)
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufX);
    hscl_ocl_release(&bufW);
    hscl_ocl_release(&bufB);
    hscl_ocl_release(&bufR);
    hscl_ocl_release(&bufY);
    free(X);
    free(W);
    free(B);
    free(R);
    free(Y);
    free(ref);
}

/* ------------------------------------------------------------------ */
/* Small element-wise / reduction kernels.                             */

static void case_upsample(struct hscl_ocl *o, const char *label, int planes,
                          int H, int W, int OH, int OW)
{
    cl_kernel k = hscl_ocl_kernel(o, "upsample_bilinear");
    long in_elems = (long)planes * H * W, out_elems = (long)planes * OH * OW;
    float *X = zcalloc(in_elems), *Y = zcalloc(out_elems);
    double *ref = dcalloc(out_elems);
    cl_mem bufX = NULL, bufY = NULL;
    cl_int err;
    int p, oy, ox, rc = HSCL_OK;

    if (!k) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    fill(X, (size_t)in_elems, 0xD0000u + planes * 31 + H * 7 + W);
    rc = hscl_ocl_upload_f32(o, &bufX, X, (size_t)in_elems, "X");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufY, (size_t)out_elems, "Y");
    if (rc != HSCL_OK) {
        g_checks++;
        g_fails++;
        goto done;
    }
    {
        cl_int aP = planes, aH = H, aW = W, aOH = OH, aOW = OW;

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufY);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufX);
        err |= clSetKernelArg(k, 2, sizeof(cl_int), &aP);
        err |= clSetKernelArg(k, 3, sizeof(cl_int), &aH);
        err |= clSetKernelArg(k, 4, sizeof(cl_int), &aW);
        err |= clSetKernelArg(k, 5, sizeof(cl_int), &aOH);
        err |= clSetKernelArg(k, 6, sizeof(cl_int), &aOW);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "clSetKernelArg upsample_bilinear");
            goto done;
        }
    }
    {
        size_t gws[3] = {(size_t)OW, (size_t)OH, (size_t)planes};

        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, NULL, 0, NULL,
                                     NULL);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "upsample_bilinear");
            goto done;
        }
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto done;
    }
    rc = read_f32(o, bufY, Y, (size_t)out_elems);
    if (rc != HSCL_OK)
        goto done;

    for (p = 0; p < planes; p++) {
        for (oy = 0; oy < OH; oy++) {
            for (ox = 0; ox < OW; ox++) {
                const float sy =
                    OH > 1 ? (float)oy * (float)(H - 1) / (float)(OH - 1)
                           : 0.0f;
                const float sx =
                    OW > 1 ? (float)ox * (float)(W - 1) / (float)(OW - 1)
                           : 0.0f;
                int y0 = (int)floorf(sy), x0 = (int)floorf(sx);
                float fy, fx;
                const float *x = X + (long)p * H * W;
                double v00, v01, v10, v11, top, bot;

                if (y0 > H - 2)
                    y0 = H - 2;
                if (y0 < 0)
                    y0 = 0;
                if (x0 > W - 2)
                    x0 = W - 2;
                if (x0 < 0)
                    x0 = 0;
                fy = H > 1 ? sy - (float)y0 : 0.0f;
                fx = W > 1 ? sx - (float)x0 : 0.0f;
                v00 = x[(long)y0 * W + x0];
                v01 = x[(long)y0 * W + (x0 + 1 < W ? x0 + 1 : x0)];
                v10 = x[(long)(y0 + 1 < H ? y0 + 1 : y0) * W + x0];
                v11 = x[(long)(y0 + 1 < H ? y0 + 1 : y0) * W +
                        (x0 + 1 < W ? x0 + 1 : x0)];
                top = v00 + (v01 - v00) * fx;
                bot = v10 + (v11 - v10) * fx;
                ref[(long)p * OH * OW + (long)oy * OW + ox] =
                    top + (bot - top) * fy;
            }
        }
    }
    check(label, Y, ref, (size_t)out_elems);

done:
    if (rc != HSCL_OK)
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufX);
    hscl_ocl_release(&bufY);
    free(X);
    free(Y);
    free(ref);
}

static void case_pool1d(struct hscl_ocl *o, const char *label, int planes,
                        int L, int O)
{
    cl_kernel k = hscl_ocl_kernel(o, "adaptive_pool1d");
    long in_elems = (long)planes * L, out_elems = (long)planes * O;
    float *X = zcalloc(in_elems), *Y = zcalloc(out_elems);
    double *ref = dcalloc(out_elems);
    cl_mem bufX = NULL, bufY = NULL;
    cl_int err;
    int p, i, rc = HSCL_OK;

    if (!k) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    fill(X, (size_t)in_elems, 0xE0000u + planes * 13 + L * 3 + O);
    rc = hscl_ocl_upload_f32(o, &bufX, X, (size_t)in_elems, "X");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufY, (size_t)out_elems, "Y");
    if (rc != HSCL_OK) {
        g_checks++;
        g_fails++;
        goto done;
    }
    {
        cl_int aP = planes, aL = L, aO = O;

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufY);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufX);
        err |= clSetKernelArg(k, 2, sizeof(cl_int), &aP);
        err |= clSetKernelArg(k, 3, sizeof(cl_int), &aL);
        err |= clSetKernelArg(k, 4, sizeof(cl_int), &aO);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "clSetKernelArg adaptive_pool1d");
            goto done;
        }
    }
    {
        size_t gws[3] = {(size_t)O, (size_t)planes, 1};

        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, NULL, 0, NULL,
                                     NULL);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "adaptive_pool1d");
            goto done;
        }
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto done;
    }
    rc = read_f32(o, bufY, Y, (size_t)out_elems);
    if (rc != HSCL_OK)
        goto done;

    for (p = 0; p < planes; p++) {
        for (i = 0; i < O; i++) {
            const int start = (int)((long)i * L / O);
            const int end = (int)(((long)(i + 1) * L + O - 1) / O);
            double s = 0.0;
            int j;

            for (j = start; j < end; j++)
                s += X[(long)p * L + j];
            ref[(long)p * O + i] = s / (double)(end - start);
        }
    }
    check(label, Y, ref, (size_t)out_elems);

done:
    if (rc != HSCL_OK)
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufX);
    hscl_ocl_release(&bufY);
    free(X);
    free(Y);
    free(ref);
}

static void case_conv3x3(struct hscl_ocl *o, const char *label, int batch,
                         int Cin, int Cout, int H, int W)
{
    cl_kernel k = hscl_ocl_kernel(o, "conv3x3");
    long in_elems = (long)batch * Cin * H * W;
    long w_elems = (long)Cout * Cin * 9, out_elems = (long)batch * Cout * H * W;
    float *X = zcalloc(in_elems), *Wt = zcalloc(w_elems);
    float *B = zcalloc(Cout), *Y = zcalloc(out_elems);
    double *ref = dcalloc(out_elems);
    cl_mem bufX = NULL, bufW = NULL, bufB = NULL, bufY = NULL;
    cl_int err;
    int b, co, y, x, ci, ky, kx, rc = HSCL_OK;

    if (!k) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    fill(X, (size_t)in_elems, 0xF0000u + batch * 7 + Cin * 3 + H * 11 + W);
    fill(Wt, (size_t)w_elems, 0xF1000u + Cout * 5 + Cin);
    fill(B, (size_t)Cout, 0xF2000u + Cout);
    rc = hscl_ocl_upload_f32(o, &bufX, X, (size_t)in_elems, "X");
    if (rc == HSCL_OK)
        rc = hscl_ocl_upload_f32(o, &bufW, Wt, (size_t)w_elems, "W");
    if (rc == HSCL_OK)
        rc = hscl_ocl_upload_f32(o, &bufB, B, (size_t)Cout, "B");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufY, (size_t)out_elems, "Y");
    if (rc != HSCL_OK) {
        g_checks++;
        g_fails++;
        goto done;
    }
    {
        cl_int aCin = Cin, aCout = Cout, aH = H, aW = W;

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufY);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufX);
        err |= clSetKernelArg(k, 2, sizeof(cl_mem), &bufW);
        err |= clSetKernelArg(k, 3, sizeof(cl_mem), &bufB);
        err |= clSetKernelArg(k, 4, sizeof(cl_int), &aCin);
        err |= clSetKernelArg(k, 5, sizeof(cl_int), &aCout);
        err |= clSetKernelArg(k, 6, sizeof(cl_int), &aH);
        err |= clSetKernelArg(k, 7, sizeof(cl_int), &aW);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "clSetKernelArg conv3x3");
            goto done;
        }
    }
    {
        size_t gws[3] = {(size_t)W, (size_t)H, (size_t)batch * Cout};

        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, NULL, 0, NULL,
                                     NULL);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "conv3x3");
            goto done;
        }
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto done;
    }
    rc = read_f32(o, bufY, Y, (size_t)out_elems);
    if (rc != HSCL_OK)
        goto done;

    for (b = 0; b < batch; b++) {
        for (co = 0; co < Cout; co++) {
            for (y = 0; y < H; y++) {
                for (x = 0; x < W; x++) {
                    double s = B[co];

                    for (ci = 0; ci < Cin; ci++) {
                        for (ky = 0; ky < 3; ky++) {
                            for (kx = 0; kx < 3; kx++) {
                                const int iy = y + ky - 1, ix = x + kx - 1;

                                if (iy < 0 || iy >= H || ix < 0 || ix >= W)
                                    continue;
                                s += Wt[(((long)co * Cin + ci) * 3 + ky) * 3 +
                                        kx] *
                                     X[((long)b * Cin + ci) * H * W +
                                       (long)iy * W + ix];
                            }
                        }
                    }
                    ref[((long)b * Cout + co) * H * W + (long)y * W + x] = s;
                }
            }
        }
    }
    check(label, Y, ref, (size_t)out_elems);

done:
    if (rc != HSCL_OK)
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufX);
    hscl_ocl_release(&bufW);
    hscl_ocl_release(&bufB);
    hscl_ocl_release(&bufY);
    free(X);
    free(Wt);
    free(B);
    free(Y);
    free(ref);
}

static void case_convT2x2(struct hscl_ocl *o, const char *label, int batch,
                          int Cin, int Cout, int H, int W)
{
    cl_kernel k = hscl_ocl_kernel(o, "conv_transpose2x2");
    const int OH = 2 * H, OW = 2 * W;
    long in_elems = (long)batch * Cin * H * W;
    long w_elems = (long)Cin * Cout * 4,
         out_elems = (long)batch * Cout * OH * OW;
    float *X = zcalloc(in_elems), *Wt = zcalloc(w_elems);
    float *B = zcalloc(Cout), *Y = zcalloc(out_elems);
    double *ref = dcalloc(out_elems);
    cl_mem bufX = NULL, bufW = NULL, bufB = NULL, bufY = NULL;
    cl_int err;
    int b, co, y, x, ci, rc = HSCL_OK;

    if (!k) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    fill(X, (size_t)in_elems, 0x2A000u + batch * 7 + Cin * 3 + H * 11 + W);
    fill(Wt, (size_t)w_elems, 0x2B000u + Cout * 5 + Cin);
    fill(B, (size_t)Cout, 0x2C000u + Cout);
    rc = hscl_ocl_upload_f32(o, &bufX, X, (size_t)in_elems, "X");
    if (rc == HSCL_OK)
        rc = hscl_ocl_upload_f32(o, &bufW, Wt, (size_t)w_elems, "W");
    if (rc == HSCL_OK)
        rc = hscl_ocl_upload_f32(o, &bufB, B, (size_t)Cout, "B");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufY, (size_t)out_elems, "Y");
    if (rc != HSCL_OK) {
        g_checks++;
        g_fails++;
        goto done;
    }
    {
        cl_int aCin = Cin, aCout = Cout, aH = H, aW = W, aOH = OH, aOW = OW;

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufY);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufX);
        err |= clSetKernelArg(k, 2, sizeof(cl_mem), &bufW);
        err |= clSetKernelArg(k, 3, sizeof(cl_mem), &bufB);
        err |= clSetKernelArg(k, 4, sizeof(cl_int), &aCin);
        err |= clSetKernelArg(k, 5, sizeof(cl_int), &aCout);
        err |= clSetKernelArg(k, 6, sizeof(cl_int), &aH);
        err |= clSetKernelArg(k, 7, sizeof(cl_int), &aW);
        err |= clSetKernelArg(k, 8, sizeof(cl_int), &aOH);
        err |= clSetKernelArg(k, 9, sizeof(cl_int), &aOW);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "clSetKernelArg conv_transpose2x2");
            goto done;
        }
    }
    {
        size_t gws[3] = {(size_t)OW, (size_t)OH, (size_t)batch * Cout};

        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, NULL, 0, NULL,
                                     NULL);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "conv_transpose2x2");
            goto done;
        }
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto done;
    }
    rc = read_f32(o, bufY, Y, (size_t)out_elems);
    if (rc != HSCL_OK)
        goto done;

    for (b = 0; b < batch; b++) {
        for (co = 0; co < Cout; co++) {
            for (y = 0; y < OH; y++) {
                for (x = 0; x < OW; x++) {
                    double s = B[co];

                    for (ci = 0; ci < Cin; ci++) {
                        const double wv =
                            Wt[(((long)ci * Cout + co) * 2 + (y & 1)) * 2 +
                               (x & 1)];
                        const double xv = X[((long)b * Cin + ci) * H * W +
                                            (long)(y >> 1) * W + (x >> 1)];

                        s += wv * xv;
                    }
                    ref[((long)b * Cout + co) * OH * OW + (long)y * OW + x] = s;
                }
            }
        }
    }
    check(label, Y, ref, (size_t)out_elems);

done:
    if (rc != HSCL_OK)
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufX);
    hscl_ocl_release(&bufW);
    hscl_ocl_release(&bufB);
    hscl_ocl_release(&bufY);
    free(X);
    free(Wt);
    free(B);
    free(Y);
    free(ref);
}

static void case_cosine(struct hscl_ocl *o, const char *label, int rows, int D)
{
    cl_kernel k = hscl_ocl_kernel(o, "cosine_sim");
    long elems = (long)rows * D;
    float *A = zcalloc(elems), *B = zcalloc(elems), *Out = zcalloc(rows);
    double *ref = dcalloc(rows);
    cl_mem bufA = NULL, bufB = NULL, bufOut = NULL;
    cl_int err;
    int r, rc = HSCL_OK;

    if (!k) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    fill(A, (size_t)elems, 0x3D000u + rows * 7 + D);
    fill(B, (size_t)elems, 0x3D100u + rows * 3 + D * 5);
    rc = hscl_ocl_upload_f32(o, &bufA, A, (size_t)elems, "A");
    if (rc == HSCL_OK)
        rc = hscl_ocl_upload_f32(o, &bufB, B, (size_t)elems, "B");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufOut, (size_t)rows, "Out");
    if (rc != HSCL_OK) {
        g_checks++;
        g_fails++;
        goto done;
    }
    {
        cl_int arows = rows, aD = D;

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufOut);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufA);
        err |= clSetKernelArg(k, 2, sizeof(cl_mem), &bufB);
        err |= clSetKernelArg(k, 3, sizeof(cl_int), &arows);
        err |= clSetKernelArg(k, 4, sizeof(cl_int), &aD);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "clSetKernelArg cosine_sim");
            goto done;
        }
    }
    {
        size_t gws[1] = {(size_t)rows};

        err = clEnqueueNDRangeKernel(o->queue, k, 1, NULL, gws, NULL, 0, NULL,
                                     NULL);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "cosine_sim");
            goto done;
        }
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto done;
    }
    rc = read_f32(o, bufOut, Out, (size_t)rows);
    if (rc != HSCL_OK)
        goto done;

    for (r = 0; r < rows; r++) {
        double da = 0.0, db = 0.0, dab = 0.0;
        int i;

        for (i = 0; i < D; i++) {
            const double x = A[(long)r * D + i], y = B[(long)r * D + i];

            da += x * x;
            db += y * y;
            dab += x * y;
        }
        ref[r] = dab / (sqrt(da) * sqrt(db));
    }
    check(label, Out, ref, (size_t)rows);

done:
    if (rc != HSCL_OK)
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufA);
    hscl_ocl_release(&bufB);
    hscl_ocl_release(&bufOut);
    free(A);
    free(B);
    free(Out);
    free(ref);
}

/* attention_small: global MHSA over N tokens, qkv layout
 * [B, N, 3 * heads * head_dim], output [B, N, heads * head_dim],
 * scale = head_dim ^ -0.5, softmax over the keys. Double reference:
 * per (tile, head) score row -> softmax -> weighted V sum. */
static void case_attention(struct hscl_ocl *o, const char *label, int B, int N,
                           int heads, int HD)
{
    cl_kernel k = hscl_ocl_kernel(o, "attention_small");
    const int AHD = heads * HD;
    const long qkv_elems = (long)B * N * 3 * AHD, y_elems = (long)B * N * AHD;
    const float scale = 1.0f / sqrtf((float)HD);
    float *QKV = zcalloc((size_t)qkv_elems), *Y = zcalloc((size_t)y_elems);
    double *ref = dcalloc((size_t)y_elems);
    cl_mem bufQKV = NULL, bufY = NULL;
    cl_int err;
    int rc = HSCL_OK;

    if (!k) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    fill(QKV, (size_t)qkv_elems, 0xA77u + B * 31 + N * 7 + heads * 13 + HD);
    rc = hscl_ocl_upload_f32(o, &bufQKV, QKV, (size_t)qkv_elems, "QKV");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufY, (size_t)y_elems, "Y");
    if (rc != HSCL_OK) {
        g_checks++;
        g_fails++;
        goto done;
    }
    {
        int aN = N, aheads = heads, aHD = HD;
        size_t lsz = (size_t)(((N + 15) / 16) * 16);
        size_t gws[1];

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufY);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufQKV);
        err |= clSetKernelArg(k, 2, sizeof(float), &scale);
        err |= clSetKernelArg(k, 3, sizeof(int), &aN);
        err |= clSetKernelArg(k, 4, sizeof(int), &aheads);
        err |= clSetKernelArg(k, 5, sizeof(int), &aHD);
        /* Local: the N x N score matrix. */
        err |= clSetKernelArg(k, 6, (size_t)N * N * sizeof(float), NULL);
        gws[0] = (size_t)B * heads * lsz;
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "clSetKernelArg attention_small");
            goto done;
        }
        err = clEnqueueNDRangeKernel(o->queue, k, 1, NULL, gws, &lsz, 0, NULL,
                                     NULL);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "attention_small");
            goto done;
        }
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto done;
    }
    rc = read_f32(o, bufY, Y, (size_t)y_elems);
    if (rc != HSCL_OK)
        goto done;

    {
        int b, h, i, j, c;

        for (b = 0; b < B; b++) {
            for (h = 0; h < heads; h++) {
                for (i = 0; i < N; i++) {
                    const float *q = QKV + ((long)b * N + i) * 3 * AHD + h * HD;
                    double scores[128], mx = -INFINITY, sum = 0.0;
                    double *o_row = ref + ((long)b * N + i) * AHD + h * HD;

                    if (N > 128) {
                        fprintf(stderr, "N > 128 unsupported by the test\n");
                        exit(2);
                    }
                    for (j = 0; j < N; j++) {
                        const float *k =
                            QKV + ((long)b * N + j) * 3 * AHD + AHD + h * HD;
                        double d = 0.0;

                        for (c = 0; c < HD; c++)
                            d += (double)q[c] * k[c];
                        scores[j] = d * scale;
                        if (scores[j] > mx)
                            mx = scores[j];
                    }
                    for (j = 0; j < N; j++) {
                        scores[j] = exp(scores[j] - mx);
                        sum += scores[j];
                    }
                    for (c = 0; c < HD; c++) {
                        double acc = 0.0;

                        for (j = 0; j < N; j++) {
                            const float *v = QKV + ((long)b * N + j) * 3 * AHD +
                                             2 * AHD + h * HD;

                            acc += (scores[j] / sum) * v[c];
                        }
                        o_row[c] = acc;
                    }
                }
            }
        }
    }
    check(label, Y, ref, (size_t)y_elems);

done:
    if (rc != HSCL_OK)
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufQKV);
    hscl_ocl_release(&bufY);
    free(QKV);
    free(Y);
    free(ref);
}

/* sample_attention: deformable sampling attention of the fusion model.
 * Offsets are random in [-2, 2) grid units so sample points land both
 * inside and outside the token grid (exercises the per-corner zero
 * padding); RefPts are the token centres ((x + 0.5) / Wp,
 * (y + 0.5) / Hp). Double reference with the same grid_sample
 * semantics (verified against torch: src = (g + 1) * size / 2 - 0.5,
 * out-of-bounds corners contribute weight * 0). */
static void case_sample_attention(struct hscl_ocl *o, const char *label, int B,
                                  int N, int heads, int HD, int Hp, int Wp,
                                  int P)
{
    cl_kernel k = hscl_ocl_kernel(o, "sample_attention");
    const int AHD = heads * HD;
    const long qkv_elems = (long)B * N * 3 * AHD;
    const long off_elems = (long)B * N * heads * P * 2;
    const long ref_elems = (long)B * N * 2, y_elems = (long)B * N * AHD;
    const float scale = 1.0f / sqrtf((float)HD);
    float *QKV = zcalloc((size_t)qkv_elems), *Off = zcalloc((size_t)off_elems);
    float *Ref = zcalloc((size_t)ref_elems), *Y = zcalloc((size_t)y_elems);
    double *ref = dcalloc((size_t)y_elems);
    cl_mem bufQKV = NULL, bufOff = NULL, bufRef = NULL, bufY = NULL;
    cl_int err;
    int rc = HSCL_OK;
    int b, n, h, c;

    if (P > 8 || HD > 64) {
        fprintf(stderr, "sample_attention test: P <= 8, HD <= 64 only\n");
        exit(2);
    }
    if (!k) {
        g_checks++;
        g_fails++;
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
        return;
    }
    fill(QKV, (size_t)qkv_elems, 0x5A11u + B * 17 + N * 3 + heads * 7 + HD);
    fill(Off, (size_t)off_elems, 0x5A12u + B * 5 + N * 11 + heads * 3 + P);
    for (c = 0; c < (int)off_elems; c++)
        Off[c] *= 2.0f; /* [-2, 2): points may leave the grid */
    for (b = 0; b < B; b++) {
        for (n = 0; n < N; n++) {
            const int x = n % Wp, y = n / Wp;

            Ref[((long)b * N + n) * 2] = (x + 0.5f) / Wp;
            Ref[((long)b * N + n) * 2 + 1] = (y + 0.5f) / Hp;
        }
    }
    rc = hscl_ocl_upload_f32(o, &bufQKV, QKV, (size_t)qkv_elems, "QKV");
    if (rc == HSCL_OK)
        rc = hscl_ocl_upload_f32(o, &bufOff, Off, (size_t)off_elems, "Offsets");
    if (rc == HSCL_OK)
        rc = hscl_ocl_upload_f32(o, &bufRef, Ref, (size_t)ref_elems, "RefPts");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufY, (size_t)y_elems, "Y");
    if (rc != HSCL_OK) {
        g_checks++;
        g_fails++;
        goto done;
    }
    {
        int aN = N, aheads = heads, aHD = HD, aHp = Hp, aWp = Wp, aP = P;
        size_t lsz = (size_t)HD;
        size_t gws[1];
        size_t lmem = (size_t)(HD + 2 * P * HD + P) * sizeof(float);

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufY);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufQKV);
        err |= clSetKernelArg(k, 2, sizeof(cl_mem), &bufOff);
        err |= clSetKernelArg(k, 3, sizeof(cl_mem), &bufRef);
        err |= clSetKernelArg(k, 4, sizeof(float), &scale);
        err |= clSetKernelArg(k, 5, sizeof(int), &aN);
        err |= clSetKernelArg(k, 6, sizeof(int), &aheads);
        err |= clSetKernelArg(k, 7, sizeof(int), &aHD);
        err |= clSetKernelArg(k, 8, sizeof(int), &aHp);
        err |= clSetKernelArg(k, 9, sizeof(int), &aWp);
        err |= clSetKernelArg(k, 10, sizeof(int), &aP);
        err |= clSetKernelArg(k, 11, lmem, NULL);
        gws[0] = (size_t)B * N * heads * lsz;
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "clSetKernelArg sample_attention");
            goto done;
        }
        err = clEnqueueNDRangeKernel(o->queue, k, 1, NULL, gws, &lsz, 0, NULL,
                                     NULL);
        if (err != CL_SUCCESS) {
            rc = hscl_ocl_check(err, "sample_attention");
            goto done;
        }
    }
    err = clFinish(o->queue);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clFinish");
        goto done;
    }
    rc = read_f32(o, bufY, Y, (size_t)y_elems);
    if (rc != HSCL_OK)
        goto done;

    for (b = 0; b < B; b++) {
        for (n = 0; n < N; n++) {
            const long row = (long)b * N + n;
            const double rx = Ref[row * 2], ry = Ref[row * 2 + 1];

            for (h = 0; h < heads; h++) {
                double ks[8][64], vs[8][64], attn[8];
                double mx = -INFINITY, sum = 0.0;
                int p2, c2, j;

                for (p2 = 0; p2 < P; p2++) {
                    const long obase = ((row * heads + h) * P + p2) * 2;
                    const double lx = rx + Off[obase] / Wp;
                    const double ly = ry + Off[obase + 1] / Hp;
                    const double sx = lx * Wp - 0.5, sy = ly * Hp - 0.5;
                    const int x0 = (int)floor(sx), y0 = (int)floor(sy);
                    const double fx = sx - x0, fy = sy - y0;
                    const int cx[4] = {x0, x0 + 1, x0, x0 + 1};
                    const int cy[4] = {y0, y0, y0 + 1, y0 + 1};
                    const double w[4] = {(1 - fx) * (1 - fy), fx * (1 - fy),
                                         (1 - fx) * fy, fx * fy};
                    double d = 0.0;

                    for (c2 = 0; c2 < HD; c2++) {
                        ks[p2][c2] = 0.0;
                        vs[p2][c2] = 0.0;
                    }
                    for (j = 0; j < 4; j++) {
                        const int xx = cx[j], yy = cy[j];

                        if (xx < 0 || xx >= Wp || yy < 0 || yy >= Hp)
                            continue; /* per-corner zero padding */
                        {
                            const long t = (long)b * N * 3 * AHD +
                                           (long)(yy * Wp + xx) * 3 * AHD +
                                           AHD + h * HD;

                            for (c2 = 0; c2 < HD; c2++) {
                                ks[p2][c2] += w[j] * QKV[t + c2];
                                vs[p2][c2] += w[j] * QKV[t + AHD + c2];
                            }
                        }
                    }
                    for (c2 = 0; c2 < HD; c2++)
                        d += QKV[row * 3 * AHD + h * HD + c2] * ks[p2][c2];
                    attn[p2] = (double)scale * d;
                    if (attn[p2] > mx)
                        mx = attn[p2];
                }
                for (p2 = 0; p2 < P; p2++) {
                    attn[p2] = exp(attn[p2] - mx);
                    sum += attn[p2];
                }
                for (c2 = 0; c2 < HD; c2++) {
                    double acc = 0.0;

                    for (j = 0; j < P; j++)
                        acc += (attn[j] / sum) * vs[j][c2];
                    ref[row * AHD + h * HD + c2] = acc;
                }
            }
        }
    }
    check(label, Y, ref, (size_t)y_elems);

done:
    if (rc != HSCL_OK)
        printf("%-44s FAIL  (%s)\n", label, hscl_errmsg());
    clReleaseKernel(k);
    hscl_ocl_release(&bufQKV);
    hscl_ocl_release(&bufOff);
    hscl_ocl_release(&bufRef);
    hscl_ocl_release(&bufY);
    free(QKV);
    free(Off);
    free(Ref);
    free(Y);
    free(ref);
}

/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    struct hscl_ocl ocl;
    const char *profile = NULL, *precision = NULL;
    char desc[512];
    int i, rc;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc)
            profile = argv[++i];
        else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc)
            precision = argv[++i];
        else if (strcmp(argv[i], "--emit-gemm") == 0 && i + 1 < argc)
            g_dump_dir = argv[++i];
        else {
            fprintf(stderr,
                    "usage: test_kernels [--profile auto|cpu|igpu|dgpu|egpu]"
                    " [--precision fp32|fp16] [--emit-gemm DIR]\n");
            return 2;
        }
    }

    rc = hscl_ocl_init(&ocl, profile, precision);
    if (rc != HSCL_OK) {
        fprintf(stderr, "test_kernels: %s\n", hscl_errmsg());
        return 1;
    }
    g_fp16 = ocl.fp16;
    hscl_ocl_describe(&ocl, desc, sizeof(desc));
    printf("device: %s (profile %s: %s)\n", desc, hscl_ocl_arch_name(ocl.arch),
           ocl.arch_why);

    /* --emit-gemm: run only the first GEMM case and dump its inputs
     * and results for the numpy cross-check; no other checks. */
    if (g_dump_dir) {
        case_gemm(&ocl, "gemm", "gemm 37x53x101 gelu+bias+R", 37, 53, 101, 1, 1,
                  1, 1, 1, 0.7f, 1, 101, 101, 53);
        hscl_ocl_free(&ocl);
        return g_fails ? 1 : 0;
    }

    /* GEMM family: generic, big-tile (aligned shapes), batched, and
     * the two CPU variants (shapes with lda/ldb/K multiples of 8 for
     * the float8 loads). */
    case_gemm(&ocl, "gemm", "gemm 37x53x101 gelu+bias+R", 37, 53, 101, 1, 1, 1,
              1, 1, 0.7f, 1, 101, 101, 53);
    case_gemm(&ocl, "gemm", "gemm 64x128x256 transb=0 bias", 64, 128, 256, 0, 1,
              1, 1, 0, 1.0f, 0, 256, 128, 128);
    case_gemm(&ocl, "gemm", "gemm 128x64x64 batched relu", 128, 64, 64, 1, 4, 2,
              0, 0, 1.0f, 2, 64, 64, 64);
    case_gemm(&ocl, "gemm_big", "gemm_big 130x130x132 gelu+bias+R", 130, 130,
              132, 1, 1, 1, 1, 1, 1.0f, 1, 132, 132, 130);
    case_gemm(&ocl, "gemm_big", "gemm_big 256x256x256 transb=0 bias", 256, 256,
              256, 0, 1, 1, 1, 0, 1.0f, 0, 256, 256, 256);
    case_gemm(&ocl, "gemm_cpu_t", "gemm_cpu_t 37x53x104 gelu+bias+R", 37, 53,
              104, 1, 1, 1, 1, 1, 0.5f, 1, 104, 104, 53);
    case_gemm(&ocl, "gemm_cpu_n", "gemm_cpu_n 37x56x104 transb=0 bias", 37, 56,
              104, 0, 1, 1, 1, 0, 1.0f, 0, 104, 56, 56);

    /* LayerNorm: encoder width 768 with affine + fused residual, and
     * a small row length below the work-group size without affine.
     * The barrier-based kernel is for GPU profiles; PoCL's CPU device
     * crashes on it (small-grid path), so the cpu profile gets the
     * local-memory-free variant, which is also checked on GPUs. */
    if (ocl.arch != HSCL_ARCH_CPU) {
        case_layernorm(&ocl, "layernorm 64x768 affine+R", "layernorm", 64, 768,
                       1, 1);
        case_layernorm(&ocl, "layernorm 5x100 plain", "layernorm", 5, 100, 0,
                       0);
    }
    case_layernorm(&ocl, "layernorm_cpu 64x768 affine+R", "layernorm_cpu", 64,
                   768, 1, 1);
    case_layernorm(&ocl, "layernorm_cpu 5x100 plain", "layernorm_cpu", 5, 100,
                   0, 0);

    /* Bilinear upsample: 5x7 -> 10x14, a 1-pixel axis, and a
     * non-integer ratio. */
    case_upsample(&ocl, "upsample 3x(5x7->10x14)", 3, 5, 7, 10, 14);
    case_upsample(&ocl, "upsample 1x(1x3->3x6)", 1, 1, 3, 3, 6);
    case_upsample(&ocl, "upsample 2x(3x3->7x7)", 2, 3, 3, 7, 7);

    /* Adaptive pooling: the denoising 191->100 spectral bins, the
     * 128->1 token pool and a small odd case. */
    case_pool1d(&ocl, "pool1d 4x(191->100)", 4, 191, 100);
    case_pool1d(&ocl, "pool1d 2x(128->1)", 2, 128, 1);
    case_pool1d(&ocl, "pool1d 3x(7->3)", 3, 7, 3);

    /* Convolutions: 3x3 p1 with bias, and the k2 s2 transpose. */
    case_conv3x3(&ocl, "conv3x3 2x(8->5) 9x7 bias", 2, 8, 5, 9, 7);
    case_convT2x2(&ocl, "convT2x2 1x(16->12) 9x7->18x14", 1, 16, 12, 9, 7);

    /* Cosine similarity, incl. a single 1-D row. */
    case_cosine(&ocl, "cosine 5x64", 5, 64);
    case_cosine(&ocl, "cosine 1x1", 1, 1);

    /* attention_small: the pretraining spatial shape (N = 64 tokens,
     * 12 heads of 64), the spectral shape (N = 100) and a head_dim 80
     * variant. */
    case_attention(&ocl, "attention_small 2x64 h12 d64", 2, 64, 12, 64);
    case_attention(&ocl, "attention_small 1x100 h12 d64", 1, 100, 12, 64);
    case_attention(&ocl, "attention_small 1x48 h8 d80", 1, 48, 8, 80);

    /* sample_attention: fusion-model deformable sampling, a tiny grid
     * and a realistic mini-fusion shape (offsets in [-2, 2) grid units
     * force samples outside the grid, exercising zero padding). */
    case_sample_attention(&ocl, "sample_attention 1x16 h4 d16 p8", 1, 16, 4, 16,
                          4, 4, 8);
    case_sample_attention(&ocl, "sample_attention 1x64 h12 d64 p8", 1, 64, 12,
                          64, 8, 8, 8);

    hscl_ocl_free(&ocl);
    printf("%d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}