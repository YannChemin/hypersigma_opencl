/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The transformer block stack shared by the two
 *               pretraining encoders (src/spat.c, src/spec.c): the
 *               P2 kernel launches (GEMM / LayerNorm / attention_small),
 *               the blocks.i.* weight loading, the run scratch and the
 *               block loop itself (LayerNorm -> qkv GEMM + bias ->
 *               attention -> proj GEMM + bias + residual -> LayerNorm
 *               -> fc1 GEMM + bias + GELU-erf -> fc2 GEMM + bias +
 *               residual, per block). Internal to the library.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "vit.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"

/* Re-wrap the current error channel message with context: the result
 * is "<context>: <original message>". The message must be captured
 * after formatting the context, and hscl_set_error() replaces the
 * buffer hscl_errmsg() reads, so both go through local buffers. */
static int wrap_err(int rc, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

static int wrap_err(int rc, const char *fmt, ...)
{
    char ctx[192], msg[320];
    const char *prev = hscl_errmsg();
    va_list ap;
    int n;

    va_start(ap, fmt);
    n = vsnprintf(ctx, sizeof(ctx), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(ctx))
        ctx[0] = 0;
    if (*prev)
        snprintf(msg, sizeof(msg), "%s: %s", ctx, prev);
    else
        snprintf(msg, sizeof(msg), "%s", ctx);
    hscl_set_error(rc, "%s", msg);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Weight loading.                                                     */

/* The authors' loaders strip a leading "module." (DataParallel) or
 * "encoder." wrapper (convert.c); try those too, defensively - the
 * base checkpoints carry none. */
static const struct pth_tensor *find_prefixed(const struct pth_file *pf,
                                              const char *name)
{
    const struct pth_tensor *t = pth_find(pf, name);
    char buf[160];

    if (t)
        return t;
    if (snprintf(buf, sizeof(buf), "module.%s", name) < (int)sizeof(buf) &&
        (t = pth_find(pf, buf)))
        return t;
    if (snprintf(buf, sizeof(buf), "encoder.%s", name) < (int)sizeof(buf))
        t = pth_find(pf, buf);
    return t;
}

int hscl_vit_load_tensor(const struct pth_file *pf, struct hscl_ocl *ocl,
                         const char *name, int ndim, const long *shape,
                         float **host, cl_mem *d)
{
    const struct pth_tensor *t = find_prefixed(pf, name);
    long numel = 1;
    int i;
    int rc;

    *host = NULL;
    *d = NULL;
    if (!t) {
        hscl_set_error(HSCL_E_NOTFOUND,
                       "hscl_vit: checkpoint tensor <%s> "
                       "not found",
                       name);
        return HSCL_E_NOTFOUND;
    }
    if (t->ndim != ndim) {
        hscl_set_error(HSCL_E_FORMAT,
                       "hscl_vit: <%s> has %d dims, expected "
                       "%d",
                       name, t->ndim, ndim);
        return HSCL_E_FORMAT;
    }
    for (i = 0; i < ndim; i++) {
        if (shape[i] >= 0 && t->shape[i] != shape[i]) {
            hscl_set_error(HSCL_E_FORMAT,
                           "hscl_vit: <%s> dim %d is %ld, expected %ld", name,
                           i, t->shape[i], shape[i]);
            return HSCL_E_FORMAT;
        }
        numel *= t->shape[i];
    }
    rc = pth_read_f32(pf, t, host);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_vit: reading <%s>", name);
    rc = hscl_ocl_upload_f32(ocl, d, *host, (size_t)numel, name);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_vit: uploading <%s>", name);
    return HSCL_OK;
}

static void blk_free(struct hscl_vit_blk *b)
{
    free(b->n1_w);
    free(b->n1_b);
    free(b->n2_w);
    free(b->n2_b);
    free(b->qkv_w);
    free(b->qkv_b);
    free(b->proj_w);
    free(b->proj_b);
    free(b->fc1_w);
    free(b->fc1_b);
    free(b->fc2_w);
    free(b->fc2_b);
}

static void blk_dev_free(struct hscl_vit_blk *b)
{
    hscl_ocl_release(&b->d_n1_w);
    hscl_ocl_release(&b->d_n1_b);
    hscl_ocl_release(&b->d_n2_w);
    hscl_ocl_release(&b->d_n2_b);
    hscl_ocl_release(&b->d_qkv_w);
    hscl_ocl_release(&b->d_qkv_b);
    hscl_ocl_release(&b->d_proj_w);
    hscl_ocl_release(&b->d_proj_b);
    hscl_ocl_release(&b->d_fc1_w);
    hscl_ocl_release(&b->d_fc1_b);
    hscl_ocl_release(&b->d_fc2_w);
    hscl_ocl_release(&b->d_fc2_b);
}

/* One block's 12 tensors; early exit on the first failure. */
static int load_blk(const struct pth_file *pf, struct hscl_ocl *ocl, int i,
                    struct hscl_vit_blk *b)
{
    static const long d1[1] = {HSCL_VIT_DIM};
    static const long qkv2[2] = {HSCL_VIT_QKV_DIM, HSCL_VIT_DIM};
    static const long qkv1[1] = {HSCL_VIT_QKV_DIM};
    static const long dim2[2] = {HSCL_VIT_DIM, HSCL_VIT_DIM};
    static const long mlp2a[2] = {HSCL_VIT_MLP_DIM, HSCL_VIT_DIM};
    static const long mlp1a[1] = {HSCL_VIT_MLP_DIM};
    static const long mlp2b[2] = {HSCL_VIT_DIM, HSCL_VIT_MLP_DIM};
    char name[64];
    int rc;

#define LOAD(field, key, ndim, shape)                                          \
    do {                                                                       \
        snprintf(name, sizeof(name), "blocks.%d." key, i);                     \
        rc = hscl_vit_load_tensor(pf, ocl, name, ndim, shape, &b->field,       \
                                  &b->d_##field);                              \
        if (rc != HSCL_OK)                                                     \
            return rc;                                                         \
    } while (0)

    LOAD(n1_w, "norm1.weight", 1, d1);
    LOAD(n1_b, "norm1.bias", 1, d1);
    LOAD(qkv_w, "attn.qkv.weight", 2, qkv2);
    LOAD(qkv_b, "attn.qkv.bias", 1, qkv1);
    LOAD(proj_w, "attn.proj.weight", 2, dim2);
    LOAD(proj_b, "attn.proj.bias", 1, d1);
    LOAD(n2_w, "norm2.weight", 1, d1);
    LOAD(n2_b, "norm2.bias", 1, d1);
    LOAD(fc1_w, "mlp.fc1.weight", 2, mlp2a);
    LOAD(fc1_b, "mlp.fc1.bias", 1, mlp1a);
    LOAD(fc2_w, "mlp.fc2.weight", 2, mlp2b);
    LOAD(fc2_b, "mlp.fc2.bias", 1, d1);
#undef LOAD

    return HSCL_OK;
}

int hscl_vit_blks_load(struct hscl_vit_blk *blks, int depth,
                       const struct pth_file *pf, struct hscl_ocl *ocl)
{
    int i;

    for (i = 0; i < depth; i++) {
        int rc = load_blk(pf, ocl, i, &blks[i]);

        if (rc != HSCL_OK) {
            while (--i >= 0) {
                blk_free(&blks[i]);
                blk_dev_free(&blks[i]);
            }
            return rc;
        }
    }
    return HSCL_OK;
}

void hscl_vit_blks_free(struct hscl_vit_blk *blks, int depth)
{
    int i;

    if (!blks)
        return;
    for (i = 0; i < depth; i++) {
        blk_free(&blks[i]);
        blk_dev_free(&blks[i]);
    }
}

/* ------------------------------------------------------------------ */
/* Run scratch.                                                        */

int hscl_vit_scratch_grow(struct hscl_vit_scratch *sc, struct hscl_ocl *ocl,
                          size_t M)
{
    if (M <= sc->cap_m)
        return HSCL_OK;
    hscl_ocl_release(&sc->xa);
    hscl_ocl_release(&sc->xb);
    hscl_ocl_release(&sc->tmp);
    hscl_ocl_release(&sc->qkv);
    hscl_ocl_release(&sc->att);
    hscl_ocl_release(&sc->h);
    {
        int rc = hscl_ocl_alloc_f32(ocl, &sc->xa, M * HSCL_VIT_DIM, "xa");

        if (rc == HSCL_OK)
            rc = hscl_ocl_alloc_f32(ocl, &sc->xb, M * HSCL_VIT_DIM, "xb");
        if (rc == HSCL_OK)
            rc = hscl_ocl_alloc_f32(ocl, &sc->tmp, M * HSCL_VIT_DIM, "tmp");
        if (rc == HSCL_OK)
            rc = hscl_ocl_alloc_f32(ocl, &sc->qkv, M * HSCL_VIT_QKV_DIM, "qkv");
        if (rc == HSCL_OK)
            rc = hscl_ocl_alloc_f32(ocl, &sc->att, M * HSCL_VIT_DIM, "att");
        if (rc == HSCL_OK)
            rc = hscl_ocl_alloc_f32(ocl, &sc->h, M * HSCL_VIT_MLP_DIM, "h");
        if (rc != HSCL_OK)
            return rc;
    }
    sc->cap_m = M;
    return HSCL_OK;
}

void hscl_vit_scratch_free(struct hscl_vit_scratch *sc)
{
    hscl_ocl_release(&sc->xa);
    hscl_ocl_release(&sc->xb);
    hscl_ocl_release(&sc->tmp);
    hscl_ocl_release(&sc->qkv);
    hscl_ocl_release(&sc->att);
    hscl_ocl_release(&sc->h);
    sc->cap_m = 0;
}

/* ------------------------------------------------------------------ */
/* Kernel launches.                                                    */
/*                                                                       */
/* Pipelining contract (P10): these wrappers ENQUEUE and return without  */
/* draining the queue. The command queue is in-order, so a chain of      */
/* launches (the block stack, a front-end GEMM into it) executes in      */
/* order without host round-trips; the caller synchronises where it      */
/* consumes device data on the host (the blocking read/map helpers, or   */
/* an explicit clFinish). A runtime failure of a kernel then surfaces    */
/* at the next such synchronisation, still inside the same public call.  */
/* ------------------------------------------------------------------ */

/* C = A x W^T + bias (+ R), act in {0 none, 1 GELU-erf}; single batch,
 * zero offsets/strides, alpha 1. W is [N, K] (the Linear / Conv2d
 * layout, transb). */
int hscl_vit_gemm(struct hscl_ocl *o, int M, int N, int K, cl_mem A, int lda,
                  cl_mem W, cl_mem bias, cl_mem R, cl_mem C, int act)
{
    const char *kname;
    cl_kernel k;
    cl_int cM = M, cN = N, cK = K, clda = lda, cldc = N, ctr = 1, cact = act,
           cnb1 = 1;
    cl_long zero = 0;
    cl_float alpha = 1.0f;
    cl_mem nullmem = NULL;
    cl_int err;
    size_t gws[3], lws[3] = {16, 16, 1};
    int rc = HSCL_OK;

    /* gemm_big needs lda, ldb (= K here, transb) and K multiples of 4;
     * every encoder shape satisfies that. The CPU profile gets the
     * local-memory-free variant (PoCL). A 64 x 64-tile variant for the
     * shapes whose 128 x 128 grid cannot fill the device was measured
     * (P10) and is a consistent ~10-15% loss: the N = 768 GEMMs are
     * weight-bandwidth-bound, so halving the arithmetic intensity to
     * buy work-groups loses more than the idle compute units cost. */
    if (o->arch == HSCL_ARCH_CPU)
        kname = "gemm_cpu_t";
    else if (K % 4 == 0 && lda % 4 == 0 && N % 4 == 0)
        kname = "gemm_big";
    else
        kname = "gemm";
    k = hscl_ocl_kernel(o, kname);
    if (!k)
        return HSCL_E_NOTFOUND;

    err = clSetKernelArg(k, 0, sizeof(cM), &cM);
    err |= clSetKernelArg(k, 1, sizeof(cN), &cN);
    err |= clSetKernelArg(k, 2, sizeof(cK), &cK);
    err |= clSetKernelArg(k, 3, sizeof(cl_mem), &A);
    err |= clSetKernelArg(k, 4, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 5, sizeof(clda), &clda);
    err |= clSetKernelArg(k, 6, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 7, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 8, sizeof(cl_mem), &W);
    err |= clSetKernelArg(k, 9, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 10, sizeof(cK), &cK); /* ldb = K, transb */
    err |= clSetKernelArg(k, 11, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 12, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 13, sizeof(ctr), &ctr);
    err |= clSetKernelArg(k, 14, sizeof(cl_mem), &C);
    err |= clSetKernelArg(k, 15, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 16, sizeof(cldc), &cldc);
    err |= clSetKernelArg(k, 17, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 18, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 19, sizeof(cnb1), &cnb1);
    err |= clSetKernelArg(k, 20, sizeof(cl_mem), bias ? &bias : &nullmem);
    err |= clSetKernelArg(k, 21, sizeof(cl_mem), R ? &R : &nullmem);
    err |= clSetKernelArg(k, 22, sizeof(zero), &zero);
    err |= clSetKernelArg(k, 23, sizeof(alpha), &alpha);
    err |= clSetKernelArg(k, 24, sizeof(cact), &cact);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clSetKernelArg vit_gemm");
        goto done;
    }
    if (strcmp(kname, "gemm_big") == 0) {
        gws[0] = ((size_t)N + 127) / 128 * 16;
        gws[1] = ((size_t)M + 127) / 128 * 16;
        gws[2] = 1;
        err = hscl_ocl_launch(o, k, "gemm_big", 3, gws, lws);
    }
    else if (strcmp(kname, "gemm_cpu_t") == 0) {
        gws[0] = ((size_t)N + 3) / 4;
        gws[1] = ((size_t)M + 1) / 2;
        gws[2] = 1;
        err = hscl_ocl_launch(o, k, "gemm_cpu_t", 3, gws, NULL);
    }
    else {
        gws[0] = ((size_t)N + 63) / 64 * 16;
        gws[1] = ((size_t)M + 63) / 64 * 16;
        gws[2] = 1;
        err = hscl_ocl_launch(o, k, kname, 3, gws, lws);
    }
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, kname);
        goto done;
    }

done:
    clReleaseKernel(k);
    if (rc != HSCL_OK)
        rc = wrap_err(rc, "hscl_vit: %s M=%d N=%d K=%d", kname, M, N, K);
    return rc;
}

/* Y = LayerNorm(X, W, B) over rows of length C, eps 1e-6. The barrier
 * kernel is for GPU profiles; PoCL's CPU device crashes on it, so the
 * cpu profile gets the local-memory-free variant. */
int hscl_vit_layernorm(struct hscl_ocl *o, cl_mem Y, cl_mem X, cl_mem W,
                       cl_mem B, int rows, int C)
{
    const char *kname =
        o->arch == HSCL_ARCH_CPU ? "layernorm_cpu" : "layernorm";
    cl_kernel k = hscl_ocl_kernel(o, kname);
    cl_mem nullmem = NULL;
    cl_long stride = C;
    cl_int arows = rows, aC = C;
    cl_float eps = HSCL_VIT_LN_EPS;
    cl_int err;
    size_t gws[3], lws[3] = {256, 1, 1};
    int rc = HSCL_OK;

    if (!k)
        return HSCL_E_NOTFOUND;
    err = clSetKernelArg(k, 0, sizeof(cl_mem), &Y);
    err |= clSetKernelArg(k, 1, sizeof(cl_mem), &X);
    err |= clSetKernelArg(k, 2, sizeof(cl_mem), &W);
    err |= clSetKernelArg(k, 3, sizeof(cl_mem), &B);
    err |= clSetKernelArg(k, 4, sizeof(cl_mem), &nullmem);
    err |= clSetKernelArg(k, 5, sizeof(stride), &stride);
    err |= clSetKernelArg(k, 6, sizeof(arows), &arows);
    err |= clSetKernelArg(k, 7, sizeof(aC), &aC);
    err |= clSetKernelArg(k, 8, sizeof(eps), &eps);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clSetKernelArg vit_layernorm");
        goto done;
    }
    if (o->arch != HSCL_ARCH_CPU) {
        gws[0] = (size_t)rows * 256;
        gws[1] = gws[2] = 1;
        err = hscl_ocl_launch(o, k, kname, 3, gws, lws);
    }
    else {
        gws[0] = (size_t)rows;
        err = hscl_ocl_launch(o, k, kname, 1, gws, NULL);
    }
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, kname);
        goto done;
    }

done:
    clReleaseKernel(k);
    if (rc != HSCL_OK)
        rc = wrap_err(rc, "hscl_vit: %s rows=%d C=%d", kname, rows, C);
    return rc;
}

/* Global MHSA over the batch of B tiles of N tokens: one work-group
 * per (tile, head), the N x N score matrix in local memory (16 KiB at
 * N = 64, 40 KiB at N = 100). */
int hscl_vit_attention(struct hscl_ocl *o, int B, int N, cl_mem Y, cl_mem QKV)
{
    cl_kernel k = hscl_ocl_kernel(o, "attention_small");
    cl_float scale = HSCL_VIT_ATTN_SCALE;
    cl_int aN = N, aheads = HSCL_VIT_HEADS, aHD = HSCL_VIT_HEAD_DIM;
    size_t lsz = (size_t)(((unsigned)N + 15) / 16 * 16);
    cl_int err;
    int rc = HSCL_OK;

    if (!k)
        return HSCL_E_NOTFOUND;
    err = clSetKernelArg(k, 0, sizeof(cl_mem), &Y);
    err |= clSetKernelArg(k, 1, sizeof(cl_mem), &QKV);
    err |= clSetKernelArg(k, 2, sizeof(scale), &scale);
    err |= clSetKernelArg(k, 3, sizeof(aN), &aN);
    err |= clSetKernelArg(k, 4, sizeof(aheads), &aheads);
    err |= clSetKernelArg(k, 5, sizeof(aHD), &aHD);
    err |= clSetKernelArg(k, 6, (size_t)N * N * sizeof(float), NULL);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clSetKernelArg vit_attention");
        goto done;
    }
    {
        size_t gws[1] = {(size_t)B * HSCL_VIT_HEADS * lsz};

        err = hscl_ocl_launch(o, k, "attention_small", 1, gws, &lsz);
    }
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "attention_small");
        goto done;
    }

done:
    clReleaseKernel(k);
    if (rc != HSCL_OK)
        rc = wrap_err(rc, "hscl_vit: attention_small B=%d N=%d", B, N);
    return rc;
}

/* ------------------------------------------------------------------ */
/* The block stack.                                                    */

int hscl_vit_run_blocks(struct hscl_vit_scratch *sc, struct hscl_ocl *ocl,
                        int B, int N, int depth,
                        const struct hscl_vit_blk *blks, cl_mem *x_io,
                        float **block_out)
{
    const int M = B * N;
    const size_t xdim = (size_t)M * HSCL_VIT_DIM;
    cl_mem cur = *x_io;
    int i, rc;

    /* The residual stream ping-pongs cur <-> the other scratch stream;
     * each block writes its result back into cur (proj reads cur as
     * R, fc2 writes cur as C), so *x_io holds the stack output. */
    for (i = 0; i < depth; i++) {
        const struct hscl_vit_blk *b = &blks[i];
        cl_mem other = (cur == sc->xa) ? sc->xb : sc->xa;

        /* x + attn(LN1(x)) */
        rc = hscl_vit_layernorm(ocl, sc->tmp, cur, b->d_n1_w, b->d_n1_b, M,
                                HSCL_VIT_DIM);
        if (rc != HSCL_OK)
            return rc;
        rc = hscl_vit_gemm(ocl, M, HSCL_VIT_QKV_DIM, HSCL_VIT_DIM, sc->tmp,
                           HSCL_VIT_DIM, b->d_qkv_w, b->d_qkv_b, NULL, sc->qkv,
                           0);
        if (rc != HSCL_OK)
            return rc;
        rc = hscl_vit_attention(ocl, B, N, sc->att, sc->qkv);
        if (rc != HSCL_OK)
            return rc;
        rc = hscl_vit_gemm(ocl, M, HSCL_VIT_DIM, HSCL_VIT_DIM, sc->att,
                           HSCL_VIT_DIM, b->d_proj_w, b->d_proj_b, cur, other,
                           0);
        if (rc != HSCL_OK)
            return rc;
        /* x + mlp(LN2(x)) */
        rc = hscl_vit_layernorm(ocl, sc->tmp, other, b->d_n2_w, b->d_n2_b, M,
                                HSCL_VIT_DIM);
        if (rc != HSCL_OK)
            return rc;
        rc = hscl_vit_gemm(ocl, M, HSCL_VIT_MLP_DIM, HSCL_VIT_DIM, sc->tmp,
                           HSCL_VIT_DIM, b->d_fc1_w, b->d_fc1_b, NULL, sc->h,
                           1); /* GELU-erf */
        if (rc != HSCL_OK)
            return rc;
        rc = hscl_vit_gemm(ocl, M, HSCL_VIT_DIM, HSCL_VIT_MLP_DIM, sc->h,
                           HSCL_VIT_MLP_DIM, b->d_fc2_w, b->d_fc2_b, other, cur,
                           0);
        if (rc != HSCL_OK)
            return rc;
        if (block_out && block_out[i]) {
            rc = hscl_ocl_read_f32(ocl, cur, block_out[i], xdim, "block");
            if (rc != HSCL_OK)
                return rc;
        }
    }
    *x_io = cur;
    return HSCL_OK;
}