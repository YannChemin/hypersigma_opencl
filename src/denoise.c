/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin@gmail.com>
 * PURPOSE:      P8 denoising graph (src/denoise.h, doc/denoise_graph.md):
 *               the weight load of the five submodules, the per-tile
 *               forward (the four block stacks over the shared gemm /
 *               LayerNorm launches, the large-N global attention as
 *               per-head score GEMMs + softmax_rows, the SampleAttention
 *               gather, the fusion head) and the full-cube pipeline
 *               (min-max scale, overlap tiling with cosine blend, the
 *               graph per tile, blend, undo, optional Gaussian inverse
 *               band resampling). Internal to the library.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "denoise.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "convert.h"
#include "err.h"
#include "hydice_bands.h"
#include "spectral.h"
#include "vit.h"

/* Re-wrap the current error channel message with context: the result
 * is "<context>: <original message>". Same pattern as vit.c. */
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
/* Kernel launches.                                                     */

/* Enqueue + finish + report. The caller releases the kernel. */
static int dn_launch(struct hscl_ocl *o, cl_kernel k, int dim,
                     const size_t *gws, const size_t *lws, const char *what)
{
    cl_int err =
        clEnqueueNDRangeKernel(o->queue, k, dim, NULL, gws, lws, 0, NULL, NULL);

    if (err != CL_SUCCESS)
        return hscl_ocl_check(err, what);
    err = clFinish(o->queue);
    if (err != CL_SUCCESS)
        return hscl_ocl_check(err, "clFinish");
    return HSCL_OK;
}

/* The denoising graph's GEMMs need the full operand contract of the
 * gemm family (offsets, row strides, transb, batch strides, alpha,
 * activation): hscl_vit_gemm is Linear-only and cannot express the
 * per-head attention GEMMs (A and B are column slices of one qkv
 * buffer, C a slice of the attention output). Kernel choice follows
 * the alignment rules of each kernel:
 *   cpu:  gemm_cpu_t (transb) needs lda, ldb, aoff, boff and the batch
 *         strides sa0, sb0 multiples of 8 (vload8); gemm_cpu_n
 *         (transb=0) needs ldb, boff, sb0 % 8; else the scalar gemm.
 *   gpu:  gemm_big needs K, lda, ldb, aoff, boff, sa0, sb0 and N
 *         multiples of 4 (its LDF4 tail reads past K when K % 4 != 0
 *         and vload4 needs 4-element alignment); else the scalar gemm. */
static int dn_gemm(struct hscl_ocl *o, int M, int N, int K, cl_mem A, long aoff,
                   int lda, long sa0, long sa1, cl_mem B, long boff, int ldb,
                   long sb0, long sb1, int transb, cl_mem C, long coff, int ldc,
                   long sc0, long sc1, int nb, cl_mem bias, cl_mem R, long roff,
                   float alpha, int act)
{
    const char *kname;
    cl_kernel k;
    cl_mem nullmem = NULL;
    cl_int cM = M, cN = N, cK = K, clda = lda, cldb = ldb, cldc = ldc,
           ctr = transb, cact = act, cnb1 = 1;
    cl_long caoff = aoff, csa0 = sa0, csa1 = sa1, cboff = boff, csb0 = sb0,
            csb1 = sb1, ccoff = coff, csc0 = sc0, csc1 = sc1, croff = roff;
    cl_float alpha_f = alpha;
    cl_int err;
    size_t gws[3], lws[3] = {16, 16, 1};
    int cpu_vec, rc = HSCL_OK;

    if (o->arch == HSCL_ARCH_CPU) {
        if (transb && lda % 8 == 0 && ldb % 8 == 0 && aoff % 8 == 0 &&
            boff % 8 == 0 && sa0 % 8 == 0 && sb0 % 8 == 0)
            kname = "gemm_cpu_t";
        else if (!transb && ldb % 8 == 0 && boff % 8 == 0 && sb0 % 8 == 0)
            kname = "gemm_cpu_n";
        else
            kname = "gemm";
    }
    else if (K % 4 == 0 && lda % 4 == 0 && ldb % 4 == 0 && aoff % 4 == 0 &&
             boff % 4 == 0 && sa0 % 4 == 0 && sb0 % 4 == 0 && N % 4 == 0)
        kname = "gemm_big";
    else
        kname = "gemm";
    cpu_vec =
        strcmp(kname, "gemm_cpu_t") == 0 || strcmp(kname, "gemm_cpu_n") == 0;
    k = hscl_ocl_kernel(o, kname);
    if (!k)
        return HSCL_E_NOTFOUND;

    err = clSetKernelArg(k, 0, sizeof(cM), &cM);
    err |= clSetKernelArg(k, 1, sizeof(cN), &cN);
    err |= clSetKernelArg(k, 2, sizeof(cK), &cK);
    err |= clSetKernelArg(k, 3, sizeof(cl_mem), &A);
    err |= clSetKernelArg(k, 4, sizeof(caoff), &caoff);
    err |= clSetKernelArg(k, 5, sizeof(clda), &clda);
    err |= clSetKernelArg(k, 6, sizeof(csa0), &csa0);
    err |= clSetKernelArg(k, 7, sizeof(csa1), &csa1);
    err |= clSetKernelArg(k, 8, sizeof(cl_mem), &B);
    err |= clSetKernelArg(k, 9, sizeof(cboff), &cboff);
    err |= clSetKernelArg(k, 10, sizeof(cldb), &cldb);
    err |= clSetKernelArg(k, 11, sizeof(csb0), &csb0);
    err |= clSetKernelArg(k, 12, sizeof(csb1), &csb1);
    err |= clSetKernelArg(k, 13, sizeof(ctr), &ctr);
    err |= clSetKernelArg(k, 14, sizeof(cl_mem), &C);
    err |= clSetKernelArg(k, 15, sizeof(ccoff), &ccoff);
    err |= clSetKernelArg(k, 16, sizeof(cldc), &cldc);
    err |= clSetKernelArg(k, 17, sizeof(csc0), &csc0);
    err |= clSetKernelArg(k, 18, sizeof(csc1), &csc1);
    err |= clSetKernelArg(k, 19, sizeof(cnb1), &cnb1);
    err |= clSetKernelArg(k, 20, sizeof(cl_mem), bias ? &bias : &nullmem);
    err |= clSetKernelArg(k, 21, sizeof(cl_mem), R ? &R : &nullmem);
    err |= clSetKernelArg(k, 22, sizeof(croff), &croff);
    err |= clSetKernelArg(k, 23, sizeof(alpha_f), &alpha_f);
    err |= clSetKernelArg(k, 24, sizeof(cact), &cact);
    if (err != CL_SUCCESS) {
        rc = hscl_ocl_check(err, "clSetKernelArg dn_gemm");
        goto done;
    }
    if (strcmp(kname, "gemm_big") == 0) {
        gws[0] = ((size_t)N + 127) / 128 * 16;
        gws[1] = ((size_t)M + 127) / 128 * 16;
    }
    else if (strcmp(kname, "gemm_cpu_t") == 0) {
        gws[0] = ((size_t)N + 3) / 4;
        gws[1] = ((size_t)M + 1) / 2;
    }
    else if (strcmp(kname, "gemm_cpu_n") == 0) {
        gws[0] = ((size_t)N + 7) / 8;
        gws[1] = ((size_t)M + 3) / 4;
    }
    else {
        gws[0] = ((size_t)N + 63) / 64 * 16;
        gws[1] = ((size_t)M + 63) / 64 * 16;
    }
    gws[2] = (size_t)nb;
    rc = dn_launch(o, k, 3, gws, cpu_vec ? NULL : lws, kname);

done:
    clReleaseKernel(k);
    if (rc != HSCL_OK)
        rc = wrap_err(rc, "hscl_dn: %s M=%d N=%d K=%d", kname, M, N, K);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Small-kernel launches.                                               */

/* One kernel argument: size in bytes + pointer to the value (NULL for
 * a local-memory reservation). */
struct dn_arg {
    size_t sz;
    const void *val;
};

/* Create the kernel by name, set its arguments from the {size, value}
 * list and run it (dim-dimensional gws, lws may be NULL). The kernel
 * is created and released here; the launch errors go through the hscl
 * error channel. */
static int dn_k(struct hscl_ocl *o, const char *kname, int dim,
                const size_t *gws, const size_t *lws, const struct dn_arg *args,
                int nargs)
{
    cl_kernel k = hscl_ocl_kernel(o, kname);
    cl_int err = CL_SUCCESS;
    int i, rc = HSCL_OK;

    if (!k)
        return HSCL_E_NOTFOUND;
    for (i = 0; i < nargs; i++)
        err |= clSetKernelArg(k, i, args[i].sz, args[i].val);
    if (err == CL_SUCCESS) {
        err = clEnqueueNDRangeKernel(o->queue, k, dim, NULL, gws, lws, 0, NULL,
                                     NULL);
        if (err == CL_SUCCESS) {
            err = clFinish(o->queue);
            if (err != CL_SUCCESS)
                rc = hscl_ocl_check(err, "clFinish");
        }
        if (err != CL_SUCCESS && rc == HSCL_OK)
            rc = hscl_ocl_check(err, kname);
    }
    else
        rc = hscl_ocl_check(err, kname);
    clReleaseKernel(k);
    if (rc != HSCL_OK)
        rc = wrap_err(rc, "hscl_dn: %s", kname);
    return rc;
}

/* Forward Conv2d k2 s2 p0 (the spatial patch embed): X [Cin, H, W],
 * Y [Cout, H/2, W/2], Wt the PyTorch [Cout, Cin, 2, 2] weight. */
static int dn_conv2x2s2(struct hscl_ocl *o, cl_mem Y, cl_mem X, cl_mem Wt,
                        cl_mem B, int Cin, int Cout, int H, int W)
{
    cl_int aCin = Cin, aCout = Cout, aH = H, aW = W;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y}, {sizeof(cl_mem), &X},  {sizeof(cl_mem), &Wt},
        {sizeof(cl_mem), &B}, {sizeof(aCin), &aCin}, {sizeof(aCout), &aCout},
        {sizeof(aH), &aH},    {sizeof(aW), &aW},
    };
    size_t gws[3] = {(size_t)(W / 2), (size_t)(H / 2), (size_t)Cout};

    return dn_k(o, "conv2x2s2", 3, gws, NULL, args, 8);
}

/* Conv2d k3 s1 p1 with bias (the fusion reconstructor). */
static int dn_conv3x3(struct hscl_ocl *o, cl_mem Y, cl_mem X, cl_mem Wt,
                      cl_mem B, int Cin, int Cout, int H, int W)
{
    cl_int aCin = Cin, aCout = Cout, aH = H, aW = W;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y}, {sizeof(cl_mem), &X},  {sizeof(cl_mem), &Wt},
        {sizeof(cl_mem), &B}, {sizeof(aCin), &aCin}, {sizeof(aCout), &aCout},
        {sizeof(aH), &aH},    {sizeof(aW), &aW},
    };
    size_t gws[3] = {(size_t)W, (size_t)H, (size_t)Cout};

    return dn_k(o, "conv3x3", 3, gws, NULL, args, 8);
}

/* ConvTranspose2d k2 s2 (the spatial up1): X [Cin, H, W] -> Y [Cout,
 * 2H, 2W], Wt the PyTorch [Cin, Cout, 2, 2] weight. */
static int dn_convt2x2(struct hscl_ocl *o, cl_mem Y, cl_mem X, cl_mem Wt,
                       cl_mem B, int Cin, int Cout, int H, int W)
{
    cl_int aCin = Cin, aCout = Cout, aH = H, aW = W;
    cl_int aOH = 2 * H, aOW = 2 * W;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y}, {sizeof(cl_mem), &X},  {sizeof(cl_mem), &Wt},
        {sizeof(cl_mem), &B}, {sizeof(aCin), &aCin}, {sizeof(aCout), &aCout},
        {sizeof(aH), &aH},    {sizeof(aW), &aW},     {sizeof(aOH), &aOH},
        {sizeof(aOW), &aOW},
    };
    size_t gws[3] = {(size_t)(2 * W), (size_t)(2 * H), (size_t)Cout};

    return dn_k(o, "conv_transpose2x2", 3, gws, NULL, args, 10);
}

/* AdaptiveAvgPool1d over the last axis: X [planes, L] -> Y [planes,
 * O] (exact PyTorch bins). O == 1 is the fusion's mean over channels. */
static int dn_pool1d(struct hscl_ocl *o, cl_mem Y, cl_mem X, int planes, int L,
                     int O)
{
    cl_int aP = planes, aL = L, aO = O;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y}, {sizeof(cl_mem), &X}, {sizeof(aP), &aP},
        {sizeof(aL), &aL},    {sizeof(aO), &aO},
    };
    size_t gws[3] = {(size_t)O, (size_t)planes, 1};

    return dn_k(o, "adaptive_pool1d", 3, gws, NULL, args, 5);
}

/* Y = X + P over n elements (the pos_embed additions). */
static int dn_eltadd(struct hscl_ocl *o, cl_mem Y, cl_mem X, cl_mem P, long n)
{
    cl_long cn = n;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y},
        {sizeof(cl_mem), &X},
        {sizeof(cl_mem), &P},
        {sizeof(cn), &cn},
    };
    size_t gws[1] = {(size_t)n};

    return dn_k(o, "eltadd", 1, gws, NULL, args, 4);
}

/* [N, xstride] token-major -> [C, N] channel-major (the token <-> image
 * views of the graph). */
static int dn_tok_to_img(struct hscl_ocl *o, cl_mem Y, cl_mem X, int N, int C,
                         int xstride)
{
    cl_int aN = N, aC = C, ax = xstride;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y}, {sizeof(cl_mem), &X}, {sizeof(aN), &aN},
        {sizeof(aC), &aC},    {sizeof(ax), &ax},
    };
    size_t gws[3] = {(size_t)N, (size_t)C, 1};

    return dn_k(o, "tok_to_img", 3, gws, NULL, args, 5);
}

/* [C, N] channel-major -> [N, ystride] token-major. */
static int dn_img_to_tok(struct hscl_ocl *o, cl_mem Y, cl_mem X, int N, int C,
                         int ystride)
{
    cl_int aN = N, aC = C, ay = ystride;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y}, {sizeof(cl_mem), &X}, {sizeof(aN), &aN},
        {sizeof(aC), &aC},    {sizeof(ay), &ay},
    };
    size_t gws[3] = {(size_t)N, (size_t)C, 1};

    return dn_k(o, "img_to_tok", 3, gws, NULL, args, 5);
}

/* Y[ooff + i] = X[i] * (1 + S[i / HW]) over n elements: the fusion's
 * (1 + w) * img into the second half of the concat buffer. */
static int dn_ss_scale(struct hscl_ocl *o, cl_mem Y, cl_mem X, cl_mem S,
                       long ooff, int HW, long n)
{
    cl_long co = ooff, cn = n;
    cl_int aHW = HW;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y}, {sizeof(cl_mem), &X}, {sizeof(cl_mem), &S},
        {sizeof(co), &co},    {sizeof(aHW), &aHW},  {sizeof(cn), &cn},
    };
    size_t gws[1] = {(size_t)n};

    return dn_k(o, "ss_scale", 1, gws, NULL, args, 6);
}

/* In-place sigmoid (the fusion band weights). */
static int dn_sigmoid(struct hscl_ocl *o, cl_mem X, long n)
{
    cl_long cn = n;
    const struct dn_arg args[] = {{sizeof(cl_mem), &X}, {sizeof(cn), &cn}};
    size_t gws[1] = {(size_t)n};

    return dn_k(o, "sigmoid_k", 1, gws, NULL, args, 2);
}

/* In-place row softmax of the [rows, cols] score matrix. One work-group
 * of lsz items per row; the two reductions go through local memory and
 * each item redundantly reduces the lsz partial results (the rows are
 * long: 100 to 4096 columns). */
static int dn_softmax(struct hscl_ocl *o, cl_mem X, int rows, int cols)
{
    cl_int arows = rows, acols = cols;
    size_t lsz = cols >= 1024 ? 256 : cols >= 256 ? 128 : 64;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &X},
        {sizeof(arows), &arows},
        {sizeof(acols), &acols},
        {lsz * sizeof(float), NULL},
    };
    size_t gws[1] = {(size_t)rows * lsz};
    size_t lws[1] = {lsz};

    return dn_k(o, "softmax_rows", 1, gws, lws, args, 4);
}

/* The deformable SampleAttention of the fusion blocks: Y [N, AHD] <-
 * QKV [N, 3 * AHD] gathered at the Offsets [N, heads * P * 2] around
 * the RefPts [N, 2] of the Hp x Wp token grid, softmax over the P = 8
 * points per head. */
static int dn_sample_att(struct hscl_ocl *o, cl_mem Y, cl_mem QKV, cl_mem Off,
                         cl_mem Ref, float scale, int N, int heads, int HD,
                         int Hp, int Wp)
{
    cl_float cscale = scale;
    cl_int aN = N, aheads = heads, aHD = HD, aHp = Hp, aWp = Wp, aP = HSCL_DN_P;
    const struct dn_arg args[] = {
        {sizeof(cl_mem), &Y},
        {sizeof(cl_mem), &QKV},
        {sizeof(cl_mem), &Off},
        {sizeof(cl_mem), &Ref},
        {sizeof(cscale), &cscale},
        {sizeof(aN), &aN},
        {sizeof(aheads), &aheads},
        {sizeof(aHD), &aHD},
        {sizeof(aHp), &aHp},
        {sizeof(aWp), &aWp},
        {sizeof(aP), &aP},
        {(size_t)(HD + 2 * HSCL_DN_P * HD + HSCL_DN_P) * sizeof(float), NULL},
    };
    size_t gws[1] = {(size_t)N * heads * HD};
    size_t lws[1] = {(size_t)HD};

    return dn_k(o, "sample_attention", 1, gws, lws, args, 12);
}

/* Read n tensor-storage elements from element offset off of src (the
 * offset-aware sibling of hscl_ocl_read_f32: the fusion's ss half of
 * f_cat lives at element offset BANDS * HW). */
static int dn_read_at(struct hscl_ocl *o, cl_mem src, long off, float *dst,
                      size_t n)
{
    size_t es = hscl_ocl_elemsize(o);

    if (es == 4)
        return hscl_ocl_read(o, src, (size_t)off * 4, dst, n * 4);
    {
        uint16_t *h = malloc(n * sizeof(uint16_t));
        size_t i;
        int rc;

        if (!h) {
            hscl_set_error(HSCL_E_MEM, "hscl_dn: out of memory (read scratch)");
            return HSCL_E_MEM;
        }
        rc = hscl_ocl_read(o, src, (size_t)off * 2, h, n * 2);
        if (rc == HSCL_OK)
            for (i = 0; i < n; i++)
                dst[i] = hscl_half_to_float(h[i]);
        free(h);
        return rc;
    }
}

/* ------------------------------------------------------------------ */
/* The block stacks.                                                    */

/* The runtime geometry of one stack: everything the block runner needs
 * beyond the weights. cur / other are the two [N, dim] residual
 * streams (the block never changes which buffer holds the current x);
 * scores is the [heads * N, N] score matrix (batched heads) or [N, N]
 * (sequential heads); soff [N, HSCL_DN_SOFF]; ref [N, 2] the normalised
 * token centres of the Hp x Wp grid. */
struct hscl_dn_rt {
    int N, dim, ahd, heads, hd, mlp;
    float scale;
    int Hp, Wp; /* the SampleAttention token grid */
    int seq;    /* regular attention runs its heads sequentially */
    cl_mem scores, soff, ref, tmp, qkv, att, h;
};

/* Global MHSA of a regular block: scores = q @ k^T * scale per head,
 * softmax_rows, attn @ v. The batched path puts all heads in one GEMM
 * (the batch axis of the gemm family walks the head slices of qkv and
 * the head slabs of the score buffer); the sequential path (the
 * adapter's regular block: [12, 4096, 4096] scores would be 768 MB)
 * reuses one [N, N] buffer per head. */
static int dn_mhsa_global(struct hscl_ocl *o, const struct hscl_dn_rt *rt)
{
    const int N = rt->N, hd = rt->hd, AHD = rt->ahd;
    const long NS = (long)N * N;
    int h, rc;

    if (!rt->seq) {
        /* scores_h = q_h @ k_h^T * scale per head: A and B are the q
         * and k slices of qkv, the batch axis walks the head slabs of
         * the score buffer. */
        rc = dn_gemm(o, N, N, hd, rt->qkv, 0, 3 * AHD, hd, 0, rt->qkv, AHD,
                     3 * AHD, hd, 0, 1, rt->scores, 0, N, NS, 0, rt->heads,
                     NULL, NULL, 0, rt->scale, 0);
        if (rc != HSCL_OK)
            return rc;
        rc = dn_softmax(o, rt->scores, rt->heads * N, N);
        if (rc != HSCL_OK)
            return rc;
        /* Per head: att_h = scores_h [N, N] @ v_h [N, hd], so the
         * output column count is hd (not ahd) and the head slabs sit
         * hd apart in att. The per-head output stride rides sc0: the
         * wrapper fixes nb1 = 1, so the kernel walks batches as
         * b0 = b, b1 = 0 and only the sc0 family lands (a sc1 stride
         * would be ignored and every head would overwrite head 0's
         * slab of att). */
        return dn_gemm(o, N, hd, N, rt->scores, 0, N, NS, 0, rt->qkv, 2 * AHD,
                       3 * AHD, hd, 0, 0, rt->att, 0, AHD, hd, 0, rt->heads,
                       NULL, NULL, 0, 1.0f, 0);
    }
    for (h = 0; h < rt->heads; h++) {
        rc = dn_gemm(o, N, N, hd, rt->qkv, (long)h * hd, 3 * AHD, 0, 0, rt->qkv,
                     AHD + (long)h * hd, 3 * AHD, 0, 0, 1, rt->scores, 0, N, 0,
                     0, 1, NULL, NULL, 0, rt->scale, 0);
        if (rc != HSCL_OK)
            return rc;
        rc = dn_softmax(o, rt->scores, N, N);
        if (rc != HSCL_OK)
            return rc;
        /* att_h = scores_h [N, N] @ v_h [N, hd] -> [N, hd] written to
         * the h-th head slab of att (column count hd, not ahd). */
        rc = dn_gemm(o, N, hd, N, rt->scores, 0, N, 0, 0, rt->qkv,
                     2 * AHD + (long)h * hd, 3 * AHD, 0, 0, 0, rt->att,
                     (long)h * hd, AHD, 0, 0, 1, NULL, NULL, 0, 1.0f, 0);
        if (rc != HSCL_OK)
            return rc;
    }
    return HSCL_OK;
}

/* One transformer block: x = x + attn(norm1(x)); x = x + mlp(norm2(x)).
 * The attention output lands in rt->att ([N, ahd]), the projection's
 * residual in other, the MLP in rt->h ([N, mlp], GELU-erf) and the
 * second residual writes the new x back into cur. */
static int dn_block(struct hscl_ocl *o, const struct hscl_dn_stack *st,
                    const struct hscl_dn_rt *rt, int i, cl_mem cur,
                    cl_mem other)
{
    const struct hscl_dn_blk *b = &st->blk[i];
    int rc;

    rc = hscl_vit_layernorm(o, rt->tmp, cur, b->d_norm1_w, b->d_norm1_b, rt->N,
                            rt->dim);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: block %d norm1", i);
    rc = dn_gemm(o, rt->N, 3 * rt->ahd, rt->dim, rt->tmp, 0, rt->dim, 0, 0,
                 b->d_qkv_w, 0, rt->dim, 0, 0, 1, rt->qkv, 0, 3 * rt->ahd, 0, 0,
                 1, b->d_qkv_b, NULL, 0, 1.0f, 0);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: block %d qkv", i);
    if (st->sample[i]) {
        /* The reference applies the offsets Linear to the QUERY slice
         * (self.sampling_offsets(q)), not to the normalised input: the
         * weight is [HSCL_DN_SOFF, ahd] and the input is qkv[:, :ahd]. */
        rc = dn_gemm(o, rt->N, HSCL_DN_SOFF, rt->ahd, rt->qkv, 0, 3 * rt->ahd,
                     0, 0, b->d_soff_w, 0, rt->ahd, 0, 0, 1, rt->soff, 0,
                     HSCL_DN_SOFF, 0, 0, 1, b->d_soff_b, NULL, 0, 1.0f, 0);
        if (rc != HSCL_OK)
            return wrap_err(rc, "hscl_dn: block %d sampling_offsets", i);
        rc = dn_sample_att(o, rt->att, rt->qkv, rt->soff, rt->ref, rt->scale,
                           rt->N, rt->heads, rt->hd, rt->Hp, rt->Wp);
        if (rc != HSCL_OK)
            return wrap_err(rc, "hscl_dn: block %d sample_attention", i);
    }
    else {
        rc = dn_mhsa_global(o, rt);
        if (rc != HSCL_OK)
            return wrap_err(rc, "hscl_dn: block %d attention", i);
    }
    rc = dn_gemm(o, rt->N, rt->dim, rt->ahd, rt->att, 0, rt->ahd, 0, 0,
                 b->d_proj_w, 0, rt->ahd, 0, 0, 1, other, 0, rt->dim, 0, 0, 1,
                 b->d_proj_b, cur, 0, 1.0f, 0);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: block %d proj", i);
    rc = hscl_vit_layernorm(o, rt->tmp, other, b->d_norm2_w, b->d_norm2_b,
                            rt->N, rt->dim);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: block %d norm2", i);
    rc = dn_gemm(o, rt->N, rt->mlp, rt->dim, rt->tmp, 0, rt->dim, 0, 0,
                 b->d_fc1_w, 0, rt->dim, 0, 0, 1, rt->h, 0, rt->mlp, 0, 0, 1,
                 b->d_fc1_b, NULL, 0, 1.0f, 1); /* GELU-erf */
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: block %d fc1", i);
    rc = dn_gemm(o, rt->N, rt->dim, rt->mlp, rt->h, 0, rt->mlp, 0, 0,
                 b->d_fc2_w, 0, rt->mlp, 0, 0, 1, cur, 0, rt->dim, 0, 0, 1,
                 b->d_fc2_b, other, 0, 1.0f, 0);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: block %d fc2", i);
    return HSCL_OK;
}

/* The depth blocks over the two streams: on return cur holds the last
 * block's output (the residuals write back into the input stream). */
static int dn_run_stack(struct hscl_ocl *o, const struct hscl_dn_stack *st,
                        const struct hscl_dn_rt *rt, cl_mem cur, cl_mem other)
{
    int i, rc;

    for (i = 0; i < st->depth; i++) {
        rc = dn_block(o, st, rt, i, cur, other);
        if (rc != HSCL_OK)
            return rc;
    }
    return HSCL_OK;
}

/* ------------------------------------------------------------------ */
/* The loader.                                                          */

/* SampleAttention blocks (sample=((i + 1) % 3 != 0) in all four
 * reference factories): regular global attention at i = 2 (and 5, 8,
 * 11 for the depth-12 stacks). */
static const unsigned char hscl_dn_sample12[12] = {1, 1, 0, 1, 1, 0,
                                                   1, 1, 0, 1, 1, 0};
static const unsigned char hscl_dn_sample4[4] = {1, 1, 0, 1};

/* Read one checkpoint tensor (pth_require validates the shape) and
 * upload it in the tensor storage precision. */
static int dn_up(struct hscl_denoise *d, const struct pth_file *pf,
                 const char *name, int ndim, const long *shape, cl_mem *out)
{
    const struct pth_tensor *t = pth_require(pf, name, ndim, shape);
    float *host = NULL;
    int rc;

    if (!t)
        return wrap_err(hscl_errcode() != HSCL_OK ? hscl_errcode()
                                                  : HSCL_E_NOTFOUND,
                        "hscl_dn: load <%s>", name);
    rc = pth_read_f32(pf, t, &host);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: read <%s>", name);
    rc = hscl_ocl_upload_f32(d->ocl, out, host, (size_t)pth_numel(t), name);
    free(host);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: upload <%s>", name);
    return HSCL_OK;
}

/* One block tensor pair: <prefix>.<i>.<sfx>.weight + .bias [n]. The
 * weight is [n, m] (the Linear [out, in] layout); m < 0 marks the 1-D
 * LayerNorm pair ([n] weight + [n] bias). */
static int dn_blk_wb(struct hscl_denoise *d, const struct pth_file *pf,
                     const char *prefix, int i, const char *sfx, int n, int m,
                     cl_mem *w, cl_mem *b)
{
    char name[192];
    int rc;

    snprintf(name, sizeof(name), "%s.%d.%s.weight", prefix, i, sfx);
    if (m < 0)
        rc = dn_up(d, pf, name, 1, (long[]){n}, w);
    else
        rc = dn_up(d, pf, name, 2, (long[]){n, m}, w);
    if (rc != HSCL_OK)
        return rc;
    snprintf(name, sizeof(name), "%s.%d.%s.bias", prefix, i, sfx);
    return dn_up(d, pf, name, 1, (long[]){n}, b);
}

/* The depth blocks of one stack: prefix names the checkpoint family
 * ("spat_encoder.blocks", "adapter.blocks_add", ...), sample[i] selects
 * the attention type and whether sampling_offsets exists. */
static int dn_load_stack(struct hscl_denoise *d, struct hscl_dn_stack *st,
                         const struct pth_file *pf, const char *prefix)
{
    const int dim = st->dim, ahd = st->ahd, mlp = st->mlp;
    int i, rc;

    for (i = 0; i < st->depth; i++) {
        struct hscl_dn_blk *b = &st->blk[i];

        rc = dn_blk_wb(d, pf, prefix, i, "norm1", dim, -1, &b->d_norm1_w,
                       &b->d_norm1_b);
        if (rc != HSCL_OK)
            return rc;
        rc = dn_blk_wb(d, pf, prefix, i, "norm2", dim, -1, &b->d_norm2_w,
                       &b->d_norm2_b);
        if (rc != HSCL_OK)
            return rc;
        rc = dn_blk_wb(d, pf, prefix, i, "attn.qkv", 3 * ahd, dim, &b->d_qkv_w,
                       &b->d_qkv_b);
        if (rc != HSCL_OK)
            return rc;
        rc = dn_blk_wb(d, pf, prefix, i, "attn.proj", dim, ahd, &b->d_proj_w,
                       &b->d_proj_b);
        if (rc != HSCL_OK)
            return rc;
        rc = dn_blk_wb(d, pf, prefix, i, "mlp.fc1", mlp, dim, &b->d_fc1_w,
                       &b->d_fc1_b);
        if (rc != HSCL_OK)
            return rc;
        rc = dn_blk_wb(d, pf, prefix, i, "mlp.fc2", dim, mlp, &b->d_fc2_w,
                       &b->d_fc2_b);
        if (rc != HSCL_OK)
            return rc;
        if (st->sample[i]) {
            rc = dn_blk_wb(d, pf, prefix, i, "attn.sampling_offsets",
                           HSCL_DN_SOFF, ahd, &b->d_soff_w, &b->d_soff_b);
            if (rc != HSCL_OK)
                return rc;
        }
        else
            b->d_soff_w = b->d_soff_b = NULL;
    }
    return HSCL_OK;
}

/* The normalised token centres ((x + 0.5) / G, (y + 0.5) / G, n =
 * y * G + x) of one SampleAttention grid, uploaded as [G * G, 2]. */
static int dn_ref_up(struct hscl_denoise *d, int G, cl_mem *out)
{
    const int N = G * G;
    float *ref = malloc((size_t)N * 2 * sizeof(float));
    int n, rc;

    if (!ref) {
        hscl_set_error(HSCL_E_MEM, "hscl_dn: out of memory (ref points)");
        return HSCL_E_MEM;
    }
    for (n = 0; n < N; n++) {
        ref[2 * n] = ((n % G) + 0.5f) / G;
        ref[2 * n + 1] = ((n / G) + 0.5f) / G;
    }
    rc = hscl_ocl_upload_f32(d->ocl, out, ref, (size_t)N * 2, "ref_points");
    free(ref);
    return rc;
}

int hscl_denoise_load(struct hscl_denoise **out, const struct pth_file *pf,
                      struct hscl_ocl *ocl)
{
    struct hscl_denoise *d;
    int rc = HSCL_OK;

    if (!out || !pf || !ocl) {
        hscl_set_error(HSCL_E_RANGE, "hscl_denoise_load: invalid arguments");
        return HSCL_E_RANGE;
    }
    d = calloc(1, sizeof(*d));
    if (!d) {
        hscl_set_error(HSCL_E_MEM, "hscl_denoise_load: out of memory");
        return HSCL_E_MEM;
    }
    d->ocl = ocl;

    /* The four stacks. Geometry from tests/ref/denoise (doc/denoise_
     * graph.md): spatial / spectral 12 x 768 (12 heads x 64, MLP 4x),
     * adapter 4 x 191 (12 x 15, MLP 764), adapter_spec 4 x 128
     * (12 x 10, MLP 512). */
    d->spat = (struct hscl_dn_stack){.dim = HSCL_DN_DIM,
                                     .ahd = HSCL_DN_DIM,
                                     .mlp = 4 * HSCL_DN_DIM,
                                     .depth = 12,
                                     .sample = hscl_dn_sample12};
    d->adap = (struct hscl_dn_stack){.dim = HSCL_DN_ADIM,
                                     .ahd = HSCL_DN_AHD,
                                     .mlp = 764,
                                     .depth = 4,
                                     .sample = hscl_dn_sample4};
    d->spec = (struct hscl_dn_stack){.dim = HSCL_DN_DIM,
                                     .ahd = HSCL_DN_DIM,
                                     .mlp = 4 * HSCL_DN_DIM,
                                     .depth = 12,
                                     .sample = hscl_dn_sample12};
    d->adsp = (struct hscl_dn_stack){.dim = HSCL_DN_SDIM,
                                     .ahd = HSCL_DN_SHD,
                                     .mlp = 512,
                                     .depth = 4,
                                     .sample = hscl_dn_sample4};
    {
        struct hscl_dn_stack *sts[4] = {&d->spat, &d->adap, &d->spec, &d->adsp};
        const char *prefixes[4] = {"spat_encoder.blocks", "adapter.blocks_add",
                                   "spec_encoder.blocks",
                                   "adapter_spec.blocks"};
        int s;

        for (s = 0; s < 4 && rc == HSCL_OK; s++) {
            sts[s]->blk =
                calloc((size_t)sts[s]->depth, sizeof(struct hscl_dn_blk));
            if (!sts[s]->blk) {
                hscl_set_error(HSCL_E_MEM,
                               "hscl_denoise_load: out of memory (blocks)");
                rc = HSCL_E_MEM;
                break;
            }
            rc = dn_load_stack(d, sts[s], pf, prefixes[s]);
            if (rc != HSCL_OK)
                rc = wrap_err(rc, "hscl_dn: stack <%s>", prefixes[s]);
        }
    }

    /* Spatial front end / back end. */
    if (rc == HSCL_OK) {
        rc = dn_up(d, pf, "spat_encoder.patch_embed.proj.weight", 4,
                   (long[]){HSCL_DN_DIM, HSCL_DN_BANDS, 2, 2}, &d->d_sp_pe_w);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "spat_encoder.patch_embed.proj.bias", 1,
                       (long[]){HSCL_DN_DIM}, &d->d_sp_pe_b);
        if (rc == HSCL_OK)
            rc =
                dn_up(d, pf, "spat_encoder.up1.weight", 4,
                      (long[]){HSCL_DN_DIM, HSCL_DN_DIM, 2, 2}, &d->d_sp_up1_w);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "spat_encoder.up1.bias", 1, (long[]){HSCL_DN_DIM},
                       &d->d_sp_up1_b);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "spat_encoder.pos_embed", 3,
                       (long[]){1, HSCL_DN_SPAT_N, HSCL_DN_DIM}, &d->d_sp_pos);
    }
    /* Adapter front end (the 768-side patch_embed / up1 / pos_embed of
     * the adapter module are dead: forward_addition never touches
     * them, doc/denoise_graph.md). */
    if (rc == HSCL_OK) {
        rc = dn_up(d, pf, "adapter.patch_embed_add.proj.weight", 4,
                   (long[]){HSCL_DN_ADIM, HSCL_DN_DIM, 1, 1}, &d->d_ad_pe_w);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "adapter.patch_embed_add.proj.bias", 1,
                       (long[]){HSCL_DN_ADIM}, &d->d_ad_pe_b);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "adapter.pos_embed_add", 3,
                       (long[]){1, HSCL_DN_ADAP_N, HSCL_DN_ADIM}, &d->d_ad_pos);
    }
    /* Spectral front end / head. */
    if (rc == HSCL_OK) {
        rc = dn_up(d, pf, "spec_encoder.spat_map.weight", 2,
                   (long[]){HSCL_DN_DIM, HSCL_DN_ADAP_N}, &d->d_se_spatmap_w);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "spec_encoder.spat_map.bias", 1,
                       (long[]){HSCL_DN_DIM}, &d->d_se_spatmap_b);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "spec_encoder.pos_embed", 3,
                       (long[]){1, HSCL_DN_SPEC_N, HSCL_DN_DIM}, &d->d_se_pos);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "spec_encoder.l1.weight", 2,
                       (long[]){HSCL_DN_SDIM, HSCL_DN_DIM}, &d->d_se_l1_w);
    }
    /* Fusion. */
    if (rc == HSCL_OK) {
        rc = dn_up(d, pf, "fc_spec.0.weight", 2,
                   (long[]){HSCL_DN_SDIM, HSCL_DN_SPEC_N}, &d->d_fc_w1);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "fc_spec.2.weight", 2,
                       (long[]){HSCL_DN_BANDS, HSCL_DN_SDIM}, &d->d_fc_w2);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "conv3_reconstruct.weight", 4,
                       (long[]){HSCL_DN_BANDS, 2 * HSCL_DN_BANDS, 3, 3},
                       &d->d_conv3_w);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "conv3_reconstruct.bias", 1,
                       (long[]){HSCL_DN_BANDS}, &d->d_conv3_b);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "conv_tail.weight", 4,
                       (long[]){HSCL_DN_BANDS, HSCL_DN_BANDS, 3, 3},
                       &d->d_convt_w);
        if (rc == HSCL_OK)
            rc = dn_up(d, pf, "conv_tail.bias", 1, (long[]){HSCL_DN_BANDS},
                       &d->d_convt_b);
    }

    /* The three SampleAttention reference grids. */
    if (rc == HSCL_OK)
        rc = dn_ref_up(d, 32, &d->d_ref32);
    if (rc == HSCL_OK)
        rc = dn_ref_up(d, 64, &d->d_ref64);
    if (rc == HSCL_OK)
        rc = dn_ref_up(d, HSCL_DN_SPEC_GRID, &d->d_ref10);

    /* Scratch, one 64x64 tile at a time (B = 1): the two residual
     * streams per stack, the per-block temporaries, the score buffers
     * and the conv / fusion buffers (sizes in denoise.h). */
    if (rc == HSCL_OK) {
        const long HW = (long)HSCL_DN_IMG * HSCL_DN_IMG;
        struct {
            cl_mem *m;
            long n;
            const char *what;
        } scratch[] = {
            {&d->s_xa, (long)HSCL_DN_SPAT_N * HSCL_DN_DIM, "s_xa"},
            {&d->s_xb, (long)HSCL_DN_SPAT_N * HSCL_DN_DIM, "s_xb"},
            {&d->s_tmp, (long)HSCL_DN_SPAT_N * HSCL_DN_DIM, "s_tmp"},
            {&d->s_qkv, (long)HSCL_DN_SPAT_N * 3 * HSCL_DN_DIM, "s_qkv"},
            {&d->s_att, (long)HSCL_DN_SPAT_N * HSCL_DN_DIM, "s_att"},
            {&d->s_h, (long)HSCL_DN_SPAT_N * 4 * HSCL_DN_DIM, "s_h"},
            {&d->s_scores,
             (long)HSCL_DN_HEADS * HSCL_DN_SPAT_N * HSCL_DN_SPAT_N, "s_scores"},
            {&d->s_soff, (long)HSCL_DN_SPAT_N * HSCL_DN_SOFF, "s_soff"},
            {&d->s_img32, (long)HSCL_DN_DIM * HSCL_DN_SPAT_N, "s_img32"},
            {&d->s_f, (long)HSCL_DN_DIM * HW, "s_f"},
            {&d->a_xa, (long)HSCL_DN_ADAP_N * HSCL_DN_ADIM, "a_xa"},
            {&d->a_xb, (long)HSCL_DN_ADAP_N * HSCL_DN_ADIM, "a_xb"},
            {&d->a_tmp, (long)HSCL_DN_ADAP_N * HSCL_DN_ADIM, "a_tmp"},
            {&d->a_qkv, (long)HSCL_DN_ADAP_N * 3 * HSCL_DN_AHD, "a_qkv"},
            {&d->a_att, (long)HSCL_DN_ADAP_N * HSCL_DN_AHD, "a_att"},
            {&d->a_h, (long)HSCL_DN_ADAP_N * 764, "a_h"},
            {&d->a_soff, (long)HSCL_DN_ADAP_N * HSCL_DN_SOFF, "a_soff"},
            {&d->a_tok, (long)HSCL_DN_ADAP_N * HSCL_DN_DIM, "a_tok"},
            {&d->a_img, (long)HSCL_DN_ADIM * HW, "a_img"},
            {&d->a_scores_seq, (long)HSCL_DN_ADAP_N * HSCL_DN_ADAP_N,
             "a_scores_seq"},
            {&d->p_xa, (long)HSCL_DN_SPEC_N * HSCL_DN_DIM, "p_xa"},
            {&d->p_xb, (long)HSCL_DN_SPEC_N * HSCL_DN_DIM, "p_xb"},
            {&d->p_tmp, (long)HSCL_DN_SPEC_N * HSCL_DN_DIM, "p_tmp"},
            {&d->p_qkv, (long)HSCL_DN_SPEC_N * 3 * HSCL_DN_DIM, "p_qkv"},
            {&d->p_att, (long)HSCL_DN_SPEC_N * HSCL_DN_DIM, "p_att"},
            {&d->p_h, (long)HSCL_DN_SPEC_N * 4 * HSCL_DN_DIM, "p_h"},
            {&d->p_soff, (long)HSCL_DN_SPEC_N * HSCL_DN_SOFF, "p_soff"},
            {&d->p_tok, (long)HSCL_DN_ADAP_N * HSCL_DN_BANDS, "p_tok"},
            {&d->p_pool, (long)HSCL_DN_ADAP_N * HSCL_DN_SPEC_N, "p_pool"},
            {&d->p_map, (long)HSCL_DN_SPEC_N * HSCL_DN_ADAP_N, "p_map"},
            {&d->p_scores,
             (long)HSCL_DN_HEADS * HSCL_DN_SPEC_N * HSCL_DN_SPEC_N, "p_scores"},
            {&d->q_xa, (long)HSCL_DN_SPEC_N * HSCL_DN_SDIM, "q_xa"},
            {&d->q_xb, (long)HSCL_DN_SPEC_N * HSCL_DN_SDIM, "q_xb"},
            {&d->q_tmp, (long)HSCL_DN_SPEC_N * HSCL_DN_SDIM, "q_tmp"},
            {&d->q_qkv, (long)HSCL_DN_SPEC_N * 3 * HSCL_DN_SHD, "q_qkv"},
            {&d->q_att, (long)HSCL_DN_SPEC_N * HSCL_DN_SHD, "q_att"},
            {&d->q_h, (long)HSCL_DN_SPEC_N * 4 * HSCL_DN_SDIM, "q_h"},
            {&d->q_soff, (long)HSCL_DN_SPEC_N * HSCL_DN_SOFF, "q_soff"},
            {&d->q_scores,
             (long)HSCL_DN_HEADS * HSCL_DN_SPEC_N * HSCL_DN_SPEC_N, "q_scores"},
            {&d->f_cat, 2 * (long)HSCL_DN_BANDS * HW, "f_cat"},
            {&d->f_c3, (long)HSCL_DN_BANDS * HW, "f_c3"},
            {&d->f_out, (long)HSCL_DN_BANDS * HW, "f_out"},
            {&d->f_w1, HSCL_DN_SDIM, "f_w1"},
            {&d->f_w2, HSCL_DN_BANDS, "f_w2"},
        };
        size_t i;

        for (i = 0; i < sizeof(scratch) / sizeof(scratch[0]); i++) {
            rc = hscl_ocl_alloc_f32(ocl, scratch[i].m, (size_t)scratch[i].n,
                                    scratch[i].what);
            if (rc != HSCL_OK) {
                rc = wrap_err(rc, "hscl_dn: scratch <%s>", scratch[i].what);
                break;
            }
        }
    }

    if (rc != HSCL_OK) {
        hscl_denoise_free(d);
        *out = NULL;
        return rc;
    }
    *out = d;
    return HSCL_OK;
}

void hscl_denoise_free(struct hscl_denoise *d)
{
    struct hscl_dn_blk *blks[4];
    struct hscl_dn_stack *sts[4];
    int s, i;

    if (!d)
        return;
    sts[0] = &d->spat;
    sts[1] = &d->adap;
    sts[2] = &d->spec;
    sts[3] = &d->adsp;
    for (s = 0; s < 4; s++) {
        blks[s] = sts[s]->blk;

        if (blks[s]) {
            for (i = 0; i < sts[s]->depth; i++) {
                hscl_ocl_release(&blks[s][i].d_norm1_w);
                hscl_ocl_release(&blks[s][i].d_norm1_b);
                hscl_ocl_release(&blks[s][i].d_qkv_w);
                hscl_ocl_release(&blks[s][i].d_qkv_b);
                hscl_ocl_release(&blks[s][i].d_soff_w);
                hscl_ocl_release(&blks[s][i].d_soff_b);
                hscl_ocl_release(&blks[s][i].d_proj_w);
                hscl_ocl_release(&blks[s][i].d_proj_b);
                hscl_ocl_release(&blks[s][i].d_norm2_w);
                hscl_ocl_release(&blks[s][i].d_norm2_b);
                hscl_ocl_release(&blks[s][i].d_fc1_w);
                hscl_ocl_release(&blks[s][i].d_fc1_b);
                hscl_ocl_release(&blks[s][i].d_fc2_w);
                hscl_ocl_release(&blks[s][i].d_fc2_b);
            }
            free(blks[s]);
            sts[s]->blk = NULL;
        }
    }
    hscl_ocl_release(&d->d_sp_pos);
    hscl_ocl_release(&d->d_sp_pe_w);
    hscl_ocl_release(&d->d_sp_pe_b);
    hscl_ocl_release(&d->d_sp_up1_w);
    hscl_ocl_release(&d->d_sp_up1_b);
    hscl_ocl_release(&d->d_ad_pos);
    hscl_ocl_release(&d->d_ad_pe_w);
    hscl_ocl_release(&d->d_ad_pe_b);
    hscl_ocl_release(&d->d_se_spatmap_w);
    hscl_ocl_release(&d->d_se_spatmap_b);
    hscl_ocl_release(&d->d_se_pos);
    hscl_ocl_release(&d->d_se_l1_w);
    hscl_ocl_release(&d->d_fc_w1);
    hscl_ocl_release(&d->d_fc_w2);
    hscl_ocl_release(&d->d_conv3_w);
    hscl_ocl_release(&d->d_conv3_b);
    hscl_ocl_release(&d->d_convt_w);
    hscl_ocl_release(&d->d_convt_b);
    hscl_ocl_release(&d->d_ref32);
    hscl_ocl_release(&d->d_ref64);
    hscl_ocl_release(&d->d_ref10);
    hscl_ocl_release(&d->s_xa);
    hscl_ocl_release(&d->s_xb);
    hscl_ocl_release(&d->s_tmp);
    hscl_ocl_release(&d->s_qkv);
    hscl_ocl_release(&d->s_att);
    hscl_ocl_release(&d->s_h);
    hscl_ocl_release(&d->s_scores);
    hscl_ocl_release(&d->s_soff);
    hscl_ocl_release(&d->s_img32);
    hscl_ocl_release(&d->s_f);
    hscl_ocl_release(&d->a_xa);
    hscl_ocl_release(&d->a_xb);
    hscl_ocl_release(&d->a_tmp);
    hscl_ocl_release(&d->a_qkv);
    hscl_ocl_release(&d->a_att);
    hscl_ocl_release(&d->a_h);
    hscl_ocl_release(&d->a_soff);
    hscl_ocl_release(&d->a_tok);
    hscl_ocl_release(&d->a_img);
    hscl_ocl_release(&d->a_scores_seq);
    hscl_ocl_release(&d->p_xa);
    hscl_ocl_release(&d->p_xb);
    hscl_ocl_release(&d->p_tmp);
    hscl_ocl_release(&d->p_qkv);
    hscl_ocl_release(&d->p_att);
    hscl_ocl_release(&d->p_h);
    hscl_ocl_release(&d->p_soff);
    hscl_ocl_release(&d->p_tok);
    hscl_ocl_release(&d->p_pool);
    hscl_ocl_release(&d->p_map);
    hscl_ocl_release(&d->p_scores);
    hscl_ocl_release(&d->q_xa);
    hscl_ocl_release(&d->q_xb);
    hscl_ocl_release(&d->q_tmp);
    hscl_ocl_release(&d->q_qkv);
    hscl_ocl_release(&d->q_att);
    hscl_ocl_release(&d->q_h);
    hscl_ocl_release(&d->q_soff);
    hscl_ocl_release(&d->q_scores);
    hscl_ocl_release(&d->f_cat);
    hscl_ocl_release(&d->f_c3);
    hscl_ocl_release(&d->f_out);
    hscl_ocl_release(&d->f_w1);
    hscl_ocl_release(&d->f_w2);
    free(d);
}

void hscl_dn_pipe_opts_default(hscl_dn_pipe_opts_t *opts)
{
    if (!opts)
        return;
    opts->tile = 0; /* -> HSCL_DN_IMG */
    opts->overlap = 0;
    opts->scale = HSCL_SCALE_MINMAX;
    opts->tgt_wl = NULL;
    opts->n_tgt = 0;
    opts->tgt_fwhm = NULL;
    opts->approximate = 0;
}

/* ------------------------------------------------------------------ */
/* One tile through the graph.                                          */

int hscl_denoise_run(struct hscl_denoise *d, const float *input, float *out,
                     float *img_out, float *sf_out, float *saf_out,
                     float *w_out, float *ss_out)
{
    struct hscl_ocl *o = d ? d->ocl : NULL;
    const long HW = (long)HSCL_DN_IMG * HSCL_DN_IMG; /* 4096 */
    const long NHW = (long)HSCL_DN_BANDS * HW;       /* x0 / img / out */
    int rc;

    if (!d || !input || !out) {
        hscl_set_error(HSCL_E_RANGE, "hscl_denoise_run: invalid arguments");
        return HSCL_E_RANGE;
    }

    /* The graph input is the x0 half of f_cat: everything downstream
     * that needs the original tile (the spectral flatten, the fusion
     * concat) reads it from there. */
    rc = hscl_ocl_write_f32(o, d->f_cat, input, (size_t)NHW, "graph input");
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: input");

    /* -- spatial encoder ------------------------------------------- */
    /* patch embed: [191, 64, 64] -> [768, 32, 32] (channel-major token
     * view), then + pos_embed in the token-major stream. */
    rc = dn_conv2x2s2(o, d->s_img32, d->f_cat, d->d_sp_pe_w, d->d_sp_pe_b,
                      HSCL_DN_BANDS, HSCL_DN_DIM, HSCL_DN_IMG, HSCL_DN_IMG);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_img_to_tok(o, d->s_xa, d->s_img32, HSCL_DN_SPAT_N, HSCL_DN_DIM,
                       HSCL_DN_DIM);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_eltadd(o, d->s_xa, d->s_xa, d->d_sp_pos,
                   (long)HSCL_DN_SPAT_N * HSCL_DN_DIM);
    if (rc != HSCL_OK)
        return rc;
    {
        const struct hscl_dn_rt rt = {
            .N = HSCL_DN_SPAT_N,
            .dim = HSCL_DN_DIM,
            .ahd = HSCL_DN_DIM,
            .heads = HSCL_DN_HEADS,
            .hd = HSCL_DN_DIM / HSCL_DN_HEADS,
            .mlp = 4 * HSCL_DN_DIM,
            .scale = HSCL_DN_SCALE_64,
            .Hp = 32,
            .Wp = 32,
            .scores = d->s_scores,
            .soff = d->s_soff,
            .ref = d->d_ref32,
            .tmp = d->s_tmp,
            .qkv = d->s_qkv,
            .att = d->s_att,
            .h = d->s_h,
        };

        rc = dn_run_stack(o, &d->spat, &rt, d->s_xa, d->s_xb);
    }
    if (rc != HSCL_OK)
        return rc;
    /* up1: [768, 32, 32] -> [768, 64, 64] (the adapter's input f). */
    rc = dn_tok_to_img(o, d->s_img32, d->s_xa, HSCL_DN_SPAT_N, HSCL_DN_DIM,
                       HSCL_DN_DIM);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_convt2x2(o, d->s_f, d->s_img32, d->d_sp_up1_w, d->d_sp_up1_b,
                     HSCL_DN_DIM, HSCL_DN_DIM, 32, 32);
    if (rc != HSCL_OK)
        return rc;

    /* -- adapter ---------------------------------------------------- */
    /* patch_embed_add (Conv2d 768 -> 191, k1 s1) is a Linear on the
     * token-major f, then + pos_embed_add. */
    rc = dn_img_to_tok(o, d->a_tok, d->s_f, HSCL_DN_ADAP_N, HSCL_DN_DIM,
                       HSCL_DN_DIM);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_gemm(o, HSCL_DN_ADAP_N, HSCL_DN_ADIM, HSCL_DN_DIM, d->a_tok, 0,
                 HSCL_DN_DIM, 0, 0, d->d_ad_pe_w, 0, HSCL_DN_DIM, 0, 0, 1,
                 d->a_xa, 0, HSCL_DN_ADIM, 0, 0, 1, d->d_ad_pe_b, NULL, 0, 1.0f,
                 0);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: adapter patch_embed_add");
    rc = dn_eltadd(o, d->a_xa, d->a_xa, d->d_ad_pos,
                   (long)HSCL_DN_ADAP_N * HSCL_DN_ADIM);
    if (rc != HSCL_OK)
        return rc;
    {
        const struct hscl_dn_rt rt = {
            .N = HSCL_DN_ADAP_N,
            .dim = HSCL_DN_ADIM,
            .ahd = HSCL_DN_AHD,
            .heads = HSCL_DN_HEADS,
            .hd = HSCL_DN_AHD_PER_HEAD,
            .mlp = 764,
            .scale = HSCL_DN_SCALE_15,
            .Hp = HSCL_DN_IMG,
            .Wp = HSCL_DN_IMG,
            .seq = 1, /* [12, 4096, 4096] scores: 768 MB, run heads in
                       * sequence through a_scores_seq */
            .scores = d->a_scores_seq,
            .soff = d->a_soff,
            .ref = d->d_ref64,
            .tmp = d->a_tmp,
            .qkv = d->a_qkv,
            .att = d->a_att,
            .h = d->a_h,
        };

        rc = dn_run_stack(o, &d->adap, &rt, d->a_xa, d->a_xb);
    }
    if (rc != HSCL_OK)
        return rc;
    /* The block-3 output is img: [191, 64, 64]. */
    rc = dn_tok_to_img(o, d->a_img, d->a_xa, HSCL_DN_ADAP_N, HSCL_DN_ADIM,
                       HSCL_DN_ADIM);
    if (rc != HSCL_OK)
        return rc;
    if (img_out) {
        rc = hscl_ocl_read_f32(o, d->a_img, img_out, (size_t)NHW, "img");
        if (rc != HSCL_OK)
            return wrap_err(rc, "hscl_dn: img dump");
    }

    /* -- spectral encoder ------------------------------------------- */
    /* flatten [191, 64, 64] -> [4096, 191], band pool 191 -> 100,
     * transpose -> [100, 4096], spat_map Linear(4096 -> 768) +
     * pos_embed. */
    rc = dn_img_to_tok(o, d->p_tok, d->f_cat, HSCL_DN_ADAP_N, HSCL_DN_BANDS,
                       HSCL_DN_BANDS);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_pool1d(o, d->p_pool, d->p_tok, HSCL_DN_ADAP_N, HSCL_DN_BANDS,
                   HSCL_DN_SPEC_N);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_tok_to_img(o, d->p_map, d->p_pool, HSCL_DN_ADAP_N, HSCL_DN_SPEC_N,
                       HSCL_DN_SPEC_N);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_gemm(o, HSCL_DN_SPEC_N, HSCL_DN_DIM, HSCL_DN_ADAP_N, d->p_map, 0,
                 HSCL_DN_ADAP_N, 0, 0, d->d_se_spatmap_w, 0, HSCL_DN_ADAP_N, 0,
                 0, 1, d->p_xa, 0, HSCL_DN_DIM, 0, 0, 1, d->d_se_spatmap_b,
                 NULL, 0, 1.0f, 0);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: spat_map");
    rc = dn_eltadd(o, d->p_xa, d->p_xa, d->d_se_pos,
                   (long)HSCL_DN_SPEC_N * HSCL_DN_DIM);
    if (rc != HSCL_OK)
        return rc;
    {
        const struct hscl_dn_rt rt = {
            .N = HSCL_DN_SPEC_N,
            .dim = HSCL_DN_DIM,
            .ahd = HSCL_DN_DIM,
            .heads = HSCL_DN_HEADS,
            .hd = HSCL_DN_DIM / HSCL_DN_HEADS,
            .mlp = 4 * HSCL_DN_DIM,
            .scale = HSCL_DN_SCALE_64,
            .Hp = HSCL_DN_SPEC_GRID,
            .Wp = HSCL_DN_SPEC_GRID,
            .scores = d->p_scores,
            .soff = d->p_soff,
            .ref = d->d_ref10,
            .tmp = d->p_tmp,
            .qkv = d->p_qkv,
            .att = d->p_att,
            .h = d->p_h,
        };

        rc = dn_run_stack(o, &d->spec, &rt, d->p_xa, d->p_xb);
    }
    if (rc != HSCL_OK)
        return rc;
    /* l1: 768 -> 128, no bias; the output sf is the ad_spec stream. */
    rc = dn_gemm(o, HSCL_DN_SPEC_N, HSCL_DN_SDIM, HSCL_DN_DIM, d->p_xa, 0,
                 HSCL_DN_DIM, 0, 0, d->d_se_l1_w, 0, HSCL_DN_DIM, 0, 0, 1,
                 d->q_xa, 0, HSCL_DN_SDIM, 0, 0, 1, NULL, NULL, 0, 1.0f, 0);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: l1");
    if (sf_out) {
        rc = hscl_ocl_read_f32(o, d->q_xa, sf_out,
                               (size_t)HSCL_DN_SPEC_N * HSCL_DN_SDIM, "sf");
        if (rc != HSCL_OK)
            return wrap_err(rc, "hscl_dn: sf dump");
    }

    /* -- adapter_spec ------------------------------------------------ */
    {
        const struct hscl_dn_rt rt = {
            .N = HSCL_DN_SPEC_N,
            .dim = HSCL_DN_SDIM,
            .ahd = HSCL_DN_SHD,
            .heads = HSCL_DN_HEADS,
            .hd = HSCL_DN_SHD_PER_HEAD,
            .mlp = 512,
            .scale = HSCL_DN_SCALE_10,
            .Hp = HSCL_DN_SPEC_GRID,
            .Wp = HSCL_DN_SPEC_GRID,
            .scores = d->q_scores,
            .soff = d->q_soff,
            .ref = d->d_ref10,
            .tmp = d->q_tmp,
            .qkv = d->q_qkv,
            .att = d->q_att,
            .h = d->q_h,
        };

        rc = dn_run_stack(o, &d->adsp, &rt, d->q_xa, d->q_xb);
    }
    if (rc != HSCL_OK)
        return rc;
    if (saf_out) {
        rc = hscl_ocl_read_f32(o, d->q_xa, saf_out,
                               (size_t)HSCL_DN_SPEC_N * HSCL_DN_SDIM, "saf");
        if (rc != HSCL_OK)
            return wrap_err(rc, "hscl_dn: saf dump");
    }

    /* -- fusion ------------------------------------------------------ */
    /* pool over the 128 channels ([100, 128] -> [100], f_w2 scratch),
     * fc_spec 100 -> 128 (ReLU) -> 191, sigmoid. */
    rc = dn_pool1d(o, d->f_w2, d->q_xa, HSCL_DN_SPEC_N, HSCL_DN_SDIM, 1);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_gemm(o, 1, HSCL_DN_SDIM, HSCL_DN_SPEC_N, d->f_w2, 0, HSCL_DN_SPEC_N,
                 0, 0, d->d_fc_w1, 0, HSCL_DN_SPEC_N, 0, 0, 1, d->f_w1, 0,
                 HSCL_DN_SDIM, 0, 0, 1, NULL, NULL, 0, 1.0f, 2);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: fc_spec.0");
    rc = dn_gemm(o, 1, HSCL_DN_BANDS, HSCL_DN_SDIM, d->f_w1, 0, HSCL_DN_SDIM, 0,
                 0, d->d_fc_w2, 0, HSCL_DN_SDIM, 0, 0, 1, d->f_w2, 0,
                 HSCL_DN_BANDS, 0, 0, 1, NULL, NULL, 0, 1.0f, 0);
    if (rc != HSCL_OK)
        return wrap_err(rc, "hscl_dn: fc_spec.2");
    rc = dn_sigmoid(o, d->f_w2, HSCL_DN_BANDS);
    if (rc != HSCL_OK)
        return rc;
    if (w_out) {
        rc = hscl_ocl_read_f32(o, d->f_w2, w_out, HSCL_DN_BANDS, "w");
        if (rc != HSCL_OK)
            return wrap_err(rc, "hscl_dn: w dump");
    }
    /* ss = (1 + w) * img into the second half of f_cat. */
    rc = dn_ss_scale(o, d->f_cat, d->a_img, d->f_w2, NHW,
                     HSCL_DN_IMG * HSCL_DN_IMG, NHW);
    if (rc != HSCL_OK)
        return rc;
    if (ss_out) {
        rc = dn_read_at(o, d->f_cat, NHW, ss_out, (size_t)NHW);
        if (rc != HSCL_OK)
            return wrap_err(rc, "hscl_dn: ss dump");
    }
    /* conv3_reconstruct reads the [382, 64, 64] concat straight out of
     * f_cat, then conv_tail. */
    rc = dn_conv3x3(o, d->f_c3, d->f_cat, d->d_conv3_w, d->d_conv3_b,
                    2 * HSCL_DN_BANDS, HSCL_DN_BANDS, HSCL_DN_IMG, HSCL_DN_IMG);
    if (rc != HSCL_OK)
        return rc;
    rc = dn_conv3x3(o, d->f_out, d->f_c3, d->d_convt_w, d->d_convt_b,
                    HSCL_DN_BANDS, HSCL_DN_BANDS, HSCL_DN_IMG, HSCL_DN_IMG);
    if (rc != HSCL_OK)
        return rc;
    return hscl_ocl_read_f32(o, d->f_out, out, (size_t)NHW, "out");
}

/* ------------------------------------------------------------------ */
/* The full-cube pipeline.                                              */

/* ------------------------------------------------------------------ */
/* Progress: the user callback (fraction 0..1) plus the MetaMonitor
 * slot (hscl-denoise-<pid>), the reporting pattern of features.c. */

static void dn_mm_slot(int mm, double percent, const char *detail,
                       const char *state)
{
    char stem[64];

    if (!mm)
        return;
    snprintf(stem, sizeof(stem), "hscl-denoise-%d", (int)getpid());
    hscl_mm_slot(stem, "hscl denoise", percent, detail, state, mm);
}

static void dn_report(const struct hscl_sink *sink, double percent,
                      const char *detail, const char *state)
{
    if (sink && sink->fn)
        sink->fn(sink->user, percent / 100.0, detail);
    dn_mm_slot(sink ? sink->mm : 0, percent, detail, state);
}

/* The error channel message as a slot detail: JSON-unsafe characters
 * become spaces (the slot must never carry a broken document). */
static void dn_slot_fail(const struct hscl_sink *sink, double percent)
{
    char buf[256];
    char *p;

    snprintf(buf, sizeof(buf), "%s", hscl_errmsg());
    for (p = buf; *p; p++)
        if (*p == '"' || *p == '\\' || *p == '\n')
            *p = ' ';
    dn_report(sink, percent, buf, "failed");
}

int hscl_denoise_cube(struct hscl_denoise *d, const hscl_cube_t *cube,
                      hscl_dn_pipe_opts_t *opts, const struct hscl_sink *sink,
                      hscl_cube_t **out)
{
    hscl_dn_pipe_opts_t def;
    hscl_tiles_t *tiles = NULL;
    hscl_cube_t *oc = NULL;
    hscl_cube_t work;
    float *canvas = NULL, *inp = NULL, *tmo = NULL, *nd = NULL;
    double vmin = 0.0, vmax = 0.0, pct = 0.0;
    int rc = HSCL_OK, i, x, y, z;

    if (!d || !cube || !cube->data || !out) {
        hscl_set_error(HSCL_E_RANGE, "hscl_denoise_cube: invalid arguments");
        return HSCL_E_RANGE;
    }
    if (cube->bands != HSCL_DN_BANDS) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_denoise_cube: the graph takes %d bands, the "
                       "cube has %d (resample first, e.g. --bands hydice)",
                       HSCL_DN_BANDS, cube->bands);
        return HSCL_E_RANGE;
    }
    if (!opts) {
        hscl_dn_pipe_opts_default(&def);
        opts = &def;
    }
    if (opts->tile != 0 && opts->tile != HSCL_DN_IMG) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_denoise_cube: the graph is fixed at %dx%d "
                       "tiles (tile=%d given)",
                       HSCL_DN_IMG, HSCL_DN_IMG, opts->tile);
        return HSCL_E_RANGE;
    }
    if (opts->overlap < 0 || opts->overlap >= HSCL_DN_IMG) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_denoise_cube: overlap=%d out of range [0, %d)",
                       opts->overlap, HSCL_DN_IMG);
        return HSCL_E_RANGE;
    }
    if (opts->tgt_wl && opts->n_tgt <= 0) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_denoise_cube: tgt_wl given but n_tgt=%d",
                       opts->n_tgt);
        return HSCL_E_RANGE;
    }
    opts->approximate = 0;

    /* Work on a copy: the caller's cube is never modified. */
    memcpy(&work, cube, sizeof(work));
    work.data = malloc((size_t)cube->width * cube->height * cube->bands *
                       sizeof(float));
    if (!work.data) {
        hscl_set_error(HSCL_E_MEM, "hscl_denoise_cube: out of memory (work "
                                   "copy)");
        return HSCL_E_MEM;
    }
    memcpy(work.data, cube->data,
           (size_t)cube->width * cube->height * cube->bands * sizeof(float));

    if (opts->scale == HSCL_SCALE_MINMAX) {
        rc = hscl_prep_scale(&work, HSCL_SCALE_MINMAX, &vmin, &vmax);
        if (rc != HSCL_OK)
            goto done;
    }
    rc = hscl_prep_tile(&work, HSCL_DN_IMG, opts->overlap, &tiles);
    if (rc != HSCL_OK)
        goto done;

    canvas =
        calloc((size_t)work.width * work.height * work.bands, sizeof(float));
    inp = malloc((size_t)HSCL_DN_BANDS * HSCL_DN_IMG * HSCL_DN_IMG *
                 sizeof(float));
    tmo = malloc((size_t)HSCL_DN_BANDS * HSCL_DN_IMG * HSCL_DN_IMG *
                 sizeof(float));
    if (!canvas || !inp || !tmo) {
        rc = HSCL_E_MEM;
        hscl_set_error(rc, "hscl_denoise_cube: out of memory (canvas)");
        goto done;
    }

    /* One graph run per tile: [64, 64, 191] z-last -> NCHW (NaN
     * zero-filled; the graph's receptive field is wider than one
     * pixel), run, output NCHW -> z-last back into the tile buffer so
     * hscl_prep_assemble() blends it with the tile weights. */
    for (i = 0; i < tiles->n; i++) {
        hscl_tile_t *t = &tiles->t[i];

        for (y = 0; y < HSCL_DN_IMG; y++)
            for (x = 0; x < HSCL_DN_IMG; x++)
                for (z = 0; z < HSCL_DN_BANDS; z++) {
                    const float v =
                        t->data[(y * HSCL_DN_IMG + x) * HSCL_DN_BANDS + z];

                    inp[(z * HSCL_DN_IMG + y) * HSCL_DN_IMG + x] =
                        isnan(v) ? 0.0f : v;
                }
        rc = hscl_denoise_run(d, inp, tmo, NULL, NULL, NULL, NULL, NULL);
        if (rc != HSCL_OK) {
            rc = wrap_err(rc, "hscl_dn: tile %d/%d", i + 1, tiles->n);
            goto done;
        }
        for (y = 0; y < HSCL_DN_IMG; y++)
            for (x = 0; x < HSCL_DN_IMG; x++)
                for (z = 0; z < HSCL_DN_BANDS; z++)
                    t->data[(y * HSCL_DN_IMG + x) * HSCL_DN_BANDS + z] =
                        tmo[(z * HSCL_DN_IMG + y) * HSCL_DN_IMG + x];

        /* Progress: the user callback every tile, the (file-writing)
         * MetaMonitor slot throttled. */
        pct = 100.0 * (double)(i + 1) / (double)tiles->n;
        if (sink && sink->fn)
            sink->fn(sink->user, pct / 100.0, "denoising tiles");
        if (sink && sink->mm && ((i + 1) % 16 == 0 || i + 1 == tiles->n))
            dn_mm_slot(1, pct, "denoising tiles", "running");
    }

    rc = hscl_prep_assemble(tiles, canvas);
    if (rc != HSCL_OK)
        goto done;

    /* Min-max undo, then the nodata re-mask: the graph saw the nodata
     * pixels zero-filled, its output there is meaningless. */
    if (opts->scale == HSCL_SCALE_MINMAX) {
        const size_t n = (size_t)work.width * work.height * work.bands;
        size_t j;

        for (j = 0; j < n; j++)
            canvas[j] = canvas[j] * (float)(vmax - vmin) + (float)vmin;
    }
    for (y = 0; y < work.height; y++)
        for (x = 0; x < work.width; x++)
            if (isnan(cube->data[(y * work.width + x) * work.bands]))
                for (z = 0; z < work.bands; z++)
                    canvas[(y * work.width + x) * work.bands + z] = NAN;

    /* The output cube: fresh data, georeferencing copied from the
     * input, band metadata deep-copied (built with local pointers so a
     * failure never leaves oc sharing the input's arrays). */
    oc = calloc(1, sizeof(*oc));
    if (!oc) {
        rc = HSCL_E_MEM;
        hscl_set_error(rc, "hscl_denoise_cube: out of memory (output cube)");
        goto done;
    }
    memcpy(oc, cube, sizeof(*oc));
    oc->owned = 1; /* every array below is a fresh allocation */
    oc->wavelength_nm = NULL;
    oc->fwhm_nm = NULL;
    if (cube->wavelength_nm) {
        oc->wavelength_nm = malloc((size_t)cube->bands * sizeof(float));
        if (!oc->wavelength_nm) {
            rc = HSCL_E_MEM;
            hscl_set_error(rc, "hscl_denoise_cube: out of memory (wl copy)");
            goto done;
        }
        memcpy(oc->wavelength_nm, cube->wavelength_nm,
               (size_t)cube->bands * sizeof(float));
    }
    if (cube->fwhm_nm) {
        oc->fwhm_nm = malloc((size_t)cube->bands * sizeof(float));
        if (!oc->fwhm_nm) {
            rc = HSCL_E_MEM;
            hscl_set_error(rc, "hscl_denoise_cube: out of memory (fwhm copy)");
            goto done;
        }
        memcpy(oc->fwhm_nm, cube->fwhm_nm, (size_t)cube->bands * sizeof(float));
    }
    oc->data = canvas;
    canvas = NULL; /* ownership moved to the output cube */

    /* Optional inverse band resampling (--to-native): the 191-band
     * output is a resampling of the native grid, so the inverse is
     * approximate (flagged in opts->approximate). Source SRF: the
     * cube's own band metadata (after --bands hydice: the HYDICE
     * centres at the nominal 10 nm); a cube without wavelengths falls
     * back to the HYDICE grid the model was trained on. */
    if (opts->tgt_wl && opts->n_tgt > 0) {
        const float *src_wl = oc->wavelength_nm;
        const float *src_fw = oc->fwhm_nm;
        float fw10[HSCL_DN_BANDS];
        float *W, *nwl, *nfw;

        if (!src_wl) {
            src_wl = hscl_hydice_wavelength_nm;
            for (i = 0; i < HSCL_DN_BANDS; i++)
                fw10[i] = 10.0f;
            src_fw = fw10;
        }
        W = malloc((size_t)opts->n_tgt * HSCL_DN_BANDS * sizeof(float));
        nwl = malloc((size_t)opts->n_tgt * sizeof(float));
        nfw = malloc((size_t)opts->n_tgt * sizeof(float));
        nd = malloc((size_t)oc->width * oc->height * opts->n_tgt *
                    sizeof(float));
        if (!W || !nwl || !nfw || !nd) {
            rc = HSCL_E_MEM;
            hscl_set_error(rc, "hscl_denoise_cube: out of memory (resample)");
            free(W);
            free(nwl);
            free(nfw);
            goto done; /* done frees nd */
        }
        rc = hscl_spec_resample(src_wl, src_fw, HSCL_DN_BANDS, opts->tgt_wl,
                                opts->tgt_fwhm, opts->n_tgt, W);
        if (rc == HSCL_OK)
            rc = hscl_spec_apply(W, HSCL_DN_BANDS, opts->n_tgt, oc->data,
                                 oc->width, oc->height, nd);
        free(W);
        if (rc != HSCL_OK) {
            free(nwl);
            free(nfw);
            goto done;
        }
        memcpy(nwl, opts->tgt_wl, (size_t)opts->n_tgt * sizeof(float));
        for (i = 0; i < opts->n_tgt; i++)
            nfw[i] = opts->tgt_fwhm ? opts->tgt_fwhm[i] : 10.0f;
        free(oc->wavelength_nm);
        free(oc->fwhm_nm);
        oc->wavelength_nm = nwl;
        oc->fwhm_nm = nfw;
        free(oc->data);
        oc->data = nd;
        nd = NULL;
        oc->bands = opts->n_tgt;
        opts->approximate = 1;
    }

    *out = oc;
    oc = NULL;

done:
    free(work.data);
    hscl_prep_tiles_free(tiles);
    free(canvas);
    free(inp);
    free(tmo);
    free(nd);
    if (oc)
        hscl_cube_free(oc);
    if (rc == HSCL_OK)
        dn_report(sink, 100.0, "ok", "done");
    else
        dn_slot_fail(sink, pct);
    return rc;
}