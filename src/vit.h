/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The transformer block stack shared by the two
 *               pretraining encoders (src/spat.c, src/spec.c): both
 *               checkpoints carry the identical 12 blocks (doc/
 *               checkpoints.md), same names blocks.i.*, same shapes,
 *               LayerNorm eps 1e-6, global MHSA 12 heads x 64 with
 *               scale 64^-0.5, GELU-erf MLP, plain residuals
 *               (init_values=None, no gamma). Only the front end
 *               differs (patch embed vs spat_map) and the token count
 *               per tile (64 vs 100). Internal to the library; not
 *               part of the public hscl.h API (P9).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_VIT_H
#define HSCL_VIT_H

#include "ocl.h"
#include "pth.h"

/* Block geometry, shared by spat_mae_b and spec_mae_b. */
#define HSCL_VIT_DIM 768
#define HSCL_VIT_HEADS 12
#define HSCL_VIT_HEAD_DIM 64 /* DIM / HEADS */
#define HSCL_VIT_QKV_DIM (3 * HSCL_VIT_DIM)
#define HSCL_VIT_MLP_DIM (4 * HSCL_VIT_DIM)
#define HSCL_VIT_DEPTH 12
/* partial(nn.LayerNorm, eps=1e-6) in both references; NOT the PyTorch
 * default 1e-5. */
#define HSCL_VIT_LN_EPS 1e-6f
/* head_dim ^ -0.5 (qk_scale = None in both factories). */
#define HSCL_VIT_ATTN_SCALE 0.125f

/* One transformer block. Weights are the checkpoint tensors (Linear =
 * [out, in], the transb GEMM layout); the d_* mirrors are device
 * copies in the tensor storage precision. */
struct hscl_vit_blk {
    float *n1_w, *n1_b, *n2_w, *n2_b; /* [DIM] */
    float *qkv_w, *qkv_b;             /* [QKV_DIM, DIM], [QKV_DIM] */
    float *proj_w, *proj_b;           /* [DIM, DIM], [DIM] */
    float *fc1_w, *fc1_b;             /* [MLP_DIM, DIM], [MLP_DIM] */
    float *fc2_w, *fc2_b;             /* [DIM, MLP_DIM], [DIM] */
    cl_mem d_n1_w, d_n1_b, d_n2_w, d_n2_b;
    cl_mem d_qkv_w, d_qkv_b, d_proj_w, d_proj_b;
    cl_mem d_fc1_w, d_fc1_b, d_fc2_w, d_fc2_b;
};

/* Read one checkpoint tensor (a leading "module."/"encoder." stripped
 * defensively, as in convert.c), validate ndim and the shape[] entries
 * (-1: any), and upload it in the tensor precision. The host copy is
 * returned in *host (caller frees), the device copy in *d. */
int hscl_vit_load_tensor(const struct pth_file *pf, struct hscl_ocl *ocl,
                         const char *name, int ndim, const long *shape,
                         float **host, cl_mem *d);

/* The depth blocks blocks.i.*; early exit on the first missing or
 * mis-shaped tensor. */
int hscl_vit_blks_load(struct hscl_vit_blk *blks, int depth,
                       const struct pth_file *pf, struct hscl_ocl *ocl);
void hscl_vit_blks_free(struct hscl_vit_blk *blks, int depth);

/* Run scratch, grown to the batch in use and kept between runs: the
 * two residual streams xa/xb and the temporaries tmp/att [M, DIM],
 * qkv [M, QKV_DIM], h [M, MLP_DIM]; M = B * tokens per tile. The
 * front ends keep their own input buffers (patches, raw input). */
struct hscl_vit_scratch {
    size_t cap_m;
    cl_mem xa, xb, tmp, qkv, att, h;
};

int hscl_vit_scratch_grow(struct hscl_vit_scratch *sc, struct hscl_ocl *ocl,
                          size_t M);
void hscl_vit_scratch_free(struct hscl_vit_scratch *sc);

/* C = A x W^T + bias (+ R), act in {0 none, 1 GELU-erf, 2 ReLU};
 * single batch, zero offsets/strides, alpha 1. W is [N, K] (the
 * Linear / Conv2d layout, transb). Kernel choice: cpu profile ->
 * gemm_cpu_t (no local memory, PoCL), else gemm_big when K, lda and N
 * are multiples of 4, else the generic gemm. The launches are
 * enqueued without draining the queue (see the pipelining contract in
 * vit.c). */
int hscl_vit_gemm(struct hscl_ocl *ocl, int M, int N, int K, cl_mem A, int lda,
                  cl_mem W, cl_mem bias, cl_mem R, cl_mem C, int act);

/* Y = LayerNorm(X, W, B) over rows of length C, eps 1e-6. The barrier
 * kernel is for GPU profiles; PoCL's CPU device crashes on it, so the
 * cpu profile gets the local-memory-free variant. */
int hscl_vit_layernorm(struct hscl_ocl *ocl, cl_mem Y, cl_mem X, cl_mem W,
                       cl_mem B, int rows, int C);

/* Global MHSA over the batch of B tiles of N tokens: one work-group
 * per (tile, head), the N x N score matrix in local memory (40 KB at
 * N = 100, within the 64 KB device limit). QKV is [B, N, 3 * DIM]. */
int hscl_vit_attention(struct hscl_ocl *ocl, int B, int N, cl_mem Y,
                       cl_mem QKV);

/* The depth-block stack over the scratch streams: *x_io is the
 * [M, DIM] device stream holding the current x (M = B * N, N = tokens
 * per tile, the attention work-group size); on return it holds the
 * last block's output (the residual writes back into the input
 * stream, so the pointer itself does not change). block_out[i] is an
 * optional [M, DIM] host readback of block i's output (NULL:
 * skipped). */
int hscl_vit_run_blocks(struct hscl_vit_scratch *sc, struct hscl_ocl *ocl,
                        int B, int N, int depth,
                        const struct hscl_vit_blk *blks, cl_mem *x_io,
                        float **block_out);

#endif /* HSCL_VIT_H */