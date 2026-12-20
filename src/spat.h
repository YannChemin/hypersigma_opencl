/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Spatial encoder (P4): the SpatMAE base backbone of the
 *               pretraining checkpoints (tests/ref/models_mae_Spat.py,
 *               spat_mae_b): patch embed (Conv2d 100 -> 768, k8 s8)
 *               -> 12 blocks -> final LayerNorm. The block stack
 *               itself is shared with the spectral encoder (src/vit.h);
 *               this is the spatial front end. The pretraining forward
 *               never adds pos_embed (P0.2); inference bypasses
 *               random_masking. Internal to the library; not part of
 *               the public hscl.h API (P9).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_SPAT_H
#define HSCL_SPAT_H

#include "ocl.h"
#include "pth.h"
#include "vit.h"

/* Geometry of spat_mae_b (doc/checkpoints.md). */
#define HSCL_SPAT_IN_CHANS 100
#define HSCL_SPAT_IMG 64
#define HSCL_SPAT_PATCH 8
#define HSCL_SPAT_NTOKENS                                                      \
    ((HSCL_SPAT_IMG / HSCL_SPAT_PATCH) *                                       \
     (HSCL_SPAT_IMG / HSCL_SPAT_PATCH)) /* 64 */
/* Transformer geometry, shared with spec_mae_b (src/vit.h). */
#define HSCL_SPAT_DIM HSCL_VIT_DIM
#define HSCL_SPAT_HEADS HSCL_VIT_HEADS
#define HSCL_SPAT_HEAD_DIM HSCL_VIT_HEAD_DIM
#define HSCL_SPAT_QKV_DIM HSCL_VIT_QKV_DIM
#define HSCL_SPAT_MLP_DIM HSCL_VIT_MLP_DIM
#define HSCL_SPAT_DEPTH HSCL_VIT_DEPTH
#define HSCL_SPAT_LN_EPS HSCL_VIT_LN_EPS
#define HSCL_SPAT_ATTN_SCALE HSCL_VIT_ATTN_SCALE

struct hscl_spat {
    struct hscl_ocl *ocl; /* Borrowed; must outlive every run. */
    int depth;

    float *patch_w;         /* [DIM, IN_CHANS * PATCH * PATCH] */
    float *patch_b;         /* [DIM] */
    float *norm_w, *norm_b; /* [DIM] */
    struct hscl_vit_blk *blk;
    struct hscl_vit_scratch sc;
    cl_mem d_patch_w, d_patch_b, d_norm_w, d_norm_b;

    /* Patch scratch, grown by hscl_spat_run() to the batch in use and
     * kept between runs: [M, IN_CHANS * PATCH * PATCH], M = B *
     * NTOKENS; the im2col output of the Conv2d front end. */
    size_t cap_m;
    cl_mem d_patches;
};

/* Load the spatial encoder weights from an open checkpoint (the
 * "model" state_dict; names per doc/checkpoints.md, a leading
 * "module."/"encoder." stripped defensively) and upload them in the
 * tensor precision of ocl. Returns HSCL_OK or a negative HSCL_E* code
 * (message via hscl_errmsg()). */
int hscl_spat_load(struct hscl_spat **out, const struct pth_file *pf,
                   struct hscl_ocl *ocl);

void hscl_spat_free(struct hscl_spat *s);

/* Run the encoder over a batch of B tiles (one launch per stage; the
 * GEMMs fold the whole batch into M = B * NTOKENS rows).
 *   input:   [B, IN_CHANS, IMG, IMG] float32, NCHW, C-contiguous.
 *   tokens:  caller-owned [B * NTOKENS, DIM] float32, the final norm
 *            output (the encoder features); required.
 *   patch_out: optional [B * NTOKENS, DIM] dump after patch embed.
 *   block_out: optional array of depth pointers, each
 *            [B * NTOKENS, DIM], the block outputs; NULL entries are
 *            skipped.
 * Returns HSCL_OK or a negative HSCL_E* code. */
int hscl_spat_run(struct hscl_spat *s, int B, const float *input, float *tokens,
                  float *patch_out, float **block_out);

#endif /* HSCL_SPAT_H */