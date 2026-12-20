/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Spectral encoder (P5): the SpecMAE base backbone of
 *               the pretraining checkpoints (tests/ref/
 *               models_mae_Spec.py, spec_mae_b): flatten (the NCHW
 *               input IS the [B * in_chans, H * W] matrix spat_map
 *               consumes) -> AdaptiveAvgPool1d(NUM_TOKENS) ->
 *               spat_map Linear(4096 -> 768) -> 12 blocks -> final
 *               LayerNorm. NUM_TOKENS = in_chans = 100, so the
 *               adaptive pool over the band axis is the identity and
 *               the front end is one GEMM. The block stack is shared
 *               with the spatial encoder (src/vit.h). The pretraining
 *               forward never adds pos_embed (it exists in the
 *               checkpoint but forward_encoder ignores it, P0.2);
 *               inference bypasses random_masking. Internal to the
 *               library; not part of the public hscl.h API (P9).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_SPEC_H
#define HSCL_SPEC_H

#include "ocl.h"
#include "pth.h"
#include "vit.h"

/* Geometry of spec_mae_b (doc/checkpoints.md). */
#define HSCL_SPEC_IN_CHANS 100
#define HSCL_SPEC_IMG 64
#define HSCL_SPEC_NPIXELS (HSCL_SPEC_IMG * HSCL_SPEC_IMG) /* 4096 */
/* NUM_TOKENS = in_chans: the AdaptiveAvgPool1d band pooling is the
 * identity, one token per spectral band. */
#define HSCL_SPEC_NTOKENS HSCL_SPEC_IN_CHANS /* 100 */
/* Transformer geometry, shared with spat_mae_b (src/vit.h). */
#define HSCL_SPEC_DIM HSCL_VIT_DIM
#define HSCL_SPEC_HEADS HSCL_VIT_HEADS
#define HSCL_SPEC_HEAD_DIM HSCL_VIT_HEAD_DIM
#define HSCL_SPEC_QKV_DIM HSCL_VIT_QKV_DIM
#define HSCL_SPEC_MLP_DIM HSCL_VIT_MLP_DIM
#define HSCL_SPEC_DEPTH HSCL_VIT_DEPTH
#define HSCL_SPEC_LN_EPS HSCL_VIT_LN_EPS
#define HSCL_SPEC_ATTN_SCALE HSCL_VIT_ATTN_SCALE

struct hscl_spec {
    struct hscl_ocl *ocl; /* Borrowed; must outlive every run. */
    int depth;

    float *map_w;           /* spat_map.weight [DIM, NPIXELS] */
    float *map_b;           /* spat_map.bias [DIM] */
    float *norm_w, *norm_b; /* [DIM] */
    struct hscl_vit_blk *blk;
    struct hscl_vit_scratch sc;
    cl_mem d_map_w, d_map_b, d_norm_w, d_norm_b;

    /* Input scratch, grown by hscl_spec_run() to the batch in use and
     * kept between runs: [M, NPIXELS], M = B * NTOKENS; the device
     * copy of the NCHW input (already the flat GEMM matrix). */
    size_t cap_m;
    cl_mem d_in;
};

/* Load the spectral encoder weights from an open checkpoint (the
 * "model" state_dict; names per doc/checkpoints.md, a leading
 * "module."/"encoder." stripped defensively) and upload them in the
 * tensor precision of ocl. Returns HSCL_OK or a negative HSCL_E* code
 * (message via hscl_errmsg()). */
int hscl_spec_load(struct hscl_spec **out, const struct pth_file *pf,
                   struct hscl_ocl *ocl);

void hscl_spec_free(struct hscl_spec *s);

/* Run the encoder over a batch of B tiles (one launch per stage; the
 * GEMMs fold the whole batch into M = B * NTOKENS rows).
 *   input:   [B, IN_CHANS, IMG, IMG] float32, NCHW, C-contiguous.
 *   tokens:  caller-owned [B * NTOKENS, DIM] float32, the final norm
 *            output (the encoder features); required.
 *   map_out: optional [B * NTOKENS, DIM] dump after spat_map (the
 *            pre-block tokens).
 *   block_out: optional array of depth pointers, each
 *            [B * NTOKENS, DIM], the block outputs; NULL entries are
 *            skipped.
 * Returns HSCL_OK or a negative HSCL_E* code. */
int hscl_spec_run(struct hscl_spec *s, int B, const float *input, float *tokens,
                  float *map_out, float **block_out);

#endif /* HSCL_SPEC_H */