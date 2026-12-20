/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Spectral encoder front end (P5). Of the reference
 *               forward (tests/ref/models_mae_Spec.py forward_encoder,
 *               masking bypassed, no pos_embed) this module owns the
 *               front end; the block stack and the launches are the
 *               shared vit module (src/vit.c):
 *
 *                 patch_embed:  flatten(2).transpose(1, 2) - the NCHW
 *                     input IS the [B * 4096, 100] matrix, no copy
 *                 spec_embed:   AdaptiveAvgPool1d(100) over the band
 *                     axis - the identity at NUM_TOKENS == in_chans
 *                 spat_map:     Linear(4096 -> 768) on the transpose
 *                     of that view: one GEMM [M, 4096] x [4096, 768]
 *                     + bias, M = B * 100 tokens, A = the input rows
 *                     (band-major, the NCHW layout), no im2col
 *                 12 blocks -> final LayerNorm: src/vit.c
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "spec.h"

#include <stdlib.h>

#include "err.h"

int hscl_spec_load(struct hscl_spec **out, const struct pth_file *pf,
                   struct hscl_ocl *ocl)
{
    static const long d1[1] = {HSCL_SPEC_DIM};
    static const long map2[2] = {HSCL_SPEC_DIM, HSCL_SPEC_NPIXELS};
    struct hscl_spec *s = calloc(1, sizeof(*s));
    int rc;

    if (!out || !pf || !ocl) {
        hscl_set_error(HSCL_E_RANGE, "hscl_spec_load: NULL argument");
        free(s);
        return HSCL_E_RANGE;
    }
    s->ocl = ocl;
    s->depth = HSCL_SPEC_DEPTH;
    s->blk = calloc((size_t)s->depth, sizeof(*s->blk));
    if (!s->blk) {
        hscl_set_error(HSCL_E_MEM, "hscl_spec_load: out of memory");
        free(s);
        return HSCL_E_MEM;
    }

    rc = hscl_vit_load_tensor(pf, ocl, "spat_map.weight", 2, map2, &s->map_w,
                              &s->d_map_w);
    if (rc == HSCL_OK)
        rc = hscl_vit_load_tensor(pf, ocl, "spat_map.bias", 1, d1, &s->map_b,
                                  &s->d_map_b);
    if (rc == HSCL_OK)
        rc = hscl_vit_blks_load(s->blk, s->depth, pf, ocl);
    if (rc == HSCL_OK)
        rc = hscl_vit_load_tensor(pf, ocl, "norm.weight", 1, d1, &s->norm_w,
                                  &s->d_norm_w);
    if (rc == HSCL_OK)
        rc = hscl_vit_load_tensor(pf, ocl, "norm.bias", 1, d1, &s->norm_b,
                                  &s->d_norm_b);
    if (rc != HSCL_OK) {
        hscl_spec_free(s);
        return rc;
    }
    *out = s;
    return HSCL_OK;
}

void hscl_spec_free(struct hscl_spec *s)
{
    if (!s)
        return;
    free(s->map_w);
    free(s->map_b);
    free(s->norm_w);
    free(s->norm_b);
    hscl_vit_blks_free(s->blk, s->depth);
    free(s->blk);
    hscl_ocl_release(&s->d_map_w);
    hscl_ocl_release(&s->d_map_b);
    hscl_ocl_release(&s->d_norm_w);
    hscl_ocl_release(&s->d_norm_b);
    hscl_ocl_release(&s->d_in);
    hscl_vit_scratch_free(&s->sc);
    free(s);
}

int hscl_spec_run(struct hscl_spec *s, int B, const float *input, float *tokens,
                  float *map_out, float **block_out)
{
    const size_t M = (size_t)B * HSCL_SPEC_NTOKENS;
    const size_t xdim = M * HSCL_SPEC_DIM;
    cl_mem x;
    int rc;

    if (!s || !input || !tokens) {
        hscl_set_error(HSCL_E_RANGE, "hscl_spec_run: NULL argument");
        return HSCL_E_RANGE;
    }
    if (B < 1 || B > 4096) {
        hscl_set_error(HSCL_E_RANGE, "hscl_spec_run: B = %d out of range", B);
        return HSCL_E_RANGE;
    }
    if (M > s->cap_m) {
        hscl_ocl_release(&s->d_in);
        rc = hscl_ocl_alloc_f32(s->ocl, &s->d_in, M * HSCL_SPEC_NPIXELS, "in");
        if (rc != HSCL_OK)
            return rc;
        s->cap_m = M;
    }
    rc = hscl_vit_scratch_grow(&s->sc, s->ocl, M);
    if (rc != HSCL_OK)
        return rc;

    /* The NCHW input is already the flat GEMM matrix: row (b, band),
     * column the 4096 pixels. Upload, then spat_map. */
    rc = hscl_ocl_write_f32(s->ocl, s->d_in, input, M * HSCL_SPEC_NPIXELS,
                            "input");
    if (rc != HSCL_OK)
        return rc;
    rc = hscl_vit_gemm(s->ocl, (int)M, HSCL_SPEC_DIM, HSCL_SPEC_NPIXELS,
                       s->d_in, HSCL_SPEC_NPIXELS, s->d_map_w, s->d_map_b, NULL,
                       s->sc.xa, 0);
    if (rc != HSCL_OK)
        return rc;
    if (map_out) {
        rc = hscl_ocl_read_f32(s->ocl, s->sc.xa, map_out, xdim, "map");
        if (rc != HSCL_OK)
            return rc;
    }

    /* 12 blocks; the residual stream ping-pongs inside the scratch. */
    x = s->sc.xa;
    rc = hscl_vit_run_blocks(&s->sc, s->ocl, B, HSCL_SPEC_NTOKENS, s->depth,
                             s->blk, &x, block_out);
    if (rc != HSCL_OK)
        return rc;

    /* Final LayerNorm -> encoder features. */
    rc = hscl_vit_layernorm(s->ocl, s->sc.tmp, x, s->d_norm_w, s->d_norm_b,
                            (int)M, HSCL_SPEC_DIM);
    if (rc != HSCL_OK)
        return rc;
    rc = hscl_ocl_read_f32(s->ocl, s->sc.tmp, tokens, xdim, "tokens");
    if (rc != HSCL_OK)
        return rc;
    return HSCL_OK;
}