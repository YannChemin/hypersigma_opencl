/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Spatial encoder front end (P4). Of the reference
 *               forward (tests/ref/models_mae_Spat.py forward_encoder,
 *               masking bypassed, no pos_embed) this module owns the
 *               patch embed; the block stack and the launches are the
 *               shared vit module (src/vit.c):
 *
 *                 patch embed: im2col on the host (token n at grid
 *                     (n / 8, n % 8), patch vector channel-major, the
 *                     Conv2d weight layout) + GEMM [M, 6400] x [6400,
 *                     768] + bias
 *                 12 blocks -> final LayerNorm: src/vit.c
 *
 *               The whole batch folds into M = B * 64 GEMM rows (one
 *               launch per stage, weights shared: the "batch of tiles
 *               per launch" of TODO P4).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "spat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"

#define PATCH_K (HSCL_SPAT_IN_CHANS * HSCL_SPAT_PATCH * HSCL_SPAT_PATCH)

int hscl_spat_load(struct hscl_spat **out, const struct pth_file *pf,
                   struct hscl_ocl *ocl)
{
    static const long d1[1] = {HSCL_SPAT_DIM};
    static const long pe4[4] = {HSCL_SPAT_DIM, HSCL_SPAT_IN_CHANS,
                                HSCL_SPAT_PATCH, HSCL_SPAT_PATCH};
    struct hscl_spat *s = calloc(1, sizeof(*s));
    int rc;

    if (!out || !pf || !ocl) {
        hscl_set_error(HSCL_E_RANGE, "hscl_spat_load: NULL argument");
        free(s);
        return HSCL_E_RANGE;
    }
    s->ocl = ocl;
    s->depth = HSCL_SPAT_DEPTH;
    s->blk = calloc((size_t)s->depth, sizeof(*s->blk));
    if (!s->blk) {
        hscl_set_error(HSCL_E_MEM, "hscl_spat_load: out of memory");
        free(s);
        return HSCL_E_MEM;
    }

    rc = hscl_vit_load_tensor(pf, ocl, "patch_embed.proj.weight", 4, pe4,
                              &s->patch_w, &s->d_patch_w);
    if (rc == HSCL_OK)
        rc = hscl_vit_load_tensor(pf, ocl, "patch_embed.proj.bias", 1, d1,
                                  &s->patch_b, &s->d_patch_b);
    if (rc == HSCL_OK)
        rc = hscl_vit_blks_load(s->blk, s->depth, pf, ocl);
    if (rc == HSCL_OK)
        rc = hscl_vit_load_tensor(pf, ocl, "norm.weight", 1, d1, &s->norm_w,
                                  &s->d_norm_w);
    if (rc == HSCL_OK)
        rc = hscl_vit_load_tensor(pf, ocl, "norm.bias", 1, d1, &s->norm_b,
                                  &s->d_norm_b);
    if (rc != HSCL_OK) {
        hscl_spat_free(s);
        return rc;
    }
    *out = s;
    return HSCL_OK;
}

void hscl_spat_free(struct hscl_spat *s)
{
    if (!s)
        return;
    free(s->patch_w);
    free(s->patch_b);
    free(s->norm_w);
    free(s->norm_b);
    hscl_vit_blks_free(s->blk, s->depth);
    free(s->blk);
    hscl_ocl_release(&s->d_patch_w);
    hscl_ocl_release(&s->d_patch_b);
    hscl_ocl_release(&s->d_norm_w);
    hscl_ocl_release(&s->d_norm_b);
    hscl_ocl_release(&s->d_patches);
    hscl_vit_scratch_free(&s->sc);
    free(s);
}

/* Token n of tile b sits at grid (n / PATCH, n % PATCH); its patch
 * vector is channel-major (c, i, j), the Conv2d weight layout. */
static void im2col(const float *input, float *patches, int B)
{
    int b, n, c, i, j;

    for (b = 0; b < B; b++) {
        for (n = 0; n < HSCL_SPAT_NTOKENS; n++) {
            const int gy = n / HSCL_SPAT_PATCH, gx = n % HSCL_SPAT_PATCH;
            float *dst = patches + ((long)b * HSCL_SPAT_NTOKENS + n) * PATCH_K;

            for (c = 0; c < HSCL_SPAT_IN_CHANS; c++) {
                const float *src = input + ((long)b * HSCL_SPAT_IN_CHANS + c) *
                                               HSCL_SPAT_IMG * HSCL_SPAT_IMG;

                for (i = 0; i < HSCL_SPAT_PATCH; i++) {
                    const float *row =
                        src + (long)(gy * HSCL_SPAT_PATCH + i) * HSCL_SPAT_IMG +
                        gx * HSCL_SPAT_PATCH;

                    for (j = 0; j < HSCL_SPAT_PATCH; j++)
                        dst[c * HSCL_SPAT_PATCH * HSCL_SPAT_PATCH +
                            i * HSCL_SPAT_PATCH + j] = row[j];
                }
            }
        }
    }
}

int hscl_spat_run(struct hscl_spat *s, int B, const float *input, float *tokens,
                  float *patch_out, float **block_out)
{
    const size_t M = (size_t)B * HSCL_SPAT_NTOKENS;
    const size_t xdim = M * HSCL_SPAT_DIM;
    float *patches;
    int rc;

    if (!s || !input || !tokens) {
        hscl_set_error(HSCL_E_RANGE, "hscl_spat_run: NULL argument");
        return HSCL_E_RANGE;
    }
    if (B < 1 || B > 4096) {
        hscl_set_error(HSCL_E_RANGE, "hscl_spat_run: B = %d out of range", B);
        return HSCL_E_RANGE;
    }
    if (M > s->cap_m) {
        hscl_ocl_release(&s->d_patches);
        rc = hscl_ocl_alloc_f32(s->ocl, &s->d_patches, M * PATCH_K, "patches");
        if (rc != HSCL_OK)
            return rc;
        s->cap_m = M;
    }
    rc = hscl_vit_scratch_grow(&s->sc, s->ocl, M);
    if (rc != HSCL_OK)
        return rc;

    /* Patch embed: im2col on the host, then one GEMM for the batch. */
    patches = malloc(M * PATCH_K * sizeof(float));
    if (!patches) {
        hscl_set_error(HSCL_E_MEM, "hscl_spat_run: out of memory");
        return HSCL_E_MEM;
    }
    im2col(input, patches, B);
    rc = hscl_ocl_write_f32(s->ocl, s->d_patches, patches, M * PATCH_K,
                            "patches");
    free(patches);
    if (rc != HSCL_OK)
        return rc;
    rc = hscl_vit_gemm(s->ocl, (int)M, HSCL_SPAT_DIM, PATCH_K, s->d_patches,
                       PATCH_K, s->d_patch_w, s->d_patch_b, NULL, s->sc.xa, 0);
    if (rc != HSCL_OK)
        return rc;
    if (patch_out) {
        rc = hscl_ocl_read_f32(s->ocl, s->sc.xa, patch_out, xdim, "patch");
        if (rc != HSCL_OK)
            return rc;
    }

    /* 12 blocks; the residual stream ping-pongs inside the scratch. */
    {
        cl_mem x = s->sc.xa;

        rc = hscl_vit_run_blocks(&s->sc, s->ocl, B, HSCL_SPAT_NTOKENS, s->depth,
                                 s->blk, &x, block_out);
        if (rc != HSCL_OK)
            return rc;

        /* Final LayerNorm -> encoder features. */
        rc = hscl_vit_layernorm(s->ocl, s->sc.tmp, x, s->d_norm_w, s->d_norm_b,
                                (int)M, HSCL_SPAT_DIM);
    }
    if (rc != HSCL_OK)
        return rc;
    rc = hscl_ocl_read_f32(s->ocl, s->sc.tmp, tokens, xdim, "tokens");
    if (rc != HSCL_OK)
        return rc;
    return HSCL_OK;
}