/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P6 feature products: run the spatial and/or spectral
 *               encoder over the tiles of a hyperspectral cube and
 *               assemble the products - per-tile embeddings (.npy + a
 *               JSON index of the tile windows and georeferencing), the
 *               spatial dense map (the 8x8 token grid upsampled
 *               bilinearly to pixels, blend-assembled over the tile
 *               overlap, written as a GeoTIFF), the spectral per-tile
 *               pooled vector, the spat+spec fused per-tile vector, and
 *               an optional PCA to k (src/pca.c fit, the dense-map
 *               projection a GEMM on the device). Internal to the
 *               library; not part of the public hscl.h API (P9).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_FEATURES_H
#define HSCL_FEATURES_H

#include "ocl.h"
#include "prep.h"
#include "prog.h"
#include "spat.h"
#include "spec.h"

/* Encoder selection bitmask (hscl_feat_opts_t.encoders). */
#define HSCL_FEAT_SPAT 1
#define HSCL_FEAT_SPEC 2

typedef struct hscl_feat_opts {
    int encoders;      /* HSCL_FEAT_SPAT | HSCL_FEAT_SPEC, at least one */
    int tile;          /* tile edge in pixels (64, the encoder size) */
    int overlap;       /* tile overlap in pixels (0 = none) */
    int scale;         /* prep scale: HSCL_SCALE_NONE / _REFLECTANCE /
                          _MINMAX, applied in place before tiling */
    const char *bands; /* prep band spec (NULL = keep the bands) */
    double gsd;        /* target GSD in metres (0 = no downsampling) */
    int pca_k;         /* PCA components (0 = no PCA; needs the spat
                          encoder, the dense map is what is reduced) */
    int batch;         /* tiles per encoder batch (0 = default 4) */

    /* Output paths; a NULL path skips that product. */
    const char *spat_npy;   /* spat tokens [ntiles, 64, 768] float32 */
    const char *spec_npy;   /* spec tokens [ntiles, 100, 768] float32 */
    const char *fused_npy;  /* fused per-tile [ntiles, 1536] float32 */
    const char *index_json; /* JSON index (tile windows + georef + meta) */
    const char *spat_tif;   /* spatial dense map GeoTIFF [H, W, dim] */
    float nodata;           /* GeoTIFF nodata value (default NaN) */
} hscl_feat_opts_t;

/* Fill opts with defaults: both encoders, tile 64 (the only size the
 * encoders accept), no overlap, no prep, no PCA, batch 4, all output
 * paths NULL, nodata NaN. */
void hscl_feat_opts_default(hscl_feat_opts_t *opts);

/* The products of one hscl_feat_run(). Every array is fresh heap
 * storage owned by the struct (hscl_feat_result_free()); arrays of a
 * disabled encoder or of a skipped product are NULL. */
typedef struct hscl_features {
    /* Geometry after the prep stages. */
    int width, height, bands;
    int ntiles, tile, overlap, stride;
    int dim; /* 768 */

    /* Per-tile embeddings. */
    float *spat_tokens;     /* [ntiles, 64, 768], NULL if spat disabled */
    float *spec_tokens;     /* [ntiles, 100, 768], NULL if spec disabled */
    float *spat_pooled;     /* [ntiles, 768] mean over spat tokens */
    float *spec_pooled;     /* [ntiles, 768] mean over spec tokens */
    float *fused;           /* [ntiles, 1536] spat_pooled ++ spec_pooled */
    float *tile_valid;      /* [ntiles] fraction of non-nodata pixels */
    int *tile_x0, *tile_y0; /* tile top-left corners, cube pixels */

    /* Spatial dense map [height, width, dense_dim] (HWC, NaN = nodata);
     * NULL if the spat encoder is disabled. dense_dim is 768, or pca_k
     * when the PCA reduced it. */
    float *dense;
    int dense_dim;
    unsigned char *dense_valid; /* [height * width] 1 = valid, 0 = nodata */

    /* PCA (NULL when pca_k == 0). */
    int pca_k;
    float *pca_components; /* [pca_k, 768] */
    float *pca_mean;       /* [768] */
    float *pca_ev;         /* [pca_k] eigenvalues, descending */

    /* Georeferencing, copied from the (prepped) cube. */
    int has_georef;
    double north, south, east, west, ew_res, ns_res;
    int proj, zone;
    char source[256];
} hscl_feat_result_t;

/* Run the feature pipeline. *cube is prepped in place (gsd -> bands ->
 * scale, the documented order; the public hscl_features_run() passes
 * an already-prepped cube with all three disabled), then tiled and
 * encoded; the encoders spat / spec must be loaded (the ones selected
 * by opts->encoders) and share ocl. The products named by opts are
 * written; sink carries the user progress callback and the MetaMonitor
 * flag (NULL: silent); *out receives the in-memory products. On
 * failure the hscl error channel is set. Returns HSCL_OK or a negative
 * HSCL_E* code. */
int hscl_feat_run(hscl_cube_t *cube, const hscl_feat_opts_t *opts,
                  struct hscl_ocl *ocl, struct hscl_spat *spat,
                  struct hscl_spec *spec, const struct hscl_sink *sink,
                  hscl_feat_result_t **out);

void hscl_feat_result_free(hscl_feat_result_t *f);

/* The .npy v1.0 writer (little-endian float32, C order, the numpy
 * header padded to a multiple of 64 bytes) and the features index
 * JSON writer: shared by the path-driven products of hscl_feat_run()
 * and the public hscl_write_npy() / hscl_write_json() (api.c). */
int hscl_npy_write(const char *path, const float *data, long long nelem,
                   const int *shape, int ndim);
int hscl_feat_write_index_json(const char *path, const hscl_feat_result_t *f,
                               const hscl_feat_opts_t *opts);

#endif /* HSCL_FEATURES_H */
