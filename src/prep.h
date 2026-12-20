/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 preprocessing stages on an hscl_cube_t: scaling,
 *               GSD block-mean downsampling, band-grid resampling and
 *               64x64 tiling with overlap, reflect padding and
 *               cosine (raised-cosine) blend weights. The stages are
 *               composable; the documented pipeline order is
 *               gsd -> bands -> scale -> tile (min-max statistics are
 *               taken on the band-selected data, which is what the
 *               P0.4 denoise goldens do).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_PREP_H
#define HSCL_PREP_H

#include "reader.h"

/* The scaling modes (HSCL_SCALE_NONE / _REFLECTANCE / _MINMAX) are
 * public: include/hscl.h (P9) owns the enum. */

/* Apply a scaling in place. MINMAX writes the float32-exact bounds
 * (vmin, vmax) when given; they invert the mapping with
 * out = v * (vmax - vmin) + vmin. Fails with HSCL_E_RANGE when
 * the cube has no valid voxel or vmin == vmax. */
int hscl_prep_scale(hscl_cube_t *cube, int mode, double *vmin, double *vmax);

/* Block-mean downsampling to a target pixel size (metres, same units
 * as the cube georeferencing): factor = round(target / native), no-op
 * when the factor is 1 or the target is finer than the native grid.
 * A block is NaN when any of its source voxels is NaN (nodata is
 * carried through, never shrunk); edge blocks average the pixels that
 * exist. Requires georeferencing. In place. */
int hscl_prep_gsd(hscl_cube_t *cube, double target_gsd_m);

/* Resample the cube's bands onto a target grid, in place. `spec`:
 *   NULL or ""          keep the bands as they are
 *   "window:<a>-<b>"    native bands with centre in [a, b] nm (inclusive),
 *                       re-selected to 100 evenly spaced indices (the
 *                       P0.5/golden rule); wavelengths/FWHM follow the
 *                       selection
 *   "select:<n>"        n evenly spaced bands over the full native range
 *                       (the denoise-golden stand-in for HYDICE inputs)
 *   "hyperion[:<start>]" 100 calibrated Hyperion centres from <start> nm
 *                       (default 400), Gaussian SRF resample
 *   "hydice"            the 191 HYDICE WDC centres, Gaussian SRF resample
 * Gaussian targets use a nominal 10 nm FWHM and the cube's stored
 * wavelengths/FWHM as source SRFs (delta sources when FWHM is unknown).
 * Fails loudly (HSCL_E_RANGE) when the cube does not cover the target
 * range or carries no wavelength metadata. */
int hscl_prep_bands(hscl_cube_t *cube, const char *spec);

/* One output tile: [tile][tile][bands] float32 (NaN = nodata),
 * reflect-padded where it reaches beyond the cube, plus its
 * [tile][tile] blend weight (raised-cosine cross-fade; 1 where no
 * neighbour or no overlap). */
typedef struct hscl_tile {
    int x0, y0; /* top-left corner in cube pixels */
    float *data;
    float *weight;
} hscl_tile_t;

typedef struct hscl_tiles {
    int tile;    /* tile edge in pixels (64) */
    int overlap; /* overlap between neighbours in pixels */
    int bands;
    int width, height; /* output canvas = cube size */
    int n;             /* number of tiles */
    hscl_tile_t *t;
} hscl_tiles_t;

/* Tile the cube: grid x0/y0 = k * (tile - overlap) while < width/height;
 * tiles reaching beyond the edge are mirror-padded (numpy "symmetric":
 * the edge pixel is duplicated at the boundary, x >= W maps to 2W-1-x).
 * overlap == 0 tiles without overlap (weights all 1).
 *
 * With overlap <= tile/2 (stride >= tile/2) at most two tiles cover any
 * pixel and the raised-cosine weights are a partition of unity (sum
 * exactly 1, tails included). Larger overlaps stack more than two tiles
 * per pixel: the weights are then no longer a partition of unity, but
 * hscl_prep_assemble() normalises by their sum, so the blend (and the
 * round-trip) stays a valid weighted average. */
int hscl_prep_tile(const hscl_cube_t *cube, int tile, int overlap,
                   hscl_tiles_t **out);

void hscl_prep_tiles_free(hscl_tiles_t *tiles);

/* Blend the tiles back onto a [height][width][bands] canvas (the
 * caller's buffer): out = sum(w*v) / sum(w) over the tiles covering
 * each pixel; NaN input pixels stay NaN. With weights from
 * hscl_prep_tile() this round-trips the cube (up to float rounding in
 * the cross-fade regions). */
int hscl_prep_assemble(const hscl_tiles_t *tiles, float *out);

#endif /* HSCL_PREP_H */