/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P7 label inputs for the probe (TODO.md: "a label raster
 *               - for example geovision's cls_final - or user
 *               polygons"): a single-band integer label raster read
 *               through GDAL, polygon features (GeoJSON, shapefile, ...)
 *               read through OGR and rasterised onto the feature grid
 *               by even-odd ray casting at the pixel centres, and the
 *               per-tile majority class of a label raster. Internal to
 *               the library; not part of the public hscl.h API (P9).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_LABELS_H
#define HSCL_LABELS_H

/* The label grid (hscl_labels_t) and hscl_labels_free() are public:
 * include/hscl.h (P9) owns them. */
#include "hscl.h"

void hscl_labels_free(hscl_labels_t *l);

/* Single-band label raster through GDAL (GeoTIFF, ENVI, any driver
 * GDAL opens): band 1 is read as float32; NaN, negative and absurd
 * (>= 2^31) values become -1. width / height: 0 = take the raster's,
 * otherwise they must match it (HSCL_E_RANGE). */
int hscl_labels_read_raster(const char *path, int width, int height,
                            hscl_labels_t **out);

/* Polygon labels: every feature of the OGR-openable vector file is
 * rasterised onto the [width, height] grid with the north-up
 * geotransform gt [6] (the pixel (x, y) centre maps to
 * (gt[0] + (x + 0.5) gt[1], gt[3] + (y + 0.5) gt[5]); gt[1] > 0 and
 * gt[5] < 0 are required). A pixel is inside a feature when an
 * even-odd ray cast over all of its rings (holes included) crosses
 * odd; the class is the feature's, and later features overwrite
 * earlier ones (feature order = file order). field: attribute name
 * holding the integer class (a null value skips the feature), or NULL
 * / "" for the constant class_arg (>= 0). Point / line features are
 * ignored. */
int hscl_labels_read_polygons(const char *path, int width, int height,
                              const double gt[6], const char *field,
                              int class_arg, hscl_labels_t **out);

/* Per-tile labels: the majority class over the labelled (cls >= 0)
 * pixels of each tile window [x0, y0, tile] (pixels outside the
 * raster contribute nothing); ties go to the smallest class, tiles
 * without any labelled pixel get -1. tile_x0 / tile_y0 [ntiles]. */
int hscl_labels_tile_majority(const hscl_labels_t *lab, int ntiles, int tile,
                         const int *tile_x0, const int *tile_y0, int *tile_cls);

#endif /* HSCL_LABELS_H */