/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 cube readers: hyperspectral cubes from GeoTIFF/ENVI
 *               (GDAL) and GRASS raster3d (tile-aligned spatial-column
 *               streaming over all bands, never band planes). The cube
 *               layout is [y][x][z] float32 with NaN for NULL, matching
 *               the golden .npy windows and the spectral/tiling stages.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_READER_H
#define HSCL_READER_H

/* The cube (hscl_cube_t), the reader options (hscl_read_opts) and
 * hscl_cube_free() are public: include/hscl.h (P9) owns them. */
#include "hscl.h"

/* Fill opts with defaults (all-NULL pointers, no window). */
void hscl_read_opts_default(hscl_read_opts *opts);

/* Read a cube. path: file name for GDAL formats (ignored when
 * opts->grass_map is set). On success *cube is a fresh heap cube
 * (hscl_cube_free()); on failure the hscl error channel is set. */
int hscl_cube_read_file(const char *path, const hscl_read_opts *opts,
                   hscl_cube_t **cube);

void hscl_cube_free(hscl_cube_t *cube);

#endif /* HSCL_READER_H */