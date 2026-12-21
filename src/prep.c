/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 preprocessing stages (see prep.h). Host-only math;
 *               the band grids come from spectral.c and the embedded
 *               Hyperion/HYDICE tables.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "prep.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"
#include "hscl.h"
#include "hydice_bands.h"
#include "spectral.h"

#define HSCL_PI 3.14159265358979323846

/* expeSiteAlpha hyper.json: "unitless (reflectance), stored values scaled by
 * 10000" - the P0.5 default scaling. */
#define HSCL_REFLECTANCE_DIVISOR 10000.0f

/* Encoder band count for the window/hyperion grids (P0.5 decision). */
#define HSCL_ENCODER_BANDS 100

int hscl_prep_scale(hscl_cube_t *cube, int mode, double *vmin, double *vmax)
{
    if (!cube || !cube->data) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prep_scale: invalid cube");
        return HSCL_E_RANGE;
    }
    if (mode == HSCL_SCALE_NONE)
        return HSCL_OK;

    const size_t n = (size_t)cube->width * cube->height * cube->bands;

    if (mode == HSCL_SCALE_REFLECTANCE) {
        for (size_t i = 0; i < n; i++) {
            if (!isnan(cube->data[i]))
                cube->data[i] /= HSCL_REFLECTANCE_DIVISOR;
        }
        return HSCL_OK;
    }
    if (mode != HSCL_SCALE_MINMAX) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prep_scale: unknown mode %d", mode);
        return HSCL_E_RANGE;
    }

    /* Bounds over the valid voxels, as float32-exact doubles (the
     * goldens take float(v.min())/float(v.max()) the same way). */
    double lo = INFINITY, hi = -INFINITY;

    for (size_t i = 0; i < n; i++) {
        const float v = cube->data[i];

        if (isnan(v))
            continue;
        if (v < lo)
            lo = v;
        if (v > hi)
            hi = v;
    }
    if (!isfinite(lo) || !isfinite(hi)) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_prep_scale: the cube has no valid voxel");
        return HSCL_E_RANGE;
    }
    if (lo == hi) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_prep_scale: degenerate cube (vmin == vmax == %g)",
                       lo);
        return HSCL_E_RANGE;
    }

    /* float32 arithmetic matching the golden capture: the bounds are
     * float32-exact, the denominator is the float64 difference cast to
     * float32 once, then float32 divide. */
    const float lo32 = (float)lo;
    const float denom = (float)(hi - lo);

    for (size_t i = 0; i < n; i++) {
        const float v = cube->data[i];

        if (!isnan(v))
            cube->data[i] = (v - lo32) / denom;
    }
    if (vmin)
        *vmin = lo;
    if (vmax)
        *vmax = hi;
    return HSCL_OK;
}

int hscl_prep_gsd(hscl_cube_t *cube, double target_gsd_m)
{
    if (!cube || !cube->data) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prep_gsd: invalid cube");
        return HSCL_E_RANGE;
    }
    if (!cube->has_georef || !(cube->ew_res > 0.0)) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_prep_gsd: the cube is not georeferenced; --gsd "
                       "needs a native pixel size");
        return HSCL_E_RANGE;
    }
    if (!(target_gsd_m > 0.0)) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prep_gsd: target GSD must be > 0");
        return HSCL_E_RANGE;
    }

    const int f = (int)lround(target_gsd_m / cube->ew_res);

    if (f <= 1)
        return HSCL_OK; /* finer or equal: no-op */

    const int ow = (cube->width + f - 1) / f;
    const int oh = (cube->height + f - 1) / f;
    const int bands = cube->bands;
    float *nd = malloc((size_t)ow * oh * bands * sizeof(float));

    if (!nd) {
        hscl_set_error(HSCL_E_MEM, "out of memory (%d x %d x %d)", ow, oh,
                       bands);
        return HSCL_E_MEM;
    }

    for (int oy = 0; oy < oh; oy++) {
        const int y0 = oy * f,
                  y1 = y0 + f < cube->height ? y0 + f : cube->height;
        for (int ox = 0; ox < ow; ox++) {
            const int x0 = ox * f,
                      x1 = x0 + f < cube->width ? x0 + f : cube->width;
            for (int z = 0; z < bands; z++) {
                double sum = 0.0;
                int cnt = 0, nan = 0;

                for (int y = y0; y < y1 && !nan; y++) {
                    for (int x = x0; x < x1; x++) {
                        const float v =
                            cube->data[((size_t)y * cube->width + x) * bands +
                                       z];

                        if (isnan(v)) {
                            nan = 1; /* nodata is carried through, never
                                      * averaged away */
                            break;
                        }
                        sum += v;
                        cnt++;
                    }
                }
                nd[((size_t)oy * ow + ox) * bands + z] =
                    nan ? (float)NAN : (float)(sum / cnt);
            }
        }
    }

    free(cube->data);
    cube->data = nd;
    cube->width = ow;
    cube->height = oh;
    /* Origin (north-west) stays; the extent shrinks with the grid. */
    cube->ew_res *= f;
    cube->ns_res *= f;
    cube->south = cube->north - oh * cube->ns_res;
    cube->east = cube->west + ow * cube->ew_res;
    return HSCL_OK;
}

/* Apply W to a 1-D vector via the block applier (nx = ny = 1). */
static int apply_vec(const float *W, int n_src, int n_tgt, const float *in,
                     float *out)
{
    return hscl_spec_apply(W, n_src, n_tgt, in, 1, 1, out);
}

/* Swap in a new band count with its resampled data. */
static int replace_band_data(hscl_cube_t *c, float *nd, int nb)
{
    free(c->data);
    c->data = nd;
    c->bands = nb;
    return HSCL_OK;
}

static int prep_bands_select(hscl_cube_t *c, int n_out, double first_nm,
                             double last_nm)
{
    float *W = malloc((size_t)n_out * c->bands * sizeof(float));

    if (!W) {
        hscl_set_error(HSCL_E_MEM, "out of memory (band matrix)");
        return HSCL_E_MEM;
    }
    int rc = hscl_spec_window_matrix(c->wavelength_nm, c->bands, first_nm,
                                     last_nm, n_out, W);

    if (rc != HSCL_OK) {
        free(W);
        return rc;
    }
    float *nd = malloc((size_t)c->width * c->height * n_out * sizeof(float));
    float *nwl = malloc((size_t)n_out * sizeof(float));

    if (!nd || !nwl) {
        hscl_set_error(HSCL_E_MEM, "out of memory (resampled cube)");
        free(W);
        free(nd);
        free(nwl);
        return HSCL_E_MEM;
    }
    rc = hscl_spec_apply(W, c->bands, n_out, c->data, c->width, c->height, nd);
    if (rc == HSCL_OK)
        rc = apply_vec(W, c->bands, n_out, c->wavelength_nm, nwl);
    if (rc == HSCL_OK) {
        /* One-hot weights: the selected bands keep their native SRFs. */
        float *nfw = NULL;

        if (c->fwhm_nm) {
            nfw = malloc((size_t)n_out * sizeof(float));
            if (!nfw) {
                hscl_set_error(HSCL_E_MEM, "out of memory (fwhm)");
                rc = HSCL_E_MEM;
            }
            else if ((rc = apply_vec(W, c->bands, n_out, c->fwhm_nm, nfw)) !=
                     HSCL_OK) {
                /* keep rc */
            }
        }
        if (rc == HSCL_OK) {
            free(c->wavelength_nm);
            c->wavelength_nm = nwl;
            nwl = NULL;
            if (c->fwhm_nm) {
                free(c->fwhm_nm);
                c->fwhm_nm = nfw;
                nfw = NULL;
            }
            replace_band_data(c, nd, n_out);
            nd = NULL;
        }
        free(nfw);
    }
    free(W);
    free(nd);
    free(nwl);
    return rc;
}

static int prep_bands_gaussian(hscl_cube_t *c, const float *tgt_wl, int n_tgt)
{
    float *W = malloc((size_t)n_tgt * c->bands * sizeof(float));

    if (!W) {
        hscl_set_error(HSCL_E_MEM, "out of memory (band matrix)");
        return HSCL_E_MEM;
    }
    int rc = hscl_spec_resample(c->wavelength_nm, c->fwhm_nm, c->bands, tgt_wl,
                                NULL, n_tgt, W);

    if (rc != HSCL_OK) {
        free(W);
        return rc;
    }
    float *nd = malloc((size_t)c->width * c->height * n_tgt * sizeof(float));
    float *nwl = malloc((size_t)n_tgt * sizeof(float));
    float *nfw = malloc((size_t)n_tgt * sizeof(float));

    if (!nd || !nwl || !nfw) {
        hscl_set_error(HSCL_E_MEM, "out of memory (resampled cube)");
        free(W);
        free(nd);
        free(nwl);
        free(nfw);
        return HSCL_E_MEM;
    }
    rc = hscl_spec_apply(W, c->bands, n_tgt, c->data, c->width, c->height, nd);
    if (rc == HSCL_OK) {
        /* The target grid is the new truth; its SRF is the nominal
         * 10 nm response the resampler used. */
        memcpy(nwl, tgt_wl, (size_t)n_tgt * sizeof(float));
        for (int i = 0; i < n_tgt; i++)
            nfw[i] = 10.0f;
        free(c->wavelength_nm);
        free(c->fwhm_nm);
        c->wavelength_nm = nwl;
        c->fwhm_nm = nfw;
        nwl = nfw = NULL;
        replace_band_data(c, nd, n_tgt);
        nd = NULL;
    }
    free(W);
    free(nd);
    free(nwl);
    free(nfw);
    return rc;
}

int hscl_prep_bands(hscl_cube_t *cube, const char *spec)
{
    if (!cube || !cube->data) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prep_bands: invalid cube");
        return HSCL_E_RANGE;
    }
    if (!spec || !*spec)
        return HSCL_OK;
    if (!cube->wavelength_nm) {
        hscl_set_error(HSCL_E_FORMAT,
                       "hscl_prep_bands: the cube carries no wavelength "
                       "metadata; band resampling is impossible");
        return HSCL_E_FORMAT;
    }

    if (strncmp(spec, "window:", 7) == 0) {
        double a, b;

        if (sscanf(spec + 7, "%lf-%lf", &a, &b) != 2 || b < a) {
            hscl_set_error(HSCL_E_RANGE,
                           "bad band spec <%s>; want window:<first>-<last> "
                           "nm",
                           spec);
            return HSCL_E_RANGE;
        }
        return prep_bands_select(cube, HSCL_ENCODER_BANDS, a, b);
    }
    if (strncmp(spec, "select:", 7) == 0) {
        int n = atoi(spec + 7);

        if (n < 2 || n > 4096) {
            hscl_set_error(HSCL_E_RANGE,
                           "bad band spec <%s>; want select:<n> with "
                           "2 <= n <= 4096",
                           spec);
            return HSCL_E_RANGE;
        }
        return prep_bands_select(cube, n, cube->wavelength_nm[0],
                                 cube->wavelength_nm[cube->bands - 1]);
    }
    if (strncmp(spec, "hyperion", 8) == 0 &&
        (spec[8] == 0 || spec[8] == ':' || spec[8] == ' ')) {
        double start = 400.0;
        const char *p = spec + 8;

        while (*p == ':' || *p == ' ' || *p == '\t')
            p++;
        if (*p)
            start = strtod(p, NULL);
        float *centres = malloc((size_t)HSCL_ENCODER_BANDS * sizeof(float));

        if (!centres) {
            hscl_set_error(HSCL_E_MEM, "out of memory (band grid)");
            return HSCL_E_MEM;
        }
        int rc = hscl_spec_hyperion_grid(start, HSCL_ENCODER_BANDS, centres);

        if (rc == HSCL_OK)
            rc = prep_bands_gaussian(cube, centres, HSCL_ENCODER_BANDS);
        free(centres);
        return rc;
    }
    if (strcmp(spec, "hydice") == 0) {
        return prep_bands_gaussian(cube, hscl_hydice_wavelength_nm,
                                   HSCL_HYDICE_NBANDS);
    }
    hscl_set_error(HSCL_E_RANGE,
                   "unknown band spec <%s>; want window:<a>-<b>, "
                   "select:<n>, hyperion[:<start>] or hydice",
                   spec);
    return HSCL_E_RANGE;
}

/****************************************************************************
 * Tiling
 ****************************************************************************/

/* Mirror padding, numpy "symmetric" mode (the recorded P3 decision):
 * the edge pixel IS duplicated at the boundary - index W maps to W-1,
 * index -1 to 1 - folded with period 2n for deep padding. */
static int reflect_idx(int g, int n)
{
    if (n <= 1)
        return 0;
    if (g < 0)
        g = -g;
    const int period = 2 * n;

    g = ((g % period) + period) % period;
    if (g >= n)
        g = period - 1 - g;
    return g;
}

/* Raised-cosine cross-fade weight of one tile axis. `pos` is the tile
 * origin, `edge` the canvas extent on that axis: a ramp-up applies
 * when a neighbour exists on the left (pos > 0), a ramp-down when one
 * exists on the right (pos + stride < edge, stride = tile - overlap;
 * note pos + tile >= edge does NOT mean "no right neighbour" - the
 * last tiles overflow the canvas into the reflection padding and
 * still cross-fade with their predecessor). The two ramps of adjacent
 * tiles sum to exactly 1 over the overlap. */
static float tile_ramp(int t, int pos, int tile, int overlap, int edge)
{
    if (overlap <= 0)
        return 1.0f;
    if (pos > 0 && t < overlap)
        return (float)(0.5 * (1.0 - cos(HSCL_PI * (t + 0.5) / overlap)));
    if (pos + tile - overlap < edge && t >= tile - overlap)
        return (float)(0.5 * (1.0 + cos(HSCL_PI * (t - (tile - overlap) + 0.5) /
                                        overlap)));
    return 1.0f;
}

int hscl_prep_tile(const hscl_cube_t *cube, int tile, int overlap,
                   hscl_tiles_t **out)
{
    if (!cube || !cube->data || !out || tile <= 0 || overlap < 0 ||
        overlap >= tile) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_prep_tile: invalid arguments (tile %d, overlap "
                       "%d)",
                       tile, overlap);
        return HSCL_E_RANGE;
    }
    const int stride = tile - overlap;
    const int ntx = (cube->width + stride - 1) / stride;
    const int nty = (cube->height + stride - 1) / stride;
    const int n = ntx * nty;
    const int bands = cube->bands;

    hscl_tiles_t *ts = calloc(1, sizeof(*ts));

    if (!ts) {
        hscl_set_error(HSCL_E_MEM, "out of memory (%d tiles)", n);
        return HSCL_E_MEM;
    }
    ts->t = calloc((size_t)n, sizeof(*ts->t));
    if (!ts->t) {
        hscl_set_error(HSCL_E_MEM, "out of memory (%d tile records)", n);
        free(ts);
        return HSCL_E_MEM;
    }
    ts->tile = tile;
    ts->overlap = overlap;
    ts->bands = bands;
    ts->width = cube->width;
    ts->height = cube->height;
    ts->n = n;

    for (int ky = 0; ky < nty; ky++) {
        for (int kx = 0; kx < ntx; kx++) {
            hscl_tile_t *t = &ts->t[ky * ntx + kx];
            const int x0 = kx * stride, y0 = ky * stride;

            t->x0 = x0;
            t->y0 = y0;
            t->data = malloc((size_t)tile * tile * bands * sizeof(float));
            t->weight = malloc((size_t)tile * tile * sizeof(float));
            if (!t->data || !t->weight) {
                hscl_set_error(HSCL_E_MEM, "out of memory (tile)");
                hscl_prep_tiles_free(ts);
                return HSCL_E_MEM;
            }
            for (int ly = 0; ly < tile; ly++) {
                const int sy = reflect_idx(y0 + ly, cube->height);

                for (int lx = 0; lx < tile; lx++) {
                    const int sx = reflect_idx(x0 + lx, cube->width);
                    const float *sp =
                        cube->data + ((size_t)sy * cube->width + sx) * bands;
                    float *dp = t->data + ((size_t)ly * tile + lx) * bands;

                    for (int z = 0; z < bands; z++)
                        dp[z] = sp[z];
                    t->weight[(size_t)ly * tile + lx] =
                        tile_ramp(lx, x0, tile, overlap, cube->width) *
                        tile_ramp(ly, y0, tile, overlap, cube->height);
                }
            }
        }
    }
    *out = ts;
    return HSCL_OK;
}

void hscl_prep_tiles_free(hscl_tiles_t *tiles)
{
    if (!tiles)
        return;
    for (int i = 0; i < tiles->n; i++) {
        free(tiles->t[i].data);
        free(tiles->t[i].weight);
    }
    free(tiles->t);
    free(tiles);
}

int hscl_prep_assemble(const hscl_tiles_t *tiles, float *out)
{
    if (!tiles || !out || tiles->n <= 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prep_assemble: invalid arguments");
        return HSCL_E_RANGE;
    }
    const int stride = tiles->tile - tiles->overlap;
    const int ntx = (tiles->width + stride - 1) / stride;
    const int nty = (tiles->height + stride - 1) / stride;
    const int bands = tiles->bands;

    for (int y = 0; y < tiles->height; y++) {
        const int ky_lo = y >= tiles->tile ? (y - tiles->tile) / stride + 1 : 0;
        const int ky_hi = y / stride < nty - 1 ? y / stride : nty - 1;

        for (int x = 0; x < tiles->width; x++) {
            const int kx_lo =
                x >= tiles->tile ? (x - tiles->tile) / stride + 1 : 0;
            const int kx_hi = x / stride < ntx - 1 ? x / stride : ntx - 1;
            float *op = out + ((size_t)y * tiles->width + x) * bands;
            float den = 0.0f;
            int first = 1;

            for (int ky = ky_lo; ky <= ky_hi; ky++) {
                const int ly = y - ky * stride;

                for (int kx = kx_lo; kx <= kx_hi; kx++) {
                    const hscl_tile_t *t = &tiles->t[ky * ntx + kx];
                    const int lx = x - kx * stride;
                    const float w = t->weight[(size_t)ly * tiles->tile + lx];
                    const float *vp =
                        t->data + ((size_t)ly * tiles->tile + lx) * bands;

                    for (int z = 0; z < bands; z++) {
                        const float v = w * vp[z];

                        if (first)
                            op[z] = v;
                        else
                            op[z] += v;
                    }
                    first = 0;
                    den += w;
                }
            }
            for (int z = 0; z < bands; z++)
                op[z] /= den;
        }
    }
    return HSCL_OK;
}