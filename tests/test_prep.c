/****************************************************************************
 *
 * MODULE:       hscl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 unit-test binary for src/prep.c.
 *               Default: built-in checks (exit 0 on success, otherwise
 *               1 with the failed check on stderr).
 *               --roundtrip W H B TILE OVERLAP OUTFILE
 *                   builds the deterministic test cube
 *                     v(x,y,z) = ((x*7+y*13+z*29) % 1000)/250 - 2
 *                     NaN where (x*3+y*5+z*11) % 23 == 0
 *                   tiles it, assembles it back and writes
 *                     [height*width]   float32 per-pixel weight sums
 *                     [height*width*B] float32 round-trip cube
 *                   to OUTFILE; tests/test_prep.py cross-checks the
 *                   sums against 1 and the round-trip against the cube.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hscl.h"
#include "prep.h"
#include "reader.h"
#include "spectral.h"

static int failures;

static void check(int ok, const char *what)
{
    if (!ok) {
        failures++;
        fprintf(stderr, "FAIL: %s (last error: %s)\n", what, hscl_errmsg());
    }
}

/* Deterministic cube shared with tests/test_prep.py (exact in
 * float32: small integers only). */
static float gen(int x, int y, int z)
{
    if (((x * 3 + y * 5 + z * 11) % 23) == 0)
        return (float)NAN;
    return (float)(((x * 7 + y * 13 + z * 29) % 1000) / 250.0 - 2.0);
}

static hscl_cube_t *make_cube(int w, int h, int b)
{
    hscl_cube_t *c = calloc(1, sizeof(*c));

    c->width = w;
    c->height = h;
    c->bands = b;
    c->data = malloc((size_t)w * h * b * sizeof(float));
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int z = 0; z < b; z++)
                c->data[((size_t)y * w + x) * b + z] = gen(x, y, z);
    return c;
}

/****************************************************************************
 * scale
 ****************************************************************************/

static void test_scale_reflectance(void)
{
    const float in[6] = {10000.0f, 2500.0f, (float)NAN, 0.0f, 1.0f, -5000.0f};
    hscl_cube_t c = {0};

    c.width = 3;
    c.height = 2;
    c.bands = 1;
    c.data = malloc(6 * sizeof(float));
    memcpy(c.data, in, sizeof(in));

    check(hscl_prep_scale(&c, HSCL_SCALE_REFLECTANCE, NULL, NULL) == HSCL_OK,
          "reflectance scale");
    check(c.data[0] == 1.0f, "reflectance 10000 -> 1");
    check(c.data[1] == 0.25f, "reflectance 2500 -> 0.25");
    check(isnan(c.data[2]), "reflectance keeps NaN");
    check(c.data[3] == 0.0f && c.data[4] == 0.0001f, "reflectance small");
    check(c.data[5] == -0.5f, "reflectance negative");

    /* None is a no-op. */
    check(hscl_prep_scale(&c, HSCL_SCALE_NONE, NULL, NULL) == HSCL_OK,
          "scale none");
    check(c.data[0] == 1.0f, "scale none keeps data");
    free(c.data);
}

static void test_scale_minmax(void)
{
    /* v in {0.5, 1.5, 2.5, NaN}: vmin=0.5, vmax=2.5, denom=2.0. */
    const float in[4] = {0.5f, 1.5f, 2.5f, (float)NAN};
    hscl_cube_t c = {0};
    double vmin = 0, vmax = 0;

    c.width = 2;
    c.height = 2;
    c.bands = 1;
    c.data = malloc(4 * sizeof(float));
    memcpy(c.data, in, sizeof(in));

    check(hscl_prep_scale(&c, HSCL_SCALE_MINMAX, &vmin, &vmax) == HSCL_OK,
          "minmax scale");
    check(vmin == 0.5 && vmax == 2.5, "minmax bounds");
    check(c.data[0] == 0.0f, "minmax lo -> 0");
    check(c.data[1] == 0.5f, "minmax mid -> 0.5");
    check(c.data[2] == 1.0f, "minmax hi -> 1");
    check(isnan(c.data[3]), "minmax keeps NaN");

    /* Undo: out = v * (vmax - vmin) + vmin. */
    for (int i = 0; i < 3; i++)
        c.data[i] = c.data[i] * (float)(vmax - vmin) + (float)vmin;
    check(c.data[0] == 0.5f && c.data[1] == 1.5f && c.data[2] == 2.5f,
          "minmax undo");

    /* All-NaN cube fails loudly. */
    float nan4[4];
    double vmin2 = 0, vmax2 = 0;

    for (int i = 0; i < 4; i++)
        nan4[i] = (float)NAN;
    memcpy(c.data, nan4, sizeof(nan4));
    check(hscl_prep_scale(&c, HSCL_SCALE_MINMAX, &vmin2, &vmax2) ==
              HSCL_E_RANGE,
          "minmax all-NaN fails");

    /* Degenerate cube (vmin == vmax) fails loudly. */
    float flat[4] = {7.0f, 7.0f, 7.0f, 7.0f};

    memcpy(c.data, flat, sizeof(flat));
    check(hscl_prep_scale(&c, HSCL_SCALE_MINMAX, &vmin2, &vmax2) ==
              HSCL_E_RANGE,
          "minmax degenerate fails");
    free(c.data);
}

/****************************************************************************
 * gsd
 ****************************************************************************/

static void test_gsd(void)
{
    /* 4x4x1 cube, values x + 10*y, native 10 m, target 20 m -> f = 2,
     * output 2x2 with block means. */
    hscl_cube_t c = {0};

    c.width = 4;
    c.height = 4;
    c.bands = 1;
    c.has_georef = 1;
    c.ew_res = 10.0;
    c.ns_res = 10.0;
    c.north = 100.0;
    c.west = 200.0;
    c.data = malloc(16 * sizeof(float));
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            c.data[y * 4 + x] = (float)(x + 10 * y);

    check(hscl_prep_gsd(&c, 20.0) == HSCL_OK, "gsd f=2");
    check(c.width == 2 && c.height == 2, "gsd output size");
    check(c.data[0] == 5.5f, "gsd block (0,0) mean");  /* 0+1+10+11 */
    check(c.data[1] == 7.5f, "gsd block (1,0) mean");  /* 2+3+12+13 */
    check(c.data[2] == 25.5f, "gsd block (0,1) mean"); /* 20+21+30+31 */
    check(c.data[3] == 27.5f, "gsd block (1,1) mean"); /* 22+23+32+33 */
    check(c.ew_res == 20.0 && c.ns_res == 20.0, "gsd resolutions");
    check(c.north == 100.0 && c.west == 200.0, "gsd origin kept");
    check(c.south == 100.0 - 2 * 20.0, "gsd south extent");
    check(c.east == 200.0 + 2 * 20.0, "gsd east extent");

    /* Finer target: no-op. */
    check(hscl_prep_gsd(&c, 5.0) == HSCL_OK, "gsd finer no-op");
    check(c.width == 2, "gsd no-op keeps size");
    free(c.data);

    /* Odd size: edge blocks average the pixels that exist (5 -> f=2
     * gives a 3x3 grid, last column/row 1 px wide). */
    hscl_cube_t d = {0};

    d.width = 5;
    d.height = 5;
    d.bands = 1;
    d.has_georef = 1;
    d.ew_res = 1.0;
    d.data = calloc(25, sizeof(float));
    for (int i = 0; i < 25; i++)
        d.data[i] = (float)i;
    check(hscl_prep_gsd(&d, 2.0) == HSCL_OK, "gsd odd size");
    check(d.width == 3 && d.height == 3, "gsd odd output size");
    /* Block (2,2) = single pixel 24. */
    check(d.data[8] == 24.0f, "gsd edge block single pixel");
    /* Block (1,0) = pixels (2,0)=2, (3,0)=3, (2,1)=7, (3,1)=8 -> 5. */
    check(d.data[1] == 5.0f, "gsd edge block mean");
    free(d.data);

    /* NaN carries through: a NaN pixel poisons its whole block (per
     * band), other blocks are unaffected. */
    hscl_cube_t e = {0};

    e.width = 4;
    e.height = 4;
    e.bands = 1;
    e.has_georef = 1;
    e.ew_res = 1.0;
    e.data = malloc(16 * sizeof(float));
    for (int i = 0; i < 16; i++)
        e.data[i] = 1.0f;
    e.data[0] = (float)NAN;
    check(hscl_prep_gsd(&e, 2.0) == HSCL_OK, "gsd nan");
    check(isnan(e.data[0]), "gsd nan block");
    check(e.data[1] == 1.0f && e.data[2] == 1.0f && e.data[3] == 1.0f,
          "gsd other blocks clean");
    free(e.data);

    /* Without georeferencing: loud failure. */
    hscl_cube_t f = {0};

    f.width = 2;
    f.height = 2;
    f.bands = 1;
    f.data = malloc(4 * sizeof(float));
    check(hscl_prep_gsd(&f, 2.0) == HSCL_E_RANGE, "gsd needs georef");
    free(f.data);
}

/****************************************************************************
 * bands
 ****************************************************************************/

static void test_bands_select(void)
{
    /* 9 bands, wl 400..480 step 10, fwhm 10; select:4 -> rint of
     * linspace(0, 8, 4) = 0, 3, 5, 8. */
    hscl_cube_t c = {0};
    int nb = 9;

    c.width = 2;
    c.height = 2;
    c.bands = nb;
    c.data = malloc(4 * nb * sizeof(float));
    c.wavelength_nm = malloc(nb * sizeof(float));
    c.fwhm_nm = malloc(nb * sizeof(float));
    for (int z = 0; z < nb; z++) {
        c.wavelength_nm[z] = (float)(400 + 10 * z);
        c.fwhm_nm[z] = 10.0f + (float)z;
    }
    for (int y = 0; y < 2; y++)
        for (int x = 0; x < 2; x++)
            for (int z = 0; z < nb; z++)
                c.data[((size_t)y * 2 + x) * nb + z] = (float)(100 * z + x);

    check(hscl_prep_bands(&c, "select:4") == HSCL_OK, "select:4");
    check(c.bands == 4, "select band count");
    check(c.wavelength_nm[0] == 400.0f && c.wavelength_nm[1] == 430.0f &&
              c.wavelength_nm[2] == 450.0f && c.wavelength_nm[3] == 480.0f,
          "select wavelengths follow");
    check(c.fwhm_nm[0] == 10.0f && c.fwhm_nm[1] == 13.0f &&
              c.fwhm_nm[2] == 15.0f && c.fwhm_nm[3] == 18.0f,
          "select fwhm follows");
    /* One-hot: data[i] = 100*idx + x. */
    for (int x = 0; x < 2; x++) {
        check(c.data[(0 * 2 + x) * 4 + 0] == (float)(0 + x), "select idx 0");
        check(c.data[(0 * 2 + x) * 4 + 1] == (float)(300 + x), "select idx 3");
        check(c.data[(0 * 2 + x) * 4 + 2] == (float)(500 + x), "select idx 5");
        check(c.data[(0 * 2 + x) * 4 + 3] == (float)(800 + x), "select idx 8");
    }
    free(c.data);
    free(c.wavelength_nm);
    free(c.fwhm_nm);
}

static void test_bands_window(void)
{
    /* 13 bands, wl 380..500 step 10; window 400-480 selects indices
     * 2..10 (9 bands); 100 outputs impossible -> but the window mode
     * fixes 100 outputs, so use a wide-enough synthetic case via the
     * spectral layer instead; here only the parse + wiring with a
     * small n_out is exercised through select:. The window path with
     * 100 outputs needs >= 100 selected bands - check the failure
     * mode instead. */
    hscl_cube_t c = {0};
    int nb = 13;

    c.width = 1;
    c.height = 1;
    c.bands = nb;
    c.data = calloc(nb, sizeof(float));
    c.wavelength_nm = malloc(nb * sizeof(float));
    for (int z = 0; z < nb; z++)
        c.wavelength_nm[z] = (float)(380 + 10 * z);

    check(hscl_prep_bands(&c, "window:400-480") == HSCL_E_RANGE,
          "window too narrow fails (9 < 100)");
    check(strstr(hscl_errmsg(), "too narrow") != NULL, "window message");
    check(hscl_prep_bands(&c, "window:900-910") == HSCL_E_RANGE,
          "window empty fails");
    check(hscl_prep_bands(&c, "window:abc") == HSCL_E_RANGE,
          "window parse fails");
    free(c.data);
    free(c.wavelength_nm);
}

static void test_bands_gaussian(void)
{
    /* Cube covering 400..1000 nm (61 bands step 10, fwhm 5) resampled
     * onto the hyperion:400 grid (426.82..1406.84): the grid reaches
     * beyond the coverage -> loud failure. A cube up to 1500 nm
     * succeeds with 100 bands and fwhm 10. */
    hscl_cube_t c = {0};
    int nb = 61;

    c.width = 1;
    c.height = 1;
    c.bands = nb;
    c.data = calloc(nb, sizeof(float));
    c.wavelength_nm = malloc(nb * sizeof(float));
    c.fwhm_nm = malloc(nb * sizeof(float));
    for (int z = 0; z < nb; z++) {
        c.wavelength_nm[z] = (float)(400 + 10 * z);
        c.fwhm_nm[z] = 5.0f;
    }
    check(hscl_prep_bands(&c, "hyperion") == HSCL_E_RANGE,
          "hyperion coverage failure");
    check(strstr(hscl_errmsg(), "outside") != NULL, "hyperion message");

    /* Widen the cube to 1500 nm. */
    free(c.data);
    free(c.wavelength_nm);
    free(c.fwhm_nm);
    nb = 111;
    c.bands = nb;
    c.data = calloc(nb, sizeof(float));
    c.wavelength_nm = malloc(nb * sizeof(float));
    c.fwhm_nm = malloc(nb * sizeof(float));
    for (int z = 0; z < nb; z++) {
        c.wavelength_nm[z] = (float)(400 + 10 * z);
        c.fwhm_nm[z] = 5.0f;
        c.data[z] = 1.0f; /* flat spectrum */
    }
    check(hscl_prep_bands(&c, "hyperion:400") == HSCL_OK, "hyperion ok");
    check(c.bands == 100, "hyperion band count");
    check(fabs(c.wavelength_nm[0] - 426.82f) < 0.01f, "hyperion first");
    check(c.fwhm_nm[0] == 10.0f, "hyperion nominal fwhm");
    check(fabs(c.data[0] - 1.0f) < 1e-6f, "hyperion flat preserved");
    /* hydice needs up to 2473.16 nm -> still out of coverage. */
    check(hscl_prep_bands(&c, "hydice") == HSCL_E_RANGE, "hydice coverage");
    /* Unknown spec: loud failure while metadata is still there. */
    check(hscl_prep_bands(&c, "bogus") == HSCL_E_RANGE, "bogus spec fails");

    /* No wavelength metadata: loud failure for any resampling. */
    free(c.fwhm_nm);
    c.fwhm_nm = NULL;
    free(c.wavelength_nm);
    c.wavelength_nm = NULL;
    check(hscl_prep_bands(&c, "select:4") == HSCL_E_FORMAT,
          "no metadata fails");
    /* Empty spec is a no-op. */
    check(hscl_prep_bands(&c, "") == HSCL_OK, "empty spec no-op");
    check(hscl_prep_bands(&c, NULL) == HSCL_OK, "NULL spec no-op");
    free(c.data);
}

/****************************************************************************
 * tiling
 ****************************************************************************/

static void test_tile_grid(void)
{
    /* 100x100x2 cube, tile 64 overlap 48 -> stride 16,
     * ntx = nty = ceil(100/16) = 7, n = 49. */
    hscl_cube_t *c = make_cube(100, 100, 2);
    hscl_tiles_t *ts = NULL;

    check(hscl_prep_tile(c, 64, 48, &ts) == HSCL_OK, "tile ok");
    check(ts->n == 49, "tile count");
    check(ts->t[0].x0 == 0 && ts->t[0].y0 == 0, "tile origin");
    check(ts->t[1].x0 == 16, "tile stride x");
    check(ts->t[48].x0 == 96 && ts->t[48].y0 == 96, "tile last");

    /* Interior tile (1,0) at x0=16, y0=0: data matches the cube. */
    const hscl_tile_t *t = &ts->t[1];

    check(t->data[(3 * 64 + 5) * 2 + 1] == gen(21, 3, 1), "tile interior");

    /* Right-edge tile (6,0) at x0=96: lx=4 -> x=100 mirrors to 99,
     * lx=5 -> 101 mirrors to 98 (numpy "symmetric": the edge pixel is
     * duplicated at the boundary, x >= W maps to 2W-1-x). */
    t = &ts->t[6];

    check(t->data[(0 * 64 + 0) * 2 + 0] == gen(96, 0, 0), "tile real 96");
    check(t->data[(0 * 64 + 3) * 2 + 0] == gen(99, 0, 0), "tile real 99");
    check(t->data[(0 * 64 + 4) * 2 + 0] == gen(99, 0, 0), "tile reflect 100");
    check(t->data[(0 * 64 + 5) * 2 + 0] == gen(98, 0, 0), "tile reflect 101");

    /* Left-edge tile (0,0) at pos 0: no ramp-up (no left neighbour),
     * ramp-down over its last `overlap` columns. Tile (1,0) at pos 16
     * ramps up over its first `overlap` columns; the two ramps sum to
     * 1 over the overlap. */
    t = &ts->t[0];

    check(t->weight[0] == 1.0f, "left tile flat at canvas edge");
    check(t->weight[15] == 1.0f, "left tile flat before ramp-down");
    check(t->weight[16] < 1.0f && t->weight[16] > 0.0f,
          "left tile ramp-down starts");
    {
        const hscl_tile_t *t1 = &ts->t[1];
        double worst = 0.0;

        for (int i = 0; i < 48; i++) {
            /* x = 16+i covered by tile0 at lx=16+i and tile1 at
             * lx=i; the two weights must sum to 1. */
            double s = (double)t->weight[16 + i] + (double)t1->weight[i];

            if (fabs(s - 1.0) > worst)
                worst = fabs(s - 1.0);
        }
        check(worst < 1e-6, "cross-fade weights sum to 1");
    }

    /* overlap = 0: no overlaps, all weights 1, ntx = 2. */
    hscl_tiles_t *t0 = NULL;

    check(hscl_prep_tile(c, 64, 0, &t0) == HSCL_OK, "tile overlap 0");
    check(t0->n == 4, "tile overlap 0 count");
    int all_one = 1;

    for (int i = 0; i < t0->n; i++)
        for (int j = 0; j < 64 * 64; j++)
            all_one &= (t0->t[i].weight[j] == 1.0f);
    check(all_one, "tile overlap 0 weights");
    hscl_prep_tiles_free(t0);

    /* Invalid arguments. */
    check(hscl_prep_tile(c, 64, 64, &ts) == HSCL_E_RANGE, "overlap == tile");
    check(hscl_prep_tile(c, 0, 0, &ts) == HSCL_E_RANGE, "tile 0");
    hscl_prep_tiles_free(ts);
    free(c->data);
    free(c);
}

/* Regression: the last tiles overflow the canvas into the reflection
 * padding, and the second-to-last tile still cross-fades with them.
 * 37x23 cube, tile 16 overlap 4 -> stride 12, tiles at x0 = 0,12,24,36;
 * the tile at x0=24 reaches past the edge (40 > 37) yet must ramp down
 * into its right neighbour at x0=36. */
static void test_tile_tail_crossfade(void)
{
    hscl_cube_t *c = make_cube(37, 23, 2);
    hscl_tiles_t *ts = NULL;

    check(hscl_prep_tile(c, 16, 4, &ts) == HSCL_OK, "tail tile ok");
    check(ts->n == 8, "tail tile count"); /* 4 x 2 */

    const hscl_tile_t *t2 = &ts->t[2]; /* x0=24, y0=0 */
    const hscl_tile_t *t3 = &ts->t[3]; /* x0=36, y0=0 */

    check(t2->weight[11] == 1.0f, "tail: flat before ramp-down");
    check(t2->weight[12] < 1.0f && t2->weight[12] > 0.9f,
          "tail: ramp-down starts at lx=12");
    check(t3->weight[0] > 0.0f && t3->weight[0] < 0.1f,
          "tail: ramp-up starts at lx=0");
    {
        int flat = 1;

        for (int t = 4; t < 16; t++)
            flat &= (t3->weight[t] == 1.0f);
        check(flat, "tail: last tile flat on the right");
    }
    {
        double worst = 0.0;

        for (int i = 0; i < 4; i++) {
            double s = (double)t2->weight[12 + i] + (double)t3->weight[i];

            if (fabs(s - 1.0) > worst)
                worst = fabs(s - 1.0);
        }
        check(worst < 1e-6, "tail: cross-fade sums to 1");
    }

    /* Full canvas: every pixel's weights sum to 1 (overlap <= tile/2
     * -> at most two tiles per pixel, tails included). */
    {
        const int stride = 12, ntx = 4, nty = 2;
        double worst = 0.0;

        for (int y = 0; y < 23; y++) {
            for (int x = 0; x < 37; x++) {
                const int kx_lo = x >= 16 ? (x - 16) / stride + 1 : 0;
                const int ky_lo = y >= 16 ? (y - 16) / stride + 1 : 0;
                const int kx_hi = x / stride < ntx - 1 ? x / stride : ntx - 1;
                const int ky_hi = y / stride < nty - 1 ? y / stride : nty - 1;
                double den = 0.0;

                for (int ky = ky_lo; ky <= ky_hi; ky++)
                    for (int kx = kx_lo; kx <= kx_hi; kx++)
                        den += ts->t[ky * ntx + kx]
                                   .weight[(size_t)(y - ky * stride) * 16 +
                                           (x - kx * stride)];
                if (fabs(den - 1.0) > worst)
                    worst = fabs(den - 1.0);
            }
        }
        check(worst < 1e-5, "tail: canvas weights sum to 1");
    }
    hscl_prep_tiles_free(ts);
    free(c->data);
    free(c);
}

static void test_assemble_roundtrip(void)
{
    /* Small cube, tile 8 overlap 4 -> stride 4, 5x5 pixels. */
    hscl_cube_t *c = make_cube(5, 5, 1);
    hscl_tiles_t *ts = NULL;
    float *out = calloc(25, sizeof(float));

    check(hscl_prep_tile(c, 8, 4, &ts) == HSCL_OK, "roundtrip tile");
    check(ts->n == 4, "roundtrip tile count"); /* ceil(5/4)^2 */
    check(hscl_prep_assemble(ts, out) == HSCL_OK, "roundtrip assemble");

    for (int y = 0; y < 5 && failures == 0; y++) {
        for (int x = 0; x < 5; x++) {
            const float v = c->data[y * 5 + x];
            const float o = out[y * 5 + x];

            if (isnan(v))
                check(isnan(o), "roundtrip NaN stays NaN");
            else
                check(fabs(o - v) <= 1e-5f * fmaxf(1.0f, fabs(v)),
                      "roundtrip value");
        }
    }
    free(out);
    hscl_prep_tiles_free(ts);
    free(c->data);
    free(c);
}

/****************************************************************************
 * --pipeline mode: GRASS read -> bands -> scale, raw float32 out.
 * Integration test against the P0.4 goldens (tests/test_reader.py):
 *   select:191 + reflectance+minmax == denoise_in.npy
 *   window:400-1390 + reflectance   == expeSiteAlpha400_input.npy
 ****************************************************************************/

static int emit_pipeline(int argc, char **argv)
{
    /* --pipeline MAP LOCATION X0 Y0 W H BANDSPEC SCALE OUTFILE;
     * SCALE is one or more stages joined by '+', e.g.
     * "reflectance+minmax" (the denoise golden chain). */
    if (argc != 11) {
        fprintf(stderr, "usage: --pipeline MAP LOCATION X0 Y0 W H "
                        "BANDSPEC SCALE OUTFILE\n");
        return 2;
    }
    hscl_read_opts opts;
    hscl_cube_t *cube = NULL;
    FILE *f;

    hscl_read_opts_default(&opts);
    opts.grass_map = argv[2];
    opts.grass_location = argv[3];
    opts.has_window = 1;
    opts.x0 = atoi(argv[4]);
    opts.y0 = atoi(argv[5]);
    opts.w = atoi(argv[6]);
    opts.h = atoi(argv[7]);

    if (hscl_cube_read_file(NULL, &opts, &cube) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        return 1;
    }
    int rc = hscl_prep_bands(cube, argv[8]);

    if (rc == HSCL_OK) {
        char spec[64];
        double vmin = 0, vmax = 0;
        int bounds = 0;

        if (strlen(argv[9]) >= sizeof(spec)) {
            fprintf(stderr, "bad scale <%s>\n", argv[9]);
            hscl_cube_free(cube);
            return 2;
        }
        strcpy(spec, argv[9]);
        for (char *tok = strtok(spec, "+"); tok; tok = strtok(NULL, "+")) {
            int mode;
            double *lo = NULL, *hi = NULL;

            if (strcmp(tok, "reflectance") == 0)
                mode = HSCL_SCALE_REFLECTANCE;
            else if (strcmp(tok, "minmax") == 0) {
                mode = HSCL_SCALE_MINMAX;
                lo = &vmin;
                hi = &vmax;
            }
            else if (strcmp(tok, "none") == 0) {
                mode = HSCL_SCALE_NONE;
            }
            else {
                fprintf(stderr, "bad scale stage <%s>\n", tok);
                hscl_cube_free(cube);
                return 2;
            }
            rc = hscl_prep_scale(cube, mode, lo, hi);
            if (rc != HSCL_OK)
                break;
            if (lo)
                bounds = 1;
        }
        if (rc == HSCL_OK && bounds)
            /* %.17g: the exact double of the float32-exact bound, so
             * the driver can compare it with the manifest bitwise. */
            printf("vmin %.17g\nvmax %.17g\n", vmin, vmax);
    }
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        hscl_cube_free(cube);
        return 1;
    }
    f = fopen(argv[10], "wb");

    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[10]);
        hscl_cube_free(cube);
        return 1;
    }
    fwrite(cube->data, sizeof(float),
           (size_t)cube->width * cube->height * cube->bands, f);
    fclose(f);
    printf("code 0\n");
    printf("dims %d %d %d\n", cube->width, cube->height, cube->bands);
    hscl_cube_free(cube);
    return 0;
}

/****************************************************************************
 * --roundtrip emit mode
 ****************************************************************************/

static int emit_roundtrip(int argc, char **argv)
{
    if (argc != 8) {
        fprintf(stderr, "usage: --roundtrip W H B TILE OVERLAP OUTFILE\n");
        return 2;
    }
    const int w = atoi(argv[2]), h = atoi(argv[3]), b = atoi(argv[4]);
    const int tile = atoi(argv[5]), overlap = atoi(argv[6]);
    const char *outpath = argv[7];
    hscl_cube_t *c = make_cube(w, h, b);
    hscl_tiles_t *ts = NULL;
    FILE *f;

    if (hscl_prep_tile(c, tile, overlap, &ts) != HSCL_OK) {
        fprintf(stderr, "%s\n", hscl_errmsg());
        return 1;
    }
    float *rt = calloc((size_t)w * h * b, sizeof(float));
    float *wsum = calloc((size_t)w * h, sizeof(float));
    const int stride = tile - overlap;
    const int ntx = (w + stride - 1) / stride;

    if (!rt || !wsum) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    if (hscl_prep_assemble(ts, rt) != HSCL_OK) {
        fprintf(stderr, "%s\n", hscl_errmsg());
        return 1;
    }
    /* Per-pixel weight sums with the same covering-tile logic as
     * hscl_prep_assemble(). */
    for (int y = 0; y < h; y++) {
        const int ky_lo = y >= tile ? (y - tile) / stride + 1 : 0;
        const int ky_hi = y / stride;

        for (int x = 0; x < w; x++) {
            const int kx_lo = x >= tile ? (x - tile) / stride + 1 : 0;
            const int kx_hi = x / stride;
            float den = 0.0f;

            for (int ky = ky_lo; ky <= ky_hi; ky++)
                for (int kx = kx_lo; kx <= kx_hi; kx++)
                    den += ts->t[ky * ntx + kx]
                               .weight[(size_t)(y - ky * stride) * tile +
                                       (x - kx * stride)];
            wsum[(size_t)y * w + x] = den;
        }
    }
    f = fopen(outpath, "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", outpath);
        return 1;
    }
    fwrite(wsum, sizeof(float), (size_t)w * h, f);
    fwrite(rt, sizeof(float), (size_t)w * h * b, f);
    fclose(f);
    free(rt);
    free(wsum);
    hscl_prep_tiles_free(ts);
    free(c->data);
    free(c);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "--roundtrip") == 0)
        return emit_roundtrip(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "--pipeline") == 0)
        return emit_pipeline(argc, argv);

    test_scale_reflectance();
    test_scale_minmax();
    test_gsd();
    test_bands_select();
    test_bands_window();
    test_bands_gaussian();
    test_tile_grid();
    test_tile_tail_crossfade();
    test_assemble_roundtrip();

    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("test_prep: all checks passed\n");
    return 0;
}