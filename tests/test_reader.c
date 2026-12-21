/****************************************************************************
 *
 * MODULE:       hscl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 unit-test binary for src/reader.c:
 *                 --mk-envi PATH W H B
 *                     write an ENVI BSQ float32 fixture (+ .hdr with
 *                     wavelengths/FWHMs; NaN where
 *                     (x*3+y*5+z*11) % 23 == 0)
 *                 --mk-gtiff PATH W H B
 *                     write a GeoTIFF float32 fixture (north-up
 *                     geotransform, nodata -9999 where
 *                     (x+y+z) % 29 == 3, raw NaN where
 *                     (x+y+z) % 31 == 7, WAVELENGTH metadata)
 *                 --file PATH [X0 Y0 W H]
 *                     hscl_cube_read_file() through GDAL, then dump:
 *                       code 0
 *                       dims W H B
 *                       georef HAS north south east west ew ns proj
 *                              zone top bottom tb
 *                       wavelength N | 0
 *                       <N floats>
 *                       fwhm N | 0
 *                       <N floats>
 *                       source TEXT
 *                       DATA
 *                       <raw float32 [y][x][z]>
 *                     On failure: "code <rc>" on stdout, the library
 *                     message on stderr, exit 1.
 *                 --grass MAP LOCATION X0 Y0 W H
 *                     same dump through the raster3d backend.
 *               tests/test_reader.py drives this and compares against
 *               numpy (fixtures) and the golden expeSiteAlpha window (GRASS).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gdal.h"
#include "hscl.h"
#include "reader.h"

static void gdal_quiet(CPLErr eErr, CPLErrorNum num, const char *msg)
{
    (void)eErr;
    (void)num;
    (void)msg; /* fixture creation must not pollute the driver's stderr */
}

/* Same deterministic cube as tests/test_prep.c. */
static float gen(int x, int y, int z)
{
    if (((x * 3 + y * 5 + z * 11) % 23) == 0)
        return (float)NAN;
    return (float)(((x * 7 + y * 13 + z * 29) % 1000) / 250.0 - 2.0);
}

static void dump(const hscl_cube_t *c)
{
    int i;

    printf("code 0\n");
    printf("dims %d %d %d\n", c->width, c->height, c->bands);
    printf("georef %d %.17g %.17g %.17g %.17g %.17g %.17g %d %d %.17g %.17g "
           "%.17g\n",
           c->has_georef, c->north, c->south, c->east, c->west, c->ew_res,
           c->ns_res, c->proj, c->zone, c->top, c->bottom, c->tb_res);
    printf("wavelength %d\n", c->wavelength_nm ? c->bands : 0);
    if (c->wavelength_nm)
        for (i = 0; i < c->bands; i++)
            printf("%.9g\n", c->wavelength_nm[i]);
    printf("fwhm %d\n", c->fwhm_nm ? c->bands : 0);
    if (c->fwhm_nm)
        for (i = 0; i < c->bands; i++)
            printf("%.9g\n", c->fwhm_nm[i]);
    printf("source %s\n", c->source);
    printf("DATA\n");
    fflush(stdout);
    fwrite(c->data, sizeof(float), (size_t)c->width * c->height * c->bands,
           stdout);
    fflush(stdout);
}

static int fail(int rc)
{
    printf("code %d\n", rc);
    fprintf(stderr, "%s\n", hscl_errmsg());
    return 1;
}

/****************************************************************************
 * Fixtures
 ****************************************************************************/

static int mk_envi(const char *path, int w, int h, int b)
{
    char hdr[1024];
    FILE *f;
    float *plane;

    CPLSetErrorHandler(gdal_quiet);
    GDALAllRegister();

    snprintf(hdr, sizeof(hdr), "%s.hdr", path);
    /* The data file: ENVI BSQ float32, band planes on disk. */
    f = fopen(path, "wb");

    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    plane = malloc((size_t)w * h * sizeof(float));
    for (int z = 0; z < b; z++) {
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                plane[(size_t)y * w + x] = gen(x, y, z);
        fwrite(plane, sizeof(float), (size_t)w * h, f);
    }
    fclose(f);

    f = fopen(hdr, "w");

    if (!f) {
        fprintf(stderr, "cannot open %s\n", hdr);
        free(plane);
        return 1;
    }
    fprintf(f, "ENVI\n");
    fprintf(f, "description = {hscl reader fixture}\n");
    fprintf(f, "samples = %d\n", w);
    fprintf(f, "lines = %d\n", h);
    fprintf(f, "bands = %d\n", b);
    fprintf(f, "header offset = 0\n");
    fprintf(f, "file type = ENVI Standard\n");
    fprintf(f, "data type = 4\n"); /* 32-bit float */
    fprintf(f, "interleave = bsq\n");
    fprintf(f, "byte order = 0\n");
    fprintf(f, "wavelength = {");
    for (int z = 0; z < b; z++)
        fprintf(f, "%s%.1f", z ? ", " : "", 400.0 + 10.0 * z);
    fprintf(f, "}\n");
    fprintf(f, "fwhm = {");
    for (int z = 0; z < b; z++)
        fprintf(f, "%s%.1f", z ? ", " : "", 10.0);
    fprintf(f, "}\n");
    fclose(f);
    free(plane);
    return 0;
}

static int mk_gtiff(const char *path, int w, int h, int b)
{
    CPLSetErrorHandler(gdal_quiet);
    GDALAllRegister();
    GDALDriverH drv = GDALGetDriverByName("GTiff");
    double gt[6] = {500000.0, 10.0, 0.0, 4000000.0, 0.0, -10.0};
    float *row;
    char wlbuf[4096];
    char *md[2];
    GDALDatasetH ds = GDALCreate(drv, path, w, h, b, GDT_Float32, NULL);

    if (!ds) {
        fprintf(stderr, "GDALCreate failed\n");
        return 1;
    }
    GDALSetGeoTransform(ds, gt);
    row = malloc((size_t)w * sizeof(float));

    for (int z = 0; z < b; z++) {
        GDALRasterBandH band = GDALGetRasterBand(ds, z + 1);

        GDALSetRasterNoDataValue(band, -9999.0);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const int s = x + y + z;

                if ((s % 29) == 3)
                    row[x] = -9999.0f; /* nodata sentinel */
                else if ((s % 31) == 7)
                    row[x] = (float)NAN; /* raw NaN passthrough */
                else
                    row[x] = gen(x, y, z);
            }
            if (GDALRasterIO(band, GF_Write, 0, y, w, 1, row, w, 1, GDT_Float32,
                             0, 0) != CE_None) {
                fprintf(stderr, "GDALRasterIO write failed at y=%d\n", y);
                GDALClose(ds);
                free(row);
                return 1;
            }
        }
    }
    /* WAVELENGTH metadata on band 1 (dataset-level items are read too,
     * but the band-1 item is the documented GDAL convention). */
    {
        size_t n = (size_t)snprintf(wlbuf, sizeof(wlbuf), "WAVELENGTH=");
        for (int z = 0; z < b && n + 16 < sizeof(wlbuf); z++)
            n += (size_t)snprintf(wlbuf + n, sizeof(wlbuf) - n, "%s%.1f",
                                  z ? "," : "", 400.0 + 10.0 * z);
        md[0] = wlbuf;
        md[1] = NULL;
        GDALSetMetadata(GDALGetRasterBand(ds, 1), md, NULL);
    }
    GDALClose(ds);
    free(row);
    return 0;
}

/****************************************************************************
 * Read modes
 ****************************************************************************/

static int do_file(int argc, char **argv)
{
    hscl_read_opts opts;
    hscl_cube_t *cube = NULL;
    int rc;

    if (argc < 3 || argc > 7) {
        fprintf(stderr, "usage: --file PATH [X0 Y0 W H]\n");
        return 2;
    }
    hscl_read_opts_default(&opts);
    if (argc == 7) {
        opts.has_window = 1;
        opts.x0 = atoi(argv[3]);
        opts.y0 = atoi(argv[4]);
        opts.w = atoi(argv[5]);
        opts.h = atoi(argv[6]);
    }
    rc = hscl_cube_read_file(argv[2], &opts, &cube);
    if (rc != HSCL_OK)
        return fail(rc);
    dump(cube);
    hscl_cube_free(cube);
    return 0;
}

static int do_grass(int argc, char **argv)
{
    hscl_read_opts opts;
    hscl_cube_t *cube = NULL;
    int rc;

    if (argc != 8) {
        fprintf(stderr, "usage: --grass MAP LOCATION X0 Y0 W H\n");
        return 2;
    }
    hscl_read_opts_default(&opts);
    opts.grass_map = argv[2];
    opts.grass_location = argv[3];
    opts.has_window = 1;
    opts.x0 = atoi(argv[4]);
    opts.y0 = atoi(argv[5]);
    opts.w = atoi(argv[6]);
    opts.h = atoi(argv[7]);
    rc = hscl_cube_read_file(NULL, &opts, &cube);
    if (rc != HSCL_OK)
        return fail(rc);
    dump(cube);
    hscl_cube_free(cube);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2) {
        if (strcmp(argv[1], "--mk-envi") == 0 && argc == 6)
            return mk_envi(argv[2], atoi(argv[3]), atoi(argv[4]),
                           atoi(argv[5]));
        if (strcmp(argv[1], "--mk-gtiff") == 0 && argc == 6)
            return mk_gtiff(argv[2], atoi(argv[3]), atoi(argv[4]),
                            atoi(argv[5]));
        if (strcmp(argv[1], "--file") == 0)
            return do_file(argc, argv);
        if (strcmp(argv[1], "--grass") == 0)
            return do_grass(argc, argv);
    }
    fprintf(stderr,
            "usage: %s --mk-envi P W H B | --mk-gtiff P W H B | "
            "--file P [X0 Y0 W H] | --grass MAP LOC X0 Y0 W H\n",
            argv[0]);
    return 2;
}