/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P6 unit-test binary: runs the feature pipeline
 *               (src/features.c) on a raw [H, W, 100] float32 cube
 *               (HWC, NaN = nodata), writes the products (.npy / JSON /
 *               GeoTIFF) into OUTDIR and dumps every in-memory product
 *               as a raw .bin for the numpy cross-check driver
 *               (tests/test_features.py):
 *
 *                 test_features --run SPAT_CKPT SPEC_CKPT H W CUBE OUTDIR
 *                               [--profile P] [--precision fp32|fp16]
 *                               [--overlap N] [--pca K] [--batch N]
 *                               [--nodata V] [--no-spat] [--no-spec]
 *                               [--gsd G] [--georef]
 *                 test_features --dump-tif FILE PREFIX
 *
 *               --run prints "code 0" plus a "meta" line (geometry,
 *               product shapes, georeferencing); --dump-tif reads a
 *               GeoTIFF back through GDAL (the test venv has no GDAL
 *               bindings) and writes each band as PREFIX.bNNNN.bin.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"
#include "feat.h"
#include "ocl.h"
#include "pth.h"
#include "reader.h"
#include "spat.h"
#include "spec.h"

#include "gdal.h"

static int write_file_f(const char *path, const float *data, size_t n)
{
    FILE *f = fopen(path, "wb");

    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    if (n > 0 && fwrite(data, sizeof(float), n, f) != n) {
        fprintf(stderr, "short write on %s\n", path);
        fclose(f);
        return 1;
    }
    fclose(f);
    return 0;
}

static int write_file_i32(const char *path, const int *data, size_t n)
{
    FILE *f = fopen(path, "wb");

    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    if (n > 0 && fwrite(data, sizeof(int), n, f) != n) {
        fprintf(stderr, "short write on %s\n", path);
        fclose(f);
        return 1;
    }
    fclose(f);
    return 0;
}

/* --dump-tif FILE PREFIX: GeoTIFF read-back through GDAL. Prints the
 * geometry, the geotransform, the per-band nodata and the metadata,
 * and writes each band as PREFIX.bNNNN.bin (float32, row-major). */
static int mode_dump_tif(const char *file, const char *prefix)
{
    GDALDatasetH ds;
    GDALRasterBandH band;
    double gt[6];
    double nodata;
    int ok, b, cols, rows, bands, rc = 0;
    char path[1024];
    float *buf;

    GDALAllRegister();
    ds = GDALOpenEx(file, GDAL_OF_READONLY, NULL, NULL, NULL);
    if (!ds) {
        printf("code %d\n", HSCL_E_IO);
        fprintf(stderr, "GDAL cannot open %s\n", file);
        return 1;
    }
    cols = GDALGetRasterXSize(ds);
    rows = GDALGetRasterYSize(ds);
    bands = GDALGetRasterCount(ds);
    GDALGetGeoTransform(ds, gt);
    printf("code 0\nsize %d %d %d\n", cols, rows, bands);
    printf("gt %.17g %.17g %.17g %.17g %.17g %.17g\n", gt[0], gt[1], gt[2],
           gt[3], gt[4], gt[5]);
    for (b = 0; b < bands; b++) {
        band = GDALGetRasterBand(ds, b + 1);
        nodata = GDALGetRasterNoDataValue(band, &ok);
        printf("nodata %d %.17g\n", b + 1, ok ? nodata : (double)NAN);
    }
    printf("source %s\n", GDALGetMetadataItem(ds, "HSCL_SOURCE", NULL)
                              ? GDALGetMetadataItem(ds, "HSCL_SOURCE", NULL)
                              : "");
    printf("bandspec %s\n", GDALGetMetadataItem(ds, "HSCL_BANDS", NULL)
                                ? GDALGetMetadataItem(ds, "HSCL_BANDS", NULL)
                                : "");

    buf = malloc((size_t)cols * rows * sizeof(float));
    if (!buf) {
        GDALClose(ds);
        return 1;
    }
    for (b = 0; b < bands && rc == 0; b++) {
        band = GDALGetRasterBand(ds, b + 1);

        snprintf(path, sizeof(path), "%s.b%04d.bin", prefix, b);
        if (GDALRasterIO(band, GF_Read, 0, 0, cols, rows, buf, cols, rows,
                         GDT_Float32, 0, 0) != CE_None) {
            fprintf(stderr, "GDAL cannot read band %d of %s\n", b + 1, file);
            rc = 1;
            break;
        }
        rc = write_file_f(path, buf, (size_t)cols * rows);
    }
    free(buf);
    GDALClose(ds);
    return rc;
}

int main(int argc, char **argv)
{
    const char *spat_ckpt = NULL, *spec_ckpt = NULL;
    const char *cube_path = NULL, *outdir = NULL;
    const char *profile = NULL, *precision = NULL, *bandspec = NULL;
    const char *tif_file = NULL, *tif_prefix = NULL;
    int H = 0, W = 0, overlap = 0, pca_k = 0, batch = 0;
    int use_spat = 1, use_spec = 1, georef = 0;
    int dump_tif = 0;
    double gsd = 0.0, nodata = NAN;
    struct hscl_ocl ocl;
    struct pth_file *pf_spat = NULL, *pf_spec = NULL;
    struct hscl_spat *spat = NULL;
    struct hscl_spec *spec = NULL;
    hscl_cube_t cube;
    hscl_feat_opts_t opts;
    hscl_feat_result_t *f = NULL;
    char path[1024];
    char p_spat[1024], p_spec[1024], p_fused[1024], p_json[1024], p_tif[1024];
    int i, rc = 1;
    long cube_bytes;
    FILE *fp;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--run") == 0 && i + 5 <= argc) {
            spat_ckpt = argv[++i];
            spec_ckpt = argv[++i];
            H = atoi(argv[++i]);
            W = atoi(argv[++i]);
            cube_path = argv[++i];
            outdir = argv[++i];
        }
        else if (strcmp(argv[i], "--dump-tif") == 0 && i + 2 <= argc) {
            dump_tif = 1;
            tif_file = argv[++i];
            tif_prefix = argv[++i];
        }
        else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc)
            profile = argv[++i];
        else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc)
            precision = argv[++i];
        else if (strcmp(argv[i], "--overlap") == 0 && i + 1 < argc)
            overlap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pca") == 0 && i + 1 < argc)
            pca_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc)
            batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--nodata") == 0 && i + 1 < argc)
            nodata = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--gsd") == 0 && i + 1 < argc)
            gsd = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--bands") == 0 && i + 1 < argc)
            bandspec = argv[++i];
        else if (strcmp(argv[i], "--no-spat") == 0)
            use_spat = 0;
        else if (strcmp(argv[i], "--no-spec") == 0)
            use_spec = 0;
        else if (strcmp(argv[i], "--georef") == 0)
            georef = 1;
        else {
            fprintf(stderr,
                    "usage: test_features --run SPAT_CKPT SPEC_CKPT H W "
                    "CUBE OUTDIR\n"
                    "           [--profile auto|cpu|igpu|dgpu|egpu]\n"
                    "           [--precision fp32|fp16] [--overlap N]\n"
                    "           [--pca K] [--batch N] [--nodata V]\n"
                    "           [--gsd G] [--bands SPEC] [--no-spat]\n"
                    "           [--no-spec] [--georef]\n"
                    "       test_features --dump-tif FILE PREFIX\n");
            return 2;
        }
    }

    if (dump_tif)
        return mode_dump_tif(tif_file, tif_prefix);

    if (!spat_ckpt || !spec_ckpt || !cube_path || !outdir || H < 1 || W < 1) {
        fprintf(stderr,
                "test_features: --run SPAT_CKPT SPEC_CKPT H W CUBE OUTDIR "
                "needed\n");
        return 2;
    }

    memset(&cube, 0, sizeof(cube));
    cube.width = W;
    cube.height = H;
    cube.bands = HSCL_SPAT_IN_CHANS;
    cube_bytes = (long)H * W * HSCL_SPAT_IN_CHANS * sizeof(float);
    cube.data = malloc((size_t)cube_bytes);
    if (!cube.data) {
        fprintf(stderr, "out of memory (cube)\n");
        return 1;
    }
    fp = fopen(cube_path, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", cube_path);
        free(cube.data);
        return 1;
    }
    {
        size_t want = (size_t)cube_bytes;
        size_t got = fread(cube.data, sizeof(float), want / sizeof(float), fp);

        fclose(fp);
        if (got * sizeof(float) != want) {
            fprintf(stderr, "%s: expected %ld bytes, got %zu\n", cube_path,
                    cube_bytes, got * sizeof(float));
            free(cube.data);
            return 1;
        }
    }
    if (georef) {
        cube.has_georef = 1;
        cube.north = 1000.0;
        cube.west = 2000.0;
        cube.ew_res = 2.0;
        cube.ns_res = 3.0;
        cube.south = cube.north - H * cube.ns_res;
        cube.east = cube.west + W * cube.ew_res;
        cube.proj = 32631;
        cube.zone = 31;
        snprintf(cube.source, sizeof(cube.source), "test:synthetic");
    }

    rc = hscl_ocl_init(&ocl, profile, precision);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        free(cube.data);
        return 1;
    }
    {
        char desc[512];

        hscl_ocl_describe(&ocl, desc, sizeof(desc));
        printf("device: %s (profile %s: %s)\n", desc,
               hscl_ocl_arch_name(ocl.arch), ocl.arch_why);
    }

    rc = pth_open(&pf_spat, spat_ckpt);
    if (rc == HSCL_OK)
        rc = pth_open(&pf_spec, spec_ckpt);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    if (use_spat) {
        rc = hscl_spat_load(&spat, pf_spat, &ocl);
        if (rc != HSCL_OK) {
            printf("code %d\n", rc);
            fprintf(stderr, "%s\n", hscl_errmsg());
            goto done;
        }
    }
    if (use_spec) {
        rc = hscl_spec_load(&spec, pf_spec, &ocl);
        if (rc != HSCL_OK) {
            printf("code %d\n", rc);
            fprintf(stderr, "%s\n", hscl_errmsg());
            goto done;
        }
    }

    hscl_feat_opts_default(&opts);
    opts.encoders =
        (use_spat ? HSCL_FEAT_SPAT : 0) | (use_spec ? HSCL_FEAT_SPEC : 0);
    opts.overlap = overlap;
    opts.pca_k = pca_k;
    opts.batch = batch;
    opts.gsd = gsd;
    opts.bands = bandspec;
    opts.nodata = (float)nodata;
    /* Distinct buffers (the opts keep the pointers). */
    snprintf(p_spat, sizeof(p_spat), "%s/spat.npy", outdir);
    snprintf(p_spec, sizeof(p_spec), "%s/spec.npy", outdir);
    snprintf(p_fused, sizeof(p_fused), "%s/fused.npy", outdir);
    snprintf(p_json, sizeof(p_json), "%s/index.json", outdir);
    snprintf(p_tif, sizeof(p_tif), "%s/spat.tif", outdir);
    opts.spat_npy = p_spat;
    opts.spec_npy = p_spec;
    opts.fused_npy = p_fused;
    opts.index_json = p_json;
    opts.spat_tif = p_tif;

    rc = hscl_feat_run(&cube, &opts, &ocl, spat, spec, NULL, &f);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }

    /* Raw dumps of every in-memory product for the driver. */
    if (f->spat_tokens) {
        snprintf(path, sizeof(path), "%s/dump_spat.bin", outdir);
        rc = write_file_f(path, f->spat_tokens,
                          (size_t)f->ntiles * HSCL_SPAT_NTOKENS * f->dim);
        snprintf(path, sizeof(path), "%s/dump_spatpooled.bin", outdir);
        rc |= write_file_f(path, f->spat_pooled, (size_t)f->ntiles * f->dim);
    }
    if (f->spec_tokens) {
        snprintf(path, sizeof(path), "%s/dump_spec.bin", outdir);
        rc |= write_file_f(path, f->spec_tokens,
                           (size_t)f->ntiles * HSCL_SPEC_NTOKENS * f->dim);
        snprintf(path, sizeof(path), "%s/dump_specpooled.bin", outdir);
        rc |= write_file_f(path, f->spec_pooled, (size_t)f->ntiles * f->dim);
    }
    if (f->fused) {
        snprintf(path, sizeof(path), "%s/dump_fused.bin", outdir);
        rc |= write_file_f(path, f->fused, (size_t)f->ntiles * 2 * f->dim);
    }
    if (f->dense) {
        snprintf(path, sizeof(path), "%s/dump_dense.bin", outdir);
        rc |= write_file_f(path, f->dense,
                           (size_t)f->height * f->width * f->dense_dim);
        /* Raw 0/1 bytes (one per pixel), read back as uint8. */
        snprintf(path, sizeof(path), "%s/dump_valid.bin", outdir);
        {
            FILE *fv = fopen(path, "wb");

            if (!fv || (f->height * f->width > 0 &&
                        fwrite(f->dense_valid, 1, (size_t)f->height * f->width,
                               fv) != (size_t)f->height * f->width)) {
                fprintf(stderr, "cannot write %s\n", path);
                rc = 1;
            }
            if (fv)
                fclose(fv);
        }
    }
    snprintf(path, sizeof(path), "%s/dump_tilevalid.bin", outdir);
    rc |= write_file_f(path, f->tile_valid, (size_t)f->ntiles);
    {
        int *grid = malloc((size_t)2 * f->ntiles * sizeof(int));

        if (!grid) {
            rc = HSCL_E_MEM;
            goto done;
        }
        for (i = 0; i < f->ntiles; i++) {
            grid[2 * i] = f->tile_x0[i];
            grid[2 * i + 1] = f->tile_y0[i];
        }
        snprintf(path, sizeof(path), "%s/dump_grid.bin", outdir);
        rc |= write_file_i32(path, grid, (size_t)2 * f->ntiles);
        free(grid);
    }
    if (f->pca_k > 0) {
        snprintf(path, sizeof(path), "%s/dump_pca_comp.bin", outdir);
        rc |= write_file_f(path, f->pca_components,
                           (size_t)f->pca_k * HSCL_VIT_DIM);
        snprintf(path, sizeof(path), "%s/dump_pca_mean.bin", outdir);
        rc |= write_file_f(path, f->pca_mean, HSCL_VIT_DIM);
        snprintf(path, sizeof(path), "%s/dump_pca_ev.bin", outdir);
        rc |= write_file_f(path, f->pca_ev, (size_t)f->pca_k);
    }
    if (rc != 0) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }

    printf("code 0\n");
    printf("meta %d %d %d %d %d %d %d %d %d %d %.17g %.17g %.17g %.17g "
           "%.17g %.17g %.17g\n",
           f->height, f->width, f->bands, f->ntiles, f->tile, f->overlap,
           f->stride, f->dense ? f->dense_dim : 0, f->pca_k, f->has_georef,
           f->north, f->south, f->east, f->west, f->ew_res, f->ns_res,
           (double)opts.nodata);
    rc = 0;

done:
    hscl_feat_result_free(f);
    hscl_spec_free(spec);
    hscl_spat_free(spat);
    pth_close(pf_spec);
    pth_close(pf_spat);
    hscl_ocl_free(&ocl);
    free(cube.data);
    return rc == 0 ? 0 : 1;
}