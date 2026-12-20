/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P6 feature products. See feat.h. The pipeline:
 *               prep (gsd -> bands -> scale, in place) -> 64x64 tiling
 *               (mirror-padded, raised-cosine overlap) -> the spatial /
 *               spectral encoder over batches of tiles -> per-tile
 *               embeddings, the spatial dense map (the 8x8 token grid
 *               upsampled to 64x64 by the upsample_bilinear kernel and
 *               blend-assembled over the overlap), the spat+spec fused
 *               vector, and an optional PCA (src/pca.c Jacobi fit on the
 *               per-tile pooled spatial features; the dense-map
 *               projection is a GEMM on the device). Products are
 *               written as .npy / JSON / GeoTIFF.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "feat.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "err.h"
#include "pca.h"
#include "prog.h"

#include "cpl_error.h"
#include "gdal.h"

#define FEAT_DIM HSCL_VIT_DIM

/* ------------------------------------------------------------------ */
/* MetaMonitor slot (best effort: progress must never break a run),
 * the download.c pattern: one JSON file in the spool, overwritten at
 * every stage. Slot name hscl-features-<pid>. */

static void feat_mm_slot(int mm, double percent, const char *detail,
                         const char *state)
{
    char stem[64];

    if (!mm)
        return;
    snprintf(stem, sizeof(stem), "hscl-features-%d", (int)getpid());
    hscl_mm_slot(stem, "hscl features", percent, detail, state, mm);
}

/* The error channel message as a slot detail: JSON-unsafe characters
 * become spaces (the slot must never carry a broken document). */
/* The user callback (fraction 0..1) plus the MetaMonitor slot: the
 * single reporting point of the run. */
static void feat_report(const struct hscl_sink *sink, double percent,
                        const char *detail, const char *state)
{
    if (sink && sink->fn)
        sink->fn(sink->user, percent / 100.0, detail);
    feat_mm_slot(sink ? sink->mm : 0, percent, detail, state);
}

static void feat_slot_fail(const struct hscl_sink *sink)
{
    char buf[256];
    char *p;

    snprintf(buf, sizeof(buf), "%s", hscl_errmsg());
    for (p = buf; *p; p++)
        if (*p == '"' || *p == '\\' || *p == '\n')
            *p = ' ';
    feat_report(sink, 0.0, buf, "failed");
} /* 768 */

void hscl_feat_opts_default(hscl_feat_opts_t *opts)
{
    if (!opts)
        return;
    memset(opts, 0, sizeof(*opts));
    opts->encoders = HSCL_FEAT_SPAT | HSCL_FEAT_SPEC;
    opts->tile = 64;
    opts->overlap = 0;
    opts->scale = HSCL_SCALE_NONE;
    opts->bands = NULL;
    opts->gsd = 0.0;
    opts->pca_k = 0;
    opts->batch = 4;
    opts->spat_npy = opts->spec_npy = opts->fused_npy = NULL;
    opts->index_json = opts->spat_tif = NULL;
    opts->nodata = (float)NAN;
}

/* ------------------------------------------------------------------ */
/* Writers.                                                            */

/* Minimal .npy v1.0 writer: little-endian float32, C order. The header
 * dict is padded with spaces + a newline so the whole header section is
 * a multiple of 64 bytes (the numpy convention); numpy reads it back
 * with np.load. */
int hscl_npy_write(const char *path, const float *data, long long nelem,
                     const int *shape, int ndim)
{
    char shapestr[256], header[512];
    unsigned char magic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    unsigned char ver[2] = {1, 0};
    unsigned short hlen16;
    int hlen, pad, off, d;
    FILE *f;

    off = snprintf(shapestr, sizeof(shapestr), "(");
    for (d = 0; d < ndim; d++) {
        if (d)
            off += snprintf(shapestr + off, sizeof(shapestr) - off, ", ");
        off += snprintf(shapestr + off, sizeof(shapestr) - off, "%d", shape[d]);
    }
    if (ndim == 1)
        off += snprintf(shapestr + off, sizeof(shapestr) - off, ",");
    snprintf(shapestr + off, sizeof(shapestr) - off, ")");

    hlen = snprintf(header, sizeof(header),
                    "{'descr': '<f4', 'fortran_order': False, 'shape': %s}",
                    shapestr);
    if (hlen < 0 || (size_t)hlen >= sizeof(header)) {
        hscl_set_error(HSCL_E_RANGE, "hscl_npy_write: header too long");
        return HSCL_E_RANGE;
    }
    /* (10 + hlen + pad + 1) % 64 == 0; the +1 is the trailing newline. */
    pad = (64 - ((11 + hlen) % 64)) % 64;
    hlen16 = (unsigned short)(hlen + pad + 1);

    f = fopen(path, "wb");
    if (!f) {
        hscl_set_error(HSCL_E_IO, "cannot write <%s>", path);
        return HSCL_E_IO;
    }
    fwrite(magic, 1, 6, f);
    fwrite(ver, 1, 2, f);
    fwrite(&hlen16, sizeof(hlen16), 1, f); /* x86: little-endian */
    fwrite(header, 1, (size_t)hlen, f);
    for (d = 0; d < pad; d++)
        fputc(' ', f);
    fputc('\n', f);
    if (nelem > 0 &&
        fwrite(data, sizeof(float), (size_t)nelem, f) != (size_t)nelem) {
        fclose(f);
        hscl_set_error(HSCL_E_IO, "short write on <%s>", path);
        return HSCL_E_IO;
    }
    fclose(f);
    return HSCL_OK;
}

/* JSON string escape into buf (returns the length written). */
static int json_escape(char *buf, size_t sz, const char *s)
{
    size_t o = 0;

    if (sz == 0)
        return 0;
    buf[o++] = '"';
    for (; *s && o + 2 < sz; s++) {
        switch (*s) {
        case '"':
        case '\\':
            buf[o++] = '\\';
            buf[o++] = *s;
            break;
        case '\n':
            buf[o++] = '\\';
            buf[o++] = 'n';
            break;
        case '\r':
            buf[o++] = '\\';
            buf[o++] = 'r';
            break;
        case '\t':
            buf[o++] = '\\';
            buf[o++] = 't';
            break;
        default:
            if ((unsigned char)*s < 0x20) {
                o += (size_t)snprintf(buf + o, sz - o, "\\u%04x",
                                      (unsigned char)*s);
            }
            else {
                buf[o++] = *s;
            }
        }
    }
    if (o + 1 < sz)
        buf[o++] = '"';
    buf[o] = 0;
    return (int)o;
}

int hscl_feat_write_index_json(const char *path, const hscl_feat_result_t *f,
                            const hscl_feat_opts_t *opts)
{
    FILE *fp = fopen(path, "w");
    char src[600];
    int t, j;

    if (!fp) {
        hscl_set_error(HSCL_E_IO, "cannot write <%s>", path);
        return HSCL_E_IO;
    }
    json_escape(src, sizeof(src), f->source);
    fprintf(fp, "{\n");
    fprintf(fp, "  \"generator\": \"hscl features (P6)\",\n");
    fprintf(fp, "  \"encoders\": [");
    if (opts->encoders & HSCL_FEAT_SPAT)
        fprintf(fp, "\"spat\"");
    if (opts->encoders & HSCL_FEAT_SPAT && opts->encoders & HSCL_FEAT_SPEC)
        fprintf(fp, ", ");
    if (opts->encoders & HSCL_FEAT_SPEC)
        fprintf(fp, "\"spec\"");
    fprintf(fp, "],\n");
    fprintf(fp, "  \"tile\": %d,\n  \"overlap\": %d,\n  \"stride\": %d,\n",
            f->tile, f->overlap, f->stride);
    fprintf(fp, "  \"ntiles\": %d,\n", f->ntiles);
    fprintf(fp, "  \"width\": %d,\n  \"height\": %d,\n  \"bands\": %d,\n",
            f->width, f->height, f->bands);
    fprintf(fp, "  \"dim\": %d,\n  \"dense_dim\": %d,\n", f->dim, f->dense_dim);
    if (isnan((double)opts->nodata))
        fprintf(fp, "  \"nodata\": null,\n");
    else
        fprintf(fp, "  \"nodata\": %.9g,\n", (double)opts->nodata);
    fprintf(fp, "  \"shapes\": {\n");
    {
        int nfields = 0; /* only the products that exist, comma-joined */

        if (f->spat_tokens) {
            fprintf(fp, "    \"spat_tokens\": [%d, %d, %d]", f->ntiles,
                    HSCL_SPAT_NTOKENS, f->dim);
            nfields++;
        }
        if (f->spec_tokens) {
            if (nfields++)
                fprintf(fp, ",");
            fprintf(fp, "\n    \"spec_tokens\": [%d, %d, %d]", f->ntiles,
                    HSCL_SPEC_NTOKENS, f->dim);
        }
        if (f->fused) {
            if (nfields++)
                fprintf(fp, ",");
            fprintf(fp, "\n    \"fused\": [%d, %d]", f->ntiles, 2 * f->dim);
        }
        if (f->dense) {
            if (nfields++)
                fprintf(fp, ",");
            fprintf(fp, "\n    \"dense\": [%d, %d, %d]", f->height, f->width,
                    f->dense_dim);
        }
        fprintf(fp, "\n  },\n");
    }
    fprintf(fp, "  \"tiles\": [\n");
    for (t = 0; t < f->ntiles; t++) {
        fprintf(fp, "    {\"x0\": %d, \"y0\": %d, \"valid\": %.6f}%s\n",
                f->tile_x0[t], f->tile_y0[t], f->tile_valid[t],
                t + 1 < f->ntiles ? "," : "");
    }
    fprintf(fp, "  ],\n");
    fprintf(fp, "  \"georef\": {\n");
    fprintf(fp, "    \"has_georef\": %d,\n", f->has_georef);
    fprintf(fp, "    \"north\": %.9g,\n    \"south\": %.9g,\n", f->north,
            f->south);
    fprintf(fp, "    \"east\": %.9g,\n    \"west\": %.9g,\n", f->east, f->west);
    fprintf(fp, "    \"ew_res\": %.9g,\n    \"ns_res\": %.9g,\n", f->ew_res,
            f->ns_res);
    fprintf(fp, "    \"proj\": %d,\n    \"zone\": %d,\n", f->proj, f->zone);
    fprintf(fp, "    \"source\": %s\n", src);
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"pca\": %s", f->pca_k > 0 ? "{" : "null");
    if (f->pca_k > 0) {
        fprintf(fp, "\n    \"k\": %d,\n    \"eigenvalues\": [", f->pca_k);
        for (j = 0; j < f->pca_k; j++)
            fprintf(fp, "%s%.9g", j ? ", " : "", (double)f->pca_ev[j]);
        fprintf(fp, "]\n  ");
        fprintf(fp, "}");
    }
    fprintf(fp, "\n}\n");
    fclose(fp);
    return HSCL_OK;
}

/* GDAL error capture for the writer (the reader has its own). */
static char g_feat_gdal_msg[512];

static void feat_gdal_silent_error(CPLErr eErr, CPLErrorNum num,
                                   const char *msg)
{
    (void)eErr;
    (void)num;
    if (msg && *msg)
        snprintf(g_feat_gdal_msg, sizeof(g_feat_gdal_msg), "%s", msg);
}

static int write_geotiff(const char *path, const float *dense, int width,
                         int height, int bands, float nodata,
                         const hscl_feat_result_t *f, const char *band_spec)
{
    int rc = HSCL_OK;
    GDALDatasetH ds = NULL;
    GDALDriverH drv;
    double gt[6];
    float *buf = NULL;
    int b, x, y;

    CPLSetErrorHandler(feat_gdal_silent_error);
    GDALAllRegister();
    g_feat_gdal_msg[0] = 0;

    drv = GDALGetDriverByName("GTiff");
    if (!drv) {
        hscl_set_error(HSCL_E_NOTFOUND, "GDAL has no GTiff driver");
        return HSCL_E_NOTFOUND;
    }
    ds = GDALCreate(drv, path, width, height, bands, GDT_Float32, NULL);
    if (!ds) {
        hscl_set_error(HSCL_E_IO, "GDAL cannot create <%s>: %s", path,
                       g_feat_gdal_msg[0] ? g_feat_gdal_msg : "unknown error");
        return HSCL_E_IO;
    }
    if (f->has_georef) {
        gt[0] = f->west;
        gt[1] = f->ew_res;
        gt[2] = 0.0;
        gt[3] = f->north;
        gt[4] = 0.0;
        gt[5] = -f->ns_res;
        GDALSetGeoTransform(ds, gt);
    }
    GDALSetMetadataItem(ds, "HSCL_SOURCE", f->source, NULL);
    GDALSetMetadataItem(ds, "HSCL_BANDS", band_spec ? band_spec : "", NULL);

    buf = malloc((size_t)width * height * sizeof(float));
    if (!buf) {
        GDALClose(ds);
        hscl_set_error(HSCL_E_MEM, "out of memory (GeoTIFF band buffer)");
        return HSCL_E_MEM;
    }
    for (b = 0; b < bands; b++) {
        GDALRasterBandH band = GDALGetRasterBand(ds, b + 1);

        for (y = 0; y < height; y++)
            for (x = 0; x < width; x++) {
                const float v = dense[((size_t)y * width + x) * bands + b];

                buf[(size_t)y * width + x] = isnan(v) ? nodata : v;
            }
        g_feat_gdal_msg[0] = 0;
        if (GDALRasterIO(band, GF_Write, 0, 0, width, height, buf, width,
                         height, GDT_Float32, 0, 0) != CE_None) {
            rc = HSCL_E_IO;
            hscl_set_error(
                HSCL_E_IO, "GDAL cannot write band %d of <%s>: %s", b + 1, path,
                g_feat_gdal_msg[0] ? g_feat_gdal_msg : "unknown error");
            break;
        }
        /* A NaN sentinel needs no tag: the values themselves are NaN. */
        if (!isnan((double)nodata))
            GDALSetRasterNoDataValue(band, (double)nodata);
    }
    free(buf);
    GDALClose(ds);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Tile -> encoder input, upsampling, dense-map assembly.              */

/* A chunk of tiles [t0, t0+chunk) -> the NCHW batch [chunk, 100, 64,
 * 64] (NaN -> 0) and the per-pixel validity [chunk, 64, 64] (1 = every
 * band finite). Tile data is [tile][tile][bands] HWC. */
static void tiles_to_nchw(const hscl_tiles_t *tiles, int t0, int chunk,
                          float *input, unsigned char *valid)
{
    const int tile = tiles->tile;
    const int bands = tiles->bands;
    int i, c, ly, lx;

    for (i = 0; i < chunk; i++) {
        const hscl_tile_t *t = &tiles->t[t0 + i];

        for (ly = 0; ly < tile; ly++) {
            for (lx = 0; lx < tile; lx++) {
                const float *sp = t->data + ((size_t)ly * tile + lx) * bands;
                int v = 1;

                for (c = 0; c < bands; c++) {
                    const float val = sp[c];

                    if (isnan(val)) {
                        v = 0;
                        input[(((size_t)i * bands + c) * tile + ly) * tile +
                              lx] = 0.0f;
                    }
                    else {
                        input[(((size_t)i * bands + c) * tile + ly) * tile +
                              lx] = val;
                    }
                }
                valid[(size_t)i * tile * tile + (size_t)ly * tile + lx] =
                    (unsigned char)v;
            }
        }
    }
}

/* One chunk's spatial tokens [chunk * 64, 768] -> the upsampled token
 * grids [chunk * 768, 64, 64] (the upsample_bilinear kernel, 8x8 ->
 * 64x64, align_corners=True). The host transpose token (n, d) -> grid
 * (d, n) puts token n = py * 8 + px at grid row py, col px. */
static int upsample_spat(struct hscl_ocl *o, const float *tokens, int chunk,
                         float *up)
{
    const int planes = chunk * FEAT_DIM;
    cl_kernel k = hscl_ocl_kernel(o, "upsample_bilinear");
    float *grid = malloc((size_t)planes * 64 * sizeof(float));
    cl_mem bufX = NULL, bufY = NULL;
    cl_int err;
    size_t gws[3];
    int i, d, n, rc = HSCL_OK;

    if (!k)
        return HSCL_E_NOTFOUND;
    if (!grid) {
        clReleaseKernel(k);
        hscl_set_error(HSCL_E_MEM, "features: out of memory (token grid)");
        return HSCL_E_MEM;
    }
    for (i = 0; i < chunk; i++)
        for (d = 0; d < FEAT_DIM; d++)
            for (n = 0; n < HSCL_SPAT_NTOKENS; n++)
                grid[((size_t)(i * FEAT_DIM + d)) * HSCL_SPAT_NTOKENS + n] =
                    tokens[((size_t)(i * HSCL_SPAT_NTOKENS + n)) * FEAT_DIM +
                           d];
    rc = hscl_ocl_upload_f32(o, &bufX, grid, (size_t)planes * 64, "grid");
    free(grid);
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &bufY, (size_t)planes * 64 * 64, "up");
    if (rc != HSCL_OK) {
        hscl_ocl_release(&bufX);
        clReleaseKernel(k);
        return rc;
    }
    {
        cl_int aP = planes, aH = 8, aW = 8, aOH = 64, aOW = 64;

        err = clSetKernelArg(k, 0, sizeof(cl_mem), &bufY);
        err |= clSetKernelArg(k, 1, sizeof(cl_mem), &bufX);
        err |= clSetKernelArg(k, 2, sizeof(cl_int), &aP);
        err |= clSetKernelArg(k, 3, sizeof(cl_int), &aH);
        err |= clSetKernelArg(k, 4, sizeof(cl_int), &aW);
        err |= clSetKernelArg(k, 5, sizeof(cl_int), &aOH);
        err |= clSetKernelArg(k, 6, sizeof(cl_int), &aOW);
        if (err != CL_SUCCESS)
            rc = hscl_ocl_check(err, "clSetKernelArg upsample_bilinear");
    }
    if (rc == HSCL_OK) {
        gws[0] = 64;
        gws[1] = 64;
        gws[2] = (size_t)planes;
        err = clEnqueueNDRangeKernel(o->queue, k, 3, NULL, gws, NULL, 0, NULL,
                                     NULL);
        if (err != CL_SUCCESS)
            rc = hscl_ocl_check(err, "upsample_bilinear");
    }
    if (rc == HSCL_OK) {
        err = clFinish(o->queue);
        if (err != CL_SUCCESS)
            rc = hscl_ocl_check(err, "clFinish");
    }
    if (rc == HSCL_OK)
        rc = hscl_ocl_read_f32(o, bufY, up, (size_t)planes * 64 * 64, "up");
    hscl_ocl_release(&bufX);
    hscl_ocl_release(&bufY);
    clReleaseKernel(k);
    if (rc != HSCL_OK)
        hscl_set_error(rc, "hscl_features: upsampling the spatial tokens");
    return rc;
}

/* Blend one chunk's upsampled tiles into the dense-map accumulators
 * (sum w*v, sum w, sum w*valid over the tiles covering each pixel). */
static void assemble_chunk(const hscl_tiles_t *tiles, int t0, int chunk,
                           const float *up, const unsigned char *valid,
                           int width, int height, float *dense_sum, float *wsum,
                           float *vsum)
{
    const int tile = tiles->tile;
    int i, d, ly, lx;

    for (i = 0; i < chunk; i++) {
        const hscl_tile_t *t = &tiles->t[t0 + i];
        const float *up_t = up + (size_t)i * FEAT_DIM * 64 * 64;
        const unsigned char *v_t = valid + (size_t)i * tile * tile;
        int x, y;

        for (ly = 0; ly < tile; ly++) {
            y = t->y0 + ly;
            if (y < 0 || y >= height)
                continue;
            for (lx = 0; lx < tile; lx++) {
                const float w = t->weight[(size_t)ly * tile + lx];
                size_t p;

                x = t->x0 + lx;
                if (x < 0 || x >= width)
                    continue;
                p = (size_t)y * width + x;
                for (d = 0; d < FEAT_DIM; d++)
                    dense_sum[p * FEAT_DIM + d] +=
                        w * up_t[(size_t)d * 64 * 64 + (size_t)ly * 64 + lx];
                wsum[p] += w;
                vsum[p] += w * (float)v_t[(size_t)ly * tile + lx];
            }
        }
    }
}

/* Project the dense map [M, 768] onto the PCA components on the device
 * (one chunked GEMM per row block, bias = -components @ mean folds in
 * the centering). NaN pixels are zero-filled for the GEMM and re-masked
 * to NaN afterwards. *out is a fresh [M, k] heap array. */
static int pca_project_dense(struct hscl_ocl *o, const float *dense,
                             const unsigned char *dense_valid, int M,
                             const float *components, const float *mean, int k,
                             float **out)
{
    const int chunk_rows = M < 65536 ? M : 65536;
    float *bias = NULL, *A = NULL, *C = NULL, *res = NULL;
    cl_mem d_comp = NULL, d_bias = NULL, d_A = NULL, d_C = NULL;
    int row0, r, j, d, rc = HSCL_OK;

    res = calloc((size_t)M * k, sizeof(float));
    bias = malloc((size_t)k * sizeof(float));
    A = malloc((size_t)chunk_rows * FEAT_DIM * sizeof(float));
    C = malloc((size_t)chunk_rows * k * sizeof(float));
    if (!res || !bias || !A || !C) {
        hscl_set_error(HSCL_E_MEM, "features: out of memory (PCA project)");
        rc = HSCL_E_MEM;
        goto done;
    }
    /* bias[j] = -dot(components[j], mean). */
    for (j = 0; j < k; j++) {
        float s = 0.0f;

        for (d = 0; d < FEAT_DIM; d++)
            s += components[(size_t)j * FEAT_DIM + d] * mean[d];
        bias[j] = -s;
    }
    rc = hscl_ocl_upload_f32(o, &d_comp, components, (size_t)k * FEAT_DIM,
                             "pca_components");
    if (rc == HSCL_OK)
        rc = hscl_ocl_upload_f32(o, &d_bias, bias, (size_t)k, "pca_bias");
    if (rc == HSCL_OK)
        rc =
            hscl_ocl_alloc_f32(o, &d_A, (size_t)chunk_rows * FEAT_DIM, "pca_A");
    if (rc == HSCL_OK)
        rc = hscl_ocl_alloc_f32(o, &d_C, (size_t)chunk_rows * k, "pca_C");
    if (rc != HSCL_OK)
        goto done;

    for (row0 = 0; row0 < M; row0 += chunk_rows) {
        const int rows = M - row0 < chunk_rows ? M - row0 : chunk_rows;

        for (r = 0; r < rows; r++)
            for (d = 0; d < FEAT_DIM; d++) {
                const float v = dense[((size_t)row0 + r) * FEAT_DIM + d];

                A[(size_t)r * FEAT_DIM + d] = isnan(v) ? 0.0f : v;
            }
        rc = hscl_ocl_write_f32(o, d_A, A, (size_t)rows * FEAT_DIM, "pca_A");
        if (rc != HSCL_OK)
            goto done;
        rc = hscl_vit_gemm(o, rows, k, FEAT_DIM, d_A, FEAT_DIM, d_comp, d_bias,
                           NULL, d_C, 0);
        if (rc != HSCL_OK)
            goto done;
        rc = hscl_ocl_read_f32(o, d_C, C, (size_t)rows * k, "pca_C");
        if (rc != HSCL_OK)
            goto done;
        for (r = 0; r < rows; r++)
            for (j = 0; j < k; j++)
                res[((size_t)row0 + r) * k + j] =
                    dense_valid[row0 + r] ? C[(size_t)r * k + j] : (float)NAN;
    }
    *out = res;
    res = NULL;

done:
    free(bias);
    free(A);
    free(C);
    free(res);
    hscl_ocl_release(&d_comp);
    hscl_ocl_release(&d_bias);
    hscl_ocl_release(&d_A);
    hscl_ocl_release(&d_C);
    return rc;
}

/* ------------------------------------------------------------------ */
/* The pipeline.                                                       */

int hscl_feat_run(hscl_cube_t *cube, const hscl_feat_opts_t *opts,
                  struct hscl_ocl *ocl, struct hscl_spat *spat,
                  struct hscl_spec *spec, const struct hscl_sink *sink,
                  hscl_feat_result_t **out)
{
    int use_spat, use_spec, batch, i, t0, chunk, t, d, n, p, rc = HSCL_OK;
    hscl_feat_result_t *f = NULL;
    hscl_tiles_t *tiles = NULL;
    float *input = NULL, *up = NULL, *dense_sum = NULL, *wsum = NULL,
          *vsum = NULL, *proj = NULL;
    unsigned char *valid = NULL;
    const int dim = FEAT_DIM;

    *out = NULL;
    if (!cube || !cube->data || !opts || !ocl || !out) {
        hscl_set_error(HSCL_E_RANGE, "hscl_feat_run: NULL argument");
        return HSCL_E_RANGE;
    }
    use_spat = (opts->encoders & HSCL_FEAT_SPAT) != 0;
    use_spec = (opts->encoders & HSCL_FEAT_SPEC) != 0;
    if (!use_spat && !use_spec) {
        hscl_set_error(HSCL_E_RANGE, "hscl_feat_run: no encoder selected");
        return HSCL_E_RANGE;
    }
    if (use_spat && !spat) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_feat_run: spatial encoder selected but not "
                       "loaded");
        return HSCL_E_RANGE;
    }
    if (use_spec && !spec) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_feat_run: spectral encoder selected but not "
                       "loaded");
        return HSCL_E_RANGE;
    }
    if (opts->pca_k > 0 && !use_spat) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_feat_run: PCA reduces the spatial dense map; "
                       "enable the spat encoder");
        return HSCL_E_RANGE;
    }
    if (opts->tile <= 0 || opts->overlap < 0 || opts->overlap >= opts->tile) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_feat_run: bad tile %d / overlap %d",
                       opts->tile, opts->overlap);
        return HSCL_E_RANGE;
    }
    if (opts->tile != HSCL_SPAT_IMG) {
        /* The encoders are 64x64-tile models (patch grid 8x8, token
         * grids 64 / 100); other tile sizes have no dense-map meaning. */
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_feat_run: the encoders need %dx%d tiles, "
                       "got tile %d",
                       HSCL_SPAT_IMG, HSCL_SPAT_IMG, opts->tile);
        return HSCL_E_RANGE;
    }
    batch = opts->batch > 0 ? opts->batch : 4;

    /* Prep, in the documented order gsd -> bands -> scale (in place). */
    if (opts->gsd > 0.0 && (rc = hscl_prep_gsd(cube, opts->gsd)) != HSCL_OK)
        return rc;
    if (opts->bands && *opts->bands &&
        (rc = hscl_prep_bands(cube, opts->bands)) != HSCL_OK)
        return rc;
    if (opts->scale != HSCL_SCALE_NONE &&
        (rc = hscl_prep_scale(cube, opts->scale, NULL, NULL)) != HSCL_OK)
        return rc;
    if (cube->bands != HSCL_SPAT_IN_CHANS) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_feat_run: the encoders need %d bands, the "
                       "cube has %d (use --bands)",
                       HSCL_SPAT_IN_CHANS, cube->bands);
        return HSCL_E_RANGE;
    }

    rc = hscl_prep_tile(cube, opts->tile, opts->overlap, &tiles);
    if (rc != HSCL_OK)
        return rc;
    feat_report(sink, 2.0, "tiles ready", "running");

    f = calloc(1, sizeof(*f));
    if (!f) {
        hscl_prep_tiles_free(tiles);
        hscl_set_error(HSCL_E_MEM, "features: out of memory");
        return HSCL_E_MEM;
    }
    f->width = cube->width;
    f->height = cube->height;
    f->bands = cube->bands;
    f->ntiles = tiles->n;
    f->tile = tiles->tile;
    f->overlap = tiles->overlap;
    f->stride = tiles->tile - tiles->overlap;
    f->dim = dim;
    f->has_georef = cube->has_georef;
    f->north = cube->north;
    f->south = cube->south;
    f->east = cube->east;
    f->west = cube->west;
    f->ew_res = cube->ew_res;
    f->ns_res = cube->ns_res;
    f->proj = cube->proj;
    f->zone = cube->zone;
    snprintf(f->source, sizeof(f->source), "%s", cube->source);

    f->tile_x0 = malloc((size_t)tiles->n * sizeof(int));
    f->tile_y0 = malloc((size_t)tiles->n * sizeof(int));
    f->tile_valid = calloc((size_t)tiles->n, sizeof(float));
    if (use_spat)
        f->spat_tokens =
            calloc((size_t)tiles->n * HSCL_SPAT_NTOKENS * dim, sizeof(float));
    if (use_spec)
        f->spec_tokens =
            calloc((size_t)tiles->n * HSCL_SPEC_NTOKENS * dim, sizeof(float));
    if (!f->tile_x0 || !f->tile_y0 || !f->tile_valid ||
        (use_spat && !f->spat_tokens) || (use_spec && !f->spec_tokens)) {
        hscl_feat_result_free(f);
        hscl_prep_tiles_free(tiles);
        hscl_set_error(HSCL_E_MEM, "features: out of memory");
        return HSCL_E_MEM;
    }
    for (t = 0; t < tiles->n; t++) {
        f->tile_x0[t] = tiles->t[t].x0;
        f->tile_y0[t] = tiles->t[t].y0;
    }

    input =
        malloc((size_t)batch * HSCL_SPAT_IN_CHANS * 64 * 64 * sizeof(float));
    valid = malloc((size_t)batch * 64 * 64);
    up =
        use_spat ? malloc((size_t)batch * dim * 64 * 64 * sizeof(float)) : NULL;
    dense_sum = use_spat ? calloc((size_t)cube->width * cube->height * dim,
                                  sizeof(float))
                         : NULL;
    wsum = use_spat ? calloc((size_t)cube->width * cube->height, sizeof(float))
                    : NULL;
    vsum = use_spat ? calloc((size_t)cube->width * cube->height, sizeof(float))
                    : NULL;
    if (!input || !valid ||
        (use_spat && (!up || !dense_sum || !wsum || !vsum))) {
        hscl_feat_result_free(f);
        hscl_prep_tiles_free(tiles);
        free(input);
        free(valid);
        free(up);
        free(dense_sum);
        free(wsum);
        free(vsum);
        hscl_set_error(HSCL_E_MEM, "features: out of memory");
        return HSCL_E_MEM;
    }

    /* Encode the tiles in batches; assemble the spatial dense map. */
    for (t0 = 0; t0 < tiles->n; t0 += batch) {
        chunk = tiles->n - t0 < batch ? tiles->n - t0 : batch;

        tiles_to_nchw(tiles, t0, chunk, input, valid);
        for (i = 0; i < chunk; i++) {
            int vc = 0, j;

            for (j = 0; j < 64 * 64; j++)
                vc += valid[(size_t)i * 64 * 64 + j];
            f->tile_valid[t0 + i] = (float)vc / (float)(64 * 64);
        }
        if (use_spat) {
            rc = hscl_spat_run(spat, chunk, input,
                               f->spat_tokens +
                                   (size_t)t0 * HSCL_SPAT_NTOKENS * dim,
                               NULL, NULL);
            if (rc != HSCL_OK)
                goto done;
        }
        if (use_spec) {
            rc = hscl_spec_run(spec, chunk, input,
                               f->spec_tokens +
                                   (size_t)t0 * HSCL_SPEC_NTOKENS * dim,
                               NULL, NULL);
            if (rc != HSCL_OK)
                goto done;
        }
        if (use_spat) {
            rc = upsample_spat(
                ocl, f->spat_tokens + (size_t)t0 * HSCL_SPAT_NTOKENS * dim,
                chunk, up);
            if (rc != HSCL_OK)
                goto done;
            assemble_chunk(tiles, t0, chunk, up, valid, cube->width,
                           cube->height, dense_sum, wsum, vsum);
        }
        feat_report(sink, 2.0 + 88.0 * (double)(t0 + chunk) / (double)tiles->n,
                     "encoding tiles", "running");
    }

    /* Finalise the dense map: weighted average, nodata where no valid
     * contribution. */
    if (use_spat) {
        f->dense =
            malloc((size_t)cube->width * cube->height * dim * sizeof(float));
        f->dense_valid = malloc((size_t)cube->width * cube->height);
        if (!f->dense || !f->dense_valid) {
            rc = HSCL_E_MEM;
            hscl_set_error(rc, "features: out of memory (dense map)");
            goto done;
        }
        f->dense_dim = dim;
        for (p = 0; p < cube->width * cube->height; p++) {
            if (wsum[p] > 0.0f && vsum[p] > 0.0f) {
                f->dense_valid[p] = 1;
                for (d = 0; d < dim; d++)
                    f->dense[(size_t)p * dim + d] =
                        dense_sum[(size_t)p * dim + d] / wsum[p];
            }
            else {
                f->dense_valid[p] = 0;
                for (d = 0; d < dim; d++)
                    f->dense[(size_t)p * dim + d] = (float)NAN;
            }
        }
        feat_report(sink, 92.0, "dense map", "running");
    }

    /* Per-tile pooled vectors and the fused concatenation. */
    if (use_spat) {
        f->spat_pooled = malloc((size_t)tiles->n * dim * sizeof(float));
        if (!f->spat_pooled) {
            rc = HSCL_E_MEM;
            goto done;
        }
        for (t = 0; t < tiles->n; t++)
            for (d = 0; d < dim; d++) {
                float s = 0.0f;

                for (n = 0; n < HSCL_SPAT_NTOKENS; n++)
                    s += f->spat_tokens[((size_t)t * HSCL_SPAT_NTOKENS + n) *
                                            dim +
                                        d];
                f->spat_pooled[(size_t)t * dim + d] =
                    s / (float)HSCL_SPAT_NTOKENS;
            }
    }
    if (use_spec) {
        f->spec_pooled = malloc((size_t)tiles->n * dim * sizeof(float));
        if (!f->spec_pooled) {
            rc = HSCL_E_MEM;
            goto done;
        }
        for (t = 0; t < tiles->n; t++)
            for (d = 0; d < dim; d++) {
                float s = 0.0f;

                for (n = 0; n < HSCL_SPEC_NTOKENS; n++)
                    s += f->spec_tokens[((size_t)t * HSCL_SPEC_NTOKENS + n) *
                                            dim +
                                        d];
                f->spec_pooled[(size_t)t * dim + d] =
                    s / (float)HSCL_SPEC_NTOKENS;
            }
    }
    if (use_spat && use_spec) {
        f->fused = malloc((size_t)tiles->n * 2 * dim * sizeof(float));
        if (!f->fused) {
            rc = HSCL_E_MEM;
            goto done;
        }
        for (t = 0; t < tiles->n; t++) {
            memcpy(f->fused + (size_t)t * 2 * dim,
                   f->spat_pooled + (size_t)t * dim, dim * sizeof(float));
            memcpy(f->fused + (size_t)t * 2 * dim + dim,
                   f->spec_pooled + (size_t)t * dim, dim * sizeof(float));
        }
    }

    /* Optional PCA: fit on the per-tile pooled spatial features, project
     * the dense map. */
    if (opts->pca_k > 0) {
        int k = opts->pca_k;

        if (k > dim)
            k = dim;
        if (k > tiles->n - 1)
            k = tiles->n - 1;
        if (k < 1) {
            rc = HSCL_E_RANGE;
            hscl_set_error(rc, "hscl_feat_run: PCA needs at least 2 tiles");
            goto done;
        }
        rc = hscl_pca_fit(f->spat_pooled, tiles->n, dim, k, &f->pca_components,
                          &f->pca_mean, &f->pca_ev);
        if (rc != HSCL_OK)
            goto done;
        f->pca_k = k;
        rc = pca_project_dense(ocl, f->dense, f->dense_valid,
                               cube->width * cube->height, f->pca_components,
                               f->pca_mean, k, &proj);
        if (rc != HSCL_OK)
            goto done;
        free(f->dense);
        f->dense = proj;
        proj = NULL;
        f->dense_dim = k;
        feat_report(sink, 94.0, "pca", "running");
    }

    /* Write the products. */
    if (opts->spat_npy && use_spat) {
        int shape[3] = {tiles->n, HSCL_SPAT_NTOKENS, dim};

        rc = hscl_npy_write(opts->spat_npy, f->spat_tokens,
                       (long long)tiles->n * HSCL_SPAT_NTOKENS * dim, shape, 3);
        if (rc != HSCL_OK)
            goto done;
    }
    if (opts->spec_npy && use_spec) {
        int shape[3] = {tiles->n, HSCL_SPEC_NTOKENS, dim};

        rc = hscl_npy_write(opts->spec_npy, f->spec_tokens,
                       (long long)tiles->n * HSCL_SPEC_NTOKENS * dim, shape, 3);
        if (rc != HSCL_OK)
            goto done;
    }
    if (opts->fused_npy && use_spat && use_spec) {
        int shape[2] = {tiles->n, 2 * dim};

        rc = hscl_npy_write(opts->fused_npy, f->fused, (long long)tiles->n * 2 * dim,
                       shape, 2);
        if (rc != HSCL_OK)
            goto done;
    }
    if (opts->index_json) {
        rc = hscl_feat_write_index_json(opts->index_json, f, opts);
        if (rc != HSCL_OK)
            goto done;
    }
    if (opts->spat_tif && use_spat) {
        rc = write_geotiff(opts->spat_tif, f->dense, cube->width, cube->height,
                           f->dense_dim, opts->nodata, f, opts->bands);
        if (rc != HSCL_OK)
            goto done;
    }

    *out = f;
    f = NULL;
    feat_report(sink, 100.0, "ok", "done");

done:
    if (rc != HSCL_OK)
        feat_slot_fail(sink);
    free(f);
    free(proj);
    hscl_prep_tiles_free(tiles);
    free(input);
    free(valid);
    free(up);
    free(dense_sum);
    free(wsum);
    free(vsum);
    return rc;
}

void hscl_feat_result_free(hscl_feat_result_t *f)
{
    if (!f)
        return;
    free(f->spat_tokens);
    free(f->spec_tokens);
    free(f->spat_pooled);
    free(f->spec_pooled);
    free(f->fused);
    free(f->tile_valid);
    free(f->tile_x0);
    free(f->tile_y0);
    free(f->dense);
    free(f->dense_valid);
    free(f->pca_components);
    free(f->pca_mean);
    free(f->pca_ev);
    free(f);
}
