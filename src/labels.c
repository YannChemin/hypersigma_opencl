/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P7 label inputs for the probe: the single-band label
 *               raster (GDAL) and the polygon features (OGR) are read
 *               here; the per-tile majority class reduces a label
 *               raster to one class per feature tile. Even-odd ray
 *               casting at the pixel centres rasterises the polygons
 *               (holes included, later features overwrite earlier
 *               ones). See src/labels.h.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "labels.h"

#include "err.h"

#include <gdal.h>
#include <ogr_api.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

void hscl_labels_free(hscl_labels_t *l)
{
    if (!l)
        return;
    free(l->cls);
    free(l);
}

/* ------------------------------------------------------------------ */
/* Label raster. */

int hscl_labels_read_raster(const char *path, int width, int height,
                            hscl_labels_t **out)
{
    GDALDatasetH ds;
    GDALRasterBandH band;
    hscl_labels_t *lab = NULL;
    float *buf = NULL;
    int i, W, H;

    *out = NULL;
    if (!path) {
        hscl_set_error(HSCL_E_RANGE, "hscl_labels_read_raster: no path");
        return HSCL_E_RANGE;
    }
    GDALAllRegister();
    ds = GDALOpenEx(path, GDAL_OF_RASTER | GDAL_OF_READONLY, NULL, NULL, NULL);
    if (!ds) {
        hscl_set_error(HSCL_E_IO,
                       "hscl_labels_read_raster: cannot "
                       "open %s",
                       path);
        return HSCL_E_IO;
    }
    W = GDALGetRasterXSize(ds);
    H = GDALGetRasterYSize(ds);
    if (W <= 0 || H <= 0 || (width != 0 && width != W) ||
        (height != 0 && height != H)) {
        GDALClose(ds);
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_labels_read_raster: %s is %dx%d, asked "
                       "%dx%d",
                       path, W, H, width, height);
        return HSCL_E_RANGE;
    }
    band = GDALGetRasterBand(ds, 1);
    if (!band) {
        GDALClose(ds);
        hscl_set_error(HSCL_E_FORMAT,
                       "hscl_labels_read_raster: %s has no band 1", path);
        return HSCL_E_FORMAT;
    }
    lab = calloc(1, sizeof(*lab));
    lab->cls = malloc((size_t)W * H * sizeof(int));
    buf = malloc((size_t)W * H * sizeof(float));
    if (!lab || !lab->cls || !buf) {
        hscl_set_error(HSCL_E_MEM, "hscl_labels_read_raster: out of memory");
        hscl_labels_free(lab);
        free(buf);
        GDALClose(ds);
        return HSCL_E_MEM;
    }
    if (GDALRasterIO(band, GF_Read, 0, 0, W, H, buf, W, H, GDT_Float32, 0, 0) !=
        CE_None) {
        hscl_set_error(HSCL_E_IO,
                       "hscl_labels_read_raster: band 1 read failed");
        hscl_labels_free(lab);
        free(buf);
        GDALClose(ds);
        return HSCL_E_IO;
    }
    for (i = 0; i < W * H; i++) {
        const float v = buf[i];
        int c;

        if (!isfinite(v) || v < 0.0 || v >= 2147483647.0)
            c = -1;
        else
            c = (int)lrint((double)v);
        lab->cls[i] = c;
        if (c >= lab->nclass)
            lab->nclass = c + 1;
    }
    lab->width = W;
    lab->height = H;
    free(buf);
    GDALClose(ds);
    *out = lab;
    return HSCL_OK;
}

/* ------------------------------------------------------------------ */
/* Polygon rasterisation. */

/* The rings of one feature: vertices concatenated, one (offset, n)
 * span per ring, plus the world bounding box. */
typedef struct hscl_rings {
    double *x, *y;
    int npts, cap_pts;
    int *off, *cnt;
    int nrings, cap_rings;
    double minx, miny, maxx, maxy;
} hscl_rings_t;

static void rings_init(hscl_rings_t *r)
{
    memset(r, 0, sizeof(*r));
    r->cap_pts = 256;
    r->cap_rings = 16;
    r->x = malloc((size_t)r->cap_pts * sizeof(double));
    r->y = malloc((size_t)r->cap_pts * sizeof(double));
    r->off = malloc((size_t)r->cap_rings * sizeof(int));
    r->cnt = malloc((size_t)r->cap_rings * sizeof(int));
    r->minx = r->miny = INFINITY;
    r->maxx = r->maxy = -INFINITY;
}

static void rings_free(hscl_rings_t *r)
{
    free(r->x);
    free(r->y);
    free(r->off);
    free(r->cnt);
    memset(r, 0, sizeof(*r));
}

static void rings_clear(hscl_rings_t *r)
{
    r->npts = 0;
    r->nrings = 0;
    r->minx = r->miny = INFINITY;
    r->maxx = r->maxy = -INFINITY;
}

/* 0 on success, HSCL_E_MEM on allocation failure. */
static int rings_grow(hscl_rings_t *r, int npts, int nrings)
{
    if (npts <= r->cap_pts && nrings <= r->cap_rings)
        return HSCL_OK;
    while (npts > r->cap_pts)
        r->cap_pts *= 2;
    while (nrings > r->cap_rings)
        r->cap_rings *= 2;
    r->x = realloc(r->x, (size_t)r->cap_pts * sizeof(double));
    r->y = realloc(r->y, (size_t)r->cap_pts * sizeof(double));
    r->off = realloc(r->off, (size_t)r->cap_rings * sizeof(int));
    r->cnt = realloc(r->cnt, (size_t)r->cap_rings * sizeof(int));
    if (!r->x || !r->y || !r->off || !r->cnt)
        return HSCL_E_MEM;
    return HSCL_OK;
}

static int rings_add_ring(hscl_rings_t *r, OGRGeometryH ring)
{
    const int np = OGR_G_GetPointCount(ring);
    int i;

    if (np < 3)
        return HSCL_OK; /* degenerate ring */
    if (rings_grow(r, r->npts + np, r->nrings + 1) != HSCL_OK)
        return HSCL_E_MEM;
    r->off[r->nrings] = r->npts;
    r->cnt[r->nrings] = np;
    r->nrings++;
    for (i = 0; i < np; i++) {
        const double x = OGR_G_GetX(ring, i);
        const double y = OGR_G_GetY(ring, i);

        r->x[r->npts] = x;
        r->y[r->npts] = y;
        r->npts++;
        if (x < r->minx)
            r->minx = x;
        if (x > r->maxx)
            r->maxx = x;
        if (y < r->miny)
            r->miny = y;
        if (y > r->maxy)
            r->maxy = y;
    }
    return HSCL_OK;
}

/* Collect every ring of a geometry (polygons, multipolygons,
 * geometry collections; holes are rings like any other). Points,
 * lines and anything else contribute nothing. */
static int rings_collect(OGRGeometryH g, hscl_rings_t *r)
{
    const OGRwkbGeometryType t = OGR_G_GetGeometryType(g);
    int i, np;

    if (t == wkbPolygon) {
        np = OGR_G_GetGeometryCount(g);
        for (i = 0; i < np; i++) {
            if (rings_add_ring(r, OGR_G_GetGeometryRef(g, i)) != HSCL_OK)
                return HSCL_E_MEM;
        }
        return HSCL_OK;
    }
    if (t == wkbMultiPolygon || t == wkbGeometryCollection) {
        np = OGR_G_GetGeometryCount(g);
        for (i = 0; i < np; i++) {
            if (rings_collect(OGR_G_GetGeometryRef(g, i), r) != HSCL_OK)
                return HSCL_E_MEM;
        }
        return HSCL_OK;
    }
    return HSCL_OK;
}

/* Even-odd ray cast: cast a ray towards -x from (wx, wy), count the
 * ring-edge crossings over all rings of the feature, odd = inside.
 * tests/test_heads.py replicates this exactly. */
static int point_in_rings(const hscl_rings_t *r, double wx, double wy)
{
    int cross = 0, s, i;

    for (s = 0; s < r->nrings; s++) {
        const int off = r->off[s], n = r->cnt[s];

        for (i = 0; i < n; i++) {
            const int j = (i + 1) % n;
            const double x1 = r->x[off + i], y1 = r->y[off + i];
            const double x2 = r->x[off + j], y2 = r->y[off + j];

            if ((y1 > wy) != (y2 > wy)) {
                const double xint = x1 + (wy - y1) * (x2 - x1) / (y2 - y1);

                if (wx < xint)
                    cross++;
            }
        }
    }
    return (cross & 1);
}

int hscl_labels_read_polygons(const char *path, int width, int height,
                              const double gt[6], const char *field,
                              int class_arg, hscl_labels_t **out)
{
    OGRDataSourceH ds = NULL;
    OGRLayerH layer;
    OGRFeatureDefnH defn;
    hscl_rings_t rings;
    hscl_labels_t *lab = NULL;
    int fidx = -1, i;

    *out = NULL;
    if (!path || !gt || width <= 0 || height <= 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_labels_read_polygons: bad args");
        return HSCL_E_RANGE;
    }
    if (!(gt[1] > 0.0) || !(gt[5] < 0.0) || !isfinite(gt[0]) ||
        !isfinite(gt[3])) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_labels_read_polygons: a north-up "
                       "geotransform is required (gt[1] > 0, gt[5] "
                       "< 0)");
        return HSCL_E_RANGE;
    }

    OGRRegisterAll();
    ds = OGROpen(path, FALSE, NULL);
    if (!ds) {
        hscl_set_error(HSCL_E_IO, "hscl_labels_read_polygons: cannot open %s",
                       path);
        return HSCL_E_IO;
    }
    layer = OGR_DS_GetLayer(ds, 0);
    if (!layer) {
        OGR_DS_Destroy(ds);
        hscl_set_error(HSCL_E_IO,
                       "hscl_labels_read_polygons: %s has no layer 0", path);
        return HSCL_E_IO;
    }
    defn = OGR_L_GetLayerDefn(layer);
    if (field && *field) {
        fidx = defn ? OGR_FD_GetFieldIndex(defn, field) : -1;
        if (fidx < 0) {
            OGR_DS_Destroy(ds);
            hscl_set_error(HSCL_E_NOTFOUND,
                           "hscl_labels_read_polygons: %s has no "
                           "field '%s'",
                           path, field);
            return HSCL_E_NOTFOUND;
        }
    }
    else if (class_arg < 0) {
        OGR_DS_Destroy(ds);
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_labels_read_polygons: no field, so the "
                       "constant class must be >= 0");
        return HSCL_E_RANGE;
    }

    lab = calloc(1, sizeof(*lab));
    lab->cls = malloc((size_t)width * height * sizeof(int));
    if (!lab || !lab->cls) {
        hscl_set_error(HSCL_E_MEM, "hscl_labels_read_polygons: out of memory");
        hscl_labels_free(lab);
        OGR_DS_Destroy(ds);
        return HSCL_E_MEM;
    }
    for (i = 0; i < width * height; i++)
        lab->cls[i] = -1;
    lab->width = width;
    lab->height = height;

    rings_init(&rings);
    if (!rings.x || !rings.y || !rings.off || !rings.cnt) {
        hscl_set_error(HSCL_E_MEM, "hscl_labels_read_polygons: out of memory");
        rings_free(&rings);
        hscl_labels_free(lab);
        OGR_DS_Destroy(ds);
        return HSCL_E_MEM;
    }

    OGR_L_ResetReading(layer);
    {
        OGRFeatureH feat;

        while ((feat = OGR_L_GetNextFeature(layer)) != NULL) {
            OGRGeometryH geom = OGR_F_GetGeometryRef(feat);
            int cls;

            if (geom) {
                rings_clear(&rings);
                if (rings_collect(geom, &rings) == HSCL_OK &&
                    rings.nrings > 0) {
                    if (fidx >= 0) {
                        if (!OGR_F_IsFieldSetAndNotNull(feat, fidx)) {
                            cls = -1; /* null class: skip */
                        }
                        else {
                            const GIntBig v =
                                OGR_F_GetFieldAsInteger64(feat, fidx);

                            cls = (v >= 0 && v < 2147483647) ? (int)v : -1;
                        }
                    }
                    else {
                        cls = class_arg;
                    }
                    if (cls >= 0) {
                        /* world bbox -> pixel range, clamped */
                        const double pxa = (rings.minx - gt[0]) / gt[1] - 0.5;
                        const double pxb = (rings.maxx - gt[0]) / gt[1] - 0.5;
                        const double pya = (rings.miny - gt[3]) / gt[5] - 0.5;
                        const double pyb = (rings.maxy - gt[3]) / gt[5] - 0.5;
                        int px0 = (int)floor(fmin(pxa, pxb));
                        int px1 = (int)ceil(fmax(pxa, pxb));
                        int py0 = (int)floor(fmin(pya, pyb));
                        int py1 = (int)ceil(fmax(pya, pyb));
                        int px, py;

                        if (px0 < 0)
                            px0 = 0;
                        if (py0 < 0)
                            py0 = 0;
                        if (px1 >= width)
                            px1 = width - 1;
                        if (py1 >= height)
                            py1 = height - 1;
                        for (py = py0; py <= py1; py++) {
                            const double wy = gt[3] + (py + 0.5) * gt[5];

                            for (px = px0; px <= px1; px++) {
                                const double wx = gt[0] + (px + 0.5) * gt[1];

                                if (point_in_rings(&rings, wx, wy))
                                    lab->cls[py * width + px] = cls;
                            }
                        }
                        if (cls >= lab->nclass)
                            lab->nclass = cls + 1;
                    }
                }
            }
            OGR_F_Destroy(feat);
        }
    }

    rings_free(&rings);
    OGR_DS_Destroy(ds);
    *out = lab;
    return HSCL_OK;
}

/* ------------------------------------------------------------------ */
/* Per-tile majority. */

int hscl_labels_tile_majority(const hscl_labels_t *lab, int ntiles, int tile,
                         const int *tile_x0, const int *tile_y0, int *tile_cls)
{
    int *counts = NULL;
    int t, i, j, c, best, bestc;

    if (!lab || !lab->cls || ntiles <= 0 || tile <= 0 || !tile_x0 || !tile_y0 ||
        !tile_cls) {
        hscl_set_error(HSCL_E_RANGE, "hscl_labels_tile_majority: bad args");
        return HSCL_E_RANGE;
    }
    if (lab->nclass == 0) {
        for (t = 0; t < ntiles; t++)
            tile_cls[t] = -1;
        return HSCL_OK;
    }
    counts = calloc((size_t)lab->nclass, sizeof(int));
    if (!counts) {
        hscl_set_error(HSCL_E_MEM, "hscl_labels_tile_majority: out of memory");
        return HSCL_E_MEM;
    }
    for (t = 0; t < ntiles; t++) {
        memset(counts, 0, (size_t)lab->nclass * sizeof(int));
        for (j = 0; j < tile; j++) {
            const int y = tile_y0[t] + j;

            if (y < 0 || y >= lab->height)
                continue;
            for (i = 0; i < tile; i++) {
                const int x = tile_x0[t] + i;
                int cv;

                if (x < 0 || x >= lab->width)
                    continue;
                cv = lab->cls[y * lab->width + x];
                if (cv >= 0)
                    counts[cv]++;
            }
        }
        best = -1;
        bestc = -1;
        for (c = 0; c < lab->nclass; c++) {
            if (counts[c] > best) { /* ties: smallest class */
                best = counts[c];
                bestc = c;
            }
        }
        tile_cls[t] = bestc;
    }
    free(counts);
    return HSCL_OK;
}