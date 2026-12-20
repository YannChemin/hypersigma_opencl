/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 cube readers (see reader.h):
 *                 - GDAL backend for GeoTIFF/ENVI cubes;
 *                 - GRASS raster3d backend streaming tile-aligned
 *                   spatial columns over all bands (never band planes:
 *                   grid3 tiles are [z][y][x], so band planes would
 *                   mean random access across every tile).
 *               The GRASS backend links the bundled raster3d library
 *               (libgrass_g3d) of a GRASS 8.x installation and
 *               bootstraps a standalone session through a temporary
 *               GISRC file when not already running inside GRASS.
 *               GRASS fatal errors are bridged into the hscl error
 *               channel with G_fatal_longjmp()/setjmp(); nothing exits
 *               or prints from the library.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

/* setenv/getpid (the standalone GRASS session bootstrap). */
#define _POSIX_C_SOURCE 200809L

#include "reader.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "err.h"
#include "hscl.h"

#ifdef HSCL_HAVE_GRASS
#include <setjmp.h>

#include <grass/gis.h>
#include <grass/raster3d.h>
#endif

#include "cpl_error.h"
#include "gdal.h"

void hscl_read_opts_default(hscl_read_opts *opts)
{
    if (opts)
        memset(opts, 0, sizeof(*opts));
}

void hscl_cube_free(hscl_cube_t *cube)
{
    if (!cube)
        return;
    if (cube->owned) {
        free(cube->data);
        free(cube->wavelength_nm);
        free(cube->fwhm_nm);
    }
    free(cube);
}

/* Fresh cube with NaN-filled data ([y][x][z], NaN = NULL). */
static hscl_cube_t *cube_alloc(int width, int height, int bands)
{
    hscl_cube_t *c = calloc(1, sizeof(*c));

    if (!c) {
        hscl_set_error(HSCL_E_MEM, "out of memory");
        return NULL;
    }
    c->width = width;
    c->height = height;
    c->bands = bands;
    c->owned = 1;
    c->data = malloc((size_t)width * height * bands * sizeof(float));
    if (!c->data) {
        hscl_set_error(HSCL_E_MEM, "out of memory (%d x %d x %d float32 cube)",
                       width, height, bands);
        free(c);
        return NULL;
    }
    size_t n = (size_t)width * height * bands;

    for (size_t i = 0; i < n; i++)
        c->data[i] = (float)NAN;
    /* Band-index georeferencing until the source says otherwise. */
    c->top = bands;
    c->bottom = 0;
    c->tb_res = 1;
    return c;
}

/****************************************************************************
 * GRASS raster3d backend
 ****************************************************************************/

#ifdef HSCL_HAVE_GRASS

#ifndef HSCL_GRASS_GISBASE
#define HSCL_GRASS_GISBASE "/usr/local/grass86"
#endif

/* Last message from the GRASS/raster3d error channels (both are
 * process-global in GRASS; the library is single-session here). */
static char g_grass_msg[512];
static RASTER3D_Map *g_grass_open_map;
static int g_grass_session;   /* G_gisinit() done */
static int g_grass_own_rc;    /* we wrote the GISRC ourselves */
static int g_rast3d_defaults; /* Rast3d_init_defaults() done */

static void grass_note(const char *msg)
{
    if (msg && *msg)
        snprintf(g_grass_msg, sizeof(g_grass_msg), "%s", msg);
}

/* Rast3d_set_error_fun channel (non-fatal raster3d errors). */
static void grass_rast3d_error(const char *msg) { grass_note(msg); }

/* G_set_error_routine channel; only installed for sessions we own so
 * a host GRASS application keeps its own error handling. */
static int grass_gis_error(const char *msg, int fatal)
{
    (void)fatal;
    grass_note(msg);
    return 0;
}

static void grass_copy(char *dst, size_t len, const char *src)
{
    /* Bounded copy without snprintf: the GRASS message buffers are
     * larger than some destinations and -Wformat-truncation cannot
     * prove the truncation is intentional. */
    size_t i = 0;

    if (!src || !len)
        return;
    for (; i + 1 < len && src[i]; i++)
        dst[i] = src[i];
    dst[i] = 0;
}

/* Derive GISDBASE/LOCATION_NAME from grass_location (+ optional
 * grass_gisdbase). location is an absolute path to the location
 * directory, or a name inside grass_gisdbase. */
static int grass_session_dirs(const hscl_read_opts *o, char *gisdbase,
                              size_t gdb_len, char *location, size_t loc_len,
                              const char *mapset)
{
    char locbuf[1024];

    grass_copy(locbuf, sizeof(locbuf), o->grass_location);
    if (locbuf[0] != '/') {
        if (!o->grass_gisdbase || !*o->grass_gisdbase) {
            hscl_set_error(HSCL_E_RANGE,
                           "grass_location <%s> is not absolute; give the "
                           "location directory or set grass_gisdbase",
                           locbuf);
            return HSCL_E_RANGE;
        }
        grass_copy(gisdbase, gdb_len, o->grass_gisdbase);
        grass_copy(location, loc_len, locbuf);
    }
    else {
        /* parent directory = GISDBASE unless overridden */
        char tmp[1024];
        char *slash;

        grass_copy(tmp, sizeof(tmp), locbuf);
        slash = strrchr(tmp, '/');
        while (slash && slash[1] == 0) { /* strip trailing slashes */
            *slash = 0;
            slash = strrchr(tmp, '/');
        }
        if (!slash || slash == tmp) {
            hscl_set_error(HSCL_E_RANGE,
                           "grass_location <%s> has no parent directory",
                           locbuf);
            return HSCL_E_RANGE;
        }
        *slash = 0;
        if (o->grass_gisdbase && *o->grass_gisdbase)
            grass_copy(gisdbase, gdb_len, o->grass_gisdbase);
        else
            grass_copy(gisdbase, gdb_len, tmp);
        grass_copy(location, loc_len, slash + 1);
    }

    /* Pre-check the mapset directory so G_gisinit() cannot take the
     * process down with its own fatal error. */
    {
        char path[2048];
        int n = snprintf(path, sizeof(path), "%s/%s/%s", gisdbase, location,
                         mapset);

        if (n < 0 || (size_t)n >= sizeof(path)) {
            hscl_set_error(HSCL_E_RANGE, "GRASS session path too long");
            return HSCL_E_RANGE;
        }
        if (access(path, R_OK | X_OK) != 0) {
            hscl_set_error(HSCL_E_NOTFOUND,
                           "GRASS mapset <%s> not found (looked in %s)", mapset,
                           path);
            return HSCL_E_NOTFOUND;
        }
    }
    return HSCL_OK;
}

/* One G_gisinit() per process (GRASS limitation: it is a no-op after
 * the first call). Reuses an existing GRASS session when the GISRC
 * environment variable is set; otherwise writes a temporary GISRC. */
static int grass_bootstrap(const hscl_read_opts *o)
{
    if (g_grass_session)
        return HSCL_OK;

    const char *gisbase = o->grass_gisbase;

    if (gisbase && *gisbase)
        setenv("GISBASE", gisbase, 1);
    else if (!getenv("GISBASE"))
        setenv("GISBASE", HSCL_GRASS_GISBASE, 1);

    if (!getenv("GISRC")) {
        /* map@mapset for the session's MAPSET entry */
        char mapset[256];
        const char *at = strchr(o->grass_map, '@');
        char name[256];

        if (at) {
            size_t n = (size_t)(at - o->grass_map);

            if (n >= sizeof(name))
                n = sizeof(name) - 1;
            memcpy(name, o->grass_map, n);
            name[n] = 0;
            grass_copy(mapset, sizeof(mapset), at + 1);
        }
        else {
            grass_copy(name, sizeof(name), o->grass_map);
            grass_copy(mapset, sizeof(mapset), "PERMANENT");
        }
        if (!mapset[0])
            grass_copy(mapset, sizeof(mapset), "PERMANENT");

        char gisdbase[1024], location[512];
        int rc = grass_session_dirs(o, gisdbase, sizeof(gisdbase), location,
                                    sizeof(location), mapset);

        if (rc != HSCL_OK)
            return rc;

        const char *tmpdir = getenv("TMPDIR");

        if (!tmpdir || !*tmpdir)
            tmpdir = "/tmp";
        char rcpath[1200];

        snprintf(rcpath, sizeof(rcpath), "%s/hscl_gisrc_%d", tmpdir,
                 (int)getpid());
        FILE *f = fopen(rcpath, "w");

        if (!f) {
            hscl_set_error(HSCL_E_IO, "cannot create temporary GISRC <%s>",
                           rcpath);
            return HSCL_E_IO;
        }
        fprintf(f,
                "GISDBASE: %s\nLOCATION_NAME: %s\nLOCATION: %s\n"
                "MAPSET: %s\n",
                gisdbase, location, location, mapset);
        fclose(f);
        setenv("GISRC", rcpath, 1);
        g_grass_own_rc = 1;
    }

    G_gisinit("hscl");
    if (g_grass_own_rc)
        G_set_error_routine(grass_gis_error);
    g_grass_session = 1;
    return HSCL_OK;
}

/* Minimal scan of a hyper.json-style text for "key": [ float, ... ].
 * Returns a malloc'd array (*count entries) or NULL. */
static float *json_float_array(const char *text, const char *key, int *count)
{
    char pat[64];

    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(text, pat);

    if (!p)
        return NULL;
    p = strchr(p + strlen(pat), '[');
    if (!p)
        return NULL;
    p++;

    float *arr = NULL;
    int n = 0, cap = 16;

    arr = malloc((size_t)cap * sizeof(float));
    if (!arr)
        return NULL;
    while (*p && *p != ']') {
        char *end;
        double v = strtod(p, &end);

        if (end == p) {
            p++;
            continue;
        }
        p = end;
        if (n == cap) {
            int ncap = cap * 2;
            float *nar = realloc(arr, (size_t)ncap * sizeof(float));

            if (!nar) {
                free(arr);
                return NULL;
            }
            arr = nar;
            cap = ncap;
        }
        arr[n++] = (float)v;
    }
    *count = n;
    return arr;
}

/* hyper.json next to the raster3d cell file (GRASS 8.5+ grid3/<map>/
 * layout): band wavelengths and FWHMs when the importer recorded them.
 * Optional: both arrays stay NULL when absent. */
static void grass_read_hyper_json(const char *name, const char *mapset,
                                  hscl_cube_t *c)
{
    char cellpath[GPATH_MAX];

    G_file_name_misc(cellpath, "grid3", "cell", name, mapset);
    char *slash = strrchr(cellpath, '/');

    if (!slash)
        return;
    *slash = 0;
    char jsonpath[GPATH_MAX + 16];

    snprintf(jsonpath, sizeof(jsonpath), "%s/hyper.json", cellpath);
    FILE *f = fopen(jsonpath, "r");

    if (!f)
        return;
    if (fseek(f, 0, SEEK_END) != 0 || ftell(f) < 0) {
        fclose(f);
        return;
    }
    long len = ftell(f);
    rewind(f);
    char *text = malloc((size_t)len + 1);

    if (!text || fread(text, 1, (size_t)len, f) != (size_t)len) {
        free(text);
        fclose(f);
        return;
    }
    text[len] = 0;
    fclose(f);

    int nwl = 0, nfwhm = 0;

    float *wl = json_float_array(text, "wavelength", &nwl);

    if (wl && nwl == c->bands) {
        c->wavelength_nm = wl;
        wl = NULL;
    }
    free(wl);
    float *fwhm = json_float_array(text, "fwhm", &nfwhm);

    if (fwhm && nfwhm == c->bands) {
        c->fwhm_nm = fwhm;
        fwhm = NULL;
    }
    free(fwhm);
    free(text);
}

static int grass_read_impl(const hscl_read_opts *o, hscl_cube_t **out)
{
    int rc;

    rc = grass_bootstrap(o);
    if (rc != HSCL_OK)
        return rc;

    if (!g_rast3d_defaults) {
        /* Reads the 3D window from the current mapset's WIND; open()
         * then requires RASTER3D_DEFAULT_WINDOW (a caller-supplied
         * region would be copied into map->window and adjusted, so a
         * zeroed one is fatal). */
        Rast3d_init_defaults();
        Rast3d_set_error_fun(grass_rast3d_error);
        g_rast3d_defaults = 1;
    }

    /* map@mapset */
    char name[256], mapset[256];
    const char *at = strchr(o->grass_map, '@');
    size_t nlen;

    if (at) {
        nlen = (size_t)(at - o->grass_map);
        if (nlen == 0 || nlen >= sizeof(name)) {
            hscl_set_error(HSCL_E_RANGE, "bad grass_map <%s>", o->grass_map);
            return HSCL_E_RANGE;
        }
        memcpy(name, o->grass_map, nlen);
        name[nlen] = 0;
        grass_copy(mapset, sizeof(mapset), at + 1);
        if (!mapset[0])
            grass_copy(mapset, sizeof(mapset), "PERMANENT");
    }
    else {
        grass_copy(name, sizeof(name), o->grass_map);
        grass_copy(mapset, sizeof(mapset), "PERMANENT");
    }

    if (!G_find_raster3d(name, mapset)) {
        hscl_set_error(HSCL_E_NOTFOUND,
                       "raster3d map <%s@%s> not found in this location", name,
                       mapset);
        return HSCL_E_NOTFOUND;
    }

    RASTER3D_Map *map =
        Rast3d_open_cell_old(name, mapset, RASTER3D_DEFAULT_WINDOW, FCELL_TYPE,
                             RASTER3D_USE_CACHE_DEFAULT);
    g_grass_open_map = map;
    if (!map) {
        hscl_set_error(HSCL_E_IO, "cannot open raster3d map <%s@%s>: %s", name,
                       mapset, g_grass_msg[0] ? g_grass_msg : "unknown error");
        return HSCL_E_IO;
    }

    /* region.rows is the y (north-south) count, region.cols the x
     * (east-west) count; tileX tiles the x dimension. */
    const int width = map->region.cols;
    const int height = map->region.rows;
    const int depths = map->region.depths;

    int x0 = 0, y0 = 0, w = width, h = height;

    if (o->has_window) {
        x0 = o->x0;
        y0 = o->y0;
        w = o->w;
        h = o->h;
        if (w <= 0 || h <= 0 || x0 < 0 || y0 < 0 || x0 + w > width ||
            y0 + h > height) {
            hscl_set_error(HSCL_E_RANGE,
                           "window [%d,%d)+[%d,%d) px is outside the map "
                           "(%d x %d px)",
                           x0, x0 + w, y0, y0 + h, width, height);
            Rast3d_close(map);
            g_grass_open_map = NULL;
            return HSCL_E_RANGE;
        }
    }

    hscl_cube_t *c = cube_alloc(w, h, depths);

    if (!c) {
        Rast3d_close(map);
        g_grass_open_map = NULL;
        return hscl_errcode();
    }

    /* Tile-aligned streaming: one Rast3d_read_tile() per touched tile,
     * copying only the window's pixels. The tile buffer is [z][y][x]
     * with full-tile strides; clipped tiles are padded with NULLs of
     * the requested type (FCELL), and DCELL maps are converted on the
     * way out. */
    const RASTER3D_Region reg = map->region; /* POD copy: the map is
                                              * closed below */
    const int tx = map->tileX, ty = map->tileY, tz = map->tileZ;
    float *buf = malloc((size_t)map->tileSize * sizeof(float));

    if (!buf) {
        hscl_set_error(HSCL_E_MEM, "out of memory (tile buffer)");
        hscl_cube_free(c);
        Rast3d_close(map);
        g_grass_open_map = NULL;
        return HSCL_E_MEM;
    }

    const int xt0 = x0 / tx, xt1 = (x0 + w - 1) / tx;
    const int yt0 = y0 / ty, yt1 = (y0 + h - 1) / ty;
    const int zt0 = 0, zt1 = (depths - 1) / tz;

    for (int tzi = zt0; tzi <= zt1; tzi++) {
        for (int tyi = yt0; tyi <= yt1; tyi++) {
            for (int txi = xt0; txi <= xt1; txi++) {
                if (!Rast3d_tile_in_range(map, txi, tyi, tzi))
                    continue;
                const int tidx = Rast3d_tile2tile_index(map, txi, tyi, tzi);

                if (tidx < 0 || tidx >= map->nTiles)
                    continue;
                if (!Rast3d_read_tile(map, tidx, buf, FCELL_TYPE)) {
                    hscl_set_error(HSCL_E_IO,
                                   "raster3d: cannot read tile (%d,%d,%d) of "
                                   "<%s@%s>: %s",
                                   txi, tyi, tzi, name, mapset,
                                   g_grass_msg[0] ? g_grass_msg
                                                  : "unknown error");
                    free(buf);
                    hscl_cube_free(c);
                    Rast3d_close(map);
                    g_grass_open_map = NULL;
                    return HSCL_E_IO;
                }
                /* compute_clipped_tile_dimensions returns early for
                 * interior tiles WITHOUT writing rows/cols/depths, so
                 * seed them with the full tile dimensions. */
                int rows = ty, cols = tx, dz = tz, xRed, yRed, zRed;

                Rast3d_compute_clipped_tile_dimensions(
                    map, tidx, &rows, &cols, &dz, &xRed, &yRed, &zRed);
                const int ox = txi * tx, oy = tyi * ty, oz = tzi * tz;

                for (int zi = 0; zi < dz; zi++) {
                    const int z = oz + zi;

                    if (z < 0 || z >= depths)
                        continue;
                    for (int yi = 0; yi < rows; yi++) {
                        const int y = oy + yi;

                        if (y < y0 || y >= y0 + h)
                            continue;
                        for (int xi = 0; xi < cols; xi++) {
                            const int x = ox + xi;

                            if (x < x0 || x >= x0 + w)
                                continue;
                            const float v = buf[(size_t)zi * tx * ty +
                                                (size_t)yi * tx + xi];
                            if (!Rast3d_is_null_value_num(&v, FCELL_TYPE))
                                c->data[((size_t)(y - y0) * w + (x - x0)) *
                                            depths +
                                        z] = v;
                            /* NULL stays NaN */
                        }
                    }
                }
            }
        }
    }
    free(buf);
    Rast3d_close(map);
    g_grass_open_map = NULL;

    grass_read_hyper_json(name, mapset, c);

    c->has_georef = 1;
    c->north = reg.north;
    c->south = reg.south;
    c->east = reg.east;
    c->west = reg.west;
    c->ew_res = reg.ew_res;
    c->ns_res = reg.ns_res;
    c->top = reg.top;
    c->bottom = reg.bottom;
    c->tb_res = reg.tb_res;
    c->proj = reg.proj;
    c->zone = reg.zone;
    {
        char srcbuf[1536];

        snprintf(srcbuf, sizeof(srcbuf), "grass:%s@%s (%s)", name, mapset,
                 o->grass_location ? o->grass_location : "?");
        grass_copy(c->source, sizeof(c->source), srcbuf);
    }

    *out = c;
    return HSCL_OK;
}

static int grass_read(const hscl_read_opts *o, hscl_cube_t **out)
{
    g_grass_msg[0] = 0;

    /* Bridge GRASS fatal errors into the hscl channel: G_fatal_error
     * longjmps here instead of exiting, and the message was recorded
     * by grass_gis_error()/grass_rast3d_error() on the way. */
    jmp_buf *jb = G_fatal_longjmp(1);

    if (setjmp(*jb) != 0) {
        G_fatal_longjmp(0);
        if (g_grass_open_map) {
            Rast3d_close(g_grass_open_map);
            g_grass_open_map = NULL;
        }
        hscl_set_error(HSCL_E_IO, "GRASS/raster3d error: %s",
                       g_grass_msg[0] ? g_grass_msg : "(no message captured)");
        return HSCL_E_IO;
    }
    int rc = grass_read_impl(o, out);
    G_fatal_longjmp(0);
    return rc;
}

#endif /* HSCL_HAVE_GRASS */

/****************************************************************************
 * GDAL backend (GeoTIFF, ENVI, ...)
 ****************************************************************************/

static int g_gdal_ready;
static char g_gdal_msg[512];

static void gdal_silent_error(CPLErr eErr, CPLErrorNum num, const char *msg)
{
    (void)eErr;
    (void)num;
    if (msg && *msg)
        snprintf(g_gdal_msg, sizeof(g_gdal_msg), "%s", msg);
}

/* Case-insensitive prefix match. */
static int gdal_strncaseeq(const char *s, const char *key)
{
    while (*key) {
        if (tolower((unsigned char)*s) != tolower((unsigned char)*key))
            return 0;
        s++;
        key++;
    }
    return 1;
}

/* Parse "key = { v1, v2, ... }" (possibly multi-line) or
 * "key = scalar" from an ENVI header text. Returns a malloc'd array
 * or NULL. */
static float *envi_header_list(const char *text, const char *key, int *count)
{
    const char *p = text;
    size_t klen = strlen(key);

    *count = 0;
    while (*p) {
        /* key at the start of a line (leading spaces allowed) */
        const char *line = p;

        while (*line == ' ' || *line == '\t')
            line++;
        if (gdal_strncaseeq(line, key) &&
            (line[klen] == ' ' || line[klen] == '\t' || line[klen] == '=')) {
            const char *eq = strchr(line, '=');

            if (eq) {
                eq++;
                while (*eq == ' ' || *eq == '\t')
                    eq++;
                const char *end;

                if (*eq == '{') {
                    end = strchr(eq, '}');
                    if (!end)
                        end = eq + strlen(eq);
                }
                else {
                    end = strchr(eq, '\n');
                    if (!end)
                        end = eq + strlen(eq);
                }
                float *arr = NULL;
                int n = 0, cap = 16;
                char buf[64];
                size_t blen = 0;

                arr = malloc((size_t)cap * sizeof(float));
                if (!arr)
                    return NULL;
                /* Start after an opening brace: "{400.0" would make
                 * strtod() fail on the first token. */
                for (const char *q = (*eq == '{') ? eq + 1 : eq; q < end; q++) {
                    if (*q == ',' || *q == '\n' || *q == '\r' || *q == '\0') {
                        if (blen) {
                            buf[blen] = 0;
                            if (n == cap) {
                                int ncap = cap * 2;
                                float *nar =
                                    realloc(arr, (size_t)ncap * sizeof(float));

                                if (!nar) {
                                    free(arr);
                                    return NULL;
                                }
                                arr = nar;
                                cap = ncap;
                            }
                            arr[n++] = (float)strtod(buf, NULL);
                            blen = 0;
                        }
                        continue;
                    }
                    if (blen + 1 < sizeof(buf))
                        buf[blen++] = *q;
                }
                if (blen) {
                    buf[blen] = 0;
                    if (n < cap)
                        arr[n++] = (float)strtod(buf, NULL);
                }
                *count = n;
                return arr;
            }
        }
        p = strchr(p, '\n');
        if (!p)
            break;
        p++;
    }
    return NULL;
}

/* Companion .hdr of an ENVI data file (or the .hdr itself). */
static FILE *envi_open_hdr(const char *path)
{
    char cand[1024];
    size_t plen = strlen(path);
    FILE *f;

    if (plen >= sizeof(cand))
        return NULL;

    /* The path itself, when it already is a .hdr. */
    if (plen >= 4 && gdal_strncaseeq(path + plen - 4, ".hdr")) {
        f = fopen(path, "r");
        if (f)
            return f;
    }

    /* Replace the last extension with .hdr (the dot must be in the
     * file-name part, i.e. no '/' after it). */
    memcpy(cand, path, plen + 1);
    {
        char *ext = strrchr(cand, '.');

        if (ext && ext[1] && !strchr(ext + 1, '/') &&
            (size_t)(ext - cand) + 5 <= sizeof(cand)) {
            strcpy(ext + 1, "hdr");
            f = fopen(cand, "r");
            if (f)
                return f;
        }
    }

    /* Append .hdr (truncated candidates simply fail to open). */
    snprintf(cand, sizeof(cand), "%s.hdr", path);

    return fopen(cand, "r");
}

static int gdal_read_impl(const char *path, const hscl_read_opts *o,
                          hscl_cube_t **out)
{
    if (!g_gdal_ready) {
        CPLSetErrorHandler(gdal_silent_error);
        GDALAllRegister();
        g_gdal_ready = 1;
    }
    g_gdal_msg[0] = 0;

    GDALDatasetH ds =
        GDALOpenEx(path, GDAL_OF_RASTER | GDAL_OF_READONLY, NULL, NULL, NULL);

    if (!ds) {
        hscl_set_error(HSCL_E_IO, "GDAL cannot open <%s>: %s", path,
                       g_gdal_msg[0] ? g_gdal_msg : "unknown error");
        return HSCL_E_IO;
    }
    const int width = GDALGetRasterXSize(ds);
    const int height = GDALGetRasterYSize(ds);
    const int bands = GDALGetRasterCount(ds);

    if (bands <= 0) {
        GDALClose(ds);
        hscl_set_error(HSCL_E_UNSUPPORTED,
                       "<%s> has no raster bands (driver %s)", path,
                       GDALGetDriverShortName(GDALGetDatasetDriver(ds)));
        return HSCL_E_UNSUPPORTED;
    }

    int x0 = 0, y0 = 0, w = width, h = height;

    if (o->has_window) {
        x0 = o->x0;
        y0 = o->y0;
        w = o->w;
        h = o->h;
        if (w <= 0 || h <= 0 || x0 < 0 || y0 < 0 || x0 + w > width ||
            y0 + h > height) {
            hscl_set_error(HSCL_E_RANGE,
                           "window [%d,%d)+[%d,%d) px is outside <%s> "
                           "(%d x %d px)",
                           x0, x0 + w, y0, y0 + h, path, width, height);
            GDALClose(ds);
            return HSCL_E_RANGE;
        }
    }

    hscl_cube_t *c = cube_alloc(w, h, bands);

    if (!c) {
        GDALClose(ds);
        return hscl_errcode();
    }

    /* Per-band reads: BSQ ENVI files are band planes on disk anyway,
     * and GDALRasterIO converts any source type to float32. */
    float *row = malloc((size_t)w * h * sizeof(float));

    if (!row) {
        hscl_set_error(HSCL_E_MEM, "out of memory (row buffer)");
        hscl_cube_free(c);
        GDALClose(ds);
        return HSCL_E_MEM;
    }
    for (int z = 0; z < bands; z++) {
        GDALRasterBandH band = GDALGetRasterBand(ds, z + 1);
        int has_nodata = 0;
        const double nodata = GDALGetRasterNoDataValue(band, &has_nodata);

        g_gdal_msg[0] = 0;
        if (GDALRasterIO(band, GF_Read, x0, y0, w, h, row, w, h, GDT_Float32, 0,
                         0) != CE_None) {
            hscl_set_error(HSCL_E_IO, "GDAL cannot read band %d of <%s>: %s",
                           z + 1, path,
                           g_gdal_msg[0] ? g_gdal_msg : "unknown error");
            free(row);
            hscl_cube_free(c);
            GDALClose(ds);
            return HSCL_E_IO;
        }
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const float v = row[(size_t)y * w + x];

                if (has_nodata && (double)v == nodata)
                    continue; /* stays NaN */
                c->data[((size_t)y * w + x) * bands + z] = v;
            }
        }
    }
    free(row);

    /* Georeferencing: only for north-up, non-rotated transforms. */
    double gt[6];

    if (GDALGetGeoTransform(ds, gt) == CE_None && gt[2] == 0 && gt[4] == 0 &&
        gt[1] > 0 && gt[5] < 0) {
        c->has_georef = 1;
        c->west = gt[0];
        c->north = gt[3];
        c->ew_res = gt[1];
        c->ns_res = -gt[5];
        c->east = gt[0] + width * gt[1];
        c->south = gt[3] + height * gt[5];
    }

    /* Wavelengths/FWHM: ENVI headers carry them; for other drivers a
     * "WAVELENGTH" metadata item (dataset or band 1) is accepted. */
    {
        const char *drv = GDALGetDriverShortName(GDALGetDatasetDriver(ds));
        int n = 0;

        if (gdal_strncaseeq(drv, "ENVI")) {
            FILE *f = envi_open_hdr(path);

            if (f) {
                if (fseek(f, 0, SEEK_END) == 0) {
                    long len = ftell(f);

                    rewind(f);
                    if (len > 0) {
                        char *text = malloc((size_t)len + 1);

                        if (text &&
                            fread(text, 1, (size_t)len, f) == (size_t)len) {
                            text[len] = 0;
                            float *wl =
                                envi_header_list(text, "wavelength", &n);

                            if (wl && n == bands) {
                                c->wavelength_nm = wl;
                                wl = NULL;
                            }
                            free(wl);
                            float *fw = envi_header_list(text, "fwhm", &n);

                            if (fw && n == bands) {
                                c->fwhm_nm = fw;
                                fw = NULL;
                            }
                            free(fw);
                        }
                        free(text);
                    }
                }
                fclose(f);
            }
        }
        if (!c->wavelength_nm) {
            const char *item = GDALGetMetadataItem(ds, "WAVELENGTH", NULL);

            if (!item) {
                item = GDALGetMetadataItem(GDALGetRasterBand(ds, 1),
                                           "WAVELENGTH", NULL);
            }
            if (item && *item) {
                int cap = 16;
                float *wl = malloc((size_t)cap * sizeof(float));

                if (wl) {
                    const char *p = item;
                    int nwl = 0;

                    while (*p && nwl < cap) {
                        char *end;
                        double v = strtod(p, &end);

                        if (end == p) {
                            p++;
                            continue;
                        }
                        p = end;
                        wl[nwl++] = (float)v;
                    }
                    if (nwl == bands)
                        c->wavelength_nm = wl;
                    else
                        free(wl);
                }
            }
        }
    }

    snprintf(c->source, sizeof(c->source), "%s:%s",
             GDALGetDriverShortName(GDALGetDatasetDriver(ds)), path);
    GDALClose(ds);
    *out = c;
    return HSCL_OK;
}

/****************************************************************************
 * Dispatch
 ****************************************************************************/

int hscl_cube_read_file(const char *path, const hscl_read_opts *opts,
                   hscl_cube_t **cube)
{
    if (!opts || !cube) {
        hscl_set_error(HSCL_E_RANGE, "hscl_cube_read_file: invalid arguments");
        return HSCL_E_RANGE;
    }
    if (opts->grass_map) {
#ifdef HSCL_HAVE_GRASS
        return grass_read(opts, cube);
#else
        hscl_set_error(HSCL_E_UNSUPPORTED,
                       "this build has no GRASS raster3d backend; rebuild "
                       "with -DHSCL_WITH_GRASS=ON and a GRASS prefix "
                       "(-DHSCL_GRASS_PREFIX=...)");
        return HSCL_E_UNSUPPORTED;
#endif
    }
    if (!path || !*path) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_cube_read_file: path required when grass_map is "
                       "not set");
        return HSCL_E_RANGE;
    }
    return gdal_read_impl(path, opts, cube);
}