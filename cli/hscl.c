/****************************************************************************
 *
 * MODULE:       hscl (command)
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin@gmail.com>
 * PURPOSE:      P9: the hscl command. A thin layer over the public C
 *               API (include/hscl.h) only: it parses arguments, calls
 *               the library and formats the output. No computation
 *               happens here. Subcommands (Section 0 of TODO.md):
 *
 *                 hscl info     [--json] [--devices]
 *                 hscl fetch    [variant|all] [--json]
 *                 hscl selftest [--json]
 *                 hscl features CUBE [OUTDIR] [--pca K] [--no-spat]
 *                               [--no-spec] [cube options]
 *                 hscl denoise  CUBE OUT [--model NAME] [--to-native F]
 *                               [cube options]
 *                 hscl cluster  CUBE [OUTDIR] --k K [cube options]
 *                 hscl probe    CUBE [OUTDIR] --labels FILE
 *                               [--method M] [--k K] [cube options]
 *                 hscl change   A B [OUTDIR] [cube options]
 *                 hscl search   DB.npy --query Q.npy [--k K]
 *
 *               CUBE is a GeoTIFF / ENVI / any GDAL raster, or a GRASS
 *               raster3d with the --grass-* options. Cube options:
 *               --profile, --precision, --models-dir, --spat-ckpt,
 *               --spec-ckpt, --dn-ckpt, --overlap, --batch, --scale,
 *               --bands, --gsd, --no-mm, --json, --quiet.
 *
 *               Everything goes to stdout (the results, or one JSON
 *               document with --json); progress and errors go to
 *               stderr. Exit code 0 on success.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "hscl.h"

/* ------------------------------------------------------------------ */
/* Output state and the library's reporting sinks.                    */

static int g_json = 0;  /* --json: one JSON document on stdout. */
static int g_quiet = 0; /* --quiet: no progress on stderr. */

static void cli_progress(void *user, double frac, const char *stage)
{
    (void)user;
    if (g_quiet)
        return;
    fprintf(stderr, "\r[%s] %5.1f%%", stage, frac * 100.0);
    fflush(stderr);
}

static void cli_log(void *user, int level, const char *msg)
{
    (void)user;
    if (g_quiet && level == 0)
        return;
    fprintf(stderr, "hscl: %s\n", msg);
}

static void cli_progress_done(void)
{
    if (!g_quiet)
        fprintf(stderr, "\n");
}

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ------------------------------------------------------------------ */
/* Small helpers: paths, errors, JSON.                                 */

/* Fail with the library message: "hscl: <what>: <errmsg>" on stderr,
 * exit code 1. */
static int fail(const char *what, const char *err)
{
    fprintf(stderr, "hscl: %s: %s\n", what, err && *err ? err : hscl_errmsg());
    cli_progress_done();
    return 1;
}

/* The path's file name without its extension. */
static void stem_of(char *out, size_t n, const char *path)
{
    const char *base = strrchr(path, '/');
    char *dot;

    base = base ? base + 1 : path;
    snprintf(out, n, "%s", base);
    dot = strrchr(out, '.');
    if (dot && dot != out)
        *dot = 0;
}

/* The path's directory ("." when the path has no slash). */
static void dir_of(char *out, size_t n, const char *path)
{
    const char *slash = strrchr(path, '/');
    size_t m;

    if (!slash) {
        snprintf(out, n, ".");
        return;
    }
    m = (size_t)(slash - path);
    if (m >= n)
        m = n - 1;
    memcpy(out, path, m);
    out[m] = 0;
}

/* dir/stem+suffix, with dir "." or NULL meaning the bare name. */
static void product_path(char *out, size_t n, const char *dir, const char *stem,
                         const char *suffix)
{
    if (!dir || !*dir || strcmp(dir, ".") == 0)
        snprintf(out, n, "%s%s", stem, suffix);
    else
        snprintf(out, n, "%s/%s%s", dir, stem, suffix);
}

/* JSON string escaping into out (truncated, always NUL-terminated). */
static void json_escape(char *out, size_t n, const char *s)
{
    size_t o = 0;

    if (!s)
        s = "";
    for (; *s && o + 6 < n; s++) {
        unsigned char c = (unsigned char)*s;

        if (c == '"' || c == '\\') {
            out[o++] = '\\';
            out[o++] = (char)c;
        }
        else if (c == '\n') {
            out[o++] = '\\';
            out[o++] = 'n';
        }
        else if (c == '\r') {
            out[o++] = '\\';
            out[o++] = 'r';
        }
        else if (c == '\t') {
            out[o++] = '\\';
            out[o++] = 't';
        }
        else if (c < 0x20)
            o += (size_t)snprintf(out + o, n - o, "\\u%04x", c);
        else
            out[o++] = (char)c;
    }
    out[o] = 0;
}

/* ------------------------------------------------------------------ */
/* Contexts, models, cube reading: the shared plumbing of the cube
 * subcommands. */

typedef struct {
    const char *profile;   /* --profile S */
    const char *precision; /* --precision fp32|fp16 */
    const char *models_dir;
    const char *spat_ckpt, *spec_ckpt, *dn_ckpt;
    int mm; /* MetaMonitor slots on (default). */
} ctx_opts_t;

static hscl_ctx *make_ctx(const ctx_opts_t *co, char *err)
{
    hscl_ctx_options_t o;
    int p, pr;

    hscl_ctx_options_default(&o);
    if (co->profile && (p = hscl_profile_parse(co->profile)) >= 0)
        o.profile = (hscl_profile)p;
    if (co->precision && (pr = hscl_precision_parse(co->precision)) >= 0)
        o.precision = (hscl_precision)pr;
    o.metamonitor = co->mm;
    o.progress = cli_progress;
    o.log = cli_log;
    return hscl_ctx_create(&o, err, 512);
}

/* Load one model kind, honouring the explicit checkpoint overrides. */
static hscl_model *load_kind(hscl_ctx *ctx, hscl_model_kind kind,
                             const char *ckpt, const char *models_dir,
                             char *err)
{
    hscl_model_options_t o;

    hscl_model_options_default(&o);
    o.path = ckpt;
    o.models_dir = models_dir;
    return hscl_model_load(ctx, kind, NULL, &o, err, 512);
}

/* ------------------------------------------------------------------ */
/* The cube subcommands' shared argument parsing. */

typedef struct {
    ctx_opts_t ctxo;
    /* GRASS / window read options. */
    const char *grass_map, *grass_location, *grass_gisdbase, *grass_gisbase;
    int has_window, x0, y0, w, h;
    /* Run options. */
    int scale, scale_set;  /* HSCL_SCALE_*, --scale seen */
    const char *bands;     /* --bands spec */
    double gsd;            /* --gsd */
    int overlap;           /* --overlap */
    int batch;             /* --batch */
    int pca_k;             /* --pca (features) */
    int no_spat, no_spec;  /* --no-spat / --no-spec (features) */
    const char *model;     /* --model (denoise) */
    const char *to_native; /* --to-native (denoise) */
    int k;                 /* --k (cluster / probe / search) */
    int weighted;          /* --weighted (probe) */
    const char *labels;    /* --labels (probe) */
    const char *method;    /* --method (probe) */
    /* Positionals. */
    const char *path, *path2, *outdir;
    int has_path, has_path2;
} cube_args_t;

static int parse_cube_args(int argc, char **argv, cube_args_t *ca,
                           const char *usage, int allow_path2)
{
    memset(ca, 0, sizeof(*ca));
    ca->ctxo.mm = 1;
    for (int a = 2; a < argc; a++) {
        const char *v = a + 1 < argc ? argv[a + 1] : NULL;

#define NEEDOPT(flag)                                                          \
    if (!v) {                                                                  \
        fprintf(stderr, "hscl %s: %s needs a value\n", usage, flag);           \
        return 1;                                                              \
    }
        if (strcmp(argv[a], "--json") == 0)
            g_json = 1;
        else if (strcmp(argv[a], "--quiet") == 0)
            g_quiet = 1;
        else if (strcmp(argv[a], "--no-mm") == 0)
            ca->ctxo.mm = 0;
        else if (strcmp(argv[a], "--profile") == 0) {
            NEEDOPT("--profile")
            ca->ctxo.profile = v;
            a++;
        }
        else if (strcmp(argv[a], "--precision") == 0) {
            NEEDOPT("--precision")
            ca->ctxo.precision = v;
            a++;
        }
        else if (strcmp(argv[a], "--models-dir") == 0) {
            NEEDOPT("--models-dir")
            ca->ctxo.models_dir = v;
            a++;
        }
        else if (strcmp(argv[a], "--spat-ckpt") == 0) {
            NEEDOPT("--spat-ckpt")
            ca->ctxo.spat_ckpt = v;
            a++;
        }
        else if (strcmp(argv[a], "--spec-ckpt") == 0) {
            NEEDOPT("--spec-ckpt")
            ca->ctxo.spec_ckpt = v;
            a++;
        }
        else if (strcmp(argv[a], "--dn-ckpt") == 0) {
            NEEDOPT("--dn-ckpt")
            ca->ctxo.dn_ckpt = v;
            a++;
        }
        else if (strcmp(argv[a], "--grass-map") == 0) {
            NEEDOPT("--grass-map")
            ca->grass_map = v;
            a++;
        }
        else if (strcmp(argv[a], "--grass-location") == 0) {
            NEEDOPT("--grass-location")
            ca->grass_location = v;
            a++;
        }
        else if (strcmp(argv[a], "--grass-gisdbase") == 0) {
            NEEDOPT("--grass-gisdbase")
            ca->grass_gisdbase = v;
            a++;
        }
        else if (strcmp(argv[a], "--grass-gisbase") == 0) {
            NEEDOPT("--grass-gisbase")
            ca->grass_gisbase = v;
            a++;
        }
        else if (strcmp(argv[a], "--win") == 0) {
            if (a + 4 >= argc) {
                fprintf(stderr, "hscl %s: --win needs x0 y0 w h\n", usage);
                return 1;
            }
            ca->has_window = 1;
            ca->x0 = atoi(argv[a + 1]);
            ca->y0 = atoi(argv[a + 2]);
            ca->w = atoi(argv[a + 3]);
            ca->h = atoi(argv[a + 4]);
            a += 4;
        }
        else if (strcmp(argv[a], "--scale") == 0) {
            NEEDOPT("--scale")
            if (strcmp(v, "none") == 0)
                ca->scale = HSCL_SCALE_NONE;
            else if (strcmp(v, "reflectance") == 0)
                ca->scale = HSCL_SCALE_REFLECTANCE;
            else if (strcmp(v, "minmax") == 0)
                ca->scale = HSCL_SCALE_MINMAX;
            else {
                fprintf(stderr,
                        "hscl %s: --scale must be none|reflectance|minmax\n",
                        usage);
                return 1;
            }
            ca->scale_set = 1;
            a++;
        }
        else if (strcmp(argv[a], "--bands") == 0) {
            NEEDOPT("--bands")
            ca->bands = v;
            a++;
        }
        else if (strcmp(argv[a], "--gsd") == 0) {
            NEEDOPT("--gsd")
            ca->gsd = atof(v);
            a++;
        }
        else if (strcmp(argv[a], "--overlap") == 0) {
            NEEDOPT("--overlap")
            ca->overlap = atoi(v);
            a++;
        }
        else if (strcmp(argv[a], "--batch") == 0) {
            NEEDOPT("--batch")
            ca->batch = atoi(v);
            a++;
        }
        else if (strcmp(argv[a], "--pca") == 0) {
            NEEDOPT("--pca")
            ca->pca_k = atoi(v);
            a++;
        }
        else if (strcmp(argv[a], "--no-spat") == 0)
            ca->no_spat = 1;
        else if (strcmp(argv[a], "--no-spec") == 0)
            ca->no_spec = 1;
        else if (strcmp(argv[a], "--model") == 0) {
            NEEDOPT("--model")
            ca->model = v;
            a++;
        }
        else if (strcmp(argv[a], "--to-native") == 0) {
            NEEDOPT("--to-native")
            ca->to_native = v;
            a++;
        }
        else if (strcmp(argv[a], "--k") == 0) {
            NEEDOPT("--k")
            ca->k = atoi(v);
            a++;
        }
        else if (strcmp(argv[a], "--weighted") == 0)
            ca->weighted = 1;
        else if (strcmp(argv[a], "--labels") == 0) {
            NEEDOPT("--labels")
            ca->labels = v;
            a++;
        }
        else if (strcmp(argv[a], "--method") == 0) {
            NEEDOPT("--method")
            ca->method = v;
            a++;
        }
        else if (argv[a][0] == '-') {
            fprintf(stderr, "hscl %s: unknown option <%s>\n", usage, argv[a]);
            return 1;
        }
        else if (!ca->has_path) {
            ca->path = argv[a];
            ca->has_path = 1;
        }
        else if (allow_path2 && !ca->has_path2) {
            ca->path2 = argv[a];
            ca->has_path2 = 1;
        }
        else if (!ca->outdir)
            ca->outdir = argv[a];
        else {
            fprintf(stderr, "hscl %s: unexpected argument <%s>\n", usage,
                    argv[a]);
            return 1;
        }
#undef NEEDOPT
    }
    return 0;
}

/* The GRASS / window read options as the library's read options. */
static int read_cube(const cube_args_t *ca, hscl_cube_t **cube, char *err)
{
    hscl_read_opts o;

    hscl_read_opts_default(&o);
    o.grass_map = ca->grass_map;
    o.grass_location = ca->grass_location;
    o.grass_gisdbase = ca->grass_gisdbase;
    o.grass_gisbase = ca->grass_gisbase;
    o.has_window = ca->has_window;
    o.x0 = ca->x0;
    o.y0 = ca->y0;
    o.w = ca->w;
    o.h = ca->h;
    return hscl_cube_read(ca->path, &o, cube, err, 512);
}

/* Read + prepare one cube with the shared options (a NULL path reads
 * the GRASS map). The library messages carry the file names. */
static int prepare_one(const cube_args_t *ca, hscl_cube_t **cube,
                       hscl_prepared **prep, char *err)
{
    hscl_prep_options_t popts;
    int rc;

    rc = read_cube(ca, cube, err);
    if (rc != HSCL_OK)
        return rc;
    hscl_prep_options_default(&popts);
    popts.scale = ca->scale;
    popts.bands = ca->bands;
    popts.gsd = ca->gsd;
    return hscl_prepare(*cube, &popts, prep, err, 512);
}

/* The models both encoders and the fused product need: loads spat
 * when want_spat, spec when want_spec (either may stay NULL). */
static int load_encoders(hscl_ctx *ctx, const cube_args_t *ca, int want_spat,
                         int want_spec, hscl_model **spat, hscl_model **spec,
                         char *err)
{
    *spat = *spec = NULL;
    if (want_spat) {
        *spat = load_kind(ctx, HSCL_SPAT, ca->ctxo.spat_ckpt,
                          ca->ctxo.models_dir, err);
        if (!*spat)
            return 1;
    }
    if (want_spec) {
        *spec = load_kind(ctx, HSCL_SPEC, ca->ctxo.spec_ckpt,
                          ca->ctxo.models_dir, err);
        if (!*spec)
            return 1;
    }
    return 0;
}

/* Run the encoders over a prepared cube. */
static int run_features(hscl_model *spat, hscl_model *spec, hscl_prepared *prep,
                        const cube_args_t *ca, hscl_features **f, char *err)
{
    hscl_features_options_t fopts;

    hscl_features_options_default(&fopts);
    fopts.overlap = ca->overlap;
    fopts.pca_k = ca->pca_k;
    fopts.batch = ca->batch;
    return hscl_features_run(spat, spec, prep, &fopts, f, err, 512);
}

/* tile_valid (int, the features product) -> the unsigned-char mask the
 * heads take. */
static void valid_mask(const int *tile_valid, int ntiles, unsigned char *out)
{
    int i;

    for (i = 0; i < ntiles; i++)
        out[i] = tile_valid[i] ? 1 : 0;
}

/* Per-pixel map stamping: one float value per pixel, labelled by the
 * first tile covering it (with overlap, the earlier tile wins); tiles
 * with lab < 0 leave their pixels to later tiles. */
static void stamp_map(float *map, int height, int width, int ntiles, int tile,
                      const int *x0, const int *y0, const int *lab)
{
    int i, t, px, py;

    for (i = 0; i < height * width; i++)
        map[i] = -1.0f;
    for (t = 0; t < ntiles; t++) {
        if (lab[t] < 0)
            continue;
        for (py = y0[t]; py < y0[t] + tile && py < height; py++)
            for (px = x0[t]; px < x0[t] + tile && px < width; px++) {
                size_t idx = (size_t)py * width + px;

                if (map[idx] < 0.0f)
                    map[idx] = (float)lab[t];
            }
    }
}

/* The output directory of a cube command: --outdir, else the input
 * cube's directory, else ".". */
static void outdir_of(char *out, size_t n, const cube_args_t *ca)
{
    if (ca->outdir)
        snprintf(out, n, "%s", ca->outdir);
    else if (ca->path)
        dir_of(out, n, ca->path);
    else
        snprintf(out, n, ".");
}

/* ------------------------------------------------------------------ */
/* hscl info. */

static const char *wt_name(int st)
{
    switch (st) {
    case HSCL_WT_MISSING:
        return "missing";
    case HSCL_WT_PRESENT:
        return "present";
    default:
        return "unconverted";
    }
}

static int cmd_info(int argc, char **argv)
{
    static const char *const variants[] = {"spat", "spec", "denoise-gaussian",
                                           "denoise-complex"};
    int list_devices = 0, status[4], i;
    char err[512], dir[4096];
    hscl_ctx *ctx = NULL;

    for (int a = 2; a < argc; a++) {
        if (strcmp(argv[a], "--json") == 0)
            g_json = 1;
        else if (strcmp(argv[a], "--quiet") == 0)
            g_quiet = 1;
        else if (strcmp(argv[a], "--devices") == 0)
            list_devices = 1;
        else {
            fprintf(stderr, "hscl info: unknown option <%s>\n", argv[a]);
            return 1;
        }
    }
    if (list_devices)
        hscl_list_devices(stdout);

    if (hscl_default_models_dir(dir, sizeof(dir)) != HSCL_OK) {
        fprintf(stderr, "hscl: models directory: %s\n", hscl_errmsg());
        return 1;
    }
    for (i = 0; i < 4; i++) {
        status[i] = HSCL_WT_MISSING;
        if (hscl_weights_status(variants[i], &status[i], err, sizeof(err)) !=
            HSCL_OK)
            status[i] = HSCL_WT_MISSING;
    }

    /* A missing device is a report, not a failure: exit 0. */
    ctx = make_ctx(&(ctx_opts_t){.mm = 0}, err);

    if (g_json) {
        char d[4200];

        json_escape(d, sizeof(d), dir);
        printf("{\"version\":\"%s\",\"abi\":%d,\"models_dir\":\"%s\",\n",
               hscl_version(), hscl_abi_version(), d);
        printf(" \"weights\":{\"spat\":\"%s\",\"spec\":\"%s\","
               "\"denoise-gaussian\":\"%s\",\"denoise-complex\":\"%s\"}",
               wt_name(status[0]), wt_name(status[1]), wt_name(status[2]),
               wt_name(status[3]));
        if (ctx) {
            char name[256], plat[256], reason[256];

            json_escape(name, sizeof(name), hscl_ctx_device_name(ctx));
            json_escape(plat, sizeof(plat), hscl_ctx_platform_name(ctx));
            json_escape(reason, sizeof(reason), hscl_ctx_profile_reason(ctx));
            printf(",\n \"device\":{\"name\":\"%s\",\"platform\":\"%s\","
                   "\"profile\":\"%s\",\"reason\":\"%s\"}}\n",
                   name, plat, hscl_profile_name(hscl_ctx_profile(ctx)),
                   reason);
        }
        else {
            char e[256];

            json_escape(e, sizeof(e), err);
            printf(",\n \"device\":null,\"error\":\"%s\"}\n", e);
        }
        if (ctx)
            hscl_ctx_destroy(ctx);
        return 0;
    }

    printf("hscl %s (ABI %d)\n", hscl_version(), hscl_abi_version());
    printf("models: %s\n", dir);
    for (i = 0; i < 4; i++)
        printf("  %-18s %s\n", variants[i], wt_name(status[i]));
    if (!ctx) {
        printf("device: none (%s)\n", err);
        return 0;
    }
    printf("device: %s on %s\n", hscl_ctx_device_name(ctx),
           hscl_ctx_platform_name(ctx));
    printf("profile: %s (%s)\n", hscl_profile_name(hscl_ctx_profile(ctx)),
           hscl_ctx_profile_reason(ctx));
    hscl_ctx_destroy(ctx);
    return 0;
}

/* ------------------------------------------------------------------ */
/* hscl fetch. */

static int cmd_fetch(int argc, char **argv)
{
    const char *variant = "all";
    int got_variant = 0;
    char err[512], dir[4096];
    int rc;

    for (int a = 2; a < argc; a++) {
        if (strcmp(argv[a], "--json") == 0)
            g_json = 1;
        else if (strcmp(argv[a], "--quiet") == 0)
            g_quiet = 1;
        else if (argv[a][0] == '-') {
            fprintf(stderr, "hscl fetch: unknown option <%s>\n", argv[a]);
            return 1;
        }
        else if (got_variant) {
            fprintf(stderr, "hscl fetch: one variant at a time\n");
            return 1;
        }
        else {
            variant = argv[a];
            got_variant = 1;
        }
    }
    rc = hscl_fetch(variant, cli_progress, NULL, err, sizeof(err));
    cli_progress_done();
    if (rc != HSCL_OK)
        return fail("fetch", err);
    if (hscl_default_models_dir(dir, sizeof(dir)) != HSCL_OK)
        snprintf(dir, sizeof(dir), "?");
    if (g_json) {
        char d[4200];

        json_escape(d, sizeof(d), dir);
        printf("{\"variant\":\"%s\",\"ok\":true,\"dir\":\"%s\"}\n", variant, d);
    }
    else
        printf("fetched %s into %s\n", variant, dir);
    return 0;
}

/* ------------------------------------------------------------------ */
/* hscl selftest: the built-in checks. All of them are synthetic (a
 * write/read round-trip, one smooth tile per pipeline), so they run
 * anywhere; the denoise and features checks skip when their checkpoint
 * is not present. */

typedef struct {
    const char *name;
    int state; /* 0 pass, 1 fail, 2 skip */
    char note[512];
} st_item_t;

static void st_run(const char *name, int (*fn)(char *, size_t), st_item_t *it)
{
    int rc;

    rc = fn(it->note, sizeof(it->note));
    it->name = name;
    it->state = rc == HSCL_OK ? 0 : rc < 0 ? 1 : 2;
}

static int st_version(char *note, size_t noten)
{
    if (!hscl_version() || !*hscl_version()) {
        snprintf(note, noten, "empty version");
        return HSCL_E_INTERNAL;
    }
    if (hscl_abi_version() != HSCL_ABI_VERSION) {
        snprintf(note, noten, "ABI %d != %d", hscl_abi_version(),
                 HSCL_ABI_VERSION);
        return HSCL_E_INTERNAL;
    }
    snprintf(note, noten, "version %s, ABI %d", hscl_version(),
             hscl_abi_version());
    return HSCL_OK;
}

static int st_ctx(char *note, size_t noten)
{
    char err[512];
    hscl_ctx *ctx = make_ctx(&(ctx_opts_t){.mm = 0}, err);

    if (!ctx) {
        snprintf(note, noten, "%s", err);
        return HSCL_E_IO;
    }
    snprintf(note, noten, "%s [%s]", hscl_ctx_device_name(ctx),
             hscl_profile_name(hscl_ctx_profile(ctx)));
    hscl_ctx_destroy(ctx);
    return HSCL_OK;
}

static int st_npy(char *note, size_t noten)
{
    static const int dims[2] = {3, 2};
    float w[6] = {0, 1, 2, 3, 4, 5}, *r = NULL;
    int nd = 0, *rd = NULL;
    char path[64];
    int rc;

    snprintf(path, sizeof(path), "/tmp/hscl_selftest_%d.npy", (int)getpid());
    rc = hscl_write_npy(path, w, 2, dims, note, noten);
    if (rc != HSCL_OK)
        return rc;
    rc = hscl_read_npy(path, &r, &nd, &rd, note, noten);
    if (rc != HSCL_OK)
        return rc;
    if (nd != 2 || rd[0] != 3 || rd[1] != 2 || r[5] != 5.0f) {
        free(r);
        free(rd);
        snprintf(note, noten, "round-trip mismatch");
        return HSCL_E_FORMAT;
    }
    free(r);
    free(rd);
    remove(path);
    snprintf(note, noten, "write/read round-trip ok");
    return HSCL_OK;
}

/* The denoise check: one synthetic 64x64x191 tile through the graph. */
static int st_denoise(char *note, size_t noten)
{
    char err[512];
    int st;
    hscl_ctx *ctx = NULL;
    hscl_model *m = NULL;
    hscl_prepared *prep = NULL;
    hscl_cube_t *cube = NULL, *out = NULL;
    hscl_prep_options_t popts;
    size_t n, i;
    int finite = 0;
    int rc;

    rc = hscl_weights_status("denoise-gaussian", &st, err, sizeof(err));
    if (rc != HSCL_OK || st != HSCL_WT_PRESENT) {
        snprintf(note, noten, "checkpoint %s",
                 rc != HSCL_OK           ? "unknown"
                 : st == HSCL_WT_MISSING ? "missing"
                                         : "not at the pinned size");
        return 2;
    }
    ctx = make_ctx(&(ctx_opts_t){.mm = 0}, err);
    if (!ctx) {
        snprintf(note, noten, "%s", err);
        return HSCL_E_IO;
    }
    m = load_kind(ctx, HSCL_DENOISE_GAUSSIAN, NULL, NULL, err);
    if (!m) {
        snprintf(note, noten, "%s", err);
        goto done;
    }
    /* Smooth synthetic cube with one nodata pixel. */
    cube = calloc(1, sizeof(*cube));
    if (!cube) {
        rc = HSCL_E_MEM;
        goto done;
    }
    cube->width = 64;
    cube->height = 64;
    cube->bands = 191;
    cube->owned = 1;
    n = 64 * 64 * 191;
    cube->data = malloc(n * sizeof(float));
    if (!cube->data) {
        rc = HSCL_E_MEM;
        goto done;
    }
    for (i = 0; i < n; i++) {
        int x = (int)(i % 64), y = (int)((i / 64) % 64);

        cube->data[i] = (float)(1000.0 + 500.0 * sin(0.1 * x + 0.05 * i) +
                                10.0 * sin(0.3 * (double)y));
    }
    cube->data[(32 * 64 + 32) * 191] = NAN; /* nodata pixel */
    hscl_prep_options_default(&popts);
    popts.scale = HSCL_SCALE_MINMAX;
    rc = hscl_prepare(cube, &popts, &prep, err, sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    rc = hscl_denoise(m, prep, NULL, &out, err, sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    n = (size_t)out->width * out->height * out->bands;
    for (i = 0; i < n; i++)
        finite += isfinite(out->data[i]);
    if (finite < (int)(n * 0.9)) {
        snprintf(note, noten, "only %zu/%zu finite", (size_t)finite, n);
        rc = HSCL_E_INTERNAL;
        goto done;
    }
    snprintf(note, noten, "64x64x191 tile denoised, %zu finite values",
             (size_t)finite);
    rc = HSCL_OK;
done:
    if (rc != HSCL_OK && note[0] == 0)
        snprintf(note, noten, "%s", err);
    hscl_cube_free(out);
    hscl_prepared_free(prep);
    hscl_cube_free(cube);
    hscl_model_free(m);
    hscl_ctx_destroy(ctx);
    return rc;
}

/* The features check: one synthetic 64x64x100 tile through both
 * encoders. */
static int st_features(char *note, size_t noten)
{
    char err[512];
    int st1, st2;
    hscl_ctx *ctx = NULL;
    hscl_model *spat = NULL, *spec = NULL;
    hscl_prepared *prep = NULL;
    hscl_cube_t *cube = NULL;
    hscl_features *f = NULL;
    hscl_features_options_t fopts;
    const hscl_tensor_t *t;
    size_t n, i;
    int finite = 0;
    int rc;

    rc = hscl_weights_status("spat", &st1, err, sizeof(err));
    if (rc == HSCL_OK)
        rc = hscl_weights_status("spec", &st2, err, sizeof(err));
    if (rc != HSCL_OK || st1 != HSCL_WT_PRESENT || st2 != HSCL_WT_PRESENT) {
        snprintf(note, noten, "encoder checkpoints not present");
        return 2;
    }
    ctx = make_ctx(&(ctx_opts_t){.mm = 0}, err);
    if (!ctx) {
        snprintf(note, noten, "%s", err);
        return HSCL_E_IO;
    }
    spat = load_kind(ctx, HSCL_SPAT, NULL, NULL, err);
    if (!spat)
        goto fail;
    spec = load_kind(ctx, HSCL_SPEC, NULL, NULL, err);
    if (!spec)
        goto fail;
    cube = calloc(1, sizeof(*cube));
    if (!cube) {
        rc = HSCL_E_MEM;
        goto fail;
    }
    cube->width = 64;
    cube->height = 64;
    cube->bands = 100;
    cube->owned = 1;
    n = 64 * 64 * 100;
    cube->data = malloc(n * sizeof(float));
    if (!cube->data) {
        rc = HSCL_E_MEM;
        goto fail;
    }
    for (i = 0; i < n; i++)
        cube->data[i] = (float)(0.5 + 0.5 * sin(0.01 * (double)i));
    rc = hscl_prepare(cube, NULL, &prep, err, sizeof(err));
    if (rc != HSCL_OK)
        goto fail;
    hscl_features_options_default(&fopts);
    rc = hscl_features_run(spat, spec, prep, &fopts, &f, err, sizeof(err));
    if (rc != HSCL_OK)
        goto fail;
    t = hscl_features_tensor(f, "spat_tokens");
    if (!t) {
        rc = HSCL_E_INTERNAL;
        goto fail;
    }
    n = (size_t)t->dims[0] * t->dims[1] * t->dims[2];
    for (i = 0; i < n; i++)
        finite += isfinite(t->data[i]);
    if (finite == 0) {
        rc = HSCL_E_INTERNAL;
        goto fail;
    }
    snprintf(note, noten, "64x64x100 tile, %d tokens, %zu finite values",
             hscl_features_int(f, "ntiles"), (size_t)finite);
    rc = HSCL_OK;
    goto done;
fail:
    if (note[0] == 0)
        snprintf(note, noten, "%s", err);
    if (rc == HSCL_OK)
        rc = HSCL_E_INTERNAL;
done:
    hscl_features_free(f);
    hscl_prepared_free(prep);
    hscl_cube_free(cube);
    hscl_model_free(spat);
    hscl_model_free(spec);
    hscl_ctx_destroy(ctx);
    return rc;
}

static int cmd_selftest(int argc, char **argv)
{
    st_item_t items[6];
    int i, fails = 0;

    for (int a = 2; a < argc; a++) {
        if (strcmp(argv[a], "--json") == 0)
            g_json = 1;
        else if (strcmp(argv[a], "--quiet") == 0)
            g_quiet = 1;
        else {
            fprintf(stderr, "hscl selftest: unknown option <%s>\n", argv[a]);
            return 1;
        }
    }
    st_run("version", st_version, &items[0]);
    st_run("device", st_ctx, &items[1]);
    st_run("npy", st_npy, &items[2]);
    st_run("denoise", st_denoise, &items[3]);
    st_run("features", st_features, &items[4]);
    items[5].name = "weights";
    items[5].state = 0;
    snprintf(items[5].note, sizeof(items[5].note), "see hscl info");

    for (i = 0; i < 5; i++)
        if (items[i].state == 1)
            fails++;

    if (g_json) {
        static const char *const state_name[] = {"pass", "FAIL", "skip"};
        char note[512];

        printf("{\"items\":[");
        for (i = 0; i < 6; i++) {
            json_escape(note, sizeof(note), items[i].note);
            printf("%s{\"name\":\"%s\",\"state\":\"%s\",\"note\":\"%s\"}",
                   i ? "," : "", items[i].name, state_name[items[i].state],
                   note);
        }
        printf("],\"ok\":%s}\n", fails ? "false" : "true");
    }
    else {
        static const char *const state_name[] = {"PASS", "FAIL", "skip"};

        for (i = 0; i < 6; i++)
            printf("%-9s %-9s %s\n", state_name[items[i].state], items[i].name,
                   items[i].note);
        printf("%s\n", fails ? "selftest: FAILURES" : "selftest: ok");
    }
    return fails != 0;
}

/* ------------------------------------------------------------------ */
/* hscl features. */

static int cmd_features(int argc, char **argv)
{
    cube_args_t ca;
    char err[512], stem[512], dir[4096], path[4300];
    static char prods[8][4300];
    hscl_ctx *ctx = NULL;
    hscl_model *spat = NULL, *spec = NULL;
    hscl_cube_t *cube = NULL;
    hscl_prepared *prep = NULL;
    hscl_features *f = NULL;
    hscl_geo_t geo;
    double t0;
    int rc = HSCL_OK, i, nprod = 0;

    if (parse_cube_args(argc, argv, &ca, "features", 0) != 0)
        return 1;
    if (ca.no_spat && ca.no_spec) {
        fprintf(stderr, "hscl features: --no-spat and --no-spec together\n");
        return 1;
    }
    if (ca.pca_k < 0) {
        fprintf(stderr, "hscl features: --pca must be >= 0\n");
        return 1;
    }
    t0 = now_s();
    ctx = make_ctx(&ca.ctxo, err);
    if (!ctx)
        return fail("features: context", err);
    if (load_encoders(ctx, &ca, !ca.no_spat, !ca.no_spec, &spat, &spec, err) !=
        0) {
        rc = HSCL_E_IO;
        goto done;
    }
    rc = prepare_one(&ca, &cube, &prep, err);
    if (rc != HSCL_OK)
        goto done;
    rc = run_features(spat, spec, prep, &ca, &f, err);
    if (rc != HSCL_OK)
        goto done;
    rc = hscl_features_geo(f, &geo);
    if (rc != HSCL_OK)
        goto done;

    /* The products next to the input cube (or --outdir). */
    outdir_of(dir, sizeof(dir), &ca);
    stem_of(stem, sizeof(stem), ca.path ? ca.path : "cube");
    {
        const hscl_tensor_t *t;

        /* Tokens: the tensor's own shape (spat [ntiles, 64, 768],
         * spec [ntiles, 100, 768]). */
        t = hscl_features_tensor(f, "spat_tokens");
        if (t) {
            product_path(path, sizeof(path), dir, stem, ".spat_tokens.npy");
            rc = hscl_write_npy(path, t->data, t->ndim, (const int *)t->dims,
                                err, sizeof(err));
            if (rc != HSCL_OK)
                goto done;
            snprintf(prods[nprod++], 4300, "%s", path);
        }
        t = hscl_features_tensor(f, "spec_tokens");
        if (t) {
            product_path(path, sizeof(path), dir, stem, ".spec_tokens.npy");
            rc = hscl_write_npy(path, t->data, t->ndim, (const int *)t->dims,
                                err, sizeof(err));
            if (rc != HSCL_OK)
                goto done;
            snprintf(prods[nprod++], 4300, "%s", path);
        }
        t = hscl_features_tensor(f, "fused");
        if (t) {
            product_path(path, sizeof(path), dir, stem, ".fused.npy");
            rc = hscl_write_npy(path, t->data, t->ndim, (const int *)t->dims,
                                err, sizeof(err));
            if (rc != HSCL_OK)
                goto done;
            snprintf(prods[nprod++], 4300, "%s", path);
        }
        t = hscl_features_tensor(f, "pca_components");
        if (t) {
            product_path(path, sizeof(path), dir, stem, ".pca_components.npy");
            rc = hscl_write_npy(path, t->data, t->ndim, (const int *)t->dims,
                                err, sizeof(err));
            if (rc != HSCL_OK)
                goto done;
            snprintf(prods[nprod++], 4300, "%s", path);
        }
        /* Dense map: one GeoTIFF band per component. */
        t = hscl_features_tensor(f, "dense");
        if (t) {
            product_path(path, sizeof(path), dir, stem, ".dense.tif");
            rc = hscl_write_geotiff(
                path, t->data, t->dims[1], t->dims[0], t->dims[2], (float)NAN,
                &geo, hscl_features_source(f), NULL, err, sizeof(err));
            if (rc != HSCL_OK)
                goto done;
            snprintf(prods[nprod++], 4300, "%s", path);
        }
    }
    product_path(path, sizeof(path), dir, stem, ".index.json");
    rc = hscl_write_json(path, f, err, sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    snprintf(prods[nprod++], 4300, "%s", path);

    if (g_json) {
        char src[256], dev[256];

        json_escape(src, sizeof(src), hscl_features_source(f));
        json_escape(dev, sizeof(dev), hscl_ctx_device_name(ctx));
        printf("{\"source\":\"%s\",\"width\":%d,\"height\":%d,\"bands\":%d,",
               src, hscl_features_int(f, "width"),
               hscl_features_int(f, "height"), hscl_features_int(f, "bands"));
        printf("\"ntiles\":%d,\"tile\":%d,\"overlap\":%d,\"dim\":%d,"
               "\"dense_dim\":%d,\"pca_k\":%d,",
               hscl_features_int(f, "ntiles"), hscl_features_int(f, "tile"),
               hscl_features_int(f, "overlap"), hscl_features_int(f, "dim"),
               hscl_features_int(f, "dense_dim"),
               hscl_features_int(f, "pca_k"));
        printf("\"device\":\"%s\",\"elapsed_s\":%.2f,\"products\":[", dev,
               now_s() - t0);
        for (i = 0; i < nprod; i++) {
            char p[256];

            json_escape(p, sizeof(p), prods[i]);
            printf("%s\"%s\"", i ? "," : "", p);
        }
        printf("]}\n");
    }
    else {
        printf("%s: %dx%d, %d bands -> %d tiles (%dx%d, overlap %d), "
               "dim %d, dense %d\n",
               hscl_features_source(f), hscl_features_int(f, "width"),
               hscl_features_int(f, "height"), hscl_features_int(f, "bands"),
               hscl_features_int(f, "ntiles"), hscl_features_int(f, "tile"),
               hscl_features_int(f, "tile"), hscl_features_int(f, "overlap"),
               hscl_features_int(f, "dim"), hscl_features_int(f, "dense_dim"));
        for (i = 0; i < nprod; i++)
            printf("  %s\n", prods[i]);
        printf("device %s, %.2f s\n", hscl_ctx_device_name(ctx), now_s() - t0);
    }
done:
    cli_progress_done();
    hscl_features_free(f);
    hscl_prepared_free(prep);
    hscl_cube_free(cube);
    hscl_model_free(spat);
    hscl_model_free(spec);
    hscl_ctx_destroy(ctx);
    if (rc != HSCL_OK)
        return fail("features", err);
    return 0;
}

/* ------------------------------------------------------------------ */
/* hscl denoise. */

static int cmd_denoise(int argc, char **argv)
{
    cube_args_t ca;
    const char *model_name;
    const char *out;
    char err[512];
    hscl_ctx *ctx = NULL;
    hscl_model *m = NULL;
    hscl_cube_t *cube = NULL, *oc = NULL;
    hscl_prepared *prep = NULL;
    hscl_denoise_options_t dopts;
    hscl_geo_t geo;
    float *wl = NULL;
    int wl_nd = 0, *wl_dims = NULL;
    double t0;
    int rc = HSCL_OK, approximate = 0;

    if (parse_cube_args(argc, argv, &ca, "denoise", 0) != 0)
        return 1;
    model_name = ca.model ? ca.model : "denoise-gaussian";
    /* Positionals: CUBE OUTDIR normally; with --grass-map (no CUBE)
     * the single positional is OUT. */
    if (ca.grass_map || !ca.has_path) {
        if (!ca.path) {
            fprintf(stderr,
                    "hscl denoise: usage: hscl denoise CUBE OUT "
                    "[--model denoise-gaussian|denoise-complex] [options]\n");
            return 1;
        }
        out = ca.path;
        if (ca.has_path2) {
            fprintf(stderr, "hscl denoise: too many positionals\n");
            return 1;
        }
    }
    else {
        if (!ca.outdir) {
            fprintf(stderr,
                    "hscl denoise: usage: hscl denoise CUBE OUT "
                    "[--model denoise-gaussian|denoise-complex] [options]\n");
            return 1;
        }
        out = ca.outdir;
    }
    if (strcmp(model_name, "denoise-gaussian") != 0 &&
        strcmp(model_name, "denoise-complex") != 0) {
        fprintf(stderr, "hscl denoise: --model must be denoise-gaussian or "
                        "denoise-complex\n");
        return 1;
    }
    /* Denoise wants the data min-max scaled by default: the prep
     * records the bounds and hscl_denoise() undoes them. */
    if (!ca.scale_set)
        ca.scale = HSCL_SCALE_MINMAX;

    t0 = now_s();
    ctx = make_ctx(&ca.ctxo, err);
    if (!ctx)
        return fail("denoise: context", err);
    m = load_kind(ctx,
                  strcmp(model_name, "denoise-gaussian") == 0
                      ? HSCL_DENOISE_GAUSSIAN
                      : HSCL_DENOISE_COMPLEX,
                  ca.ctxo.dn_ckpt, ca.ctxo.models_dir, err);
    if (!m) {
        rc = HSCL_E_IO;
        goto done;
    }
    rc = prepare_one(&ca, &cube, &prep, err);
    if (rc != HSCL_OK)
        goto done;
    hscl_denoise_options_default(&dopts);
    dopts.overlap = ca.overlap;
    /* --to-native: a .npy with the target centre wavelengths. */
    if (ca.to_native) {
        rc = hscl_read_npy(ca.to_native, &wl, &wl_nd, &wl_dims, err,
                           sizeof(err));
        if (rc != HSCL_OK)
            goto done;
        if (wl_nd != 1) {
            rc = HSCL_E_RANGE;
            snprintf(err, sizeof(err),
                     "--to-native must be a 1-D [n_tgt] array");
            goto done;
        }
        dopts.tgt_wl = wl;
        dopts.n_tgt = wl_dims[0];
    }
    rc = hscl_denoise(m, prep, &dopts, &oc, err, sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    approximate = dopts.approximate;

    /* OUT: .npy by extension, GeoTIFF otherwise. */
    if (strlen(out) > 4 && strcmp(out + strlen(out) - 4, ".npy") == 0) {
        int dims[3] = {oc->height, oc->width, oc->bands};

        rc = hscl_write_npy(out, oc->data, 3, dims, err, sizeof(err));
    }
    else {
        rc = hscl_cube_geo(oc, &geo);
        if (rc != HSCL_OK)
            goto done;
        rc = hscl_write_geotiff(out, oc->data, oc->width, oc->height, oc->bands,
                                (float)NAN, &geo, hscl_cube_source(oc),
                                oc->wavelength_nm, err, sizeof(err));
    }
    if (rc != HSCL_OK)
        goto done;

    if (g_json) {
        char src[256];

        json_escape(src, sizeof(src), hscl_cube_source(oc));
        printf("{\"source\":\"%s\",\"out\":\"%s\",\"width\":%d,\"height\":%d,"
               "\"bands\":%d,\"approximate\":%s,\"device\":\"%s\","
               "\"elapsed_s\":%.2f}\n",
               src, out, oc->width, oc->height, oc->bands,
               approximate ? "true" : "false", hscl_ctx_device_name(ctx),
               now_s() - t0);
    }
    else
        printf("%s -> %s: %dx%d, %d bands%s, device %s, %.2f s\n",
               hscl_cube_source(oc), out, oc->width, oc->height, oc->bands,
               approximate ? " (approximate resampling)" : "",
               hscl_ctx_device_name(ctx), now_s() - t0);
done:
    cli_progress_done();
    free(wl);
    free(wl_dims);
    hscl_cube_free(oc);
    hscl_prepared_free(prep);
    hscl_cube_free(cube);
    hscl_model_free(m);
    hscl_ctx_destroy(ctx);
    if (rc != HSCL_OK)
        return fail("denoise", err);
    return 0;
}

/* ------------------------------------------------------------------ */
/* hscl cluster: features -> k-means on the fused tokens -> per-tile
 * labels stamped onto the pixel grid. */

static int cmd_cluster(int argc, char **argv)
{
    cube_args_t ca;
    char err[512], stem[512], dir[4096], path[4300];
    hscl_ctx *ctx = NULL;
    hscl_model *spat = NULL, *spec = NULL;
    hscl_cube_t *cube = NULL;
    hscl_prepared *prep = NULL;
    hscl_features *f = NULL;
    hscl_kmeans_options_t kopts;
    hscl_kmeans_result_t *kr = NULL;
    hscl_geo_t geo;
    const hscl_tensor_t *tf;
    hscl_tensor_t tfc;
    unsigned char *valid = NULL;
    float *map = NULL;
    int *counts = NULL;
    double t0;
    int rc = HSCL_OK, ntiles, tile, W, H, i;

    if (parse_cube_args(argc, argv, &ca, "cluster", 0) != 0)
        return 1;
    if (ca.k <= 0) {
        fprintf(stderr, "hscl cluster: usage: hscl cluster CUBE [OUTDIR] --k K "
                        "[options]\n");
        return 1;
    }
    t0 = now_s();
    ctx = make_ctx(&ca.ctxo, err);
    if (!ctx)
        return fail("cluster: context", err);
    if (load_encoders(ctx, &ca, 1, 1, &spat, &spec, err) != 0) {
        rc = HSCL_E_IO;
        goto done;
    }
    rc = prepare_one(&ca, &cube, &prep, err);
    if (rc != HSCL_OK)
        goto done;
    rc = run_features(spat, spec, prep, &ca, &f, err);
    if (rc != HSCL_OK)
        goto done;
    tf = hscl_features_tensor(f, "fused");
    if (!tf) {
        snprintf(err, sizeof(err),
                 "hscl cluster: no fused product (both encoders needed)");
        rc = HSCL_E_RANGE;
        goto done;
    }
    /* The descriptor is thread-local and only valid until the next
     * hscl_features_tensor() call: keep a copy. */
    tfc = *tf;
    ntiles = hscl_features_int(f, "ntiles");
    tile = hscl_features_int(f, "tile");
    W = hscl_features_int(f, "width");
    H = hscl_features_int(f, "height");
    valid = malloc((size_t)ntiles);
    map = calloc((size_t)W * H, sizeof(float));
    counts = calloc((size_t)ca.k, sizeof(int));
    if (!valid || !map || !counts) {
        rc = HSCL_E_MEM;
        goto done;
    }
    {
        const hscl_tensor_t *tv = hscl_features_tensor(f, "tile_valid");

        if (tv)
            valid_mask((const int *)tv->data, ntiles, valid);
        else
            for (i = 0; i < ntiles; i++)
                valid[i] = 1;
    }
    hscl_kmeans_options_default(&kopts);
    kopts.k = ca.k;
    rc = hscl_kmeans(tfc.data, ntiles, tfc.dims[1], valid, &kopts, &kr, err,
                     sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    for (i = 0; i < ntiles; i++)
        if (kr->labels[i] >= 0)
            counts[kr->labels[i]]++;

    /* Products: per-tile labels (.npy) and the stamped pixel map
     * (.tif). */
    outdir_of(dir, sizeof(dir), &ca);
    stem_of(stem, sizeof(stem), ca.path ? ca.path : "cube");
    {
        float *labf = malloc((size_t)ntiles * sizeof(float));

        if (!labf) {
            rc = HSCL_E_MEM;
            goto done;
        }
        for (i = 0; i < ntiles; i++)
            labf[i] = (float)kr->labels[i];
        product_path(path, sizeof(path), dir, stem, ".labels.npy");
        rc = hscl_write_npy(path, labf, 1, (int[1]){ntiles}, err, sizeof(err));
        free(labf);
        if (rc != HSCL_OK)
            goto done;
        if (!g_json)
            printf("labels: %s\n", path);
    }
    stamp_map(map, H, W, ntiles, tile, hscl_features_tile_x0(f),
              hscl_features_tile_y0(f), kr->labels);
    rc = hscl_features_geo(f, &geo);
    if (rc != HSCL_OK)
        goto done;
    {
        char src[256];

        snprintf(src, sizeof(src), "hscl cluster k=%d %s", ca.k,
                 hscl_features_source(f));
        product_path(path, sizeof(path), dir, stem, ".cluster_map.tif");
        rc = hscl_write_geotiff(path, map, W, H, 1, -1.0f, &geo, src, NULL, err,
                                sizeof(err));
        if (rc != HSCL_OK)
            goto done;
        if (!g_json)
            printf("map: %s\n", path);
    }

    if (g_json) {
        char src[256];

        json_escape(src, sizeof(src), hscl_features_source(f));
        printf("{\"source\":\"%s\",\"k\":%d,\"ntiles\":%d,\"iters\":%d,"
               "\"inertia\":%.6g,\"counts\":[",
               src, ca.k, ntiles, kr->iters, kr->inertia);
        for (i = 0; i < ca.k; i++)
            printf("%s%d", i ? "," : "", counts[i]);
        printf("],\"device\":\"%s\",\"elapsed_s\":%.2f}\n",
               hscl_ctx_device_name(ctx), now_s() - t0);
    }
    else
        printf("k=%d on %d tiles: %d iterations, inertia %.6g, device %s, "
               "%.2f s\n",
               ca.k, ntiles, kr->iters, kr->inertia, hscl_ctx_device_name(ctx),
               now_s() - t0);
done:
    cli_progress_done();
    free(counts);
    free(map);
    free(valid);
    hscl_kmeans_result_free(kr);
    hscl_features_free(f);
    hscl_prepared_free(prep);
    hscl_cube_free(cube);
    hscl_model_free(spat);
    hscl_model_free(spec);
    hscl_ctx_destroy(ctx);
    if (rc != HSCL_OK)
        return fail("cluster", err);
    return 0;
}

/* ------------------------------------------------------------------ */
/* hscl probe: features -> linear probe against a label raster ->
 * per-tile predictions stamped onto the pixel grid. */

static int cmd_probe(int argc, char **argv)
{
    cube_args_t ca;
    char err[512], stem[512], dir[4096], path[4300];
    hscl_ctx *ctx = NULL;
    hscl_model *spat = NULL, *spec = NULL;
    hscl_cube_t *cube = NULL;
    hscl_prepared *prep = NULL;
    hscl_features *f = NULL;
    hscl_labels_t *lab = NULL;
    hscl_probe_options_t popts;
    hscl_probe *probe = NULL;
    const hscl_tensor_t *tf;
    hscl_tensor_t tfc;
    unsigned char *valid = NULL, *fit_valid = NULL;
    int *tile_cls = NULL, *pred = NULL;
    int *cn = NULL, *cc = NULL, *cp = NULL;
    float *map = NULL;
    double t0;
    int rc = HSCL_OK, ntiles, tile, W, H, i, c, agree = 0, nfit = 0;

    if (parse_cube_args(argc, argv, &ca, "probe", 0) != 0)
        return 1;
    if (!ca.labels) {
        fprintf(stderr, "hscl probe: usage: hscl probe CUBE [OUTDIR] --labels "
                        "FILE [--method ridge|logistic|knn] [options]\n");
        return 1;
    }
    t0 = now_s();
    ctx = make_ctx(&ca.ctxo, err);
    if (!ctx)
        return fail("probe: context", err);
    if (load_encoders(ctx, &ca, 1, 1, &spat, &spec, err) != 0) {
        rc = HSCL_E_IO;
        goto done;
    }
    rc = prepare_one(&ca, &cube, &prep, err);
    if (rc != HSCL_OK)
        goto done;
    rc = run_features(spat, spec, prep, &ca, &f, err);
    if (rc != HSCL_OK)
        goto done;
    tf = hscl_features_tensor(f, "fused");
    if (!tf) {
        snprintf(err, sizeof(err),
                 "hscl probe: no fused product (both encoders needed)");
        rc = HSCL_E_RANGE;
        goto done;
    }
    tfc = *tf; /* thread-local descriptor: keep a copy */
    ntiles = hscl_features_int(f, "ntiles");
    tile = hscl_features_int(f, "tile");
    W = hscl_features_int(f, "width");
    H = hscl_features_int(f, "height");

    rc = hscl_labels_raster(ca.labels, W, H, &lab, err, sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    tile_cls = malloc((size_t)ntiles * sizeof(int));
    valid = malloc((size_t)ntiles);
    fit_valid = malloc((size_t)ntiles);
    pred = malloc((size_t)ntiles * sizeof(int));
    map = calloc((size_t)W * H, sizeof(float));
    if (!tile_cls || !valid || !fit_valid || !pred || !map) {
        rc = HSCL_E_MEM;
        goto done;
    }
    {
        const hscl_tensor_t *tv = hscl_features_tensor(f, "tile_valid");

        if (tv)
            valid_mask((const int *)tv->data, ntiles, valid);
        else
            for (i = 0; i < ntiles; i++)
                valid[i] = 1;
    }
    rc = hscl_labels_to_tiles(lab, ntiles, tile, hscl_features_tile_x0(f),
                              hscl_features_tile_y0(f), tile_cls, err,
                              sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    for (i = 0; i < ntiles; i++) {
        fit_valid[i] = valid[i] && tile_cls[i] >= 0 ? 1 : 0;
        nfit += fit_valid[i];
    }
    if (nfit == 0) {
        snprintf(err, sizeof(err),
                 "hscl probe: the label raster covers none of the %d tiles",
                 ntiles);
        rc = HSCL_E_RANGE;
        goto done;
    }
    hscl_probe_options_default(&popts);
    if (!ca.method || strcmp(ca.method, "ridge") == 0)
        popts.method = HSCL_PROBE_RIDGE;
    else if (strcmp(ca.method, "logistic") == 0)
        popts.method = HSCL_PROBE_LOGISTIC;
    else if (strcmp(ca.method, "knn") == 0)
        popts.method = HSCL_PROBE_KNN;
    else {
        snprintf(err, sizeof(err),
                 "hscl probe: --method must be ridge|logistic|knn");
        rc = HSCL_E_RANGE;
        goto done;
    }
    popts.k = ca.k;
    popts.weighted = ca.weighted;
    rc = hscl_probe_fit(tfc.data, ntiles, tfc.dims[1], fit_valid, tile_cls,
                        &popts, &probe, err, sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    rc = hscl_probe_predict(probe, tfc.data, ntiles, valid, pred, err,
                            sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    for (i = 0; i < ntiles; i++)
        if (fit_valid[i] && pred[i] == tile_cls[i])
            agree++;

    /* Per-class metrics over the labelled tiles: n (reference tiles),
     * correct, predicted and the per-class agreement. */
    if (lab->nclass > 0) {
        cn = calloc((size_t)lab->nclass, sizeof(*cn));
        cc = calloc((size_t)lab->nclass, sizeof(*cc));
        cp = calloc((size_t)lab->nclass, sizeof(*cp));
        if (!cn || !cc || !cp) {
            rc = HSCL_E_MEM;
            goto done;
        }
        for (i = 0; i < ntiles; i++) {
            if (!fit_valid[i])
                continue;
            cn[tile_cls[i]]++;
            if (pred[i] == tile_cls[i])
                cc[tile_cls[i]]++;
            if (pred[i] >= 0 && pred[i] < lab->nclass)
                cp[pred[i]]++;
        }
    }

    /* Products: per-tile predictions and the stamped map. */
    outdir_of(dir, sizeof(dir), &ca);
    stem_of(stem, sizeof(stem), ca.path ? ca.path : "cube");
    {
        float *predf = malloc((size_t)ntiles * sizeof(float));

        if (!predf) {
            rc = HSCL_E_MEM;
            goto done;
        }
        for (i = 0; i < ntiles; i++)
            predf[i] = (float)pred[i];
        product_path(path, sizeof(path), dir, stem, ".probe_labels.npy");
        rc = hscl_write_npy(path, predf, 1, (int[1]){ntiles}, err, sizeof(err));
        free(predf);
        if (rc != HSCL_OK)
            goto done;
        if (!g_json)
            printf("labels: %s\n", path);
    }
    stamp_map(map, H, W, ntiles, tile, hscl_features_tile_x0(f),
              hscl_features_tile_y0(f), pred);
    {
        hscl_geo_t geo;
        char src[256];

        rc = hscl_features_geo(f, &geo);
        if (rc != HSCL_OK)
            goto done;
        snprintf(src, sizeof(src), "hscl probe %s %s",
                 ca.method ? ca.method : "ridge", hscl_features_source(f));
        product_path(path, sizeof(path), dir, stem, ".probe_map.tif");
        rc = hscl_write_geotiff(path, map, W, H, 1, -1.0f, &geo, src, NULL, err,
                                sizeof(err));
        if (rc != HSCL_OK)
            goto done;
        if (!g_json)
            printf("map: %s\n", path);
    }

    if (g_json) {
        char src[256];
        int first = 1;

        json_escape(src, sizeof(src), hscl_features_source(f));
        printf("{\"source\":\"%s\",\"method\":\"%s\",\"ntiles\":%d,"
               "\"nfit\":%d,\"nclass\":%d,\"agreement\":%.4f,",
               src, ca.method ? ca.method : "ridge", ntiles, nfit,
               hscl_probe_nclass(probe), nfit ? (double)agree / nfit : 0.0);
        if (cn) {
            printf("\"per_class\":[");
            for (c = 0; c < lab->nclass; c++) {
                if (!cn[c])
                    continue;
                printf("%s{\"cls\":%d,\"n\":%d,\"correct\":%d,\"pred\":%d,"
                       "\"agree\":%.4f}",
                       first ? "" : ",", c, cn[c], cc[c], cp[c],
                       (double)cc[c] / cn[c]);
                first = 0;
            }
            printf("],");
        }
        printf("\"device\":\"%s\",\"elapsed_s\":%.2f}\n",
               hscl_ctx_device_name(ctx), now_s() - t0);
    }
    else
        printf("%s on %d tiles (%d labelled): %d classes, agreement %.4f, "
               "device %s, %.2f s\n",
               ca.method ? ca.method : "ridge", ntiles, nfit,
               hscl_probe_nclass(probe), nfit ? (double)agree / nfit : 0.0,
               hscl_ctx_device_name(ctx), now_s() - t0);
done:
    cli_progress_done();
    free(map);
    free(pred);
    free(cn);
    free(cc);
    free(cp);
    free(fit_valid);
    free(valid);
    free(tile_cls);
    hscl_labels_free(lab);
    hscl_probe_free(probe);
    hscl_features_free(f);
    hscl_prepared_free(prep);
    hscl_cube_free(cube);
    hscl_model_free(spat);
    hscl_model_free(spec);
    hscl_ctx_destroy(ctx);
    if (rc != HSCL_OK)
        return fail("probe", err);
    return 0;
}

/* ------------------------------------------------------------------ */
/* hscl change: two co-registered cubes -> per-tile cosine change of
 * the fused features, stamped onto the pixel grid. */

static int cmd_change(int argc, char **argv)
{
    cube_args_t ca, cb;
    char err[512], stem[512], dir[4096], path[4300];
    hscl_ctx *ctx = NULL;
    hscl_model *spat = NULL, *spec = NULL;
    hscl_cube_t *cubea = NULL, *cubeb = NULL;
    hscl_prepared *prepa = NULL, *prepb = NULL;
    hscl_features *fa = NULL, *fb = NULL;
    const hscl_tensor_t *ta, *tb;
    hscl_tensor_t tac, tbc;
    unsigned char *valid = NULL, *va = NULL, *vb = NULL;
    float *chg = NULL, *map = NULL;
    double t0;
    int rc = HSCL_OK, ntiles, tile, W, H, i;
    double sum = 0.0, cmin = 0.0, cmax = 0.0;
    int nfin = 0;

    if (parse_cube_args(argc, argv, &ca, "change", 1) != 0)
        return 1;
    if (!ca.has_path || !ca.has_path2) {
        fprintf(stderr,
                "hscl change: usage: hscl change A B [OUTDIR] [options]\n");
        return 1;
    }
    t0 = now_s();
    ctx = make_ctx(&ca.ctxo, err);
    if (!ctx)
        return fail("change: context", err);
    if (load_encoders(ctx, &ca, 1, 1, &spat, &spec, err) != 0) {
        rc = HSCL_E_IO;
        goto done;
    }
    cb = ca;
    cb.path = ca.path2;
    cb.has_path = 1;
    cb.has_path2 = 0;
    cb.path2 = NULL;
    cb.outdir = NULL; /* the trailing positional is OUTDIR, already in
                       * ca.outdir */
    rc = prepare_one(&ca, &cubea, &prepa, err);
    if (rc != HSCL_OK)
        goto done;
    rc = prepare_one(&cb, &cubeb, &prepb, err);
    if (rc != HSCL_OK)
        goto done;
    if (cubea->width != cubeb->width || cubea->height != cubeb->height ||
        cubea->bands != cubeb->bands) {
        snprintf(err, sizeof(err),
                 "hscl change: the cubes are not co-registered "
                 "(A %dx%dx%d, B %dx%dx%d)",
                 cubea->width, cubea->height, cubea->bands, cubeb->width,
                 cubeb->height, cubeb->bands);
        rc = HSCL_E_RANGE;
        goto done;
    }
    rc = run_features(spat, spec, prepa, &ca, &fa, err);
    if (rc != HSCL_OK)
        goto done;
    rc = run_features(spat, spec, prepb, &cb, &fb, err);
    if (rc != HSCL_OK)
        goto done;
    /* Thread-local descriptors: one fetch + copy per cube (each call
     * invalidates the previous descriptor). */
    ta = hscl_features_tensor(fa, "fused");
    if (!ta) {
        snprintf(err, sizeof(err),
                 "hscl change: cube A has no fused product (both encoders "
                 "needed)");
        rc = HSCL_E_RANGE;
        goto done;
    }
    tac = *ta;
    tb = hscl_features_tensor(fb, "fused");
    if (!tb) {
        snprintf(err, sizeof(err),
                 "hscl change: cube B has no fused product (both encoders "
                 "needed)");
        rc = HSCL_E_RANGE;
        goto done;
    }
    tbc = *tb;
    ntiles = hscl_features_int(fa, "ntiles");
    tile = hscl_features_int(fa, "tile");
    W = hscl_features_int(fa, "width");
    H = hscl_features_int(fa, "height");
    if (ntiles != hscl_features_int(fb, "ntiles") ||
        tac.dims[1] != tbc.dims[1]) {
        snprintf(err, sizeof(err), "hscl change: the tile grids differ");
        rc = HSCL_E_RANGE;
        goto done;
    }
    valid = malloc((size_t)ntiles);
    va = malloc((size_t)ntiles);
    vb = malloc((size_t)ntiles);
    chg = malloc((size_t)ntiles * sizeof(float));
    map = calloc((size_t)W * H, sizeof(float));
    if (!valid || !va || !vb || !chg || !map) {
        rc = HSCL_E_MEM;
        goto done;
    }
    {
        const hscl_tensor_t *tva = hscl_features_tensor(fa, "tile_valid");
        const hscl_tensor_t *tvb = hscl_features_tensor(fb, "tile_valid");

        if (tva)
            valid_mask((const int *)tva->data, ntiles, va);
        else
            for (i = 0; i < ntiles; i++)
                va[i] = 1;
        if (tvb)
            valid_mask((const int *)tvb->data, ntiles, vb);
        else
            for (i = 0; i < ntiles; i++)
                vb[i] = 1;
    }
    for (i = 0; i < ntiles; i++)
        valid[i] = va[i] && vb[i] ? 1 : 0;
    hscl_change(tac.data, tbc.data, ntiles, tac.dims[1], valid, chg);
    for (i = 0; i < ntiles; i++)
        if (valid[i] && isfinite(chg[i])) {
            sum += chg[i];
            if (nfin == 0 || chg[i] < cmin)
                cmin = chg[i];
            if (nfin == 0 || chg[i] > cmax)
                cmax = chg[i];
            nfin++;
        }

    /* Products: the change vector and the stamped map. */
    outdir_of(dir, sizeof(dir), &ca);
    stem_of(stem, sizeof(stem), ca.path ? ca.path : "cube");
    product_path(path, sizeof(path), dir, stem, ".change.npy");
    rc = hscl_write_npy(path, chg, 1, (int[1]){ntiles}, err, sizeof(err));
    if (rc != HSCL_OK)
        goto done;
    printf("change: %s\n", path);
    /* The change is continuous: stamp it directly (the map holds -1
     * where nothing was stamped yet). */
    for (i = 0; i < W * H; i++)
        map[i] = -1.0f;
    for (i = 0; i < ntiles; i++) {
        const int x0 = hscl_features_tile_x0(fa)[i];
        const int y0 = hscl_features_tile_y0(fa)[i];
        int px, py;

        if (!valid[i] || !isfinite(chg[i]))
            continue;
        for (py = y0; py < y0 + tile && py < H; py++)
            for (px = x0; px < x0 + tile && px < W; px++) {
                size_t idx = (size_t)py * W + px;

                if (map[idx] < 0.0f)
                    map[idx] = chg[i];
            }
    }
    {
        hscl_geo_t geo;
        char src[256];

        rc = hscl_features_geo(fa, &geo);
        if (rc != HSCL_OK)
            goto done;
        snprintf(src, sizeof(src), "hscl change %s - %s",
                 hscl_features_source(fa), hscl_features_source(fb));
        product_path(path, sizeof(path), dir, stem, ".change_map.tif");
        rc = hscl_write_geotiff(path, map, W, H, 1, -1.0f, &geo, src, NULL, err,
                                sizeof(err));
        if (rc != HSCL_OK)
            goto done;
        if (!g_json)
            printf("map: %s\n", path);
    }

    if (g_json) {
        char sa[256], sb[256];

        json_escape(sa, sizeof(sa), hscl_features_source(fa));
        json_escape(sb, sizeof(sb), hscl_features_source(fb));
        printf("{\"a\":\"%s\",\"b\":\"%s\",\"ntiles\":%d,\"nfinite\":%d,"
               "\"mean\":%.6g,\"min\":%.6g,\"max\":%.6g,"
               "\"device\":\"%s\",\"elapsed_s\":%.2f}\n",
               sa, sb, ntiles, nfin, nfin ? sum / nfin : 0.0, nfin ? cmin : 0.0,
               nfin ? cmax : 0.0, hscl_ctx_device_name(ctx), now_s() - t0);
    }
    else
        printf("%d tiles: mean change %.6g (min %.6g, max %.6g), device %s, "
               "%.2f s\n",
               ntiles, nfin ? sum / nfin : 0.0, nfin ? cmin : 0.0,
               nfin ? cmax : 0.0, hscl_ctx_device_name(ctx), now_s() - t0);
done:
    cli_progress_done();
    free(map);
    free(chg);
    free(vb);
    free(va);
    free(valid);
    hscl_features_free(fb);
    hscl_features_free(fa);
    hscl_prepared_free(prepb);
    hscl_prepared_free(prepa);
    hscl_cube_free(cubeb);
    hscl_cube_free(cubea);
    hscl_model_free(spat);
    hscl_model_free(spec);
    hscl_ctx_destroy(ctx);
    if (rc != HSCL_OK)
        return fail("change", err);
    return 0;
}

/* ------------------------------------------------------------------ */
/* hscl search: cosine similarity of query feature rows against a
 * database .npy. */

static int cmd_search(int argc, char **argv)
{
    const char *db_path = NULL, *q_path = NULL;
    int k = 5;
    char err[512];
    float *db = NULL, *q = NULL;
    int db_nd = 0, *db_dims = NULL, q_nd = 0, *q_dims = NULL;
    int nq, dim, i, j, ntop;
    float *sims = NULL;
    int *idx = NULL;
    float *val = NULL;
    int rc;

    for (int a = 2; a < argc; a++) {
        if (strcmp(argv[a], "--query") == 0) {
            if (a + 1 >= argc) {
                fprintf(stderr, "hscl search: --query needs a value\n");
                return 1;
            }
            q_path = argv[++a];
        }
        else if (strcmp(argv[a], "--k") == 0) {
            if (a + 1 >= argc) {
                fprintf(stderr, "hscl search: --k needs a value\n");
                return 1;
            }
            k = atoi(argv[++a]);
        }
        else if (strcmp(argv[a], "--json") == 0)
            g_json = 1;
        else if (strcmp(argv[a], "--quiet") == 0)
            g_quiet = 1;
        else if (!db_path)
            db_path = argv[a];
        else {
            fprintf(stderr, "hscl search: unexpected argument <%s>\n", argv[a]);
            return 1;
        }
    }
    if (!db_path || !q_path || k <= 0) {
        fprintf(stderr, "hscl search: usage: hscl search DB.npy --query Q.npy "
                        "[--k K]\n");
        return 1;
    }
    rc = hscl_read_npy(db_path, &db, &db_nd, &db_dims, err, sizeof(err));
    if (rc != HSCL_OK)
        return fail("search: database", err);
    rc = hscl_read_npy(q_path, &q, &q_nd, &q_dims, err, sizeof(err));
    if (rc != HSCL_OK) {
        free(db);
        free(db_dims);
        return fail("search: query", err);
    }
    if (db_nd != 2) {
        free(db);
        free(db_dims);
        free(q);
        free(q_dims);
        fprintf(stderr, "hscl search: the database must be 2-D [n, dim]\n");
        return 1;
    }
    dim = db_dims[1];
    nq = q_nd == 1 ? 1 : q_nd == 2 && q_dims[1] == dim ? q_dims[0] : -1;
    if (nq < 0 || (q_nd == 1 && q_dims[0] != dim)) {
        free(db);
        free(db_dims);
        free(q);
        free(q_dims);
        fprintf(stderr,
                "hscl search: the query must be [dim] or [nq, dim=%d]\n", dim);
        return 1;
    }
    sims = malloc((size_t)db_dims[0] * sizeof(float));
    idx = malloc((size_t)k * sizeof(int));
    val = malloc((size_t)k * sizeof(float));
    if (!sims || !idx || !val) {
        rc = HSCL_E_MEM;
        goto done;
    }
    if (g_json)
        printf("{\"dim\":%d,\"n\":%d,\"k\":%d,\"results\":[", dim, db_dims[0],
               k);
    for (i = 0; i < nq; i++) {
        const float *qrow = q + (size_t)i * dim;

        hscl_similarity(qrow, dim, db, db_dims[0], NULL, sims);
        ntop = hscl_topk(sims, db_dims[0], k, idx, val);
        if (g_json) {
            printf("%s{\"query\":%d,\"hits\":[", i ? "," : "", i);
            for (j = 0; j < ntop; j++)
                printf("%s{\"index\":%d,\"similarity\":%.6f}", j ? "," : "",
                       idx[j], (double)val[j]);
            printf("]}");
        }
        else {
            printf("query %d:\n", i);
            for (j = 0; j < ntop; j++)
                printf("  %6d  %.6f\n", idx[j], (double)val[j]);
        }
    }
    if (g_json)
        printf("]}\n");
done:
    free(val);
    free(idx);
    free(sims);
    free(q);
    free(q_dims);
    free(db);
    free(db_dims);
    if (rc != HSCL_OK)
        return fail("search", err);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Usage and dispatch. */

static void usage(void)
{
    printf("hscl %s - HyperSIGMA hyperspectral foundation model inference "
           "with OpenCL\n"
           "\n"
           "usage: hscl [--version] <subcommand> [options]\n"
           "\n"
           "subcommands:\n"
           "  info                     version, ABI, device, weights\n"
           "  fetch [variant|all]      download the pinned checkpoints\n"
           "  selftest                 built-in device / pipeline checks\n"
           "  features CUBE [OUTDIR]   tokens, dense maps, PCA products\n"
           "  denoise CUBE OUT         denoise a cube (.tif or .npy out)\n"
           "  cluster CUBE [OUTDIR]    k-means on the fused features\n"
           "  probe CUBE [OUTDIR]      linear probe against a label raster\n"
           "  change A B [OUTDIR]      per-tile change between two cubes\n"
           "  search DB.npy            similarity search (--query Q.npy)\n"
           "\n"
           "cube options:\n"
           "  --profile P              auto|cpu|igpu|dgpu|egpu (default auto)\n"
           "  --precision fp32|fp16    tensor storage precision\n"
           "  --models-dir D           checkpoint directory\n"
           "  --spat-ckpt F            explicit spatial checkpoint\n"
           "  --spec-ckpt F            explicit spectral checkpoint\n"
           "  --dn-ckpt F              explicit denoising checkpoint\n"
           "  --grass-map NAME         read a GRASS raster3d map instead of\n"
           "                           a file (with --grass-location etc.)\n"
           "  --win x0 y0 w h          sub-window of the source\n"
           "  --overlap N              tile overlap in pixels\n"
           "  --batch N                tiles per encoder batch (default 4)\n"
           "  --scale none|reflectance|minmax\n"
           "  --bands SPEC             band-grid spec (hydice, hyperion, ...)\n"
           "  --gsd G                  target pixel size in metres\n"
           "  --no-mm                  no MetaMonitor progress slots\n"
           "  --json                   one JSON document on stdout\n"
           "  --quiet                  no progress on stderr\n"
           "\n"
           "features options: --pca K, --no-spat, --no-spec\n"
           "denoise options:  --model denoise-gaussian|denoise-complex,\n"
           "                  --to-native TARGETS.npy\n"
           "cluster options:  --k K\n"
           "probe options:    --labels FILE, --method ridge|logistic|knn,\n"
           "                  --k K, --weighted\n"
           "\n"
           "CUBE: a GeoTIFF / ENVI / any GDAL raster (read with the GDAL\n"
           "drivers), or a GRASS raster3d via --grass-map.\n",
           hscl_version());
}

int main(int argc, char **argv)
{
    if (argc < 2 || strcmp(argv[1], "--help") == 0 ||
        strcmp(argv[1], "-h") == 0) {
        usage();
        return argc < 2;
    }
    if (strcmp(argv[1], "--version") == 0) {
        printf("hscl %s (ABI %d)\n", hscl_version(), hscl_abi_version());
        return 0;
    }
    if (strcmp(argv[1], "info") == 0)
        return cmd_info(argc, argv);
    if (strcmp(argv[1], "fetch") == 0)
        return cmd_fetch(argc, argv);
    if (strcmp(argv[1], "selftest") == 0)
        return cmd_selftest(argc, argv);
    if (strcmp(argv[1], "features") == 0)
        return cmd_features(argc, argv);
    if (strcmp(argv[1], "denoise") == 0)
        return cmd_denoise(argc, argv);
    if (strcmp(argv[1], "cluster") == 0)
        return cmd_cluster(argc, argv);
    if (strcmp(argv[1], "probe") == 0)
        return cmd_probe(argc, argv);
    if (strcmp(argv[1], "change") == 0)
        return cmd_change(argc, argv);
    if (strcmp(argv[1], "search") == 0)
        return cmd_search(argc, argv);
    fprintf(stderr, "hscl: unknown subcommand <%s>\n", argv[1]);
    usage();
    return 1;
}