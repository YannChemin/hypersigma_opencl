/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin@gmail.com>
 * PURPOSE:      P9: the public C API (include/hscl.h) over the
 *               internal modules. Thin, validating wrappers: contexts
 *               (device / profile / precision / reporting sinks),
 *               weight fetch and status, models (the two frozen MAE
 *               encoders, the two SSFusionFramework denoising
 *               checkpoints), cubes (readers, caller arrays), prep,
 *               feature products, denoising, the host heads, the label
 *               inputs and the writers. Every failing call sets the
 *               thread-local error channel and copies the message into
 *               the caller's (err, errlen) buffer; nothing is printed
 *               and exit() is never called here.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "hscl.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "cpl_error.h"
#include "gdal.h"

#include "denoise.h"
#include "download.h"
#include "err.h"
#include "feat.h"
#include "heads.h"
#include "labels.h"
#include "ocl.h"
#include "prep.h"
#include "prog.h"
#include "pth.h"
#include "reader.h"
#include "spat.h"
#include "spec.h"

/* ------------------------------------------------------------------ */
/* Error channel plumbing.                                             */

/* Copy the thread's last error message into the caller's buffer
 * (either may be NULL; snprintf truncates and NUL-terminates). */
static void api_copy_err(char *err, size_t errlen)
{
    if (!err || errlen == 0)
        return;
    snprintf(err, errlen, "%s", hscl_errmsg());
}

/* ------------------------------------------------------------------ */
/* Contexts.                                                           */

struct hscl_ctx {
    struct hscl_ocl ocl;
    int profile; /* public enum in use (AUTO resolved to the found
                    device's profile). */
    int nmodels; /* models loaded on this context (destroy checks). */
    int mm;      /* MetaMonitor slots on. */
    hscl_progress_fn progress;
    void *progress_user;
    hscl_log_fn log;
    void *log_user;
};

void hscl_ctx_options_default(hscl_ctx_options_t *o)
{
    if (!o)
        return;
    memset(o, 0, sizeof(*o));
    o->profile = HSCL_PROFILE_AUTO;
    o->precision = HSCL_PRECISION_FP32;
    o->metamonitor = 1;
}

hscl_ctx *hscl_ctx_create(const hscl_ctx_options_t *opts, char *err,
                          size_t errlen)
{
    static const char *const prof_names[] = {"auto", "cpu", "igpu", "dgpu",
                                             "egpu"};
    hscl_ctx_options_t def;
    struct hscl_ctx *ctx;
    const char *prec;
    int rc;

    if (!opts) {
        hscl_ctx_options_default(&def);
        opts = &def;
    }
    if (opts->profile < HSCL_PROFILE_AUTO ||
        opts->profile > HSCL_PROFILE_EGPU) {
        hscl_set_error(HSCL_E_RANGE, "hscl_ctx_create: unknown profile %d",
                       (int)opts->profile);
        api_copy_err(err, errlen);
        return NULL;
    }
    if (opts->precision != HSCL_PRECISION_FP32 &&
        opts->precision != HSCL_PRECISION_FP16) {
        hscl_set_error(HSCL_E_RANGE, "hscl_ctx_create: unknown precision %d",
                       (int)opts->precision);
        api_copy_err(err, errlen);
        return NULL;
    }
    ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        hscl_set_error(HSCL_E_MEM, "hscl_ctx_create: out of memory");
        api_copy_err(err, errlen);
        return NULL;
    }
    ctx->profile = (int)opts->profile;
    ctx->mm = opts->metamonitor;
    ctx->progress = opts->progress;
    ctx->progress_user = opts->progress_user;
    ctx->log = opts->log;
    ctx->log_user = opts->log_user;
    prec = opts->precision == HSCL_PRECISION_FP16 ? "fp16" : "fp32";
    rc = hscl_ocl_init(&ctx->ocl, prof_names[opts->profile], prec);
    if (rc != HSCL_OK) {
        free(ctx);
        api_copy_err(err, errlen);
        return NULL;
    }
    /* AUTO resolves to the profile the device selection found. */
    if (opts->profile == HSCL_PROFILE_AUTO) {
        switch (ctx->ocl.arch) {
        case HSCL_ARCH_CPU:
            ctx->profile = HSCL_PROFILE_CPU;
            break;
        case HSCL_ARCH_IGPU:
            ctx->profile = HSCL_PROFILE_IGPU;
            break;
        case HSCL_ARCH_DGPU:
            ctx->profile = HSCL_PROFILE_DGPU;
            break;
        default:
            ctx->profile = HSCL_PROFILE_EGPU;
            break;
        }
    }
    return ctx;
}

void hscl_ctx_destroy(hscl_ctx *ctx)
{
    if (!ctx)
        return;
    if (ctx->nmodels > 0) {
        /* Contract violation: the models borrow the context's device.
         * Report it, then tear down anyway (the caller owns the mess,
         * but a silent leak is worse than a loud one). */
        hscl_set_error(
            HSCL_E_INTERNAL,
            "hscl_ctx_destroy: %d model(s) still loaded on the context; "
            "free them before the context",
            ctx->nmodels);
    }
    /* HSCL_PROFILE_KERNELS: the per-kernel report goes out through the
     * context's log callback (a no-op when nothing was timed). */
    hscl_ocl_profile_report(&ctx->ocl, ctx->log, ctx->log_user);
    hscl_ocl_free(&ctx->ocl);
    free(ctx);
}

const char *hscl_ctx_device_name(const hscl_ctx *ctx)
{
    return ctx ? ctx->ocl.device_name : NULL;
}

const char *hscl_ctx_platform_name(const hscl_ctx *ctx)
{
    return ctx ? ctx->ocl.platform_name : NULL;
}

hscl_profile hscl_ctx_profile(const hscl_ctx *ctx)
{
    return ctx ? (hscl_profile)ctx->profile : HSCL_PROFILE_AUTO;
}

const char *hscl_ctx_profile_reason(const hscl_ctx *ctx)
{
    return ctx ? ctx->ocl.arch_why : NULL;
}

const char *hscl_profile_name(hscl_profile p)
{
    switch (p) {
    case HSCL_PROFILE_AUTO:
        return "auto";
    case HSCL_PROFILE_CPU:
        return "cpu";
    case HSCL_PROFILE_IGPU:
        return "igpu";
    case HSCL_PROFILE_DGPU:
        return "dgpu";
    case HSCL_PROFILE_EGPU:
        return "egpu";
    }
    return NULL;
}

int hscl_profile_parse(const char *s)
{
    static const char *const names[] = {"auto", "cpu", "igpu", "dgpu", "egpu"};
    int i;

    if (!s) {
        hscl_set_error(HSCL_E_RANGE, "hscl_profile_parse: NULL name");
        return HSCL_E_RANGE;
    }
    for (i = 0; i < 5; i++) {
        if (strcasecmp(s, names[i]) == 0)
            return i;
    }
    hscl_set_error(HSCL_E_RANGE,
                   "hscl_profile_parse: <%s> is not a profile (auto, cpu, "
                   "igpu, dgpu, egpu)",
                   s);
    return HSCL_E_RANGE;
}

int hscl_precision_parse(const char *s)
{
    if (!s) {
        hscl_set_error(HSCL_E_RANGE, "hscl_precision_parse: NULL name");
        return HSCL_E_RANGE;
    }
    if (strcasecmp(s, "fp32") == 0)
        return HSCL_PRECISION_FP32;
    if (strcasecmp(s, "fp16") == 0)
        return HSCL_PRECISION_FP16;
    hscl_set_error(HSCL_E_RANGE,
                   "hscl_precision_parse: <%s> is not a precision (fp32, "
                   "fp16)",
                   s);
    return HSCL_E_RANGE;
}

HSCL_EXPORT int hscl_list_devices(FILE *out)
{
    cl_platform_id platforms[16];
    cl_device_id devices[8];
    cl_uint np = 0, nd = 0, p, d;

    if (!out) {
        hscl_set_error(HSCL_E_RANGE, "hscl_list_devices: NULL stream");
        return HSCL_E_RANGE;
    }
    if (clGetPlatformIDs(16, platforms, &np) != CL_SUCCESS || np == 0) {
        hscl_set_error(HSCL_E_NOTFOUND,
                       "hscl_list_devices: no OpenCL platform found "
                       "(no ICD installed?)");
        return HSCL_E_NOTFOUND;
    }
    for (p = 0; p < np; p++) {
        char name[256];

        if (clGetPlatformInfo(platforms[p], CL_PLATFORM_NAME, sizeof(name),
                              name, NULL) != CL_SUCCESS)
            snprintf(name, sizeof(name), "?");
        name[sizeof(name) - 1] = 0;
        fprintf(out, "platform %u: %s\n", p, name);
        if (clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_ALL, 8, devices, &nd) !=
            CL_SUCCESS) {
            fprintf(out, "  (no devices)\n");
            continue;
        }
        for (d = 0; d < nd; d++) {
            char dname[256];
            cl_device_type dtype = 0;
            cl_ulong gmem = 0, lmem = 0;

            if (clGetDeviceInfo(devices[d], CL_DEVICE_NAME, sizeof(dname),
                                dname, NULL) != CL_SUCCESS)
                snprintf(dname, sizeof(dname), "?");
            dname[sizeof(dname) - 1] = 0;
            clGetDeviceInfo(devices[d], CL_DEVICE_TYPE, sizeof(dtype), &dtype,
                            NULL);
            clGetDeviceInfo(devices[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem),
                            &gmem, NULL);
            clGetDeviceInfo(devices[d], CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem),
                            &lmem, NULL);
            fprintf(out,
                    "  device %u: %s [type=%s global=%.0f MB local=%.0f "
                    "KB]\n",
                    d, dname,
                    dtype & CL_DEVICE_TYPE_GPU           ? "gpu"
                    : dtype & CL_DEVICE_TYPE_CPU         ? "cpu"
                    : dtype & CL_DEVICE_TYPE_ACCELERATOR ? "accelerator"
                                                         : "default",
                    (double)gmem / 1e6, (double)lmem / 1024.0);
        }
    }
    return HSCL_OK;
}

/* ------------------------------------------------------------------ */
/* Weights: the pinned checkpoints.                                    */

/* Variant key -> pinned artifact. Also accepts the exact file names. */
static const struct hscl_artifact *variant_artifact(const char *variant)
{
    static const struct {
        const char *key;
        const char *file;
    } map[] = {
        {"spat", "spat-vit-base-ultra-checkpoint-1599.pth"},
        {"spec", "spec-vit-base-ultra-checkpoint-1599.pth"},
        {"denoise-gaussian", "hypersigma_gaussian_noise_model.pth"},
        {"denoise-complex", "hypersigma_complex_noise_model.pth"},
    };
    int i;

    if (!variant)
        return NULL;
    for (i = 0; i < 4; i++) {
        if (strcmp(variant, map[i].key) == 0)
            return hscl_artifact_find(map[i].file);
    }
    return hscl_artifact_find(variant);
}

int hscl_weights_status(const char *variant, int *status, char *err,
                        size_t errlen)
{
    const struct hscl_artifact *a = variant_artifact(variant);
    char dir[4096], path[4200];
    struct stat st;
    int rc;

    if (!status) {
        hscl_set_error(HSCL_E_RANGE, "hscl_weights_status: NULL status");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (!a) {
        hscl_set_error(HSCL_E_NOTFOUND,
                       "hscl_weights_status: unknown weight variant <%s> "
                       "(spat, spec, denoise-gaussian, denoise-complex)",
                       variant ? variant : "(null)");
        api_copy_err(err, errlen);
        return HSCL_E_NOTFOUND;
    }
    rc = hscl_default_models_dir(dir, sizeof(dir));
    if (rc != HSCL_OK) {
        api_copy_err(err, errlen);
        return rc;
    }
    if (snprintf(path, sizeof(path), "%s/%s", dir, a->file) >=
        (int)sizeof(path)) {
        hscl_set_error(HSCL_E_RANGE, "hscl_weights_status: path too long");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (stat(path, &st) != 0) {
        *status = HSCL_WT_MISSING;
        return HSCL_OK;
    }
    *status =
        st.st_size == (off_t)a->size ? HSCL_WT_PRESENT : HSCL_WT_UNCONVERTED;
    return HSCL_OK;
}

/* "all" fetch: fold the per-file fractions into one 0..1 run. */
struct fetch_agg {
    hscl_progress_fn fn;
    void *user;
    int idx, total;
};

static void fetch_tramp(void *u, double frac, const char *stage)
{
    struct fetch_agg *ag = (struct fetch_agg *)u;

    if (ag->fn)
        ag->fn(ag->user, ((double)ag->idx + frac) / (double)ag->total, stage);
}

int hscl_fetch(const char *variant, hscl_progress_fn progress, void *user,
               char *err, size_t errlen)
{
    static const char *const all[] = {"spat", "spec", "denoise-gaussian",
                                      "denoise-complex"};
    const struct hscl_artifact *arts[4];
    struct fetch_agg ag;
    struct hscl_sink sink;
    int n, i, rc;

    if (!variant) {
        hscl_set_error(HSCL_E_RANGE, "hscl_fetch: NULL variant");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (strcmp(variant, "all") == 0) {
        n = 4;
        for (i = 0; i < 4; i++)
            arts[i] = variant_artifact(all[i]);
    }
    else {
        arts[0] = variant_artifact(variant);
        if (!arts[0]) {
            hscl_set_error(HSCL_E_NOTFOUND,
                           "hscl_fetch: unknown weight variant <%s> (spat, "
                           "spec, denoise-gaussian, denoise-complex, all)",
                           variant);
            api_copy_err(err, errlen);
            return HSCL_E_NOTFOUND;
        }
        n = 1;
    }
    ag.fn = progress;
    ag.user = user;
    ag.idx = 0;
    ag.total = n;
    sink.fn = fetch_tramp;
    sink.user = &ag;
    sink.mm = 1; /* fetching is a long run: MetaMonitor on by default */
    for (i = 0; i < n; i++) {
        ag.idx = i;
        rc = hscl_fetch_into(arts[i]->file, NULL, &sink);
        if (rc != HSCL_OK) {
            api_copy_err(err, errlen);
            return rc;
        }
    }
    return HSCL_OK;
}

/* ------------------------------------------------------------------ */
/* Models.                                                             */

struct hscl_model {
    hscl_model_kind kind;
    struct hscl_ctx *ctx;
    char checkpoint[4096];
    struct hscl_spat *spat;  /* HSCL_SPAT */
    struct hscl_spec *spec;  /* HSCL_SPEC */
    struct hscl_denoise *dn; /* the two denoising kinds */
};

const char *hscl_model_kind_name(hscl_model_kind kind)
{
    switch (kind) {
    case HSCL_SPAT:
        return "spat";
    case HSCL_SPEC:
        return "spec";
    case HSCL_DENOISE_GAUSSIAN:
        return "denoise-gaussian";
    case HSCL_DENOISE_COMPLEX:
        return "denoise-complex";
    case HSCL_FUSION:
        return "fusion";
    }
    return NULL;
}

void hscl_model_options_default(hscl_model_options_t *o)
{
    if (!o)
        return;
    memset(o, 0, sizeof(*o));
    o->path = NULL;
    o->models_dir = NULL;
}

/* The pinned file name of a kind inside the models directory (the
 * download.c artifact table); NULL for the kinds without a checkpoint
 * (HSCL_FUSION, P14). */
static const char *kind_file(hscl_model_kind kind)
{
    switch (kind) {
    case HSCL_SPAT:
        return "spat-vit-base-ultra-checkpoint-1599.pth";
    case HSCL_SPEC:
        return "spec-vit-base-ultra-checkpoint-1599.pth";
    case HSCL_DENOISE_GAUSSIAN:
        return "hypersigma_gaussian_noise_model.pth";
    case HSCL_DENOISE_COMPLEX:
        return "hypersigma_complex_noise_model.pth";
    default:
        return NULL;
    }
}

hscl_model *hscl_model_load(hscl_ctx *ctx, hscl_model_kind kind,
                            const char *variant,
                            const hscl_model_options_t *opts, char *err,
                            size_t errlen)
{
    hscl_model_options_t def;
    const char *kf = kind_file(kind);
    const char *d;
    struct pth_file *pf = NULL;
    struct hscl_model *m;
    char path[4096], dir[4096];
    int rc;

    if (!ctx) {
        hscl_set_error(HSCL_E_RANGE, "hscl_model_load: NULL context");
        api_copy_err(err, errlen);
        return NULL;
    }
    if (!kf) {
        hscl_set_error(HSCL_E_UNSUPPORTED,
                       kind == HSCL_FUSION
                           ? "hscl_model_load: generic fusion checkpoints "
                             "(HSCL_FUSION) are part C (P14), not supported "
                             "by this build"
                           : "hscl_model_load: unknown model kind");
        api_copy_err(err, errlen);
        return NULL;
    }
    if (variant && *variant && strcmp(variant, "base") != 0) {
        hscl_set_error(HSCL_E_UNSUPPORTED,
                       "hscl_model_load: model variant <%s>: only \"base\" "
                       "exists in this release (large / huge are P13)",
                       variant);
        api_copy_err(err, errlen);
        return NULL;
    }
    if (!opts) {
        hscl_model_options_default(&def);
        opts = &def;
    }
    if (opts->path) {
        if (snprintf(path, sizeof(path), "%s", opts->path) >=
            (int)sizeof(path)) {
            hscl_set_error(HSCL_E_RANGE, "hscl_model_load: path too long");
            api_copy_err(err, errlen);
            return NULL;
        }
    }
    else {
        d = opts->models_dir;
        if (!d) {
            rc = hscl_default_models_dir(dir, sizeof(dir));
            if (rc != HSCL_OK) {
                api_copy_err(err, errlen);
                return NULL;
            }
            d = dir;
        }
        if (snprintf(path, sizeof(path), "%s/%s", d, kf) >= (int)sizeof(path)) {
            hscl_set_error(HSCL_E_RANGE, "hscl_model_load: path too long");
            api_copy_err(err, errlen);
            return NULL;
        }
    }
    m = calloc(1, sizeof(*m));
    if (!m) {
        hscl_set_error(HSCL_E_MEM, "hscl_model_load: out of memory");
        api_copy_err(err, errlen);
        return NULL;
    }
    m->kind = kind;
    m->ctx = ctx;
    snprintf(m->checkpoint, sizeof(m->checkpoint), "%s", path);
    rc = pth_open(&pf, path);
    if (rc != HSCL_OK) {
        free(m);
        api_copy_err(err, errlen);
        return NULL;
    }
    switch (kind) {
    case HSCL_SPAT:
        rc = hscl_spat_load(&m->spat, pf, &ctx->ocl);
        break;
    case HSCL_SPEC:
        rc = hscl_spec_load(&m->spec, pf, &ctx->ocl);
        break;
    default:
        rc = hscl_denoise_load(&m->dn, pf, &ctx->ocl);
        break;
    }
    pth_close(pf);
    if (rc != HSCL_OK) {
        free(m);
        api_copy_err(err, errlen);
        return NULL;
    }
    ctx->nmodels++;
    return m;
}

void hscl_model_free(hscl_model *m)
{
    if (!m)
        return;
    switch (m->kind) {
    case HSCL_SPAT:
        hscl_spat_free(m->spat);
        break;
    case HSCL_SPEC:
        hscl_spec_free(m->spec);
        break;
    default:
        hscl_denoise_free(m->dn);
        break;
    }
    if (m->ctx && m->ctx->nmodels > 0)
        m->ctx->nmodels--;
    free(m);
}

int hscl_model_info(const hscl_model *m, hscl_model_info_t *info)
{
    if (!m || !info) {
        hscl_set_error(HSCL_E_RANGE, "hscl_model_info: invalid arguments");
        return HSCL_E_RANGE;
    }
    memset(info, 0, sizeof(*info));
    info->kind = hscl_model_kind_name(m->kind);
    switch (m->kind) {
    case HSCL_SPAT:
        info->width = HSCL_SPAT_DIM;
        info->depth = HSCL_SPAT_DEPTH;
        info->tokens = HSCL_SPAT_NTOKENS;
        info->bands = HSCL_SPAT_IN_CHANS;
        break;
    case HSCL_SPEC:
        info->width = HSCL_SPEC_DIM;
        info->depth = HSCL_SPEC_DEPTH;
        info->tokens = HSCL_SPEC_NTOKENS;
        info->bands = HSCL_SPEC_IN_CHANS;
        break;
    default:
        info->width = HSCL_DN_DIM;
        info->depth = 12; /* the spatial stack (adap / ad_spec: 4) */
        info->tokens = HSCL_DN_SPAT_N;
        info->bands = HSCL_DN_BANDS;
        break;
    }
    return HSCL_OK;
}

const char *hscl_model_checkpoint(const hscl_model *m)
{
    return m ? m->checkpoint : NULL;
}

/* ------------------------------------------------------------------ */
/* Cubes.                                                              */

int hscl_cube_read(const char *path, const hscl_read_opts *opts,
                   hscl_cube_t **cube, char *err, size_t errlen)
{
    hscl_read_opts ropts;
    int rc;

    if (!opts) {
        hscl_read_opts_default(&ropts);
        opts = &ropts;
    }
    rc = hscl_cube_read_file(path, opts, cube);

    if (rc != HSCL_OK)
        api_copy_err(err, errlen);
    return rc;
}

int hscl_cube_from_array(float *data, int bands, int rows, int cols,
                         hscl_layout layout, const float *wavelengths,
                         const float *fwhm, hscl_cube_t **cube, char *err,
                         size_t errlen)
{
    hscl_cube_t *c;
    size_t n;
    int b, y, x;

    if (!data || !cube || bands <= 0 || rows <= 0 || cols <= 0 ||
        (layout != HSCL_LAYOUT_HWC && layout != HSCL_LAYOUT_CHW)) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_cube_from_array: invalid arguments (data, "
                       "bands / rows / cols > 0, HWC or CHW layout)");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    c = calloc(1, sizeof(*c));
    if (!c) {
        hscl_set_error(HSCL_E_MEM, "hscl_cube_from_array: out of memory");
        api_copy_err(err, errlen);
        return HSCL_E_MEM;
    }
    c->width = cols;
    c->height = rows;
    c->bands = bands;
    n = (size_t)rows * cols * bands;
    if (layout == HSCL_LAYOUT_HWC) {
        /* Adopt the caller's buffer without a copy: the cube must be
         * freed before the buffer goes away. */
        c->owned = 0;
        c->data = data;
    }
    else {
        c->owned = 1;
        c->data = malloc(n * sizeof(float));
        if (!c->data) {
            free(c);
            hscl_set_error(HSCL_E_MEM,
                           "hscl_cube_from_array: out of memory (%d x %d x %d "
                           "float32)",
                           rows, cols, bands);
            api_copy_err(err, errlen);
            return HSCL_E_MEM;
        }
        for (b = 0; b < bands; b++)
            for (y = 0; y < rows; y++)
                for (x = 0; x < cols; x++)
                    c->data[((size_t)y * cols + x) * bands + b] =
                        data[((size_t)b * rows + y) * cols + x];
    }
    if (wavelengths) {
        c->wavelength_nm = malloc((size_t)bands * sizeof(float));
        if (!c->wavelength_nm) {
            hscl_cube_free(c);
            hscl_set_error(HSCL_E_MEM,
                           "hscl_cube_from_array: out of memory (wavelengths)");
            api_copy_err(err, errlen);
            return HSCL_E_MEM;
        }
        memcpy(c->wavelength_nm, wavelengths, (size_t)bands * sizeof(float));
    }
    if (fwhm) {
        c->fwhm_nm = malloc((size_t)bands * sizeof(float));
        if (!c->fwhm_nm) {
            hscl_cube_free(c);
            hscl_set_error(HSCL_E_MEM,
                           "hscl_cube_from_array: out of memory (fwhm)");
            api_copy_err(err, errlen);
            return HSCL_E_MEM;
        }
        memcpy(c->fwhm_nm, fwhm, (size_t)bands * sizeof(float));
    }
    /* Band-index georeferencing until the source says otherwise. */
    c->top = bands;
    c->bottom = 0;
    c->tb_res = 1;
    snprintf(c->source, sizeof(c->source), "array");
    *cube = c;
    return HSCL_OK;
}

int hscl_cube_geo(const hscl_cube_t *cube, hscl_geo_t *geo)
{
    if (!cube || !geo) {
        hscl_set_error(HSCL_E_RANGE, "hscl_cube_geo: invalid arguments");
        return HSCL_E_RANGE;
    }
    memset(geo, 0, sizeof(*geo));
    geo->has_georef = cube->has_georef;
    geo->north = cube->north;
    geo->south = cube->south;
    geo->east = cube->east;
    geo->west = cube->west;
    geo->ew_res = cube->ew_res;
    geo->ns_res = cube->ns_res;
    geo->top = cube->top;
    geo->bottom = cube->bottom;
    geo->tb_res = cube->tb_res;
    geo->proj = cube->proj;
    geo->zone = cube->zone;
    return HSCL_OK;
}

const char *hscl_cube_source(const hscl_cube_t *cube)
{
    return cube ? cube->source : NULL;
}

/* ------------------------------------------------------------------ */
/* Preprocessing.                                                      */

struct hscl_prepared {
    hscl_cube_t cube;  /* deep copy of the input, prep applied */
    int scale;         /* the scale mode applied */
    double vmin, vmax; /* MINMAX bounds (the undo needs them) */
};

void hscl_prep_options_default(hscl_prep_options_t *o)
{
    if (!o)
        return;
    memset(o, 0, sizeof(*o));
    o->scale = HSCL_SCALE_NONE;
    o->bands = NULL;
    o->gsd = 0.0;
}

/* Deep copy src into the (zeroed) caller struct c: fresh data,
 * wavelength and FWHM arrays, owned = 1. */
static int cube_deep_copy(hscl_cube_t *c, const hscl_cube_t *src)
{
    size_t n = (size_t)src->width * src->height * src->bands;

    memcpy(c, src, sizeof(*c));
    c->owned = 1;
    c->data = malloc(n * sizeof(float));
    if (!c->data) {
        hscl_set_error(HSCL_E_MEM, "hscl_prepare: out of memory (cube copy)");
        return HSCL_E_MEM;
    }
    memcpy(c->data, src->data, n * sizeof(float));
    c->wavelength_nm = NULL;
    c->fwhm_nm = NULL;
    if (src->wavelength_nm) {
        c->wavelength_nm = malloc((size_t)src->bands * sizeof(float));
        if (!c->wavelength_nm) {
            free(c->data);
            c->data = NULL;
            hscl_set_error(HSCL_E_MEM,
                           "hscl_prepare: out of memory (wavelength copy)");
            return HSCL_E_MEM;
        }
        memcpy(c->wavelength_nm, src->wavelength_nm,
               (size_t)src->bands * sizeof(float));
    }
    if (src->fwhm_nm) {
        c->fwhm_nm = malloc((size_t)src->bands * sizeof(float));
        if (!c->fwhm_nm) {
            free(c->data);
            c->data = NULL;
            hscl_set_error(HSCL_E_MEM,
                           "hscl_prepare: out of memory (fwhm copy)");
            return HSCL_E_MEM;
        }
        memcpy(c->fwhm_nm, src->fwhm_nm, (size_t)src->bands * sizeof(float));
    }
    return HSCL_OK;
}

int hscl_prepare(const hscl_cube_t *cube, const hscl_prep_options_t *opts,
                 hscl_prepared **out, char *err, size_t errlen)
{
    hscl_prep_options_t def;
    struct hscl_prepared *p;
    int rc;

    if (!cube || !cube->data || !out) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prepare: invalid arguments");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (!opts) {
        hscl_prep_options_default(&def);
        opts = &def;
    }
    if (opts->scale != HSCL_SCALE_NONE &&
        opts->scale != HSCL_SCALE_REFLECTANCE &&
        opts->scale != HSCL_SCALE_MINMAX) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prepare: unknown scale mode %d",
                       opts->scale);
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    p = calloc(1, sizeof(*p));
    if (!p) {
        hscl_set_error(HSCL_E_MEM, "hscl_prepare: out of memory");
        api_copy_err(err, errlen);
        return HSCL_E_MEM;
    }
    rc = cube_deep_copy(&p->cube, cube);
    if (rc != HSCL_OK)
        goto fail;
    /* The documented order: gsd -> bands -> scale. */
    if (opts->gsd > 0.0 && (rc = hscl_prep_gsd(&p->cube, opts->gsd)) != HSCL_OK)
        goto fail;
    if (opts->bands && *opts->bands &&
        (rc = hscl_prep_bands(&p->cube, opts->bands)) != HSCL_OK)
        goto fail;
    p->scale = opts->scale;
    if (opts->scale == HSCL_SCALE_REFLECTANCE) {
        rc = hscl_prep_scale(&p->cube, HSCL_SCALE_REFLECTANCE, NULL, NULL);
        if (rc != HSCL_OK)
            goto fail;
    }
    else if (opts->scale == HSCL_SCALE_MINMAX) {
        rc = hscl_prep_scale(&p->cube, HSCL_SCALE_MINMAX, &p->vmin, &p->vmax);
        if (rc != HSCL_OK)
            goto fail;
    }
    *out = (hscl_prepared *)p;
    return HSCL_OK;

fail:
    hscl_prepared_free((hscl_prepared *)p);
    api_copy_err(err, errlen);
    return rc;
}

void hscl_prepared_free(hscl_prepared *p)
{
    if (!p)
        return;
    /* The cube is embedded in the struct: free its arrays only
     * (hscl_cube_free() would also free the struct itself). */
    if (p->cube.owned) {
        free(p->cube.data);
        free(p->cube.wavelength_nm);
        free(p->cube.fwhm_nm);
    }
    free(p);
}

const hscl_cube_t *hscl_prepared_cube(const hscl_prepared *p)
{
    return p ? &p->cube : NULL;
}

int hscl_prepared_scale(const hscl_prepared *p, double *vmin, double *vmax)
{
    if (!p) {
        hscl_set_error(HSCL_E_RANGE, "hscl_prepared_scale: NULL object");
        return HSCL_E_RANGE;
    }
    if (vmin)
        *vmin = p->vmin;
    if (vmax)
        *vmax = p->vmax;
    return p->scale;
}

/* ------------------------------------------------------------------ */
/* Features.                                                           */

void hscl_features_options_default(hscl_features_options_t *o)
{
    if (!o)
        return;
    memset(o, 0, sizeof(*o));
    o->encoders = 0; /* derive from the models handed in */
    o->tile = 64;
    o->overlap = 0;
    o->pca_k = 0;
    o->batch = 0; /* the pipeline default (4) */
}

int hscl_features_run(hscl_model *spat, hscl_model *spec,
                      hscl_prepared *prepared,
                      const hscl_features_options_t *opts, hscl_features **out,
                      char *err, size_t errlen)
{
    hscl_features_options_t def;
    hscl_feat_opts_t fopts;
    struct hscl_sink sink;
    struct hscl_ctx *ctx;
    hscl_model *anchor;
    hscl_feat_result_t *f = NULL;
    int enc, rc;

    if (!prepared || !out || (!spat && !spec)) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_features_run: need a prepared cube and at least "
                       "one encoder model");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (spat && spat->kind != HSCL_SPAT) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_features_run: the first model is <%s>, the "
                       "spatial encoder needs HSCL_SPAT",
                       hscl_model_kind_name(spat->kind));
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (spec && spec->kind != HSCL_SPEC) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_features_run: the second model is <%s>, the "
                       "spectral encoder needs HSCL_SPEC",
                       hscl_model_kind_name(spec->kind));
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    anchor = spat ? spat : spec;
    ctx = anchor->ctx;
    if ((spat && spat->ctx != ctx) || (spec && spec->ctx != ctx)) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_features_run: both encoders must share one "
                       "context");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (!opts) {
        hscl_features_options_default(&def);
        opts = &def;
    }
    enc = opts->encoders;
    if (!enc)
        enc = (spat ? HSCL_FEAT_SPAT : 0) | (spec ? HSCL_FEAT_SPEC : 0);
    if (!enc) {
        hscl_set_error(HSCL_E_RANGE, "hscl_features_run: no encoder selected");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if ((enc & HSCL_FEAT_SPAT) && !spat) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_features_run: the spat encoder is selected but "
                       "no HSCL_SPAT model was given");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if ((enc & HSCL_FEAT_SPEC) && !spec) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_features_run: the spec encoder is selected but "
                       "no HSCL_SPEC model was given");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    hscl_feat_opts_default(&fopts);
    fopts.encoders = enc;
    fopts.tile = opts->tile > 0 ? opts->tile : 64;
    fopts.overlap = opts->overlap;
    fopts.pca_k = opts->pca_k;
    fopts.batch = opts->batch;
    /* The prepared cube carries the prep already (hscl_prepare did
     * gsd -> bands -> scale): scale NONE, bands NULL, gsd 0; the
     * products come back in memory (no path options). */
    sink.fn = ctx->progress;
    sink.user = ctx->progress_user;
    sink.mm = ctx->mm;
    rc = hscl_feat_run((hscl_cube_t *)hscl_prepared_cube(prepared), &fopts,
                       &ctx->ocl, spat ? spat->spat : NULL,
                       spec ? spec->spec : NULL, &sink, &f);
    if (rc != HSCL_OK) {
        api_copy_err(err, errlen);
        return rc;
    }
    *out = (hscl_features *)f;
    return HSCL_OK;
}

void hscl_features_free(hscl_features *f)
{
    hscl_feat_result_free((hscl_feat_result_t *)f);
}

/* One thread-local tensor descriptor: valid until the next call on
 * this thread (the hscl_errmsg() pattern). */
HSCL_EXPORT const hscl_tensor_t *hscl_features_tensor(const hscl_features *f,
                                                      const char *name)
{
    static _Thread_local hscl_tensor_t t;
    const hscl_feat_result_t *r = (const hscl_feat_result_t *)f;

    if (!r || !name)
        return NULL;
    memset(&t, 0, sizeof(t));
    if (!strcmp(name, "spat_tokens") && r->spat_tokens) {
        t.data = r->spat_tokens;
        t.ndim = 3;
        t.dims[0] = r->ntiles;
        t.dims[1] = HSCL_SPAT_NTOKENS;
        t.dims[2] = r->dim;
        t.strides[0] = (long)HSCL_SPAT_NTOKENS * r->dim;
        t.strides[1] = r->dim;
        t.strides[2] = 1;
        return &t;
    }
    if (!strcmp(name, "spec_tokens") && r->spec_tokens) {
        t.data = r->spec_tokens;
        t.ndim = 3;
        t.dims[0] = r->ntiles;
        t.dims[1] = HSCL_SPEC_NTOKENS;
        t.dims[2] = r->dim;
        t.strides[0] = (long)HSCL_SPEC_NTOKENS * r->dim;
        t.strides[1] = r->dim;
        t.strides[2] = 1;
        return &t;
    }
    if (!strcmp(name, "spat_pooled") && r->spat_pooled) {
        t.data = r->spat_pooled;
        t.ndim = 2;
        t.dims[0] = r->ntiles;
        t.dims[1] = r->dim;
        t.strides[0] = r->dim;
        t.strides[1] = 1;
        return &t;
    }
    if (!strcmp(name, "spec_pooled") && r->spec_pooled) {
        t.data = r->spec_pooled;
        t.ndim = 2;
        t.dims[0] = r->ntiles;
        t.dims[1] = r->dim;
        t.strides[0] = r->dim;
        t.strides[1] = 1;
        return &t;
    }
    if (!strcmp(name, "fused") && r->fused) {
        t.data = r->fused;
        t.ndim = 2;
        t.dims[0] = r->ntiles;
        t.dims[1] = 2 * r->dim;
        t.strides[0] = 2 * r->dim;
        t.strides[1] = 1;
        return &t;
    }
    if (!strcmp(name, "tile_valid") && r->tile_valid) {
        t.data = r->tile_valid;
        t.ndim = 1;
        t.dims[0] = r->ntiles;
        t.strides[0] = 1;
        return &t;
    }
    if (!strcmp(name, "dense") && r->dense) {
        t.data = r->dense;
        t.ndim = 3;
        t.dims[0] = r->height;
        t.dims[1] = r->width;
        t.dims[2] = r->dense_dim;
        t.strides[0] = (long)r->width * r->dense_dim;
        t.strides[1] = r->dense_dim;
        t.strides[2] = 1;
        return &t;
    }
    if (!strcmp(name, "pca_components") && r->pca_components) {
        t.data = r->pca_components;
        t.ndim = 2;
        t.dims[0] = r->pca_k;
        t.dims[1] = r->dim;
        t.strides[0] = r->dim;
        t.strides[1] = 1;
        return &t;
    }
    if (!strcmp(name, "pca_mean") && r->pca_mean) {
        t.data = r->pca_mean;
        t.ndim = 1;
        t.dims[0] = r->dim;
        t.strides[0] = 1;
        return &t;
    }
    if (!strcmp(name, "pca_ev") && r->pca_ev) {
        t.data = r->pca_ev;
        t.ndim = 1;
        t.dims[0] = r->pca_k;
        t.strides[0] = 1;
        return &t;
    }
    return NULL;
}

int hscl_features_int(const hscl_features *f, const char *name)
{
    const hscl_feat_result_t *r = (const hscl_feat_result_t *)f;

    if (!r || !name) {
        hscl_set_error(HSCL_E_RANGE, "hscl_features_int: invalid arguments");
        return hscl_errcode();
    }
    if (!strcmp(name, "ntiles"))
        return r->ntiles;
    if (!strcmp(name, "tile"))
        return r->tile;
    if (!strcmp(name, "overlap"))
        return r->overlap;
    if (!strcmp(name, "stride"))
        return r->stride;
    if (!strcmp(name, "width"))
        return r->width;
    if (!strcmp(name, "height"))
        return r->height;
    if (!strcmp(name, "bands"))
        return r->bands;
    if (!strcmp(name, "dim"))
        return r->dim;
    if (!strcmp(name, "dense_dim"))
        return r->dense_dim;
    if (!strcmp(name, "pca_k"))
        return r->pca_k;
    hscl_set_error(HSCL_E_NOTFOUND, "hscl_features_int: unknown scalar <%s>",
                   name);
    return hscl_errcode();
}

const int *hscl_features_tile_x0(const hscl_features *f)
{
    return f ? ((const hscl_feat_result_t *)f)->tile_x0 : NULL;
}

const int *hscl_features_tile_y0(const hscl_features *f)
{
    return f ? ((const hscl_feat_result_t *)f)->tile_y0 : NULL;
}

int hscl_features_geo(const hscl_features *f, hscl_geo_t *geo)
{
    const hscl_feat_result_t *r = (const hscl_feat_result_t *)f;

    if (!r || !geo) {
        hscl_set_error(HSCL_E_RANGE, "hscl_features_geo: invalid arguments");
        return HSCL_E_RANGE;
    }
    memset(geo, 0, sizeof(*geo));
    geo->has_georef = r->has_georef;
    geo->north = r->north;
    geo->south = r->south;
    geo->east = r->east;
    geo->west = r->west;
    geo->ew_res = r->ew_res;
    geo->ns_res = r->ns_res;
    geo->proj = r->proj;
    geo->zone = r->zone;
    /* The feature result carries no band-axis georeferencing: band
     * index space. */
    geo->top = r->bands;
    geo->bottom = 0;
    geo->tb_res = 1;
    return HSCL_OK;
}

const char *hscl_features_source(const hscl_features *f)
{
    return f ? ((const hscl_feat_result_t *)f)->source : NULL;
}

/* ------------------------------------------------------------------ */
/* Denoising.                                                          */

void hscl_denoise_options_default(hscl_denoise_options_t *o)
{
    if (!o)
        return;
    memset(o, 0, sizeof(*o));
    o->overlap = 0;
    o->tgt_wl = NULL;
    o->n_tgt = 0;
    o->tgt_fwhm = NULL;
    o->approximate = 0;
}

int hscl_denoise(hscl_model *m, hscl_prepared *prepared,
                 hscl_denoise_options_t *opts, hscl_cube_t **out, char *err,
                 size_t errlen)
{
    hscl_dn_pipe_opts_t iopts;
    struct hscl_sink sink;
    hscl_cube_t *oc = NULL;
    int rc;

    if (!m || !prepared || !out) {
        hscl_set_error(HSCL_E_RANGE, "hscl_denoise: invalid arguments");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (m->kind != HSCL_DENOISE_GAUSSIAN && m->kind != HSCL_DENOISE_COMPLEX) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_denoise: the model is <%s>, the denoising "
                       "pipeline needs HSCL_DENOISE_GAUSSIAN or "
                       "HSCL_DENOISE_COMPLEX",
                       hscl_model_kind_name(m->kind));
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    hscl_dn_pipe_opts_default(&iopts);
    if (opts) {
        iopts.overlap = opts->overlap;
        iopts.tgt_wl = opts->tgt_wl;
        iopts.n_tgt = opts->n_tgt;
        iopts.tgt_fwhm = opts->tgt_fwhm;
    }
    /* The prepared cube carries the prep stats: the graph runs on the
     * data as prepared (scale NONE here), and the public wrapper
     * undoes a recorded min-max mapping with the bounds. */
    iopts.scale = HSCL_SCALE_NONE;
    sink.fn = m->ctx->progress;
    sink.user = m->ctx->progress_user;
    sink.mm = m->ctx->mm;
    rc = hscl_denoise_cube(m->dn, hscl_prepared_cube(prepared), &iopts, &sink,
                           &oc);
    if (rc != HSCL_OK) {
        api_copy_err(err, errlen);
        return rc;
    }
    if (prepared->scale == HSCL_SCALE_MINMAX) {
        const size_t n = (size_t)oc->width * oc->height * oc->bands;
        const float range = (float)(prepared->vmax - prepared->vmin);
        const float base = (float)prepared->vmin;
        size_t j;

        for (j = 0; j < n; j++)
            oc->data[j] = oc->data[j] * range + base;
    }
    if (opts)
        opts->approximate = iopts.approximate;
    *out = oc;
    return HSCL_OK;
}

/* ------------------------------------------------------------------ */
/* Host heads.                                                         */

void hscl_kmeans_options_default(hscl_kmeans_options_t *o)
{
    if (!o)
        return;
    memset(o, 0, sizeof(*o));
    /* k stays 0: the caller must set it (1 <= k <= valid rows). */
}

int hscl_kmeans(const float *X, int n, int dim, const unsigned char *valid,
                const hscl_kmeans_options_t *opts, hscl_kmeans_result_t **out,
                char *err, size_t errlen)
{
    hscl_mat_t mat;
    hscl_kmeans_opts_t kopts;
    hscl_kmeans_t *k = NULL;
    hscl_kmeans_result_t *r;
    int rc;

    if (!X || !out || n <= 0 || dim <= 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_kmeans: invalid arguments");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (!opts)
        hscl_kmeans_opts_default(&kopts);
    else {
        kopts.k = opts->k;
        kopts.max_iter = opts->max_iter;
        kopts.seed = opts->seed;
        kopts.euclidean = opts->euclidean;
    }
    mat.n = n;
    mat.dim = dim;
    mat.data = X;
    mat.valid = valid;
    rc = hscl_kmeans_fit(&mat, &kopts, &k);
    if (rc != HSCL_OK) {
        api_copy_err(err, errlen);
        return rc;
    }
    r = malloc(sizeof(*r));
    if (!r) {
        hscl_kmeans_free(k);
        hscl_set_error(HSCL_E_MEM, "hscl_kmeans: out of memory (result)");
        api_copy_err(err, errlen);
        return HSCL_E_MEM;
    }
    r->k = k->k;
    r->dim = k->dim;
    r->iters = k->iters;
    r->inertia = k->inertia;
    r->centroids = k->centroids; /* ownership moved to the result */
    r->labels = k->labels;
    free(k);
    *out = r;
    return HSCL_OK;
}

void hscl_kmeans_result_free(hscl_kmeans_result_t *r)
{
    if (!r)
        return;
    free(r->centroids);
    free(r->labels);
    free(r);
}

struct hscl_probe {
    int method;
    int dim;
    int nclass;
    hscl_probe_ridge_t *ridge;
    hscl_probe_logistic_t *logistic;
    hscl_knn_t *knn;
};

void hscl_probe_options_default(hscl_probe_options_t *o)
{
    if (!o)
        return;
    memset(o, 0, sizeof(*o));
    o->method = HSCL_PROBE_RIDGE;
    /* lambda / max_iter / tol / k stay 0: each method's default. */
}

int hscl_probe_fit(const float *X, int n, int dim, const unsigned char *valid,
                   const int *y, const hscl_probe_options_t *opts,
                   hscl_probe **out, char *err, size_t errlen)
{
    hscl_probe_options_t def;
    hscl_mat_t mat;
    struct hscl_probe *p;
    int rc;

    if (!X || !y || !out || n <= 0 || dim <= 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_probe_fit: invalid arguments");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    if (!opts) {
        hscl_probe_options_default(&def);
        opts = &def;
    }
    p = calloc(1, sizeof(*p));
    if (!p) {
        hscl_set_error(HSCL_E_MEM, "hscl_probe_fit: out of memory");
        api_copy_err(err, errlen);
        return HSCL_E_MEM;
    }
    p->method = opts->method;
    p->dim = dim;
    mat.n = n;
    mat.dim = dim;
    mat.data = X;
    mat.valid = valid;
    switch (opts->method) {
    case HSCL_PROBE_RIDGE: {
        /* 0: the default penalty (the internal fit needs lambda > 0). */
        double lam = opts->lambda > 0.0 ? opts->lambda : 1e-4;

        rc = hscl_probe_ridge_fit(&mat, y, n, lam, &p->ridge);
        if (rc == HSCL_OK)
            p->nclass = p->ridge->nclass;
        break;
    }
    case HSCL_PROBE_LOGISTIC: {
        hscl_probe_logistic_opts_t lo;

        hscl_probe_logistic_opts_default(&lo);
        if (opts->lambda != 0.0)
            lo.lambda = opts->lambda;
        if (opts->max_iter > 0)
            lo.max_iter = opts->max_iter;
        if (opts->tol != 0.0)
            lo.tol = opts->tol;
        rc = hscl_probe_logistic_fit(&mat, y, n, &lo, &p->logistic);
        if (rc == HSCL_OK)
            p->nclass = p->logistic->nclass;
        break;
    }
    case HSCL_PROBE_KNN: {
        hscl_knn_opts_t ko;

        hscl_knn_opts_default(&ko);
        ko.k = opts->k; /* 0: the internal default (5) */
        ko.weighted = opts->weighted;
        rc = hscl_knn_fit(&mat, y, n, &ko, &p->knn);
        if (rc == HSCL_OK)
            p->nclass = p->knn->nclass;
        break;
    }
    default:
        hscl_set_error(HSCL_E_RANGE, "hscl_probe_fit: unknown method %d",
                       opts->method);
        rc = HSCL_E_RANGE;
        break;
    }
    if (rc != HSCL_OK) {
        free(p);
        api_copy_err(err, errlen);
        return rc;
    }
    *out = p;
    return HSCL_OK;
}

int hscl_probe_predict(const hscl_probe *p, const float *X, int n,
                       const unsigned char *valid, int *out, char *err,
                       size_t errlen)
{
    hscl_mat_t mat;
    int rc;

    if (!p || !X || !out || n <= 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_probe_predict: invalid arguments");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    mat.n = n;
    mat.dim = p->dim;
    mat.data = X;
    mat.valid = valid;
    switch (p->method) {
    case HSCL_PROBE_RIDGE:
        rc = hscl_probe_ridge_predict(p->ridge, &mat, out);
        break;
    case HSCL_PROBE_LOGISTIC:
        rc = hscl_probe_logistic_predict(p->logistic, &mat, out);
        break;
    case HSCL_PROBE_KNN:
        rc = hscl_knn_predict(p->knn, &mat, out);
        break;
    default:
        hscl_set_error(HSCL_E_INTERNAL, "hscl_probe_predict: unknown method");
        rc = hscl_errcode();
        break;
    }
    if (rc != HSCL_OK)
        api_copy_err(err, errlen);
    return rc;
}

int hscl_probe_nclass(const hscl_probe *p) { return p ? p->nclass : 0; }

void hscl_probe_free(hscl_probe *p)
{
    if (!p)
        return;
    switch (p->method) {
    case HSCL_PROBE_RIDGE:
        hscl_probe_ridge_free(p->ridge);
        break;
    case HSCL_PROBE_LOGISTIC:
        hscl_probe_logistic_free(p->logistic);
        break;
    case HSCL_PROBE_KNN:
        hscl_knn_free(p->knn);
        break;
    }
    free(p);
}

void hscl_change(const float *A, const float *B, int n, int dim,
                 const unsigned char *valid, float *out)
{
    if (!A || !B || !out || n <= 0 || dim <= 0)
        return; /* cannot fail: nothing sensible to write on bad args */
    hscl_change_cosine(A, B, n, dim, valid, out);
}

void hscl_similarity(const float *query, int dim, const float *db, int n,
                     const unsigned char *valid, float *sims)
{
    if (!query || !db || !sims || n <= 0 || dim <= 0)
        return;
    hscl_search_cosine(query, dim, db, n, valid, sims);
}

/* ------------------------------------------------------------------ */
/* Labels.                                                             */

int hscl_labels_raster(const char *path, int width, int height,
                       hscl_labels_t **out, char *err, size_t errlen)
{
    int rc = hscl_labels_read_raster(path, width, height, out);

    if (rc != HSCL_OK)
        api_copy_err(err, errlen);
    return rc;
}

int hscl_labels_polygons(const char *path, int width, int height,
                         const double gt[6], const char *field, int class_arg,
                         hscl_labels_t **out, char *err, size_t errlen)
{
    int rc = hscl_labels_read_polygons(path, width, height, gt, field,
                                       class_arg, out);

    if (rc != HSCL_OK)
        api_copy_err(err, errlen);
    return rc;
}

int hscl_labels_to_tiles(const hscl_labels_t *lab, int ntiles, int tile,
                         const int *tile_x0, const int *tile_y0, int *tile_cls,
                         char *err, size_t errlen)
{
    int rc = hscl_labels_tile_majority(lab, ntiles, tile, tile_x0, tile_y0,
                                       tile_cls);

    if (rc != HSCL_OK)
        api_copy_err(err, errlen);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Writers.                                                            */

int hscl_write_npy(const char *path, const float *data, int ndim,
                   const int *dims, char *err, size_t errlen)
{
    long long nelem = 1;
    int d, rc;

    if (!path || !data || !dims || ndim <= 0 || ndim > HSCL_MAX_DIMS) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_write_npy: invalid arguments (ndim in [1, %d])",
                       HSCL_MAX_DIMS);
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    for (d = 0; d < ndim; d++) {
        if (dims[d] <= 0) {
            hscl_set_error(HSCL_E_RANGE, "hscl_write_npy: dim %d is %d", d,
                           dims[d]);
            api_copy_err(err, errlen);
            return HSCL_E_RANGE;
        }
        nelem *= dims[d];
    }
    rc = hscl_npy_write(path, data, nelem, dims, ndim);
    if (rc != HSCL_OK)
        api_copy_err(err, errlen);
    return rc;
}

int hscl_read_npy(const char *path, float **data, int *ndim, int **dims,
                  char *err, size_t errlen)
{
    unsigned char magic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    unsigned char ver[2];
    unsigned hlen;
    char header[1024];
    const char *p;
    int nd = 0, shape[HSCL_MAX_DIMS], i;
    long long nelem = 1;
    float *buf;
    FILE *f;

    if (!path || !data || !ndim || !dims) {
        hscl_set_error(HSCL_E_RANGE, "hscl_read_npy: invalid arguments");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    f = fopen(path, "rb");
    if (!f) {
        hscl_set_error(HSCL_E_IO, "hscl_read_npy: cannot open <%s>", path);
        api_copy_err(err, errlen);
        return HSCL_E_IO;
    }
    if (fread(magic, 1, 6, f) != 6 || memcmp(magic, "\x93NUMPY", 6) != 0) {
        fclose(f);
        hscl_set_error(HSCL_E_FORMAT, "hscl_read_npy: <%s> is not a .npy file",
                       path);
        api_copy_err(err, errlen);
        return HSCL_E_FORMAT;
    }
    if (fread(ver, 1, 2, f) != 2) {
        fclose(f);
        hscl_set_error(HSCL_E_FORMAT, "hscl_read_npy: <%s> truncated", path);
        api_copy_err(err, errlen);
        return HSCL_E_FORMAT;
    }
    if (ver[0] == 1) {
        unsigned short h16;

        if (fread(&h16, sizeof(h16), 1, f) != 1) {
            fclose(f);
            hscl_set_error(HSCL_E_FORMAT, "hscl_read_npy: <%s> truncated",
                           path);
            api_copy_err(err, errlen);
            return HSCL_E_FORMAT;
        }
        hlen = h16;
    }
    else if (ver[0] == 2 || ver[0] == 3) {
        if (fread(&hlen, sizeof(hlen), 1, f) != 1) {
            fclose(f);
            hscl_set_error(HSCL_E_FORMAT, "hscl_read_npy: <%s> truncated",
                           path);
            api_copy_err(err, errlen);
            return HSCL_E_FORMAT;
        }
    }
    else {
        fclose(f);
        hscl_set_error(HSCL_E_UNSUPPORTED,
                       "hscl_read_npy: <%s> has .npy version %u.%u (only "
                       "1.x / 2.x / 3.x)",
                       path, ver[0], ver[1]);
        api_copy_err(err, errlen);
        return HSCL_E_UNSUPPORTED;
    }
    if (hlen == 0 || hlen >= sizeof(header) ||
        fread(header, 1, hlen, f) != hlen) {
        fclose(f);
        hscl_set_error(HSCL_E_FORMAT,
                       "hscl_read_npy: <%s> header unreadable "
                       "(len %u)",
                       path, hlen);
        api_copy_err(err, errlen);
        return HSCL_E_FORMAT;
    }
    header[hlen] = 0;
    /* dtype: float32 little endian only. */
    p = strstr(header, "'descr'");
    if (!p || !strstr(p, "'<f4'")) {
        fclose(f);
        hscl_set_error(HSCL_E_UNSUPPORTED,
                       "hscl_read_npy: <%s> is not little-endian float32 "
                       "(descr '<f4')",
                       path);
        api_copy_err(err, errlen);
        return HSCL_E_UNSUPPORTED;
    }
    if (strstr(header, "'fortran_order': True")) {
        fclose(f);
        hscl_set_error(HSCL_E_UNSUPPORTED,
                       "hscl_read_npy: <%s> is Fortran-ordered", path);
        api_copy_err(err, errlen);
        return HSCL_E_UNSUPPORTED;
    }
    /* shape: the integer tuple after 'shape'. */
    p = strstr(header, "'shape'");
    if (!p || !(p = strchr(p, '('))) {
        fclose(f);
        hscl_set_error(HSCL_E_FORMAT,
                       "hscl_read_npy: <%s> header has no "
                       "shape",
                       path);
        api_copy_err(err, errlen);
        return HSCL_E_FORMAT;
    }
    p++;
    while (*p && *p != ')') {
        char *end;
        long v = strtol(p, &end, 10);

        if (end == p) {
            p++; /* comma, space */
            continue;
        }
        if (nd >= HSCL_MAX_DIMS) {
            fclose(f);
            hscl_set_error(HSCL_E_UNSUPPORTED,
                           "hscl_read_npy: <%s> has more than %d dimensions",
                           path, HSCL_MAX_DIMS);
            api_copy_err(err, errlen);
            return HSCL_E_UNSUPPORTED;
        }
        shape[nd++] = (int)v;
        nelem *= v;
        p = end;
    }
    buf = malloc((size_t)nelem * sizeof(float));
    if (!buf) {
        fclose(f);
        hscl_set_error(HSCL_E_MEM, "hscl_read_npy: out of memory (%lld floats)",
                       nelem);
        api_copy_err(err, errlen);
        return HSCL_E_MEM;
    }
    if (nelem > 0 &&
        fread(buf, sizeof(float), (size_t)nelem, f) != (size_t)nelem) {
        free(buf);
        fclose(f);
        hscl_set_error(HSCL_E_IO, "hscl_read_npy: short read on <%s>", path);
        api_copy_err(err, errlen);
        return HSCL_E_IO;
    }
    fclose(f);
    *data = buf;
    *ndim = nd;
    *dims = malloc((size_t)(nd > 0 ? nd : 1) * sizeof(int));
    if (!*dims) {
        free(buf);
        hscl_set_error(HSCL_E_MEM, "hscl_read_npy: out of memory (dims)");
        api_copy_err(err, errlen);
        return HSCL_E_MEM;
    }
    for (i = 0; i < nd; i++)
        (*dims)[i] = shape[i];
    return HSCL_OK;
}

/* GDAL error capture for the public writer (the readers have their
 * own handlers). */
static char g_api_gdal_msg[512];

static void api_gdal_silent_error(CPLErr eErr, CPLErrorNum num, const char *msg)
{
    (void)eErr;
    (void)num;
    if (msg && *msg)
        snprintf(g_api_gdal_msg, sizeof(g_api_gdal_msg), "%s", msg);
}

int hscl_write_geotiff(const char *path, const float *data, int width,
                       int height, int bands, float nodata,
                       const hscl_geo_t *geo, const char *source,
                       const float *band_wl, char *err, size_t errlen)
{
    GDALDatasetH ds = NULL;
    GDALDriverH drv;
    double gt[6];
    float *buf = NULL;
    int rc = HSCL_OK, b, x, y;

    if (!path || !data || width <= 0 || height <= 0 || bands <= 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_write_geotiff: invalid arguments");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    CPLSetErrorHandler(api_gdal_silent_error);
    GDALAllRegister();
    g_api_gdal_msg[0] = 0;
    drv = GDALGetDriverByName("GTiff");
    if (!drv) {
        hscl_set_error(HSCL_E_NOTFOUND, "GDAL has no GTiff driver");
        api_copy_err(err, errlen);
        return HSCL_E_NOTFOUND;
    }
    ds = GDALCreate(drv, path, width, height, bands, GDT_Float32, NULL);
    if (!ds) {
        hscl_set_error(HSCL_E_IO, "GDAL cannot create <%s>: %s", path,
                       g_api_gdal_msg[0] ? g_api_gdal_msg : "unknown error");
        api_copy_err(err, errlen);
        return HSCL_E_IO;
    }
    if (geo && geo->has_georef) {
        gt[0] = geo->west;
        gt[1] = geo->ew_res;
        gt[2] = 0.0;
        gt[3] = geo->north;
        gt[4] = 0.0;
        gt[5] = -geo->ns_res;
        GDALSetGeoTransform(ds, gt);
    }
    if (source && *source)
        GDALSetMetadataItem(ds, "HSCL_SOURCE", source, NULL);
    if (band_wl) {
        /* The reader accepts a WAVELENGTH metadata item: a comma-
         * separated list of centre wavelengths, one per band. */
        char wl[8192];
        int o = 0;

        for (b = 0; b < bands && o + 32 < (int)sizeof(wl); b++)
            o += snprintf(wl + o, sizeof(wl) - (size_t)o, "%s%.9g",
                          b ? ", " : "", (double)band_wl[b]);
        GDALSetMetadataItem(ds, "WAVELENGTH", wl, NULL);
    }
    buf = malloc((size_t)width * height * sizeof(float));
    if (!buf) {
        GDALClose(ds);
        hscl_set_error(HSCL_E_MEM, "hscl_write_geotiff: out of memory (band "
                                   "buffer)");
        api_copy_err(err, errlen);
        return HSCL_E_MEM;
    }
    for (b = 0; b < bands; b++) {
        GDALRasterBandH band = GDALGetRasterBand(ds, b + 1);

        for (y = 0; y < height; y++)
            for (x = 0; x < width; x++) {
                const float v = data[((size_t)y * width + x) * bands + b];

                buf[(size_t)y * width + x] = isnan(v) ? nodata : v;
            }
        g_api_gdal_msg[0] = 0;
        if (GDALRasterIO(band, GF_Write, 0, 0, width, height, buf, width,
                         height, GDT_Float32, 0, 0) != CE_None) {
            rc = HSCL_E_IO;
            hscl_set_error(
                HSCL_E_IO, "GDAL cannot write band %d of <%s>: %s", b + 1, path,
                g_api_gdal_msg[0] ? g_api_gdal_msg : "unknown error");
            break;
        }
        /* A NaN sentinel needs no tag: the values themselves are NaN. */
        if (!isnan((double)nodata))
            GDALSetRasterNoDataValue(band, (double)nodata);
    }
    free(buf);
    GDALClose(ds);
    if (rc != HSCL_OK)
        api_copy_err(err, errlen);
    return rc;
}

int hscl_write_json(const char *path, const hscl_features *f, char *err,
                    size_t errlen)
{
    const hscl_feat_result_t *r = (const hscl_feat_result_t *)f;
    hscl_feat_opts_t o;
    int rc;

    if (!path || !f) {
        hscl_set_error(HSCL_E_RANGE, "hscl_write_json: invalid arguments");
        api_copy_err(err, errlen);
        return HSCL_E_RANGE;
    }
    /* The index writer reads the encoder selection and the nodata out
     * of the opts: derive them from the result (NaN nodata: the dense
     * map carries NaN itself). */
    hscl_feat_opts_default(&o);
    o.encoders = (r->spat_tokens ? HSCL_FEAT_SPAT : 0) |
                 (r->spec_tokens ? HSCL_FEAT_SPEC : 0);
    if (!o.encoders)
        o.encoders = HSCL_FEAT_SPAT | HSCL_FEAT_SPEC;
    o.nodata = (float)NAN;
    rc = hscl_feat_write_index_json(path, r, &o);
    if (rc != HSCL_OK)
        api_copy_err(err, errlen);
    return rc;
}