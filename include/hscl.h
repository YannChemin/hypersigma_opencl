/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin@gmail.com>
 * PURPOSE:      Public C API of libhscl (HyperSIGMA inference with
 *               OpenCL): contexts (device / profile / precision),
 *               weight fetch and status, models (the two frozen MAE
 *               encoders and the two released SSFusionFramework
 *               denoising checkpoints), hyperspectral cubes (GDAL /
 *               GRASS raster3d readers, numpy-style arrays without a
 *               copy), preprocessing, the feature products (tokens,
 *               dense maps, PCA), the denoising pipeline, the host
 *               heads (k-means, probes, change, similarity) and the
 *               writers (.npy, GeoTIFF, JSON).
 *
 *               Every call that can fail returns HSCL_OK (0) or a
 *               negative HSCL_E* code; the message is in the
 *               thread-local error channel (hscl_errmsg()) and, for
 *               the calls taking them, copied into the caller's
 *               (err, errlen) buffer. The library prints nothing and
 *               never calls exit(): progress goes to the context's
 *               callback, MetaMonitor slots are the default sink
 *               (hscl_ctx_options.metamonitor = 0 turns them off).
 *               No global state: two contexts in one process work,
 *               contexts are independent; a model borrows its
 *               context's device and must be freed before the
 *               context. Only HSCL_EXPORT symbols leave the library.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_HSCL_H
#define HSCL_HSCL_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HSCL_VERSION_MAJOR 0
#define HSCL_VERSION_MINOR 1
#define HSCL_VERSION_PATCH 0

/* Bumped whenever the ABI changes in an incompatible way; the Python
 * binding checks hscl_abi_version() at import and fails loudly. */
#define HSCL_ABI_VERSION 1

#if defined(__GNUC__) || defined(__clang__)
#define HSCL_EXPORT __attribute__((visibility("default")))
#else
#define HSCL_EXPORT
#endif

/* Error codes. Every library call returns HSCL_OK (0) or a negative
 * code; the matching message is in the thread's error buffer, read
 * back with hscl_errmsg(). */
enum {
    HSCL_OK = 0,
    HSCL_E_IO = -1,          /* File, download or device IO failed. */
    HSCL_E_FORMAT = -2,      /* Malformed or unsupported file format. */
    HSCL_E_MEM = -3,         /* Allocation failed. */
    HSCL_E_NOTFOUND = -4,    /* Tensor, file or device not found. */
    HSCL_E_UNSUPPORTED = -5, /* Valid but not supported (dtype, zip64...). */
    HSCL_E_RANGE = -6,       /* Value out of range. */
    HSCL_E_INTERNAL = -7,    /* Should not happen. */
    HSCL_E_OFFLINE = -8      /* Network refused by policy (HSCL_OFFLINE). */
};

/* Version of the loaded library ("major.minor.patch"). */
HSCL_EXPORT const char *hscl_version(void);

/* ABI version of the loaded library (the macro above at build time). */
HSCL_EXPORT int hscl_abi_version(void);

/* Message of the last error on this thread ("no error" if none yet).
 * The buffer is thread-local and only valid until the next failing
 * call on the same thread. */
HSCL_EXPORT const char *hscl_errmsg(void);

/* Code of the last error on this thread (HSCL_OK if none yet). */
HSCL_EXPORT int hscl_errcode(void);

/* ------------------------------------------------------------------ */
/* Contexts: the OpenCL device, its profile and the reporting sinks. */

/* Device profiles (env HSCL_PROFILE, the profile= option). They
 * choose the buffer strategy and the GEMM kernels:
 * - cpu:  host-memory device (PoCL): mapped buffers, GEMM kernels
 *         without local memory, vectorised along the contiguous axis.
 * - igpu: GPU sharing host memory: transfers by mapping instead of
 *         copying; the driver places the buffers.
 * - dgpu: GPU with its own memory on internal PCIe: device buffers.
 * - egpu: GPU behind a slow link (Thunderbolt, PoCL-Remote): device
 *         buffers, transfers through a pinned staging buffer.
 * auto picks the best available device and records why. */
typedef enum {
    HSCL_PROFILE_AUTO = 0,
    HSCL_PROFILE_CPU,
    HSCL_PROFILE_IGPU,
    HSCL_PROFILE_DGPU,
    HSCL_PROFILE_EGPU
} hscl_profile;

/* Tensor storage precision: fp32, or IEEE half on the device (the
 * arithmetic stays float). fp16 needs cl_khr_fp16. */
typedef enum { HSCL_PRECISION_FP32 = 0, HSCL_PRECISION_FP16 = 1 } hscl_precision;

/* Progress: fraction 0..1 of the current stage plus its name. */
typedef void (*hscl_progress_fn)(void *user, double fraction,
                                 const char *stage);

/* Log: level 0 info, 1 warning, 2 debug. The library itself prints
 * nothing; this is where its messages go. */
typedef void (*hscl_log_fn)(void *user, int level, const char *msg);

typedef struct hscl_ctx_options {
    hscl_profile profile;      /* HSCL_PROFILE_AUTO. */
    hscl_precision precision;  /* HSCL_PRECISION_FP32. */
    hscl_progress_fn progress; /* NULL: no callback. */
    void *progress_user;       /* Its first argument. */
    hscl_log_fn log;           /* NULL: no callback. */
    void *log_user;            /* Its first argument. */
    int metamonitor;           /* 1 (the default): MetaMonitor slot
                                  files for the long runs; 0 silences
                                  them. */
} hscl_ctx_options_t;

typedef struct hscl_ctx hscl_ctx;

HSCL_EXPORT void hscl_ctx_options_default(hscl_ctx_options_t *o);

/* Open a context: select the device, build the embedded kernels.
 * opts NULL: hscl_ctx_options_default(). Returns NULL on failure
 * (message in the error channel and copied into err). */
HSCL_EXPORT hscl_ctx *hscl_ctx_create(const hscl_ctx_options_t *opts, char *err,
                                      size_t errlen);

/* Release the context. Models loaded on it must be freed first. */
HSCL_EXPORT void hscl_ctx_destroy(hscl_ctx *ctx);

HSCL_EXPORT const char *hscl_ctx_device_name(const hscl_ctx *ctx);
HSCL_EXPORT const char *hscl_ctx_platform_name(const hscl_ctx *ctx);

/* The profile in use (the detected one when AUTO was asked) and why. */
HSCL_EXPORT hscl_profile hscl_ctx_profile(const hscl_ctx *ctx);
HSCL_EXPORT const char *hscl_ctx_profile_reason(const hscl_ctx *ctx);

HSCL_EXPORT const char *hscl_profile_name(hscl_profile p);

/* "auto" / "cpu" / "igpu" / "dgpu" / "egpu" -> enum, or a negative
 * HSCL_E* code. Same for the precision ("fp32" / "fp16"). */
HSCL_EXPORT int hscl_profile_parse(const char *s);
HSCL_EXPORT int hscl_precision_parse(const char *s);

/* The OpenCL platforms and devices with their capabilities, as a
 * table on out (a caller-provided stream: the library prints nothing
 * on its own). Returns HSCL_OK or a negative code. */
HSCL_EXPORT int hscl_list_devices(FILE *out);

/* ------------------------------------------------------------------ */
/* Weights: the pinned checkpoints of WHU-Sigma/HyperSIGMA. */

/* The default models directory: $HSCL_MODELS, else $HSCL_MODEL_DIR
 * (the legacy name), else $HOME/models/hypersigma. Writes the path
 * into buf; HSCL_OK or a negative code. */
HSCL_EXPORT int hscl_default_models_dir(char *buf, size_t len);

/* State of one weight variant ("spat", "spec",
 * "denoise-gaussian", "denoise-complex"):
 * HSCL_WT_MISSING     no checkpoint file;
 * HSCL_WT_PRESENT     present at the pinned size (a size check only,
 *                     the file is not opened);
 * HSCL_WT_UNCONVERTED present but not at the pinned size (stale or
 *                     partial download): fetch it again. */
enum { HSCL_WT_MISSING = 0, HSCL_WT_PRESENT, HSCL_WT_UNCONVERTED };

HSCL_EXPORT int hscl_weights_status(const char *variant, int *status, char *err,
                                    size_t errlen);

/* Fetch one variant (or "all": the four in order) into the default
 * models directory: resumable, size- and sha256-checked, nothing is
 * ever fetched silently (HSCL_OFFLINE=1 refuses with HSCL_E_OFFLINE).
 * progress: 0..1 over the whole fetch (the stage is the file name). */
HSCL_EXPORT int hscl_fetch(const char *variant, hscl_progress_fn progress,
                           void *user, char *err, size_t errlen);

/* ------------------------------------------------------------------ */
/* Models. */

typedef enum {
    HSCL_SPAT = 0,         /* Frozen spatial MAE encoder (features). */
    HSCL_SPEC,             /* Frozen spectral MAE encoder (features). */
    HSCL_DENOISE_GAUSSIAN, /* SSFusionFramework, Gaussian-noise weights. */
    HSCL_DENOISE_COMPLEX,  /* SSFusionFramework, complex-noise weights. */
    HSCL_FUSION            /* Generic fine-tuned SSFusionFramework
                              (part C, P14): not supported yet. */
} hscl_model_kind;

/* "spat" / "spec" / "denoise-gaussian" / "denoise-complex" /
 * "fusion"; NULL for an unknown kind. */
HSCL_EXPORT const char *hscl_model_kind_name(hscl_model_kind kind);

typedef struct hscl_model_options {
    /* Explicit checkpoint file. NULL: the default models directory
     * plus the pinned file name of the kind. */
    const char *path;
    /* Models directory for the pinned file name (NULL:
     * hscl_default_models_dir()). */
    const char *models_dir;
} hscl_model_options_t;

HSCL_EXPORT void hscl_model_options_default(hscl_model_options_t *o);

typedef struct hscl_model hscl_model;

/* Load a model on ctx. variant: "base" (or NULL) for now; "large" /
 * "huge" are P13 and refused with HSCL_E_UNSUPPORTED. The checkpoint
 * is never downloaded here: fetch it first (hscl_fetch). Returns NULL
 * on failure (message in the error channel and copied into err).
 * The model borrows ctx's device: free it before the context. */
HSCL_EXPORT hscl_model *hscl_model_load(hscl_ctx *ctx, hscl_model_kind kind,
                                        const char *variant,
                                        const hscl_model_options_t *opts,
                                        char *err, size_t errlen);

HSCL_EXPORT void hscl_model_free(hscl_model *m);

typedef struct hscl_model_info {
    const char *kind; /* hscl_model_kind_name(). */
    int width;        /* Feature width (768 for every kind). */
    int depth;        /* Blocks of the main transformer stack. */
    int tokens;       /* Tokens per 64x64 tile (spat 64, spec 100,
                         denoise 1024: its 32x32 spatial grid). */
    int bands;        /* Input bands the graph expects (100 / 191). */
} hscl_model_info_t;

HSCL_EXPORT int hscl_model_info(const hscl_model *m, hscl_model_info_t *info);

/* The checkpoint path the model was loaded from. */
HSCL_EXPORT const char *hscl_model_checkpoint(const hscl_model *m);

/* ------------------------------------------------------------------ */
/* Cubes: [height][width][bands] float32, NaN = nodata. */

/* Georeferencing (projected, map units). has_georef = 0 when the
 * source carries none; top/bottom/tb_res are then in band-index
 * space (top = bands, bottom = 0, tb_res = 1). */
typedef struct hscl_geo {
    int has_georef;
    double north, south, east, west; /* Extents. */
    double ew_res, ns_res;           /* Pixel size. */
    double top, bottom, tb_res;      /* Band axis. */
    int proj, zone;                  /* Projection / zone (0: unknown). */
} hscl_geo_t;

/* A hyperspectral cube in memory. data is [height][width][bands]
 * float32, row-major, NaN marking NULL pixels (per-pixel, all bands
 * of that pixel share the mask). Wavelength/FWHM arrays have `bands`
 * entries and are NULL when the source carries no metadata.
 * owned: 1 (readers and pipelines allocate) when hscl_cube_free()
 * releases data / wavelength_nm / fwhm_nm; 0 when the arrays belong
 * to the caller (hscl_cube_from_array() adopting a buffer) and only
 * the struct itself is freed. */
typedef struct hscl_cube {
    int width;  /* columns (x) */
    int height; /* rows (y) */
    int bands;  /* spectral bands (z) */
    int owned;  /* 1: hscl_cube_free() releases the arrays */
    float *data;

    float *wavelength_nm; /* NULL when unknown */
    float *fwhm_nm;       /* NULL when unknown */

    /* Georeferencing (projected, map units). has_georef is 0 when the
     * source carries none; top/bottom/tb_res are then in band-index
     * space (top = bands, bottom = 0, tb_res = 1). */
    int has_georef;
    double north, south, east, west;
    double ew_res, ns_res;
    double top, bottom, tb_res;
    int proj, zone;

    /* Human-readable origin, e.g. "gtiff:/path/x.tif" or
     * "grass:mosaic_final@PERMANENT (expeSiteAlpha_drone)". */
    char source[256];
} hscl_cube_t;

/* Memory layout of a caller-supplied array. */
typedef enum {
    HSCL_LAYOUT_HWC = 0, /* [rows][cols][bands], row-major. */
    HSCL_LAYOUT_CHW      /* [bands][rows][cols], row-major. */
} hscl_layout;

typedef struct hscl_read_opts {
    /* GRASS raster3d source. When grass_map is set the file `path` is
     * ignored and the map is read from the GRASS session:
     *   grass_map      "mapname" or "mapname@mapset" (default mapset
     *                  PERMANENT)
     *   grass_location location directory (absolute) or, with
     *                  grass_gisdbase, a location name inside it
     *   grass_gisdbase GISDBASE directory (defaults to the parent of an
     *                  absolute grass_location)
     *   grass_gisbase  GRASS installation (defaults to $GISBASE, then
     *                  the build-time prefix)
     * Only one GRASS location can be initialised per process (GRASS
     * limitation: G_gisinit is a no-op after the first call).
     */
    const char *grass_map;
    const char *grass_location;
    const char *grass_gisdbase;
    const char *grass_gisbase;

    /* Sub-window [x0, x0+w) x [y0, y0+h) in pixels from the map origin
     * (north-west corner). has_window = 0 reads the full raster. */
    int has_window, x0, y0, w, h;
} hscl_read_opts;

/* Fill opts with defaults (all-NULL pointers, no window). */
HSCL_EXPORT void hscl_read_opts_default(hscl_read_opts *opts);

/* Read a cube (GeoTIFF / ENVI / any GDAL raster, or a GRASS raster3d
 * when opts->grass_map is set). On success *cube is fresh heap
 * storage (hscl_cube_free()). */
HSCL_EXPORT int hscl_cube_read(const char *path, const hscl_read_opts *opts,
                               hscl_cube_t **cube, char *err, size_t errlen);

/* Wrap (or convert) a caller buffer into a cube. data: float32,
 * `layout` order; HWC is adopted without a copy (the cube's owned
 * flag is 0: the caller keeps the buffer alive until
 * hscl_cube_free()), CHW is transposed into a fresh copy.
 * wavelengths / fwhm ([bands] each, NULL allowed) are copied. The
 * cube carries no georeferencing (band-index band axis) and the
 * source "array". */
HSCL_EXPORT int hscl_cube_from_array(float *data, int bands, int rows, int cols,
                                     hscl_layout layout,
                                     const float *wavelengths,
                                     const float *fwhm, hscl_cube_t **cube,
                                     char *err, size_t errlen);

HSCL_EXPORT void hscl_cube_free(hscl_cube_t *cube);

HSCL_EXPORT int hscl_cube_geo(const hscl_cube_t *cube, hscl_geo_t *geo);
HSCL_EXPORT const char *hscl_cube_source(const hscl_cube_t *cube);

/* ------------------------------------------------------------------ */
/* Preprocessing: the documented order is gsd -> bands -> scale. */

/* Scaling modes. */
enum {
    HSCL_SCALE_NONE = 0,    /* leave the data as read */
    HSCL_SCALE_REFLECTANCE, /* stored / 10000 (expeSiteAlpha hyper.json) */
    HSCL_SCALE_MINMAX       /* (v - vmin) / (vmax - vmin) over all
                               valid voxels; the bounds are kept so
                               the mapping can be undone */
};

typedef struct hscl_prep_options {
    int scale;         /* HSCL_SCALE_*; MINMAX records the bounds so
                          hscl_denoise() undoes the mapping. */
    const char *bands; /* Band-grid spec, prep syntax ("window:<a>-<b>",
                          "select:<n>", "hyperion[:<start>]",
                          "hydice"; NULL: keep the bands). */
    double gsd;        /* Target pixel size in metres (0: keep). */
} hscl_prep_options_t;

HSCL_EXPORT void hscl_prep_options_default(hscl_prep_options_t *o);

typedef struct hscl_prepared hscl_prepared;

/* A deep copy of cube with the prep stages applied (gsd -> bands ->
 * scale). The original cube is not modified. */
HSCL_EXPORT int hscl_prepare(const hscl_cube_t *cube,
                             const hscl_prep_options_t *opts,
                             hscl_prepared **out, char *err, size_t errlen);

HSCL_EXPORT void hscl_prepared_free(hscl_prepared *p);

/* The prepped cube (borrowed; valid until hscl_prepared_free()). */
HSCL_EXPORT const hscl_cube_t *hscl_prepared_cube(const hscl_prepared *p);

/* The scale that was applied and, for MINMAX, its bounds (both may
 * be NULL). */
HSCL_EXPORT int hscl_prepared_scale(const hscl_prepared *p, double *vmin,
                                    double *vmax);

/* ------------------------------------------------------------------ */
/* Features: the frozen encoders over the tiles of a prepared cube. */

/* Encoder selection bitmask (hscl_features_options.encoders). */
#define HSCL_FEAT_SPAT 1
#define HSCL_FEAT_SPEC 2

typedef struct hscl_features_options {
    int encoders; /* HSCL_FEAT_SPAT | HSCL_FEAT_SPEC; must match the
                     models handed to hscl_features_run() (0: derive
                     them from the models). */
    int tile;     /* Tile edge in pixels (64, the encoder size). */
    int overlap;  /* Tile overlap in pixels (0: none). */
    int pca_k;    /* PCA components (0: no PCA; reduces the dense map). */
    int batch;    /* Tiles per encoder batch (0: default 4). */
} hscl_features_options_t;

HSCL_EXPORT void hscl_features_options_default(hscl_features_options_t *o);

/* A typed result array: owned by the features object (valid until
 * hscl_features_free()), C-contiguous. */
#define HSCL_MAX_DIMS 8

typedef struct hscl_tensor {
    int ndim;
    int dims[HSCL_MAX_DIMS];
    long strides[HSCL_MAX_DIMS]; /* In elements. */
    const float *data;
} hscl_tensor_t;

typedef struct hscl_features hscl_features;

/* Run the encoders over the prepared cube. spat / spec: the loaded
 * HSCL_SPAT / HSCL_SPEC models (either NULL when the other runs; the
 * non-NULL ones must match opts->encoders). Products (borrowed
 * through hscl_features_tensor()): "spat_tokens" [ntiles, 64, 768],
 * "spec_tokens" [ntiles, 100, 768], "spat_pooled" / "spec_pooled"
 * [ntiles, 768], "fused" [ntiles, 1536], "tile_valid" [ntiles],
 * "dense" [height, width, dense_dim], "pca_components" [pca_k, 768],
 * "pca_mean" [768], "pca_ev" [pca_k]. Scalars through
 * hscl_features_int(): "ntiles", "tile", "overlap", "stride", "width",
 * "height", "bands", "dim", "dense_dim", "pca_k". */
HSCL_EXPORT int hscl_features_run(hscl_model *spat, hscl_model *spec,
                                  hscl_prepared *prepared,
                                  const hscl_features_options_t *opts,
                                  hscl_features **out, char *err,
                                  size_t errlen);

HSCL_EXPORT void hscl_features_free(hscl_features *f);

/* NULL when the product does not exist (encoder disabled, PCA off). */
HSCL_EXPORT const hscl_tensor_t *hscl_features_tensor(const hscl_features *f,
                                                      const char *name);

/* HSCL_E_NOTFOUND for an unknown scalar name. */
HSCL_EXPORT int hscl_features_int(const hscl_features *f, const char *name);

/* Tile top-left corners, cube pixels ([ntiles] each). */
HSCL_EXPORT const int *hscl_features_tile_x0(const hscl_features *f);
HSCL_EXPORT const int *hscl_features_tile_y0(const hscl_features *f);

HSCL_EXPORT int hscl_features_geo(const hscl_features *f, hscl_geo_t *geo);
HSCL_EXPORT const char *hscl_features_source(const hscl_features *f);

/* ------------------------------------------------------------------ */
/* Denoising: the SSFusionFramework graph over a prepared cube. */

typedef struct hscl_denoise_options {
    int overlap;           /* Tile overlap in pixels (0: none). Tiles
                              are fixed at 64x64 (the graph size). */
    /* Optional inverse band resampling (--to-native): resample the
     * denoised 191-band output onto tgt_wl with Gaussian
     * interpolation (source SRF: the cube's own band metadata, the
     * HYDICE grid as fallback; target SRF: tgt_fwhm, or a nominal
     * 10 nm when NULL). Approximate: the 191-band output is itself a
     * resampling of the native grid, so the inverse cannot be exact.
     * tgt_wl NULL: off. */
    const float *tgt_wl;
    int n_tgt;
    const float *tgt_fwhm;
    int approximate; /* out: 1 when the resampling ran. */
} hscl_denoise_options_t;

HSCL_EXPORT void hscl_denoise_options_default(hscl_denoise_options_t *o);

/* Denoise a prepared cube (a HSCL_DENOISE_GAUSSIAN or
 * HSCL_DENOISE_COMPLEX model). The cube is not modified; the output
 * is fresh heap storage with the input's georeferencing and band
 * metadata. When hscl_prepare() applied HSCL_SCALE_MINMAX, the
 * mapping is undone here. opts NULL: defaults. */
HSCL_EXPORT int hscl_denoise(hscl_model *m, hscl_prepared *prepared,
                             hscl_denoise_options_t *opts, hscl_cube_t **out,
                             char *err, size_t errlen);

/* ------------------------------------------------------------------ */
/* Host heads: the analyses that need no deep training. */

/* k-means on feature rows. X: [n, dim] row-major float32; *valid,
 * when not NULL, one byte per row (1 usable, 0 nodata: invalid rows
 * are skipped by the fit and get label -1). Deterministic: the
 * k-means++ centres come from a splitmix64 stream seeded by
 * opts->seed. */
typedef struct hscl_kmeans_options {
    int k;         /* Clusters. */
    int max_iter;  /* Lloyd iterations (0: default 300). */
    unsigned seed; /* k-means++ RNG seed. */
    int euclidean; /* 0: L2-normalise the rows first (spherical
                      k-means, the cosine geometry of ViT embeddings;
                      the centroids come out in that normalised
                      space), 1: plain Euclidean k-means. */
} hscl_kmeans_options_t;

HSCL_EXPORT void hscl_kmeans_options_default(hscl_kmeans_options_t *o);

typedef struct hscl_kmeans_result {
    int k, dim;
    int iters;      /* Lloyd iterations run. */
    double inertia; /* Sum of squared assignment distances (working
                       space: normalised rows when !euclidean). */
    float *centroids; /* [k, dim] fresh heap. */
    int *labels;      /* [n] fresh heap, -1 = invalid row. */
} hscl_kmeans_result_t;

HSCL_EXPORT int hscl_kmeans(const float *X, int n, int dim,
                            const unsigned char *valid,
                            const hscl_kmeans_options_t *opts,
                            hscl_kmeans_result_t **out, char *err,
                            size_t errlen);

HSCL_EXPORT void hscl_kmeans_result_free(hscl_kmeans_result_t *c);

/* Linear probes on labelled feature rows. method: HSCL_PROBE_RIDGE
 * (closed form: normal equations + Cholesky on the one-hot labels),
 * HSCL_PROBE_LOGISTIC (multinomial, L2, L-BFGS in C) or
 * HSCL_PROBE_KNN (cosine top-k vote). y: [n] class ids; invalid rows
 * (valid == 0) and y < 0 are skipped by the fit. Predictions:
 * argmax class, -1 on invalid rows. */
enum { HSCL_PROBE_RIDGE = 0, HSCL_PROBE_LOGISTIC, HSCL_PROBE_KNN };

typedef struct hscl_probe_options {
    int method;    /* HSCL_PROBE_RIDGE / _LOGISTIC / _KNN. */
    double lambda; /* L2 penalty (ridge / logistic; 0: default). */
    int max_iter;  /* Logistic L-BFGS iterations (0: default 500). */
    double tol;    /* Logistic stop at ||grad||_inf < tol (0: default). */
    int k;         /* k-NN neighbours (0: default 5). */
    int weighted;  /* k-NN: 1 = distance-weighted vote, 0 = uniform. */
} hscl_probe_options_t;

HSCL_EXPORT void hscl_probe_options_default(hscl_probe_options_t *o);

typedef struct hscl_probe hscl_probe;

HSCL_EXPORT int hscl_probe_fit(const float *X, int n, int dim,
                               const unsigned char *valid, const int *y,
                               const hscl_probe_options_t *opts,
                               hscl_probe **out, char *err, size_t errlen);

HSCL_EXPORT int hscl_probe_predict(const hscl_probe *p, const float *X, int n,
                                   const unsigned char *valid, int *out,
                                   char *err, size_t errlen);

/* Number of classes the fit saw (max class + 1). */
HSCL_EXPORT int hscl_probe_nclass(const hscl_probe *p);

HSCL_EXPORT void hscl_probe_free(hscl_probe *p);

/* Change: out[i] = 1 - cos(A_i, B_i) for two co-registered dates
 * (same grid, row per pixel or per tile); NaN when either row is
 * invalid or zero-norm. Cannot fail. */
HSCL_EXPORT void hscl_change(const float *A, const float *B, int n, int dim,
                             const unsigned char *valid, float *out);

/* Similarity: sims[i] = cos(query, DB_i); NaN likewise. */
HSCL_EXPORT void hscl_similarity(const float *query, int dim, const float *db,
                                 int n, const unsigned char *valid,
                                 float *sims);

/* Top-k of sims descending, ties by smaller index; NaN rows are
 * never returned. idx / val [k] caller-owned; returns the number of
 * finite rows found (min(k, that)). */
HSCL_EXPORT int hscl_topk(const float *sims, int n, int k, int *idx,
                          float *val);

/* Per-pixel class labels on a [width, height] grid: cls [width *
 * height] row-major (y outer, x inner), -1 = unlabeled / nodata. */
typedef struct hscl_labels {
    int width, height;
    int nclass; /* max class seen + 1 (0 when everything is -1) */
    int *cls;
} hscl_labels_t;

HSCL_EXPORT void hscl_labels_free(hscl_labels_t *l);

/* Single-band label raster through GDAL (GeoTIFF, ENVI, any driver
 * GDAL opens): band 1 as float32; NaN, negative and absurd (>= 2^31)
 * values become -1. width / height: 0 = take the raster's, otherwise
 * they must match it. */
HSCL_EXPORT int hscl_labels_raster(const char *path, int width, int height,
                                   hscl_labels_t **out, char *err,
                                   size_t errlen);

/* Polygon labels: every feature of the OGR-openable vector file
 * rasterised onto the [width, height] grid with the north-up
 * geotransform gt [6] (even-odd ray cast at the pixel centres, holes
 * included, later features overwrite). field: attribute name holding
 * the integer class (a null value skips the feature), or NULL / ""
 * for the constant class_arg (>= 0). Point / line features ignored. */
HSCL_EXPORT int hscl_labels_polygons(const char *path, int width, int height,
                                     const double gt[6], const char *field,
                                     int class_arg, hscl_labels_t **out,
                                     char *err, size_t errlen);

/* Per-tile majority class of a label raster over the tile windows
 * [x0, y0, tile] (ties: smallest class; tiles without any labelled
 * pixel: -1). */
HSCL_EXPORT int hscl_labels_to_tiles(const hscl_labels_t *lab, int ntiles,
                                     int tile, const int *tile_x0,
                                     const int *tile_y0, int *tile_cls,
                                     char *err, size_t errlen);

/* ------------------------------------------------------------------ */
/* Writers. */

/* float32 .npy (C-order, little endian). dims [ndim]. */
HSCL_EXPORT int hscl_write_npy(const char *path, const float *data, int ndim,
                               const int *dims, char *err, size_t errlen);

/* Read a float32 .npy back (C-order only; the dtype and the order
 * are checked). *data fresh heap ([dims] product), *dims malloc'd
 * ([*ndim]); the caller frees both. */
HSCL_EXPORT int hscl_read_npy(const char *path, float **data, int *ndim,
                              int **dims, char *err, size_t errlen);

/* Multi-band float32 GeoTIFF (one band per last array dimension).
 * geo: georeferencing (NULL: band-index space, no projection);
 * band_wl: optional [bands] centre wavelengths written as the
 * band metadata; source: provenance string (NULL: none). nodata is
 * written as the GeoTIFF nodata value (NaN allowed). */
HSCL_EXPORT int hscl_write_geotiff(const char *path, const float *data,
                                   int width, int height, int bands,
                                   float nodata, const hscl_geo_t *geo,
                                   const char *source, const float *band_wl,
                                   char *err, size_t errlen);

/* The features index JSON: tile windows, georeferencing, product
 * shapes and provenance (what the CLI writes next to the .npy
 * products). */
HSCL_EXPORT int hscl_write_json(const char *path, const hscl_features *f,
                                char *err, size_t errlen);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HSCL_HSCL_H */