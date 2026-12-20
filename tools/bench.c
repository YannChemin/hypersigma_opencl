/****************************************************************************
 *
 * MODULE:       hscl-bench
 * AUTHOR(S):    Yann Chemin
 * PURPOSE:      P10 performance harness: time the feature pipeline
 *               (both frozen encoders over the tiles of a synthetic
 *               cube) for one configuration, and print one TSV line:
 *               profile, platform, device, precision, batch, size,
 *               ntiles, iters, median and best wall time, tiles/s.
 *               A thin layer over the public API only (like the CLI);
 *               --kernel-profile turns on HSCL_PROFILE_KERNELS and the
 *               per-kernel report comes out on stderr through the log
 *               callback at context destroy.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#define _POSIX_C_SOURCE 200809L /* clock_gettime, setenv. */

#include <hscl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Deterministic fill: no rand() state, no libm. */
static float bench_value(unsigned *s)
{
    *s = *s * 1103515245u + 12345u;
    return (float)((*s >> 16) & 0xFFFF) / 65535.0f;
}

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;

    return x < y ? -1 : x > y;
}

static void prof_log(void *user, int level, const char *msg)
{
    (void)user;
    if (level <= 1)
        fprintf(stderr, "%s\n", msg);
}

/* --stages: timestamp every progress callback (stage boundaries of the
 * features pipeline: tiling, the encoder loop, the dense map, done). */
static double stage_t0;
static void stage_log(void *user, double fraction, const char *stage)
{
    (void)user;
    fprintf(stderr, "stage %6.1f%%  %7.3f s  %s\n", fraction,
            now_s() - stage_t0, stage ? stage : "");
}

int main(int argc, char **argv)
{
    const char *profile = "auto", *precision = "fp32";
    int batch = 0, width = 256, height = 256, iters = 5, warmup = 1;
    int kernel_profile = 0, stages = 0, i, rc = 1;
    char err[512];
    hscl_ctx_options_t co;
    hscl_ctx *ctx = NULL;
    hscl_model_options_t mo;
    hscl_model *spat = NULL, *spec = NULL;
    float *data = NULL;
    hscl_cube_t *cube = NULL;
    hscl_prep_options_t po;
    hscl_prepared *prep = NULL;
    hscl_features_options_t fo;
    double *times = NULL;
    double t0, t1, med, best, tiles = 0;
    unsigned seed = 12345;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc)
            profile = argv[++i];
        else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc)
            precision = argv[++i];
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc)
            batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
            if (sscanf(argv[++i], "%dx%d", &width, &height) != 2) {
                fprintf(stderr, "hscl-bench: bad --size (WxH)\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc)
            iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc)
            warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kernel-profile") == 0)
            kernel_profile = 1;
        else if (strcmp(argv[i], "--stages") == 0)
            stages = 1;
        else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: hscl-bench [--profile P] [--precision fp32|fp16]\n"
                   "                 [--batch N] [--size WxH] [--iters N]\n"
                   "                 [--warmup N] [--kernel-profile] "
                   "[--stages]\n");
            return 0;
        }
        else {
            fprintf(stderr, "hscl-bench: unknown option <%s>\n", argv[i]);
            return 2;
        }
    }
    if (width <= 0 || height <= 0 || iters < 1 || warmup < 0) {
        fprintf(stderr, "hscl-bench: bad parameters\n");
        return 2;
    }
    if (kernel_profile)
        setenv("HSCL_PROFILE_KERNELS", "1", 1);

    hscl_ctx_options_default(&co);
    co.profile = hscl_profile_parse(profile);
    if (co.profile < 0) {
        fprintf(stderr, "hscl-bench: %s\n", hscl_errmsg());
        return 2;
    }
    co.precision = hscl_precision_parse(precision);
    if (co.precision < 0) {
        fprintf(stderr, "hscl-bench: %s\n", hscl_errmsg());
        return 2;
    }
    co.metamonitor = 0; /* No progress slots from a benchmark. */
    co.log = kernel_profile ? prof_log : NULL;
    co.log_user = NULL;
    if (stages) {
        co.progress = stage_log;
        co.progress_user = NULL;
    }
    ctx = hscl_ctx_create(&co, err, sizeof err);
    if (!ctx) {
        fprintf(stderr, "hscl-bench: %s\n", err);
        return 1;
    }

    hscl_model_options_default(&mo);
    spat = hscl_model_load(ctx, HSCL_SPAT, NULL, &mo, err, sizeof err);
    if (!spat) {
        fprintf(stderr, "hscl-bench: spat: %s\n", err);
        goto done;
    }
    spec = hscl_model_load(ctx, HSCL_SPEC, NULL, &mo, err, sizeof err);
    if (!spec) {
        fprintf(stderr, "hscl-bench: spec: %s\n", err);
        goto done;
    }

    data = malloc((size_t)width * height * 100 * sizeof(*data));
    if (!data) {
        fprintf(stderr, "hscl-bench: out of memory\n");
        goto done;
    }
    for (size_t j = 0; j < (size_t)width * height * 100; j++)
        data[j] = bench_value(&seed);
    if (hscl_cube_from_array(data, 100, height, width, HSCL_LAYOUT_HWC, NULL,
                             NULL, &cube, err, sizeof err)) {
        fprintf(stderr, "hscl-bench: cube: %s\n", err);
        goto done;
    }
    hscl_prep_options_default(&po);
    po.scale = HSCL_SCALE_NONE;
    if (hscl_prepare(cube, &po, &prep, err, sizeof err)) {
        fprintf(stderr, "hscl-bench: prepare: %s\n", err);
        goto done;
    }
    hscl_cube_free(cube);
    cube = NULL;

    hscl_features_options_default(&fo);
    fo.batch = batch;
    times = malloc((size_t)iters * sizeof(*times));
    if (!times) {
        fprintf(stderr, "hscl-bench: out of memory\n");
        goto done;
    }

    for (i = 0; i < warmup; i++) {
        hscl_features *f;

        if (hscl_features_run(spat, spec, prep, &fo, &f, err, sizeof err)) {
            fprintf(stderr, "hscl-bench: warmup: %s\n", err);
            goto done;
        }
        tiles = hscl_features_int(f, "ntiles");
        hscl_features_free(f);
    }
    for (i = 0; i < iters; i++) {
        hscl_features *f;

        t0 = now_s();
        stage_t0 = t0;
        if (hscl_features_run(spat, spec, prep, &fo, &f, err, sizeof err)) {
            fprintf(stderr, "hscl-bench: run %d: %s\n", i, err);
            goto done;
        }
        t1 = now_s();
        tiles = hscl_features_int(f, "ntiles");
        hscl_features_free(f);
        if (tiles < 0) {
            fprintf(stderr, "hscl-bench: %s\n", hscl_errmsg());
            goto done;
        }
        times[i] = t1 - t0;
    }
    qsort(times, (size_t)iters, sizeof(*times), cmp_d);
    med = times[iters / 2];
    best = times[0];

    printf("%s\t%s\t%s\t%s\t%d\t%dx%d\t%d\t%d\t%.4f\t%.4f\t%.2f\t%.2f\n",
           profile, hscl_ctx_platform_name(ctx), hscl_ctx_device_name(ctx),
           precision, batch, width, height, (int)tiles, iters, med, best,
           tiles / med, tiles / best);
    rc = 0;

done:
    free(times);
    free(data);
    if (cube)
        hscl_cube_free(cube);
    if (prep)
        hscl_prepared_free(prep);
    if (spec)
        hscl_model_free(spec);
    if (spat)
        hscl_model_free(spat);
    if (ctx)
        hscl_ctx_destroy(ctx); /* Prints the kernel report when on. */
    return rc;
}