/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin@gmail.com>
 * PURPOSE:      P8 unit-test binary: runs the denoising graph
 *               (src/denoise.c) and the full-cube pipeline for the
 *               numpy cross-check driver (tests/test_denoise.py)
 *               against the P0.4 golden dumps:
 *
 *                 --run CKPT INPUT OUTPREFIX [--profile P]
 *                     [--precision fp32|fp16]
 *                     Single 64x64 tile: INPUT is [191, 64, 64]
 *                     float32 NCHW; writes OUTPREFIX.out.bin
 *                     [191 * 4096] and the stage dumps
 *                     OUTPREFIX.stage_img.bin [191 * 4096],
 *                     stage_sf.bin / stage_saf.bin [100 * 128],
 *                     stage_w.bin [191], stage_ss.bin [191 * 4096].
 *
 *                 --pipeline CKPT INPUT OUTPREFIX --dims W H C
 *                     [--tile T] [--overlap O] [--scale none|minmax]
 *                     [--to-native WLFILE] [--profile P]
 *                     [--precision fp32|fp16]
 *                     Full-cube pipeline: INPUT is a raw float32 HWC
 *                     cube [H, W, C] (NaN = nodata); writes
 *                     OUTPREFIX.out.bin [H * W * C_out] HWC. C must
 *                     be 191 (the graph's band count).
 *
 *               Prints "code 0" + "dims W H C" (+ "approximate 1"
 *               when the to-native resampling ran) on success,
 *               "code <n>" + message on failure.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "denoise.h"
#include "err.h"
#include "ocl.h"
#include "pth.h"
#include "reader.h"

static int write_file(const char *path, const float *data, size_t n)
{
    FILE *f = fopen(path, "wb");

    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    if (fwrite(data, sizeof(float), n, f) != n) {
        fprintf(stderr, "short write on %s\n", path);
        fclose(f);
        return 1;
    }
    fclose(f);
    return 0;
}

static int read_file(const char *path, float **out, size_t n)
{
    FILE *f = fopen(path, "rb");
    float *buf;

    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return HSCL_E_IO;
    }
    buf = malloc(n * sizeof(float));
    if (!buf) {
        fclose(f);
        return HSCL_E_MEM;
    }
    if (fread(buf, sizeof(float), n, f) != n) {
        fprintf(stderr, "%s: expected %zu float32 values\n", path, n);
        free(buf);
        fclose(f);
        return HSCL_E_FORMAT;
    }
    fclose(f);
    *out = buf;
    return HSCL_OK;
}

/* --run: one tile through the graph, every stage dumped. */
static int cmd_run(const char *ckpt, const char *input_path, const char *prefix,
                   const char *profile, const char *precision)
{
    const long NHW = (long)HSCL_DN_BANDS * HSCL_DN_IMG * HSCL_DN_IMG;
    const long NSF = (long)HSCL_DN_SPEC_N * HSCL_DN_SDIM;
    struct hscl_ocl ocl;
    struct pth_file *pf = NULL;
    struct hscl_denoise *d = NULL;
    float *input = NULL, *out = NULL, *img = NULL, *sf = NULL, *saf = NULL;
    float *w = NULL, *ss = NULL;
    char path[1024];
    int rc = 1;

    rc = hscl_ocl_init(&ocl, profile, precision);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        return 1;
    }
    {
        char desc[512];

        hscl_ocl_describe(&ocl, desc, sizeof(desc));
        printf("device: %s (profile %s: %s)\n", desc,
               hscl_ocl_arch_name(ocl.arch), ocl.arch_why);
    }

    out = malloc((size_t)NHW * sizeof(float));
    img = malloc((size_t)NHW * sizeof(float));
    sf = malloc((size_t)NSF * sizeof(float));
    saf = malloc((size_t)NSF * sizeof(float));
    w = malloc((size_t)HSCL_DN_BANDS * sizeof(float));
    ss = malloc((size_t)NHW * sizeof(float));
    if (!out || !img || !sf || !saf || !w || !ss) {
        hscl_set_error(HSCL_E_MEM, "test_denoise: out of memory");
        printf("code %d\n", HSCL_E_MEM);
        fprintf(stderr, "%s\n", hscl_errmsg());
        rc = HSCL_E_MEM;
        goto done;
    }
    rc = read_file(input_path, &input, (size_t)NHW);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        goto done;
    }
    rc = pth_open(&pf, ckpt);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    rc = hscl_denoise_load(&d, pf, &ocl);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    rc = hscl_denoise_run(d, input, out, img, sf, saf, w, ss);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }

    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    rc = write_file(path, out, (size_t)NHW);
    if (rc == 0) {
        snprintf(path, sizeof(path), "%s.stage_img.bin", prefix);
        rc = write_file(path, img, (size_t)NHW);
    }
    if (rc == 0) {
        snprintf(path, sizeof(path), "%s.stage_sf.bin", prefix);
        rc = write_file(path, sf, (size_t)NSF);
    }
    if (rc == 0) {
        snprintf(path, sizeof(path), "%s.stage_saf.bin", prefix);
        rc = write_file(path, saf, (size_t)NSF);
    }
    if (rc == 0) {
        snprintf(path, sizeof(path), "%s.stage_w.bin", prefix);
        rc = write_file(path, w, (size_t)HSCL_DN_BANDS);
    }
    if (rc == 0) {
        snprintf(path, sizeof(path), "%s.stage_ss.bin", prefix);
        rc = write_file(path, ss, (size_t)NHW);
    }
    if (rc != 0) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\ndims %d %d %d\nstages 6\n", HSCL_DN_BANDS, HSCL_DN_IMG,
           HSCL_DN_IMG);
    rc = 0;

done:
    free(input);
    free(out);
    free(img);
    free(sf);
    free(saf);
    free(w);
    free(ss);
    hscl_denoise_free(d);
    pth_close(pf);
    hscl_ocl_free(&ocl);
    return rc == 0 ? 0 : 1;
}

/* --pipeline: the full-cube pipeline on a raw HWC cube. */
static int cmd_pipeline(const char *ckpt, const char *input_path,
                        const char *prefix, int W, int H, int C, int tile,
                        int overlap, const char *scale_s, const char *wlfile,
                        const char *profile, const char *precision)
{
    hscl_dn_pipe_opts_t opts;
    struct hscl_ocl ocl;
    struct pth_file *pf = NULL;
    struct hscl_denoise *d = NULL;
    hscl_cube_t *cube = NULL, *oc = NULL;
    float *wl = NULL;
    char path[1024];
    int rc = 1;

    rc = hscl_ocl_init(&ocl, profile, precision);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        return 1;
    }
    {
        char desc[512];

        hscl_ocl_describe(&ocl, desc, sizeof(desc));
        printf("device: %s (profile %s: %s)\n", desc,
               hscl_ocl_arch_name(ocl.arch), ocl.arch_why);
    }

    hscl_dn_pipe_opts_default(&opts);
    opts.tile = tile;
    opts.overlap = overlap;
    if (scale_s) {
        if (strcmp(scale_s, "none") == 0)
            opts.scale = HSCL_SCALE_NONE;
        else if (strcmp(scale_s, "minmax") == 0)
            opts.scale = HSCL_SCALE_MINMAX;
        else {
            fprintf(stderr, "--scale must be none|minmax\n");
            return 2;
        }
    }
    if (wlfile) {
        /* One wavelength per line (or whitespace-separated). */
        FILE *f = fopen(wlfile, "r");
        int n = 0, cap = 16;

        if (!f) {
            fprintf(stderr, "cannot open %s\n", wlfile);
            return 2;
        }
        wl = malloc((size_t)cap * sizeof(float));
        if (!wl) {
            fclose(f);
            return 1;
        }
        while (fscanf(f, "%f", &wl[n]) == 1) {
            n++;
            if (n == cap) {
                float *nw = realloc(wl, (size_t)cap * 2 * sizeof(float));

                if (!nw) {
                    free(wl);
                    fclose(f);
                    return 1;
                }
                wl = nw;
                cap *= 2;
            }
        }
        fclose(f);
        if (n <= 0) {
            fprintf(stderr, "%s: no wavelengths\n", wlfile);
            free(wl);
            return 2;
        }
        opts.tgt_wl = wl;
        opts.n_tgt = n;
    }

    cube = calloc(1, sizeof(*cube));
    if (!cube) {
        rc = HSCL_E_MEM;
        printf("code %d\n", rc);
        goto done;
    }
    cube->width = W;
    cube->height = H;
    cube->bands = C;
    rc = read_file(input_path, &cube->data, (size_t)W * H * C);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        goto done;
    }

    rc = pth_open(&pf, ckpt);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    rc = hscl_denoise_load(&d, pf, &ocl);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    rc = hscl_denoise_cube(d, cube, &opts, NULL, &oc);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    rc = write_file(path, oc->data, (size_t)oc->width * oc->height * oc->bands);
    if (rc != 0) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\ndims %d %d %d\napproximate %d\n", oc->width, oc->height,
           oc->bands, opts.approximate);
    rc = 0;

done:
    free(wl);
    hscl_cube_free(cube);
    hscl_cube_free(oc);
    hscl_denoise_free(d);
    pth_close(pf);
    hscl_ocl_free(&ocl);
    return rc == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    const char *ckpt = NULL, *input_path = NULL, *prefix = NULL;
    const char *profile = NULL, *precision = NULL, *scale_s = NULL;
    const char *wlfile = NULL;
    int mode_run = 0, W = 0, H = 0, C = 0, tile = 0, overlap = 0, i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--run") == 0 && i + 3 <= argc) {
            mode_run = 1;
            ckpt = argv[++i];
            input_path = argv[++i];
            prefix = argv[++i];
        }
        else if (strcmp(argv[i], "--pipeline") == 0 && i + 3 <= argc) {
            mode_run = 0;
            ckpt = argv[++i];
            input_path = argv[++i];
            prefix = argv[++i];
        }
        else if (strcmp(argv[i], "--dims") == 0 && i + 3 <= argc) {
            W = atoi(argv[++i]);
            H = atoi(argv[++i]);
            C = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--tile") == 0 && i + 1 < argc)
            tile = atoi(argv[++i]);
        else if (strcmp(argv[i], "--overlap") == 0 && i + 1 < argc)
            overlap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--scale") == 0 && i + 1 < argc)
            scale_s = argv[++i];
        else if (strcmp(argv[i], "--to-native") == 0 && i + 1 < argc)
            wlfile = argv[++i];
        else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc)
            profile = argv[++i];
        else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc)
            precision = argv[++i];
        else {
            fprintf(
                stderr,
                "usage: test_denoise --run CKPT INPUT OUTPREFIX\n"
                "       test_denoise --pipeline CKPT INPUT OUTPREFIX\n"
                "                      --dims W H C [--tile T]\n"
                "                      [--overlap O] [--scale none|minmax]\n"
                "                      [--to-native WLFILE]\n"
                "                 [--profile auto|cpu|igpu|dgpu|egpu]\n"
                "                 [--precision fp32|fp16]\n");
            return 2;
        }
    }
    if (mode_run) {
        if (!ckpt || !input_path || !prefix) {
            fprintf(stderr,
                    "test_denoise: --run CKPT INPUT OUTPREFIX needed\n");
            return 2;
        }
        return cmd_run(ckpt, input_path, prefix, profile, precision);
    }
    if (!ckpt || !input_path || !prefix || W <= 0 || H <= 0 || C <= 0) {
        fprintf(stderr,
                "test_denoise: --pipeline CKPT INPUT OUTPREFIX --dims W H C "
                "needed\n");
        return 2;
    }
    return cmd_pipeline(ckpt, input_path, prefix, W, H, C, tile, overlap,
                        scale_s, wlfile, profile, precision);
}