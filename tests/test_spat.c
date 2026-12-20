/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P4 unit-test binary: runs the spatial encoder
 *               (src/spat.c) on a raw float32 NCHW input and dumps
 *               every stage for the numpy cross-check driver
 *               (tests/test_spat.py) against the P0.4 golden dumps:
 *
 *                 --run CKPT B INPUT OUTPREFIX [--profile P]
 *                     [--precision fp32|fp16]
 *
 *               INPUT is [B, 100, 64, 64] float32 NCHW; the stages
 *               written next to OUTPREFIX are OUTPREFIX.patch.bin,
 *               OUTPREFIX.block00.bin ... block11.bin and
 *               OUTPREFIX.tokens.bin, each [B * 64, 768] float32.
 *               Prints "code 0" + "dims B 64 768" + "stages 14" on
 *               success, "code <n>" + message on failure.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"
#include "ocl.h"
#include "pth.h"
#include "spat.h"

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

int main(int argc, char **argv)
{
    const char *ckpt = NULL, *input_path = NULL, *prefix = NULL;
    const char *profile = NULL, *precision = NULL;
    struct hscl_ocl ocl;
    struct pth_file *pf = NULL;
    struct hscl_spat *spat = NULL;
    float *input = NULL, *tokens = NULL, *patch = NULL;
    float *blocks[HSCL_SPAT_DEPTH];
    char path[1024];
    int B = 0, i, rc = 1;
    size_t in_n, xdim;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--run") == 0 && i + 5 <= argc) {
            ckpt = argv[++i];
            B = atoi(argv[++i]);
            input_path = argv[++i];
            prefix = argv[++i];
        }
        else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc)
            profile = argv[++i];
        else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc)
            precision = argv[++i];
        else {
            fprintf(stderr,
                    "usage: test_spat --run CKPT B INPUT OUTPREFIX\n"
                    "                 [--profile auto|cpu|igpu|dgpu|egpu]\n"
                    "                 [--precision fp32|fp16]\n");
            return 2;
        }
    }
    if (!ckpt || !input_path || !prefix || B < 1) {
        fprintf(stderr, "test_spat: --run CKPT B INPUT OUTPREFIX needed\n");
        return 2;
    }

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

    rc = pth_open(&pf, ckpt);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    rc = hscl_spat_load(&spat, pf, &ocl);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }

    in_n = (size_t)B * HSCL_SPAT_IN_CHANS * HSCL_SPAT_IMG * HSCL_SPAT_IMG;
    input = malloc(in_n * sizeof(float));
    xdim = (size_t)B * HSCL_SPAT_NTOKENS * HSCL_SPAT_DIM;
    tokens = calloc(xdim, sizeof(float));
    patch = calloc(xdim, sizeof(float));
    for (i = 0; i < HSCL_SPAT_DEPTH; i++)
        blocks[i] = calloc(xdim, sizeof(float));
    if (!input || !tokens || !patch) {
        hscl_set_error(HSCL_E_MEM, "test_spat: out of memory");
        printf("code %d\n", HSCL_E_MEM);
        fprintf(stderr, "%s\n", hscl_errmsg());
        rc = HSCL_E_MEM;
        goto done;
    }
    {
        FILE *f = fopen(input_path, "rb");

        if (!f) {
            printf("code %d\n", HSCL_E_IO);
            fprintf(stderr, "cannot open %s\n", input_path);
            rc = HSCL_E_IO;
            goto done;
        }
        if (fread(input, sizeof(float), in_n, f) != in_n) {
            printf("code %d\n", HSCL_E_FORMAT);
            fprintf(stderr, "%s: expected %zu float32 values\n", input_path,
                    in_n);
            rc = HSCL_E_FORMAT;
            fclose(f);
            goto done;
        }
        fclose(f);
    }

    rc = hscl_spat_run(spat, B, input, tokens, patch, blocks);
    if (rc != HSCL_OK) {
        printf("code %d\n", rc);
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }

    snprintf(path, sizeof(path), "%s.patch.bin", prefix);
    rc = write_file(path, patch, xdim);
    for (i = 0; i < HSCL_SPAT_DEPTH && rc == 0; i++) {
        snprintf(path, sizeof(path), "%s.block%02d.bin", prefix, i);
        rc = write_file(path, blocks[i], xdim);
    }
    if (rc == 0) {
        snprintf(path, sizeof(path), "%s.tokens.bin", prefix);
        rc = write_file(path, tokens, xdim);
    }
    if (rc != 0) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\ndims %d %d %d\nstages %d\n", B, HSCL_SPAT_NTOKENS,
           HSCL_SPAT_DIM, HSCL_SPAT_DEPTH + 2);
    rc = 0;

done:
    for (i = 0; i < HSCL_SPAT_DEPTH; i++)
        free(blocks[i]);
    free(input);
    free(tokens);
    free(patch);
    hscl_spat_free(spat);
    pth_close(pf);
    hscl_ocl_free(&ocl);
    return rc == 0 ? 0 : 1;
}