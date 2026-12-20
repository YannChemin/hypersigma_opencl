/****************************************************************************
 *
 * MODULE:       hscl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 unit-test binary for src/spectral.c.
 *               Default: built-in checks against hand-computed values
 *               (exit 0 on success, otherwise 1 with the failed check
 *               on stderr).
 *               Emit modes for the numpy cross-check driver
 *               (tests/test_spectral.py):
 *                 --emit-window WLFILE FIRST LAST NOUT
 *                     print the selected native band indices (one per
 *                     line) of hscl_spec_window_matrix()
 *                 --emit-hyperion START NOUT
 *                     print the Hyperion grid centres (nm)
 *                 --emit-resample SRCWL SRCFWHM TGTWL TGTFWHM
 *                     print W row-major as floats ("-" = NULL array)
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hscl.h"
#include "spectral.h"

static int failures;

static void check(int ok, const char *what)
{
    if (!ok) {
        failures++;
        fprintf(stderr, "FAIL: %s (last error: %s)\n", what, hscl_errmsg());
    }
}

static double *read_wl(const char *path, int *n)
{
    FILE *f = fopen(path, "r");

    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    int cap = 64, k = 0;
    double *a = malloc((size_t)cap * sizeof(double));

    char line[64];

    while (fgets(line, sizeof(line), f)) {
        if (k == cap) {
            cap *= 2;
            a = realloc(a, (size_t)cap * sizeof(double));
        }
        a[k++] = strtod(line, NULL);
    }
    fclose(f);
    *n = k;
    return a;
}

static int emit_window(int argc, char **argv)
{
    if (argc != 6) {
        fprintf(stderr, "usage: --emit-window WLFILE FIRST LAST NOUT\n");
        return 2;
    }
    int n = 0;
    double *wl = read_wl(argv[2], &n);
    float *fwl = malloc((size_t)n * sizeof(float));
    int nout = atoi(argv[5]);

    for (int i = 0; i < n; i++)
        fwl[i] = (float)wl[i];
    float *W = malloc((size_t)nout * n * sizeof(float));
    int rc =
        hscl_spec_window_matrix(fwl, n, atof(argv[3]), atof(argv[4]), nout, W);

    printf("code %d\n", rc);
    if (rc == HSCL_OK) {
        for (int i = 0; i < nout; i++) {
            for (int j = 0; j < n; j++) {
                if (W[(size_t)i * n + j] != 0.0f) {
                    printf("%d\n", j);
                    break;
                }
            }
        }
    }
    else {
        printf("%s\n", hscl_errmsg());
    }
    free(wl);
    free(fwl);
    free(W);
    return 0;
}

static int emit_hyperion(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: --emit-hyperion START NOUT\n");
        return 2;
    }
    int nout = atoi(argv[3]);
    float *c = malloc((size_t)nout * sizeof(float));
    int rc = hscl_spec_hyperion_grid(atof(argv[2]), nout, c);

    printf("code %d\n", rc);
    if (rc == HSCL_OK) {
        for (int i = 0; i < nout; i++)
            printf("%.6f\n", c[i]);
    }
    else {
        printf("%s\n", hscl_errmsg());
    }
    free(c);
    return 0;
}

static int emit_resample(int argc, char **argv)
{
    if (argc != 6) {
        fprintf(stderr, "usage: --emit-resample SRCWL SRCFWHM TGTWL TGTFWHM\n");
        return 2;
    }
    int nsrc = 0, ntgt = 0;
    double *swl = read_wl(argv[2], &nsrc);
    double *twl = read_wl(argv[4], &ntgt);
    float *sfwl = NULL, *tfwl = NULL;

    if (strcmp(argv[3], "-") != 0) {
        int n = 0;
        double *v = read_wl(argv[3], &n);

        if (n != nsrc) {
            fprintf(stderr, "src fwhm count %d != %d\n", n, nsrc);
            return 2;
        }
        sfwl = malloc((size_t)n * sizeof(float));
        for (int i = 0; i < n; i++)
            sfwl[i] = (float)v[i];
        free(v);
    }
    if (strcmp(argv[5], "-") != 0) {
        int n = 0;
        double *v = read_wl(argv[5], &n);

        if (n != ntgt) {
            fprintf(stderr, "tgt fwhm count %d != %d\n", n, ntgt);
            return 2;
        }
        tfwl = malloc((size_t)n * sizeof(float));
        for (int i = 0; i < n; i++)
            tfwl[i] = (float)v[i];
        free(v);
    }
    float *fwl = malloc((size_t)(nsrc + ntgt) * sizeof(float));
    float *swlf = fwl, *twlf = fwl + nsrc;

    for (int i = 0; i < nsrc; i++)
        swlf[i] = (float)swl[i];
    for (int i = 0; i < ntgt; i++)
        twlf[i] = (float)twl[i];

    float *W = malloc((size_t)ntgt * nsrc * sizeof(float));
    int rc = hscl_spec_resample(swlf, sfwl, nsrc, twlf, tfwl, ntgt, W);

    printf("code %d\n", rc);
    if (rc == HSCL_OK) {
        for (size_t i = 0; i < (size_t)ntgt * nsrc; i++)
            printf("%.9g\n", W[i]);
    }
    else {
        printf("%s\n", hscl_errmsg());
    }
    free(swl);
    free(twl);
    free(sfwl);
    free(tfwl);
    free(fwl);
    free(W);
    return 0;
}

/****************************************************************************
 * Built-in checks
 ****************************************************************************/

/* Hand-computed 2x3 delta-source case: target sigma from 10 nm FWHM,
 * W[i][j] = exp(-(src_j - tgt_i)^2 / (2 sigma^2)), rows normalised. */
static void test_delta_fallback(void)
{
    const float swl[3] = {100.0f, 102.0f, 104.0f};
    const float twl[2] = {101.0f, 103.0f};
    float W[6];
    const double sig = 10.0 / 2.3548200450309493;

    check(hscl_spec_resample(swl, NULL, 3, twl, NULL, 2, W) == HSCL_OK,
          "delta resample");
    for (int i = 0; i < 2; i++) {
        double w[3], sum = 0.0;

        for (int j = 0; j < 3; j++) {
            double d = swl[j] - twl[i];

            w[j] = exp(-(d * d) / (2.0 * sig * sig));
            sum += w[j];
        }
        for (int j = 0; j < 3; j++) {
            double expect = w[j] / sum;

            check(fabs(W[i * 3 + j] - expect) < 1e-6, "delta weight");
        }
    }
    /* Row sums are 1. */
    for (int i = 0; i < 2; i++) {
        double s = 0.0;

        for (int j = 0; j < 3; j++)
            s += W[i * 3 + j];
        check(fabs(s - 1.0) < 1e-6, "delta row sum");
    }
}

static void test_gaussian_and_coverage(void)
{
    /* 40 source bands, 400..595 nm step 5, fwhm 4; targets 410..590
     * step 20. */
    const int ns = 40, nt = 10;
    float swl[40], sfw[40], twl[10];
    float W[400]; /* nt * ns */

    for (int i = 0; i < ns; i++) {
        swl[i] = 400.0f + 5.0f * i;
        sfw[i] = 4.0f;
    }
    for (int i = 0; i < nt; i++)
        twl[i] = 410.0f + 20.0f * i;
    check(hscl_spec_resample(swl, sfw, ns, twl, NULL, nt, W) == HSCL_OK,
          "gaussian resample");
    for (int i = 0; i < nt; i++) {
        double s = 0.0;

        for (int j = 0; j < ns; j++) {
            check(W[i * ns + j] >= 0.0f, "gaussian weight >= 0");
            s += W[i * ns + j];
        }
        check(fabs(s - 1.0) < 1e-5, "gaussian row sum");
    }
    /* Target outside the coverage fails loudly. */
    float bad[1] = {600.0f};

    check(hscl_spec_resample(swl, sfw, ns, bad, NULL, 1, W) == HSCL_E_RANGE,
          "coverage failure (above)");
    check(strstr(hscl_errmsg(), "outside") != NULL, "coverage message");
    bad[0] = 390.0f;
    check(hscl_spec_resample(swl, sfw, ns, bad, NULL, 1, W) == HSCL_E_RANGE,
          "coverage failure (below)");
    /* In coverage but no overlap: two far-apart sources, target in
     * the middle underflows every Gaussian. */
    const float swl2[2] = {400.0f, 2400.0f};
    const float twl2[1] = {1400.0f};

    check(hscl_spec_resample(swl2, NULL, 2, twl2, NULL, 1, W) == HSCL_E_RANGE,
          "no-overlap failure");
    check(strstr(hscl_errmsg(), "no source band") != NULL,
          "no-overlap message");
    /* Unsorted source wavelengths rejected. */
    const float swl3[2] = {500.0f, 400.0f};

    check(hscl_spec_resample(swl3, NULL, 2, twl, NULL, 1, W) == HSCL_E_RANGE,
          "unsorted source rejected");
}

static void test_flat_preservation(void)
{
    /* Constant spectrum in -> constant out (rows normalised to 1). */
    const int ns = 8, nx = 3, ny = 2;
    float swl[8], W[64], in[2 * 3 * 8], out[2 * 3 * 8]; /* W: ns * ns */

    for (int i = 0; i < ns; i++)
        swl[i] = 400.0f + 10.0f * i;
    check(hscl_spec_resample(swl, NULL, ns, swl, NULL, ns, W) == HSCL_OK,
          "identity-grid resample");
    for (int i = 0; i < 2 * 3 * 8; i++)
        in[i] = 0.37f;
    check(hscl_spec_apply(W, ns, ns, in, nx, ny, out) == HSCL_OK,
          "apply identity");
    for (int i = 0; i < 2 * 3 * 8; i++)
        check(fabs(out[i] - 0.37f) < 1e-6f, "flat preserved");
}

static void test_window_matrix(void)
{
    /* wl = 100..500 step 100; window [150, 450] selects indices 1..3;
     * 3 outputs -> step (3-1)/2 = 1 -> indices 1, 2, 3 exactly. */
    const float wl[5] = {100.0f, 200.0f, 300.0f, 400.0f, 500.0f};
    float W[64]; /* big enough for the 10x6 failure case below */

    check(hscl_spec_window_matrix(wl, 5, 150.0, 450.0, 3, W) == HSCL_OK,
          "window small");
    for (int i = 0; i < 3; i++) {
        check(W[i * 5 + (i + 1)] == 1.0f, "window one-hot");
        int ones = 0;

        for (int j = 0; j < 5; j++)
            ones += (W[i * 5 + j] != 0.0f);
        check(ones == 1, "window exactly one band");
    }
    /* Endpoints: first output = sel0, last = sel_last. */
    const float wl2[6] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};

    check(hscl_spec_window_matrix(wl2, 6, -10.0, 10.0, 4, W) == HSCL_OK,
          "window full");
    check(W[0 * 6 + 0] == 1.0f && W[3 * 6 + 5] == 1.0f, "window endpoints");
    /* rint(0 + i*5/3): i=1 -> rint(1.667) = 2, i=2 -> rint(3.333) = 3 */
    check(W[1 * 6 + 2] == 1.0f && W[2 * 6 + 3] == 1.0f, "window rounding");
    /* Too narrow: 5 selected bands cannot give 10 distinct indices. */
    check(hscl_spec_window_matrix(wl2, 6, 0.5, 4.5, 10, W) == HSCL_E_RANGE,
          "window too narrow");
    check(strstr(hscl_errmsg(), "too narrow") != NULL, "narrow message");
    /* Empty window fails loudly. */
    check(hscl_spec_window_matrix(wl2, 6, 90.0, 99.0, 10, W) == HSCL_E_RANGE,
          "window empty");
    /* Inclusive bounds (the golden rule): wl2 value 2.0 is inside
     * [2.0, 4.0]. */
    check(hscl_spec_window_matrix(wl2, 6, 2.0, 4.0, 3, W) == HSCL_OK,
          "window inclusive");
    check(W[0 * 6 + 2] == 1.0f && W[2 * 6 + 4] == 1.0f,
          "window inclusive bounds");
}

static void test_hyperion_grid(void)
{
    float c[100];

    /* Verified anchors of the embedded table: first usable band >= 400
     * is B8 (426.82); B1-B7 are uncalibrated and skipped. */
    check(hscl_spec_hyperion_grid(400.0, 100, c) == HSCL_OK,
          "hyperion grid 400");
    check(fabs(c[0] - 426.82f) < 0.01f, "hyperion B8 anchor");
    check(fabs(c[49] - 925.41f) < 0.01f, "hyperion B57 anchor");
    check(fabs(c[50] - 912.45f) < 0.01f, "hyperion B77 anchor (overlap)");
    check(fabs(c[99] - 1406.84f) < 0.01f, "hyperion B126 anchor");
    for (int i = 1; i < 100; i++) {
        double d = c[i] - c[i - 1];

        if (i == 50) {
            /* The B57 -> B77 step crosses the VNIR/SWIR overlap gap
             * backwards (925.41 -> 912.45): the calibrated grid is
             * intentionally non-monotonic there. */
            check(d < -12.0 && d > -14.0, "hyperion overlap step");
        }
        else {
            check(d > 8.0 && d < 12.0, "hyperion spacing");
        }
    }
    /* Five calibrated bands remain above 2350 (B220..B224): loud
     * failure for a 100-band grid. */
    check(hscl_spec_hyperion_grid(2350.0, 100, c) == HSCL_E_RANGE,
          "hyperion tail failure");
    check(strstr(hscl_errmsg(), "only 5") != NULL, "hyperion tail message");
    /* Nothing calibrated above 2400 (B224 = 2395.5). */
    check(hscl_spec_hyperion_grid(2400.0, 100, c) == HSCL_E_RANGE,
          "hyperion head failure");
    check(strstr(hscl_errmsg(), "no calibrated") != NULL,
          "hyperion head message");
}

static void test_apply_nan(void)
{
    /* Identity-ish W = [[1, 0], [0, 1]] on a 1x1x2 block. */
    const float W[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    float in[2], out[2];

    /* NaN in band 0 poisons row 0 (it contributes) but not row 1
     * (zero weight: skipped, so the NaN never reaches the sum). */
    in[0] = (float)NAN;
    in[1] = 2.0f;
    check(hscl_spec_apply(W, 2, 2, in, 1, 1, out) == HSCL_OK, "apply nan ok");
    check(isnan(out[0]), "contributing NaN propagates");
    check(out[1] == 2.0f, "zero-weight NaN does not poison");

    /* A NaN in a band that DOES contribute poisons the row; a row
     * that does not use it is unaffected. */
    const float W2[4] = {0.5f, 0.5f, 0.0f, 1.0f};

    in[0] = (float)NAN;
    in[1] = 2.0f;
    check(hscl_spec_apply(W2, 2, 2, in, 1, 1, out) == HSCL_OK, "apply nan2");
    check(isnan(out[0]), "mixed NaN propagates");
    check(out[1] == 2.0f, "row skipping the NaN band unaffected");
}

int main(int argc, char **argv)
{
    if (argc >= 2) {
        if (strcmp(argv[1], "--emit-window") == 0)
            return emit_window(argc, argv);
        if (strcmp(argv[1], "--emit-hyperion") == 0)
            return emit_hyperion(argc, argv);
        if (strcmp(argv[1], "--emit-resample") == 0)
            return emit_resample(argc, argv);
        fprintf(stderr, "unknown mode %s\n", argv[1]);
        return 2;
    }

    test_delta_fallback();
    test_gaussian_and_coverage();
    test_flat_preservation();
    test_window_matrix();
    test_hyperion_grid();
    test_apply_nan();

    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("test_spectral: all checks passed\n");
    return 0;
}