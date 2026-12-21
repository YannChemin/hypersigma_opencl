/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 spectral band grids and Gaussian spectral response
 *               resampling (see spectral.h). Pure host math: no IO, no
 *               OpenCL, no GRASS.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "spectral.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"
#include "hscl.h"
#include "hyperion_bands.h"

/* Nominal target FWHM (nm) when the target grid carries none: the EO-1
 * user guide / Earth Engine catalogue value for Hyperion, and the
 * documented default for the WDC HYDICE table (no FWHM column). */
#define HSCL_TGT_FWHM_NM 10.0

/* 2*sqrt(2*ln 2): FWHM -> Gaussian sigma. */
#define HSCL_FWHM2SIGMA 2.3548200450309493

static double hscl_fwhm_to_sigma(double fwhm_nm)
{
    return fwhm_nm / HSCL_FWHM2SIGMA;
}

/* Source wavelengths must increase; the band tables and cube metadata
 * always do, and every algorithm below assumes it. */
static int hscl_check_increasing(const float *wl, int n, const char *what)
{
    for (int i = 1; i < n; i++) {
        if (wl[i] < wl[i - 1]) {
            hscl_set_error(HSCL_E_RANGE,
                           "%s: wavelengths must increase (band %d: %.3f < "
                           "%.3f nm)",
                           what, i, wl[i], wl[i - 1]);
            return HSCL_E_RANGE;
        }
    }
    return HSCL_OK;
}

int hscl_spec_resample(const float *src_wl, const float *src_fwhm, int n_src,
                       const float *tgt_wl, const float *tgt_fwhm, int n_tgt,
                       float *W)
{
    if (!src_wl || !tgt_wl || !W || n_src <= 0 || n_tgt <= 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_spec_resample: invalid arguments");
        return HSCL_E_RANGE;
    }
    if (hscl_check_increasing(src_wl, n_src, "hscl_spec_resample") != HSCL_OK)
        return hscl_errcode();

    /* The cube must cover the requested range: every target centre
     * inside [src_wl[0], src_wl[n_src-1]]. Fail loudly otherwise
     * (TODO.md P3); e.g. the WDC grid reaches 2473.16 nm while the expeSiteAlpha
     * cube stops at 2449.67 nm. */
    for (int i = 0; i < n_tgt; i++) {
        if (tgt_wl[i] < src_wl[0] || tgt_wl[i] > src_wl[n_src - 1]) {
            hscl_set_error(HSCL_E_RANGE,
                           "target band %d (%.2f nm) is outside the source "
                           "coverage (%.2f..%.2f nm)",
                           i, tgt_wl[i], src_wl[0], src_wl[n_src - 1]);
            return HSCL_E_RANGE;
        }
    }

    /* Row accumulators in double: the raw overlap weights can be far
     * below the float32 range (distant target/source pairs underflow
     * at ~1e-38), so they are only stored once each row is divided by
     * its sum. */
    double *tmp = malloc((size_t)n_src * sizeof(double));

    if (!tmp) {
        hscl_set_error(HSCL_E_MEM, "out of memory (resample row)");
        return HSCL_E_MEM;
    }
    for (int i = 0; i < n_tgt; i++) {
        float *row = W + (size_t)i * n_src;
        const double st = hscl_fwhm_to_sigma(tgt_fwhm ? (double)tgt_fwhm[i]
                                                      : HSCL_TGT_FWHM_NM);
        double sum = 0.0;

        for (int j = 0; j < n_src; j++) {
            const double d = (double)src_wl[j] - (double)tgt_wl[i];
            double w;

            if (!src_fwhm) {
                /* Delta sources: the target response sampled at the
                 * source centres, normalised below. */
                w = exp(-(d * d) / (2.0 * st * st));
            }
            else {
                /* Overlap integral of two Gaussians; the normalisation
                 * constants cancel once each row is normalised. */
                const double ss = hscl_fwhm_to_sigma((double)src_fwhm[j]);
                const double v = ss * ss + st * st;

                w = (ss * st / sqrt(v)) * exp(-(d * d) / (2.0 * v));
            }
            tmp[j] = w;
            sum += w;
        }
        if (!isfinite(sum) || sum <= 0.0) {
            hscl_set_error(HSCL_E_RANGE,
                           "target band %d (%.2f nm): no source band "
                           "overlaps it",
                           i, tgt_wl[i]);
            free(tmp);
            return HSCL_E_RANGE;
        }
        for (int j = 0; j < n_src; j++)
            row[j] = (float)(tmp[j] / sum);
    }
    free(tmp);
    return HSCL_OK;
}

int hscl_spec_window_matrix(const float *src_wl, int n_src, double first_nm,
                            double last_nm, int n_out, float *W)
{
    if (!src_wl || !W || n_src <= 0 || n_out <= 0) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_spec_window_matrix: invalid arguments");
        return HSCL_E_RANGE;
    }
    if (hscl_check_increasing(src_wl, n_src, "hscl_spec_window_matrix") !=
        HSCL_OK)
        return hscl_errcode();

    /* Native bands with centre in [first_nm, last_nm], inclusive (the
     * P0.5/golden rule). Wavelengths increase, so the selection is the
     * contiguous index range [sel0, sel_last]. */
    int sel0 = -1, sel_last = -1;

    for (int i = 0; i < n_src; i++) {
        if (src_wl[i] >= first_nm && src_wl[i] <= last_nm) {
            if (sel0 < 0)
                sel0 = i;
            sel_last = i;
        }
    }
    if (sel0 < 0 || sel_last - sel0 + 1 < 2) {
        hscl_set_error(HSCL_E_RANGE,
                       "band window [%.1f, %.1f] nm selects %d band(s); at "
                       "least 2 are needed to resample to %d",
                       first_nm, last_nm, sel0 < 0 ? 0 : sel_last - sel0 + 1,
                       n_out);
        return HSCL_E_RANGE;
    }

    memset(W, 0, (size_t)n_out * (size_t)n_src * sizeof(float));

    /* Evenly spaced indices over the selection, rounded half-to-even
     * exactly like numpy: step = (stop-start)/(n_out-1) computed once,
     * y[i] = start + i*step, y[n_out-1] = stop. */
    const double step =
        n_out > 1 ? (double)(sel_last - sel0) / (double)(n_out - 1) : 0.0;
    int prev = -1, n_distinct = 0;

    for (int i = 0; i < n_out; i++) {
        double pos;
        int idx;

        if (n_out == 1)
            pos = (double)sel0;
        else if (i == n_out - 1)
            pos = (double)sel_last;
        else
            pos = (double)sel0 + (double)i * step;
        idx = (int)rint(pos);

        if (idx == prev) {
            /* Two outputs would select the same native band: the
             * window is too narrow for this many distinct bands
             * (the golden capture asserts exactly n_out here too). */
            hscl_set_error(HSCL_E_RANGE,
                           "band window [%.1f, %.1f] nm is too narrow: only "
                           "%d distinct bands can be selected for %d",
                           first_nm, last_nm, n_distinct, n_out);
            return HSCL_E_RANGE;
        }
        prev = idx;
        n_distinct++;
        W[(size_t)i * n_src + idx] = 1.0f;
    }
    return HSCL_OK;
}

int hscl_spec_hyperion_grid(double start_nm, int n_out, float *centres_nm)
{
    if (!centres_nm || n_out <= 0) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_spec_hyperion_grid: invalid arguments");
        return HSCL_E_RANGE;
    }

    /* First *usable* (calibrated) band with centre >= start_nm;
     * uncalibrated bands 1-7, 58-76 and 225-242 are skipped (they are
     * zeroed in the L1 product; 58-76 is the VNIR/SWIR overlap). */
    int i = 0;

    while (i < HSCL_HYPERION_NBANDS &&
           !(hscl_hyperion_calibrated[i] &&
             hscl_hyperion_wavelength_nm[i] >= (float)start_nm))
        i++;
    if (i >= HSCL_HYPERION_NBANDS) {
        hscl_set_error(HSCL_E_RANGE,
                       "no calibrated Hyperion band at or above %.1f nm",
                       start_nm);
        return HSCL_E_RANGE;
    }

    int n = 0;

    for (; i < HSCL_HYPERION_NBANDS && n < n_out; i++) {
        if (hscl_hyperion_calibrated[i])
            centres_nm[n++] = hscl_hyperion_wavelength_nm[i];
    }
    if (n < n_out) {
        hscl_set_error(HSCL_E_RANGE,
                       "only %d calibrated Hyperion bands remain at or above "
                       "%.1f nm; %d requested",
                       n, start_nm, n_out);
        return HSCL_E_RANGE;
    }
    return HSCL_OK;
}

int hscl_spec_apply(const float *W, int n_src, int n_tgt, const float *in,
                    int nx, int ny, float *out)
{
    if (!W || !in || !out || nx <= 0 || ny <= 0 || n_src <= 0 || n_tgt <= 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_spec_apply: invalid arguments");
        return HSCL_E_RANGE;
    }

    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
            const float *ip = in + ((size_t)y * nx + x) * n_src;
            float *op = out + ((size_t)y * nx + x) * n_tgt;

            for (int i = 0; i < n_tgt; i++) {
                const float *w = W + (size_t)i * n_src;
                float sum = 0.0f;

                /* Skip zero weights so a NaN in an unused source band
                 * does not poison the output; a NaN in a contributing
                 * band propagates (NaN = NULL semantics). */
                for (int j = 0; j < n_src; j++) {
                    if (w[j] != 0.0f)
                        sum += w[j] * ip[j];
                }
                op[i] = sum;
            }
        }
    }
    return HSCL_OK;
}