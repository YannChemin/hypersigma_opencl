/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 spectral band grids and Gaussian response-function
 *               resampling. Pure host math, no IO, no OpenCL.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_SPECTRAL_H
#define HSCL_SPECTRAL_H

/* Gaussian spectral response resampling.
 *
 * Builds W (n_tgt x n_src, row-major) that re-samples a cube's bands
 * onto a target grid:
 *
 *   out[i] = sum_j W[i * n_src + j] * in[j]
 *
 * Target band i is a Gaussian with centre tgt_wl[i] and FWHM
 * tgt_fwhm[i]; source band j is a Gaussian with centre src_wl[j] and
 * FWHM src_fwhm[j]. W[i][j] is the overlap integral of the two
 * Gaussians (product integrated over wavelength, analytic form), then
 * each row is normalised to sum 1, so a flat spectrum maps to a flat
 * spectrum and NULL-free windows stay NULL-free.
 *
 * src_fwhm == NULL: source bands are delta functions (the target
 *   response sampled at the source centres, then normalised).
 * tgt_fwhm == NULL: nominal 10 nm FWHM for every target band (EO-1
 *   user guide / Earth Engine catalogue value for Hyperion; the WDC
 *   table carries no FWHM, 10 nm is the documented default).
 *
 * Fails with HSCL_E_RANGE when a target centre lies outside the source
 * coverage (no source band overlaps it): the cube does not cover the
 * requested range.
 */
int hscl_spec_resample(const float *src_wl, const float *src_fwhm, int n_src,
                       const float *tgt_wl, const float *tgt_fwhm, int n_tgt,
                       float *W);

/* --bands window:<first>-<last>: the native bands whose centres fall in
 * [first_nm, last_nm], re-selected to n_out evenly spaced indices with
 * the P0.5 rule idx = rint(i * (n_sel - 1) / (n_out - 1)) (round-half-
 * to-even, as numpy), written as one-hot rows of W (n_out x n_src).
 * This reproduces the expeSiteAlpha400 golden exactly. Fails with HSCL_E_RANGE
 * when no native band falls inside the window. */
int hscl_spec_window_matrix(const float *src_wl, int n_src, double first_nm,
                            double last_nm, int n_out, float *W);

/* --bands hyperion:<start_nm>: n_out consecutive *calibrated* Hyperion
 * band centres (uncalibrated bands 1-7, 58-76, 225-242 skipped), the
 * first being the one with centre >= start_nm. Writes centres_nm.
 * Fails with HSCL_E_RANGE when fewer than n_out usable bands remain. */
int hscl_spec_hyperion_grid(double start_nm, int n_out, float *centres_nm);

/* Apply W (n_tgt x n_src, row-major) to a [y][x][z] float32 block with
 * NaN = NULL. out is [y][x][n_tgt]. Strict NaN semantics: an output
 * band is NaN when any contributing source band (weight > 0) is NaN.
 * w and out may not alias; in may not alias out. */
int hscl_spec_apply(const float *W, int n_src, int n_tgt, const float *in,
                    int nx, int ny, float *out);

#endif /* HSCL_SPECTRAL_H */