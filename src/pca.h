/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P6 principal-component analysis on the host: a cyclic
 *               Jacobi eigen-decomposition of the feature covariance
 *               (pure C, no BLAS/LAPACK in the build) and the matching
 *               projection. Used by the feature products to reduce the
 *               768-dim embeddings to k components; the dense-map
 *               projection itself runs as a GEMM on the device (the
 *               component matrix is the weight). Internal to the
 *               library; not part of the public hscl.h API (P9).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_PCA_H
#define HSCL_PCA_H

#include "hscl.h"

/* Fit a PCA on the data matrix X [n, p] (row-major float32, n samples
 * of p features). Computes the column means, the covariance
 * Xc^T Xc / (n - 1) of the centered data and its eigen-decomposition by
 * the cyclic Jacobi method (double precision internally). Returns the
 * top-k components: the k eigenvectors of largest eigenvalue, sorted by
 * decreasing eigenvalue, each a unit p-vector (row-major [k, p]); the
 * k eigenvalues ([k]) and the means ([p]). k is capped to
 * min(k, p, n - 1); n must be >= 2. The eigenvalues match numpy's
 * PCA(n_components=k).explained_variance_ to double precision. On
 * success *components / *mean / *eigenvalues are fresh heap arrays the
 * caller frees; on failure they are NULL and the hscl error channel is
 * set. Returns HSCL_OK or a negative HSCL_E* code. */
int hscl_pca_fit(const float *X, int n, int p, int k, float **components,
                 float **mean, float **eigenvalues);

/* Project X [n, p] onto the components [k, p] after centering by mean
 * [p]: out[i, j] = sum_d (X[i, d] - mean[d]) * components[j, d], into
 * out [n, k] (row-major). NaN inputs stay NaN (the nodata pixels of a
 * dense map propagate). */
void hscl_pca_project(const float *X, int n, int p, const float *components,
                      const float *mean, int k, float *out);

#endif /* HSCL_PCA_H */
