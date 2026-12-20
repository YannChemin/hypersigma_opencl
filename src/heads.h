/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P7 host-side heads (TODO.md section 0.A): the small
 *               analyses that need no deep training, fitted on the
 *               feature products of src/features.c - k-means clustering
 *               (k-means++ init, fixed seed, cosine or Euclidean), a
 *               linear probe (ridge closed form, multinomial logistic
 *               by L-BFGS, k-NN by cosine vote) with label vectors,
 *               cosine-distance change maps between two co-registered
 *               dates and cosine-similarity search from a query vector.
 *               Everything runs on the host (no OpenCL): the matrices
 *               are the pooled / dense products, at most a few 10^6 x
 *               768 floats. Internal to the library; not part of the
 *               public hscl.h API (P9).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_HEADS_H
#define HSCL_HEADS_H

#include "hscl.h"

/* A borrowed feature matrix: [n, dim] row-major float32. *valid, when
 * not NULL, is one byte per row (1 = usable, 0 = nodata): invalid rows
 * are skipped by every fit and get label -1 / NaN outputs. The caller
 * owns the memory for the duration of the call. */
typedef struct hscl_mat {
    int n, dim;
    const float *data;
    const unsigned char *valid;
} hscl_mat_t;

/* ------------------------------------------------------------------ */
/* k-means. */

typedef struct hscl_kmeans_opts {
    int k;         /* clusters, 1 <= k <= number of valid rows */
    int max_iter;  /* Lloyd iterations (0 = default 300) */
    unsigned seed; /* k-means++ RNG seed (fixed: same seed, same run) */
    int euclidean; /* 0 = L2-normalise the rows first (spherical
                      k-means, the cosine geometry of ViT embeddings;
                      the centroids come out in that normalised
                      space), 1 = plain Euclidean k-means */
} hscl_kmeans_opts_t;

typedef struct hscl_kmeans {
    int k, dim;
    int iters;        /* Lloyd iterations run */
    double inertia;   /* sum of squared assignment distances (working
                         space: normalised rows when !euclidean) */
    float *centroids; /* [k, dim] fresh heap */
    int *labels;      /* [n] fresh heap, -1 = invalid row */
} hscl_kmeans_t;

void hscl_kmeans_opts_default(hscl_kmeans_opts_t *opts);

/* Fit k-means on the valid rows of X. Deterministic: the k-means++
 * centres come from a splitmix64 stream seeded by opts->seed. Returns
 * HSCL_OK or a negative HSCL_E* code (the hscl error channel is set). */
int hscl_kmeans_fit(const hscl_mat_t *X, const hscl_kmeans_opts_t *opts,
                    hscl_kmeans_t **out);
void hscl_kmeans_free(hscl_kmeans_t *c);

/* ------------------------------------------------------------------ */
/* Probe: ridge regression on the one-hot labels, closed form.
 * Minimises sum_i ||W x_i + b - onehot(y_i)||^2 + lambda ||W||^2 (the
 * intercept is not penalised) by the normal equations with a Cholesky
 * solve (double precision). */

typedef struct hscl_probe_ridge {
    int nclass;
    float *w; /* [nclass, dim + 1] fresh heap: w[c * (dim + 1) + d]
                 feature weight, w[c * (dim + 1) + dim] intercept */
} hscl_probe_ridge_t;

int hscl_probe_ridge_fit(const hscl_mat_t *X, const int *y, int n,
                         double lambda, hscl_probe_ridge_t **out);
/* argmax_c (w_c . [x, 1]); invalid rows get -1. out [n] caller-owned. */
int hscl_probe_ridge_predict(const hscl_probe_ridge_t *p, const hscl_mat_t *X,
                             int *out);
void hscl_probe_ridge_free(hscl_probe_ridge_t *p);

/* ------------------------------------------------------------------ */
/* Probe: multinomial logistic regression, L2 penalty, L-BFGS in C
 * (two-loop recursion, m = 10 history, Armijo backtracking). The
 * objective is the mean negative log-likelihood plus lambda / 2 times
 * the squared feature weights (intercept unpenalised); the analytic
 * gradient is checked against finite differences in tests/test_heads. */

typedef struct hscl_probe_logistic_opts {
    double lambda; /* L2 penalty (0 = default 1e-4) */
    int max_iter;  /* L-BFGS iterations (0 = default 500) */
    double tol;    /* stop at ||grad||_inf < tol (0 = default 1e-7) */
} hscl_probe_logistic_opts_t;

typedef struct hscl_probe_logistic {
    int nclass;
    int iters;
    double loss; /* final objective (mean NLL + penalty) */
    float *w;    /* [nclass, dim + 1] fresh heap, same layout as ridge */
} hscl_probe_logistic_t;

void hscl_probe_logistic_opts_default(hscl_probe_logistic_opts_t *opts);

int hscl_probe_logistic_fit(const hscl_mat_t *X, const int *y, int n,
                            const hscl_probe_logistic_opts_t *opts,
                            hscl_probe_logistic_t **out);
int hscl_probe_logistic_predict(const hscl_probe_logistic_t *p,
                                const hscl_mat_t *X, int *out);
void hscl_probe_logistic_free(hscl_probe_logistic_t *p);

/* The gradient of the logistic objective at a given weight vector
 * (double in, double out), for the finite-difference test: grad
 * [nclass * (dim + 1)]. */
void hscl_probe_logistic_grad(const float *X, int n, int dim,
                              const unsigned char *valid, const int *y,
                              int nclass, const double *w, double lambda,
                              double *grad);

/* ------------------------------------------------------------------ */
/* Probe: k-NN by cosine similarity (the training rows are L2-
 * normalised at fit time). Top-k by (similarity desc, training index
 * asc); the vote is uniform, or 1 / (1 - sim + 1e-3) when weighted.
 * Ties go to the smallest class id. */

typedef struct hscl_knn_opts {
    int k;        /* neighbours (0 = default 5; clamped to ntrain) */
    int weighted; /* 0 = uniform vote, 1 = distance-weighted */
} hscl_knn_opts_t;

typedef struct hscl_knn {
    int ntrain, dim, nclass, k;
    int weighted;
    float *X; /* [ntrain, dim] fresh heap, row-normalised copy */
    int *y;   /* [ntrain] fresh heap */
} hscl_knn_t;

void hscl_knn_opts_default(hscl_knn_opts_t *opts);

int hscl_knn_fit(const hscl_mat_t *X, const int *y, int n,
                 const hscl_knn_opts_t *opts, hscl_knn_t **out);
int hscl_knn_predict(const hscl_knn_t *m, const hscl_mat_t *X, int *out);
void hscl_knn_free(hscl_knn_t *m);

/* ------------------------------------------------------------------ */
/* Change and search: cosine on rows.
 * change: out[i] = 1 - cos(A_i, B_i) for the two co-registered dates
 * (same grid, row per pixel or per tile); NaN when either row is
 * invalid or zero-norm.
 * search: sims[i] = cos(query, DB_i); NaN likewise. */

void hscl_change_cosine(const float *A, const float *B, int n, int dim,
                        const unsigned char *valid, float *out);
void hscl_search_cosine(const float *query, int dim, const float *db, int n,
                        const unsigned char *valid, float *sims);

/* Top-k of sims descending, ties by smaller index; NaN rows are never
 * returned. idx [k] / val [k] caller-owned; returns the number of
 * finite rows found (min(k, that)). */
int hscl_topk(const float *sims, int n, int k, int *idx, float *val);

/* Mean of the rows of X selected by mask [n] (NULL = valid rows);
 * mean [dim] caller-owned. HSCL_E_RANGE when no row is selected. */
int hscl_mat_mean(const hscl_mat_t *X, const unsigned char *mask, float *mean);

#endif /* HSCL_HEADS_H */